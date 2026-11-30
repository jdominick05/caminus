"""wait and machine: living on a shared machine without burning tokens or guessing.

- wait(until, target, timeout): block without model calls until something happens - a time, a file appearing or
  changing, a port opening, a process or one of your terminal sessions ending - or until a message arrives for the
  goal, the goal is cancelled or new work is queued (those always end a wait early, so the human is never ignored).
- machine(): a snapshot of the shared machine readable without root: the GPUs (use, VRAM), memory, disk, the model
  servers on their ports, your running terminal sessions and the other agents. Read it before a heavy job. A
  delegate child gets the same snapshot less each session's `command`: a parent's command can carry a token, a
  private path or an argument the child's brain was not chosen to see (#382 review).
"""
import json
import os
import shutil
import socket
import sqlite3
import time
import urllib.request
from pathlib import Path

from . import catalog
from .terminal import ENDED, exited, read_state

WAIT_MAX = 1800           # seconds one wait may block
POLL = 1.0                # seconds between checks
UNTIL = ('time', 'file', 'port', 'process', 'session', 'message')


def _port_open(target):
    host, _, port = str(target).rpartition(':')
    try:
        with socket.create_connection((host or '127.0.0.1', int(port)), timeout=1):
            return True
    except (OSError, ValueError):
        return False


def _file_mark(p):
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def wait(rt, gid, until, target='', timeout=300):
    if until not in UNTIL:
        raise ValueError(f'until must be one of {", ".join(UNTIL)}')
    timeout = max(1, min(int(timeout or 300), WAIT_MAX))
    start = time.monotonic()
    home = Path(rt.home)
    check = None
    if until == 'time':
        # target: seconds from now, or a Unix time
        try:
            t = float(target)
        except (TypeError, ValueError):
            raise ValueError('for until=time, target is seconds from now (e.g. 120) or a Unix time')
        due = time.time() + t if t < 1e9 else t
        timeout = max(1, min(int(due - time.time()) + 1, WAIT_MAX))
        check = lambda: time.time() >= due and f'the time came ({time.strftime("%H:%M:%S")})'
    elif until == 'file':
        p = Path(str(target)).expanduser()
        p = p if p.is_absolute() else home / p
        before = _file_mark(p)
        check = lambda: (_file_mark(p) is not None and _file_mark(p) != before) and (
            f'{p} appeared' if before is None else f'{p} changed')
    elif until == 'port':
        if ':' not in str(target):
            target = f'127.0.0.1:{target}'
        check = lambda: _port_open(target) and f'{target} is accepting connections'
    elif until == 'process':
        try:
            pid = int(target)
        except (TypeError, ValueError):
            raise ValueError('for until=process, target is a process id')
        check = lambda: exited(pid) and f'process {pid} has exited'
    elif until == 'session':
        job = home / 'jobs' / str(target)
        if not job.is_dir():
            raise ValueError('unknown terminal session (target is the session id the terminal returned)')
        def check():
            st = read_state(job)
            if st.get('phase') in ENDED:
                return f'session {str(target)[:8]} ended (exit {st.get("exit_code", "?")}); poll it for the output'
            return False
    # until == 'message' has no condition of its own: the interruptions below are what it waits for.
    # A goal's own time budget bounds the wait too: one wait blocked for its full 30 minutes against a 600 s child
    # cap, and the deadline was checked only at the next tick (#382 review).
    g = rt.store.goal(gid) or {}
    deadline = g.get('deadline') or None
    if deadline and deadline - time.time() < 1:
        # An answer already in the inbox is what this wait was for, so it is the answer even in the budget's last
        # second (#382 review, P3): this used to say "the time budget is used up" over a message sitting
        # unconsumed, and the goal paused with its answer unread.
        if _inbox_count(rt, gid):
            return dict(happened='a message arrived for this goal', waited_s=0)
        return dict(happened="the goal's time budget is used up", waited_s=0,
                    note='the goal pauses at its next step; do not wait again')
    seen_inbox = _inbox_count(rt, gid)
    queued = _queued(rt, gid)
    while True:
        # The wait lasts at most the caller's timeout AND the goal's time budget, and the budget is re-read every
        # pass: a deadline extended or shortened mid-wait is the one that counts (rev-glm P2). A direct read, not
        # store.goal() (which loads the whole row and its messages on every poll), and every way that read can fail
        # ends the wait with a reply instead of raising out of the goal loop: the store closing under the wait, or
        # the goal's row going away.
        try:
            row = rt.store.db.execute('SELECT deadline FROM goals WHERE id=?', (gid,)).fetchone()
        except sqlite3.Error as e:
            # a store that will not answer this pass is not a goal that went away: say which happened, so the goal
            # pauses on the store's real fault instead of being told its own row is gone (#382 review, rev-glm P2)
            return dict(happened='the store could not be read while this waited',
                        waited_s=round(time.monotonic() - start, 1),
                        note=f'{type(e).__name__}: {e}; the wait ended here rather than raising out of the goal loop')
        if row is None:
            return dict(happened='the goal is no longer in the store', waited_s=round(time.monotonic() - start, 1),
                        note='nothing left to wait for; check the goal before waiting again')
        deadline = row['deadline'] or None
        if hasattr(rt, 'poll_requests'):
            rt.poll_requests(gid)             # an answer to a pending request is a message: it wakes this wait
        if check and (why := check()):
            return dict(happened=why, waited_s=round(time.monotonic() - start, 1))
        if _inbox_count(rt, gid) > seen_inbox:
            return dict(happened='a message arrived for this goal', waited_s=round(time.monotonic() - start, 1))
        # The budget is checked after the events above, never before (#382 review, P3): a goal in its last second
        # was told "the time budget is used up" while the answer it waited for already sat in its inbox, so the
        # model was told the wrong thing about what happened and the answer waited for a resume.
        if deadline is not None and deadline - time.time() < 1:
            return dict(happened="the goal's time budget is used up",
                        waited_s=round(time.monotonic() - start, 1),
                        note='the goal pauses at its next step; do not wait again')
        if _cancelled(rt, gid):
            return dict(happened='the goal was cancelled', waited_s=round(time.monotonic() - start, 1))
        # the wait runs inside the daemon's loop: an emergency stop, a pause or an interrupt must not sit behind it
        # for up to WAIT_MAX (they did; schedule is the tool that frees the loop)
        if hasattr(rt, 'stop_reason') and rt.stop_reason():
            return dict(happened='the emergency stop is on', waited_s=round(time.monotonic() - start, 1))
        if hasattr(rt, 'stopping') and rt.stopping():
            return dict(happened='your runtime was stopped while you waited (it was asked to exit); wait again if you '
                                 'still need to', waited_s=round(time.monotonic() - start, 1))
        if _stopping(rt, gid):
            return dict(happened='your human paused or interrupted this goal', waited_s=round(time.monotonic() - start, 1))
        if _queued(rt, gid) > queued:
            return dict(happened='new work was queued', waited_s=round(time.monotonic() - start, 1))
        elapsed = time.monotonic() - start
        if elapsed >= timeout:
            return dict(happened='timeout', waited_s=round(elapsed, 1),
                        note='nothing happened in time; check why before waiting again')
        if deadline is not None and time.time() >= deadline:
            # A wait clipped by the budget ends at the budget, not on a bare timeout: say so, so the goal pauses
            # instead of waiting again (#382 review, rev-glm P2). The deadline is compared in its own clock, not
            # against a `limit` recomputed from the time left: that compared a shrinking clip to the elapsed time
            # since the start and fired at half the remaining budget (#382 review, P1).
            return dict(happened="the goal's time budget is used up", waited_s=round(elapsed, 1),
                        note='the goal pauses at its next step; do not wait again')
        time.sleep(POLL)


def _inbox_count(rt, gid):
    return rt.store.db.execute('SELECT count(*) FROM inbox WHERE goal=?', (gid,)).fetchone()[0]


def _queued(rt, gid):
    return rt.store.db.execute("SELECT count(*) FROM goals WHERE state='queued' AND id<>?", (gid,)).fetchone()[0]


def _stopping(rt, gid):
    try:
        if any(rt.store.pending_request(gid, k) for k in ('pause', 'interrupt', 'rewind')):
            return True
    except sqlite3.Error:               # (the requests table busy or locked: the goal's own state below still answers)
        pass
    row = rt.store.db.execute('SELECT state FROM goals WHERE id=?', (gid,)).fetchone()
    return row is not None and row[0] == 'paused'


def _cancelled(rt, gid):
    row = rt.store.db.execute('SELECT state FROM goals WHERE id=?', (gid,)).fetchone()
    return row is not None and row[0] == 'cancelled'


def _gpus():
    out = []
    for dev in sorted(Path('/sys/class/drm').glob('card[0-9]*/device')):
        def rd(name):
            try:
                return (dev / name).read_text().strip()
            except OSError:
                return ''
        busy, used, total = rd('gpu_busy_percent'), rd('mem_info_vram_used'), rd('mem_info_vram_total')
        if not total:
            continue
        out.append(dict(card=dev.parent.name, busy_percent=int(busy) if busy.isdigit() else None,
                        vram_used_mib=int(used) // 2**20 if used.isdigit() else None,
                        vram_total_mib=int(total) // 2**20, device=rd('device')))
    return out


def _meminfo():
    vals = {}
    try:
        for ln in Path('/proc/meminfo').read_text().splitlines():
            k, _, v = ln.partition(':')
            if k in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'):
                vals[k] = int(v.split()[0]) // 1024
    except OSError:
        pass
    return dict(total_mib=vals.get('MemTotal'), available_mib=vals.get('MemAvailable'),
                swap_free_mib=vals.get('SwapFree'))


def _servers(ports=range(8092, 8102)):
    out = []
    for port in ports:
        if not _port_open(f'127.0.0.1:{port}'):
            continue
        entry = dict(port=port)
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/props', timeout=2) as r:
                props = json.loads(r.read(65536))
            entry.update(model=props.get('model_alias') or props.get('model'), n_ctx=catalog.props_window(props))
        except Exception as e:                           # a loading or foreign server: say what it answered
            entry['answer'] = type(e).__name__
        out.append(entry)
    return out


def machine(rt, gid=''):
    """The machine snapshot for the goal `gid` (a delegate child's omits each session's command text)."""
    from . import delegate
    try:
        child = bool(gid) and delegate.is_child(rt.store, gid)
    except sqlite3.Error:                                     # the store is a refusal, not an error: say so as a snapshot
        child = False
    home = Path(rt.home)
    disk = {}
    for label, path in (('home', home), ('root', Path('/'))):
        try:
            u = shutil.disk_usage(path)
            disk[label] = dict(free_gib=round(u.free / 2**30, 1), total_gib=round(u.total / 2**30, 1))
        except OSError:
            pass
    sessions = []
    for job in sorted((home / 'jobs').glob('*'), key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
        st = read_state(job)
        if st.get('phase') in ('starting', 'running'):
            try:
                cmd = json.loads((job / 'request.json').read_text()).get('command', '')
            except (OSError, ValueError):
                cmd = ''
            sessions.append(dict(session=job.name, started=st.get('started'))
                            if child else
                            dict(session=job.name, command=cmd[:120], started=st.get('started')))
    try:
        peers = rt.mail.peers()
    except Exception:
        peers = []
    load = os.getloadavg() if hasattr(os, 'getloadavg') else None
    from . import leases
    try:
        held = [{k: v for k, v in l.items() if k in ('who', 'cards', 'ram_mib', 'until', 'reason')} for l in leases.held(rt)]
    except Exception:
        held = []
    return dict(gpus=_gpus(), memory=_meminfo(), disk=disk, leases=held, load=[round(x, 2) for x in load] if load else None,
                cpus=os.cpu_count(), servers=_servers(), my_running_sessions=sessions, peers=peers,
                note='GPUs are shared with your human and other jobs: use lease before GPU work, and never fill a '
                     'card a server is using')
