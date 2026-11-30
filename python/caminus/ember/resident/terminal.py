"""Persistent PTY jobs: the agent can use the operating system through a shell.

The worker owns the terminal independently of the conversation process. Its
start marker and lock prevent a recovered action from launching its command twice.
"""
import fcntl
import json
import os
from pathlib import Path
import pty
import select
import shlex
import signal
import subprocess
import sys
import time

from .store import atomic_json

LOG_LIMIT = 16 * 1024 * 1024
TIME_MAX = 3600          # a job's timeout: 1 s to an hour (a longer job runs without one and is polled)


def check_timeout(t):
    """A job's time bound in seconds, checked: past it the worker kills the job (terminal's process group, or the
    whole box) and the state says limit_hit 'time'. yield_ms is something else: how long one call waits for output."""
    if isinstance(t, bool) or not isinstance(t, int) or not 1 <= t <= TIME_MAX:
        raise ValueError(f'timeout is 1 to {TIME_MAX} seconds (it ends the command; yield_ms only bounds how long '
                         'one call waits for output)')
    return t


# A job's phases: starting, running, then one of these. stopped: its worker was signalled (it records that itself on
# SIGTERM) or is gone without a word (SIGKILL); read_state reports the second case, so no reader says running for it.
ENDED = ('finished', 'interrupted', 'stopped')


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def exited(pid):
    """A process has exited when it is gone or a zombie (exited, not yet collected by its parent: kill(pid, 0) still
    succeeds for one; a worker is the daemon's child until something collects it)."""
    if not alive(pid):
        return True
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat[stat.rindex(')') + 2] in 'ZX'
    except (OSError, ValueError, IndexError):
        return False


def read_state(job):
    p = Path(job) / 'state.json'
    state = json.loads(p.read_text()) if p.exists() else {}
    if state.get('phase') in ('starting', 'running') and exited(state.get('worker')):
        # its worker could not write its end (SIGKILL, a crash): "running" in the file is not true
        state.update(phase='stopped', error='the worker is gone (stopped or killed); its command may have been cut '
                                            'short: inspect its effects before repeating it')
    return state


def read_cursor(job):
    try:
        return max(0, int(json.loads((Path(job) / 'cursor').read_text())['offset']))
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def worker(job):
    job = Path(job)
    with (job / 'worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        if (job / 'state.json').exists():
            return 0                      # a durable start was already recorded: never replay
        req = json.loads((job / 'request.json').read_text())
        state = dict(phase='starting', worker=os.getpid(), started=time.time(), cwd=req['cwd'])
        atomic_json(job / 'state.json', state)
        # SIGTERM (an owner's stop, a lab close) ends the loop below, so the worker ends its command and records why
        # instead of dying with "running" in its state
        stopping = []
        signal.signal(signal.SIGTERM, lambda *_: stopping.append(1))
        box = None
        if req.get('box'):
            # a sandbox call (sandbox.py): the same job, its command inside a bubblewrap box with limits
            from .sandbox import Supervisor
            box = Supervisor(job, req['box'], req['command'])
            try:
                argv = box.prepare()
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                box.finish()
                state.update(phase='finished', exit_code=126, error=f'the box did not start: {e}', ended=time.time())
                atomic_json(job / 'state.json', state)
                return 0
        browser = None
        if req.get('browser'):
            # the browser (browser.py): Chrome in the box, driven over its DevTools pipe by a thread of this worker
            from .browser import Driver
            browser = Driver(job, req)
        pid, fd = pty.fork()
        if pid == 0 and box is not None:
            try:
                box.child()
                if browser is not None:
                    browser.child()
                os.execv(argv[0], argv) if argv[0].startswith('/') else os.execvp(argv[0], argv)
            except BaseException as e:
                os.write(2, str(e).encode())
                os._exit(126)
        if pid == 0:
            try:
                os.chdir(req['cwd'])
                argv = shell_argv(req['cwd'], req['command'])
                os.execv(SHELL, argv)
            except BaseException as e:
                os.write(2, str(e).encode())
                os._exit(127)
        state.update(phase='running', pid=pid)
        atomic_json(job / 'state.json', state)
        if browser is not None:
            browser.start(box.proxy)
        limit_s, t0, timed_out = req.get('timeout'), time.monotonic(), False
        os.set_blocking(fd, False)
        (job / 'control').mkdir(exist_ok=True)
        (job / 'ack').mkdir(exist_ok=True)
        used, truncated, exit_status, cut = 0, False, None, False
        try:
            with (job / 'output.log').open('ab', buffering=0) as log:
                while exit_status is None and not stopping:
                    for p in sorted((job / 'control').glob('*.json')):
                        ack = job / 'ack' / p.name
                        if ack.exists():
                            continue
                        op = json.loads(p.read_text())
                        # Record uncertainty before a non-idempotent terminal write.
                        atomic_json(ack, dict(state='sending'))
                        if browser is not None and 'browser' in op:
                            browser.submit(ack, op['browser'])     # its thread writes the result into the ack
                            continue
                        try:
                            if 'stdin' in op:
                                data = op['stdin'].encode()
                                end = time.monotonic() + 2
                                while data and time.monotonic() < end:
                                    if select.select([], [fd], [], .05)[1]:
                                        n = os.write(fd, data)
                                        data = data[n:]
                                if data:
                                    raise TimeoutError('terminal input was not fully delivered')
                            if op.get('signal'):
                                os.killpg(pid, getattr(signal, 'SIG' + op['signal']))
                            atomic_json(ack, dict(state='sent'))
                        except (OSError, TimeoutError) as e:
                            atomic_json(ack, dict(state='error', error=str(e)))
                    if select.select([fd], [], [], .05)[0]:
                        try:
                            data = os.read(fd, 65536)
                            take = max(0, LOG_LIMIT - used)
                            log.write(data[:take])
                            used += min(take, len(data))
                            truncated |= len(data) > take
                        except OSError:
                            pass
                    if limit_s and not timed_out and time.monotonic() - t0 > limit_s:
                        timed_out = True           # over its time: the job goes (a box whole, else its process group)
                        if box is not None:
                            box.hit = 'time'
                            box.kill(pid)
                        else:
                            try:
                                os.killpg(pid, signal.SIGKILL)
                            except OSError:
                                pass
                    if box is not None and box.check(pid):
                        box.kill(pid)              # over a limit: the whole box goes
                    done, code = os.waitpid(pid, os.WNOHANG)
                    if done:
                        exit_status = os.waitstatus_to_exitcode(code)
                if stopping and exit_status is None:
                    if box is not None:
                        box.kill(pid)              # a stopped box goes whole, as on a limit (and its scope)
                    exit_status, cut = _end(pid), True
                # Drain bytes already emitted before exit.
                while True:
                    try:
                        data = os.read(fd, 65536)
                        if not data:
                            break
                        take = max(0, LOG_LIMIT - used)
                        log.write(data[:take]); used += min(take, len(data))
                        truncated |= len(data) > take
                    except (OSError, BlockingIOError):
                        break
        finally:
            os.close(fd)
            if browser is not None:
                browser.stop()
            if box is not None:
                state.update(box.finish())
            elif timed_out:
                state['limit_hit'] = 'time'
            if cut:
                state.update(phase='stopped', exit_code=exit_status, ended=time.time(),
                             error='stopped by SIGTERM; its command was ended (TERM, then KILL after '
                                   f'{STOP_GRACE} s): inspect its effects before repeating it')
            elif exit_status is None:
                state.update(phase='interrupted', error='worker interrupted; command effects may already exist')
            else:
                state.update(phase='finished', exit_code=exit_status, truncated=truncated, ended=time.time())
            atomic_json(job / 'state.json', state)
        return 0


STOP_GRACE = 3   # seconds a stopped worker's command gets between TERM and KILL


def _end(pid):
    """A stopped worker ends its command's process group: TERM, then KILL after STOP_GRACE. Its exit code, or None."""
    for sig, wait in ((signal.SIGTERM, STOP_GRACE), (signal.SIGKILL, 1)):
        try:
            os.killpg(pid, sig)
        except OSError:
            pass
        end = time.monotonic() + wait
        while time.monotonic() < end:
            done, code = os.waitpid(pid, os.WNOHANG)
            if done:
                return os.waitstatus_to_exitcode(code)
            time.sleep(.05)
    return None


def shell_argv(cwd, command):
    """A command as the agent's terminal runs it: a login bash that starts in cwd (after the profile, which may cd).
    The done check's gate runs through this and worker_env too, so it sees what a terminal command sees. Started as
    SHELL with argv[0] `bash`, so its errors read `bash: line 1: ...` as they always did."""
    return ['bash', '-lc', 'builtin cd -- ' + shlex.quote(str(cwd)) + ' || exit 127\n' + command]   # run as SHELL


SHELL = '/bin/bash'


def worker_env(home, root=None):
    """The environment of the agent's commands (terminal jobs and the done check's gate): the daemon's, without the
    model API key (a key it could print is a key it could leak; a key in a file this account can read is not protected
    by this), with $WORKSPACE.

    root: the tree a command starts in, when it is not the agent home - a writing child's done check, which is
    judged against its worktree (#384 review P2). The keys and the agent's config still come from home."""
    env = dict(os.environ)
    # $WORKSPACE: the agent's workspace, where the file tools' relative paths start (~ is the account home: an agent
    # wrote a file by a relative path, then looked for it under ~ in the shell). A child's gate names its worktree.
    env['WORKSPACE'] = str(root or home)
    try:
        name = json.loads((Path(home) / 'config.json').read_text()).get('api_key_env', 'CAMINUS_AGENT_API_KEY')
    except (OSError, ValueError, AttributeError):
        name = 'CAMINUS_AGENT_API_KEY'
    for var in {name, 'CAMINUS_AGENT_API_KEY', 'ANTHROPIC_API_KEY'}:
        env.pop(var, None)
    # a linked GitHub account: its token, git identity and gh as git's credential helper (resident/github.py)
    try:
        from . import github
        env.update(github.env(json.loads((Path(home) / 'config.json').read_text())))
    except (OSError, ValueError, AttributeError):
        pass
    # Commands here must never block on a pager: nothing waits for a keypress.
    env.update(PAGER='cat', GIT_PAGER='cat', MANPAGER='cat')
    # and never colour: escape codes cost the model tokens and showed as text in the owner's cards
    env.update(NO_COLOR='1', PYTHON_COLORS='0', CLICOLOR='0', FORCE_COLOR='0')
    return env


AGENT_USER_PREFIX = 'caminus-agent'   # the dedicated account(s) the sweep may act in; never anyone else's


def _ancestors(pid):
    """pid and every process above it (the runtime, its service manager, its session): never swept."""
    seen = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        try:
            stat = Path(f'/proc/{pid}/stat').read_text()
            pid = int(stat[stat.rindex(')') + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return seen


def own_processes(proc='/proc', uid=None, keep=()):
    """Every process this user owns but the kept ones (the runtime, its ancestors, the user's service manager)."""
    uid = os.getuid() if uid is None else uid
    out = []
    for d in Path(proc).iterdir():
        if not d.name.isdigit() or int(d.name) in keep:
            continue
        try:
            if d.stat().st_uid != uid:
                continue
            comm = (d / 'comm').read_text().strip()
        except OSError:
            continue
        if comm in ('systemd', '(sd-pam)'):
            continue                      # the user's service manager: killing it takes the runtime with it
        out.append(int(d.name))
    return out


def _runs(pid, path, proc='/proc'):
    try:
        return path.encode() in Path(proc, str(pid), 'cmdline').read_bytes()
    except OSError:
        return False


def sweep_user(sig, account=None):
    """The emergency stop's second reach: processes the agent detached from its terminals (setsid, nohup, a daemon,
    a user service) are outside their process groups. Only in the dedicated agent account; a runtime under any other
    user (a developer's tests) sweeps nothing. Returns the pids signalled."""
    import pwd
    account = account or pwd.getpwuid(os.getuid()).pw_name
    if not account.startswith(AGENT_USER_PREFIX):
        return []
    hit = []
    keep = set(_ancestors(os.getpid()))
    me = os.path.realpath(sys.argv[0]) if sys.argv and sys.argv[0] and os.path.isfile(sys.argv[0]) else ''
    for pid in own_processes(keep=keep):
        if me and _runs(pid, me):
            continue          # another resident's runtime (residents share the account): the stop pauses it, never kills it
        try:
            os.kill(pid, sig)
            hit.append(pid)
        except OSError:
            pass
    return hit


class Terminal:
    def __init__(self, home, launch=None):
        self.home = Path(home)
        self.jobs = self.home / 'jobs'
        self.jobs.mkdir(exist_ok=True)
        self.launch = launch or self._launch

    @staticmethod
    def _launch(job):
        # Works from a checkout, installed package, and the uploaded stdlib zipapp.
        package_root = str(Path(__file__).resolve().parents[3])
        boot = ('import sys;sys.path.insert(0,sys.argv[1]);'
                'from caminus.ember.resident.terminal import worker;sys.exit(worker(sys.argv[2]))')
        with (job / 'worker.log').open('ab') as log:
            subprocess.Popen([sys.executable, '-I', '-c', boot, package_root, str(job)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                             env=worker_env(job.parent.parent))

    def signal_running(self, sig):
        """Signal every running session's process group (the emergency stop). Returns the sessions signalled. A
        process the agent detached into a session of its own (setsid, a daemon) is outside the group and not reached."""
        hit = []
        for job in self.jobs.iterdir() if self.jobs.is_dir() else []:
            state = read_state(job)
            pid = state.get('pid')
            # (a job read as stopped without an end on record lost its worker, not its command: still reached)
            if state.get('phase') in ('starting', 'running', 'stopped') and 'ended' not in state \
                    and isinstance(pid, int) and alive(pid):
                try:
                    os.killpg(pid, sig)
                    hit.append(job.name)
                except OSError:
                    pass
        return hit

    def call(self, action, args, box=None, goal=None, child=False):
        """A terminal call; with box (sandbox.py) a sandbox call: a new command gets box (its request, from
        sandbox.spec), a poll or input names a session that must be a box ({} is enough). `goal` is the goal the
        call runs for: a new job records it, and a delegate child (child=True) may use only the sessions its own
        goal opened (#382 review: a read-only child could signal another goal's job, and machine() lists ids)."""
        tool = 'terminal' if box is None else 'sandbox'
        session = args.get('session') or action
        if len(session) != 32 or any(c not in '0123456789abcdef' for c in session):
            raise ValueError(f'invalid {tool} session')
        job = self.jobs / session
        if args.get('command'):
            if args.get('session'):
                raise ValueError(f'use stdin to send commands to an existing {tool} session; to wait for more output from a running session, call {tool} with only session (no command) and optionally yield_ms (default 1000, max 10000)')
            cwd = Path(box['box'] if box else args.get('cwd') or self.home).expanduser().resolve()
            if not cwd.is_dir():
                raise ValueError('cwd is not a directory')
            job.mkdir(exist_ok=True)
            timeout = box['limits']['time_s'] if box else args.get('timeout')
            if timeout is not None:
                timeout = check_timeout(timeout)
            if not (job / 'request.json').exists():
                atomic_json(job / 'request.json', dict(command=args['command'], cwd=str(cwd), timeout=timeout,
                                                       **({'box': box} if box else {}),
                                                       **({'goal': goal} if goal else {})))
            if not read_state(job):
                self.launch(job)
        elif not job.is_dir():
            raise ValueError(f'unknown {tool} session')
        req = json.loads((job / 'request.json').read_text())
        if child and req.get('goal') != goal:
            raise ValueError('that %s session belongs to another goal: a delegate child may use only the sessions '
                             'it opened itself' % tool)
        if 'browser' in req:
            raise ValueError('that session is the browser: use the browser tool')
        boxed = 'box' in req
        if boxed != (box is not None):
            raise ValueError('that session is a sandbox: call sandbox with it' if boxed else
                             'that session is a terminal, not a sandbox: call terminal with it')
        if 'stdin' in args or args.get('signal'):
            if args.get('signal') not in (None, 'INT', 'TERM', 'KILL', 'HUP'):
                raise ValueError('signal must be INT, TERM, KILL or HUP')
            if len(args.get('stdin', '').encode()) > 65536:
                raise ValueError('send terminal input in chunks of at most65536bytes')
            p = job / 'control' / (action + '.json')
            if not p.exists():
                atomic_json(p, {k: args[k] for k in ('stdin', 'signal') if k in args})
        if args.get('_prepare'):
            # the runtime's preparation step (inside its write transaction): launched or queued, nothing read and no
            # waiting (the wait held the database's write lock for up to yield_ms)
            state = read_state(job)
            return dict(session=session, **state, output='', next_offset=read_cursor(job), no_new_output=True,
                        running=state.get('phase') not in ENDED)
        wait = min(10000, max(0, int(args.get('yield_ms', 1000)))) / 1000
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if read_state(job).get('phase') in ENDED:
                break
            time.sleep(.02)
        state = read_state(job)
        log = job / 'output.log'
        # Without an explicit offset, a poll returns only what this session has not yet returned (the persisted
        # read cursor). An explicit offset reads from there. Either way the cursor moves to the end of what was returned.
        cursor = job / 'cursor'
        if 'offset' in args:
            offset = max(0, int(args['offset']))
        else:
            offset = read_cursor(job)
        data = b''
        if log.exists():
            with log.open('rb') as f:
                f.seek(offset)
                data = f.read(min(32768, max(1, int(args.get('max_output', 8192)))))
        next_offset = offset + len(data)
        if data or 'offset' in args:
            atomic_json(cursor, dict(offset=next_offset))
        # A PTY ends lines with \r\n. Handing that to the model put a stray \r at the end of every line, so a patch
        # built from what it read did not match the file (the local Coder lost a patch to it). Offsets stay in raw bytes.
        text = data.decode(errors='replace').replace('\r\n', '\n')
        out = dict(session=session, **state, output=text, next_offset=next_offset,
                   no_new_output=not data, running=state.get('phase') not in ENDED)
        if boxed:
            from .sandbox import view
            out.update(view(job, state))
            out.pop('enforced', None)
        return out
