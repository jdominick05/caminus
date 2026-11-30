"""The broad exception catches that were silent and now narrow to the error they expect, or record what they keep
catching (tools/entropy.py's `catches` ratchet counts the rest). Each case raises through one catch: the error it
expects is handled as before, and an unexpected one now surfaces (raised, or recorded in the Ember resident's
failures.jsonl, or printed on the server's stderr). CPU only, fakes and a scratch directory; the serve cases need numpy
and torch (CI installs them) and are skipped without them.

  python -I tests/test_catches.py --scratch DIR      RESULT PASS"""
import argparse
import asyncio
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'python'))
os.environ['CAMINUS_ALLOW_PAUSED'] = '1'

ap = argparse.ArgumentParser(); ap.add_argument('--scratch', required=True); A = ap.parse_args()
S = os.path.join(os.path.abspath(A.scratch), 'catches')
if os.path.exists(S):
    raise SystemExit(f'test_catches: {S} exists (a new --scratch directory)')
os.makedirs(S)
FAILS = []
NS = types.SimpleNamespace
BOOT = 'import sys;sys.path.insert(0,sys.argv[1]);from caminus.__main__ import main;sys.argv=sys.argv[1:];sys.exit(main())'


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what, flush=True)
    if not ok:
        FAILS.append(what)


def raises(fn, exc):
    """fn() raised exc (and nothing else)"""
    try:
        fn()
    except exc:
        return True
    except Exception as e:                       # noqa: BLE001 - reported as a failed case
        print(f'  raised {type(e).__name__}: {e}')
        return False
    return False


def boom(exc=RuntimeError, text='unexpected'):
    def f(*a, **k):
        raise exc(text)
    return f


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


class FullDisk(io.TextIOBase):
    """a stderr on a full disk: every write raises OSError (ENOSPC)"""
    def write(self, text): raise OSError(28, 'No space left on device')
    def flush(self): raise OSError(28, 'No space left on device')
    def close(self): pass   # (nothing to flush at its finalizer)


def home(name):
    d = os.path.join(S, name)
    os.makedirs(d)
    return d


def failures(d):
    p = os.path.join(d, 'failures.jsonl')
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


HAVE_TORCH = all(importlib.util.find_spec(m) for m in ('numpy', 'torch'))

# ---- caminus.arch: the GGUF header reads behind --draft's default and refusal
if HAVE_TORCH:
    from caminus import arch, ggufio
    from caminus.engine import q35_dense
    D, DTP = arch.ARCHS['qwen35-own'], arch.ARCHS['qwen35-own-tp']
    gone = os.path.join(S, 'missing.gguf')
    check(D.default_draft(dict(model=gone)) == 'off' and DTP.draft_refusal('mtp', gone) is None,
          'arch: a GGUF that is not there is still "off" / no refusal (OSError)')
    bad = os.path.join(S, 'bad.gguf')
    open(bad, 'wb').write(b'NOPE' + bytes(64))
    check(D.default_draft(dict(model=bad)) == 'off' and DTP.draft_refusal('mtp', bad) is None,
          'arch: a file the reader refuses is still "off" / no refusal (GGUFError)')
    with patched(ggufio, 'GGUFFile', boom()):
        check(raises(lambda: D.default_draft(dict(model=gone)), RuntimeError)
              and raises(lambda: DTP.draft_refusal('mtp', gone), RuntimeError), 'arch: any other error from the reader surfaces')
    with patched(ggufio, 'GGUFFile', lambda p: NS(close=lambda: None)):
        with patched(q35_dense, 'module_of', boom(KeyError, 'blk.0')):
            check(DTP.draft_refusal('mtp', gone) is None, 'arch: a header module_of cannot place is still no refusal')
        with patched(q35_dense, 'module_of', boom()):
            check(raises(lambda: DTP.draft_refusal('mtp', gone), RuntimeError), 'arch: any other error from module_of surfaces')
else:
    print('SKIP arch: numpy or torch is not installed (caminus.engine imports them)')

# ---- caminus.cmd.manage.pair_fits: "can't run here"
from caminus import arch as _arch  # noqa: E402
from caminus import models  # noqa: E402
from caminus.cmd import manage  # noqa: E402
m = next(x for x in models.ALL if x.arch in _arch.TWO_CARD)
entry = dict(path=os.path.join(S, 'missing.gguf'))
for exc in (OSError, ImportError, ValueError, KeyError):
    with patched(_arch, 'of', boom(exc, 'no')):
        check(manage.pair_fits(m, entry, cards=2) is None, f'manage: pair_fits is None when the registry raises {exc.__name__}')
with patched(_arch, 'of', boom()):
    check(raises(lambda: manage.pair_fits(m, entry, cards=2), RuntimeError), 'manage: any other error from the registry surfaces')
check(manage.pair_fits(m, dict(path=None), cards=2) is None, 'manage: pair_fits is None for a model that is not pulled')
for err, ok in ((ValueError, True), (RuntimeError, False)):
    fake = NS(variant=lambda cards: NS(long_mode=boom(err, 'refused')))
    with patched(_arch, 'of', lambda p: fake):
        if ok:
            check(manage.pair_fits(m, entry, cards=2) is None, 'manage: a refused long-context mode is None (ValueError)')
        else:
            check(raises(lambda: manage.pair_fits(m, entry, cards=2), RuntimeError), 'manage: any other error from long_mode surfaces')

# ---- caminus.ember.ctx.servers: a port that answers garbage
from caminus.ember import ctx  # noqa: E402


class Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


def opener(url, timeout=0):
    port = int(url.rsplit(':', 1)[1].split('/')[0])
    if port == 8092:
        return Resp(json.dumps({'model_alias': 'coder', 'n_ctx': 262144}).encode())
    if port == 8093:
        return Resp(b'<html>not json</html>')
    raise OSError('no server')


check(ctx.servers(opener=opener) == [{'port': 8092, 'model': 'coder', 'n_ctx': 262144}],
      'ctx: nothing on a port and an answer that is not JSON are skipped')
check(raises(lambda: ctx.servers(opener=boom()), RuntimeError), 'ctx: any other error surfaces')

# ---- caminus.ember.resident.model: is_caminus
from caminus.ember.resident import catalog, model as _model  # noqa: E402
M = object.__new__(_model.Model)
for exc in (OSError, ValueError):
    M.caminus, M.remote, M.base, M.opener = None, False, 'http://127.0.0.1:9/v1', None
    with patched(catalog, 'caminus_props', boom(exc, 'down')):
        check(M.is_caminus() is False and M.caminus is None, f'model: an unreachable or garbled server ({exc.__name__}) is "not now"')
M.caminus = None
with patched(catalog, 'caminus_props', boom()):
    check(raises(M.is_caminus, RuntimeError), 'model: any other error surfaces')

import http.client  # noqa: E402


def none_or_raised(fn):
    """fn() returned None (False when it raised)"""
    try:
        return fn() is None
    except Exception as e:                       # noqa: BLE001 - reported as a failed case
        print(f'  raised {type(e).__name__}: {e}')
        return False


brain = dict(endpoint='http://127.0.0.1:9/v1')
for exc in (http.client.IncompleteRead(b'{"engine'), OSError('refused')):
    with patched(catalog, 'caminus_props', lambda *a, e=exc: (_ for _ in ()).throw(e)):
        check(none_or_raised(lambda: catalog.local_brain(brain)), f'catalog: local_brain is None for {type(exc).__name__}')
with patched(catalog, 'caminus_props', boom()):
    check(raises(lambda: catalog.local_brain(brain), RuntimeError), 'catalog: any other error from local_brain surfaces')

# ---- caminus.ember.resident.housemate._stopping
from caminus.ember.resident import housemate  # noqa: E402
db = sqlite3.connect(':memory:'); db.execute('CREATE TABLE goals(id TEXT, state TEXT)'); db.execute("INSERT INTO goals VALUES('g', 'paused')")
rt = NS(store=NS(pending_request=boom(sqlite3.OperationalError, 'database is locked'), db=db))
check(housemate._stopping(rt, 'g') is True, 'housemate: a locked requests table falls back to the goal\'s own state')
rt.store.pending_request = boom()
check(raises(lambda: housemate._stopping(rt, 'g'), RuntimeError), 'housemate: any other error surfaces')

# ---- caminus.ember.resident.mcp.MCP.tools: a server that cannot list, and the event log
from caminus.ember.resident import mcp  # noqa: E402
for err, ok in ((sqlite3.OperationalError, True), (RuntimeError, False)):
    X = object.__new__(mcp.MCP)
    X.servers, X.catalog, X.errors = {'s': NS(call=boom(OSError, 'gone'))}, {}, {}
    X.rt = NS(store=NS(event=boom(err, 'busy')))
    if ok:
        check(X.tools() == [] and X.errors['s'] == 'OSError: gone', 'mcp: a busy event log keeps the error for the tool')
    else:
        check(raises(X.tools, RuntimeError), 'mcp: any other error from the event log surfaces')

# ---- caminus.ember.resident.sandbox: removing a box, the proxy's streams, the downloads at a goal's end
from caminus.ember.resident import sandbox, browser  # noqa: E402
sandbox._rmtree(os.path.join(S, 'no-such-box'))
check(True, 'sandbox: removing a box that is gone raises nothing (OSError)')
h = home('sandbox-deep')
with patched(shutil, 'rmtree', boom(RecursionError, 'maximum recursion depth exceeded')):
    ok = none_or_raised(lambda: sandbox._rmtree(os.path.join(S, 'no-such-box'), h, 'g'))
check(ok and [(r['who'], r['place'], r['error_type']) for r in failures(h)] == [('sandbox', 'removing the box', 'RecursionError')],
      'sandbox: a RecursionError removing a very deep box never raises out of _rmtree: recorded')
box = os.path.join(S, 'box'); os.makedirs(os.path.join(box, 'ro')); open(os.path.join(box, 'ro', 'f'), 'w').close()
os.chmod(os.path.join(box, 'ro'), 0o500)
with patched(os, 'lstat', boom(OSError, 'vanished')):
    sandbox._rmtree(box)
check(os.path.isdir(box), 'sandbox: a path unlock cannot read is left, nothing raised (OSError)')
h = home('sandbox-unlock')
with patched(os, 'lstat', boom(RecursionError, 'deep')):
    ok = none_or_raised(lambda: sandbox._rmtree(box, h, 'g'))
check(ok and os.path.isdir(box) and [r['error_type'] for r in failures(h)] == ['RecursionError'],
      'sandbox: an error other than OSError inside unlock reaches the outer level: recorded, nothing raised')
sandbox._rmtree(box)
check(not os.path.exists(box), 'sandbox: unlock still removes a read-only directory')


class Stream:
    def __init__(self, close_error=None): self.close_error = close_error
    async def read(self, n): return b''
    def write(self, b): pass
    async def drain(self): pass
    def close(self):
        if self.close_error: raise self.close_error


for err in (OSError('reset'), RuntimeError('Event loop is closed')):
    asyncio.run(sandbox.Proxy._pipe(None, Stream(), Stream(err)))
check(True, 'sandbox: a stream that cannot close (OSError, RuntimeError) is let go')
check(raises(lambda: asyncio.run(sandbox.Proxy._pipe(None, Stream(), Stream(ValueError('bug')))), ValueError),
      'sandbox: any other error closing a stream surfaces')
for ok in (True, False):
    h = home('sandbox-end-' + str(ok))
    os.makedirs(sandbox.box_dir(h, 'g') / 'downloads')
    with patched(browser, 'keep', (lambda home, gid: []) if ok else boom(PermissionError, 'outputs')):
        sandbox.end(h, 'g')
    got = failures(h)
    check(not sandbox.box_dir(h, 'g').exists() and (got == [] if ok else [(r['who'], r['error_type']) for r in got] == [('sandbox', 'PermissionError')]),
          'sandbox: the box goes at a goal\'s end; a failing keep is ' + ('not recorded when it works' if ok else 'recorded in failures.jsonl'))

# ---- the Ember resident's spend ledgers: btw, the theme, the judge, the reflection
from caminus.ember.resident.store import Store  # noqa: E402
from caminus.ember.resident import btw, themegen, judge, reflect  # noqa: E402


def resident(name, **kw):
    h = home(name)
    st = Store(h)
    gid = st.enqueue('write the report')
    model = NS(config={}, complete=lambda *a, **k: {'content': '{"verdict": "met", "reason": "it is there"}'},
               tokens=lambda *a: 10, context_size=lambda: 100000, last_usage={}, last_call={})
    rt = NS(home=h, store=st, model=model, config={}, stopping=lambda: False, _reply_limit=lambda: 512,
            _meter=lambda *a: None, brains=NS(account=lambda *a: None), advisor=NS(raw=boom(ValueError, 'no advisor budget')))
    for k, v in kw.items():
        setattr(rt, k, v)
    return rt, gid


rt, gid = resident('btw', _meter=boom(KeyError, 'spend.json'))
check(btw.ask(rt, gid, 'what now?') and [(r['who'], r['place'], r['error_type']) for r in failures(rt.home)] == [('spend', 'btw', 'KeyError')],
      'btw: a failed meter is recorded, the answer still returned')
rt, gid = resident('btw-ok')
btw.ask(rt, gid, 'what now?')
check(failures(rt.home) == [], 'btw: a working meter records nothing')
rt, gid = resident('theme', _meter=boom())
check(themegen.write(rt, 'dusk') and [r['place'] for r in failures(rt.home)] == ['theme'], 'themegen: a failed meter is recorded')

rt, gid = resident('judge', brains=NS(account=boom(TypeError, 'ledger')))
rt.config['judge_model'] = 'advisor'
out = judge.review(rt, gid, dict(summary='done'))
check(out.get('judge', '').startswith('met') and [(r['place'], r['error_type']) for r in failures(rt.home)] == [('judge', 'TypeError')],
      'judge: no advisor (ValueError) still falls back to the own model; a failed account is recorded')
rt, gid = resident('judge-advisor-bug', advisor=NS(raw=boom()))
rt.config['judge_model'] = 'advisor'
out = judge.review(rt, gid, dict(summary='done'))
check(out.get('judge', '').startswith('met') and [(r['who'], r['place'], r['error_type']) for r in failures(rt.home)]
      == [('judge', 'advisor', 'RuntimeError')], 'judge: any other error from the advisor is recorded, and the own model still judges')
rt, gid = resident('judge-fresh', brains=NS(account=boom(TypeError, 'ledger')),
                   advisor=NS(ask=boom(ValueError, 'no advisor')))
rt.model.complete = lambda *a, **k: {'content': '{"verdict": "not_yet", "reason": "no proof"}'}
for _ in range(judge.JUDGE_LIMIT - 1):
    rt.store.event('judged', dict(verdict='not_yet', reason='no proof'), gid)
judge.review(rt, gid, dict(summary='done'))
check([r['place'] for r in failures(rt.home)] == ['judge', 'fresh eyes'], 'judge: a failed account after the fresh look is recorded too')

rt, gid = resident('reflect-ask', brains=NS(account=boom()), _meter=boom(ValueError, 'price'))
check(reflect._ask(rt, gid, [dict(role='user', content='x')]) and
      [(r['place'], r['error_type']) for r in failures(rt.home)] == [('reflection', 'RuntimeError'), ('reflection', 'ValueError')],
      'reflect: both failed ledgers of a reflection call are recorded, the reply still returned')
rt, gid = resident('reflect-estimate', _meter_estimate=boom())
reflect._charge_estimate(rt, gid, 0.5)
check([r['place'] for r in failures(rt.home)] == ['estimate'], 'reflect: a failed estimate debit is recorded')
for broken in (False, True):
    rt, gid = resident('reflect-maybe-' + str(broken))
    rt.store.goal = boom(ValueError, 'no such goal')
    if broken:
        rt.store.event = boom(sqlite3.OperationalError, 'locked')
    check(reflect.maybe(rt, gid) is None and [r['who'] for r in failures(rt.home)] == (['reflection'] if broken else []),
          'reflect: a failed reflection ' + ('whose event cannot be written is recorded' if broken else 'is its event, nothing recorded'))

# ---- caminus.ember.resident.runtime: the repeat-failure ledger
from caminus.ember.resident.runtime import Runtime  # noqa: E402
for broken in (False, True):
    h = os.path.join(S, 'ledger-' + str(broken))
    subprocess.run([sys.executable, '-I', '-c', BOOT, os.path.join(ROOT, 'python'), 'env', 'agent', '--local', 'init', 'test',
                    '--home', h, '--json', '--model', 'fixture', '--endpoint', 'http://127.0.0.1:9/v1', '--bridge',
                    os.path.join(h, 'bridge'), '--bus', os.path.join(h, 'mail.sqlite3'), '--no-loop-gates'],
                   check=True, capture_output=True, timeout=60)
    R = Runtime(h)
    gid = R.store.enqueue('x')
    if broken:
        R.store.note_failure = boom(sqlite3.OperationalError, 'locked')
    kept = []
    R.store.action_result = lambda action, result, panel=None: kept.append(result)
    R._action(dict(goal=gid, name='no_such_tool', args='{}', id='c1', call_id='c1'))
    got = [(r['who'], r['error_type']) for r in failures(h) if r.get('who') == 'ledger']
    counted = R.store.db.execute('SELECT count(*) FROM failures WHERE goal=?', (gid,)).fetchone()[0]
    check(kept and 'unknown tool' in kept[0].get('error', '') and counted == (0 if broken else 1)
          and got == ([('ledger', 'OperationalError')] if broken else []),
          'runtime: a failed call ' + ('whose ledger write fails is still returned, and the ledger error recorded' if broken
                                       else 'is counted, nothing recorded'))
    R.mail.close(); R.store.close()

# ---- serve: the hardware sampler, a shutdown, the worker's reset, the idle park
from caminus.serve import hw, cli as serve_cli  # noqa: E402
Hw = object.__new__(hw.HwReader)
Hw._thread, Hw.cards, Hw._stop = None, [object()], __import__('threading').Event()
n = [0]


def sample():
    n[0] += 1
    if n[0] > 1:
        raise OSError('hwmon gone')


Hw.sample = sample
err = io.StringIO()
with contextlib.redirect_stderr(err):
    Hw.start(interval=0.01); time.sleep(0.3); Hw.stop(); Hw._thread.join(2)
lines = [l for l in err.getvalue().splitlines() if 'hardware reading failed' in l]
check(n[0] > 3 and lines == ['caminus serve: hardware reading failed: OSError: hwmon gone'],
      'hw: a failing reading keeps the sampler running and is logged once while it stays the same')

n[0] = 0
Hw._thread, Hw._stop = None, __import__('threading').Event()
with contextlib.redirect_stderr(FullDisk()):
    Hw.start(interval=0.01); time.sleep(0.3); alive = Hw._thread.is_alive(); Hw.stop(); Hw._thread.join(2)
check(n[0] > 3 and alive, 'hw: a stderr that cannot take the line (OSError) does not end the sampler')

said = []
srv = NS(drain=lambda s: True, worker=None, stop=boom(OSError, 'socket'), flight=None)
pc = NS(close=boom(RuntimeError, 'spill dir'), last_park=None)
serve_cli.shutdown(srv, NS(shutdown_park=lambda: 'unchanged'), pc, drain_s=1, park_s=1, log=lambda m, **k: said.append(m))
check(any('stopping the HTTP server failed: OSError: socket' in s for s in said)
      and any('closing the cache failed: RuntimeError: spill dir' in s for s in said), 'serve cli: a failing stop and close at shutdown are logged')

if HAVE_TORCH:
    from caminus.serve import worker as _worker, k3_session
    from caminus.errors import NonFiniteLogits
    for reset_error in (None, RuntimeError('device lost')):
        sess = NS(idle_s=None, plan=boom(), abort=boom(RuntimeError, 'abort'),
                  reset=(lambda: None) if reset_error is None else boom(type(reset_error), str(reset_error)))
        W = _worker.EngineWorker(sess, tokenizer=None)
        job = _worker.Job([1, 2, 3], None, 4)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            W._run(job)
        tag, *rest = job.events.get_nowait()
        check(tag == 'error' and rest[0] == 'internal' and W.stats['resets'] == 1
              and ('device lost' in err.getvalue()) == (reset_error is not None),
              'worker: a failed abort resets; ' + ('a failed reset is logged, the request still gets its error' if reset_error
                                                    else 'a working reset logs nothing more'))
    for err_cls in (RuntimeError, NonFiniteLogits):
        K = object.__new__(k3_session.K3Session)
        K.pc = NS(store=object(), fence=boom(err_cls, 'spill dir gone'), live=NS(known=True), live_tokens=lambda: [1])
        check(raises(K.idle, err_cls) and K.pc.live.known == (err_cls is RuntimeError),
              'k3_session: an idle park that cannot run raises to the worker (its one report)' if err_cls is RuntimeError
              else 'k3_session: a terminal numerical failure still raises through the idle park, the state unknown')
    calls, died = [], []
    sess = NS(idle_s=0.01, idle=lambda: (calls.append(1), boom(RuntimeError, 'spill dir gone')())[1])
    with patched(_worker.threading, 'Thread', lambda **k: NS(start=lambda: None)):
        W = _worker.EngineWorker(sess, tokenizer=None)
    W._idle_due = True
    hook = __import__('threading').excepthook
    __import__('threading').excepthook = lambda a: died.append(a.exc_type)
    try:
        with contextlib.redirect_stderr(FullDisk()):
            t = __import__('threading').Thread(target=W._loop); t.start(); time.sleep(0.2); W.q.put(None); t.join(2)
    finally:
        __import__('threading').excepthook = hook
    check(calls == [1] and not died and not t.is_alive() and W.q.empty(),
          'worker: a failed idle park whose traceback cannot be written (OSError) does not end the engine loop')
    err = io.StringIO()
    import torch as _torch
    with patched(_torch.cuda, 'get_device_properties', boom(RuntimeError, 'no HIP')):
        with contextlib.redirect_stderr(err):
            got = k3_session.engine_pci(NS(devs=[0]))
        with contextlib.redirect_stderr(FullDisk()):
            quiet = k3_session.engine_pci(NS(devs=[0]))
    check(got is None and quiet is None and "PCI slots were not read (RuntimeError: no HIP)" in err.getvalue(),
          'k3_session: engine_pci without PCI slots says so once on stderr, and a stderr that cannot take it is ignored')
    from caminus.device import capacity
    err = io.StringIO()
    ph = NS(guard_mib=(1, 1), card_names=('XTX', 'XT'))
    with patched(capacity, 'guard_line_mib', boom(OSError, 'no sysfs')):
        with contextlib.redirect_stderr(err):
            k3_session.machine_cards(ph, NS(devs=[0, 1]))
        with contextlib.redirect_stderr(FullDisk()):
            k3_session.machine_cards(ph, NS(devs=[0, 1]))
    check(ph.card_names == ('XTX', 'XT') and 'card names and bandwidth were not read (OSError: no sysfs)' in err.getvalue(),
          'k3_session: machine_cards keeps the defaults and says so once on stderr')
else:
    print('SKIP serve worker / k3_session: numpy or torch is not installed')

print('RESULT PASS' if not FAILS else f'RESULT FAIL ({len(FAILS)})')
sys.exit(0 if not FAILS else 1)
