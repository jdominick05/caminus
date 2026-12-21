"""The broad exception catches that were silent and now narrow to the error they expect, or record what they keep
catching. Each case raises through one catch: the error it expects is handled as before, and an unexpected one now
surfaces (raised, or printed on the server's stderr). CPU only, fakes and a scratch directory; the serve / arch cases
need numpy and torch (CI installs them) and are skipped without them.

  python -I tests/test_catches.py --scratch DIR      RESULT PASS"""
import argparse
import ast
import contextlib
import importlib.util
import io
import os
import struct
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
    with open(bad, 'wb') as f:
        f.write(b'NOPE' + bytes(64))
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
for exc in (OSError, ImportError, ValueError, KeyError, TypeError, IndexError, struct.error):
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

closed = []
fl_close = NS(close=lambda: closed.append('flight'))
srv2 = NS(drain=lambda s: True, worker=None, stop=boom(OSError, 'socket'), flight=fl_close)
pc2 = NS(close=lambda: closed.append('pc'), last_park=None)
serve_cli.shutdown(srv2, NS(shutdown_park=lambda: 'unchanged'), pc2, drain_s=1, park_s=1, log=boom(OSError, 'broken pipe'))
check(closed == ['pc', 'flight'], 'serve cli: an OSError from shutdown logging does not skip pc.close() or flight.close()')

if HAVE_TORCH:
    from caminus.serve import worker as _worker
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
    sess = NS(idle_s=None, plan=boom(), abort=boom(RuntimeError, 'abort'), reset=boom(RuntimeError, 'device lost'))
    W = _worker.EngineWorker(sess, tokenizer=None)
    job = _worker.Job([1, 2, 3], None, 4)
    with contextlib.redirect_stderr(FullDisk()):
        W._run(job)
    tag, *rest = job.events.get_nowait()
    check(tag == 'error' and rest[0] == 'internal' and W.stats['resets'] == 1,
          'worker: a failed abort + failed reset with unwritable stderr (OSError) still completes and notifies the job')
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
    if importlib.util.find_spec('fcntl') is not None:
        from caminus.serve import k3_session
        for err_cls in (RuntimeError, NonFiniteLogits):
            K = object.__new__(k3_session.K3Session)
            K.pc = NS(store=object(), fence=boom(err_cls, 'spill dir gone'), live=NS(known=True), live_tokens=lambda: [1])
            check(raises(K.idle, err_cls) and K.pc.live.known == (err_cls is RuntimeError),
                  'k3_session: an idle park that cannot run raises to the worker (its one report)' if err_cls is RuntimeError
                  else 'k3_session: a terminal numerical failure still raises through the idle park, the state unknown')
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
        print('SKIP k3_session: POSIX fcntl is not available on this platform')
else:
    print('SKIP serve worker / k3_session: numpy or torch is not installed')

# ---- ratchet (#485): no new undocumented silent broad catches in python/caminus/ (outside _vendor/)
# Existing engine/prefill/decode cleanup sites kept untouched; any new silent broad catch must carry
# `# noqa: BLE001` (or `# silent:`) and stay at or below the frozen ceiling.
_FROZEN_SILENT_FILES = {
    'python/caminus/decode/dflash.py',
    'python/caminus/engine/flashnext.py',
    'python/caminus/engine/k3.py',
    'python/caminus/prefill/feed.py',
    'python/caminus/prefill/graph.py',
    'python/caminus/prefill/xchg.py',
}


def _is_broad(handler):
    if handler.type is None:
        return True
    if isinstance(handler.type, ast.Name) and handler.type.id in ('Exception', 'BaseException'):
        return True
    if isinstance(handler.type, ast.Tuple):
        return any(isinstance(e, ast.Name) and e.id in ('Exception', 'BaseException') for e in handler.type.elts)
    return False


def _is_silent(handler):
    if len(handler.body) != 1:
        return False
    s = handler.body[0]
    if isinstance(s, (ast.Pass, ast.Continue, ast.Break)):
        return True
    if isinstance(s, ast.Return):
        return s.value is None or isinstance(s.value, (ast.Constant, ast.Dict, ast.List, ast.Tuple))
    return False


silent_total, silent_bad = [], []
for d, ds, fs in os.walk(os.path.join(ROOT, 'python', 'caminus')):
    ds[:] = [x for x in ds if x not in ('_vendor', '__pycache__')]
    for f in sorted(fs):
        if not f.endswith('.py'):
            continue
        p = os.path.join(d, f)
        rel = os.path.relpath(p, ROOT).replace(os.sep, '/')
        src = open(p, encoding='utf-8').read()
        lines = src.splitlines()
        for node in ast.walk(ast.parse(src, filename=rel)):
            if isinstance(node, ast.ExceptHandler) and _is_broad(node) and _is_silent(node):
                line = lines[node.lineno - 1] if 0 < node.lineno <= len(lines) else ''
                silent_total.append(f'{rel}:{node.lineno}')
                if 'noqa: BLE001' not in line and '# silent:' not in line and rel not in _FROZEN_SILENT_FILES:
                    silent_bad.append(f'{rel}:{node.lineno}: {line.strip()}')

check(not silent_bad and len(silent_total) <= 12,
      f'ratchet: silent broad catches in python/caminus/ stay <= 12 ({len(silent_total)}) with zero untagged additions'
      + (f' (unexpected: {silent_bad})' if silent_bad else ''))

print('RESULT PASS' if not FAILS else f'RESULT FAIL ({len(FAILS)})')
sys.exit(0 if not FAILS else 1)
