"""`caminus serve`: the OpenAI / Anthropic server on the K3 engine (M7).

    caminus serve [--config FILE] [--model GGUF] [--drafter GGUF | --no-drafter] [--kv f16|q8]
        [--host 127.0.0.1] [--port 8092] [--max-ctx auto|N] [--chunk 2048] [--cache-dir ~/.cache/caminus/kv] [--no-disk-cache] [--cache-cap-gb N]
        [--log-dir DIR] [--no-stats] [--hw-root /] [--idle-park-s 28800] [--max-queue 16] [--model-alias k3-coder]
        [--drain-s 60] [--park-s 90] [--no-side-route]

(Installed, `caminus serve` runs itself under the package's guard (caminus/share/guard.sh) unless it already runs under one.
From a checkout: `python -I tools/caminus_serve.py ...` under tools/guard.sh, which puts the repo's python/ on sys.path;
tools/k3_serve.py is the mock launcher. Paths default through caminus.config: --model the Coder's first shard, --drafter the
DFlash GGUF, --cache-dir / --flight-dir under ~/.cache/caminus.) A config file (JSON, or TOML by its .toml suffix) gives the same keys with underscores (model, drafter, port,
max_ctx, cache_dir, ...); flags override it.

What a model is served with (its engine, prompt path, drafter, cards, max_ctx auto, model ids) is the architecture
registry's (caminus.arch, by the GGUF's architecture); this module reads it once per start (arch.of) and never branches on
the architecture itself.

Order: the process names itself `caminus` (before any thread starts: llm-top finds it by /proc comm), the HTTP surface comes
up answering 503 'Loading model' (llama-server's behaviour; /health too), then the engine is built in the serving order
(Arch.build; the Coder: FlashNextTP T = 4 at max_ctx with the DFlash features and the prefill counted in its VRAM check, the
DFlash drafter, the batched prefill), the prompt cache last (its VRAM tier is sized from the headroom left), and the server
switches to the K3Session. The model ids: the Coder's are template.MODEL_PROFILES (`k3-coder`: medium reasoning,
`k3-coder-nothink`: thinking off, `k3-coder-xhigh`, `k3-coder-low`); any other model answers to its own id
(arch.default_alias: the catalog's, e.g. `qwen3.6`, `arex-2`) and that id's -nothink. Every GPU process runs under
tools/guard.sh (CLAUDE.md); tests use --port 0, a scratch --cache-dir and a scratch --flight-dir.
The per-request log is the flight recorder (--flight-dir: one JSONL line per request); the old access log (--log-dir DIR, one
more JSONL row per request) is off by default (the lead's ruling of 11-05: two rows per request were redundant) and kept as an
option. Side-slot routing is on (K3Session / PromptCache.route: short requests unrelated to the conversation, such as harness
title calls, run in the prompt cache's side slot and never displace it); --no-side-route sends every request to the main slot.

Then (M7 ops): the hardware reader on the engine's own cards and the clock check (logged, in /caminus/status; read only).
Idle: the live conversation is parked in the background after --idle-park-s (8 h) without a request, when it gained >= 4096
positions since its last park. Shutdown (SIGTERM / SIGINT): stop accepting, cancel the running job at its next pass boundary,
wait for the engine thread (--drain-s), park the live conversation when it changed (--park-s), release the cache (shutdown())."""
import argparse
import json
import os
import sys
import threading
import time

from .. import arch as _arch
from .. import config as _config

# the model paths and cache directories from caminus.config (the environment, ~/.config/caminus/config.toml, then the XDG
# defaults: the files `caminus download` puts under the model directory, ~/.cache/caminus/{kv,flight})
DEFAULT_GGUF = _config.coder()
DEFAULT_DRAFTER = _config.dflash()
DEFAULTS = dict(model=DEFAULT_GGUF, drafter=DEFAULT_DRAFTER, no_drafter=False, draft=None, host='127.0.0.1',
                port=8092, max_ctx='auto', auto_cache_slots=4, chunk=2048, cache_dir=_config.kv_dir(), no_disk_cache=False, cache_cap_gb=None, cache_keep_per_root=None, kv_host=False,
                kv=None,
                log_dir='', no_stats=False, no_side_route=False, no_loop_guard=False,
                hw_root='' if sys.platform == 'win32' else '/', idle_park_s=28800.0, max_queue=16,
                model_alias='', ping=10.0, incremental_tool_args=False, drain_s=60.0, park_s=90.0,
                flight_dir=_config.flight_dir(), flight_cap_gb=10.0, cards=None, long_context=False,
                dflash_block_size=None)


def load_config(path):
    """the config file's keys (dashes or underscores) -> a dict of DEFAULTS' names; unknown keys refused"""
    if path.endswith('.toml'):
        import tomllib
        with open(path, 'rb') as f:
            cfg = tomllib.load(f)
    else:
        with open(path) as f:
            cfg = json.load(f)
    out = {}
    for k, v in cfg.items():
        k2 = k.replace('-', '_')
        if k2 not in DEFAULTS:
            raise SystemExit(f'caminus serve: unknown config key {k!r} in {path}')
        out[k2] = v
    return out


# the exit code after a terminal numerical failure (non-finite logits or a refused KV encoding), distinct from the guard's
# 99 / 98 (GPU faults, never restarted): caminus start reloads once on it
EXIT_BROKEN = 75


# defaults whose DEFAULTS value is None only so a mode can tell "not given" (kv: the long-context mode picks F16 or Q8_0
# rows itself when no --kv is given); the options surface shows what serve then uses outside such a mode
SHOWN_DEFAULTS = {'kv': 'f16'}


def options_json():
    """every option caminus serve accepts, for scripts and tooling: flag, dest, type (int / float /
    str / bool / ctx), the default caminus serve uses, the help text; read from the parser itself, so it never drifts"""
    out = []
    for act in parser()._actions:
        if not act.option_strings or act.dest == 'help':
            continue
        flag = max(act.option_strings, key=len)
        if act.nargs == 0:
            typ = 'bool'
        elif act.type is ctx_arg:
            typ = 'ctx'
        elif act.type in (int, float):
            typ = act.type.__name__
        else:
            typ = 'str'
        default = SHOWN_DEFAULTS.get(act.dest, DEFAULTS.get(act.dest))
        out.append(dict(flag=flag, dest=act.dest, type=typ, default=default, help=act.help or '',
                        choices=list(act.choices) if act.choices else None))
    return out


def ctx_arg(v):
    """--max-ctx: a positive int or 'auto'"""
    if str(v).strip().lower() == 'auto': return 'auto'
    n = int(v)
    if n < 1: raise argparse.ArgumentTypeError(f'max_ctx {v!r}: a positive int or auto')
    return n


def parser():
    ap = argparse.ArgumentParser(prog='caminus serve', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None, help='a JSON / TOML file with the options below (flags override it)')
    ap.add_argument("--model", help="the GGUF (default: caminus.config coder); its architecture picks how it is served "
                                    "(caminus.arch): the Coder (its first shard; two cards), a one-card model: qwen35moe "
                                    "(Qwen3.6-35B-A3B) / qwen35 (dense: AREX-2), or qwen3next (Qwen3-Coder-Next; two cards). "
                                    "The cards are picked from the host (caminus.device.host: the bigger card first for a "
                                    "two-card model, the smallest that fits for a one-card one); HIP_VISIBLE_DEVICES limits the choice")
    ap.add_argument('--cards', type=int, choices=(1, 2), help='the cards the model runs on (default: its own count; 2: the '
                    'dense own-code models swift-1.5 / thinkingcap and qwen3-30b-a3b on two cards, tensor parallel; one card stays '
                    'qwen3-30b-a3b\'s default)')
    ap.add_argument('--drafter', '--dflash', dest='drafter', help='the DFlash2 drafter GGUF or HF assistant directory '
                    '(default: caminus.config dflash; passing --dflash enables --draft dflash automatically on supported models)')
    ap.add_argument('--dflash-block-size', type=int, choices=(8, 16), default=None,
                    help='DFlash-2 draft block size for Muse-Glimmer (default: 8 for stochastic sampling; toggle 16)')
    ap.add_argument('--no-drafter', action='store_true', default=None, help='no DFlash drafter (plain decode)')
    ap.add_argument('--draft', choices=('off', 'mtp', 'dflash'), default=None, help='speculative decoding: off (plain '
                    'decode), dflash (the DFlash2 drafter: the Coder\'s sidecar, needs --drafter; swift-1.5 / thinkingcap / the '
                    'plain 27B: the 27B base\'s DFlash2 file, one card or two for swift-1.5 / thinkingcap), mtp (the model\'s '
                    'own MTP block, one or two cards; default: the model and card count\'s measured default when its file '
                    'is present and 32K still fits, else off)')
    ap.add_argument('--host')
    ap.add_argument('--port', type=int, help='0: any free port (printed)')
    ap.add_argument('--max-ctx', type=ctx_arg, help='the engine\'s KV positions, or auto (the default): the largest context '
                                                   'that fits the card(s) now with a working prompt cache (Arch.auto_max_ctx; the '
                                                   'Coder: 262,144)')
    ap.add_argument('--long-context', action='store_true', default=None,
                    help='the model\'s long-context mode. qwen3-30b-a3b: YaRN x4 (the model card\'s recipe), up to 131,072 '
                         'positions (one card: as far as the card holds, with Q8_0 KV rows where only they fit; two cards: '
                         '131,072 at F16); an explicit --max-ctx past 40,960 implies it. YaRN applies at every position, so '
                         'short texts can read slightly differently: the default stays the native 40,960. The Coder: an '
                         'explicit --max-ctx past 262,144 (its NTK mode). Other models refuse it')
    ap.add_argument('--auto-cache-slots', type=int, help='max_ctx auto: VRAM checkpoint slots the context must leave room for '
                                                         '(default 4; more: a smaller context, more cached restore points)')
    ap.add_argument('--chunk', type=int, help='the batched prefill\'s chunk (tokens)')
    ap.add_argument('--cache-dir', help='the prompt cache\'s disk tier (default ~/.cache/caminus/kv)')
    ap.add_argument('--no-disk-cache', action='store_true', default=None, help='no disk tier (VRAM checkpoints only)')
    ap.add_argument('--cache-cap-gb', type=float, help='the disk tier\'s size cap in GB over the whole cache folder, every model\'s '
                    'store included (default 64, also in the long-context mode; at most a quarter of the disk)')
    ap.add_argument('--cache-keep-per-root', type=int, help='park entries kept per conversation root, the most recently used '
                    '(default 3; 0 = no limit)')
    ap.add_argument('--kv', choices=('f16', 'q8'), default=None, help='the KV cache format: f16 (the default) or q8 (8-bit '
                    'Q8_0 rows: about half the memory per position; qwen3-30b-a3b on one card or two). Every other model keeps '
                    'its own cache (the dense 27B models F16, the Coder its own 8-bit rows) and refuses q8')
    ap.add_argument('--kv-host', action='store_true', default=None, help='the Coder: its attention KV cache in pinned host memory '
                                                                      '(both cards read it directly; frees VRAM; same results). A '
                                                                      '--max-ctx past the model\'s context_length implies it (the '
                                                                      'long-context mode: also NTK RoPE scaling; the disk tier stays on)')
    ap.add_argument('--log-dir', help="an access log: one more JSONL row per request in DIR (default '' = off: the flight "
                                      "recorder's line is the per-request log)")
    ap.add_argument('--no-side-route', action='store_true', default=None,
                    help='every request to the prompt cache\'s main slot (default: short requests unrelated to the conversation '
                         'go to its side slot: PromptCache.route)')
    ap.add_argument('--no-stats', action='store_true', default=None, help='the metrics hook off')
    ap.add_argument('--no-loop-guard', action='store_true', default=None,
                    help='allow sustained identical prose lines in answers (default: stop after eight; code and tool payloads excluded)')
    ap.add_argument('--hw-root', help="a sysfs root for the hardware readings (default '/': the engine's own cards, by PCI slot; "
                                      "'' = no hardware readings)")
    ap.add_argument('--idle-park-s', type=float, help='park the live conversation in the background after this many idle seconds '
                                                     '(default 28800: 8 hours; 0 = never); only when it gained >= 4096 positions '
                                                     'since its last park. A clean shutdown parks it too (--park-s)')
    ap.add_argument('--max-queue', type=int)
    ap.add_argument('--model-alias', help="the model id the server answers to (default '': the model's own: the catalog's for a "
                                          "catalog file, else its architecture's: k3-coder, qwen3.6, qwen3.5, qwen3-coder-next)")
    ap.add_argument('--ping', type=float)
    ap.add_argument('--incremental-tool-args', action='store_true', default=None)
    ap.add_argument('--flight-dir', help="the flight recorder: one JSONL line per request and replay bundles (default "
                                         "~/.cache/caminus/flight, 0700 / 0600; '' = off; tests: a scratch directory)")
    ap.add_argument('--flight-cap-gb', type=float, help='the flight directory\'s size cap (default 10 GB; the oldest bundles go first)')
    ap.add_argument('--drain-s', type=float, help='shutdown: seconds to wait for the running job to stop (default 60)')
    ap.add_argument('--park-s', type=float, help='shutdown: seconds the park of the live conversation may take (default 90; 0 = no park)')
    return ap


def parse(argv, *, fit=False):
    p = parser()
    if fit:
        p.prog = 'caminus fit'
        p.description = 'Report the largest context that fits using serving projections; CPU/sysfs only.'
        p.add_argument('--json', action='store_true', help='print the context and per-card memory projection as JSON')
    a = p.parse_args(argv)
    opt = dict(DEFAULTS)
    if a.config:
        opt.update(load_config(a.config))
    for k in DEFAULTS:
        v = getattr(a, k, None)
        if v is not None:
            opt[k] = v
    return opt


class LoadingSession:
    """the session the server holds while the engine loads (every route answers 503 then: nothing calls it)"""
    ntok, n_vocab, stats, wants_marks, drafter, idle_s = 1, 0, None, False, None, None

    def __init__(self, max_ctx, eos_ids=(248046, 248044)):
        self.max_ctx, self.eos_ids = max_ctx, tuple(eos_ids)

    def __getattr__(self, name):
        raise RuntimeError(f'the engine is loading ({name})')


def eos_ids_of(tok):
    """the ids that end a generation, from the model's own vocabulary: prefers tok.eos_ids when the tokenizer declares
    multiple stop ids (e.g. Muse-Glimmer's [200001, 200008] for <|end_of_text|> and <|eot|>), else falls back to
    (tok.eos_id, tok.special['<|endoftext|>']) (the Coder and Qwen3.6 / AREX-2: 248046, 248044; Qwen3-Coder-Next: 151645, 151643)."""
    multi = getattr(tok, 'eos_ids', None)
    if multi:
        return tuple(dict.fromkeys(int(i) for i in multi if i is not None and int(i) >= 0))
    return tuple(dict.fromkeys(i for i in (tok.eos_id, tok.special.get('<|endoftext|>')) if i is not None and i >= 0))


def build_engine(opt, stats, log=print):
    """the serving configuration in its order; returns (K3Session, parts dict)"""
    import torch
    from ..cache import prompt as PC
    from .k3_session import K3Session
    pl = opt.get('placement')
    if pl and torch.cuda.device_count() != len(pl['cards']):   # (HIP read HIP_VISIBLE_DEVICES before main() set it: the cards
        raise RuntimeError(f'caminus serve: HIP sees {torch.cuda.device_count()} devices, the placement chose {len(pl["cards"])} '
                           f'({", ".join(pl["names"])}): HIP started before the cards were chosen')   # would not be the ones chosen)
    t0 = time.time()
    A = _arch.ARCHS[opt['arch']] if opt.get('arch') else _arch.of(opt['model']).variant(opt.get('cards'))
    from ..errors import NumericalFailure
    try:
        m, pf, df, dr = A.build(opt, log)
        kv = _arch.kv_cache_of(A, m)
        if _arch.kv_q8_built(m) != _arch.kv_q8(opt):
            # (what this compares: an own Q8 build (kv_format_id in KV_Q8_FORMATS; an F16 engine that names its own
            # format is still F16) exactly when --kv q8, so a q8 request never serves an F16 engine and f16 never an
            # own-Q8 one. An entry without the choice (Arch.kv_fixed: the Coder and the paused GGUF
            # engines, their own q8_0 cache) passes with --kv f16, explicit or default, and is served with that cache; kv,
            # read from the engine, is what /props and the log line report)
            raise RuntimeError(f'caminus serve: --kv {opt.get("kv") or "f16"} built an engine with a {kv["format"]} KV cache')
        for d in m.devs: torch.cuda.synchronize(d)
        if callable(getattr(m, 'selfcheck', None)):
            # (fresh-state fixed tokens: non-finite logits or an invalid KV encoding must stop before a cache exists)
            m.selfcheck()
    except NumericalFailure as e:
        log(f'caminus serve: the startup self-check failed: {e}')
        raise SystemExit(EXIT_BROKEN)
    disk = not opt['no_disk_cache'] and sys.platform != 'win32'
    pc = PC.PromptCache(m, pf, dr, cache_dir=opt['cache_dir'] if disk else None, disk=disk,
                        cap_gb=float(opt['cache_cap_gb']) if opt.get('cache_cap_gb') else PC.DEFAULT_CAP_GB,
                        keep_per_root=(PC.DEFAULT_KEEP_PER_ROOT if opt.get('cache_keep_per_root') is None
                                       else int(opt['cache_keep_per_root'])))
    sess = K3Session(m, pf, dr, pc, stats=stats, idle_s=(float(opt['idle_park_s']) or None), side_route=not opt['no_side_route'],
                     eos_ids=opt.get('eos_ids') or (248046, 248044))
    log(f'caminus serve: engine built in {time.time() - t0:.1f} s: max_ctx {m.max_ctx} (usable {sess.max_ctx}), kv {kv["format"]}, qsa {m.qsa}, '
        f'drafter {"DFlash (device accept)" if dr is not None and getattr(dr, "kind", "dflash") == "dflash" else (f"{getattr(dr, "kind", "mtp")} (host accept)" if dr is not None else "none")}, '
        f'prefill chunk {pf.chunk} (T* {pf.crossover}), '
        f'cache {pc.n_slots} VRAM slots ({" / ".join(f"{v:.0f}" for v in pc.tier_mib)} MiB), disk {"on: " + pc.store.root if pc.store else "off"}, '
        f'side slot {pc.side_rows} positions (routing {"on" if sess.side_route else "off"})',
        flush=True)
    return sess, dict(m=m, df=df, dr=dr, pf=pf, pc=pc, kv=kv)


def recipe(opt, log=print):
    """Resolve model/card/drafter options identically for serving and a CPU fit query."""
    model_path = opt['model']
    has_model = bool(model_path) and (os.path.isfile(model_path) or _arch._is_hf_dir(model_path))
    if not has_model:
        raise ValueError(f'the model {opt["model"]} does not exist: run `caminus download` (or caminus pull NAME), '
                         f'set CAMINUS_CODER (or coder in {_config.config_path()}), or pass --model')
    A = _arch.of(opt['model'])
    why = _arch.paused(A)
    if why: raise ValueError(why)
    try:
        A = A.variant(opt.get('cards'))
    except ValueError as exc:
        raise ValueError(f'--cards {opt["cards"]}: {exc}') from None
    why = A.rope_refusal(opt['model'])          # (a file whose rope.scaling.* keys no engine applies: never served unscaled)
    if why: raise ValueError(why)
    # --kv (or a config file's kv): a format this model has no build for is refused here, before any placement (the
    # message names the model that takes it)
    A.kv_check(opt, who=_arch.default_alias(opt['model']))
    mode = A.long_mode(opt)                     # (the long-context mode, before placement: the projections read it)
    if mode: log(f'caminus serve: long-context mode ({mode})', flush=True)
    opt['arch'] = A.name
    draft = 'off' if opt.get('no_drafter') else opt.get('draft')
    defaulted = draft is None
    if draft is None and opt.get('drafter') and opt['drafter'] != DEFAULT_DRAFTER and 'dflash' in getattr(A, 'drafters', ()):
        draft, defaulted = 'dflash', False
    if draft is None:
        draft = A.default_draft(opt)
        if draft != 'off':
            log(f'caminus serve: --draft {draft} (the default for {A.name} on {A.cards} card(s); --draft off: plain decoding)',
                flush=True)
    why = A.draft_refusal(draft, opt['model'])   # (two-card drafting: only a decode module with a two-card verify object)
    if why: raise ValueError(why)
    own_dflash = draft == 'dflash' and A.drafter != 'dflash' and 'dflash' in getattr(A, 'drafters', ())
    if own_dflash:
        if opt['drafter'] == DEFAULT_DRAFTER:
            if A.name == 'muse_glimmer':
                cand = opt['model'].rstrip('/\\') + '-assistant'
                if _arch._is_hf_dir(cand):
                    opt['drafter'] = cand
            else:
                from .. import models as _models
                opt['drafter'] = os.path.join(_config.model_dir(), _models.local_rel(_models.BY_KEY['dflash2-27b']))
        has_drafter = bool(opt['drafter']) and (os.path.isfile(opt['drafter']) or _arch._is_hf_dir(opt['drafter']))
        if not has_drafter and defaulted:
            # (the default drafter's file is optional: without it the default is plain decoding, not a refusal)
            log(f'caminus serve: --draft off (the default drafter file {opt["drafter"]} is not here: caminus pull fetches it)',
                flush=True)
            draft, own_dflash = 'off', False
        elif not has_drafter:
            raise ValueError(f'the DFlash2 drafter {opt["drafter"]} does not exist (pass --drafter / --dflash)')
    elif draft == 'dflash' and A.drafter != 'dflash':
        raise ValueError(f'--draft dflash: no DFlash drafter for {A.name} (its drafter: {A.drafter or "none"})')
    if draft == 'mtp' and A.drafter != 'mtp':
        raise ValueError(f'--draft mtp: no MTP drafter for {A.name} in K3 yet (--draft off: plain decoding)')
    if draft == 'dflash' and not own_dflash:
        if not (opt['drafter'] and os.path.isfile(opt['drafter'])):
            raise ValueError(f'the DFlash GGUF {opt["drafter"]} does not exist: run `caminus download`, set CAMINUS_DFLASH '
                             f'(or dflash in {_config.config_path()}), or pass --drafter (--no-drafter: plain decoding)')
    elif draft != 'dflash' and opt['drafter'] != DEFAULT_DRAFTER and not opt['no_drafter'] and 'dflash' not in getattr(A, 'drafters', ()):
        log(f'caminus serve: --drafter not used: --draft {draft} (the DFlash file loads with --draft dflash)', flush=True)
    opt['draft'] = draft
    opt['draft_defaulted'] = defaulted
    if A.drafter == 'dflash': opt['no_drafter'] = draft == 'off'
    return A


def keep_default_draft(A, opt, place, log=print):
    """a default (not asked for) DFlash2 drafter of a dense 27B model, on one card or two, stays only when the cards still
    hold the context with it: the explicit --max-ctx, or MIN_CTX for auto (a smaller context would not take a harness's
    long requests). Otherwise the serve is plain, with the full context; --draft dflash asks for the drafter anyway. place(fits) raises
    host.PlacementError when no cards fit"""
    if not opt.get('draft_defaulted') or opt.get('draft') != 'dflash' or A.drafter == 'dflash':
        return
    c = ctx_arg(opt.get('max_ctx'))
    want = _arch.MIN_CTX if c == 'auto' else c
    from ..device import host as _host
    try:
        place(lambda cs: A.fits(dict(opt, max_ctx=want), cs))
    except _host.PlacementError:
        log(f'caminus serve: --draft off (with the default drafter fewer than {want} positions fit these cards; '
            f'--draft dflash runs it anyway' + (', with less context)' if getattr(A, 'cards', None) != 2 else ' if a --max-ctx below that fits)'), flush=True)
        opt['draft'] = 'off'
        return
    opt['draft_floor'] = want    # (the real placement and max_ctx auto keep this floor: Dense35.min_ctx)


def fit_report(argv):
    """Read-only companion to serve: same recipe and placement, no device initialization.

    max_ctx is per KV format, {'f16': N, 'q8': N}: each the largest context that fits with that cache, projected on its
    own through the whole route serve takes (the default drafter's keep, the placement, the room). An entry with no
    Q8 build (kv_formats; the report lists them) has q8 null; so does a format no cards hold. --kv never changes these
    figures: it selects the format serve would start with, so placement (cards), need_mib, room_mib and draft describe
    that one, and when no cards hold it the query fails (ok false, exit 1) with the other format's figure kept. A model
    with no Q8 build is refused --kv q8 here as serve refuses it (no figures). For an entry without the choice (the
    Coder, kv_fixed) f16 is the projection of the cache it always builds, and the report names that cache (kv_fixed:
    its label, null for every other entry), so a reader shows one figure for it, not an F16 one."""
    as_json = '--json' in argv
    opt = parse(argv, fit=True)
    from ..device import host

    def project(o):
        keep_default_draft(A, o, lambda fits: host.place(A.cards, fits=fits, split_of=A.split), log=lambda *a, **kw: None)
        placement = host.place(A.cards, fits=lambda cs: A.fits(o, cs), split_of=A.split, explain=lambda g: A.need_text(o, g))
        plan = A.context_fit(o, placement['cards'])
        if o['max_ctx'] != 'auto' and o['max_ctx'] > plan.native_ctx:
            raise ValueError(f'fit currently reports native context only (at most {plan.native_ctx} positions)')
        return plan, placement

    max_ctx = dict(f16=None, q8=None)
    failed = dict(ok=False, max_ctx=max_ctx)
    try:
        A = recipe(opt, log=lambda *a, **kw: None)
        kv = 'q8' if _arch.kv_q8(opt) else 'f16'
        failed.update(kv=kv, kv_formats=list(A.kv_formats), kv_fixed=A.kv_fixed)   # (every refusal past the recipe names them)
        opt['max_ctx'] = ctx_arg(opt['max_ctx'])
        if opt.get('rope') == 'yarn' and opt.get('kv') is None:   # (the long-context mode picks the format itself: serve's)
            try:
                kv = getattr(project(dict(opt))[0], 'kv', kv)
            except host.PlacementError:
                pass
            opt['kv'] = kv; failed['kv'] = kv
        if opt.get('kv_host'):
            raise ValueError('fit currently reports native device-memory context; host KV requires a separate host-memory projection')
        base = dict(opt)                         # (before the selected pass's drafter keep changes draft)
        got = {}
        for f in sorted(A.kv_formats, key=lambda f: f != kv):    # (the selected format first: its errors come first)
            try:
                got[f] = project(opt if f == kv else dict(base, kv=f))
            except host.PlacementError as exc:
                got[f] = exc                     # (no cards for this format: its figure stays null)
        for f, r in got.items():
            if not isinstance(r, Exception): max_ctx[f] = r[0].maximum()
        if isinstance(got[kv], Exception): raise got[kv]
        plan, placement = got[kv]
        report = plan.report()
        report.update(ok=True, arch=A.name, draft=opt['draft'], cards=[c['pci'] for c in placement['cards']],
                      kv=kv, kv_formats=list(A.kv_formats), kv_fixed=A.kv_fixed, max_ctx=max_ctx)
    except (ValueError, OSError, ImportError, KeyError, TypeError, NotImplementedError, argparse.ArgumentTypeError, host.PlacementError) as exc:
        if not isinstance(exc, host.PlacementError): max_ctx.update(f16=None, q8=None)   # (only a placement refusal keeps the other format's figure)
        if as_json: print(json.dumps(dict(failed, error=str(exc))))
        else:
            other = [f'{f.upper()}: {n} positions fit (--kv {f})' for f, n in max_ctx.items() if n is not None]
            print(f'caminus fit: {exc}' + ''.join(f'; {o}' for o in other), file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(report))
    else:
        maximum, q8 = max_ctx[kv], max_ctx['q8']
        cache = f' with its own {A.kv_fixed} cache' if A.kv_fixed else f' with the {kv.upper()} cache'   # (an entry without the choice)
        print(f'caminus fit: {maximum if maximum is not None else "no"} positions fit{cache} '
              f'(native {report["native_ctx"]}; drafter {report["draft"]}; {len(report["cards"])} card(s))'
              + (f'; Q8: {q8 if q8 is not None else "none fits"}' if kv == 'f16' and 'q8' in A.kv_formats else ''))
    return 0


def _win32_hip_exit(rc):
    """On Windows ROCm 7.2, amdhip64_7.dll deadlocks inside ExitProcess DLL unload once HIP/torch has been initialized.
    Flush stdio and terminate via os._exit(rc) after clean server shutdown so VRAM is released and exit never hangs."""
    if sys.platform == 'win32' and ('torch' in sys.modules or 'caminus.device.hip' in sys.modules):
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except OSError:
                pass
        os._exit(int(rc))
    return rc


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if '--options-json' in argv:                 # (machine-readable options list: nothing is loaded, no GPU)
        import json
        print(json.dumps(options_json()))
        return 0
    opt = parse(argv)
    from ..device.torchcheck import absent, prepare_runtime
    prepare_runtime()                           # tools/caminus_serve.py also enters here directly under an outer guard
    msg = absent('caminus serve')             # (no torch import here: set_process_name below runs before any thread starts; the
                                              # console command checks the build itself before the guard, caminus.device.hip at its first call)
    if msg:
        print(msg, file=sys.stderr)
        return 2
    try:
        A = recipe(opt)
    except ValueError as exc:
        print(f'caminus serve: {exc}', file=sys.stderr)
        return 2
    from ..device import kernels as _kernels
    kmsg = _kernels.refusal('caminus serve')
    if kmsg:
        print(kmsg, file=sys.stderr)
        return 2
    # the cards, chosen before the GPU runtime starts (D-292; caminus.device.host): by PCI address, the bigger card first for a
    # two-card model; HIP_VISIBLE_DEVICES, when given, limits the choice and is rewritten into the engine's order
    if sys.platform != 'win32':
        from ..device import host as _host
        keep_default_draft(A, opt, lambda fits: _host.place(A.cards, fits=fits, split_of=A.split))
        try:
            pl = _host.place(A.cards, fits=lambda cs: A.fits(opt, cs), split_of=A.split, explain=lambda g: A.need_text(opt, g))
            pl_extra = A.placement_extra(opt, pl['cards'])   # (decided once here; build reads it back: the drafter's card)
        except (_host.PlacementError, ValueError) as e:     # (ValueError: a refusal raised while fitting, e.g. no MTP block)
            print(f'caminus serve: {e}', file=sys.stderr)
            return 2
        os.environ['HIP_VISIBLE_DEVICES'] = pl['hip_visible']
        opt['placement'] = dict(cards=[c['pci'] for c in pl['cards']], names=[c['label'] for c in pl['cards']], split=pl['split'],
                                **pl_extra)
        print(f"caminus serve: cards {pl['note']} (HIP_VISIBLE_DEVICES={pl['hip_visible']})"
              + (f", drafter on card {opt['placement']['draft_card']}" if 'draft_card' in opt['placement'] else ''), flush=True)
    else:
        opt['hw_root'] = ''
    from .server import K3Server, set_process_name
    if sys.platform != 'win32':
        set_process_name('caminus')                  # on the main thread, before any thread starts
    from .hw import HwReader
    from .stats import EngineStats
    srv = None
    try:
        tok = A.load_tokenizer(opt['model'])
        # the ids that end a generation, from the model's own vocabulary: its eos (<|im_end|>) and <|endoftext|> (the Coder and
        # Qwen3.6 / AREX-2: 248046, 248044; Qwen3-Coder-Next's 151,936-token vocabulary: 151645, 151643)
        opt['eos_ids'] = eos_ids_of(tok)
        opt['max_ctx'] = ctx_arg(opt['max_ctx'])     # (a config file's value too)
        if opt['max_ctx'] == 'auto':                 # the default: as big a context as the card(s) hold (user, 11-07)
            opt['max_ctx'] = A.auto_max_ctx(opt)
        long_note = A.long_context(opt)              # (an explicit --max-ctx past the model's context_length: the long-context mode)
        if long_note: print(f'caminus serve: {long_note}', flush=True)
        opt['model_alias'] = opt['model_alias'] or _arch.default_alias(opt['model'])
        A.set_ids(opt['model_alias'], tok)
        # a request's defaults: the catalog's recommended sampling for this file's model, then the GGUF's general.sampling.*,
        # then the built-in ones (a request's own fields still win)
        from .sampler import model_defaults
        sampling, sampling_nothink, max_output = model_defaults(
            opt['model'],
            getattr(tok.vocab, 'meta', None),
        )
        for label, sp in (('', sampling), (' without thinking', sampling_nothink)):
            if sp is not None:
                print(f'caminus serve: sampling defaults{label} temperature {sp.temperature:g}, top_p {sp.top_p:g}, top_k '
                      f'{sp.top_k}, min_p {sp.min_p:g}, presence {sp.presence_penalty:g}, repeat {sp.repeat_penalty:g}'
                      + (f'; recommended output up to {max_output:,} tokens' if max_output and not label else ''), flush=True)
        stats = EngineStats(enabled=not opt['no_stats'], physics=A.physics(0))
        hw = None
        flight = None
        if opt['flight_dir']:
            from .flight import FlightRecorder
            flight = FlightRecorder(opt['flight_dir'], cap_gb=float(opt['flight_cap_gb']))
        srv = K3Server(LoadingSession(_arch.usable_ctx(opt['max_ctx'], A.T), eos_ids=opt['eos_ids']), tok, host=opt['host'], port=int(opt['port']),
                       log_dir=opt['log_dir'] or None, ping_interval=float(opt['ping']), max_queue=int(opt['max_queue']),
                       incremental_tool_args=bool(opt['incremental_tool_args']), model_path=opt['model'], hw=hw, stats=stats,
                       proc_name=None if sys.platform == 'win32' else 'caminus',
                       loading=True, model_alias=opt['model_alias'], flight=flight, loop_guard=not opt['no_loop_guard'],
                       kv_cache={'type': opt.get('kv') or 'f16', 'format': None},   # (the built engine's below: kv_cache_of)
                       sampling=sampling, sampling_nothink=sampling_nothink, max_output=max_output,
                       parser_format=A.parser_format)
        srv.start(background=True)
        print(f'caminus serve: http://{opt["host"]}:{srv.port} (loading)  pid={os.getpid()}', flush=True)
        from ..device import kernels
        print(f'caminus serve: {kernels.describe()}', flush=True)
        sess, parts = build_engine(opt, stats)
    except SystemExit as e:
        if srv is not None:
            srv.stop()
        if sys.platform == 'win32' and ('torch' in sys.modules or 'caminus.device.hip' in sys.modules):
            code = e.code
            if isinstance(code, int):
                rc = code
            elif code is None:
                rc = 0
            else:
                print(code, file=sys.stderr, flush=True)
                rc = 1
            _win32_hip_exit(rc)
        raise
    except BaseException:
        if srv is not None:
            srv.stop()
        if sys.platform == 'win32' and ('torch' in sys.modules or 'caminus.device.hip' in sys.modules):
            import traceback
            traceback.print_exc()
            _win32_hip_exit(1)
        raise
    srv.set_session(sess, sess.drafter)
    srv.kv_cache = parts['kv']                   # (/props caminus.kv_cache, /caminus/status server.kv_cache: what the engine holds)
    if opt['hw_root']:
        # the hardware reader on the engine's own cards (by PCI slot, engine order), its 1 Hz sampler thread (VRAM, power,
        # clocks, energy by phase, KFD evictions, page migrations); then the clock check (read only)
        from .k3_session import engine_pci
        hw = HwReader(root=opt['hw_root'], cards=engine_pci(parts['m']), names=tuple(stats.physics.card_names), phase=lambda: stats.phase,
                      on_host=stats.host_sample)
        srv.hw = hw
        hw.start(srv.hw_interval)
        chk = hw.clock_check()
    else:
        from .hw import clock_check
        chk = clock_check([])
    srv.clock_check = chk
    print(f'caminus serve: {chk["summary"]}', flush=True)
    for c in chk['cards']:
        print(f"caminus serve: clock {c['name']} ({c['pci']}): level {c['perf_level']}, runtime PM {c['runtime_pm']} / "
              f"{c['runtime_status']}, sclk {c['sclk_mhz']} MHz{'' if c['ok'] else ': ' + '; '.join(c['notes'])}", flush=True)
    srv.set_loading(False)
    print(f'caminus serve: ready on http://{opt["host"]}:{srv.port}  max_ctx={sess.max_ctx}', flush=True)
    stop = threading.Event()
    srv.worker.on_broken = lambda why: stop.set()   # (terminal numerical state: exit EXIT_BROKEN; the launcher reloads once)
    try:
        import signal
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        if hasattr(signal, 'SIGBREAK'):
            signal.signal(signal.SIGBREAK, lambda *_: stop.set())
    except (ValueError, OSError):
        pass
    wait_s = 0.5 if sys.platform == 'win32' else 3600
    try:
        while not stop.wait(wait_s):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        shutdown(srv, sess, parts['pc'], drain_s=float(opt['drain_s']), park_s=float(opt['park_s']))
    if srv.worker.broken:
        print(f'caminus serve: exiting {EXIT_BROKEN} (engine broken: {srv.worker.broken})', flush=True)
        return _win32_hip_exit(EXIT_BROKEN)
    return _win32_hip_exit(0)


def shutdown(srv, sess, pc, drain_s=60.0, park_s=90.0, log=print):
    """a clean shutdown (SIGTERM / SIGINT), each part bounded: the HTTP server stops accepting and the
    running job is cancelled at its next pass (or prefill chunk) boundary, the engine thread exits (at most drain_s); then
    the live conversation is parked when it changed since its last park (K3Session.shutdown_park, at most park_s: a 262K
    conversation writes ~7 GiB in a few seconds; past the bound the process exits anyway and the next start reaps the
    temp file); then the cache's spill files are dropped and its directory released (pc.close). Returns the park's result"""
    def say(msg):
        try:
            log(msg, flush=True)
        except OSError:
            pass                                 # (a broken stderr/stdout never skips stop/close during shutdown)

    t0 = time.time()
    res = None
    try:
        ok = srv.drain(drain_s)
    except Exception as e:                       # noqa: BLE001 - shutting down
        ok = False
        say(f'caminus serve: shutdown: drain failed: {type(e).__name__}: {e}')
    if not ok:
        say(f'caminus serve: shutdown: the engine thread did not stop within {drain_s:.0f} s: no park (the state is not known)')
    elif getattr(getattr(srv, 'worker', None), 'broken', None):
        say('caminus serve: shutdown: the engine is broken (terminal numerical failure): no park (its state must not reach the disk cache)')
    elif park_s > 0:
        box = {}

        def run():
            try: box['r'] = sess.shutdown_park()
            except Exception as e:               # noqa: BLE001
                box['e'] = e
        t = threading.Thread(target=run, name='caminus-shutdown-park', daemon=True)
        tp = time.time(); t.start(); t.join(park_s)
        if t.is_alive():
            say(f'caminus serve: shutdown: the park did not finish within {park_s:.0f} s: exiting without it')
            return None
        res = box.get('r')
        if 'e' in box:
            say(f'caminus serve: shutdown: park failed: {type(box["e"]).__name__}: {box["e"]}')
        else:
            lp = getattr(pc, 'last_park', None) or {}
            say(f'caminus serve: shutdown: park {res!r} in {time.time() - tp:.2f} s'
                + (f' ({lp.get("bytes", 0) / 2**30:.2f} GiB)' if res not in (None, 'unchanged') else '')
                + (f'; {pc.park_error}' if res is None and getattr(pc, 'park_error', None) else ''))
    try:
        srv.stop()
    except Exception as e:                       # noqa: BLE001 - shutting down: logged, the rest still runs
        say(f'caminus serve: shutdown: stopping the HTTP server failed: {type(e).__name__}: {e}')
    try:
        pc.close()
    except Exception as e:                       # noqa: BLE001 - shutting down: logged, the rest still runs
        say(f'caminus serve: shutdown: closing the cache failed: {type(e).__name__}: {e}')
    fl = getattr(srv, 'flight', None)
    if fl is not None:
        try:
            fl.close()
        except Exception as e:                   # noqa: BLE001 - shutting down: logged, the rest still runs
            say(f'caminus serve: shutdown: closing the flight recorder failed: {type(e).__name__}: {e}')
    say(f'caminus serve: stopped in {time.time() - t0:.2f} s')
    return res


if __name__ == '__main__':
    sys.exit(main())
