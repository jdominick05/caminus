# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jdominick05
"""Measure a proposal: a `proposed` SIM record becomes two arms, and the runs close it.

Issue #341, step 3. The post-goal reflection writes what tool, rule or prompt change would have made a goal faster or
more reliable, as a SIM record with status `proposed`. This turns one into an experiment and appends what the lab
showed, so the record's prediction is judged by runs instead of by argument:

  base  the tree as it runs now
  arm   the same tree with the proposal applied: `--config` / `--env` overrides, or another `--arm-checkout`

Both arms run through `lab.py run` itself, so there is one run path, one results file and one verdict
(`report.compare`: an arm is better only if it is better across the board). The record then gets the outcome with
`sim.observe`, carrying the per-brain numbers the verdict rests on; `observed_by` names `emberlab`, the predictor's
own brain stays named in `brain`.

What runs is the owner's decision, not this command's default. The plan (suite, arms, brains, number of runs, which
brains bill) is printed first, and nothing starts until `--approve-paid` for a brain billed through the owner's relay
(a `anthropic:` or `openai+relay:` brain; the tool A/B brain is Haiku there), and `--unsafe-local` for a real model
on the local host. `--dry-run` stops after the plan.

  python -I tools/emberlab/lab.py propose --sim-home HOME --record ID --suite basic \\
      --brain anthropic:PORT#MODEL --repeats 3 --config '{"sim": false}'

The record says *what* to change and the command line says *how*, because a proposal in words is not a switch. A
proposal about code names `--arm-checkout DIR`: `base` runs this checkout and `arm` runs DIR, so DIR should be this
tree plus the change, and the diff between the two arms is then only that change.
"""
from pathlib import Path
from types import SimpleNamespace
import fcntl
import json
import os
import sqlite3
import sys
import time
import urllib.parse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import brains as brains_mod     # noqa: E402
import hosts as hosts_mod       # noqa: E402
import report as report_mod     # noqa: E402
import runner                   # noqa: E402

RESIDENT = Path(runner.REPO) / 'python'


def _config(home):
    """The home's own `config.json` as a dict; a missing file is {}, a malformed one is a refusal.

    A top level that is not an object (`"sim"`, `42`, a list) is malformed by the same rule as bad JSON: returning
    it made `_rt` fail with `AttributeError` on `cfg.get` instead of the refusal this docstring promises.
    """
    try:
        cfg = json.loads((Path(home) / 'config.json').read_text())
    except FileNotFoundError:
        return {}
    except ValueError as e:
        raise SystemExit(f'{home}/config.json is not JSON ({e}): the SIM switch cannot be read')
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise SystemExit(f'{home}/config.json is a {type(cfg).__name__}, not an object: '
                         'the SIM switch cannot be read')
    return cfg


def _rt(store, observer=None):
    """A runtime-shaped object for the SIM module: it needs a store, a home and the session's config, not a model.

    The home's switch is carried so the SIM switch a resident honours is the switch this command honours: a home
    with `sim: false` refuses an observation instead of accepting one its own `/sim` would not (#385 review P2).
    `observer` names who appends: **emberlab**, the lab's own name in `observed_by`, since the resident's brain is
    not the one reading the runs. The config handed to the SIM module is built from `sim` alone when observing:
    `sim.brain` reads `provider`/`provider_kind`/`effort` from it, and the home's own brain belongs elsewhere in
    the record (`brain`), not in who observed it (#385 review P2).
    """
    home = store.home
    cfg = _config(home)
    if observer:
        cfg = dict(provider='emberlab', model=observer, sim=cfg.get('sim', True))
    return SimpleNamespace(store=store, home=home, config=cfg)


class _Read:
    """A session's `agent.sqlite3` opened read-only: no mkdir, no schema, no journal-mode change, no lock file.

    `Store(home)` creates the home, its tables and its journal mode before the first query, and a command that
    only reads a record must not do any of that to a live resident's database: `--dry-run` promises to create
    nothing, and even a real run reads the record before it knows it will write (#385 review P2).

    A WAL database with no connection open has no `-wal`/`-shm`: a live writer holds both for as long as it is
    attached, so their absence says nobody is attached and the file alone is the whole state. Then `immutable=1`
    reads it without a lock or a sidecar. With a writer attached, `mode=ro` joins the existing sidecars instead;
    that reader never writes either, so the only cost is that it may wait for the writer's lock.
    """
    def __init__(self, path):
        self.home = path.parent
        attached = path.with_name(path.name + '-wal').exists() or path.with_name(path.name + '-shm').exists()
        uri = f'{path.as_uri()}?{"mode=ro" if attached else "immutable=1"}'
        self.db = sqlite3.connect(uri, uri=True, timeout=10, isolation_level=None)
        self.db.row_factory = sqlite3.Row

    def close(self):
        self.db.close()


def _open(home, write=True, observer=None):
    """The session's store, and the resident's SIM module from this lab's own tree (one log format, one writer).

    `write=False` opens the database read-only, and a home with no `agent.sqlite3` is refused rather than created:
    a read is a read (#385 review P2).
    """
    if str(RESIDENT) not in sys.path:
        sys.path.insert(0, str(RESIDENT))
    from caminus.ember.resident import sim
    from caminus.ember.resident.store import Store
    path = Path(home).expanduser().resolve() / 'agent.sqlite3'
    if write:
        store = Store(path.parent)
    elif path.is_file():
        store = _Read(path)
    else:
        raise SystemExit(f'no session store at {path}: `propose` reads a resident\'s SIM log and does not create a '
                         'home (check --sim-home)')
    try:
        rt = _rt(store, observer)
    except BaseException:
        store.close()
        raise
    return sim, store, rt


def load_record(home, rid):
    """One record's newest version from a session's home, or None; the store is opened read-only.

    A store that cannot be read (locked by a live writer past the busy timeout, not a database, a file the user
    cannot open) is refused as this module refuses everything else: one `SystemExit` naming the path and the reason,
    not a traceback from a command that has already said it only reads (#385 review P2). `sim._get` catches
    `OperationalError` on its first query and falls back to `_load`, which re-runs the same query unguarded, so the
    failure can surface from either query and both are wrapped here, around the one call that reads.
    """
    try:
        sim, store, rt = _open(home, write=False)
    except sqlite3.Error as e:
        raise SystemExit(f'the SIM store in {Path(home).expanduser().resolve()} could not be read ({e}): nothing was '
                         f'changed')
    try:
        try:
            return sim._get(rt, rid)
        except sqlite3.Error as e:
            raise SystemExit(f'the SIM store in {Path(home).expanduser().resolve()} could not be read ({e}): nothing '
                             f'was changed (a live writer holds its lock past the busy timeout, or the file is not a '
                             f'database)')
    finally:
        store.close()


def resolve_goal(home, prefix, own):
    """The one full goal id `prefix` names, or a SystemExit naming why it names none or several.

    A short id is a prefix, as `say --goal` resolves one (`Store.resolve`), but the comparison has to end between
    full ids: `rec.goal.startswith(arg)` accepted `--goal abcd` for a record in `abcd1234…` while another goal
    `abcd9999…` matched it too, so the flag named two goals and the command said ok (#498 review, rev-muse P2-1).
    The store's goals are the authority; the record's own goal counts even when the log holds no row for it (a
    record whose home had its goals table trimmed), since that is the id `sim.observe` falls back to.
    """
    if prefix == own:
        return own
    try:
        sim, store, rt = _open(home, write=False)
    except sqlite3.Error as e:
        raise SystemExit(f'the SIM store in {Path(home).expanduser().resolve()} could not be read ({e}): nothing was '
                         f'changed')
    try:
        exact = store.db.execute('SELECT id FROM goals WHERE id=?', (prefix,)).fetchone()
        if exact:
            return exact['id']
        # a literal prefix, not a LIKE pattern: `_` and `%` are wildcards there, so `--goal a_zz` matched
        # `abzz1111…` and - with one hit - resolved to a goal it does not name (#498 review, rev-muse P2)
        # every match is read, not the first three: `LIMIT 3` made the refusal below say "matches a, b, c"
        # for a prefix seven goals answered, and the caller deciding how much more of the id to type needs
        # the count (#498 review, rev-muse P2 follow-up). A goals table is one session's queue, so the
        # match set is small; the message names six and says how many more.
        found = [r['id'] for r in store.db.execute(
            'SELECT id FROM goals WHERE substr(id, 1, length(?)) = ? ORDER BY id', (prefix, prefix))]
    finally:
        store.close()
    if own.startswith(prefix) and own not in found:
        found.append(own)
    if len(found) == 1:
        return found[0]
    if not found:
        raise SystemExit(f'unknown goal {prefix}: --goal must name the goal the record lives in, so nothing was run')
    shown = sorted(found)[:6]
    more = f' and {len(found) - 6} more' if len(found) > 6 else ''
    raise SystemExit(f'ambiguous goal {prefix} matches {len(found)} goals ({", ".join(shown)}{more}): pass more of '
                     f'the id, or drop --goal to record the observation where the prediction lives')


def write_observation(home, rid, observed, eval_context='', prediction_error='', goal=None):
    """Append the outcome to the record the arms measured: one new version, status 'observed'.

    It goes through `sim.tool`, the one path a resident's `/sim` takes, so the lab cannot append where the resident
    would refuse: the `sim: false` switch that stops an A/B arm from reading the shared lessons stops this write
    too, rather than a home with the log off accepting an observation its own tool would reject (#385 review P2).

    The "a closed record stays closed" rule is the resident's own, and it already holds across the race: `observe`
    reads the newest version and appends in one `_atomic` transaction (`BEGIN IMMEDIATE`), and `_record` refuses a
    version of an already-observed record. So a resident that closes the record while the arms run is not raced
    over; what the command owes is to report that refusal as one, not as a traceback (#385 review P2).
    """
    sim, store, rt = _open(home, observer='emberlab')
    try:
        try:
            rec = sim.tool(rt, goal, dict(action='observe', id=rid, observed=observed,
                                          eval_context=eval_context, prediction_error=prediction_error))
            return rec['record']
        except ValueError as e:
            # the record was closed (or removed) between the plan and the runs: say which, and leave it as it is
            raise SystemExit(f'the runs are kept but the record is not closed: {e}')
    finally:
        store.close()


def arms_from_proposal(prop, base_checkout=None, arm_checkout=None):
    """Two arms from one record: `base` runs now, `arm` has the proposal applied.

    The defaults are independent: `--base-checkout X` alone means "X is the baseline, the arm is this checkout", as
    `--arm-checkout`'s own help says. Both arms used to fall back to `base_path`, so `--base-checkout X` with no
    `--arm-checkout` ran the proposal against X in both arms: the plan still printed two identical paths and every
    guard passed, and `sim.observe` recorded a verdict about a tree the proposal was never applied to (#385 review
    P2). `checkout` is therefore only the one path when the two names resolve to the same directory.
    """
    base_path = base_checkout or runner.REPO
    arm_path = arm_checkout or runner.REPO
    if Path(arm_path).expanduser().resolve() != Path(base_path).expanduser().resolve():
        return [runner.Arm('base', base_path, prop.get('base_config'), prop.get('base_env')),
                runner.Arm('arm', arm_path, prop.get('config'), prop.get('env'))]
    checkout = arm_path
    base = runner.Arm('base', checkout, prop.get('base_config'), prop.get('base_env'))
    arm = runner.Arm('arm', checkout, prop.get('config'), prop.get('env'))
    if base.config == arm.config and base.env == arm.env:
        raise ValueError('the proposal changes neither config nor env, and no --arm-checkout names the change: two '
                         'identical arms measure nothing')
    return [base, arm]


ARM_KEYS = ('checkout', 'commit', 'dirty', 'tree_sha', 'config', 'env')
PLAN_KEYS = ('suite', 'suite_sha', 'brains', 'only', 'repeats', 'approvals')
APPROVAL_FLAGS = ('--approve-paid', '--unsafe-local')
# The subset of APPROVAL_FLAGS that `lab.py run`'s own parser carries (`add_run_args`). `--approve-paid` unlocks
# `propose`, which runs first and holds the folder; a folder it claimed is already approved, so `run` has no such
# flag and needs none. A resume line or a plan comparison that named it was a command `run` rejects with
# `unrecognized arguments`, and a paid folder could then never be resumed (#498, my own read of the P1 fix; a
# harness check pins this tuple against `run`'s parser so a flag added there without a line here fails the suite).
RUN_APPROVALS = ('--unsafe-local',)


def run_approvals(flags):
    """The approval flags a `run` command can carry: the ones its own parser has.

    A folder `propose` claimed records every flag it was given, `--approve-paid` included, but `run` has no such
    flag: a resume that named it, or a comparison that expected it, refused every paid folder with
    `unrecognized arguments` or `plan: approvals was ...` (#498, my own read of the P1 fix).
    """
    got = [f for f in flags or () if f in RUN_APPROVALS]
    return got or None


def approvals_granted(a):
    """The approval flags this command line actually carries, as given, or None when it carries none.

    The flag that unlocked a run is part of what a folder records: a log that names none of them hid the permission a
    run held (the review asked for plan.json/the record to name it). None, not [], when nothing was granted: a folder
    written before approvals were recorded has no such key, and a run that grants nothing must still resume it.

    A flag that is not on the command line is read with getattr, so a namespace built by hand (`lab.py run`, a test)
    does not have to add every name.
    """
    got = [f for f in APPROVAL_FLAGS if getattr(a, f[2:].replace('-', '_'), False)]
    return got or None


def arms_spec(arms, plan=None):
    """What a folder records as its identity: each arm as `Arm.describe` writes it, and the plan that reads the rows.

    The commit and the dirty flag belong to the identity, not just the path: a run id is task.brain.arm.rN and
    carries no record id, and `lab.py run` skips every id already in results.jsonl, so a checkout that moved (a
    commit, a rebase) would close a new record with the previous rows (#385 review: reproduced by committing
    between two runs into one folder).

    The suite, brains, `--only`, repeats and the approval flags granted belong to it for the same reason: one folder
    holds one experiment. A first run that errored partway leaves its rows, and a rerun with another `--brain` (or
    another suite or task set) would pass the arms check and close its record with numbers this command never chose
    (#385 review P1). The approvals are the same kind of fact: a folder filled under `--unsafe-local` was allowed to
    do what a later command without it was not, and resuming must not silently drop that (#385 review P2).
    """
    return dict(arms={x.name: x.describe() for x in arms},
                plan=None if plan is None else {k: plan.get(k) for k in PLAN_KEYS})


def run_plan(suite, brains, repeats, only, approvals):
    """The plan half of a folder's identity, read from the run's own arguments.

    `cmd_propose` and `cmd_run` both build it here: the suite's name and content digest, the brains' labels, the task
    keys, the repeats and the approval flags. `run` compares its own with the folder's before it runs, so a hand-started
    resume cannot measure a suite the folder never claimed, and the two commands cannot disagree about which fields
    identify a plan (#498 review, Codex P1).
    """
    return dict(suite=suite['name'], suite_sha=runner.suite_sha(suite),
                brains=sorted(b.label() for b in brains), only=sorted(only), repeats=repeats, approvals=approvals)


def _is_spec(v):
    """Whether `v` is the shape `arms_spec` writes: `{"arms": {name: {...}}, "plan": {...}}`, or `null` plan.

    `arms_spec(arms)` with no plan writes `"plan": null` (a folder claimed from arms alone), so a bare `dict` check
    would refuse a file this command wrote itself.
    """
    return (isinstance(v, dict) and isinstance(v.get('arms'), dict)
            and (v.get('plan') is None or isinstance(v.get('plan'), dict))
            and all(isinstance(x, dict) for x in v['arms'].values()))


def folder_spec(arms_file, reading='read'):
    """`arms_file` as an `arms_spec`, or a SystemExit naming the file when it is not one.

    Everything that reads a folder's identity (`claim_folder`, `arms_drift`) goes through this: a bare arm map, a
    half-written file or a sheet of something else is refused with the path, instead of reaching `arms_mismatch`
    and failing on a missing key. `reading` fills the message without a third copy of the sentence (#385 review).
    """
    try:
        value = json.loads(Path(arms_file).read_text())
    except OSError as e:
        raise SystemExit(f'the folder record {arms_file} cannot be {reading} ({type(e).__name__}: {e})')
    except ValueError as e:
        raise SystemExit(f'{arms_file} is not JSON and was not written by this command ({e}): use a fresh --out '
                         f'(or fix or remove the file)')
    if not _is_spec(value):
        raise SystemExit(f'{arms_file} is not an arms.json this command wrote (it needs an arms map and its plan): '
                         f'use a fresh --out (or fix or remove the file)')
    return value


def arm_drift(prior, spec):
    """Why the arms already in a folder are not this run's, or '' when they are.

    Both sides are an `arms_spec`: `{"arms": {...}, "plan": {...}}`, which `claim_folder` has already checked the
    folder's file for. `config` and `env` differ by digest, never by value: `--env` carries a relay key or a home
    path, and this refusal is printed and read by the owner (#385 review P1).
    """
    pa, sa = prior['arms'], spec['arms']
    for name in sorted(set(pa) | set(sa)):
        if not isinstance(pa.get(name), dict) or name not in sa:
            return (f'arm {name}: the folder holds {runner.digest(pa.get(name))[:12] if pa.get(name) is not None else "nothing"}, '
                    f'this run adds it')
        for k in ARM_KEYS:
            was, now = pa[name].get(k), sa[name].get(k)
            if was == now:
                continue
            if k in ARM_CONTENT:
                return (f'arm {name}: {k} was {runner.digest(was or {})[:12]}, this run is '
                        f'{runner.digest(now or {})[:12]}')
            return f'arm {name}: {k} was {was!r}, this run is {now!r}'
    return ''


def _plan_drift(prior, spec, keys):
    pp, sp = prior['plan'] or {}, spec['plan'] or {}
    for k in keys:
        if pp.get(k) != sp.get(k):
            return f'plan: {k} was {pp.get(k)!r}, this run is {sp.get(k)!r}'
    return ''


def arms_mismatch(prior, spec):
    """Why the runs already in a folder are not this experiment's, or '' when they are.

    Every plan key must match: `claim_folder` asks this of a command claiming a folder, which writes the whole plan
    itself, so a differing key is always a different experiment.
    """
    return arm_drift(prior, spec) or _plan_drift(prior, spec, PLAN_KEYS)


def recorded_drift(prior, spec):
    """Why a hand-started `run` is not the experiment a folder recorded, or '' when it is.

    `run` compares before it runs (Codex P1, #498): a suite edited in place keeps its name and task keys while the
    digest moves, and the run would then write rows the folder never chose. A plan key whose recorded value is `None`
    was not recorded, so it cannot disagree: a folder `propose` claimed records every key, and a hand-made arms.json
    that names only a suite and a task set stays resumable by a run that agrees with those two (it was before this
    check). The one exception is `approvals`, whose recorded `None` is a fact ("no flag was granted"): a run that
    grants one is a different experiment and is refused.
    """
    pp, sp = prior['plan'] or {}, spec['plan'] or {}
    # `approvals` is compared as `run` can carry it: a folder `propose` claimed with `--approve-paid` records it, but
    # `run` has no such flag, and comparing the raw lists refused every paid folder (#498, my own read of the P1 fix)
    pp, sp = dict(pp, approvals=run_approvals(pp.get('approvals'))), \
        dict(sp, approvals=run_approvals(sp.get('approvals')))
    keys = [k for k in PLAN_KEYS if pp.get(k) is not None]
    if 'approvals' not in keys and sp.get('approvals') is not None:
        keys.append('approvals')
    return arm_drift(prior, spec) or _plan_drift(prior, spec, keys)


ARM_CONTENT = ('config', 'env')
RUN_OWNS = ('arms', 'out')       # the run fields `cmd_propose` computes; see cmd_propose


def arms_drift(arms, spec, arms_file=None):
    """What an arm says now that differs from the identity the folder recorded, or ''.

    `arms.json` (and `plan.json` beside it) names the commit, the tree digest and the config/env each arm held when
    the command claimed the folder. The runs then take minutes to hours, and an arm checkout is usually a dirty
    tree: committing, rebasing or editing it while the A/B runs measures other bytes than the folder names, and the
    record would close on a mix of both - permanent, since an observed record is append-only. Read the same values
    again and compare them with the folder's own record, not with the in-memory `Arm`: the folder is what a reader
    trusts (#385 review P1). The suite gets the same re-read; this is the arms' half.

    `config` and `env` belong to the identity too (`ARM_KEYS`, which `arms_mismatch` enforces at claim time), and
    the runs read them from `arms_file` - `lab.py run --arms arms.json` - not from the in-memory arms, so that file
    is re-read here and must still say what the folder claimed. A file that is gone or unreadable is a refusal, not
    a pass: the identity cannot be confirmed from an absent record. Values are compared whole, and a refusal prints
    digests, never the env's values (#385 review P1).
    """
    recorded = spec['arms']
    live = recorded
    if arms_file is not None:
        try:
            live = folder_spec(arms_file, 'read back')['arms']
        except SystemExit as e:
            return str(e)
        except (OSError, ValueError) as e:
            return f'the folder record {arms_file} cannot be read back ({type(e).__name__}: {e})'
    for arm in arms:
        was = recorded.get(arm.name) if isinstance(recorded.get(arm.name), dict) else {}
        now = runner.checkout_state(arm.checkout)
        # `dirty` is part of the claimed identity (`ARM_KEYS`), so it is compared with the same re-read: a tree that
        # was dirty when the folder was claimed and is clean (or the reverse) now is not the tree the rows name,
        # even when the commit and the content digest happen to agree (#385 review P2)
        for k in ('commit', 'dirty', 'tree_sha'):
            if now[k] != was.get(k):
                return (f'arm {arm.name}: {k} was {str(was.get(k))[:12]!r} when the folder was claimed and is '
                        f'{str(now[k])[:12]!r} now ({arm.checkout})')
        # what the runs are actually told: the file the command claims, when there is one; the in-memory arm
        # otherwise (a caller that hands `arms_drift` no file is asking about the checkout alone)
        said = live.get(arm.name) if isinstance(live.get(arm.name), dict) else None
        if arms_file is not None and said is None:
            return f'arm {arm.name}: the folder record {arms_file} no longer names it'
        for k in ARM_CONTENT:
            now_v = said.get(k) if said is not None else getattr(arm, k)
            if (now_v or {}) != (was.get(k) or {}):
                where = f'{arms_file}' if said is not None else 'the arms this command holds'
                return (f'arm {arm.name}: {k} was {runner.digest(was.get(k) or {})[:12]} when the folder was '
                        f'claimed and is {runner.digest(now_v or {})[:12]} now ({where})')
    return ''


def provenance_refusal(out, arms_file):
    """Why `out` already holds results this command did not write, or '' when it is fresh or its own.

    `lab.py run` skips every run id already in results.jsonl, and a run id is task.brain.arm.rN: it names no
    experiment, no suite digest and no provenance. So an `--out` left by an earlier run (a `lab.py run`, or a
    `propose` that lost its arms.json) answers `0 to do` here, and `cmd_propose` then reads that earlier experiment's
    rows, prints its verdict and closes *this* record with it — permanently, since an observed record is append-only
    (Codex P1, #385).

    `arms.json` is the folder's provenance: only a folder that carries one can be compared, and `claim_folder`
    refuses a different one. A folder without it but with results, a plan or per-run records is not this
    experiment's, and adopting it is the bug: refuse, and name the files so the owner can look before choosing.
    An empty folder, or one holding only this command's own `arms.json`, is not refused (the old behaviour).
    """
    if arms_file.exists():
        return ''                     # claim_folder compares it with this spec
    found = [p.name for p in (out / 'results.jsonl', out / 'plan.json') if p.exists()]
    if not found and (out / 'runs').is_dir() and any((out / 'runs').iterdir()):
        found.append('runs/')
    if not found:
        return ''
    return (f'{out} already holds an experiment without arms.json ({", ".join(found)}), so its run ids would be '
            'skipped and its rows read as this experiment\'s: use a fresh --out (or remove those files if they are '
            'not wanted)')


def _write_spec(path, spec, exclusive=False):
    """Write `spec` to `path` as `0600` JSON, or raise the `OSError` that stopped it.

    One writer for both the temporary and the fallback create. `O_CREAT`'s mode is filtered by the umask, so the
    `fchmod` is what makes the file `0600`; the data is fsynced so the fallback's name never holds a partial write
    after a crash. `exclusive` makes the create `O_EXCL`: the fallback's job is to learn whether another command
    made the name first (`FileExistsError`), not to overwrite it.
    """
    flags = os.O_CREAT | os.O_WRONLY | (os.O_EXCL if exclusive else os.O_TRUNC)
    fd = os.open(str(path), flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, 'w') as f:
            fd = -1
            f.write(json.dumps(spec, indent=1))
            f.flush()
            os.fsync(f.fileno())
    finally:
        if fd >= 0:
            os.close(fd)


def claim_folder(arms_file, spec):
    """Make `arms_file` this experiment's, or say why the folder already holds another.

    The create is exclusive (`O_CREAT|O_EXCL`): two `propose` commands starting at once into one `--out` would both
    read the same absent file and both write it, last writer wins, and the shared `results.jsonl` would then hold
    both experiments' rows by id — the reuse bug the plan check closes for the sequential case (#385 review P2).
    An existing file is only read, never rewritten: the folder's identity is written once.

    The create is `os.link` of a fully written temporary file in the same folder: `O_CREAT|O_EXCL` made the name
    first and filled it after, so a second `propose` starting in that window read an empty or half-written file and
    was told 'is not JSON' - a message about the wrong thing (#385 review). A hard link either fails because the
    name exists or makes the whole file appear at once, and it fails the same way on every filesystem this runs on.

    A filesystem that cannot hard-link (overlay, CIFS, some network mounts: EPERM/ENOSYS/EOPNOTSUPP) falls back to
    an exclusive create of the name and the whole spec written inside it: refusing there would make `propose`
    unusable in those folders, and the only cost is that a loser of a concurrent race can see the file before it is
    whole. A create that fails for any other reason is a refusal naming both errors, not a traceback (#385 review P2).

    The file is `0600` from the moment it has a name: it repeats each arm's `env`, which is how an arm gets a relay
    key, and a `0644` file let every other account on the machine read it (#385 review P1). `_write_spec` sets the
    mode before it writes a byte, and the hard link keeps it.
    """
    tmp = arms_file.with_name('.%s.%d.tmp' % (arms_file.name, os.getpid()))
    try:
        _write_spec(tmp, spec)
    except OSError as e:
        # a folder this account cannot write in at all (read-only, no permission) is a refusal naming it, not a
        # traceback after the plan printed (#385 review P2)
        return f'{arms_file} cannot be written ({type(e).__name__}: {e}): use a fresh --out on a folder you can write'
    try:
        os.link(str(tmp), str(arms_file))
        return ''
    except FileExistsError:
        pass
    except OSError as e:
        try:
            _write_spec(arms_file, spec, exclusive=True)
        except FileExistsError:
            pass
        except OSError as e2:
            return (f'{arms_file} cannot be created exclusively (hard link: {e}; create: {e2}): use a fresh --out '
                    'on a local filesystem')
        else:
            return ''
    finally:
        try:
            tmp.unlink()
        except OSError:
            # the temp file is a detail of the claim: a folder that refuses the unlink must not mask the answer
            # the caller asked for (a claim, or the reason it is not one) behind its own traceback (#498 review, P2)
            pass
    # this command writes the file whole or not at all, so a file that is not JSON was made by something else.
    # One race is ours, though: on a filesystem without hard links the fallback creates the name first and
    # writes the spec into it, and a loser of that race can read the name while it is still empty. Give the
    # winner a moment before saying the file is not ours (#385 review P2).
    for _ in range(8):
        try:
            return arms_mismatch(folder_spec(arms_file), spec)
        except SystemExit as e:
            why = str(e)
            time.sleep(0.05)
    return why


def claim_lock(arms_file, holder='propose'):
    """The folder's exclusive lock, held from the claim until the observation is written; or the refusal, and -1.

    `claim_folder` makes a *second identical* command compare equal, and each `lab.py run` reads its `done` set
    once, so both commands ran every id: each run's `host.fresh` rmtrees the folder the other command's same-id
    run is using, and the owner is billed twice for one experiment (#385 review P2). An advisory `flock` on
    `arms.json` turns the second command into a refusal instead: the file exists once the folder is claimed and
    is never rewritten, so the lock stays on the folder's identity for as long as the first command holds it.

    `holder` names the command in the refusal (a hand-started `run` reaches the same lock, so the sentence has to
    say which one holds it). The lock covers both commands that can reuse a folder: `propose` from the claim to
    the observation, and `lab.py run --arms <a folder's arms.json>` for the run's whole process, since a run started
    by hand has the same `host.fresh` over the same ids (#498 review, rev-muse P2-2).

    `LOCK_NB` is the point: waiting would put a second run behind the first and still bill it. A filesystem
    without advisory locks fails the `flock` call, which is a refusal too, naming it.
    """
    try:
        fd = os.open(str(arms_file), os.O_RDONLY)
    except OSError as e:
        return -1, f'{arms_file} cannot be opened to lock it ({e}): use a fresh --out'
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        os.close(fd)
        return -1, (f'{arms_file} is locked by another `{holder}` ({e.strerror or e}): one command owns a folder '
                    'until its record closes, so let it finish (or use a fresh --out)')
    return fd, ''


def is_folder_identity(path):
    """Whether `--arms FILE` is a folder `propose` claimed rather than a hand-written arm map.

    Only a claimed folder holds run folders a `propose` may be using, so only its file is worth locking; a
    hand-written map has no `arms` key and two runs may share it as before (#498 review, rev-muse P2-2).
    """
    try:
        return _is_spec(json.loads(Path(path).read_text()))
    except (OSError, ValueError):
        return False


# the config keys that choose *which* brain runs: an arm is built from one `--brain` spec, but `runner.execute`
# merges `{**brain.config(), **arm.config}` into the run's config.json, so a `--config` carrying any of these selects a
# different (or a second) model than the one the plan named (#385 review, Opus P1)
_BRAIN_KEYS = ('model', 'endpoint', 'provider', 'provider_kind', 'api', 'relay', 'api_key_env', 'advisor',
               'fallback', 'fallbacks', 'providers', 'compaction_model', 'judge_model', 'eyes')
# the keys whose block names a *second* model with an endpoint of its own: `eyes` bills every image a non-vision
# brain reads (advisor.Eyes), the advisor answers to a person, and a fallback names another brain (#498 review,
# rev-muse P1)
_SECOND_BLOCKS = ('eyes', 'advisor', 'fallback')
# the keys that name a second brain this config cannot put an endpoint to: `relay` marks the primary as the owner's
# key relay, `compaction_model` names a model whose provider only the catalog knows, and `fallbacks` is Anthropic's
# server-side fallback in the same call. None of them can be shown free, so they bill (#498 review, rev-muse P2)
_SECOND_OPAQUE = ('relay', 'compaction_model', 'fallbacks')
_LOOPBACK = ('127.0.0.1', 'localhost', '::1')
_OPENCODE = ('opencode-go',)     # catalog.OPENCODE: a relay on loopback that bills all the same


def _second_config(cfg, key):
    """The config of the second brain `cfg[key]` names when this can see its endpoint, else None.

    `eyes` names a *provider* and a model (`advisor.Eyes.cfg`: the provider's `endpoint` from this config's
    `providers` table); `advisor` and `fallback` carry their own `endpoint`. None means "no endpoint this config
    shows", which bills: the run's `config.json` is the home's config merged with this one, so a block that names
    none here may still reach a paid one from the home (#498 review, rev-muse P2).
    """
    raw = cfg.get(key)
    if not (isinstance(raw, dict) and raw.get('model')):
        return None                     # a block naming no model is the resident's own "off", but at call time it
                                        # is still `cfg[key]` truthy, so the caller billing it is the cautious read
    if key == 'eyes':
        spec = (cfg.get('providers') or {}).get(raw.get('provider'))
        if not (isinstance(spec, dict) and spec.get('endpoint')):
            return None                 # a provider this config does not describe: the home may describe it
        return dict(endpoint=spec['endpoint'], relay=bool(spec.get('relay')),
                    provider_kind=spec.get('kind'))
    if raw.get('endpoint'):
        return {k: raw[k] for k in ('endpoint', 'relay', 'provider_kind') if k in raw}
    return None


def _second(cfg):
    """Whether `cfg` names a second model that bills, by the same `_remote` rule as the brain that answers.

    These keys are about a *different* model than `endpoint` describes, so they are classified on their own
    endpoint rather than on the primary's, whichever branch `_remote` would otherwise take. They used to decide
    "billed" for every one of them, whatever endpoint it named, so an `eyes` block on a free local provider asked
    for `--approve-paid` for a run that spends nothing and eroded the gate's signal (#498 review, rev-muse P2).
    A block whose endpoint this config cannot see stays billed, for the reason `_second_config` gives.

    `judge_model` is read by value: only `'advisor'` moves the judge onto the advisor (`judge.py:325`); any
    other value keeps it on the agent's own model, so a scripted or local judge stays free.
    """
    for key in _SECOND_BLOCKS:
        if not cfg.get(key):
            continue                    # absent, or null/false: the resident's own "off"
        own = _second_config(cfg, key)
        if own is None or _remote(own):
            return True
    if any(cfg.get(k) for k in _SECOND_OPAQUE):
        return True
    if cfg.get('judge_model') == 'advisor':
        own = _second_config(cfg, 'advisor')
        return own is None or _remote(own)
    return False


_UNREAD = object()
_PORTS = _UNREAD


def relay_ports():
    """The ports on this machine a key relay listens on (or would, by default), per `caminus ember relay`; None if
    this install cannot say.

    The relay billing lives behind `caminus ember relay status`/`installed`, which reads the owner's systemd units:
    the lab asks that module rather than keeping its own list of ports. Its imports (`http.server`, `ssl`, the
    catalog) are the standard library and this checkout.

    Read on first use, not at import: a checkout or deployment without the resident package (`python/`) made
    `import proposal` - and therefore `lab.py --help`, `run` and `propose` - die with a traceback before any gate
    ran (#498 review, rev-muse P1). A module this cannot import, or that raises on import, answers None, and
    `_remote` reads that as "a loopback endpoint may be the relay: bill it", the cautious direction: a port wrongly
    called free is a run that bills with no approval, and the gate exists to ask, not to allow.

    Memoised: an answer read once per process is the one the plan and the runs were classified with.
    """
    global _PORTS
    if _PORTS is not _UNREAD:
        return _PORTS
    _PORTS = None                       # the cautious answer while (or if) the import fails
    if str(RESIDENT) not in sys.path:
        sys.path.insert(0, str(RESIDENT))
    try:
        from caminus.ember import relay
        ports = {v['port'] for v in relay.PROVIDERS.values()}
        for provider in relay.PROVIDERS:
            try:
                unit = relay.installed(provider)
            except (OSError, KeyError, ValueError):
                unit = None
            if unit and unit.get('port'):
                ports.add(int(unit['port']))
    except (ImportError, OSError, AttributeError, KeyError, ValueError, TypeError):
        return None
    _PORTS = frozenset(ports)
    return _PORTS


def _endpoint_port(endpoint):
    """The port a URL reaches: the one it names, or the scheme's default (80/443); None if neither is known.

    A URL that names no port reaches the scheme's default port, and a relay may listen there: `_remote` must see
    that port to bill it. Returning None for it made `(_endpoint_port(...) or -1) in ports` false, so
    `http://127.0.0.1/v1` to a relay on 80 was classified free (#498 review, rev-muse P2).
    """
    try:
        parts = urllib.parse.urlsplit(endpoint.rstrip('/'))
        return parts.port or {'http': 80, 'https': 443}.get(parts.scheme)
    except ValueError:
        return None


def _remote(cfg):
    """Whether the brain the merged config `cfg` describes bills, by the resident's own rule (`model.is_remote`).

    `model.is_remote` answers the question the resident already answers in `runtime`/`brain`: an endpoint off this
    machine, one carrying `relay: true`, or an OpenCode plan (whose relay listens on loopback with or without
    `--relay`). One rule, so the gate here and the resident cannot disagree (#498 review P2-1). A config that names
    no endpoint is not a brain this call can judge (`is_remote` would read `None` as off-machine), so the second-
    brain keys answer for it, as they did before.

    The one thing the resident's rule cannot see is that a loopback port is *the owner's key relay*: the relay adds
    the key and bills, and it serves any local client, so `openai:http://127.0.0.1:8766/...` bills with no `relay`
    key at all. `relay_ports()` is the relay's own list of those ports, or `None` when this install cannot read
    it, which this call bills (#498 review P2-2, then P1: the read is on use, not at import).
    """
    endpoint = cfg.get('endpoint')
    # a second brain decides "billed" on both branches: `_merged` gives every `openai:` brain an endpoint of its
    # own, so a loopback-brain run that also named `eyes` or `judge_model: advisor` used to pass free (#498 review,
    # rev-muse P1s)
    if _second(cfg):
        return True
    if not (isinstance(endpoint, str) and endpoint):
        # no endpoint at all: an OpenCode plan still bills (its relay listens on loopback), and a config naming no
        # model is free, which is why `model.is_remote`'s answer for it is not copied here
        return cfg.get('provider_kind') in _OPENCODE
    try:
        if str(RESIDENT) not in sys.path:
            sys.path.insert(0, str(RESIDENT))
        from caminus.ember.resident import model as model_mod
    except ImportError:
        # a checkout without the resident package: keep the conservative half of the rule rather than calling
        # everything free
        model_mod = None
    if model_mod is not None:
        try:
            paid = model_mod.is_remote(cfg)
        except Exception:            # a config it cannot read (bad URL, a key of the wrong type) is not a free run
            return True              # (#498 review, rev-muse P2: the plan printed, then the gate raised)
    else:
        try:
            host = urllib.parse.urlsplit(endpoint.rstrip('/')).hostname
        except ValueError:
            return True                      # not a URL this can read: assume the cautious answer
        paid = host not in _LOOPBACK or bool(cfg.get('relay')) or cfg.get('provider_kind') in _OPENCODE
    if not paid:
        try:
            host = urllib.parse.urlsplit(endpoint.rstrip('/')).hostname
        except ValueError:
            return True                      # not a URL this can read: assume the cautious answer
        if host in _LOOPBACK:
            ports = relay_ports()
            # an install whose relay this cannot read (None) may have a relay on that port: bill it, the cautious
            # answer (#498 review, rev-muse P1)
            if ports is None or (_endpoint_port(endpoint) or -1) in ports:
                return True                  # a loopback port is (or may be) the owner's key relay: it bills
    return paid


def _merged(brain, cfg):
    """The config a run of `brain` gets when the arm's `cfg` is merged over it.

    `runner.execute` writes `{**brain.config(), **arm.config}` over the `init` config, and `init` was given the
    brain's own `--endpoint`, so the run reaches the brain's address unless the arm's config names another
    (#498 review P2-1).
    """
    out = dict(getattr(brain, 'config', dict)() or {}, **(cfg or {}))
    if getattr(brain, 'url', None) and 'endpoint' not in (cfg or {}):
        out['endpoint'] = brain.url
    return out


class Carried:
    """A brain a `--config` selects, classified the way `brains.Brain.real`/`.paid` classify a `--brain` spec."""

    def __init__(self, source, keys, real, paid):
        self.source, self.keys, self.real, self.paid = source, list(keys), real, paid

    def label(self):
        return f'{self.source} ({", ".join(self.keys)})'


def classify(brains, arms):
    """Mark each `--brain` billed when the config its runs get would bill: `brains.Brain.paid`, from one rule.

    `runner.execute` starts a run with `{**brain.config(), **arm.config}` merged over the `init` config, so the brain
    that answers has the *brain's* endpoint and whichever model/provider keys the arm's config added. `OpenAI.paid`
    was `relay` and nothing else, so `openai:https://remote/v1#m` billed directly with the gate asking nothing, and a
    loopback `openai:` brain whose `--config` names an OpenCode plan billed with the gate calling it free (#498
    review P2-1, P2-2). Counting the arm's config here means `--approve-paid` is asked exactly when a run bills.
    """
    for b in brains:
        own = str(getattr(b, 'url', '') or '').rstrip('/')
        for arm in arms:
            named = str((arm.config or {}).get('endpoint') or '').rstrip('/')
            if named and named != own:
                continue       # the arm's config sends this run to another endpoint: `carried_brains` reports it
            if _remote(_merged(b, arm.config)):
                b.paid = True
                break
        else:
            b.paid = getattr(b, 'paid', False) or False
    return brains


def carried_brains(*named, brains=()):
    """Brains a config override selects, classified like a `--brain` spec; each `named` is (label, dict).

    `runner.execute` merges the arm's config over the brain's into the run's config.json (`:264`), and the resident
    reads `model`, `endpoint`, `api`, `relay`, `advisor` and `fallbacks` from there, so `--config '{"endpoint":
    "http://127.0.0.1:PORT", "relay": true}'` beside `--brain scripted:solve` started a real, billed model on the
    local host while the plan printed "approvals: none" (#385 review, Opus P1). The gate and the plan classify these
    now, and both gates apply: a config carrying a real brain makes the host `agent` (or needs `--unsafe-local`), and
    one carrying a billed brain needs `--approve-paid`.

    `brains` are the `--brain` spec's brains: the config is merged over the one it would run with, because the run
    reaches the brain's own endpoint (`init --endpoint`) wherever the config names none, and a loopback endpoint is
    billed when it is the owner's relay port (#498 review P2-1, P2-2). A label's own config is compared against
    every brain, since `runner.execute` gives each run the same arm config.

    An `--env` cannot select a brain: the resident reads `api_key_env` from config and looks that name up in its
    environment (`model.is_remote`/`Model._key`), so a value there only feeds the brain the config or `init` already
    chose. It is skipped here rather than guessed at - and its keys are still named in the plan.
    """
    out = []
    for label, cfg in named:
        if not isinstance(cfg, dict) or not cfg:
            continue
        # the key selects a brain only when it carries one: `{"fallback": []}` beside `--brain scripted:solve` named
        # a "real model" the config never chose, and forced `--unsafe-local` for nothing (#465 review P2)
        keys = [k for k in _BRAIN_KEYS if cfg.get(k)]
        if keys:
            paid = any(_remote(_merged(b, cfg)) for b in brains) if brains else _remote(cfg)
            out.append(Carried(label, keys, True, paid))
    return out


def approval_missing(a, brains, carried=()):
    """What the owner still has to allow before this run starts: the plan alone never starts one.

    The local-host rule is `hosts.local_refusal`, the same function `lab.py run` calls: a second copy of the rule here
    answered the same command line differently (#385 review), so both commands call it and neither can drift. A flag
    that is not on the command line is read with getattr, so a caller building the namespace by hand (a test,
    `lab.py run`) does not have to add it.

    `carried` is what `carried_brains` found in `--config`: a plan that named only `--brain` answered for a brain the
    run would not use (#385 review, Opus P1).
    """
    mixed = list(brains) + list(carried)
    paid = [b.label() for b in mixed if getattr(b, 'paid', False)]
    missing = []
    if paid and not getattr(a, 'approve_paid', False):
        missing.append("--approve-paid (billed through the owner's relay: " + ', '.join(paid) + ')')
    why = hosts_mod.local_refusal(a.host, mixed, unsafe_local=getattr(a, 'unsafe_local', False))
    if why:
        real = [b.label() for b in mixed if getattr(b, 'real', False)]
        missing.append('--unsafe-local (a real model runs as you on the local host: ' + ', '.join(real) + ')')
    return missing


def arm_mechanism(prop, arms):
    """What makes the two arms differ: `--arm-checkout`, or the config/env override that carries the proposal.

    The plan prints the arms' paths and configs, but not which flag produced the difference, so a second observer
    auditing the plan against `arms.json` had to infer it (#385 review P2).
    """
    if len(arms) == 2 and Path(arms[0].checkout) != Path(arms[1].checkout):
        return f'--arm-checkout (base runs {arms[0].checkout}, arm runs {arms[1].checkout})'
    named = [f'--{k.replace("_", "-")}' for k in ('config', 'env', 'base_config', 'base_env')
             if isinstance(prop.get(k), dict)]
    return ', '.join(named) or '(none: the two arms are identical)'


def suite_line(suite, tasks, repeats, suite_digest=None):
    """The plan's `- suite:` line: name, tasks, repeats and (when known) the content digest.

    The digest is printed because the name is not the content: a suite edited in place keeps its name and task keys,
    so a reader of a plan from an earlier version cannot tell it apart without the digest (#385 review P1).
    """
    line = f"- suite: {suite['name']} ({tasks} tasks), {repeats} repeat(s)"
    return line + (f", content {suite_digest[:12]}" if suite_digest else '')


def plan_md(prop, suite, brains, arms, repeats, out, tasks, host=None, timeout=None, unlocked='', approvals=None,
            suite_digest=None, carried=()):
    """The plan the owner reads before anything runs, and the one thing that names everything that will run.

    The host decides where a real model runs (as the user, or on the agent account) and the timeout is how long one
    goal may take, so a plan without them did not name everything (#385 review). `host` is the resolved kind
    (`hosts.kind`), not the flag: `--host local` and a real brain with no flag resolve to the same place. The
    approval flags are printed as given, so a plan names the permission a run holds rather than just that it holds
    one (#385 review P2).
    """
    paid = [b.label() for b in list(brains) + list(carried) if getattr(b, 'paid', False)]
    real = [b.label() for b in list(brains) + list(carried) if getattr(b, 'real', False)]
    unresolved = [b.label() for b in brains if b.label().startswith('?@')]
    runs = len(arms) * len(brains) * tasks * max(1, repeats)
    host = host or hosts_mod.kind(None, list(brains) + list(carried))
    timeout = suite.get('timeout', 1500) if timeout is None else timeout
    lines = [f"proposal {prop['id']} · {prop.get('problem_group') or 'unclassified'}", '',
             f"- change: {(prop.get('change') or '').strip()[:400]}",
             f"- predicted: {(prop.get('predicted') or '').strip()[:400]}",
             suite_line(suite, tasks, repeats, suite_digest),
             f"- host: {host}" + (' (a real model runs as you here: ' + unlocked + ')'
                                    if host == 'local' and real and unlocked else
                                    ' (a real model would run as you here: needs --unsafe-local)'
                                    if host == 'local' and real else ''),
             f"- timeout: {timeout}s per goal",
             '- approvals: ' + (', '.join(approvals) if approvals else
                                'none (a model is still selected by --config: see below)'
                                if any(c.real or c.paid for c in carried) else
                                'none (billed: see below)' if paid else
                                'none (nothing billed, no real model runs as you)'),
             f"- brains: {', '.join(b.label() for b in brains)}"
             + (' (?@ is asked for its model when the run starts: a dry run asks no endpoint)' if unresolved else ''),
             f"- arms: {', '.join(a.name + ' @ ' + str(a.checkout) + ' ' + a.commit for a in arms)}",
             f"- difference: {arm_mechanism(prop, arms)}",
             f"- runs: {runs} in {out}"]
    if carried:
        # the keys, never an env or `api` value: a plan that named only `--brain` left the brain the config selects
        # out of its own account of what bills and what runs as the owner (#385 review, Opus P1)
        lines.append('- config selects: ' + '; '.join(c.label() for c in carried) +
                     (' (real model' if any(c.real for c in carried) else '')
                     + ('; billed' if any(c.paid for c in carried) else '')
                     + (')' if any(c.real or c.paid for c in carried) else ''))
    lines += [
             '- verdict: an arm is better only if it is better across the board (report.compare)']
    if paid:
        lines.append(f"- **billed through the owner's relay: {', '.join(paid)}** (the relay's daily cap is the guard)")
    return '\n'.join(lines)


def _steps(v):
    """One cell's median steps for the record, or 'not measured' when the row did not carry them.

    The record is written after every run has been paid for: a malformed row must not raise a KeyError there and
    leave the record open, and a number the rows do not carry must not be invented (#385 review P2).
    """
    v = v.get('median_steps') if isinstance(v, dict) else None
    return f'{v:g}' if isinstance(v, (int, float)) else 'not measured'


def observed_text(verdict):
    """The record's `observed` field: the verdict and the per-brain numbers it rests on."""
    cells = [o for o in verdict['brains'] if 'missing' not in o]
    parts = [verdict['verdict']]
    if cells:
        parts.append('passed base -> arm: ' + ', '.join(
            f"{o['brain']} {o['base']['passed']}/{o['base']['runs']} -> {o['arm']['passed']}/{o['arm']['runs']}"
            for o in cells))
        parts.append('false completions: ' + ', '.join(
            f"{o['brain']} {o['base']['false_completions']} -> {o['arm']['false_completions']}" for o in cells))
        parts.append('median steps: ' + ', '.join(
            f"{o['brain']} {_steps(o['base'])} -> {_steps(o['arm'])}" for o in cells))
    if verdict.get('counted'):
        parts.append(f"{len(verdict['counted'])} run(s) ended in error while the other arm ran the same task and are "
                     "counted as that arm's failed run: " + ', '.join(verdict['counted'][:5]))
    if verdict.get('errored'):
        parts.append(f"{len(verdict['errored'])} run(s) ended in error and are left out: "
                     + ', '.join(verdict['errored'][:5]))
    return '; '.join(parts)


def _json_arg(text, what):
    if not text:
        return None
    try:
        value = json.loads(text)
    except ValueError as e:
        raise ValueError(f'--{what} is not JSON: {e}')
    if not isinstance(value, dict):
        raise ValueError(f'--{what} must be a JSON object')
    return value


def cmd_propose(a, run, run_defaults=None):
    """`lab.py propose ...`: the plan first, the runs only with the owner's flags, and the record closed by numbers.

    `run` is `lab.cmd_run` and `run_defaults` is `lab.run_defaults`: the run's own parser supplies the namespace the
    runs start from, so a flag added to `lab.py run` reaches a propose-started run with its own default. A direct
    caller may pass only a stub `run`, which reads no field of the namespace.
    """
    home = Path(a.sim_home).expanduser().resolve()
    rec = load_record(home, a.record)
    if rec is None:
        raise SystemExit(f'no SIM record {a.record} in {home}')
    if rec.get('status') == 'observed':
        raise SystemExit(f'SIM record {a.record} is already observed: a closed record is not measured again')
    if rec.get('status') != 'proposed':
        # `recorded` is a prediction whose change is already in the tree: measuring it compares the tree with itself.
        raise SystemExit(f"SIM record {a.record} is {rec.get('status') or 'unstated'}, not proposed: only a "
                         "`proposed` record (a change nobody has made yet) is measured; a `recorded` one's change is "
                         'already in the tree, so an A/B of it measures nothing')
    # an observation lives in the record's own goal (`sim.observe` attaches it there whatever goal its observer is
    # in), so a --goal naming a different goal is refused before the runs rather than accepted and then ignored
    # (#385 review P2). A short id is a prefix, as `say --goal` resolves one; a record with no goal takes the one
    # given, since that is the id `sim.observe` falls back to.
    rec_goal = rec.get('goal') or ''
    if a.goal and rec_goal:
        # Compare full ids, resolved against the goals the log actually holds: comparing the record's id with the raw
        # prefix accepted `--goal abcd` for a record in `abcd1234…` while another goal `abcd9999…` matched it too, so
        # the flag named two goals and the command said ok (#498 review, rev-muse P2-1). `Store.resolve` is the
        # resident's own rule (`say --goal` resolves with it), so an ambiguous or unknown prefix is refused here for
        # the reason it is refused there, not guessed at.
        named = resolve_goal(home, a.goal, rec_goal)
        if named != rec_goal:
            raise SystemExit(f'SIM record {a.record} lives in goal {rec_goal[:8]}, not {named[:8]}: an observation is '
                             'appended to the record\'s own goal, so --goal cannot move it (drop --goal to record the '
                             'observation where the prediction lives)')
    try:
        prop = dict(rec, config=_json_arg(a.config, 'config'), env=_json_arg(a.env, 'env'),
                    base_config=_json_arg(a.base_config, 'base-config'), base_env=_json_arg(a.base_env, 'base-env'))
    except ValueError as e:
        raise SystemExit(str(e))
    suite = runner.load_suite(a.suite)
    # before the plan prints and before arms_spec: an `openai:URL` brain with no `#MODEL` labels itself `?@URL`
    # until its endpoint is asked, and that label is part of the folder's identity (#385 review P2). A dry run asks
    # nothing: `resolve` is a network `GET /models`, so an unreachable endpoint would fail the command whose whole
    # promise is "print the plan and create nothing" (#385 review P2). The plan then names the label as it stands and
    # says the endpoint is asked when the run starts; a real run resolves here, before any identity is built.
    brains = [brains_mod.parse(s, a.parallel) for s in a.brain]
    if not a.dry_run:
        brains = brains_mod.resolve_all(brains)
    try:
        arms = arms_from_proposal(prop, a.base_checkout, a.arm_checkout)
    except ValueError as e:
        raise SystemExit(str(e))
    out = Path(a.out).expanduser().resolve() if a.out else home / 'emberlab' / 'sim-ab' / a.record
    only = [k for k in (a.only or '').split(',') if k]
    try:
        tasks = runner.pick_tasks(suite, only or None)
    except ValueError as e:
        raise SystemExit(str(e))
    approvals = approvals_granted(a)
    # one read of the suite's bytes, used for the printed plan and for the folder's identity: hashing twice could
    # name a digest the printed plan does not show if the suite changed in between (it is the identity, not a label)
    suite_digest = runner.suite_sha(suite)
    # `runner.execute` merges {**brain.config(), **arm.config} into the run's config.json, so a `--config` can name a
    # different brain than `--brain` did, and a run reaches the *brain's* own endpoint wherever the config names none:
    # classify both before the plan says "approvals" anything (#385 review, Opus P1; #498 review P2-1, P2-2). `--env`
    # cannot select a brain (see carried_brains), so only the config dicts are read.
    classify(brains, arms)
    carried = carried_brains(('--config', prop.get('config')), ('--base-config', prop.get('base_config')),
                             brains=brains)
    plan_text = plan_md(prop, suite, brains, arms, a.repeats, out, len(tasks),
                        host=hosts_mod.kind(a.host, list(brains) + carried), timeout=suite.get('timeout', 1500),
                        unlocked=' or '.join(f for f in approvals or () if f != '--approve-paid'),
                        approvals=approvals, suite_digest=suite_digest, carried=carried)
    print(plan_text, flush=True)
    # `--env` is how an arm gets a relay key, and `arms.json` repeats the values as given so `lab.py run --arms`
    # can re-run the arm from that file alone. The file is 0600, but it is still a plain credential file a `cp` or a
    # tarball of the folder carries away, so say so with the plan, before a dry run returns: that is the run whose
    # whole promise is to show what a real one would leave behind (#498 review, rev-muse P2)
    env_keys = sorted({k for x in arms for k in x.env})
    if env_keys:
        print(f"note: {out / 'arms.json'} records the --env values as given ({', '.join(env_keys)}), 0600 and "
              "readable by this account: pass a relay key through the environment instead where the resident reads "
              "it (api_key_env)", file=sys.stderr, flush=True)
    missing = approval_missing(a, brains, carried)
    # a dry run's whole promise is the plan: it creates nothing and starts nothing, so a missing approval is a line
    # about what a real run would need, not the command's exit status (#385 review P2)
    if a.dry_run:
        if missing:
            print('dry run: a real run also needs ' + '; '.join(missing), flush=True)
        return 0
    if missing:
        raise SystemExit('not started: ' + '; '.join(missing))
    # the switch a resident honours, read before the first run and before the folder is even made: a home with
    # `sim: false` printed the plan and then refused only at `write_observation`, after every arm had run and been
    # billed for nothing (#385 review P2)
    if not _config(home).get('sim', True):
        raise SystemExit(f'{home}/config.json has sim false: the runs would be billed and the observation then '
                         'refused, so the record would never close (turn the switch on with `caminus ember agent '
                         'sim --on`, or use a home that observes); nothing was run')
    try:
        out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        # `--out` naming an existing regular file is the common case: the mkdir raised a traceback after the plan
        # had printed, where the rest of this command refuses with a sentence (#385 review P2)
        raise SystemExit(f'{out} cannot be made a folder ({type(e).__name__}: {e}): use a fresh --out')
    arms_file = out / 'arms.json'
    foreign = provenance_refusal(out, arms_file)
    if foreign:
        raise SystemExit(foreign)
    # the folder holds one experiment: the arms AND the plan that reads their rows (suite, brains, tasks, repeats),
    # and the first of two concurrent commands to create arms.json owns it (a run id is task.brain.arm.rN, so a
    # shared folder would reuse the other experiment's rows by id)
    spec = arms_spec(arms, run_plan(suite, brains, a.repeats, only, approvals))
    why = claim_folder(arms_file, spec)
    if why:
        raise SystemExit(f'{out} holds a different experiment ({why}): use a fresh --out (a shared folder '
                         "would reuse the other experiment's rows by id)")

    # a second command over the same folder compares equal and would run every id again: each run's host.fresh
    # rmtrees the folder the first command's same-id run is using, and both commands are billed for the same runs
    # (#385 review P2). Lock the folder's identity file from the claim until the observation is written.
    lock, busy = claim_lock(arms_file)
    if busy:
        raise SystemExit(busy)
    try:
        # the status guard above reads one snapshot. A resident that closes the record while the plan prints would
        # otherwise be caught only by `write_observation`, after every arm has run and been billed (#385 review P1):
        # re-read it here, before the first run, so a closed record refuses with nothing spent.
        again = load_record(home, a.record)
        if again is None or again.get('status') != 'proposed':
            what = 'gone from the log' if again is None else repr(again.get('status') or 'unstated')
            raise SystemExit(f'SIM record {a.record} is no longer proposed ({what}): nothing was run (it changed '
                             'while the plan printed)')
        # the printed plan is the owner's own record of what they approved; arms.json and plan.json carry the machine
        # identity, and a reader of the folder should not have to reconstruct the human-facing text (#385 review P2).
        # Written after the claim, so two concurrent commands over one folder cannot race for it.
        (out / 'plan.md').write_text(plan_text)
        # the resume the owner is told to type is a command `run` will accept: `run` compares its own plan with the
        # folder's (recorded_drift), so a line that named only the suite, the arms and the out would be refused for
        # the brains, repeats and tasks it left out (#498 review, Codex P1)
        resume = (f'lab.py run --suite {a.suite} --arms {arms_file} --out {out}'
                  + ''.join(f' --brain {b.label()}' for b in brains)
                  + (f' --repeats {a.repeats}' if a.repeats != 1 else '')
                  + (f' --only {a.only}' if a.only else '')
                  + ''.join(f' {f}' for f in run_approvals(approvals) or ()))
        print(resume, flush=True)
        # the run namespace starts from `lab.py run`'s own parser defaults (lab.run_defaults) instead of a hand-built
        # field list: a flag added to `run` is then present here at its default, and a flag that had to be copied by
        # hand cannot be missed per flag (#385 review P2). The import is late because lab imports this module.
        if run_defaults is None:
            import lab as lab_mod
            run_defaults = lab_mod.run_defaults
        runs = run_defaults()
        # every field both namespaces carry is copied, not listed: `run`'s defaults supply every field `cmd_run`
        # reads, propose's own parser supplies the ones its record pins, and a flag added to both reaches the runs
        # with no second place to edit. The two the runs must not take from a command line are RUN_OWNS: the arms
        # come from the folder's own file, and `out` is the folder this command resolved (a bare --out may be None
        # here and is checked against the plan's). A run flag propose does not carry keeps `run`'s default, which
        # the coverage test in tests/tools/test_emberlab.py pins (#385 review P2).
        for k, v in list(vars(runs).items()):
            if k not in RUN_OWNS and hasattr(a, k):
                setattr(runs, k, getattr(a, k))
        runs.arms, runs.out = str(arms_file), str(out)
        # `run` takes the folder's lock unless the caller already holds it: this command took it above, and a second
        # `flock` on a second open file description of the same file (even in this process) would fail with
        # EWOULDBLOCK and turn our own run into a refusal (#498 review, rev-muse P2-2)
        runs.lock_held = True
        if run(runs):
            raise SystemExit('a run ended in error: the record stays open (rerun the same command into the same folder)')
        # the digest the folder claimed is the digest the runs must have used, and `lab.py run` re-reads the suite: an edit
        # made between the plan and the rows (a fixture tweaked while the A/B runs) leaves arms.json naming bytes nothing
        # ran, and the record would close on a mix of both. Re-read the bytes, and keep the record open if they moved.
        if runner.suite_sha(suite) != suite_digest:
            raise SystemExit(f'the suite {a.suite} changed while the arms ran: the rows measured other bytes than '
                             f'{out}/arms.json names, so the record stays open (use a fresh --out for the edited suite)')
        # the same re-read for the arms: a checkout committed, rebased or edited during the runs measured other bytes
        # than arms.json/plan.json name, and the record would close on a mix of both (#385 review P1). The runs read
        # their config/env from arms_file itself, so that file is re-read too and must still say what was claimed
        # (#385 review P1, this round).
        moved = arms_drift(arms, spec, arms_file=arms_file)
        if moved:
            raise SystemExit(f'the arms changed while they ran ({moved}): the rows measured other bytes than '
                             f'{out}/arms.json names, so the record stays open (use a fresh --out for the moved checkout)')
        verdict = report_mod.compare(report_mod.load(out), 'base', 'arm')
        print(report_mod.compare_md(verdict), flush=True)
        measured = (f"tools/emberlab propose: suite {suite['name']}, brains "
                    f"{', '.join(b.label() for b in brains)}, tasks {len(tasks)}/{len(suite['tasks'])}"
                    + (f" ({', '.join(t['key'] for t in tasks)})" if only else '')
                    + f", repeats {a.repeats}, {out}")
        if verdict['verdict'].startswith('incomplete'):
            # a brain with no run of one arm cannot judge the proposal, and `observe` is permanent: leave it open
            raise SystemExit(f"the runs do not judge the proposal ({verdict['verdict']}): the record stays open "
                             f'(rerun the same command into the same folder; {measured})')
        # `incomplete` only asks that every brain has both arms. A folder whose first pass errored on half its runs and
        # was then rerun can hold one valid row where the plan asked for three, and report.compare's "fewer than 3
        # repeats" is advisory: the record would close (permanent, append-only) on a 1-sample A/B (#385 review P2). The
        # plan is deterministic, so require every planned run to have a row that did not end in error - the same test
        # `lab.py run` uses to decide a run is done - rather than re-deriving a per-cell count rule.
        planned = [r['id'] for r in runner.plan(suite, brains, arms, max(1, a.repeats), only or None)]
        rows = report_mod.load(out)
        # an errored run whose counterpart arm ran is that arm's result, not a hole to rerun: without this the arm
        # that errors on every run made the record unclosable, and each rerun billed it again (#385 review, Opus P2)
        have = ({r['id'] for r in rows if r.get('state') != 'error'}
                | {i for i, c in report_mod.counted_errors(rows).items() if c})
        lacking = [i for i in planned if i not in have]
        if lacking:
            raise SystemExit(f'the runs do not judge the proposal ({len(lacking)} of {len(planned)} planned runs have no '
                             f'valid row, e.g. {", ".join(lacking[:3])}): the record stays open (rerun the same command '
                             f'into the same folder; {measured})')
        # sim.observe overwrites eval_context, so the proposing turn's own context is carried forward, then the run's
        prior_ctx = (rec.get('eval_context') or '').strip()
        write_observation(home, a.record, observed_text(verdict),
                          eval_context=f'{prior_ctx} | measured: {measured}' if prior_ctx else measured,
                          prediction_error=a.prediction_error or '', goal=a.goal)
        print(f"SIM record {a.record}: observed", flush=True)
        return 0 if verdict['verdict'].startswith(('better', 'no difference')) else 1
    finally:
        os.close(lock)
