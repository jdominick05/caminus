"""The anti-decay checks of ENTROPY.md that read the tree: what it names that is not there, what it holds that nothing
uses, and the numbers that only go down. CPU, standard library only (and `go`), no network; the CPU suite `entropy`
(tests/tools/test_entropy.py) runs it on this tree.

  python -I tools/entropy.py [DIR]           the checks on DIR (default: this repository); exit 1 on a FAIL
  python -I tools/entropy.py --prune [DIR]   first drop the baseline entries that stopped applying (it never adds one)
  python -I tools/entropy.py --update [DIR]  write the limits that went down into the baseline (it never raises one, and
                                             writes nothing on a run that fails)
  python -I tools/entropy.py --base REF      a cap above its value in REF's baseline (a git ref, or a file) needs a reason
  python -I tools/entropy.py -v              also the largest files and every silent catch, by file:line

  refs      a path a doc names is a file of the tree: any path under a top-level directory, and in a code span or a
            fenced block any source file's name (`engine/k3.py`, `k3_run.hip`, `./build.sh`). A name matches a tracked path
            or the end of one, `*` and `{a,b}` as the shell reads them. DOCS_SKIP lists the docs that name other trees.
  orphans   a test script (tests/**/test_*.py), a tool or a benchmark is named in some other file: a suite, a gate script,
            a doc with its command, an import. A directory with a run_all.py is discovered whole.
  copies    no two files of 512 bytes or more are the same bytes (test data, third-party text and __init__.py aside), and
            the pairs the baseline declares under "copies" stay equal.
  lines     no file is longer than its cap (`wc -l`): its own under "limits" "lines" "files", else the default.
  fields    each struct under "limits" "fields" has at most its cap of fields, counted by tools/entropy_fields.go
            (go/ast: a name is one field, an embedded type one).
  catches   the broad handlers (`except Exception`, `except BaseException`, a bare `except`, a tuple holding one) in the
            "source" roots, by Python's ast, at most the "broad" cap; the silent ones among them (a body of only `pass`,
            `continue`, `...` or a `return` of a default: None, a constant, -1, an empty list or dict, a tuple of
            these) at most the "silent" cap. The
            "tests" roots are counted and not capped. "limits" "exclude" leaves vendored and generated files out of all three.

The baseline, tools/entropy.json, lists by name what was already wrong when a check arrived. A check fails on anything not
listed and on a listed entry that no longer applies, so the file is exactly what is wrong today and only shrinks; adding
an entry is an edit by hand that the pull request explains (tools/pr_ready.py, `size`, asks for it). Its "limits" are a
ratchet (ENTROPY.md, "The limits"): a number over its cap fails; one under it passes and prints the value to record; a
cap is {"cap": N}, and one raised by hand carries a "reason", which the tool prints for the reviewer. Against --base, a
cap above the base's, and a struct or catch cap the base has none of, needs one; --update keeps a reason while the
lowered cap stays above the base's (without --base it always keeps it)."""
import argparse
import ast
import collections
import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE = 'tools/entropy.json'
THIRD_PARTY = ('kernels/ggml_mmq/', 'python/caminus/_vendor/', 'packaging/build-image/licenses/', 'LICENSES/', 'LICENSE')
WALK_SKIP = {'.git', 'build', 'dist', '__pycache__', '.pybuild', 'node_modules'}

# refs: the docs that are not read as naming this tree (a path, or a directory with its slash) -> why
DOCS_SKIP = {
    'CHANGELOG.md': 'past releases, as they were',
    'CLA.md': 'legal text',
    'THIRD_PARTY.md': 'names the upstream trees',
    '.github/': 'templates',
    'python/caminus/share/harness/': 'prompts shipped to another account: their paths are the reader\'s',
    'packaging/harness/': 'the same prompts, for a checkout\'s wrappers',
    'docs/dev/engine-design.md': 'the measured history: it names the files of earlier trees',
    'docs/specs/sweep-262k.md': 'one sweep\'s report',
}
CODE = 'py|hip|h|go|sh|cpp|c'
COMP = r'(?:[\w.*-]|\{[\w.,*/-]*\})+'
PATHTOK = re.compile(r'(?<![\w./$~<{%-])((?:' + COMP + r'/)*' + COMP + r'\.(?:' + CODE +
                     r'|md|json|toml|yml|yaml|svg|txt|sha256|in|cfg|service))(?![\w/-])')
SPAN = re.compile(r'`([^`\n]+)`')
NOT_PATHS = {'llama.cpp'}                                  # (a project's name)
DEFAULT_LINES = 2000                                       # lines: the default cap when the baseline names none
FIELDS_GO = os.path.join(ROOT, 'tools', 'entropy_fields.go')
BROAD = ('Exception', 'BaseException')
SPLIT = 'split it: a file at its cap is split, not grown'


def files_of(root):
    """the tree's files, '/'-separated and sorted: what git tracks plus the new files it does not ignore; without a .git
    (or a git that can list it), every file outside the build outputs"""
    if os.path.lexists(os.path.join(root, '.git')):
        r = subprocess.run(['git', '-C', root, 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], capture_output=True)
        if r.returncode == 0:
            out = r.stdout.decode('utf-8', 'surrogateescape').split('\0')
            return sorted({f for f in out if f and os.path.lexists(os.path.join(root, f))})
        print(f'entropy: git cannot list {root}, walking it instead: {r.stderr.decode(errors="replace").strip()[:200]}', file=sys.stderr)
    out = []
    for base, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in WALK_SKIP and not d.endswith('.egg-info')]
        out += [os.path.relpath(os.path.join(base, n), root).replace(os.sep, '/') for n in names if not n.endswith('.pyc')]
    return sorted(out)


class Tree:
    def __init__(self, root):
        self.root = root
        self.files = files_of(root)
        self.set = set(self.files)
        self.top = {f.split('/')[0] for f in self.files if '/' in f}
        self.ends = {'/'.join(p[i:]) for p in (f.split('/') for f in self.files) for i in range(len(p))}

    def data(self, f):
        """a file's bytes; b'' for a link or one that is gone"""
        p = os.path.join(self.root, f)
        if os.path.islink(p) or not os.path.isfile(p):
            return b''
        with open(p, 'rb') as fh:
            return fh.read()

    def text(self, f):
        d = self.data(f)
        return '' if b'\0' in d[:8192] else d.decode('utf-8', errors='replace')


def third_party(f):
    return f.startswith(THIRD_PARTY)


def braces(tok):
    """a{b,c}d -> [abd, acd]"""
    m = re.search(r'\{([^{}]*)\}', tok)
    if not m:
        return [tok]
    return [x for alt in m.group(1).split(',') for x in braces(tok[:m.start()] + alt + tok[m.end():])]


def resolves(tree, tok):
    for t in braces(tok):
        if '*' in t:
            if not any(fnmatch.fnmatchcase(f, t) or fnmatch.fnmatchcase(f, '*/' + t) for f in tree.files):
                return False
        elif t not in tree.ends:
            return False
    return True


def named_paths(tree, text):
    """(line, name) of every path a doc's text names: see refs in the module text"""
    out, fenced = [], False
    for n, line in enumerate(text.split('\n'), 1):
        if line.lstrip().startswith('```'):
            fenced = not fenced
            continue
        spans = [line] if fenced else SPAN.findall(line)
        for m in PATHTOK.finditer(line):
            tok = re.sub(r'^\*\*(?=\w)', '', m.group(1))                  # (**bold**)
            while tok.startswith('./'):
                tok = tok[2:]
            first, _, rest = tok.partition('/')
            if tok in NOT_PATHS:
                continue
            if rest and first in tree.top:
                out.append((n, tok))                                      # a path of this tree, wherever it stands
            elif not any(tok in s for s in spans) or not re.fullmatch(CODE, tok.rsplit('.', 1)[1]):
                continue                                                  # elsewhere: a source file's name, as code
            elif rest and re.fullmatch(r'[A-Z][A-Z0-9_]*', first):
                continue                                                  # DIR/x.py: a placeholder
            elif not rest and '.' in tok.rsplit('.', 1)[0]:
                continue                                                  # a.b.c: a module, not a file
            else:
                out.append((n, tok))
    return out


def line_count(data):
    """`wc -l`: the newline bytes; a binary file has none"""
    return 0 if b'\0' in data[:8192] else data.count(b'\n')


def test_file(f):
    return f.startswith('tests/') or f.endswith('_test.go') or os.path.basename(f).startswith('test_')


def excluded(f, exclude):
    """a path under "limits" "exclude": a directory with its slash, or a pattern"""
    return any(f.startswith(p) if p.endswith('/') else fnmatch.fnmatchcase(f, p) for p in exclude)


def broad(h):
    ts = h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]
    return h.type is None or any(isinstance(t, ast.Name) and t.id in BROAD or isinstance(t, ast.Attribute) and t.attr in BROAD
                                 for t in ts)


def default_value(v):
    """None, a constant (-1 too), an empty list / dict, or a tuple of these"""
    if v is None or isinstance(v, ast.Constant) or isinstance(v, ast.UnaryOp) and isinstance(v.operand, ast.Constant):
        return True
    if isinstance(v, ast.Tuple):
        return all(default_value(e) for e in v.elts)
    return isinstance(v, ast.List) and not v.elts or isinstance(v, ast.Dict) and not v.keys


def silent(h):
    return all(isinstance(s, (ast.Pass, ast.Continue)) or isinstance(s, ast.Return) and default_value(s.value)
               or isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis for s in h.body)


def handlers(src):
    """[(line, silent?)] of a Python source's broad handlers"""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                                   # (a SyntaxWarning is not ours to print)
        tree = ast.parse(src)
    return [(n.lineno, silent(n)) for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler) and broad(n)]


def cap_of(entry):
    """a cap entry's number, None when it is not {"cap": N[, "reason": ...]}"""
    ok = isinstance(entry, dict) and type(entry.get('cap')) is int and set(entry) <= {'cap', 'reason'}
    return entry['cap'] if ok else None


def base_record(root, ref):
    """the baseline as REF holds it: a file, or a git ref's tools/entropy.json; {} (said) when that commit has no such
    file. Any other git failure exits: a base that cannot be read compares nothing, so it never passes quietly."""
    if os.path.isfile(ref):
        with open(ref, encoding='utf-8') as f:
            rec = json.load(f)
    else:
        def git(*args):
            r = subprocess.run(['git', '-C', root, *args], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f'entropy: --base {ref}: git {args[0]} failed: {r.stderr.strip()[:300]}')
            return r.stdout
        if subprocess.run(['git', '-C', root, 'rev-parse', '-q', '--verify', ref + '^{commit}'], capture_output=True).returncode:
            raise SystemExit(f'entropy: --base {ref} is neither a file nor a commit of {root}')
        rec = json.loads(git('show', f'{ref}:{BASELINE}')) if git('ls-tree', ref, '--', BASELINE) else {}
    if 'limits' not in rec:
        print(f'entropy: --base {ref} records no limits: no cap is compared with it')
    return rec


class Run:
    def __init__(self, tree, base, prune, update=False, was=None):
        self.tree, self.base, self.prune, self.update = tree, base, prune, update
        self.limits = base.get('limits', {})
        self.recorded = json.loads(json.dumps(self.limits))              # (what --update must not overwrite on a failed run)
        self.was = (was or {}).get('limits')                              # the --base record's limits (None: no raise check)
        self.fails = self.pruned = self.updated = 0
        self.notes, self.details = [], []                                 # LOWER / RAISED lines; -v's lists

    def fail(self, check, what):
        self.fails += 1
        print(f'FAIL {check}: {what}')

    def known(self, check, found, listed, show, what=''):
        """found against the baseline's list: a new one fails (show(x) says where it is and what to do); a listed one that
        no longer applies fails too, or is dropped with --prune. Returns the entries to keep and the failures."""
        new, stale = sorted(set(found) - set(listed)), sorted(set(listed) - set(found))
        for x in new:
            self.fail(check, show(x))
        if self.prune:
            self.pruned += len(stale)
        else:
            for x in stale:
                self.fail(check, f'{BASELINE} lists {what}{x}, which no longer applies: python -I tools/entropy.py --prune')
        return sorted(set(listed) & set(found)), len(new) + (0 if self.prune else len(stale))

    def refs(self):
        t, listed = self.tree, self.base.get('refs', {})
        docs = [f for f in t.files if f.endswith('.md') and not third_party(f)
                and not any(f == k or k.endswith('/') and f.startswith(k) for k in DOCS_SKIP)]
        keep, bad, nnames = {}, 0, 0
        for d in docs + sorted(set(listed) - set(docs)):                  # (a listed doc that is gone or skipped: all stale)
            names = named_paths(t, t.text(d)) if d in docs else []
            nnames += len(names)
            dead = {}
            for n, tok in names:
                if not resolves(t, tok):
                    dead.setdefault(tok, n)
            k, b = self.known('refs', dead, listed.get(d, []), lambda x: f'{d}:{dead[x]}: names {x}, which is not in the tree: '
                              f'correct the name, or delete the sentence', f'{d} naming ')
            bad += b
            if k:
                keep[d] = k
        self.base['refs'] = keep
        if not bad:
            print(f'PASS refs: {nnames} paths named in {len(docs)} docs, none newly missing'
                  f' ({sum(map(len, keep.values()))} known dead, listed in {BASELINE})')

    def orphans(self):
        t = self.tree
        subj = [f for f in t.files if not third_party(f) and os.path.dirname(f) + '/run_all.py' not in t.set and (
            f.startswith('tests/') and re.fullmatch(r'test_.*\.py', os.path.basename(f))
            or f.startswith(('tools/', 'benchmarks/')) and f.endswith(('.py', '.sh', '.cpp', '.hip')))]
        want = {os.path.basename(f) for f in subj} | {os.path.basename(f).rsplit('.', 1)[0] for f in subj}
        namers = collections.defaultdict(set)                             # a wanted name -> up to two files that say it
        for f in t.files:
            if f == BASELINE or third_party(f):
                continue
            for w in set(re.findall(r'[A-Za-z0-9_][\w.-]*', t.text(f))):
                w = w.rstrip('.-')
                for k in {w, *w.split('.')} & want:
                    if len(namers[k]) < 2:
                        namers[k].add(f)

        def named(f):
            b = os.path.basename(f)
            stem = b.rsplit('.', 1)[0]
            return bool(namers[b] - {f}) or len(stem) > 5 and bool(namers[stem] - {f})

        keep, bad = self.known('orphans', [f for f in subj if not named(f)], self.base.get('orphans', []),
                               lambda x: f'{x}: no other file names it: delete it, or name it where it is run (a suite, a gate '
                                         f'script, the doc that gives its command)')
        self.base['orphans'] = keep
        if not bad:
            print(f'PASS orphans: {len(subj)} tests, tools and benchmarks, no new one that nothing names'
                  f' ({len(keep)} known orphans, listed in {BASELINE})')

    def copies(self):
        t, pairs, bad = self.tree, [tuple(p) for p in self.base.get('copies', [])], 0
        for a, b in pairs:
            if a not in t.set or b not in t.set:
                bad += 1
                self.fail('copies', f'{BASELINE} declares {a} = {b}, and one of them is gone: drop the pair')
            elif t.data(a) != t.data(b):
                bad += 1
                self.fail('copies', f'{a} and {b} are declared copies and differ: make them equal, or delete one')
        declared = {frozenset(p) for p in pairs}
        by = collections.defaultdict(list)
        for f in t.files:
            if third_party(f) or f.startswith('tests/') or 'testdata' in f.split('/') or f.endswith('__init__.py'):
                continue
            d = t.data(f)
            if len(d) >= 512:
                by[hashlib.sha256(d).digest()].append(f)
        for same in by.values():
            for i, a in enumerate(same):
                for b in same[i + 1:]:
                    if frozenset((a, b)) not in declared:
                        bad += 1
                        self.fail('copies', f'{a} and {b} are the same bytes: delete one or make it a link (a pair that must '
                                            f'stay two files is declared under "copies" in {BASELINE})')
        if not bad:
            print(f'PASS copies: no two files are the same bytes ({len(pairs)} declared pairs, equal)')


    def cap(self, check, what, n, entry, was, put, new=False):
        """n against its cap entry: over it fails; under it passes and prints the value to record (--update: put(entry)
        writes it, keeping its reason unless the new cap is at or under was; n None: no count, the entry alone); a cap
        above was (its --base value; new: the base has none, so any cap) needs a "reason", and every reason is printed.
        Returns the failures."""
        cap = cap_of(entry)
        if cap is None:
            self.fail(check, f'{BASELINE} records {what} as {json.dumps(entry)}: a cap is {{"cap": N}}, and {{"cap": N, '
                             f'"reason": "why"}} when raised by hand')
            return 1
        bad, reason = 0, entry.get('reason')
        if reason is not None and not (isinstance(reason, str) and reason.strip()):
            bad += 1
            self.fail(check, f'{what}: its cap {cap} has an empty "reason" in {BASELINE}: say why it is raised')
        elif was is not None and (new or cap > was) and reason is None:
            bad += 1
            self.fail(check, f'{what}: ' + (f'its cap {cap} is new against --base' if new else f'its cap went up from {was} to {cap}')
                             + f' with no "reason" beside it in {BASELINE}')
        if reason:
            self.notes.append(f'RAISED {check} {what}: cap {cap}' + (' (new)' if new else f' (was {was})' if was is not None and was != cap else '')
                              + f': {reason.strip()}')
        if n is None:
            pass
        elif n > cap:
            bad += 1
            self.fail(check, f'{what} is {n}, over its cap {cap}' + (f': {SPLIT}' if check == 'lines' else
                             ': take one out first (a cap is raised only by hand, with a "reason")'))
        elif n < cap:
            self.notes.append(f'LOWER {check} {what}: {n}, under its cap {cap}: ' +
                              ('recorded' if self.update else 'record it (python -I tools/entropy.py --update)'))
            if self.update:
                put(dict(cap=n, **({'reason': reason} if reason and not (was is not None and not new and n <= was) else {})))
                self.updated += 1
        return bad

    def lines(self):
        t, lim = self.tree, self.limits.get('lines', {})
        files, ex = lim.get('files', {}), self.limits.get('exclude', {})
        was = None if self.was is None else self.was.get('lines', {})
        dflt = lim.get('default', {'cap': DEFAULT_LINES})
        wdflt = None if was is None else cap_of(was.get('default', {'cap': DEFAULT_LINES}))
        bad = self.cap('lines', 'the default', None, dflt, wdflt, None)
        dcap = cap_of(dflt) if cap_of(dflt) is not None else DEFAULT_LINES
        sizes = {f: line_count(t.data(f)) for f in t.files if not excluded(f, ex)}

        def put(f):
            def w(e):
                if e['cap'] <= dcap:
                    del files[f]
                else:
                    files[f] = e
            return w
        for f in sorted(set(sizes) | set(files)):
            n = sizes.get(f, 0)
            if f in files:
                w = None if was is None else cap_of(was.get('files', {}).get(f, {'cap': wdflt}))
                bad += self.cap('lines', f, n, files[f], w, put(f))
            elif n > dcap:
                bad += 1
                self.fail('lines', f'{f} is {n} lines, over the default cap {dcap}: {SPLIT} (a file that must stay longer gets '
                                   f'its own cap under "limits" "lines" "files" in {BASELINE}, with a "reason")')
        top = {k: sorted(((n, f) for f, n in sizes.items() if test_file(f) == k), reverse=True) for k in (False, True)}
        big = ', '.join(f'largest {w} {top[k][0][1]} {top[k][0][0]}' for k, w in ((False, 'source'), (True, 'test')) if top[k])
        if not bad:
            print(f'PASS lines: {len(sizes)} files, none over its cap ({len(files)} with their own, the rest {dcap}; {big})')
        for k, w in ((False, 'source'), (True, 'test')):
            self.details += [f'lines: the largest {w} files:'] + [f'  {n:6d}  {f}' for n, f in top[k][:10]]

    def fields(self):
        t, lim, ex = self.tree, self.limits.get('fields', {}), self.limits.get('exclude', {})
        want = [(f, s) for f in sorted(lim) if not excluded(f, ex) for s in sorted(lim[f])]
        if not want:
            print('PASS fields: no struct listed')
            return
        go = shutil.which('go')
        if not go:
            self.fail('fields', f'go is not on PATH: {FIELDS_GO} counts the fields of {", ".join(s for _, s in want)}')
            return
        r = subprocess.run([go, 'run', FIELDS_GO, *(f'{os.path.join(t.root, f)}:{s}' for f, s in want)], capture_output=True,
                           text=True, cwd=os.path.dirname(FIELDS_GO), env=dict(os.environ, GOTOOLCHAIN='local', GOFLAGS=''))
        counts = r.stdout.split()
        if r.returncode or len(counts) != len(want):
            self.fail('fields', f'{os.path.basename(FIELDS_GO)} failed: {(r.stderr or r.stdout).strip()[-400:]}')
            return
        bad, got = 0, []
        for (f, s), n in zip(want, map(int, counts)):
            had = None if self.was is None else self.was.get('fields', {}).get(f, {}).get(s)
            w = None if self.was is None else 0 if had is None else cap_of(had)
            bad += self.cap('fields', f'{s} ({f})', n, lim[f][s], w, lambda e, f=f, s=s: lim[f].__setitem__(s, e),
                            new=self.was is not None and had is None)
            got.append(f'{s} ({f}) {n}')
        if not bad:
            print(f'PASS fields: {", ".join(got)}, none over its cap')

    def catches(self):
        t, lim, ex = self.tree, self.limits.get('catches', {}), self.limits.get('exclude', {})

        def count(roots):
            out = []
            for f in t.files:
                if f.endswith('.py') and f.startswith(tuple(roots)) and not excluded(f, ex):
                    try:
                        out += [(f, n, s) for n, s in handlers(t.text(f))]
                    except (SyntaxError, ValueError) as e:
                        self.fail('catches', f'{f} does not parse: {e}')
            return out
        src, tst = count(lim.get('source', [])), count(lim.get('tests', []))
        bad, said = 0, []
        for k, n in (('broad', len(src)), ('silent', sum(s for *_, s in src))):
            w = None if self.was is None else cap_of(self.was.get('catches', {}).get(k, {'cap': 0}))
            bad += self.cap('catches', f'{k} in {", ".join(lim.get("source", [])) or "no source"}', n,
                            lim.get(k, {'cap': 0}), w, lambda e, k=k: lim.__setitem__(k, e))
            said.append(f'{n} {k}')
        if not bad:
            print(f'PASS catches: shipped Python ({", ".join(lim.get("source", [])) or "none"}) {" and ".join(said)}, none over '
                  f'its cap; tests ({", ".join(lim.get("tests", [])) or "none"}) {len(tst)} broad and '
                  f'{sum(s for *_, s in tst)} silent, not capped')
        for w, xs in (('shipped Python', src), ('tests', tst)):
            self.details += [f'catches: the silent broad catches in {w}:'] + [f'  {f}:{n}' for f, n, s in sorted(xs) if s]


def check(root, prune=False, update=False, was=None, verbose=False):
    tree = Tree(root)
    path = os.path.join(root, BASELINE)
    base = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            base = json.load(f)
    run = Run(tree, base, prune, update, was)
    for c in (run.refs, run.orphans, run.copies, run.lines, run.fields, run.catches):
        c()
    for line in run.notes + (run.details if verbose else []):
        print(line)
    if run.updated and run.fails:
        print(f'entropy: the run failed, so --update writes no limit to {BASELINE} (fix the failures first)')
        run.updated = 0
        if 'limits' in base:
            base['limits'] = run.recorded
    if run.pruned or run.updated:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(base, indent=1, sort_keys=True) + '\n')
    if run.pruned:
        print(f'entropy: {run.pruned} entries pruned from {BASELINE}')
    if run.updated:
        print(f'entropy: {run.updated} limits lowered in {BASELINE}')
    print(f'entropy {root}: {len(tree.files)} files, {run.fails} failures')
    print('RESULT ' + ('PASS' if not run.fails else f'FAIL ({run.fails})'))
    return 1 if run.fails else 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prune', action='store_true', help='drop the baseline entries that no longer apply, then check')
    ap.add_argument('--update', action='store_true', help='write the limits that went down, then check')
    ap.add_argument('--base', metavar='REF', help='the baseline to compare caps with: a git ref of DIR, or a file')
    ap.add_argument('-v', '--verbose', action='store_true', help='also the largest files and every silent catch')
    ap.add_argument('dir', nargs='?', default=ROOT)
    a = ap.parse_args(argv)
    root = os.path.abspath(a.dir)
    return check(root, a.prune, a.update, base_record(root, a.base) if a.base else None, a.verbose)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
