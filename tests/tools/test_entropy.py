"""tools/entropy.py on small trees made here (CPU; the fields cases run `go`, the --base REF cases `git` in a repository
made here), then on this tree: each check's
PASS and FAIL, the baseline, --prune, the limits and --update; last, that the repository itself passes (its FAIL lines
are printed as the tool wrote them).

  python -I tests/tools/test_entropy.py --scratch <a new directory>

Cases: a clean tree (names that match the end of a path, a pattern, a brace list, a fenced command; a module, a
placeholder, a project's name and a skipped doc are not read as paths); a doc naming a missing path under a top-level
directory, as a source name in a code span and in a fenced block; the baseline accepting them by name; a listed entry
that no longer applies, and a listed doc that is gone, failing until --prune drops them; --prune adding nothing; a test,
a tool and a benchmark nothing names (naming itself does not count, a short stem needs the whole file name, a
run_all.py directory is discovered); two files with the same bytes, a declared pair, a declared pair that differs, and
what is not a copy (test data, a link, a small file); the limits: a file at its cap and one line over it, the default cap,
an excluded file, a value that went down (printed, written by --update, an entry under the default dropped, a reason kept
while the cap stays above --base's, dropped at or under it), --update on a failed run writing nothing, a cap raised
against --base (a file, or a git ref: a commit without a baseline compares nothing, an unreadable one fails) without a
reason, with one and with an empty one; a struct's fields at its cap and one more, a struct that is gone, a new struct
against --base, an excluded struct; the broad and silent catches by ast (a string or comment saying `except Exception` is not one, a handler that
logs or raises is not silent), over their caps, -v's file:line list and the tests' uncapped counts."""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
ENTROPY = os.path.join(ROOT, 'tools', 'entropy.py')

ap = argparse.ArgumentParser(); ap.add_argument('--scratch', required=True); A = ap.parse_args()
S = os.path.join(A.scratch, 'entropy')
if os.path.exists(S):
    raise SystemExit(f'test_entropy: {S} exists (a new --scratch directory)')
os.makedirs(S)
FAILS, N = [], [0]


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what, flush=True)
    if not ok: FAILS.append(what)


def tree(files, base=None):
    """a new tree under the scratch directory from {path: text}, with a baseline when one is given"""
    N[0] += 1
    d = os.path.join(S, f'tree-{N[0]}')
    for p, text in dict(files, **({'tools/entropy.json': json.dumps(base)} if base is not None else {})).items():
        os.makedirs(os.path.dirname(os.path.join(d, p)), exist_ok=True)
        with open(os.path.join(d, p), 'w') as f: f.write(text)
    return d


def run(d, *args):
    r = subprocess.run([sys.executable, '-I', ENTROPY, *args, d], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def fails(out, key): return [l for l in out.splitlines() if l.startswith(f'FAIL {key}:')]
def listed(d): return json.load(open(os.path.join(d, 'tools', 'entropy.json')))


GOOD = {
    'README.md': 'See `engine/k3.py`, python/pkg/engine/k3.py, tests/*.py, `k3_{a,b}.hip` and docs/a.md.\n'
                 '`pkg.device.hip` is a module, `DIR/out.py` a placeholder, llama.cpp and `llama.cpp` a project, `notes/x.md` yours.\n'
                 '```\n./build.sh && python -I tools/run.py\n```\n',
    'CHANGELOG.md': '0.1 removed tools/long_gone.py.\n',
    'build.sh': '', 'docs/a.md': 'plain\n', 'python/pkg/engine/k3.py': '', 'kernels/k3_a.hip': '', 'kernels/k3_b.hip': '',
    'tools/run.py': '# runs tests/test_a.py\n', 'tests/test_a.py': '', 'tests/serve/run_all.py': '', 'tests/serve/test_found.py': '',
}

# ---- a clean tree
rc, out = run(tree(GOOD))
check(rc == 0 and 'RESULT PASS' in out and out.count('\nPASS ') + out.startswith('PASS ') == 6, 'a clean tree passes its six checks')

# ---- refs
dead = dict(GOOD, **{'README.md': GOOD['README.md'] + 'Also `engine/gone.py` and docs/none.md.\n```\n./missing.sh\n```\n'})
rc, out = run(tree(dead))
got = fails(out, 'refs')
check(rc == 1 and len(got) == 3 and 'README.md:6: names engine/gone.py' in out and 'names docs/none.md' in out
      and 'README.md:8: names missing.sh' in out, 'a missing path fails by doc and line: under a top-level directory, in a code span, in a fenced block')
known = {'refs': {'README.md': ['docs/none.md', 'engine/gone.py', 'missing.sh']}}
rc, out = run(tree(dead, known))
check(rc == 0 and '3 known dead' in out, 'the baseline accepts the dead names it lists')
stale = {'refs': {'README.md': ['engine/gone.py'], 'gone.md': ['x.py']}, 'orphans': ['tools/old.py']}
d = tree(GOOD, stale)
rc, out = run(d)
check(rc == 1 and len(fails(out, 'refs')) == 2 and len(fails(out, 'orphans')) == 1 and out.count('--prune') == 3,
      'a listed entry that no longer applies fails, a listed doc that is gone too')
rc, out = run(d, '--prune')
check(rc == 0 and '3 entries pruned' in out and listed(d) == {'orphans': [], 'refs': {}}, '--prune drops them and the tree passes')
d = tree(dead, {'refs': {'README.md': ['engine/gone.py', 'engine/fixed.py']}})
rc, out = run(d, '--prune')
check(rc == 1 and len(fails(out, 'refs')) == 2 and listed(d)['refs'] == {'README.md': ['engine/gone.py']},
      '--prune adds nothing: the unlisted dead names still fail')

# ---- orphans
lone = dict(GOOD, **{'tools/lonely.py': '# python -I tools/lonely.py\n', 'tests/test_b.py': '', 'benchmarks/probe.hip': '',
                     'tools/tui.py': '', 'docs/a.md': 'the tui and the probe\n'})
rc, out = run(tree(lone))
check(rc == 1 and sorted(l.split()[2].rstrip(':') for l in fails(out, 'orphans')) ==
      ['benchmarks/probe.hip', 'tests/test_b.py', 'tools/lonely.py', 'tools/tui.py'] and 'delete it' in out,
      'a test, a tool and a benchmark nothing names fail (naming itself does not count; a short stem is not a name)')
named = dict(lone, **{'docs/a.md': 'tools/lonely.py, tui.py, test_b and probe.hip\n'})
rc, out = run(tree(named))
check(rc == 0, 'each passes once another file names it')
rc, out = run(tree(lone, {'orphans': ['benchmarks/probe.hip', 'tests/test_b.py', 'tools/lonely.py', 'tools/tui.py']}))
check(rc == 0 and '4 known orphans' in out, 'the baseline accepts the orphans it lists')

# ---- copies
body = 'the same rules\n' * 40
two = dict(GOOD, **{'packaging/rules.md': body, 'python/pkg/share/rules.md': body, 'tests/data/a.txt': body, 'panel/testdata/b.txt': body,
                    'docs/small-1.md': 'x\n', 'docs/small-2.md': 'x\n'})
d = tree(two)
os.symlink('../python/pkg/share/rules.md', os.path.join(d, 'tools', 'rules.md'))
rc, out = run(d)
check(rc == 1 and len(fails(out, 'copies')) == 1 and 'packaging/rules.md and python/pkg/share/rules.md are the same bytes' in out
      and 'delete one or make it a link' in out, 'two files with the same bytes fail; test data, a link and small files are not copies')
pair = {'copies': [['packaging/rules.md', 'python/pkg/share/rules.md']]}
rc, out = run(tree(two, pair))
check(rc == 0 and '1 declared pairs' in out, 'a declared pair passes while it is equal')
rc, out = run(tree(dict(two, **{'packaging/rules.md': body + 'and one more\n'}), pair))
check(rc == 1 and 'are declared copies and differ' in out, 'a declared pair that differs fails')

# ---- lines
def nl(n): return ''.join(f'x{i}\n' for i in range(n))
def cap(n, **r): return dict(cap=n, **r)
def lim(files, default=30, **more): return {'limits': dict({'lines': {'default': cap(default), 'files': files},
                                                          'exclude': {'vendor/': 'vendored'}}, **more)}
LONG = dict(GOOD, **{'docs/long.md': nl(40), 'vendor/big.py': nl(50)})
rc, out = run(tree(LONG, lim({'docs/long.md': cap(40)})))
check(rc == 0 and 'PASS lines:' in out and 'LOWER' not in out, 'a file at its cap passes; an excluded file is not counted')
rc, out = run(tree(dict(LONG, **{'docs/long.md': nl(41)}), lim({'docs/long.md': cap(40)})))
check(rc == 1 and fails(out, 'lines') == ['FAIL lines: docs/long.md is 41, over its cap 40: split it: a file at its cap is split, not grown'],
      'a file one line over its cap fails, naming the file and both numbers')
rc, out = run(tree(dict(LONG, **{'docs/a.md': nl(30)}), lim({'docs/long.md': cap(40)})))
check(rc == 0, 'a file at the default cap passes')
rc, out = run(tree(dict(LONG, **{'docs/a.md': nl(31)}), lim({'docs/long.md': cap(40)})))
check(rc == 1 and 'FAIL lines: docs/a.md is 31 lines, over the default cap 30' in out, 'one line over the default cap fails')
d = tree(dict(LONG, **{'docs/long.md': nl(39)}), lim({'docs/long.md': cap(40)}))
rc, out = run(d)
check(rc == 0 and 'LOWER lines docs/long.md: 39, under its cap 40: record it (python -I tools/entropy.py --update)' in out
      and listed(d)['limits']['lines']['files'] == {'docs/long.md': cap(40)}, 'a value under its cap passes and prints the value to record')
rc, out = run(d, '--update')
check(rc == 0 and '1 limits lowered' in out and listed(d)['limits']['lines']['files'] == {'docs/long.md': cap(39)}, '--update writes it')
with open(os.path.join(d, 'docs', 'long.md'), 'w') as f: f.write(nl(25))
rc, out = run(d, '--update')
check(rc == 0 and listed(d)['limits']['lines']['files'] == {}, '--update drops an entry that the default cap covers')

# ---- a raised cap
B = os.path.join(S, 'base.json')
with open(B, 'w') as f: json.dump(lim({'docs/long.md': cap(40)}), f)
grown = dict(LONG, **{'docs/long.md': nl(41), 'docs/new.md': nl(39)})
rc, out = run(tree(grown, lim({'docs/long.md': cap(41), 'docs/new.md': cap(39)})), '--base', B)
check(rc == 1 and 'FAIL lines: docs/long.md: its cap went up from 40 to 41 with no "reason"' in out
      and 'FAIL lines: docs/new.md: its cap went up from 30 to 39' in out, 'a cap raised against --base without a reason fails (a new one too)')
rc, out = run(tree(grown, lim({'docs/long.md': cap(41, reason='one table, split in #9'), 'docs/new.md': cap(39, reason='data')})), '--base', B)
check(rc == 0 and 'RAISED lines docs/long.md: cap 41 (was 40): one table, split in #9' in out and 'RAISED lines docs/new.md: cap 39 (was 30): data' in out,
      'with a reason it passes, and the tool prints the cap and its reason')
rc, out = run(tree(grown, lim({'docs/long.md': cap(41, reason=' '), 'docs/new.md': cap(39, reason='data')})))
check(rc == 1 and 'FAIL lines: docs/long.md: its cap 41 has an empty "reason"' in out, 'an empty reason fails, with or without --base')
rc, out = run(tree(grown, lim({'docs/long.md': {'cap': '41'}, 'docs/new.md': cap(39, reason='data')})))
check(rc == 1 and 'a cap is {"cap": N}' in out, 'an entry that is not {"cap": N} fails')

# ---- --update and a reason
d = tree(dict(grown, **{'docs/long.md': nl(39), 'docs/new.md': nl(35)}),
         lim({'docs/long.md': cap(41, reason='one table'), 'docs/new.md': cap(39, reason='data')}))
rc, out = run(d, '--update', '--base', B)
check(rc == 0 and listed(d)['limits']['lines']['files'] == {'docs/long.md': cap(39), 'docs/new.md': cap(35, reason='data')},
      '--update keeps a reason while the lowered cap is above --base\'s (new.md: 35 > the default 30), drops it at or under (long.md: 39 <= 40)')
rc, out = run(d, '--base', B)
check(rc == 0 and 'RAISED lines docs/new.md: cap 35 (was 30): data' in out, 'so the lowered record passes its own --base check')
d = tree(dict(grown, **{'docs/long.md': nl(39)}), lim({'docs/long.md': cap(41, reason='one table'), 'docs/new.md': cap(39, reason='data')}))
rc, out = run(d, '--update')
check(rc == 0 and listed(d)['limits']['lines']['files']['docs/long.md'] == cap(39, reason='one table'), 'without --base, --update keeps the reason')
d = tree(dict(LONG, **{'docs/long.md': nl(39), 'docs/a.md': nl(31)}), lim({'docs/long.md': cap(40)}))
rc, out = run(d, '--update')
check(rc == 1 and 'writes no limit' in out and listed(d)['limits']['lines']['files'] == {'docs/long.md': cap(40)},
      '--update on a run that fails writes nothing')

# ---- --base REF: a git ref
G = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1')
def git(d, *args): return subprocess.run(['git', '-C', d, '-c', 'user.name=t', '-c', 'user.email=t@t.invalid', *args],
                                         capture_output=True, text=True, env=G, check=True).stdout
d = tree(LONG, lim({'docs/long.md': cap(40)}))
git(d, 'init', '-q'); git(d, 'add', 'README.md'); git(d, 'commit', '-q', '-m', 'one'); git(d, 'add', '-A'); git(d, 'commit', '-q', '-m', 'two')
with open(os.path.join(d, 'docs', 'long.md'), 'w') as f: f.write(nl(41))
with open(os.path.join(d, 'tools', 'entropy.json'), 'w') as f: json.dump(lim({'docs/long.md': cap(41)}), f)
rc, out = run(d, '--base', 'HEAD')
check(rc == 1 and 'FAIL lines: docs/long.md: its cap went up from 40 to 41' in out, 'a cap raised against a git ref without a reason fails')
rc, out = run(d, '--base', 'HEAD~1')
check(rc == 0 and '--base HEAD~1 records no limits: no cap is compared with it' in out, 'a commit without a baseline compares nothing, and says so')
rc, out = run(d, '--base', 'nosuch')
check(rc == 1 and 'is neither a file nor a commit' in out, 'a ref that is not a commit fails')
blob = git(d, 'rev-parse', 'HEAD:tools/entropy.json').strip()
os.remove(os.path.join(d, '.git', 'objects', blob[:2], blob[2:]))
rc, out = run(d, '--base', 'HEAD')
check(rc == 1 and 'git show failed' in out, 'a baseline git cannot read fails loudly, never compares nothing')

# ---- fields (go/ast)
GO = 'package p\n\ntype big struct {\n\ta, b int\n\tc    string // d int\n\tfmt.Stringer\n\tf struct{ g, h int }\n}\n'
F = {'limits': {'fields': {'panel/x.go': {'big': cap(5)}}}}
rc, out = run(tree(dict(GOOD, **{'panel/x.go': GO}), F))
check(rc == 0 and 'PASS fields: big (panel/x.go) 5, none over its cap' in out,
      'a struct at its cap passes (two names are two fields, an embedded type one, a comment none, a nested struct one)')
rc, out = run(tree(dict(GOOD, **{'panel/x.go': GO.replace('\tc ', '\te    bool\n\tc ')}), F))
check(rc == 1 and fails(out, 'fields') == ['FAIL fields: big (panel/x.go) is 6, over its cap 5: take one out first (a cap is raised '
                                           'only by hand, with a "reason")'], 'a new field over the cap fails, naming the struct and both numbers')
rc, out = run(tree(dict(GOOD, **{'panel/x.go': GO.replace('type big', 'type large')}), F))
check(rc == 1 and 'has no struct type big' in out, 'a listed struct that is gone fails')
B2 = os.path.join(S, 'base-fields.json')
with open(B2, 'w') as f: json.dump({'limits': {}}, f)
rc, out = run(tree(dict(GOOD, **{'panel/x.go': GO}), F), '--base', B2)
check(rc == 1 and 'FAIL fields: big (panel/x.go): its cap 5 is new against --base with no "reason"' in out, 'a new struct against --base needs a reason')
rc, out = run(tree(dict(GOOD, **{'panel/x.go': GO}), {'limits': {'fields': {'panel/x.go': {'big': cap(5, reason='split from y')}}}}), '--base', B2)
check(rc == 0 and 'RAISED fields big (panel/x.go): cap 5 (new): split from y' in out, 'with one it passes and is printed')
rc, out = run(tree(dict(GOOD, **{'panel/x.go': GO}), {'limits': {'fields': {'panel/x.go': {'big': cap(1)}}, 'exclude': {'panel/': 'generated'}}}))
check(rc == 0 and 'PASS fields: no struct listed' in out, 'an excluded file\'s struct is not counted')

# ---- catches (ast)
SAID = 'S = "except Exception: pass"\n# except Exception:\n#     pass\n'
LOGS = 'import logging\ntry:\n    x = 1\nexcept Exception as e:\n    logging.warning("x: %s", e)\n'
QUIET = 'try:\n    x = 1\nexcept Exception:\n    pass\n'
C = {'limits': {'catches': {'source': ['python/'], 'tests': ['tests/'], 'broad': cap(1), 'silent': cap(0)}}}
rc, out = run(tree(dict(GOOD, **{'python/pkg/a.py': SAID + LOGS}), C))
check(rc == 0 and 'shipped Python (python/) 1 broad and 0 silent, none over its cap' in out,
      'a handler that logs is broad, not silent; a string or comment saying "except Exception" is not a handler')
d = tree(dict(GOOD, **{'python/pkg/a.py': SAID + QUIET, 'tests/test_a.py': QUIET}), C)
rc, out = run(d, '-v')
check(rc == 1 and fails(out, 'catches') == ['FAIL catches: silent in python/ is 1, over its cap 0: take one out first (a cap is '
                                            'raised only by hand, with a "reason")'] and '  python/pkg/a.py:6' in out
      and '  tests/test_a.py:3' in out, 'a new silent catch fails; -v lists it by file:line, the tests\' too')
FORMS = ('def f(xs):\n'
         '    for x in xs:\n'
         '        try: pass\n        except: continue\n'                             # silent: bare, continue
         '    try: pass\n    except (ValueError, Exception): return -1\n'          # silent: in a tuple, a constant
         '    try: pass\n    except BaseException: return [], {}\n'                # silent: empty literals
         '    try: pass\n    except Exception: ...\n'                              # silent
         '    try: pass\n    except Exception: raise\n'                            # broad, not silent
         '    try: pass\n    except Exception: return [1]\n'                       # broad, not silent
         '    try: pass\n    except ValueError: pass\n')                           # neither
rc, out = run(tree(dict(GOOD, **{'python/pkg/a.py': FORMS, 'tests/test_a.py': QUIET + LOGS}),
                   {'limits': {'catches': dict(C['limits']['catches'], broad=cap(6), silent=cap(4))}}))
check(rc == 0 and '(python/) 6 broad and 4 silent' in out and 'tests (tests/) 2 broad and 1 silent, not capped' in out,
      'bare, BaseException and a tuple are broad; continue, a constant, empty literals and ... are silent; the tests are counted')

# ---- this tree
rc, out = run(ROOT)
print('\n'.join(l for l in out.splitlines() if l.startswith('FAIL ')), end='\n' if rc else '', flush=True)
check(rc == 0, 'this tree: ' + next((l for l in out.splitlines() if l.startswith('entropy ')), out.strip()[-200:]))

print('RESULT PASS' if not FAILS else f'RESULT FAIL ({len(FAILS)})')
sys.exit(0 if not FAILS else 1)
