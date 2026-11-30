"""The read-only command classifier's cases: which programs a snapshot may run, and with which options (#382).

The classifier is `caminus.ember.resident.allowlist` (split out of runtime.py, which is at its line cap); these are
its cases, moved out of test_resident.py onto the file of the code they test (ENTROPY.md, "The limits": a file at
its cap is split, not grown). They need no fixtures: each one calls `read_only_command` on a command line.

Run it alone: `python -I tests/ember/test_allowlist.py --scratch DIR` (the scratch directory goes unused: the rules
are pure, and a case that is not pure says so in its own comment).
"""
from pathlib import Path
import sys
import unittest

# `python -I` drops the script's own directory from sys.path and ignores PYTHONPATH (ci_cpu runs every suite that
# way), so the package under test is named explicitly, exactly as test_resident puts it on.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python'))


class Allowlist(unittest.TestCase):
    def test_read_only_commands_cannot_run_programs(self):
        # the filter is the only thing keeping a child's terminal read-only (#382 review): tar's checkpoint actions
        # and compress programs, git grep -O and git ls-remote --upload-pack ran a script through it.
        from caminus.ember.resident.runtime import read_only_command as ro
        for cmd in ("tar -tf t.tar --checkpoint=1 '--checkpoint-action=exec=touch tar_pwned'",
                    'tar -tf x --checkpoint-action=exec=sh',
                    'tar -Iprog -cf out.tar x',
                    'tar --use-compress-program=prog -cf out.tar x',
                    'git grep -Oprog x',
                    'git grep --open-files-in-pager=sh x',
                    'git ls-remote --upload-pack=prog origin',
                    'git ls-remote --rsh-command=prog origin',
                    # a GPU reset takes the owner's monitors or their model down (#382 review: READ_ONLY held
                    # rocm-smi and amd-smi whole, so any flag at all classified as a read)
                    'amd-smi reset -g 0',
                    'amd-smi set -g 0 --fan 100',
                    'amd-smi partition set -g 0',
                    'rocm-smi --gpureset -d 0',
                    'rocm-smi --resetclocks',
                    'rocm-smi --setfan 100',
                    'rocm-smi -d 0 --setpoweroverdrive 200',
                    # flags that write a file or run a program on read-only programs (#382 review, third round)
                    'git log --output=x',
                    'git log --out=x',              # (git abbreviates long options: --out= is --output=)
                    'git log --ext-diff',
                    'git show --textconv HEAD',
                    'git cat-file --filters blob HEAD:f',
                    'git grep --textconv x',
                    'git grep --op=sh x',
                    'awk \'BEGIN{system("touch awk_pwned")}\' f',
                    'awk \'{print | "sh"}\' f',
                    'rg --pre sh x',
                    'rg --hostname-bin sh x',
                    'rg -z x',
                    'file -C -m x',
                    'file --compile -m x',
                    'file -z x.gz',
                    'date -s 2020-01-01',
                    'date --set=2020-01-01',
                    'date 010100002020',
                    # an attached value is the rest of its own word (GNU date sets the clock on the first one,
                    # verified), so the -s after it must still be read as a set (#382 review, fifth round)
                    'date -d2024-01-01 -s@1700000000',
                    'date -f/dev/null -s@1700000000',
                    'date -d2024-01-01 --unknown',
                    'date -d2024-01-01 --set=2020-01-01',
                    'date --rfc-3339',                # a required value that is missing
                    'date -d',                        # ...and one with no word left at all
                    # --plugin dlopens a shared object: verified live, `nm --plugin evil.so a.out` ran its constructor
                    'nm --plugin x.so a.out',
                    'nm --pl=x a.out',
                    'objdump --plugin x.so -d a.out',
                    'readelf --plugin=x.so -h a.out'):
            self.assertFalse(ro(cmd),cmd)
        for cmd in ('git grep -n marker f.txt','git ls-remote origin','test -f f.txt',
                    'git log -1 --stat','git show HEAD','git cat-file -p HEAD','git grep -n x',
                    'rocm-smi','rocm-smi -a --json','rocm-smi -d 0 --showtemp','rocm-smi --showuse',
                    'amd-smi list','amd-smi static --clock','amd-smi metric -g 0 --temp',
                    'awk \'{print $1}\' f','awk -F: \'NR==2\' f','rg -n x','rg -n x f.txt',
                    'file x','file -b x','date','date -u','date +%F','date -d yesterday','date -r f','date -Iseconds',
                    'date --iso-8601','date -d2024-01-01 -u','date -d 2024-01-01 -u','date --date=2024-01-01 -u',
                    'date -I seconds','date --iso-8601=seconds','date --iso-8601 seconds','date --date 2024-01-01 +%F',
                    'date --resolution','date --rfc-3339=seconds','date -f /dev/null','date -ur f',
                    'sed -n 1p f','nm a.out','objdump -d a.out','readelf -h a.out'):
            self.assertTrue(ro(cmd),cmd)

    def test_read_only_allow_lists_refuse_abbreviations_and_clusters(self):
        # #382 review, fourth round: a deny-list can only lose. getopt accepts any unambiguous abbreviation of a long
        # name (`tar --use=` is --use-compress-program, `--rsh=` is --rsh-command) and a short cluster can hide an
        # option (`git grep -iOprog`). So each program names the options a read may pass and every other word - an
        # unlisted flag, an abbreviation, a cluster with one unlisted letter - is a change. These are the review's
        # reproductions, then an abbreviation of each long option the old deny-lists knew by full name.
        from caminus.ember.resident.runtime import read_only_command as ro
        for cmd in ("tar --use=sh -cf out.tar x", "tar --rsh=sh -cf out.tar x",
                    "tar --rmt-command=sh -cf out.tar x", "tar --index-file=/tmp/x -cf out.tar x",
                    "git grep -iO'prog' x", 'git grep -iOprog x',
                    # tar did all of these through a listing form; it is not a read at all now
                    'tar -tf x.tar', 'tar -tf x.tar --checkpoint=1 --checkpoint-action=exec=sh', 'tar -Iprog -cf o x',
                    # abbreviations of each long option the third round refused by its full spelling
                    'git log --out=x', 'git log --o=x', 'git log --ext-d=x', 'git show --textc HEAD',
                    'git cat-file --filter blob HEAD:f', 'git grep --op=sh x', 'git log --exec=x',
                    'git log --upload-p=x', 'git log --show-sign=x', 'git log -1 --no-ext-dif',
                    'rg --pre sh x', 'rg --pr=sh x', 'rg --hostname-bin sh x', 'rg --search-zip x', 'rg --search-z',
                    'file --comp -m x', 'file --uncomp x.gz', 'nm --plug=x.so a.out', 'objdump --pl x.so -d a.out',
                    'sort --out=/x/f in', 'sort --compress-p=sh in', 'sort --compress=sh in',
                    'xxd --revert dump bin', 'xxd -rp dump bin', 'xxd -r dump bin',
                    'unzip --he x.zip',               # (a lone --help lists nothing)
                    # a value-taking long name whose value begins with '-', and a cluster that hides a refused letter
                    'sort --output -x in', 'ls -laZ', 'head -5n f',
                    # operands that are not read: a second file is the output the program writes
                    'uniq a b', 'xxd a b',
                    # git subcommands that write, and a bare git
                    'git', 'git add x', 'git commit -m x', 'git checkout -b y', 'git branch newname', 'git branch -D main',
                    'git remote add x y', 'git remote set-url origin z', 'git stash', 'git reflog expire --all',
                    # fourth round (#382 review): a binutils @file expands into options, so @opts is --plugin;
                    # xxd stops its options at the first operand, so `xxd f -p` writes ./-p; and a flag that
                    # takes no value (or an optional one) must not swallow the next flag
                    'nm @opts a.out', 'objdump @opts -d a.out', 'readelf @opts a.out', 'strings @opts a.out',
                    'xxd f -p', 'xxd f -u', 'xxd f -l 4',
                    'git log --relative-date --ext-diff', 'git log --standard-notes --ext-diff',
                    'git diff -C --ext-diff', 'git log -U --ext-diff', 'git show -C --textconv'):
            self.assertFalse(ro(cmd),cmd)
        # and the reads these programs really do, including clustered short flags, `--` before a dash operand, and
        # explicit no-<driver> options (which turn a driver off rather than run one)
        for cmd in ('git grep -in x', 'git grep -n -- -x f', 'grep -- -x f', 'git log --no-ext-diff -1',
                    'git diff --no-textconv --stat', 'git log --oneline -5', 'git log --pretty=oneline -3',
                    'sort -rn in', 'sort -k2,2 -t, in', 'sort --reverse in', 'xxd -l 64 f', 'xxd -s 16 -c 8 f',
                    'uniq -c f', 'uniq -f 1 f', 'cut -d: -f1 f', 'fold -w 40 f', 'file -b x', 'file --mime-type x',
                    'find . -maxdepth 2 -name "*.py"', 'find . -type f -newer a', 'ls --color=never -la',
                    'head -n 20 f', 'head -5 f', 'tail -n 5 f', 'unzip -l x.zip', '7z l x.7z',
                    'git status --porcelain', 'git branch -a', 'git branch --list', 'git remote -v',
                    'git remote show origin', 'git rev-parse --short HEAD', 'git describe --tags --always',
                    'date -u', 'date +%F', 'date -d yesterday', 'date --iso-8601', 'ps aux', 'df -h', 'du -sh .',
                    'free -h', 'readelf -h a.out', 'objdump -d a.out', 'nm a.out', 'strings -n 4 a.out',
                    # fourth round: reads these refusals must not break - an attached optional value, a value
                    # that is a plain word, an @ operand for a program that does not expand one, and -p before
                    # the file (xxd's own flag order)
                    'xxd -p f', 'xxd -u -l 8 f', 'git log -U5', 'git log -U 5', 'git diff -C2', 'git diff -C 2',
                    'git log --relative-date', 'git log --relative-date=short', 'git log --standard-notes',
                    'git log --oneline --relative-date -5', 'grep @x f', 'ls @x', 'git blame -L 1,5 f'):
            self.assertTrue(ro(cmd),cmd)

    def test_jq_and_a_literal_brace_group_are_reads_and_tar_stays_out(self):
        # the fifth round's probe found six read-only forms refused (#382 review, P2). Three are reads and are now
        # reads: `jq . f` and `jq -r . f` (jq writes only to stdout - it has no output-file option, and `>` is
        # CHANGING), and `awk {print} f` (bash expands `{a,b}` and `{1..3}` and nothing else, so `{print}` reaches
        # awk as written). The other three stay refused, and the test states why so a later round does not
        # re-derive it: `tar` was dropped on purpose (listing needs -z/-j/-J/-Z, each runs a decompressor, and its
        # option surface is the largest of all); `env` runs the program it names; `awk -f` runs a script this
        # classifier cannot read, which may call system().
        from caminus.ember.resident.runtime import read_only_command as ro
        for cmd in ('jq . f', 'jq -r . f', 'jq -c . f | head', 'jq --indent 2 . f', 'jq .',
                    'awk {print} f', "awk '{print}' f", "awk 'NR==2' f"):
            self.assertTrue(ro(cmd),cmd)
        for cmd in ('tar -tf f.tar', 'env ls', 'env rm -rf d', 'awk -f prog.awk f',
                    # a group the shell would expand is a word list, not one word, and stays refused
                    'awk {a,b} f', 'awk {1..3} f', 'echo {a,b}', 'awk {print f',
                    # and a group skipped whole must not carry what the loop refuses outside it: the shell expands
                    # `$1` in `awk {print $1} f`, and a `$` read into the program could be `system("...")`
                    'awk {print $1} f', 'awk {print $PATH} f', 'awk {print `id`} f', 'awk {print *} f',
                    # and nothing above widened the write side: jq has no output file, a brace group hides no flag
                    'jq . f > o', 'tar -xf f.tar', 'tar -tf f.tar --to-command=sh'):
            self.assertFalse(ro(cmd),cmd)

    def test_a_clustered_xxd_letter_cannot_smuggle_an_output_file(self):
        # `xxd -ps in out` was a read: `s` takes a value, so `-ps` swallowed `in` and one operand was left, which
        # xxd reads as its output file (#382 review, P1). A value letter takes the next word only when it is that
        # letter alone - xxd's own `-s 16` - and never inside a cluster, where it means a flag.
        from caminus.ember.resident.runtime import read_only_command as ro
        for cmd in ('xxd -ps in out','xxd -p in out','xxd -a in out','xxd -ps 4 f','xxd -rp dump bin',
                    'xxd a b','xxd -c 8 in out'):
            self.assertFalse(ro(cmd),cmd)
        for cmd in ('xxd f','xxd -p f','xxd -s 16 f','xxd -s4 f','xxd -ps4 f','xxd -l 64 f','xxd -p -s 4 f'):
            self.assertTrue(ro(cmd),cmd)

    def test_grep_and_rg_context_flags_are_still_reads(self):
        # `A` was a bare flag for grep and, for rg, in both the bare-flag and the value letters, the bare one
        # winning: `grep -A3` and `rg -A3` read as changes once the allow-lists took over (#382 review, P2). A/B/C
        # (and rg's M/T) take a value, so a cluster that ends in one is a read.
        from caminus.ember.resident.runtime import read_only_command as ro
        for cmd in ('grep -A3 x f','grep -A 3 x f','grep -B1 x f','grep -C2 x f','grep -a x f',
                    'rg -A3 x f','rg -B3 x f','rg -C3 x f','rg -A 3 x f','rg -M80 x f','rg -Tpy x f'):
            self.assertTrue(ro(cmd),cmd)
        # and the flags that write stay refused
        for cmd in ('grep -o x f > out','sort --out=/x/f in','xxd -ps in out'):
            self.assertFalse(ro(cmd),cmd)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--scratch', required=True); ap.add_argument('-k', action='append', default=[])
    A = ap.parse_args()
    result = unittest.main(argv=[__import__('sys').argv[0]] + [x for pat in A.k for x in ('-k', pat)], exit=False).result
    print('RESULT', 'PASS' if result.wasSuccessful() else 'FAIL')
    raise SystemExit(not result.wasSuccessful())
