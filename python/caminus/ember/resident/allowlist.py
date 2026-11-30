"""The read-only command allowlist: which programs a snapshot may run, and with which exact options (#382).

Split out of runtime.py, which is at its line cap (ENTROPY.md, "The limits"): the classifier is one subject and a file
of its own, and everyone who asks "may this command change something?" imports `read_only_command` from here (runtime
re-exports it, so its own callers and their tests are unchanged)."""
import re
import shlex


# binutils programs that expand an @file operand into more options: `nm @opts` read --plugin out of a file, so the
# plugin loaded although no option was spelled (#382 review). An @ operand is refused for these, whatever it names.
AT_FILE = frozenset(('nm', 'objdump', 'readelf', 'strings', 'addr2line', 'c++filt', 'elfedit', 'gprof', 'size'))


class _Allow:
    """The exact options one read-only program may be given (#382 review, fourth round).

    A deny-list of dangerous spellings lost three rounds: tar accepts `--use=` and `--rsh=` as abbreviations of
    --use-compress-program and --rsh-command, --rmt-command and --index-file (which writes a file) were never
    listed, and `git grep -iOprog` hid -O in a short cluster. So every program now names each option a read may
    pass, and every other word - an unlisted flag, an abbreviated long name, a short cluster with an unlisted
    letter - counts as a change. A flag's value is not inspected: it is the next word, exactly as getopt(3)
    hands it to the program. `tar` is gone: listing needs -z / -j / -J / -Z, each of which makes tar run a
    decompressor, and its option surface is the largest of all. `unzip -l`, `7z l` and `jq` still read.
    """
    __slots__ = ('short', 'short_value', 'short_opt', 'long', 'long_value', 'long_opt', 'max_operands', 'first',
                 'numbers', 'require', 'dash', 'stop_at_operand', 'alone_value')

    def __init__(self, short='', short_value='', long=(), long_value=(), long_opt=(), max_operands=None,
                 first=None, numbers=False, require=(), dash=False, short_opt='', stop_at_operand=False,
                 alone_value=''):
        self.short = frozenset(short)
        self.short_value = frozenset(short_value)
        # a letter whose value may only be attached (-U5, -C2): the next word is never skipped as its value, because
        # the program reads a bare -U / -C as the flag and then treats that word as an option of its own (#382 review:
        # `git diff -C --ext-diff` skipped --ext-diff as -C's value)
        self.short_opt = frozenset(short_opt)
        # a letter that takes the next word only as a word of its own (-s 16): inside a cluster the rest of the word
        # is its value and a later word is an operand, which is how xxd reads `-ps in out` (#382 review: read as
        # `-p -s in`, one operand, so the fence called `out` an operand and let a real write through)
        self.alone_value = frozenset(alone_value)
        self.long = frozenset(long)
        self.long_value = frozenset(long_value)
        self.long_opt = frozenset(long_opt)     # bare or =VALUE (--porcelain, --color, --date)
        self.max_operands = max_operands
        self.first = frozenset(first) if first else None
        self.numbers = numbers                 # a bare -N count (head -5, git log -5)
        self.require = frozenset(require)      # at least one of these flags must appear (unzip lists with -l/-v/-Z)
        self.dash = dash                       # long names also take one dash (find -name, -type)
        # getopt(3) with '+' in its optstring (xxd) stops at the first operand: every later word is an operand to the
        # program, so `xxd f -p` names an output file called -p, not the -p flag (#382 review)
        self.stop_at_operand = stop_at_operand


_HELP = ('help', 'version')
# Every program a read-only command may name, with the flags it may be given. Not here: env, less, tree, xargs,
# timeout, nice, tee (they run a program or write a file by design); sed and awk have their own grammars below.
ALLOWED = {
    'ls': _Allow('aAbBcCdDfFgGhHiIklLmnNopqQrRsStTuUvxX1', 'Bqw', (
        'all', 'almost-all', 'author', 'classify', 'dereference', 'directory', 'dired', 'escape', 'file-type',
        'group-directories-first', 'hide', 'human-readable', 'hyperlink', 'ignore', 'ignore-backups',
        'indicator-style', 'inode', 'literal', 'no-group', 'numeric-uid-gid', 'quote-name', 'recursive', 'reverse',
        'show-control-chars', 'si', 'size', 'sort', 'tabsize', 'time', 'time-style', 'width', 'zero', 'context',
        *_HELP), ('block-size', 'color', 'colour', 'format', 'hide', 'hyperlink', 'ignore', 'indicator-style',
                  'quoting-style', 'sort', 'tabsize', 'time', 'time-style', 'width'), ('color', 'hyperlink')),
    'cat': _Allow('AbeEnstTuv', '', ('show-all', 'number-nonblank', 'show-ends', 'number', 'squeeze-blank',
                                     'show-tabs', 'show-nonprinting', *_HELP)),
    'head': _Allow('qvz', 'cn', ('lines', 'bytes', 'quiet', 'silent', 'verbose', 'zero-terminated', *_HELP),
                   numbers=True),
    'tail': _Allow('qvz', 'cn', ('lines', 'bytes', 'quiet', 'silent', 'verbose', 'zero-terminated', *_HELP),
                   numbers=True),                      # -f / -F / --pid: follow, never needed by a read
    'grep': _Allow('EFGPiyvwxclLoqsbHhnTZzrRdDIUa', 'efmABCD', (
        'basic-regexp', 'extended-regexp', 'fixed-strings', 'perl-regexp', 'regexp', 'file', 'ignore-case',
        'no-ignore-case', 'invert-match', 'word-regexp', 'line-regexp', 'count', 'files-with-matches',
        'files-without-match', 'only-matching', 'quiet', 'silent', 'no-messages', 'line-number', 'with-filename',
        'no-filename', 'label', 'line-buffered', 'binary-files', 'text', 'binary', 'directories', 'devices',
        'include', 'exclude', 'exclude-from', 'exclude-dir', 'null', 'null-data', 'color', 'colour',
        'initial-tab', 'byte-offset', 'only-matching', 'group-separator', 'no-group-separator', 'mmap',
        'recursive', 'dereference-recursive', 'dereference', 'no-dereference', 'after-context', 'before-context',
        'context', 'max-count', *_HELP), ('after-context', 'before-context', 'context', 'label', 'binary-files',
                                          'directories', 'devices', 'include', 'exclude', 'exclude-from',
                                          'exclude-dir', 'group-separator'), ('color', 'colour', 'binary-files')),
    # ABCMT take a value (-A3 / -C2 / -M80 / -Tpy), so they are not in the bare-flag letters: a bare-flag match is
    # tried first, and `rg -A3` was refused as a change while `rg -A 3` was a read (#382 review, P2)
    'rg': _Allow('abcdfhijklmnoqrsuvwxyDEFGHIJKLNOPQRSUVW', 'eABCMTfgjmtr',
                 ('files', 'files-with-matches', 'files-without-match', 'count', 'count-matches', 'line-number',
                  'column', 'no-line-number', 'no-column', 'ignore-case', 'smart-case', 'case-sensitive',
                  'word-regexp', 'line-regexp', 'invert-match', 'only-matching', 'quiet', 'max-count', 'regexp',
                  'file', 'glob', 'iglob', 'glob-case-insensitive', 'type', 'type-not', 'type-list', 'type-add',
                  'hidden', 'no-hidden', 'no-ignore', 'ignore', 'no-ignore-vcs', 'no-ignore-parent',
                  'no-ignore-global', 'no-ignore-dot', 'max-depth', 'max-filesize', 'threads', 'multiline',
                  'no-multiline', 'heading', 'no-heading', 'pretty', 'replace', 'trim', 'passthru', 'byte-offset',
                  'line-buffered', 'null', 'null-data', 'no-messages', 'binary', 'text', 'stats', 'debug',
                  'follow', 'no-follow', 'one-file-system', 'mmap', 'no-mmap', 'unrestricted', 'json', 'vimgrep',
                  'pcre2', 'no-pcre2', 'engine', 'crlf', 'no-crlf', 'no-require-git', 'no-config', *_HELP),
                 ('after-context', 'before-context', 'context', 'max-count', 'regexp', 'file', 'glob', 'iglob',
                  'type', 'type-not', 'type-add', 'max-depth', 'max-filesize', 'threads', 'replace',
                  'encoding', 'sort', 'sortr', 'colors', 'engine'), ('color',)),
    'find': _Allow('HLP', 'OD', (
        'help', 'version', 'maxdepth', 'mindepth', 'depth', 'mount', 'xdev', 'noleaf', 'follow', 'daystart',
        'nowarn', 'warn', 'ignore_readdir_race', 'noignore_readdir_race', 'name', 'iname', 'path', 'ipath',
        'wholename', 'iwholename', 'regex', 'iregex', 'type', 'xtype', 'size', 'mtime', 'atime', 'ctime',
        'mmin', 'amin', 'cmin', 'newer', 'anewer', 'cnewer', 'empty', 'perm', 'user', 'group', 'uid', 'gid',
        'nouser', 'nogroup', 'links', 'inum', 'samefile', 'lname', 'ilname', 'readable', 'writable',
        'executable', 'true', 'false', 'not', 'a', 'and', 'o', 'or', 'print', 'print0', 'ls', 'printf',
        'prune', 'quit', 'fstype', 'used', 'context', 'files0-from', 'regextype'), (),
        ('maxdepth', 'mindepth', 'size', 'mtime', 'atime', 'ctime', 'mmin', 'amin', 'cmin', 'newer', 'anewer',
         'cnewer', 'newerat', 'newerct', 'newermt', 'newerBt', 'perm', 'user', 'group', 'uid', 'gid', 'links',
         'inum', 'samefile', 'lname', 'ilname', 'fstype', 'used', 'context', 'files0-from', 'regextype',
         'printf', 'name', 'iname', 'path', 'ipath', 'wholename', 'iwholename', 'regex', 'iregex', 'type',
         'xtype'), dash=True),
    'wc': _Allow('clLmw', '', ('bytes', 'chars', 'lines', 'max-line-length', 'words', 'files0-from', *_HELP),
                 ('files0-from',)),
    'echo': _Allow('neE', '', _HELP),
    'printf': _Allow('', '', _HELP),
    'which': _Allow('as', '', ('all', 'skip-dot', 'skip-tilde', 'show-dot', 'show-tilde', 'tty-only', 'read-alias',
                               'skip-alias', 'read-functions', 'skip-functions', *_HELP)),
    'type': _Allow('atpPf', '', _HELP),
    'ps': _Allow('AaCdefGHhjlMNopPrsTtUuvXyZ', 'gOo', (
        'deselect', 'Group', 'group', 'pid', 'ppid', 'quick-pid', 'sid', 'tty', 'user', 'User', 'forest',
        'format', 'context', 'headers', 'no-headers', 'cols', 'columns', 'width', 'rows', 'lines', 'signames',
        'sort', 'help', 'version'), ('Group', 'group', 'pid', 'ppid', 'quick-pid', 'sid', 'tty', 'user', 'User',
                                     'format', 'cols', 'columns', 'width', 'rows', 'lines', 'sort')),
    'df': _Allow('aBhiHklPvT', 'tx', ('all', 'human-readable', 'si', 'inodes', 'local', 'no-sync', 'output',
                                      'portability', 'sync', 'total', 'print-type', *_HELP),
                 ('block-size', 'type', 'exclude-type'), ('output',)),
    'du': _Allow('0aAbcDhHklLmPsStvxX', 'Bdt', (
        'all', 'apparent-size', 'bytes', 'total', 'max-depth', 'human-readable', 'inodes', 'count-links',
        'dereference', 'dereference-args', 'no-dereference', 'separate-dirs', 'summarize', 'si',
        'one-file-system', 'null', 'exclude', 'exclude-from', 'files0-from', 'time', 'time-style', *_HELP),
                 ('block-size', 'max-depth', 'threshold', 'exclude', 'exclude-from', 'files0-from', 'time',
                  'time-style')),
    'stat': _Allow('Lt', 'cf', ('dereference', 'file-system', 'format', 'printf', 'terse', *_HELP),
                   ('format', 'printf')),
    'file': _Allow('bcdhiklLnpPrsv', 'efFm', (
        'brief', 'checking-printout', 'debug', 'dereference', 'exclude', 'exclude-quiet', 'extension',
        'files-from', 'keep-going', 'list', 'magic-file', 'mime', 'mime-encoding', 'mime-type', 'no-buffer',
        'no-dereference', 'no-pad', 'no-sandbox', 'parameter', 'preserve-date', 'print0', 'raw', 'special-files',
        'apple', *_HELP), ('files-from', 'magic-file', 'separator', 'exclude', 'extension')),
    'date': _Allow(),                       # checked by _date_sets: a bare operand sets the clock
    'id': _Allow('aGgnruUz', '', ('context', *_HELP)),
    'whoami': _Allow('', '', _HELP),
    'uname': _Allow('asnrvmpio', '', ('all', 'kernel-name', 'nodename', 'kernel-release', 'kernel-version',
                                      'machine', 'processor', 'hardware-platform', 'operating-system', *_HELP)),
    'free': _Allow('bkmghwvltsc', '', ('bytes', 'kibi', 'mebi', 'gibi', 'tebi', 'si', 'wide', 'low', 'human',
                                       'total', 'seconds', 'count', *_HELP), ('seconds', 'count')),
    'uptime': _Allow('ps', '', ('pretty', 'since', *_HELP)),
    'sleep': _Allow('', '', _HELP),
    'true': _Allow('', '', _HELP),
    'diff': _Allow('abBcCdDeEfFhiIlnNpPqrstTuvwWXyZ', 'CUF', (
        'normal', 'brief', 'ed', 'rcs', 'side-by-side', 'context', 'unified', 'expand-tabs', 'initial-tab',
        'tabsize', 'suppress-blank-empty', 'minimal', 'ignore-all-space', 'ignore-space-change',
        'ignore-space-at-eol', 'ignore-blank-lines', 'ignore-case', 'ignore-file-name-case',
        'no-ignore-file-name-case', 'ignore-matching-lines', 'ignore-tab-expansion', 'ignore-trailing-space',
        'ignore-cr-at-eol', 'strip-trailing-cr', 'text', 'new-file', 'unidirectional-new-file', 'recursive',
        'no-dereference', 'report-identical-files', 'starting-file', 'show-c-function', 'show-function-line',
        'speed-large-files', 'color', 'palette', 'left-column', 'suppress-common-lines', 'width', 'from-file',
        'to-file', 'label', 'ifdef', 'GTYPE-group-format', 'LTYPE-line-format', 'line-format', 'horizon-lines',
        'exclude', 'exclude-from', 'help', 'version'), ('tabsize', 'width', 'from-file', 'to-file', 'label',
                                                        'GTYPE-group-format', 'LTYPE-line-format', 'line-format',
                                                        'horizon-lines', 'exclude', 'exclude-from'),
                 ('color', 'palette')),
    'test': _Allow('bcdefghkLnp r sStuwxzOGN'.replace(' ', ''), '', ()),
    'cd': _Allow('LPe@', '', ()),
    'pwd': _Allow('LP', '', _HELP),
    'strings': _Allow('adfow', 'ntes U'.replace(' ', ''), (
        'all', 'data', 'print-file-name', 'bytes', 'radix', 'include-all-whitespace', 'encoding',
        'output-separator', 'unicode', *_HELP), ('bytes', 'radix', 'encoding', 'output-separator'),
                 ),
    'xxd': _Allow('abCdeEhipuv', 'clnosg', (
        'bits', 'cols', 'color', 'decimal', 'include', 'name', 'group', 'offset', 'seek', 'len', 'groupsize',
        'uppercase', 'help', 'version'), ('cols', 'len', 'offset', 'seek', 'groupsize', 'name', 'group'),
                 ('color',), max_operands=1, stop_at_operand=True, alone_value='clnosg'),
                 # -r / -R (rebuild a binary) not listed; a value letter takes the next word only as `-s 16`, so
                 # `xxd -ps in out` counts two operands and is refused (#382 review, P1)
    'od': _Allow('abc dDefhHiIlLoOsSvVxX'.replace(' ', ''), 'AjNStw', (
        'address-radix', 'skip-bytes', 'read-bytes', 'strings', 'format', 'output-duplicates', 'traditional',
        'endian', 'width', 'help', 'version'), ('address-radix', 'skip-bytes', 'read-bytes', 'strings', 'format',
                                                'endian', 'width')),
    'hexdump': _Allow('bcCdovx', 'efns', ('help', 'version'), ('format', 'format-file', 'length', 'skip')),
    'readelf': _Allow('aAcCdDeghHIjlLnPprRsStTuvVwWxXz', 'j', (
        'all', 'arch-specific', 'debug-dump', 'dyn-syms', 'dynamic', 'file-header', 'hex-dump', 'histogram',
        'notes', 'relocs', 'section-details', 'section-groups', 'section-headers', 'sections', 'segments',
        'string-dump', 'symbols', 'syms', 'unwind', 'version-info', 'wide', 'ctf', 'ctf-parent', 'ctf-strings',
        'ctf-symbols', 'dwarf-depth', 'dwarf-start', 'got-contents', 'lto-syms', 'no-demangle',
        'no-extra-sym-info', 'no-recurse-limit', 'recurse-limit', 'sym-base', 'unicode', *_HELP),
                  ('hex-dump', 'string-dump', 'section', 'dwarf-depth', 'dwarf-start', 'sym-base', 'ctf-parent',
                   'ctf-strings', 'ctf-symbols', 'got-contents'), ('debug-dump', 'arch-specific')),
    'objdump': _Allow('aCdDfFgGhHijLlmpPrRsStTvVwWxXzZ', 'AbmM', (
        'adjust-vma', 'all-headers', 'archive-headers', 'debugging', 'debugging-tags', 'decompress',
        'disassemble', 'disassemble-all', 'disassembler-color', 'disassembler-options', 'disassemble-zeroes',
        'dwarf', 'dwarf-check', 'dwarf-depth', 'dwarf-start', 'dynamic-reloc', 'dynamic-syms', 'file-headers',
        'file-offsets', 'file-start-context', 'full-contents', 'help', 'info', 'inlines', 'insn-width',
        'line-numbers', 'no-addresses', 'no-recurse-limit', 'prefix', 'prefix-addresses', 'prefix-strip',
        'private', 'private-headers', 'process-links', 'recurse-limit', 'reloc', 'section', 'show-all-symbols',
        'source', 'special-syms', 'stabs', 'start-address', 'stop-address', 'syms', 'unicode', 'version',
        'wide'), ('adjust-vma', 'architecture', 'disassembler-options', 'dwarf-depth', 'dwarf-start',
                  'insn-width', 'prefix', 'prefix-strip', 'section', 'start-address', 'stop-address'),
        ('disassembler-color', 'visualize-jumps')),
    'nm': _Allow('aABCDfghlnpPrSsUuvVWxz', 't', (
        'defined-only', 'extern-only', 'dynamic', 'debug-syms', 'demangle', 'no-demangle', 'format', 'print-size',
        'radix', 'line-numbers', 'no-sort', 'portability', 'reverse-sort', 'numeric-sort', 'size-sort',
        'sort-common', 'special-syms', 'synthetic', 'undefined-only', 'with-symbol-versions', *_HELP),
                 ('format', 'radix')),
    'sha256sum': _Allow('bclw', '', ('binary', 'check', 'quiet', 'status', 'warn', 'strict', 'zero', 'tag',
                                     'ignore-missing', *_HELP)),
    'sha1sum': _Allow('bclw', '', ('binary', 'check', 'quiet', 'status', 'warn', 'strict', 'zero', 'tag',
                                   'ignore-missing', *_HELP)),
    'md5sum': _Allow('bclw', '', ('binary', 'check', 'quiet', 'status', 'warn', 'strict', 'zero', 'tag',
                                  'ignore-missing', *_HELP)),
    'sort': _Allow('bCdfghimMnrRsVuVz', 'kStT', (
        'batch-size', 'buffer-size', 'check', 'check-silent', 'debug', 'dictionary-order', 'general-numeric-sort',
        'human-numeric-sort', 'ignore-case', 'ignore-leading-blanks', 'ignore-nonprinting', 'key', 'merge',
        'month-sort', 'numeric-sort', 'parallel', 'random-sort', 'random-source', 'reverse', 'stable', 'sort',
        'temporary-directory', 'unique', 'version-sort', 'zero-terminated', *_HELP),
                 ('batch-size', 'buffer-size', 'field-separator', 'files0-from', 'key', 'parallel', 'random-source',
                  'sort', 'temporary-directory')),
    'uniq': _Allow('cdDiu z'.replace(' ', ''), 'fsw', (
        'all-repeated', 'check-chars', 'count', 'group', 'ignore-case', 'repeated', 'skip-chars', 'skip-fields',
        'unique', 'zero-terminated', *_HELP), ('check-chars', 'skip-chars', 'skip-fields'), max_operands=1),
    'cut': _Allow('s', 'bcdf', ('complement', 'only-delimited', 'zero-terminated', 'output-delimiter', *_HELP),
                  ('bytes', 'characters', 'delimiter', 'fields', 'output-delimiter')),
    'tr': _Allow('cdst', '', ('complement', 'delete', 'squeeze-repeats', 'truncate-set1', *_HELP)),
    'basename': _Allow('az', 's', ('multiple', 'suffix', 'zero', *_HELP), ('suffix',)),
    'dirname': _Allow('z', '', ('zero', *_HELP)),
    'realpath': _Allow('eEmLqPsz', '', ('canonicalize', 'canonicalize-existing', 'canonicalize-missing', 'logical',
                                        'physical', 'quiet', 'strip', 'zero', 'relative-to', 'relative-base',
                                        *_HELP), ('relative-to', 'relative-base')),
    'nl': _Allow('p', 'bdfhilnsvw', (
        'body-numbering', 'section-delimiter', 'footer-numbering', 'header-numbering', 'join-blank-lines',
        'line-increment', 'no-renumber', 'number-format', 'number-separator', 'number-width',
        'starting-line-number', *_HELP), ('body-numbering', 'section-delimiter', 'footer-numbering',
                                          'header-numbering', 'join-blank-lines', 'line-increment', 'number-format',
                                          'number-separator', 'number-width', 'starting-line-number')),
    'tac': _Allow('br', 's', ('before', 'regex', 'separator', *_HELP), ('separator',)),
    'rev': _Allow('', '', _HELP),
    'cmp': _Allow('blsv', 'in', ('print-bytes', 'ignore-initial', 'print-chars', 'quiet', 'silent', 'verbose',
                                 *_HELP), ('ignore-initial', 'print-chars'), max_operands=2),
    'comm': _Allow('123', '', ('check-order', 'nocheck-order', 'total', 'zero-terminated', 'output-delimiter',
                               *_HELP), ('output-delimiter',), max_operands=2),
    'paste': _Allow('sz', 'd', ('serial', 'zero-terminated', 'delimiters', *_HELP), ('delimiters',)),
    'fold': _Allow('bs', 'w', ('bytes', 'characters', 'spaces', 'width', *_HELP), ('width',)),
    # archive listing only: any other subcommand extracts or writes (tar is gone: see _Allow)
    'unzip': _Allow('lvtqZ1', '', ('help',), require=('l', 'v', 'Z', 't')),
    # jq writes only to its stdout (no output-file option, and `>` is CHANGING); --indent / -L / -f / --arg* take
    # values, --rawfile and --slurpfile read a file into a variable. `jq . f` was refused as a change (#382 review)
    'jq': _Allow('nRscrjaSCMeVh', 'Lf', (
        'null-input', 'raw-input', 'slurp', 'compact-output', 'raw-output', 'raw-output0', 'join-output',
        'ascii-output', 'sort-keys', 'color-output', 'monochrome-output', 'tab', 'unbuffered', 'stream',
        'stream-errors', 'seq', 'args', 'jsonargs', 'exit-status', 'version', 'help', 'build-configuration'),
                 ('indent', 'library-path', 'from-file', 'arg', 'argjson', 'slurpfile', 'rawfile')),
    '7z': _Allow('', '', (), first=('l',)),
    # the GPUs are read with a known query flag only: a reset, a clock / fan / power set or a bad-page retirement
    # is a change, and a GPU reset can take the owner's monitors or their model down.
    'rocm-smi': _Allow('hval', 'd', (
        'all', 'json', 'showallinfo', 'showbus', 'showclocks', 'showenergycounter', 'showeeprom', 'showfan',
        'showfwinfo', 'showgpuclocks', 'showhw', 'showmaxpower', 'showmemclocks', 'showmeminfo', 'showmemvendor',
        'showpagesinfo', 'showpendingretirement', 'showperflevel', 'showpower', 'showproductname', 'showprofile',
        'showrasinfo', 'showreplaycount', 'showremappedrows', 'showretiredpages', 'showserial', 'showtemp',
        'showtopo', 'showuniqueid', 'showuse', 'showversion', 'showvoltage', 'showxgmierr', *_HELP),
                              ('device',)),
    'amd-smi': _Allow('hvgwin', '', (
        'json', 'csv', 'asic', 'bus', 'vbios', 'board', 'driver', 'ras', 'vram', 'pcie', 'clock', 'usage', 'temp',
        'power', 'voltage', 'limit', 'error', *_HELP), ('gpu', 'watch', 'interval', 'iterations'),
                       first=('version', 'list', 'monitor', 'static', 'metric', 'firmware', 'topology')),
}
# git's read subcommands, each with the flags it may be given. The review's `git grep -iOprog` cluster, `git log
# --out=x` (an abbreviation of --output) and --ext-diff / --textconv / --filters (they run a driver) are all
# refusals now: none of those names is below.
GIT = {
    '--version': _Allow('', '', (), max_operands=0),
    '--help': _Allow('', '', (), max_operands=0),
    'version': _Allow('', '', (), max_operands=0),
    'status': _Allow('sbvzu', '', ('short', 'branch', 'long', 'verbose', 'null', 'untracked-files', 'ignored',
                                   'ignore-submodules', 'column', 'no-column', 'ahead-behind', 'no-ahead-behind',
                                   'renames', 'no-renames', 'porcelain', 'show-stash', 'no-optional-locks', *_HELP),
                     (), ('porcelain', 'untracked-files', 'ignored', 'ignore-submodules', 'column'), max_operands=0),
    'log': _Allow('pucmszg', 'nSGL', (
        'oneline', 'graph', 'decorate', 'no-decorate', 'stat', 'shortstat', 'numstat', 'name-only', 'name-status',
        'summary', 'patch', 'no-patch', 'raw', 'abbrev-commit', 'no-abbrev-commit', 'full-history', 'first-parent',
        'merges', 'no-merges', 'reverse', 'all', 'not', 'branches', 'tags', 'remotes', 'no-walk', 'walk-reflogs',
        'topo-order', 'date-order', 'author-date-order', 'ancestry-path', 'simplify-by-decoration', 'dense',
        'sparse', 'boundary', 'left-right', 'cherry-pick', 'source', 'use-mailmap', 'no-use-mailmap',
        'relative-date', 'notes', 'no-notes', 'show-notes', 'standard-notes', 'no-standard-notes', 'max-count',
        'skip', 'since', 'since-as-filter', 'until', 'after', 'before', 'author', 'committer', 'grep', 'all-match',
        'invert-grep', 'regexp-ignore-case', 'basic-regexp', 'extended-regexp', 'fixed-strings', 'perl-regexp',
        'encoding', 'expand-tabs', 'no-expand-tabs', 'show-linear-break', 'glob', 'exclude', 'exclude-hidden',
        'decorate-refs', 'decorate-refs-exclude', 'clear-decorations', 'no-ext-diff', 'no-textconv', 'follow',
        'no-renames', 'find-renames', 'diff-filter', 'patch-with-stat', 'patch-with-raw', 'cc', 'combined',
        'no-color', 'color', 'pretty', 'format', 'date', 'pretty', 'no-walk', 'ignore-missing', *_HELP),
                    ('max-count', 'skip', 'since', 'since-as-filter', 'until', 'after', 'before', 'author',
                     'committer', 'grep', 'encoding', 'show-linear-break', 'glob', 'exclude', 'exclude-hidden',
                     'decorate-refs', 'decorate-refs-exclude', 'diff-filter', 'format', 'pretty', 'date',
                     'unified', 'inter-hunk-context', 'word-diff-regex', 'src-prefix', 'dst-prefix', 'line-prefix',
                     ), ('color', 'decorate', 'notes', 'pretty', 'date', 'expand-tabs', 'show-notes',
                           'standard-notes', 'relative-date'), short_opt='U', numbers=True),
    'diff': _Allow('pRwabsBdDs', '', (
        'patch', 'no-patch', 'stat', 'numstat', 'shortstat', 'name-only', 'name-status', 'summary', 'raw',
        'full-index', 'binary', 'abbrev', 'find-renames', 'no-renames', 'find-copies', 'find-copies-harder',
        'diff-filter', 'diff-algorithm', 'minimal', 'patience', 'histogram', 'ignore-all-space',
        'ignore-space-change', 'ignore-space-at-eol', 'ignore-blank-lines', 'ignore-cr-at-eol',
        'ignore-matching-lines', 'text', 'color', 'no-color', 'color-words', 'word-diff', 'word-diff-regex',
        'no-ext-diff', 'no-textconv', 'exit-code', 'quiet', 'no-index', 'reverse', 'src-prefix', 'dst-prefix',
        'line-prefix', 'output-indicator-new', 'output-indicator-old', 'output-indicator-context', 'check',
        'cached', 'staged', 'merge-base', 'ours', 'theirs', 'relative', 'unified', 'inter-hunk-context',
        'function-context', 'no-function-context', 'ignore-submodules', 'submodule', 'ita-visible-in-index',
        'find-renames', 'stat-width', 'stat-name-width', 'stat-count', *_HELP),
                  ('diff-filter', 'diff-algorithm', 'ignore-matching-lines', 'word-diff-regex', 'src-prefix',
                   'dst-prefix', 'line-prefix', 'relative', 'unified', 'inter-hunk-context', 'ignore-submodules',
                   'submodule', 'stat-width', 'stat-name-width', 'stat-count', 'abbrev'),
                  ('color', 'color-words', 'word-diff', 'function-context', 'find-renames', 'find-copies',
                   'find-copies-harder', 'ita-visible-in-index'), short_opt='UC'),
    'show': _Allow('pucmszg', 'nUSGL', (
        'oneline', 'graph', 'decorate', 'no-decorate', 'stat', 'shortstat', 'numstat', 'name-only', 'name-status',
        'summary', 'patch', 'no-patch', 'raw', 'abbrev-commit', 'no-abbrev-commit', 'first-parent', 'reverse',
        'no-walk', 'notes', 'no-notes', 'show-notes', 'standard-notes', 'no-standard-notes', 'max-count', 'skip',
        'pretty', 'format', 'date', 'no-color', 'color', 'no-ext-diff', 'no-textconv', 'no-renames',
        'find-renames', 'diff-filter', 'src-prefix', 'dst-prefix', 'line-prefix', 'unified', 'text', 'binary',
        'encoding', 'expand-tabs', 'no-expand-tabs', 'show-linear-break', *_HELP),
                  ('max-count', 'skip', 'pretty', 'format', 'date', 'diff-filter', 'src-prefix', 'dst-prefix',
                   'line-prefix', 'unified', 'encoding', 'show-linear-break', 'notes', 'show-notes',
                   'standard-notes', 'abbrev'), ('color', 'decorate', 'notes', 'pretty', 'date', 'expand-tabs'),
                  numbers=True),
    'branch': _Allow('arv', '', ('list', 'show-current', 'all', 'remotes', 'verbose', 'no-color', 'column',
                                 'no-column', 'ignore-case', 'no-abbrev', 'abbrev', *_HELP),
                     ('sort', 'contains', 'merged', 'no-contains', 'no-merged', 'points-at', 'format'),
                     ('color', 'column'), max_operands=0),
    'remote': _Allow('v', '', ('verbose',), (), (), max_operands=2, first=('show', 'get-url')),
    'rev-parse': _Allow('', '', (
        'all', 'branches', 'tags', 'remotes', 'not', 'verify', 'short', 'abbrev-ref', 'symbolic',
        'symbolic-full-name', 'sq', 'local-env-vars', 'git-dir', 'show-toplevel', 'show-cdup', 'show-prefix',
        'show-superproject-working-tree', 'is-inside-work-tree', 'is-inside-git-dir', 'is-bare-repository',
        'is-shallow-repository', 'resolve-git-dir', 'show-object-format', 'shared-index-path', 'since', 'after',
        'until', 'before', 'default', 'prefix', 'glob', 'exclude', 'exclude-hidden', 'disambiguate',
        'end-of-options', 'sq-quote', *_HELP), ('short', 'abbrev-ref', 'resolve-git-dir', 'show-object-format',
                                                'since', 'after', 'until', 'before', 'default', 'prefix', 'glob',
                                                'exclude', 'exclude-hidden', 'disambiguate'),
                  ('short', 'abbrev-ref', 'show-object-format')),
    'blame': _Allow('bceflnstwpM', 'LCS', (
        'root', 'show-stats', 'show-name', 'show-number', 'show-email', 'porcelain', 'line-porcelain',
        'incremental', 'reverse', 'contents', 'date', 'encoding', 'abbrev', 'since', 'progress', 'score-debug',
        'ignore-rev', 'ignore-revs-file', 'color-lines', 'color-by-age', 'minimal', 'first-parent', *_HELP),
                  ('reverse', 'contents', 'date', 'encoding', 'abbrev', 'since', 'ignore-rev', 'ignore-revs-file',
                   'score-debug'), ('color-lines', 'color-by-age')),
    'ls-files': _Allow('cdimosuktz', '', (
        'cached', 'deleted', 'modified', 'others', 'ignored', 'stage', 'unmerged', 'killed', 'zero', 'debug',
        'exclude-standard', 'exclude', 'exclude-from', 'exclude-per-directory', 'directory',
        'no-empty-directory', 'eol', 'full-name', 'error-unmatch', 'with-tree', 'abbrev', 'deduplicate',
        'recurse-submodules', 'sparse', 'format', *_HELP), ('exclude', 'exclude-from', 'exclude-per-directory',
                                                            'with-tree', 'abbrev', 'format')),
    'shortlog': _Allow('snecw', '', ('summary', 'numbered', 'email', 'committer', 'group', 'format', 'date',
                                     'no-merges', 'merges', *_HELP), ('group', 'format', 'date')),
    'describe': _Allow('', '', ('tags', 'long', 'short', 'always', 'first-parent', 'exact-match', 'contains',
                                'debug', 'all', 'abbrev', 'candidates', 'match', 'exclude', 'dirty', 'broken',
                                *_HELP), ('abbrev', 'candidates', 'match', 'exclude'), ('dirty', 'broken')),
    'ls-remote': _Allow('htq', '', ('heads', 'tags', 'refs', 'get-url', 'exit-code', 'symref', 'sort', 'quiet',
                                    *_HELP), ('sort',)),
    'grep': _Allow('iIwvclLonhHabqzEFGP', 'efmABC', (
        'cached', 'untracked', 'no-index', 'full-name', 'line-number', 'column', 'no-line-number', 'no-column',
        'ignore-case', 'invert-match', 'word-regexp', 'line-regexp', 'count', 'only-matching', 'quiet', 'all-match',
        'extended-regexp', 'basic-regexp', 'fixed-strings', 'perl-regexp', 'break', 'heading', 'show-function',
        'recurse-submodules', 'no-recurse-submodules', 'color', 'no-color', 'null', 'and', 'or', 'not',
        'files-with-matches', 'files-without-match', 'max-depth', 'threads', 'encoding', 'function-context',
        'after-context', 'before-context', 'context', *_HELP), ('e', 'regexp', 'f', 'file', 'm', 'max-count',
                                                                 'max-depth', 'threads', 'encoding', 'A',
                                                                 'after-context', 'B', 'before-context', 'C',
                                                                 'context'), ('color',)),
    'cat-file': _Allow('tsep', '', ('batch', 'batch-check', 'batch-all-objects', 'buffer', 'follow-symlinks',
                                    'allow-unknown-type', 'unordered', *_HELP), (), ()),
    'show-ref': _Allow('dhsq', '', ('head', 'heads', 'tags', 'dereference', 'hash', 'verify', 'exists', 'quiet',
                                    'abbrev', 'exclude-existing', *_HELP), ('abbrev',), ('exclude-existing',)),
}
# Arguments that make a read-only program act: find's -exec / -execdir / -ok / -okdir / -delete / -fprint* / -fls,
# git's --output, rg's --pre (it runs a command on each file), and any redirection, substitution or tee.
NULL_REDIRECT = re.compile(r'(?<![\w>])(?:\d|&)?>>?\s*/dev/null\b|(?<![\w>])\d?>&\d\b')
CHANGING = re.compile(r'>|\$\(|`|\btee\b|(^|\s)-(exec|execdir|ok|okdir|delete|fprint|fprint0|fprintf|fls)\b|--output\b|--pre\b')


# date's long names: a bare read name, a name that takes a required value (it is missing when the next word is an
# option), or --iso-8601's optional one. Any other name (--set, an abbreviation, an unknown) is a change; a bare
# operand sets the clock (checked by _date_sets).
DATE_READ_LONG = frozenset(('utc', 'universal', 'rfc-2822', 'rfc-email', 'iso-8601', 'debug', 'help', 'version',
                            'date', 'reference', 'file', 'resolution', 'rfc-3339'))
DATE_VALUE_LONG = frozenset(('date', 'reference', 'file', 'rfc-3339'))
DATE_OPTIONAL_LONG = frozenset(('iso-8601',))


# sed and awk read only in a narrow form, checked word by word (shlex) on an exact grammar; anything else is a change.
# sed: these flags (-i / --in-place writes, -f reads a script that may write), each script one address (a line, $, a
# step, /regex/, a range) and one command that only prints or stops: p = l q Q d (w, W, e, s///w, r ... are refused)
SED_FLAGS = frozenset(('-n', '--quiet', '--silent', '-E', '-r', '--regexp-extended', '-s', '--separate', '-u',
                       '--unbuffered', '-z', '--null-data', '--posix', '--'))
_SED_ADDR = r'(?:\d+(?:~\d+)?|\$|/(?:[^/\\\n]|\\.)*/[IM]?)'
SED_PRINT = re.compile(rf'\s*(?:{_SED_ADDR}(?:\s*,\s*(?:{_SED_ADDR}|[+~]\d+))?)?\s*!?\s*(?:[p=dqQ]|l\s*\d*|[qQ]\s*\d+)\s*')
# awk: an optional -F separator and one program of a pattern (/regex/ or NR / NF compared with a number) and / or
# {print FIELDS}: no function call, getline, redirection or pipe can appear (system(), getline, print > f, -f, -i ...)
_AWK_FIELDS = r'(?:\$(?:\d+|NF)|NR|NF)(?:\s*,?\s*(?:\$(?:\d+|NF)|NR|NF))*'
AWK_PRINT = re.compile(rf'\s*(?:/(?:[^/\\\n]|\\.)*/|(?:NR|NF)\s*(?:==|!=|<=?)\s*\d+)?\s*'
                       rf'(?:\{{\s*print(?:\s+{_AWK_FIELDS})?\s*;?\s*\}})?\s*')


# a group `_literal_brace` accepts is skipped whole by `_plain_words`, so it must not hold a character that loop
# refuses outside quotes (a `$` expansion, a backquote, an escape, a glob / extglob, a quote)
_BRACE_REFUSED = frozenset("$`\\*?[('\" ")


def _literal_brace(part, i):
    """Whether the brace group at part[i] is one the shell hands over as written.

    Bash expands `{a,b}` and `{1..3}` and nothing else, so `{print}` reaches awk as `{print}`: refusing every `{`
    refused `awk {print} f`, a read (#382 review, P2). A group holding a comma or a `..`, and a `{` with no
    closing brace, is expandable or unreadable here and stays refused. So does a group the loop below would skip
    over but that the shell still acts on: a `$` (`awk {print $1} f` expands the shell's `$1`, and a value read as
    `{print system("...")}` runs it), a backquote, an escape, a quote, or a glob / extglob character."""
    depth, j = 0, i
    while j < len(part):
        if part[j] == '{':
            depth += 1
        elif part[j] == '}':
            depth -= 1
            if depth == 0:
                group = part[i:j + 1]
                if ',' in group or '..' in group:
                    return False
                return not any(c in _BRACE_REFUSED for c in group)
        j += 1
    return False


def _plain_words(part, variables=True):
    """The words of one command as the shell will pass them, or None if the shell could change them. Every check runs on
    these words: a glob, brace or extglob (`(`) outside quotes can expand to a file named like a flag (with a file named
    --pre=sh, `rg foo *` ran every file through sh; -oout.txt made `sort *` write), an unquoted $ expansion splits into
    words, and quotes can splice a flag the raw text hides (`find . "-delete"`). Refused: those characters and escapes
    outside quotes, backquotes, unbalanced quotes, and with variables false any $ (sed and awk read a $ as their own).
    Allowed: anything single-quoted, and inside double quotes a plain "$NAME" / "${NAME}" (one word, from the
    harness's environment: `ls "$WORKSPACE"`)."""
    quote, i = '', 0
    while i < len(part):
        c = part[i]
        if quote == "'":
            quote = '' if c == "'" else quote
        elif not quote and c == '{':
            end = i + 1 if _literal_brace(part, i) else 0
            if not end:
                return None
            while end < len(part) and part[end] != '}':
                end += 1
            i = end                       # (the group reaches shlex as one word: `awk {print} f`)
        elif c == '`' or (not quote and c in '$\\*?[('):
            return None
        elif c == '\\':
            i += 1                        # (inside double quotes: the next character is literal, a \" included)
        elif c == '$' and not (variables and re.match(r'\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})', part[i:])):
            return None
        elif c in '\'"':
            quote = '' if quote == c else (quote or c)
        i += 1
    try:
        return shlex.split(part)
    except ValueError:
        return None


def _sed_reads(words):
    """sed in a print-only form (SED_FLAGS, SED_PRINT): `sed -n '1,20p' f` was refused before the done check."""
    scripts, operands, i, opts = [], [], 1, True     # (words[0] is sed)
    while i < len(words):
        w = words[i]
        if opts and w == '--':
            opts = False
        elif opts and w in ('-e', '--expression') and i + 1 < len(words):
            scripts.append(words[i + 1]); i += 1
        elif opts and w.startswith('--expression='):
            scripts.append(w.split('=', 1)[1])
        elif opts and re.fullmatch(r'-[nErsuz]+e', w) and i + 1 < len(words):
            scripts.append(words[i + 1]); i += 1
        elif opts and w.startswith('-') and w != '-':
            if w not in SED_FLAGS and not re.fullmatch(r'-[nErsuz]+', w):
                return False
        else:
            operands.append(w)
        i += 1
    if not scripts:
        if not operands:
            return False
        scripts.append(operands.pop(0))
    return all(SED_PRINT.fullmatch(x) for x in scripts)


def _awk_reads(words):
    """awk in the AWK_PRINT form only (awk '{print $1}' f, awk -F: 'NR==2' f)."""
    args = words[1:]
    if args[:1] == ['-F'] and len(args) > 1:
        args = args[2:]
    elif args[:1] and args[0].startswith('-F') and len(args[0]) > 2:
        args = args[1:]
    if not args or args[0].startswith('-') or not args[0].strip():
        return False
    return bool(AWK_PRINT.fullmatch(args[0])) and not any(a.startswith('-') and a != '-' for a in args[1:])


def _date_sets(args):
    """date writes the clock with -s / --set and with a bare operand (`date 010100002020`); a +FORMAT operand, -d,
    -r, -f, -u, -I and -R only read. Any long name or short flag not known to read counts as a set.

    A value is the rest of its own word (`-d2024-01-01`) or, failing that, the next word - and a next word starting
    with `-` is never a value here, as in _allow_ok. The attached form must not swallow the word after it: GNU date
    sets the clock on `date -d2024-01-01 -s@1700000000` (verified), and value_next used to skip that -s. -I and
    --iso-8601 take an optional value, attached or in the next word when that word is not an option (GNU consumes
    `-I seconds`, and `date --iso-8601 --set=...` still sets the clock); --resolution takes none (`date
    --resolution <date>` reads the word as a date operand)."""
    i, n = 0, len(args)
    while i < n:
        w = args[i]
        i += 1
        if w.startswith('+'):
            continue
        if w.startswith('--'):
            name, eq, _ = w[2:].partition('=')
            if name not in DATE_READ_LONG:
                return True           # (--set, an abbreviation, an unknown name)
            if eq:
                continue
            if name in DATE_VALUE_LONG:
                if i >= n or args[i].startswith('-'):
                    return True       # a required value that is missing or is the next option: no read of this
                i += 1
            elif name in DATE_OPTIONAL_LONG and i < n and not args[i].startswith('-'):
                i += 1
            continue
        if w.startswith('-') and w != '-':
            body = w[1:]
            for j, ch in enumerate(body):
                if ch == 's':
                    return True
                if ch in 'drf':
                    if j + 1 == len(body):     # no attached value: the next word is it
                        if i >= n or args[i].startswith('-'):
                            return True
                        i += 1
                    break                      # else the rest of the cluster is its value
                if ch == 'I':
                    if j + 1 == len(body) and i < n and not args[i].startswith('-'):
                        i += 1                 # the optional value (hours, minutes, seconds, ns) is the next word
                    break
                if ch not in 'uRhvc':
                    return True
            continue
        return True                   # a bare operand sets the date
    return False


def _allow_ok(spec, args, prog=''):
    """Every word of args fits spec (_Allow): a listed short flag, a short cluster of listed letters, a listed long
    name, or an operand. An unlisted flag, an abbreviation of a long name (getopt would accept it, so this refuses
    every --out= that is not exactly --output=), a short cluster with one unlisted letter, or more operands than
    the program reads all mean: not a read.

    Three refusals come from the fourth review round (#382) and hold whether or not a flag looks harmless:
    an operand starting with `@` for a binutils program (it expands a response file, so `nm @opts` is a
    --plugin or --sbrk load: the file need not be spelled as an option at all); a word after the first operand
    for a program whose getopt stops there (xxd, so `xxd f -p` writes ./-p instead of printing); and a bare
    flag that only takes an attached value (-U / -C in git: `git diff -C --ext-diff` made the classifier skip
    --ext-diff as -C's value, which git never did)."""
    used, i, operands = set(), 0, []
    while i < len(args):
        w = args[i]
        if w == '-' or not w.startswith('-'):
            if spec.stop_at_operand:
                operands.extend(args[i:])      # getopt with '+' stops here: every later word is an operand
                break
            operands.append(w)
            i += 1
            continue
        if w == '--':
            operands.extend(args[i + 1:])
            break
        if w.startswith('--'):
            name, eq, _ = w[2:].partition('=')
            if name in spec.long_opt:
                i += 1
            elif name in spec.long_value:
                if not eq:
                    # fail closed: a word starting with '-' is never a flag's value. getopt would take it as one,
                    # but git's own optional-value flags (-U, -C, --relative-date) read the next word as an
                    # option, so skipping it let --ext-diff through (#382 review).
                    if i + 1 >= len(args) or args[i + 1].startswith('-'):
                        return False
                i += 1 if eq else 2
            elif eq or name not in spec.long:
                return False
            else:
                i += 1
            continue
        body = w[1:]
        if spec.numbers and body.isdigit():
            i += 1
            continue
        if spec.dash and body in spec.long:
            i += 1
            continue
        if spec.dash and body in spec.long_value:
            i += 2
            continue
        j, ok = 0, True
        while j < len(body):
            ch = body[j]
            if ch in spec.short:
                used.add(ch)
                j += 1
            elif ch in spec.short_opt:
                used.add(ch)
                break                          # the rest of this word is its value; a bare -C takes none
            elif ch in spec.alone_value:
                used.add(ch)
                # the next word is this letter's value only when the word is that letter alone (`-s 16`). In a
                # cluster (`-ps 16`) xxd takes the rest of the word as the value and `16` as an operand, so
                # skipping it here would miscount `xxd -ps in out` as one operand (#382 review, P1)
                if j == 0 and j + 1 == len(body):
                    i += 1
                break
            elif ch in spec.short_value:
                used.add(ch)
                i += 0 if j + 1 < len(body) else 1    # the rest of the word, or the next one, is its value
                break
            else:
                ok = False
                break
        if not ok:
            return False
        i += 1
    if prog in AT_FILE and any(o.startswith('@') for o in operands):
        return False                          # `nm @f` reads -plugin/-sbrk from a file: not a read
    if spec.require and not (spec.require & used):
        return False                  # unzip without -l / -v / -Z / -t extracts
    if spec.first and operands and operands[0] not in spec.first:
        return False                  # amd-smi's subcommand, 7z's, git remote show
    return spec.max_operands is None or len(operands) <= spec.max_operands


def read_only_command(cmd):
    """A terminal command that changes nothing: every part of a pipeline or && / || / ; chain is a program in
    ALLOWED or GIT (sed and awk on their own grammars) given only options listed for it (_allow_ok). Anything else
    counts as a change (the per-turn gate runs; plan mode refuses it)."""
    if not isinstance(cmd, str) or not cmd.strip():
        return False
    # a redirection to /dev/null or between streams writes nothing: 'find / ... 2>/dev/null' was refused as a change
    # (the '>' in it) before the done check, twice in one real goal's first look
    cmd = NULL_REDIRECT.sub(' ', cmd)
    if CHANGING.search(cmd) or '<(' in cmd:
        return False                      # (a process substitution runs a command: `cat <(rm -f x)`)
    for part in re.split(r'\|\||&&|[|;&\n]', cmd):
        if not part.split():
            continue
        words = _plain_words(part)
        if not words or CHANGING.search(' '.join(words)):
            return False                  # (CHANGING again on the words: a quoted "-delete" or --pr''e is one)
        prog, args = words[0], words[1:]
        if prog in ('sed', 'awk'):
            if not _plain_words(part, variables=False) or not (_sed_reads if prog == 'sed' else _awk_reads)(words):
                return False
        elif prog == 'git':
            spec = GIT.get(args[0]) if args else None
            if spec is None or not _allow_ok(spec, args[1:], prog):
                return False              # (no --output, --ext-diff, --textconv, --filters, -O ...: #382 review)
        elif prog == 'date':
            if _date_sets(args):
                return False              # date -s / a bare operand sets the clock
        else:
            spec = ALLOWED.get(prog)
            if spec is None or not _allow_ok(spec, args, prog):
                return False
    return True
