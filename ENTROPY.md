# ENTROPY.md

Why this tree has rules against its own growth. The rules are a few lines in AGENTS.md ("Invariants", Growth), where
every agent session reads them. This file is the reasoning, read once.

## The decay

Most changes here are written by AI coding agents, and agents fail in two ways that compound:

- **They add.** Asked for a behaviour, an agent writes new code beside the old: a new file, a new helper, a new
  paragraph. Merging or deleting needs to know what else depends on the old thing; adding needs nothing. Each addition
  is reasonable alone. Together the tree only grows, and every later change has more to read, more to keep true and
  more to miss.
- **They see a slice.** An agent works from the files it opened in one session, never from the whole system. It cannot
  know that the helper it is about to write exists two directories away, that a doc it trusts names files that were
  renamed, or that the file it left behind is run by nothing.

Asking for care fixes neither: the next session starts without the memory. So the rules sit in the one file every
session loads, and each has a place where it is checked.

## The rules and what checks them

| Rule (AGENTS.md) | Check |
|---|---|
| Search for what exists and extend it | `size` in `tools/pr_ready.py`: a pull request that adds more lines than it removes names what it extends. The review flags a duplicate (AGENTS.md, Code Review Rules, Growth) |
| What a change replaces, it deletes | `size`: it also names the files it deleted or made shorter, checked against its file list. `orphans`: a test, tool or benchmark that no other file names was left behind |
| Change what names a thing with the thing | `refs`: a path a doc names is in the tree. For code, the CPU suites |
| One fact in one file | `copies`: no two files hold the same bytes |
| AGENTS.md is the map | `refs` keeps it true. `size` prints what each pull request adds to it; nothing caps it yet |
| A file at its cap is split, not grown; the numbers only go down | `lines`, `fields`, `catches`: a file's lines, a god struct's fields and the broad and silent `except` handlers in shipped Python stay at or under the caps recorded in `tools/entropy.json` ("The limits", below) |

`python -I tools/entropy.py` runs `refs`, `orphans`, `copies`, `lines`, `fields` and `catches` (the CPU suite `entropy`). Each failure says what to
delete, link or correct: the cheapest way to pass is never to add. `python -I tools/pr_ready.py N` runs `size` with a
pull request's other checks, and CI runs it on every pull request; one that removes more than it adds owes nothing.

## The baseline

`tools/entropy.json` lists by name what was already wrong when a check arrived: dead names in docs, files nothing
names, pairs of files that are still copies (kept equal until one is a link). A check fails on anything not listed, and on a listed entry that no
longer applies, so the file is exactly what is wrong today.

- It only shrinks. Fix an entry, and `python -I tools/entropy.py --prune` drops it. The tool never adds one.
- Adding an entry is an edit by hand, and the pull request body says why; `size` fails without it.
- It is the consolidation backlog: an orphan is deleted or wired in, a dead name corrected or its sentence removed.
  An orphan is named in no file, which does not prove that nobody runs it by hand: ask before deleting one.

## The limits

Some decay is a number that grows a little with every pull request: a file that every change extends, a struct that
every feature adds a field to, an `except Exception` that hides a failure. The baseline's `limits` section is a
ratchet on those numbers, recorded at what they were when the check arrived:

- `lines`: a file's line count (`wc -l`). Every file over the default cap (2,000) has its own cap at its size; the rest
  share the default.
- `fields`: the fields of each listed struct (`panel/emberchat.go`'s `residentChat` first), counted by
  `tools/entropy_fields.go` with `go/ast`: a name is one field, an embedded type one. Another god struct is one more
  entry. CI's CPU job installs the panel's Go for it; without `go` the check fails.
- `catches`: the broad `except` handlers in shipped Python (`python/`), and the silent ones among them that only
  pass, continue or return a default, counted with Python's `ast` so a string or a comment is not one (the exact forms
  are in `tools/entropy.py`'s docstring). The tests' counts are printed and not capped; `-v` lists every silent one by
  file:line. A silent one that stays says why in a comment on its line (in `engine/`, `decode/` and
  `prefill/`, where any edit needs a GPU gate, that comment waits for the next gated change there); a catch narrowed to its expected error or made
  to record what it catches (Ember: `failures.jsonl`; serve: stderr) gets a case in `tests/test_catches.py` that
  raises through it.
- `exclude` names the vendored, generated and data files none of them counts.

A number over its cap fails, naming the file or struct and both numbers: split the file, move the fields out, handle
or log the error. A number under its cap passes and prints the value to record; `python -I tools/entropy.py --update`
writes it, in the same pull request. A cap is `{"cap": N}`. Raising one is an edit by hand that adds a `"reason"`
beside it, and the tool prints every cap that carries one, for the reviewer; on a pull request CI runs
`tools/entropy.py --base` against the base branch's record, where a cap above the base's, or a struct or catch cap the
base does not have, fails with no reason. `--update` keeps a reason while the lowered cap is still above the base's, and
writes nothing on a run that fails.

## Adding a rule

When something rots that no rule caught, extend a check that exists before writing a new one. Its rule goes in
AGENTS.md, its reason here and its case in tests/tools/test_entropy.py, in the same commit.

## What consolidating does not mean here

- **Not merging code objects.** A decode module and its verify module are separate objects on purpose: an edit to one
  must leave the other's machine code unchanged (AGENTS.md, Layout). They share one source through defines, and that
  is their consolidated form. Folding kernel or tape code together is a kernel change and runs every gate.
- **Not generalizing ahead.** "Never generalize speculatively or at a speed cost before a second target exists"
  (AGENTS.md, Conventions) stands. Merge two things that are the same today.
- **Not a shared test library.** Tests are plain scripts with their own small helpers, so each reads and runs alone.
