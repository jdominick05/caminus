# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

## Claude Code specifics

- Read `AGENTS.md` GPU safety invariants and local machine lock rules before running any build or GPU command.
- Use a fresh scratch directory for temporary files and tests, never `/tmp`.
- Commit trailer: `Assisted-by: <model>`; no `Co-Authored-By` and no session links.
