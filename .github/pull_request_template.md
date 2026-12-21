Closes #

## What changed

<!-- One paragraph explaining what this PR changes and why. -->

## Evidence

```
Demo: <command> -> <observed result>
Reuses: <what existing code/doc this extends; for "nothing existing", name the search terms and paths searched>
Removes: <what was deleted or shortened; or "nothing: <reason>">
```

<!-- If touching `kernels/` or K3 tape builders (`engine/`, `decode/`, `prefill/`), include `objcheck.py` register/object
     evidence and the GPU gate commands, cards, and measured results here. -->

## Verification

- [ ] `python -I tests/ci_cpu.py --scratch <fresh-dir>` passes (record live counts here; never pin them in `AGENTS.md` or `README.md`)
- [ ] `python -I tools/release/privacy_scan.py --self-test` and `python -I tools/release/privacy_scan.py .` exit 0
- [ ] `python -I -m caminus --help` and `python -I -m caminus serve --help` exit 0
- [ ] GPU gates passed under guard (when touching `kernels/`, `engine/`, `decode/`, `prefill/`, or `train/`)

## Review & Gate (Pullfrog + `main-protection` ruleset)

- [ ] Targets `main` (squash-merge only; linear history)
- [ ] GitHub-hosted CI checks pass on the head commit (`linux-check`, `windows-check`, `privacy`, `Contributor licence agreement`)
- [ ] Pullfrog review evaluated the head commit; every finding fixed or answered with a reason
- [ ] Every review thread resolved (`main-protection` requires 0 unresolved threads)
