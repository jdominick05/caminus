# Contributing to Caminus

Thanks for helping. Caminus is an AMD RDNA3 (`gfx1100`) inference and training research engine; hardware reports,
reproducible bug reports, benchmarks, and focused pull requests all help.

## Ways to help

- **Send a hardware report.** Run Caminus on your cards and
  [tell us how it went](https://github.com/jdominick05/caminus/issues/new?template=hardware_report.yml), even when it all
  worked.
- **Report a bug.** [Open an issue](https://github.com/jdominick05/caminus/issues/new?template=bug_report.yml) with the
  output of `caminus doctor`. Please leave out private conversations and code.
- **Report a security problem** privately, never in an issue: [SECURITY.md](SECURITY.md) says how.
- **Propose a slice or feature.** Use the [slice](https://github.com/jdominick05/caminus/issues/new?template=slice.yml)
  or [feature request](https://github.com/jdominick05/caminus/issues/new?template=feature_request.yml) template.
- **Send code.** Read on.

## Sending a pull request

1. Fork or branch from `main` (`<type>/<issue>-<slug>`). Keep each pull request scoped to one issue.
2. Set up a checkout: [building from source](docs/dev/building.md).
3. Run the CPU tests and privacy scan (no GPU needed):
   ```bash
   python -I tests/ci_cpu.py --scratch <a fresh directory>
   python -I tools/release/privacy_scan.py --self-test
   python -I tools/release/privacy_scan.py .
   ```
4. If your change touches `kernels/` or K3 tape builders (`engine/`, `decode/`, `prefill/`), run the covering GPU
   gates under `tools/guard.sh` following [GPU safety](docs/dev/gpu-safety.md) and include the `objcheck.py` output,
   cards used, and measured numbers in the PR body.
5. Open the pull request **against `main`**. `main` uses squash-merge only with required GitHub-hosted CI checks
   (`linux-check`, `windows-check`, `privacy`, `Contributor licence agreement`) and Pullfrog review.

Commit headlines follow `<area> : <what>` (for example `prefill : one launch checker per module`). Include `Closes #N`,
`Demo:`, `Reuses:`, and `Removes:` in the PR body as prompted by the pull request template. Never pin exact test counts
in `AGENTS.md` or `README.md`.

### The contributor licence agreement

Before your first pull request is merged, you will be asked to sign the
[contributor licence agreement](CLA.md) (CLA). You keep copyright to your code; the CLA gives the maintainer a licence
that allows offering alternative licensing alongside AGPL-3.0-or-later. Your code remains AGPL-3.0-or-later in this
repository either way.

Signing takes one comment on your first pull request; one signature covers all future pull requests.

### AI-assisted contributions

AI coding tools are welcome. Add an `Assisted-by: <model or tool>` trailer to commits written with AI assistance, never
include `Co-Authored-By:` or private session links, review every line, and verify all CI checks pass.

## Where to start reading

- [How it works](docs/dev/architecture.md): the decode engine, prefill path, prompt cache, and HTTP server.
- [Testing](docs/dev/testing.md): CPU suites, GPU tests, and accuracy gates.
- [Adding a model](docs/dev/adding-a-model.md): what a new model family needs.
- [Training stack](docs/dev/training-stack.md): RDNA3 training kernels and Python modules.
- [Design choices](docs/dev/design-choices.md): settled architectural decisions and why.
- [AGENTS.md](AGENTS.md): module map, invariants, and workflow contract.
