# Releasing Caminus: CI and PyPI releases

Four GitHub Actions workflows live under `.github/workflows/`:

- `ci.yml`: required GitHub-hosted checks on every pull request and push to `main` (`linux-check`, `windows-check`,
  `privacy`).
- `cla.yml`: contributor licence agreement check (`Contributor licence agreement`).
- `pullfrog.yml`: automated PR review on GitHub.
- `release.yml`: Option A tagged `vX.Y.Z` release workflow (GitHub-hosted build, GitHub Release asset upload, and PyPI
  Trusted Publishing).
- `kernels.yml`: optional scheduled/manual compile-only ROCm kernel check.

Every third-party GitHub Action in CI/release workflows is pinned by commit SHA with the release tag in a trailing
comment.

## `ci.yml`: every pull request and push to `main`

Required checks matching `main-protection` ruleset `#30092272`:

| Job | Runner | What it verifies |
|---|---|---|
| `linux-check` | `ubuntu-24.04` | Byte-compile, best-effort Coder vocab GGUF fetch, full `tests/ci_cpu.py`, sdist + wheel build, `twine check --strict`, fresh-venv wheel install + `caminus --help` / `caminus serve --help` smoke check, and vendored `gguf-py` / `ggml_mmq` verification (`vendor_gguf.py`, `vendor_mmq.py`). |
| `windows-check` | `windows-latest` | Byte-compile, Windows-compatible CPU suites via `tests/ci_cpu.py`, wheel build, and fresh-venv `caminus --help` / `caminus serve --help` smoke check. |
| `privacy` | `ubuntu-24.04` | `python -I tools/release/privacy_scan.py --self-test` and `python -I tools/release/privacy_scan.py .`. |

Run the same checks locally:

```bash
python -I tools/release/privacy_scan.py --self-test
python -I tools/release/privacy_scan.py .
python -I tests/ci_cpu.py --scratch <a fresh directory>
```

## `kernels.yml`: compile-only, weekly and on demand

Builds every `kernels/*.hip` and `kernels/objects.tsv` row inside `rocm/dev-ubuntu-24.04` against `ignite-llama` at
`e4e3f8eda` to catch kernel source breakage. It produces no release artifacts.

## `release.yml`: Option A tagged releases (`vX.Y.Z`)

Triggered on pushing a `vX.Y.Z` tag (or manual `workflow_dispatch` on a tag):

1. **`build` (`ubuntu-24.04`):** validates tag format and ref, runs `privacy_scan.py --self-test` and tree scan, builds
   clean sdist + `py3-none-any` wheel with `python -m build`, normalizes archive metadata with `repro_dist.py` at the
   tag commit's `SOURCE_DATE_EPOCH`, writes `SHA256SUMS`, verifies archives via `verify_release.py --tag vX.Y.Z
   --no-kernels` and `twine check --strict`, and runs a fresh-venv install + CLI smoke check.
2. **`github-release`:** attaches `caminus-*.whl`, `caminus-*.tar.gz`, and `SHA256SUMS` to the GitHub Release for that
   tag.
3. **`publish` (`pypi` environment, `id-token: write`):** waits for `pypi` environment approval, signs PEP 740
   attestations with `pypi-attestations`, exchanges the OIDC token with PyPI Trusted Publishing, and uploads via `twine`.

## Local ROCm kernel builds

When building `.hsaco` code objects locally on a ROCm host:

```bash
./build.sh
python -I tools/release/stage_kernels.py
CAMINUS_REQUIRE_KERNELS=1 python -I -m pip wheel . --no-deps --no-build-isolation -w dist
```

`setup.py`'s `check_staged` enforces that staged objects match `caminus.device.kernels.RUNTIME_SET` and
`provenance.json` with zero extras.

## The privacy scan's private names

`tools/release/privacy_scan.py` holds salted sha256 digests of lowercased private terms (words, word pairs and path
segment pairs), never the terms themselves. To add one: `python -I tools/release/privacy_scan.py --digest 'the term'`
and add the digest to `PRIVATE`.
