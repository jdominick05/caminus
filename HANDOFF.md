# HANDOFF.md

Concise checkpoint snapshot for `jdominick05/caminus` (replace in place at each milestone).

## Repository state

- **Default / sole integration branch:** `main` (protected by `main-protection` ruleset `#30092272`: PR required,
  squash-only, linear history, resolved review threads, required checks `linux-check`, `windows-check`, `privacy`,
  `Contributor licence agreement`, `bypass_actors: []`).
- **Pre-strip archive tag:** `archive/v0.4.1-full` (preserves Ember, Go `panel/`, third-party CLI harnesses, dormant
  C++ `runtime/`, and the Linux nightly/Docker release scaffolding).

## Active roadmap slices

1. **#506 (in progress on `workflow/506-adopt-and-strip`, also closing #485):** Adopt `jdominick05/agent-workflow`,
   strip out-of-scope surfaces (Ember, Go panel, CLI harnesses, dormant C++ `runtime/`, nightly/systemd/Docker-image
   packaging), cherry-pick non-Ember broad-exception narrowing from `5bf2054`, refactor `README.md` as an AMD RDNA3
   (`gfx1100`) inference & training research engine, wire GitHub-hosted `ci.yml` (`linux-check`, `windows-check`,
   `privacy`) and Option A `release.yml`.
2. **#507 (next):** Native Windows ROCm 7.2 support and `ridger/MMfreeLM-2.7B` (`HGRNBitForCausalLM`) single-launch K3
   inference (`dec_hgrn_bit.hsaco`) on RX 7900 XT + `caminus serve`.
3. **#508 (next, design RFC):** 0-CPU design plan (`designs/mmfreelm-int4-train-plan.md`) for MMfreeLM training with
   4-bit activations (`v_wmma_i32_16x16x16_iu4` / `v_dot8_i32_iu4`) on RDNA3 `gfx1100`, saving HF `safetensors`
   checkpoints servable directly by `caminus serve`.

## Decisions not to relitigate

- **Single protected `main`:** No `testing` integration branch, no custom PR-polling scripts (`pr_ready.py`), no
  Codex review workflow. GitHub-hosted CI + Pullfrog + `main-protection` is the merge gate.
- **Scope boundary:** Ember, Go `panel/`, Qwen-Code/advisor/wizard harnesses, and dormant C++ `runtime/` stay out of
  `main` (recoverable via `archive/v0.4.1-full`). All inference engines, speculative decoding (`mtp35`, `dflash35`),
  `python/caminus/train/`, and `kernels/train_*.hip` stay intact.
- **Release Option A:** Tagged `v*` releases build clean reproducible `py3-none-any` wheels + sdists on GitHub-hosted
  `ubuntu-24.04` (no local Docker/TheRock SHA256SUMS lockstep) and publish via PyPI Trusted Publishing (`pypi`
  environment). Local ROCm kernel builds still validate staged `.hsaco` sets via `setup.py` (`CAMINUS_REQUIRE_KERNELS=1`).
- **Licensing:** `AGPL-3.0-or-later` (`LICENSE`), `CLA.md`, and `.github/workflows/cla.yml` stay enforced.
- **No pinned test counts:** Never hardcode exact test counts in `AGENTS.md` or `README.md`.

## Verification commands

```bash
# Privacy & clean-room gate (must exit 0)
python -I tools/release/privacy_scan.py --self-test
python -I tools/release/privacy_scan.py .

# CPU test suite (Linux and Windows; use a fresh scratch directory)
python -I tests/ci_cpu.py --scratch <fresh-dir>

# CLI entry smoke checks
python -I -m caminus --help
python -I -m caminus serve --help
```
