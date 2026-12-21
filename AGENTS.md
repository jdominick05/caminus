# AGENTS.md

Guidance for AI coding agents working in `jdominick05/caminus`. Humans: start at [README.md](README.md) and
[CONTRIBUTING.md](CONTRIBUTING.md). `CLAUDE.md` imports this file.

## What this is

- **Caminus** is an AMD RDNA3 (`gfx1100`) inference & training research and playground engine: custom HIP kernels
  (`kernels/`), single-persistent-launch K3 decode megakernel (`python/caminus/engine/`), batched prefill (`prefill/`),
  speculative decoding (`decode/`: MTP and DFlash2), VRAM/disk prompt cache (`cache/`), OpenAI/Anthropic HTTP server
  (`serve/`), low-bit training playground (`train/`, `kernels/train_*.hip`), and CLI (`caminus`).
- Target hardware: AMD RDNA3 `gfx1100` (RX 7900 XTX 24 GB + RX 7900 XT 20 GB tested), native Linux and Windows ROCm.
- Pre-refocus repository snapshot is preserved at git tag `archive/v0.4.1-full`; keep `main` focused on the
  inference and training engine.

## Module map

| Path | Responsibility |
|---|---|
| `kernels/*.hip`, `kernels/objects.tsv`, `build.sh` | Device HIP kernels and object variants -> `build/*.hsaco`. `kernels/ggml_mmq/` is vendored (`tools/release/vendor_mmq.py --check`). `kernels/train_*.hip` are the RDNA3 training kernels. |
| `python/caminus/arch.py`, `models.py` | Architecture registry (`ARCHS`), context projections (`caminus fit`), catalog manifest, sampling defaults. |
| `python/caminus/engine/` | K3 persistent decode engines (`k3.py`, `flashnext_tp.py`, `q3moe_one.py`, `q3moe_tp.py`, `q35_dense.py`, `q35_dense_tp.py`, `q35_moe.py`, `q35_mtp.py`, `q35_dflash.py`, `upload.py`, `passpolice.py`). `MODULE_CAPS` in `k3.py` whitelists every `(op, format)` pair. |
| `python/caminus/prefill/` | Batched prefill drivers and kernels (`driver.py`, `q3m.py`, `q3m_tp.py`, `q35own.py`, `q35own_tp.py`, `q35moe.py`, `mmq.py`, `moe.py`, `dense.py`, `xchg.py`). |
| `python/caminus/decode/` | Speculative decoding adapters and policies (`mtp35.py`, `dflash35.py`, `dflash_torch.py`, `longctx.py`). |
| `python/caminus/cache/` | Prompt cache owning live state and VRAM/disk checkpoints (`prompt.py`, `livestate.py`). |
| `python/caminus/serve/` | OpenAI/Anthropic HTTP + SSE server, templates, tool parser, sampler, metrics, flight recorder (`cli.py`, `server.py`, `worker.py`, `k3_session.py`, `hw.py`). |
| `python/caminus/device/` | HIP loader (`hip.py`), kernel provenance (`kernels.py`), host card discovery (`host.py`, `machine.py`), VRAM capacity projections (`capacity.py`), sampler top-k (`topk.py`), Q8 KV codec (`kv_codec.py`). |
| `python/caminus/cmd/` | CLI commands (`manage.py`, `doctor.py`, `download.py`, `guarded.py`, `purge.py`, `replay.py`, `flight.py`, `kv_cache.py`). |
| `python/caminus/train/` | Training stack modules (`actq.py`, `fuse.py`, `gdn.py`, `headloss.py`, `linear.py`, `qlinear.py`, `wquant.py`) and `tests/train/`. |
| `python/caminus/ref_*.py` | Float64 host numerical references (`ref_q3moe.py`, `ref_q35.py`, `ref_coder.py`, `ref_dflash.py`). |
| `tests/` | Plain scripts printing `PASS`/`FAIL` and `RESULT PASS` (`tests/serve/` uses `unittest` via `run_all.py`). `tests/ci_cpu.py` runs all CPU suites. |
| `tools/` | Checkout entry wrappers, `tools/gates/` (bitwise/D-281/`objcheck.py`), `tools/release/` (`privacy_scan.py`, `stage_kernels.py`, `vendor_*.py`, `verify_release.py`, `repro_dist.py`). |
| `docs/dev/`, `docs/specs/` | Architecture, building, testing, GPU safety, yardsticks, benchmarks, own-quant and cache specs. |

## Core engine & GPU safety invariants

GPU faults on a display-driving card can crash the desktop. Follow [docs/dev/gpu-safety.md](docs/dev/gpu-safety.md):

1. **Guarded execution:** Every Linux GPU process runs under `tools/guard.sh LOG SECS CMD...` (or `caminus guard`).
   - Exit `99` = GPU fault: **stop all GPU work immediately, rerun nothing.**
   - Exit `98` = fault on record (`~/.local/state/k3/GPU_FAULT_STOP`): human inspection required before running again.
   - Exit `75` = `NumericalFailure` (`NonFiniteLogits` / `InvalidKVEncoding`): terminal for that process; skip parking.
2. **Non-display card first:** Run new or modified kernel code first on a non-display GPU alone
   (`HIP_VISIBLE_DEVICES=<non-display index>`), starting with small shapes. Never touch the display card when an
   isolated secondary GPU is available.
3. **Time-bounded waits & bounds checks:** Every device wait is bounded (`limit_us`; never spin-forever); every GPU
   allocation is projected and checked via `caminus.device.capacity` before allocation (display card keeps 512 MiB
   free); every position-indexed host entry calls `k3.check_span`.
4. **Register budget & object isolation:** Persistent `k3_run` kernels stay within their VGPR cap (96 VGPRs, or the
   declared `K3_PER_WGP` cap, 0 spills outside recorded exemptions in `tools/gates/objcheck.py`). After any kernel edit,
   verify unchanged sibling `.text` sections and register counts with `tools/gates/objcheck.py` (see
   `.agents/skills/kernel-change-evidence/SKILL.md`).
5. **Accuracy gates:** K3 changes are bitwise equal across `K3_PER_WGP` grids and `T`-token verify passes, or within
   the D-281 KLD floor / own-quant gates (`docs/specs/spec-own-quant.md`), or verified against an independent FP32/FP64
   reference oracle for new architectures and training kernels. Never regenerate a reference to make a failing gate
   pass.
6. **Clean-room & paths:** Run Python with `-I`. Shipped code reads paths only through `caminus.config` (env ->
   `config.toml` -> defaults); never hardcode machine paths, credentials, or session links anywhere.

## Verification commands

```bash
# CPU suites (Linux and Windows; HIP_VISIBLE_DEVICES='' is set automatically; use a fresh scratch dir)
python -I tests/ci_cpu.py --scratch <fresh-dir>

# Privacy & clean-room scan (self-test + tree)
python -I tools/release/privacy_scan.py --self-test
python -I tools/release/privacy_scan.py .

# CLI smoke check (must exit 0 with zero broken imports)
python -I -m caminus --help
python -I -m caminus serve --help

# Kernel build (Linux ROCm) and object/register check
./build.sh
python -I tools/gates/objcheck.py snap build -o <scratch>/before.txt
python -I tools/gates/objcheck.py check <scratch>/before.txt build --expect 'MODULE*'

# Vendored code verification
python -I tools/release/vendor_gguf.py --check --src <llama.cpp-clone>
python -I tools/release/vendor_mmq.py --check --src <ignite-llama-clone>
```

Never pin exact test counts in `AGENTS.md` or `README.md`; record live counts only in PR bodies and release notes.

## Workflow: `jdominick05/agent-workflow`

Caminus uses a **single protected `main` branch** enforced by the `main-protection` GitHub ruleset: pull requests
required, squash-merge only, linear history, `required_review_thread_resolution: true`, `bypass_actors: []`, and
required GitHub-hosted CI checks (`linux-check`, `windows-check`, `privacy`, `Contributor licence agreement`).

### Roles (Planner / Author / Reviewer / Coordinator)

- **Coordinator:** Creates 4-section GitHub slice issues (Goal, Acceptance, Verification, Out of scope), checks
  file-touch disjointness across open lanes, watches CI (`gh pr checks <n> --watch`), ensures all review threads are
  resolved, squash-merges (`gh pr merge <n> --squash --delete-branch`), and executes immediate post-merge cleanup.
  Never implements slices directly.
- **Planner (0-CPU, read-only):** For non-trivial, semantics-critical, or multi-file slices, writes
  `designs/<slug>-plan.md` (exact file-touch matrix, invariants, refusal modes, numerical oracle) before coding starts.
- **Author (slice worker):** Owns one issue in an isolated worktree and branch `<type>/<issue>-<slug>` branched from
  `origin/main`:
  1. Implement against the issue (and approved `designs/<slug>-plan.md` when present) and add tests proving acceptance.
  2. Run verification under the local machine lock below, release locks, push the branch, and open a PR into `main`
     with `Closes #N` and the required evidence lines.
  3. Report the PR number and head SHA to the coordinator and wait (`swarm_wait` when in a swarm). **Workers never
     merge PRs and never push to `main`.**
  4. When Pullfrog or a reviewer leaves findings, fix each finding with a test, re-verify under the lock, push, and
     report the fixing commit SHA.
- **Reviewer (Pullfrog + optional 0-CPU second review):** Automated Pullfrog review (`.github/workflows/pullfrog.yml`)
  runs on PRs; findings become review threads that must be resolved before merge.

### Evidence contract & module hygiene

Code PRs carry these lines in the PR body:

```
Demo: <command> -> <observed result>
Reuses: <what existing code/doc this extends; or "nothing existing" + search terms and paths>
Removes: <what was deleted or shortened; or "nothing: <reason>">
```

- When touching `kernels/` or K3 tape builders (`engine/`, `decode/`, `prefill/`), also include `objcheck.py`
  register/object evidence and the GPU gate commands, cards, and observed results.
- Search before adding; delete replaced paths in the same PR. Keep thin entry modules (`__main__.py`, top-level
  dispatchers) free of implementation logic so parallel lanes stay file-disjoint.
- Commits use `<area> : <what>`; AI-assisted commits carry `Assisted-by: <model>` and never `Co-Authored-By:` or
  session links.

### Local machine lock protocol (1 heavy job at a time)

Parallel lanes may edit disjoint files simultaneously at ~0 CPU, but heavy local builds/tests and GPU runs serialize
across all worktrees on the workstation (CI runs on GitHub-hosted runners):

- **Atomic CPU lock (`cpu-heavy.lock`):** Acquire atomically (exclusive creation recording PID, holder, and timestamp)
  before heavy local compiles or test runs; run at `BelowNormal` priority (`nice` on POSIX).
- **Exclusive hardware lock (`heavy.lock`):** Acquire atomically before any local GPU run; never rebuild or run a
  second GPU process while `heavy.lock` is held.
- Release all locks before `git push`.

### Standing post-merge cleanup rule

Immediately after a PR merges into `main`:

1. Remove the merged worktree (`git worktree remove <dir>`) and run `git worktree prune`.
2. Delete the merged local branch (`git branch -D <branch>`).
3. Clean any per-worktree build/scratch directories.
4. Stop or kill the completed worker session.

### Before compaction

Update [HANDOFF.md](HANDOFF.md) in place at checkpoints and before context compaction: current `main` head, open
issues/lanes, exact next step, decisions not to relitigate, and verification commands.

## License & third-party code

Caminus is licensed under **AGPL-3.0-or-later** ([LICENSE](LICENSE)). Outside contributions require signing
[CLA.md](CLA.md). Any new third-party code must keep its upstream license header and add a [THIRD_PARTY.md](THIRD_PARTY.md)
entry in the same PR.
