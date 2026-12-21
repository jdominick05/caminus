# The training stack

Caminus keeps and extends its ground-up RDNA3 (`gfx1100`) training kernels and Python modules as an active research and
playground surface alongside inference:

- `kernels/train_*.hip` (`train_actq`, `train_attn`, `train_core`, `train_fuse`, `train_gdn`, `train_headloss`,
  `train_wquant`, plus `pf_gemm`): device-only `extern "C"` HIP kernels compiled by `./build.sh` to `build/<name>.hsaco`.
- `python/caminus/device/hip.py`: loads `.hsaco` code objects through the HIP runtime PyTorch already loaded (one
  runtime per process) and launches on PyTorch streams. Both inference and training share this loader.
- `python/caminus/train/` (`actq.py`, `fuse.py`, `gdn.py`, `headloss.py`, `linear.py`, `qlinear.py`, `wquant.py`) and
  their GPU tests in `tests/train/` (`test_linear.py`, `test_gdn.py`, `test_gdn_layer.py`, `test_block_entry.py`,
  `test_silu_mul_actq.py`, `test_k3_matvec.py`) plus `training/tools/bench_gemm.py`.

The dormant C++ `runtime/` harness was removed from `main` (preserved at git tag `archive/v0.4.1-full`). The Python
training modules ship in the `caminus` package; of the training kernels, `pf_gemm` also serves batched prefill.
