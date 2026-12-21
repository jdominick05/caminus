# Caminus

**An AMD RDNA3 (`gfx1100`) inference & training research and playground engine.** Caminus pairs custom HIP kernels, a
single-persistent-launch K3 decode megakernel, batched prefill, speculative decoding (MTP and DFlash2), and a low-bit
training playground (`caminus.train`) with an OpenAI- and Anthropic-compatible HTTP server (`caminus serve`) and Python
library for native Linux and Windows ROCm.

> **Early research software.** Production Qwen inference benchmarks were measured on an RX 7900 XTX and RX 7900 XT on
> Linux; native Windows ROCm and experimental architectures (MMfreeLM, 4-bit activation training) are under active
> development. If something breaks, please
> [open an issue](https://github.com/jdominick05/caminus/issues/new/choose) with the output of `caminus doctor`.

## Get started

You need Python 3.12, PyTorch's ROCm build, and at least one AMD RDNA3 (`gfx1100`) GPU (RX 7900 XTX or XT tested).

The PyPI wheel is **pure Python (`py3-none-any`)** and does not bundle prebuilt `gfx1100` `.hsaco` code objects. Build
the code objects from a source checkout (`./build.sh`) and point `CAMINUS_KERNEL_DIR` (or `kernel_dir` in
`~/.config/caminus/config.toml`) at `<checkout>/build` before running GPU commands (`serve`, `start`, `replay`,
`doctor --gpu`); without compiled code objects those commands refuse up front with exit 2 and the build hint.

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm7.2   # PyTorch for AMD cards (not on PyPI)
pip install caminus
git clone https://github.com/jdominick05/caminus.git && (cd caminus && ./build.sh)
export CAMINUS_KERNEL_DIR="$PWD/caminus/build"
caminus doctor
caminus models
caminus pull thinkingcap
caminus start thinkingcap
```

See the [quickstart](https://github.com/jdominick05/caminus/blob/main/docs/quickstart.md) and
[building from source](https://github.com/jdominick05/caminus/blob/main/docs/dev/building.md) for toolchain details
and editable source installs.

## Models

| Model | Cards | Decode |
|---|---|---|
| Qwen3.8-Flash-Next Coder (262K context) | 2 (XTX + XT or XTX + XTX) | 104 tok/s; 122-201 with its drafter |
| Qwen3-30B-A3B Q4_K_M | 1 (24 GB); or 2 | 257 tok/s |
| Swift 1.5 27B Q4_K_M | 1 (24 GB); or 2 | 44 tok/s; 63 on two cards |
| ThinkingCap 27B RCO 4.2 bpw | 1; or 2 | 50 tok/s; 71 on two cards |
| Qwen3.8-27B GSQ-RCO IQ3_S | 1 | 56 tok/s |
| Qwen3.6-35B-A3B GSQ-hybrid 2-bit | 1 | 237 tok/s (211 on an XT) |

Details: [models](https://github.com/jdominick05/caminus/blob/main/docs/models.md) ·
[hardware](https://github.com/jdominick05/caminus/blob/main/docs/hardware.md) ·
[benchmarks](https://github.com/jdominick05/caminus/blob/main/docs/dev/benchmarks.md).

No model weights are included in this package. `caminus pull` downloads each model from its public Hugging Face
repository under its own licence.

## Safety & License

On Linux, every GPU process Caminus starts runs under `guard.sh`, which stops a process past 97% VRAM and halts GPU
work on a recorded hardware fault.

Caminus is Copyright (C) 2026 jdominick05, licensed under the GNU AGPL v3.0 or later. Source, CLA, and third-party
notices: https://github.com/jdominick05/caminus.
