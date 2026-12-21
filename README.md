<p align="center">
  <img src="docs/banner.svg" alt="CAMINUS" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/caminus/"><img src="https://img.shields.io/pypi/v/caminus?label=pypi&labelColor=39424b&color=5fc4b0" alt="PyPI version"></a>
  <a href="https://github.com/jdominick05/caminus/releases/latest"><img src="https://img.shields.io/github/v/release/jdominick05/caminus?label=release&labelColor=39424b&color=7fb2e5" alt="newest release"></a>
  <img src="https://img.shields.io/badge/status-research%20engine-ecc95e?labelColor=39424b" alt="status: research engine">
  <a href="docs/hardware.md"><img src="https://img.shields.io/badge/GPU-RDNA3%20gfx1100-5fc4b0?labelColor=39424b" alt="GPU: RDNA3 gfx1100"></a>
  <img src="https://img.shields.io/badge/Linux%20%7C%20Windows-Python%203.12-7fb2e5?labelColor=39424b" alt="Linux and Windows, Python 3.12">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0--or--later-d9ad62?labelColor=39424b" alt="AGPL-3.0-or-later"></a>
</p>

<p align="center">
  <b>An AMD RDNA3 (<code>gfx1100</code>) inference &amp; training research and playground engine.</b><br>
  Custom HIP kernels, a single-persistent-launch K3 decode megakernel, batched prefill, speculative decoding
  (MTP and DFlash2), experimental architectures, and a low-bit training playground — exposed through an OpenAI- and
  Anthropic-compatible HTTP server (<code>caminus serve</code>), CLI, and Python library on native Linux and Windows ROCm.
</p>

> [!WARNING]
> **Caminus is hands-on research software, and sharp edges are expected.** Production Qwen inference benchmarks below
> were measured on one machine: an RX 7900 XTX and an RX 7900 XT on Linux. Native Windows ROCm support and new
> experimental architectures (starting with MMfreeLM ternary inference and 4-bit activation training) are under active
> development on `main`. If something breaks, please
> [open an issue](https://github.com/jdominick05/caminus/issues/new/choose) and paste the output of `caminus doctor`.

## What Caminus is

- **Custom `gfx1100` HIP kernels (`kernels/`):** hand-tuned RDNA3 machine code compiled to `.hsaco` objects —
  register-budgeted persistent decode modules, WMMA prefill GEMMs and FlashAttention tiles, quantized matvecs
  (`Q4_K`, `Q6_K`, `Q8_0`, `Q2_0`, `IQ*`), and fused training kernels (`kernels/train_*.hip`).
- **K3 persistent decode engine (`python/caminus/engine/`):** runs every layer of a token pass in a single GPU kernel
  launch over a host-built task tape, with PCIe peer-to-peer tensor parallelism across two cards.
- **Batched prefill &amp; prompt cache (`prefill/`, `cache/`):** chunked prefill with VRAM and disk checkpointing so
  multi-turn conversations restore in seconds without re-reading the prompt.
- **Speculative decoding (`decode/`):** native multi-token-prediction (`--draft mtp`) and DFlash2 (`--draft dflash`)
  verification on one card or two, matching plain decoding output.
- **Experimental architectures &amp; low-bit training playground (`python/caminus/train/`, `kernels/train_*.hip`):** a
  direct laboratory for RDNA3 quantization and training research — Gated DeltaNet kernels, activation quantization,
  fused linear/head losses, and upcoming ternary/INT4 MMfreeLM inference and 4-bit activation training.
- **OpenAI &amp; Anthropic server + Python library (`serve/`, `caminus serve`):** standard HTTP/SSE endpoints, tool-call
  parsing, Prometheus `/metrics`, `/caminus/status`, and flight-recorder replay bundles.

## Get started

You need Python 3.12, PyTorch's ROCm build, and at least one AMD RDNA3 (`gfx1100`) GPU (RX 7900 XTX or RX 7900 XT
tested).

> [!NOTE]
> The PyPI `caminus` wheel is a **pure-Python (`py3-none-any`) distribution** (CLI, HTTP server, engine host code,
> training modules, and vendored GGUF reader); it does **not** bundle prebuilt `gfx1100` `.hsaco` code objects.
> Compile the `.hsaco` code objects locally from a source checkout with `./build.sh` — GPU entry points (`serve`,
> `start`, `restart`, `replay`, `doctor --gpu`) refuse up front with exit 2 and the build hint if no code objects are
> present.

**Recommended (source checkout + local kernel build):**

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm7.2   # PyTorch for AMD cards (not on PyPI)
git clone https://github.com/jdominick05/caminus.git && cd caminus
./build.sh                                                             # compiles gfx1100 .hsaco objects into build/
pip install --no-deps --no-build-isolation -e .
caminus doctor
caminus models
caminus pull thinkingcap
caminus start thinkingcap
```

Or install the pure-Python wheel from PyPI and point `CAMINUS_KERNEL_DIR` (or `kernel_dir` in
`~/.config/caminus/config.toml`) at your built `<checkout>/build` directory ([quickstart](docs/quickstart.md),
[building from source](docs/dev/building.md)):

```bash
pip install caminus
export CAMINUS_KERNEL_DIR=/path/to/caminus/build
caminus serve --model /path/to/model.gguf --port 8092
caminus serve --help
```

Every CLI subcommand (`models`, `pull`, `start`, `stop`, `restart`, `ps`, `logs`, `fit`, `serve`, `doctor`,
`download`, `kv-cache`, `flight`, `replay`, `purge`, `guard`, `version`) is documented in [the CLI reference](docs/cli.md).

### The model for your setup

| Your cards | What runs | Start with |
|---|---|---|
| One XT | ThinkingCap, the plain Qwen3.8 27B, Qwen3.6-35B-A3B | ThinkingCap |
| One XTX | Those three, plus Qwen3-30B-A3B and Swift 1.5 | Swift 1.5 |
| XTX + XT | Everything, including the Coder and the two-card forms | the Coder (both cards) |
| Two XTX | The same as XTX + XT. Untested: reports are welcome. | the Coder (both cards) |
| Two XT | Two-card Swift 1.5, ThinkingCap or Qwen3-30B-A3B, or two one-card models side by side; no Coder. Untested: reports are welcome. | ThinkingCap |

Qwen3-30B-A3B is the fastest writer on one 24 GB card. Every catalog model, its speed, and its context sizing:
[models](docs/models.md).

## Supported hardware

Supported and tested: RX 7900 XTX (24 GB) and RX 7900 XT (20 GB). Other `gfx1100` cards (RX 7900 GRE, Radeon Pro W7900,
W7800) are untested; Caminus will try them. Every other GPU is not supported yet. One card runs the one-card models; the
Coder needs two. Details on links, VRAM guards, and multi-card splits: [hardware](docs/hardware.md).

**Got other AMD hardware?** Please try Caminus on it and
[send a hardware report](https://github.com/jdominick05/caminus/issues/new?template=hardware_report.yml), even when it
works. [Feature requests](https://github.com/jdominick05/caminus/issues/new?template=feature_request.yml) are welcome too.

## Models

Measured decode throughput at short context on one RX 7900 XTX (two cards: XTX + XT on Linux, measured on the 0.4.0
release commit):

| Model | Cards | Decode | llama.cpp, same cards |
|---|---|---|---|
| Qwen3.8-Flash-Next Coder (59 GB, 262K context) | 2 (XTX + XT or XTX + XTX) | 104 tok/s; 122-201 with its drafter | 44 tok/s; 64-92 with the drafter |
| Qwen3-30B-A3B Q4_K_M (19 GB) | 1 (24 GB); or 2 | 257 tok/s; served, 221 on two cards against 253 on one (two cards are faster from about 32K) | 149 tok/s; 113 on two cards (`-sm tensor`) |
| Swift 1.5 27B Q4_K_M (19.5 GB) | 1 (24 GB); or 2 | 44 tok/s; 63 on two cards | 37 tok/s; 43 on two cards (`-sm tensor`) |
| ThinkingCap 27B RCO 4.2 bpw (16.4 GB) | 1; or 2 | 50 tok/s; 71 on two cards | 41 tok/s; 45 on two cards (`-sm tensor`) |
| Qwen3.8-27B GSQ-RCO IQ3_S (14.2 GB) | 1 | 56 tok/s | 44 tok/s |
| Qwen3.6-35B-A3B GSQ-hybrid 2-bit (12.2 GB, 262K context) | 1 | 237 tok/s (211 on an XT) | 113 tok/s (94 on an XT) |

**Paused catalog entries:** Qwen3.6-35B-A3B's HauhauCS file, Qwen3-Coder-Next, and AREX-2
([models](docs/models.md#the-models)). Prompt reading speeds, context sizing, and methodology:
[models](docs/models.md), [benchmarks](docs/dev/benchmarks.md).

Qwen3-30B-A3B, Qwen3.6-35B-A3B, Swift 1.5, ThinkingCap, and Qwen3.8-27B run on Caminus's own code at every step — from
reading the GGUF file to the output token, with no `llama.cpp` code on their path
([details](docs/dev/qwen3-30b-a3b.md)).

## Research &amp; training playground

Caminus is built to test RDNA3 kernel ideas directly against hardware floors and independent references:

- **Own-quant inference:** clean-room GGUF readers, BPE tokenizer, and RDNA3 quantized tiles validated against float64
  host oracles (`python/caminus/ref_*.py`).
- **Low-bit training (`python/caminus/train/`, `kernels/train_*.hip`):** HIP kernels for Gated DeltaNet recurrences,
  fused RMSNorm/Swish/SiLU+act-quant, quantized linear layers, and fused LM-head cross-entropy
  ([training stack notes](docs/dev/training-stack.md)).
- **Active roadmap on `main`:** native Windows ROCm 7.2 support and MMfreeLM (`HGRNBitForCausalLM`) ternary K3
  inference, followed by RDNA3 INT4 (`v_wmma_i32_16x16x16_iu4` / `v_dot8_i32_iu4`) 4-bit activation training that
  exports Hugging Face `safetensors` checkpoints directly servable by `caminus serve`.

### Scoreboard: our kernels against AMD's

For each model, Caminus's own kernels against the fastest open-source RDNA3 kernels from AMD measured at that model's
real shapes (FlyDSL's fp16 WMMA GEMM, rocKE's WMMA attention), and decode against the memory-read floor (the bytes a
token reads at the card's measured read peak). **beat**: faster; **matched**: within 10 %; **behind**: slower, by the
factor given. AMD's kernels were measured on an RX 7900 XT and not rerun for 0.4.0; each cell links to its measurement.

| Model | Prefill GEMMs (FlyDSL fp16) | Decode attention (rocKE split-KV) | Prefill attention (rocKE WMMA) | Decode against the read floor |
|---|---|---|---|---|
| Qwen3-30B-A3B | [behind, 1.51x (XT)](docs/dev/yardsticks.md#prefill-gemms-qwen3-30b-a3b-and-qwen36-35b-a3b-grouped-experts) | not measured | [matched, 1.07x ahead at 30K (XT)](docs/dev/yardsticks.md#prefill-attention-at-depth-qwen36-35b-a3b-and-qwen3-30b-a3b-geometry) | [behind, 52 % of the floor (XTX)](docs/dev/yardsticks.md#decode-matvec-against-the-read-floor) |
| Qwen3.6-35B-A3B | [behind, 1.38x (XT)](docs/dev/yardsticks.md#prefill-gemms-qwen3-30b-a3b-and-qwen36-35b-a3b-grouped-experts) | [behind, 1.32x at 32K; matched at 128K (XT)](docs/dev/yardsticks.md#decode-attention-as-its-own-kernel-qwen35moe-geometry) | [matched, 1.07x behind at 30K (XT)](docs/dev/yardsticks.md#prefill-attention-at-depth-qwen36-35b-a3b-and-qwen3-30b-a3b-geometry) | not measured |
| Qwen3.8-Flash-Next Coder | not measured | not measured | not measured | not measured |

## Documentation

- **Use Caminus:** [quickstart](docs/quickstart.md) · [CLI reference](docs/cli.md) · [models](docs/models.md) ·
  [hardware](docs/hardware.md) · [configuration](docs/configuration.md) · [troubleshooting](docs/troubleshooting.md) ·
  [verify a release](docs/verifying.md) · [what changed](CHANGELOG.md)
- **Internals &amp; research:** [how it works](docs/dev/architecture.md) · [building from source](docs/dev/building.md) ·
  [testing](docs/dev/testing.md) · [GPU safety](docs/dev/gpu-safety.md) · [training stack](docs/dev/training-stack.md) ·
  [benchmarks](docs/dev/benchmarks.md) · [yardsticks](docs/dev/yardsticks.md)
- **Contribute:** [CONTRIBUTING.md](CONTRIBUTING.md) · [AGENTS.md](AGENTS.md)

## License &amp; CLA

Copyright (C) 2026 jdominick05. Caminus is licensed under the [GNU AGPL v3.0 or later](LICENSE). Third-party code and
its notices: [THIRD_PARTY.md](THIRD_PARTY.md). Outside contributions require signing the
[Contributor Licence Agreement](CLA.md).

Caminus does not include any model weights. Each model comes from its own repository under its own licence; read it
before using the model ([models](docs/models.md#licences)).
