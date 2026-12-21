# Quickstart

By the end of this page a model will be running on your Radeon RDNA3 card and serving an OpenAI- and
Anthropic-compatible HTTP API. It takes a few minutes plus the model download (12 to 59 GB depending on the model:
[models](models.md)).

## What you need

- Linux x86-64 (`amdgpu` driver) or Windows 11 with AMD ROCm 7.2 (production Qwen benchmarks were measured on Linux;
  native Windows support is under active development on `main`).
- At least one AMD Radeon RX 7900 XTX or RX 7900 XT (`gfx1100`). Other cards: see [hardware](hardware.md).
- Python 3.12 and PyTorch's ROCm build.
- On Linux: your user in the `render` and `video` groups (`sudo usermod -aG render,video $USER`, then log out and back
  in).

## 1. Install Caminus and build `gfx1100` code objects

Install PyTorch's ROCm build first (PyPI's default `torch` wheel is CUDA-only). Because PyPI releases ship as a
pure-Python (`py3-none-any`) wheel without prebuilt `.hsaco` objects, compile the `gfx1100` code objects locally with
`./build.sh` ([building from source](dev/building.md)):

```bash
python3.12 -m venv ~/caminus-venv && source ~/caminus-venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocm7.2
git clone https://github.com/jdominick05/caminus.git && cd caminus
./build.sh
pip install --no-deps --no-build-isolation -e .
```

If you prefer installing the released wheel from PyPI instead of an editable checkout, point `CAMINUS_KERNEL_DIR` (or
`kernel_dir` in `~/.config/caminus/config.toml`) at your built `<checkout>/build` directory:

```bash
pip install caminus
export CAMINUS_KERNEL_DIR=/path/to/caminus/build
```

Without compiled code objects, GPU entry points (`caminus serve`, `start`, `restart`, `replay`, `doctor --gpu`) refuse
up front with exit 2 and the build hint.

## 2. Check your machine and pick a model

```bash
caminus doctor          # checks Python, dependencies, GPUs, guard, and paths (CPU-only)
caminus doctor --gpu    # launches one smoke kernel per card under the guard
caminus models          # lists catalog models, card requirements, and measured speeds
```

Fix any `FAIL` line reported by `caminus doctor` ([reading `caminus doctor`](troubleshooting.md#reading-caminus-doctor)).
Pick a model that fits your cards ([the setup table](../README.md#the-model-for-your-setup)) and read its licence before
commercial use ([licences](models.md#licences)).

## 3. Download and start a server

```bash
caminus pull thinkingcap       # downloads from Hugging Face with resume and sha256 checks
caminus fit --model ~/.local/share/caminus/models/ThinkingCap-Qwen3.8-27B-GGUF-RCO-4.2bpw/ThinkingCap-Qwen3.8-27B-RCO-4.2bpw.gguf --json
caminus start thinkingcap      # starts in the background on the best card, auto-sizing context
caminus ps                     # shows running servers, endpoints, and cards
caminus logs thinkingcap -f    # follows the server log
```

Or run directly in the foreground:

```bash
caminus serve --model /path/to/model.gguf --port 8092
```

Point any OpenAI- or Anthropic-compatible client at `http://127.0.0.1:8092/v1` (or `http://127.0.0.1:8092` for the
Anthropic Messages API). Stop a background server with `caminus stop thinkingcap` (or `caminus stop --all`).

## Next steps

- [CLI reference](cli.md): every command and option.
- [Models](models.md): model catalog, speculative decoding (`--draft mtp` / `dflash`), `--kv q8`, and `--long-context`.
- [Hardware](hardware.md): supported cards, PCIe link rules, and the VRAM guard.
- [Configuration](configuration.md): paths, `config.toml`, and `caminus serve` options.
- [Troubleshooting](troubleshooting.md): what each `caminus doctor` line and error means.
- [Building from source](dev/building.md) and [testing](dev/testing.md): compiling kernels and running the gates.
