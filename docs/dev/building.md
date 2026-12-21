# Building from source

By the end of this page you will have a checkout that builds the `gfx1100` GPU code objects, runs the tests, and can
build a wheel.

## What you need

- Python 3.12 and PyTorch's ROCm build ([quickstart](../quickstart.md)).
- **ROCm / TheRock ROCm 10.2** (tested on Linux with nightly `10.2.0a20261011`) for `amdclang++` and device LTO. Point
  `ROCM_PATH` at it. Another compiler version produces different machine code, and bitwise gates compare exact bytes.
- **The ignite-llama fork of llama.cpp at commit `e4e3f8eda`**
  ([github.com/jdominick05/ignite-llama](https://github.com/jdominick05/ignite-llama)), in `IGNITE`. `build.sh` compiles
  against its ggml headers, and the vendored quantized GEMMs in `kernels/ggml_mmq` come from it.

```bash
git clone https://github.com/jdominick05/ignite-llama && git -C ignite-llama checkout e4e3f8eda
git clone https://github.com/jdominick05/caminus && cd caminus
```

## Build kernels

```bash
export ROCM_PATH=/path/to/therock IGNITE=/path/to/ignite-llama
./build.sh                                   # every kernels/*.hip and kernels/objects.tsv row -> build/*.hsaco
```

A checkout runs without installing: `python -I tools/caminus.py COMMAND` runs the CLI, and the package imported from
`python/` finds `build/` automatically.

## Build a wheel

Pure-Python wheel (GitHub-hosted Option A release form):

```bash
python -m build --outdir dist .
```

Wheel with staged `gfx1100` code objects (local ROCm build):

```bash
./build.sh
python -I tools/release/stage_kernels.py     # stages RUNTIME_SET + provenance.json into python/caminus/hsaco/gfx1100
CAMINUS_REQUIRE_KERNELS=1 python -I -m pip wheel . --no-deps --no-build-isolation -w dist
```

Release packaging details: [releasing](releasing.md).

## Next

- [Testing](testing.md): CPU suites, GPU gates, and accuracy rules.
- [GPU safety](gpu-safety.md): rules for running GPU code safely on a workstation.
