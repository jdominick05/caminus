# AGENTS.md

The guide for AI coding agents working in this repository (any tool). Humans: start at README.md and CONTRIBUTING.md.
CLAUDE.md imports this file.

## What this is

- Caminus: an inference engine for AMD RDNA3 (gfx1100) written from the kernels up; CLI and Python package `caminus`.
- It serves six models through an OpenAI / Anthropic API (`caminus serve`): the Qwen3.8-Flash-Next GSQ-RCO Coder (two
  cards, with the DFlash2 drafter), the plain Qwen3.8-27B GSQ-RCO IQ3_S (one card, dense), Qwen3.6-35B-A3B GSQ-hybrid (one
  card, own code: `arch.Q35MoE`, `engine/q35_moe.py`), Qwen3-30B-A3B Q4_K_M, Swift 1.5 27B Q4_K_M and ThinkingCap 27B RCO 4.2 bpw (dense; each on one card, Swift 1.5, ThinkingCap and Qwen3-30B-A3B also on two; on
  Caminus's own code from the GGUF file to the token: docs/dev/qwen3-30b-a3b.md; Swift: `arch.Dense35`). Swift 1.5 and ThinkingCap also take
  `--draft mtp` (their own multi-token-prediction block; `decode/mtp35.py`) and `--draft dflash` (its base
  model's DFlash2 drafter; `decode/dflash35.py`), on one card or two. `python/caminus/models.py` is the catalog.
- K3, the core: a persistent decode megakernel; one GPU launch per pass walks a tape of tasks; two cards work as one
  through tensor parallelism over PCIe peer-to-peer.
- Tested on one machine only: an RX 7900 XTX (drives the monitors) + an RX 7900 XT on a PCIe 4.0 x4 link, 29 GiB RAM, Linux.
- The Coder runs at its measured split (10 / 12) on every pair (`arch.Coder.split`), so it needs a 24 GB card 0: XTX + XT
  (tested) or XTX + XTX (same shapes, unmeasured). The even split (8 / 10) can't prefill: each card's expert slice is 320
  rows and the vendored MMQ only takes whole 128-row tiles (the shared expert's non-Q6_K gate / up go through `mmq.mm`).
- llama.cpp is the yardstick, not the source of the math: the ignite-llama fork at e4e3f8eda
  (github.com/jdominick05/ignite-llama). Quantized pairs still on its math (ggml-cuda's vec_dot, the vendored MMQ) are
  gated bitwise against it; each pair moves to Caminus's own kernels under docs/specs/spec-own-quant.md, which ends
  with no decode module or prefill object including a ggml-cuda header. Kernel builds and the gates need the fork; the
  installed package doesn't. Older notes name its development commit 842653396.
- Comments cite a private history: commit hashes, decision ids (D-281 = the KLD floor gate below), step names
  (`impl:package`), plan documents not in this tree. Treat them as labels; code and tests are the authority.

## Where to look

| Need | Read |
|---|---|
| How the pieces fit | docs/dev/architecture.md |
| Terms (live state, checkpoints, gates) | GLOSSARY.md |
| Contracts of the drafters, prefill, cache, metrics | docs/specs/spec-*.md |
| The engine's design and measured history | docs/dev/engine-design.md |
| Building, testing, GPU rules | docs/dev/building.md, testing.md, gpu-safety.md |
| Adding a model family | docs/dev/adding-a-model.md |
| Where each published number comes from | docs/dev/benchmarks.md |
| Outside RDNA3 kernels (FlyDSL, rocKE, CK, AITER) measured at our shapes: yardsticks and borrow sources, never dependencies | docs/dev/yardsticks.md |
| The model that runs on own code only, and its gates | docs/dev/qwen3-30b-a3b.md, tests/test_own_code.py |
| User-facing behaviour | docs/*.md (quickstart, panel, models, hardware, harnesses, troubleshooting, cli, configuration) |
| The agent environment (`caminus ember`): its module map, rules and tests | docs/dev/ember.md (users: docs/ember.md, docs/ember-quickstart.md) |
| Why the Growth rules exist (what agents do to a tree over time), and what checks them | ENTROPY.md |
| Agent skills: after a kernel edit (`kernel-change-evidence`), before calling a pull request ready (`pr-ready`) | .agents/skills/*/SKILL.md (linked from .claude/skills) |

## Layout (the parts that need a reason)

- `kernels/*.hip`: device code only; `./build.sh` writes `build/*.hsaco` and records provenance. A variant of a source
  (a define over it: `_trace`, `_tp`, `_ver`, `_kvq8`, `_yarn`, ...) is a row of `kernels/objects.tsv` (object, source,
  defines), not a file; `tools/own_closure.py` reads the same table. Names: `<stage>_<arch>[_<model>][_<variant>...]`,
  stage `dec` (K3 decode modules), `pf` (prefill), `ops` / `quant` / `kv` (headers), `bench` / `ref` (tools only),
  `train` (the S1 stack), `samp` (the sampler); arch the GGUF architecture (`q3m` qwen3moe, `q35` qwen35, `q35m`
  qwen35moe, `q4x` qwen4exp, `q3n` qwen3next; `gg`: llama.cpp's math); variants in the order `tp`, `ver` | `mtp` |
  `dflash`, `kvq8`, `yarn`, `trace`.
- The builds of `kernels/dec_q4x_gg.hip` (`dec_q4x_*`, `dec_q35_arex*`, `dec_q35m_gg*`, `dec_q35m_hh*`, `dec_q3m_gg*`, `dec_q3n*`:
  `k3.GGUF_BUILDS`) are ONE engine compiled with different op / format whitelists: a persistent kernel has one
  register allocation for all its ops (budget 96 VGPRs, 0 spills) and a ~120-160 KB body against a 32 KB I-cache.
  The own decode modules (`dec_q3m*` but `dec_q3m_gg*`, `dec_q35m`, `dec_q35m_kvq8*`) instead declare the workgroups per WGP their grid keeps resident
  (`K3_PER_WGP` in `kernels/dec_core.hip`) and take the VGPR cap that count allows: 5 (the XT's grid, cap 144) in
  `<name>.hsaco`, 4 (the XTX's, cap 192) in the `<name>_w4.hsaco` that `build.sh` adds and `caminus.engine.k3.card_object`
  loads on a card whose grid is 4 per WGP. `objcheck` reads the count from the object.
  Register budget exemptions (`tools/gates/objcheck.py` `EXEMPT`, issue #127): each may sit outside the budget at no
  more than its recorded counts, and `objcheck check` fails it past them. `dec_core` (109 VGPRs), `dec_core_trace` (110) and
  `dec_core_u16` (173) are the old monolithic module and its variants, development and tests only (not in the installed runtime set);
  `dec_q4x_gsq_ver` and `dec_q4x_gsq_mtp_ver` (the Coder's decode modules, shipped) and `dec_q4x_gsq_ver_trace` keep the one
  spilled VGPR they have had since 0.1.0 (160 B private segment; their speed is what the Coder's benchmarks measure).
  Every other object stays inside the budget; a new exemption needs its reason here and in `EXEMPT`.
- A decode module holds only the ops its model's decode tape runs (`dec_q3m.hip`: 7 ops, `k3.Q3M_LEAN_OPS`, built without the ggml headers).
  `dec_q3m_ver.hip` is the same ops in T-token forms for verify passes (`engine/q3moe_verify.py`): every T-token
  statement sits under `#ifdef K3_Q3M_VER` with the decode text in `#else`, so the decode module's object never changes.
  Every op inlined into `k3_run` adds live scalars; past the SGPRs, each segment hop of each wave pays the reloads
  (qwen3moe: 190 spilled scalars -> 79, XT 5.33 -> 4.78 ms per token at the same grid, same bits). An op for prefill,
  verify or a drafter goes into its own module, never into a decode module; the host refuses it there.
  `dec_q35_swift.hip` is the dense qwen35 line's decode module on own code (`k3.Q35S_OPS`, `engine/q35_dense.py`):
  its header `ops_q35.h` takes `ops_q3m.h`'s ops under `K3_OPS_NO_DISPATCH` and dispatches its own
  tape's, so an edit there must leave the qwen3moe modules' machine code unchanged (compare the `.text` sections).
  `dec_q35m.hip` is the qwen35moe line's (Qwen3.6-35B-A3B) decode module on the same own code (`k3.Q35MOE_OPS`,
  `engine/q35_moe.py` `Moe35Own`): `ATTN_G` 8, the 30B's `OP_ROUTER`, the `ops_own.h` weighted `add_rms16` (its 9th
  slot is the gated shared expert), the own Q2_0 expert tile (`K3_OWN_Q2_0`) and the wave-per-row Q8_0 tile
  (`K3_Q35_MV16_ROW`, `quant.h` `own_row_q8_0_w`; `tests/engine/test_q35m_mv16.py`), all behind macros the dense
  modules do not define; an edit there must leave both the dense and the qwen3moe modules' `.text` unchanged.
  Their decode attention is the split pair of `kernels/ops_attn_split.h` (`K3_Q35_ATTN_SPLIT`, defined by the Swift and
  ThinkingCap module files, the MTP drafter modules too, not by the DFlash modules; `k3.Q35_SPLIT_MODULES`): the header's `K3_Q35_ATTN_SPLIT` branch
  swaps only the ggml-typed lines (LDS scratch, q8_0 block size, half conversions), so the GGUF modules' code stays
  unchanged and the pair is bitwise `dec_q35_arex`'s on the same cache (`tests/engine/test_q35_split_attn.py`); the
  records (`q35_dense.attn_part_elems`) are counted in every projection.
  `dec_q35_tcap.hip` is the same line's module for ThinkingCap's formats (`k3.Q35T_MODULES`): `ops_q35_tcap.h` takes
  `ops_q35.h`'s ops under `K3_Q35_NO_DISPATCH` and adds the IQ4_XS / IQ3_XXS / IQ3_S / IQ2_S / Q5_K / Q6_K
  one-round-trip matvec, the IQ2_S embedding and a launch hook staging the IQ grids; an edit there must leave
  `dec_q35_swift`'s `.text` unchanged. `engine/q35_dense.py module_of` picks the module from the file's formats.
  Their two-card builds `dec_q35_swift_tp` / `dec_q35_tcap_tp` (`k3.Q35_TP_OF`, `engine/q35_dense_tp.py`,
  `caminus serve --cards 2`) define `K3_TP`, which adds OP_XCHG from `kernels/ops_xchg.h` (the same exchange the GGUF
  modules include from `ops_gg.h`); the one-card modules' `.text` must stay unchanged by anything under `K3_TP`.
  Two-card drafting (`caminus serve --cards 2 --draft mtp|dflash`) is served for Swift 1.5 and ThinkingCap, DFlash2 by
  default (`Dense35.DRAFT_DEFAULT` keyed by (module, 2), under serve's 32K rule; docs/dev/testing.md "Dense two-card
  drafting" holds its gates). `arch.Dense35TP.draft_refusal` refuses it for a file whose decode module has no two-card
  verify object (`k3.Q35_TPV_OF`; the plain 27B's `dec_q35_gsq` has no two-card form), and the model picker offers two
  cards only for `Dense35TP.two_card_models`. It runs the verify tape
  (`engine/q35_dense_verify_tp.py`) on both cards and the one-card drafter beside it (`engine/q35_draft_tp.py`
  `DraftTarget35TP`: that card's device and embedding, a full head copy, named attributes only); MTP on card 0, DFlash on
  the card `Dense35TP.draft_card` picks once at placement from `context_fit` (stored in `opt['placement']`, read back by
  build). Its head copy and the drafter weights load through the trunk's uploader (`Uploader.loading` frames them in
  `CAMINUS_UPLOAD_LOG`). The two `_tp_ver` objects are in the installed runtime set; the drafters are the one-card objects.
  `dec_q35_swift_ver` (`k3.Q35V_MODULES`, `engine/q35_dense_verify.py`) is the Swift module with `K3_Q3M_VER`: the
  T-token verify passes for speculative decoding, on the decode engine's weights and states (`Dense35Own(spec_T=4)`
  keeps 4 tokens' saved inputs per DeltaNet block and lets its guard take commits up to 4; the served engine keeps
  spec_T 1). Its T-token statements sit under `#ifdef K3_Q3M_VER` in `ops_q35.h`, so `dec_q35_swift`'s `.text`
  stays unchanged; `tests/engine/test_q35_verify.py` is its bitwise gate.
  `dec_q35_swift_mtp` (`k3.Q35M_MODULES`, `engine/q35_mtp.py`) is Swift's drafter: its multi-token-prediction block
  (all Q4_0: `kernels/quant_q4_0.h`) in T-row tapes plus `OP_OWN_ARGMAX`, whose key the next chained step's embedding
  reads on the device. Its device dispatch keeps the trunk's ops (without them `k3_run` took 96 VGPRs and spilled 5);
  `k3.Q35M_OPS` and its `MODULE_CAPS` are what refuse them, and Q4_K is compiled out of its matvec op.
  `tests/engine/test_q35_mtp.py` is its gate (T-row rounds bitwise one-row rounds; drafts against the fp32 block).
  `dec_q35_tcap_mtp` (`k3.Q35TM_MODULES`, `k3.Q35TM_OPS`) is ThinkingCap's: its Q6_K block on the planes' T-token
  tiles (`ops_q35_tcap.h` compiles only that format's loop under `K3_Q35_MTP`), its Q8_0 head as a rows tile, the IQ2_S
  embedding reading the argmax key; the same gate runs it.
  `dec_q35_swift_dflash` (`k3.Q35DF_MODULES`, `engine/q35_dflash.py`) is Swift's DFlash2 drafter: the Swift module's T-token
  matvecs (Q8_0 weights, the target's Q6_K head and Q4_K embedding read in place) plus `kernels/ops_q35_dflash.h`
  (`K3_Q35_DF`: the drafter's conv, top-k, selector, ring KV append and non-causal windowed attention, fp32, no ggml types;
  the Coder's `ops_q4x_dflash.h` stays untouched). Its ring is 4096 rows per drafter layer, position p in row p & 4095;
  `decode/dflash35.py` keeps the injected interval on the host and drafts only where it covers the window.
  `tests/engine/test_q35_dflash.py` is its gate (against `caminus/ref_dflash.py`'s float64 drafter; grids bitwise).
  `dec_q35_tcap_ver` (`k3.Q35TV_MODULES`) is ThinkingCap's verify module: `dec_q35_tcap.hip` with `K3_Q3M_VER`, its
  formats' T-token tiles in `kernels/quant_tcap_ver.h` (each token the one-token tile's statements in order; the IQ
  tiles decode one row at a time to stay inside 96 VGPRs) behind `ops_q35_tcap.h`'s `q35t_op_mv` (one row loop per
  format). `tests/engine/test_q35_verify.py GGUF` gates both lines; `benchmarks/q35_verify_trace.py` splits a pass's
  time per segment kind. `dec_q35_tcap_dflash` (`k3.Q35TDF_MODULES`) is the DFlash2 drafter on ThinkingCap's module
  (IQ2_S embedding, Q8_0 head as a rows tile; no OWN_MV and no IQ grids in its LDS: 11 KB a workgroup); the IQ2_S grid
  sits in LDS as magnitude bytes (8 KB): the verify module takes 16.7 KB a workgroup, so 7 per WGP fit, not 8
  (`k3.resident_grid` and every `Engine.run` refuse a grid whose workgroups' LDS passes a WGP's 128 KB: `k3.check_resident`);
  `dec_q35_tcap.hip` defines `K3_Q35_ATTN_SPLIT` for every module but the
  DFlash one (the MTP drafter's too), as `dec_q35_swift.hip` does.
  The two-card path imports no gguf-py: its slots are `engine/tp_slots.py`, its prefill exchange `prefill/xchg.py`
  (`tests/engine/test_q35_tp_cpu.py` checks the imports with gguf-py and tokenizers refused).
  ThinkingCap's TP verify row (`dec_q35_tcap_tp_ver`) alone defines `K3_Q35_GDN_LOCAL_BASE`: empty asm operands keep GDN STEP/SAVE
  geometry and replay pointers inside their dispatch branches. Preserve the addresses and floating-point statements;
  check the whole build's object isolation and register budget before running its TP bitwise gates.
  Plain Qwen3.8-27B GSQ-RCO uses `dec_q35_gsq` / `pf_q35_gsq` and `Q35R_*` host names; `Q35G_*` belongs to
  Qwen3.6, so reusing it changes another model's dispatch. Its verify pass is three launches: prefix, the one IQ1_M
  ffn_gate on `dec_q35_gsq_ver_m`, then suffix on `dec_q35_gsq_ver` with a scratch embedding to stage the IQ grids.
  Isolating IQ1_M keeps the persistent allocation within 96 VGPRs; other IQ1_M placements are refused on the host.
  Its MTP module uses the Q6_K block and Q4_K head; its DFlash module includes that head without staging IQ grids.
  All four verify/drafter objects belong to the explicit installed runtime. CPU tape/selector and staging tests
  check their inclusion; finding them in a checkout's build directory does not prove that a wheel ships them.
- `kernels/quant_q2_0.h`: the own Q2_0 tile (the GGUF blocks read in place, any K % 64; half-wave rows at K <= 512),
  for Qwen3.6's routed experts and the Coder's Q2_0 down; no decode module includes it yet. `kernels/bench_own_mv_q2_0.hip` holds
  its standalone plain and grouped forms (`tests/engine/test_own_q2_0.py`, `benchmarks/q36_gacc.py`).
- `kernels/dec_q35m_attn.hip`: Qwen3.6-35B-A3B's decode attention (T 1, F16 / Q8_0 KV, split-KV with a fused merge) as its own
  launch outside k3_run, through `engine/dec_q35m_attn.py` (`tests/engine/test_dec_q35m_attn.py`, `benchmarks/attn_bench.py --new`;
  docs/dev/yardsticks.md). `Moe35Own` runs it from `q35_moe.ATTN_FROM` on: its tape cut at each attention layer's split
  pair (`k3.Engine.split`: launches of their own on one stream, a dependency on an earlier launch dropped), the kernel
  between the slices (`tests/engine/test_q35m_slices.py`: the slices with the pair launched alone are the single launch's
  bits). In the installed runtime set beside `dec_q35m` (`device/kernels.py` `Q35MOE_OWN`): every `Moe35Own` on a card loads it.
- `MODULE_CAPS` in `engine/k3.py` lists each module's (op, format) pairs; the host refuses anything else (the device's
  default case would silently decode an unknown format as Q8_0).
- Dense Q8 KV is staged under separate one-card `*_kvq8` objects; pair each new object's scalar-spill count with its F16
  counterpart by hand, since objcheck cannot infer that relationship from a new filename. Qwen3-30B-A3B's Q8 KV
  (`dec_q3m_kvq8`, `pf_q3m_kvq8`, two cards `dec_q3m_tp_kvq8`) is served with `caminus serve --kv {f16,q8}`
  (default f16): its statements sit under `K3_Q3M_KV_Q8` / `Q3P_KV_Q8` with the F16 text in `#else`, all three objects are in
  the installed runtime set, and every other registry entry refuses `q8` (`Arch.kv_check`). Detail: docs/dev/q8-kv.md.
- `kernels/ggml_mmq/`: llama.cpp's MMQ, vendored (`tools/release/vendor_mmq.py --check`); build.sh compiles it the way the
  fork does, one object per format. Don't move it to the `--offload-device-only` path or merge formats: the code changes.
- Paused: Qwen3.6-35B-A3B's HauhauCS file, Qwen3-Coder-Next and AREX-2. Their engines and kernels stay; `models.PAUSED` keeps them
  out of the catalog, the panel and `caminus pull` / `start` (and the brain / hands team), and `arch.PAUSED` makes
  `caminus serve` refuse their architectures (qwen35moe, qwen3next, qwen35; the catalog's Qwen3.6 GSQ file serves on
  `qwen35moe-own`, so only another qwen35moe file is refused). `CAMINUS_ALLOW_PAUSED=1` lifts both (development
  and gates). Re-enabling one: remove it from both, then rerun its benchmarks.md rows.
- `python/caminus/arch.py`: the architecture registry (`ARCHS`); serve, replay and the CLI never branch on the architecture.
  Placement, auto context and `caminus fit` share its context projection and room calculation. Keep the allocator margin
  below the guard distinct from the cache/display reserve; `tests/test_context_fit.py` checks parity at the fit limit
  and refuses GPU initialization in metadata reports. Failed projections return no numeric maximum. `caminus fit`
  reports `max_ctx` per KV format (`{f16, q8}`, each projected on its own, q8 null without a Q8 build); `--kv` selects
  only which format's placement the report describes.
  `meta()` keeps the header's `rope.scaling.*` keys; every entry refuses a file that sets them (`Arch.rope_refusal`, from
  serve's `recipe` and replay): no engine applies a file's RoPE scaling keys, and such a file is never served unscaled.
  `rope_facts` holds each model card's native context and long-context recipe; `shipped` names what Caminus serves past
  the GGUF's context: the Coder's NTK mode, and Qwen3-30B-A3B's opt-in YaRN x4 (`_Q3MLong`, `--long-context` or an explicit
  `--max-ctx` past 40,960; `Arch.long_mode` resolves it in `recipe` before placement, every other entry refuses the flag;
  `_Q3MLong.long_refusal` refuses a qwen3moe file whose header is not that model's, context_length 40,960 and
  rope.freq_base 1e6, or that has codebook / row-scale tensors).
  YaRN runs on separate objects (`k3.Q3M_YARN_OF`: `dec_q3m*_yarn`, `pf_q3m*_yarn`); the default objects keep their
  code, and each YaRN object's spilled scalars must equal its native peer's (53 / 19 / 66 / 33): objcheck cannot pair
  them. Detail: docs/dev/qwen3-30b-a3b.md, "The long-context mode".
- `engine/`: `flashnext_tp.py` (the Coder, two cards), `qwen35_one.py` (one-card Qwen3.6 / AREX-2), `qwen3next_tp.py`,
  `q3moe_one.py` (Qwen3-30B-A3B: own reader, own kernels; `tests/test_own_code.py` keeps ggml headers, gguf-py and the
  tokenizers library off its path), `q3moe_tp.py` (the same model on two cards on `dec_q3m_tp`: kv heads and each
  expert's rows split, router replicated; `check_replicas` compares the residual and every layer's router ids; served by
  `caminus serve --cards 2` through `arch.Q3MoETP` (`TWO_CARD['qwen3moe']`; one card stays the default, the picker offers
  two for `Q3MoETP.two_card_models`): card 0 is the bigger card (placement's order) and takes 512 of each expert's 768
  rows, a smaller card 0 is refused (`pair_refusal`), max_ctx auto capped at the file's 40,960 (131,072 in the
  long-context mode); both objects
  (`dec_q3m_tp`, `pf_q3m_tp`) are in the installed runtime set, with its Q8 KV build (`--kv q8`);
  `tests/engine/test_q3moe_tp_cpu.py`, GPU gate
  `tests/engine/test_q3moe_tp.py`). Its batched
  prefill is `prefill/q3m_tp.py` (`Q3MPrefillTP`: the one-card chunk per card on its slices and KV rows, 2 exchanges per
  layer through `prefill/xchg.py` in micro-chunks so an exchange overlaps the next piece's compute; the FFN partial
  weighted over its slots first by `kernels/pf_q3m_tp.hip`, its own object so `pf_q3m.hsaco` stays unchanged;
  `tests/prefill/test_q3m_prefill_tp_cpu.py`, GPU gate `tests/prefill/test_q3m_prefill_tp.py`, `--probe` on one card first).
- `prefill/`: the batched prefill; every op is bitwise its K3 decode op on the same inputs; `driver.py` is the shared shell.
  Coder target KV follows the engine's `q8` policy: Q8 uses rotated blocks, F16 unrotated half rows. The QSA indexer
  stays Q8 in either mode. F16 target append and split attention use `pf_gg_attn_f16`; keep the default Q8 object
  unchanged. `tests/prefill/test_prefill_attn.py` / `test_prefill_qsa.py --kv f16` are its bitwise gates.
  `q3m.py` (qwen3moe), `q35own.py` (the dense qwen35 line on own code) and `q35moe.py` (qwen35moe: Qwen3.6-35B-A3B on
  `Moe35Own`, F16 or Q8 KV (`kernels/objects.tsv pf_q35m_kvq8`: docs/dev/q8-kv.md), the native rope or YaRN (`kernels/objects.tsv pf_gg_attn_q35m_yarn`: `pf_qk_nr` under `PF_QK_YARN`); `kernels/pf_q35m.hip` adds the router with the gated shared weight, the
  9-slot grouping (`q3p_group` under `Q3P_GROUP_Y9`) and the grouped Q2_0 expert GEMM to `pf_q35_swift.hip`'s; `tests/prefill/test_q35m_prefill_ops.py` (G1)
  and `tests/prefill/test_q35_prefill.py` (G-model, both lines)) are the exceptions: their own WMMA GEMMs
  (`kernels/pf_q3m.hip` with the 30B's wide tiles and fused gate | up in their own max-ilp object `kernels/pf_q3m_mm.hip`
  (bitwise the narrow tiles' rows, one card only: `Ops(wide=False)` on two), the 35B's wide Q2_0 expert tiles, fused gate | up
  and dense Q8_0 LDS tile likewise in `kernels/pf_q35m_mm.hip` (`q35moe.Ops(wide=False)`: the narrow arm, test and benchmark only), both on
  `kernels/pf_mm_wide.h`'s work item, rows and stores, `kernels/pf_q35_swift.hip`; ThinkingCap's
  `kernels/pf_q35_tcap.hip` adds the IQ GEMMs) and
  WMMA attention tiles (`q35p_attn_wm`, head dim 256; the 35B's `q35mp_attn` and the 30B's `q3mp_attn` (head dim 128), one source `kernels/pf_attn_g8.h` after rocKE's pipeline; the dense objects keep the old `q3p_attn` under `Q3P_ATTN_OLD`, never launched) are G-model gated, not bitwise (q35own's other
  ops are bitwise their decode ops); chunk geometry still changes no bit (RDNA3's WMMA is not exact for a zero product: see pf_q3m's attention).
- `cache/prompt.py` + `cache/livestate.py`: the prompt cache owns the only live state (token log, (i0, commit), counters).
  With a host-accept drafter (MTP, DFlash 35) the prompt runs and checkpoints as on a plain server: K3 passes up to
  n - 1, and every stop, prompt end and reply end at commit 1 (`PromptCache.settle_commit`: one decode-tape pass
  re-feeds the last row). A batched restart re-runs the last `commit` rows with prefill math (not bitwise decode), so a
  different commit would let drafting change a later reply at a near-tie.
- `serve/`: HTTP + SSE, template, tool parser, sampler; `EngineSession` declares the session contract
  (`contract_problems(sess)`); `k3_session.py` wires it to the engine through the cache.
  Response guards follow the parser's `think_open` policy: an optional opening tag cannot hide an untagged answer.
  Content classification keeps bounded marker prefixes across chunks; rejected JSON calls cannot alter earlier calls.
- `engine/upload.py`: how the own-code engines (Dense35Own, Moe35Own, Q3MoEOne, Dense35TP, Q3MoETP and the drafters on
  them) copy weights to the cards. `CAMINUS_H2D=pinned` (the default, one card and two: one 64 MiB pinned staging buffer per card,
  synced before each refill), `pageable` (the old blocking copy from ordinary memory, for A/B runs: it left whole host
  pages of wrong bytes in a routed-expert tensor on the card in 3 of 30 loads, and a pageable two-card load once faulted
  on the second card's SDMA engine) or `peer` (two cards: only card 0 reads host memory, through its pinned
  staging buffer; the second card's weights go on through a 64 MiB transit buffer on card 0, added to card 0's projection;
  no pageable copy). Every copy is checked (`CAMINUS_UPLOAD_CHECK=off` skips it): the card copy's word sum must equal the
  source's, else it is uploaded again (up to 2 times, reported on stderr) and then refused (`errors.UploadMismatch`:
  serve exits 75); the one-card engines also compare their load-end `weight_sums` (`upload.block_sums`; bare norms, router, GDN vectors, qk_par
  included) with the checked sums. `engine/flashnext.py`'s DirectReader (the Coder, its DFlash drafter and prefill feed,
  the paused GGUF engines) follows the same switches: O_DIRECT reads into 8 pinned buffers of 8 MiB, one pool per process (pageable: the old
  8 x 64 MiB anonymous ones; a piece under 1 MiB is refused), every host-to-card read checked through `Uploader.checked`
  and logged per piece (stage / start / done lines; FlashNextTP and DFlashK3 frame their loads). The copies FlashNextTP
  and DFlashK3 make from card 0 to card 1 are not checked. The torch drafters in `decode/` do not use it.
  `CAMINUS_UPLOAD_LOG=PATH` (off by default) logs every copy (tensor, card, the card that reads host memory, host address,
  bytes, start / done / dropped / check), the environment and /proc/self/maps; `tools/gates/sdma_classify.py` reads it to place a
  fault address in a live, freed or both (ambiguous) source. `tests/engine/test_q35_upload_cpu.py` is its CPU test.
- `device/host.py`: the host's cards from sysfs + KFD topology, never torch; `caminus serve` places itself and sets
  `HIP_VISIBLE_DEVICES` before HIP starts. `device/capacity.py`: every VRAM projection and check.
- `cmd/`: console commands; `panel/`: the Go control panel and monitor (`caminus panel`, `caminus top`).
  Session monitoring filters by the selected server's alias before applying its six-session limit; shared Qwen homes
  must not let another model's newer logs hide this server's sessions.
  `cmd/wizard.py` (`caminus wizard`) only orchestrates: each step is a caminus command run through one seam (`run_cmd`),
  printed first; what runs on which setup and the model to start with is `models.SETUPS`, which the README's table must
  equal (tests/docs/test_docs.py); `models.setup_here` picks the row for a host (the pair the link rule allows), for
  the wizard and Ember's default brain alike. Tests: tests/cmd/test_wizard.py (fake hosts).
- `ember/`: Ember, the agent environment (`caminus ember`; `caminus env` is kept as an alias; docs/specs/spec-ember.md): agent work as a second user on this machine over SSH, root only through a human-approved bridge; its system prompt is share/harness/ember/ROBOTS.md; stdlib only, no GPU, CPU tests only.
  `ember/resident/sandbox.py`: the resident's `sandbox` tool (untrusted code in a bubblewrap box; docs/dev/ember.md).
  `ember/resident/browser.py`: the resident's `browser` tool (Chrome in a sandbox box over the DevTools pipe; docs/dev/ember.md).
- `panel/openrgb.go`: optional agent-state lighting over backwards-compatible SDK v3. Active per-LED modes need no
  mode change; `openrgb.switch_modes` opts into temporary Direct/Custom/Static mode changes. Restore the first-seen
  colors and complete mode payload on exit, using freshly discovered identities and matching layouts after reconnects.
  Never resize zones, save modes/profiles or write through stale device IDs. Test against mock SDK servers.
- `panel/openrgb_effects.go`: clocked, hardware-free RGB renderer. Detect eight-LED motherboard JARGB 2/3 rings or use
  explicit zone layouts; keep other zones linear. Phase transitions start from the displayed frame, including when
  interrupted. Brightness, frame rate and animation speed are bounded; tests use a fake clock and mock devices.
- `cmd/manage.py:top_config` carries monitor preferences into each server's generated config. Preserve the source file,
  resolve its relative paths before merging, and let the selected server determine its address and agent sessions.
- `cmd/qwen_code.py` publishes a Qwen context budget only after `/props` reports a positive integer window. Generated
  providers bind `capabilities.reasoning.profile` to `qwen-chat-template`; effort stays pinned by the server's model id.
  Setup migrates owned model endpoint pins and removed fast/compaction selectors, preserving external provider routes.
- `share/guard.sh` (linked as `tools/guard.sh`): the GPU guard, shipped in the package.
- `share/templates/`: chat templates a catalog model is served with instead of its file's (`models.CHAT_TEMPLATES`, with its
  special ids `models.SPECIAL_IDS`, both applied by `serve/vocab.py load_gguf_vocab`): Qwen3-30B-A3B keeps the official GGUF's
  template and ids on unsloth's file (THIRD_PARTY.md); `models.PREVIOUS_FILES` keeps the official file a catalog model by path.
- `share/harness/qwen-code/advisor/`: the Qwen Code advisor add-on (`caminus advisor`, docs/advisor.md), shipped as
  package data and installed as a copy into `$XDG_DATA_HOME/qwen-advisor/app`. Its hook must always exit 0 and add text
  to the newest message only (cache-safe); the local provider is standard library only. Tests: tests/harness/test_advisor.py.
  Default Caminus setup offers API advisors only, including extra chain entries; existing configs and explicit
  `--local-only` setup keep compatibility. Agents test setup only in scratch homes with credentials/discovery stubbed.
- `share/harness/qwen-code/context_note.py`: the context note, a PostToolBatch hook `caminus qwen-code setup` copies into
  each Caminus Qwen home (on by default, `--context-note off`): after each tool batch, the tokens used and left before
  Qwen Code's automatic compaction, from the transcript's usage record for that batch. Its thresholds mirror Qwen Code's
  `computeThresholds`; it always exits 0. Tests: tests/harness/test_context_note.py.
- `tests/`: plain scripts printing PASS / FAIL and `RESULT PASS` (no pytest); `tests/serve/` is unittest via `run_all.py`.
- `tools/gates/`: the bitwise and D-281 gates; `tools/reference/`: llama.cpp reference builders.
- `python/caminus/ref_q3moe.py`, `ref_q35.py`, `ref_coder.py`: the float64 host forwards (own reader and decoders) the G-model
  gates score against: Qwen3-30B-A3B, the qwen35 line and qwen35moe, the Coder (on `ref_q35`'s blocks; up to 2,051 positions).
- `tools/emberlab/`: the Ember lab (docs/dev/ember.md, "The lab"): scripted or real brains against a real resident in a
  fresh home per run. `propose` measures a `proposed` SIM record as a base/arm A/B and closes it with `sim.observe`;
  `--dry-run` prints the plan and touches nothing, the network included. Tests: tests/tools/test_emberlab.py (CPU).

## Models and data

Nothing is distributed with the repository. Export these before any test, tool or gate:

```
export CODER=~/.local/share/caminus/models/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf
export DFLASH=~/.local/share/caminus/models/Qwen3.8-Flash-Next-DFlash2-GGUF/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf
export ARTIFACTS=/path/to/a/big/disk/k3-artifacts   # reference dumps and stored results (not published; build your own)
export HF_TOKENIZER_JSON=/path/to/tokenizer.json   # optional: two tokenizer cross-checks in tests/serve
```

- Tests and tools read them through `caminus.devpaths`; an unset ARTIFACTS reads as the placeholder `$ARTIFACTS` and fails
  naming it.
- Shipped code takes paths from `caminus.config` only (env, then `~/.config/caminus/config.toml`, then XDG defaults). No
  machine path is a default anywhere.
- Gate references are never regenerated to make a gate pass.

## Commands

```
./build.sh                                          # kernels -> build/*.hsaco (+ C++ runtime tests; BUILD_KERNELS_ONLY=1 skips them); ROCM_PATH, IGNITE, TORCHLIB, PATCHELF; BUILD_JOBS compiles at once (same bytes at any count)
(cd panel && go build -o caminus-panel . && go test ./...)
python -I tests/ci_cpu.py --scratch DIR             # every CPU suite, as CI runs them (a FRESH DIR; skips with the reason what's missing; --jobs N suites at once)
python -I tools/release/privacy_scan.py .           # no secrets, machine paths or session links in the tree (CI runs it)
python -I tools/entropy.py                          # ENTROPY.md's tree checks: a path a doc names exists, every test / tool / benchmark is named somewhere, no copies, the limits (the CPU suite entropy; --prune drops fixed baseline entries, --update writes lowered limits, -v lists the largest files and silent catches)
python -I tools/release/vendor_gguf.py --check; python -I tools/release/vendor_mmq.py --check   # ($IGNITE or --src DIR: a clone holding the commit; releasing.md shows the CI form)
python -I tools/gates/objcheck.py snap build -o FILE   # the built objects' code / data digests and k3_run's registers, before an edit
python -I tools/gates/objcheck.py check FILE build --expect 'MODULE*'   # after it: only the named objects changed; registers in budget (reads files, CPU)
python -I tools/pr_ready.py N                       # pull request N: CI and the review on its head commit, threads, gates named (reads GitHub through gh; --wait SECS; --metadata: the text only, run by CI)
tools/release/in_image.sh tools/release/release_build.sh   # reproducible release files from a clean clone at a tag, in the build image (docs/dev/releasing.md)
tools/release/nightly.sh --dry-run                  # the nightly of `testing` up to its verified files; without the flag it PUBLISHES (a timer's job)

# GPU: always under the guard
tools/guard.sh LOG 600 python -I tools/k3_smoke.py --model coder          # ends RESULT PASS (needs $ARTIFACTS)
tools/guard.sh LOG 600 python -I benchmarks/fn_bench.py 96 $CODER --tp    # decode ms/token
tools/guard.sh LOG 3600 python -I tools/serve_smoke.py --scratch DIR      # the real server end to end (two cards)
tools/guard.sh LOG 2400 python -I tools/serve_smoke1.py --model GGUF --scratch DIR --card N   # a one-card model end to end
# the two-card, Q8-KV and drafting forms of these smokes: docs/dev/testing.md, "GPU tests"
tools/gates/gates.sh $ARTIFACTS/<step>/gates all                          # bitwise / D-281 gates (~15-20 min)
CAMINUS_UPLOAD_LOG=ULOG tools/guard.sh LOG 900 python -I tools/gates/tp_load_only.py GGUF   # two-card weight load (qwen35 or qwen3moe), read back bit for bit
CAMINUS_UPLOAD_LOG=ULOG HIP_VISIBLE_DEVICES=<non-display card> tools/guard.sh LOG 300 python -I tools/gates/h2d_pattern.py --seconds 180
python -I tools/gates/sdma_classify.py ULOG ADDR --pid PID                # (CPU) a fault address: live / freed / neither upload source
```

After a kernel change: `objcheck.py check` (every other object's code unchanged; k3_run <= 96 VGPRs, or the cap of the object's `K3_PER_WGP`, 0 spills, or within its recorded exemption above;
`.sgpr_spill_count` not up: spilled scalars slow every hop, a change in one op measured +13 % on all of them; the
counts are the ones `llvm-readelf --notes` prints); rerun the gates at `K3_PER_WGP=3/6/7`
(`gates.sh OUT grids qsa`: still bitwise; an own decode module holds at most its declared count, so 3 / 4 / 5 there); first runs on a non-display card (`caminus ps` lists the cards).

## Invariants

GPU safety (a fault on the display card can take the desktop down; rules and reasons: docs/dev/gpu-safety.md):
- Every GPU process runs under `tools/guard.sh LOG SECS CMD...` (or `caminus guard`).
- Guard exit 99 = a GPU fault: stop all GPU work, rerun nothing. Exit 98 = a fault on record
  (`~/.local/state/k3/GPU_FAULT_STOP`): a person inspects it before anything runs.
- Exit 75 = `caminus serve`'s engine had a terminal `caminus.errors.NumericalFailure`: non-finite logits
  (`NonFiniteLogits`: a weight or state corrupt in that process) or a refused KV encoding (`InvalidKVEncoding`, kept for
  the Q8 KV path: other blocks may already be written). The worker marks itself broken; retry, reset, abort recovery and
  parking never run on that state. It is the only exit a launcher reloads, once (`cmd/guarded.py command_reloading`,
  the systemd unit's `RestartForceExitStatus=75`); faults are never retried.
- New or changed kernel code runs first on a non-display card alone (`HIP_VISIBLE_DEVICES=<its index>`), small inputs.
- Every device wait is time-bounded (`limit_us`; TP 200 ms + a bitwise retry); every launch well under 200 ms. Never a
  spin-forever or no-timeout variant.
- Every allocation is projected and checked against the guard's line before it happens (`capacity`); a display card keeps
  512 MiB free. The opt-in host KV cache (`FlashNextTP(kv_host=True)`: pinned host memory both cards address,
  `device/hip.py host_mapped`) is checked against MemAvailable and the GTT page limit (`capacity.check_host_kv`) first;
  only buffers from `host_mapped` pass the launch checker as host memory.

Correctness (docs/dev/testing.md, "The accuracy rules"):
- Bitwise: a K3 change leaves logits, router ids and replicas bitwise equal to the previous reference, across `K3_PER_WGP`
  grids, with T = 4 passes equal to one-token steps.
- D-281: a change that can't be bitwise by design keeps mean KLD vs llama.cpp's one-token decode within llama.cpp's own
  batch-vs-decode floor (0.0076 on the Coder) and top-1 within 1 point.
- Own quantized math (docs/specs/spec-own-quant.md): a change of a quantized (op, format) pair's math passes G-acc (per-op
  error vs fp64 on real rows and recorded activations, mean and p99, at most llama.cpp's), G-model (KLD vs the fp32
  activation reference mode at most llama.cpp's, top-1 agreement at least llama.cpp's), G-self (the bitwise rule above,
  against our own previous output) and G-speed (interleaved A/B in the real module). KLD vs llama.cpp is then a
  divergence bound only.
- Bounds: every position-indexed host entry calls `k3.check_span`; device accesses clamp and set `err`; contexts past the
  allocation are refused, never written.
- Routing ids are clamped on the device before every mm_ids_helper launch; a chunk with its routing flag set is refused.
- Unsafe paths are shown unsafe by CPU emulation only (tests/prefill/test_prefill_safety.py), never by launching them.
- The prefill's TP exchange uses hipMemcpyPeerAsync on copy streams ordered by HIP events only; card 0's partial is added
  first on both cards; HIP graphs never hold the exchange.
- The DFlash ring is 4096 rows at every max_ctx; its slot tags refuse a window reading a stale slot.
- Host page migration makes KFD evict GPU queues: never mmap the PLE shard in a long-lived process (use `AioRows`), never
  do big file I/O while timing.

Process:
- Speed claims: interleaved A/B, median of >= 3 runs, a difference above 0.05 ms; label every speed decode or prefill.
- The one-card server smoke's tool check must produce parsed calls and replay every result; text alone cannot pass (docs/dev/testing.md, "GPU tests").
- Unattended agents never run commands that need a permission prompt (deletes, writes to /tmp, sudo, installs, network).
- When an invariant or command here changes, update this file in the same commit.

Growth (the reasons: ENTROPY.md):
- Before adding a file, function, flag, test or doc section, search for what already does that job (by name and by
  behaviour) and extend it: you see a slice of this tree, and adding is the easy move.
- What a change replaces, it deletes in the same pull request: no second path, no kept alias, no `_v2`. An old path
  that must stay names what will remove it.
- Before changing a name, a contract or a file's place, search the whole tree for what names it (code, tests, docs,
  this file) and change those in the same commit.
- One fact lives in one file and the rest point to it; a second copy of a file is a link (as `tools/guard.sh` is).
- Merge what is the same today, not what might be tomorrow, and never across code objects: a variant is a define
  over one source, and merging kernel or tape code is a kernel change with every gate above. Test scripts keep their
  own helpers, except where scripts' results are compared with each other or they build the same fixture: that code
  is shared, one copy (`tools/gates/gacc.py`, `tests/tiny_gguf.py`).
- This file is the map: a new module gets one line here, its detail in its docs/dev file.
- A pull request that adds more lines than it removes says what it reused and removed (`tools/pr_ready.py`, `size`).
- A file at its cap is split, not grown, and the ratchet's numbers only go down (`tools/entropy.json` `limits`; ENTROPY.md, "The limits").

## Conventions

- Workflow: topic branch -> pull request into `testing` -> `main` for releases (tags). Never open pull requests against
  `main`.
- Commits: `<area> : <what>`, with the gates run and measured before / after in the body; an `Assisted-by: <model>` trailer
  (CONTRIBUTING.md); no session links.
- Scope: MoE / low-active models (the dense exceptions: the Qwen3.8 27B line, Swift 1.5 first); drafters are DFlash and MTP only.
- Keep architecture constants and model shapes out of shared kernels where it costs nothing; never generalize
  speculatively or at a speed cost before a second target exists.
- Kernel comments carry the measured reason for each choice; keep that density.
- Python runs with `-I`; gguf-py is vendored (`caminus.config.ensure_gguf`).
- Licence: AGPL-3.0-or-later. Outside contributions need the CLA (CLA.md; a bot asks on the first pull request). New third-party code gets a THIRD_PARTY.md
  entry and keeps its notice in the file header, in the same commit.
- Issues: GitHub Issues on this repository; the triage labels are needs-triage, needs-info, ready-for-agent,
  ready-for-human, wontfix.
- Review: Codex reviews every pull request into `testing` (its rules: Code Review Rules below). A P0 / P1 finding is
  resolved before the merge: fixed, or answered in its thread with the reason it does not apply.

## Code Review Rules

Codex flags P0 / P1 issues only. In this repository these are P1:

### GPU safety and correctness
- A change under `kernels/`, or to code that builds a K3 tape (`python/caminus/engine/`, `decode/`, `prefill/`), lists its
  GPU gates and their results in the pull request body: bitwise against the previous reference (T-token verify passes
  equal to one-token steps, and the `K3_PER_WGP=3/6/7` grids), or, where a change cannot be bitwise by design, the KLD
  floor (mean KLD against llama.cpp's one-token decode within llama.cpp's own batch-versus-decode floor, top-1 within one
  point), or, where it changes a quantized pair's math, the docs/specs/spec-own-quant.md gates (G-acc, G-model, G-self,
  G-speed, with their numbers). Flag one that lists none, or that reports k3_run above its budget (96 VGPRs, or its `K3_PER_WGP` cap) or any VGPR spill outside the recorded exemptions (`objcheck` `EXEMPT`).
- Flag a device wait without a time bound (`limit_us`), a GPU allocation that is not projected and checked through
  `caminus.device.capacity` before it happens, and a position-indexed host entry that does not call `k3.check_span`.
- Flag a GPU command in a script, test or doc that does not run under `tools/guard.sh`.

### Public repository
- Flag newly added machine-specific paths (home directories, mount points), credentials or tokens, session links, and
  decision ids (`D-` and a number) in code, comments, docs, commit messages or the pull request body. Comments state
  the reason itself, not a private reference.
- Flag third-party code added without its licence notice in the file header and a THIRD_PARTY.md entry in the same
  pull request.

### Growth
- Flag added code, a test or a doc section that does what an existing one already does (name the existing one), and a
  path the change replaces but leaves in place.

### Not findings
- Formatting, naming and comment style. The CPU suites, the vendored-code checks and the privacy scan run in CI.
