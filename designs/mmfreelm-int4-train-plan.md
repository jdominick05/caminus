# RFC: MMfreeLM (`HGRNBitForCausalLM`) Training with 4-Bit Activations on AMD RDNA3 (`gfx1100`)

- **Issue:** [#508](https://github.com/jdominick05/caminus/issues/508)
- **Status:** Proposed Design RFC (0-CPU planning slice; no kernel or trainer code in this PR)
- **Target Branch:** `main`
- **Target Hardware:** AMD RDNA3 (`gfx1100`) — primary single-card target RX 7900 XT (20 GiB), leaving GPU 0 (RX 7900 XTX 24 GiB) free; native Windows 11 ROCm 7.2 and Linux ROCm
- **Related Parallel Slice:** [#507](https://github.com/jdominick05/caminus/issues/507) (native Windows ROCm 7.2 support and `ridger/MMfreeLM-2.7B` single-launch K3 inference via `HGRNBitEngine` / `dec_hgrn_bit.hsaco`)

---

## 1. Problem, Goal & Architecture Contract

### 1.1 Problem Statement

Caminus ships a growing RDNA3 (`gfx1100`) low-bit training foundation (`python/caminus/train/`, `kernels/train_*.hip`, and `kernels/pf_gemm.hip`'s native `v_wmma_i32_16x16x16_iu4` GEMMs) alongside its persistent K3 inference engine. On `main` today, however:

1. **No end-to-end MMfreeLM (`HGRNBitForCausalLM`) trainer exists.** Existing modules in `python/caminus/train/` target an earlier S1 architecture: `train/gdn.py` implements Gated DeltaNet's matrix-state recurrence (not HGRN's diagonal vector recurrence), `train/headloss.py` implements an adaptive hot/tail head (not a flat-vocabulary `BitLinear` LM head), and `train/qlinear.py` / `train/actq.py` implement 4-bit Hadamard-rotated weights and activations rather than MMfreeLM's per-layer `RMSNorm` + ternary `{-1, 0, +1}` `BitLinear`.
2. **4-bit activation training is unverified for ternary HGRN models.** Upstream `ridger/MMfreeLM-2.7B` trains with ternary weights and 8-bit activations. On RDNA3 `gfx1100`, AMD's published INT8 WMMA (`v_wmma_i32_16x16x16_iu8`) shares BF16 WMMA's **1x** peak matrix throughput (`103 TOPS` / `103 TFLOPS` on RX 7900 XT), whereas **`v_wmma_i32_16x16x16_iu4` reaches 2x peak matrix throughput (`206 TOPS` on RX 7900 XT; `145–167 TOPS` already measured on Caminus's `pf_gemm.hip::gemm_tn_iu4` on RX 7900 XTX in `python/caminus/train/qlinear.py`)** with half the activation bandwidth. Exploiting native INT4 WMMA without gradient collapse or SwiGLU outlier degradation requires an explicit forward/backward precision split, scale granularity study, and stability contract.
3. **Checkpoint and serving alignment must be exact before coding.** Naive export of dequantized ternary weights (`alpha * Q_W`) silently shrinks every layer's scale by `mean(|Q_W|) ≈ 0.6` when reloaded through ternary absmean quantization (`repack_ternary`), and training with optional Hadamard rotations or per-group activation scales changes the decode math contract required by `caminus serve`.

### 1.2 Goal

Deliver a complete, hardware-accurate, slice-by-slice engineering plan to train MMfreeLM (`HGRNBitForCausalLM`) models end-to-end on a single **20 GiB AMD RX 7900 XT (`gfx1100`)** on Windows 11 and Linux ROCm:

- Ternary weights `{-1, 0, +1}` with FP32 latent master weights and Straight-Through Estimator (STE).
- 4-bit activations (`int4`) accelerated by RDNA3 `v_wmma_i32_16x16x16_iu4` in forward GEMMs, with configurable precision/granularity/rounding ablations (`act_bits in {4, 8, 16}`, `act_group_size in {null, 128}`, `bwd_dtype in {bf16, int4_sr}`).
- Fused `gfx1100` HIP kernels for the HGRN diagonal recurrence, `RMSNorm + SwishGate`, `RMSNorm + INT4 activation quant`, ternary nibble packing, and chunked `BitLinear` LM-head cross-entropy.
- Direct export to standard HuggingFace `safetensors` + `config.json` (+ tokenizer files) that round-trips cleanly into `HGRNBitEngine` / `caminus serve` (introduced by #507) with zero offline weight conversion.

### 1.3 Target Model Equations (`HGRNBitForCausalLM`)

Every training op and numerical oracle follows the exact `ridger/MMfreeLM-2.7B` (`HGRNBitForCausalLM`) specification aligned with #507's `HGRNBitEngine` (`num_heads = 1`, `expand_ratio = 1`, `use_short_conv = false`, `tie_word_embeddings = false`):

- **Dimensions:** hidden width $D$, layer count $L$, vocabulary $V$, RMSNorm epsilon $\varepsilon$ (default $10^{-6}$), and FFN width:
  $$F = \begin{cases} \text{intermediate\_size} & \text{if specified and non-null,} \\ 256 \cdot \left\lceil \frac{\lfloor D \cdot \text{hidden\_ratio} \cdot 2 / 3 \rfloor}{256} \right\rceil & \text{otherwise.} \end{cases}$$
- **Embedding:** $x^{(0)}_t = E[\text{tok}_t] \in \mathbb{R}^D$ from `model.embeddings.weight` $[V, D]$ (non-ternary).
- **Forget-gate lower bounds** (when `use_lower_bound = true`, parameter `model.lower_bounds` $W_{\text{lb}} \in \mathbb{R}^{L \times D}$):
  $$p = \operatorname{softmax}_{\dim=0}(W_{\text{lb}}), \qquad \text{lb}^{(\ell)} = \sum_{k=0}^{\ell} p^{(k)} - p^{(0)} \in [0, 1)^D \quad (\text{unused at } \ell = 0).$$
- **Per layer $\ell \in \{0, \dots, L-1\}$**, for each token position $t \in \{0, \dots, T-1\}$:
  1. $h_{\text{in}} = \operatorname{RMSNorm}(x^{(\ell)}_t;\; w^{(\ell)}_{\text{attn\_norm}}, \varepsilon)$.
  2. Three `BitLinear` projections (each with its own inner RMSNorm, no bias):
     $$i^{\text{raw}}_t = \operatorname{BitLinear}(h_{\text{in}};\; w^{\text{norm}}_i, W_i), \quad f^{\text{raw}}_t = \operatorname{BitLinear}(h_{\text{in}};\; w^{\text{norm}}_f, W_f), \quad g^{\text{raw}}_t = \operatorname{BitLinear}(h_{\text{in}};\; w^{\text{norm}}_g, W_g).$$
  3. Diagonal HGRN recurrence in FP32 ($h_{-1} = 0$):
     $$f_t = \begin{cases} \sigma(f^{\text{raw}}_t) & \ell = 0 \text{ or } \neg\text{use\_lower\_bound}, \\ \text{lb}^{(\ell)} + (1 - \text{lb}^{(\ell)}) \odot \sigma(f^{\text{raw}}_t) & \ell > 0, \end{cases}$$
     $$i_t = \operatorname{silu}(i^{\text{raw}}_t) \odot (1 - f_t), \qquad h_t = f_t \odot h_{t-1} + i_t.$$
  4. **Output gate (critical argument order):**
     $$o_t = \operatorname{RMSNorm}(g^{\text{raw}}_t;\; w^{(\ell)}_{g\_\text{norm}}, \varepsilon) \odot \operatorname{silu}(h_t).$$
     `RMSNorm` applies to $g^{\text{raw}}_t$, and `SiLU` applies to the recurrent state $h_t$ (never the reverse).
  5. Output projection and residual:
     $$x^{(\ell + 1/2)}_t = x^{(\ell)}_t + \operatorname{BitLinear}(o_t;\; w^{\text{norm}}_o, W_o).$$
  6. SwiGLU MLP (fused `[2F, D]` `gate_proj` holding `[gate | up]`):
     $$h_{\text{mlp}} = \operatorname{RMSNorm}(x^{(\ell + 1/2)}_t;\; w^{(\ell)}_{\text{mlp\_norm}}, \varepsilon), \qquad [u_{\text{gate}}, u_{\text{up}}] = \operatorname{BitLinear}(h_{\text{mlp}};\; w^{\text{norm}}_{\text{gate}}, W_{\text{gate}}),$$
     $$\text{sw}_t = \operatorname{silu}(u_{\text{gate}}) \odot u_{\text{up}}, \qquad x^{(\ell+1)}_t = x^{(\ell + 1/2)}_t + \operatorname{BitLinear}(\text{sw}_t;\; w^{\text{norm}}_{\text{down}}, W_{\text{down}}).$$
- **Final norm and LM head:**
  $$h_{\text{out}} = \operatorname{RMSNorm}(x^{(L)}_t;\; w_{\text{final\_norm}}, \varepsilon), \qquad \text{logits}_t = \operatorname{BitLinear}(h_{\text{out}};\; w^{\text{norm}}_{\text{lm}}, W_{\text{lm}}) \in \mathbb{R}^V.$$

---

## 2. Invariants

1. **I1 — Independent Numerical Oracle Before Any Kernel:** Every new or extended kernel (HGRN recurrence, `RMSNormSwishGate`, 4-bit `BitLinear`, chunked LM-head CE) must match an independent pure-PyTorch FP32/BF16 oracle on forward outputs, backward gradients (autograd parity + STE finite-difference `gradcheck` away from rounding discontinuities), and multi-step loss curves on a small `HGRNBit` model. Oracles are never edited or regenerated to absorb kernel drift.
2. **I2 — FP32 Latent Master Weights:** All trainable parameters (every `BitLinear` weight matrix, embedding table, `lower_bounds`, and RMSNorm scale vector) are stored and updated in **FP32** by the optimizer. BF16-only master weights are forbidden because small updates underflow near ternary switching thresholds ($\pm 0.5\alpha_W$).
3. **I3 — Exact Integer Accumulation in `iu4` Forward GEMMs:** For ternary weights $Q_W \in \{-1, 0, +1\}$ and signed 4-bit activations $Q_X \in [-8, +7]$, each per-element product satisfies $|q_x q_w| \le 8$. For any $K \le 65{,}536$, the accumulated dot product satisfies $|P| \le 8K \le 524{,}288 < 2^{24}$, making `int32` WMMA accumulation overflow-free, order-invariant within every scale group, and lossless upon `(float)acc` conversion.
4. **I4 — Exact HGRN Gate Ordering:** `RMSNorm(g; g_norm) * silu(h_t)` is invariant across reference, HIP forward, HIP backward, and inference. Every kernel test asserts both match against the correct order and separation (`> 1e-1`) against the swapped order `RMSNorm(h_t) * silu(g)`.
5. **I5 — Non-Display GPU Isolation & Two-Layer Pre-Allocation VRAM Guard:** Training defaults to a single non-display GPU (`HIP_VISIBLE_DEVICES=1` on dual-GPU RX 7900 XTX + XT systems) and enforces two distinct VRAM checks **before allocating GPU tensors**:
   - *Layer 1 (pure-arithmetic trainer projector, CPU-testable in Slice A CI):* projects static + activation + workspace bytes from config/flags alone against a trainer-chosen usable ceiling `--max-vram-gib` (default **`18.0 GiB`** on a 20 GiB RX 7900 XT, subtracting `512 MiB` display reserve if `--allow-display-gpu` is enabled).
   - *Layer 2 (live GPU capacity guard, runtime only):* calls `caminus.device.capacity.check` against the live card's guard line (`19,850 MiB` / `19.38 GiB` on RX 7900 XT minus `MARGIN_MIB` ≈ `19.1 GiB`, minus any live resident VRAM).
   Training also aborts before `optimizer.step()` on non-finite loss or gradients.
6. **I6 — K3 Persistent Decode Code-Object Isolation:** Training kernels live exclusively in `kernels/train_*.hip` (plus unchanged reuse of `kernels/pf_gemm.hip`). No training slice may modify `kernels/dec_*.hip` or `kernels/ops_hgrn_bit.h`, verified by `python -I tools/gates/objcheck.py`.
7. **I7 — Lossless HF Checkpoint Serving Contract:** Inference checkpoints are plain HuggingFace directories (`model.safetensors` or sharded index + `config.json` + tokenizer assets) whose weight export passes an automated `repack_ternary` round-trip check. Optimizer and FP32 master-weight resume state lives strictly in a separate `trainer_state/` subdirectory.
8. **I8 — Clean-Room & Cross-OS Hygiene:** All CLI/test invocations run with `python -I`; paths flow only through `caminus.config` or explicit CLI flags; `python -I tools/release/privacy_scan.py .` passes cleanly; both Linux ROCm (`build.sh`) and Windows 11 ROCm (`tools/build_win.ps1 -Train`) compile the same `.hip` sources into runtime-neutral `gfx1100` `.hsaco` objects.

---

## 3. Quantization Formulation & Training Stability

### 3.1 Ternary Weight Quantization (`W -> {-1, 0, +1}`)

To match `ridger/MMfreeLM-2.7B` and #507's `k3.repack_ternary` bit-for-bit, the default weight quantizer uses **per-tensor absmean ternary quantization** (BitNet b1.58 formulation):

$$\alpha_W = \max\!\left(\frac{1}{NK}\sum_{n=0}^{N-1}\sum_{k=0}^{K-1} |W_{nk}|,\; 10^{-5}\right), \qquad Q_W = \operatorname{clip}\!\left(\operatorname{round}_{\text{RNE}}\!\left(\frac{W}{\alpha_W}\right),\; -1,\; +1\right) \in \{-1, 0, +1\},$$
$$\widehat{W} = \alpha_W Q_W.$$

- **Threshold semantics:** Rounding $W / \alpha_W$ places switching thresholds at $\pm 0.5\alpha_W$ (matching upstream `MMfreeLM` and `k3.repack_ternary`, rather than TWN's $0.7 \cdot \operatorname{mean}|W|$).
- **Encoding for `v_wmma_i32_16x16x16_iu4`:** Ternary values $\{-1, 0, +1\}$ are a strict subset of signed 4-bit two's-complement integers (`-1 -> 0xF`, `0 -> 0x0`, `+1 -> 0x1`). Packing two consecutive $K$ elements per byte (`element 2j` in low nibble, `2j+1` in high nibble — `caminus.device.gemm.pack_int4` layout) feeds directly into `pf_gemm.hip::gemm_tn_iu4` with `signA = true, signB = true`.
- **STE backward:** Unclipped STE ($\partial \mathcal{L} / \partial W = \partial \mathcal{L} / \partial \widehat{W}$) with decoupled AdamW weight decay (`wd = 0.1` on 2D `BitLinear` weights, `0.0` on embeddings, RMSNorm weights, and `lower_bounds`) and global gradient norm clipping (`max_norm = 1.0`). Clipped weight STE (zeroing gradients for $|W| > 1.5\alpha_W$) risks permanently freezing saturated weights and is disabled by default (available as an opt-in ablation knob `w_ste_clip`).
- **Granularity knob (`weight_scale_granularity`):** Default `per_tensor` (1 scalar $\alpha_W$ per `BitLinear`, zero inference overhead). Optional `per_channel` ($\alpha_W \in \mathbb{R}^N$ via `cs[N]` in `gemm_tn_iu4`) is available for research ablations only and recorded in `caminus_quant`.

### 3.2 4-Bit Activation Quantization (`X -> int4`)

Every `BitLinear` applies its own learned RMSNorm before quantization:
$$u_{m, k} = \frac{x_{m, k}}{\sqrt{\frac{1}{K}\sum_{j=0}^{K-1} x_{m, j}^2 + \varepsilon}} \cdot w^{\text{norm}}_k.$$

Because RMSNorm bounds each token's RMS magnitude to $\approx 1$, the remaining hazard at 4 bits is **heavy-tailed outliers** — most severely at `mlp.down_proj` ($K = F$, up to $6912$ in 2.7B), where the product $\operatorname{silu}(u_{\text{gate}}) \odot u_{\text{up}}$ produces high-kurtosis spikes ($10\text{--}30\sigma$). With only 7 positive bins ($Q_{\max} = 7$), a single $14\sigma$ outlier in a per-token row sets the quantization step to $2\sigma$ and collapses nearly all normal activations to $0$.

#### Design Axes & Defaults

| Axis | Options | Default (Slices A–C) | Stability & Hardware Rationale |
|---|---|---|---|
| **Bit width (`act_bits`)** | `4`, `8`, `16` | `4` (with `8` and `16` as ablation baselines) | `4` unlocks 2x `v_wmma_i32_16x16x16_iu4` throughput; `8` reproduces MMfreeLM; `16` is BF16 fake-quant ceiling. |
| **Range (`act_range`)** | `sym7` (`[-7, +7]`), `asym8` (`[-8, +7]`) | `sym7` (`[-7, +7]`) | At 4 bits, zero-centered symmetry eliminates systematic negative bias accumulation across 24–32 residual blocks; `asym8` remains a 1-parameter toggle (`qmin = -8`). |
| **Scale granularity (`act_group_size`)** | `null` (per-token), `128`, `64` | `null` (Slice C baseline), **`128` (primary Slice C+D mitigation)** | Per-token runs immediately on unchanged `pf_gemm.hip::gemm_tn_iu4`. Per-128-group aligns exactly with `pf_gemm`'s 128-element `K`-stage (`64 B` = 8 WMMAs), shrinks outlier blast radius by 20x–54x (`D=2560` / `F=6912`), and adds only ~2% scale bandwidth. |
| **Outlier clipping (`act_clip`)** | `(0.0, 1.0]` | `1.0` (sweep `0.85..1.0` in Slice D) | Scaling $s = \max(\text{clip} \cdot \operatorname{amax}(|u|), 10^{-5}) / 7$ trades bounded tail clipping for finer interior resolution with zero inference format change. |
| **Hadamard rotation (`act_hadamard`)** | `false`, `true` (FWHT-128) | `false` (sweep `true` in Slice D) | Online `fwht128` (already in `kernels/train_actq.hip`) spreads SwiGLU outliers across 128 channels so even per-token INT4 stays sharp. **Serving caveat:** training with `act_hadamard=true` learns ternary weights in the rotated basis, requiring online `fwht128` in `HGRNBitEngine` (cannot drop directly into unrotated `ridger/MMfreeLM-2.7B` decode; enforced by refusal #6). |
| **Forward rounding (`act_round`)** | `rne` (`rintf`), `half_away` (`roundf`) | `rne` (`rintf`) | Unbiased at half-integer ties (matches `torch.round` and `train_actq.hip`). `half_away` matches `ops_hgrn_bit.h` INT8 inference; both are parameterized so oracles match the exact mode. |

#### Exact Forward & STE Backward Formulation (Activation Quantizer)

For group $g$ of size $G$ ($G = K$ for per-token, $G = 128$ for per-group) within token row $m$, after optional normalized `fwht128`:

$$s_{m, g} = \frac{\max\!\left(\text{clip} \cdot \max_{k \in g} |u_{m, k}|,\; 10^{-5}\right)}{Q_{\max}}, \qquad q_{m, k} = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{u_{m, k}}{s_{m, g}}\right),\; Q_{\min},\; Q_{\max}\right), \qquad \widehat{u}_{m, k} = q_{m, k} \cdot s_{m, g},$$

with $Q_{\max} = 7$ and $Q_{\min} \in \{-7, -8\}$.

**Detached-Scale Inclusive-Mask STE Backward:**
$$\frac{\partial \mathcal{L}}{\partial u_{m, k}} = \begin{cases} \dfrac{\partial \mathcal{L}}{\partial \widehat{u}_{m, k}} & \text{if } Q_{\min} \cdot s_{m, g} \le u_{m, k} \le Q_{\max} \cdot s_{m, g}, \\ 0 & \text{otherwise.} \end{cases}$$

*Why detached $s_{m, g}$ with inclusive bounds (differing deliberately from `kernels/train_actq.hip`'s S1 graph):* Existing `train_actq.hip` keeps $\partial \mathcal{L}/\partial s$ through `amax` and uses PyTorch's strict `clamp` backward (`r > lo && r < hi`), which zeroes the direct gradient on every row's peak positive element (`r == 7`) and dumps the entire row's $\sum_k g_k (q_k - m_k t_k)$ scale gradient onto that single peak element. At 4 bits, quantization residuals $(q_k - t_k)$ are 18x larger than at 8 bits, causing destabilizing gradient spikes on `amax` entries. Detaching $s_{m, g}$ and using inclusive bounds keeps backward piecewise-linear, eliminates `amax` spikes, and matches upstream BitNet/MMfreeLM QAT semantics. Existing `actq_*` S1 entry points remain untouched; MMfreeLM adds `bit_rms_actq_{fwd,bwd}` alongside them.

### 3.3 Forward vs Backward Precision Split

Each `BitLinear` executes three GEMMs:

| GEMM | Math | Default Precision (`bwd_dtype=bf16`) | `gfx1100` Kernel | Why This Split |
|---|---|---|---|---|
| **Forward ($Y$)** | $Y = \widehat{X}\widehat{W}^T$ | **INT4 × Ternary → INT32** (`iu4`) | `pf_gemm::gemm_tn_iu4` (per-token) or `train_iu4_gemm::gemm_tn_iu4_ag128` (`g128`) | Exact integer dot product, **2x peak rate** (206 TOPS on XT), 4x less activation memory traffic. |
| **Input grad ($dX$)** | $d\widehat{X} = dY \cdot \widehat{W}$ | **BF16 × BF16 → FP32** | `pf_gemm::gemm_tn` / rocBLAS (`train/linear.py`) | Gradients $dY$ span 4–6 orders of magnitude across tokens; deterministic 4-bit rounding zeroes small gradients and collapses convergence. $\widehat{W} = \alpha_W Q_W$ is exact in BF16 (only 3 values $\{-\alpha_W, 0, +\alpha_W\}$). |
| **Weight grad ($dW$)** | $d\widehat{W} = dY^T \cdot \widehat{X}$ | **BF16 × BF16 → FP32** | rocBLAS / `pf_gemm` (accumulated into FP32 `W.grad`) | Contracts over token axis $M$ (where each token $m$ has its own scale $s_m$, incompatible with single-scale K-stages); FP32 accumulation preserves small weight gradients crossing $\pm 0.5\alpha_W$. |

**Explicit Backward Quantization Ablation Knobs (`bwd_dtype in {bf16, int8_sr, int4_sr}`):**
- **`bf16` (default, mandatory for Slices A–C):** Proven stable STE numerics (matching existing `caminus.train.qlinear.CodesLinear`). Even with only forward GEMMs on `iu4`, activation checkpointing runs **both** the forward pass and the backward recompute pass on `iu4`, accelerating **50% of all GEMM ops** by ~2x!
- **`int8_sr` (documented negative / bandwidth-only control):** On `gfx1100`, `v_wmma_i32_16x16x16_iu8` shares BF16 WMMA's 1x peak matrix throughput (`103 TOPS` = `103 TFLOPS` on XT), so INT8 backward yields no compute speedup on RDNA3.
- **`int4_sr` (Slice D experimental knob, off by default):** Quantizes $dY$ per-128-group along the output dimension $N$ using **unbiased Stochastic Rounding** (`q = clip(floor(v / s + u), -7, 7)`, $u \sim \text{Uniform}(0, 1)$ from a stateless Philox4x32 counter PRNG seeded by `(step, layer, row, col)`) for $dX = dY_{\text{int4\_sr}} \cdot Q_W$ via `v_wmma_i32_16x16x16_iu4` (never deterministic rounding, and never on $dW$). Promoted only if Slice D proves `<= 1.0%` validation perplexity degradation vs `bwd_dtype=bf16` at 374M scale.

### 3.4 Compatibility with `MMfreeLM-2.7B` Inference (`HGRNBitEngine`)

**Ownership boundary:** Issue #507 targets upstream `ridger/MMfreeLM-2.7B` (which carries no `caminus_quant` key) and does **not** own `caminus_quant` validation. **Slice E (`serve/hgrn-quant-guard`, Section 8.1)** is the single named owner of the `caminus_quant` refusal and `--allow-act-upcast` gate (implemented in `python/caminus/arch.py` config routing — mirroring `Arch.rope_refusal` so `caminus serve`, `caminus fit`, and `caminus start` refuse before GPU allocation — plus a defensive check in `HGRNBitEngine.__init__`). No `caminus_quant` checkpoint is advertised as servable via `caminus serve` until both #507 and Slice E have merged.

| Trained Config (`caminus_quant`) | Serving via #507 + Slice E Guard (`v_dot4_i32_iu8` INT8 decode) | Future Native A4 Serving (post-Slice D follow-up: A4 decode + `iu4` WMMA prefill) |
|---|---|---|
| `act_bits=8`, `group=null`, `hadamard=false`, `weight_scale=per_tensor` | **Accepted directly** (bit-compatible with upstream `ridger/MMfreeLM-2.7B`) | Standard INT8 path |
| `act_bits=4`, `group=null`, `hadamard=false`, `weight_scale=per_tensor` | **Refused by Slice E unless `--allow-act-upcast`** (which logs an explicit advisory and serves via INT8 activation quantization; PPL parity verified in Slice D) | Native A4 decode feeding **sign-extended A4 codes into `v_dot4_i32_iu8`** (per `docs/dev/engine-design.md` C7: exact 4-bit numerics at proven `dot4` speed) + **~2x faster batched prefill** via `pf_gemm::gemm_tn_iu4` |
| `group != null`, `hadamard=true`, or `weight_scale != per_tensor` | **Always refused by Slice E** (`ValueError` naming the unsupported `caminus_quant` key; prevents silent logit corruption) | Supported only after a dedicated follow-up serving slice adds matching `OP_BIT_QUANT_I4_G128` / `fwht128` decode & prefill ops |

---

## 4. RDNA3 (`gfx1100`) Kernel Architecture & Reuse Plan

### 4.1 `gfx1100` Hardware & ISA Mapping

Target card **AMD Radeon RX 7900 XT (`gfx1100`, Navi 31)**: **84 CUs (42 WGPs)**, 4 SIMD32/WGP, Wave32 native, **128 KiB LDS/WGP**, **80 MiB L3 Infinity Cache**, **20 GiB GDDR6** (320-bit, 800 GB/s peak / ~774 GB/s measured streaming in `arch.py::CARD_BW['XT']`), AMD published peak **103 TFLOPS BF16 WMMA** and **206 TOPS INT4 WMMA** (2:1 INT4:BF16 peak matrix ratio). Grounded in-repo basis: `python/caminus/train/qlinear.py` measured **145–167 TOPS** on `pf_gemm.hip::gemm_tn_iu4` on the 96-CU RX 7900 XTX (`59–68%` of its 246 TOPS peak), projecting **~120–140 TOPS** sustained on the 84-CU RX 7900 XT.

| `gfx1100` Instruction | `amdclang++` Builtin | Wave32 Operand & Accumulator Layout | Peak Ratio / Measured Basis | Peak on RX 7900 XT | Role |
|---|---|---|---|---|---|
| `v_wmma_i32_16x16x16_iu4` | `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32` | `A, B`: `i32x2` (2 VGPRs = 16 signed nibbles/lane, low nibble first; lane `l` holds row/col `l % 16`, lanes 16–31 duplicate 0–15). `C/D`: `i32x8` (VGPR `r` of lane `l` holds `D[2r + l/16][l % 16]`). | **2x BF16 peak** (measured `145–167 TOPS` on XTX in `qlinear.py`) | **206 TOPS** | Forward `BitLinear` GEMMs (per-token & `g128`), optional `int4_sr` `dX`, future batched prefill |
| `v_wmma_f32_16x16x16_bf16` | `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32` | `A, B`: `s16x16` (8 VGPRs = 16 bf16/lane; lanes 16–31 duplicate 0–15). `C/D`: `f32x8` (`D[2r + l/16][l % 16]`). | **1x baseline** (measured via `training/tools/bench_gemm.py`) | **103 TFLOPS** | Default `dX` and `dW` backward GEMMs; BF16 baseline |
| `v_wmma_i32_16x16x16_iu8` | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32` | `A, B`: `i32x4` (4 VGPRs = 16 int8/lane). `C/D`: `i32x8`. | **1x BF16 peak** (AMD spec; 2x less operand traffic than BF16) | **103 TOPS** | Optional `act_bits=8` baseline (no WMMA compute speedup over BF16) |
| `v_dot4_i32_iu8` | `__builtin_amdgcn_sudot4` | 4 bytes/lane/dword accumulated into `i32` on VALU | **Proven decode path** (`docs/dev/engine-design.md` C7: beat `dot8_iu4` in kill test) | Bandwidth-bound at `T = 1` | Existing #507 `dec_hgrn_bit.hsaco` INT8 decode; also recommended future A4 decode via sign-extended A4 codes |
| `v_dot8_i32_iu4` | VOP3P packed 8x4-bit dot | 8 nibbles/lane/dword accumulated into `i32` on VALU | **Unbenchmarked in repo; deprioritized vs `dot4_iu8` per C7** | Unverified on `dec_hgrn_bit` | Optional future microbench only; not assumed for decode speedup |

### 4.2 Reuse vs Extension vs New Kernels

#### Reused Unchanged
- `python/caminus/device/hip.py`: single-runtime `.hsaco` module loader on PyTorch's active HIP stream.
- `python/caminus/device/capacity.py`: VRAM guard & pre-allocation projection checks.
- `kernels/pf_gemm.hip` + `python/caminus/device/gemm.py`:
  - `gemm_tn_iu4_{128x128, 128x64, 64x128}` runs **per-token INT4 × ternary forward GEMMs unchanged** whenever `M % BM == 0, N % BN == 0, K % 128 == 0` (note: folding per-tensor $\alpha_W$ into the row scales `rs_eff = rs * alpha_W` lets us pass `cs = nullptr`, saving column-scale reads!).
  - `gemm_tn_{128x128, 128x64, 64x128}` + `python/caminus/train/linear.py` runs BF16 WMMA backward `dX` (falling back to rocBLAS where faster or untiled).
- `kernels/train_headloss.hip` (`head_lse_gather_bf16`, `head_softmax_grad_bf16`): both row kernels are already general flat-vocab online-LSE and in-place softmax-grad kernels over arbitrary `L[R, ld]` BF16 logits (`V <= ld`, `k = 1` target column). For $V = 32{,}000$ and chunk $R = 512\text{--}1024$ tokens, the logit tile is **32–64 MiB**, staying resident inside the RX 7900 XT's **80 MiB Infinity Cache** between the LM-head GEMM and the loss/grad row kernels!

#### Extended (Additive Entry Points; Existing S1 Entry Points & Tests Preserved)
- `kernels/train_actq.hip` + `python/caminus/train/actq.py`:
  - Add `bit_rms_actq_fwd_{bf16,f32}` and `bit_rms_actq_bwd_{bf16,f32}`: one 256-thread workgroup per token row $m$ fuses `RMSNorm(x; nw, eps)` + optional `fwht128` + symmetric `[-7, +7]` (or `[-8, +7]`) per-token or per-128-group INT4/INT8 quantization -> packed `uint8 [M, K/2]` codes, `scales` (`[M]` or `[M, K/128]`), `rstd[M]`, and optional BF16 dequant $\widehat{u}$ (for `dW`). Backward fuses inclusive-mask detached-scale STE + optional inverse `fwht128` + `RMSNorm` input gradient $dx$ and partial $d w^{\text{norm}}$ reduction into FP32.
  - Add `swiglu_rms_actq_{fwd,bwd}`: fuses `sw = silu(gu[:, :F]) * gu[:, F:]` + `down_proj.norm` RMSNorm + INT4 quantization (unlike S1's `silu_mul_actq`, MMfreeLM's `down_proj` has an inner RMSNorm between SwiGLU and quantization; fusing all three avoids materializing `[B*T, F]` twice!).
- `kernels/train_wquant.hip` + `python/caminus/train/wquant.py`:
  - Add `ternary_pack_iu4_f32`: two-stage (or single-launch cooperative) reduction over FP32 master weight $W[N, K]$ computing $\alpha_W = \max(\operatorname{mean}|W|, 10^{-5})$, emitting packed signed 4-bit nibbles `cw[N, K/2]` (`uint8`) and BF16 dequantized $\widehat{W}[N, K]$ (for backward `dX`) in one pass over master weights.
- `python/caminus/train/qlinear.py`:
  - Add `BitLinearInt4` autograd op extending the `CodesLinear` pattern (wiring `bit_rms_actq`, `ternary_pack_iu4`, `gemm_tn_iu4` / `gemm_tn_iu4_ag128`, BF16 `dX`/`dW` backward, `STATS` counters, and `--strict-iu4` refusal on untiled fallbacks).
- `python/caminus/train/headloss.py`:
  - Add `bitlinear_chunked_ce` driving `BitLinearInt4` LM-head forward + `lse_gather` + `softmax_grad_` + immediate `dX`/`dW` accumulation in $R$-row chunks (`R = 512` default on XT, `32 MiB` transient logit tile vs `256–512 MiB` unchunked), supporting `ignore_index = -100`.
  - **Pinned global valid-token mean reduction:** Pre-count $N_{\text{valid}} = \sum_{m=0}^{M-1} \mathbb{1}[y_m \neq \text{ignore\_index}]$ once across the full microbatch (`M = B * T`) before looping over chunks (never per-chunk means). If $N_{\text{valid}} == 0$, return exact `0.0` loss and zero gradients without launching chunk kernels; otherwise for each chunk $c$, pass `cols[r, 0] = target[r]` if valid else `-1` and `coef[r, 0] = total[r] = (-1.0 / N_valid)` if valid else `0.0` into `head_lse_gather_bf16` and `head_softmax_grad_bf16`, summing `loss = -sum_{m \in \text{valid}} (gath[m] - lse[m]) / N_valid` across all chunks. This matches `F.cross_entropy(..., ignore_index=-100, reduction='mean')` regardless of chunk size, uneven tail chunks, or non-uniform `ignore_index` distribution.

#### Explicitly Not Reused (Untouched)
- `kernels/train_gdn.hip` / `python/caminus/train/gdn.py` (Gated DeltaNet matrix recurrence; unrelated math).
- `kernels/train_fuse.hip` / `python/caminus/train/fuse.py` (S1 routed-slice residual scatter).
- `kernels/train_attn.hip`, `kernels/train_core.hip` (S1 attention / dormant C++ core).
- `kernels/dec_*.hip`, `kernels/ops_hgrn_bit.h` (K3 persistent decode megakernels).

#### New Kernels & Modules
1. **`kernels/train_hgrn.hip` + `python/caminus/train/hgrn.py`:**
   - **Fused Chunked HGRN Recurrence (`hgrn_chunk_fwd`, `hgrn_chunk_scan`, `hgrn_chunk_bwd`):**
     - Layout is `[B, T, D]` contiguous in $D$. Each channel $d \in [0, D)$ is completely independent across time.
     - **Chunked 2-pass scan (`CT = 32` tokens/chunk across both forward and backward):**
       - *Pass 1 (`hgrn_chunk_fwd`):* Grid `(ceil(D / 256), B, NT)` where `NT = ceil(T / 32)`. Thread `tid` owns channel `d = blockIdx.x * 256 + tid` (100% coalesced reads along $D$ at every step $t \in [t_0, t_1)$). Computes in FP32 registers the local zero-initial-state chunk recurrence $(A_c, B_c)$ where $A_c = \prod_{t=t_0}^{t_1-1} f_t$ and $B_c = h^{\text{local}}_{t_1-1}$, writing `chunk_a[B, NT, D]` and `chunk_b[B, NT, D]`. Saturates all 42 WGPs on RX 7900 XT even at $B = 1$ (e.g. `D = 768, T = 2048 -> 192` WGs).
       - *Pass 2 (`hgrn_chunk_scan`):* Grid `(ceil(D / 256), B)`. Sweeps the `NT` chunk summaries (`NT = 64` for `T = 2048`) in registers to compute exact chunk-entry boundary states `h_ckpt[B, NT, D]` ($h_{c+1} = A_c h_c + B_c$), then writes `h_out[B, T, D]`.
       - **32x State-Memory Reduction:** Backward saves ONLY `h_ckpt[B, NT, D]` in FP32 (`40 MiB` across all 32 layers at 2.7B, $B=2, T=2048$ vs `1.25 GiB` unchunked) plus BF16 `i_raw, f_raw`.
       - *Backward (`hgrn_chunk_bwd`):* First computes chunk-boundary reverse carries `dh_ckpt[B, NT, D]` via a reverse scan over `A_c` and per-chunk reverse summaries, then runs grid `(ceil(D / 256), B, NT)` in parallel across all chunks: each workgroup recomputes its `CT = 32` local `h_t` steps into a bank-conflict-free `s_h[32][256]` FP32 LDS buffer (`32 KiB/WG`, fitting 4 workgroups per 128 KiB WGP with 0 VGPR spills), then sweeps backward $t = t_1 - 1 \dots t_0$ in FP32:
         $$\delta_t = dh^{\text{out}}_t + \delta_{\text{next}}, \qquad \delta_{\text{next}} \leftarrow \delta_t \cdot f_t,$$
         $$d i^{\text{raw}}_t = \delta_t (1 - f_t) \cdot \operatorname{silu}'(i^{\text{raw}}_t), \qquad d f^{\text{eff}}_t = \delta_t (h_{t-1} - \operatorname{silu}(i^{\text{raw}}_t)),$$
         $$d f^{\text{raw}}_t = d f^{\text{eff}}_t \cdot (1 - \text{lb}^{(\ell)}_d) \cdot \sigma(f^{\text{raw}}_t)(1 - \sigma(f^{\text{raw}}_t)), \qquad d\,\text{lb}^{(\ell)}_d \mathrel{+}= \sum_{b, t} d f^{\text{eff}}_t (1 - \sigma(f^{\text{raw}}_t)),$$
         accumulating $d\,\text{lb}^{(\ell)}_d$ in FP32 (with the tiny $[L, D]$ `softmax + cumsum - p[0]` computed and differentiated in PyTorch FP32 during training; `model.lower_bounds` exports in BF16).
     - **Why FP32 recurrence state is mandatory:** In upper layers, $\text{lb}^{(\ell)} \to 0.99+$, so $1 - f_t < 2^{-7}$; BF16 recurrence state stalls (`bf16(h + 0.004) == h`), whereas FP32 maintains full 24-bit mantissa accuracy.
   - **Fused `RMSNormSwishGate` (`hgrn_gnorm_silu_fwd`, `hgrn_gnorm_silu_bwd`):**
     - One 256-thread workgroup per token row $m$, Wave32 XOR-butterfly + 8-float LDS reduction.
     - Forward computes $o_{m,d} = (g_{m,d} \cdot \text{rstd}_m \cdot w_d) \cdot \operatorname{silu}(h_{m,d})$ and saves FP32 `rstd[M]`.
     - Backward computes $dh_{m,d}$, $dg_{m,d}$, and partial FP32 $dw_d$ in one fused row pass without materializing intermediate `RMSNorm(g)` or `silu(h)`.

2. **`kernels/train_iu4_gemm.hip` + `python/caminus/device/gemm.py` extension (Slice C):**
   - Implements `gemm_tn_iu4_ag128_{64x128, 128x64}` for **per-128-group activation scales** stored in **group-major layout** $s_A[K/128, M]$ (FP32) × ternary weights $Q_W[N, K/2]$ (`uint8`) with per-tensor/per-channel weight scale $c_s[N]$ (FP32):
     $$C[m, n] = c_s[n] \cdot \sum_{g=0}^{K/128 - 1} \operatorname{fma}\!\left(\text{float}(P_g[m, n]),\; s_A[g, m],\; \text{acc}\right).$$
   - **RDNA3 WMMA lane-mapping detail:** Because `v_wmma_i32_16x16x16_iu4_w32` maps lane $l$'s VGPR $r \in [0, 7]$ to output row $2r + \lfloor l/16 \rfloor$ and column $l \bmod 16$, each lane spans $8 \cdot T_M$ distinct rows $m$ per group $g$. Storing $s_A$ group-major (`[K/128, M]`) lets the workgroup stage the $B_M$ contiguous floats of $s_A[g, m_0 \dots m_0 + B_M - 1]$ into **256–512 bytes of LDS** in a single coalesced global read per group $g$ (100% L2-shared across all $N / B_N$ column blocks), then broadcast from LDS during the `fma` epilogue of each 128-element stage.
   - **LDS & register budget (`64x128` tile, 4 waves = 128 threads):** `2 * (64 + 128) * 80 B` (double-buffered `sA`, `sB`) + `256 B` (`sSA`) = `30,976 B` (`31,232 B` for `128x64`; both `< 32 KiB` -> up to 4 workgroups/WGP); `f32x8 acc[2][4]` + `i32x8 t[2][4]` matches `pf_gemm.hip::gemm_tn_iu4g_64x128`'s proven register footprint (0 spills).

### 4.3 Cross-OS Kernel Compilation & Packaging

- **Linux ROCm (`build.sh`):** Already loops over `kernels/*.hip` and compiles every `kernels/train_*.hip` to `build/<name>.hsaco` using `amdclang++ --offload-arch=gfx1100 --offload-device-only -mcode-object-version=5 -O3`. Zero `build.sh` edits needed for new `kernels/train_*.hip` files.
- **Windows 11 ROCm (`tools/build_win.ps1`, introduced in #507):** Slice B adds an opt-in `-Train` switch compiling `pf_gemm`, `train_actq`, `train_wquant`, `train_headloss`, `train_hgrn`, and (in Slice C) `train_iu4_gemm` into `build/*.hsaco`, keeping the default 3-object inference build (`smoke`, `samp_topk`, `dec_hgrn_bit`) untouched.
- **Packaging (`python/caminus/device/kernels.py`):** Slice D defines `TRAIN_SET = ('pf_gemm', 'train_actq', 'train_wquant', 'train_headloss', 'train_hgrn', 'train_iu4_gemm')` separately from `RUNTIME_SET`, so pure-Python wheels and inference serving checks stay unaffected while training entry points refuse up front (exit 2 + build hint) when any required training `.hsaco` is absent.

---

## 5. Memory Budget & Throughput Model (Single 20 GiB RX 7900 XT)

### 5.1 Named Reference Model Configurations

All four configurations use `vocab_size = 32,000`, `hidden_ratio = 4`, `use_lower_bound = true`, `tie_word_embeddings = false`, and the exact `HGRNBit` FFN rounding rule ($D$, $F$, and $V$ are all exact multiples of 128, so every `BitLinear` GEMM tiles natively on `v_wmma_i32_16x16x16_iu4` with zero fallback):

| Preset | $D$ | $L$ | $F$ (`FFN`) | $V$ | Non-Emb Matrix Params ($P_{\text{mat}}$) | Total Params ($P$) | Role |
|---|---|---|---|---|---|---|---|
| **`mmfreelm-163m`** | 768 | 16 | 2,048 | 32,000 | 137.8M | **162.5M** | Rapid-iteration playground & CI/nightly smoke |
| **`mmfreelm-374m`** | 1,024 | 24 | 2,816 | 32,000 | 341.0M | **374.1M** | Primary 4-bit vs 8-bit vs BF16 ablation scale |
| **`mmfreelm-1.36b`** | 2,048 | 24 | 5,632 | 32,000 | 1,298.7M | **1,364.8M** | Mid-scale single-card RX 7900 XT pretraining |
| **`mmfreelm-2.7b`** | 2,560 | 32 | 6,912 | 32,000 | 2,619.5M | **2,702.4M** | Full `ridger/MMfreeLM-2.7B` scale |

*(Parameter check: $P = 2VD + L(4D^2 + 3FD + 9D + F) + 2D$; $P_{\text{mat}} = VD + L(4D^2 + 3FD)$ counts `lm_head` + all layer `BitLinear` matrices.)*

### 5.2 Single-Card RX 7900 XT (20 GiB) VRAM Budget (`<= 18.0 GiB` Trainer Ceiling)

Three distinct ceilings govern safety on a 20 GiB RX 7900 XT:
1. **Hardware guard kill line:** `19,850 MiB` (`19.38 GiB`, 97% of 20 GiB).
2. **`caminus.device.capacity.check` live line:** guard minus `MARGIN_MIB` (`≈ 19.1 GiB`), checked against live resident VRAM immediately before GPU tensor allocation.
3. **Trainer projector default ceiling (`--max-vram-gib = 18.0`):** pure-arithmetic pre-check (CPU-testable in Slice A CI; subtracts `512 MiB` if `--allow-display-gpu` is enabled), leaving `>= 1.1 GiB` below `capacity.check` for PyTorch HIP caching allocator fragmentation and workspaces.

| Preset | Optimizer & Grad Mode | Batch × Seq ($M$) | Act Ckpt | Master Weights (FP32) | Grads | Optimizer States | Saved + Active Activations | Chunked Head + Runtime | **Projected Peak VRAM** | Fits 18 GiB XT? |
|---|---|---|---|---|---|---|---|---|---|---|
| **`163m`** | FP32 AdamW | 8 × 2048 (16,384) | Off | 0.61 GiB | 0.61 GiB | 1.21 GiB | 5.80 GiB | 0.65 GiB | **8.88 GiB** | **Yes** (ample room) |
| **`374m`** | FP32 AdamW | 4 × 2048 (8,192) | Layer | 1.39 GiB | 1.39 GiB | 2.79 GiB | 1.20 GiB | 0.70 GiB | **7.47 GiB** | **Yes** (fits `B=8` too) |
| **`1.36b`** | FP32 AdamW | 2 × 2048 (4,096) | Layer | 5.08 GiB | 5.08 GiB | 10.17 GiB | 1.20 GiB | 0.75 GiB | **22.28 GiB** | **NO — refused up front** |
| **`1.36b`** | **8-bit AdamW** + BF16 grad | 4 × 2048 (8,192) | Layer | 5.08 GiB | 2.54 GiB | 2.70 GiB | 2.15 GiB | 0.75 GiB | **13.22 GiB** | **Yes** (comfortable) |
| **`2.7b`** | 8-bit AdamW + BF16 grad | 2 × 2048 (4,096) | Layer | 10.07 GiB | 5.03 GiB | 5.35 GiB | 1.75 GiB | 0.80 GiB | **23.00 GiB** | **NO — refused up front** |
| **`2.7b`** | **Fused per-layer step + 8-bit $m$ / factored Adafactor $v$** | 2 × 2048 (4,096) | Layer | 10.07 GiB | 0.31 GiB (1 layer) | 2.71 GiB | 1.75 GiB | 0.80 GiB | **15.64 GiB** | **Yes** (single-card full FT) |
| **`2.7b`** | **Host-offloaded AdamW** (PCIe, grad-accum $\ge 8$) | 2 × 2048 (4,096) | Layer | 10.07 GiB | 5.03 GiB | 0.00 GiB (RAM) | 1.75 GiB | 0.80 GiB | **17.65 GiB** | **Tight** (grad-accum only) |

**Key sizing conclusions:**
- Standard FP32 AdamW saturates a 20 GiB card just past ~1B parameters (so `163m` and `374m` use standard FP32 AdamW; `1.36b` requires blockwise 8-bit AdamW + layer activation checkpointing).
- Full `2.7b` training on a single 20 GiB RX 7900 XT is **only** viable with layer-wise fused backward-step + factored/8-bit optimizer (`~15.5 GiB`) or host-offloaded AdamW (`~17.7 GiB`); naive FP32 or un-fused 8-bit AdamW at `2.7b` is refused before allocation by the VRAM projector.
- Chunked LM-head CE (`R = 512`, BF16 `[512, 32000]` = `32 MiB`) eliminates the `256–512 MiB` `[B*T, V]` logit spike.

### 5.3 Analytical Throughput Targets (Single RX 7900 XT)

Roofline projection grounded in `qlinear.py`'s measured `145–167 TOPS` `iu4` GEMM throughput on 96-CU RX 7900 XTX scaled by `84/96` CUs (`~130 TOPS` effective `iu4` WMMA, `~70 TFLOPS` effective BF16 WMMA on RX 7900 XT; `~20%` fused non-GEMM + optimizer overhead after Slices B–D):

| Preset | Act Ckpt | Forward (+ Recompute) GEMM (`iu4`) | Backward GEMM (`bf16`) | Non-GEMM + Opt (~20%) | Projected `iu4` Fwd + `bf16` Bwd | All-BF16 Baseline | Expected Speedup |
|---|---|---|---|---|---|---|---|
| **`163m`** | Off | `2.5 us/tok` (110 TOPS) | `8.5 us/tok` (65 TFLOPS) | `~3.5 us/tok` | **`~69,000 tok/s`** | `~61,000 tok/s` | **~1.13x** |
| **`374m`** | Off | `5.2 us/tok` (130 TOPS) | `19.5 us/tok` (70 TFLOPS) | `~6.0 us/tok` | **`~32,500 tok/s`** | `~28,400 tok/s` | **~1.15x** |
| **`374m`** | Layer | `10.5 us/tok` (130 TOPS) | `19.5 us/tok` (70 TFLOPS) | `~6.8 us/tok` | **`~27,200 tok/s`** | `~21,800 tok/s` | **~1.25x** |
| **`1.36b`** | Layer | `40.0 us/tok` (130 TOPS) | `74.3 us/tok` (70 TFLOPS) | `~23.0 us/tok` | **`~7,300 tok/s`** | `~5,800 tok/s` | **~1.26x** |
| **`2.7b`** | Layer | `80.6 us/tok` (130 TOPS) | `149.7 us/tok` (70 TFLOPS) | `~46.0 us/tok` | **`~3,600 tok/s`** | `~2,900 tok/s` | **~1.25x** |

*Notice the checkpointing synergy:* When layer activation checkpointing is active (`374m`–`2.7b`), **both** the forward pass and the backward recompute pass execute on `v_wmma_i32_16x16x16_iu4`, turning `4 P_mat` of BF16 compute into `4 P_mat` of 2x-faster INT4 compute for a **~25% wall-clock gain** before any backward quantization. If Slice D validates `bwd_dtype=int4_sr` on `dX`, projected speedup rises to **~1.40–1.50x**.

---

## 6. Checkpoint, Evaluation & Serving Contract

### 6.1 HuggingFace `safetensors` Tensor Table & Tokenizer Bundle

Every servable inference checkpoint directory contains `config.json`, `model.safetensors` (or `model-00001-of-NNNNN.safetensors` + `model.safetensors.index.json` when `> 4 GiB`), and the tokenizer assets (`tokenizer.json`, `tokenizer_config.json`, plus optional `special_tokens_map.json`). **Slice A (`mmfreelm_ckpt.py` and `mmfreelm.py`) owns tokenizer bundling:** `--tokenizer-dir <path>` copies those tokenizer files into the exported checkpoint directory and validates `vocab_size` alignment with `config.json`; `--export-servable` without a valid `--tokenizer-dir` is refused up front (Refusal #8), while `--dataset synthetic` smoke runs without `--tokenizer-dir` record `"servable_bundle": false` in `caminus_quant`. Every tensor name and shape matches `ridger/MMfreeLM-2.7B` and #507's `HGRNBitEngine._load()` verbatim:

| Tensor Name | Shape | Saved Dtype | Semantics |
|---|---|---|---|
| `model.embeddings.weight` | `[V, D]` | `bfloat16` | Non-ternary token embedding matrix |
| `model.lower_bounds` | `[L, D]` | `bfloat16` | Raw lower-bound logits (before `softmax(0)` + `cumsum(0) - p[0]`); present iff `use_lower_bound = true` |
| `model.layers.{l}.attn_norm.weight` | `[D]` | `bfloat16` | Pre-HGRN RMSNorm weight |
| `model.layers.{l}.attn.{i,f,g}_proj.norm.weight` | `[D]` | `bfloat16` | Inner RMSNorm weight for `i_proj`, `f_proj`, `g_proj` (3 tensors) |
| `model.layers.{l}.attn.{i,f,g}_proj.weight` | `[D, D]` | `bfloat16` | Ternary `BitLinear` weight for `i_proj`, `f_proj`, `g_proj` (3 tensors; see Section 6.2!) |
| `model.layers.{l}.attn.g_norm.weight` | `[D]` | `bfloat16` | Output-gate RMSNorm weight (applied to `g`, multiplied by `silu(h_t)`) |
| `model.layers.{l}.attn.o_proj.norm.weight` | `[D]` | `bfloat16` | Inner RMSNorm weight for `o_proj` |
| `model.layers.{l}.attn.o_proj.weight` | `[D, D]` | `bfloat16` | Ternary `BitLinear` weight for `o_proj` |
| `model.layers.{l}.mlp_norm.weight` | `[D]` | `bfloat16` | Pre-MLP RMSNorm weight |
| `model.layers.{l}.mlp.gate_proj.norm.weight` | `[D]` | `bfloat16` | Inner RMSNorm weight for fused `[gate \| up]` |
| `model.layers.{l}.mlp.gate_proj.weight` | `[2*F, D]` | `bfloat16` | Fused ternary `[gate \| up]` weight (first `F` rows = gate, last `F` = up) |
| `model.layers.{l}.mlp.down_proj.norm.weight` | `[F]` | `bfloat16` | Inner RMSNorm weight for `down_proj` |
| `model.layers.{l}.mlp.down_proj.weight` | `[D, F]` | `bfloat16` | Ternary `BitLinear` weight for `down_proj` |
| `model.norm.weight` | `[D]` | `bfloat16` | Final RMSNorm weight |
| `lm_head.norm.weight` | `[D]` | `bfloat16` | Inner RMSNorm weight for `lm_head` |
| `lm_head.weight` | `[V, D]` | `bfloat16` | Ternary `BitLinear` LM-head weight |

### 6.2 Critical Export Invariant: Preserving $\alpha_W$ Under `repack_ternary`

When `HGRNBitEngine` loads any `BitLinear` weight tensor $W_{\text{saved}}$ from `model.safetensors`, `k3.repack_ternary` recomputes:
$$\alpha_{\text{reload}} = \max\!\left(\operatorname{mean}(|W_{\text{saved}}|),\; 10^{-5}\right), \qquad Q_{\text{reload}} = \operatorname{clip}\!\left(\operatorname{round}\!\left(\frac{W_{\text{saved}}}{\alpha_{\text{reload}}}\right),\; -1,\; +1\right).$$

**Pitfall avoided:** Saving dequantized $\widehat{W} = \alpha_W Q_W$ is **broken**. Because ternary weights have nonzero density $p = \operatorname{mean}(|Q_W|) \approx 0.55\text{--}0.70$, reloading $\widehat{W}$ yields $\alpha_{\text{reload}} = \operatorname{mean}(|\alpha_W Q_W|) = p \cdot \alpha_W \neq \alpha_W$, silently shrinking every projection's output magnitude by ~30–45%!

**Solution (two clean export modes, both verified on export by an automatic `repack_ternary` round-trip check):**
1. **`export_weights = "exact_ternary_bf16"` (default for serving exports):** If $p > 0$, save $W_{\text{saved}} = \operatorname{bf16}((\alpha_W / p) \cdot Q_W)$ (else all zeros). Then:
   - $\operatorname{mean}(|W_{\text{saved}}|) = \operatorname{bf16}(\alpha_W / p) \cdot p$, matching $\alpha_W$ within BF16 half-ULP ($\le 2^{-8} \approx 3.91 \times 10^{-3}$; or `< 1e-6` if exported as `float32`), and
   - $\operatorname{clip}(\operatorname{round}(W_{\text{saved}} / \alpha_{\text{reload}}), -1, 1) = \operatorname{clip}(\operatorname{round}(\pm 1/p), -1, 1) = Q_W$ (**100% bit-exact ternary code recovery** for any $0 < p \le 1$, since $1/p \ge 1$!).
2. **`export_weights = "master_bf16"` (upstream `ridger/MMfreeLM-2.7B` format):** Saves `W_master.to(torch.bfloat16)` directly; export check verifies `|alpha_reload - alpha_W| / alpha_W < 1e-3` (averaged over $NK$ elements) and code agreement `>= 99%` (accounting for weights within $0.5\text{ ulp}_{\text{bf16}}$ of $\pm 0.5\alpha_W$).

### 6.3 `config.json` Schema & Training Resume Sidecar

`config.json` emits all standard `HGRNBitForCausalLM` fields plus an additive `caminus_quant` object (ignored by upstream loaders when standard 8-bit unrotated settings are used, and validated by Caminus serving):

```json
{
  "architectures": ["HGRNBitForCausalLM"],
  "model_type": "hgrn_bit",
  "hidden_size": 1024,
  "num_hidden_layers": 24,
  "intermediate_size": 2816,
  "hidden_ratio": 4,
  "vocab_size": 32000,
  "num_heads": 1,
  "expand_ratio": 1,
  "hidden_act": "swish",
  "rms_norm_eps": 1e-06,
  "max_position_embeddings": 2048,
  "use_lower_bound": true,
  "use_short_conv": false,
  "tie_word_embeddings": false,
  "use_cache": true,
  "bos_token_id": 1,
  "eos_token_id": 2,
  "torch_dtype": "bfloat16",
  "caminus_quant": {
    "schema_version": 1,
    "weight_quant": "ternary_absmean",
    "weight_scale_granularity": "per_tensor",
    "activation_bits": 4,
    "activation_range": "sym7",
    "activation_group_size": null,
    "activation_clip": 1.0,
    "activation_hadamard": false,
    "activation_round": "rne",
    "export_weights": "exact_ternary_bf16",
    "servable_bundle": true
  }
}
```

**Resume sidecar (never read by `caminus serve`):** Saved separately in `<out_dir>/trainer_state/`:
- `master_weights.safetensors` (FP32 master parameters),
- `optimizer.safetensors` (8-bit or FP32 optimizer moments + block scales),
- `meta.json` (global step, tokens seen, scheduler state, PRNG seed/offset, config digest, validation PPL log).

### 6.4 Serving Gap, Sequencing & Dependency on #507 and Slice E

On `main` today (`d4f73b3`), `caminus serve` (`python/caminus/arch.py`) routes only GGUF files; HuggingFace `safetensors` + `config.json` directory serving for upstream `ridger/MMfreeLM-2.7B` (`arch.HGRNBit`, `HGRNBitEngine`, `HFTokenizer`, `dec_hgrn_bit.hsaco`, plus `tools/build_win.ps1`) is being landed in parallel by **Issue #507**. Because #507's scope covers upstream INT8 inference only (no `caminus_quant` validation), sequencing is strictly explicit:

- **Unblocked today (no #507 dependency):** Slice A (pure-PyTorch CPU/GPU reference trainer, `repack_ternary` round-trip check, pure-arithmetic VRAM projector, tokenizer bundling) and **Linux ROCm (`./build.sh`)** builds and tests of Slices B–D.
- **Depends on #507 merging first:** Slice B's Windows `-Train` extension to `tools/build_win.ps1` (which #507 introduces on `main`).
- **Depends on both #507 AND Slice E (`serve/hgrn-quant-guard`) merging first:** Advertising or serving any trained `caminus_quant` checkpoint via `caminus serve`. **Slice E** is the single owner of `caminus_quant` validation in `python/caminus/arch.py` (`HGRNBit.quant_refusal` / `HGRNBit.build`, mirroring `Arch.rope_refusal` so every serving entry point refuses before GPU allocation, plus a defensive check in `HGRNBitEngine.__init__`) and `--allow-act-upcast` handling.
- **Post-Slice D serving follow-up (out of scope for Slices A–E):** Native A4 decode (`OP_BIT_QUANT_I4` feeding sign-extended A4 codes into `v_dot4_i32_iu8`, per `docs/dev/engine-design.md` C7) and `pf_gemm::gemm_tn_iu4` batched prefill once Slice D ablations lock the winning 4-bit recipe.

### 6.5 CLI & Evaluation Surface

- **Training driver (Slices A–D):** `python -I -m caminus.train.mmfreelm` (and thin `caminus train` entry in `python/caminus/__main__.py` in Slice D only).
- **Required modes:**
  - `--dataset synthetic` (seeded deterministic token stream with learnable n-gram structure so loss drops reproducibly in `< 10 s` on CPU or GPU), and `--dataset <tokens.bin>` (memory-mapped `uint16`/`uint32` packed token shards).
  - `--tokenizer-dir <path>` + `--export-servable` (copies `tokenizer.json` / `tokenizer_config.json`, validates `vocab_size`, sets `servable_bundle: true`; refused if missing under `--export-servable`).
  - `--eval-split` reporting exact token-level NLL and perplexity (`exp(mean_nll)`).
  - `--verify-export` running the `repack_ternary` round-trip parity check (and, once #507 + Slice E merge, comparing greedy next-token logits against `HGRNBitEngine` on GPU).

---

## 7. Rejected Alternatives & Explicit Refusal Cases

### 7.1 Rejected Alternatives

| Alternative | Why Rejected |
|---|---|
| **C++ PyTorch-less training runtime (`runtime/`)** | Dormant C++ `runtime/` was stripped in #509 (`archive/v0.4.1-full`). Driving custom `kernels/train_*.hip` `.hsaco` objects from PyTorch via `caminus.device.hip.Module` shares one HIP runtime, retains autograd/optimizers/safetensors, and allows drop-in oracle parity testing per kernel. |
| **BF16-only master weights (no FP32 latent copy)** | With 7 mantissa bits (`ulp ~ 2^-7 |w|`), AdamW updates at `lr ~ 1e-4..3e-4` round to zero near the $\pm 0.5\alpha_W$ ternary threshold, stalling convergence. FP32 master weights are non-negotiable (I2). |
| **Deterministic INT4 backward GEMMs (`dY` quantized to INT4) in Slices A–C** | Gradient distributions are heavy-tailed and sparse; deterministic rounding annihilates small gradients and collapses training. Backward defaults to BF16 WMMA (`pf_gemm` / rocBLAS); stochastic-rounded `int4_sr` on `dX` is isolated to an opt-in Slice D ablation gated on `<= 1%` PPL parity. |
| **Naive Python `for t in range(T)` HGRN recurrence in production training** | Issues `O(L * T)` tiny kernel launches (~65k/step at 2.7B, $T=2048$) and retains `O(L * B * T * D)` intermediates. Retained strictly as Slice A's pure-PyTorch oracle; replaced in Slice B by chunked `kernels/train_hgrn.hip`. |
| **Baking training kernels into `kernels/dec_hgrn_bit.hip` / `ops_hgrn_bit.h`** | Threatens persistent `k3_run`'s `<= 144` VGPR / 0-spill budget and couples decode `objcheck.py` digests to training work. Training lives strictly in `kernels/train_*.hip`. |
| **Replacing `train/gdn.py` or `train/headloss.py::AdaptiveCE` in-place** | Existing GDN and S1 adaptive-head modules serve different math; we preserve them intact and add HGRN and flat-vocab `bitlinear_chunked_ce` cleanly alongside them (reusing `train_headloss.hip`'s row kernels). |
| **Using `v_wmma_i32_16x16x16_iu8` expecting a 2x RDNA3 compute speedup** | On `gfx1100`, AMD's published `iu8` WMMA shares BF16 WMMA's 1x peak throughput (`103 TOPS` on XT); only `iu4` WMMA reaches 2x (`206 TOPS`, measured `145–167 TOPS` on XTX in `qlinear.py`). |
| **Promising a 2x `T = 1` decode speedup via `v_dot8_i32_iu4`** | `docs/dev/engine-design.md` C7 recorded that `v_dot4_i32_iu8` beat `v_dot8_i32_iu4` in Caminus's kill test; future A4 decode feeds sign-extended A4 codes into `v_dot4_i32_iu8` instead, while `iu4` WMMA accelerates batched prefill and training. |
| **Exporting raw `alpha_W * Q_W` to `model.safetensors`** | Silently rescales every `BitLinear` by `mean(|Q_W|) ≈ 0.6` when `k3.repack_ternary` reloads it (Section 6.2). |

### 7.2 Explicit Refusal Cases

Every refusal fails deterministically **before GPU allocation or weight corruption**, printing an actionable single-line error with zero silent fallback:

1. **Unsupported model geometry:** `hidden_size % 64 != 0`, `intermediate_size % 64 != 0`, `vocab_size % 64 != 0`, `num_heads != 1`, `expand_ratio != 1`, or `use_short_conv == True` -> `ValueError` at config construction.
2. **Untiled `iu4` GEMM under `--strict-iu4`:** Any `BitLinear` invocation where `K % 128 != 0`, `M % 64 != 0`, or `N % 64 != 0` raises `ValueError` under `--strict-iu4` (in default mode, falls back to BF16 STE and increments `STATS['fallback']` so fallback counts are always auditable).
3. **Non-`gfx1100` GPU or missing training `.hsaco`:** Device arch check (`gcnArchName` must begin with `gfx1100`) and `caminus.device.kernels.refusal` check each required module in `TRAIN_SET` before launch -> exit 2 naming the missing `.hsaco` and build command (`./build.sh` or `tools/build_win.ps1 -Train`), no Python traceback.
4. **Display-card & two-layer VRAM refusal:** Targeting GPU 0 on a multi-GPU host without `--allow-display-gpu` is refused before allocation. Next, Layer 1 (`mmfreelm_vram_budget`, pure-arithmetic CPU-testable projector) refuses whenever `projected_gib > max_vram_gib` (default `18.0 GiB` on a 20 GiB RX 7900 XT, minus `0.5 GiB` display reserve if `--allow-display-gpu`), printing the exact breakdown (`master`, `grads`, `opt`, `acts`) and remediation (`--grad-ckpt`, `--optimizer adamw8bit|adafactor`, or smaller `--micro-batch`). At GPU runtime, Layer 2 (`caminus.device.capacity.check`) independently enforces the live card's guard line minus margin (`≈ 19.1 GiB` on RX 7900 XT minus live resident VRAM).
5. **Non-finite loss or gradient (`NaN`/`Inf`):** Checked before `optimizer.step()`. Refuses the parameter update, logs step, loss, and first offending layer/parameter name, and exits with code **75** (`NumericalFailure`) once non-finite skips exceed `--max-nonfinite-skips` (default `0` in smoke/CI tests, `3` in long training runs).
6. **Serving contract mismatch (owned by Slice E in `arch.py` + `HGRNBitEngine`):** Loading a checkpoint whose `caminus_quant` has `servable_bundle: false`, `activation_hadamard: true`, `activation_group_size != null`, or `weight_scale_granularity != "per_tensor"` raises `ValueError` naming the unsupported field before GPU allocation; `activation_bits: 4` with per-token unrotated weights is refused unless `--allow-act-upcast` is passed explicitly.
7. **Checkpoint clobber protection:** Writing to an existing non-empty `--out` directory without `--resume` or `--overwrite` raises `FileExistsError` before training starts.
8. **Missing tokenizer assets on servable export (owned by Slice A):** Running with `--export-servable` without `--tokenizer-dir` (or with a directory missing `tokenizer.json`, or whose vocab size disagrees with `config.json`) raises `FileNotFoundError` / `ValueError` up front instead of writing an unservable checkpoint.

---

## 8. Ordered Implementation Slices, File-Touch Matrix & Formal-Soundness Checklist

### 8.1 Ordered Implementation Slices

Implementation splits into four training slices (A–D) plus one prerequisite serving-guard slice (E, sequenced right after #507 merges, before advertising any `caminus_quant` checkpoint as servable). Each slice lands as its own PR into `main` with `Demo:`, `Reuses:`, `Removes:` evidence:

1. **Slice A — Pure-PyTorch Reference Trainer & HF Checkpoint Round-Trip (`train/hgrn-ref-trainer`)**
   - *Goal:* Establish the CPU- and GPU-runnable pure-PyTorch `HGRNBitForCausalLM` oracle, configurable quantization knobs (`act_bits`, `act_range`, `act_group_size`, `act_clip`, `act_hadamard`, `bwd_dtype`), pure-arithmetic VRAM projector (`mmfreelm_vram_budget`, default `18.0 GiB` ceiling), deterministic synthetic dataset, HF `safetensors` + `config.json` + tokenizer-asset exporter (`--tokenizer-dir` / `--export-servable` with `exact_ternary_bf16` / `master_bf16` `repack_ternary` self-check), and separate `trainer_state/` resume.
   - *Oracle & Verification:* CPU suite `tests/train/test_hgrn_bit_ref_cpu.py` (wired into `tests/ci_cpu.py` so GitHub Actions `linux-check` and `windows-check` run it on every PR!): finite-difference STE `gradcheck` on tiny shapes, exact `RMSNorm(g)*silu(h)` order asymmetry check, `repack_ternary` scale/code round-trip check, refusal tests (geometry, Layer-1 pure-arithmetic VRAM over-budget, missing tokenizer under `--export-servable`, non-finite abort, clobber), and 20-step deterministic loss drop on synthetic data.
   - *Demo:* `python -I tests/train/test_hgrn_bit_ref_cpu.py --scratch <dir>` -> `RESULT PASS`; `HIP_VISIBLE_DEVICES=1 python -I -m caminus.train.mmfreelm --preset tiny-smoke --steps 20 --out <dir>` -> loss decreases monotonically + HF checkpoint passes export check.

2. **Slice B — Fused HGRN Recurrence & `RMSNormSwishGate` HIP Kernels (`train/hgrn-hip-kernels`)**
   - *Goal:* Add `kernels/train_hgrn.hip` (chunked 2-pass `CT = 32` HGRN recurrence fwd/bwd in FP32 + fused `RMSNormSwishGate` fwd/bwd) and `python/caminus/train/hgrn.py`; add `-Train` build mode to `tools/build_win.ps1` (once #507 lands `tools/build_win.ps1`; Linux `./build.sh` compiles `kernels/train_hgrn.hip` with zero edits).
   - *Oracle & Verification:* `tests/train/test_hgrn_kernels.py` on RX 7900 XT (`HIP_VISIBLE_DEVICES=1`): compares forward + backward (`di, df, dg, dlb, dh0, d_g_norm_w`) against Slice A's pure-PyTorch oracle across `B in {1, 4}`, `T in {1, 31, 32, 33, 64, 512, 2048}`, `D in {256, 768, 1024, 2560}`, `use_lb in {False, True}`; asserts `RMSNorm(g)*silu(h)` asymmetry; `objcheck.py` proves 0 byte changes to `dec_*` and `pf_*` and 0 VGPR spills in `train_hgrn.hsaco`.

3. **Slice C — 4-Bit Activation Quant + Ternary Packer + `iu4` WMMA `BitLinearInt4` (`train/int4-bitlinear`)**
   - *Goal:* Extend `kernels/train_actq.hip` & `train/actq.py` (`bit_rms_actq_{fwd,bwd}` for per-token and `g128` symmetric INT4 + optional `fwht128`; `swiglu_rms_actq_{fwd,bwd}`), extend `kernels/train_wquant.hip` & `train/wquant.py` (`ternary_pack_iu4_f32`), add `kernels/train_iu4_gemm.hip` & `device/gemm.py` (`gemm_tn_iu4_ag128_{64x128, 128x64}` with 256-byte LDS scale staging), and add `BitLinearInt4` in `train/qlinear.py` (reusing unchanged `pf_gemm.hip::gemm_tn_iu4` for per-token mode and `pf_gemm::gemm_tn` / rocBLAS for BF16 backward).
   - *Oracle & Verification:* `tests/train/test_bitlinear_int4.py` on RX 7900 XT: bit-exact `int32` dot parity vs `int64` reference for both per-token and `g128`, forward/backward parity vs Slice A's `BitLinearRef`, 50-step loss-curve parity (`|loss_hip - loss_ref| < 1e-2`) on a 4-layer tiny HGRNBit model, `--strict-iu4` refusal test, `objcheck.py` proving 0 changes to `dec_*` and `pf_gemm`, and 0 VGPR spills in changed/new objects.

4. **Slice D — Fused Chunked `BitLinear` LM-Head CE, CLI Wiring & RX 7900 XT Ablation Harness (`train/headloss-bench-ablation`)**
   - *Goal:* Add `bitlinear_chunked_ce` (global valid-token mean reduction) to `python/caminus/train/headloss.py` (reusing unchanged `kernels/train_headloss.hip::head_lse_gather_bf16` and `head_softmax_grad_bf16`), add `TRAIN_SET` to `device/kernels.py`, add thin `caminus train` dispatch in `python/caminus/__main__.py`, add 8-bit AdamW / factored-Adafactor fused-layer-step support for `1.36b` / `2.7b`, and add `experiments/mmfreelm_int4/` benchmark & ablation suite.
   - *Oracle & Verification:* `tests/train/test_bitlinear_ce.py` (exact loss + `dh`, `dw`, `d_lm_norm_w` parity vs FP32 `F.cross_entropy(..., ignore_index=-100, reduction='mean')` specifically including an **uneven tail chunk with non-uniform `ignore_index` rows across chunks** and an all-ignored chunk, plus peak VRAM `<= 64 MiB` transient), plus RX 7900 XT benchmark & ablation report comparing `(act_bits={4,8,16}, act_group_size={null,128}, act_clip={0.9,1.0}, act_hadamard={false,true}, bwd_dtype={bf16,int4_sr})` at `163m` and `374m`, plus `1.36b` VRAM fit verification.

5. **Slice E — Serving `caminus_quant` Guard & Upcast Advisory (`serve/hgrn-quant-guard`, sequenced after #507)**
   - *Goal:* Sole owner of Refusal #6 and `--allow-act-upcast` before any `caminus_quant` checkpoint is advertised as servable via `caminus serve`. Adds `HGRNBit.quant_refusal(path, allow_act_upcast=...)` in `python/caminus/arch.py` (wired into `HGRNBit.build` and `caminus serve` CLI `--allow-act-upcast` flag, mirroring `Arch.rope_refusal`) plus a defensive `caminus_quant` check in `HGRNBitEngine.__init__`.
   - *Oracle & Verification:* CPU suite `tests/engine/test_hgrn_bit_quant_guard_cpu.py` (registered in `tests/ci_cpu.py`) verifying: upstream/8-bit checkpoint accepted; `activation_bits=4` refused unless `--allow-act-upcast`; `activation_group_size=128`, `activation_hadamard=true`, `weight_scale_granularity=per_channel`, and `servable_bundle=false` always refused before GPU allocation; plus E2E GPU `caminus serve` smoke of a Slice A/D exported checkpoint with `--allow-act-upcast`.

### 8.2 Exact File-Touch Matrix

| Path | Slice | Action | Responsibility |
|---|---|---|---|
| `designs/mmfreelm-int4-train-plan.md` | **RFC (#508)** | Create | This approved 0-CPU design RFC (sole file in this PR) |
| `python/caminus/train/mmfreelm_model.py` | **Slice A** | Create | `HGRNBitConfig`, pure-PyTorch `HGRNBitForCausalLM` oracle, `BitLinearRef`, quantization config |
| `python/caminus/train/mmfreelm_ckpt.py` | **Slice A** | Create | HF `safetensors` + `config.json` + tokenizer-asset export (`--tokenizer-dir`, `--export-servable`, `exact_ternary_bf16` / `master_bf16`), `repack_ternary` self-check, `trainer_state/` resume |
| `python/caminus/train/mmfreelm.py` | **Slice A** | Create | Training loop, Layer-1 pure-arithmetic VRAM projector + Layer-2 `capacity.check`, non-finite abort, synthetic/bin datasets, eval PPL (`python -I -m caminus.train.mmfreelm`) |
| `tests/train/test_hgrn_bit_ref_cpu.py` | **Slice A** | Create | CPU oracle, STE gradcheck, export & tokenizer-bundle round-trip, refusal tests, 20-step synthetic smoke |
| `tests/ci_cpu.py` | **Slice A, E** | Modify | Register `hgrn_bit_ref` (Slice A) and `hgrn_bit_quant_guard` (Slice E) CPU suites |
| `kernels/train_hgrn.hip` | **Slice B** | Create | Chunked HGRN recurrence fwd/bwd (`CT = 32`) + fused `RMSNormSwishGate` fwd/bwd |
| `python/caminus/train/hgrn.py` | **Slice B** | Create | PyTorch `autograd.Function` wrappers for `train_hgrn.hsaco` |
| `tools/build_win.ps1` | **Slice B** | Modify | Add opt-in `-Train` switch compiling `pf_gemm` + `train_*` (after #507 lands `build_win.ps1`) |
| `tests/train/test_hgrn_kernels.py` | **Slice B** | Create | GPU forward/backward oracle parity, order asymmetry check, shape sweeps |
| `kernels/train_actq.hip` | **Slice C** | Modify | Append `bit_rms_actq_{fwd,bwd}` (per-token & `g128`, optional `fwht128`) and `swiglu_rms_actq_{fwd,bwd}` |
| `python/caminus/train/actq.py` | **Slice C** | Modify | Add `bit_rms_actq` and `swiglu_rms_actq` autograd wrappers |
| `kernels/train_wquant.hip` | **Slice C** | Modify | Append `ternary_pack_iu4_f32` single-pass ternary quantizer + nibble packer + BF16 dequant |
| `python/caminus/train/wquant.py` | **Slice C** | Modify | Add `ternary_pack_iu4` wrapper |
| `kernels/train_iu4_gemm.hip` | **Slice C** | Create | `gemm_tn_iu4_ag128_{64x128, 128x64}` (per-128-group activation scales with LDS staging) |
| `python/caminus/device/gemm.py` | **Slice C** | Modify | Add `gemm_tn_iu4_ag128` launcher loading `train_iu4_gemm` |
| `python/caminus/train/qlinear.py` | **Slice C** | Modify | Add `BitLinearInt4` autograd op (`iu4` fwd, BF16 bwd, `--strict-iu4` refusal) |
| `tests/train/test_bitlinear_int4.py` | **Slice C** | Create | `int64` dot exactness, forward/backward parity, 50-step tiny-model loss-curve parity |
| `python/caminus/train/headloss.py` | **Slice D** | Modify | Add `bitlinear_chunked_ce` (global valid-token mean) reusing `lse_gather` / `softmax_grad_` |
| `python/caminus/device/kernels.py` | **Slice D** | Modify | Add `TRAIN_SET` tuple (leaving `RUNTIME_SET` untouched) |
| `python/caminus/__main__.py` | **Slice D** | Modify | Add thin `train` command dispatch forwarding to `caminus.train.mmfreelm` |
| `experiments/mmfreelm_int4/run_ablation.py` | **Slice D** | Create | Single-card RX 7900 XT throughput benchmark + 4-bit/8-bit/BF16 ablation runner |
| `tests/train/test_bitlinear_ce.py` | **Slice D** | Create | Chunked LM-head CE numerical parity (uneven tail + non-uniform `ignore_index`), VRAM ceiling check |
| `python/caminus/arch.py` | **Slice E** | Modify | Add `HGRNBit.quant_refusal` / `--allow-act-upcast` routing gate (after #507 merges) |
| `python/caminus/engine/hgrn_bit.py` | **Slice E** | Modify | Add defensive `caminus_quant` check in `HGRNBitEngine.__init__` (after #507 merges) |
| `python/caminus/serve/cli.py` | **Slice E** | Modify | Wire `--allow-act-upcast` CLI option to `arch.HGRNBit` (after #507 merges) |
| `tests/engine/test_hgrn_bit_quant_guard_cpu.py` | **Slice E** | Create | CPU tests proving refusal of grouped/rotated/non-servable checkpoints and `--allow-act-upcast` gating |

**Explicitly Untouched Across Training Slices A–D (Disjointness Guarantee vs #507 and Production Inference):**
- `kernels/dec_*.hip`, `kernels/ops_*.h` (including `kernels/ops_hgrn_bit.h`, `kernels/dec_hgrn_bit.hip`), `kernels/pf_*.hip` (including `kernels/pf_gemm.hip`), `kernels/train_gdn.hip`, `kernels/train_fuse.hip`, `kernels/train_attn.hip`, `kernels/train_core.hip`, `kernels/train_headloss.hip`, `build.sh`.
- `python/caminus/engine/*`, `python/caminus/arch.py`, `python/caminus/prefill/*`, `python/caminus/decode/*`, `python/caminus/serve/*`, `python/caminus/cache/*`, `python/caminus/train/gdn.py`, `python/caminus/train/fuse.py`, `python/caminus/train/linear.py`.
*(Slice E runs strictly after #507 merges and touches only `arch.py`, `engine/hgrn_bit.py`, `serve/cli.py`, `tests/ci_cpu.py`, and its own CPU test — zero kernel edits.)*

### 8.3 Formal-Soundness & Numerical-Oracle Checklist

Before each implementation slice merges, its test suite must verify every applicable item below:

- [ ] **Degenerate weights:** All-zero `BitLinear` weight matrix clamps $\alpha_W = 10^{-5}$, produces exact zero codes and zero output, and yields finite non-NaN gradients.
- [ ] **Degenerate & extreme activations:** All-zero token row clamps $s = 10^{-5}/7$ without division by zero; $30\sigma$ SwiGLU outlier row stays within $[-7, +7]$ (or $[-8, +7]$) and never overflows `int32` or `fp32`.
- [ ] **Rounding tie parity:** Half-integer inputs ($\pm 0.5, \pm 1.5, \dots, \pm 6.5$) match the configured `act_round` mode (`rintf` RNE vs `roundf` half-away-from-zero) bit-for-bit against the oracle.
- [ ] **STE `gradcheck` soundness:** Finite-difference `torch.autograd.gradcheck` runs on inputs perturbed away from half-integer rounding discontinuities (`|u/s - (k + 0.5)| > 0.05`) so `round()` jumps do not corrupt numerical derivatives, while fused HIP backward is tested directly against PyTorch autograd of the exact fake-quant graph across adversarial inputs including ties and saturated clips.
- [ ] **HGRN recurrence boundaries:** Verified at $T \in \{1, 31, 32, 33, 64, 512, 2048\}$ (covering single-token, sub-chunk, exact-chunk, and multi-chunk boundaries), $\ell = 0$ (`lb = None`) vs $\ell > 0$ (`lb` near $0.999$), non-zero $h_0$ and $dh_T$, and FP32 state accumulation stability.
- [ ] **`RMSNormSwishGate` order invariant:** Forward and backward tests explicitly assert `max|out - ref_correct| < 1e-4` AND `max|out - ref_swapped| > 1e-1` (`RMSNorm(g) * silu(h)` vs `RMSNorm(h) * silu(g)`).
- [ ] **`iu4` GEMM exactness:** `gemm_tn_iu4` and `gemm_tn_iu4_ag128` match `int64` / `float64`-FMA references bit-for-bit on extreme codes (`a = -8, b = -8` and ternary `a = ±7, b = ±1`) and verify `STATS['fallback'] == 0` on all MMfreeLM preset shapes.
- [ ] **Chunked CE edge cases:** Exact parity with `F.cross_entropy(..., ignore_index=-100, reduction='mean')` under **an uneven tail chunk combined with non-uniform `ignore_index` rows across chunks** (proving global valid-token mean rather than per-chunk mean), plus an all-ignored batch (`N_valid == 0`, exact `0.0` loss and zero grad without NaN).
- [ ] **Checkpoint `repack_ternary` & tokenizer round-trip:** Exported `model.safetensors` reloaded through `repack_ternary` recovers exact ternary codes (`100%` and $|\alpha_{\text{reload}} - \alpha_W| / \alpha_W \le 4 \times 10^{-3}$ in `exact_ternary_bf16`; `>= 99%` and $|\alpha_{\text{reload}} - \alpha_W| / \alpha_W < 10^{-3}$ in `master_bf16`), proving zero $p \approx 0.6\times$ scale shrinkage; `--export-servable` copies and verifies tokenizer assets and refuses missing `--tokenizer-dir`.
- [ ] **Serving `caminus_quant` guard (Slice E):** CPU tests confirm `arch.HGRNBit` and `HGRNBitEngine` accept upstream/8-bit checkpoints, refuse `activation_bits=4` unless `--allow-act-upcast`, and unconditionally refuse `activation_group_size != null`, `activation_hadamard=true`, `weight_scale_granularity != "per_tensor"`, and `servable_bundle=false` before GPU allocation.
- [ ] **End-to-end loss-curve parity:** 50-step training run of a 4-layer tiny HGRNBit model with fused HIP kernels (Slices B+C+D) tracks Slice A's pure-PyTorch oracle loss curve within `|loss_hip - loss_ref| < 1e-2` with zero non-finite steps.
- [ ] **Hardware & privacy gates:** `objcheck.py` confirms 0 unintended `.hsaco` changes and 0 VGPR spills; `privacy_scan.py --self-test` and `privacy_scan.py .` exit `0`; `ci_cpu.py` passes on Linux and Windows.
