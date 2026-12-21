"""Verification and oracle test suite for HGRN-Bit (MMfreeLM-2.7B) on Caminus K3.

HARDWARE SAFETY:
  NEVER runs on GPU 0 (AMD Radeon RX 7900 XTX).
  Requires HIP_VISIBLE_DEVICES=1 and asserts the sole visible GPU is AMD Radeon RX 7900 XT.

Run with pytest:
  $env:HIP_VISIBLE_DEVICES = "1"
  pytest tests/engine/test_hgrn_bit.py -v -s
"""
import gc
import json
import os
import sys
import time
from contextlib import ExitStack

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON_DIR = os.path.join(ROOT, "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

MODEL_DIR = os.environ.get(
    "MMFREELM_MODEL_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "models", "MMfreeLM-2.7B"),
)
PROMPT_PARIS = "The capital of France is"
EPS = 1e-6


# ---------------------------------------------------------------------------
# Strict GPU guard (RX 7900 XT ONLY)
# ---------------------------------------------------------------------------
def require_rx7900xt():
    """Enforce that only GPU 1 (AMD Radeon RX 7900 XT) is exposed to ROCm/PyTorch."""
    hip_vis = os.environ.get("HIP_VISIBLE_DEVICES")
    assert hip_vis == "1", (
        f"CRITICAL HARDWARE GUARD: HIP_VISIBLE_DEVICES must be '1' (RX 7900 XT only), "
        f"got {hip_vis!r}. Refusing to touch GPU 0 (RX 7900 XTX)."
    )
    assert torch.cuda.is_available(), "ROCm/CUDA device is not available"
    count = torch.cuda.device_count()
    assert count == 1, (
        f"CRITICAL HARDWARE GUARD: expected exactly 1 visible GPU, got {count}"
    )
    name = torch.cuda.get_device_name(0)
    assert name == "AMD Radeon RX 7900 XT", (
        f"CRITICAL HARDWARE GUARD: refusing to run on {name!r}; "
        f"expected 'AMD Radeon RX 7900 XT'"
    )


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(
        torch.equal(
            a.detach().contiguous().view(torch.uint8),
            b.detach().contiguous().view(torch.uint8),
        )
    )


# ---------------------------------------------------------------------------
# Self-contained pure-PyTorch reference oracle of HGRNBitForCausalLM (NO Triton)
# Matching ridgerchu/matmulfreellm exact equations
# ---------------------------------------------------------------------------
def round_half_away_from_zero(x: torch.Tensor) -> torch.Tensor:
    """Round half away from zero (matches C/HIP roundf())."""
    return torch.sign(x) * torch.floor(x.abs() + 0.5)


def rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """FP32 RMSNorm: x * rsqrt(mean(x^2) + eps) * w."""
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf * rstd * w.float()


def bit_quant_act_ref(x: torch.Tensor, norm_w: torch.Tensor, eps: float = EPS):
    """BitLinear input RMSNorm + per-token absmax int8 quantization (round half away from zero)."""
    y = rms_norm_ref(x, norm_w, eps)
    max_abs = y.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    scale = 127.0 / max_abs
    act_scale = max_abs / 127.0
    q_a = torch.clamp(round_half_away_from_zero(y * scale), -128.0, 127.0)
    return q_a, act_scale


def bit_quant_weight_ref(w: torch.Tensor):
    """BitLinear ternary weight quantization: w_scale = clamp(mean(|w|), min=1e-5), q_w in {-1, 0, 1}."""
    wf = w.float()
    w_scale = float(max(wf.abs().mean().item(), 1e-5))
    q_w = torch.clamp(torch.round(wf / w_scale), -1.0, 1.0)
    return q_w, w_scale


def bit_linear_ref(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    q_w: torch.Tensor,
    w_scale: float,
    eps: float = EPS,
    mode: str = "fp32",
) -> torch.Tensor:
    """Pure-PyTorch BitLinear supporting fp32-acc mode and bf16 mode."""
    if mode == "fp32":
        q_a, act_scale = bit_quant_act_ref(x, norm_w, eps)
        # Integer-valued q_a in [-128, 127] and q_w in {-1, 0, 1}; dot product <= 128*K < 2^24 is exact in fp32.
        return torch.matmul(q_a, q_w.float().t()) * (act_scale * w_scale)
    if mode == "bf16":
        y = rms_norm_ref(x.to(torch.bfloat16), norm_w.to(torch.bfloat16), eps).to(torch.bfloat16)
        max_abs = y.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
        scale = 127.0 / max_abs
        q_a = torch.clamp(round_half_away_from_zero(y.float() * scale.float()), -128.0, 127.0)
        y_q = (q_a * (max_abs.float() / 127.0)).to(torch.bfloat16)
        w_eff = (q_w.float() * w_scale).to(torch.bfloat16)
        return torch.matmul(y_q, w_eff.t()).to(torch.bfloat16)
    raise ValueError(f"Unsupported BitLinear oracle mode: {mode!r}")


def bit_linear_raw_ref(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    w: torch.Tensor,
    eps: float = EPS,
    mode: str = "fp32",
) -> torch.Tensor:
    """Convenience BitLinear taking an unquantized weight matrix w."""
    q_w, w_scale = bit_quant_weight_ref(w)
    return bit_linear_ref(x, norm_w, q_w, w_scale, eps=eps, mode=mode)


def compute_lower_bounds_ref(w_lb: torch.Tensor) -> torch.Tensor:
    """Match HGRNBitModel lower_bounds: softmax(0) in bf16 -> cumsum(0) - lb[0] -> float32."""
    lb = w_lb.to(torch.bfloat16).softmax(0)
    return (lb.cumsum(0) - lb[0]).float()


class HGRNBitOracle:
    """Clean, pure-PyTorch reference implementation of HGRNBitForCausalLM (no Triton)."""

    def __init__(self, model_dir: str, device: str = "cuda:0"):
        self.model_dir = model_dir
        self.device = torch.device(device)
        with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        self.D = int(cfg["hidden_size"])
        self.nl = int(cfg["num_hidden_layers"])
        self.vocab = int(cfg["vocab_size"])
        self.eps = float(cfg.get("rms_norm_eps", EPS))
        self.use_lb = bool(cfg.get("use_lower_bound", True))

        with ExitStack() as stack:
            idx_path = os.path.join(model_dir, "model.safetensors.index.json")
            if os.path.isfile(idx_path):
                with open(idx_path, "r", encoding="utf-8") as f:
                    wmap = json.load(f)["weight_map"]
                readers = {
                    fn: stack.enter_context(
                        safe_open(os.path.join(model_dir, fn), framework="pt", device="cpu")
                    )
                    for fn in sorted(set(wmap.values()))
                }
                get = lambda k: readers[wmap[k]].get_tensor(k)
                keys = set(wmap.keys())
            else:
                reader = stack.enter_context(
                    safe_open(os.path.join(model_dir, "model.safetensors"), framework="pt", device="cpu")
                )
                get = lambda k: reader.get_tensor(k)
                keys = set(reader.keys())

            def _load_f32(k):
                return get(k).float().to(self.device)

            def _load_bit(k):
                q_w, scale = bit_quant_weight_ref(get(k))
                return q_w.to(torch.int8).to(self.device), float(scale)

            self.emb = get("model.embeddings.weight").to(torch.bfloat16).to(self.device)
            if self.use_lb and "model.lower_bounds" in keys:
                self.lb = compute_lower_bounds_ref(get("model.lower_bounds")).to(self.device)
            else:
                self.lb = None

            self.layers = []
            for l in range(self.nl):
                p = f"model.layers.{l}."
                self.layers.append(
                    dict(
                        attn_norm=_load_f32(p + "attn_norm.weight"),
                        i_norm=_load_f32(p + "attn.i_proj.norm.weight"),
                        i_w=_load_bit(p + "attn.i_proj.weight"),
                        f_norm=_load_f32(p + "attn.f_proj.norm.weight"),
                        f_w=_load_bit(p + "attn.f_proj.weight"),
                        g_norm_in=_load_f32(p + "attn.g_proj.norm.weight"),
                        g_w=_load_bit(p + "attn.g_proj.weight"),
                        g_norm=_load_f32(p + "attn.g_norm.weight"),
                        o_norm=_load_f32(p + "attn.o_proj.norm.weight"),
                        o_w=_load_bit(p + "attn.o_proj.weight"),
                        mlp_norm=_load_f32(p + "mlp_norm.weight"),
                        gate_norm=_load_f32(p + "mlp.gate_proj.norm.weight"),
                        gate_w=_load_bit(p + "mlp.gate_proj.weight"),
                        down_norm=_load_f32(p + "mlp.down_proj.norm.weight"),
                        down_w=_load_bit(p + "mlp.down_proj.weight"),
                    )
                )

            self.final_norm = _load_f32("model.norm.weight")
            self.lm_norm = _load_f32("lm_head.norm.weight")
            self.lm_w = _load_bit("lm_head.weight")

        self.state = None
        self.reset()

    def reset(self):
        self.state = [
            torch.zeros(self.D, dtype=torch.float32, device=self.device)
            for _ in range(self.nl)
        ]

    @torch.no_grad()
    def step(self, tok_id: int, mode: str = "fp32") -> torch.Tensor:
        x = self.emb[int(tok_id)]
        x = x.float() if mode == "fp32" else x.to(torch.bfloat16)

        for l, L in enumerate(self.layers):
            residual = x
            h = rms_norm_ref(x, L["attn_norm"], self.eps)
            if mode == "bf16":
                h = h.to(torch.bfloat16)

            iv = bit_linear_ref(h, L["i_norm"], *L["i_w"], eps=self.eps, mode=mode)
            fv = bit_linear_ref(h, L["f_norm"], *L["f_w"], eps=self.eps, mode=mode)
            gv = bit_linear_ref(h, L["g_norm_in"], *L["g_w"], eps=self.eps, mode=mode)

            fv_f = torch.sigmoid(fv.float())
            if l > 0 and self.lb is not None:
                fv_f = self.lb[l] + (1.0 - self.lb[l]) * fv_f
            iv_f = F.silu(iv.float()) * (1.0 - fv_f)

            self.state[l] = fv_f * self.state[l] + iv_f
            o_state = self.state[l]

            # CRITICAL ORDER: RMSNorm on g with g_norm, multiplied by silu(state)
            o = rms_norm_ref(gv, L["g_norm"], self.eps) * F.silu(o_state)
            if mode == "bf16":
                o = o.to(torch.bfloat16)
            o = bit_linear_ref(o, L["o_norm"], *L["o_w"], eps=self.eps, mode=mode)
            x = residual + o
            if mode == "bf16":
                x = x.to(torch.bfloat16)

            h_mlp = rms_norm_ref(x, L["mlp_norm"], self.eps)
            if mode == "bf16":
                h_mlp = h_mlp.to(torch.bfloat16)
            gu = bit_linear_ref(h_mlp, L["gate_norm"], *L["gate_w"], eps=self.eps, mode=mode)
            gate, up = gu.chunk(2, dim=-1)
            sw = F.silu(gate.float()) * up.float()
            if mode == "bf16":
                sw = sw.to(torch.bfloat16)
            mlp_out = bit_linear_ref(sw, L["down_norm"], *L["down_w"], eps=self.eps, mode=mode)
            x = x + mlp_out
            if mode == "bf16":
                x = x.to(torch.bfloat16)

        x_norm = rms_norm_ref(x, self.final_norm, self.eps)
        if mode == "bf16":
            x_norm = x_norm.to(torch.bfloat16)
        logits = bit_linear_ref(x_norm, self.lm_norm, *self.lm_w, eps=self.eps, mode=mode)
        return logits.float()

    def close(self):
        self.emb = None
        self.lb = None
        self.layers = []
        self.state = None
        self.final_norm = None
        self.lm_norm = None
        self.lm_w = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Lazy shared HGRNBitEngine holder (created only AFTER oracle releases VRAM)
# ---------------------------------------------------------------------------
_ENGINE_CACHE = {"engine": None}


def _get_engine():
    require_rx7900xt()
    if _ENGINE_CACHE["engine"] is None:
        from caminus.engine.hgrn_bit import HGRNBitEngine

        gc.collect()
        torch.cuda.empty_cache()
        _ENGINE_CACHE["engine"] = HGRNBitEngine(MODEL_DIR, device=0, max_ctx=2048)
    return _ENGINE_CACHE["engine"]


@pytest.fixture(scope="module", autouse=True)
def _cleanup_engine_after_module():
    yield
    eng = _ENGINE_CACHE.pop("engine", None)
    if eng is not None:
        del eng
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _unpack_ternary_planes(packed_u32: torch.Tensor) -> torch.Tensor:
    """Inverse of k3.repack_ternary: decode 4 byte-aligned 2-bit planes back to int8 in {-1, 0, 1}."""
    N, K16 = packed_u32.shape
    raw_i32 = packed_u32.detach().cpu().contiguous().view(torch.int32)
    planes = []
    for j in range(4):
        # Each byte b in 0..3 holds c[4*j + b] in bits [0..1] after shifting right by 2*j
        shifted = ((raw_i32 >> (2 * j)) & 0x03030303).to(torch.int32)
        bytes_view = shifted.view(torch.uint8).reshape(N, K16, 4)
        planes.append(bytes_view)
    # planes stacked along dim=2 -> [N, K16, 4, 4] -> [N, K]
    codes = torch.stack(planes, dim=2).reshape(N, K16 * 16)
    return codes.to(torch.int8) - 1


def _decode_act_meta(meta: torch.Tensor):
    raw = meta.detach().cpu().contiguous()
    act_scale = float(raw[0:1].view(torch.float32).item())
    sum_qa = int(raw[1].item())
    return act_scale, sum_qa


def _new_hgrn_engine():
    from caminus.engine import k3

    grid = k3.resident_grid("dec_hgrn_bit", 5)
    return k3.Engine(module="dec_hgrn_bit", grid=grid, T=1, limit_us=200_000)


# ---------------------------------------------------------------------------
# Test 1: Synthetic GPU safety test (D=256, FFN=512) — repack_ternary + all 7 ops
# ---------------------------------------------------------------------------
def test_hgrn_bit_ops_synthetic():
    """Verify repack_ternary and every single op in dec_hgrn_bit.hsaco vs pure PyTorch (atol=1e-4)."""
    require_rx7900xt()
    from caminus.engine import k3

    g = torch.Generator(device="cpu").manual_seed(2026)
    D, FFN, V = 256, 512, 64
    TOL = 1e-4

    # 1. repack_ternary round-trip (BF16, FP32, and all-zero alpha clamp)
    for dt in (torch.bfloat16, torch.float32):
        for N, K in ((D, D), (2 * FFN, D), (D, FFN), (259, D)):
            w = (torch.randn((N, K), generator=g) * 0.25).to(dt)
            packed, alpha = k3.repack_ternary(w)
            assert packed.device.type == "cpu"
            assert packed.shape == (N, K // 16)
            assert packed.element_size() == 4
            q_ref, alpha_ref = bit_quant_weight_ref(w)
            assert abs(alpha - alpha_ref) < 1e-7, (alpha, alpha_ref)
            q_dec = _unpack_ternary_planes(packed)
            assert torch.equal(q_dec, q_ref.to(torch.int8)), f"repack mismatch for {(dt, N, K)}"

    w_zero = torch.zeros((16, 32), dtype=torch.bfloat16)
    packed_z, alpha_z = k3.repack_ternary(w_zero)
    assert alpha_z == pytest.approx(1e-5, rel=0, abs=1e-9)
    assert torch.equal(_unpack_ternary_planes(packed_z), torch.zeros((16, 32), dtype=torch.int8))

    # 2. OP_HGRN_EMB
    emb_cpu = (torch.randn((V, D), generator=g) * 0.5).to(torch.bfloat16).contiguous()
    emb_gpu = emb_cpu.view(torch.uint16).cuda()
    tok_gpu = torch.zeros(1, dtype=torch.int32, device="cuda")
    x_out = torch.zeros(D, dtype=torch.float32, device="cuda")
    e_emb = _new_hgrn_engine()
    e_emb.hgrn_emb(emb_gpu, tok_gpu, x_out, V, D)
    e_emb.build()
    for tid in (0, 1, 17, V - 1):
        tok_gpu.fill_(tid)
        e_emb.run(check=True)
        ref = emb_cpu[tid].float().cuda()
        assert _bitwise_equal(x_out, ref), (
            f"OP_HGRN_EMB mismatch at tid={tid}: max diff {(x_out - ref).abs().max().item()}"
        )

    # 3. OP_HGRN_ADD_RMS (both delta=None and delta!=None)
    x_init = (torch.randn(D, generator=g) * 0.7).cuda()
    delta = (torch.randn(D, generator=g) * 0.3).cuda()
    nw = (1.0 + 0.1 * torch.randn(D, generator=g)).cuda()

    x_a = x_init.clone()
    h_a = torch.zeros(D, dtype=torch.float32, device="cuda")
    e_rms_no_delta = _new_hgrn_engine()
    e_rms_no_delta.hgrn_add_rms(x_a, nw, h_a, EPS, delta=None)
    e_rms_no_delta.build()
    e_rms_no_delta.run(check=True)
    assert _bitwise_equal(x_a, x_init), "OP_HGRN_ADD_RMS with delta=None modified x_res"
    ref_h_a = rms_norm_ref(x_init, nw, EPS)
    assert (h_a - ref_h_a).abs().max().item() < TOL

    x_b = x_init.clone()
    h_b = torch.zeros(D, dtype=torch.float32, device="cuda")
    e_rms_delta = _new_hgrn_engine()
    e_rms_delta.hgrn_add_rms(x_b, nw, h_b, EPS, delta=delta)
    e_rms_delta.build()
    e_rms_delta.run(check=True)
    ref_x_b = x_init + delta
    ref_h_b = rms_norm_ref(ref_x_b, nw, EPS)
    assert (x_b - ref_x_b).abs().max().item() < 1e-5
    assert (h_b - ref_h_b).abs().max().item() < TOL

    # 4. OP_BIT_QUANT (K=256, K=512, and K=6912 to cover multi-pass streaming)
    for K_test in (D, FFN, 6912):
        inp = (torch.randn(K_test, generator=g) * 0.8).cuda()
        qn_w = (1.0 + 0.1 * torch.randn(K_test, generator=g)).cuda()
        qa_out = torch.zeros(K_test, dtype=torch.int8, device="cuda")
        meta_out = torch.zeros(2, dtype=torch.int32, device="cuda")
        e_q = _new_hgrn_engine()
        e_q.bit_quant(inp, qn_w, qa_out, meta_out, EPS)
        e_q.build()
        e_q.run(check=True)

        qa_ref, act_scale_ref = bit_quant_act_ref(inp, qn_w, EPS)
        act_scale_got, sum_qa_got = _decode_act_meta(meta_out)
        assert sum_qa_got == int(qa_out.to(torch.int32).sum().item()), (
            f"OP_BIT_QUANT K={K_test}: sum_qa {sum_qa_got} != sum(qa_out)"
        )
        assert abs(act_scale_got - float(act_scale_ref.item())) < 1e-5
        # Dequantized activation must match within atol=1e-4 (also verify int8 match <= 1 LSB on ties)
        max_q_diff = int((qa_out.float() - qa_ref).abs().max().item())
        assert max_q_diff <= 1, f"OP_BIT_QUANT K={K_test}: max int8 diff {max_q_diff}"
        deq_diff = (qa_out.float() * act_scale_got - qa_ref * act_scale_ref).abs().max().item()
        assert deq_diff < TOL or (max_q_diff == 1 and deq_diff <= act_scale_got * 1.01), (
            f"OP_BIT_QUANT K={K_test}: deq diff {deq_diff:.3e}"
        )

    # 5. OP_BIT_MV (direct exact check + chained OP_BIT_QUANT -> OP_BIT_MV vs bit_linear_raw_ref)
    for N_test, K_test, rpt in ((D, D, 16), (2 * FFN, D, 16), (D, FFN, 16), (259, D, 16)):
        w_bf16 = (torch.randn((N_test, K_test), generator=g) * 0.25).to(torch.bfloat16)
        w_packed_cpu, alpha = k3.repack_ternary(w_bf16)
        w_packed = w_packed_cpu.cuda()
        q_w_ref, alpha_ref = bit_quant_weight_ref(w_bf16)
        q_w_ref = q_w_ref.cuda()

        # 5a. Direct OP_BIT_MV on fixed int8 activation + meta (exact integer dot product check)
        qa_in = torch.randint(-128, 128, (K_test,), generator=g, dtype=torch.int8).cuda()
        act_scale = 0.0175
        sum_qa = int(qa_in.to(torch.int32).sum().item())
        meta_in = torch.zeros(2, dtype=torch.int32, device="cuda")
        meta_in[0:1].view(torch.float32).fill_(act_scale)
        meta_in[1] = sum_qa
        out_mv = torch.zeros(N_test, dtype=torch.float32, device="cuda")

        e_mv = _new_hgrn_engine()
        e_mv.bit_mv(w_packed, alpha, N_test, K_test, qa_in, meta_in, out_mv, rows_per_task=rpt)
        e_mv.build()
        e_mv.run(check=True)

        ref_mv = torch.matmul(qa_in.float(), q_w_ref.t()) * (act_scale * alpha_ref)
        diff_mv = (out_mv - ref_mv).abs().max().item()
        assert diff_mv < TOL, f"OP_BIT_MV ({N_test}x{K_test}): max diff {diff_mv:.3e}"

        # 5b. Chained OP_BIT_QUANT -> OP_BIT_MV vs bit_linear_raw_ref
        inp_x = (torch.randn(K_test, generator=g) * 0.7).cuda()
        bn_w = (1.0 + 0.1 * torch.randn(K_test, generator=g)).cuda()
        qa_buf = torch.zeros(K_test, dtype=torch.int8, device="cuda")
        meta_buf = torch.zeros(2, dtype=torch.int32, device="cuda")
        out_bl = torch.zeros(N_test, dtype=torch.float32, device="cuda")

        e_bl = _new_hgrn_engine()
        s_q = e_bl.bit_quant(inp_x, bn_w, qa_buf, meta_buf, EPS)
        e_bl.bit_mv(w_packed, alpha, N_test, K_test, qa_buf, meta_buf, out_bl, rows_per_task=rpt, dep=s_q)
        e_bl.build()
        e_bl.run(check=True)

        ref_bl = bit_linear_raw_ref(inp_x, bn_w, w_bf16.cuda(), eps=EPS, mode="fp32")
        diff_bl = (out_bl - ref_bl).abs().max().item()
        assert diff_bl < TOL, f"BitLinear chain ({N_test}x{K_test}): max diff {diff_bl:.3e}"

    # 6. OP_HGRN_STEP (layer 0 lb_in=None AND layer > 0 lb_in!=None; lazy commit 0 -> 0 -> 1)
    for use_lb in (False, True):
        lb_gpu = torch.rand(D, generator=g).cuda() * 0.8 if use_lb else None
        h_cur_init = (torch.randn(D, generator=g) * 0.3).cuda()
        h_cur = h_cur_init.clone()
        h_next = torch.zeros(D, dtype=torch.float32, device="cuda")
        i_buf = torch.zeros(D, dtype=torch.float32, device="cuda")
        f_buf = torch.zeros(D, dtype=torch.float32, device="cuda")

        e_st = _new_hgrn_engine()
        e_st.hgrn_step(i_buf, f_buf, lb_gpu, h_cur, h_next, e_st.params)
        e_st.build()

        def _ref_step(i_t, f_t, h_prev):
            ff = torch.sigmoid(f_t)
            if lb_gpu is not None:
                ff = lb_gpu + (1.0 - lb_gpu) * ff
            ii = F.silu(i_t) * (1.0 - ff)
            return ff * h_prev + ii

        # Pass 1: commit=0 -> h_cur unchanged, h_next computed from h_cur
        i1 = (torch.randn(D, generator=g) * 0.6).cuda()
        f1 = (torch.randn(D, generator=g) * 0.6).cuda()
        i_buf.copy_(i1)
        f_buf.copy_(f1)
        e_st.params[1] = 0
        e_st.run(check=True)
        assert _bitwise_equal(h_cur, h_cur_init), "OP_HGRN_STEP commit=0 modified h_cur"
        ref_n1 = _ref_step(i1, f1, h_cur_init)
        assert (h_next - ref_n1).abs().max().item() < TOL

        # Pass 2: commit=0 again with new inputs -> h_cur STILL unchanged, reads original h_cur
        i2 = (torch.randn(D, generator=g) * 0.6).cuda()
        f2 = (torch.randn(D, generator=g) * 0.6).cuda()
        i_buf.copy_(i2)
        f_buf.copy_(f2)
        e_st.params[1] = 0
        e_st.run(check=True)
        assert _bitwise_equal(h_cur, h_cur_init), "OP_HGRN_STEP 2nd commit=0 modified h_cur"
        ref_n2 = _ref_step(i2, f2, h_cur_init)
        assert (h_next - ref_n2).abs().max().item() < TOL
        h_next_before_commit = h_next.clone()

        # Pass 3: commit=1 -> commits Pass 2's h_next into h_cur, computes h_next from committed h_cur
        i3 = (torch.randn(D, generator=g) * 0.6).cuda()
        f3 = (torch.randn(D, generator=g) * 0.6).cuda()
        i_buf.copy_(i3)
        f_buf.copy_(f3)
        e_st.params[1] = 1
        e_st.run(check=True)
        assert _bitwise_equal(h_cur, h_next_before_commit), "OP_HGRN_STEP commit=1 did not commit h_next to h_cur"
        ref_n3 = _ref_step(i3, f3, h_next_before_commit)
        assert (h_next - ref_n3).abs().max().item() < TOL

    # 7. OP_HGRN_GNORM (CRITICAL ORDER: RMSNorm on g, SiLU on o_hgrn)
    g_in = (torch.randn(D, generator=g) * 1.1).cuda()
    o_hgrn = (torch.randn(D, generator=g) * 0.9 + 0.5).cuda()
    g_norm_w = (1.0 + 0.2 * torch.randn(D, generator=g)).cuda()
    gn_out = torch.zeros(D, dtype=torch.float32, device="cuda")

    e_gn = _new_hgrn_engine()
    e_gn.hgrn_gnorm(g_in, o_hgrn, g_norm_w, gn_out, EPS)
    e_gn.build()
    e_gn.run(check=True)

    ref_gn = rms_norm_ref(g_in, g_norm_w, EPS) * F.silu(o_hgrn)
    wrong_gn = rms_norm_ref(o_hgrn, g_norm_w, EPS) * F.silu(g_in)
    assert (gn_out - ref_gn).abs().max().item() < TOL
    assert (gn_out - wrong_gn).abs().max().item() > 1e-1, (
        "OP_HGRN_GNORM matched wrong argument order!"
    )

    # 8. OP_HGRN_SWIGLU
    gu_in = (torch.randn(2 * FFN, generator=g) * 0.8).cuda()
    sw_out = torch.zeros(FFN, dtype=torch.float32, device="cuda")
    e_sw = _new_hgrn_engine()
    e_sw.hgrn_swiglu(gu_in, sw_out)
    e_sw.build()
    e_sw.run(check=True)

    ref_sw = F.silu(gu_in[:FFN]) * gu_in[FFN:]
    wrong_sw = F.silu(gu_in[FFN:]) * gu_in[:FFN]
    assert (sw_out - ref_sw).abs().max().item() < TOL
    assert (sw_out - wrong_sw).abs().max().item() > 1e-1

    # 9. Full single-tape synthetic 1-layer chain exercising all 7 ops together
    w_i = (torch.randn((D, D), generator=g) * 0.2).to(torch.bfloat16)
    w_f = (torch.randn((D, D), generator=g) * 0.2).to(torch.bfloat16)
    w_g = (torch.randn((D, D), generator=g) * 0.2).to(torch.bfloat16)
    w_o = (torch.randn((D, D), generator=g) * 0.2).to(torch.bfloat16)
    w_gu = (torch.randn((2 * FFN, D), generator=g) * 0.2).to(torch.bfloat16)
    w_dn = (torch.randn((D, FFN), generator=g) * 0.2).to(torch.bfloat16)

    wi_p, wi_a = k3.repack_ternary(w_i)
    wf_p, wf_a = k3.repack_ternary(w_f)
    wg_p, wg_a = k3.repack_ternary(w_g)
    wo_p, wo_a = k3.repack_ternary(w_o)
    wgu_p, wgu_a = k3.repack_ternary(w_gu)
    wdn_p, wdn_a = k3.repack_ternary(w_dn)

    attn_nw = (1.0 + 0.1 * torch.randn(D, generator=g)).cuda()
    inw = (1.0 + 0.1 * torch.randn(D, generator=g)).cuda()
    fnw = (1.0 + 0.1 * torch.randn(D, generator=g)).cuda()
    gnw_in = (1.0 + 0.1 * torch.randn(D, generator=g)).cuda()
    gnw = (1.0 + 0.1 * torch.randn(D, generator=g)).cuda()
    onw = (1.0 + 0.1 * torch.randn(D, generator=g)).cuda()
    mlp_nw = (1.0 + 0.1 * torch.randn(D, generator=g)).cuda()
    gunw = (1.0 + 0.1 * torch.randn(D, generator=g)).cuda()
    dnnw = (1.0 + 0.1 * torch.randn(FFN, generator=g)).cuda()
    lb1 = (torch.rand(D, generator=g) * 0.5).cuda()

    x_buf = torch.zeros(D, dtype=torch.float32, device="cuda")
    h_buf = torch.zeros(D, dtype=torch.float32, device="cuda")
    qa_i = torch.zeros(D, dtype=torch.int8, device="cuda")
    qa_f = torch.zeros(D, dtype=torch.int8, device="cuda")
    qa_g = torch.zeros(D, dtype=torch.int8, device="cuda")
    qa_d = torch.zeros(D, dtype=torch.int8, device="cuda")
    qa_ffn = torch.zeros(FFN, dtype=torch.int8, device="cuda")
    m_i = torch.zeros(2, dtype=torch.int32, device="cuda")
    m_f = torch.zeros(2, dtype=torch.int32, device="cuda")
    m_g = torch.zeros(2, dtype=torch.int32, device="cuda")
    m_d = torch.zeros(2, dtype=torch.int32, device="cuda")
    i_o = torch.zeros(D, dtype=torch.float32, device="cuda")
    f_o = torch.zeros(D, dtype=torch.float32, device="cuda")
    g_o = torch.zeros(D, dtype=torch.float32, device="cuda")
    gn_o = torch.zeros(D, dtype=torch.float32, device="cuda")
    ao_o = torch.zeros(D, dtype=torch.float32, device="cuda")
    gu_o = torch.zeros(2 * FFN, dtype=torch.float32, device="cuda")
    sw_o = torch.zeros(FFN, dtype=torch.float32, device="cuda")
    mlp_o = torch.zeros(D, dtype=torch.float32, device="cuda")
    hc_l = torch.zeros(D, dtype=torch.float32, device="cuda")
    hn_l = torch.zeros(D, dtype=torch.float32, device="cuda")
    tok_l = torch.zeros(1, dtype=torch.int32, device="cuda")

    ec = _new_hgrn_engine()
    s0 = ec.hgrn_emb(emb_gpu, tok_l, x_buf, V, D)
    s1 = ec.hgrn_add_rms(x_buf, attn_nw, h_buf, EPS, delta=None, dep=s0)
    sqi = ec.bit_quant(h_buf, inw, qa_i, m_i, EPS, dep=s1)
    sqf = ec.bit_quant(h_buf, fnw, qa_f, m_f, EPS, dep=s1)
    sqg = ec.bit_quant(h_buf, gnw_in, qa_g, m_g, EPS, dep=s1)
    smi = ec.bit_mv(wi_p.cuda(), wi_a, D, D, qa_i, m_i, i_o, rows_per_task=16, dep=sqi)
    smf = ec.bit_mv(wf_p.cuda(), wf_a, D, D, qa_f, m_f, f_o, rows_per_task=16, dep=sqf)
    sst = ec.also(ec.hgrn_step(i_o, f_o, lb1, hc_l, hn_l, ec.params, dep=smi), smf)
    smg = ec.bit_mv(wg_p.cuda(), wg_a, D, D, qa_g, m_g, g_o, rows_per_task=16, dep=sqg)
    sgn = ec.also(ec.hgrn_gnorm(g_o, hn_l, gnw, gn_o, EPS, dep=sst), smg)
    sqo = ec.bit_quant(gn_o, onw, qa_d, m_d, EPS, dep=sgn)
    smo = ec.bit_mv(wo_p.cuda(), wo_a, D, D, qa_d, m_d, ao_o, rows_per_task=16, dep=sqo)
    sn2 = ec.hgrn_add_rms(x_buf, mlp_nw, h_buf, EPS, delta=ao_o, dep=smo)
    sqgu = ec.bit_quant(h_buf, gunw, qa_d, m_d, EPS, dep=sn2)
    smgu = ec.bit_mv(wgu_p.cuda(), wgu_a, 2 * FFN, D, qa_d, m_d, gu_o, rows_per_task=16, dep=sqgu)
    ssw = ec.hgrn_swiglu(gu_o, sw_o, dep=smgu)
    sqdn = ec.bit_quant(sw_o, dnnw, qa_ffn, m_d, EPS, dep=ssw)
    ec.bit_mv(wdn_p.cuda(), wdn_a, D, FFN, qa_ffn, m_d, mlp_o, rows_per_task=16, dep=sqdn)
    ec.build()

    ref_state = torch.zeros(D, dtype=torch.float32, device="cuda")
    for step_idx, tid in enumerate((3, 19, 42)):
        tok_l.fill_(tid)
        ec.params[1] = 0 if step_idx == 0 else 1
        ec.run(check=True)
        got_x = x_buf + mlp_o

        rx = emb_cpu[tid].float().cuda()
        rh = rms_norm_ref(rx, attn_nw, EPS)
        ri = bit_linear_raw_ref(rh, inw, w_i.cuda(), EPS)
        rf = bit_linear_raw_ref(rh, fnw, w_f.cuda(), EPS)
        rg = bit_linear_raw_ref(rh, gnw_in, w_g.cuda(), EPS)
        rf = lb1 + (1.0 - lb1) * torch.sigmoid(rf)
        ri = F.silu(ri) * (1.0 - rf)
        ref_state = rf * ref_state + ri
        ro = rms_norm_ref(rg, gnw, EPS) * F.silu(ref_state)
        ro = bit_linear_raw_ref(ro, onw, w_o.cuda(), EPS)
        rx = rx + ro
        rhm = rms_norm_ref(rx, mlp_nw, EPS)
        rgu = bit_linear_raw_ref(rhm, gunw, w_gu.cuda(), EPS)
        rgate, rup = rgu.chunk(2, dim=-1)
        rmlp = bit_linear_raw_ref(F.silu(rgate) * rup, dnnw, w_dn.cuda(), EPS)
        ref_x = rx + rmlp

        chain_diff = (got_x - ref_x).abs().max().item()
        assert chain_diff < TOL, f"Chained mini-layer step {step_idx}: max diff {chain_diff:.3e}"

    # 10. Fused ops (67..71) + OP_BIT_MV rpt=4 K-split / rpt=32 / balanced partition:
    #     run the same 1-layer chain using fused ops and assert exact agreement with standalone reference,
    #     plus test specialized K=2560 and K=6912 fast paths directly.
    hc_f = torch.zeros(D, dtype=torch.float32, device="cuda")
    hn_f = torch.zeros(D, dtype=torch.float32, device="cuda")
    ef = _new_hgrn_engine()
    f0 = ef.hgrn_emb(emb_gpu, tok_l, x_buf, V, D)
    f1 = ef.hgrn_add_rms_quant3(
        x_buf, attn_nw, (inw, fnw, gnw_in), (qa_i, qa_f, qa_g), (m_i, m_f, m_g), EPS, delta=None, dep=f0
    )
    f2 = ef.bit_mv3(
        (
            (wi_p.cuda(), wi_a, qa_i, m_i, i_o),
            (wf_p.cuda(), wf_a, qa_f, m_f, f_o),
            (wg_p.cuda(), wg_a, qa_g, m_g, g_o),
        ),
        D, D, rows_per_task=32, dep=f1,
    )
    f3 = ef.hgrn_recurr_quant(
        i_o, f_o, g_o, lb1, hc_f, hn_f, gnw, onw, qa_d, m_d, ef.params, EPS, dep=f2
    )
    f4 = ef.bit_mv(wo_p.cuda(), wo_a, D, D, qa_d, m_d, ao_o, rows_per_task=4, dep=f3)
    f5 = ef.hgrn_add_rms_quant(x_buf, mlp_nw, gunw, qa_d, m_d, EPS, delta=ao_o, dep=f4)
    f6 = ef.bit_mv(wgu_p.cuda(), wgu_a, 2 * FFN, D, qa_d, m_d, gu_o, ntask=16, dep=f5)
    f7 = ef.hgrn_swiglu_quant(gu_o, dnnw, qa_ffn, m_d, EPS, dep=f6)
    ef.bit_mv(wdn_p.cuda(), wdn_a, D, FFN, qa_ffn, m_d, mlp_o, rows_per_task=16, dep=f7)
    ef.build()

    ref_state_f = torch.zeros(D, dtype=torch.float32, device="cuda")
    for step_idx, tid in enumerate((3, 19, 42)):
        tok_l.fill_(tid)
        ef.params[1] = 0 if step_idx == 0 else 1
        ef.run(check=True)
        got_xf = x_buf + mlp_o

        rx = emb_cpu[tid].float().cuda()
        rh = rms_norm_ref(rx, attn_nw, EPS)
        ri = bit_linear_raw_ref(rh, inw, w_i.cuda(), EPS)
        rf = bit_linear_raw_ref(rh, fnw, w_f.cuda(), EPS)
        rg = bit_linear_raw_ref(rh, gnw_in, w_g.cuda(), EPS)
        rf = lb1 + (1.0 - lb1) * torch.sigmoid(rf)
        ri = F.silu(ri) * (1.0 - rf)
        ref_state_f = rf * ref_state_f + ri
        ro = rms_norm_ref(rg, gnw, EPS) * F.silu(ref_state_f)
        ro = bit_linear_raw_ref(ro, onw, w_o.cuda(), EPS)
        rx = rx + ro
        rhm = rms_norm_ref(rx, mlp_nw, EPS)
        rgu = bit_linear_raw_ref(rhm, gunw, w_gu.cuda(), EPS)
        rgate, rup = rgu.chunk(2, dim=-1)
        rmlp = bit_linear_raw_ref(F.silu(rgate) * rup, dnnw, w_dn.cuda(), EPS)
        ref_xf = rx + rmlp

        f_diff = (got_xf - ref_xf).abs().max().item()
        assert f_diff < TOL, f"Fused chained mini-layer step {step_idx}: max diff {f_diff:.3e}"

    # Verify K=2560 and K=6912 specialized fast paths (u32x4 MV + burst-load fused ops)
    D2, F2 = 2560, 6912
    x2_init = (torch.randn(D2, generator=g) * 0.5).cuda()
    d2_in = (torch.randn(D2, generator=g) * 0.3).cuda()
    nw2_a = (1.0 + 0.1 * torch.randn(D2, generator=g)).cuda()
    nw2_b = (1.0 + 0.1 * torch.randn(D2, generator=g)).cuda()
    qa2 = torch.zeros(D2, dtype=torch.int8, device="cuda")
    mt2 = torch.zeros(2, dtype=torch.int32, device="cuda")
    w2_mv = (torch.randn((64, D2), generator=g) * 0.2).to(torch.bfloat16)
    w2_p, w2_a = k3.repack_ternary(w2_mv)
    y2_mv = torch.zeros(64, dtype=torch.float32, device="cuda")

    x2_buf = x2_init.clone()
    e2 = _new_hgrn_engine()
    s2a = e2.hgrn_add_rms_quant(x2_buf, nw2_a, nw2_b, qa2, mt2, EPS, delta=d2_in)
    e2.bit_mv(w2_p.cuda(), w2_a, 64, D2, qa2, mt2, y2_mv, rows_per_task=32, dep=s2a)
    e2.build()
    e2.run(check=True)
    ref_x2 = x2_init + d2_in
    ref_y2 = bit_linear_raw_ref(rms_norm_ref(ref_x2, nw2_a, EPS), nw2_b, w2_mv.cuda(), EPS)
    assert (x2_buf - ref_x2).abs().max().item() < TOL
    assert (y2_mv - ref_y2).abs().max().item() < TOL

    gu2 = (torch.randn(2 * F2, generator=g) * 0.7).cuda()
    dnw2 = (1.0 + 0.1 * torch.randn(F2, generator=g)).cuda()
    qa_f2 = torch.zeros(F2, dtype=torch.int8, device="cuda")
    mt_f2 = torch.zeros(2, dtype=torch.int32, device="cuda")
    wdn2 = (torch.randn((32, F2), generator=g) * 0.2).to(torch.bfloat16)
    wdn2_p, wdn2_a = k3.repack_ternary(wdn2)
    ydn2 = torch.zeros(32, dtype=torch.float32, device="cuda")
    e3 = _new_hgrn_engine()
    s3a = e3.hgrn_swiglu_quant(gu2, dnw2, qa_f2, mt_f2, EPS)
    e3.bit_mv(wdn2_p.cuda(), wdn2_a, 32, F2, qa_f2, mt_f2, ydn2, rows_per_task=16, dep=s3a)
    e3.build()
    e3.run(check=True)
    ref_sw2 = F.silu(gu2[:F2]) * gu2[F2:]
    ref_ydn2 = bit_linear_raw_ref(ref_sw2, dnw2, wdn2.cuda(), EPS)
    assert (ydn2 - ref_ydn2).abs().max().item() < TOL

    # Negative-control: undersized trace buffer must be rejected on host before kernel launch
    try:
        e3.run(check=False, trace=torch.zeros(4, dtype=torch.int64, device="cuda"))
        raise AssertionError("Expected ValueError for undersized trace buffer")
    except ValueError as exc:
        assert "trace buffer too small" in str(exc)

    # OP_HGRN_ARGMAX: exact max + lowest-index tie-breaking + NaN propagation
    lg_a = torch.randn(32000, generator=g, dtype=torch.float32).cuda()
    lg_a[1234] = 99.5
    lg_a[25000] = 99.5  # tie: must pick lowest index 1234
    out_am = torch.zeros(2, dtype=torch.int32, device="cuda")
    e_am = _new_hgrn_engine()
    e_am.hgrn_argmax(lg_a, out_am)
    e_am.build()
    e_am.run(check=True)
    am_host = out_am.cpu().tolist()
    import struct as _struct
    assert abs(_struct.unpack("<f", _struct.pack("<i", am_host[0]))[0] - 99.5) == 0.0
    assert am_host[1] == 1234
    lg_a[17777] = float("nan")
    e_am.run(check=True)
    am_nan = _struct.unpack("<f", _struct.pack("<i", int(out_am[0].item())))[0]
    assert am_nan != am_nan, f"Expected NaN propagation in OP_HGRN_ARGMAX, got {am_nan}"

    print("\n[Test 1 PASS] repack_ternary + all 13 dec_hgrn_bit ops (standalone + fused + argmax + K=2560/6912) within atol=1e-4")


# ---------------------------------------------------------------------------
# Test 2: Full 32-layer MMfreeLM-2.7B oracle gate on RX 7900 XT
# ---------------------------------------------------------------------------
def test_hgrn_bit_oracle_2_7b():
    """Full 32-layer MMfreeLM-2.7B oracle parity on 'The capital of France is' + 16 greedy tokens."""
    require_rx7900xt()
    from caminus.serve.tokenizer import HFTokenizer

    tok = HFTokenizer.from_dir(MODEL_DIR)
    assert tok.bos_id == 1, f"Expected BOS=1, got {tok.bos_id}"
    prompt_ids = list(tok.encode(PROMPT_PARIS))
    if not prompt_ids or prompt_ids[0] != tok.bos_id:
        prompt_ids = [tok.bos_id] + prompt_ids
    print(f"\n[Test 2] Prompt {PROMPT_PARIS!r} -> IDs {prompt_ids}")

    n_gen = 16

    # 1. Run pure-PyTorch oracle (both fp32-acc and bf16) BEFORE loading HGRNBitEngine
    t0 = time.perf_counter()
    oracle = HGRNBitOracle(MODEL_DIR, device="cuda:0")
    print(f"[Test 2] Loaded pure-PyTorch oracle in {time.perf_counter() - t0:.2f}s")

    oracle.reset()
    fp32_logits = []
    oracle_step0_states = None
    for idx_p, tid in enumerate(prompt_ids):
        fp32_logits.append(oracle.step(tid, mode="fp32").cpu())
        if idx_p == 0:
            oracle_step0_states = [s.detach().cpu().clone() for s in oracle.state]
    oracle_gen = []
    for _ in range(n_gen):
        nxt = int(fp32_logits[-1].argmax().item())
        oracle_gen.append(nxt)
        fp32_logits.append(oracle.step(nxt, mode="fp32").cpu())

    # Also measure against bf16 oracle on the exact same token sequence
    oracle.reset()
    bf16_logits = []
    for tid in prompt_ids + oracle_gen:
        bf16_logits.append(oracle.step(tid, mode="bf16").cpu())

    # Release oracle VRAM completely before instantiating HGRNBitEngine
    oracle.close()
    del oracle

    # 2. Run HGRNBitEngine
    engine = _get_engine()
    engine.reset()

    eng_logits = []
    eng_step0_states = None
    for idx_p, tid in enumerate(prompt_ids):
        eng_logits.append(engine.step(tid).detach().cpu().clone())
        if idx_p == 0:
            eng_step0_states = engine.h_next.detach().cpu().clone()
    eng_gen = []
    for _ in range(n_gen):
        nxt = int(eng_logits[-1].argmax().item())
        eng_gen.append(nxt)
        eng_logits.append(engine.step(nxt).detach().cpu().clone())

    # Layer-wise step-0 state check: L00..L27 match fp32-acc oracle to ~1e-6 before L27.down's exact -5.50000000 int8 tie
    l0_27_max_diff = max(
        float((eng_step0_states[l] - oracle_step0_states[l]).abs().max().item())
        for l in range(28)
    )
    l0_31_max_diff = max(
        float((eng_step0_states[l] - oracle_step0_states[l]).abs().max().item())
        for l in range(len(oracle_step0_states))
    )

    # 3. Compare logits across all prompt + generated steps (teacher-forced match guaranteed if greedy matches)
    cos_fp32, max_fp32 = [], []
    cos_bf16, max_bf16 = [], []
    for step_idx in range(len(prompt_ids) + n_gen):
        e_l = eng_logits[step_idx]
        r_f = fp32_logits[step_idx]
        r_b = bf16_logits[step_idx]
        assert torch.isfinite(e_l).all(), f"Non-finite engine logits at step {step_idx}"
        cf = float(F.cosine_similarity(e_l.unsqueeze(0), r_f.unsqueeze(0)).item())
        mf = float((e_l - r_f).abs().max().item())
        cb = float(F.cosine_similarity(e_l.unsqueeze(0), r_b.unsqueeze(0)).item())
        mb = float((e_l - r_b).abs().max().item())
        cos_fp32.append(cf)
        max_fp32.append(mf)
        cos_bf16.append(cb)
        max_bf16.append(mb)

    min_cos_fp32 = min(cos_fp32)
    worst_diff_fp32 = max(max_fp32)
    min_cos_bf16 = min(cos_bf16)
    worst_diff_bf16 = max(max_bf16)

    gen_text = tok.decode(prompt_ids + eng_gen, skip_special=True)
    gen_only = tok.decode(eng_gen, skip_special=True)

    print(
        f"[Test 2] step-0 state parity: L00..L27 max diff={l0_27_max_diff:.3e}, "
        f"L00..L31 max diff={l0_31_max_diff:.3e}"
    )
    print(
        f"[Test 2] vs fp32-acc oracle ({len(eng_logits)} steps): "
        f"min cos_sim={min_cos_fp32:.6f}, max abs diff={worst_diff_fp32:.3e}"
    )
    print(
        f"[Test 2] vs bf16 oracle     ({len(eng_logits)} steps): "
        f"min cos_sim={min_cos_bf16:.6f}, max abs diff={worst_diff_bf16:.3e}"
    )
    print(f"[Test 2] Oracle greedy 16 IDs: {oracle_gen}")
    print(f"[Test 2] Engine greedy 16 IDs: {eng_gen}")
    print(f"[Test 2] Generated completion: {gen_only!r}")
    print(f"[Test 2] Full text:            {gen_text!r}")

    assert eng_gen == oracle_gen, (
        f"Greedy 16-token mismatch!\n  oracle: {oracle_gen}\n  engine: {eng_gen}"
    )
    assert l0_27_max_diff < 1e-4, f"L00..L27 step-0 state max diff {l0_27_max_diff:.3e} >= 1e-4"
    assert min_cos_fp32 > 0.999, f"min cosine similarity {min_cos_fp32:.6f} <= 0.999"


# ---------------------------------------------------------------------------
# Test 3: Lazy commit + reset semantics
# ---------------------------------------------------------------------------
def test_hgrn_bit_lazy_commit_and_reset():
    """Verify commit=0 idempotency, commit=1 state advancement, and reset() exact reproduction."""
    require_rx7900xt()
    engine = _get_engine()

    t0, t1, t2 = 1, 415, 5565  # '<s>', 'The', 'capital'

    engine.reset()
    # Two verify passes at i0=0 with commit=0 must be bitwise identical
    l0_a = engine.verify([t0], 0, commit=0).cpu()
    l0_b = engine.verify([t0], 0, commit=0).cpu()
    assert _bitwise_equal(l0_a, l0_b), (
        f"verify([t0], 0, commit=0) twice not bitwise identical: "
        f"max diff {(l0_a - l0_b).abs().max().item():.3e}"
    )

    # Advance state by committing t0 via commit=1 at i0=1
    l1_a = engine.verify([t0, t1], 1, commit=1).cpu()
    # Re-running i0=1 with commit=0 must read the same committed h_cur (after t0) -> bitwise identical!
    l1_b = engine.verify([t0, t1], 1, commit=0).cpu()
    assert _bitwise_equal(l1_a, l1_b), (
        f"verify([t0, t1], 1, commit=0) after commit=1 not bitwise identical: "
        f"max diff {(l1_a - l1_b).abs().max().item():.3e}"
    )

    # Confirm commit=1 genuinely advanced state: running t1 at i0=0 (fresh) vs i0=1 (after t0) differs
    assert not _bitwise_equal(l0_a, l1_a)
    # Commit t1 via commit=1 at i0=2, then feed t1 again with commit=0 -> must differ from l1_a
    l2_a = engine.verify([t0, t1, t2], 2, commit=1).cpu()
    l2_same_tok = engine.verify([t0, t1, t1], 2, commit=0).cpu()
    assert (l2_same_tok - l1_a).abs().max().item() > 1e-2, (
        "commit=1 did not advance recurrent state"
    )
    assert torch.isfinite(l2_a).all()

    # reset() must reproduce exact initial logits bitwise
    engine.reset()
    l0_reset = engine.verify([t0], 0, commit=0).cpu()
    assert _bitwise_equal(l0_reset, l0_a), (
        f"reset() did not reproduce exact initial logits: "
        f"max diff {(l0_reset - l0_a).abs().max().item():.3e}"
    )
    l1_reset = engine.verify([t0, t1], 1, commit=1).cpu()
    assert _bitwise_equal(l1_reset, l1_a), (
        f"reset() + commit=1 did not reproduce exact step-1 logits: "
        f"max diff {(l1_reset - l1_a).abs().max().item():.3e}"
    )

    # step() after reset() matches verify([t0], 0, commit=0) bitwise
    engine.reset()
    l0_step = engine.step(t0).detach().cpu().view(1, -1).clone()
    assert _bitwise_equal(l0_step, l0_a), "step(t0) after reset() != verify([t0], 0, commit=0)"

    print("\n[Test 3 PASS] Lazy commit=0 bitwise idempotent, commit=1 advances state, reset() bitwise exact")


# ---------------------------------------------------------------------------
# Test 4: VRAM usage + 64-token decode benchmark on RX 7900 XT
# ---------------------------------------------------------------------------
def test_hgrn_bit_vram_and_benchmark():
    """Measure VRAM allocated on RX 7900 XT and decode throughput over 64 generated tokens."""
    require_rx7900xt()
    from caminus.serve.tokenizer import HFTokenizer

    engine = _get_engine()
    tok = HFTokenizer.from_dir(MODEL_DIR)

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    alloc_mib = torch.cuda.memory_allocated(0) / (1024 * 1024)
    reserved_mib = torch.cuda.memory_reserved(0) / (1024 * 1024)
    phys_mib = engine.physics_bytes()[0] / (1024 * 1024)

    prompt_ids = list(tok.encode(PROMPT_PARIS))
    if not prompt_ids or prompt_ids[0] != tok.bos_id:
        prompt_ids = [tok.bos_id] + prompt_ids

    # Warmup
    engine.reset()
    for tid in prompt_ids:
        lg = engine.step(tid)
    for _ in range(8):
        lg = engine.step(int(lg.argmax().item()))
    torch.cuda.synchronize()

    # Timed 64-token decode
    engine.reset()
    for tid in prompt_ids:
        lg = engine.step(tid)
    torch.cuda.synchronize()

    n_decode = 64
    gen_ids = []
    t0 = time.perf_counter()
    for _ in range(n_decode):
        nxt = int(lg.argmax().item())
        gen_ids.append(nxt)
        lg = engine.step(nxt)
        assert torch.isfinite(lg).all(), "Non-finite logits during benchmark"
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    tok_s = n_decode / elapsed
    ms_per_tok = (elapsed / n_decode) * 1000.0
    bw_gbs = (engine.physics_bytes()[0] * n_decode / elapsed) / 1e9
    sample_text = tok.decode(prompt_ids + gen_ids[:24], skip_special=True)

    print(
        f"\n[Test 4] RX 7900 XT VRAM: allocated={alloc_mib:.1f} MiB, "
        f"reserved={reserved_mib:.1f} MiB, pass_weights={phys_mib:.1f} MiB"
    )
    print(
        f"[Test 4] Decode 64 tokens: {elapsed*1000:.1f} ms total, "
        f"{ms_per_tok:.2f} ms/tok, {tok_s:.1f} tok/s (effective weight BW {bw_gbs:.1f} GB/s)"
    )
    print(f"[Test 4] Sample (first 24 gen toks): {sample_text!r}")

    assert alloc_mib < 2048.0, f"Unexpectedly high VRAM allocated: {alloc_mib:.1f} MiB"
    assert tok_s > 10.0, f"Unexpectedly slow decode throughput: {tok_s:.1f} tok/s"


if __name__ == "__main__":
    rc = int(pytest.main([__file__, "-v", "-s"]))
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32":
        # Windows ROCm 7.2 amdhip64_7.dll can deadlock in ExitProcess DLL unload; exit cleanly.
        os._exit(rc)
    raise SystemExit(rc)
