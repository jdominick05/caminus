"""Independent CPU reference oracle for Muse-Glimmer-1.5-30B-INT4 (text language model, Shards 1-3)
and shared fractional_q4 (g=256 weights, g=32 global KV) packing/quantization helpers reusable by
the official DFlash-2 drafter.

Verified ground-truth math (meta-models/Muse-Glimmer-1.5-30B-INT4):
  - Weights: fractional_q4 (g=256, quant_axis=-1):
      weight_packed uint8 [N, K/2] (low nibble = even col, high nibble = odd col, q in [0, 15])
      weight_scale  float16 [N, K/256]
      weight_offset float16 [N, K/256]
      dequant: ((q + offset) * scale) in fp32 (optional bf16 cast)
  - Dynamic per-token symmetric RTNE INT8 activations (target):
      scale = fp16(max(amax / 127.0, 2^-24))
      qa    = clamp(rtne(x / float(scale)), -127, 127)
      Placed after input_layernorm (q/k/v/gate_proj), after sigmoid(gate) * attn_out (o_proj),
      after pre_feedforward_layernorm (mlp.{gate,up}_proj), after SwiGLU (mlp.down_proj),
      and after final norm before output_multiplier (lm_head).
  - Embedding (MuseGlimmerTextNormedEmbedding):
      raw row from embed_tokens (kept raw for DFlash-2), then weightless RMSNorm (eps=1e-5).
  - 52 decoder layers (39 SWA layers il % 4 != 3 + 13 Global NoPE layers il % 4 == 3):
      1. Tap inpL entering layer il in {1, 13, 25, 37, 49} -> tap_buf[T, tap_idx, D] (fp16)
      2. CenteredRMSNorm(inpL, input_layernorm, eps=1e-5) -> *(1 + w)
      3. RTNE INT8 quant -> q/k/v/gate_proj
      4. Weightless QK-norm (eps=1e-5): Q = rms(Q) * 3.87, K = rms(K)
      5. SWA: HF rotate_half RoPE (theta=500000), BF16 ring (RING=4096), causal window W=2048
         Global NoPE: NO RoPE, fractional_q4 g=32 KV cache (post-qk_norm K, post-v_proj V), causal [0, p]
      6. scale = 1 / sqrt(head_dim), GQA 32Q / 2KV
      7. gated = attn_out * sigmoid(gate) -> RTNE INT8 -> o_proj
      8. ffn_inp = inpL + CenteredRMSNorm(o_out, post_attention_layernorm, eps=1e-8)
      9. ffn_norm = CenteredRMSNorm(ffn_inp, pre_feedforward_layernorm, eps=1e-5)
     10. RTNE INT8 -> mlp.gate_proj, mlp.up_proj -> swiglu = silu(gate) * up
     11. RTNE INT8 -> mlp.down_proj
     12. inpL = ffn_inp + CenteredRMSNorm(down_out, post_feedforward_layernorm, eps=1e-8)
  - Final norm (model.language_model.norm):
      Standard RMSNorm (* w, NO + 1.0), eps=1e-5.
  - LM Head:
      RTNE INT8 -> lm_head -> * output_multiplier (0.19611613513818404) -> 20.0 * tanh(x / 20.0).
"""
import contextlib
import json
import math
import os

import numpy as np

FP16_MIN_SUBNORMAL = float(2.0 ** -24)   # 5.9604644775390625e-8, exact 0x0001 in binary16
FP16_MAX = 65504.0
DEFAULT_TAP_LAYERS = (1, 13, 25, 37, 49)
SWA_RING_SIZE = 4096
FQ4_WEIGHT_GROUP = 256
FQ4_KV_GROUP = 32
KV_FQ4_HEAD_BYTES = 80    # 64 B packed uint4 (128 dims) + 8 B fp16 scale (4 groups) + 8 B fp16 offset (4 groups)
KV_FQ4_ROW_BYTES = 320    # 2 KV heads x (K + V) x 80 B = 320 B per token per global layer
LM_SHARDS = (
    'model-00001-of-00004.safetensors',
    'model-00002-of-00004.safetensors',
    'model-00003-of-00004.safetensors',
)


def parse_muse_glimmer_config(model_dir_or_cfg):
    """Parse Muse-Glimmer text config (from a directory containing config.json or a dict)."""
    gen_cfg = {}
    if isinstance(model_dir_or_cfg, (str, os.PathLike)):
        cfg_path = os.path.join(model_dir_or_cfg, 'config.json')
        with open(cfg_path, encoding='utf-8') as f:
            raw = json.load(f)
        gen_path = os.path.join(model_dir_or_cfg, 'generation_config.json')
        if os.path.isfile(gen_path):
            with open(gen_path, encoding='utf-8') as f:
                gen_cfg = json.load(f)
    else:
        raw = dict(model_dir_or_cfg)

    tc = dict(raw['text_config']) if isinstance(raw.get('text_config'), dict) else dict(raw)
    nl = int(tc['num_hidden_layers'])
    layer_types = list(tc.get('layer_types') or [
        'full_attention' if (i % 4 == 3) else 'sliding_attention' for i in range(nl)
    ])
    rope_default = float((tc.get('rope_parameters') or {}).get('rope_theta', tc.get('rope_theta', 500000.0)))
    layer_rope_theta = list(tc.get('layer_rope_theta') or [
        0.0 if lt == 'full_attention' else rope_default for lt in layer_types
    ])
    if len(layer_types) != nl or len(layer_rope_theta) != nl:
        raise ValueError(f'Muse-Glimmer config: layer_types/layer_rope_theta mismatch vs num_hidden_layers={nl}')

    raw_eos = gen_cfg.get('eos_token_id', tc.get('eos_token_id', 200001))
    if isinstance(raw_eos, (list, tuple)):
        eos_ids = tuple(int(x) for x in raw_eos)
    else:
        eos_ids = (int(raw_eos),)

    return dict(
        model_type=str(raw.get('model_type', tc.get('model_type', 'muse_glimmer'))),
        hidden_size=int(tc['hidden_size']),
        intermediate_size=int(tc['intermediate_size']),
        num_hidden_layers=nl,
        num_attention_heads=int(tc['num_attention_heads']),
        num_key_value_heads=int(tc['num_key_value_heads']),
        head_dim=int(tc['head_dim']),
        vocab_size=int(tc['vocab_size']),
        max_position_embeddings=int(tc.get('max_position_embeddings', 1048576)),
        sliding_window=int(tc.get('sliding_window', 2048)),
        rms_norm_eps=float(tc.get('rms_norm_eps', 1e-5)),
        post_norm_eps=float(tc.get('post_norm_eps', 1e-8)),
        qk_scale_factor=float(tc.get('qk_scale_factor', 3.87)),
        output_multiplier=float(tc.get('output_multiplier', 0.19611613513818404)),
        final_logit_softcapping=float(tc.get('final_logit_softcapping', 20.0)),
        rope_theta=rope_default,
        layer_types=layer_types,
        layer_rope_theta=[float(x) for x in layer_rope_theta],
        bos_token_id=int(gen_cfg.get('bos_token_id', tc.get('bos_token_id', 200000))),
        eos_token_ids=eos_ids,
        pad_token_id=int(gen_cfg.get('pad_token_id', tc.get('pad_token_id', 200018))),
    )


# ---- fractional_q4 packing / unpacking / quantization helpers (shared with #515 DFlash-2) ----

def unpack_fq4_nibbles(weight_packed):
    """Unpack uint8 [..., K/2] (low nibble = even col, high nibble = odd col) -> uint8 [..., K] in [0, 15]."""
    wp = np.asarray(weight_packed, dtype=np.uint8)
    lo = wp & np.uint8(0x0F)
    hi = wp >> np.uint8(4)
    return np.stack([lo, hi], axis=-1).reshape(*wp.shape[:-1], wp.shape[-1] * 2)


def pack_fq4_nibbles(q):
    """Pack uint8 [..., K] in [0, 15] -> uint8 [..., K/2] (low nibble = even col, high nibble = odd col)."""
    q = np.asarray(q, dtype=np.uint8)
    if q.shape[-1] % 2 != 0:
        raise ValueError(f'pack_fq4_nibbles: last dim {q.shape[-1]} must be even')
    pairs = q.reshape(*q.shape[:-1], q.shape[-1] // 2, 2)
    return ((pairs[..., 0] & np.uint8(0x0F)) | ((pairs[..., 1] & np.uint8(0x0F)) << np.uint8(4))).astype(np.uint8)


def repack_fq4_sudot4(weight_packed):
    """Repack raw fractional_q4 uint8 [N, K/2] -> sudot4-friendly uint32 [N, K/8].

    Raw layout per 8 consecutive columns (4 bytes):
      b0 = q0 | (q1 << 4), b1 = q2 | (q3 << 4), b2 = q4 | (q5 << 4), b3 = q6 | (q7 << 4)
    Repacked layout per 8 consecutive columns (1 uint32 = 4 bytes):
      r0 = q0 | (q4 << 4), r1 = q1 | (q5 << 4), r2 = q2 | (q6 << 4), r3 = q3 | (q7 << 4)
    So (w & 0x0F0F0F0F) holds contiguous bytes [q0, q1, q2, q3] and
    ((w >> 4) & 0x0F0F0F0F) holds contiguous bytes [q4, q5, q6, q7], matching
    contiguous int8 activation words in gfx11 v_dot4_i32_iu8 (sudot4) with zero byte shuffles.
    """
    wp = np.ascontiguousarray(weight_packed, dtype=np.uint8)
    if wp.ndim != 2 or wp.shape[1] % 4 != 0:
        raise ValueError(f'repack_fq4_sudot4: expected 2D [N, K/2] with K % 8 == 0, got {wp.shape}')
    N, Kh = wp.shape
    b = wp.reshape(N, Kh // 4, 4)
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = np.empty_like(b)
    out[..., 0] = (b0 & np.uint8(0x0F)) | ((b2 & np.uint8(0x0F)) << np.uint8(4))
    out[..., 1] = (b0 >> np.uint8(4)) | (b2 & np.uint8(0xF0))
    out[..., 2] = (b1 & np.uint8(0x0F)) | ((b3 & np.uint8(0x0F)) << np.uint8(4))
    out[..., 3] = (b1 >> np.uint8(4)) | (b3 & np.uint8(0xF0))
    return np.ascontiguousarray(out).view(np.uint32).reshape(N, Kh // 4)


def unpack_repacked_fq4(repacked):
    """Inverse of repack_fq4_sudot4: uint32 [N, K/8] -> uint8 [N, K] codes in [0, 15]."""
    rp = np.ascontiguousarray(repacked, dtype=np.uint32)
    N, K8 = rp.shape
    r = rp.view(np.uint8).reshape(N, K8, 4)
    q = np.empty((N, K8, 8), dtype=np.uint8)
    q[..., 0:4] = r & np.uint8(0x0F)
    q[..., 4:8] = r >> np.uint8(4)
    return q.reshape(N, K8 * 8)


def pack_fq4_so(weight_scale, weight_offset):
    """Interleave fp16 weight_scale [..., G] and weight_offset [..., G] -> uint32 [..., G]
    (low 16 bits = scale fp16, high 16 bits = offset fp16) for single-instruction GPU loads."""
    ws = np.ascontiguousarray(weight_scale, dtype=np.float16)
    wo = np.ascontiguousarray(weight_offset, dtype=np.float16)
    if ws.shape != wo.shape:
        raise ValueError(f'pack_fq4_so: shape mismatch {ws.shape} vs {wo.shape}')
    u_s = ws.view(np.uint16).astype(np.uint32)
    u_o = wo.view(np.uint16).astype(np.uint32)
    return np.ascontiguousarray(u_s | (u_o << np.uint32(16)))


def unpack_fq4_so(so):
    """Inverse of pack_fq4_so: uint32 [..., G] -> (scale float16 [..., G], offset float16 [..., G])."""
    u = np.asarray(so, dtype=np.uint32)
    ws = (u & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    wo = (u >> np.uint32(16)).astype(np.uint16).view(np.float16)
    return ws, wo


def to_bf16_round(x):
    """Round float32 array to IEEE bfloat16 (RTNE) and return float32 with bf16 precision."""
    x32 = np.asarray(x, dtype=np.float32)
    u = x32.view(np.uint32)
    # RTNE rounding to top 16 bits; preserve NaN
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    is_nan = np.isnan(x32)
    bf = np.where(is_nan, (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), rounded & np.uint32(0xFFFF0000))
    return bf.astype(np.uint32).view(np.float32)


def quantize_fq4(x, group_size=FQ4_WEIGHT_GROUP):
    """Exact fractional_q4 quantizer (qat_quantization_spec.json) along axis=-1.

    Formula:
      span   = where(high - low > 0, high - low, abs(high))
      scale  = fp16(max(span / 15.0, 2^-24))
      offset = fp16(clamp(low / float(scale), -65504, 65504))
      q      = clamp(rtne(x / float(scale) - float(offset)), 0, 15)
    Returns (weight_packed uint8 [..., K/2], weight_scale float16 [..., G], weight_offset float16 [..., G]).
    """
    xf = np.asarray(x, dtype=np.float32)
    if xf.shape[-1] % group_size != 0:
        raise ValueError(f'quantize_fq4: last dim {xf.shape[-1]} not divisible by group_size={group_size}')
    lead = xf.shape[:-1]
    G = xf.shape[-1] // group_size
    xg = xf.reshape(*lead, G, group_size)
    lo = xg.min(axis=-1)
    hi = xg.max(axis=-1)
    diff = hi - lo
    span = np.where(diff > 0.0, diff, np.abs(hi))
    scale_f16 = np.maximum(span / np.float32(15.0), np.float32(FP16_MIN_SUBNORMAL)).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    off_raw = np.clip(lo / scale_f32, -FP16_MAX, FP16_MAX)
    offset_f16 = off_raw.astype(np.float16)
    offset_f32 = offset_f16.astype(np.float32)
    q = np.clip(np.rint(xg / scale_f32[..., None] - offset_f32[..., None]), 0.0, 15.0).astype(np.uint8)
    packed = pack_fq4_nibbles(q.reshape(*lead, G * group_size))
    return packed, scale_f16, offset_f16


def dequant_fq4(weight_packed, weight_scale, weight_offset, group_size=FQ4_WEIGHT_GROUP, bf16_round=False):
    """Exact fractional_q4 dequantization: ((q + offset) * scale) in fp32 (or bf16-rounded fp32)."""
    q = unpack_fq4_nibbles(weight_packed).astype(np.float32)
    lead = q.shape[:-1]
    K = q.shape[-1]
    G = K // group_size
    ws = np.asarray(weight_scale, dtype=np.float16).astype(np.float32)
    wo = np.asarray(weight_offset, dtype=np.float16).astype(np.float32)
    w = ((q.reshape(*lead, G, group_size) + wo[..., None]) * ws[..., None]).reshape(*lead, K).astype(np.float32)
    return to_bf16_round(w) if bf16_round else w


def quantize_act_rtne_i8(x, group_size=FQ4_WEIGHT_GROUP):
    """Dynamic per-token symmetric RTNE INT8 activation quantizer (qat_quantization_spec.json).

    x: [..., K] float32.
    Returns:
      qa:     int8 [..., K] in [-127, 127]
      scale:  float32 [...] (exact float(fp16(max(amax / 127.0, 2^-24))))
      sum_qa: int32 [..., K // group_size] (exact per-group activation code sums for sudot4)
    """
    xf = np.asarray(x, dtype=np.float32)
    K = xf.shape[-1]
    if K % group_size != 0:
        raise ValueError(f'quantize_act_rtne_i8: K={K} not divisible by group_size={group_size}')
    amax = np.abs(xf).max(axis=-1)
    scale_f16 = np.maximum(amax / np.float32(127.0), np.float32(FP16_MIN_SUBNORMAL)).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    qa = np.clip(np.rint(xf / scale_f32[..., None]), -127.0, 127.0).astype(np.int8)
    sum_qa = qa.astype(np.int32).reshape(*xf.shape[:-1], K // group_size, group_size).sum(axis=-1, dtype=np.int32)
    return qa, scale_f32, sum_qa


def fq4_w4a8_sudot4_ref(qa, act_scale, sum_qa, weight_packed, weight_scale, weight_offset, group_size=FQ4_WEIGHT_GROUP):
    """Exact per-group integer dot4 + sum_qa linear op matching the GPU sudot4 formula:
      y[t, r] = act_scale[t] * sum_g(scale[r, g] * (dot_i32(q[r, g], qa[t, g]) + offset[r, g] * sum_qa[t, g]))
    qa: int8 [T, K] (or [K]), act_scale: float32 [T] (or scalar), sum_qa: int32 [T, G] (or [G]).
    """
    single = (qa.ndim == 1)
    qa2 = qa[None, :] if single else qa
    sc2 = np.asarray([act_scale], dtype=np.float32) if single else np.asarray(act_scale, dtype=np.float32)
    sq2 = sum_qa[None, :] if single else sum_qa
    T, K = qa2.shape
    N = weight_packed.shape[0]
    G = K // group_size
    q = unpack_fq4_nibbles(weight_packed).astype(np.int32).reshape(N, G, group_size)
    qa_g = qa2.astype(np.int32).reshape(T, G, group_size)
    ws = np.asarray(weight_scale, dtype=np.float16).astype(np.float32)   # [N, G]
    wo = np.asarray(weight_offset, dtype=np.float16).astype(np.float32)  # [N, G]
    # Exact int32 per-group dot products: [T, N, G]
    dots = np.einsum('tgd,ngd->tng', qa_g, q, optimize=True).astype(np.int32)
    terms = (dots.astype(np.float32) + wo[None, :, :] * sq2[:, None, :].astype(np.float32)) * ws[None, :, :]
    out = terms.sum(axis=-1, dtype=np.float32) * sc2[:, None]
    return out[0] if single else out


def fq4_w4a8_linear(x, weight_packed, weight_scale, weight_offset, group_size=FQ4_WEIGHT_GROUP, bf16_round=False):
    """W4A8 linear projection: RTNE INT8 quantize x, then multiply by fractional_q4 weights."""
    qa, sc, _ = quantize_act_rtne_i8(x, group_size=group_size)
    x_q = qa.astype(np.float32) * sc[..., None]
    w = dequant_fq4(weight_packed, weight_scale, weight_offset, group_size=group_size, bf16_round=bf16_round)
    return (x_q.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)


def fq4_w4a16_linear(x_f16, weight_packed, weight_scale, weight_offset, group_size=FQ4_WEIGHT_GROUP):
    """W4A16 weight-only fractional_q4 linear projection (for #515 official DFlash-2 assistant)."""
    xf = np.asarray(x_f16, dtype=np.float16).astype(np.float32)
    w = dequant_fq4(weight_packed, weight_scale, weight_offset, group_size=group_size, bf16_round=False)
    return (xf.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)


# ---- Norm, RoPE, Activation, and Softcap ops ----

def weightless_rms_norm(x, eps=1e-5):
    xf = np.asarray(x, dtype=np.float64)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    return (xf * inv).astype(np.float32)


def centered_rms_norm(x, w, eps):
    """MuseGlimmerTextCenteredRMSNorm: x * rsqrt(mean(x^2) + eps) * (1.0 + w)."""
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(w, dtype=np.float64)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    return (xf * inv * (1.0 + wf)).astype(np.float32)


def standard_rms_norm(x, w, eps=1e-5):
    """MuseGlimmerRMSNorm (final model.language_model.norm ONLY): x * rsqrt(mean(x^2) + eps) * w (NO +1.0)."""
    xf = np.asarray(x, dtype=np.float64)
    wf = np.asarray(w, dtype=np.float64)
    inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    return (xf * inv * wf).astype(np.float32)


def apply_rope_rotate_half(x, positions, rope_theta=500000.0):
    """HF half-split (rotate_half) RoPE on x [T, H, D] at integer positions [T]."""
    xf = np.asarray(x, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    D = xf.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, D, 2, dtype=np.float64) / float(D)))
    angles = pos[:, None, None] * inv_freq[None, None, :]
    c = np.cos(angles)
    s = np.sin(angles)
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    out = np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
    return out.astype(np.float32)


def sigmoid(x):
    xf = np.asarray(x, dtype=np.float64)
    return (1.0 / (1.0 + np.exp(-xf))).astype(np.float32)


def silu(x):
    xf = np.asarray(x, dtype=np.float64)
    return (xf / (1.0 + np.exp(-xf))).astype(np.float32)


def apply_logit_softcap(logits, output_multiplier, softcap):
    xf = np.asarray(logits, dtype=np.float64) * float(output_multiplier)
    if softcap and float(softcap) > 0.0:
        sc = float(softcap)
        xf = sc * np.tanh(xf / sc)
    return xf.astype(np.float32)


def pack_kv_fq4_row(k_heads, v_heads):
    """Pack one token's global NoPE K [2, 128] and V [2, 128] into the exact 320-byte MgKvFq4Row layout."""
    out = bytearray(KV_FQ4_ROW_BYTES)
    off = 0
    for vec in (k_heads, v_heads):
        for kv in range(vec.shape[0]):
            packed, sc, zr = quantize_fq4(vec[kv], group_size=FQ4_KV_GROUP)
            so = pack_fq4_so(sc, zr)
            out[off:off + 64] = packed.tobytes()
            out[off + 64:off + 80] = so.tobytes()
            off += KV_FQ4_HEAD_BYTES
    return np.frombuffer(bytes(out), dtype=np.uint8)


def unpack_kv_fq4_row(row_u8, nkv=2, hd=128):
    """Inverse of pack_kv_fq4_row: 320-byte MgKvFq4Row -> (K float32 [nkv, hd], V float32 [nkv, hd])."""
    buf = np.ascontiguousarray(row_u8, dtype=np.uint8)
    res = []
    off = 0
    for _ in range(2):
        arr = np.empty((nkv, hd), dtype=np.float32)
        for kv in range(nkv):
            packed = buf[off:off + 64]
            so = buf[off + 64:off + 80].view(np.uint32)
            sc, zr = unpack_fq4_so(so)
            arr[kv] = dequant_fq4(packed, sc, zr, group_size=FQ4_KV_GROUP, bf16_round=False)
            off += KV_FQ4_HEAD_BYTES
        res.append(arr)
    return res[0], res[1]


# ---- Full Stateful Reference Oracle ----

class MuseGlimmerRef:
    """Independent CPU reference for Muse-Glimmer-1.5-30B-INT4 (in-memory weights or synthetic fixtures).

    weights dict keys match the exact HF safetensors names:
      model.language_model.embed_tokens.weight_{packed,scale,offset}
      model.language_model.layers.{il}.input_layernorm.weight
      model.language_model.layers.{il}.self_attn.{q,k,v,gate,o}_proj.weight_{packed,scale,offset}
      model.language_model.layers.{il}.post_attention_layernorm.weight
      model.language_model.layers.{il}.pre_feedforward_layernorm.weight
      model.language_model.layers.{il}.mlp.{gate,up,down}_proj.weight_{packed,scale,offset}
      model.language_model.layers.{il}.post_feedforward_layernorm.weight
      model.language_model.norm.weight
      lm_head.weight_{packed,scale,offset}
    """

    def __init__(self, cfg, weights, ring_size=SWA_RING_SIZE, max_ctx=4096, w4a8=True, kv_q4=True, bf16_weights=False):
        self.cfg = parse_muse_glimmer_config(cfg)
        self.weights = weights
        self.ring_size = int(ring_size)
        self.max_ctx = int(max_ctx)
        self.w4a8 = bool(w4a8)
        self.kv_q4 = bool(kv_q4)
        self.bf16_weights = bool(bf16_weights)
        self.D = self.cfg['hidden_size']
        self.ffn = self.cfg['intermediate_size']
        self.nl = self.cfg['num_hidden_layers']
        self.nh = self.cfg['num_attention_heads']
        self.nkv = self.cfg['num_key_value_heads']
        self.hd = self.cfg['head_dim']
        self.vocab = self.cfg['vocab_size']
        self.W = self.cfg['sliding_window']
        self.eps = self.cfg['rms_norm_eps']
        self.post_eps = self.cfg['post_norm_eps']
        self.qk_scale = self.cfg['qk_scale_factor']
        self.out_mult = self.cfg['output_multiplier']
        self.softcap = self.cfg['final_logit_softcapping']
        self.layer_types = self.cfg['layer_types']
        self.layer_rope_theta = self.cfg['layer_rope_theta']
        self.reset()

    def reset(self):
        self.pos = 0
        self.swa_max_written = -1
        self.swa_k = {}
        self.swa_v = {}
        self.glob_k = {}
        self.glob_v = {}
        for il in range(self.nl):
            if self.layer_types[il] == 'sliding_attention':
                self.swa_k[il] = np.zeros((self.ring_size, self.nkv, self.hd), dtype=np.float32)
                self.swa_v[il] = np.zeros((self.ring_size, self.nkv, self.hd), dtype=np.float32)
            else:
                self.glob_k[il] = np.zeros((self.max_ctx, self.nkv, self.hd), dtype=np.float32)
                self.glob_v[il] = np.zeros((self.max_ctx, self.nkv, self.hd), dtype=np.float32)

    def set_pos(self, new_pos):
        new_pos = int(new_pos)
        if new_pos < 0 or new_pos > self.pos:
            raise ValueError(f'MuseGlimmerRef.set_pos: new_pos={new_pos} outside [0, {self.pos}]')
        if new_pos == 0:
            self.pos = 0
            self.swa_max_written = -1
            return
        if self.swa_max_written >= 0:
            needed_lo = max(0, new_pos - self.W)
            oldest_valid = max(0, self.swa_max_written + 1 - self.ring_size)
            if needed_lo < oldest_valid:
                raise ValueError(
                    f'MuseGlimmerRef.set_pos: rewind to {new_pos} needs SWA slot {needed_lo}, '
                    f'already overwritten past {oldest_valid} (max_written={self.swa_max_written})'
                )
        self.pos = new_pos

    def _fq4_tri(self, prefix):
        return (
            self.weights[prefix + '.weight_packed'],
            self.weights[prefix + '.weight_scale'],
            self.weights[prefix + '.weight_offset'],
        )

    def _linear(self, x, prefix):
        wp, ws, wo = self._fq4_tri(prefix)
        if self.w4a8:
            return fq4_w4a8_linear(x, wp, ws, wo, bf16_round=self.bf16_weights)
        w = dequant_fq4(wp, ws, wo, bf16_round=self.bf16_weights)
        return (x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)

    def embed_raw(self, token_ids):
        """Raw un-normed embedding rows [T, D] fp32 (as read by #515 DFlash-2)."""
        ids = np.asarray(token_ids, dtype=np.int64)
        wp, ws, wo = self._fq4_tri('model.language_model.embed_tokens')
        return dequant_fq4(wp[ids], ws[ids], wo[ids], bf16_round=self.bf16_weights)

    def forward(self, token_ids, tap_layers=DEFAULT_TAP_LAYERS, return_taps=False, pos0=None):
        """Forward T tokens starting at pos0 (default self.pos). Advances self.pos by T."""
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        T = int(ids.shape[0])
        if pos0 is None:
            pos0 = self.pos
        pos0 = int(pos0)
        if pos0 + T > self.max_ctx:
            raise IndexError(f'MuseGlimmerRef: pos0={pos0} + T={T} > max_ctx={self.max_ctx}')
        positions = np.arange(pos0, pos0 + T, dtype=np.int64)

        tap_list = [int(x) for x in tap_layers if 0 <= int(x) < self.nl]
        tap_map = {il: idx for idx, il in enumerate(tap_list)}
        taps_fp16 = np.zeros((T, len(tap_list), self.D), dtype=np.float16) if return_taps else None

        # Embedding: raw lookup + weightless RMSNorm (embed_norm)
        x = weightless_rms_norm(self.embed_raw(ids), eps=self.eps)

        scale_attn = 1.0 / math.sqrt(float(self.hd))
        G = self.nh // self.nkv

        for il in range(self.nl):
            if return_taps and il in tap_map:
                taps_fp16[:, tap_map[il], :] = x.astype(np.float16)

            p = f'model.language_model.layers.{il}'
            inp_sa = x
            attn_inp = centered_rms_norm(x, self.weights[f'{p}.input_layernorm.weight'], eps=self.eps)

            q = self._linear(attn_inp, f'{p}.self_attn.q_proj').reshape(T, self.nh, self.hd)
            k = self._linear(attn_inp, f'{p}.self_attn.k_proj').reshape(T, self.nkv, self.hd)
            v = self._linear(attn_inp, f'{p}.self_attn.v_proj').reshape(T, self.nkv, self.hd)
            gate = self._linear(attn_inp, f'{p}.self_attn.gate_proj')

            # Weightless QK-norm: Q * 3.87, K * 1.0
            q = weightless_rms_norm(q, eps=self.eps) * np.float32(self.qk_scale)
            k = weightless_rms_norm(k, eps=self.eps)

            attn_out = np.empty((T, self.nh, self.hd), dtype=np.float32)
            if self.layer_types[il] == 'sliding_attention':
                theta = self.layer_rope_theta[il]
                q = apply_rope_rotate_half(q, positions, rope_theta=theta)
                k = apply_rope_rotate_half(k, positions, rope_theta=theta)
                k_bf16 = to_bf16_round(k)
                v_bf16 = to_bf16_round(v)
                for tt in range(T):
                    slot = int(positions[tt]) & (self.ring_size - 1)
                    self.swa_k[il][slot] = k_bf16[tt]
                    self.swa_v[il][slot] = v_bf16[tt]
                for tt in range(T):
                    cur_p = int(positions[tt])
                    lo = max(0, cur_p - (self.W - 1))
                    slots = np.arange(lo, cur_p + 1, dtype=np.int64) & (self.ring_size - 1)
                    kc = self.swa_k[il][slots].astype(np.float64)   # [L, nkv, hd]
                    vc = self.swa_v[il][slots].astype(np.float64)
                    for kv in range(self.nkv):
                        qh = q[tt, kv * G:(kv + 1) * G].astype(np.float64)   # [G, hd]
                        sc = (qh @ kc[:, kv, :].T) * scale_attn              # [G, L]
                        sc = sc - sc.max(axis=-1, keepdims=True)
                        pr = np.exp(sc)
                        pr /= pr.sum(axis=-1, keepdims=True)
                        attn_out[tt, kv * G:(kv + 1) * G] = (pr @ vc[:, kv, :]).astype(np.float32)
            else:
                # Global NoPE: NO RoPE, fractional_q4 g=32 KV cache
                if self.kv_q4:
                    kp, ks, ko = quantize_fq4(k, group_size=FQ4_KV_GROUP)
                    k_store = dequant_fq4(kp, ks, ko, group_size=FQ4_KV_GROUP, bf16_round=False)
                    vp, vs, vo = quantize_fq4(v, group_size=FQ4_KV_GROUP)
                    v_store = dequant_fq4(vp, vs, vo, group_size=FQ4_KV_GROUP, bf16_round=False)
                else:
                    k_store, v_store = k, v
                for tt in range(T):
                    cur_p = int(positions[tt])
                    self.glob_k[il][cur_p] = k_store[tt]
                    self.glob_v[il][cur_p] = v_store[tt]
                for tt in range(T):
                    cur_p = int(positions[tt])
                    kc = self.glob_k[il][:cur_p + 1].astype(np.float64)
                    vc = self.glob_v[il][:cur_p + 1].astype(np.float64)
                    for kv in range(self.nkv):
                        qh = q[tt, kv * G:(kv + 1) * G].astype(np.float64)
                        sc = (qh @ kc[:, kv, :].T) * scale_attn
                        sc = sc - sc.max(axis=-1, keepdims=True)
                        pr = np.exp(sc)
                        pr /= pr.sum(axis=-1, keepdims=True)
                        attn_out[tt, kv * G:(kv + 1) * G] = (pr @ vc[:, kv, :]).astype(np.float32)

            gated = attn_out.reshape(T, self.nh * self.hd) * sigmoid(gate)
            o_out = self._linear(gated, f'{p}.self_attn.o_proj')
            ffn_inp = inp_sa + centered_rms_norm(o_out, self.weights[f'{p}.post_attention_layernorm.weight'], eps=self.post_eps)

            ffn_norm = centered_rms_norm(ffn_inp, self.weights[f'{p}.pre_feedforward_layernorm.weight'], eps=self.eps)
            mlp_gate = self._linear(ffn_norm, f'{p}.mlp.gate_proj')
            mlp_up = self._linear(ffn_norm, f'{p}.mlp.up_proj')
            swiglu = silu(mlp_gate) * mlp_up
            down_out = self._linear(swiglu, f'{p}.mlp.down_proj')
            x = ffn_inp + centered_rms_norm(down_out, self.weights[f'{p}.post_feedforward_layernorm.weight'], eps=self.post_eps)

        # Final norm: standard RMSNorm (* w, NO + 1.0)
        final_norm = standard_rms_norm(x, self.weights['model.language_model.norm.weight'], eps=self.eps)
        raw_logits = self._linear(final_norm, 'lm_head')
        logits = apply_logit_softcap(raw_logits, self.out_mult, self.softcap)

        self.pos = pos0 + T
        self.swa_max_written = max(self.swa_max_written, pos0 + T - 1)
        if return_taps:
            return logits, taps_fp16
        return logits


def streaming_forward_dir(model_dir, token_ids, num_layers=None, tap_layers=DEFAULT_TAP_LAYERS,
                          return_taps=False, w4a8=True, kv_q4=True, bf16_weights=False, compute_logits=True):
    """Low-RAM layer-by-layer CPU oracle directly reading Shards 1-3 of a Muse-Glimmer directory.

    Skips Shard 4 (vision encoder) completely and holds only one layer's dequantized matrix at a time.
    """
    import torch
    from safetensors import safe_open

    cfg = parse_muse_glimmer_config(model_dir)
    nl = cfg['num_hidden_layers'] if num_layers is None else int(num_layers)
    idx_path = os.path.join(model_dir, 'model.safetensors.index.json')
    with open(idx_path, encoding='utf-8') as f:
        wmap = json.load(f)['weight_map']

    ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    T = int(ids.shape[0])
    positions = np.arange(0, T, dtype=np.int64)
    D, nh, nkv, hd = cfg['hidden_size'], cfg['num_attention_heads'], cfg['num_key_value_heads'], cfg['head_dim']
    W, eps, post_eps = cfg['sliding_window'], cfg['rms_norm_eps'], cfg['post_norm_eps']
    scale_attn = 1.0 / math.sqrt(float(hd))
    G = nh // nkv

    tap_list = [int(x) for x in tap_layers if 0 <= int(x) < nl]
    tap_map = {il: idx for idx, il in enumerate(tap_list)}
    taps_fp16 = np.zeros((T, len(tap_list), D), dtype=np.float16) if return_taps else None

    with contextlib.ExitStack() as stack:
        readers = {}

        def get_np(name, as_f32=False):
            shard = wmap[name]
            if shard not in readers:
                readers[shard] = stack.enter_context(
                    safe_open(os.path.join(model_dir, shard), framework='pt', device='cpu')
                )
            t = readers[shard].get_tensor(name)
            if as_f32:
                return t.float().numpy()
            return t.numpy()

        def lin_t(x_in, prefix):
            wp = get_np(prefix + '.weight_packed')
            ws = get_np(prefix + '.weight_scale')
            wo = get_np(prefix + '.weight_offset')
            if w4a8:
                qa, sc, _ = quantize_act_rtne_i8(x_in)
                xq = torch.from_numpy(qa.astype(np.float32) * sc[:, None])
            else:
                xq = torch.from_numpy(x_in.astype(np.float32))
            # Chunked matrix multiply in torch float32 to keep peak host RAM small
            N = wp.shape[0]
            out = np.empty((T, N), dtype=np.float32)
            step = 4096
            for r0 in range(0, N, step):
                r1 = min(N, r0 + step)
                w_chunk = dequant_fq4(wp[r0:r1], ws[r0:r1], wo[r0:r1], bf16_round=bf16_weights)
                out[:, r0:r1] = (xq @ torch.from_numpy(w_chunk).T).numpy()
            return out

        # Embedding lookup (only requested token rows)
        ep_s = wmap['model.language_model.embed_tokens.weight_packed']
        if ep_s not in readers:
            readers[ep_s] = stack.enter_context(safe_open(os.path.join(model_dir, ep_s), framework='pt', device='cpu'))
        emb_p = readers[ep_s].get_slice('model.language_model.embed_tokens.weight_packed')
        emb_sc_s = wmap['model.language_model.embed_tokens.weight_scale']
        if emb_sc_s not in readers:
            readers[emb_sc_s] = stack.enter_context(safe_open(os.path.join(model_dir, emb_sc_s), framework='pt', device='cpu'))
        emb_s = readers[emb_sc_s].get_slice('model.language_model.embed_tokens.weight_scale')
        emb_of_s = wmap['model.language_model.embed_tokens.weight_offset']
        if emb_of_s not in readers:
            readers[emb_of_s] = stack.enter_context(safe_open(os.path.join(model_dir, emb_of_s), framework='pt', device='cpu'))
        emb_o = readers[emb_of_s].get_slice('model.language_model.embed_tokens.weight_offset')

        raw_rows = np.empty((T, D), dtype=np.float32)
        for tt, tid in enumerate(ids.tolist()):
            p_r = emb_p[tid:tid + 1].numpy()
            s_r = emb_s[tid:tid + 1].numpy()
            o_r = emb_o[tid:tid + 1].numpy()
            raw_rows[tt] = dequant_fq4(p_r, s_r, o_r, bf16_round=bf16_weights)[0]
        x = weightless_rms_norm(raw_rows, eps=eps)

        for il in range(nl):
            if return_taps and il in tap_map:
                taps_fp16[:, tap_map[il], :] = x.astype(np.float16)

            p = f'model.language_model.layers.{il}'
            inp_sa = x
            attn_inp = centered_rms_norm(x, get_np(f'{p}.input_layernorm.weight', as_f32=True), eps=eps)
            q = lin_t(attn_inp, f'{p}.self_attn.q_proj').reshape(T, nh, hd)
            k = lin_t(attn_inp, f'{p}.self_attn.k_proj').reshape(T, nkv, hd)
            v = lin_t(attn_inp, f'{p}.self_attn.v_proj').reshape(T, nkv, hd)
            gate = lin_t(attn_inp, f'{p}.self_attn.gate_proj')

            q = weightless_rms_norm(q, eps=eps) * np.float32(cfg['qk_scale_factor'])
            k = weightless_rms_norm(k, eps=eps)

            is_swa = (cfg['layer_types'][il] == 'sliding_attention')
            if is_swa:
                theta = cfg['layer_rope_theta'][il]
                q = apply_rope_rotate_half(q, positions, rope_theta=theta)
                k = apply_rope_rotate_half(k, positions, rope_theta=theta)
                k_c = to_bf16_round(k).astype(np.float64)
                v_c = to_bf16_round(v).astype(np.float64)
            else:
                if kv_q4:
                    kp, ks, ko = quantize_fq4(k, group_size=FQ4_KV_GROUP)
                    k_c = dequant_fq4(kp, ks, ko, group_size=FQ4_KV_GROUP, bf16_round=False).astype(np.float64)
                    vp, vs, vo = quantize_fq4(v, group_size=FQ4_KV_GROUP)
                    v_c = dequant_fq4(vp, vs, vo, group_size=FQ4_KV_GROUP, bf16_round=False).astype(np.float64)
                else:
                    k_c, v_c = k.astype(np.float64), v.astype(np.float64)

            attn_out = np.empty((T, nh, hd), dtype=np.float32)
            for tt in range(T):
                lo = max(0, tt - (W - 1)) if is_swa else 0
                for kv in range(nkv):
                    qh = q[tt, kv * G:(kv + 1) * G].astype(np.float64)
                    sc = (qh @ k_c[lo:tt + 1, kv, :].T) * scale_attn
                    sc = sc - sc.max(axis=-1, keepdims=True)
                    pr = np.exp(sc)
                    pr /= pr.sum(axis=-1, keepdims=True)
                    attn_out[tt, kv * G:(kv + 1) * G] = (pr @ v_c[lo:tt + 1, kv, :]).astype(np.float32)

            gated = attn_out.reshape(T, nh * hd) * sigmoid(gate)
            o_out = lin_t(gated, f'{p}.self_attn.o_proj')
            ffn_inp = inp_sa + centered_rms_norm(o_out, get_np(f'{p}.post_attention_layernorm.weight', as_f32=True), eps=post_eps)
            ffn_norm = centered_rms_norm(ffn_inp, get_np(f'{p}.pre_feedforward_layernorm.weight', as_f32=True), eps=eps)
            mg = lin_t(ffn_norm, f'{p}.mlp.gate_proj')
            mu = lin_t(ffn_norm, f'{p}.mlp.up_proj')
            down_out = lin_t(silu(mg) * mu, f'{p}.mlp.down_proj')
            x = ffn_inp + centered_rms_norm(down_out, get_np(f'{p}.post_feedforward_layernorm.weight', as_f32=True), eps=post_eps)

        if not compute_logits:
            return (x, taps_fp16) if return_taps else x

        final_norm = standard_rms_norm(x, get_np('model.language_model.norm.weight', as_f32=True), eps=eps)
        raw_logits = lin_t(final_norm, 'lm_head')
        logits = apply_logit_softcap(raw_logits, cfg['output_multiplier'], cfg['final_logit_softcapping'])
        return (logits, taps_fp16) if return_taps else logits
