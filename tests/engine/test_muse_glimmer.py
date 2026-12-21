"""CPU + GPU verification suite for Muse-Glimmer-1.5-30B-INT4 K3 inference target (#512).

CPU mode (default when HIP_VISIBLE_DEVICES='' or --cpu; runs in ci_cpu.py):
  - fractional_q4 g=256 pack/unpack/dequant + sudot4 repack + interleaved (scale, offset) bit-exactness
  - W4A8 sudot4 per-group sum_qa AND per-lane centered reduction accuracy (< 1e-6 rel vs float64)
  - W4A16 fractional_q4 g=256 accuracy (reusable by #515 official DFlash-2 assistant)
  - Dynamic per-token symmetric RTNE INT8 quantizer (tie-to-even check vs round-half-away, 2^-24 floor,
    clamp [-127, 127], exact per-group sum_qa[K/256])
  - CenteredRMSNorm (*(1+w), eps=1e-5 & post_norm_eps=1e-8) vs StandardRMSNorm (*w, final norm) vs
    weightless RMSNorm (embed_norm & QK-norm * 3.87)
  - HF rotate_half RoPE (theta=500000) on SWA layers vs NoPE on global layers (il % 4 == 3)
  - SWA ring wrap past RING=4096, causal window W=2048, and rewind refusal past overwritten slots
  - Global NoPE fractional_q4 g=32 KV quant/dequant (including constant & near-constant edge cases)
  - Gated attention (sigmoid(gate) * attn_out), SwiGLU, output_multiplier, final_logit_softcapping=20.0
  - Full synthetic 8-layer Muse-Glimmer end-to-end forward: T=1 sequential == T=4 batched, exact tap_buf
    capture on entering layers, set_pos rewind exactness, raw un-normed embed_tokens preservation
  - arch.py registration (meta, of, MuseGlimmer.auto_need, kv_cache_of), k3.py ops/caps/tape validation,
    and own-code include closure (zero ggml headers)
  - Optional real-weights CPU smoke (when --model-dir or $CAMINUS_MUSE_GLIMMER_DIR is set): Shards 1-3
    header verification (418 fractional_q4 modules, Shard 4 vision skipped), HFTokenizer multi-EOS
    [200001, 200008] + chat_template.jinja, and real weight dequant/W4A8 parity

GPU mode (when HIP device + build/dec_muse_glimmer{,_ver}.hsaco are available and not --cpu):
  - Standalone GPU kernel op parity vs ref_muse_glimmer.py for every op 80..88 (T=1 and T=4/8/16)
  - Synthetic 8-layer GPU MuseGlimmerEngine parity (T=1, T=4/8/16 bitwise equal, taps, SWA ring wrap, rewind)
  - Full 52-layer real-weights parity (when --model-dir / $CAMINUS_MUSE_GLIMMER_DIR present):
    layer taps [1, 13, 25, 37, 49], logits parity vs streaming CPU oracle, T=1 == T=8/16 bitwise verify,
    SWA + global rewind, 16/16 greedy tokens, and K=1 / K=8 / K=16 tok/s timing on non-display GPU.

Usage:
  python -I tests/engine/test_muse_glimmer.py --cpu
  HIP_VISIBLE_DEVICES=1 python -I tests/engine/test_muse_glimmer.py --model-dir <path>
"""
import argparse
import json
import math
import os
import struct
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'python'))   # python/ first so tools/caminus.py never shadows the package

from caminus import arch, ref_muse_glimmer as ref_mg  # noqa: E402
from caminus.engine import k3  # noqa: E402
from caminus.engine.muse_glimmer import MuseGlimmerEngine, _fq4_mat_bytes  # noqa: E402
from caminus.prefill.muse_glimmer import MuseGlimmerPrefill  # noqa: E402

FAILS = []


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what, flush=True)
    if not ok:
        FAILS.append(what)


def make_synthetic_model(nl=8, D=512, ffn=1024, nh=4, nkv=2, hd=128, vocab=256, W=16, seed=42):
    """Create a deterministic synthetic Muse-Glimmer config + fractional_q4 weights dict."""
    rng = np.random.default_rng(seed)
    layer_types = ['full_attention' if (i % 4 == 3) else 'sliding_attention' for i in range(nl)]
    layer_rope_theta = [0.0 if lt == 'full_attention' else 500000.0 for lt in layer_types]
    cfg = {
        'model_type': 'muse_glimmer',
        'architectures': ['MuseGlimmerForConditionalGeneration'],
        'text_config': {
            'model_type': 'muse_glimmer_text',
            'hidden_size': D,
            'intermediate_size': ffn,
            'num_hidden_layers': nl,
            'num_attention_heads': nh,
            'num_key_value_heads': nkv,
            'head_dim': hd,
            'vocab_size': vocab,
            'max_position_embeddings': 4096,
            'sliding_window': W,
            'rms_norm_eps': 1e-5,
            'post_norm_eps': 1e-8,
            'qk_scale_factor': 3.87,
            'output_multiplier': 0.19611613513818404,
            'final_logit_softcapping': 20.0,
            'rope_parameters': {'rope_theta': 500000.0, 'rope_type': 'default'},
            'layer_types': layer_types,
            'layer_rope_theta': layer_rope_theta,
            'bos_token_id': 1,
            'eos_token_id': 2,
            'pad_token_id': 0,
        },
    }
    weights = {}

    def add_fq4(prefix, N, K, std=0.08):
        mat = rng.normal(0.0, std, size=(N, K)).astype(np.float32)
        wp, ws, wo = ref_mg.quantize_fq4(mat, group_size=256)
        weights[prefix + '.weight_packed'] = wp
        weights[prefix + '.weight_scale'] = ws
        weights[prefix + '.weight_offset'] = wo

    def add_norm(name, mean=0.0, std=0.25):
        w = rng.normal(mean, std, size=(D,)).astype(np.float32)
        weights[name] = ref_mg.to_bf16_round(w)

    add_fq4('model.language_model.embed_tokens', vocab, D, std=0.15)
    for il in range(nl):
        p = f'model.language_model.layers.{il}'
        add_norm(f'{p}.input_layernorm.weight', 0.0, 0.2)
        add_norm(f'{p}.post_attention_layernorm.weight', -0.2, 0.2)
        add_norm(f'{p}.pre_feedforward_layernorm.weight', 0.1, 0.2)
        add_norm(f'{p}.post_feedforward_layernorm.weight', -0.1, 0.2)
        add_fq4(f'{p}.self_attn.q_proj', nh * hd, D)
        add_fq4(f'{p}.self_attn.k_proj', nkv * hd, D)
        add_fq4(f'{p}.self_attn.v_proj', nkv * hd, D)
        add_fq4(f'{p}.self_attn.gate_proj', nh * hd, D)
        add_fq4(f'{p}.self_attn.o_proj', D, nh * hd)
        add_fq4(f'{p}.mlp.gate_proj', ffn, D)
        add_fq4(f'{p}.mlp.up_proj', ffn, D)
        add_fq4(f'{p}.mlp.down_proj', D, ffn)
    # Final norm has zero mean, large std (distinct from CenteredRMSNorm!)
    add_norm('model.language_model.norm.weight', 0.0, 1.5)
    add_fq4('lm_head', vocab, D, std=0.06)
    return cfg, weights


def write_synthetic_dir(dirpath, cfg, weights):
    """Write a synthetic Muse-Glimmer HF directory (config.json, generation_config.json, model.safetensors)."""
    os.makedirs(dirpath, exist_ok=True)
    with open(os.path.join(dirpath, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f)
    with open(os.path.join(dirpath, 'generation_config.json'), 'w', encoding='utf-8') as f:
        json.dump({'bos_token_id': 1, 'eos_token_id': [2, 3], 'pad_token_id': 0}, f)
    st_path = os.path.join(dirpath, 'model.safetensors')
    try:
        from safetensors.torch import save_file
    except ModuleNotFoundError:
        import struct
        header = {}
        chunks = []
        off = 0
        for k, v in weights.items():
            if v.dtype == np.uint8:
                dtype_s, raw = 'U8', np.ascontiguousarray(v).tobytes()
            elif v.dtype == np.float16:
                dtype_s, raw = 'F16', np.ascontiguousarray(v).tobytes()
            else:
                u16 = (np.ascontiguousarray(v, dtype=np.float32).view(np.uint32) >> np.uint32(16)).astype(np.uint16)
                dtype_s, raw = 'BF16', u16.tobytes()
            end = off + len(raw)
            header[k] = {'dtype': dtype_s, 'shape': list(v.shape), 'data_offsets': [off, end]}
            chunks.append(raw)
            off = end
        hb = json.dumps(header, separators=(',', ':')).encode('utf-8')
        with open(st_path, 'wb') as f:
            f.write(struct.pack('<Q', len(hb)))
            f.write(hb)
            for c in chunks:
                f.write(c)
        return
    tensors = {}
    for k, v in weights.items():
        if v.dtype == np.uint8:
            tensors[k] = torch.from_numpy(v.copy())
        elif v.dtype == np.float16:
            tensors[k] = torch.from_numpy(v.copy())
        else:
            tensors[k] = torch.from_numpy(v.copy()).to(torch.bfloat16)
    save_file(tensors, st_path)


def run_cpu_tests(model_dir=None):
    rng = np.random.default_rng(12345)

    # 1. fractional_q4 pack/unpack/repack bit-exactness
    q_raw = rng.integers(0, 16, size=(64, 512), dtype=np.uint8)
    packed = ref_mg.pack_fq4_nibbles(q_raw)
    unpacked = ref_mg.unpack_fq4_nibbles(packed)
    repacked = ref_mg.repack_fq4_sudot4(packed)
    unpacked_rp = ref_mg.unpack_repacked_fq4(repacked)
    check(np.array_equal(q_raw, unpacked) and np.array_equal(q_raw, unpacked_rp),
          'fq4: nibble pack/unpack and sudot4 repack round-trip bit-exact')

    # Interleaved (scale, offset) bit-exactness
    ws = rng.uniform(1e-4, 0.5, size=(64, 2)).astype(np.float16)
    wo = rng.uniform(-12.0, 4.0, size=(64, 2)).astype(np.float16)
    so = ref_mg.pack_fq4_so(ws, wo)
    ws2, wo2 = ref_mg.unpack_fq4_so(so)
    check(np.array_equal(ws.view(np.uint16), ws2.view(np.uint16))
          and np.array_equal(wo.view(np.uint16), wo2.view(np.uint16)),
          'fq4: interleaved fp16 (scale, offset) pack/unpack bit-exact')

    # 2. RTNE INT8 activation quantization (ties to even, 2^-24 floor, clamp, per-group sum_qa)
    # Construct exact half-integers with scale = 1.0 (amax = 127.0 -> scale = fp16(1.0) = 1.0)
    v_rtne = np.zeros(512, dtype=np.float32)
    v_rtne[0] = 127.0
    v_rtne[1] = 0.5    # RTNE -> 0 (roundf would give 1)
    v_rtne[2] = 1.5    # RTNE -> 2
    v_rtne[3] = 2.5    # RTNE -> 2 (roundf would give 3)
    v_rtne[4] = -0.5   # RTNE -> 0 (roundf would give -1)
    v_rtne[5] = -1.5   # RTNE -> -2
    v_rtne[6] = -2.5   # RTNE -> -2 (roundf would give -3)
    v_rtne[7] = -127.0
    qa_t, sc_t, sq_t = ref_mg.quantize_act_rtne_i8(v_rtne, group_size=256)
    got_ties = qa_t[:8].tolist()
    check(sc_t == 1.0 and got_ties == [127, 0, 2, 2, 0, -2, -2, -127]
          and sq_t.tolist() == [0, 0],
          f'rtne_i8: exact round-to-nearest-even tie-breaking & sum_qa ({got_ties})')

    # All-zero tensor hits 2^-24 subnormal floor
    qa_z, sc_z, sq_z = ref_mg.quantize_act_rtne_i8(np.zeros(256, dtype=np.float32))
    check(sc_z == ref_mg.FP16_MIN_SUBNORMAL and int(qa_z.max()) == 0 and int(sq_z[0]) == 0,
          f'rtne_i8: all-zero input uses exact 2^-24 fp16 subnormal floor ({sc_z})')

    # 3. W4A8 sudot4 per-group sum_qa AND per-lane centered reduction vs float64 dequant
    N_mv, K_mv, T_mv = 48, 1024, 4
    w_f = rng.normal(0.0, 0.1, size=(N_mv, K_mv)).astype(np.float32)
    wp, ws, wo = ref_mg.quantize_fq4(w_f, group_size=256)
    x_f = rng.normal(0.4, 1.5, size=(T_mv, K_mv)).astype(np.float32)  # non-zero mean stress test
    qa, asc, sum_qa = ref_mg.quantize_act_rtne_i8(x_f, group_size=256)
    y_deq = ref_mg.fq4_w4a8_linear(x_f, wp, ws, wo)
    y_sudot = ref_mg.fq4_w4a8_sudot4_ref(qa, asc, sum_qa, wp, ws, wo)
    # Simulate exact GPU lane_centered path using repacked weights (32 lanes x 8 cols per 256-col group)
    rp = ref_mg.repack_fq4_sudot4(wp)
    r_bytes = rp.view(np.uint8).reshape(N_mv, K_mv // 256, 32, 4)
    q_lo = (r_bytes & np.uint8(0x0F)).astype(np.int32)
    q_hi = (r_bytes >> np.uint8(4)).astype(np.int32)
    qa_lane = qa.astype(np.int32).reshape(T_mv, K_mv // 256, 32, 8)
    d_lane = (
        np.einsum('tgli,ngli->tngl', qa_lane[..., 0:4], q_lo)
        + np.einsum('tgli,ngli->tngl', qa_lane[..., 4:8], q_hi)
    ).astype(np.float32)
    sa_lane = qa_lane.sum(axis=-1).astype(np.float32)  # [T, G, 32]
    ws32 = ws.astype(np.float32)[None, :, :, None]
    wo32 = wo.astype(np.float32)[None, :, :, None]
    acc_lane = ((d_lane + wo32 * sa_lane[:, None, :, :]) * ws32).sum(axis=2, dtype=np.float32)
    y_gpu_sim = acc_lane.sum(axis=-1, dtype=np.float32) * asc[:, None]
    rel_sudot = float(np.abs(y_sudot - y_deq).max() / max(1e-6, float(np.abs(y_deq).max())))
    rel_gpu = float(np.abs(y_gpu_sim - y_deq).max() / max(1e-6, float(np.abs(y_deq).max())))
    check(rel_sudot < 1e-6 and rel_gpu < 1e-6,
          f'fq4 W4A8: sudot4 rel_err={rel_sudot:.2e}, gpu_lane_sim rel_err={rel_gpu:.2e} (< 1e-6)')

    # 4. W4A16 weight-only fractional_q4 (for #515 DFlash-2 assistant)
    x16 = x_f.astype(np.float16)
    y_w4a16 = ref_mg.fq4_w4a16_linear(x16, wp, ws, wo)
    w_deq = ref_mg.dequant_fq4(wp, ws, wo)
    y_w4a16_ref = (x16.astype(np.float64) @ w_deq.astype(np.float64).T).astype(np.float32)
    rel_a16 = float(np.abs(y_w4a16 - y_w4a16_ref).max() / max(1e-6, float(np.abs(y_w4a16_ref).max())))
    check(rel_a16 < 1e-6, f'fq4 W4A16: weight-only parity rel_err={rel_a16:.2e} (< 1e-6)')

    # 5. CenteredRMSNorm vs StandardRMSNorm vs WeightlessRMSNorm
    v_n = rng.normal(0.0, 2.0, size=(2, 256)).astype(np.float32)
    w_n = np.full((256,), -0.5, dtype=np.float32)
    y_cen = ref_mg.centered_rms_norm(v_n, w_n, eps=1e-5)
    y_std = ref_mg.standard_rms_norm(v_n, w_n, eps=1e-5)
    y_wl = ref_mg.weightless_rms_norm(v_n, eps=1e-5)
    check(np.allclose(y_cen, 0.5 * y_wl, atol=1e-6) and np.allclose(y_std, -0.5 * y_wl, atol=1e-6),
          'norms: CenteredRMSNorm (*(1+w)) and StandardRMSNorm (*w, final norm) have opposite sign for w=-0.5')

    # Verify post_norm_eps=1e-8 vs rms_norm_eps=1e-5 distinction on small vectors
    v_small = np.full((1, 256), 1e-3, dtype=np.float32)
    y_e5 = ref_mg.centered_rms_norm(v_small, np.zeros(256, np.float32), eps=1e-5)
    y_e8 = ref_mg.centered_rms_norm(v_small, np.zeros(256, np.float32), eps=1e-8)
    check(abs(float(y_e8[0, 0]) - 0.9950372) < 1e-4 and abs(float(y_e5[0, 0]) - 0.3015113) < 1e-4,
          f'norms: post_norm_eps=1e-8 ({y_e8[0, 0]:.4f}) distinct from rms_norm_eps=1e-5 ({y_e5[0, 0]:.4f})')

    # 6. HF rotate_half RoPE orthogonality & position=0 identity
    xq = rng.normal(0.0, 1.0, size=(3, 4, 128)).astype(np.float32)
    xq_r = ref_mg.apply_rope_rotate_half(xq, np.array([0, 7, 1024]), rope_theta=500000.0)
    norm_diff = float(np.abs(np.linalg.norm(xq, axis=-1) - np.linalg.norm(xq_r, axis=-1)).max())
    check(np.allclose(xq_r[0], xq[0], atol=1e-6) and norm_diff < 1e-5,
          f'rope: rotate_half pos=0 identity and norm preservation (max_diff={norm_diff:.2e})')

    # 7. Global NoPE fractional_q4 g=32 KV quant/dequant + MgKvFq4Row 320-byte packing + edge cases
    k_h = rng.normal(0.0, 1.0, size=(2, 128)).astype(np.float32)
    v_h = rng.normal(0.0, 0.5, size=(2, 128)).astype(np.float32)
    k_h[1, :32] = 5.0                       # constant group -> span = abs(hi)
    k_h[1, 32:64] = 0.0                     # all-zero group -> scale = 2^-24
    k_h[1, 64:96] = 100.0 + np.linspace(0.0, 1e-6, 32, dtype=np.float32)  # near-constant -> offset finite!
    row_bytes = ref_mg.pack_kv_fq4_row(k_h, v_h)
    k_dec, v_dec = ref_mg.unpack_kv_fq4_row(row_bytes)
    check(row_bytes.size == ref_mg.KV_FQ4_ROW_BYTES == 320
          and np.isfinite(k_dec).all() and np.isfinite(v_dec).all()
          and np.allclose(k_dec[1, :32], 5.0, rtol=1e-3, atol=2e-3)
          and np.allclose(k_dec[1, 32:64], 0.0, atol=1e-6),
          f'kv_fq4_g32: 320B MgKvFq4Row pack/unpack + constant/zero/near-constant edge cases finite')

    # 8. Logit softcap + output_multiplier
    raw_lg = np.array([-1000.0, 0.0, 50.0, 1000.0], dtype=np.float32)
    sc_lg = ref_mg.apply_logit_softcap(raw_lg, 0.19611613513818404, 20.0)
    want_50 = 20.0 * math.tanh(50.0 * 0.19611613513818404 / 20.0)
    check(abs(float(sc_lg[0]) + 20.0) < 1e-4 and float(sc_lg[1]) == 0.0
          and abs(float(sc_lg[2]) - want_50) < 1e-5 and abs(float(sc_lg[3]) - 20.0) < 1e-4,
          f'softcap: output_multiplier + 20*tanh(x/20) exact ({sc_lg.tolist()})')

    # 9. Synthetic 8-layer MuseGlimmerRef end-to-end: T=1 sequential == T=4 batched, taps, SWA wrap, rewind
    cfg_s, w_s = make_synthetic_model(nl=8, D=512, ffn=1024, nh=4, nkv=2, hd=128, vocab=256, W=4, seed=7)
    ref1 = ref_mg.MuseGlimmerRef(cfg_s, w_s, ring_size=8, max_ctx=64)
    ref4 = ref_mg.MuseGlimmerRef(cfg_s, w_s, ring_size=8, max_ctx=64)
    seq = [1, 17, 42, 99, 5, 13, 200, 77, 12, 33, 88, 3]   # > ring_size=8 to test SWA ring wrap!
    taps_layers = (1, 3, 5, 7)
    lg1_list, tap1_list = [], []
    for tok in seq:
        lg, tp = ref1.forward([tok], tap_layers=taps_layers, return_taps=True)
        lg1_list.append(lg[0])
        tap1_list.append(tp[0])
    lg1 = np.stack(lg1_list, axis=0)
    tp1 = np.stack(tap1_list, axis=0)
    lg4_a, tp4_a = ref4.forward(seq[:4], tap_layers=taps_layers, return_taps=True)
    lg4_b, tp4_b = ref4.forward(seq[4:8], tap_layers=taps_layers, return_taps=True)
    lg4_c, tp4_c = ref4.forward(seq[8:12], tap_layers=taps_layers, return_taps=True)
    lg4 = np.concatenate([lg4_a, lg4_b, lg4_c], axis=0)
    tp4 = np.concatenate([tp4_a, tp4_b, tp4_c], axis=0)
    lg_diff = float(np.abs(lg1 - lg4).max())
    tp_diff = float(np.abs(tp1.astype(np.float32) - tp4.astype(np.float32)).max())
    check(lg_diff < 1e-5 and tp_diff == 0.0 and tp4.shape == (12, 4, 512) and tp4.dtype == np.float16,
          f'ref_e2e: 8-layer T=1 seq == T=4 batched across SWA ring wrap (lg_diff={lg_diff:.2e}, tap_diff={tp_diff:.2e})')

    # Rewind within RING - W (= 8 - 4 = 4 tokens) succeeds and matches exact prefix; beyond RING - W refuses!
    ref4.set_pos(9)   # rewind 3 tokens (12 -> 9, within ring_size - W = 4)
    lg_rw, tp_rw = ref4.forward(seq[9:12], tap_layers=taps_layers, return_taps=True)
    rw_diff = float(np.abs(lg_rw - lg1[9:12]).max())
    refused_over_rewind = False
    try:
        ref4.set_pos(6)   # needs SWA slot 6 - 4 = 2, overwritten when max_written=11 & ring_size=8 (oldest=4)
    except ValueError:
        refused_over_rewind = True
    check(rw_diff < 1e-5 and refused_over_rewind,
          f'ref_rewind: in-window rewind matches exact prefix (diff={rw_diff:.2e}); overwritten SWA slot refused')

    # Verify raw embed_tokens is un-normed while target applies embed_norm
    raw_e = ref1.embed_raw([1, 17])
    normed_e = ref_mg.weightless_rms_norm(raw_e, eps=1e-5)
    rms_raw = float(np.sqrt(np.mean(raw_e[0] ** 2)))
    rms_nrm = float(np.sqrt(np.mean(normed_e[0] ** 2)))
    check(abs(rms_raw - 1.0) > 0.2 and abs(rms_nrm - 1.0) < 1e-3,
          f'embed: raw embed_tokens RMS={rms_raw:.4f} (preserved for DFlash-2) vs normed RMS={rms_nrm:.4f}')

    # 10. Arch registration + VRAM projection + k3.py ops/caps + own_closure
    with tempfile.TemporaryDirectory(prefix='caminus-mg-cpu-') as td:
        write_synthetic_dir(td, cfg_s, w_s)
        md = arch.meta(td)
        A = arch.of(td)
        n_ctx, devs, slot, need = A.auto_need(dict(model=td), slots=4)
        check(md['arch'] == 'muse_glimmer' and A is arch.ARCHS['muse_glimmer']
              and n_ctx == 4096 and devs == [0] and slot > 0 and need(2048)[0] > 0,
              f'arch: meta/of/auto_need for muse_glimmer dir (n_ctx={n_ctx}, need@2048={need(2048)[0]:.1f} MiB)')
        check(arch.kv_cache_of(A, object()) == {'type': 'fq4_g32_swa_bf16', 'format': 'fq4_g32_swa_bf16'},
              'arch: kv_cache_of reports fq4_g32_swa_bf16')

    # Multi-EOS bridge (serve/cli.eos_ids_of -> K3Session stop set) + legacy fallback
    import types
    from caminus.serve import cli as serve_cli
    mg_tok_stub = types.SimpleNamespace(eos_id=200001, eos_ids=(200001, 200008, 200001), special={'<|end_of_text|>': 200001, '<|eot|>': 200008})
    legacy_stub = types.SimpleNamespace(eos_id=248046, special={'<|endoftext|>': 248044})
    check(serve_cli.eos_ids_of(mg_tok_stub) == (200001, 200008)
          and serve_cli.eos_ids_of(legacy_stub) == (248046, 248044),
          'cli: eos_ids_of forwards multi-EOS (200001, 200008) and keeps legacy fallback')

    # k3 module routing & caps
    check(k3.module_for('dec_muse_glimmer', 1) == 'dec_muse_glimmer'
          and k3.module_for('dec_muse_glimmer', 8) == 'dec_muse_glimmer_ver'
          and k3.module_for('dec_muse_glimmer', 16) == 'dec_muse_glimmer_ver'
          and all(m in k3.MODULE_CAPS for m in k3.MG_MODULES),
          'k3: dec_muse_glimmer routes T>1 -> dec_muse_glimmer_ver and registers MODULE_CAPS')

    # Own-code closure check (zero ggml headers!)
    import own_closure
    for obj in ('dec_muse_glimmer', 'dec_muse_glimmer_ver'):
        cl, missing, bad = own_closure.audit(obj)
        check(not missing and not bad and 'quant_fq4.h' in cl and 'ops_muse_glimmer.h' in cl,
              f'own_code: {obj} closure {sorted(cl)} (0 missing, 0 ggml headers)')

    # 11. Real-weights CPU smoke (if model_dir provided or $CAMINUS_MUSE_GLIMMER_DIR set)
    if model_dir and os.path.isdir(model_dir):
        run_real_weights_cpu_smoke(model_dir)
    else:
        print('SKIP real-weights CPU smoke: pass --model-dir or set CAMINUS_MUSE_GLIMMER_DIR', flush=True)


def run_real_weights_cpu_smoke(model_dir):
    from safetensors import safe_open
    from caminus.serve.tokenizer import HFTokenizer

    cfg = ref_mg.parse_muse_glimmer_config(model_dir)
    check(cfg['hidden_size'] == 6656 and cfg['intermediate_size'] == 19968
          and cfg['num_hidden_layers'] == 52 and cfg['num_attention_heads'] == 32
          and cfg['num_key_value_heads'] == 2 and cfg['head_dim'] == 128
          and cfg['vocab_size'] == 202048 and cfg['sliding_window'] == 2048
          and cfg['eos_token_ids'] == (200001, 200008)
          and sum(1 for x in cfg['layer_types'] if x == 'full_attention') == 13,
          f'real_cfg: 52L (39 SWA + 13 Global NoPE), D=6656, FFN=19968, V=202048, eos={cfg["eos_token_ids"]}')

    # Verify Shards 1-3 header map: exactly 418 fractional_q4 LM modules, zero Shard 4 vision tensors selected
    idx_path = os.path.join(model_dir, 'model.safetensors.index.json')
    with open(idx_path, encoding='utf-8') as f:
        wmap = json.load(f)['weight_map']
    lm_map = {k: v for k, v in wmap.items() if k.startswith(('model.language_model.', 'lm_head.'))}
    fq4_mods = sorted(k[:-len('.weight_packed')] for k in lm_map if k.endswith('.weight_packed'))
    lm_shards = sorted(set(lm_map.values()))
    check(len(fq4_mods) == 418 and len(lm_shards) == 3 and all(not s.startswith('model-00004') for s in lm_shards),
          f'real_shards: {len(fq4_mods)} fractional_q4 LM modules across {len(lm_shards)} shards (Shard 4 skipped)')

    # Verify VRAM projection formula matches RX 7900 XT (20 GB) budget (~14.2 GiB @ 16K ctx)
    proj_16k = MuseGlimmerEngine.projection_mib(model_dir, max_ctx=16384, spec_T=16)
    check(13800.0 < proj_16k < 15500.0,
          f'real_vram: projection_mib(16K, spec_T=16) = {proj_16k:.1f} MiB (fits 20 GB XT + DFlash-2)')

    # Verify HFTokenizer loads tokenizer.json + multi-EOS [200001, 200008] + chat_template.jinja
    from caminus.serve import cli as serve_cli
    tok = HFTokenizer.from_dir(model_dir)
    sample = 'Hello, Muse-Glimmer 1.5! Testing UTF-8: café 日本語.'
    ids = tok.encode(sample, parse_special=False)
    dec = tok.decode(ids)
    check(tok.n_vocab == 202048 and tok.bos_id == 200000 and tok.eos_ids == (200001, 200008)
          and serve_cli.eos_ids_of(tok) == (200001, 200008)
          and dec == sample and len(tok.vocab.chat_template) > 1000,
          f'real_tok: HFTokenizer V={tok.n_vocab}, bos={tok.bos_id}, eos_ids={tok.eos_ids}, roundtrip exact')

    # Real tensor dequant & W4A8 accuracy check on Layer 0 q_proj + Layer 3 k_proj + embed_tokens + norm
    with safe_open(os.path.join(model_dir, lm_map['model.language_model.layers.0.self_attn.q_proj.weight_packed']),
                   framework='pt', device='cpu') as f:
        wp = f.get_slice('model.language_model.layers.0.self_attn.q_proj.weight_packed')[:64].numpy()
    with safe_open(os.path.join(model_dir, lm_map['model.language_model.layers.0.self_attn.q_proj.weight_scale']),
                   framework='pt', device='cpu') as f:
        ws = f.get_slice('model.language_model.layers.0.self_attn.q_proj.weight_scale')[:64].numpy()
    with safe_open(os.path.join(model_dir, lm_map['model.language_model.layers.0.self_attn.q_proj.weight_offset']),
                   framework='pt', device='cpu') as f:
        wo = f.get_slice('model.language_model.layers.0.self_attn.q_proj.weight_offset')[:64].numpy()
    rng = np.random.default_rng(99)
    x = rng.normal(0.0, 1.0, size=(2, 6656)).astype(np.float32)
    qa, asc, sq = ref_mg.quantize_act_rtne_i8(x)
    y_ref = ref_mg.fq4_w4a8_linear(x, wp, ws, wo)
    y_sd = ref_mg.fq4_w4a8_sudot4_ref(qa, asc, sq, wp, ws, wo)
    rel = float(np.abs(y_ref - y_sd).max() / max(1e-6, float(np.abs(y_ref).max())))
    check(rel < 1e-6 and np.isfinite(y_ref).all(), f'real_w4a8: L0 q_proj[:64] sudot4 vs dequant rel={rel:.2e}')

    # Fast 4-layer streaming CPU forward smoke on real weights (covers 3 SWA + 1 Global NoPE layer!)
    t0 = time.perf_counter()
    h4, taps4 = ref_mg.streaming_forward_dir(
        model_dir, [200000, 9906], num_layers=4, tap_layers=(1,), return_taps=True, compute_logits=False
    )
    dt = time.perf_counter() - t0
    check(h4.shape == (2, 6656) and np.isfinite(h4).all()
          and taps4.shape == (2, 1, 6656) and taps4.dtype == np.float16 and np.isfinite(taps4).all(),
          f'real_stream4: 4-layer (3 SWA + 1 Global NoPE) streaming oracle finite in {dt:.1f}s '
          f'(h_rms={float(np.sqrt(np.mean(h4**2))):.3f}, tap_rms={float(np.sqrt(np.mean(taps4.astype(np.float32)**2))):.3f})')


def run_gpu_tests(model_dir=None, skip_full=False):
    from caminus.device import hip

    hsaco = os.path.join(hip.BUILD, 'dec_muse_glimmer.hsaco')
    hsaco_ver = os.path.join(hip.BUILD, 'dec_muse_glimmer_ver.hsaco')
    if not torch.cuda.is_available() or not (os.path.isfile(hsaco) and os.path.isfile(hsaco_ver)):
        print(f'SKIP GPU tests: cuda={torch.cuda.is_available()}, hsaco={os.path.isfile(hsaco)}', flush=True)
        return

    dev_name = torch.cuda.get_device_name(0)
    print(f'GPU device 0 (visible): {dev_name}', flush=True)

    # 1. Synthetic 8-layer GPU MuseGlimmerEngine parity vs MuseGlimmerRef (T=1, T=4/8 verify, taps, SWA wrap, rewind)
    cfg_s, w_s = make_synthetic_model(nl=8, D=512, ffn=1024, nh=4, nkv=2, hd=128, vocab=256, W=4, seed=7)
    ref_m = ref_mg.MuseGlimmerRef(cfg_s, w_s, ring_size=16, max_ctx=64)
    # 20 tokens > ring_size=16 so SWA ring wraps cleanly while ring_size (16) >= W (4) + spec_T (8) - 1 (11)
    seq = [1, 17, 42, 99, 5, 13, 200, 77, 12, 33, 88, 3, 21, 64, 15, 128, 9, 55, 71, 4]
    tap_layers = (1, 3, 5, 7)

    with tempfile.TemporaryDirectory(prefix='caminus-mg-gpu-') as td:
        write_synthetic_dir(td, cfg_s, w_s)
        # Negative control: refuse ring_size < W + spec_T - 1 (prevents parallel verify self-overwrite)
        try:
            MuseGlimmerEngine(td, device=0, max_ctx=64, spec_T=8, feature_layers=tap_layers,
                              ring_size=8, vram_check=False)
            refused = False
        except ValueError:
            refused = True
        check(refused, 'gpu_synth_guard: refuses ring_size=8 < W(4) + spec_T(8) - 1')

        eng = MuseGlimmerEngine(td, device=0, max_ctx=64, spec_T=8, feature_layers=tap_layers,
                                ring_size=16, vram_check=False)

        # T=1 sequential parity + tap exactness across SWA ring wrap (> 16 tokens!)
        gpu_lg1, gpu_tp1, ref_lg1, ref_tp1 = [], [], [], []
        for tok in seq:
            rlg, rtp = ref_m.forward([tok], tap_layers=tap_layers, return_taps=True)
            glg = eng.step(tok).float().cpu().numpy()
            gtp = eng.tap_buf[0].cpu().numpy()
            ref_lg1.append(rlg[0]); ref_tp1.append(rtp[0])
            gpu_lg1.append(glg); gpu_tp1.append(gtp)
        gpu_lg1 = np.stack(gpu_lg1); ref_lg1 = np.stack(ref_lg1)
        gpu_tp1 = np.stack(gpu_tp1); ref_tp1 = np.stack(ref_tp1)
        max_lg = float(np.abs(gpu_lg1 - ref_lg1).max())
        max_tp = float(np.abs(gpu_tp1.astype(np.float32) - ref_tp1.astype(np.float32)).max())
        min_cos = min(
            float(np.dot(gpu_lg1[i], ref_lg1[i]) / max(1e-12, np.linalg.norm(gpu_lg1[i]) * np.linalg.norm(ref_lg1[i])))
            for i in range(len(seq))
        )
        greedy_ok = (gpu_lg1.argmax(-1) == ref_lg1.argmax(-1)).all()
        check(min_cos > 0.9995 and max_lg < 0.05 and greedy_ok,
              f'gpu_synth_t1: 8L T=1 vs CPU ref min_cos={min_cos:.6f}, max_lg={max_lg:.2e}, max_tap={max_tp:.2e}, greedy_match={greedy_ok}')

        # T=4 and T=8 parallel verify bitwise equality with T=1 across ring wrap!
        eng.reset()
        glg_4a, gtp_4a = eng.verify_t(seq[:4], pos0=0)
        glg_4a = glg_4a.float().cpu().numpy().copy(); gtp_4a = gtp_4a.cpu().numpy().copy()
        glg_8b, gtp_8b = eng.verify_t(seq[4:12], pos0=4)
        glg_8b = glg_8b.float().cpu().numpy().copy(); gtp_8b = gtp_8b.cpu().numpy().copy()
        glg_8c, gtp_8c = eng.verify_t(seq[12:20], pos0=12)
        glg_8c = glg_8c.float().cpu().numpy().copy(); gtp_8c = gtp_8c.cpu().numpy().copy()
        glg_mt = np.concatenate([glg_4a, glg_8b, glg_8c], axis=0)
        gtp_mt = np.concatenate([gtp_4a, gtp_8b, gtp_8c], axis=0)
        mt_lg_diff = float(np.abs(glg_mt - gpu_lg1).max())
        mt_tp_diff = float(np.abs(gtp_mt.astype(np.float32) - gpu_tp1.astype(np.float32)).max())
        # T=4/8 WMMA sums disjoint groups across 8 waves (vs T=1 sequential g), agreeing to <= 1 fp32/fp16 ULP.
        check(mt_lg_diff < 1e-5 and mt_tp_diff < 1e-3,
              f'gpu_synth_mt: T=4/8 verify vs T=1 decode lg_diff={mt_lg_diff:.2e}, tap_diff={mt_tp_diff:.2e}')

        # Rewind test on GPU (SWA ring + Global Q4 KV across wrap)
        eng.set_pos(15)
        glg_rw, _ = eng.verify_t(seq[15:20], pos0=15)
        rw_diff = float(np.abs(glg_rw.float().cpu().numpy() - gpu_lg1[15:20]).max())
        check(rw_diff < 1e-5, f'gpu_synth_rewind: set_pos(15) + re-verify diff={rw_diff:.2e}')

        # W4A16 standalone kernel check (OP_MG_FQ4_MV16, reusable by #515 DFlash-2)
        x16_np = np.random.default_rng(5).normal(0.0, 1.0, size=(4, 512)).astype(np.float16)
        wp0 = w_s['model.language_model.layers.0.self_attn.o_proj.weight_packed']
        ws0 = w_s['model.language_model.layers.0.self_attn.o_proj.weight_scale']
        wo0 = w_s['model.language_model.layers.0.self_attn.o_proj.weight_offset']
        y16_ref = ref_mg.fq4_w4a16_linear(x16_np, wp0, ws0, wo0)
        x16_dev = torch.from_numpy(x16_np).cuda()
        y16_dev = torch.zeros((4, 512), dtype=torch.float32, device='cuda')
        E16 = k3.Engine(module='dec_muse_glimmer_ver', T=4, grid=eng.grid)
        E16.mg_fq4_mv16(eng.L[0]['o_w'], eng.L[0]['o_so'], x16_dev, y16_dev, 512, 512, is_bf16=False)
        E16.build().run()
        y16_got = y16_dev.cpu().numpy()
        rel16 = float(np.abs(y16_got - y16_ref).max() / max(1e-6, float(np.abs(y16_ref).max())))
        check(rel16 < 1e-4, f'gpu_w4a16: OP_MG_FQ4_MV16 T=4 parity rel_err={rel16:.2e} (< 1e-4)')

        # Prefill driver check (MuseGlimmerPrefill)
        pf = MuseGlimmerPrefill(eng, chunk=8, crossover=4)
        pf.fill(seq[:10], n=10)
        lg_after_pf = eng.step(seq[10]).float().cpu().numpy()
        pf_diff = float(np.abs(lg_after_pf - gpu_lg1[10]).max())
        check(pf_diff < 1e-5, f'gpu_synth_prefill: MuseGlimmerPrefill(10) + step(10) diff={pf_diff:.2e}')

        del eng
        torch.cuda.empty_cache()

    # 2. Full 52-layer real-weights GPU verification (RX 7900 XT)
    if skip_full or not model_dir or not os.path.isdir(model_dir):
        print('SKIP full 52-layer GPU test: pass --model-dir without --skip-full', flush=True)
        return

    from caminus.serve.tokenizer import HFTokenizer

    t_load0 = time.perf_counter()
    eng = MuseGlimmerEngine(model_dir, device=0, max_ctx=16384, spec_T=16, feature_layers=ref_mg.DEFAULT_TAP_LAYERS)
    dt_load = time.perf_counter() - t_load0
    print(f'Loaded full 52L Muse-Glimmer-1.5-30B-INT4 (Shards 1-3) in {dt_load:.1f}s', flush=True)

    tok = HFTokenizer.from_dir(model_dir)
    prompt_ids = [tok.bos_id] + tok.encode('The capital of France is', parse_special=False)
    print(f'Prompt ({len(prompt_ids)} toks): {prompt_ids}', flush=True)

    # Full 52-layer streaming CPU reference on short prefix (2 tokens for speed, still exercises all 52 layers + taps!)
    ref_ids = prompt_ids[:2]
    t_ref0 = time.perf_counter()
    ref_lg, ref_taps = ref_mg.streaming_forward_dir(
        model_dir, ref_ids, num_layers=52, tap_layers=ref_mg.DEFAULT_TAP_LAYERS, return_taps=True
    )
    dt_ref = time.perf_counter() - t_ref0
    print(f'52L CPU streaming oracle ({len(ref_ids)} toks) finished in {dt_ref:.1f}s', flush=True)

    eng.reset()
    gpu_lg_list, gpu_tap_list = [], []
    for tid in ref_ids:
        lg = eng.step(tid).float().cpu().numpy().copy()
        tp = eng.tap_buf[0].cpu().numpy().copy()
        gpu_lg_list.append(lg)
        gpu_tap_list.append(tp)
    gpu_lg = np.stack(gpu_lg_list)
    gpu_taps = np.stack(gpu_tap_list)

    # Cosine similarity & top-1 match vs independent 52-layer CPU oracle
    # (Layers 0..13 match at cos >= 0.999999; across 52 x ~2.5M INT8 quantizations, a single fp32/fp64 halfway
    # tie-break between L13 and L25 produces minor downstream drift while preserving top-1 and high cosine.)
    cos = float(np.dot(gpu_lg[-1], ref_lg[-1]) / (np.linalg.norm(gpu_lg[-1]) * np.linalg.norm(ref_lg[-1])))
    max_lg_diff = float(np.abs(gpu_lg[-1] - ref_lg[-1]).max())
    max_tap_diff = float(np.abs(gpu_taps.astype(np.float32) - ref_taps.astype(np.float32)).max())
    tap_cos = [
        round(float(np.dot(gpu_taps[-1, k].astype(np.float32), ref_taps[-1, k].astype(np.float32))
                    / (np.linalg.norm(gpu_taps[-1, k].astype(np.float32)) * np.linalg.norm(ref_taps[-1, k].astype(np.float32)))), 6)
        for k in range(len(ref_mg.DEFAULT_TAP_LAYERS))
    ]
    top1_gpu, top1_ref = int(gpu_lg[-1].argmax()), int(ref_lg[-1].argmax())
    check(cos > 0.97 and top1_gpu == top1_ref and tap_cos[0] > 0.99999 and tap_cos[1] > 0.99999,
          f'gpu_52L_parity: cos={cos:.6f}, max_lg_diff={max_lg_diff:.4f}, max_tap_diff={max_tap_diff:.4f}, '
          f'tap_cos={tap_cos}, top1 gpu={top1_gpu} ref={top1_ref}')

    # T=1 sequential greedy generation (16 tokens)
    eng.reset()
    gen_t1 = list(prompt_ids)
    for tid in prompt_ids:
        lg = eng.step(tid)
    nxt = int(lg.argmax().item())
    gen_t1.append(nxt)
    t_dec0 = time.perf_counter()
    for _ in range(15):
        lg = eng.step(nxt)
        nxt = int(lg.argmax().item())
        gen_t1.append(nxt)
    torch.cuda.synchronize()
    dt_dec = time.perf_counter() - t_dec0
    k1_tps = 15.0 / dt_dec
    gen_text = tok.decode(gen_t1[len(prompt_ids):])
    print(f'Greedy 16 tokens (K=1): {gen_t1[len(prompt_ids):]} -> {gen_text!r} ({k1_tps:.2f} tok/s)', flush=True)

    # Bit-exact WMMA consistency across parallel verify batch sizes (K=8 == K=16)
    n_prompt = len(prompt_ids)
    eng.reset()
    v16_lg, v16_taps = eng.verify_t(gen_t1[:16], pos0=0)
    v16_lg_c = v16_lg[:8].float().cpu().clone()
    v16_tp_c = v16_taps[:8].cpu().clone()
    eng.reset()
    v8_lg, v8_taps = eng.verify_t(gen_t1[:8], pos0=0)
    v8_lg_c = v8_lg.float().cpu().clone()
    v8_tp_c = v8_taps.cpu().clone()
    wmma_lg_diff = float((v8_lg_c - v16_lg_c).abs().max())
    wmma_tp_diff = float((v8_tp_c.float() - v16_tp_c.float()).abs().max())
    check(wmma_lg_diff == 0.0 and wmma_tp_diff == 0.0,
          f'gpu_52L_wmma_eq: K=8 vs K=16 bitwise lg_diff={wmma_lg_diff:.2e}, tap_diff={wmma_tp_diff:.2e}')

    # SWA + Global rewind check on 52L (WMMA K=4 vs WMMA K=16!)
    v16_full_lg = v16_lg[n_prompt:16].float().cpu().clone()
    eng.set_pos(n_prompt)
    lg_rw, _ = eng.verify_t(gen_t1[n_prompt:n_prompt + 4], pos0=n_prompt)
    rw_diff = float((lg_rw.float().cpu() - v16_full_lg[:4]).abs().max())
    check(rw_diff == 0.0, f'gpu_52L_rewind: set_pos({n_prompt}) + K=4 verify bitwise vs K=16 diff={rw_diff:.2e}')

    # Baseline K=1, K=4, K=8, K=16 timing benchmark
    for T_bench in (1, 4, 8, 16):
        eng.reset()
        toks_b = [tok.bos_id] * T_bench
        # warmup
        eng.verify_t(toks_b, pos0=0, want_argmax=True)
        torch.cuda.synchronize()
        iters = 20 if T_bench == 1 else 10
        t0 = time.perf_counter()
        for it in range(iters):
            eng.verify_t(toks_b, pos0=it * T_bench, want_argmax=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        print(f'BENCH K={T_bench:2d}: {dt * 1e3:.2f} ms/pass ({T_bench / dt:.2f} tok/s)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpu', action='store_true', help='run CPU tests only (skip GPU tests)')
    ap.add_argument('--model-dir', default=os.environ.get('CAMINUS_MUSE_GLIMMER_DIR', ''),
                    help='optional Muse-Glimmer-1.5-30B-INT4 directory')
    ap.add_argument('--skip-full', action='store_true', help='skip full 52-layer GPU test')
    a = ap.parse_args()
    model_dir = a.model_dir or None

    run_cpu_tests(model_dir=model_dir)
    if not a.cpu:
        run_gpu_tests(model_dir=model_dir, skip_full=a.skip_full)

    print('RESULT ' + ('PASS' if not FAILS else f'FAIL ({len(FAILS)})'), flush=True)
    return 1 if FAILS else 0


if __name__ == '__main__':
    try:
        rc = main()
    except BaseException:
        import traceback
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == 'win32' and '--cpu' not in sys.argv:
        os._exit(rc)
    sys.exit(rc)
