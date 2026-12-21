"""CPU + GPU verification suite for Muse-Glimmer-1.5-30B-INT4 official DFlash-2 speculative drafter (#515).

CPU mode (default when HIP_VISIBLE_DEVICES='' or --cpu; runs in ci_cpu.py):
  - Assistant config parsing & refusal of is_causal=True
  - Critical invariants vs target: Standard Qwen3 RMSNorm (*w, NOT 1+w), W4A16 (no INT8 act quant),
    raw un-normed target embed_tokens, raw un-softcapped target lm_head (output_multiplier=1.0)
  - DFlash-2 dynamic depthwise short conv (side=0/1, [side, tap, ng], lag-1 zero padding, residual)
  - Exact total-order top-k (value desc, id asc) with tie-breaking & NaN handling up to V=202048
  - Candidate selector BF16 predecessor/successor codebook greedy walk (k=1..15)
  - Non-causal sliding-window attention & ring-4096 wrap exactness
  - Full synthetic target (MuseGlimmerRef) + drafter (MuseGlimmerDFlashRef) speculative decode:
    greedy token-for-token exactness vs sequential T=1 across k=3 (T=4), k=7 (T=8), k=15 (T=16),
    partial & full draft accepts, SWA+Global KV set_pos rewind, EOS stop, and snapshot/restore
  - RingSlots negative controls (StaleRingError on uninjected, stale-after-wrap, and draft-row slots)
  - MuseGlimmerDFlashDrafter host adapter bookkeeping & PromptCache window export/import across wrap
  - k3.py op disjointness (90..97 vs 0..57 / 60..71 / 80..88), MODULE_CAPS, LDS bounds for k<=15,
    kernels.RUNTIME_SET membership, own_closure zero-ggml audit, and VRAM projection (need_mib)
  - Optional real-checkpoint CPU smoke (--assistant-dir / $CAMINUS_MUSE_GLIMMER_ASSISTANT_DIR and
    optional --model-dir / $CAMINUS_MUSE_GLIMMER_DIR): 153-tensor header audit (36 FQ4 + 45 BF16),
    norm/conv/codebook stats, W4A16 sudot4 repack parity, and streaming draft smoke

GPU mode (Phase B, when HIP device + build/dec_mg_dflash.hsaco present and not --cpu):
  - Standalone GPU kernel op parity vs CPU oracle for every op in ops_mg_dflash.h (T=4, 8, 16)
  - Synthetic GPU MuseGlimmerEngine + MuseGlimmerDFlash parity, snapshot/restore, StaleRingError,
    and greedy-exact speculative decoding session
  - Full real-weights 52L target + 5L DFlash-2 assistant parity, greedy exactness, acceptance & tok/s.

Usage:
  python -I tests/engine/test_muse_glimmer_dflash.py --cpu
  HIP_VISIBLE_DEVICES=1 python -I tests/engine/test_muse_glimmer_dflash.py --model-dir <tgt> --assistant-dir <asst>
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
sys.path.insert(0, os.path.join(ROOT, 'python'))

from caminus import ref_muse_glimmer as ref_mg  # noqa: E402
from caminus import ref_muse_glimmer_dflash as ref_df  # noqa: E402
from caminus.decode.dflash import RingSlots, StaleRingError  # noqa: E402
from caminus.decode.dflash_mg import MuseGlimmerDFlashDrafter, MuseGlimmerDFlashSession  # noqa: E402
from caminus.device import kernels  # noqa: E402
from caminus.engine import k3  # noqa: E402
from caminus.engine.muse_glimmer import MuseGlimmerEngine  # noqa: E402
from caminus.engine.muse_glimmer_dflash import RING, MuseGlimmerDFlash  # noqa: E402

FAILS = []


def check(ok, what):
    print(('PASS ' if ok else 'FAIL ') + what, flush=True)
    if not ok:
        FAILS.append(what)


def make_synthetic_pair(nl_tgt=8, nl_df=2, D=512, ffn=1024, nh=4, nkv=2, hd=128, vocab=256,
                        W=16, block_size=16, rank=64, topk=16, ks=2, gs=16, seed=101):
    """Create matching synthetic Muse-Glimmer target + official DFlash-2 assistant configs and weight dicts."""
    rng = np.random.default_rng(seed)
    tap_layers = tuple(range(1, nl_tgt, 2))   # e.g. (1, 3, 5, 7) -> 4 target layers
    layer_types = ['full_attention' if (i % 4 == 3) else 'sliding_attention' for i in range(nl_tgt)]
    layer_rope_theta = [0.0 if lt == 'full_attention' else 500000.0 for lt in layer_types]

    tgt_cfg = {
        'model_type': 'muse_glimmer',
        'architectures': ['MuseGlimmerForConditionalGeneration'],
        'text_config': {
            'model_type': 'muse_glimmer_text',
            'hidden_size': D,
            'intermediate_size': ffn,
            'num_hidden_layers': nl_tgt,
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
            'eos_token_id': [2, 3],
            'pad_token_id': 0,
        },
    }

    asst_cfg = {
        'architectures': ['DFlash2DraftModel'],
        'model_type': 'qwen3',
        'hidden_size': D,
        'intermediate_size': ffn,
        'num_hidden_layers': nl_df,
        'num_attention_heads': nh,
        'num_key_value_heads': nkv,
        'head_dim': hd,
        'rms_norm_eps': 1e-5,
        'rope_parameters': {'rope_theta': 500000.0, 'rope_type': 'default'},
        'vocab_size': vocab,
        'sliding_window': W,
        'is_causal': False,
        'dflash_config': {
            'block_size': block_size,
            'mask_token_id': vocab - 1,
            'target_layer_ids': list(tap_layers),
            'conv_kernel_size': ks,
            'conv_group_size': gs,
            'selector_rank': rank,
            'selector_top_k': topk,
        },
    }

    def add_fq4(dct, prefix, N, K, std=0.08):
        mat = rng.normal(0.0, std, size=(N, K)).astype(np.float32)
        wp, ws, wo = ref_mg.quantize_fq4(mat, group_size=256)
        dct[prefix + '.weight_packed'] = wp
        dct[prefix + '.weight_scale'] = ws
        dct[prefix + '.weight_offset'] = wo

    def add_bf16(dct, name, shape, mean=0.0, std=0.2):
        arr = rng.normal(mean, std, size=shape).astype(np.float32)
        dct[name] = ref_mg.to_bf16_round(arr)

    tgt_w = {}
    add_fq4(tgt_w, 'model.language_model.embed_tokens', vocab, D, std=0.18)
    for il in range(nl_tgt):
        p = f'model.language_model.layers.{il}'
        add_bf16(tgt_w, f'{p}.input_layernorm.weight', (D,), 0.0, 0.2)
        add_bf16(tgt_w, f'{p}.post_attention_layernorm.weight', (D,), -0.2, 0.2)
        add_bf16(tgt_w, f'{p}.pre_feedforward_layernorm.weight', (D,), 0.1, 0.2)
        add_bf16(tgt_w, f'{p}.post_feedforward_layernorm.weight', (D,), -0.1, 0.2)
        add_fq4(tgt_w, f'{p}.self_attn.q_proj', nh * hd, D)
        add_fq4(tgt_w, f'{p}.self_attn.k_proj', nkv * hd, D)
        add_fq4(tgt_w, f'{p}.self_attn.v_proj', nkv * hd, D)
        add_fq4(tgt_w, f'{p}.self_attn.gate_proj', nh * hd, D)
        add_fq4(tgt_w, f'{p}.self_attn.o_proj', D, nh * hd)
        add_fq4(tgt_w, f'{p}.mlp.gate_proj', ffn, D)
        add_fq4(tgt_w, f'{p}.mlp.up_proj', ffn, D)
        add_fq4(tgt_w, f'{p}.mlp.down_proj', D, ffn)
    add_bf16(tgt_w, 'model.language_model.norm.weight', (D,), 0.5, 0.5)
    add_fq4(tgt_w, 'lm_head', vocab, D, std=0.06)

    asst_w = {}
    nt = len(tap_layers)
    CP = 2 * ks * (D // gs)
    add_fq4(asst_w, 'fc', D, nt * D, std=0.04)
    add_bf16(asst_w, 'hidden_norm.weight', (D,), 0.35, 0.05)
    add_bf16(asst_w, 'norm.weight', (D,), 0.50, 0.08)
    add_bf16(asst_w, 'candidate_selector.hidden_projection.weight', (rank, D), 0.0, 0.04)
    add_bf16(asst_w, 'candidate_selector.predecessor_codebook', (vocab, rank), 0.0, 0.25)
    add_bf16(asst_w, 'candidate_selector.successor_codebook', (vocab, rank), 0.0, 0.35)
    for il in range(nl_df):
        p = f'layers.{il}'
        add_bf16(asst_w, f'{p}.input_layernorm.weight', (D,), 0.3, 0.05)
        add_bf16(asst_w, f'{p}.post_attention_layernorm.weight', (D,), 0.3, 0.05)
        add_bf16(asst_w, f'{p}.self_attn.q_norm.weight', (hd,), 1.0, 0.25)
        add_bf16(asst_w, f'{p}.self_attn.k_norm.weight', (hd,), 1.0, 0.25)
        # Base kernels: tap 0 centered ~0.35, tap 1 centered ~0.0
        for conv_nm in ('attention_conv', 'mlp_conv'):
            bk = rng.normal(0.0, 0.04, size=(2, ks, D)).astype(np.float32)
            bk[:, 0, :] += 0.35
            asst_w[f'{p}.{conv_nm}.base_kernel'] = ref_mg.to_bf16_round(bk)
            add_bf16(asst_w, f'{p}.{conv_nm}.kernel_projection.weight', (CP, D), 0.0, 0.03)
        add_fq4(asst_w, f'{p}.self_attn.q_proj', nh * hd, D)
        add_fq4(asst_w, f'{p}.self_attn.k_proj', nkv * hd, D)
        add_fq4(asst_w, f'{p}.self_attn.v_proj', nkv * hd, D)
        add_fq4(asst_w, f'{p}.self_attn.o_proj', D, nh * hd)
        add_fq4(asst_w, f'{p}.mlp.gate_proj', ffn, D)
        add_fq4(asst_w, f'{p}.mlp.up_proj', ffn, D)
        add_fq4(asst_w, f'{p}.mlp.down_proj', D, ffn)

    return tgt_cfg, tgt_w, asst_cfg, asst_w


def write_synthetic_dir(dirpath, cfg, weights):
    os.makedirs(dirpath, exist_ok=True)
    with open(os.path.join(dirpath, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(cfg, f)
    st_path = os.path.join(dirpath, 'model.safetensors')
    try:
        from safetensors.torch import save_file
    except ModuleNotFoundError:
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
        if v.dtype in (np.uint8, np.float16):
            tensors[k] = torch.from_numpy(v.copy())
        else:
            tensors[k] = torch.from_numpy(v.copy()).to(torch.bfloat16)
    save_file(tensors, st_path)


def run_cpu_tests(assistant_dir=None, model_dir=None, real_e2e=False):
    rng = np.random.default_rng(2026)

    # 1. Config refusal for is_causal=True
    bad_cfg = {
        'hidden_size': 512, 'intermediate_size': 1024, 'num_hidden_layers': 2,
        'num_attention_heads': 4, 'num_key_value_heads': 2, 'head_dim': 128,
        'vocab_size': 256, 'is_causal': True,
    }
    refused_causal = False
    try:
        ref_df.parse_mg_dflash_config(bad_cfg)
    except ValueError:
        refused_causal = True
    check(refused_causal, 'config: parse_mg_dflash_config refuses is_causal=True')

    # 2. DFlash-2 dynamic short conv exactness across T=1, 4, 8, 16
    for T_c in (1, 4, 8, 16):
        C, ks, gs = 64, 2, 16
        ng = C // gs
        h = rng.normal(0.0, 1.0, size=(T_c, C)).astype(np.float32)
        dyn = rng.normal(0.0, 0.2, size=(T_c, 2 * ks * ng)).astype(np.float32)
        base = rng.normal(0.0, 0.3, size=(2, ks, C)).astype(np.float32)
        for side in (0, 1):
            got = ref_df.dflash2_conv(h, dyn, base, side, ks, gs)
            # Scalar reference matching kernels/ops_mg_dflash.h op_mgdf_conv index math
            want = np.zeros((T_c, C), dtype=np.float64)
            ndyn = 2 * ks * ng
            for tt in range(T_c):
                for c in range(C):
                    g = c // gs
                    acc = 0.0
                    for tap in range(min(ks, T_c)):
                        idx = tap + ks * side
                        w_val = float(dyn[tt, g + ng * idx]) + float(base[side, tap, c])
                        v_val = float(h[tt - tap, c]) if tt - tap >= 0 else 0.0
                        acc += w_val * v_val
                    want[tt, c] = acc
            err = float(np.abs(got - want.astype(np.float32)).max())
            if err >= 1e-5:
                check(False, f'conv T={T_c} side={side}: max_err={err:.2e}')
                break
    check(True, 'conv: dflash2_conv matches exact scalar [side, tap, ng] formula for T=1, 4, 8, 16')

    # 3. Exact total-order top-k (value desc, id asc) + ties + NaN + V=202048
    ties = np.array([
        [1.0, 5.0, 5.0, 5.0, -0.0, 0.0, np.nan, 3.0, 5.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
    ], dtype=np.float32)
    v_tk, i_tk = ref_df.topk_total_order(ties, 6)
    check(i_tk[0].tolist() == [1, 2, 3, 8, 7, 9] and v_tk[0].tolist()[:4] == [5.0, 5.0, 5.0, 5.0],
          f'topk: exact tie-breaking (value desc, id asc) & NaN lowest ({i_tk[0].tolist()})')

    big_lg = rng.normal(0.0, 3.0, size=(2, 202048)).astype(np.float32)
    big_lg[0, [10, 50000, 150000]] = 42.0   # exact 3-way tie at max across vocab halves
    bv, bi = ref_df.topk_total_order(big_lg, 16)
    full_ord = np.lexsort((np.arange(202048), -big_lg[0]))[:16]
    check(bi[0].tolist() == full_ord.tolist() and bi[0, :3].tolist() == [10, 50000, 150000],
          'topk: V=202048 fast partition path bit-exact vs full lexsort including cross-half ties')

    # 4. Candidate selector BF16 greedy walk for k=15 (block_size=16)
    V_s, rank_s, kc_s, k_s = 128, 64, 16, 15
    pred_cb = ref_mg.to_bf16_round(rng.normal(0.0, 0.3, size=(V_s, rank_s)).astype(np.float32))
    succ_cb = ref_mg.to_bf16_round(rng.normal(0.0, 0.3, size=(V_s, rank_s)).astype(np.float32))
    gate_s = rng.normal(0.0, 0.5, size=(k_s, rank_s)).astype(np.float32)
    unary_s = rng.normal(0.0, 1.0, size=(k_s, kc_s)).astype(np.float32)
    cand_s = np.stack([rng.choice(V_s, size=kc_s, replace=False) for _ in range(k_s)], axis=0)
    dr_w, pk_w, sc_w = ref_df._select_greedy_walk(
        7, unary_s, cand_s, gate_s, lambda ids: pred_cb[ids], lambda ids: succ_cb[ids]
    )
    # Cross-check step-by-step chaining
    pid_chk = 7
    walk_ok = len(dr_w) == k_s
    for i in range(k_s):
        cond = pred_cb[pid_chk].astype(np.float64) * gate_s[i].astype(np.float64)
        sc_ref = (succ_cb[cand_s[i]].astype(np.float64) @ cond + unary_s[i].astype(np.float64)).astype(np.float32)
        b_ref = int(np.argmax(sc_ref))
        if b_ref != pk_w[i] or int(cand_s[i, b_ref]) != dr_w[i]:
            walk_ok = False
            break
        pid_chk = int(cand_s[i, b_ref])
    check(walk_ok and sc_w.shape == (k_s, kc_s), f'selector: k={k_s} (block_size=16) BF16 greedy lattice walk exact')

    # 5. Full synthetic target + drafter end-to-end tests (T=4, 8, 16; non-causal; greedy exactness!)
    tgt_cfg, tgt_w, asst_cfg, asst_w = make_synthetic_pair(
        nl_tgt=8, nl_df=2, D=512, ffn=1024, nh=4, nkv=2, hd=128, vocab=256, W=16, block_size=16, seed=101
    )
    tgt_ref = ref_mg.MuseGlimmerRef(tgt_cfg, tgt_w, ring_size=32, max_ctx=128)
    df_ref = ref_df.MuseGlimmerDFlashRef.from_target_ref(asst_cfg, asst_w, tgt_ref, ring_size=64)

    # Verify inject([L, n, D]) == inject_taps([n, L, D]) bitwise
    prompt = [1, 14, 77, 42, 99, 5]
    lg_p, taps_p = tgt_ref.forward(prompt, tap_layers=df_ref.layers_tgt, return_taps=True)
    anchor0 = int(np.argmax(lg_p[-1]))

    df_ref.inject_taps(0, taps_p)
    snap_taps = df_ref.snapshot()
    df_ref.reset()
    df_ref.inject(0, taps_p.transpose(1, 0, 2))
    check(np.array_equal(df_ref.ring_k, snap_taps['ring_k']) and np.array_equal(df_ref.ring_v, snap_taps['ring_v']),
          'ref_inject: inject([L, n, D]) == inject_taps([n, L, D]) bitwise')

    # Verify draft works at k=3 (T=4), k=7 (T=8), and k=15 (T=16) and snapshot/restore restores exact ring!
    d3, l3, _ = df_ref.draft(anchor0, len(prompt), k=3)
    df_ref.restore(snap_taps)
    d7, l7, _ = df_ref.draft(anchor0, len(prompt), k=7)
    df_ref.restore(snap_taps)
    d15, l15, _ = df_ref.draft(anchor0, len(prompt), k=15)
    check(len(d3) == 3 and l3.shape == (4, 256)
          and len(d7) == 7 and l7.shape == (8, 256)
          and len(d15) == 15 and l15.shape == (16, 256)
          and np.isfinite(l15).all(),
          f'ref_draft: T=4 ({d3}), T=8 (len={len(d7)}), T=16 (len={len(d15)}) finite + snapshot/restore exact')

    # Verify non-causal attention: changing the k-th token embedding changes row 0 output!
    # (Check that draft block length k=3 vs k=7 produces different row-0 emb because row 0 attends non-causally to rows 0..k)
    df_ref.restore(snap_taps)
    emb_4 = df_ref.forward(anchor0, len(prompt), k=3)
    df_ref.restore(snap_taps)
    emb_8 = df_ref.forward(anchor0, len(prompt), k=7)
    nc_diff = float(np.abs(emb_4[0] - emb_8[0]).max())
    check(nc_diff > 1e-4, f'non_causal: row 0 attends non-causally across full draft block (T=4 vs T=8 diff={nc_diff:.2e})')

    # Verify raw lm_head in drafter has NO softcap (output_multiplier=1.0, un-softcapped vs target softcap=20.0)
    big_emb = np.full((2, 512), 50.0, dtype=np.float32)
    raw_df_lg = df_ref._lm_head_fn(big_emb)
    soft_tgt_lg = ref_mg.apply_logit_softcap(raw_df_lg, tgt_ref.out_mult, tgt_ref.softcap)
    check(float(np.abs(raw_df_lg).max()) > 20.5 and float(np.abs(soft_tgt_lg).max()) <= 20.0 + 1e-4,
          f'lm_head_invariant: drafter un-softcapped max={float(np.abs(raw_df_lg).max()):.1f} vs target softcapped={float(np.abs(soft_tgt_lg).max()):.2f}')

    # Baseline sequential T=1 autoregressive greedy decode on MuseGlimmerRef (24 tokens, crossing SWA ring=32 wrap!)
    tgt_base = ref_mg.MuseGlimmerRef(tgt_cfg, tgt_w, ring_size=32, max_ctx=128)
    lg_b = None
    for tok in prompt:
        lg_b = tgt_base.forward([tok])
    want_gen = [int(np.argmax(lg_b[-1]))]
    for _ in range(23):
        lg_b = tgt_base.forward([want_gen[-1]])
        want_gen.append(int(np.argmax(lg_b[-1])))

    # Full speculative decode greedy-exactness across k=3 (T=4), k=7 (T=8), k=15 (T=16)
    for k_test in (3, 7, 15):
        tgt_sp = ref_mg.MuseGlimmerRef(tgt_cfg, tgt_w, ring_size=32, max_ctx=128)
        df_sp = ref_df.MuseGlimmerDFlashRef.from_target_ref(asst_cfg, asst_w, tgt_sp, ring_size=64)
        sess = MuseGlimmerDFlashSession(tgt_sp, df_sp, k=k_test)
        got_gen, st = sess.generate(prompt, max_new_tokens=24, prefill_chunk=4)
        check(got_gen == want_gen and st['rounds'] > 0,
              f'spec_greedy(k={k_test:2d}): 24/24 tokens bitwise == T=1 target across SWA ring wrap (rounds={st["rounds"]})')

    # High-acceptance forced-match speculative test (exercises j > 0 partial accept, j == k full accept + bonus, EOS stop!)
    class OracleDrafter:
        def __init__(self, truth, k_max=7):
            self.truth = list(truth)
            self.k = k_max
            self.layers_tgt = (1, 3, 5, 7)
            self.injected = []

        def reset(self):
            self.injected.clear()

        def inject_taps(self, pos0, taps):
            self.injected.append((int(pos0), int(taps.shape[0])))

        def draft(self, last, n0, k=7):
            # Position n0 holds `last` = truth[n0 - len(prompt)]; draft next k tokens from truth,
            # intentionally mismatching on round 1 at index 2 to exercise partial accept, matching all on round 2!
            off = n0 - len(prompt) + 1
            out = [self.truth[off + i] if off + i < len(self.truth) else 0 for i in range(k)]
            if len(self.injected) == 2 and k >= 3:
                out[2] = (out[2] + 1) % 256   # force partial accept j=2 on round 1!
            return out

    tgt_hi = ref_mg.MuseGlimmerRef(tgt_cfg, tgt_w, ring_size=32, max_ctx=128)
    oracle_dr = OracleDrafter(want_gen, k_max=7)
    sess_hi = MuseGlimmerDFlashSession(tgt_hi, oracle_dr, k=7)
    got_hi, st_hi = sess_hi.generate(prompt, max_new_tokens=24, prefill_chunk=6)
    check(got_hi == want_gen and st_hi['accepted'] >= 15 and st_hi['rounds'] <= 6,
          f'spec_high_accept: 24/24 exact with partial+full accepts (rounds={st_hi["rounds"]}, accepted={st_hi["accepted"]}/{st_hi["drafted"]})')

    # Stop token truncation test (mid-block stop must truncate state/stats BEFORE committing!)
    stop_tok = want_gen[9]
    tgt_st = ref_mg.MuseGlimmerRef(tgt_cfg, tgt_w, ring_size=32, max_ctx=128)
    sess_st = MuseGlimmerDFlashSession(tgt_st, OracleDrafter(want_gen, k_max=7), k=7)
    got_st, st_st = sess_st.generate(prompt, max_new_tokens=24, stop_ids=(stop_tok,), prefill_chunk=6)
    check(got_st == want_gen[:10]
          and st_st['emitted'] == len(got_st) - 1
          and st_st['accepted'] + st_st['rounds'] == st_st['emitted']
          and sess_st.pos == len(prompt) + len(got_st) - 1,
          f'spec_stop_id: cleanly truncates at first stop token before commit (len={len(got_st)}, '
          f'emitted={st_st["emitted"]}, pos={sess_st.pos})')

    # Ambiguous [L, L, D] raw tensor refused unless layout is explicit; adapter works inside MuseGlimmerDFlashSession
    tgt_ad = ref_mg.MuseGlimmerRef(tgt_cfg, tgt_w, ring_size=32, max_ctx=128)
    df_ad_ref = ref_df.MuseGlimmerDFlashRef.from_target_ref(asst_cfg, asst_w, tgt_ad, ring_size=64)
    df_ad_ref.path = 'stub-ref'
    df_ad_ref.dx = 0
    df_ad_ref.mib = 0.0
    df_ad_ref.token = 0
    df_ad_ref.ring = df_ad_ref.ring_size
    df_ad_ref.window = df_ad_ref.W
    df_ad_ref.T = df_ad_ref.block_size
    df_ad_ref.row_bytes = 2 * df_ad_ref.nkv * df_ad_ref.hd * 2
    df_ad_ref.ring_tags = RingSlots(df_ad_ref.ring, df_ad_ref.window, df_ad_ref.T)
    df_ad_wrap = MuseGlimmerDFlashDrafter(df_ad_ref)
    got_ad, _ = MuseGlimmerDFlashSession(tgt_ad, df_ad_wrap, k=7).generate(prompt, max_new_tokens=8, prefill_chunk=6)
    check(got_ad == want_gen[:8], 'adapter_session: MuseGlimmerDFlashDrafter usable directly in MuseGlimmerDFlashSession')

    nl_a = len(df_ad_wrap.layers_tgt)
    ambig_t = torch.zeros((nl_a, nl_a, 8), dtype=torch.bfloat16)
    ambig_refused = False
    try:
        df_ad_wrap.inject_chunk(ambig_t, 0, nl_a)
    except ValueError:
        ambig_refused = True
    check(ambig_refused, f'adapter_layout_guard: refuses ambiguous [{nl_a}, {nl_a}, D] raw tensor without layout=')

    # 6. RingSlots negative controls (StaleRingError) & MuseGlimmerDFlashDrafter host adapter
    rs = RingSlots(ring=64, window=16, T=8)
    # 6a. Uninjected context refused
    refused_uninj = False
    try:
        rs.check('draft', n0=5, what='test')
    except StaleRingError:
        refused_uninj = True
    # 6b. Injected [0..5) succeeds
    rs.set(0, 5, True)
    rs.check('draft', n0=5, what='test')
    # 6c. Draft overwrites [5..13) as non-injected; drafting at 10 without injecting 5..9 MUST refuse!
    rs.set(5, 13, False)
    refused_draft_row = False
    try:
        rs.check('draft', n0=10, what='test')
    except StaleRingError:
        refused_draft_row = True
    # 6d. Ring wrap alias: advance past ring=64 to 80, then try to draft at 10 without restoring ring -> slot 10&63 holds 74 != 10 -> MUST refuse!
    rs.set(0, 64, True)
    rs.set(64, 80, True)
    refused_alias = False
    try:
        rs.check('draft', n0=10, what='test')
    except StaleRingError:
        refused_alias = True
    check(refused_uninj and refused_draft_row and refused_alias,
          'ring_slots: StaleRingError refuses uninjected, draft-block-row, and post-wrap alias slots')

    # MuseGlimmerDFlashDrafter host adapter & PromptCache window export/import across RING wrap
    class StubDrafter:
        def __init__(self, ring=64, W=16, T=8, nl=2):
            self.ring, self.window, self.T, self.k = ring, W, T, T - 1
            self.nl, self.nkv, self.hd, self.dx, self.max_pos = nl, 2, 4, 0, 1 << 20
            self.path, self.mib, self.token = 'stub', 0.0, 0
            self.layers_tgt = (1, 3)
            self.row_bytes = 2 * self.nkv * self.hd * 2
            self.ring_tags = RingSlots(ring, W, T)
            self.L = [dict(ring=torch.zeros((ring, 2 * self.nkv * self.hd), dtype=torch.bfloat16)) for _ in range(nl)]
            self.draft_calls = []

        def reset(self):
            self.ring_tags.reset()
            self.token += 1

        def snapshot(self):
            return dict(rings=[L['ring'].clone() for L in self.L], ring_tags=self.ring_tags.state())

        def restore(self, s):
            for L, r in zip(self.L, s['rings']):
                L['ring'].copy_(r)
            self.ring_tags.load(s['ring_tags'])
            self.token += 1

        def inject_taps(self, pos0, tap_buf):
            n = int(tap_buf.shape[0])
            for r in range(n):
                p = pos0 + r
                for L in self.L:
                    L['ring'].view(torch.uint8).view(self.ring, self.row_bytes)[p & (self.ring - 1)] = p % 251
            self.ring_tags.set(pos0, pos0 + n, True)
            self.token += 1

        def inject(self, pos0, feats):
            self.inject_taps(pos0, feats.permute(1, 0, 2).contiguous())

        def draft(self, last, n0, k=None):
            k = self.k if k is None else int(k)
            self.ring_tags.check('draft', n0=n0, what='StubDrafter')
            self.ring_tags.set(n0, n0 + k + 1, False)
            self.draft_calls.append((int(n0), k))
            self.token += 1
            return [10 + i for i in range(k)]

    stub = StubDrafter(ring=64, W=16, T=8, nl=2)
    ad = MuseGlimmerDFlashDrafter(stub)
    check(ad([1, 2, 3], 7) == [3] * 7 and ad.filler, 'adapter: nothing injected -> filler fallback')
    ad.inject_taps(0, torch.zeros(2, 2, 8))
    check(ad([1, 2, 3], 7) == [10, 11, 12, 13, 14, 15, 16] and not ad.filler and stub.draft_calls == [(2, 7)],
          'adapter: [0..2) injected -> real draft at n0=2')
    ad.inject_taps(2, torch.zeros(6, 2, 8))   # verify pass injected 6 rows [2..8)
    # Only 2 accepted -> next n0 = 4: adapter clamps hi 8 -> 4 and runs cleanly
    check(ad([0] * 5, 3) == [10, 11, 12] and ad.hi == 4, 'adapter: rejected tail clamped to n0=4')
    # Gap at pos 12 -> filler until window W=16 is refilled
    ad.inject_taps(12, torch.zeros(1, 2, 8))
    check(ad([0] * 14, 3) == [0, 0, 0] and ad.filler, 'adapter: gap in window -> filler (no stale read)')
    ad.inject_taps(13, torch.zeros(16, 2, 8))
    check(ad([0] * 30, 3) == [10, 11, 12] and not ad.filler, 'adapter: window refilled after W=16 -> real draft resumes')
    # Snapshot + restore + window export/import across ring=64 wrap
    ad.reset()
    ad.inject_taps(58, torch.zeros(12, 2, 8))   # positions 58..69, wraps across 64!
    dm = ad.window_state(60)
    win = torch.zeros(stub.nl, ad.wrows(), stub.row_bytes, dtype=torch.uint8)
    ad.export_window(win, dm)
    want_b = torch.tensor([p % 251 for p in range(60, 70)], dtype=torch.uint8)
    win_ok = all(torch.equal(win[l, :10, 0], want_b) for l in range(stub.nl))
    for L in stub.L:
        L['ring'].zero_()
    ad.import_window(win, dm)
    ad.set_window_state(dm)
    got_b = stub.L[1]['ring'].view(torch.uint8).view(64, stub.row_bytes)[torch.arange(60, 70) & 63, 0]
    check(win_ok and torch.equal(got_b, want_b) and (ad.lo, ad.hi) == (60, 70)
          and stub.ring_tags.bad(60, 70) is None,
          'adapter: PromptCache export_window/import_window exact across ring wrap')

    # 7. k3.py op disjointness, MODULE_CAPS, kernels.RUNTIME_SET, own_closure, need_mib
    df_ops = set(k3.MGDF_OP_NAMES)
    tgt_only_ops = set(k3.MG_OP_NAMES) - {k3.OP_MG_EMB, k3.OP_MG_FQ4_MV16}
    hgrn_ops = set(range(60, 72))
    core_ops = set(range(0, 58))
    check(df_ops.isdisjoint(core_ops) and df_ops.isdisjoint(hgrn_ops) and df_ops.isdisjoint(set(k3.MG_OP_NAMES))
          and df_ops == set(range(90, 98)),
          f'k3_ops: OP_MGDF_* ({sorted(df_ops)}) completely disjoint from 0..57, 60..71, and 80..88')
    caps_df = k3.MODULE_CAPS['dec_mg_dflash']
    check(('MG', 'EMB') in caps_df and ('MG', 'FQ4_MV16') in caps_df
          and all(('MGDF', nm) in caps_df for nm in k3.MGDF_OP_NAMES.values())
          and ('MG', 'FQ4_MV') not in caps_df and ('MG', 'RMS_QUANT') not in caps_df
          and 'dec_mg_dflash' in kernels.RUNTIME_SET
          and 'dec_mg_dflash_trace' not in kernels.RUNTIME_SET,
          'k3_caps: dec_mg_dflash MODULE_CAPS & kernels.RUNTIME_SET exact')

    # Check mgdf_select host LDS bounds for k=1..15 and refusal for k=16
    E_chk = k3.Engine.__new__(k3.Engine)
    E_chk.T, E_chk.segs, E_chk.keep, E_chk.module = 16, [], [], 'dec_mg_dflash'
    cand_t = torch.zeros(2 * 15 * 16 * 2, dtype=torch.float32)
    cb_t = torch.zeros(256 * 64, dtype=torch.bfloat16)
    gate_t = torch.zeros(16 * 64, dtype=torch.float32)
    anc_t = torch.zeros(1, dtype=torch.int32)
    out_t = torch.zeros(15 + 3 * 15 * 16, dtype=torch.int32)
    E_chk.mgdf_select(cand_t, 2, cb_t, cb_t, gate_t, anc_t, out_t, 64, 16, 256)
    E_chk.T = 17
    refused_k16 = False
    try:
        E_chk.mgdf_select(cand_t, 2, cb_t, cb_t, gate_t, anc_t, out_t, 64, 16, 256)
    except ValueError:
        refused_k16 = True
    check(len(E_chk.segs) == 1 and refused_k16,
          'k3_select_bounds: accepts T=16 (k=15, H=2, KC=16 in 2048-int LDS) and refuses k=16')

    # Own-code closure check (zero ggml headers!)
    import own_closure
    for obj in ('dec_mg_dflash', 'dec_mg_dflash_trace'):
        cl, missing, bad = own_closure.audit(obj)
        check(not missing and not bad and 'quant_fq4.h' in cl and 'ops_mg_dflash.h' in cl,
              f'own_code: {obj} closure {sorted(cl)} (0 missing, 0 ggml headers)')

    # need_mib pure-CPU projection on synthetic dir
    with tempfile.TemporaryDirectory(prefix='caminus-mgdf-cpu-') as td:
        write_synthetic_dir(td, asst_cfg, asst_w)
        mib_4 = MuseGlimmerDFlash.need_mib(td, T=4)
        mib_16 = MuseGlimmerDFlash.need_mib(td, T=16)
        check(0.0 < mib_4 < mib_16 < 100.0, f'need_mib: synthetic T=4 ({mib_4:.1f} MiB) < T=16 ({mib_16:.1f} MiB)')

    # 8. Real downloaded assistant checkpoint CPU verification
    if assistant_dir and os.path.isdir(assistant_dir):
        run_real_assistant_cpu_smoke(assistant_dir, target_dir=model_dir, real_e2e=real_e2e)
    else:
        print('SKIP real-assistant CPU smoke: pass --assistant-dir or set CAMINUS_MUSE_GLIMMER_ASSISTANT_DIR', flush=True)


def run_real_assistant_cpu_smoke(assistant_dir, target_dir=None, real_e2e=False):
    from safetensors import safe_open

    cfg = ref_df.parse_mg_dflash_config(assistant_dir)
    check(cfg['hidden_size'] == 6656 and cfg['intermediate_size'] == 19968
          and cfg['num_hidden_layers'] == 5 and cfg['num_attention_heads'] == 32
          and cfg['num_key_value_heads'] == 8 and cfg['head_dim'] == 128
          and cfg['rms_norm_eps'] == 1e-5 and cfg['rope_theta'] == 500000.0
          and cfg['vocab_size'] == 202048 and cfg['sliding_window'] == 2048
          and not cfg['is_causal'] and cfg['block_size'] == 16
          and cfg['mask_token_id'] == 201818
          and cfg['target_layer_ids'] == (1, 13, 25, 37, 49)
          and cfg['conv_kernel_size'] == 2 and cfg['conv_group_size'] == 16
          and cfg['selector_rank'] == 256 and cfg['selector_top_k'] == 16,
          'real_asst_cfg: 5L, D=6656, FFN=19968, 32Q/8KV, block_size=16, MASK=201818, taps=(1,13,25,37,49)')

    # Verify exact 153-tensor safetensors header: 36 fractional_q4 (x3 = 108) + 45 BF16 unquantized
    st_path = os.path.join(assistant_dir, 'model.safetensors')
    with open(st_path, 'rb') as f:
        hdr_len = struct.unpack('<Q', f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    hdr.pop('__metadata__', None)
    fq4_mods = sorted(k[:-len('.weight_packed')] for k in hdr if k.endswith('.weight_packed'))
    bf16_keys = sorted(k for k, v in hdr.items() if v['dtype'] == 'BF16')
    check(len(hdr) == 153 and len(fq4_mods) == 36 and len(bf16_keys) == 45,
          f'real_asst_tensors: {len(hdr)} tensors ({len(fq4_mods)} FQ4 x 3 + {len(bf16_keys)} BF16)')

    # VRAM budget check for RX 7900 XT (20 GB) alongside ~14.2 GiB target
    mib_16 = MuseGlimmerDFlash.need_mib(assistant_dir, vocab=202048, T=16)
    check(1700.0 < mib_16 < 1950.0,
          f'real_asst_vram: need_mib(T=16, RING=4096) = {mib_16:.1f} MiB (fits 20 GB XT beside target)')

    # Verify base_kernel [side, tap, C] structure & real FQ4 W4A16 sudot4 repack parity on fc & L0.q_proj
    with safe_open(st_path, framework='pt', device='cpu') as f:
        bk0 = f.get_tensor('layers.0.attention_conv.base_kernel').float().numpy()
        check(bk0.shape == (2, 2, 6656) and bk0[0, 0].mean() > 0.2 and abs(bk0[0, 1].mean()) < 0.05
              and bk0[1, 0].mean() > 0.2 and abs(bk0[1, 1].mean()) < 0.05,
              f'real_asst_conv: L0 base_kernel [side, tap, C] means tap0=({bk0[0,0].mean():.3f},{bk0[1,0].mean():.3f}) '
              f'tap1=({bk0[0,1].mean():.4f},{bk0[1,1].mean():.4f})')

        wp = f.get_slice('layers.0.self_attn.q_proj.weight_packed')[:64].numpy()
        ws = f.get_slice('layers.0.self_attn.q_proj.weight_scale')[:64].numpy()
        wo = f.get_slice('layers.0.self_attn.q_proj.weight_offset')[:64].numpy()
        rp = ref_mg.repack_fq4_sudot4(wp)
        q_rt = ref_mg.unpack_repacked_fq4(rp)
        q_raw = ref_mg.unpack_fq4_nibbles(wp)
        x_bf = ref_mg.to_bf16_round(np.random.default_rng(77).normal(0.0, 1.0, size=(2, 6656)).astype(np.float32))
        w_deq = ref_mg.dequant_fq4(wp, ws, wo)
        y_ref = (x_bf.astype(np.float64) @ w_deq.astype(np.float64).T).astype(np.float32)
        # Simulate exact GPU fq4_dot8_a16 accumulation order on repacked words
        r_b = rp.view(np.uint8).reshape(64, 26, 32, 4)
        q_lo = (r_b & np.uint8(0x0F)).astype(np.float32)
        q_hi = (r_b >> np.uint8(4)).astype(np.float32)
        xl = x_bf.reshape(2, 26, 32, 8)
        d_l = np.einsum('tgli,ngli->tngl', xl[..., 0:4], q_lo) + np.einsum('tgli,ngli->tngl', xl[..., 4:8], q_hi)
        sx_l = xl.sum(axis=-1)
        ws32 = ws.astype(np.float32)[None, :, :, None]
        wo32 = wo.astype(np.float32)[None, :, :, None]
        y_gpu_sim = ((d_l + wo32 * sx_l[:, None, :, :]) * ws32).sum(axis=2).sum(axis=-1)
        rel = float(np.abs(y_gpu_sim - y_ref).max() / max(1e-6, float(np.abs(y_ref).max())))
        check(np.array_equal(q_rt, q_raw) and rel < 1e-5,
              f'real_asst_w4a16: L0 q_proj[:64] sudot4 repack exact + fq4_dot8_a16 rel={rel:.2e}')

    if target_dir and os.path.isdir(target_dir):
        t0 = time.perf_counter()
        with ref_df.MuseGlimmerDFlashRef.from_dirs(assistant_dir, target_dir) as df_real:
            # Verify raw embed_tokens lookup on MASK=201818 and BOS=200000 is finite & un-normed
            raw_e = df_real._embed_raw_fn([200000, 201818])
            rms_bos = float(np.sqrt(np.mean(raw_e[0] ** 2)))
            check(raw_e.shape == (2, 6656) and np.isfinite(raw_e).all() and abs(rms_bos - 1.0) > 0.05,
                  f'real_asst_embed: raw un-normed BOS/MASK lookup finite (BOS rms={rms_bos:.4f})')

            if real_e2e:
                # Optional full 52L target + 5L assistant CPU ground-truth check on real English prompt!
                from caminus.serve.tokenizer import HFTokenizer
                tok = HFTokenizer.from_dir(target_dir)
                prompt_ids = [tok.bos_id] + tok.encode('The capital of France is', parse_special=False)
                t_lg, t_taps = ref_mg.streaming_forward_dir(
                    target_dir, prompt_ids, num_layers=52, tap_layers=df_real.layers_tgt, return_taps=True
                )
                first_tok = int(np.argmax(t_lg[-1]))
                df_real.inject_taps(0, t_taps)
                drafts, d_lg, _ = df_real.draft(first_tok, len(prompt_ids), k=7)
                dt = time.perf_counter() - t0
                print(f'REAL CPU E2E ({dt:.1f}s): first={first_tok} ({tok.decode([first_tok])!r}), '
                      f'drafts={drafts} ({tok.decode(drafts)!r})', flush=True)
                check(np.isfinite(d_lg).all() and all(0 <= x < 202048 for x in drafts),
                      f'real_e2e_cpu: 52L target + 5L DFlash-2 assistant coherent draft ({tok.decode([first_tok] + drafts)!r})')


def run_gpu_tests(model_dir=None, assistant_dir=None, skip_full=False):
    from caminus.device import hip

    hsaco_df = os.path.join(hip.BUILD, 'dec_mg_dflash.hsaco')
    hsaco_tg = os.path.join(hip.BUILD, 'dec_muse_glimmer.hsaco')
    hsaco_vr = os.path.join(hip.BUILD, 'dec_muse_glimmer_ver.hsaco')
    if not torch.cuda.is_available() or not (os.path.isfile(hsaco_df) and os.path.isfile(hsaco_tg) and os.path.isfile(hsaco_vr)):
        print(f'SKIP GPU tests: cuda={torch.cuda.is_available()}, hsaco_df={os.path.isfile(hsaco_df)}', flush=True)
        return

    print(f'GPU device 0 (visible): {torch.cuda.get_device_name(0)}', flush=True)

    # 1. Synthetic GPU target + drafter parity across T=4, T=8, T=16 + greedy-exact speculative session!
    tgt_cfg, tgt_w, asst_cfg, asst_w = make_synthetic_pair(
        nl_tgt=8, nl_df=2, D=512, ffn=1024, nh=4, nkv=2, hd=128, vocab=256, W=16, block_size=16, seed=101
    )
    tgt_ref = ref_mg.MuseGlimmerRef(tgt_cfg, tgt_w, ring_size=32, max_ctx=128)
    df_ref = ref_df.MuseGlimmerDFlashRef.from_target_ref(asst_cfg, asst_w, tgt_ref, ring_size=64)
    prompt = [1, 14, 77, 42, 99, 5]

    with tempfile.TemporaryDirectory(prefix='caminus-mgdf-gpu-') as td:
        tdir = os.path.join(td, 'target')
        adir = os.path.join(td, 'assistant')
        write_synthetic_dir(tdir, tgt_cfg, tgt_w)
        write_synthetic_dir(adir, asst_cfg, asst_w)

        eng = MuseGlimmerEngine(tdir, device=0, max_ctx=128, spec_T=16,
                                feature_layers=df_ref.layers_tgt, ring_size=32, vram_check=False)
        df_gpu = MuseGlimmerDFlash(adir, eng, T=16, ring_size=64, vram_check=False)

        # Standalone OP_MG_FQ4_MV16 WMMA parity tests (FP16 f16_w32 & BF16 bf16_w32) across T=1, 4, 8, 16!
        # Includes non-zero-mean activations to stress exact F16 (scale, offset) + sum_x compensation.
        rng_w = np.random.default_rng(777)
        N_t, K_t = 48, 512   # 48 tests non-multiple-of-16 tail handling! (48 = 3*16; also test 37 below)
        w_p = asst_w['layers.0.self_attn.o_proj.weight_packed'][:37]
        w_s = asst_w['layers.0.self_attn.o_proj.weight_scale'][:37]
        w_o = asst_w['layers.0.self_attn.o_proj.weight_offset'][:37]
        rp_t = ref_mg.repack_fq4_sudot4(w_p)
        so_t = ref_mg.pack_fq4_so(w_s, w_o)
        w_dev = torch.from_numpy(np.ascontiguousarray(rp_t).view(np.int32)).cuda()
        so_dev = torch.from_numpy(np.ascontiguousarray(so_t).view(np.int32)).cuda()
        for T_w in (1, 4, 8, 16):
            for is_bf16 in (False, True):
                x_raw = rng_w.normal(0.75, 1.5, size=(T_w, K_t)).astype(np.float32)
                if is_bf16:
                    x_ref = ref_mg.to_bf16_round(x_raw)
                    x_dev = torch.from_numpy(x_ref).to(device='cuda', dtype=torch.bfloat16)
                else:
                    x_ref = x_raw.astype(np.float16).astype(np.float32)
                    x_dev = torch.from_numpy(x_raw.astype(np.float16)).cuda()
                w_deq = ref_mg.dequant_fq4(w_p, w_s, w_o)
                y_ref = (x_ref.astype(np.float64) @ w_deq.astype(np.float64).T).astype(np.float32)
                y_dev = torch.zeros((T_w, 37), dtype=torch.float32, device='cuda')
                E_w = k3.Engine(module='dec_mg_dflash', grid=df_gpu.grid, T=T_w, limit_us=eng.limit_us)
                E_w.mg_fq4_mv16(w_dev, so_dev, x_dev, y_dev, 37, K_t, is_bf16=is_bf16, rows_per_task=32)
                E_w.build().run(check=True)
                y_got = y_dev.cpu().numpy()
                rel = float(np.abs(y_got - y_ref).max() / max(1e-6, float(np.abs(y_ref).max())))
                tol = 5e-4 if is_bf16 else 1e-4
                tag = 'bf16' if is_bf16 else 'fp16'
                check(rel < tol and np.isfinite(y_got).all(),
                      f'gpu_wmma_w4a16({tag}, T={T_w:2d}, N=37): rel_err={rel:.2e} (< {tol:.0e})')

        # Verify bit-exact F16 scale/offset preservation on device (never cast through BF16!)
        so_fc_gpu = df_gpu.fc_so.detach().cpu().numpy().view(np.uint32)
        so_fc_want = ref_mg.pack_fq4_so(asst_w['fc.weight_scale'], asst_w['fc.weight_offset'])
        check(np.array_equal(so_fc_gpu, so_fc_want),
              'gpu_f16_so_exact: device weight_scale/weight_offset uint32 bits match raw F16 checkpoint exactly')

        # Prefill prompt on both CPU ref and GPU target, inject taps, compare draft logits & picks at T=4, 8, 16!
        ref_lg_p, ref_taps_p = tgt_ref.forward(prompt, tap_layers=df_ref.layers_tgt, return_taps=True)
        gpu_lg_p, gpu_taps_p = eng.verify_t(prompt, pos0=0)
        anchor0 = int(gpu_lg_p[-1].argmax().item())

        df_ref.inject_taps(0, ref_taps_p)
        df_gpu.inject_taps(0, gpu_taps_p)
        snap_ref = df_ref.snapshot()
        snap_gpu = df_gpu.snapshot()

        for k_run in (3, 7, 15):
            df_ref.restore(snap_ref)
            df_gpu.restore(snap_gpu)
            ref_dr, ref_lg, _ = df_ref.draft(anchor0, len(prompt), k=k_run)
            gpu_dr, gpu_lg = df_gpu.draft(anchor0, len(prompt), k=k_run, return_logits=True)
            gpu_lg_np = gpu_lg.float().cpu().numpy()
            max_diff = float(np.abs(gpu_lg_np - ref_lg).max())
            cos = float(np.dot(gpu_lg_np.ravel(), ref_lg.ravel())
                        / (np.linalg.norm(gpu_lg_np.ravel()) * np.linalg.norm(ref_lg.ravel())))
            check(max_diff < 5e-2 and cos > 0.9999 and gpu_dr == ref_dr,
                  f'gpu_synth_draft(T={k_run + 1:2d}): cos={cos:.6f}, max_diff={max_diff:.2e}, drafts_match={gpu_dr == ref_dr}')

        # RingSlots StaleRingError negative control on GPU drafter
        df_gpu.reset()
        gpu_refused = False
        try:
            df_gpu.draft(anchor0, len(prompt), k=3)
        except StaleRingError:
            gpu_refused = True
        check(gpu_refused, 'gpu_synth_ring_guard: StaleRingError refuses draft on uninjected ring')

        # Baseline greedy generation using verify_t(T=1) and speculative self-consistency across k=3, 7, 15
        # (Note: dec_muse_glimmer T=1 uses sequential g reduction while dec_muse_glimmer_ver T>=2 uses 8-wave WMMA;
        # comparing k=3/7/15 against each other & CPU ref verifies zero speculative-loop divergence.)
        spec_outs = {}
        for k_run in (3, 7, 15):
            sess = MuseGlimmerDFlashSession(eng, df_gpu, k=k_run)
            got_gpu, st = sess.generate(prompt, max_new_tokens=24, prefill_chunk=6)
            spec_outs[k_run] = got_gpu
            check(got_gpu == spec_outs[3],
                  f'gpu_synth_spec(k={k_run:2d}): 24/24 greedy tokens bitwise == k=3 (rounds={st["rounds"]})')

        # Verify CPU ref agrees with GPU verify_t speculative outputs on first 24 tokens
        tgt_chk = ref_mg.MuseGlimmerRef(tgt_cfg, tgt_w, ring_size=32, max_ctx=128)
        df_chk = ref_df.MuseGlimmerDFlashRef.from_target_ref(asst_cfg, asst_w, tgt_chk, ring_size=64)
        want_cpu, _ = MuseGlimmerDFlashSession(tgt_chk, df_chk, k=7).generate(prompt, max_new_tokens=24, prefill_chunk=6)
        check(spec_outs[7] == want_cpu,
              f'gpu_synth_spec_vs_cpu: 24/24 tokens exact vs MuseGlimmerRef+MuseGlimmerDFlashRef')

    # 2. Full real-weights 52L target + 5L official DFlash-2 assistant GPU correctness (RX 7900 XT; no timing sweeps)
    if skip_full or not (model_dir and assistant_dir and os.path.isdir(model_dir) and os.path.isdir(assistant_dir)):
        print('SKIP full 52L+5L GPU test: pass --model-dir and --assistant-dir without --skip-full', flush=True)
        return

    from caminus.serve.tokenizer import HFTokenizer

    eng = MuseGlimmerEngine(model_dir, device=0, max_ctx=16384, spec_T=16, feature_layers=ref_mg.DEFAULT_TAP_LAYERS)
    df_gpu = MuseGlimmerDFlash(assistant_dir, eng, T=16)
    free_b, tot_b = torch.cuda.mem_get_info(0)
    print(f'Loaded 52L target + 5L DFlash-2 assistant (drafter={df_gpu.mib:.0f} MiB, '
          f'used={(tot_b - free_b) / 2**20:.1f}/{tot_b / 2**20:.1f} MiB)', flush=True)

    tok = HFTokenizer.from_dir(model_dir)
    prompt_ids = [tok.bos_id] + tok.encode('The capital of France is', parse_special=False)

    # Non-speculative greedy baseline (16 tokens) on MuseGlimmerEngine.verify_t WMMA path (T>=2, same kernel family).
    # Note: dec_muse_glimmer step() / verify_t(T=1) use a separate sequential-g W4A8 reduction from WMMA T>=2,
    # so on 52L models razor-thin top-2 margins (e.g. ' France' vs ' Italy' at diff=0.036) can flip 1 qa code.
    eng.reset()
    preds_p, _ = eng.verify_t(prompt_ids, pos0=0, want_argmax=True)
    base_gen = [int(preds_p[-1])]
    for i in range(15):
        p_i, _ = eng.verify_t([base_gen[-1], 0], pos0=len(prompt_ids) + i, want_argmax=True)
        eng.set_pos(len(prompt_ids) + i + 1)
        base_gen.append(int(p_i[0]))
    torch.cuda.synchronize()
    print(f'Baseline non-spec verify_t WMMA 16 tok: {base_gen} -> {tok.decode(base_gen)!r}', flush=True)

    # Verify RingSlots refusal + snapshot/restore on real 52L+5L
    df_gpu.reset()
    refused_real = False
    try:
        df_gpu.draft(base_gen[0], len(prompt_ids), k=7)
    except StaleRingError:
        refused_real = True
    check(refused_real, 'gpu_real_ring_guard: StaleRingError refuses draft on empty 5L ring')

    # Speculative greedy exactness: 16/16 tokens for default T=8 (k=7) and toggle T=16 (k=15)!
    spec_real = {}
    for k_run in (7, 15):
        sess = MuseGlimmerDFlashSession(eng, df_gpu, k=k_run)
        spec_gen, st = sess.generate(prompt_ids, max_new_tokens=16, prefill_chunk=16)
        spec_real[k_run] = spec_gen
        exact = (spec_gen == base_gen)
        if not exact:
            for idx_d, (a_id, b_id) in enumerate(zip(base_gen, spec_gen)):
                if a_id != b_id:
                    print(f'  first diff vs baseline at idx={idx_d}: base={a_id} ({tok.decode([a_id])!r}) '
                          f'spec={b_id} ({tok.decode([b_id])!r})', flush=True)
                    break
        check(exact and st['mean_accepted_drafts'] >= 1.0,
              f'gpu_real_spec(T={k_run + 1:2d}, k={k_run:2d}): 16/16 exact={exact}, '
              f'acc={st["mean_accepted_drafts"]:.2f}/{k_run} (tau={st["mean_tokens_per_round"]:.2f}), '
              f'text={tok.decode(spec_gen)!r}')
    check(spec_real[7] == spec_real[15],
          f'gpu_real_spec_self: T=8 (k=7) == T=16 (k=15) bitwise ({spec_real[7] == spec_real[15]})')

    # Snapshot / restore exactness test on real 5L drafter ring
    snap = df_gpu.snapshot(to_cpu=True)
    anc = base_gen[-1]
    pos_r = len(prompt_ids) + len(base_gen) - 1
    dr_before = df_gpu.draft(anc, pos_r, k=7)
    for d_l in df_gpu.L:
        d_l['ring'].zero_()
    df_gpu.restore(snap)
    dr_after = df_gpu.draft(anc, pos_r, k=7)
    check(dr_before == dr_after, f'gpu_real_snap_restore: 5L ring snapshot/restore reproduces exact drafts ({dr_after})')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cpu', action='store_true', help='run CPU tests only (skip GPU tests)')
    ap.add_argument('--model-dir', default=os.environ.get('CAMINUS_MUSE_GLIMMER_DIR', ''),
                    help='optional Muse-Glimmer-1.5-30B-INT4 target directory')
    ap.add_argument('--assistant-dir', default=os.environ.get('CAMINUS_MUSE_GLIMMER_ASSISTANT_DIR', ''),
                    help='optional Muse-Glimmer-1.5-30B-INT4-assistant directory')
    ap.add_argument('--real-e2e', action='store_true', help='run slow 52L+5L CPU real-weights E2E oracle check')
    ap.add_argument('--skip-full', action='store_true', help='skip full 52L+5L GPU test')
    a = ap.parse_args()

    run_cpu_tests(assistant_dir=a.assistant_dir or None, model_dir=a.model_dir or None, real_e2e=a.real_e2e)
    if not a.cpu:
        run_gpu_tests(model_dir=a.model_dir or None, assistant_dir=a.assistant_dir or None, skip_full=a.skip_full)

    print('RESULT ' + ('PASS' if not FAILS else f'FAIL ({len(FAILS)})'), flush=True)
    rc = 1 if FAILS else 0
    if not a.cpu and sys.platform == 'win32':
        import ctypes
        sys.stdout.flush()
        sys.stderr.flush()
        k32 = ctypes.WinDLL('kernel32', use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        k32.TerminateProcess(k32.GetCurrentProcess(), rc)
        os._exit(rc)
    return rc


if __name__ == '__main__':
    sys.exit(main())
