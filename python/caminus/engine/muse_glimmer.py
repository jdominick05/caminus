"""Muse-Glimmer-1.5-30B-INT4 persistent K3 inference engine (kernels/dec_muse_glimmer.hip,
kernels/ops_muse_glimmer.h, kernels/quant_fq4.h) with DFlash-2 residual tap capture and
T = 1..16 parallel verify support.

Architecture summary (text language model, Shards 1-3 only; Shard 4 vision encoder skipped):
  - 418 fractional_q4 (g=256) matrices (embed_tokens, 52 layers x 8 projections, lm_head)
    repacked into sudot4-friendly uint32 [N, K/8] + interleaved fp16 (scale, offset) uint32 [N, K/256].
  - embed_tokens kept RAW on device (embed_norm applied dynamically in OP_MG_EMB) so the official
    DFlash-2 assistant (#515) can read raw un-normed embeddings and lm_head in place.
  - Dynamic per-token symmetric RTNE INT8 activations with per-group sum_qa[K/256].
  - 52 decoder layers: 39 SWA layers (il % 4 != 3, rotate_half RoPE theta=500000, BF16 ring RING=4096,
    window W=2048) + 13 Global NoPE layers (il % 4 == 3, NO RoPE, fractional_q4 g=32 KV cache along
    head_dim: 320 B/pos/layer).
  - Residual tap capture on entering layers (1, 13, 25, 37, 49) into tap_buf [T, 5, 6656] fp16.
  - Final model.language_model.norm uses standard RMSNorm (* w, NO + 1.0), followed by lm_head,
    output_multiplier (0.19611613513818404), and final_logit_softcapping (20.0 * tanh(x / 20.0)).
"""
import contextlib
import json
import math
import os
import sys

import numpy as np
import torch

from .. import ref_muse_glimmer as ref_mg
from ..device import capacity
from . import k3, upload

MODULE = 'dec_muse_glimmer'
MODULE_VER = 'dec_muse_glimmer_ver'
SWA_RING_SIZE = ref_mg.SWA_RING_SIZE
DEFAULT_TAP_LAYERS = ref_mg.DEFAULT_TAP_LAYERS


class _ShapeProxy:
    """Minimal shape proxy for m.T['token_embd.weight'] / m.T['output.weight'] (KPassOnly / K3Session contract)."""
    __slots__ = ('shape',)

    def __init__(self, shape):
        self.shape = tuple(int(x) for x in shape)


def _fq4_mat_bytes(nrows, ncols):
    """Device bytes of one fractional_q4 g=256 matrix: packed uint4 + interleaved fp16 (scale, offset)."""
    return int(nrows) * (int(ncols) // 2) + int(nrows) * (int(ncols) // 256) * 4


def _projection_bytes(cfg, max_ctx, spec_T=1, ring_size=SWA_RING_SIZE, n_taps=5):
    """Exact device bytes allocated by MuseGlimmerEngine from config.json alone (no GPU / no weight reads)."""
    c = ref_mg.parse_muse_glimmer_config(cfg)
    D, ffn, nl = c['hidden_size'], c['intermediate_size'], c['num_hidden_layers']
    nh, nkv, hd, vocab = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim'], c['vocab_size']
    n_swa = sum(1 for lt in c['layer_types'] if lt == 'sliding_attention')
    n_glob = nl - n_swa

    # 418 fractional_q4 g=256 matrices: embed_tokens, lm_head, and nl x (q, k, v, gate, o, mlp_gate, mlp_up, mlp_down)
    q_dim, kv_dim = nh * hd, nkv * hd
    layer_fq4 = (
        _fq4_mat_bytes(2 * q_dim + 2 * kv_dim, D)  # fused q/k/v/gate
        + _fq4_mat_bytes(D, q_dim)                 # o_proj
        + _fq4_mat_bytes(2 * ffn, D)               # fused mlp gate/up
        + _fq4_mat_bytes(D, ffn)                   # mlp down_proj
    )
    weights = 2 * _fq4_mat_bytes(vocab, D) + nl * layer_fq4
    norms = (4 * nl + 1) * D * 4                   # FP32 norms

    # KV caches
    kv_rows = int(max_ctx) + max(1, int(spec_T)) - 1
    swa_bytes = n_swa * int(ring_size) * (2 * kv_dim * 2)              # BF16 ring (1024 B/slot/layer)
    glob_bytes = n_glob * kv_rows * (2 * nkv * k3.MG_KV_HEAD_BYTES)    # FQ4 g=32 (320 B/row/layer)

    # Scratch + tap_buf + logits for T=1 and optional spec_T verify tape
    T_tot = 1 + (int(spec_T) if int(spec_T) > 1 else 0)
    qkvg_dim = 2 * q_dim + 2 * kv_dim
    scratch = T_tot * (
        (4 * D + qkvg_dim + q_dim + 2 * ffn + max(D, q_dim, ffn) + vocab) * 4
        + (D + q_dim + ffn)
        + 3 * k3.MG_ACT_META_BYTES
        + int(n_taps) * D * 2
    ) + 2 * 1024 * 1024
    return weights + norms + swa_bytes + glob_bytes + scratch


class _VerifyTape:
    """One built K3 tape + scratch buffers for a specific token count T (1..16) sharing the engine's weights & KV."""

    def __init__(self, eng, T, module, grid):
        self.eng = eng
        self.T = int(T)
        self.module = module
        self.grid = int(grid)
        D, ffn, nh, nkv, hd, vocab = eng.D, eng.ffn, eng.nh, eng.nkv, eng.hd, eng.vocab
        q_dim = nh * hd
        kv_dim = nkv * hd
        qkvg_stride = 2 * q_dim + 2 * kv_dim
        gate_offset = q_dim + 2 * kv_dim
        n_taps = len(eng.tap_layers)
        tap_map = {il: idx for idx, il in enumerate(eng.tap_layers)}

        B = lambda shape, dt=torch.float32: torch.zeros(shape, dtype=dt, device=eng.device_obj)
        s = self.buf = dict(
            x=B((self.T, D)),
            h_tmp=B((self.T, max(D, q_dim, ffn))),
            qkvg=B((self.T, qkvg_stride)),
            attn_out=B((self.T, q_dim)),
            o_out=B((self.T, D)),
            gu_out=B((self.T, 2 * ffn)),
            down_out=B((self.T, D)),
            qa_d=B((self.T, D), torch.int8),
            qa_attn=B((self.T, q_dim), torch.int8),
            qa_ffn=B((self.T, ffn), torch.int8),
            meta_d=B((self.T, k3.MG_ACT_META_BYTES), torch.uint8),
            meta_attn=B((self.T, k3.MG_ACT_META_BYTES), torch.uint8),
            meta_ffn=B((self.T, k3.MG_ACT_META_BYTES), torch.uint8),
            logits=B((self.T, vocab)),
        )
        self.tap_buf = B((self.T, n_taps, D), torch.float16) if n_taps > 0 else None
        # Staging block (48 x int32): [0..15] E.params ([1]=commit), [16..31] tok_ids[0..15], [32] pos0
        self.hstage = torch.zeros(48, dtype=torch.int32, pin_memory=True)
        self.dstage = B(48, torch.int32)
        self.toks = self.dstage[16:16 + self.T]
        self.pos = self.dstage[32:33]

        E = self.E = k3.Engine(module=module, grid=grid, T=self.T, limit_us=eng.limit_us)
        E.params = self.dstage[0:16]
        E._guard_pos(self.pos, eng.kv_rows)

        self.seg_names = {}

        def named(si, name):
            self.seg_names[si] = name
            return si

        prev = named(
            E.mg_emb(eng.embed_packed, eng.embed_so, self.toks, s['x'], vocab, D,
                     eps=eng.eps, apply_norm=True),
            'embed_tokens',
        )
        attn_scale = 1.0 / math.sqrt(float(hd))

        for il, d in enumerate(eng.L):
            p = f'L{il}.'
            prev_post_w = None if il == 0 else eng.L[il - 1]['post_ffn_ln']
            prev_delta = None if il == 0 else s['down_out']
            is_tapped = il in tap_map
            tap_out = self.tap_buf if is_tapped else None
            tap_stride = n_taps * D if is_tapped else 0
            tap_offset = tap_map[il] * D if is_tapped else 0

            # 1. Optional prev post-ffn add + optional DFlash-2 tap + input_layernorm (Centered) + RTNE int8 quant
            rq_in = named(E.mg_rms_quant(
                s['x'], d['input_ln'], s['h_tmp'], s['qa_d'], s['meta_d'], D,
                norm_eps=eng.eps, centered=True, delta=prev_delta, post_w=prev_post_w,
                post_eps=eng.post_eps, tap_out=tap_out, tap_stride=tap_stride, tap_offset=tap_offset,
                dep=prev,
            ), p + 'input_ln_q')

            # 2. Fused Q/K/V/gate projection
            mqkvg = named(E.mg_fq4_mv(
                d['qkvg_w'], d['qkvg_so'], s['qa_d'], s['meta_d'], s['qkvg'],
                qkvg_stride, D, rows_per_task=eng.rpt_attn, dep=rq_in,
            ), p + 'qkvg_proj')

            # 3. Weightless QK-norm + (SWA RoPE & BF16 ring append | Global NoPE FQ4 g=32 KV append)
            is_global = not d['is_swa']
            qk_kv = named(E.mg_qk_rope_kv(
                s['qkvg'], d['kv'], self.pos, nh, nkv, hd, qkvg_stride,
                qk_scale=eng.qk_scale, eps=eng.eps, is_global=is_global,
                rope_inv_freq=None if is_global else eng.rope_inv_freq,
                ring_mask=eng.ring_mask, dep=mqkvg,
            ), p + ('qk_nope_kv' if is_global else 'qk_rope_kv'))

            # 4. Causal attention
            if d['is_swa']:
                att = named(E.mg_attn_swa(
                    s['qkvg'], d['kv'], self.pos, s['attn_out'], nh, nkv, hd, qkvg_stride,
                    window=eng.W, ring_mask=eng.ring_mask, scale=attn_scale, dep=qk_kv,
                ), p + 'attn_swa')
            else:
                att = named(E.mg_attn_global_q4(
                    s['qkvg'], d['kv'], self.pos, s['attn_out'], nh, nkv, hd, qkvg_stride,
                    scale=attn_scale, dep=qk_kv,
                ), p + 'attn_global_q4')

            # 5. Gated attention output + RTNE int8 quant -> o_proj
            gq = named(E.mg_gate_quant(
                s['attn_out'], s['qkvg'], s['h_tmp'], s['qa_attn'], s['meta_attn'],
                q_dim, qkvg_stride, gate_offset, dep=att,
            ), p + 'gate_q')
            mo = named(E.mg_fq4_mv(
                d['o_w'], d['o_so'], s['qa_attn'], s['meta_attn'], s['o_out'],
                D, q_dim, rows_per_task=eng.rpt_attn, dep=gq,
            ), p + 'o_proj')

            # 6. Post-attention CenteredRMSNorm add + pre-feedforward CenteredRMSNorm + RTNE int8 quant
            rq_ffn = named(E.mg_rms_quant(
                s['x'], d['pre_ffn_ln'], s['h_tmp'], s['qa_d'], s['meta_d'], D,
                norm_eps=eng.eps, centered=True, delta=s['o_out'], post_w=d['post_attn_ln'],
                post_eps=eng.post_eps, dep=mo,
            ), p + 'pre_ffn_ln_q')

            # 7. Fused MLP gate/up -> SwiGLU + RTNE int8 quant -> down_proj
            mgu = named(E.mg_fq4_mv(
                d['mlp_gu_w'], d['mlp_gu_so'], s['qa_d'], s['meta_d'], s['gu_out'],
                2 * ffn, D, rows_per_task=eng.rpt_mlp, dep=rq_ffn,
            ), p + 'mlp_gu_proj')
            swq = named(E.mg_swiglu_quant(
                s['gu_out'], s['h_tmp'], s['qa_ffn'], s['meta_ffn'], ffn, dep=mgu,
            ), p + 'swiglu_q')
            prev = named(E.mg_fq4_mv(
                d['mlp_down_w'], d['mlp_down_so'], s['qa_ffn'], s['meta_ffn'], s['down_out'],
                D, ffn, rows_per_task=eng.rpt_down, dep=swq,
            ), p + 'mlp_down_proj')

        # Final post-ffn CenteredRMSNorm add + StandardRMSNorm (* w, NO + 1.0) + RTNE int8 quant
        last_post_w = eng.L[-1]['post_ffn_ln'] if eng.L else None
        last_delta = s['down_out'] if eng.L else None
        rq_fin = named(E.mg_rms_quant(
            s['x'], eng.final_norm, s['h_tmp'], s['qa_d'], s['meta_d'], D,
            norm_eps=eng.eps, centered=False, delta=last_delta, post_w=last_post_w,
            post_eps=eng.post_eps, dep=prev,
        ), 'final_norm_q')

        # LM head + output_multiplier + final_logit_softcapping (20.0)
        named(E.mg_fq4_mv(
            eng.lm_head_packed, eng.lm_head_so, s['qa_d'], s['meta_d'], s['logits'],
            vocab, D, rows_per_task=eng.rpt_head, rs=eng.out_mult, softcap=eng.softcap,
            dep=rq_fin,
        ), 'lm_head')

        E.build()
        self.d_max = (torch.zeros(self.T, device=eng.device_obj),
                      torch.zeros(self.T, dtype=torch.int64, device=eng.device_obj))
        self.h_max = (torch.zeros(self.T, pin_memory=True),
                      torch.zeros(self.T, dtype=torch.int64, pin_memory=True))
        self.h_st = torch.zeros(k3.STATUS_WORDS, dtype=torch.int32, pin_memory=True)
        self.ev_done = torch.cuda.Event()


class MuseGlimmerEngine:
    """Single-card persistent K3 engine for Muse-Glimmer-1.5-30B-INT4 (Shards 1-3) with DFlash-2 tap export."""
    TAPE_MIB = 32

    def __init__(self, path, device=0, max_ctx=4096, limit_us=400_000, module=MODULE, per_wgp='card',
                 rpt_attn=32, rpt_mlp=64, rpt_down=32, rpt_head=64, vram_check=True, vram_extra_mib=0.0,
                 max_retries=3, spec_T=1, feature_layers=DEFAULT_TAP_LAYERS, ring_size=SWA_RING_SIZE,
                 debug_layers=None):
        if not os.path.isdir(path):
            raise ValueError(f'MuseGlimmerEngine: {path!r} is not a HuggingFace model directory')
        if isinstance(max_ctx, bool) or not isinstance(max_ctx, (int, np.integer)) or int(max_ctx) < 1:
            raise ValueError(f'MuseGlimmerEngine: max_ctx {max_ctx!r} must be a positive int')
        if isinstance(spec_T, bool) or not isinstance(spec_T, (int, np.integer)) or not 1 <= int(spec_T) <= k3.MG_MAX_VER_T:
            raise ValueError(f'MuseGlimmerEngine: spec_T {spec_T!r} must be in 1..{k3.MG_MAX_VER_T}')
        if module not in k3.MG_MODULES:
            raise ValueError(f'MuseGlimmerEngine: module {module!r} not in {k3.MG_MODULES}')
        if int(ring_size) < 1 or (int(ring_size) & (int(ring_size) - 1)) != 0:
            raise ValueError(f'MuseGlimmerEngine: ring_size={ring_size} must be a power of two')

        self.path = path
        self.cfg = cfg = ref_mg.parse_muse_glimmer_config(path)
        self.D = cfg['hidden_size']
        self.ffn = cfg['intermediate_size']
        self.nl = cfg['num_hidden_layers']
        self.nh = cfg['num_attention_heads']
        self.nkv = cfg['num_key_value_heads']
        self.hd = cfg['head_dim']
        self.vocab = cfg['vocab_size']
        self.W = cfg['sliding_window']
        self.eps = cfg['rms_norm_eps']
        self.post_eps = cfg['post_norm_eps']
        self.qk_scale = cfg['qk_scale_factor']
        self.out_mult = cfg['output_multiplier']
        self.softcap = cfg['final_logit_softcapping']
        self.rope_theta = cfg['rope_theta']
        self.layer_types = list(cfg['layer_types'])
        self.layer_rope_theta = list(cfg['layer_rope_theta'])
        self.bos_id = cfg['bos_token_id']
        self.eos_ids = cfg['eos_token_ids']
        self.pad_id = cfg['pad_token_id']

        if self.D % 256 != 0 or self.ffn % 256 != 0 or (self.nh * self.hd) % 256 != 0:
            raise ValueError(f'MuseGlimmerEngine: D={self.D}, ffn={self.ffn}, nh*hd={self.nh * self.hd} must be multiples of 256')
        if self.hd != 128 or self.nh % self.nkv != 0:
            raise ValueError(f'MuseGlimmerEngine: expected head_dim=128 and nh % nkv == 0, got {self.nh}/{self.nkv}/{self.hd}')

        self.nl_build = self.nl if debug_layers is None else int(debug_layers)
        if not 1 <= self.nl_build <= self.nl:
            raise ValueError(f'MuseGlimmerEngine: debug_layers={debug_layers} outside 1..{self.nl}')

        fl = [int(l) for l in (feature_layers or ()) if 0 <= int(l) < self.nl_build]
        if len(set(fl)) != len(fl):
            raise ValueError(f'MuseGlimmerEngine: duplicate feature_layers {fl}')
        self.tap_layers = tuple(fl)
        self.feature_layers = list(fl)
        self.feature_card = 0

        self.dev = int(device)
        self.devs = [self.dev]
        self.device_obj = torch.device('cuda', self.dev)
        self.ntok = 1
        self.spec_T = int(spec_T)
        self.max_ctx = int(max_ctx)
        self.kv_rows = self.max_ctx + self.spec_T - 1
        self.ring_size = int(ring_size)
        if self.ring_size <= 0 or (self.ring_size & (self.ring_size - 1)) != 0:
            raise ValueError(f'MuseGlimmerEngine: ring_size={self.ring_size} must be a positive power of two')
        if self.ring_size < self.W + max(1, self.spec_T) - 1:
            raise ValueError(
                f'MuseGlimmerEngine: ring_size={self.ring_size} too small for window W={self.W} and spec_T={self.spec_T} '
                f'(need >= {self.W + max(1, self.spec_T) - 1} so parallel verify cannot overwrite live SWA slots)'
            )
        self.ring_mask = self.ring_size - 1
        self.limit_us = int(limit_us)
        self.module = str(module)
        self.model_tag = 'muse_glimmer'
        self.per_wgp = per_wgp
        self.rpt_attn = int(rpt_attn)
        self.rpt_mlp = int(rpt_mlp)
        self.rpt_down = int(rpt_down)
        self.rpt_head = int(rpt_head)

        self.vram_mib = _projection_bytes(cfg, self.max_ctx, self.spec_T, self.ring_size, len(self.tap_layers)) / 2 ** 20 + 256.0
        self.h2d = upload.Uploader(
            [self.dev], upload.mode_of(), upload.UploadLog.from_env(),
            what=f'MuseGlimmerEngine {os.path.basename(os.path.normpath(path))}',
        )
        if vram_check:
            capacity.check(
                [self.dev], [self.vram_mib + float(vram_extra_mib)],
                f'MuseGlimmerEngine {os.path.basename(os.path.normpath(path))} '
                f'(max_ctx {self.max_ctx}: {self.vram_mib:.0f} MiB + {float(vram_extra_mib):.0f} MiB after it)',
            )

        torch.cuda.set_device(self.dev)
        if self.per_wgp == 'card':
            self.per_wgp = k3.card_per_wgp()
        else:
            self.per_wgp = int(self.per_wgp)

        # Serving / K3Session / PromptCache contract attributes
        self.pos_host = 0
        self.swa_max_written = -1
        self.last_T = 0
        self.max_retries = int(max_retries)
        self.bails = []
        self.fresh = True
        self.poisoned = None
        self.broken = None
        self._broken_error = k3.NonFiniteLogits
        self.seq = 0
        self.token = 0
        self._tok = False
        self._during = None
        self.qsa = False
        self.qsa_limit = None
        self.qsa_from = None
        self.idx_cache = False
        self.dual = False
        self.local_only = True
        self.ple_layers = None
        self.gdn_keys = 0
        self.moe_blocks = 0
        self.vocab_share = 1.0
        self.verify_tapes = {}

        with torch.cuda.device(self.dev):
            self._load_logged()
            self._build_tapes()

    @staticmethod
    def projection_mib(path, max_ctx=4096, spec_T=1, ring_size=SWA_RING_SIZE, n_taps=5):
        """Estimated VRAM MiB from config.json alone (0 GPU, 0 weight reads)."""
        cfg = ref_mg.parse_muse_glimmer_config(path)
        return _projection_bytes(cfg, max_ctx, spec_T=spec_T, ring_size=ring_size, n_taps=n_taps) / 2 ** 20 + 256.0

    @staticmethod
    def swa_ring_mib(path, ring_size=SWA_RING_SIZE):
        """MiB of all SWA BF16 ring caches (checkpoint state per slot)."""
        c = ref_mg.parse_muse_glimmer_config(path)
        n_swa = sum(1 for lt in c['layer_types'] if lt == 'sliding_attention')
        return n_swa * int(ring_size) * (2 * c['num_key_value_heads'] * c['head_dim'] * 2) / 2 ** 20

    @staticmethod
    def kv_pos_mib(path):
        """MiB per context position of all Global NoPE fractional_q4 g=32 KV layers."""
        c = ref_mg.parse_muse_glimmer_config(path)
        n_glob = sum(1 for lt in c['layer_types'] if lt != 'sliding_attention')
        return n_glob * (2 * c['num_key_value_heads'] * k3.MG_KV_HEAD_BYTES) / 2 ** 20

    # -- Shards 1-3 streaming weight loader (never touches Shard 4 vision!) ----

    def _open_lm_shards(self, stack):
        from safetensors import safe_open

        index_path = os.path.join(self.path, 'model.safetensors.index.json')
        if os.path.isfile(index_path):
            with open(index_path, encoding='utf-8') as f:
                wmap = json.load(f)['weight_map']
            # Strictly filter to language model + lm_head tensors, skipping all vision encoder shards (Shard 4)
            lm_map = {k: v for k, v in wmap.items() if k.startswith('model.language_model.') or k.startswith('lm_head.')}
            readers = {}
            for fn in sorted(set(lm_map.values())):
                full = os.path.join(self.path, fn)
                if not os.path.isfile(full):
                    raise FileNotFoundError(f'MuseGlimmerEngine: missing LM shard {full}')
                readers[fn] = stack.enter_context(safe_open(full, framework='pt', device='cpu'))

            def get(name):
                if name not in lm_map:
                    raise KeyError(f'MuseGlimmerEngine: missing LM tensor {name!r} in {index_path}')
                return readers[lm_map[name]].get_tensor(name)

            return get, set(lm_map.keys())

        single_path = os.path.join(self.path, 'model.safetensors')
        if not os.path.isfile(single_path):
            raise FileNotFoundError(
                f'MuseGlimmerEngine: neither model.safetensors.index.json nor model.safetensors in {self.path}'
            )
        reader = stack.enter_context(safe_open(single_path, framework='pt', device='cpu'))
        keys = {k for k in reader.keys() if k.startswith('model.language_model.') or k.startswith('lm_head.')}

        def get(name):
            if name not in keys:
                raise KeyError(f'MuseGlimmerEngine: missing LM tensor {name!r} in {single_path}')
            return reader.get_tensor(name)

        return get, keys

    def _up_f32(self, t, name, n):
        a = np.ascontiguousarray(t.detach().to(device='cpu', dtype=torch.float32).numpy()).reshape(-1)
        if a.size != n:
            raise ValueError(f'MuseGlimmerEngine: {name} has {a.size} elems, expected {n}')
        return self.h2d.up(a, name, 0, 'vec')

    def _up_fq4(self, get, prefix, rows, cols, role='mat'):
        wp = get(prefix + '.weight_packed').detach().cpu().numpy()
        ws = get(prefix + '.weight_scale').detach().cpu().numpy()
        wo = get(prefix + '.weight_offset').detach().cpu().numpy()
        if wp.shape != (rows, cols // 2) or ws.shape != (rows, cols // 256) or wo.shape != (rows, cols // 256):
            raise ValueError(
                f'MuseGlimmerEngine: {prefix} shapes {wp.shape}/{ws.shape}/{wo.shape} '
                f'!= expected {(rows, cols // 2)}/{(rows, cols // 256)}'
            )
        rp = ref_mg.repack_fq4_sudot4(wp)
        del wp
        so = ref_mg.pack_fq4_so(ws, wo)
        del ws, wo
        w_dev = self.h2d.up(rp.view(np.int32), prefix + '.weight_repacked', 0, role)
        del rp
        so_dev = self.h2d.up(so.view(np.int32), prefix + '.weight_so', 0, role)
        del so
        return w_dev, so_dev

    def _up_fq4_concat(self, get, prefixes, rows_list, cols, tag):
        """Concatenate multiple fractional_q4 matrices sharing input dim K along rows and upload as one fused tensor."""
        rps, sos = [], []
        for prefix, rows in zip(prefixes, rows_list):
            wp = get(prefix + '.weight_packed').detach().cpu().numpy()
            ws = get(prefix + '.weight_scale').detach().cpu().numpy()
            wo = get(prefix + '.weight_offset').detach().cpu().numpy()
            if wp.shape != (rows, cols // 2) or ws.shape != (rows, cols // 256) or wo.shape != (rows, cols // 256):
                raise ValueError(f'MuseGlimmerEngine: {prefix} shape mismatch {wp.shape}/{ws.shape}/{wo.shape}')
            rps.append(ref_mg.repack_fq4_sudot4(wp))
            sos.append(ref_mg.pack_fq4_so(ws, wo))
            del wp, ws, wo
        rp_cat = np.ascontiguousarray(np.concatenate(rps, axis=0))
        del rps
        so_cat = np.ascontiguousarray(np.concatenate(sos, axis=0))
        del sos
        w_dev = self.h2d.up(rp_cat.view(np.int32), tag + '.weight_repacked', 0, 'mat')
        del rp_cat
        so_dev = self.h2d.up(so_cat.view(np.int32), tag + '.weight_so', 0, 'mat')
        del so_cat
        return w_dev, so_dev

    def _load(self):
        D, ffn, nh, nkv, hd, vocab = self.D, self.ffn, self.nh, self.nkv, self.hd, self.vocab
        q_dim, kv_dim = nh * hd, nkv * hd
        self.L = []
        self.state = {}
        self._pass_weight_bytes = 0

        # Precompute HF rotate_half RoPE inv_freq [hd/2] in float64 -> float32
        inv_freq_np = (1.0 / (self.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / float(hd)))).astype(np.float32)
        self.rope_inv_freq = self.h2d.up(np.ascontiguousarray(inv_freq_np), 'rope_inv_freq', 0, 'vec')

        with contextlib.ExitStack() as stack:
            get, _keys = self._open_lm_shards(stack)

            # Raw un-normed embed_tokens (shared in place with #515 DFlash-2!)
            self.embed_packed, self.embed_so = self._up_fq4(
                get, 'model.language_model.embed_tokens', vocab, D, role='emb'
            )
            self._pass_weight_bytes += _fq4_mat_bytes(1, D)

            for il in range(self.nl_build):
                p = f'model.language_model.layers.{il}'
                is_swa = (self.layer_types[il] == 'sliding_attention')
                d = {'is_swa': is_swa}
                d['input_ln'] = self._up_f32(get(f'{p}.input_layernorm.weight'), f'{p}.input_layernorm.weight', D)
                d['post_attn_ln'] = self._up_f32(
                    get(f'{p}.post_attention_layernorm.weight'), f'{p}.post_attention_layernorm.weight', D
                )
                d['pre_ffn_ln'] = self._up_f32(
                    get(f'{p}.pre_feedforward_layernorm.weight'), f'{p}.pre_feedforward_layernorm.weight', D
                )
                d['post_ffn_ln'] = self._up_f32(
                    get(f'{p}.post_feedforward_layernorm.weight'), f'{p}.post_feedforward_layernorm.weight', D
                )

                d['qkvg_w'], d['qkvg_so'] = self._up_fq4_concat(
                    get,
                    (f'{p}.self_attn.q_proj', f'{p}.self_attn.k_proj', f'{p}.self_attn.v_proj', f'{p}.self_attn.gate_proj'),
                    (q_dim, kv_dim, kv_dim, q_dim),
                    D,
                    f'{p}.self_attn.qkvg_proj',
                )
                d['o_w'], d['o_so'] = self._up_fq4(get, f'{p}.self_attn.o_proj', D, q_dim)
                d['mlp_gu_w'], d['mlp_gu_so'] = self._up_fq4_concat(
                    get,
                    (f'{p}.mlp.gate_proj', f'{p}.mlp.up_proj'),
                    (ffn, ffn),
                    D,
                    f'{p}.mlp.gate_up_proj',
                )
                d['mlp_down_w'], d['mlp_down_so'] = self._up_fq4(get, f'{p}.mlp.down_proj', D, ffn)

                if is_swa:
                    kv = torch.zeros((self.ring_size, 2 * kv_dim), dtype=torch.uint16, device=self.device_obj)
                    self.state[(0, f'swa{il}', 'swa_ring')] = kv
                else:
                    row_bytes = 2 * nkv * k3.MG_KV_HEAD_BYTES
                    kv = torch.zeros((self.kv_rows, row_bytes), dtype=torch.uint8, device=self.device_obj)
                    self.state[(0, f'g{il}', 'kv')] = kv
                d['kv'] = kv
                self.L.append(d)

                self._pass_weight_bytes += (
                    4 * D * 4
                    + _fq4_mat_bytes(2 * q_dim + 2 * kv_dim, D)
                    + _fq4_mat_bytes(D, q_dim)
                    + _fq4_mat_bytes(2 * ffn, D)
                    + _fq4_mat_bytes(D, ffn)
                )

            # Final StandardRMSNorm (* w, NO + 1.0) and lm_head (shared in place with #515 DFlash-2!)
            self.final_norm = self._up_f32(get('model.language_model.norm.weight'), 'model.language_model.norm.weight', D)
            self.lm_head_packed, self.lm_head_so = self._up_fq4(get, 'lm_head', vocab, D, role='mat')
            self._pass_weight_bytes += D * 4 + _fq4_mat_bytes(vocab, D)

        # KPassOnly / K3Session tensor shape contract (GGUF [K, N] order)
        proxy = _ShapeProxy((D, vocab))
        self.T = {'token_embd.weight': proxy, 'output.weight': proxy}

        self.wsum0 = self.weight_sums()
        self.h2d.check_sums(self.wsum0)

    def _load_logged(self):
        self.h2d.begin('MuseGlimmerEngine', self.path)
        try:
            self._load()
        except BaseException as e:
            self.h2d.failed(e)
            raise
        self.h2d.finish()

    _LAYER_WEIGHT_KEYS = (
        ('input_ln', 'input_layernorm.weight'),
        ('post_attn_ln', 'post_attention_layernorm.weight'),
        ('pre_ffn_ln', 'pre_feedforward_layernorm.weight'),
        ('post_ffn_ln', 'post_feedforward_layernorm.weight'),
        ('qkvg_w', 'self_attn.qkvg_proj.weight_repacked'),
        ('qkvg_so', 'self_attn.qkvg_proj.weight_so'),
        ('o_w', 'self_attn.o_proj.weight_repacked'),
        ('o_so', 'self_attn.o_proj.weight_so'),
        ('mlp_gu_w', 'mlp.gate_up_proj.weight_repacked'),
        ('mlp_gu_so', 'mlp.gate_up_proj.weight_so'),
        ('mlp_down_w', 'mlp.down_proj.weight_repacked'),
        ('mlp_down_so', 'mlp.down_proj.weight_so'),
    )

    def weight_sums(self):
        """{tensor name: upload.word_sum(device tensor)} for post-load integrity verification."""
        with torch.cuda.device(self.dev):
            out = {
                'rope_inv_freq': upload.word_sum(self.rope_inv_freq),
                'model.language_model.embed_tokens.weight_repacked': upload.word_sum(self.embed_packed),
                'model.language_model.embed_tokens.weight_so': upload.word_sum(self.embed_so),
                'model.language_model.norm.weight': upload.word_sum(self.final_norm),
                'lm_head.weight_repacked': upload.word_sum(self.lm_head_packed),
                'lm_head.weight_so': upload.word_sum(self.lm_head_so),
            }
            for il, d in enumerate(self.L):
                p = f'model.language_model.layers.{il}.'
                for k, suffix in self._LAYER_WEIGHT_KEYS:
                    out[p + suffix] = upload.word_sum(d[k])
        return out

    # -- Tape construction (T=1 decode + cached T=2..16 verify tapes) ----

    def _build_tapes(self):
        grid = k3.resident_grid(self.module, self.per_wgp)
        self.grid = grid
        self._t1 = _VerifyTape(self, 1, self.module, grid)
        self.E = self._t1.E
        self.buf = self._t1.buf
        self.hstage = self._t1.hstage
        self.dstage = self._t1.dstage
        self.seg_names = self._t1.seg_names
        self.tap_buf = self._t1.tap_buf
        self.features = self._t1.tap_buf
        self.verify_tapes[1] = self._t1

        # Server buffers (K3Session contract)
        self.logits = self.buf['logits'].view(1, self.vocab)
        self.vh = self.vocab // 2
        self.logits_half = [self.logits[:, :self.vh], self.logits[:, self.vh:]]
        self.shard_devs = [self.dev, self.dev]
        self.d_max = self._t1.d_max
        self.h_max = self._t1.h_max
        self.h_st = self._t1.h_st
        self.ev_done = self._t1.ev_done
        self.engines = [self.E]

        if self.spec_T > 1:
            self.get_verify_tape(self.spec_T)

    def get_verify_tape(self, T):
        """Return (building and caching on first use) a T-token verify tape (1 <= T <= 16)."""
        T = int(T)
        if not 1 <= T <= k3.MG_MAX_VER_T:
            raise ValueError(f'MuseGlimmerEngine: verify T={T} outside 1..{k3.MG_MAX_VER_T}')
        if T not in self.verify_tapes:
            mod = k3.module_for(self.module, T)
            with torch.cuda.device(self.dev):
                grid = k3.resident_grid(mod, self.per_wgp)
                self.verify_tapes[T] = _VerifyTape(self, T, mod, grid)
        return self.verify_tapes[T]

    # -- Decode / verify / rewind / serving contract ----

    @property
    def staged(self):
        return int(self.hstage[32])

    def commit_max(self):
        return max(1, self.spec_T)

    def reset(self):
        """Start a new sequence at position 0; clears poisoned (broken stays sticky)."""
        self.pos_host = 0
        self.swa_max_written = -1
        self.last_T = 0
        self.seq += 1
        self.fresh = True
        self.poisoned = None

    def set_pos(self, new_pos):
        """Rewind logical position (e.g. speculative verify rejection) with SWA ring safety check."""
        new_pos = int(new_pos)
        if new_pos < 0 or new_pos > self.max_ctx:
            raise k3.ContextBoundsError(f'MuseGlimmerEngine.set_pos: {new_pos} outside [0, {self.max_ctx}]')
        if new_pos == 0:
            self.pos_host = 0
            self.swa_max_written = -1
            self.fresh = True
            return
        if self.swa_max_written >= 0:
            needed_lo = max(0, new_pos - self.W)
            oldest_valid = max(0, self.swa_max_written + 1 - self.ring_size)
            if needed_lo < oldest_valid:
                raise ValueError(
                    f'MuseGlimmerEngine.set_pos: rewind to {new_pos} needs SWA slot {needed_lo}, '
                    f'already overwritten past {oldest_valid} (max_written={self.swa_max_written})'
                )
        self.pos_host = new_pos
        self.fresh = False

    def prefetch(self, tokens, positions):
        """No-op hook for speculative decoding loop."""

    def _check(self, tokens, i0, n, commit, what):
        if self.broken:
            raise getattr(self, '_broken_error', k3.NonFiniteLogits)(f'{what}: refused: {self.broken}')
        if self.poisoned:
            raise k3.ContextBoundsError(f'{what}: refused until reset(): {self.poisoned}')
        k3.check_span(i0, n, self.kv_rows, commit=commit, ntok=self.commit_max(), what=what)
        if tokens is not None and len(tokens) < i0 + n:
            raise k3.ContextBoundsError(f'{what}: positions {i0}..{i0 + n - 1} but {len(tokens)} tokens')

    def _run_tape(self, vt, tok_list, i0, commit, want_argmax, trace=None):
        T = vt.T
        self._check(None, i0, T, commit, f'MuseGlimmerEngine(T={T})')
        for idx, tv in enumerate(tok_list):
            tv = int(tv)
            if not 0 <= tv < self.vocab:
                raise ValueError(f'MuseGlimmerEngine: token {tv} outside vocabulary ({self.vocab})')
            vt.hstage[16 + idx] = tv
        vt.hstage[32] = int(i0)
        vt.hstage[1] = int(commit)
        self.fresh = False
        self._tok = bool(want_argmax)

        for attempt in range(self.max_retries + 1):
            bad = self._pass_on(vt, i0, commit if attempt == 0 else 0, want_argmax, trace)
            if not bad:
                break
            self.bails.append((i0, attempt, bad))
            print(f'k3 muse_glimmer: a wait gave up at position {i0} (attempt {attempt + 1}), retrying: '
                  + '; '.join(bad), file=sys.stderr, flush=True)
        else:
            raise RuntimeError(f'k3 muse_glimmer: a wait gave up at position {i0} in {self.max_retries + 1} attempts: '
                               + '; '.join(bad))

        self.pos_host = i0 + T
        self.swa_max_written = max(self.swa_max_written, i0 + T - 1)
        self.last_T = T
        self.tap_buf = vt.tap_buf
        self.features = vt.tap_buf
        if want_argmax:
            return [int(vt.h_max[1][i]) for i in range(T)]
        return None

    def _pass_launch_on(self, vt, i0, commit, want_argmax, trace=None):
        self.token += 1
        vt.hstage[1] = int(commit)
        with torch.cuda.device(self.dev):
            vt.dstage.copy_(vt.hstage, non_blocking=True)
            vt.E.run(check=False) if trace is None else vt.E.run(check=False, trace=trace)
            if want_argmax:
                torch.max(vt.buf['logits'], dim=1, out=vt.d_max)
                vt.h_max[0].copy_(vt.d_max[0], non_blocking=True)
                vt.h_max[1].copy_(vt.d_max[1], non_blocking=True)
            vt.h_st.copy_(vt.E.sync[2 * k3.MAXSEG:2 * k3.MAXSEG + k3.STATUS_WORDS], non_blocking=True)
            vt.ev_done.record()

    def _pass_wait_on(self, vt, i0, want_argmax):
        vt.ev_done.synchronize()
        st = vt.h_st.tolist()
        b = k3.bounds_status(st)
        if b:
            with torch.cuda.device(self.dev):
                torch.cuda.synchronize()
                vt.E.sync.zero_()
            self.poisoned = f'the device bound guard caught an out-of-range value at pass position {i0}: {b}'
            raise k3.ContextBoundsError(f'k3 muse_glimmer: {self.poisoned}')
        if want_argmax:
            for r in range(vt.T):
                v = float(vt.h_max[0][r])
                if not math.isfinite(v):
                    self.mark_broken(f'non-finite logits (max {v}) at pass position {i0 + r}')
        if st[1]:
            with torch.cuda.device(self.dev):
                torch.cuda.synchronize()
                names = {v: k for k, v in vars(k3).items() if k.startswith('OP_')}
                rep = (f'segment {st[2]} = {names.get(vt.E.segs[st[2]].op)} '
                       f'{vt.seg_names.get(st[2], "")} (seen {st[3]}); {vt.E.stall_report()}')
                vt.E.sync.zero_()
            return [rep]
        return []

    def _pass_on(self, vt, i0, commit, want_argmax, trace=None):
        self._pass_launch_on(vt, i0, commit, want_argmax, trace)
        return self._pass_wait_on(vt, i0, want_argmax)

    # -- Public K=1 & K=T methods ----

    def step(self, tok, trace=None):
        """Run one token at pos_host; returns device fp32 logits [vocab]."""
        i0 = self.pos_host
        self._run_tape(self._t1, [int(tok)], i0, 0 if self.fresh else 1, False, trace=trace)
        return self._t1.buf['logits'][0]

    def step_token(self, tokens, i):
        """Run position i; returns greedy next token id (int)."""
        self._check(tokens, i, 1, 0 if self.fresh else 1, 'MuseGlimmerEngine.step_token')
        return self._run_tape(self._t1, [int(tokens[i])], i, 0 if self.fresh else 1, True)[0]

    def verify(self, tokens, i0, commit):
        """Run 1-token pass at i0 (K3Session contract); returns cloned fp32 logits [1, vocab]."""
        self._check(tokens, i0, 1, commit, 'MuseGlimmerEngine.verify')
        self._run_tape(self._t1, [int(tokens[i0])], i0, commit, False)
        return self.logits.clone()

    def verify_tokens(self, tokens, i0, commit):
        """Run 1-token pass at i0 (K3Session contract); returns [greedy_token_id]."""
        self._check(tokens, i0, 1, commit, 'MuseGlimmerEngine.verify_tokens')
        return self._run_tape(self._t1, [int(tokens[i0])], i0, commit, True)

    def verify_t(self, token_ids, pos0=None, commit=0, want_argmax=False):
        """Run T tokens (1 <= T <= 16) in one persistent K3 verify launch on dec_muse_glimmer_ver.

        Returns (logits [T, vocab], tap_buf [T, n_taps, D] or None) when want_argmax=False,
        or (greedy_ids [T], tap_buf [T, n_taps, D] or None) when want_argmax=True.
        """
        toks = [int(x) for x in token_ids]
        T = len(toks)
        if pos0 is None:
            pos0 = self.pos_host
        vt = self.get_verify_tape(T)
        res = self._run_tape(vt, toks, int(pos0), int(commit), bool(want_argmax))
        if want_argmax:
            return res, vt.tap_buf
        return vt.buf['logits'], vt.tap_buf

    def launch_tokens(self, tokens, i0, commit):
        """Launch T=1 pass without waiting (device sampler queues behind it); follow with finish_pass(i0, commit)."""
        self._check(tokens, i0, 1, commit, 'MuseGlimmerEngine.launch_tokens')
        tv = int(tokens[i0])
        if not 0 <= tv < self.vocab:
            raise ValueError(f'MuseGlimmerEngine: token {tv} outside vocabulary ({self.vocab})')
        self._t1.hstage[16] = tv
        self._t1.hstage[32] = int(i0)
        self._tok = False
        self.fresh = False
        self._pass_launch_on(self._t1, i0, commit, False)

    def finish_pass(self, i0, commit):
        """Wait for launch_tokens' pass, retrying on bail. Returns True if rerun."""
        bad = self._pass_wait_on(self._t1, i0, False)
        if not bad:
            self.pos_host = i0 + 1
            self.swa_max_written = max(self.swa_max_written, i0)
            self.last_T = 1
            return False
        for attempt in range(1, self.max_retries + 1):
            self.bails.append((i0, attempt - 1, bad))
            print(f'k3 muse_glimmer: a wait gave up at position {i0} (attempt {attempt}), retrying: '
                  + '; '.join(bad), file=sys.stderr, flush=True)
            bad = self._pass_on(self._t1, i0, 0, False)
            if not bad:
                self.pos_host = i0 + 1
                self.swa_max_written = max(self.swa_max_written, i0)
                self.last_T = 1
                return True
        self.bails.append((i0, self.max_retries, bad))
        raise RuntimeError(f'k3 muse_glimmer: a wait gave up at position {i0} in {self.max_retries + 1} attempts: '
                           + '; '.join(bad))

    def selfcheck(self, toks=(200000, 9906, 11, 1917, 13)):
        """Startup sanity check: run fixed tokens, assert finite logits, then reset()."""
        self.reset()
        try:
            for t in toks:
                if t >= self.vocab:
                    t = t % self.vocab
                lg = self.step(int(t))
                with torch.cuda.device(self.dev):
                    if not bool(torch.isfinite(lg).all()):
                        self.mark_broken(f'startup self-check: non-finite logits after token {t}')
        finally:
            if not self.broken:
                self.reset()

    def physics_bytes(self):
        """Per-card weight bytes read per decode pass (one card)."""
        return (float(self._pass_weight_bytes),)

    def check_replicas(self):
        return True, True

    def mark_broken(self, why, error_cls=k3.NonFiniteLogits):
        """Terminal numerical failure: refuse every later pass (reset keeps it)."""
        self.broken, self._broken_error = why, error_cls
        rep = why
        try:
            now = self.weight_sums()
            changed = [n for n, v in now.items() if self.wsum0.get(n) != v]
            if changed:
                rep += f'; weights changed on the card since load: {changed[:8]}{" ..." if len(changed) > 8 else ""}'
            else:
                rep += '; device weights match the load (not a weight corruption)'
        except Exception as e:  # noqa: BLE001 - diagnostic enrichment for an already-terminal failure
            rep += f'; the weight check failed ({type(e).__name__}: {e})'
        self.broken = rep
        raise error_cls(f'MuseGlimmerEngine: {rep}')
