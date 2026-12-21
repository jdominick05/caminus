"""Independent CPU reference oracle for Muse-Glimmer-1.5-30B-INT4 official DFlash-2 speculative drafter
(meta-models/Muse-Glimmer-1.5-30B-INT4-assistant).

Verified ground-truth math:
  - 36 fractional_q4 (g=256, W4A16 weight-only) matrices:
      fc [6656, 33280]
      layers.{0..4}.self_attn.{q_proj [4096,6656], k_proj [1024,6656], v_proj [1024,6656], o_proj [6656,4096]}
      layers.{0..4}.mlp.{gate_proj [19968,6656], up_proj [19968,6656], down_proj [6656,19968]}
      dequant: ((q + offset) * scale), low-nibble even col, HF rotate_half row order on q_proj/k_proj.
  - 45 unquantized BF16 tensors:
      hidden_norm.weight [6656], norm.weight [6656],
      layers.{0..4}.{input_layernorm, post_attention_layernorm}.weight [6656],
      layers.{0..4}.self_attn.{q_norm, k_norm}.weight [128],
      layers.{0..4}.{attention_conv, mlp_conv}.base_kernel [2, 2, 6656],
      layers.{0..4}.{attention_conv, mlp_conv}.kernel_projection.weight [1664, 6656],
      candidate_selector.hidden_projection.weight [256, 6656],
      candidate_selector.{predecessor, successor}_codebook [202048, 256].
  - Critical invariants (distinct from the target model):
      1. ALL norms use Standard Qwen3 RMSNorm (* w, NOT 1 + w), eps = 1e-5.
      2. Activations and 5-layer ring-4096 KV cache are unquantized W4A16 (BF16 / FP16), NO INT8 act quant.
      3. Draft block [anchor, MASK x k] (MASK = 201818) reads target RAW embed_tokens WITHOUT embed_norm.
      4. Output norm projects through target lm_head (fractional_q4 g=256 W4A16) with output_multiplier = 1.0
         and NO final logit softcapping.
      5. Non-causal sliding-window attention (window = 2048) over ring slots [max(0, p - W + 1), n0 + k],
         with HF rotate_half RoPE (theta = 500000.0).
      6. Block size up to 16 (k = 1..15 drafted tokens per round).
"""
import contextlib
import json
import math
import os

import numpy as np

from . import ref_muse_glimmer as ref_mg

RING_SIZE = 4096
DEFAULT_MASK_TOKEN_ID = 201818
DEFAULT_TARGET_LAYER_IDS = (1, 13, 25, 37, 49)


def parse_mg_dflash_config(dir_or_cfg):
    """Parse Muse-Glimmer DFlash-2 assistant config (from directory containing config.json or a dict)."""
    if isinstance(dir_or_cfg, (str, os.PathLike)):
        cfg_path = os.path.join(dir_or_cfg, 'config.json')
        with open(cfg_path, encoding='utf-8') as f:
            raw = json.load(f)
    else:
        raw = dict(dir_or_cfg)

    df = dict(raw.get('dflash_config') or {})
    if bool(raw.get('is_causal', False)):
        raise ValueError('Muse-Glimmer DFlash-2 config: is_causal must be False (non-causal block drafting)')

    rope_theta = float((raw.get('rope_parameters') or {}).get('rope_theta', raw.get('rope_theta', 500000.0)))
    target_layer_ids = tuple(int(v) for v in df.get('target_layer_ids', DEFAULT_TARGET_LAYER_IDS))
    return dict(
        architectures=list(raw.get('architectures') or ['DFlash2DraftModel']),
        model_type=str(raw.get('model_type', 'qwen3')),
        hidden_size=int(raw['hidden_size']),
        intermediate_size=int(raw['intermediate_size']),
        num_hidden_layers=int(raw['num_hidden_layers']),
        num_attention_heads=int(raw['num_attention_heads']),
        num_key_value_heads=int(raw['num_key_value_heads']),
        head_dim=int(raw['head_dim']),
        rms_norm_eps=float(raw.get('rms_norm_eps', 1e-5)),
        rope_theta=rope_theta,
        vocab_size=int(raw['vocab_size']),
        sliding_window=int(raw.get('sliding_window', 2048)),
        is_causal=bool(raw.get('is_causal', False)),
        block_size=int(df.get('block_size', 16)),
        mask_token_id=int(df.get('mask_token_id', DEFAULT_MASK_TOKEN_ID)),
        target_layer_ids=target_layer_ids,
        conv_kernel_size=int(df.get('conv_kernel_size', 2)),
        conv_group_size=int(df.get('conv_group_size', 16)),
        selector_rank=int(df.get('selector_rank', 256)),
        selector_top_k=int(df.get('selector_top_k', 16)),
    )


def dflash2_conv(h, dyn, base, side, ks, gs):
    """DFlash-2 dynamic depthwise short conv over a block of n tokens.

    h:    [n, C] float32
    dyn:  [n, 2 * ks * ng] float32 (layout [n, side, tap, ng], ng = C // gs)
    base: [2, ks, C] float32 (layout [side, tap, C])
    side: 0 (pre-sublayer) or 1 (post-sublayer)
    """
    h64 = np.asarray(h, dtype=np.float64)
    dyn64 = np.asarray(dyn, dtype=np.float64)
    base64 = np.asarray(base, dtype=np.float64)
    n, C = h64.shape
    ng = C // int(gs)
    coeff = dyn64.reshape(n, 2, int(ks), ng)[:, int(side)]            # [n, ks, ng]
    w = np.repeat(coeff, int(gs), axis=-1) + base64[int(side)][None]  # [n, ks, C]
    out = np.zeros_like(h64)
    for tap in range(min(int(ks), n)):
        vals = h64 if tap == 0 else np.concatenate([np.zeros((tap, C), dtype=np.float64), h64[:n - tap]], axis=0)
        out = out + w[:, tap] * vals
    return out.astype(np.float32)


def topk_total_order(logits, k):
    """Top-k per row of logits [R, V] with exact total order (value desc, id asc), matching OP_MGDF_TOPK."""
    arr = np.asarray(logits, dtype=np.float32)
    single = (arr.ndim == 1)
    if single:
        arr = arr[None, :]
    R, V = arr.shape
    k = int(k)
    if not 1 <= k <= V:
        raise ValueError(f'topk_total_order: k={k} outside [1, {V}]')
    vals = np.empty((R, k), dtype=np.float32)
    idxs = np.empty((R, k), dtype=np.int64)
    for r in range(R):
        row = arr[r]
        # Replace NaNs with -inf so finite values always win (consistent with df_key ordering on finite logits)
        clean = np.where(np.isnan(row), np.float32(-np.inf), row)
        if V <= 4096:
            order = np.lexsort((np.arange(V, dtype=np.int64), -clean))[:k]
        else:
            # Partition to threshold, keep all elements >= threshold (preserving ties at the boundary), then lexsort
            part = np.partition(-clean, k - 1)[k - 1]
            thresh = -part
            cand = np.flatnonzero(clean >= thresh)
            order = cand[np.lexsort((cand, -clean[cand]))[:k]]
        idxs[r] = order
        vals[r] = row[order]
    return (vals[0], idxs[0]) if single else (vals, idxs)


def _select_greedy_walk(last, unary, cand, gate, pred_rows_fn, succ_rows_fn):
    """DFlash-2 candidate selector greedy lattice walk for k draft positions.

    unary:        [k, topk] float32 (rows 1..k of block topk)
    cand:         [k, topk] int64   (rows 1..k of block topk token ids)
    gate:         [k, rank] float32 (rows 1..k of selector hidden projection)
    pred_rows_fn: ids -> float64 [len(ids), rank] from predecessor_codebook
    succ_rows_fn: ids -> float64 [len(ids), rank] from successor_codebook
    Returns (draft_ids [k], picks [k], scores [k, topk]).
    """
    k, kc = cand.shape
    drafts = []
    picks = []
    all_scores = np.empty((k, kc), dtype=np.float32)
    pid = int(last)
    for i in range(k):
        prev_vec = np.asarray(pred_rows_fn([pid])[0], dtype=np.float64)    # [rank]
        cond = prev_vec * np.asarray(gate[i], dtype=np.float64)            # [rank]
        succ_mat = np.asarray(succ_rows_fn(cand[i]), dtype=np.float64)     # [kc, rank]
        sc = (succ_mat @ cond + np.asarray(unary[i], dtype=np.float64)).astype(np.float32)
        all_scores[i] = sc
        # First maximum on tie (numpy argmax returns first index of maximum)
        b = int(np.argmax(sc))
        picks.append(b)
        pid = int(cand[i, b])
        drafts.append(pid)
    return drafts, picks, all_scores


class MuseGlimmerDFlashRef:
    """Independent CPU reference for Muse-Glimmer-1.5-30B-INT4 official DFlash-2 assistant.

    Supports both in-memory synthetic weights (dict) and streaming safetensors directories (from_dirs).
    """

    def __init__(self, cfg, weights, target_embed_raw_fn, target_lm_head_fn, ring_size=RING_SIZE,
                 bf16_act=True, bf16_kv=True, bf16_weights=False, _closers=()):
        self.cfg = parse_mg_dflash_config(cfg)
        self.weights = weights
        self._embed_raw_fn = target_embed_raw_fn
        self._lm_head_fn = target_lm_head_fn
        self._closers = list(_closers)
        self.ring_size = int(ring_size)
        if self.ring_size < 2 or (self.ring_size & (self.ring_size - 1)) != 0:
            raise ValueError(f'MuseGlimmerDFlashRef: ring_size={self.ring_size} must be a power of two')
        self.ring_mask = self.ring_size - 1
        self.bf16_act = bool(bf16_act)
        self.bf16_kv = bool(bf16_kv)
        self.bf16_weights = bool(bf16_weights)

        self.D = self.cfg['hidden_size']
        self.ffn = self.cfg['intermediate_size']
        self.nl = self.cfg['num_hidden_layers']
        self.nh = self.cfg['num_attention_heads']
        self.nkv = self.cfg['num_key_value_heads']
        self.hd = self.cfg['head_dim']
        self.eps = self.cfg['rms_norm_eps']
        self.rope_theta = self.cfg['rope_theta']
        self.vocab = self.cfg['vocab_size']
        self.W = self.cfg['sliding_window']
        self.block_size = self.cfg['block_size']
        self.mask_id = self.cfg['mask_token_id']
        self.layers_tgt = tuple(self.cfg['target_layer_ids'])
        self.ks = self.cfg['conv_kernel_size']
        self.gs = self.cfg['conv_group_size']
        self.rank = self.cfg['selector_rank']
        self.topk = self.cfg['selector_top_k']
        self.reset()

    def close(self):
        for c in reversed(self._closers):
            c.close()
        self._closers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def reset(self):
        self.ring_k = np.zeros((self.nl, self.ring_size, self.nkv, self.hd), dtype=np.float32)
        self.ring_v = np.zeros((self.nl, self.ring_size, self.nkv, self.hd), dtype=np.float32)
        self.injected_tags = np.full(self.ring_size, -1, dtype=np.int64)

    def snapshot(self):
        return dict(
            ring_k=self.ring_k.copy(),
            ring_v=self.ring_v.copy(),
            injected_tags=self.injected_tags.copy(),
        )

    def restore(self, snap):
        self.ring_k[:] = snap['ring_k']
        self.ring_v[:] = snap['ring_v']
        self.injected_tags[:] = snap['injected_tags']

    @classmethod
    def from_target_ref(cls, cfg, weights, target_ref, ring_size=RING_SIZE, bf16_act=True, bf16_kv=True,
                        bf16_weights=False):
        """Construct an assistant reference wired directly to an in-memory MuseGlimmerRef target
        (sharing raw un-normed embed_tokens and raw un-softcapped W4A16 lm_head)."""
        wp = target_ref.weights['lm_head.weight_packed']
        ws = target_ref.weights['lm_head.weight_scale']
        wo = target_ref.weights['lm_head.weight_offset']

        def emb_raw(ids):
            return target_ref.embed_raw(ids)

        def lm_head_w4a16(emb):
            x = ref_mg.to_bf16_round(emb) if bf16_act else np.asarray(emb, dtype=np.float32)
            w = ref_mg.dequant_fq4(wp, ws, wo, bf16_round=bf16_weights)
            # output_multiplier = 1.0 and NO final logit softcapping!
            return (x.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)

        return cls(cfg, weights, emb_raw, lm_head_w4a16, ring_size=ring_size,
                   bf16_act=bf16_act, bf16_kv=bf16_kv, bf16_weights=bf16_weights)

    @classmethod
    def from_dirs(cls, assistant_dir, target_dir, ring_size=RING_SIZE, bf16_act=True, bf16_kv=True,
                  bf16_weights=False, head_chunk=8192):
        """Streaming low-RAM CPU reference directly reading the real safetensors checkpoints on disk."""
        import torch
        from safetensors import safe_open

        cfg = parse_mg_dflash_config(assistant_dir)
        stack = contextlib.ExitStack()
        try:
            asst_path = os.path.join(assistant_dir, 'model.safetensors')
            asst_f = stack.enter_context(safe_open(asst_path, framework='pt', device='cpu'))

            # Open target shards containing embed_tokens and lm_head (never touches Shard 4 vision!)
            idx_path = os.path.join(target_dir, 'model.safetensors.index.json')
            if os.path.isfile(idx_path):
                with open(idx_path, encoding='utf-8') as f:
                    tmap = json.load(f)['weight_map']
                t_readers = {}

                def t_open(name):
                    shard = tmap[name]
                    if shard not in t_readers:
                        t_readers[shard] = stack.enter_context(
                            safe_open(os.path.join(target_dir, shard), framework='pt', device='cpu')
                        )
                    return t_readers[shard]
            else:
                t_single = stack.enter_context(
                    safe_open(os.path.join(target_dir, 'model.safetensors'), framework='pt', device='cpu')
                )

                def t_open(_name):
                    return t_single

            emb_p = t_open('model.language_model.embed_tokens.weight_packed').get_slice('model.language_model.embed_tokens.weight_packed')
            emb_s = t_open('model.language_model.embed_tokens.weight_scale').get_slice('model.language_model.embed_tokens.weight_scale')
            emb_o = t_open('model.language_model.embed_tokens.weight_offset').get_slice('model.language_model.embed_tokens.weight_offset')

            hd_p = t_open('lm_head.weight_packed').get_slice('lm_head.weight_packed')
            hd_s = t_open('lm_head.weight_scale').get_slice('lm_head.weight_scale')
            hd_o = t_open('lm_head.weight_offset').get_slice('lm_head.weight_offset')
            vocab = cfg['vocab_size']
            D = cfg['hidden_size']

            def emb_raw(ids):
                ids_list = [int(i) for i in np.asarray(ids).reshape(-1)]
                out = np.empty((len(ids_list), D), dtype=np.float32)
                for tt, tid in enumerate(ids_list):
                    out[tt] = ref_mg.dequant_fq4(
                        emb_p[tid:tid + 1].numpy(),
                        emb_s[tid:tid + 1].numpy(),
                        emb_o[tid:tid + 1].numpy(),
                        bf16_round=bf16_weights,
                    )[0]
                return out

            def lm_head_w4a16(emb):
                x = ref_mg.to_bf16_round(emb) if bf16_act else np.asarray(emb, dtype=np.float32)
                xt = torch.from_numpy(x)
                out = np.empty((x.shape[0], vocab), dtype=np.float32)
                for r0 in range(0, vocab, head_chunk):
                    r1 = min(vocab, r0 + head_chunk)
                    w_ch = ref_mg.dequant_fq4(
                        hd_p[r0:r1].numpy(), hd_s[r0:r1].numpy(), hd_o[r0:r1].numpy(), bf16_round=bf16_weights
                    )
                    out[:, r0:r1] = (xt @ torch.from_numpy(w_ch).T).numpy()
                return out

            class _SafeReaderProxy:
                """Lazy dict-like adapter over safe_open so weights are read on demand (low RAM)."""
                def __init__(self, reader):
                    self._r = reader
                    self._keys = set(reader.keys())

                def __contains__(self, k):
                    return k in self._keys

                def __getitem__(self, k):
                    t = self._r.get_tensor(k)
                    if t.dtype == torch.bfloat16:
                        return t.float().numpy()
                    return t.numpy()

                def get_rows(self, k, ids):
                    sl = self._r.get_slice(k)
                    rows = [sl[int(i):int(i) + 1].float().numpy()[0] for i in ids]
                    return np.stack(rows, axis=0)

            return cls(cfg, _SafeReaderProxy(asst_f), emb_raw, lm_head_w4a16, ring_size=ring_size,
                       bf16_act=bf16_act, bf16_kv=bf16_kv, bf16_weights=bf16_weights, _closers=(stack,))
        except BaseException:
            stack.close()
            raise

    # -- Weight access & linear ops ----------------------------------------------------------------

    def _vec(self, name):
        return np.asarray(self.weights[name], dtype=np.float32)

    def _w4a16(self, x, prefix, act_mode=None):
        """W4A16 weight-only fractional_q4 linear projection (no INT8 activation quant!)."""
        mode = ('bf16' if self.bf16_act else 'f32') if act_mode is None else act_mode
        if mode == 'bf16':
            xin = ref_mg.to_bf16_round(x)
        elif mode == 'fp16':
            xin = np.asarray(x, dtype=np.float16).astype(np.float32)
        else:
            xin = np.asarray(x, dtype=np.float32)

        wp = self.weights[prefix + '.weight_packed']
        ws = self.weights[prefix + '.weight_scale']
        wo = self.weights[prefix + '.weight_offset']
        N = wp.shape[0]
        if N <= 4096 and wp.shape[1] * 2 <= 8192:
            w = ref_mg.dequant_fq4(wp, ws, wo, bf16_round=self.bf16_weights)
            return (xin.astype(np.float64) @ w.astype(np.float64).T).astype(np.float32)

        # Chunked torch float32 matmul for large matrices (fc, mlp gate/up/down) to keep CPU fast & low RAM
        import torch
        xt = torch.from_numpy(xin.astype(np.float32))
        out = np.empty((xin.shape[0], N), dtype=np.float32)
        step = 4096
        for r0 in range(0, N, step):
            r1 = min(N, r0 + step)
            w = ref_mg.dequant_fq4(wp[r0:r1], ws[r0:r1], wo[r0:r1], bf16_round=self.bf16_weights)
            out[:, r0:r1] = (xt @ torch.from_numpy(w).T).numpy()
        return out

    def _bf16_mv(self, x, name):
        """Unquantized BF16 weight matrix [N, K] x fp32 activation [T, K] -> fp32 [T, N]."""
        w = self._vec(name)
        return (np.asarray(x, dtype=np.float64) @ w.astype(np.float64).T).astype(np.float32)

    def _codebook_rows(self, name, ids):
        if hasattr(self.weights, 'get_rows'):
            return self.weights.get_rows(name, ids).astype(np.float64)
        mat = self.weights[name]
        return np.asarray(mat[np.asarray(ids, dtype=np.int64)], dtype=np.float64)

    # -- Inject & Draft ----------------------------------------------------------------------------

    def inject(self, pos0, feats, act_mode=None):
        """Inject target features feats [n_target_layers, n, D] at logical positions pos0 .. pos0 + n - 1
        (matching caminus.ref_dflash.RefDFlash.inject layout)."""
        arr = np.asarray(feats)
        if arr.ndim != 3 or arr.shape[0] != len(self.layers_tgt) or arr.shape[2] != self.D:
            raise ValueError(
                f'MuseGlimmerDFlashRef.inject: expected [{len(self.layers_tgt)}, n, {self.D}], got {arr.shape}'
            )
        taps = np.ascontiguousarray(arr.transpose(1, 0, 2))
        return self.inject_taps(pos0, taps, act_mode=act_mode)

    def inject_taps(self, pos0, tap_buf, act_mode=None):
        """Inject target taps tap_buf [n, n_target_layers, D] (MuseGlimmerRef / MuseGlimmerEngine layout)
        at logical positions pos0 .. pos0 + n - 1."""
        arr = np.asarray(tap_buf)
        if arr.ndim != 3 or arr.shape[1] != len(self.layers_tgt) or arr.shape[2] != self.D:
            raise ValueError(
                f'MuseGlimmerDFlashRef.inject_taps: expected [n, {len(self.layers_tgt)}, {self.D}], got {arr.shape}'
            )
        pos0 = int(pos0)
        if pos0 < 0:
            raise ValueError(f'MuseGlimmerDFlashRef.inject_taps: negative pos0={pos0}')
        n = int(arr.shape[0])
        if n == 0:
            return
        # Target tap_buf is fp16 by default; preserve exact fp16 inputs when passed fp16!
        fc_mode = 'fp16' if (act_mode is None and arr.dtype == np.float16) else act_mode
        x = arr.reshape(n, len(self.layers_tgt) * self.D)
        fc_out = self._w4a16(x, 'fc', act_mode=fc_mode)
        g = ref_mg.standard_rms_norm(fc_out, self._vec('hidden_norm.weight'), eps=self.eps)
        pos = np.arange(pos0, pos0 + n, dtype=np.int64)
        for il in range(self.nl):
            p = f'layers.{il}.self_attn'
            k = self._w4a16(g, f'{p}.k_proj').reshape(n, self.nkv, self.hd)
            k = ref_mg.standard_rms_norm(k, self._vec(f'{p}.k_norm.weight'), eps=self.eps)
            k = ref_mg.apply_rope_rotate_half(k, pos, rope_theta=self.rope_theta)
            v = self._w4a16(g, f'{p}.v_proj').reshape(n, self.nkv, self.hd)
            if self.bf16_kv:
                k = ref_mg.to_bf16_round(k)
                v = ref_mg.to_bf16_round(v)
            slots = pos & self.ring_mask
            self.ring_k[il, slots] = k
            self.ring_v[il, slots] = v
        for tt in range(n):
            self.injected_tags[(pos0 + tt) & self.ring_mask] = pos0 + tt

    def forward(self, last, n0, k):
        """Forward draft block [last, MASK x k] at positions n0 .. n0 + k.

        Returns post-norm hidden states emb [k + 1, D] fp32 (and writes block K/V into ring at n0..n0+k).
        """
        n0, k = int(n0), int(k)
        nb = k + 1
        if n0 < 0 or not 1 <= k < self.block_size:
            raise ValueError(f'MuseGlimmerDFlashRef.forward: n0={n0}, k={k} (1 <= k < {self.block_size})')
        if not 0 <= int(last) < self.vocab:
            raise ValueError(f'MuseGlimmerDFlashRef.forward: last={last} outside [0, {self.vocab})')

        block_ids = [int(last)] + [self.mask_id] * k
        # CRITICAL INVARIANT: raw un-normed target embed_tokens (NO embed_norm!)
        x = self._embed_raw_fn(block_ids).astype(np.float32)
        pos = np.arange(n0, n0 + nb, dtype=np.int64)
        slots_b = pos & self.ring_mask
        scale_attn = 1.0 / math.sqrt(float(self.hd))
        G = self.nh // self.nkv
        hi = n0 + nb - 1

        self._last_layers = []
        for il in range(self.nl):
            lp = f'layers.{il}'
            ca_base = self._vec(f'{lp}.attention_conv.base_kernel')
            cf_base = self._vec(f'{lp}.mlp_conv.base_kernel')

            # Attention sublayer
            nn = ref_mg.standard_rms_norm(x, self._vec(f'{lp}.input_layernorm.weight'), eps=self.eps)
            dyn_a = self._bf16_mv(nn, f'{lp}.attention_conv.kernel_projection.weight')
            nn_c = dflash2_conv(nn, dyn_a, ca_base, side=0, ks=self.ks, gs=self.gs)

            q = self._w4a16(nn_c, f'{lp}.self_attn.q_proj').reshape(nb, self.nh, self.hd)
            kb = self._w4a16(nn_c, f'{lp}.self_attn.k_proj').reshape(nb, self.nkv, self.hd)
            vb = self._w4a16(nn_c, f'{lp}.self_attn.v_proj').reshape(nb, self.nkv, self.hd)

            q = ref_mg.standard_rms_norm(q, self._vec(f'{lp}.self_attn.q_norm.weight'), eps=self.eps)
            q = ref_mg.apply_rope_rotate_half(q, pos, rope_theta=self.rope_theta)
            kb = ref_mg.standard_rms_norm(kb, self._vec(f'{lp}.self_attn.k_norm.weight'), eps=self.eps)
            kb = ref_mg.apply_rope_rotate_half(kb, pos, rope_theta=self.rope_theta)
            if self.bf16_kv:
                kb = ref_mg.to_bf16_round(kb)
                vb = ref_mg.to_bf16_round(vb)
            self.ring_k[il, slots_b] = kb
            self.ring_v[il, slots_b] = vb

            # Non-causal sliding-window attention per query row p = n0 + tt over [max(0, p - W + 1), n0 + k]
            attn_out = np.empty((nb, self.nh, self.hd), dtype=np.float32)
            for tt in range(nb):
                p_cur = n0 + tt
                lo = max(0, p_cur - (self.W - 1))
                k_slots = np.arange(lo, hi + 1, dtype=np.int64) & self.ring_mask
                kc = self.ring_k[il, k_slots].astype(np.float64)   # [L, nkv, hd]
                vc = self.ring_v[il, k_slots].astype(np.float64)
                for kv in range(self.nkv):
                    qh = q[tt, kv * G:(kv + 1) * G].astype(np.float64)   # [G, hd]
                    sc = (qh @ kc[:, kv, :].T) * scale_attn              # [G, L]
                    sc = sc - sc.max(axis=-1, keepdims=True)
                    pr = np.exp(sc)
                    pr /= pr.sum(axis=-1, keepdims=True)
                    attn_out[tt, kv * G:(kv + 1) * G] = (pr @ vc[:, kv, :]).astype(np.float32)

            o = self._w4a16(attn_out.reshape(nb, self.nh * self.hd), f'{lp}.self_attn.o_proj')
            ffn_inp = dflash2_conv(o, dyn_a, ca_base, side=1, ks=self.ks, gs=self.gs) + x

            # MLP sublayer
            h = ref_mg.standard_rms_norm(ffn_inp, self._vec(f'{lp}.post_attention_layernorm.weight'), eps=self.eps)
            dyn_f = self._bf16_mv(h, f'{lp}.mlp_conv.kernel_projection.weight')
            h_c = dflash2_conv(h, dyn_f, cf_base, side=0, ks=self.ks, gs=self.gs)

            g_mlp = self._w4a16(h_c, f'{lp}.mlp.gate_proj')
            u_mlp = self._w4a16(h_c, f'{lp}.mlp.up_proj')
            sw = ref_mg.silu(g_mlp) * u_mlp
            down = self._w4a16(sw, f'{lp}.mlp.down_proj')
            x = dflash2_conv(down, dyn_f, cf_base, side=1, ks=self.ks, gs=self.gs) + ffn_inp
            self._last_layers.append(x.copy())

        # Draft block rows overwrite ring slots n0..n0+k (not target injected rows)
        for tt in range(nb):
            self.injected_tags[(n0 + tt) & self.ring_mask] = -1

        return ref_mg.standard_rms_norm(x, self._vec('norm.weight'), eps=self.eps)

    def draft(self, last, n0, k=None):
        """Draft k tokens after anchor `last` at position n0.

        Returns (draft_ids [k], logits [k + 1, vocab], picks [k]).
        """
        if k is None:
            k = self.block_size - 1
        k = int(k)
        emb = self.forward(last, n0, k)
        # CRITICAL INVARIANT: target lm_head with output_multiplier=1.0 and NO softcapping!
        logits = self._lm_head_fn(emb)
        unary, cand = topk_total_order(logits[1:], self.topk)
        gate = self._bf16_mv(emb[1:], 'candidate_selector.hidden_projection.weight')
        drafts, picks, _scores = _select_greedy_walk(
            last,
            unary,
            cand,
            gate,
            lambda ids: self._codebook_rows('candidate_selector.predecessor_codebook', ids),
            lambda ids: self._codebook_rows('candidate_selector.successor_codebook', ids),
        )
        return drafts, logits, picks
