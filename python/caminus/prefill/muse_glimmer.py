"""Batched RDNA3 WMMA prefill driver for Muse-Glimmer-1.5-30B-INT4 (kernels/pf_muse_glimmer.hip).

Key design points vs the earlier verify_t(16) loop:
  1. Launches standalone HIP kernels from build/pf_muse_glimmer.hsaco (never stuffed into persistent
     k3_run), operating directly on MuseGlimmerEngine's existing repack_fq4_sudot4 weights and
     SWA BF16 / Global NoPE FQ4 g=32 KV caches with ZERO weight repacking or extra weight VRAM.
  2. Uses RDNA3 __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 with 128x64 / 64x64 double-buffered LDS
     tiling (BK = 64, 4 sub-stages = 1 exact g = 256 group) and grid order (cdiv(M, BM), cdiv(N, BN))
     so all M-blocks for the same weight strip hit Infinity Cache consecutively.
  3. Skips final norm and lm_head ([202048, 6656]) on tokens 0 .. end - 2; runs them ONLY on the
     single final prompt token (pos = end - 1), writing its logits directly into m.logits.
  4. Smart DFlash-2 tail-window inject: computes the exact union of [max(a, target - W), min(b, target))
     across the prompt end and any checkpoint stop boundaries >= a, capturing [1, 13, 25, 37, 49]
     FP16 taps and calling dr.inject_chunk ONLY inside that active window so RingSlots and
     PromptCache checkpoint restores remain 100% consistent without wasting work on evicted rows.
  5. Compact shared scratch workspace (<= 96 MiB at chunk = 256, ~73.2 MiB with 5 DFlash taps,
     ~57.0 MiB without taps) by aliasing (qkvg, gu_out) and (o_out, down_out, h_tmp, attn_gated)
     and running swiglu_quant in place over gu_out[:, :ffn].

Falls back cleanly to dec_muse_glimmer_ver verify_t(<=16) when chunk <= 16 or pf_muse_glimmer.hsaco
is absent (when use_wmma is left as None).
"""
import ctypes
import math
import os

from .. import ref_muse_glimmer as ref_mg
from ..engine import k3
from .driver import PrefillDriver, PrefillRefused

MODULE = 'pf_muse_glimmer'
DEFAULT_CHUNK = 256
MAX_SCRATCH_MIB = 96.0
DEFAULT_CROSSOVER = 4
_I, _F, _U = ctypes.c_int, ctypes.c_float, ctypes.c_uint32
_NULL = ctypes.c_void_p(0)


def _cdiv(a, b):
    return (int(a) + int(b) - 1) // int(b)


def dflash_inject_ranges(a, b, end, stops=(), window=2048):
    """Merged sorted list of (lo, hi) sub-ranges inside [a, b) needed by DFlash-2.

    Computes the union of [max(a, target - window), min(b, target)) for
    target in ([end] + [c for c in stops if c > a]), keeping RingSlots and
    PromptCache checkpoints exact at every stop and at `end` while skipping rows
    that the sliding window would evict.
    """
    a, b, end, window = int(a), int(b), int(end), int(window)
    if a >= b or window <= 0:
        return []
    targets = [end] + [int(c) for c in stops if int(c) > a]
    raw = []
    for t in targets:
        lo = max(a, t - window)
        hi = min(b, t)
        if lo < hi:
            raw.append((lo, hi))
    if not raw:
        return []
    raw.sort()
    merged = [raw[0]]
    for lo, hi in raw[1:]:
        plo, phi = merged[-1]
        if lo <= phi:
            merged[-1] = (plo, max(phi, hi))
        else:
            merged.append((lo, hi))
    return merged


def scratch_bytes(D, ffn, nh, nkv, hd, chunk=DEFAULT_CHUNK, n_taps=5):
    """Exact scratch workspace bytes allocated by MuseGlimmerPrefill at `chunk`."""
    D, ffn, nh, nkv, hd = int(D), int(ffn), int(nh), int(nkv), int(hd)
    chunk, n_taps = int(chunk), int(n_taps)
    q_dim = nh * hd
    kv_dim = nkv * hd
    qkvg_stride = 2 * q_dim + 2 * kv_dim
    x_res = chunk * D * 4
    delta = chunk * max(D, q_dim) * 4          # aliases o_out, down_out, h_tmp, attn_gated
    proj_out = chunk * max(qkvg_stride, 2 * ffn) * 4  # aliases qkvg and gu_out (in-place swiglu!)
    qa = chunk * max(D, q_dim, ffn)            # int8
    meta = chunk * k3.MG_ACT_META_BYTES        # 336 B/token
    toks = chunk * 4                           # int32
    taps = chunk * n_taps * D * 2 if n_taps > 0 else 0
    return x_res + delta + proj_out + qa + meta + toks + taps


def scratch_mib(path_or_cfg, chunk=DEFAULT_CHUNK, n_taps=5):
    """Scratch workspace MiB estimated from config.json or config dict (0 GPU, 0 weight reads)."""
    c = ref_mg.parse_muse_glimmer_config(path_or_cfg)
    return scratch_bytes(
        c['hidden_size'], c['intermediate_size'],
        c['num_attention_heads'], c['num_key_value_heads'], c['head_dim'],
        chunk=chunk, n_taps=n_taps,
    ) / float(1 << 20)


def buffer_need_mib(path_or_cfg, chunk=DEFAULT_CHUNK, n_taps=5, module_mib=8.0):
    """Total prefill VRAM overhead (scratch workspace + code object / allocator slack) in MiB."""
    return scratch_mib(path_or_cfg, chunk=chunk, n_taps=n_taps) + float(module_mib)


def _drafter_window(draft):
    if draft is None:
        return 0
    w = getattr(draft, 'window', None)
    if w is not None:
        return int(w)
    inner = getattr(draft, 'd', None)
    if inner is not None and getattr(inner, 'window', None) is not None:
        return int(inner.window)
    inner_df = getattr(draft, 'df', None)
    if inner_df is not None and getattr(inner_df, 'window', None) is not None:
        return int(inner_df.window)
    return 2048


class MuseGlimmerPrefill(PrefillDriver):
    """Batched RDNA3 WMMA prefill driver for MuseGlimmerEngine (with verify_t fallback)."""

    def __init__(self, m, chunk=DEFAULT_CHUNK, crossover=DEFAULT_CROSSOVER, use_wmma=None,
                 vram_check=True, max_scratch_mib=MAX_SCRATCH_MIB):
        chunk = int(chunk)
        if not 1 <= chunk <= 1024:
            raise ValueError(f'MuseGlimmerPrefill: chunk={chunk} must be in 1..1024')
        self.m = m
        self.chunk = chunk
        self.crossover = int(crossover)
        self.n_vocab = int(m.vocab)
        self._vram_check = bool(vram_check)
        self._max_scratch_mib = None if max_scratch_mib is None else float(max_scratch_mib)
        self._draft = None
        self._mod = None
        self._buf = None
        self._scratch_bytes = 0
        self._last_skip_lm_head_tokens = 0
        self._last_injected_tokens = 0
        self._run_toks_d = None
        self._run_toks_p0 = 0

        if use_wmma is None:
            want_wmma = chunk > 16 and self._hsaco_present()
        else:
            want_wmma = bool(use_wmma)
        self.use_wmma = want_wmma

        if self.use_wmma:
            self._check_scratch_cap()
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('MuseGlimmerPrefill(use_wmma=True) requires a GPU')
            from ..device import hip
            with torch.cuda.device(self.m.dev):
                self._alloc_scratch()
                self._mod = hip.Module(MODULE)

    @staticmethod
    def _hsaco_present():
        from ..device import hip
        return os.path.isfile(os.path.join(hip.BUILD, f'{MODULE}.hsaco'))

    @property
    def scratch_mib(self):
        return self._scratch_bytes / float(1 << 20)

    def _check_scratch_cap(self):
        m = self.m
        if not all(hasattr(m, k) for k in ('D', 'ffn', 'nh', 'nkv', 'hd')):
            return 0
        n_taps = len(getattr(m, 'tap_layers', ()))
        need_b = scratch_bytes(m.D, m.ffn, m.nh, m.nkv, m.hd, chunk=self.chunk, n_taps=n_taps)
        need_mib = need_b / float(1 << 20)
        if self._max_scratch_mib is not None and need_mib > self._max_scratch_mib:
            raise ValueError(
                f'MuseGlimmerPrefill: chunk={self.chunk} needs {need_mib:.2f} MiB scratch '
                f'> max_scratch_mib={self._max_scratch_mib:.1f} MiB (lower chunk or pass max_scratch_mib)'
            )
        return need_b

    def _alloc_scratch(self):
        import torch
        from ..device import capacity
        m = self.m
        C = self.chunk
        D, ffn, nh, nkv, hd = m.D, m.ffn, m.nh, m.nkv, m.hd
        q_dim = nh * hd
        kv_dim = nkv * hd
        qkvg_stride = 2 * q_dim + 2 * kv_dim
        n_taps = len(getattr(m, 'tap_layers', ()))
        dev = m.device_obj

        need_b = self._check_scratch_cap()
        if self._vram_check:
            capacity.check(
                [m.dev], [need_b / float(1 << 20)],
                f'MuseGlimmerPrefill (chunk {C}: {need_b / float(1 << 20):.1f} MiB)',
            )

        self._buf = dict(
            x_res=torch.empty((C, D), dtype=torch.float32, device=dev),
            delta=torch.empty((C, max(D, q_dim)), dtype=torch.float32, device=dev),
            proj_out=torch.empty((C, max(qkvg_stride, 2 * ffn)), dtype=torch.float32, device=dev),
            qa=torch.empty((C * max(D, q_dim, ffn),), dtype=torch.int8, device=dev),
            meta=torch.empty((C, k3.MG_ACT_META_BYTES), dtype=torch.uint8, device=dev),
            toks_h=torch.zeros((C,), dtype=torch.int32, pin_memory=True),
            toks_d=torch.empty((C,), dtype=torch.int32, device=dev),
            tap_buf=(torch.empty((C, n_taps, D), dtype=torch.float16, device=dev) if n_taps > 0 else None),
        )
        self._scratch_bytes = need_b

    def check_drafter(self, draft):
        self._draft = draft
        k = getattr(draft, 'kind', None) if draft is not None else None
        if draft is not None and k != 'dflash_mg':
            raise PrefillRefused('MuseGlimmerPrefill: only MuseGlimmerDFlashDrafter (kind dflash_mg) or none')

    def numerics(self):
        return dict(wmma_out='fq4_w4a8', router_logits='none', moe='none', q6k='none')

    def _cut_inject_from(self, s0, b):
        return int(b)

    def inject(self, draft, p0, p1, g0=None):
        # Taps are already injected chunk-by-chunk inside _run_chunk; on cancel before the tail
        # window, advance skip_inject so RingSlots/lo/hi never pretend skipped rows are valid.
        if draft is not None and g0 is not None and hasattr(draft, 'skip_inject'):
            if int(g0) > int(draft.injected_to()):
                draft.skip_inject(int(g0))
        return 0

    def _gemm(self, W, SO, out, M, N, K, rs=1.0, softcap=0.0):
        mod = self._mod
        qa = self._buf['qa']
        meta = self._buf['meta']
        if M == 1:
            rpt = 64
            mod.pf_fq4_w4a8_gemv_t1(
                (_cdiv(N, rpt),), (256,),
                W, SO, qa, meta, out, _I(N), _I(K), _I(rpt), _F(rs), _F(softcap),
            )
        elif M <= 64:
            mod.pf_fq4_w4a8_gemm_64x64(
                (_cdiv(M, 64), _cdiv(N, 64)), (256,),
                W, SO, qa, meta, out, _I(M), _I(N), _I(K), _F(rs), _F(softcap),
            )
        else:
            mod.pf_fq4_w4a8_gemm_128x64(
                (_cdiv(M, 128), _cdiv(N, 64)), (256,),
                W, SO, qa, meta, out, _I(M), _I(N), _I(K), _F(rs), _F(softcap),
            )

    def _run_wmma_chunk(self, toks, a, b, segs, j):
        import torch
        m = self.m
        mod = self._mod
        buf = self._buf
        M = int(b - a)
        D, ffn, nh, nkv, hd = m.D, m.ffn, m.nh, m.nkv, m.hd
        q_dim = nh * hd
        kv_dim = nkv * hd
        qkvg_stride = 2 * q_dim + 2 * kv_dim
        gate_off = q_dim + 2 * kv_dim
        attn_scale = 1.0 / math.sqrt(float(hd))

        dr = self._draft
        tap_layers = tuple(getattr(m, 'tap_layers', ()))
        n_taps = len(tap_layers)
        tap_map = {il: idx for idx, il in enumerate(tap_layers)}

        # Compute exact DFlash-2 tail-window inject ranges across segment end and any future stops.
        end_total = int(segs[-1][1])
        future_stops = [int(s1) for _, s1 in segs[j:-1] if int(s1) > a]
        if dr is not None and n_taps > 0 and buf['tap_buf'] is not None:
            W_df = _drafter_window(dr)
            inj_ranges = dflash_inject_ranges(a, b, end=end_total, stops=future_stops, window=W_df)
        else:
            inj_ranges = []

        if inj_ranges:
            tap_m0 = inj_ranges[0][0] - a
            tap_m1 = inj_ranges[-1][1] - a
            tap_buf = buf['tap_buf']
        else:
            tap_m0 = 0
            tap_m1 = 0
            tap_buf = None

        # Stage chunk token IDs safely (prefer single pre-staged _run_toks_d from _run_start so
        # back-to-back chunks never overwrite a shared pinned host staging buffer mid-DMA).
        if self._run_toks_d is not None:
            off_t = int(a) - self._run_toks_p0
            toks_arg = self._run_toks_d[off_t:off_t + M]
        else:
            th = buf['toks_h']
            for i in range(M):
                th[i] = int(toks[a + i])
            toks_arg = buf['toks_d']
        with torch.cuda.device(m.dev):
            if self._run_toks_d is None:
                buf['toks_d'][:M].copy_(th[:M], non_blocking=False)

            x_res = buf['x_res']
            delta = buf['delta']
            proj = buf['proj_out']
            qa = buf['qa']
            meta = buf['meta']

            mod.pf_mg_embed(
                (M,), (256,),
                m.embed_packed, m.embed_so, toks_arg, x_res,
                _I(M), _I(m.vocab), _I(D), _F(m.eps),
            )

            for il, d in enumerate(m.L):
                prev_pw = _NULL if il == 0 else m.L[il - 1]['post_ffn_ln']
                prev_dlt = _NULL if il == 0 else delta
                is_tapped = (il in tap_map) and (tap_buf is not None)
                tp_ptr = tap_buf if is_tapped else _NULL
                tp_idx = tap_map[il] if is_tapped else 0

                # 1. Optional prev post-ffn CenteredRMSNorm add + optional tap copy + input_ln + RTNE int8
                mod.pf_mg_post_norm_quant(
                    (M,), (256,),
                    x_res, prev_dlt, prev_pw, d['input_ln'], delta, qa, meta, tp_ptr,
                    _I(tp_idx), _I(n_taps), _I(tap_m0), _I(tap_m1),
                    _I(M), _I(D), _F(m.post_eps), _F(m.eps), _I(1),
                )

                # 2. Fused Q/K/V/gate WMMA GEMM
                self._gemm(d['qkvg_w'], d['qkvg_so'], proj, M, qkvg_stride, D, 1.0, 0.0)

                # 3. Weightless QK-norm + (SWA RoPE & BF16 ring | Global NoPE FQ4 g=32 KV append)
                is_global = 0 if d['is_swa'] else 1
                inv_freq = _NULL if is_global else m.rope_inv_freq
                mod.pf_mg_qk_rope_kv(
                    (M,), (256,),
                    proj, d['kv'], inv_freq,
                    _I(a), _I(M), _I(nh), _I(nkv), _I(qkvg_stride),
                    _F(m.qk_scale), _F(m.eps), _I(is_global), _U(m.ring_mask),
                )

                # 4. Batched causal FlashAttention fused with sigmoid(gate) -> delta (gated)
                if d['is_swa']:
                    mod.pf_mg_attn_swa(
                        (_cdiv(M, 2), nkv), (256,),
                        proj, d['kv'], delta,
                        _I(a), _I(M), _I(nh), _I(nkv), _I(qkvg_stride), _I(gate_off),
                        _I(m.W), _U(m.ring_mask), _F(attn_scale),
                    )
                else:
                    mod.pf_mg_attn_global(
                        (_cdiv(M, 2), nkv), (256,),
                        proj, d['kv'], delta,
                        _I(a), _I(M), _I(nh), _I(nkv), _I(qkvg_stride), _I(gate_off),
                        _F(attn_scale),
                    )

                # 5. RTNE int8 quant of gated attention -> o_proj WMMA GEMM
                mod.pf_mg_quant_rtne((M,), (256,), delta, qa, meta, _I(M), _I(q_dim))
                self._gemm(d['o_w'], d['o_so'], delta, M, D, q_dim, 1.0, 0.0)

                # 6. Post-attn CenteredRMSNorm add + pre-ffn CenteredRMSNorm + RTNE int8
                mod.pf_mg_post_norm_quant(
                    (M,), (256,),
                    x_res, delta, d['post_attn_ln'], d['pre_ffn_ln'], delta, qa, meta, _NULL,
                    _I(0), _I(n_taps), _I(0), _I(0),
                    _I(M), _I(D), _F(m.post_eps), _F(m.eps), _I(1),
                )

                # 7. Fused MLP gate/up WMMA GEMM -> in-place SwiGLU + RTNE int8 -> down_proj WMMA GEMM
                self._gemm(d['mlp_gu_w'], d['mlp_gu_so'], proj, M, 2 * ffn, D, 1.0, 0.0)
                mod.pf_mg_swiglu_quant((M,), (256,), proj, _NULL, qa, meta, _I(M), _I(ffn))
                self._gemm(d['mlp_down_w'], d['mlp_down_so'], delta, M, D, ffn, 1.0, 0.0)

            # 8. Final norm + lm_head ONLY on the single final prompt token (pos == end - 1)!
            if b == end_total:
                last_pw = m.L[-1]['post_ffn_ln'] if m.L else _NULL
                last_dlt = delta.view(-1)[(M - 1) * D:M * D] if m.L else _NULL
                mod.pf_mg_post_norm_quant(
                    (1,), (256,),
                    x_res[M - 1:M], last_dlt, last_pw, m.final_norm, delta.view(-1)[:D], qa, meta, _NULL,
                    _I(0), _I(n_taps), _I(0), _I(0),
                    _I(1), _I(D), _F(m.post_eps), _F(m.eps), _I(0),   # centered=0: StandardRMSNorm * w
                )
                rpt_head = getattr(m, 'rpt_head', 64)
                mod.pf_fq4_w4a8_gemv_t1(
                    (_cdiv(m.vocab, rpt_head),), (256,),
                    m.lm_head_packed, m.lm_head_so, qa, meta, m.logits,
                    _I(m.vocab), _I(D), _I(rpt_head), _F(m.out_mult), _F(m.softcap),
                )
                self._last_skip_lm_head_tokens += M - 1
            else:
                self._last_skip_lm_head_tokens += M

            # Update engine position state so subsequent decode/verify/rewind checks stay exact.
            m.pos_host = int(b)
            m.swa_max_written = max(int(getattr(m, 'swa_max_written', -1)), int(b) - 1)
            m.last_T = M

            # 9. Smart DFlash-2 tail-window inject (only positions inside active window!).
            if dr is not None and inj_ranges:
                for r0, r1 in inj_ranges:
                    off0 = r0 - (a + tap_m0)
                    off1 = r1 - (a + tap_m0)
                    dr.inject_chunk(tap_buf[off0:off1], r0, r1 - r0, layout='taps')
                    self._last_injected_tokens += r1 - r0

    def _run_verify_chunk(self, toks, a, b, segs, j):
        p = int(a)
        end = int(b)
        dr = self._draft
        end_total = int(segs[-1][1])
        future_stops = [int(s1) for _, s1 in segs[j:-1] if int(s1) > a]
        inj_ranges = (
            dflash_inject_ranges(a, b, end=end_total, stops=future_stops, window=_drafter_window(dr))
            if dr is not None else []
        )
        while p < end:
            rem = end - p
            step = 16 if rem >= 16 and self.chunk >= 16 else (
                8 if rem >= 8 and self.chunk >= 8 else (
                    4 if rem >= 4 and self.chunk >= 4 else 1
                )
            )
            sub = [int(toks[q]) for q in range(p, p + step)]
            lg, taps = self.m.verify_t(sub, pos0=p, commit=0, want_argmax=False)
            if p + step == end_total and lg is not None and hasattr(self.m, 'logits'):
                self.m.logits[0].copy_(lg[step - 1])
            if dr is not None and taps is not None and inj_ranges:
                for r0, r1 in inj_ranges:
                    lo = max(p, r0)
                    hi = min(p + step, r1)
                    if lo < hi:
                        dr.inject_chunk(taps[lo - p:hi - p], lo, hi - lo, layout='taps')
                        self._last_injected_tokens += hi - lo
            p += step

    def _run_start(self, toks, bounds):
        self._last_skip_lm_head_tokens = 0
        self._last_injected_tokens = 0
        self._run_toks_d = None
        self._run_toks_p0 = 0
        if self.use_wmma and bounds:
            import torch
            p0 = int(bounds[0][1])
            p1 = int(bounds[-1][2])
            self._run_toks_p0 = p0
            with torch.cuda.device(self.m.dev):
                self._run_toks_d = torch.tensor(
                    [int(toks[q]) for q in range(p0, p1)],
                    dtype=torch.int32, device=self.m.device_obj,
                )

    def _run_chunk(self, toks, k, j, a, b, segs, bounds):
        if self.use_wmma:
            self._run_wmma_chunk(toks, a, b, segs, j)
        else:
            self._run_verify_chunk(toks, a, b, segs, j)

    def _run_settle(self):
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.m.dev)

    def _sync_devices(self):
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize(self.m.dev)

    def _handoff(self):
        self._run_toks_d = None
        self.m.fresh = True
