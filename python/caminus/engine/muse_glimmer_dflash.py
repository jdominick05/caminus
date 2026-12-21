"""Muse-Glimmer-1.5-30B-INT4 official DFlash-2 speculative drafter in K3
(kernels/dec_mg_dflash.hip, kernels/ops_mg_dflash.h, kernels/quant_fq4.h).

Single-card persistent K3 drafter co-located on the MuseGlimmerEngine target's GPU:
  - Zero-copy reuse of target's RAW un-normed embed_tokens (apply_norm=False in OP_MG_EMB)
    and target's fractional_q4 g=256 lm_head (rs=1.0, softcap=0.0 in OP_MG_FQ4_MV16).
  - 36 fractional_q4 (g=256, W4A16 weight-only) assistant matrices repacked into sudot4 uint32
    + interleaved fp16 (scale, offset), streamed through the target's Uploader with word_sum checks.
  - 45 unquantized BF16 assistant tensors (norms, conv base_kernel/kernel_projection,
    candidate_selector hidden_projection & predecessor/successor codebooks).
  - Standard Qwen3 RMSNorm (* w, NOT 1+w, eps=1e-5) on every assistant norm.
  - Unquantized BF16 internal activations and 5-layer BF16 ring-4096 KV cache (window 2048,
    non-causal block drafting up to T = 16, k <= 15 drafted tokens per round).
  - Host RingSlots integrity tracking (StaleRingError refusal before staging if any read slot
    is stale, uninjected, or overwritten by a draft block) + full 5-layer ring snapshot/restore.
"""
import contextlib
import json
import math
import os

import numpy as np
import torch

from .. import ref_muse_glimmer as ref_mg
from .. import ref_muse_glimmer_dflash as ref_df
from ..decode.dflash import RingSlots, StaleRingError
from ..device import capacity
from . import k3, upload

MODULE = 'dec_mg_dflash'
RING = ref_df.RING_SIZE   # 4096 rows per drafter layer (>= window 2048 + 2 * 16)
DEFAULT_T = 8             # default block_size = 8 (1 anchor + 7 drafts); configurable 2..16 (toggle T=16)
CHUNK = k3.MGDF_CHUNK     # 4096 ids per OP_MGDF_TOPK scan chunk
MERGE_MAX = k3.MGDF_MERGE_MAX


def _fq4_mat_bytes(nrows, ncols):
    """Device bytes of one fractional_q4 g=256 matrix: packed uint4 + interleaved fp16 (scale, offset)."""
    return int(nrows) * (int(ncols) // 2) + int(nrows) * (int(ncols) // 256) * 4


class MuseGlimmerDFlash:
    """Persistent K3 DFlash-2 drafter for Muse-Glimmer-1.5-30B-INT4 (W4A16 + BF16 ring-4096)."""

    @staticmethod
    def need_mib(path, vocab=None, T=DEFAULT_T, ring_size=RING):
        """Estimated VRAM MiB added on the target's card from config.json alone (0 GPU, 0 weight reads)."""
        cfg = ref_df.parse_mg_dflash_config(path)
        D = cfg['hidden_size']
        ffn = cfg['intermediate_size']
        nl = cfg['num_hidden_layers']
        nh = cfg['num_attention_heads']
        nkv = cfg['num_key_value_heads']
        hd = cfg['head_dim']
        V = int(vocab or cfg['vocab_size'])
        if V <= 0:
            raise ValueError('MuseGlimmerDFlash.need_mib: positive vocab_size required')
        T = int(T)
        if not 2 <= T <= min(cfg['block_size'], k3.MG_MAX_VER_T):
            raise ValueError(f'MuseGlimmerDFlash.need_mib: T={T} outside 2..{min(cfg["block_size"], k3.MG_MAX_VER_T)}')
        QH, M = nh * hd, nkv * hd
        nt = len(cfg['target_layer_ids'])
        ks, gs = cfg['conv_kernel_size'], cfg['conv_group_size']
        CP = 2 * ks * (D // gs)
        rank, kc = cfg['selector_rank'], cfg['selector_top_k']

        # 36 fractional_q4 g=256 matrices
        fq4_bytes = _fq4_mat_bytes(D, nt * D) + nl * (
            _fq4_mat_bytes(QH + 2 * M, D)
            + _fq4_mat_bytes(D, QH)
            + _fq4_mat_bytes(2 * ffn, D)
            + _fq4_mat_bytes(D, ffn)
        )
        # Unquantized BF16 matrices: conv projections + selector hidden + predecessor/successor codebooks
        bf16_bytes = (nl * 2 * CP * D + rank * D + 2 * V * rank) * 2
        # FP32 norms, base_kernel [2, ks, D], and rope_inv_freq
        f32_bytes = ((2 + 2 * nl) * D + 2 * nl * hd + 2 * nl * (2 * ks * D) + hd // 2) * 4
        # 5-layer BF16 KV ring
        ring_bytes = nl * int(ring_size) * 2 * M * 2

        # Shared scratch buffers sized for T tokens
        halves = 2 if V >= 2 * kc else 1
        half_cols = V // 2 if halves == 2 else V
        nch = (half_cols + CHUNK - 1) // CHUNK
        k = T - 1
        scratch = (
            T * (5 * D + (QH + 2 * M) + QH + 2 * ffn + CP + rank + nl * 2 * M + V) * 4
            + T * (2 * D + QH + ffn + nt * D) * 2
            + (halves * k * nch * kc * 2 + halves * k * kc * 2 + k + 3 * k * kc + 64) * 4
        )
        return (fq4_bytes + bf16_bytes + f32_bytes + ring_bytes + scratch) / 2 ** 20 + 16.0

    def __init__(self, path, eng, T=DEFAULT_T, ring_size=RING, vram_check=True, per_wgp=None,
                 rpt_fq4=32, rpt_bf16=16, rpt_head=64, module=MODULE):
        """Construct the K3 DFlash-2 drafter attached to a MuseGlimmerEngine target `eng`.

        Zero-copy reuses eng.embed_packed/embed_so (raw un-normed) and eng.lm_head_packed/lm_head_so
        (output_multiplier=1.0, softcap=0.0).
        """
        if not os.path.isdir(path):
            raise ValueError(f'MuseGlimmerDFlash: {path!r} is not a HuggingFace assistant directory')
        if module not in k3.MGDF_MODULES:
            raise ValueError(f'MuseGlimmerDFlash: module {module!r} not in {k3.MGDF_MODULES}')
        self.path = path
        self.eng = eng
        self.module = str(module)
        self.cfg = cfg = ref_df.parse_mg_dflash_config(path)

        self.D = cfg['hidden_size']
        self.ffn = cfg['intermediate_size']
        self.nl = cfg['num_hidden_layers']
        self.nh = cfg['num_attention_heads']
        self.nkv = cfg['num_key_value_heads']
        self.hd = cfg['head_dim']
        self.eps = cfg['rms_norm_eps']
        self.rope_theta = cfg['rope_theta']
        self.vocab = cfg['vocab_size']
        self.window = cfg['sliding_window']
        self.block_size = cfg['block_size']
        self.mask = cfg['mask_token_id']
        self.layers_tgt = tuple(cfg['target_layer_ids'])
        self.ks = cfg['conv_kernel_size']
        self.gs = cfg['conv_group_size']
        self.rank = cfg['selector_rank']
        self.topk = cfg['selector_top_k']

        if self.D != eng.D or self.vocab != eng.vocab:
            raise ValueError(
                f'MuseGlimmerDFlash: assistant (D={self.D}, V={self.vocab}) != target (D={eng.D}, V={eng.vocab})'
            )
        if tuple(getattr(eng, 'tap_layers', ())) != self.layers_tgt:
            raise ValueError(
                f'MuseGlimmerDFlash: target tap_layers {getattr(eng, "tap_layers", None)} '
                f'!= assistant target_layer_ids {self.layers_tgt}'
            )
        if self.D % 256 != 0 or self.ffn % 256 != 0 or (self.nh * self.hd) % 256 != 0 or self.hd != 128:
            raise ValueError(f'MuseGlimmerDFlash: unsupported geometry D={self.D}, ffn={self.ffn}, nh={self.nh}, hd={self.hd}')

        self.T = int(T)
        if not 2 <= self.T <= min(self.block_size, k3.MG_MAX_VER_T):
            raise ValueError(f'MuseGlimmerDFlash: T={self.T} outside 2..{min(self.block_size, k3.MG_MAX_VER_T)}')
        self.k = self.T - 1
        self.ring = int(ring_size)
        if self.ring < 2 or (self.ring & (self.ring - 1)) != 0 or self.ring < self.window + 2 * self.T:
            raise ValueError(
                f'MuseGlimmerDFlash: ring_size={self.ring} must be power-of-two >= window({self.window}) + 2*T({2 * self.T})'
            )
        self.ring_mask = self.ring - 1
        self.ring_tags = RingSlots(self.ring, self.window, self.T)

        self.dev = int(eng.dev)
        self.dx = self.dev
        self.device_obj = torch.device('cuda', self.dev)
        self.max_pos = int(eng.max_ctx) + self.T
        self.row_bytes = 2 * self.nkv * self.hd * 2   # BF16 K | V row bytes
        self.rpt_fq4 = int(rpt_fq4)
        self.rpt_bf16 = int(rpt_bf16)
        self.rpt_head = int(rpt_head)
        self.token = 0
        self.stats = dict(inject_launches=0, draft_launches=0, injected_rows=0)

        self.mib = self.need_mib(path, vocab=self.vocab, T=self.T, ring_size=self.ring)
        if vram_check:
            capacity.check([self.dev], [self.mib], f'MuseGlimmerDFlash ({self.mib:.0f} MiB)')

        self.per_wgp = int(per_wgp) if per_wgp else int(eng.per_wgp)
        self._inject_tapes = {}
        self._draft_tapes = {}

        h2d = getattr(eng, 'h2d', None)
        with torch.cuda.device(self.dev):
            with (h2d.loading('MuseGlimmerDFlash', path) if h2d is not None else contextlib.nullcontext()):
                self._load()
            self._alloc_buffers()
            # Pre-build default T-row inject and draft tapes (smaller sizes built lazily sharing self.buf)
            self.Ei = self.get_inject_tape(self.T)
            self.Ed = self.get_draft_tape(self.T)

    # -- Streaming weight loader (fractional_q4 + BF16 via target Uploader) ------------------------

    def _up(self, a, name, role):
        h2d = getattr(self.eng, 'h2d', None)
        arr = np.ascontiguousarray(a)
        return torch.from_numpy(arr).to(self.device_obj) if h2d is None else h2d.up(arr, name, 0, role)

    def _up_f32(self, t, name, expected_numel):
        a = np.ascontiguousarray(t.detach().to(device='cpu', dtype=torch.float32).numpy()).reshape(-1)
        if a.size != expected_numel:
            raise ValueError(f'MuseGlimmerDFlash: {name} has {a.size} elems, expected {expected_numel}')
        return self._up(a, name, 'vec')

    def _up_bf16(self, t, name, expected_shape):
        tc = t.detach().to(device='cpu', dtype=torch.bfloat16).contiguous()
        if tuple(tc.shape) != tuple(expected_shape):
            raise ValueError(f'MuseGlimmerDFlash: {name} shape {tuple(tc.shape)} != expected {expected_shape}')
        arr_i16 = np.ascontiguousarray(tc.view(torch.uint16).numpy()).view(np.int16)
        dev_i16 = self._up(arr_i16, name, 'mat')
        return dev_i16.view(torch.bfloat16)

    def _up_fq4(self, get, prefix, rows, cols):
        wp = get(prefix + '.weight_packed').detach().cpu().numpy()
        ws = get(prefix + '.weight_scale').detach().cpu().numpy()
        wo = get(prefix + '.weight_offset').detach().cpu().numpy()
        if wp.shape != (rows, cols // 2) or ws.shape != (rows, cols // 256) or wo.shape != (rows, cols // 256):
            raise ValueError(
                f'MuseGlimmerDFlash: {prefix} shapes {wp.shape}/{ws.shape}/{wo.shape} '
                f'!= expected {(rows, cols // 2)}/{(rows, cols // 256)}'
            )
        rp = ref_mg.repack_fq4_sudot4(wp)
        del wp
        so = ref_mg.pack_fq4_so(ws, wo)
        del ws, wo
        w_dev = self._up(rp.view(np.int32), prefix + '.weight_repacked', 'mat')
        del rp
        so_dev = self._up(so.view(np.int32), prefix + '.weight_so', 'mat')
        del so
        return w_dev, so_dev

    def _up_fq4_concat(self, get, prefixes, rows_list, cols, tag):
        rps, sos = [], []
        for prefix, rows in zip(prefixes, rows_list):
            wp = get(prefix + '.weight_packed').detach().cpu().numpy()
            ws = get(prefix + '.weight_scale').detach().cpu().numpy()
            wo = get(prefix + '.weight_offset').detach().cpu().numpy()
            if wp.shape != (rows, cols // 2) or ws.shape != (rows, cols // 256) or wo.shape != (rows, cols // 256):
                raise ValueError(f'MuseGlimmerDFlash: {prefix} shape mismatch {wp.shape}/{ws.shape}/{wo.shape}')
            rps.append(ref_mg.repack_fq4_sudot4(wp))
            sos.append(ref_mg.pack_fq4_so(ws, wo))
            del wp, ws, wo
        rp_cat = np.ascontiguousarray(np.concatenate(rps, axis=0))
        del rps
        so_cat = np.ascontiguousarray(np.concatenate(sos, axis=0))
        del sos
        w_dev = self._up(rp_cat.view(np.int32), tag + '.weight_repacked', 'mat')
        del rp_cat
        so_dev = self._up(so_cat.view(np.int32), tag + '.weight_so', 'mat')
        del so_cat
        return w_dev, so_dev

    def _load(self):
        from safetensors import safe_open

        D, ffn, nh, nkv, hd, V = self.D, self.ffn, self.nh, self.nkv, self.hd, self.vocab
        QH, M = nh * hd, nkv * hd
        nt = len(self.layers_tgt)
        CP = 2 * self.ks * (D // self.gs)

        inv_freq_np = (1.0 / (self.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / float(hd)))).astype(np.float32)
        self.rope_inv_freq = self._up(inv_freq_np, 'dflash.rope_inv_freq', 'vec')

        st_path = os.path.join(self.path, 'model.safetensors')
        if not os.path.isfile(st_path):
            raise FileNotFoundError(f'MuseGlimmerDFlash: missing {st_path}')

        self.L = []
        with safe_open(st_path, framework='pt', device='cpu') as reader:
            get = reader.get_tensor
            self.fc_w, self.fc_so = self._up_fq4(get, 'fc', D, nt * D)
            self.hidden_norm = self._up_f32(get('hidden_norm.weight'), 'hidden_norm.weight', D)
            self.out_norm = self._up_f32(get('norm.weight'), 'norm.weight', D)

            self.sel_hidden = self._up_bf16(
                get('candidate_selector.hidden_projection.weight'),
                'candidate_selector.hidden_projection.weight',
                (self.rank, D),
            )
            self.sel_prev = self._up_bf16(
                get('candidate_selector.predecessor_codebook'),
                'candidate_selector.predecessor_codebook',
                (V, self.rank),
            )
            self.sel_next = self._up_bf16(
                get('candidate_selector.successor_codebook'),
                'candidate_selector.successor_codebook',
                (V, self.rank),
            )

            for il in range(self.nl):
                p = f'layers.{il}'
                qkv_w, qkv_so = self._up_fq4_concat(
                    get,
                    (f'{p}.self_attn.q_proj', f'{p}.self_attn.k_proj', f'{p}.self_attn.v_proj'),
                    (QH, M, M),
                    D,
                    f'{p}.self_attn.qkv_proj',
                )
                # Zero-copy views of k_proj | v_proj for inject!
                kv_w = qkv_w[QH:]
                kv_so = qkv_so[QH:]
                o_w, o_so = self._up_fq4(get, f'{p}.self_attn.o_proj', D, QH)
                mlp_gu_w, mlp_gu_so = self._up_fq4_concat(
                    get,
                    (f'{p}.mlp.gate_proj', f'{p}.mlp.up_proj'),
                    (ffn, ffn),
                    D,
                    f'{p}.mlp.gate_up_proj',
                )
                mlp_down_w, mlp_down_so = self._up_fq4(get, f'{p}.mlp.down_proj', D, ffn)

                d = dict(
                    input_ln=self._up_f32(get(f'{p}.input_layernorm.weight'), f'{p}.input_layernorm.weight', D),
                    post_attn_ln=self._up_f32(get(f'{p}.post_attention_layernorm.weight'), f'{p}.post_attention_layernorm.weight', D),
                    q_norm=self._up_f32(get(f'{p}.self_attn.q_norm.weight'), f'{p}.self_attn.q_norm.weight', hd),
                    k_norm=self._up_f32(get(f'{p}.self_attn.k_norm.weight'), f'{p}.self_attn.k_norm.weight', hd),
                    ca_base=self._up_f32(get(f'{p}.attention_conv.base_kernel'), f'{p}.attention_conv.base_kernel', 2 * self.ks * D),
                    cf_base=self._up_f32(get(f'{p}.mlp_conv.base_kernel'), f'{p}.mlp_conv.base_kernel', 2 * self.ks * D),
                    ca_proj=self._up_bf16(get(f'{p}.attention_conv.kernel_projection.weight'),
                                          f'{p}.attention_conv.kernel_projection.weight', (CP, D)),
                    cf_proj=self._up_bf16(get(f'{p}.mlp_conv.kernel_projection.weight'),
                                          f'{p}.mlp_conv.kernel_projection.weight', (CP, D)),
                    qkv_w=qkv_w, qkv_so=qkv_so, kv_w=kv_w, kv_so=kv_so,
                    o_w=o_w, o_so=o_so,
                    mlp_gu_w=mlp_gu_w, mlp_gu_so=mlp_gu_so,
                    mlp_down_w=mlp_down_w, mlp_down_so=mlp_down_so,
                    ring=torch.zeros((self.ring, 2 * M), dtype=torch.bfloat16, device=self.device_obj),
                )
                self.L.append(d)

        h2d = getattr(self.eng, 'h2d', None)
        if h2d is not None:
            h2d.check_sums(self.weight_sums())

    def weight_sums(self):
        """{tensor name: upload.word_sum(device tensor)} for post-load integrity verification."""
        with torch.cuda.device(self.dev):
            out = {
                'dflash.rope_inv_freq': upload.word_sum(self.rope_inv_freq),
                'fc.weight_repacked': upload.word_sum(self.fc_w),
                'fc.weight_so': upload.word_sum(self.fc_so),
                'hidden_norm.weight': upload.word_sum(self.hidden_norm),
                'norm.weight': upload.word_sum(self.out_norm),
                'candidate_selector.hidden_projection.weight': upload.word_sum(self.sel_hidden),
                'candidate_selector.predecessor_codebook': upload.word_sum(self.sel_prev),
                'candidate_selector.successor_codebook': upload.word_sum(self.sel_next),
            }
            for il, d in enumerate(self.L):
                p = f'layers.{il}.'
                for key, suffix in (
                    ('input_ln', 'input_layernorm.weight'),
                    ('post_attn_ln', 'post_attention_layernorm.weight'),
                    ('q_norm', 'self_attn.q_norm.weight'),
                    ('k_norm', 'self_attn.k_norm.weight'),
                    ('ca_base', 'attention_conv.base_kernel'),
                    ('cf_base', 'mlp_conv.base_kernel'),
                    ('ca_proj', 'attention_conv.kernel_projection.weight'),
                    ('cf_proj', 'mlp_conv.kernel_projection.weight'),
                    ('qkv_w', 'self_attn.qkv_proj.weight_repacked'),
                    ('qkv_so', 'self_attn.qkv_proj.weight_so'),
                    ('o_w', 'self_attn.o_proj.weight_repacked'),
                    ('o_so', 'self_attn.o_proj.weight_so'),
                    ('mlp_gu_w', 'mlp.gate_up_proj.weight_repacked'),
                    ('mlp_gu_so', 'mlp.gate_up_proj.weight_so'),
                    ('mlp_down_w', 'mlp.down_proj.weight_repacked'),
                    ('mlp_down_so', 'mlp.down_proj.weight_so'),
                ):
                    out[p + suffix] = upload.word_sum(d[key])
        return out

    # -- Scratch buffers & K3 tape construction ----------------------------------------------------

    def _alloc_buffers(self):
        T, D, ffn, nh, nkv, hd, V = self.T, self.D, self.ffn, self.nh, self.nkv, self.hd, self.vocab
        QH, M = nh * hd, nkv * hd
        nt = len(self.layers_tgt)
        CP = 2 * self.ks * (D // self.gs)
        kc = self.topk
        k = T - 1
        self._halves = 2 if V >= 2 * kc else 1
        half_cols = V // 2 if self._halves == 2 else V
        self._nch_max = (max(half_cols, V - half_cols) + CHUNK - 1) // CHUNK

        B = lambda n, dt=torch.float32: torch.zeros(n, dtype=dt, device=self.device_obj)
        bf16 = torch.bfloat16
        self.buf = dict(
            x=B(T * D),
            h=B(T * D),
            h16=B(T * D, bf16),
            c=B(T * D),
            c16=B(T * D, bf16),
            dyn=B(T * CP),
            qkv=B(T * (QH + 2 * M)),
            att=B(T * QH),
            att16=B(T * QH, bf16),
            blk=B(T * D),
            gu=B(T * 2 * ffn),
            sw16=B(T * ffn, bf16),
            gate=B(T * self.rank),
            logits=B(T * V),
            feat16=B(T * nt * D, torch.float16),
            y=B(T * D),
            ikv=[B(T * 2 * M) for _ in range(self.nl)],
            pairs=B(self._halves * k * self._nch_max * kc * 2, torch.int32),
            cand=B(self._halves * k * kc * 2),
            out=B(k + 3 * k * kc, torch.int32),
            stage=B(64, torch.int32),
        )
        # Staging block (64 x int32): [16..31] tok_ids[0..15], [32] pos0
        self.hstage = torch.zeros(64, dtype=torch.int32, pin_memory=True)
        st = self.buf['stage']
        self.toks = st[16:16 + T]
        self.pos = st[32:33]
        self.anchor = st[16:17]
        self.grid = k3.resident_grid(self.module, self.per_wgp)

    def _new_engine(self, T_run):
        return k3.Engine(module=self.module, grid=self.grid, T=int(T_run), limit_us=self.eng.limit_us)

    def get_inject_tape(self, n):
        """Return (building and caching lazily) an exact n-row inject tape (1 <= n <= self.T) sharing self.buf."""
        n = int(n)
        if not 1 <= n <= self.T:
            raise ValueError(f'MuseGlimmerDFlash.get_inject_tape: n={n} outside 1..{self.T}')
        if n in self._inject_tapes:
            return self._inject_tapes[n]
        D, nkv, hd = self.D, self.nkv, self.hd
        M = nkv * hd
        nt = len(self.layers_tgt)
        s = self.buf
        with torch.cuda.device(self.dev):
            E = self._new_engine(n)
            # Target tap_buf is fp16 -> is_bf16=False reads it with zero conversion!
            fc_ = E.mg_fq4_mv16(
                self.fc_w, self.fc_so, s['feat16'][:n * nt * D], s['y'][:n * D],
                D, nt * D, is_bf16=False, rows_per_task=self.rpt_fq4, rs=1.0, softcap=0.0,
            )
            hn_ = E.mgdf_rms_norm(
                s['y'][:n * D], self.hidden_norm, D, eps=self.eps, out_bf16=s['h16'][:n * D], dep=fc_,
            )
            # All 5 layers' fused k|v matvecs and k_norm+RoPE+ring appends run in parallel after hidden_norm.
            for il, d in enumerate(self.L):
                ikv = s['ikv'][il][:n * 2 * M]
                kv_ = E.mg_fq4_mv16(
                    d['kv_w'], d['kv_so'], s['h16'][:n * D], ikv,
                    2 * M, D, is_bf16=True, rows_per_task=self.rpt_fq4, dep=hn_,
                )
                E.mgdf_qk_rope_ring(
                    ikv, d['k_norm'], self.rope_inv_freq, self.pos, d['ring'],
                    0, nkv, hd, 2 * M, ring_mask=self.ring_mask, eps=self.eps, dep=kv_,
                )
            E.build()
        self._inject_tapes[n] = E
        return E

    def get_draft_tape(self, T_d):
        """Return (building and caching lazily) a T_d-row draft tape (2 <= T_d <= self.T) sharing self.buf."""
        T_d = int(T_d)
        if not 2 <= T_d <= self.T:
            raise ValueError(f'MuseGlimmerDFlash.get_draft_tape: T_d={T_d} outside 2..{self.T}')
        if T_d in self._draft_tapes:
            return self._draft_tapes[T_d]
        eng = self.eng
        D, ffn, nh, nkv, hd, V = self.D, self.ffn, self.nh, self.nkv, self.hd, self.vocab
        QH, M = nh * hd, nkv * hd
        qkv_stride = QH + 2 * M
        CP = 2 * self.ks * (D // self.gs)
        attn_scale = 1.0 / math.sqrt(float(hd))
        s = self.buf
        k = T_d - 1
        kc = self.topk

        # Exact front views (all 16-byte aligned since offset is 0!)
        x = s['x'][:T_d * D]
        h = s['h'][:T_d * D]
        h16 = s['h16'][:T_d * D]
        c = s['c'][:T_d * D]
        c16 = s['c16'][:T_d * D]
        dyn = s['dyn'][:T_d * CP]
        qkv = s['qkv'][:T_d * qkv_stride]
        att16 = s['att16'][:T_d * QH]
        blk = s['blk'][:T_d * D]
        gu = s['gu'][:T_d * 2 * ffn]
        sw16 = s['sw16'][:T_d * ffn]
        gate = s['gate'][:T_d * self.rank]
        logits = s['logits'][:T_d * V]
        toks = self.buf['stage'][16:16 + T_d]

        with torch.cuda.device(self.dev):
            E = self._new_engine(T_d)
            # CRITICAL INVARIANT: target embed_tokens RAW without embed_norm (apply_norm=False)!
            prev = E.mg_emb(eng.embed_packed, eng.embed_so, toks, x, V, D, eps=self.eps, apply_norm=False)
            for d in self.L:
                n1 = E.mgdf_rms_norm(x, d['input_ln'], D, eps=self.eps, out_f32=h, dep=prev)
                dy = E.mgdf_bf16_mv(d['ca_proj'], h, dyn, CP, D, rows_per_task=self.rpt_bf16, dep=n1)
                c0 = E.mgdf_conv(h, dyn, d['ca_base'], c, D, 0, self.ks, self.gs, out_bf16=c16, dep=dy)
                qkv_ = E.mg_fq4_mv16(d['qkv_w'], d['qkv_so'], c16, qkv, qkv_stride, D,
                                     is_bf16=True, rows_per_task=self.rpt_fq4, dep=c0)
                qk = E.mgdf_qk_rope_ring(qkv, d['k_norm'], self.rope_inv_freq, self.pos, d['ring'],
                                         nh, nkv, hd, qkv_stride, ring_mask=self.ring_mask,
                                         q_norm=d['q_norm'], eps=self.eps, dep=qkv_)
                at = E.mgdf_attn_ring(qkv, d['ring'], self.pos, nh, nkv, hd, qkv_stride,
                                      window=self.window, ring_mask=self.ring_mask, scale=attn_scale,
                                      out_bf16=att16, dep=qk)
                o_ = E.mg_fq4_mv16(d['o_w'], d['o_so'], att16, blk, D, QH,
                                   is_bf16=True, rows_per_task=self.rpt_fq4, dep=at)
                c1 = E.mgdf_conv(blk, dyn, d['ca_base'], x, D, 1, self.ks, self.gs, res=x, dep=o_)

                n2 = E.mgdf_rms_norm(x, d['post_attn_ln'], D, eps=self.eps, out_f32=h, dep=c1)
                dy2 = E.mgdf_bf16_mv(d['cf_proj'], h, dyn, CP, D, rows_per_task=self.rpt_bf16, dep=n2)
                c2 = E.mgdf_conv(h, dyn, d['cf_base'], c, D, 0, self.ks, self.gs, out_bf16=c16, dep=dy2)
                gu_ = E.mg_fq4_mv16(d['mlp_gu_w'], d['mlp_gu_so'], c16, gu, 2 * ffn, D,
                                    is_bf16=True, rows_per_task=self.rpt_fq4, dep=c2)
                sw = E.mgdf_swiglu_bf16(gu, sw16, ffn, dep=gu_)
                dn = E.mg_fq4_mv16(d['mlp_down_w'], d['mlp_down_so'], sw16, blk, D, ffn,
                                   is_bf16=True, rows_per_task=self.rpt_fq4, dep=sw)
                prev = E.mgdf_conv(blk, dyn, d['cf_base'], x, D, 1, self.ks, self.gs, res=x, dep=dn)

            nf = E.mgdf_rms_norm(x, self.out_norm, D, eps=self.eps, out_f32=h, out_bf16=h16, dep=prev)
            # CRITICAL INVARIANT: target lm_head W4A16 with rs=1.0 and softcap=0.0!
            hd_ = E.mg_fq4_mv16(eng.lm_head_packed, eng.lm_head_so, h16, logits, V, D,
                                is_bf16=True, rows_per_task=self.rpt_head, rs=1.0, softcap=0.0, dep=nf)
            ga = E.mgdf_bf16_mv(self.sel_hidden, h, gate, self.rank, D, rows_per_task=self.rpt_bf16, dep=nf)

            halves = self._halves
            half = V // 2 if halves == 2 else V
            merges = []
            pair_stride = k * self._nch_max * kc * 2
            cand_stride = k * kc * 2
            for hh in range(halves):
                col0 = hh * half
                ncols = half if (halves == 2 and hh == 0) else (V - col0)
                p_slice = s['pairs'][hh * pair_stride:(hh + 1) * pair_stride]
                c_slice = s['cand'][hh * cand_stride:(hh + 1) * cand_stride]
                sc, nch = E.mgdf_topk_scan(logits, V, col0, ncols, 1, p_slice, kc, dep=hd_)
                merges.append(E.mgdf_topk_merge(p_slice, k, nch * kc, c_slice, kc, dep=sc))

            sl = E.mgdf_select(
                s['cand'][:halves * cand_stride], halves, self.sel_prev, self.sel_next,
                gate, self.anchor, s['out'][:k + 3 * k * kc], self.rank, kc, V, dep=merges[0],
            )
            if halves == 2:
                E.also(merges[1], ga)
                E.also(sl, merges[1])
            else:
                E.also(sl, ga)
            E.build()
        self._draft_tapes[T_d] = E
        return E

    # -- Runtime execution & ring snapshot/restore -------------------------------------------------

    def reset(self):
        self.ring_tags.reset()
        self.token += 1

    def snapshot(self, to_cpu=False):
        """Snapshot all 5 BF16 ring layers and RingSlots tags for exact rollback/restore."""
        with torch.cuda.device(self.dev):
            rings = [d['ring'].detach().cpu().clone() if to_cpu else d['ring'].detach().clone() for d in self.L]
        return dict(rings=rings, ring_tags=self.ring_tags.state(), token=int(self.token))

    def restore(self, snap):
        """Restore all 5 BF16 ring layers and RingSlots tags from a prior snapshot()."""
        if len(snap['rings']) != self.nl:
            raise ValueError(f'MuseGlimmerDFlash.restore: expected {self.nl} ring layers, got {len(snap["rings"])}')
        with torch.cuda.device(self.dev):
            for d, r in zip(self.L, snap['rings']):
                d['ring'].copy_(r, non_blocking=False)
        self.ring_tags.load(snap['ring_tags'])
        self.token += 1

    def _launch(self, E):
        self.token += 1
        self.buf['stage'].copy_(self.hstage, non_blocking=True)
        E.run(check=True)

    def inject_taps(self, pos0, tap_buf):
        """Inject target taps tap_buf [n, n_target_layers, D] (MuseGlimmerEngine.tap_buf layout)
        at logical positions pos0 .. pos0 + n - 1, using exact chunk sizes (zero padding overwrites)."""
        if not isinstance(tap_buf, torch.Tensor):
            tap_buf = torch.as_tensor(tap_buf)
        if tap_buf.ndim != 3 or tap_buf.shape[1] != len(self.layers_tgt) or tap_buf.shape[2] != self.D:
            raise ValueError(
                f'MuseGlimmerDFlash.inject_taps: expected [n, {len(self.layers_tgt)}, {self.D}], got {tuple(tap_buf.shape)}'
            )
        pos0, n = int(pos0), int(tap_buf.shape[0])
        if n == 0:
            return
        k3.check_span(pos0, n, self.max_pos, what='MuseGlimmerDFlash.inject_taps')
        nt, D = len(self.layers_tgt), self.D
        with torch.cuda.device(self.dev):
            for c0 in range(0, n, self.T):
                step = min(self.T, n - c0)
                p = pos0 + c0
                self.ring_tags.set(p, p + step, False)
                dst = self.buf['feat16'][:step * nt * D].view(step, nt, D)
                dst.copy_(tap_buf[c0:c0 + step])
                self.hstage[32] = p
                self._launch(self.get_inject_tape(step))
                self.ring_tags.set(p, p + step, True)
                self.stats['inject_launches'] += 1
                self.stats['injected_rows'] += step

    def inject(self, pos0, feats):
        """Inject target features feats [n_target_layers, n, D] (Dflash35 / RefDFlash layout)
        at logical positions pos0 .. pos0 + n - 1."""
        if not isinstance(feats, torch.Tensor):
            feats = torch.as_tensor(feats)
        if feats.ndim != 3 or feats.shape[0] != len(self.layers_tgt) or feats.shape[2] != self.D:
            raise ValueError(
                f'MuseGlimmerDFlash.inject: expected [{len(self.layers_tgt)}, n, {self.D}], got {tuple(feats.shape)}'
            )
        return self.inject_taps(pos0, feats.permute(1, 0, 2).contiguous())

    def inject_rows(self, pos0, tap_buf):
        """Batched prefill inject for an arbitrary number of tap rows [n, n_target_layers, D]."""
        return self.inject_taps(pos0, tap_buf)

    def draft(self, last, n0, k=None, return_logits=False):
        """Draft k tokens (1 <= k <= self.T - 1) after anchor `last` at position n0.

        Verifies RingSlots coverage of [max(0, n0 - (W - 1)), n0) before staging (raises StaleRingError
        if any needed context slot is missing/stale).
        """
        k = self.k if k is None else int(k)
        T_d = k + 1
        if not 1 <= k <= self.k:
            raise ValueError(f'MuseGlimmerDFlash.draft: k={k} outside 1..{self.k}')
        if not 0 <= int(last) < self.vocab:
            raise ValueError(f'MuseGlimmerDFlash.draft: token {last} outside [0, {self.vocab})')
        n0 = int(n0)
        k3.check_span(n0, T_d, self.max_pos, what='MuseGlimmerDFlash.draft')
        self.ring_tags.check('draft', n0=n0, what='MuseGlimmerDFlash')

        self.ring_tags.set(n0, n0 + T_d, False)
        self.hstage[16] = int(last)
        for r in range(1, T_d):
            self.hstage[16 + r] = self.mask
        self.hstage[32] = n0
        with torch.cuda.device(self.dev):
            self._launch(self.get_draft_tape(T_d))
            torch.cuda.synchronize(self.dev)
            drafts = self.buf['out'][:k].tolist()
            self.stats['draft_launches'] += 1
            if return_logits:
                return drafts, self.buf['logits'][:T_d * self.vocab].view(T_d, self.vocab).clone()
            return drafts
