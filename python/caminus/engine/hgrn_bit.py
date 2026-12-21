"""HGRN-Bit (MMfreeLM-2.7B, ridgerchu/matmulfreellm) decoding on one card on Caminus's persistent K3 engine
(kernels/dec_hgrn_bit.hip, kernels/ops_hgrn_bit.h).

Per layer (fp32 residual x [D]; recurrent state h_cur / h_next [nl, D], committed lazily via E.params[1]):
  h = rms(x) * attn_norm   (layers > 0 fuse the previous layer's residual add x += mlp_out)
  i, f, g = BitLinear(h, i_proj / f_proj / g_proj)   (each BitLinear has its own RMSNorm -> int8 absmax quant -> 2-bit ternary MV)
  f = sigmoid(f); if layer > 0: f = lb[layer] + (1 - lb[layer]) * f
  i = silu(i) * (1 - f)
  hp = h_next if commit else h_cur; if commit: h_cur = hp; h_next = f * hp + i
  o = (rms(g) * g_norm) * silu(h_next)
  attn_out = BitLinear(o, o_proj)
  x += attn_out; h = rms(x) * mlp_norm
  gu = BitLinear(h, gate_proj)   (fused [2 * FFN, D] gate | up)
  sw = silu(gu[:FFN]) * gu[FFN:]
  mlp_out = BitLinear(sw, down_proj)
Final:
  x += mlp_out; h = rms(x) * model.norm
  logits = BitLinear(h, lm_head)   (fp32 [vocab])

One token per pass (T = 1), single persistent kernel launch per token, O(1) recurrent state (no KV cache).
"""
import contextlib
import json
import math
import os
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open

from ..device import capacity
from . import k3, upload

MODULE = 'dec_hgrn_bit'


def _load_config(path):
    cfg_path = os.path.join(path, 'config.json')
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f'HGRNBitEngine: missing {cfg_path}')
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _shapes_from_config(cfg):
    D = int(cfg['hidden_size'])
    nl = int(cfg['num_hidden_layers'])
    vocab = int(cfg['vocab_size'])
    eps = float(cfg.get('rms_norm_eps', 1e-6))
    hidden_ratio = cfg.get('hidden_ratio', 4)
    inter = cfg.get('intermediate_size')
    ffn = int(inter) if inter is not None else 256 * ((int(D * hidden_ratio * 2 / 3) + 255) // 256)
    use_lb = bool(cfg.get('use_lower_bound', True))
    return dict(D=D, nl=nl, vocab=vocab, eps=eps, ffn=ffn, use_lb=use_lb)


def _projection_bytes(cfg):
    c = _shapes_from_config(cfg)
    D, nl, vocab, ffn = c['D'], c['nl'], c['vocab'], c['ffn']
    # Packed 2-bit ternary weights (uint32: 16 weights per 4 bytes = 0.25 bytes/weight)
    layer_bit = (4 * D * D + 2 * ffn * D + D * ffn) // 4
    lm_bit = (vocab * D) // 4
    # BF16 embedding table (uint16 view)
    emb_bytes = vocab * D * 2
    # FP32 norms: per layer (attn_norm, i/f/g/o BitLinear norms, g_norm, mlp_norm, gate_proj norm = 8*D; down_proj norm = ffn)
    norm_bytes = (nl * (8 * D + ffn) + 2 * D) * 4
    lb_bytes = (nl * D * 4) if c['use_lb'] else 0
    # Recurrent state: h_cur + h_next [nl, D] fp32
    state_bytes = 2 * nl * D * 4
    # Scratch buffers + logits + sync/tape overhead
    scratch_bytes = (10 * D + 3 * ffn + vocab) * 4 + (4 * D + ffn) + 2 * 1024 * 1024
    return nl * layer_bit + lm_bit + emb_bytes + norm_bytes + lb_bytes + state_bytes + scratch_bytes


class HGRNBitEngine:
    """Single-card persistent K3 engine for HGRN-Bit (MMfreeLM-2.7B) with full Caminus serving contract."""
    TAPE_MIB = 4

    def __init__(self, path, device=0, max_ctx=4096, limit_us=200_000, module=MODULE, per_wgp=4,
                 rpt=16, rpt_mlp=64, rpt_head=64, vram_check=True, vram_extra_mib=0.0, max_retries=3,
                 rpt_ifg=32, rpt_down=32, balanced=False):
        if not os.path.isdir(path):
            raise ValueError(f'HGRNBitEngine: {path!r} is not a HuggingFace model directory')
        if isinstance(max_ctx, bool) or not isinstance(max_ctx, (int, np.integer)) or int(max_ctx) < 1:
            raise ValueError(f'HGRNBitEngine: max_ctx {max_ctx!r} must be a positive int')
        if module not in k3.HGRN_BIT_MODULES:
            raise ValueError(f'HGRNBitEngine: module {module!r} not in {k3.HGRN_BIT_MODULES}')

        self.path = path
        self.cfg = cfg = _load_config(path)
        sh = _shapes_from_config(cfg)
        self.D, self.nl, self.vocab, self.eps, self.ffn = sh['D'], sh['nl'], sh['vocab'], sh['eps'], sh['ffn']
        self.use_lower_bound = sh['use_lb']

        if cfg.get('use_short_conv', False):
            raise ValueError('HGRNBitEngine: use_short_conv=True is not supported')
        if int(cfg.get('num_heads', 1)) != 1 or int(cfg.get('expand_ratio', 1)) != 1:
            raise ValueError(f'HGRNBitEngine: expected num_heads=1, expand_ratio=1; got '
                             f'{cfg.get("num_heads")} / {cfg.get("expand_ratio")}')
        if self.D % 16 != 0 or self.ffn % 16 != 0:
            raise ValueError(f'HGRNBitEngine: D={self.D} and ffn={self.ffn} must be multiples of 16')

        self.dev = int(device)
        self.devs = [self.dev]
        self.ntok = 1
        self.spec_T = 1
        self.max_ctx = int(max_ctx)
        self.limit_us = int(limit_us)
        self.module = str(module)
        self.model_tag = 'hgrn_bit'
        self.per_wgp = per_wgp
        self.rpt = int(rpt)
        self.rpt_ifg = int(rpt_ifg)
        self.rpt_mlp = int(rpt_mlp)
        self.rpt_down = int(self.rpt if rpt_down is None else rpt_down)
        self.rpt_head = int(rpt_head)
        self.balanced = bool(balanced)

        self.vram_mib = _projection_bytes(cfg) / 2 ** 20 + 256
        self.h2d = upload.Uploader([self.dev], upload.mode_of(), upload.UploadLog.from_env(),
                                   what=f'HGRNBitEngine {os.path.basename(os.path.normpath(path))}')
        if vram_check:
            capacity.check([self.dev], [self.vram_mib + float(vram_extra_mib)],
                           f'HGRNBitEngine {os.path.basename(os.path.normpath(path))} '
                           f'(max_ctx {self.max_ctx}: {self.vram_mib:.0f} MiB + {float(vram_extra_mib):.0f} MiB after it)')

        torch.cuda.set_device(self.dev)
        if self.per_wgp == 'card':
            self.per_wgp = k3.card_per_wgp()
        else:
            self.per_wgp = int(self.per_wgp)

        # Serving engine contract attributes (K3Session / PromptCache / KPassOnly)
        self.pos_host = 0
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
        self.feature_layers = []
        self.feature_card = 0
        self.features = None
        self.ple_layers = None
        self.gdn_keys = 0
        self.moe_blocks = 0
        self.vocab_share = 1.0

        with torch.cuda.device(self.dev):
            self._load_logged()
            self._build_tape()

    @staticmethod
    def projection_mib(path, max_ctx=4096):
        """Estimated VRAM MiB from config.json alone (no GPU, no tensor reads); O(1) in max_ctx."""
        cfg = _load_config(path)
        return _projection_bytes(cfg) / 2 ** 20 + 256

    @staticmethod
    def recurrent_mib(path):
        """MiB of recurrent state (h_cur + h_next) per prompt-cache checkpoint slot."""
        c = _shapes_from_config(_load_config(path))
        return 2 * c['nl'] * c['D'] * 4 / 2 ** 20

    @staticmethod
    def kv_pos_mib(path):
        """MiB of KV cache per position (0: pure recurrent model)."""
        return 0.0

    # -- weights -----------------------------------------------------------------------------------------------------------
    def _open_shards(self, stack):
        index_path = os.path.join(self.path, 'model.safetensors.index.json')
        if os.path.isfile(index_path):
            with open(index_path, 'r', encoding='utf-8') as f:
                wmap = json.load(f)['weight_map']
            readers = {}
            for fn in sorted(set(wmap.values())):
                readers[fn] = stack.enter_context(safe_open(os.path.join(self.path, fn), framework='pt', device='cpu'))

            def get(name):
                if name not in wmap:
                    raise KeyError(f'HGRNBitEngine: missing tensor {name!r} in {index_path}')
                return readers[wmap[name]].get_tensor(name)

            return get, set(wmap.keys())

        single_path = os.path.join(self.path, 'model.safetensors')
        if not os.path.isfile(single_path):
            raise FileNotFoundError(f'HGRNBitEngine: neither model.safetensors.index.json nor model.safetensors in {self.path}')
        reader = stack.enter_context(safe_open(single_path, framework='pt', device='cpu'))
        keys = set(reader.keys())

        def get(name):
            if name not in keys:
                raise KeyError(f'HGRNBitEngine: missing tensor {name!r} in {single_path}')
            return reader.get_tensor(name)

        return get, keys

    def _up_f32(self, t, name, n):
        a = np.ascontiguousarray(t.detach().to(device='cpu', dtype=torch.float32).numpy())
        if a.size != n:
            raise ValueError(f'HGRNBitEngine: {name} has {a.size} elems, expected {n}')
        return self.h2d.up(a.reshape(-1), name, 0, 'vec')

    def _up_bit(self, t, name, rows, cols):
        if tuple(t.shape) != (rows, cols):
            raise ValueError(f'HGRNBitEngine: {name} is {tuple(t.shape)}, expected {(rows, cols)}')
        packed, alpha = k3.repack_ternary(t)
        w = self.h2d.up(np.ascontiguousarray(packed.numpy()), name, 0, 'mat')
        return w, float(alpha)

    def _load(self):
        D, nl, vocab, ffn = self.D, self.nl, self.vocab, self.ffn
        self.L = []
        self._pass_weight_bytes = 0
        with contextlib.ExitStack() as stack:
            get, keys = self._open_shards(stack)

            # Embedding: BF16 [vocab, D], uploaded via uint16 view (shared memory with bf16 view)
            emb_cpu = get('model.embeddings.weight').detach().to(device='cpu', dtype=torch.bfloat16).contiguous()
            if tuple(emb_cpu.shape) != (vocab, D):
                raise ValueError(f'HGRNBitEngine: model.embeddings.weight is {tuple(emb_cpu.shape)}, expected {(vocab, D)}')
            emb_u16_np = np.ascontiguousarray(emb_cpu.view(torch.uint16).numpy())
            del emb_cpu
            self.emb_u16 = self.h2d.up(emb_u16_np, 'model.embeddings.weight', 0, 'emb')
            del emb_u16_np
            self.emb_dev = self.emb_u16.view(torch.bfloat16)
            self._pass_weight_bytes += D * 2   # one embedding row per decode pass

            # Lower bounds: softmax + cumsum - lb[0] in BF16, uploaded as FP32 [nl, D]
            if self.use_lower_bound and 'model.lower_bounds' in keys:
                w_lb = get('model.lower_bounds')
                if tuple(w_lb.shape) != (nl, D):
                    raise ValueError(f'HGRNBitEngine: model.lower_bounds is {tuple(w_lb.shape)}, expected {(nl, D)}')
                lb = w_lb.to(torch.bfloat16).softmax(0)
                lb = (lb.cumsum(0) - lb[0]).float().contiguous()
                self.lb = self.h2d.up(np.ascontiguousarray(lb.numpy()), 'model.lower_bounds', 0, 'vec')
                del w_lb, lb
                self._pass_weight_bytes += max(0, nl - 1) * D * 4
            else:
                self.lb = None

            for l in range(nl):
                p = f'model.layers.{l}.'
                d = {}
                d['attn_norm'] = self._up_f32(get(p + 'attn_norm.weight'), p + 'attn_norm.weight', D)
                d['i_norm'] = self._up_f32(get(p + 'attn.i_proj.norm.weight'), p + 'attn.i_proj.norm.weight', D)
                d['i_w'], d['i_a'] = self._up_bit(get(p + 'attn.i_proj.weight'), p + 'attn.i_proj.weight', D, D)
                d['f_norm'] = self._up_f32(get(p + 'attn.f_proj.norm.weight'), p + 'attn.f_proj.norm.weight', D)
                d['f_w'], d['f_a'] = self._up_bit(get(p + 'attn.f_proj.weight'), p + 'attn.f_proj.weight', D, D)
                d['g_norm_in'] = self._up_f32(get(p + 'attn.g_proj.norm.weight'), p + 'attn.g_proj.norm.weight', D)
                d['g_w'], d['g_a'] = self._up_bit(get(p + 'attn.g_proj.weight'), p + 'attn.g_proj.weight', D, D)
                d['g_norm'] = self._up_f32(get(p + 'attn.g_norm.weight'), p + 'attn.g_norm.weight', D)
                d['o_norm'] = self._up_f32(get(p + 'attn.o_proj.norm.weight'), p + 'attn.o_proj.norm.weight', D)
                d['o_w'], d['o_a'] = self._up_bit(get(p + 'attn.o_proj.weight'), p + 'attn.o_proj.weight', D, D)
                d['mlp_norm'] = self._up_f32(get(p + 'mlp_norm.weight'), p + 'mlp_norm.weight', D)
                d['gate_norm'] = self._up_f32(get(p + 'mlp.gate_proj.norm.weight'), p + 'mlp.gate_proj.norm.weight', D)
                d['gate_w'], d['gate_a'] = self._up_bit(get(p + 'mlp.gate_proj.weight'), p + 'mlp.gate_proj.weight', 2 * ffn, D)
                d['down_norm'] = self._up_f32(get(p + 'mlp.down_proj.norm.weight'), p + 'mlp.down_proj.norm.weight', ffn)
                d['down_w'], d['down_a'] = self._up_bit(get(p + 'mlp.down_proj.weight'), p + 'mlp.down_proj.weight', D, ffn)
                self.L.append(d)
                self._pass_weight_bytes += (4 * D * D + 2 * ffn * D + D * ffn) // 4 + (8 * D + ffn) * 4

            self.out_norm = self._up_f32(get('model.norm.weight'), 'model.norm.weight', D)
            self.lm_norm = self._up_f32(get('lm_head.norm.weight'), 'lm_head.norm.weight', D)
            self.lm_w, self.lm_a = self._up_bit(get('lm_head.weight'), 'lm_head.weight', vocab, D)
            self._pass_weight_bytes += (vocab * D) // 4 + 2 * D * 4

        # Recurrent state [nl, D] FP32
        self.h_cur = torch.zeros((nl, D), dtype=torch.float32, device='cuda')
        self.h_next = torch.zeros((nl, D), dtype=torch.float32, device='cuda')
        self.state = {(0, 'hgrn_cur'): self.h_cur, (0, 'hgrn_next'): self.h_next}

        # KPassOnly reads m.T['token_embd.weight'].shape[1]; K3Session reads m.T['output.weight'].shape[1]
        emb_t = self.emb_dev.T
        self.T = {'token_embd.weight': emb_t, 'output.weight': emb_t}

        self.wsum0 = self.weight_sums()
        self.h2d.check_sums(self.wsum0)

    def _load_logged(self):
        self.h2d.begin('HGRNBitEngine', self.path)
        try:
            self._load()
        except BaseException as e:
            self.h2d.failed(e)
            raise
        self.h2d.finish()

    _LAYER_TENSORS = (
        ('attn_norm', 'attn_norm.weight'),
        ('i_norm', 'attn.i_proj.norm.weight'),
        ('i_w', 'attn.i_proj.weight'),
        ('f_norm', 'attn.f_proj.norm.weight'),
        ('f_w', 'attn.f_proj.weight'),
        ('g_norm_in', 'attn.g_proj.norm.weight'),
        ('g_w', 'attn.g_proj.weight'),
        ('g_norm', 'attn.g_norm.weight'),
        ('o_norm', 'attn.o_proj.norm.weight'),
        ('o_w', 'attn.o_proj.weight'),
        ('mlp_norm', 'mlp_norm.weight'),
        ('gate_norm', 'mlp.gate_proj.norm.weight'),
        ('gate_w', 'mlp.gate_proj.weight'),
        ('down_norm', 'mlp.down_proj.norm.weight'),
        ('down_w', 'mlp.down_proj.weight'),
    )

    def weight_sums(self):
        """{tensor name: upload.word_sum(device tensor)} for weight integrity verification."""
        with torch.cuda.device(self.dev):
            out = {'model.embeddings.weight': upload.word_sum(self.emb_u16)}
            if self.lb is not None:
                out['model.lower_bounds'] = upload.word_sum(self.lb)
            for l, d in enumerate(self.L):
                p = f'model.layers.{l}.'
                for k, suffix in self._LAYER_TENSORS:
                    out[p + suffix] = upload.word_sum(d[k])
            out['model.norm.weight'] = upload.word_sum(self.out_norm)
            out['lm_head.norm.weight'] = upload.word_sum(self.lm_norm)
            out['lm_head.weight'] = upload.word_sum(self.lm_w)
        return out

    # -- the tape ----------------------------------------------------------------------------------------------------------
    def _build_tape(self):
        D, ffn = self.D, self.ffn
        B = lambda n, dt=torch.float32: torch.zeros(n, dtype=dt, device='cuda')
        s = self.buf = dict(
            x=B(D),
            qa_i=B(D, torch.int8), qa_f=B(D, torch.int8), qa_g=B(D, torch.int8),
            qa_d=B(D, torch.int8), qa_ffn=B(ffn, torch.int8),
            meta_i=B(2, torch.int32), meta_f=B(2, torch.int32), meta_g=B(2, torch.int32),
            meta_d=B(2, torch.int32),
            i_out=B(D), f_out=B(D), g_out=B(D),
            attn_out=B(D), gu_out=B(2 * ffn), mlp_out=B(D),
            logits=B(self.vocab),
        )
        assert sum(v.numel() * v.element_size() for v in s.values()) <= self.TAPE_MIB * 2 ** 20, 'TAPE_MIB'

        # Per-pass staging block (32 x int32): [0..15] E.params ([1] = commit 0|1), [16] = tok, [17] = pos
        self.hstage = torch.zeros(32, dtype=torch.int32, pin_memory=True)
        self.dstage = B(32, torch.int32)
        self.tok = self.dstage[16:17]
        self.pos = self.dstage[17:18]

        grid = k3.resident_grid(self.module, self.per_wgp)
        # Allocate 2 extra int32 words immediately after STATUS_WORDS in E.sync for fused OP_HGRN_ARGMAX output
        # ({float_bits(max_val), argmax_idx}) so one 40-byte D2H copy brings both status and greedy argmax!
        sync_buf = torch.zeros(k3.SYNC_WORDS + 2, dtype=torch.int32, device='cuda')
        E = self.E = k3.Engine(module=self.module, grid=grid, T=1, limit_us=self.limit_us, sync=sync_buf)
        E.params = self.dstage[0:16]
        E._guard_pos(self.pos, self.max_ctx)
        self._d_argmax = sync_buf[k3.SYNC_WORDS:k3.SYNC_WORDS + 2]

        self.seg_names = {}
        self.layer_seg = []

        def named(si, name):
            self.seg_names[si] = name
            return si

        prev = named(E.hgrn_emb(self.emb_u16, self.tok, s['x'], self.vocab, D), 'model.embeddings.weight')
        for l, d in enumerate(self.L):
            self.layer_seg.append((l, len(E.segs)))
            p = f'L{l}.'
            q3 = named(E.hgrn_add_rms_quant3(
                s['x'], d['attn_norm'],
                (d['i_norm'], d['f_norm'], d['g_norm_in']),
                (s['qa_i'], s['qa_f'], s['qa_g']),
                (s['meta_i'], s['meta_f'], s['meta_g']),
                self.eps, delta=s['mlp_out'] if l else None, dep=prev,
            ), p + 'attn_norm_q3')

            # Fused 3-branch i/f/g ternary matvec (zero inter-branch barriers, full GPU saturation)
            if self.balanced and D % 8 == 0:
                tpb = min(grid // 3, D // 8)
                mifg = named(E.bit_mv3(
                    (
                        (d['i_w'], d['i_a'], s['qa_i'], s['meta_i'], s['i_out']),
                        (d['f_w'], d['f_a'], s['qa_f'], s['meta_f'], s['f_out']),
                        (d['g_w'], d['g_a'], s['qa_g'], s['meta_g'], s['g_out']),
                    ),
                    D, D, tasks_per_branch=tpb, dep=q3,
                ), p + 'ifg_proj')
            else:
                mifg = named(E.bit_mv3(
                    (
                        (d['i_w'], d['i_a'], s['qa_i'], s['meta_i'], s['i_out']),
                        (d['f_w'], d['f_a'], s['qa_f'], s['meta_f'], s['f_out']),
                        (d['g_w'], d['g_a'], s['qa_g'], s['meta_g'], s['g_out']),
                    ),
                    D, D, rows_per_task=self.rpt_ifg, dep=q3,
                ), p + 'ifg_proj')

            lb_l = None if (l == 0 or self.lb is None) else self.lb[l]
            rq = named(E.hgrn_recurr_quant(
                s['i_out'], s['f_out'], s['g_out'], lb_l,
                self.h_cur[l], self.h_next[l], d['g_norm'], d['o_norm'],
                s['qa_d'], s['meta_d'], E.params, self.eps, dep=mifg,
            ), p + 'recurr_q')

            if self.balanced and D % 8 == 0:
                mo = named(E.bit_mv(d['o_w'], d['o_a'], D, D, s['qa_d'], s['meta_d'], s['attn_out'],
                                    ntask=min(grid, D // 8), dep=rq), p + 'o_proj')
            else:
                mo = named(E.bit_mv(d['o_w'], d['o_a'], D, D, s['qa_d'], s['meta_d'], s['attn_out'],
                                    rows_per_task=self.rpt, dep=rq), p + 'o_proj')

            mq = named(E.hgrn_add_rms_quant(
                s['x'], d['mlp_norm'], d['gate_norm'], s['qa_d'], s['meta_d'],
                self.eps, delta=s['attn_out'], dep=mo,
            ), p + 'mlp_norm_q')

            if self.balanced and (2 * ffn) % 8 == 0:
                mgu = named(E.bit_mv(d['gate_w'], d['gate_a'], 2 * ffn, D, s['qa_d'], s['meta_d'], s['gu_out'],
                                     ntask=min(grid, (2 * ffn) // 8), dep=mq), p + 'gate_proj')
            else:
                mgu = named(E.bit_mv(d['gate_w'], d['gate_a'], 2 * ffn, D, s['qa_d'], s['meta_d'], s['gu_out'],
                                     rows_per_task=self.rpt_mlp, dep=mq), p + 'gate_proj')

            swq = named(E.hgrn_swiglu_quant(
                s['gu_out'], d['down_norm'], s['qa_ffn'], s['meta_d'], self.eps, dep=mgu,
            ), p + 'swiglu_q')

            if self.balanced and D % 8 == 0:
                prev = named(E.bit_mv(d['down_w'], d['down_a'], D, ffn, s['qa_ffn'], s['meta_d'], s['mlp_out'],
                                      ntask=min(grid, D // 8), dep=swq), p + 'down_proj')
            else:
                prev = named(E.bit_mv(d['down_w'], d['down_a'], D, ffn, s['qa_ffn'], s['meta_d'], s['mlp_out'],
                                      rows_per_task=self.rpt_down, dep=swq), p + 'down_proj')

        self.layer_seg.append(('head', len(E.segs)))
        qlm = named(E.hgrn_add_rms_quant(
            s['x'], self.out_norm, self.lm_norm, s['qa_d'], s['meta_d'],
            self.eps, delta=s['mlp_out'], dep=prev,
        ), 'lm_head.norm_q')
        if self.balanced and self.vocab % 8 == 0:
            lm = named(E.bit_mv(self.lm_w, self.lm_a, self.vocab, D, s['qa_d'], s['meta_d'], s['logits'],
                                ntask=min(grid, self.vocab // 8), dep=qlm), 'lm_head')
        else:
            lm = named(E.bit_mv(self.lm_w, self.lm_a, self.vocab, D, s['qa_d'], s['meta_d'], s['logits'],
                                rows_per_task=self.rpt_head, dep=qlm), 'lm_head')
        named(E.hgrn_argmax(s['logits'], self._d_argmax, dep=lm), 'lm_head.argmax')

        E.build()
        self._server_buffers()

    def _server_buffers(self):
        self.logits = self.buf['logits'].view(1, self.vocab)
        self.vh = self.vocab // 2
        self.logits_half = [self.logits[:, :self.vh], self.logits[:, self.vh:]]
        self.shard_devs = [self.dev, self.dev]
        self.h_st_res = torch.zeros(k3.STATUS_WORDS + 2, dtype=torch.int32, pin_memory=True)
        self._d_st_res = self.E.sync[2 * k3.MAXSEG:2 * k3.MAXSEG + k3.STATUS_WORDS + 2]
        self.h_st = self.h_st_res[:k3.STATUS_WORDS]
        self.ev_done = torch.cuda.Event()
        self.engines = [self.E]

    # -- decode / serving contract -----------------------------------------------------------------------------------------
    @property
    def staged(self):
        """The position the staging block holds for the next launch."""
        return int(self.hstage[17])

    def commit_max(self):
        return 1

    def reset(self):
        """Start a new sequence: zero recurrent states h_cur / h_next and clear poisoned (broken stays sticky)."""
        with torch.cuda.device(self.dev):
            self.h_cur.zero_()
            self.h_next.zero_()
        self.pos_host = 0
        self.last_T = 0
        self.seq += 1
        self.fresh = True
        self.poisoned = None

    def prefetch(self, tokens, positions):
        """No-op hook for the speculative decoding loop."""

    def _check(self, tokens, i0, commit, what):
        if self.broken:
            raise getattr(self, '_broken_error', k3.NonFiniteLogits)(f'{what}: refused: {self.broken}')
        if self.poisoned:
            raise k3.ContextBoundsError(f'{what}: refused until reset(): {self.poisoned}')
        k3.check_span(i0, 1, self.max_ctx, commit=commit, ntok=1, what=what)
        if tokens is not None and len(tokens) < i0 + 1:
            raise k3.ContextBoundsError(f'{what}: position {i0} but {len(tokens)} tokens')

    def _stage(self, tok, i0):
        if not 0 <= tok < self.vocab:
            raise ValueError(f'HGRNBitEngine: token {tok} outside the vocabulary ({self.vocab})')
        self.hstage[16] = tok
        self.hstage[17] = int(i0)

    def step(self, tok, trace=None):
        """Run one token at pos_host (committing previous step unless fresh); returns device fp32 logits [vocab]."""
        i0 = self.pos_host
        self._run_tok(int(tok), i0, 0 if self.fresh else 1, False, trace)
        return self.buf['logits']

    def step_token(self, tokens, i):
        """Run position i; returns the greedy next token id (int)."""
        return self._run(tokens, i, 0 if self.fresh else 1, True)[0]

    def verify(self, tokens, i0, commit):
        """Run position i0 after applying lazy commit (0 or 1); returns cloned fp32 logits [1, vocab]."""
        self._run(tokens, i0, commit, False)
        return self.logits.clone()

    def verify_tokens(self, tokens, i0, commit):
        """Run position i0 after applying lazy commit (0 or 1); returns [greedy_token_id]."""
        return self._run(tokens, i0, commit, True)

    def launch_tokens(self, tokens, i0, commit):
        """Launch pass without waiting (device sampler queues behind it); follow with finish_pass(i0, commit)."""
        self._check(tokens, i0, commit, 'HGRNBitEngine pass')
        self._stage(int(tokens[i0]), i0)
        self._tok = False
        self.fresh = False
        self._pass_launch(i0, commit)

    def finish_pass(self, i0, commit):
        """Wait for launch_tokens' pass, retrying on bail. Returns True if rerun."""
        bad = self._pass_wait(i0)
        if not bad:
            self.pos_host = i0 + 1
            return False
        for attempt in range(1, self.max_retries + 1):
            self.bails.append((i0, attempt - 1, bad))
            print(f'k3 hgrn_bit: a wait gave up at position {i0} (attempt {attempt}), running the pass again: '
                  + '; '.join(bad), file=sys.stderr, flush=True)
            bad = self._pass(i0, 0)
            if not bad:
                self.pos_host = i0 + 1
                return True
        self.bails.append((i0, self.max_retries, bad))
        raise RuntimeError(f'k3 hgrn_bit: a wait gave up at position {i0} in {self.max_retries + 1} attempts: '
                           + '; '.join(bad))

    def _run(self, tokens, i0, commit, tok):
        self._check(tokens, i0, commit, 'HGRNBitEngine pass')
        return self._run_tok(int(tokens[i0]), i0, commit, tok)

    def _run_tok(self, token, i0, commit, tok, trace=None):
        self._check(None, i0, commit, 'HGRNBitEngine pass')
        self._stage(token, i0)
        self.fresh = False
        self._tok = tok
        for attempt in range(self.max_retries + 1):
            bad = self._pass(i0, commit if attempt == 0 else 0, trace)
            if not bad:
                break
            self.bails.append((i0, attempt, bad))
            print(f'k3 hgrn_bit: a wait gave up at position {i0} (attempt {attempt + 1}), running the pass again: '
                  + '; '.join(bad), file=sys.stderr, flush=True)
        else:
            raise RuntimeError(f'k3 hgrn_bit: a wait gave up at position {i0} in {self.max_retries + 1} attempts: '
                               + '; '.join(bad))
        self.pos_host = i0 + 1
        if not tok:
            return None
        return [int(self.h_st_res[k3.STATUS_WORDS + 1])]

    def _pass(self, i0, commit, trace=None):
        self._pass_launch(i0, commit, trace)
        return self._pass_wait(i0)

    def _pass_launch(self, i0, commit, trace=None):
        self._check(None, i0, commit, 'HGRNBitEngine._pass')
        if int(self.hstage[17]) != i0:
            raise k3.ContextBoundsError(f'HGRNBitEngine._pass: staged position {int(self.hstage[17])} != {i0}')
        self.token += 1
        self.last_T = 1
        self.hstage[1] = int(commit)
        with torch.cuda.device(self.dev):
            self.dstage.copy_(self.hstage, non_blocking=True)
            self.E.run(check=False) if trace is None else self.E.run(check=False, trace=trace)
            self.h_st_res.copy_(self._d_st_res, non_blocking=True)
            self.ev_done.record()

    def _pass_wait(self, i0):
        self.ev_done.synchronize()
        st_all = self.h_st_res.tolist()
        st = st_all[:k3.STATUS_WORDS]
        b = k3.bounds_status(st)
        if b:
            with torch.cuda.device(self.dev):
                torch.cuda.synchronize()
                self.E.sync.zero_()
            self.poisoned = f'the device bound guard caught an out-of-range value at pass position {i0}: {b}'
            raise k3.ContextBoundsError(f'k3 hgrn_bit: {self.poisoned}')
        if self._tok:
            max_val = struct.unpack('<f', struct.pack('<i', st_all[k3.STATUS_WORDS]))[0]
            if not math.isfinite(max_val):
                self.mark_broken(f'non-finite logits (max {max_val}) at pass position {i0}')
        if st[1]:
            with torch.cuda.device(self.dev):
                torch.cuda.synchronize()
                names = {v: k for k, v in vars(k3).items() if k.startswith('OP_')}
                rep = (f'segment {st[2]} = {names.get(self.E.segs[st[2]].op)} '
                       f'{self.seg_names.get(st[2], "")} (seen {st[3]}); {self.E.stall_report()}')
                self.E.sync.zero_()
            return [rep]
        return []

    def selfcheck(self, toks=(1, 450, 7483, 310, 3444)):
        """Startup sanity check: run fixed tokens on fresh states, assert finite logits, then reset()."""
        self.reset()
        try:
            for t in toks:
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
        """One card: no replicas."""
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
        except Exception as e:  # noqa: BLE001
            rep += f'; the weight check failed ({type(e).__name__}: {e})'
        self.broken = rep
        raise error_cls(f'HGRNBitEngine: {rep}')
