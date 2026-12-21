"""K3 decode engine helpers (kernels/k3_*.hip)."""
import ctypes, os, struct, sys
import numpy as np
import torch
from ..device import hip as _hip
from ..device.hip import Module

_mod = {}

GRID_WGS = 200   # the engine's grid on a card: the workgroups-per-WGP count whose grid is nearest this many workgroups
                 # (RX 7900 XTX, 48 WGPs: 4 = 192 workgroups; RX 7900 XT, 42 WGPs: 5 = 210), with the attention split
                 # into as many tasks as that grid runs at once (splits_for). Interleaved at the same positions, 3
                 # rounds of 24 tokens, with the link keep-alive in the tape, ms per token at depth 8 / 1,024 / 4,096 /
                 # 16,384 / 40,900 (workgroups per WGP, splits):
                 #   XTX  6, 64 (the grid and the layout before): 4.110 / 4.331 / 5.085 / 6.675 / 9.393
                 #        5, 60: 3.932 / 4.215 / 4.735 / 6.242 / 9.141     4, 48: 3.968 / 4.206 / 4.679 / 6.183 / 8.986
                 #        3, 36: 4.076 / 4.334 / 4.812 / 6.230 / 8.969     4, 40: 3.975 / 4.191 / 4.665 / 6.220 / 9.147
                 #   XT   6, 64 (before): 4.775 / 5.147 / 5.858 / 7.612    6, 63: 4.709 / 5.130 / 5.782 / 7.560
                 #        5, 52: 4.768 / 5.024 / 5.646 / 7.345             4, 42: 4.816 / 5.116 / 5.637 / 7.412
                 # A segment's hop costs each active wave its share of the SIMD, so fewer workgroups than fit hop faster;
                 # the attention's tasks must fit the grid at once (XTX, 5 per WGP with 64 splits at 40,900: 10.634).


def card_per_wgp():
    """workgroups per WGP of the engine's grid on the current card (GRID_WGS); env K3_CARD_PER_WGP sets it (a test of
    another card's grid and objects on this one)"""
    if os.environ.get('K3_CARD_PER_WGP'): return int(os.environ['K3_CARD_PER_WGP'])
    wgps = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return max(1, min(8, int(GRID_WGS / wgps + 0.5)))


def card_object(name):
    """the code object file a module loads on the current card: <name>_w<N> when build.sh made one for this card's grid
    (N = card_per_wgp(): the own decode modules' _w4, VGPR cap 192 for the XTX's 4 per WGP, kernels/dec_core.hip K3_PER_WGP),
    else <name> itself. The module keeps its name everywhere else (the engine's module lists, the tapes); env
    K3_CARD_OBJECTS=0 always loads <name>"""
    if os.environ.get('K3_CARD_OBJECTS', '1') == '0' or not torch.cuda.is_available(): return name
    alt = f'{name}_w{card_per_wgp()}'
    return alt if os.path.isfile(os.path.join(_hip.BUILD, alt + '.hsaco')) else name


def _m(name):
    dev = torch.cuda.current_device()
    if (dev, name) not in _mod: _mod[(dev, name)] = Module(card_object(name))
    return _mod[(dev, name)]


def per_wgp_fits(module, fn='k3_run'):
    """workgroups of `fn` one WGP holds at once: by LDS (WGP_LDS / its static LDS) and by VGPRs (256 threads = 2 wave32
    waves on each of the WGP's 4 SIMDs; 1536 VGPRs per SIMD lane in granules of 24, at most 16 waves per SIMD)"""
    k = getattr(_m(module), fn)
    v = -(-max(1, k.vgprs()) // 24) * 24
    return min(WGP_LDS // max(1, k.lds_bytes()), min(16, 1536 // v) // 2)


def repack_mv(q):
    """int4 weight codes [N, K] (int, -8..7) -> the decode matvec layout [N, K / 2] uint8: per 8 consecutive k, byte i
    holds u[k+i] in the low nibble and u[k+4+i] in the high nibble, u = code + 8"""
    N, K = q.shape
    u = (q.to(torch.int16) + 8).reshape(N, K // 8, 2, 4)        # [.., half (k+0..3 | k+4..7), i]
    return (u[:, :, 0, :] | (u[:, :, 1, :] << 4)).to(torch.uint8).reshape(N, K // 2).contiguous()


def unpack_codes(c):
    """packed int4 codes (caminus.device.gemm.pack_int4 / actq layout) [.., K/2] -> int8 [.., K]"""
    lo = (c & 0xF).to(torch.int16); hi = (c >> 4).to(torch.int16)
    q = torch.stack([lo, hi], -1).reshape(*c.shape[:-1], -1)
    return torch.where(q > 7, q - 16, q).to(torch.int8)


def repack_ternary(w):
    """2D BF16/FP32 weight matrix [N, K] (K % 16 == 0) -> (packed_u32 [N, K // 16] CPU tensor, alpha float).
    Quantizes w to ternary q in {-1, 0, 1} with alpha = max(mean(|w|), 1e-5), shifts to c = q + 1 in {0, 1, 2},
    and packs 16 consecutive weights into one little-endian uint32 in 4 byte-aligned 2-bit planes for sudot4:
    byte b (0..3) holds c[b] | (c[4+b] << 2) | (c[8+b] << 4) | (c[12+b] << 6)."""
    if w.ndim != 2:
        raise ValueError(f'repack_ternary: expected 2D tensor, got shape {tuple(w.shape)}')
    N, K = int(w.shape[0]), int(w.shape[1])
    if K <= 0 or K % 16 != 0:
        raise ValueError(f'repack_ternary: K={K} must be a positive multiple of 16')
    wf = w.detach().to(device='cpu', dtype=torch.float32)
    alpha = float(max(wf.abs().mean().item(), 1e-5))
    q = torch.clamp(torch.round(wf / alpha), -1, 1).to(torch.int8)
    c = (q + 1).to(torch.uint8).reshape(N, K // 16, 4, 4)
    b = c[:, :, 0, :].clone()
    b.bitwise_or_(c[:, :, 1, :] << 2)
    b.bitwise_or_(c[:, :, 2, :] << 4)
    b.bitwise_or_(c[:, :, 3, :] << 6)
    b = b.contiguous()
    if sys.byteorder == 'little':
        packed = b.view(torch.uint32).reshape(N, K // 16).contiguous()
    else:
        b32 = b.to(torch.int64)
        packed = (b32[:, :, 0] | (b32[:, :, 1] << 8) | (b32[:, :, 2] << 16) | (b32[:, :, 3] << 24)).to(torch.uint32).contiguous()
    return packed, alpha


def mv_g128(w_mv, gs, a, rs, out_dtype=torch.bfloat16):
    """y [N] = the decode matvec (kernels/dec_core_mv.hip): w_mv from repack_mv, gs [N, K / 128] fp32, a int8 codes [K], rs
    the row scale (python float)"""
    N, Kh = w_mv.shape; K = 2 * Kh; G = K // 128
    asum = a.to(torch.int32).reshape(G, 128).sum(-1).to(torch.int32).contiguous()
    y = torch.empty(N, device=w_mv.device, dtype=out_dtype)
    _m('dec_core_mv').k3_mv_g128(((N + 7) // 8,), (256,), w_mv, gs, a.contiguous(), asum, ctypes.c_float(rs), y,
                          ctypes.c_int(N), ctypes.c_int(K), ctypes.c_int(int(out_dtype == torch.float32)))
    return y


# ---- the engine (kernels/dec_core.hip) ----
OP_NOP, OP_MATVEC_G128, OP_GG_Q8_1, OP_GG_MV, OP_GG_MOE_GU, OP_GG_MOE_DOWN = 0, 1, 2, 3, 4, 5
OP_F32_MV, OP_ROUTER, OP_SHEXP_ADD, OP_RMS_MUL, OP_HC_MEAN, OP_HC_POST = 6, 7, 8, 9, 10, 11
OP_GDN_CONV, OP_GDN_L2, OP_GDN_GATES, OP_GDN_STEP, OP_GDN_NORM = 12, 13, 14, 15, 16
OP_QK_NR, OP_KV_APPEND, OP_ATTN_DEC, OP_GATE_MUL = 17, 18, 19, 20
OP_PLE_GATE, OP_PLE_CONV, OP_ADD_SUM, OP_HADAMARD = 21, 22, 23, 24
OP_HC_POST_RMS, OP_XCHG, OP_GDN_SAVE, OP_HC_AVG, OP_GG_GU_DENSE = 25, 26, 27, 28, 29
OP_BF16_MV = 30   # the dec_q4x_gsq modules only (docs/specs/spec-gsq-port.md 4c, S2): llama.cpp's mul_mat_vec_f order
# the DFlash 2 drafter's module only (kernels/objects.tsv dec_q4x_dflash, kernels/ops_q4x_dflash.h; python/caminus/decode/dflash.py)
OP_DF_CONV, OP_DF_TOPK, OP_DF_SELECT, OP_DF_EMBED, OP_DF_MVCONV, OP_DF_ACCEPT = 31, 32, 33, 34, 35, 36
DF_OPS = {OP_DF_CONV: 'CONV', OP_DF_TOPK: 'TOPK', OP_DF_SELECT: 'SELECT', OP_DF_EMBED: 'EMBED', OP_DF_MVCONV: 'MVCONV',
          OP_DF_ACCEPT: 'ACCEPT'}
# the QSA indexer ops (kernels/ops_qsa.h; docs/specs/spec-qsa.md S2-S4): compiled only into the GSQ-RCO Coder's QSA
# modules dec_q4x_gsq_qsa (T = 1) / dec_q4x_gsq_qsa_ver (T > 1) = the trunk modules plus these ops (inlined into the trunk's own
# dec_q4x_gsq* they cost its tapes ~0.7 ms per token, so those stay byte for byte the same). A tape built on a trunk module
# moves to its QSA module when a QSA op is added (Engine.idx_append / qsa_score / qsa_select); any other module would run
# them as nops, so Engine.build refuses them there. env K3_QSA_ENTRY=1: every dec_q4x_gsq{,_ver} tape on the QSA module
# (measures that module's cost on the trunk's tapes)
OP_IDX_APPEND, OP_QSA_SCORE, OP_QSA_SELECT, OP_ATTN_SEL = 37, 38, 39, 40
OP_OWN_MV = 44     # = kernels/ops_own.h: Caminus's own quantized matvec (the *_own modules only; spec-own-quant.md)
OP_OWN_F16 = 45    # = kernels/ops_own.h: fp32 -> fp16 (the one-round-trip tiles' activations)
OP_OWN_ATTN = 50   # = kernels/ops_own.h: a query head's whole decode attention (the qwen3moe modules)
OP_OWN_ATTS = 51   # = kernels/ops_own_atts.h: the decode attention split over positions (qwen3moe modules; speed at depth)
# = kernels/ops_q35.h (the dense qwen35 own module): the general rows tiles on fp16 activations (Q8_0 / Q5_K), and
# the two glue ops whose output is the next matvec's fp16 input
OP_OWN_MV16, OP_GDN_NORM16, OP_GATE_MUL16 = 52, 53, 54
OP_OWN_SWIGLU16, OP_OWN_MOE_SUM, OP_OWN_EMB, OP_OWN_ADD_RMS16 = 46, 47, 48, 49   # = kernels/ops_own.h: fp16(silu(g) * u); x += weighted sum of slots;
                                                                               # the embedding row; residual add + rms norm + fp16 in one
OP_QSA_PSEL = 43   # = kernels/ops_qsa.h: OP_QSA_SELECT's selection over slices of the scores (Engine.qsa_select_par)
QSA_OPS = {OP_IDX_APPEND: 'IDX_APPEND', OP_QSA_SCORE: 'SCORE', OP_QSA_SELECT: 'SELECT', OP_ATTN_SEL: 'ATTN_SEL', OP_QSA_PSEL: 'PSEL'}
QSA_PSEL_H1, QSA_PSEL_H2, QSA_PSEL_FILTER, QSA_PSEL_FINISH, QSA_PSEL_ZERO = 0, 1, 2, 3, 4   # (Seg.pad1: the phase)
QSA_PSEL_MAXP = 64
QSA_MODULES = ('dec_q4x_gsq_qsa', 'dec_q4x_gsq_qsa_ver')
QSA_OF = {'dec_q4x_gsq': 'dec_q4x_gsq_qsa', 'dec_q4x_gsq_ver': 'dec_q4x_gsq_qsa_ver'}
QSA_D, QSA_H, QSA_ROWB, QSA_TOPK, QSA_SELW = 128, 4, 136, 512, 516   # = kernels/ops_qsa.h (row: 4 block_q8_0)
# split attention (flash decoding, kernels/ops_attn_split.h): the GSQ-RCO Coder's trunk and QSA modules run their attention
# only as OP_ATTN_PART (partial softmax states of ATTN_SS-cell slices of each row's list, tasks (split, row, kv head)) then
# OP_ATTN_COMB (their merge per query head); Engine.attn_dec / attn_sel emit that pair there (q8_0 or f16 cache, head dim
# 256, 12 query heads per kv head only) and build() refuses OP_ATTN_DEC / OP_ATTN_SEL on these modules (no device code: a nop)
OP_ATTN_PART, OP_ATTN_COMB = 41, 42
ATTN_SPLIT_OPS = {OP_ATTN_PART: 'PART', OP_ATTN_COMB: 'COMB'}
ATTN_SS, ATTN_G, ATTN_D, ATTN_RS = 32, 12, 256, 260   # = kernels/ops_attn_split.h (cells per split, ..., record floats)
# Qwen3-Coder-Next (qwen3next, python/caminus/engine/qwen3next_tp.py): the Coder's engine compiled with K3_Q3N (kernels/dec_q3n.hip):
# grouped GDN heads (key head = h / (H / nk), qwen3next's repeat-interleave), the SiLU GDN output gate, and split attention
# with 8 query heads per kv head (16 / 2); its own format whitelist. The Coder's modules compile the same source as before
Q3N_MODULES = ('dec_q3n', 'dec_q3n_ver')
# Qwen3.6-35B-A3B (qwen35moe) on ONE card (python/caminus/engine/qwen35_one.py), HauhauCS Q3_K_P formats (kernels/dec_q35m_hh.hip):
# K3_GDN_SILU, tiled GDN heads (the default), split attention with 8 query heads per kv head
Q35H_MODULES = ('dec_q35m_hh', 'dec_q35m_hh_ver', 'dec_q35m_hh_trace')
Q35D_MODULES = ('dec_q35_arex', 'dec_q35_arex_ver')   # the dense qwen35 line (AREX-2): one card; _ver: T > 1 (verify passes)   # (_trace: K3_TRACE timestamps, measurement only)
Q35G_MODULES = ('dec_q35m_gg', 'dec_q35m_gg_ver')   # the 2-bit GSQ checkpoint (kernels/dec_q35m_gg.hip)
OWN_MODULES = ('dec_q35_arex_own',)   # experimental: dec_q35_arex + OP_OWN_MV (kernels/objects.tsv dec_q35_arex_own; T = 1 only)
# qwen3moe (Qwen3-30B-A3B) on Caminus's own math (kernels/objects.tsv dec_q3m_gg; engine/q3moe_one.py): the own ops plus the
# engine's non-split attention (OP_ATTN_DEC: head dim 128, 8 query heads per kv head); T = 1 only
Q3M_LEAN_MODULES = ('dec_q3m', 'dec_q3m_trace')   # (kernels/dec_q3m.hip: the decode tape's ops only, no ggml headers; Q3M_LEAN_OPS below)
# its Q8_0 KV builds (kernels/objects.tsv dec_q3m_kvq8, and the two-card kernels/objects.tsv dec_q3m_tp_kvq8: OP_OWN_ATTS writes and
# reads Q8_0 rows, kv_codec_ops.h's format with K and q through the head's Hadamard128, kv_rot128.h; a refused block sets
# the sticky word after Sync, Engine.kv_error). Q8 module -> its F16 module: the same ops, pairs and dispatch (separate
# objects, so the F16 ones keep their code); decode only (no verify build); served by caminus serve --kv q8 (one card or
# two; both in the installed runtime set). Q3M_KV_Q8_MODULES (every Q8 module)
# decides the Engine's error word and own_atts' cache format; the one-card one is a lean module, the two-card one a
# two-card module (Q3M_TP_OF below)
Q3M_KV_Q8_BASE = {'dec_q3m_kvq8': 'dec_q3m', 'dec_q3m_tp_kvq8': 'dec_q3m_tp'}
Q3M_KV_Q8_OF = {base: name for name, base in Q3M_KV_Q8_BASE.items()}
Q3M_KV_Q8_MODULES = tuple(Q3M_KV_Q8_BASE)
Q3M_LEAN_MODULES += ('dec_q3m_kvq8',)
# their two-card builds (kernels/objects.tsv dec_q3m_tp: K3_Q3M_TP adds OP_XCHG, push-only, and OP_OWN_SLOT_SUM; issue #86):
# one-card module -> two-card module. engine/q3moe_tp.py builds its tapes on them (caminus serve --cards 2; the _trace build
# is measurement only, outside the installed runtime set; the Q8 KV build, Q3MoETP(q8=True), serves --cards 2 --kv q8)
Q3M_TP_OF = {'dec_q3m': 'dec_q3m_tp', 'dec_q3m_trace': 'dec_q3m_tp_trace', 'dec_q3m_kvq8': 'dec_q3m_tp_kvq8'}
# the long-context mode's builds (YaRN, caminus serve --long-context: kernels/dec_q3m*_yarn.hip, K3_Q3M_YARN): each decode
# module -> its YaRN build, OP_OWN_ATTS's RoPE from the host's table at the end of its par block (caminus.rope.yarn_table;
# own_atts refuses a shorter block on these modules). The same ops, pairs, dispatch, cache format and error word as its base:
# every family below takes the YaRN builds through these lines (a Q8 YaRN build missing from Q3M_KV_Q8_MODULES would read
# its cache as F16 with no error word; tests/engine/test_q3moe_yarn_cpu.py checks each membership). Decode only: no verify build
Q3M_YARN_OF = {'dec_q3m': 'dec_q3m_yarn', 'dec_q3m_kvq8': 'dec_q3m_kvq8_yarn',
               'dec_q3m_tp': 'dec_q3m_tp_yarn', 'dec_q3m_tp_kvq8': 'dec_q3m_tp_kvq8_yarn'}
Q3M_YARN_BASE = {y: b for b, y in Q3M_YARN_OF.items()}
Q3M_YARN_MODULES = tuple(Q3M_YARN_OF.values())
Q3M_KV_Q8_BASE.update({Q3M_YARN_OF[q]: Q3M_YARN_OF[b] for q, b in list(Q3M_KV_Q8_BASE.items())})
Q3M_KV_Q8_OF = {base: name for name, base in Q3M_KV_Q8_BASE.items()}
Q3M_KV_Q8_MODULES = tuple(Q3M_KV_Q8_BASE)
Q3M_LEAN_MODULES += (Q3M_YARN_OF['dec_q3m'], Q3M_YARN_OF['dec_q3m_kvq8'])
Q3M_TP_OF.update({Q3M_YARN_OF[one]: Q3M_YARN_OF[tp] for one, tp in list(Q3M_TP_OF.items()) if one in Q3M_YARN_OF})
Q3M_TP_MODULES = tuple(Q3M_TP_OF.values())
# OP_OWN_ATTS's most splits per kv head (= kernels/ops_own_atts.h ATS_MAXS: the merge holds every split's m, l in LDS):
# 128 in the two-card builds (half the kv heads per card: one attention task per workgroup of the grid), 64 elsewhere
ATS_MAXS, ATS_MAXS_TP = 64, 128
YARN_TABLE_FLOATS = 65   # = caminus.rope.TABLE_FLOATS: freq [64] | mscale after the decode block's eps (Q3M_YARN_MODULES)


def atts_max_splits(module):
    """the most OP_OWN_ATTS splits per kv head the module's merge takes (Engine.own_atts refuses more)"""
    return ATS_MAXS_TP if module in Q3M_TP_MODULES else ATS_MAXS
Q3M_VER_MODULES = ('dec_q3m_ver', 'dec_q3m_ver_trace')   # (kernels/dec_q3m_ver.hip: the lean module's ops with their T-token forms, for speculative verify passes)
# the plain Qwen3.8-27B GSQ-RCO files' verify modules: dec_q35_gsq_ver (dec_q35_gsq.hip + K3_Q3M_VER: ThinkingCap's T-token
# tiles + IQ2_XXS / IQ2_XS / Q2_K / Q4_K) and dec_q35_gsq_ver_m (K3_Q35_GSQ_M: the one IQ1_M matrix's T-token matvec alone, in
# its own launch: with it, dec_q35_gsq_ver's k3_run passed 96 VGPRs). In Q35TV_MODULES: ThinkingCap's verify line's ops and attention
Q35RV_MODULES = ('dec_q35_gsq_ver',)
Q35RVM_MODULES = ('dec_q35_gsq_ver_m',)
Q35TV_MODULES = ('dec_q35_tcap_ver', 'dec_q35_tcap_ver_trace') + Q35RV_MODULES + Q35RVM_MODULES
Q35RDF_MODULES = ('dec_q35_gsq_dflash',)   # (kernels/objects.tsv dec_q35_gsq_dflash: the DFlash 2 drafter on the GSQ files' module: IQ2_S embedding, their Q4_K head)
Q35TDF_MODULES = ('dec_q35_tcap_dflash',) + Q35RDF_MODULES
Q35RM_MODULES = ('dec_q35_gsq_mtp',)   # (kernels/objects.tsv dec_q35_gsq_mtp: the GSQ files' MTP drafter: ThinkingCap's Q6_K block form, their Q4_K head)
Q35TM_MODULES = ('dec_q35_tcap_mtp',) + Q35RM_MODULES   # (kernels/objects.tsv dec_q35_tcap_mtp: ThinkingCap's MTP drafter: its Q6_K block, Q8_0 head, IQ2_S embedding)   # (kernels/objects.tsv dec_q35_tcap_dflash: the DFlash 2 drafter on ThinkingCap's module: its IQ2_S embedding, Q8_0 head)   # (kernels/objects.tsv dec_q35_tcap_ver: ThinkingCap's module with its T-token tiles, kernels/quant_tcap_ver.h)
Q35R_MODULES = ('dec_q35_gsq',)   # (kernels/dec_q35_gsq.hip: the Qwen3.8-27B GSQ-RCO files; ThinkingCap's module + K3_Q35_GSQ's formats)
Q35T_MODULES = ('dec_q35_tcap', 'dec_q35_tcap_trace', 'dec_q35_tcap_tp', 'dec_q35_tcap_tp_trace', 'dec_q35_tcap_tp_ver') + Q35TV_MODULES + Q35TDF_MODULES + Q35TM_MODULES + Q35R_MODULES   # (kernels/dec_q35_tcap.hip: ThinkingCap's formats on the same tape; kernels/ops_q35_tcap.h)
Q35M_MODULES = ('dec_q35_swift_mtp',)   # (kernels/objects.tsv dec_q35_swift_mtp: Swift's multi-token-prediction block, the drafter: engine/q35_mtp.py)
Q35DF_MODULES = ('dec_q35_swift_dflash',)   # (kernels/objects.tsv dec_q35_swift_dflash: the DFlash 2 drafter on Swift's ops + kernels/ops_q35_dflash.h: engine/q35_dflash.py)
Q35SV_MODULES = ('dec_q35_swift_ver', 'dec_q35_swift_ver_trace') + Q35M_MODULES + Q35DF_MODULES   # (kernels/objects.tsv dec_q35_swift_ver: the Swift module's ops with their T-token forms, for verify passes: engine/q35_dense_verify.py)
Q35M_ALL = Q35M_MODULES + Q35TM_MODULES   # (the MTP drafter modules of both lines)
Q35TPV_MODULES = ('dec_q35_swift_tp_ver', 'dec_q35_tcap_tp_ver')   # (kernels/dec_q35_{swift,tcap}_tp_ver.hip: the two-card modules with the verify T-token forms, for two-card verify passes: engine/q35_dense_verify_tp.py)
Q35V_MODULES = Q35SV_MODULES + Q35TV_MODULES + Q35TDF_MODULES + Q35TM_MODULES + Q35TPV_MODULES   # (every module with the T-token forms: Swift's and ThinkingCap's verify modules, the drafters)
Q35DF_ALL = Q35DF_MODULES + Q35TDF_MODULES   # (the DFlash drafter modules of both lines)
Q35S_MODULES = ('dec_q35_swift', 'dec_q35_swift_trace', 'dec_q35_swift_tp', 'dec_q35_swift_tp_trace', 'dec_q35_swift_tp_ver') + Q35SV_MODULES   # (kernels/dec_q35_swift.hip: the dense qwen35 line's decode tape on own ops, no ggml headers; Q35S_OPS below)
# kernels/dec_q35m.hip: the qwen35moe (Qwen3.6-35B-A3B) decode module on own code: the dense line's trunk with 8 query
# heads per kv head, the 30B's OP_ROUTER, the ops_own.h weighted add_rms16 (9 slots: the gated shared expert is the
# 9th) and the own Q2_0 expert tiles. Compile only so far: no engine builds tapes on it yet; its capability set and op
# set refuse what it does not implement.
Q35MOE_MODULES = ('dec_q35m',)
# Separate Q8-only objects; the baseline objects retain their F16 cache arithmetic.
# Verify starts with the unpacked PART, independent of the F16 packed reader.
# One card only: the two-card Q8 objects wait for their own fault investigation.
Q35_KV_Q8_BASE = {name + '_kvq8': name for name in (
    'dec_q35_swift', 'dec_q35_swift_ver', 'dec_q35_tcap', 'dec_q35_tcap_ver', 'dec_q35_gsq')}
Q35_KV_Q8_OF = {base: name for name, base in Q35_KV_Q8_BASE.items()}
Q35_KV_Q8_MODULES = tuple(Q35_KV_Q8_BASE)
Q35S_MODULES += tuple(m for m, base in Q35_KV_Q8_BASE.items() if base in Q35S_MODULES)
Q35T_MODULES += tuple(m for m, base in Q35_KV_Q8_BASE.items() if base in Q35T_MODULES)
# The MoE line's Q8 object is its own table: Q35_KV_Q8_BASE carries the dense line's invariants (six query heads per KV
# head, ATTN_SS 32, the dense weight families), none of which hold here (eight heads, its own tape and ops whitelist).
Q35MOE_KV_Q8_OF = {'dec_q35m': 'dec_q35m_kvq8'}
Q35MOE_KV_Q8_MODULES = tuple(Q35MOE_KV_Q8_OF.values())
# its K3_TRACE build (per-segment timestamps; measurement only: benchmarks/q3moe_trace.py --engine q35moe)
Q35MOE_TRACE_MODULES = ('dec_q35m_kvq8_trace',)
Q35MOE_KV_Q8_MODULES += Q35MOE_TRACE_MODULES
Q35MOE_MODULES += Q35MOE_KV_Q8_MODULES
# rows per wave of the one-round-trip tiles (kernels/ops_own.h OWN_K3_RW; 2 where a module file does not set it): the
# qwen35moe modules take 4 (kernels/dec_q35m.hip). OWN_GU's gate and up rows of a task must fall to the same wave (the
# gate sums wait in that wave's LDS slots, unsynchronised): rows_per_task a multiple of 8 waves x this.
OWN_K3_RW_OF = dict.fromkeys(Q35MOE_MODULES, 4)
# Every runtime check that asks "does this module keep a Q8 KV cache" uses this: the dense table above stays the dense
# table (its own tests pin its members and their geometry), and the MoE object joins here.
Q35_KV_Q8_ALL = Q35_KV_Q8_MODULES + Q35MOE_KV_Q8_MODULES
Q35R_MODULES += (Q35_KV_Q8_OF['dec_q35_gsq'],)
Q35SV_MODULES += (Q35_KV_Q8_OF['dec_q35_swift_ver'],)
Q35TV_MODULES += (Q35_KV_Q8_OF['dec_q35_tcap_ver'],)
Q35V_MODULES += (Q35_KV_Q8_OF['dec_q35_swift_ver'], Q35_KV_Q8_OF['dec_q35_tcap_ver'])
# kernels/dec_q3m_iq.hip: the lean module's ops plus the codebook formats' tiles (docs/dev/iq-quant-study.md; a study module)
Q3M_IQ_MODULES = ('dec_q3m_iq', 'dec_q3m_iq_trace')
Q3M_RS_MODULES = {'dec_q3m_rs4': 'RS4', 'dec_q3m_rs2': 'RS2'}   # (the row-scale study's: module -> its one format; OWN_RS_FMT below)
Q3M_MODULES = ('dec_q3m_gg', 'dec_q3m_gg_trace') + Q3M_LEAN_MODULES + Q3M_TP_MODULES + Q3M_VER_MODULES + Q3M_IQ_MODULES + tuple(Q3M_RS_MODULES)   # (_trace: K3_TRACE timestamps, measurement only)
# the own dense qwen35 modules (Swift / ThinkingCap: decode, verify, two cards; not the MTP drafter's module) run their decode
# attention as the same split pair (kernels/ops_q35.h K3_Q35_ATTN_SPLIT: dec_q35_arex's settings;
# baseline F16 objects and the separate Q8-only objects)
Q35_SPLIT_MODULES = tuple(m for m in Q35S_MODULES + Q35T_MODULES if m not in Q35DF_MODULES + Q35TDF_MODULES)   # (the MTP drafter's module too)
ATTN_PACK_MODULES = tuple(m for m in ('dec_q35_swift_ver', 'dec_q35_swift_ver_trace') + Q35TV_MODULES + Q35TPV_MODULES
                          if m not in Q35_KV_Q8_MODULES)   # Q8 verify uses the unpacked PART
ATTN_PACK_T = 4
ATTN_SPLIT_MODULES = ('dec_q4x_gsq', 'dec_q4x_gsq_trace', 'dec_q4x_gsq_ver', 'dec_q4x_gsq_ver_trace') + QSA_MODULES + Q3N_MODULES + Q35H_MODULES + Q35G_MODULES + Q35D_MODULES + OWN_MODULES + Q35_SPLIT_MODULES + Q35MOE_MODULES
ATTN_G_OF = {m: (8 if m in Q3N_MODULES + Q35H_MODULES + Q35G_MODULES + Q35MOE_MODULES else 6 if m in Q35D_MODULES + OWN_MODULES + Q35_SPLIT_MODULES else ATTN_G) for m in ATTN_SPLIT_MODULES}   # query heads per kv head (= the module's ATTN_G)
# cells per split (= the module's ATTN_SS): the Coder's modules 32; the qwen3next / qwen35moe modules set their own (kernels/dec_q3n.hip ...)
ATTN_SS_OF = {m: ATTN_SS for m in ATTN_SPLIT_MODULES}
# the qwen35moe line's split records: 128 cells per split (kernels/dec_q35m.hip sets ATTN_SS). Measured at 49,901
# positions 32 -> 64 -> 128 = 9.252 -> 8.730 -> 8.362 ms per token (-10.6 %), short context 5.644 -> 5.561; the split
# header's static_assert allows 32, 64 or 128, so this is its ceiling. Only this line moves: every other split module
# keeps ATTN_SS and its .text.
ATTN_SS_OF['dec_q35m'] = 128
ATTN_SS_OF['dec_q35m_kvq8'] = 128
ATTN_SS_OF['dec_q35m_kvq8_trace'] = 128
# GGUF block formats (Seg.work of the GG ops), = the enum in kernels/ops_gg.h. 4-9 (the GSQ-RCO Coder's) are
# instantiated only in the dec_q4x_gsq modules, per op (the REAP-308 module's dispatch would decode them as Q8_0): each
# module's capability set below lists its pairs, and Engine.build / run refuse a tape outside it
GG_FMT = {'IQ3_XXS': 0, 'IQ4_NL': 1, 'Q6_K': 2, 'Q8_0': 3, 'Q4_K': 4, 'Q5_K': 5, 'IQ4_XS': 6, 'IQ2_S': 7, 'IQ3_S': 8, 'Q2_0': 9, 'Q3_K': 10}   # Q3_K: the qwen35moe HauhauCS modules only
GG_FMT_NAME = {v: k for k, v in GG_FMT.items()}
Q8_1_MODE = {0: 'PLAIN', 1: 'SILU', 2: 'SWIGLU'}   # OP_GG_Q8_1 Seg.work: x, silu(x * rs), silu(x) * Seg.gs[i] (SWIGLU: the
                                                  # modules built with K3_Q8_SWIGLU only, not REAP-308's)

# What each code object implements, as (op, format) pairs: the formatted ops (GG matvec / MoE / dense gate-up by GGUF
# format, F32 / BF16 matvecs, the q8_1 glue modes). A tape with a pair outside its module's set fails at build (or, with
# build(strict=False), at run), never silently on the device (unknown formats fall to Q8_0 there, unknown ops to a nop).
_REAP_FMTS = ('IQ3_XXS', 'IQ4_NL', 'Q6_K', 'Q8_0')
_Q8_1 = {('Q8_1', m) for m in Q8_1_MODE.values()}
# REAP-308's modules have no SWIGLU glue (K3_Q8_SWIGLU: its never-taken branch cost their k3_run ~0.04-0.07 ms per token)
CAPS_REAP = frozenset({(op, f) for op in ('MV', 'MOE_GU', 'MOE_DOWN', 'GU_DENSE') for f in _REAP_FMTS} | {('F32_MV', 'F32')} |
                      (_Q8_1 - {('Q8_1', 'SWIGLU')}))
# the GSQ-RCO Coder module's per-op whitelist (spec-gsq-port.md 4b, from tools/gg_inventory.py = kernels/dec_q4x_gsq.hip's
# K3_FMTS_*): 12 format instances + the BF16 matvec; no GU_DENSE (the shared expert runs as two MVs + the SWIGLU glue)
CAPS_GSQ = frozenset({('MV', f) for f in ('Q4_K', 'Q5_K', 'Q6_K', 'IQ4_XS', 'IQ4_NL', 'Q8_0')} |
                     {('MOE_GU', f) for f in ('IQ2_S', 'IQ3_XXS', 'IQ3_S', 'IQ4_XS')} | {('MOE_DOWN', f) for f in ('IQ4_NL', 'Q2_0')} |
                     {('BF16_MV', 'BF16')} | _Q8_1)
MODULE_CAPS = {m: CAPS_REAP for m in ('dec_q4x_gg', 'dec_q4x_gg_trace', 'dec_q4x_gg_ver', 'dec_q4x_gg_ver_trace')}
MODULE_CAPS.update({m: CAPS_GSQ for m in ('dec_q4x_gsq', 'dec_q4x_gsq_trace', 'dec_q4x_gsq_ver', 'dec_q4x_gsq_ver_trace')})
# the MTP block's module pair (kernels/dec_q4x_gsq_mtp*.hip, python/caminus/decode/mtp.py): the Coder's formats, the F32 router of the
# sidecar (op_f32_mv is compiled into every GGUF module) and OP_BF16_MV's fp32 swiglu stage (work 2, bf16_mv(swiglu_mul=))
MTP_MODULES = ('dec_q4x_gsq_mtp', 'dec_q4x_gsq_mtp_ver')
MODULE_CAPS.update({m: CAPS_GSQ | {('F32_MV', 'F32')} for m in MTP_MODULES})
# the DFlash 2 drafter's module (kernels/objects.tsv dec_q4x_dflash): MV Q8_0 (its layers, selector gate) and Q6_K (the target's head
# shards), the Q8_0 gate/up pair as GU_DENSE, the q8_1 glue incl. mode 3 (PERM: the inject's [L][T][D] features read as
# [T][L * D]) and the drafter ops; no MoE. The flagged ATTN_DEC / KV_APPEND (window, non-causal, ring) are this module's too:
# other modules would run them unflagged, so dflash_k3 builds its tapes only with this module
Q8_1_MODE[3] = 'PERM'
DRAFT_MODULES = ('dec_q4x_dflash', 'dec_q4x_dflash_trace')
# the ops the drafter's module compiles in (kernels/ops_gg.h #ifndef K3_DRAFT): any other op would run as a nop there;
# Engine.build refuses it. RMS_MUL / QK_NR / KV_APPEND / ATTN_DEC only in their flagged forms (Seg.aux / pad2 != 0)
DRAFT_OPS = {OP_NOP, OP_XCHG, OP_GG_Q8_1, OP_GG_MV, OP_RMS_MUL, OP_QK_NR, OP_KV_APPEND, OP_ATTN_DEC} | set(DF_OPS)
MODULE_CAPS.update({m: frozenset({('MV', 'Q6_K'), ('MV', 'Q8_0'), ('Q8_1', 'PERM')} | _Q8_1 |
                                 {('DF', n) for n in DF_OPS.values()}) for m in DRAFT_MODULES})
MODULE_CAPS.update({m: CAPS_GSQ | {('QSA', n) for n in QSA_OPS.values()} for m in QSA_MODULES})
# qwen3next (kernels/dec_q3n.hip's K3_FMTS_*): Q6_K / IQ3_S matvecs, IQ2_S gate / up, IQ3_S down, the F32 router and
# shared-expert gate, the q8_1 glue with SWIGLU (the shared expert as two MVs)
CAPS_Q3N = frozenset({('MV', f) for f in ('Q6_K', 'IQ3_S')} | {('MOE_GU', 'IQ2_S')} | {('MOE_DOWN', 'IQ3_S')} | {('F32_MV', 'F32')} | _Q8_1)
MODULE_CAPS.update({m: CAPS_Q3N for m in Q3N_MODULES})
CAPS_Q35H = frozenset({('MV', f) for f in ('Q3_K', 'Q4_K', 'Q5_K', 'Q6_K')} | {('MOE_GU', f) for f in ('Q3_K', 'Q5_K')} |
                      {('MOE_DOWN', f) for f in ('Q4_K', 'Q5_K')} | {('F32_MV', 'F32')} | _Q8_1)
MODULE_CAPS.update({m: CAPS_Q35H for m in Q35H_MODULES})
CAPS_Q35G = frozenset({('MV', 'Q8_0'), ('MOE_GU', 'Q2_0'), ('MOE_DOWN', 'Q2_0'), ('F32_MV', 'F32'), ('BF16_MV', 'BF16')} | _Q8_1)
MODULE_CAPS.update({m: CAPS_Q35G for m in Q35G_MODULES})
CAPS_Q35D = frozenset({('MV', f) for f in ('Q4_K', 'Q5_K', 'Q6_K', 'Q8_0')} | {('F32_MV', 'F32')} | _Q8_1)   # (AREX-2 Q4_K_M)
MODULE_CAPS.update({m: CAPS_Q35D for m in Q35D_MODULES})
# OP_OWN_MV's formats and activation precisions (kernels/ops_own.h): ('OWN_MV', '<format>/<a32 | a16f>')
OWN_FMT, OWN_ACT = {'Q6_K': 2, 'Q4_K': 4, 'Q8_0': 3}, {'a32': 0, 'a16f': 1}
# the one-round-trip tiles (Engine.own_matvec_1rt): pad1 = OWN_A16_1RT | OWN_GROUPED | OWN_X_PER_SLOT; Q4_K and Q6_K (planes)
OWN_A16_1RT, OWN_GROUPED, OWN_X_PER_SLOT, OWN_GU, OWN_X_PER_TOKEN, OWN_UNION = 2, 4, 8, 16, 32, 64   # (the last two and pad1 bits 8 .. 11, the tokens: the verify module)
OWN_1RT_FMT = ('Q4_K', 'Q6_K')
# the codebook formats' one-round-trip tiles (kernels/quant_iq.h; Q3M_IQ_MODULES only): Seg.work, = the enum in
# kernels/ops_own.h. IQ4_XS: raw GGUF blocks; the grid formats: engine.own_layout.iq_records of the whole matrix, and
# their grids staged in each workgroup's local memory at the launch's start (OWN_IQ_STAGE bits in the tape's first
# segment, the embedding's unused Seg.out_f32: Engine.build sets them from the tape's own segments)
OWN_IQ_FMT = {'IQ3_XXS': 0, 'IQ4_XS': 6, 'IQ3_S': 8, 'IQ2_XXS': 11}
OWN_IQ_STAGE = {OWN_IQ_FMT['IQ3_XXS']: 1, OWN_IQ_FMT['IQ3_S']: 2, OWN_IQ_FMT['IQ2_XXS']: 4}
ROUTER_NE = {m: 256 for m in Q3M_IQ_MODULES}   # experts OP_ROUTER ranks where a module sets K3_ROUTER_NE (elsewhere 1024)
OWN_IQ_PAD = 16   # (= engine.own_layout.IQ_PAD: bytes a grid tile's loads may run past the last record)
OWN_BLOCK = {'Q6_K': 210, 'Q4_K': 144, 'IQ4_XS': 136, 'IQ3_XXS': 98, 'IQ3_S': 110, 'IQ2_XXS': 66}   # bytes per 256 weights
# the row-scale study's tiles (kernels/quant_rs.h; docs/dev/row-scale-study.md): fixed-width codes, one fp32 scale
# per row in a buffer of its own (Seg.gs; engine.own_layout.rs_planes). One code width per module: Seg.work, = the enum
# in kernels/ops_own.h
OWN_RS_FMT = {'RS4': 12, 'RS2': 13}
OWN_BLOCK.update({'RS4': 128, 'RS2': 64})
# the ThinkingCap module's own tiles (kernels/ops_q35_tcap.h, Q35T_MODULES only): OP_OWN_MV in the K3 form for every matrix
# format but Q8_0 (IQ4_XS, Q5_K: blocks in place; IQ3_XXS, IQ3_S, IQ2_S: the record layout and their grids staged at the
# launch's start, OWN_Q35T_STAGE bits in the embedding's Seg.out_f32; Q6_K: planes); no gate|up fusion. Seg.work: the GG numbers
OWN_Q35T_FMT = {'IQ2_S': 7, 'Q5_K': 5}
OWN_Q35T_1RT = ('IQ4_XS', 'IQ3_XXS', 'IQ3_S', 'IQ2_S', 'Q5_K', 'Q6_K')
OWN_Q35T_STAGE = {OWN_IQ_FMT['IQ3_XXS']: 1, OWN_IQ_FMT['IQ3_S']: 2, OWN_Q35T_FMT['IQ2_S']: 8}
OWN_BLOCK.update({'IQ2_S': 82, 'Q5_K': 176})
# the GSQ module's formats (kernels/ops_q35_tcap.h under K3_Q35_GSQ, Q35R_MODULES only): IQ2_XS (the record layout, its
# grid staged, bit 16), Q2_K and IQ1_M (their record layouts: engine.own_layout.q2k_records / iq1m_records), IQ2_XXS (its
# grid in its own words, bit 4), Q4_K (blocks in place). Seg.work: the GG numbers
OWN_Q35R_FMT = {'Q2_K': 10, 'IQ2_XS': 17, 'IQ1_M': 29}
OWN_Q35R_1RT = OWN_Q35T_1RT + ('IQ2_XXS', 'IQ2_XS', 'Q2_K', 'IQ1_M', 'Q4_K')
OWN_Q35T_STAGE.update({OWN_IQ_FMT['IQ2_XXS']: 4, OWN_Q35R_FMT['IQ2_XS']: 16})
OWN_BLOCK.update({'IQ2_XS': 74, 'Q2_K': 84, 'IQ1_M': 56})
OWN_FMT_NAME = {v: k for k, v in {**OWN_FMT, **OWN_IQ_FMT, **OWN_RS_FMT, **OWN_Q35T_FMT, **OWN_Q35R_FMT, 'Q4_0': 14}.items()}
OWN_FMT_NAME.update({9: 'Q2_0', 16: 'BF16'})   # (the qwen35moe module's codes: OWN_Q2_0, and the BF16 embedding's)
_CAPS_OWN = (frozenset({('OWN_MV', f'{f}/{a}') for f in OWN_FMT for a in OWN_ACT}) | {('OWN_MV', f'{f}/a16_1rt') for f in OWN_1RT_FMT}
             | {('OWN_F16', '-'), ('OWN_SWIGLU16', '-'), ('OWN_MOE_SUM', '-')})
_CAPS_Q3M = frozenset({('OWN_EMB', 'Q4_K'), ('OWN_ADD_RMS16', '-'), ('OWN_ATTN', '-')} | {('OWN_MV', f'{f}/a16_1rt_gu') for f in OWN_1RT_FMT})   # (K3_OWN_Q3M: compiled into the qwen3moe modules only)
MODULE_CAPS.update({m: CAPS_Q35D | _CAPS_OWN for m in OWN_MODULES})
MODULE_CAPS.update({m: frozenset({('MV', 'Q4_K'), ('MV', 'Q6_K'), ('F32_MV', 'F32')}) | _Q8_1 | _CAPS_OWN | _CAPS_Q3M for m in Q3M_MODULES})
# the lean qwen3moe decode module: k3_run's dispatch holds these ops and nothing else (a k3_run with every GGUF-engine op
# inlined keeps more scalars live than it has SGPRs: the reloads cost every segment hop of every wave, XT 5.33 -> 4.78 ms
# per token at the same grid). Engine.build refuses any other op on it (an unknown op would run as a no-op on the device).
MODULE_CAPS.update({m: frozenset({('OWN_MV', f'{f}/a16_1rt{g}') for f in OWN_1RT_FMT for g in ('', '_gu')} |
                                 {('OWN_EMB', 'Q4_K'), ('OWN_ADD_RMS16', '-'), ('OWN_ATTS', '-'), ('F32_MV', 'F32')}) for m in Q3M_LEAN_MODULES})
# (the attention: OP_OWN_ATTS, split over positions; OP_OWN_ATTN, one task per query head, stays in the full module as its
#  oracle and for A/Bs)
Q3M_LEAN_OPS = {OP_NOP, OP_OWN_MV, OP_OWN_ATTS, OP_OWN_ADD_RMS16, OP_F32_MV, OP_ROUTER, OP_OWN_EMB}
# the two-card builds: the lean module's ops and pairs, plus the exchange and the slot sum (the FFN partial weighted over
# its slots on the card before the exchange: kernels/ops_q3m.h under K3_Q3M_TP)
OP_OWN_SLOT_SUM = 56   # = kernels/ops_q3m.h (the dec_q3m_tp modules only)
MODULE_CAPS.update({m: MODULE_CAPS['dec_q3m'] | {('OWN_SLOT_SUM', '-')} for m in Q3M_TP_MODULES})
Q3M_TP_OPS = Q3M_LEAN_OPS | {OP_XCHG, OP_OWN_SLOT_SUM}
# the dense qwen35 own module (engine/q35_dense.py): the one-round-trip tiles (the feed-forward's gate | up fused when the
# two share a format), the general rows tiles on fp16 activations for the formats without one, and the tape's glue.
# As the lean qwen3moe module, its k3_run holds its tape's ops and nothing else
OWN_MV16_FMT = {'Q8_0': 3, 'Q5_K': 5}
MODULE_CAPS.update({m: frozenset({('OWN_MV', f'{f}/a16_1rt{g}') for f in OWN_1RT_FMT for g in ('', '_gu')} |
                                 {('OWN_MV16', f) for f in OWN_MV16_FMT} |
                                 {('OWN_EMB', 'Q4_K'), ('OWN_ADD_RMS16', '-'), ('OWN_SWIGLU16', '-'), ('F32_MV', 'F32')}) for m in Q35S_MODULES})
# the qwen35moe own module: the routed experts as own Q2_0 one-round-trip tiles (grouped, gate | up fused), the dense
# matrices as the Q8_0 rows tile, the glue. Declared for the served file's formats only: another file's formats are added
# here with the tiles that run them (a pair outside this set is refused at build)
OWN_Q35MOE_1RT = ('Q2_0',)
OWN_Q35MOE_FMT = {'Q2_0': 9, 'BF16': 16}   # (Q2_0 = kernels/ops_own.h OWN_Q2_0, the grouped tile's Seg.work;
#                                                 BF16 = the module's token_embd, own_op_emb_bf16)
OWN_BLOCK['Q2_0'] = 72   # (64 values per block: fp16 d + 16 code bytes = 18, so 4 blocks = 72 per 256 weights)
MODULE_CAPS.update({m: frozenset({('OWN_MV', f'{f}/a16_1rt{g}') for f in OWN_Q35MOE_1RT for g in ('', '_gu')} |
                                 {('OWN_MV16', 'Q8_0'), ('OWN_ADD_RMS16', '-'), ('OWN_SWIGLU16', '-'),
                                  ('F32_MV', 'F32'), ('OWN_EMB', 'BF16')}) for m in Q35MOE_MODULES})
MODULE_CAPS.update({m: frozenset({('OWN_MV', f'{f}/a16_1rt') for f in OWN_Q35T_1RT} | {('OWN_MV16', 'Q8_0')} |
                                 {('OWN_EMB', 'IQ2_S'), ('OWN_EMB', 'Q4_K'), ('OWN_ADD_RMS16', '-'), ('OWN_SWIGLU16', '-'),
                                  ('F32_MV', 'F32')}) for m in Q35T_MODULES})
MODULE_CAPS.update({m: MODULE_CAPS[m] | {('OWN_MV', f'{f}/a16_1rt') for f in OWN_Q35R_1RT} for m in Q35R_MODULES})
Q35S_OPS = {OP_NOP, OP_OWN_MV, OP_OWN_MV16, OP_OWN_ADD_RMS16, OP_OWN_SWIGLU16, OP_OWN_EMB, OP_F32_MV, OP_GDN_CONV, OP_GDN_L2,
            OP_GDN_GATES, OP_GDN_STEP, OP_GDN_SAVE, OP_GDN_NORM16, OP_QK_NR, OP_KV_APPEND, OP_ATTN_PART, OP_ATTN_COMB, OP_GATE_MUL16}
# (the qwen35moe module: the same tape plus OP_ROUTER and OP_OWN_EMB in its BF16 form (own_op_emb_bf16): this line
# uploads the whole token_embd table, ~0.95 GiB, which its VRAM projection has to count)
OP_PREFETCH = 57   # = kernels/ops_q35.h (under K3_Q35_MOE: the qwen35moe modules): weights into the Infinity Cache, no output
Q35MOE_OPS = Q35S_OPS | {OP_ROUTER, OP_PREFETCH}   # (OP_OWN_EMB: the BF16 form, kernels/ops_q35.h own_op_emb_bf16)
# (decode attention: the split pair OP_ATTN_PART / COMB, Q35_SPLIT_MODULES; OP_ATTN_DEC is the drafter module's only, Q35M_OPS)
# (the verify modules: the T-token forms and not the fused gate | up, which no verify tape runs and no gate has run there)
MODULE_CAPS.update({m: (MODULE_CAPS[m] - {('OWN_MV', f'{f}/a16_1rt_gu') for f in OWN_1RT_FMT}) | {('OWN_MV', f'{f}/a16_1rt_mt') for f in OWN_1RT_FMT}
                    for m in Q35SV_MODULES})
MODULE_CAPS['dec_q35_swift_tp_ver'] = (MODULE_CAPS['dec_q35_swift_tp'] - {('OWN_MV', f'{f}/a16_1rt_gu') for f in OWN_1RT_FMT}) \
                                      | {('OWN_MV', f'{f}/a16_1rt_mt') for f in OWN_1RT_FMT}
# ThinkingCap's verify module: its formats' T-token tiles (kernels/quant_tcap_ver.h; Q6_K: quant_ver.h's mt2)
MODULE_CAPS.update({m: MODULE_CAPS[m] | {('OWN_MV', f'{f}/a16_1rt_mt') for f in OWN_Q35T_1RT} for m in Q35TV_MODULES})
# the GSQ verify modules: dec_q35_gsq_ver adds the GSQ formats but IQ1_M (one and T tokens: kernels/quant_gsq_ver.h); the IQ1_M
# module's dispatch is that format's loop alone (K3_Q35_GSQ_M), so its caps are that matvec only
MODULE_CAPS.update({m: MODULE_CAPS[m] | {('OWN_MV', f'{f}/a16_1rt{g}') for f in OWN_Q35R_1RT if f != 'IQ1_M' for g in ('', '_mt')}
                    for m in Q35RV_MODULES})
MODULE_CAPS.update({m: frozenset({('OWN_MV', 'IQ1_M/a16_1rt'), ('OWN_MV', 'IQ1_M/a16_1rt_mt')}) for m in Q35RVM_MODULES})
MODULE_CAPS['dec_q35_tcap_tp_ver'] = MODULE_CAPS['dec_q35_tcap_tp'] | {('OWN_MV', f'{f}/a16_1rt_mt') for f in OWN_Q35T_1RT}
# the drafter module (K3_Q35_MTP): its tape's pairs only. Its device dispatch keeps the trunk's ops (kernels/ops_q35.h:
# the register allocation), so this set and Q35M_OPS are what refuse them; Q4_K is compiled out of its OP_OWN_MV
OWN_MTP_FMT = {'Q4_0': 14}   # (= kernels/ops_own.h OWN_Q4_0)
OWN_BLOCK['Q4_0'] = 144      # (8 blocks of 18 bytes per 256 weights; the plane layout keeps the byte count)
MODULE_CAPS.update({m: frozenset({('OWN_MV', 'Q4_0/a16_1rt'), ('OWN_MV', 'Q4_0/a16_1rt_mt'), ('OWN_MV', 'Q6_K/a16_1rt'),
                                  ('OWN_EMB', 'Q4_K'), ('OWN_ADD_RMS16', '-'), ('OWN_SWIGLU16', '-'), ('OWN_ARGMAX', '-')})
                    for m in Q35M_MODULES})
MODULE_CAPS.update({m: frozenset({('OWN_MV', 'Q6_K/a16_1rt'), ('OWN_MV', 'Q6_K/a16_1rt_mt'), ('OWN_MV16', 'Q8_0'),
                                  ('OWN_EMB', 'IQ2_S'), ('OWN_ADD_RMS16', '-'), ('OWN_SWIGLU16', '-'), ('OWN_ARGMAX', '-')})
                    for m in Q35TM_MODULES})   # (ThinkingCap's: the block's Q6_K T-token tiles only, kernels/ops_q35_tcap.h)
MODULE_CAPS.update({m: (MODULE_CAPS[m] - {('OWN_MV16', 'Q8_0')}) | {('OWN_MV', 'Q4_K/a16_1rt'), ('OWN_MV', 'Q4_K/a16_1rt_mt')}
                    for m in Q35RM_MODULES})   # (the GSQ files': their Q4_K head on Swift's T-token form; no Q8_0 rows tile)
OP_OWN_ARGMAX = 55   # = kernels/ops_q35.h (the drafter module): the greedy token's key, atomicMax over the tasks
Q35M_OPS = {OP_NOP, OP_OWN_MV, OP_OWN_ADD_RMS16, OP_OWN_SWIGLU16, OP_OWN_EMB, OP_QK_NR, OP_KV_APPEND, OP_ATTN_PART,
            OP_ATTN_COMB, OP_GATE_MUL16, OP_OWN_ARGMAX}
Q35TM_OPS = Q35M_OPS | {OP_OWN_MV16}   # (ThinkingCap's MTP drafter: its Q8_0 head is a rows tile)
# the DFlash drafter module (K3_Q35_DF): Swift's T-token matvecs for the drafter's Q8_0 matrices (OP_OWN_MV16) and the
# target's Q6_K head (OP_OWN_MV), the Q4_K embedding, add + norm, SwiGLU, the q / k norm with RoPE, and its own fp32 ops
# (kernels/ops_q35_dflash.h: OP_DF_CONV / TOPK / SELECT, OP_KV_APPEND into the ring and OP_ATTN_DEC non-causal + window)
MODULE_CAPS.update({m: frozenset({('OWN_MV', 'Q6_K/a16_1rt'), ('OWN_MV', 'Q6_K/a16_1rt_mt'), ('OWN_MV16', 'Q8_0'),
                                  ('OWN_EMB', 'Q4_K'), ('OWN_ADD_RMS16', '-'), ('OWN_SWIGLU16', '-'),
                                  ('DF', 'CONV'), ('DF', 'TOPK'), ('DF', 'SELECT')})
                    for m in Q35DF_MODULES})
MODULE_CAPS.update({m: frozenset({('OWN_MV16', 'Q8_0'), ('OWN_EMB', 'IQ2_S'), ('OWN_ADD_RMS16', '-'), ('OWN_SWIGLU16', '-'),
                                  ('DF', 'CONV'), ('DF', 'TOPK'), ('DF', 'SELECT')})
                    for m in Q35TDF_MODULES})   # (ThinkingCap's: the head is Q8_0, a rows tile; no one-round-trip matvec)
MODULE_CAPS.update({m: MODULE_CAPS[m] | {('OWN_MV', 'Q4_K/a16_1rt'), ('OWN_MV', 'Q4_K/a16_1rt_mt')}
                    for m in Q35RDF_MODULES})   # (the GSQ files': their Q4_K head, its T-token form the module's only OP_OWN_MV)
Q35DF_OPS = {OP_NOP, OP_OWN_MV, OP_OWN_MV16, OP_OWN_ADD_RMS16, OP_OWN_SWIGLU16, OP_OWN_EMB, OP_QK_NR, OP_KV_APPEND, OP_ATTN_DEC,
             OP_DF_CONV, OP_DF_TOPK, OP_DF_SELECT}
Q35_MODULES = Q35S_MODULES + Q35T_MODULES   # (the two dense qwen35 own modules: the same op set, Q35S_OPS; kernels/ops_q35_tcap.h dispatches it too)
# their two-card builds (K3_TP: kernels/ops_xchg.h's OP_XCHG; engine/q35_dense_tp.py): one-card module -> two-card module
Q35_TP_OF = {'dec_q35_swift': 'dec_q35_swift_tp', 'dec_q35_tcap': 'dec_q35_tcap_tp', 'dec_q35_swift_trace': 'dec_q35_swift_tp_trace',
             'dec_q35_tcap_trace': 'dec_q35_tcap_tp_trace'}
Q35_TP_MODULES = tuple(Q35_TP_OF.values())
# the two-card modules' verify builds (K3_TP + K3_Q3M_VER): two-card module -> its verify module
Q35_TPV_OF = {'dec_q35_swift_tp': 'dec_q35_swift_tp_ver', 'dec_q35_tcap_tp': 'dec_q35_tcap_tp_ver'}
# the verify module: the same ops, and the matvec's T-token forms (_mt: one segment for every token of the pass; _gu_xt:
# the experts' gate | up with each token's own input)
MODULE_CAPS.update({m: MODULE_CAPS['dec_q3m'] | {('OWN_MV', f'{f}/a16_1rt{g}') for f in OWN_1RT_FMT for g in ('_mt', '_gu_xt')}
                    for m in Q3M_VER_MODULES})
MODULE_CAPS.update({m: MODULE_CAPS['dec_q3m'] | {('OWN_MV', f'{f}/a16_1rt{g}') for f in OWN_IQ_FMT for g in ('', '_gu')}
                    for m in Q3M_IQ_MODULES})
MODULE_CAPS.update({m: MODULE_CAPS['dec_q3m'] | {('OWN_MV', f'{f}/a16_1rt{g}') for g in ('', '_gu')} for m, f in Q3M_RS_MODULES.items()})
for _m_ in ATTN_SPLIT_MODULES: MODULE_CAPS[_m_] = MODULE_CAPS[_m_] | {('ATTN', n) for n in ATTN_SPLIT_OPS.values()}
# HGRN-Bit (MMfreeLM-2.7B, kernels/dec_hgrn_bit.hip / kernels/ops_hgrn_bit.h, engine/hgrn_bit.py): 1.58-bit ternary
# BitLinear matvecs + recurrent HGRN state with lazy commit (T = 1, one card).
OP_HGRN_EMB, OP_HGRN_ADD_RMS, OP_BIT_QUANT, OP_BIT_MV, OP_HGRN_STEP, OP_HGRN_GNORM, OP_HGRN_SWIGLU = 60, 61, 62, 63, 64, 65, 66
OP_HGRN_ADD_RMS_QUANT, OP_HGRN_ADD_RMS_QUANT3, OP_HGRN_RECURR_QUANT, OP_HGRN_SWIGLU_QUANT, OP_BIT_MV3, OP_HGRN_ARGMAX = 67, 68, 69, 70, 71, 72
HGRN_BIT_OP_NAMES = {
    OP_HGRN_EMB: 'EMB', OP_HGRN_ADD_RMS: 'ADD_RMS', OP_BIT_QUANT: 'BIT_QUANT', OP_BIT_MV: 'BIT_MV',
    OP_HGRN_STEP: 'STEP', OP_HGRN_GNORM: 'GNORM', OP_HGRN_SWIGLU: 'SWIGLU',
    OP_HGRN_ADD_RMS_QUANT: 'ADD_RMS_QUANT', OP_HGRN_ADD_RMS_QUANT3: 'ADD_RMS_QUANT3',
    OP_HGRN_RECURR_QUANT: 'RECURR_QUANT', OP_HGRN_SWIGLU_QUANT: 'SWIGLU_QUANT',
    OP_BIT_MV3: 'BIT_MV3', OP_HGRN_ARGMAX: 'ARGMAX',
}
HGRN_BIT_OPS = {OP_NOP} | set(HGRN_BIT_OP_NAMES)
HGRN_BIT_MODULES = ('dec_hgrn_bit',)
MODULE_CAPS.update({m: frozenset({('HGRN_BIT', n) for n in HGRN_BIT_OP_NAMES.values()}) for m in HGRN_BIT_MODULES})

# Muse-Glimmer-1.5-30B-INT4 persistent K3 ops (kernels/ops_muse_glimmer.h, kernels/dec_muse_glimmer.hip):
# ops 80..88 (disjoint from dec_core 0..57 and HGRNBit 60..72). dec_muse_glimmer_ver compiles K3_MG_VER (T = 1..16).
OP_MG_EMB, OP_MG_RMS_QUANT, OP_MG_FQ4_MV, OP_MG_QK_ROPE_KV = 80, 81, 82, 83
OP_MG_ATTN_SWA, OP_MG_ATTN_GLOBAL_Q4, OP_MG_GATE_QUANT, OP_MG_SWIGLU_QUANT, OP_MG_FQ4_MV16 = 84, 85, 86, 87, 88
MG_OP_NAMES = {
    OP_MG_EMB: 'EMB', OP_MG_RMS_QUANT: 'RMS_QUANT', OP_MG_FQ4_MV: 'FQ4_MV', OP_MG_QK_ROPE_KV: 'QK_ROPE_KV',
    OP_MG_ATTN_SWA: 'ATTN_SWA', OP_MG_ATTN_GLOBAL_Q4: 'ATTN_GLOBAL_Q4', OP_MG_GATE_QUANT: 'GATE_QUANT',
    OP_MG_SWIGLU_QUANT: 'SWIGLU_QUANT', OP_MG_FQ4_MV16: 'FQ4_MV16',
}
MG_OPS = frozenset(MG_OP_NAMES) | {OP_NOP}
MG_VER_MODULES = ('dec_muse_glimmer_ver',)
MG_MODULES = ('dec_muse_glimmer', 'dec_muse_glimmer_ver', 'dec_muse_glimmer_trace')
MG_ACT_META_BYTES = 336   # = sizeof(MgActMeta) in kernels/quant_fq4.h
MG_KV_HEAD_BYTES = 80     # = sizeof(MgKvFq4Head) in kernels/quant_fq4.h
MG_KV_ROW_BYTES = 320     # = sizeof(MgKvFq4Row) in kernels/quant_fq4.h
MG_MAX_VER_T = 16         # = MG_MAX_VER_T in kernels/quant_fq4.h
_CAPS_MG = frozenset({('MG', n) for n in MG_OP_NAMES.values()})
MODULE_CAPS.update({m: _CAPS_MG for m in MG_MODULES})

# Muse-Glimmer-1.5-30B-INT4 official DFlash-2 speculative drafter ops (kernels/ops_mg_dflash.h, kernels/dec_mg_dflash.hip):
# ops 90..97 (disjoint from dec_core 0..57, HGRNBit 60..71, and target-only 81..87) + shared OP_MG_EMB (80) & OP_MG_FQ4_MV16 (88).
OP_MGDF_RMS_NORM, OP_MGDF_BF16_MV, OP_MGDF_CONV, OP_MGDF_QK_ROPE_RING = 90, 91, 92, 93
OP_MGDF_ATTN_RING, OP_MGDF_SWIGLU_BF16, OP_MGDF_TOPK, OP_MGDF_SELECT = 94, 95, 96, 97
MGDF_OP_NAMES = {
    OP_MGDF_RMS_NORM: 'RMS_NORM', OP_MGDF_BF16_MV: 'BF16_MV', OP_MGDF_CONV: 'CONV',
    OP_MGDF_QK_ROPE_RING: 'QK_ROPE_RING', OP_MGDF_ATTN_RING: 'ATTN_RING',
    OP_MGDF_SWIGLU_BF16: 'SWIGLU_BF16', OP_MGDF_TOPK: 'TOPK', OP_MGDF_SELECT: 'SELECT',
}
MGDF_OPS = frozenset(MGDF_OP_NAMES) | {OP_NOP, OP_MG_EMB, OP_MG_FQ4_MV16}
MGDF_MODULES = ('dec_mg_dflash', 'dec_mg_dflash_trace')
MGDF_CHUNK = 4096         # = MGDF_CHUNK in kernels/ops_mg_dflash.h
MGDF_MERGE_MAX = 1024     # = MGDF_LDS_INTS // 2 in kernels/ops_mg_dflash.h
MGDF_MAX_K = 15           # block_size = 16 -> up to 15 drafted tokens
MGDF_MAX_KC = 16          # selector_top_k <= 16
MGDF_MAX_RANK = 1536      # MGDF_LDS_INTS - 512
_CAPS_MGDF = frozenset({('MG', 'EMB'), ('MG', 'FQ4_MV16')} | {('MGDF', n) for n in MGDF_OP_NAMES.values()})
MODULE_CAPS.update({m: _CAPS_MGDF for m in MGDF_MODULES})

# whitelisted pairs whose device code is not built yet: tapes using them build, runs refuse (an unknown op is a nop on the
# device). Empty since S2 (OP_BF16_MV)
PENDING = {}
_OP_KIND = {OP_GG_MV: 'MV', OP_GG_MOE_GU: 'MOE_GU', OP_GG_MOE_DOWN: 'MOE_DOWN', OP_GG_GU_DENSE: 'GU_DENSE'}


def seg_kind(sg):
    """(op, format) of a formatted segment, else None"""
    if sg.op in _OP_KIND: return (_OP_KIND[sg.op], GG_FMT_NAME.get(sg.work, f'?{sg.work}'))
    if sg.op == OP_F32_MV: return ('F32_MV', 'F32')
    if sg.op == OP_BF16_MV: return ('BF16_MV', 'BF16')
    if sg.op == OP_OWN_F16: return ('OWN_F16', '-')
    if sg.op == OP_OWN_SWIGLU16: return ('OWN_SWIGLU16', '-')
    if sg.op == OP_OWN_MOE_SUM: return ('OWN_MOE_SUM', '-')
    if sg.op == OP_OWN_SLOT_SUM: return ('OWN_SLOT_SUM', '-')
    if sg.op == OP_OWN_EMB: return ('OWN_EMB', OWN_FMT_NAME.get(sg.work, GG_FMT_NAME.get(sg.work, f'?{sg.work}')))
    if sg.op == OP_OWN_ADD_RMS16: return ('OWN_ADD_RMS16', '-')
    if sg.op == 55: return ('OWN_ARGMAX', '-')   # (OP_OWN_ARGMAX: the drafter module only)
    if sg.op == OP_OWN_ATTN: return ('OWN_ATTN', '-')
    if sg.op == OP_OWN_ATTS: return ('OWN_ATTS', '-')
    if sg.op == OP_OWN_MV16: return ('OWN_MV16', GG_FMT_NAME.get(sg.work, f'?{sg.work}'))
    if sg.op == OP_OWN_MV:
        a = (('a16_1rt' + ('_gu' if sg.pad1 & OWN_GU else '') + ('_xt' if sg.pad1 & OWN_X_PER_TOKEN else '') + ('_mt' if sg.pad1 >> 8 > 1 else ''))
             if sg.pad1 & OWN_A16_1RT and (sg.pad1 & 0xff) < 128 else {v: k for k, v in OWN_ACT.items()}.get(sg.pad1, f'?{sg.pad1}'))
        return ('OWN_MV', f"{OWN_FMT_NAME.get(sg.work, f'?{sg.work}')}/{a}")
    if sg.op == OP_GG_Q8_1: return ('Q8_1', Q8_1_MODE.get(sg.work, f'?{sg.work}'))
    if sg.op in DF_OPS: return ('DF', DF_OPS[sg.op])
    if sg.op in QSA_OPS: return ('QSA', QSA_OPS[sg.op])
    if sg.op in ATTN_SPLIT_OPS: return ('ATTN', ATTN_SPLIT_OPS[sg.op])
    if sg.op in HGRN_BIT_OP_NAMES: return ('HGRN_BIT', HGRN_BIT_OP_NAMES[sg.op])
    if sg.op in MG_OP_NAMES: return ('MG', MG_OP_NAMES[sg.op])
    if sg.op in MGDF_OP_NAMES: return ('MGDF', MGDF_OP_NAMES[sg.op])
    return None


class MgRmsQuantDesc(ctypes.Structure):
    """Host mirror of struct MgRmsQuantDesc in kernels/ops_muse_glimmer.h (88 bytes)."""
    _fields_ = [
        ('x_res', ctypes.c_void_p),
        ('delta', ctypes.c_void_p),
        ('post_w', ctypes.c_void_p),
        ('norm_w', ctypes.c_void_p),
        ('h_tmp', ctypes.c_void_p),
        ('qa_out', ctypes.c_void_p),
        ('meta_out', ctypes.c_void_p),
        ('tap_out', ctypes.c_void_p),
        ('post_eps', ctypes.c_float),
        ('norm_eps', ctypes.c_float),
        ('tap_stride', ctypes.c_int32),
        ('tap_offset', ctypes.c_int32),
        ('flags', ctypes.c_int32),
        ('pad', ctypes.c_int32),
    ]


assert ctypes.sizeof(MgRmsQuantDesc) == 88, ctypes.sizeof(MgRmsQuantDesc)


class Seg(ctypes.Structure):
    _fields_ = [('op', ctypes.c_int), ('ntask', ctypes.c_int), ('dep', ctypes.c_int), ('rows_per_task', ctypes.c_int),
                ('W', ctypes.c_void_p), ('gs', ctypes.c_void_p), ('a', ctypes.c_void_p), ('asum', ctypes.c_void_p),
                ('y', ctypes.c_void_p), ('rs', ctypes.c_float), ('N', ctypes.c_int), ('K', ctypes.c_int),
                ('out_f32', ctypes.c_int), ('work', ctypes.c_int), ('team', ctypes.c_int), ('pad1', ctypes.c_int),
                ('pad2', ctypes.c_int), ('dep2p1', ctypes.c_int),   # dep2p1: a second dependency + 1 (0: none; Engine.also)
                ('aux', ctypes.c_void_p)]                           # one more pointer for fused ops


MAXSEG = 4096                       # = K3_MAXSEG in kernels/dec_core.hip
# the sync block (kernels/dec_core.hip struct Sync): claim [MAXSEG], done [MAXSEG], then the status words at 2 * MAXSEG: exit, err,
# err_seg, err_seen (a wait gave up), then bnd, bnd_what, bnd_val, bnd_cap (written by the bound guard only,
# k3_run's prologue or kernels/dec_guard.hip: a pass position or lazy commit out of range, refused on the device)
SYNC_WORDS = MAXSEG * 2 + 8
STATUS_WORDS = 8


from ..errors import NonFiniteLogits, InvalidKVEncoding   # noqa: E402 (shared terminal engine failures)


class ContextBoundsError(IndexError):
    """a position (or the lazy-commit count) outside what the engine's buffers hold: refused on the host before any
    launch, or (defense in depth) caught on the device by the bound guard: k3_run's prologue (kernels/dec_core.hip) skips the
    whole tape, nothing is written and the launch ends at once; the separate guard launch (kernels/dec_guard.hip: k3_run2
    tapes, or tapes with more than one position tensor) clamps the values to 0 instead, so that launch still runs its
    tasks once (every access inside its buffer, its waits giving up at once) and leaves the KV rows 0 .. T - 1 and the
    states garbage. Never retried; the engines refuse passes until reset()"""


def check_span(i0, n, max_ctx, commit=None, ntok=None, what='pass'):
    """host check before a launch: positions i0 .. i0 + n - 1 must lie in [0, max_ctx) (the KV rows a pass writes and
    attends over), and the lazy commit (when given) in [0, ntok] (it indexes the previous pass's ntok inputs / records)"""
    if isinstance(i0, bool) or not isinstance(i0, (int, np.integer)):
        raise ContextBoundsError(f'k3 {what}: position {i0!r} is not an int')
    i0, n = int(i0), int(n)
    if i0 < 0 or n < 1 or i0 + n > max_ctx:
        raise ContextBoundsError(f'k3 {what}: positions {i0} .. {i0 + n - 1} outside the KV cache [0, {max_ctx}) '
                                 f'(max_ctx {max_ctx}; build the engine with a larger max_ctx)')
    if commit is not None:
        if isinstance(commit, bool) or not isinstance(commit, (int, np.integer)) or not 0 <= int(commit) <= ntok:
            raise ContextBoundsError(f'k3 {what}: commit {commit!r} outside [0, {ntok}] (tokens of the previous pass)')


def bounds_status(st):
    """the bound guard's report from the status words (st = sync[2 * MAXSEG:2 * MAXSEG + 8]): None, or a message"""
    if len(st) < 8 or not st[4]: return None
    how = ('k3_run skipped its whole tape (nothing written)' if st[4] == 2 else
           'clamped to 0 on the device (no access past the buffers; the KV rows 0 .. T - 1 and the states are garbage)')
    if st[5] == -1:
        return f'pass position {st[6]} (+ T tokens) outside the KV cache rows [0, {st[7]}): {how}; refused until reset()'
    if st[5] == -2:
        return f'lazy commit {st[6]} outside [0, {st[7]}]: {how}; refused until reset()'
    return f'bound guard report {st[4:8]}'


GGUF_BUILDS = ('dec_q4x_', 'dec_q35_arex', 'dec_q35m_gg', 'dec_q35m_hh', 'dec_q3m_gg', 'dec_q3n')   # (name prefixes of the
# kernels/dec_q4x_gg.hip builds: llama.cpp's block formats through the ggml headers, build.sh's ggml rule)


def resident_grid(module, per_wgp=None):
    """workgroups that are all resident at once on the current device: per_wgp per WGP (env K3_PER_WGP; default 8 for the
    GGUF builds, capped at 96 VGPRs, else 4), refused past what the loaded object holds (per_wgp_fits: its VGPRs and LDS);
    extra workgroups would only start after the first ones exit and then walk the whole tape"""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    per_wgp = per_wgp or int(os.environ.get('K3_PER_WGP', 0)) or (8 if module.startswith(GGUF_BUILDS) else 4)
    fits = per_wgp_fits(module) if torch.cuda.is_available() else per_wgp   # (CPU stand-ins: nothing launches)
    if per_wgp > fits:   # (a persistent grid must be resident at once: the rest would wait out limit_us and bail)
        k = _m(module).k3_run
        raise ValueError(f'resident_grid: {per_wgp} workgroups per WGP of {module} ({card_object(module)}: {k.vgprs()} VGPRs, '
                         f'{k.lds_bytes()} B of LDS) do not fit: at most {fits}')
    return per_wgp * props.multi_processor_count


WGP_LDS = 128 * 1024   # (RDNA3: a WGP's LDS, shared by the workgroups it holds; the default WGP mode)
_RESIDENT_OK = set()


def check_resident(module, grid, fn='k3_run'):
    """refuse a persistent grid whose workgroups cannot all be resident at once (ceil(grid / WGPs) per WGP > per_wgp_fits:
    its VGPRs and static LDS): the resident ones would wait out limit_us for the rest and bail. Checked once per
    (device, module, grid)"""
    if not torch.cuda.is_available(): return   # (a CPU stand-in: nothing launches)
    dev = torch.cuda.current_device(); key = (dev, module, int(grid), fn)
    if key in _RESIDENT_OK: return
    wgps = torch.cuda.get_device_properties(dev).multi_processor_count
    per = -(-int(grid) // wgps); fits = per_wgp_fits(module, fn)
    if per > fits:
        k = getattr(_m(module), fn)
        raise ValueError(f'k3 {module}: a grid of {grid} on {wgps} WGPs puts {per} workgroups on a WGP; {card_object(module)} '
                         f'({k.vgprs()} VGPRs, {k.lds_bytes()} B of LDS) holds at most {fits} at once')
    _RESIDENT_OK.add(key)


def module_for(module, T):
    """the code object for T tokens per pass: dec_q4x_gg{,_trace} -> dec_q4x_gg_ver{,_trace} for T > 1 (kernels/objects.tsv dec_q4x_gg_ver:
    the multi-token fast paths live only there, so the one-token k3_run keeps its code); env K3_MT=0 keeps the plain one.
    env K3_QSA_ENTRY=1: the GSQ trunk modules' QSA variants (QSA_OF).
    dec_q4x_gsq at T > 1 -> dec_q4x_gsq_qsa_ver (the trunk's multi-token QSA module: the same trunk ops, the same bits): with
    the split attention (kernels/ops_attn_split.h) the trunk's own dec_q4x_gsq_ver spills its SGPRs to scratch memory
    instead of VGPR lanes (~450 reloads, T=4 pass 16.4 -> 23 ms); the QSA module compiles the same source cleanly (T=4 pass
    at depth 0 ~+0.5 ms vs the old trunk module, the cost of its indexer ops). dec_q4x_gsq_ver stays built (tests name it)"""
    m = module
    if T > 1 and module in ('dec_q4x_gg', 'dec_q4x_gg_trace') and os.environ.get('K3_MT', '1') != '0':
        m = module.replace('dec_q4x_gg', 'dec_q4x_gg_ver', 1)
    elif T > 1 and module == 'dec_q4x_gsq' and os.environ.get('K3_MT', '1') != '0':
        m = 'dec_q4x_gsq_qsa_ver'
    elif T > 1 and module == 'dec_q4x_gsq_trace' and os.environ.get('K3_MT', '1') != '0':
        m = 'dec_q4x_gsq_ver_trace'
    elif T > 1 and module == 'dec_q4x_gsq_mtp': m = 'dec_q4x_gsq_mtp_ver'   # (always: the MTP pair has no K3_MT=0 variant)
    elif T > 1 and module == 'dec_q4x_gsq_qsa' and os.environ.get('K3_MT', '1') != '0': m = 'dec_q4x_gsq_qsa_ver'
    elif T > 1 and module == 'dec_q3n' and os.environ.get('K3_MT', '1') != '0': m = 'dec_q3n_ver'
    elif T > 1 and module == 'dec_q35m_hh' and os.environ.get('K3_MT', '1') != '0': m = 'dec_q35m_hh_ver'
    elif T > 1 and module == 'dec_q35m_gg' and os.environ.get('K3_MT', '1') != '0': m = 'dec_q35m_gg_ver'
    elif T > 1 and module == 'dec_q35_arex' and os.environ.get('K3_MT', '1') != '0': m = 'dec_q35_arex_ver'
    elif T > 1 and module == 'dec_muse_glimmer': m = 'dec_muse_glimmer_ver'
    if os.environ.get('K3_QSA_ENTRY') == '1' and m in QSA_OF: m = QSA_OF[m]
    return m


def mmvf_warps(ncols, warp=32, max_block=256):
    """llama.cpp's mul_mat_vec_f block size for rows of ncols, in warps (launch_mul_mat_vec_f_cuda: from 32 threads, the
    first block size up to 256 in steps of 32 with strictly fewer iterations ceil(ncols / (2 * block)); RDNA3 allows 256):
    8 for K 2560 / 10240, 5 for K 320"""
    best, nbest = warp, (ncols + 2 * warp - 1) // (2 * warp)
    for bs in range(2 * warp, max_block + 1, warp):
        n = (ncols + 2 * bs - 1) // (2 * bs)
        if n < nbest: best, nbest = bs, n
    return best // warp


GG_ACT_Q8, GG_ACT_F32, GG_ACT_F32_SILU = 1, 2, 3   # activation source of the GG matvec / MoE ops (Seg.out_f32)
AQ_BLOCKS = 80


def gg_act(x, n, silu_scale=None):
    """(mode, rs) for a GG op's activation: q8_1 blocks (uint8, from gg_q8_1) or fp32, which each workgroup quantizes
    into LDS itself (optionally silu(x * silu_scale) first)"""
    if x.dtype == torch.uint8:
        assert silu_scale is None; return GG_ACT_Q8, 0.0
    assert x.dtype == torch.float32 and x.numel() == n and n % 32 == 0 and n <= 32 * AQ_BLOCKS, (x.dtype, x.numel(), n, 'fp32 activations (per-workgroup quantization) only with one token per pass')
    return (GG_ACT_F32, 0.0) if silu_scale is None else (GG_ACT_F32_SILU, float(silu_scale))


def kv_pos_bytes(M, q8):
    """bytes per position of a KV cache with M values each of K and V (kernels/ops_gg.h kv_pos_bytes)"""
    return 2 * (M // 32) * 34 if q8 else 4 * M


def kv_rows(cache, M, q8):
    """positions a KV cache holds, from its allocation (the device-side bound of OP_KV_APPEND / OP_ATTN_DEC)"""
    pb = kv_pos_bytes(M, q8); nb = cache.numel() * cache.element_size()
    if q8 and M % 32: raise ValueError(f'k3 KV cache: {M} values per position is not a whole number of q8_0 blocks')
    if nb % pb or not 0 < nb // pb < 2 ** 31: raise ValueError(f'k3 KV cache: {nb} bytes is not a whole number of {pb}-byte positions')
    return nb // pb


def gdn_block_size(H, S, nk, T):
    """floats in a GDN layer's block: the state, then T saved step-input records (k, v, gates) for the lazy commit"""
    return H * S * S + T * (nk * S + H * S + 2 * H)


SEG_PTRS = ('W', 'gs', 'a', 'asum', 'y', 'aux')   # Seg's pointer fields (aux also carries small flags: values < 2**32 skipped)


def tape_pointers():
    """(device, address, where) of every device address a live Engine's tape holds (its segments' pointer fields and its
    guard's position tensors), found through the garbage collector: the tapes keep raw addresses, not the tensors, so
    capacity.release_cache checks that none lies in a block torch's allocator has freed before it returns the free blocks
    to the driver (a tape reading a freed block would page-fault after the release, instead of reading stale bytes)"""
    import gc
    out = []; ne = 0
    for e in gc.get_objects():
        if not issubclass(type(e), Engine): continue   # (type(): isinstance would read __class__ of lazy module proxies)
        try: dev = e.sync.device.index
        except Exception: continue
        ne += 1
        draft = e.module in DRAFT_MODULES
        for i, sg in enumerate(e.segs):
            for f in SEG_PTRS:
                if f == 'aux' and draft and sg.op in (OP_RMS_MUL, OP_QK_NR): continue   # (the drafter's expression flags + ring mask)
                v = getattr(sg, f)
                if v and v >= 1 << 32: out.append((dev, int(v), f'{e.module} segment {i} op {sg.op} {f}'))
        for k in e.guard_caps: out.append((dev, int(k), f'{e.module} guard position'))
    LAST_SCAN.update(engines=ne, addresses=len(out))
    return out


LAST_SCAN = {}   # tape_pointers' last scan: live engines and addresses found


class Engine:
    """a tape of segments run by one persistent kernel launch; status checked after every run"""
    def __init__(self, grid=None, limit_us=20_000, module='dec_core', teams=None, T=1, sync=None):
        """teams = None: k3_run; a list of up to 4 team sizes summing to the grid: k3_run2 (segments carry team -1 or an index).
        sync: an int32 device view to hold the sync block (at least SYNC_WORDS words, + 1 on a Q8 KV module; split's rows),
        None: allocated here"""
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        self.grid = grid or 4 * props.multi_processor_count   # multiProcessorCount = WGPs on gfx11
        self.limit_us = limit_us   # a stuck wait gives up after this (keeps the XTX's desktop compositor alive)
        self.module = module_for(module, T); self.mv_u = 16 if module == 'dec_core_u16' else 8; self.teams = teams
        q8 = self.module in Q35_KV_Q8_ALL + Q3M_KV_Q8_MODULES
        if q8 and (isinstance(T, (bool, np.bool_)) or not isinstance(T, (int, np.integer)) or not 1 <= T <= 4
                   or (T != 1 and self.module not in Q35V_MODULES) or teams is not None):
            raise ValueError('k3 Q8 KV: decode T = 1, verify T = 1 .. 4, k3_run tapes only')
        if sync is None: sync = torch.zeros(SYNC_WORDS + int(q8), dtype=torch.int32, device='cuda')
        assert sync.dtype == torch.int32 and sync.is_contiguous() and sync.numel() >= SYNC_WORDS + int(q8), (sync.dtype, sync.numel())
        self.sync = sync
        # Outside Sync's ABI: a sticky numerical failure, never the timeout word.
        self.kv_error = self.sync[SYNC_WORDS:SYNC_WORDS + 1] if q8 else None
        self.segs, self.keep = [], []
        self.T = T            # tokens per pass (speculative verification); every segment's team field carries it
        self.params = torch.zeros(16, dtype=torch.int32, device='cuda')   # per pass: [1] = previous pass's tokens to commit
        self.caps = MODULE_CAPS.get(self.module)   # None: a module without the formatted ops (no check)
        self.refuse = None    # why run() must not launch this tape (build(strict=False) of an unsupported tape)
        # the device bound guard of a tape with position-indexed ops: the position tensors with their KV caches' smallest
        # row count, and whether an op replays params[1] (the lazy commit). k3_run checks them in its prologue (one
        # position tensor: the kernel arguments gpos / gparams / gcap / gT, kernels/dec_core.hip); k3_run2 tapes and tapes with
        # more than one position tensor get the separate guard launch first (kernels/dec_guard.hip, _guard)
        self.guard_caps, self.guard_commit, self._glc = {}, False, None
        # the guard's T (None: the tape's T): it bounds the positions pos .. pos + T - 1 and the commit to [0, T]. A
        # decode tape whose state a T-token verify tape also runs (engine/q35_dense_verify.py) sets the verify T: its
        # commit after a verify pass is up to that many tokens (its caches then hold T - 1 rows past max_ctx)
        self.guard_T = None
        self.guard_launch = False   # True: the separate guard launch even ahead of k3_run (tests of its clamp path)
        self.team_fixed = set()     # segments whose team (token count) build() keeps: bf16_mv(ntok=) rows != T

    def _guard_pos(self, pos, rows):
        assert pos.dtype == torch.int32 and pos.numel() >= 1, (pos.dtype, pos.numel())
        k = pos.data_ptr(); self.guard_caps[k] = (pos, min(rows, self.guard_caps.get(k, (pos, rows))[1]))
        self._glc = None   # the cached guard launch carries the bounds: rebuilt on the next run

    def _guard_replay(self):
        """an op replays params[1] (the lazy commit) rows / records of the previous pass: the guard bounds it to [0, T]"""
        self.guard_commit = True; self._glc = None

    def _guard(self, stream):
        """the bound guard's launches (one per position tensor; the first also checks the commit) on `stream`, ahead of
        k3_run: same stream, so it reads the words the tape will read and k3_run starts after it (argument arrays cached)"""
        if not self.guard_caps and not self.guard_commit: return
        from ..device.hip import hip, check as hip_check
        gT = self.guard_T or self.T
        key = (torch.cuda.current_device(), stream, self.params.data_ptr(), self.sync.data_ptr(), gT, self.guard_commit,
               tuple((k, c) for k, (_, c) in self.guard_caps.items()))   # (the bounds too: a tape changed after a run)
        if self._glc is None or self._glc[0] != key:
            st = self.sync[2 * MAXSEG:]
            items = [(pos.data_ptr(), cap) for pos, cap in self.guard_caps.values()] or [(0, 0)]
            calls = []
            for j, (pp, cap) in enumerate(items):
                vals = [ctypes.c_void_p(pp), ctypes.c_int(cap), ctypes.c_int(gT),
                        ctypes.c_void_p(self.params.data_ptr() if self.guard_commit and j == 0 else 0), ctypes.c_void_p(st.data_ptr())]
                calls.append((vals, (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])))
            self._glc = (key, _m('dec_guard').k3_guard.fn, calls, ctypes.c_void_p(stream))
        _, fn, calls, s = self._glc
        for vals, params in calls: hip_check(hip().hipModuleLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, s, params, None))

    def matvec(self, w_mv, gs, a, rs, y, rows_per_task=32, dep=-1, team=-1):
        N, Kh = w_mv.shape; K = 2 * Kh
        P = (K + 1023) // 1024
        assert K % 128 == 0 and K <= 8192 and rows_per_task <= self.mv_u * (8 // P) and rows_per_task * K // 128 <= 1024, \
            f'k3 matvec limits: K {K}, rows_per_task {rows_per_task}'
        self.keep += [w_mv, gs, a, y]
        self.segs.append(Seg(OP_MATVEC_G128, (N + rows_per_task - 1) // rows_per_task, dep, rows_per_task,
                             w_mv.data_ptr(), gs.data_ptr(), a.data_ptr(), None, y.data_ptr(), rs, N, K,
                             int(y.dtype == torch.float32), 0, team, 0, 0))
        return len(self.segs) - 1

    def gg_q8_1(self, x, yq, dep=-1, team=-1, silu_scale=None, mul=None):
        """GGUF op (module 'dec_q4x_gg'): fp32 x [n] -> q8_1 blocks yq (uint8 [ceil(n / 32) * 36]); silu_scale: quantize
        silu(x * silu_scale) instead (ggml_scale then ggml_silu, the hyper-connection down output); mul (fp32 [n]):
        quantize silu(x) * mul (llama.cpp's unfused swiglu: the shared expert's gate x and up mul, mode SWIGLU)"""
        n = x.numel(); nb = (n + 31) // 32
        assert mul is None or (silu_scale is None and mul.dtype == torch.float32 and mul.numel() == n)
        self.keep += [x, yq] + ([] if mul is None else [mul])
        work = 2 if mul is not None else 0 if silu_scale is None else 1
        self.segs.append(Seg(OP_GG_Q8_1, (nb + 7) // 8, dep, 0, None, None if mul is None else mul.data_ptr(), x.data_ptr(), None,
                             yq.data_ptr(), 0.0 if silu_scale is None else silu_scale, n, 0, 0, work, team, 0, 0))
        return len(self.segs) - 1

    def gg_matvec(self, w, fmt, nrows, ncols, row_bytes, yq, out, rows_per_task=16, dep=-1, team=-1, silu_scale=None, ntok=None):
        """GGUF op (module 'dec_q4x_gg'): raw blocks w of nrows contiguous rows (format name in GG_FMT) times the vector yq
        (q8_1 blocks, or fp32 quantized per workgroup: gg_act) -> fp32 out [nrows]; row_bytes = bytes per row (for the
        pre-wait prefetch). ntok = 1 (q8_1 activations only): one token's row in a T > 1 tape (the MTP catch-up's head on
        its last row: yq / out point at that row); the segment keeps that count through build()"""
        mode, rs = gg_act(yq, ncols, silu_scale)
        if ntok is not None:
            assert ntok == 1 and mode == GG_ACT_Q8 and team == -1 and self.teams is None, 'gg_matvec ntok: 1 token of q8_1 rows only'
            assert yq.numel() >= ncols // 32 * 36 and out.numel() >= nrows, (yq.numel(), out.numel())
        self.keep += [w, yq, out]
        self.segs.append(Seg(OP_GG_MV, (nrows + rows_per_task - 1) // rows_per_task, dep, rows_per_task, w.data_ptr(),
                             None, yq.data_ptr(), None, out.data_ptr(), rs, nrows, ncols, mode, GG_FMT[fmt], team if ntok is None else 1, 0,
                             row_bytes))
        if ntok is not None: self.team_fixed.add(len(self.segs) - 1)
        return len(self.segs) - 1

    def gg_moe_gu(self, gate, up, fmt, slab_bytes, ffn, d, ids, xq, h, rows_per_task=32, dep=-1, team=-1, h_q8=False, up_fmt=None):
        """GGUF op: h [k * ffn] = silu(gate_e . x) * (up_e . x) for the k experts e = ids (int32, on the device). One
        format decodes both gate and up: up_fmt (the up tensor's own format; None = the caller vouches) must equal fmt"""
        assert up_fmt is None or up_fmt == fmt, f'gg_moe_gu: gate {fmt} and up {up_fmt} differ (one format decodes both)'
        k = ids.numel(); self.keep += [gate, up, ids, xq, h]
        mode, _ = gg_act(xq, d)
        if h_q8: assert rows_per_task == 32 and h.dtype == torch.uint8   # h = q8_1 blocks of the k * ffn values
        self.segs.append(Seg(OP_GG_MOE_GU, (k * ffn + rows_per_task - 1) // rows_per_task, dep, rows_per_task,
                             gate.data_ptr(), up.data_ptr(), xq.data_ptr(), ids.data_ptr(), h.data_ptr(), 1.0 if h_q8 else 0.0, k * ffn, d,
                             mode, GG_FMT[fmt], team, ffn, slab_bytes))
        return len(self.segs) - 1

    def gg_moe_down(self, down, fmt, slab_bytes, ffn, d, ids, wts, hq, out, rows_per_task=16, dep=-1, team=-1):
        """GGUF op: out [d] = sum_j w_j * (down_e . h_j) for e = ids[j], in order (llama.cpp's mul then add chain)"""
        k = ids.numel() // self.T; self.keep += [down, ids, wts, hq, out]
        mode, rs = gg_act(hq, k * ffn)
        self.segs.append(Seg(OP_GG_MOE_DOWN, (self.T * d + rows_per_task - 1) // rows_per_task, dep, rows_per_task,
                             down.data_ptr(), wts.data_ptr(), hq.data_ptr(), ids.data_ptr(), out.data_ptr(), rs, self.T * d,
                             ffn, mode, GG_FMT[fmt], team, k, slab_bytes))
        return len(self.segs) - 1

    def bf16_mv(self, w, nrows, ncols, x, out, rows_per_task=8, dep=-1, team=-1, silu_scale=None, ntok=None, swiglu_mul=None):
        """BF16 weights w [nrows, ncols] (row-major, raw bytes) times fp32 x [T, ncols] -> fp32 out [T, nrows], bitwise
        llama.cpp's mul_mat_vec_f<nv_bfloat16> (kernels/ops_gg.h OP_BF16_MV; spec-gsq-port.md 4c). A task = rows_per_task
        weight rows for all T tokens. silu_scale: the activation is silu(silu_scale * x + 0) (the hc up: ignite's fused
        scale + silu), staged in LDS per workgroup: T * ncols <= 320 (dec_q4x_gsq) / 1280 (the multi-token module).
        ntok: x / out hold ntok rows instead of T (each row's result is the same whatever the count: the MTP eh_proj's 4 hc
        streams per token); its segment keeps that count through build(). swiglu_mul (the MTP modules only): the activation
        is silu(x) * swiglu_mul (fp32 [rows, ncols]; ggml's swiglu), staged in LDS like silu_scale's (Seg.work 2)"""
        rows = self.T if ntok is None else int(ntok)
        assert w.numel() * w.element_size() == nrows * ncols * 2, (w.numel(), nrows, ncols)
        assert x.dtype == torch.float32 and x.numel() == rows * ncols and out.numel() == rows * nrows, (x.numel(), out.numel(), rows, nrows, ncols)
        assert ncols % 2 == 0 and x.data_ptr() % 8 == 0 and w.data_ptr() % 4 == 0, 'bf16 pairs: even K, 8-byte aligned x'
        assert rows_per_task >= 1 and nrows >= 1 and rows >= 1, (rows_per_task, nrows, rows)
        assert ntok is None or (team == -1 and self.teams is None and silu_scale is None and swiglu_mul is None), 'bf16_mv ntok: plain k3_run segments only'
        assert silu_scale is None or swiglu_mul is None
        if swiglu_mul is not None:
            assert self.module in MTP_MODULES, f'bf16_mv swiglu_mul: the MTP modules only (not {self.module})'
            assert swiglu_mul.dtype == torch.float32 and swiglu_mul.numel() == x.numel(), (swiglu_mul.dtype, swiglu_mul.numel(), x.numel())
        assert (silu_scale is None and swiglu_mul is None) or rows * ncols <= (1280 if self.module.startswith(GGUF_BUILDS) and '_ver' in self.module or '_mtp' in self.module else 320), f'staged activation of {rows} x {ncols} floats > the LDS stage of {self.module}'
        self.keep += [w, x, out] + ([] if swiglu_mul is None else [swiglu_mul])
        work = 2 if swiglu_mul is not None else 0 if silu_scale is None else 1
        self.segs.append(Seg(OP_BF16_MV, (nrows + rows_per_task - 1) // rows_per_task, dep, rows_per_task, w.data_ptr(),
                             None if swiglu_mul is None else swiglu_mul.data_ptr(),
                             x.data_ptr(), None, out.data_ptr(), 0.0 if silu_scale is None else float(silu_scale), nrows, ncols,
                             1, work, team if ntok is None else rows, mmvf_warps(ncols), ncols * 2))   # pad1: W, pad2: row bytes
        if ntok is not None: self.team_fixed.add(len(self.segs) - 1)
        return len(self.segs) - 1

    def own_matvec(self, w, fmt, nrows, ncols, x, out, act='a32', rows_per_task=32, dep=-1, team=-1):
        """Caminus's own quantized matvec (OP_OWN_MV, the *_own modules): raw GGUF blocks w of nrows contiguous rows (format
        fmt: Q6_K / Q4_K / Q8_0) times the fp32 activation x [ncols] -> fp32 out [nrows]; act: 'a32' (fp32 activation) or
        'a16f' (fp16 in registers). T = 1 only; rows_per_task a multiple of 4 (a wave takes 4 rows)"""
        if self.T != 1: raise ValueError('own_matvec: T = 1 only (no multi-token own module yet)')
        if fmt not in OWN_FMT or act not in OWN_ACT: raise ValueError(f'own_matvec: {fmt} / {act} ({sorted(OWN_FMT)} / {sorted(OWN_ACT)})')
        if rows_per_task % 4 or rows_per_task < 4: raise ValueError(f'own_matvec: rows_per_task {rows_per_task} (a multiple of 4)')
        qk = 32 if fmt == 'Q8_0' else 256
        if ncols % qk: raise ValueError(f'own_matvec: K {ncols} is not a multiple of {fmt} blocks ({qk})')
        assert x.dtype == torch.float32 and x.numel() >= ncols and out.numel() >= nrows and x.data_ptr() % 16 == 0, (x.dtype, x.numel(), out.numel())
        bs = {'Q6_K': 210, 'Q4_K': 144, 'Q8_0': 34}[fmt]
        assert w.numel() * w.element_size() >= nrows * ncols // qk * bs and w.data_ptr() % 4 == 0, (w.numel(), nrows, ncols)
        self.keep += [w, x, out]
        self.segs.append(Seg(OP_OWN_MV, (nrows + rows_per_task - 1) // rows_per_task, dep, rows_per_task, w.data_ptr(), None,
                             x.data_ptr(), None, out.data_ptr(), 0.0, nrows, ncols, 1, OWN_FMT[fmt], team, OWN_ACT[act], 0))
        return len(self.segs) - 1

    def own_matvec16(self, w, fmt, nrows, ncols, x16, out, rows_per_task=32, dep=-1, team=-1, tokens=1, row=False):
        """the general rows tiles on an fp16 activation buffer (OP_OWN_MV16, the dense qwen35 own module): raw GGUF blocks w
        of nrows contiguous rows (Q8_0 / Q5_K: the formats without a one-round-trip tile) times x16 [ncols] -> fp32 out
        [nrows]. T = 1; rows_per_task a multiple of 4 (a wave takes 4 rows). The verify module (Q35V_MODULES): tokens = the
        engine's T (1 .. 4: the tiles' OWN_MT), x16 [tokens, ncols] -> out [tokens, nrows], each token's rows the one-token
        tile's bits. row: the qwen35moe modules' wave-per-row Q8_0 tile (kernels/quant.h own_row_q8_0_w; K = 1024 n, T = 1;
        Seg.pad1 bit 16): wave w of a task takes its rows w, w + 8, ..., so rows_per_task in 8s fills the workgroup"""
        # (ThinkingCap's MTP drafter: its Q8_0 head, one token on a T-row tape: the rows tile's one-token form, Seg.pad1 = 0)
        if self.module not in Q35_MODULES + Q35MOE_MODULES or (self.T != 1 or tokens != 1) and not (self.module in Q35V_MODULES and tokens == self.T and 1 <= tokens <= 4) \
                and not (self.module in Q35TM_MODULES and tokens == 1):
            raise ValueError(f'own_matvec16: T = 1 on {Q35_MODULES}; tokens = T on {Q35V_MODULES} (module {self.module}, T {self.T}, tokens {tokens})')
        if fmt not in OWN_MV16_FMT: raise ValueError(f'own_matvec16: {fmt} ({sorted(OWN_MV16_FMT)})')
        if rows_per_task % 4 or rows_per_task < 4: raise ValueError(f'own_matvec16: rows_per_task {rows_per_task} (a multiple of 4)')
        if row and (self.module not in Q35MOE_MODULES or fmt != 'Q8_0' or ncols % 1024 or tokens != 1):
            raise ValueError(f'own_matvec16: the wave-per-row tile is Q8_0 at K = 1024 n, T = 1, on {Q35MOE_MODULES} '
                             f'({fmt}, K {ncols}, tokens {tokens}, module {self.module})')
        qk, bs = {'Q8_0': (32, 34), 'Q5_K': (256, 176)}[fmt]
        if ncols % qk: raise ValueError(f'own_matvec16: K {ncols} is not a multiple of {fmt} blocks ({qk})')
        assert x16.dtype == torch.float16 and x16.numel() >= tokens * ncols and x16.data_ptr() % 16 == 0, (x16.dtype, x16.numel())
        assert out.dtype == torch.float32 and out.numel() >= tokens * nrows, (out.dtype, out.numel())
        assert w.numel() * w.element_size() >= nrows * (ncols // qk) * bs and w.data_ptr() % 4 == 0, (w.numel(), nrows, ncols)
        assert (ncols * 2) % 16 == 0   # (each token's activations 16-byte aligned, as the first's)
        self.keep += [w, x16, out]
        strides = (ncols | (nrows << 32)) if tokens > 1 else None   # (Seg.gs: x / out token strides, low | high half)
        self.segs.append(Seg(OP_OWN_MV16, (nrows + rows_per_task - 1) // rows_per_task, dep, rows_per_task, w.data_ptr(), strides,
                             x16.data_ptr(), None, out.data_ptr(), 0.0, nrows, ncols, 1, OWN_MV16_FMT[fmt], team,
                             ((tokens << 8) if tokens > 1 else 0) | (1 << 16 if row else 0), 0))
        return len(self.segs) - 1

    def own_matvec_1rt(self, w, fmt, rows, ncols, x16, out, ids=None, total_rows=None, x_per_slot=False, rows_per_task=16,
                       dep=-1, team=-1, up=None, tokens=1, x_stride=0, out_stride=0, x_per_token=False, union=False,
                       scales=None):
        """Caminus's own one-round-trip matvec tiles (OP_OWN_MV, kernels/quant.h own_rows_q4k_1rt / own_rows_q6k_planes in
        their K3 form), fp16 activations x16. Q4_K: raw GGUF blocks; Q6_K: engine.own_layout.q6k_planes of the whole matrix.
          ids None: out[r] = row r . x16, r < rows (w holds rows rows).
          ids (int32 [S] on the device, clamped there to the matrix's experts): w is the whole expert tensor, total_rows =
          experts * rows; slot s computes expert ids[s]'s rows into out[s * rows + r]; x16 is [ncols] shared, or [S, ncols]
          with x_per_slot (each expert its own input). rows_per_task: even (a wave takes 2 rows at a time, the 8 waves of
          a workgroup take a task's row pairs in turn; 16 = one pair per wave). T = 1 only.
          up (the qwen3moe modules): a second matrix of w's shape, format and layout (the experts' up; w their gate): out is
          then fp16 [S * rows] = fp16(silu(w row . x) * (up row . x)), the down matvec's input, in the one segment.
          The verify module (Q3M_VER_MODULES) only:
          tokens > 1 (no ids, no up): one segment for every token of a pass; token t reads x16 at t * x_stride values and
          writes out at t * out_stride values (each token's rows are the one-token segment's bits);
          x_per_token (ids, no x_per_slot): 8 slots per token, slot s reads x16[s // 8] ([S / 8, ncols]);
          union (ids, at most 32 slots): slots with the same id share one read of the expert's rows (the same bits).
          The row-scale modules (Q3M_RS_MODULES) only, fmt RS4 / RS2: w (and up) are engine.own_layout.rs_planes' codes,
          scales its fp32 row scales on the device: [total_rows], or with up [2 * total_rows] (w's, then up's)."""
        if self.T != 1 and not (self.module in Q35V_MODULES and tokens == self.T) and not (self.module in Q35M_ALL and tokens == 1):
            raise ValueError(f'own_matvec_1rt: T = 1 (on {Q35V_MODULES}: tokens = T; on {Q35M_ALL} also 1; T {self.T}, tokens {tokens})')
        mtp = self.module in Q35M_MODULES
        if mtp and fmt not in ('Q4_0', 'Q6_K'): raise ValueError(f'own_matvec_1rt: {fmt} on {self.module} (Q4_0, Q6_K)')
        if not mtp and fmt == 'Q4_0': raise ValueError(f'own_matvec_1rt: Q4_0 on {self.module} (the drafter module {Q35M_MODULES} only)')
        if tokens != 1 or x_per_token or union:
            if self.module not in Q3M_VER_MODULES + Q35V_MODULES or (self.module in Q35V_MODULES and (x_per_token or union)): raise ValueError(f'own_matvec_1rt: module {self.module} has no T-token forms ({Q3M_VER_MODULES})')
            if not 1 <= tokens <= 15 or (tokens > 1 and (ids is not None or up is not None or x_per_token)):
                raise ValueError(f'own_matvec_1rt: tokens {tokens} (1 .. 15; with ids or up: 1)')
            if x_per_token and (ids is None or x_per_slot or ids.numel() % 8): raise ValueError('own_matvec_1rt: x_per_token needs ids, 8 slots per token, no x_per_slot')
            if union and (ids is None or ids.numel() > 32): raise ValueError('own_matvec_1rt: union needs ids, at most 32 slots')
            if tokens > 4: raise ValueError(f'own_matvec_1rt: tokens {tokens} (the module holds 4 per tile: OWN_MT)')
            if tokens > 1 and (x_stride < ncols or out_stride < rows or x_stride >= 2 ** 31 or out_stride >= 2 ** 31):
                raise ValueError(f'own_matvec_1rt: x_stride {x_stride} (>= {ncols}), out_stride {out_stride} (>= {rows})')
        rs = fmt in OWN_RS_FMT
        q35t = self.module in Q35T_MODULES
        q35_fmts = (('IQ1_M',) if self.module in Q35RVM_MODULES else tuple(f for f in OWN_Q35R_1RT if f != 'IQ1_M')
                    if self.module in Q35RV_MODULES else ('Q4_K',) if self.module in Q35RDF_MODULES
                    else OWN_Q35R_1RT if self.module in Q35R_MODULES + Q35RM_MODULES else OWN_Q35T_1RT)
        if q35t and (fmt not in q35_fmts or up is not None or ids is not None or (tokens != 1 and self.module not in Q35TV_MODULES + Q35TM_MODULES + Q35RDF_MODULES + Q35TPV_MODULES)
                     or (self.module in Q35TM_MODULES and fmt not in (('Q6_K', 'Q4_K') if self.module in Q35RM_MODULES else ('Q6_K',)))):   # (the MTP modules compile the Q6_K T-token tile only, the GSQ one also its Q4_K head's)
            raise ValueError(f'own_matvec_1rt: module {self.module} runs {q35_fmts}, one matrix, no ids, one token '
                             f'(T tokens on {Q35TV_MODULES + Q35TPV_MODULES}; got {fmt}, tokens {tokens})')
        if not q35t and not mtp and fmt not in OWN_1RT_FMT and not (fmt in OWN_IQ_FMT and self.module in Q3M_IQ_MODULES) \
                and not (fmt == 'Q2_0' and self.module in Q35MOE_MODULES) \
                and not (rs and Q3M_RS_MODULES.get(self.module) == fmt):
            raise ValueError(f'own_matvec_1rt: {fmt} on {self.module} ({OWN_1RT_FMT}; Q2_0 on {Q35MOE_MODULES}; '
                             f'{sorted(OWN_IQ_FMT)} on {Q3M_IQ_MODULES}; {Q3M_RS_MODULES})')
        if (scales is not None) != rs: raise ValueError(f'own_matvec_1rt: scales are the row-scale formats\' ({sorted(OWN_RS_FMT)}), and they need them (fmt {fmt})')
        if ncols % 256 or rows % 2 or rows_per_task % 2 or rows_per_task < 2:
            raise ValueError(f'own_matvec_1rt: K {ncols} (a multiple of 256), rows {rows} (even), rows_per_task {rows_per_task}')
        gu_m = 8 * OWN_K3_RW_OF.get(self.module, 2)   # (a task's gate and up rows on the same wave; the LDS slots: OWN_GU_RPT)
        if up is not None and (rows_per_task % gu_m or rows_per_task > 64):
            raise ValueError(f'own_matvec_1rt: up needs rows_per_task a multiple of {gu_m} on {self.module}, at most 64 '
                             f'(got {rows_per_task})')
        S = 1 if ids is None else ids.numel()
        total = rows if ids is None else int(total_rows)
        if total % rows: raise ValueError(f'own_matvec_1rt: total_rows {total} is not experts x {rows}')
        grid = (OWN_IQ_FMT.get(fmt) in OWN_IQ_STAGE) or fmt == 'IQ2_S'
        bs, tail = OWN_BLOCK[fmt], OWN_IQ_PAD if grid else 0   # (the grid formats' record layout)
        assert x16.dtype == torch.float16 and x16.data_ptr() % 16 == 0
        assert x16.numel() >= (ncols * (S if x_per_slot else S // 8 if x_per_token else 1) if tokens == 1 else (tokens - 1) * x_stride + ncols)
        assert (x_stride * 2) % 16 == 0, x_stride   # (each token's activations 16-byte aligned, as the first's)
        assert out.dtype == (torch.float32 if up is None else torch.float16)
        assert out.numel() >= (S * rows if tokens == 1 else (tokens - 1) * out_stride + rows)
        for m in (w,) if up is None else (w, up):
            assert m.numel() * m.element_size() >= total * ncols // 256 * bs + tail and m.data_ptr() % 16 == 0, (m.numel(), total, ncols)
        if rs:   # (a row's scale is read at its row index: the gate's, then with up the up's)
            assert scales.dtype == torch.float32 and scales.is_cuda and scales.numel() >= total * (2 if up is not None else 1), (scales.numel(), total)
            assert scales.data_ptr() % 4 == 0
        if ids is not None: assert ids.dtype == torch.int32 and ids.is_cuda
        pad1 = (OWN_A16_1RT | (OWN_GROUPED if ids is not None else 0) | (OWN_X_PER_SLOT if x_per_slot else 0)
                | (OWN_GU if up is not None else 0) | (OWN_X_PER_TOKEN if x_per_token else 0) | (OWN_UNION if union else 0)
                | ((tokens << 8) if tokens > 1 else 0))
        strides = (x_stride | (out_stride << 32)) if tokens > 1 else None   # (Seg.gs: the two strides, low | high half)
        self.keep += [w, x16, out] + ([ids] if ids is not None else []) + ([up] if up is not None else []) + ([scales] if rs else [])
        N = S * rows
        self.segs.append(Seg(OP_OWN_MV, (N + rows_per_task - 1) // rows_per_task, dep, rows_per_task, w.data_ptr(),
                             scales.data_ptr() if rs else strides,
                             x16.data_ptr(), None if ids is None else ids.data_ptr(), out.data_ptr(), 0.0, N, ncols, total,
                             OWN_FMT[fmt] if fmt in OWN_FMT else OWN_IQ_FMT[fmt] if fmt in OWN_IQ_FMT else OWN_Q35T_FMT[fmt] if fmt in OWN_Q35T_FMT
                             else OWN_Q35R_FMT[fmt] if fmt in OWN_Q35R_FMT else OWN_Q35MOE_FMT[fmt] if fmt in OWN_Q35MOE_FMT
                             else OWN_MTP_FMT[fmt] if fmt in OWN_MTP_FMT else OWN_RS_FMT[fmt], team, pad1, rows, 0, None if up is None else up.data_ptr()))
        return len(self.segs) - 1

    def own_f16(self, x, out, rows_per_task=1024, dep=-1, team=-1):
        """out fp16 [n] = x fp32 [n] (round to nearest even)"""
        n = x.numel(); assert x.dtype == torch.float32 and out.dtype == torch.float16 and out.numel() >= n
        self.keep += [x, out]
        self.segs.append(Seg(OP_OWN_F16, (n + rows_per_task - 1) // rows_per_task, dep, rows_per_task, None, None, x.data_ptr(),
                             None, out.data_ptr(), 0.0, n, 0, 0, 0, team, 0, 0))
        return len(self.segs) - 1

    def own_swiglu16(self, g, u, y16, rows_per_task=1024, dep=-1, team=-1):
        """y16 fp16 [n] = silu(g) * u (g, u fp32 [n]: the gate / up matvecs' outputs)"""
        n = g.numel(); assert u.numel() == n and y16.dtype == torch.float16 and y16.numel() >= n
        self.keep += [g, u, y16]
        self.segs.append(Seg(OP_OWN_SWIGLU16, (n + rows_per_task - 1) // rows_per_task, dep, rows_per_task, u.data_ptr(), None,
                             g.data_ptr(), None, y16.data_ptr(), 0.0, n, 0, 0, 0, team, 0, 0))
        return len(self.segs) - 1

    def own_moe_sum(self, d, x, slots=1, w=None, rows_per_task=1024, dep=-1, team=-1):
        """x [n] += sum over slots s of w[s] * d[s * n:(s + 1) * n] (fma in slot order; w None: weights 1, slots 1 = x += d)"""
        n = x.numel(); assert d.numel() >= slots * n and (w is None or w.numel() >= slots) and 1 <= slots <= 64
        self.keep += [d, x] + ([w] if w is not None else [])
        self.segs.append(Seg(OP_OWN_MOE_SUM, (n + rows_per_task - 1) // rows_per_task, dep, rows_per_task, None,
                             None if w is None else w.data_ptr(), d.data_ptr(), None, x.data_ptr(), 0.0, n, 0, 0, 0, team, slots, 0))
        return len(self.segs) - 1

    def own_slot_sum(self, d, out, slots, w, rows_per_task=1024, dep=-1, team=-1):
        """out [n] = sum over slots s of w[s] * d[s * n:(s + 1) * n] (OP_OWN_MOE_SUM's fma chain in slot order, stored, not
        added): the FFN partial a two-card module exchanges (Q3M_TP_MODULES only)"""
        if self.module not in Q3M_TP_MODULES: raise ValueError(f'own_slot_sum: module {self.module} ({Q3M_TP_MODULES} only)')
        n = out.numel(); assert d.numel() >= slots * n and w is not None and w.numel() >= slots and 1 <= slots <= 64
        assert d.dtype == out.dtype == w.dtype == torch.float32
        self.keep += [d, out, w]
        self.segs.append(Seg(OP_OWN_SLOT_SUM, (n + rows_per_task - 1) // rows_per_task, dep, rows_per_task, None, w.data_ptr(),
                             d.data_ptr(), None, out.data_ptr(), 0.0, n, 0, 0, 0, team, slots, 0))
        return len(self.segs) - 1

    def own_add_rms16(self, x, nw, h, h16, eps, d=None, slots=0, w=None, dep=-1, team=-1, tokens=1, h16_stride=None):
        """one workgroup: x += sum over slots s of w[s] * d[s] (slots 0: no add; w None: weights 1), then h = rms_norm(x) *
        nw (fp32) and h16 = fp16(h) (kernels/ops_own.h OP_OWN_ADD_RMS16: OP_OWN_MOE_SUM -> OP_RMS_MUL -> OP_OWN_F16's
        math in one segment, every load of a step issued together; equal to them to rounding, not bitwise)."""
        # tokens > 1 (the verify module): one task per token; x / h / h16 [tokens, n], d [tokens, slots, n], w [tokens, slots]
        if tokens != 1 and self.module not in Q3M_VER_MODULES + Q35V_MODULES: raise ValueError(f'own_add_rms16: module {self.module} has no T-token form')
        if self.module in Q35V_MODULES and tokens != self.T: raise ValueError(f'own_add_rms16: tokens {tokens} on a T = {self.T} tape')
        n = x.numel() // tokens; assert x.numel() == tokens * n and nw.numel() == n and h.numel() >= tokens * n
        # h16_stride (the drafter module only): token t's h16 at t * h16_stride values (the norms of eh_proj's [e; h] rows)
        hs = n if h16_stride is None else int(h16_stride)
        if h16_stride is not None and (self.module not in Q35M_ALL or hs < n or hs % 8): raise ValueError(f'own_add_rms16: h16_stride {h16_stride} ({Q35M_ALL} only; >= {n}, a multiple of 8)')
        assert h16.dtype == torch.float16 and h16.numel() >= (tokens - 1) * hs + n and h16.data_ptr() % 16 == 0
        if self.module in Q35MOE_MODULES:   # (the ops_own.h form: 8 routed expert slots, the gated shared expert as the 9th)
            if n % 256 or not 256 <= n <= 2048 or slots > 9 or tokens != 1:
                raise ValueError(f'own_add_rms16 on {self.module}: n {n} (a multiple of 256, at most 2048), slots {slots} (0 .. 9), one token')
        elif self.module in Q35_MODULES:   # (kernels/ops_q35.h's form: any row length, one addend with weight 1)
            if n % 256 or not 256 <= n <= 65536 or slots > 1 or w is not None or (tokens != 1 and self.module not in Q35V_MODULES):
                raise ValueError(f'own_add_rms16 on {self.module}: n {n} (a multiple of 256, at most 65536), slots {slots} (0 / 1), no weights')
        elif n % 256 or not 256 <= n <= 2048: raise ValueError(f'own_add_rms16: n {n} (a multiple of 256, at most 2048)')
        assert 0 <= slots <= (9 if self.module in Q35MOE_MODULES else 8) and (slots == 0 or d.numel() >= tokens * slots * n) and (w is None or w.numel() >= tokens * slots)
        self.keep += [x, nw, h, h16] + ([d] if d is not None else []) + ([w] if w is not None else [])
        self.segs.append(Seg(OP_OWN_ADD_RMS16, tokens, dep, 1, nw.data_ptr(), None if w is None else w.data_ptr(),
                             None if d is None else d.data_ptr(), h.data_ptr(), x.data_ptr(), eps, n, hs, 0, 0, team, slots, 0,
                             0, h16.data_ptr()))
        return len(self.segs) - 1

    def own_emb(self, w, fmt, vocab, D, tok, x, dep=-1, team=-1, tokens=1, key=False):
        """x fp32 [D] = row tok[0] (an int32 on the device, clamped to the vocabulary there) of the embedding matrix w (raw
        GGUF blocks, Q4_K), decoded as caminus.own_dequant does (bitwise). key (the drafter module, one token): tok is
        own_argmax's int64 key word on the device, the token its low half's complement (a chained draft step)"""
        if key and (self.module not in Q35M_ALL or tokens != 1 or tok.dtype != torch.int64):
            raise ValueError(f'own_emb(key=True): {Q35M_ALL}, one token, an int64 key word (module {self.module}, tokens {tokens}, {tok.dtype})')
        if fmt != 'Q4_K' and not (fmt == 'IQ2_S' and self.module in Q35T_MODULES) \
                and not (fmt == 'BF16' and self.module in Q35MOE_MODULES):
            raise ValueError(f'own_emb: {fmt} on {self.module} (Q4_K; IQ2_S on {Q35T_MODULES}; BF16 on {Q35MOE_MODULES})')
        rb = D * 2 if fmt == 'BF16' else D // 256 * OWN_BLOCK[fmt]   # (BF16: a row is D fp16 halves, no blocks)
        # tokens > 1 (the verify module): one task per token; tok int32 [tokens], x [tokens, D]
        if tokens != 1 and self.module not in Q3M_VER_MODULES + Q35V_MODULES: raise ValueError(f'own_emb: module {self.module} has no T-token form')
        if self.module in Q35V_MODULES and tokens != self.T: raise ValueError(f'own_emb: tokens {tokens} on a T = {self.T} tape')
        assert D % 256 == 0 and w.numel() * w.element_size() >= vocab * rb and tok.dtype == (torch.int64 if key else torch.int32) and x.numel() >= tokens * D
        assert tok.numel() >= tokens
        self.keep += [w, tok, x]
        self.segs.append(Seg(OP_OWN_EMB, tokens, dep, 1, w.data_ptr(), None, tok.data_ptr(), None, x.data_ptr(), 0.0, D, rb, 0,
                             OWN_FMT[fmt] if fmt in OWN_FMT else OWN_Q35T_FMT[fmt] if fmt in OWN_Q35T_FMT else OWN_Q35MOE_FMT[fmt], team, 1 if key else 0, vocab))
        return len(self.segs) - 1

    def own_argmax(self, logits, n, key, rows_per_task=8192, dep=-1, team=-1):
        """the drafter module: key int64 [1] (zero before the launch) = the greedy token of logits fp32 [n] as a 64-bit key,
        order-preserving value bits << 32 | ~index (atomicMax over the tasks: the largest value, the lowest index among
        equals; NaN the lowest). key_token(k) decodes it on the host; own_emb(key=True) on the device"""
        if self.module not in Q35M_ALL: raise ValueError(f'own_argmax: the drafter modules {Q35M_ALL} only (module {self.module})')
        assert logits.dtype == torch.float32 and logits.numel() >= n and key.dtype == torch.int64 and key.numel() >= 1
        assert key.data_ptr() % 8 == 0 and 1 <= n < 2 ** 31 and rows_per_task >= 256
        self.keep += [logits, key]
        self.segs.append(Seg(OP_OWN_ARGMAX, (n + rows_per_task - 1) // rows_per_task, dep, rows_per_task, None, None,
                             logits.data_ptr(), None, key.data_ptr(), 0.0, n, 0, 0, 0, team, 0, 0))
        return len(self.segs) - 1

    def f32_mv(self, w, x, out, rows_per_task=8, dep=-1, team=-1, tokens=1):
        """F32 weights w [N, K] (row-major) times fp32 x [K] -> out [N]; tokens > 1 (the verify module): x [tokens, K] ->
        out [tokens, N] in one segment"""
        if tokens != 1:
            if self.module not in Q3M_VER_MODULES or self.T != 1: raise ValueError(f'f32_mv: tokens {tokens} on {self.module}')
            team = tokens; assert x.numel() >= tokens * w.shape[1] and out.numel() >= tokens * w.shape[0]
        N, K = w.shape; N = self.T * tokens * N; assert K % 4 == 0; self.keep += [w, x, out]
        self.segs.append(Seg(OP_F32_MV, (N + rows_per_task - 1) // rows_per_task, dep, rows_per_task, w.data_ptr(), None,
                             x.data_ptr(), None, out.data_ptr(), 0.0, N, K, 1, 0, team, 0, K * 4))   # pad2: row bytes (prefetch)
        return len(self.segs) - 1

    def router(self, logits, k, ids, wts, clamp=6.103515625e-5, dep=-1, team=-1, tokens=1):
        """softmax gating, top-k ids (int32) and normalised weights (llama.cpp build_moe_ffn, norm_w); tokens > 1 (the
        verify module): logits [tokens, E] -> ids / wts [tokens, k], one task per token"""
        if tokens != 1 and (self.module not in Q3M_VER_MODULES or self.T != 1): raise ValueError(f'router: tokens {tokens} on {self.module}')
        nt = self.T * tokens
        E = logits.numel() // nt; assert E <= 1024 and k <= 64 and ids.numel() >= nt * k and wts.numel() >= nt * k; self.keep += [logits, ids, wts]
        if E > ROUTER_NE.get(self.module, 1024):   # (the op ranks in local memory: more experts would write past its words)
            raise ValueError(f'router: {E} experts on {self.module} (its router ranks {ROUTER_NE[self.module]}: K3_ROUTER_NE)')
        self.segs.append(Seg(OP_ROUTER, nt, dep, 0, None, wts.data_ptr(), logits.data_ptr(), None, ids.data_ptr(), clamp,
                             E, 0, 1, 0, team, k, 0))
        return len(self.segs) - 1

    def router_shexp(self, logits, k, ids, wts, shared_logit, clamp=6.103515625e-5, dep=-1, team=-1):
        """the qwen35moe module's OP_ROUTER (kernels/ops_q35.h op_router_shexp): router()'s softmax top-k, then the
        gated shared expert's weight written as slot k, so own_add_rms16's 9-slot sum reads it. The shared gate logit
        arrives in Seg.W, one fp32; wts is k + 1 wide. T = 1 (the op's slot stride is the router's k)."""
        if self.module not in Q35MOE_MODULES: raise ValueError(f'router_shexp: {self.module} is not a qwen35moe module')
        nt = self.T
        E = logits.numel() // nt
        if E > ROUTER_NE.get(self.module, 1024):   # (the op ranks in local memory: more experts would write past its words)
            raise ValueError(f'router_shexp: {E} experts on {self.module} (its router ranks {ROUTER_NE.get(self.module, 1024)})')
        assert E <= 1024 and k <= 64 and ids.numel() >= nt * k and wts.numel() >= nt * (k + 1)
        self.keep += [logits, ids, wts, shared_logit]
        self.segs.append(Seg(OP_ROUTER, nt, dep, 0, shared_logit.data_ptr(), wts.data_ptr(), logits.data_ptr(), None,
                             ids.data_ptr(), clamp, E, 0, 1, 0, team, k, 0))
        return len(self.segs) - 1

    def shexp_add(self, moe, shexp, gate_logit, out, rows_per_task=1024, dep=-1, team=-1):
        """out = moe + shexp * sigmoid(gate_logit[0])"""
        n = out.numel(); self.keep += [moe, shexp, gate_logit, out]
        self.segs.append(Seg(OP_SHEXP_ADD, (n + rows_per_task - 1) // rows_per_task, dep, rows_per_task, shexp.data_ptr(),
                             gate_logit.data_ptr(), moe.data_ptr(), None, out.data_ptr(), 0.0, n, 0, 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def rms_mul(self, x, w, out, eps, dep=-1, team=-1, q8=None):
        """out[r] = rms_norm(x[r]) * w[r] for each row r of x [R, K] (w [R, K] fp32)"""
        K = x.shape[-1]; R = x.numel() // K; wr = w.numel() // K; self.keep += [x, w, out]
        assert R % wr == 0
        if q8 is not None: assert K % 32 == 0; self.keep.append(q8)
        self.segs.append(Seg(OP_RMS_MUL, R, dep, 1, w.data_ptr(), None, x.data_ptr(), None if q8 is None else q8.data_ptr(), out.data_ptr(), eps, R, K, 1, 0,
                             team, wr if wr < R else 0, 0))
        return len(self.segs) - 1

    def hc_mean(self, xn, gate, out, rows_per_task=256, dep=-1, team=-1, q8=None):
        """out[i] = (1 / hc) sum_s xn[s, i] * sigmoid(gate[s, i]); xn, gate [hc, n]"""
        n = xn.shape[-1]; hc = xn.numel() // n // self.T; N = self.T * n; self.keep += [xn, gate, out]
        assert n % rows_per_task == 0 or self.T == 1
        if q8 is not None: assert n % 32 == 0 and rows_per_task % 32 == 0; self.keep.append(q8)
        self.segs.append(Seg(OP_HC_MEAN, (N + rows_per_task - 1) // rows_per_task, dep, rows_per_task, gate.data_ptr(), None,
                             xn.data_ptr(), None if q8 is None else q8.data_ptr(), out.data_ptr(), 1.0 / hc, N, hc, 1, 0, team,
                             n if self.T > 1 else 0, 0))
        return len(self.segs) - 1

    def hc_post(self, block, inject, res_in, res_out, rows_per_task=512, dep=-1, team=-1):
        """res_out[s, i] = block[i] * 2 sigmoid(inject[s] / hc) + res_in[s, i]"""
        n = res_in.shape[-1]; hc = res_in.numel() // n // self.T; N = self.T * n; self.keep += [block, inject, res_in, res_out]
        assert n % rows_per_task == 0 or self.T == 1
        self.segs.append(Seg(OP_HC_POST, (N + rows_per_task - 1) // rows_per_task, dep, rows_per_task, res_in.data_ptr(),
                             inject.data_ptr(), block.data_ptr(), None, res_out.data_ptr(), 1.0 / hc, N, hc, 1, 0, team,
                             n if self.T > 1 else 0, 0))
        return len(self.segs) - 1

    def gdn_conv(self, x, w, state, out, xprev, rows_per_task=256, dep=-1, team=-1, l2=None):
        """GDN short conv: out = silu(conv4([state, x])) per channel; state [C, 3] shifts in place; w [C, 4].
        l2 = (qk channels, head dim, eps) (the qwen35moe modules, T = 1): the first qk channels are also L2-normed per head
        in place (gdn_l2's statements: out then holds q | k as gdn_l2 would write them), one segment instead of two"""
        C = x.numel() // self.T; assert xprev.numel() >= x.numel(); self.keep += [x, w, state, out, xprev]
        qkc, hd, eps = l2 if l2 is not None else (0, 0, 0.0)
        if l2 is not None and (self.module not in Q35MOE_MODULES or self.T != 1 or rows_per_task != 256 or hd != 128
                               or qkc % 256 or not 0 < qkc <= C):
            raise ValueError(f'gdn_conv: the fused L2 norm runs on {Q35MOE_MODULES} at T = 1, 256 channels per task, head dim 128, '
                             f'qk channels a multiple of 256 (module {self.module}, T {self.T}, rpt {rows_per_task}, dim {hd}, qk {qkc} of {C})')
        self._guard_replay()   # the replay reads params[1] rows of the previous pass's inputs (bounded by the guard)
        sg = Seg(OP_GDN_CONV, (C + rows_per_task - 1) // rows_per_task, dep, rows_per_task, w.data_ptr(),
                 state.data_ptr(), x.data_ptr(), self.params.data_ptr(), out.data_ptr(), eps / hd if hd else 0.0, C, hd, 1, 0,
                 team, qkc, 0)
        sg.aux = xprev.data_ptr(); self.segs.append(sg)
        return len(self.segs) - 1

    def gdn_l2(self, x, out, heads, dim, eps, x_stride=0, dep=-1, team=-1):
        """per-head L2 norm (rms_norm with eps / dim, then * 1 / sqrt(dim)); tasks (token, head), x_stride = floats between
        tokens in x (0: heads * dim)"""
        self.keep += [x, out]
        self.segs.append(Seg(OP_GDN_L2, self.T * heads, dep, 1, None, None, x.data_ptr(), None, out.data_ptr(), eps / dim,
                             self.T * heads, dim, 1, 0, team, x_stride, 0))
        return len(self.segs) - 1

    def gdn_gates(self, alpha, beta, dt, a, out, dep=-1, team=-1):
        """out[:H] = softplus(alpha + dt) * a; out[H:] = sigmoid(beta)"""
        H = alpha.numel() // self.T; self.keep += [alpha, beta, dt, a, out]
        self.segs.append(Seg(OP_GDN_GATES, 1, dep, 1, beta.data_ptr(), dt.data_ptr(), alpha.data_ptr(), a.data_ptr(),
                             out.data_ptr(), 0.0, H, 0, 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def gdn_step(self, qk, v, gates, block, out, H, S, nk, v_stride, dep=-1, team=-1):
        """the gated delta rule per value head for the pass's T tokens, with lazy commit. block: the layer's [state H*S*S |
        saved step inputs T x (nk*S + H*S + 2H)] (gdn_block_size); v_stride: floats between tokens in v"""
        assert S == 128, 'op_gdn_step is specialised for 128-wide heads'
        assert block.numel() >= gdn_block_size(H, S, nk, self.T)
        self.keep += [qk, v, gates, block, out]
        self._guard_replay()   # the replay reads params[1] saved records (bounded by the guard)
        sg = Seg(OP_GDN_STEP, H * (S // 32), dep, 32, v.data_ptr(), gates.data_ptr(), qk.data_ptr(), self.params.data_ptr(),
                 out.data_ptr(), 0.0, H, S, 1, 0, team, nk, v_stride)
        sg.aux = block.data_ptr(); self.segs.append(sg)
        return len(self.segs) - 1

    def gdn_save(self, qk, v, gates, block, H, S, nk, v_stride, dep=-1):
        """after the step: this pass's step inputs into the layer block's saved-input records (one task per token)"""
        self.keep += [qk, v, gates, block]
        sg = Seg(OP_GDN_SAVE, self.T, dep, 1, v.data_ptr(), gates.data_ptr(), qk.data_ptr(), None, None, 0.0, H, S, 1, 0, -1,
                 nk, v_stride)
        sg.aux = block.data_ptr(); self.segs.append(sg)
        return len(self.segs) - 1

    def gdn_norm(self, o, w, z, out, H, S, eps, dep=-1, team=-1, q8=None):
        """per head: rms_norm(o) * w * sigmoid(z)"""
        self.keep += [o, w, z, out]; H = self.T * H
        if q8 is not None: assert S % 32 == 0; self.keep.append(q8)
        self.segs.append(Seg(OP_GDN_NORM, H, dep, 1, w.data_ptr(), z.data_ptr(), o.data_ptr(), None if q8 is None else q8.data_ptr(), out.data_ptr(), eps, H,
                             S, 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def gdn_norm16(self, o, w, z, out16, H, S, eps, dep=-1, team=-1):
        """per head: out16 = fp16(rms_norm(o) * w * silu(z)) (OP_GDN_NORM16: gdn_norm's arithmetic on the SiLU-gate modules,
        stored as the output matvec's fp16 input); T = 1 (the verify module: any T, o / z / out16 [T, H, S], one task per
        token and head)"""
        if self.module not in Q35_MODULES + Q35MOE_MODULES or (self.T != 1 and self.module not in Q35V_MODULES): raise ValueError(f'gdn_norm16: T = 1 on {Q35_MODULES} (any T on {Q35V_MODULES})')
        H = self.T * H
        assert o.numel() >= H * S and w.numel() == S and z.numel() >= H * S and out16.dtype == torch.float16 and out16.numel() >= H * S
        self.keep += [o, w, z, out16]
        self.segs.append(Seg(OP_GDN_NORM16, H, dep, 1, w.data_ptr(), z.data_ptr(), o.data_ptr(), None, out16.data_ptr(), eps, H,
                             S, 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def qk_nr(self, x, head_stride, heads, dim, w, pos, out, n_rot, theta_scale, eps, dep=-1, team=-1, yarn=None):
        """per head: rms_norm(x) * w, then NEOX RoPE on the first n_rot dims at position pos (int32 [1] on the device).
        yarn: (table fp32 [n_rot / 2] on the device, mscale) for the YaRN form the qwen35moe module compiles
        (kernels/ops_q35.h OP_QK_NR, K3_Q35_YARN): theta = pos * theta_scale^j * table[j], cos / sin * mscale"""
        self.keep += [x, w, pos, out] + ([] if yarn is None else [yarn[0]])
        eb = int(np.array([eps], dtype=np.float32).view(np.int32)[0])
        wb = 0 if yarn is None else int(np.array([yarn[1]], dtype=np.float32).view(np.int32)[0])
        self.segs.append(Seg(OP_QK_NR, self.T * heads, dep, 1, w.data_ptr(), None, x.data_ptr(), pos.data_ptr(), out.data_ptr(),
                             theta_scale, self.T * heads, dim, n_rot, wb, team, head_stride, eb, 0,
                             0 if yarn is None else yarn[0].data_ptr()))
        return len(self.segs) - 1

    def kv_append(self, k, v, cache, pos, q8=False, dep=-1, team=-1):
        """cache[pos] = (k, v) in f16 or q8_0 (block_q8_0, as llama.cpp -ctk/-ctv q8_0); per position [K | V]. The cache's
        rows (from its allocation) bound pos .. pos + T - 1 in the device guard of every launch (k3_run's prologue)"""
        self._dense_kv_format(q8)
        if getattr(self, 'module', None) in Q35_KV_Q8_MODULES:
            if not isinstance(k, torch.Tensor) or k.numel() % self.T:
                raise ValueError('kv_append: K must contain a whole row per pass token')
            M = k.numel() // self.T
            rows = self._dense_q8_rows(cache, M)
            from ..device.bufcheck import LaunchCheck
            LaunchCheck('k3 Q8 KV', align=4)(self.sync.device, 'append',
                dict(k=(k, torch.float32, self.T * M), v=(v, torch.float32, self.T * M),
                     cache=(cache, torch.uint8, rows * kv_pos_bytes(M, True), 2),
                     pos=(pos, torch.int32, 1), err=(self.kv_error, torch.int32, 1)), ('cache', 'err'))
            if rows < self.T: raise ValueError('kv_append: fewer physical cache rows than pass tokens')
        else:
            M = k.numel() // self.T
            rows = kv_rows(cache, M, q8)
        self._guard_pos(pos, rows)
        self.keep += [k, v, cache, pos]
        err = getattr(self, 'kv_error', None)
        if err is not None: self.keep.append(err)
        self.segs.append(Seg(OP_KV_APPEND, self.T, dep, 1, v.data_ptr(), None if err is None else err.data_ptr(), k.data_ptr(), pos.data_ptr(), cache.data_ptr(),
                             0.0, M, 0, 1, int(q8), team, 0, 0))
        return len(self.segs) - 1

    def _dense_kv_format(self, q8):
        if getattr(self, 'module', None) in Q35_MODULES + Q35MOE_MODULES:
            want = self.module in Q35_KV_Q8_ALL
            if not isinstance(q8, (bool, np.bool_)) or bool(q8) != want:
                raise ValueError(f'k3: module {self.module}: {"Q8" if want else "F16"} KV cache only')

    @staticmethod
    def _dense_q8_rows(cache, M):
        if not 32 <= M < 2 ** 31 or M % 32:
            raise ValueError('k3 Q8 KV: M must be positive int32 whole 32-value blocks')
        if (not isinstance(cache, torch.Tensor) or cache.dtype != torch.uint8 or not cache.is_contiguous()
                or cache.data_ptr() % 2):
            raise ValueError('k3 Q8 KV: cache must be contiguous, two-byte-aligned uint8 rows')
        return kv_rows(cache, M, True)

    def split_attn(self):
        """True on the modules whose attention is the split pair (ATTN_SPLIT_MODULES)"""
        return getattr(self, "module", None) in ATTN_SPLIT_MODULES

    def attn_dec(self, q, cache, pos, out, heads, kv_heads, dim, scale, q8=False, dep=-1, team=-1, max_cells=None, part=None,
                 batched=False):
        """decode attention over positions 0..pos (f16 or q8_0 cache), grouped kv heads. On the split modules
        (split_attn()): the OP_ATTN_PART / OP_ATTN_COMB pair (_attn_split; max_cells / part there), the COMB's index returned"""
        self._dense_kv_format(q8)
        if self.split_attn():
            assert team == -1, 'the split attention pair: k3_run segments only'
            return self._attn_split(q, cache, pos, None, out, heads, kv_heads, dim, scale, q8, dep, max_cells, part)
        assert max_cells is None and part is None, 'max_cells / part: the split attention modules only'
        assert dim <= 512, 'op_attn_dec holds at most 2 accumulators per thread'
        if batched and (self.module not in Q3M_MODULES + Q35_MODULES + Q35MOE_MODULES or dim % 128):   # (the same bits, the loads in batches: ops_own.h)
            raise ValueError('attn_dec(batched=True): the own modules (qwen3moe, dense qwen35), head dim a multiple of 128')
        self._guard_pos(pos, kv_rows(cache, kv_heads * dim, q8))   # (the guard bounds the rows it reads)
        self.keep += [q, cache, pos, out]
        self.segs.append(Seg(OP_ATTN_DEC, self.T * heads, dep, 1, cache.data_ptr(), None, q.data_ptr(), pos.data_ptr(), out.data_ptr(),
                             scale, self.T * heads, dim, 1, int(q8), team, kv_heads, 0, 0, 1 if batched else None))
        return len(self.segs) - 1

    def own_attn(self, q, kv, par, cache, pos, out16, heads, kv_heads, dim, scale, dep=-1, team=-1):
        """a query head's decode attention as one task per head (OP_OWN_ATTN, the qwen3moe modules): qk_nr of q and k,
        kv_append, attn_dec and the fp16 output in their arithmetic. q fp32 [heads * dim] and kv fp32 [2][kv_heads * dim]
        (k | v) are the matvecs' outputs; par fp32 [2 dim + 2] = q_norm | k_norm | theta_scale, eps; cache f16; out16 fp16
        [heads * dim]. n_rot = dim = 128, T = 1."""
        M = kv_heads * dim
        if self.T != 1 or dim != 128 or heads % kv_heads: raise ValueError('own_attn: T = 1, head dim 128, grouped kv heads')
        assert q.dtype == kv.dtype == par.dtype == torch.float32 and cache.dtype == out16.dtype == torch.float16
        assert q.numel() >= heads * dim and kv.numel() >= 2 * M and par.numel() >= 2 * dim + 2 and out16.numel() >= heads * dim
        self._guard_pos(pos, kv_rows(cache, M, False))   # (the guard bounds the row it writes and the rows it reads)
        self.keep += [q, kv, par, cache, pos, out16]
        self.segs.append(Seg(OP_OWN_ATTN, heads, dep, 1, cache.data_ptr(), kv.data_ptr(), q.data_ptr(), pos.data_ptr(),
                             out16.data_ptr(), scale, heads, dim, dim, 0, team, kv_heads, 0, 0, par.data_ptr()))
        return len(self.segs) - 1

    ATS_RS, ATS_CNT, ATS_PAD = 16 + 8 * 128, 64, 64   # = kernels/ops_own_atts.h: floats per split record, counter words
                                                       # before the records, cache rows past the last position

    @staticmethod
    def atts_scratch_floats(kv_heads, splits, heads_per_task=8):
        """the fp32 words of own_atts' scratch (counters, then the split records of every (kv head, head group))"""
        return Engine.ATS_CNT + kv_heads * (8 // heads_per_task) * splits * Engine.ATS_RS

    def own_atts(self, qkv, scratch, par, cache, pos, out16, heads, kv_heads, dim, scale, splits=64, lmin=128, heads_per_task=8,
                 dep=-1, team=-1, tok=0, row_only=False, no_store=False):
        """the decode attention split over positions (OP_OWN_ATTS, kernels/ops_own_atts.h; the qwen3moe modules): q / k norm +
        RoPE, the cache row, flash-decoding splits of the positions (one task = a split of one kv head, all its query heads),
        the merge by the last task of each kv head, fp16 out. qkv fp32 = q [heads * dim] | k [kv_heads * dim] | v (the
        matvecs' outputs, one buffer); scratch fp32 [atts_scratch_floats(kv_heads, splits)], ZEROED before the first run
        (its counters return to zero after every launch); par fp32 [2 dim + 2] = q_norm | k_norm | theta_scale, eps (the YaRN
        builds, Q3M_YARN_MODULES: + freq [64] | mscale, caminus.rope.yarn_table); cache
        f16 (the Q8 KV modules, Q3M_KV_Q8_MODULES: uint8 Q8_0 rows, with the engine's kv_error word) with ATS_PAD rows past the last position (a chunk's loads read up to 63 rows past it; the guard bounds pos to the
        rows before them); out16 fp16 [heads * dim]. splits: tasks per kv head (a fixed number: the split layout depends only on the
        position, never on the grid; at most atts_max_splits(module): 128 on the two-card modules, 64 elsewhere); lmin: the fewest positions per split; heads_per_task (1, 2, 4, 8): the query heads of a
        kv head one task takes (8: the modules' build; the same bits at any value). n_rot = dim = 128, 8 query heads per kv head, T = 1.
        The verify module (Q3M_VER_MODULES) only: tok: the segment's position is pos[0] + tok (one position word for a
        pass's block of tokens); row_only: norm + RoPE and the store of the position's cache row, nothing else (one task per
        kv head); no_store: the attention without the row store (a row_only segment it depends on wrote the row)."""
        M = kv_heads * dim
        if tok or row_only or no_store:
            if self.module not in Q3M_VER_MODULES: raise ValueError(f'own_atts: module {self.module} has no block forms ({Q3M_VER_MODULES})')
            if not 0 <= tok <= 255 or (row_only and no_store) or kv_heads > 255: raise ValueError(f'own_atts: tok {tok}, row_only {row_only}, no_store {no_store}')
        if self.T != 1 or dim != 128 or heads != 8 * kv_heads: raise ValueError('own_atts: T = 1, head dim 128, 8 query heads per kv head')
        mx = atts_max_splits(self.module)
        if not 1 <= splits <= mx or lmin < 32 or lmin % 32:
            raise ValueError(f"own_atts: splits {splits} (1 .. {mx} on {self.module}: the merge holds every split's m, l in LDS), lmin {lmin} (a multiple of 32)")
        if heads_per_task != 8:   # (the device code takes 1 / 2 / 4 only when built with ATS_GH_RUNTIME: measured slower)
            raise ValueError(f'own_atts: heads_per_task {heads_per_task}: the qwen3moe modules are built for 8')
        hs = 8 // heads_per_task
        assert kv_heads * hs <= self.ATS_CNT
        q8 = self.module in Q3M_KV_Q8_MODULES   # (the module decides the cache format: the device reads it as built)
        assert qkv.dtype == par.dtype == scratch.dtype == torch.float32 and out16.dtype == torch.float16
        if cache.dtype != (torch.uint8 if q8 else torch.float16):
            raise ValueError(f'own_atts: module {self.module} reads a {"Q8_0 (uint8)" if q8 else "float16"} cache, not {cache.dtype}')
        if q8:
            if self.kv_error is None: raise ValueError('own_atts: a Q8 module needs the engine\'s KV error word')
            if not cache.is_contiguous() or cache.data_ptr() % 4: raise ValueError('own_atts: the Q8 cache must be contiguous and 4-byte aligned')
            self.keep.append(self.kv_error)
        assert qkv.numel() >= heads * dim + 2 * M and par.numel() >= 2 * dim + 2 and out16.numel() >= heads * dim
        if self.module in Q3M_YARN_MODULES and par.numel() < 2 * dim + 2 + YARN_TABLE_FLOATS:   # (the device reads the table past eps)
            raise ValueError(f'own_atts: module {self.module} reads the YaRN table after eps: par needs {2 * dim + 2 + YARN_TABLE_FLOATS} '
                             f'floats (q_norm | k_norm | theta_scale, eps | freq [64] | mscale), not {par.numel()}')
        assert scratch.numel() >= self.atts_scratch_floats(kv_heads, splits, heads_per_task) and qkv.data_ptr() % 16 == 0 and scratch.data_ptr() % 16 == 0
        rows = kv_rows(cache, M, q8) - self.ATS_PAD
        if rows < 1: raise ValueError(f'own_atts: the cache needs {self.ATS_PAD} padding rows past its last position')
        if rows - tok < 1: raise ValueError(f'own_atts: tok {tok} leaves no usable cache row')
        self._guard_pos(pos, rows - tok)   # (the guard bounds the row it writes; a chunk's loads run up to ATS_PAD - 1 rows past it)
        self.keep += [qkv, scratch, par, cache, pos, out16]
        self.segs.append(Seg(OP_OWN_ATTS, kv_heads if row_only else splits * kv_heads * hs, dep, heads_per_task, cache.data_ptr(), scratch.data_ptr(),
                             qkv.data_ptr(), pos.data_ptr(), out16.data_ptr(), scale, heads, dim, dim, splits, team,
                             kv_heads | (int(row_only) | 2 * int(no_store)) << 8 | tok << 16, lmin, 0, par.data_ptr()))
        return len(self.segs) - 1

    def gate_mul(self, a, gate, head_stride, offset, out, dim, rows_per_task=256, dep=-1, team=-1, q8=None):
        """out = a * sigmoid(gate[h * head_stride + offset + d])"""
        n = a.numel(); self.keep += [a, gate, out]
        if q8 is not None: assert n % 32 == 0 and rows_per_task % 32 == 0; self.keep.append(q8)
        self.segs.append(Seg(OP_GATE_MUL, (n + rows_per_task - 1) // rows_per_task, dep, rows_per_task, gate.data_ptr(), None,
                             a.data_ptr(), None if q8 is None else q8.data_ptr(), out.data_ptr(), 0.0, n, dim, 1, 0, team, head_stride, offset))
        return len(self.segs) - 1

    def prefetch(self, ws, ntask, threads=0, dep=-1, team=-1):
        """OP_PREFETCH: the bytes of the device tensors ws (each contiguous; its base rounded down to 128 bytes) into the
        Infinity Cache by ntask tasks, each a contiguous share of all their 128-byte lines, loaded by `threads` of the
        workgroup's (0: all); no output (kernels/ops_q35.h, the qwen35moe modules only). Returns the segment, or None"""
        if self.module not in Q35MOE_MODULES: raise ValueError(f'prefetch: the qwen35moe modules only ({Q35MOE_MODULES})')
        rec = []
        for w in ws:
            assert w.is_contiguous()
            a = w.data_ptr() & ~127; e = w.data_ptr() + w.numel() * w.element_size()
            rec += [a, (e - a + 127) // 128]
        lines = sum(rec[1::2])
        if not lines or int(ntask) < 1: return None
        assert lines < 2 ** 31
        dev = ws[0].device
        R = torch.tensor(rec, dtype=torch.int64, device=dev); sink = torch.zeros(1, dtype=torch.int32, device=dev)
        self.keep += list(ws) + [R, sink]
        self.segs.append(Seg(OP_PREFETCH, int(ntask), dep, int(threads), R.data_ptr(), None, None, None, sink.data_ptr(), 0.0, lines,
                             len(ws), 0, 0, team, 0, 0))
        return len(self.segs) - 1

    def gate_mul16(self, a, gate, head_stride, offset, out16, dim, rows_per_task=256, dep=-1, team=-1):
        """out16 = fp16(a * sigmoid(gate[h * head_stride + offset + d])) (OP_GATE_MUL16: gate_mul's arithmetic, stored as the
        output matvec's fp16 input); T = 1 (the verify module: any T, a / out16 [T, heads * dim], the gate rows at head
        stride over the T tokens' heads)"""
        if self.module not in Q35_MODULES + Q35MOE_MODULES or (self.T != 1 and self.module not in Q35V_MODULES): raise ValueError(f'gate_mul16: T = 1 on {Q35_MODULES} (any T on {Q35V_MODULES})')
        n = a.numel(); assert n % dim == 0 and gate.numel() >= (n // dim - 1) * head_stride + offset + dim
        assert out16.dtype == torch.float16 and out16.numel() >= n
        self.keep += [a, gate, out16]
        self.segs.append(Seg(OP_GATE_MUL16, (n + rows_per_task - 1) // rows_per_task, dep, rows_per_task, gate.data_ptr(), None,
                             a.data_ptr(), None, out16.data_ptr(), 0.0, n, dim, 1, 0, team, head_stride, offset))
        return len(self.segs) - 1

    def ple_gate(self, keyn, queryn, value, gated, gate, dep=-1, team=-1):
        """PLE gate per hc stream and gated value: gated[st] = value * sigmoid(sgn(s) sqrt(|s|)), s = keyn . queryn / sqrt(D)"""
        D = keyn.shape[-1]; hc = keyn.numel() // D // self.T; self.keep += [keyn, queryn, value, gated, gate]
        self.segs.append(Seg(OP_PLE_GATE, self.T, dep, 1, queryn.data_ptr(), value.data_ptr(), keyn.data_ptr(), gate.data_ptr(),
                             gated.data_ptr(), 0.0, D, hc, 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def ple_conv(self, x, w_f16, hist, out, xprev, dil=3, rows_per_task=1024, dep=-1, team=-1):
        """PLE dilated causal conv (4 taps, dilation dil) + silu; hist [C, 3 dil] shifts in place"""
        C = x.numel() // self.T; assert xprev.numel() >= x.numel(); self.keep += [x, w_f16, hist, out, xprev]
        self._guard_replay()   # the replay reads params[1] rows of the previous pass's inputs (bounded by the guard)
        sg = Seg(OP_PLE_CONV, (C + rows_per_task - 1) // rows_per_task, dep, rows_per_task, w_f16.data_ptr(),
                 hist.data_ptr(), x.data_ptr(), self.params.data_ptr(), out.data_ptr(), 0.0, C, 0, 1, 0, team, dil, 0)
        sg.aux = xprev.data_ptr(); self.segs.append(sg)
        return len(self.segs) - 1

    def add_sum(self, a, b, y, rows_per_task=1024, dep=-1, team=-1):
        """y += (a + b)"""
        n = y.numel(); self.keep += [a, b, y]
        self.segs.append(Seg(OP_ADD_SUM, (n + rows_per_task - 1) // rows_per_task, dep, rows_per_task, b.data_ptr(), None,
                             a.data_ptr(), None, y.data_ptr(), 0.0, n, 0, 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def hadamard(self, x, n, rows_per_task=1, dep=-1, team=-1):
        """in place: the orthonormal Walsh-Hadamard transform of each contiguous chunk of n values (64 <= n <= 256)"""
        assert n in (64, 128, 256) and x.numel() % n == 0
        if self.module in Q35_KV_Q8_ALL:
            if (isinstance(rows_per_task, (bool, np.bool_)) or not isinstance(rows_per_task, (int, np.integer))
                    or not 1 <= rows_per_task < 2 ** 31 or not 0 < x.numel() // n < 2 ** 31):
                raise ValueError('k3 Q8 Hadamard: positive int32 chunk/task counts required')
            from ..device.bufcheck import LaunchCheck
            LaunchCheck('k3 Q8 Hadamard', align=4)(self.sync.device, 'hadamard',
                                                dict(x=(x, torch.float32, x.numel())), ('x',))
        C = x.numel() // n; self.keep.append(x)
        self.segs.append(Seg(OP_HADAMARD, (C + rows_per_task - 1) // rows_per_task, dep, rows_per_task, None, None, None, None,
                             x.data_ptr(), 0.0, C, n, 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def hc_post_rms(self, block, inject, res, norm_w, xn, eps, q8=None, inject_scale=0.25, dep=-1):
        """res[h] += block * 2 sigmoid(inject[h] * inject_scale), then xn[h] = rms_norm(res[h]) * norm_w[h] (+ q8_1 copy);
        one task per stream (bitwise op_hc_post then op_rms_mul)"""
        N = res.shape[-1]; hc = norm_w.numel() // N; assert N % 32 == 0
        self.keep += [block, inject, res, norm_w, xn] + ([q8] if q8 is not None else [])
        sg = Seg(OP_HC_POST_RMS, self.T * hc, dep, 1, res.data_ptr(), inject.data_ptr(), block.data_ptr(),
                 None if q8 is None else q8.data_ptr(), xn.data_ptr(), inject_scale, N, hc, 1, 0, -1, 0,
                 int(np.array(eps, dtype=np.float32).view(np.int32)))
        sg.aux = norm_w.data_ptr(); self.segs.append(sg)
        return len(self.segs) - 1

    def xchg(self, partial, out, peer_slot, my_slot, epoch_base, index, card, local_only=False, dep=-1, pull=None, pull_mode=0):
        """two-card all-reduce: out = card 0's partial + card 1's (same bits on both cards). peer_slot / my_slot: device
        addresses (int) of the receive slots (uncached VRAM, 16 header words + N floats) on the peer / this card;
        epoch_base: int32 [1] on this card (token * exchanges per token); index: this exchange's number in the token"""
        N = partial.numel(); assert N % 4 == 0; self.keep += [partial, out, epoch_base]
        self.segs.append(Seg(OP_XCHG, 1, dep, 1, peer_slot, my_slot, partial.data_ptr(), epoch_base.data_ptr(), out.data_ptr(),
                             0.0, N, index, 1, card, -1, int(local_only), int(pull_mode)))
        if pull_mode: self.segs[-1].aux = pull   # payload address in the pulling card's slot (ops_gg.h op_xchg)
        return len(self.segs) - 1

    def stall_report(self):
        """after a bail (before the sync block is cleared): the lowest segment that did not finish, with its claim / done
        counts and its dependencies' (the reported wait is only the first to expire; this is where the chain stopped)"""
        sy = self.sync.cpu().numpy(); claim, done = sy[:MAXSEG], sy[MAXSEG:2 * MAXSEG]
        names = {v: k for k, v in globals().items() if k.startswith('OP_') and isinstance(v, int)}
        for s, sg in enumerate(self.segs):
            if done[s] < sg.ntask:
                deps = [d for d in (sg.dep, sg.dep2p1 - 1) if d >= 0]
                return (f'first unfinished: segment {s} {names.get(sg.op)} claimed {claim[s]} done {done[s]} of {sg.ntask}; deps ' +
                        ', '.join(f'{d} {names.get(self.segs[d].op)} done {done[d]}/{self.segs[d].ntask}' for d in deps))
        return 'every segment finished'

    def gg_gu_dense(self, gate, up, fmt, nrows, ncols, row_bytes, xq, h, rows_per_task=8, dep=-1, up_fmt=None):
        """h [T, nrows] = silu(gate . x) * (up . x) for every token (the shared expert as a dense pair). One format decodes
        both: up_fmt (the up tensor's own; None = the caller vouches) must equal fmt, else run two gg_matvec + gg_q8_1(mul=)"""
        assert up_fmt is None or up_fmt == fmt, f'gg_gu_dense: gate {fmt} and up {up_fmt} differ (one format decodes both)'
        self.keep += [gate, up, xq, h]
        self.segs.append(Seg(OP_GG_GU_DENSE, (nrows + rows_per_task - 1) // rows_per_task, dep, rows_per_task, gate.data_ptr(),
                             up.data_ptr(), xq.data_ptr(), None, h.data_ptr(), 0.0, nrows, ncols, GG_ACT_Q8, GG_FMT[fmt], -1, 0,
                             row_bytes))
        return len(self.segs) - 1

    def hc_avg(self, res, out, rows_per_task=1024, dep=-1):
        """out [T, D] = the mean over the hc streams of res [T, hc, D] (llama.cpp build_hc_mean)"""
        D = out.shape[-1]; hc = res.numel() // D // self.T; N = self.T * D; self.keep += [res, out]
        self.segs.append(Seg(OP_HC_AVG, (N + rows_per_task - 1) // rows_per_task, dep, rows_per_task, None, None,
                             res.data_ptr(), None, out.data_ptr(), 0.0, N, hc, 1, 0, -1, D, 0))
        return len(self.segs) - 1

    # ---- QSA indexer ops (kernels/ops_qsa.h). Buffers per QSA layer: IDXRAW uint8 [rows][136] (q8_0 raw keys, rows =
    # the KV positions), IDXPOOL uint8 [(rows + 3) / 4][136] (q8_0 pooled keys), SCORE fp32 [T][>= pool rows], SEL int32
    # [T][QSA_SELW]. Positions come from the pass's position word (pos: the same int32 the KV ops use, so k3_run's prologue
    # guard covers them with one word); the device clamps every position-indexed access to these rows as well.
    def _qsa_module(self):
        """a QSA op on a trunk tape: the tape runs on the trunk's QSA module (the same ops plus these; its caps too)"""
        if self.module in QSA_OF: self.module = QSA_OF[self.module]; self.caps = MODULE_CAPS.get(self.module)
        if self.module not in QSA_MODULES: raise ValueError(f'k3: module {self.module} has no QSA ops ({QSA_MODULES} only)')

    @staticmethod
    def _qsa_rows(buf, what):
        assert buf.dtype == torch.uint8 and buf.is_contiguous() and buf.numel() % QSA_ROWB == 0, (what, buf.dtype, buf.numel())
        n = buf.numel() // QSA_ROWB
        assert 0 < n < 2 ** 31, (what, n)
        return n

    def idx_append(self, k_raw, raw, pool, pos, k_norm, theta_scale, eps, n_rot=64, dep=-1, pooled=None, rows=None):
        """IDXRAW[pos + t] = q8_0(k_raw[t]) for the T pass tokens, and for each t with (pos + t) % 4 == 3 the pooled key of
        pool (pos + t) / 4 -> IDXPOOL (mean of its 4 dequantized raw rows, RMSNorm * k_norm, NEOX RoPE of n_rot = 64 dims at
        the pool's first position, q8_0: llama.cpp's build_qsa_sel). k_raw fp32 [T, 128]; pooled: fp32 [T, 128] receives the
        pooled keys before quantization (rows that end a pool; tests) or None.
        rows (a T = 1 engine only): k_raw holds `rows` positions pos .. pos + rows - 1, one task each (FlashNextTP._backfill:
        the pools of positions the dense tape wrote, from their IDXRAW rows dequantized; q8_0 of a dequantized q8_0 row is
        the same bytes, so this rewrites those rows unchanged). The device clamps every position to the IDXRAW rows; the
        caller checks the span on the host"""
        self._qsa_module()
        nt = self.T if rows is None else int(rows)
        assert rows is None or (self.T == 1 and self.teams is None and 1 <= nt < 2 ** 31), (self.T, rows)
        rows, prow = self._qsa_rows(raw, 'IDXRAW'), self._qsa_rows(pool, 'IDXPOOL')
        assert k_raw.dtype == torch.float32 and k_raw.is_contiguous() and k_raw.numel() == nt * QSA_D, (k_raw.dtype, k_raw.numel())
        assert k_norm.dtype == torch.float32 and k_norm.numel() == QSA_D and n_rot == 64, (k_norm.numel(), n_rot)
        assert prow == (rows + 3) // 4, f'IDXPOOL rows {prow} != (IDXRAW rows {rows} + 3) / 4'
        assert pooled is None or (pooled.dtype == torch.float32 and pooled.numel() == nt * QSA_D)
        self._guard_pos(pos, rows)
        self.keep += [k_raw, raw, pool, pos, k_norm] + ([] if pooled is None else [pooled])
        eb = int(np.array([eps], dtype=np.float32).view(np.int32)[0])
        self.segs.append(Seg(OP_IDX_APPEND, nt, dep, 1, k_norm.data_ptr(), None if pooled is None else pooled.data_ptr(),
                             k_raw.data_ptr(), pos.data_ptr(), raw.data_ptr(), theta_scale, rows, prow, n_rot, 0, -1, 0, eb, 0,
                             pool.data_ptr()))
        return len(self.segs) - 1

    def qsa_score(self, q, pool, pos, score, w=None, min_nv=QSA_TOPK, ntask=None, dep=-1):
        """SCORE[t][j] = sum_h relu(q[t, h] . dequant(IDXPOOL[j])) * w for the pools j < (pos + t + 1) / 4 (llama.cpp's vec
        lightning indexer order, every T). q fp32 [T, 4, 128] (normed, RoPE'd); score fp32 [T, K] with K >= the pool rows.
        Nothing runs while the last row's visible pools are <= min_nv (the selection is the identity there; 0: always):
        0 <= min_nv <= QSA_TOPK, else SELECT would read stale scores for nv in (QSA_TOPK, min_nv].
        ntask: tasks of 32-pool chunks, 1 <= ntask <= ceil(pool rows / 32) (default min(64, chunks)): the kernel strides
        its chunk loop by ntask * 32 (a negative or huge ntask would index the pools out of bounds).
        The score buffer is registered with its IDXPOOL rows: a qsa_select of it must use the same pool_rows"""
        self._qsa_module()
        prow = self._qsa_rows(pool, 'IDXPOOL')
        assert q.dtype == torch.float32 and q.is_contiguous() and q.numel() == self.T * QSA_H * QSA_D, (q.dtype, q.numel())
        assert score.dtype == torch.float32 and score.is_contiguous() and score.dim() == 2 and score.shape[0] == self.T, score.shape
        K = int(score.shape[1]); assert K >= prow, f'SCORE row stride {K} < IDXPOOL rows {prow}'
        nch = (prow + 31) // 32
        if ntask is None: ntask = min(64, nch)
        if isinstance(ntask, bool) or not isinstance(ntask, (int, np.integer)) or not 1 <= ntask <= nch:
            raise ValueError(f'qsa_score: ntask {ntask!r} outside [1, {nch}] (32-pool chunks of {prow} IDXPOOL rows)')
        if isinstance(min_nv, bool) or not isinstance(min_nv, (int, np.integer)) or not 0 <= min_nv <= QSA_TOPK:
            raise ValueError(f'qsa_score: min_nv {min_nv!r} outside [0, {QSA_TOPK}] (SELECT reads every score once nv > {QSA_TOPK})')
        w = float(np.float32(1.0) / np.sqrt(np.float32(QSA_D))) if w is None else float(w)
        if not np.isfinite(w): raise ValueError(f'qsa_score: weight {w} not finite')
        self._guard_pos(pos, 4 * prow)
        self.keep += [q, pool, pos, score]
        if not hasattr(self, '_qsa_scores'): self._qsa_scores = {}
        self._qsa_scores[score.data_ptr()] = (prow, len(self.segs))   # (IDXPOOL rows, this segment's index)
        self.segs.append(Seg(OP_QSA_SCORE, ntask, dep, 1, pool.data_ptr(), None, q.data_ptr(), pos.data_ptr(), score.data_ptr(),
                             w, prow, K, 0, 0, -1, int(min_nv), 0))
        return len(self.segs) - 1

    def qsa_select(self, score, pos, sel, pool_rows, dep=-1):
        """SEL[t] = the pools pass row t attends to: [0] count, [1] tail cells (pos + t + 1) % 4, [2] nv, [3] threshold key,
        then the pool ids ascending (all nv when nv <= 512, else the top 512 by score, lowest index first among ties).
        A score buffer written by a qsa_score of this tape: pool_rows must be that SCORE's IDXPOOL rows (more would read
        score entries SCORE never writes) and the select must wait for that SCORE (dep, directly or through other segments).
        A buffer no SCORE of this tape writes (tests: scores from the host) is taken as given"""
        self._qsa_module()
        assert score.dtype == torch.float32 and score.is_contiguous() and score.dim() == 2 and score.shape[0] == self.T, score.shape
        assert sel.dtype == torch.int32 and sel.is_contiguous() and sel.numel() == self.T * QSA_SELW, (sel.dtype, sel.numel())
        K = int(score.shape[1])
        if isinstance(pool_rows, bool) or not isinstance(pool_rows, (int, np.integer)) or not 0 < pool_rows <= K:
            raise ValueError(f'qsa_select: pool_rows {pool_rows!r} outside [1, {K}] (the SCORE row stride)')
        reg = getattr(self, '_qsa_scores', {}).get(score.data_ptr())
        if reg is not None:
            if pool_rows != reg[0]:
                raise ValueError(f'qsa_select: pool_rows {pool_rows} != {reg[0]}, the IDXPOOL rows of the SCORE (segment {reg[1]}) '
                                 f'that writes this score buffer: it would read scores that SCORE never writes')
            if not self._waits_for(dep, reg[1]):
                raise ValueError(f'qsa_select: dep {dep} does not wait for the SCORE (segment {reg[1]}) that writes its scores')
        self._guard_pos(pos, 4 * pool_rows)
        self.keep += [score, pos, sel]
        self.segs.append(Seg(OP_QSA_SELECT, self.T, dep, 1, None, None, score.data_ptr(), pos.data_ptr(), sel.data_ptr(),
                             0.0, int(pool_rows), K, 0, 0, -1, 0, 0))
        return len(self.segs) - 1

    def qsa_select_par(self, score, pos, sel, pool_rows, dep=-1, slices=None):
        """qsa_select's SEL rows (bitwise the same: the same radix rule on the same exact counts, the same ascending emit)
        from five segments instead of one: ZERO (this layer's counts, no dependency), HIST1 / HIST2 / FILTER over `slices`
        slices of each row's scores (one task per row and slice), FINISH (one task per row: the last two radix passes over
        the few candidates left, then the emit; returned: give it the extra dependency qsa_select would have, Engine.also).
        slices: None = ceil(pool_rows / 2048) capped at QSA_PSEL_MAXP. The slices' id lists (LIST [T][LS]) and counts are
        one buffer per engine and slice count, shared by every layer of the tape: a later layer's HIST1 must wait for the
        previous layer's FINISH (checked: the next layer's indexer query depends on this layer's attention anyway)"""
        self._qsa_module()
        assert score.dtype == torch.float32 and score.is_contiguous() and score.dim() == 2 and score.shape[0] == self.T, score.shape
        assert sel.dtype == torch.int32 and sel.is_contiguous() and sel.numel() == self.T * QSA_SELW, (sel.dtype, sel.numel())
        K = int(score.shape[1])
        if isinstance(pool_rows, bool) or not isinstance(pool_rows, (int, np.integer)) or not 0 < pool_rows <= K:
            raise ValueError(f'qsa_select_par: pool_rows {pool_rows!r} outside [1, {K}] (the SCORE row stride)')
        reg = getattr(self, '_qsa_scores', {}).get(score.data_ptr())
        if reg is not None:
            if pool_rows != reg[0]:
                raise ValueError(f'qsa_select_par: pool_rows {pool_rows} != {reg[0]}, the IDXPOOL rows of the SCORE (segment {reg[1]})')
            if not self._waits_for(dep, reg[1]):
                raise ValueError(f'qsa_select_par: dep {dep} does not wait for the SCORE (segment {reg[1]}) that writes its scores')
        P = min(QSA_PSEL_MAXP, -(-int(pool_rows) // 2048)) if slices is None else slices
        if isinstance(P, bool) or not isinstance(P, (int, np.integer)) or not 1 <= P <= QSA_PSEL_MAXP:
            raise ValueError(f'qsa_select_par: slices {P!r} outside [1, {QSA_PSEL_MAXP}]')
        P = int(P)
        LS = P * ((-(-int(pool_rows) // P) + 255) // 256 * 256)    # LIST row: P slices of the longest slice (nv = pool_rows)
        self._guard_pos(pos, 4 * pool_rows)
        if not hasattr(self, '_psel'): self._psel = {}
        key = (P, LS)
        if key not in self._psel:
            self._psel[key] = dict(list=torch.zeros(self.T * LS, dtype=torch.int32, device='cuda'),
                                   cnt=torch.zeros(self.T * 2 * P, dtype=torch.int32, device='cuda'), last=None)
        sh = self._psel[key]
        if sh['last'] is not None and not self._waits_for(dep, sh['last']):
            raise ValueError(f'qsa_select_par: dep {dep} does not wait for the previous FINISH (segment {sh["last"]}) that '
                             f'reads the shared slice lists')
        hist = torch.zeros(self.T * 512, dtype=torch.int32, device='cuda')
        self.keep += [score, pos, sel, sh['list'], sh['cnt'], hist]
        def seg(phase, ntask, d):
            sg = Seg(OP_QSA_PSEL, ntask, d, P, sh['list'].data_ptr(), sh['cnt'].data_ptr(), score.data_ptr(), pos.data_ptr(),
                     sel.data_ptr(), 0.0, int(pool_rows), K, 0, 0, -1, phase, LS)
            sg.aux = hist.data_ptr(); self.segs.append(sg)
            return len(self.segs) - 1
        z = seg(QSA_PSEL_ZERO, 1, -1)
        h1 = self.also(seg(QSA_PSEL_H1, self.T * P, dep), z)
        h2 = seg(QSA_PSEL_H2, self.T * P, h1)
        f = seg(QSA_PSEL_FILTER, self.T * P, h2)
        fin = seg(QSA_PSEL_FINISH, self.T, f)
        sh['last'] = fin
        return fin

    def _waits_for(self, dep, seg):
        """True when a segment depending on `dep` starts after segment `seg` finished: seg reachable from dep through the
        dep / dep2p1 links (a segment's tasks start after its dependencies finished, so the order is transitive)"""
        todo, seen = [dep], set()
        while todo:
            d = todo.pop()
            if d == seg: return True
            if d < seg or d in seen: continue   # (links only point to earlier segments: below seg it cannot be reached)
            seen.add(d); sg = self.segs[d]
            todo.append(sg.dep)
            if sg.dep2p1: todo.append(sg.dep2p1 - 1)
        return False

    def attn_sel(self, q, cache, pos, sel, out, heads, kv_heads, dim, scale, q8=False, dep=-1, max_cells=None, part=None):
        """attn_dec over the cells QSA_SELECT kept for each pass row (sel int32 [T][QSA_SELW]: its selected pools' cells
        ascending, then the tail (pos + 1) % 4 cells): list position k in place of cell k, the same arithmetic, so the
        identity selection (nv <= 512) is attn_dec bit for bit. The device clamps the count and pool ids to the row's
        visible pools (every cell <= its position). On the split modules (the QSA modules are): the split pair over the
        same list (_attn_split), the COMB's index returned"""
        self._qsa_module()
        assert sel.dtype == torch.int32 and sel.is_contiguous() and sel.numel() == self.T * QSA_SELW, (sel.dtype, sel.numel())
        if self.split_attn(): return self._attn_split(q, cache, pos, sel, out, heads, kv_heads, dim, scale, q8, dep, max_cells, part)
        assert max_cells is None and part is None, 'max_cells / part: the split attention modules only'
        assert dim <= 512, 'op_attn_sel holds at most 2 accumulators per thread'
        self._guard_pos(pos, kv_rows(cache, kv_heads * dim, q8))
        self.keep += [q, cache, pos, sel, out]
        self.segs.append(Seg(OP_ATTN_SEL, self.T * heads, dep, 1, cache.data_ptr(), sel.data_ptr(), q.data_ptr(), pos.data_ptr(),
                             out.data_ptr(), scale, self.T * heads, dim, 1, int(q8), -1, kv_heads, 0))
        return len(self.segs) - 1

    def _attn_split(self, q, cache, pos, sel, out, heads, kv_heads, dim, scale, q8, dep, max_cells, part):
        """the split attention pair (kernels/ops_attn_split.h): OP_ATTN_PART, tasks (split, row, kv head) over each pass
        row's list (sel None: the identity 0 .. pos; else the QSA selection rows) in slices of ATTN_SS cells, records
        [T][heads][NS][ATTN_RS] floats in `part` (ATTN_PACK_MODULES: tasks (split, kv head), each for every pass row:
        the same records, bitwise); then OP_ATTN_COMB (task per row and query head, waits for PART). NS =
        ceil(max_cells / ATTN_SS) splits per row: max_cells = the longest list a pass row can have (default: the cache's
        rows, or min(rows, 4 * QSA_TOPK + 3) with sel; a caller that bounds its positions lower may pass less); the device
        clamps every list to NS * ATTN_SS cells (a longer one would lose cells, never write outside `part`). part: a
        float32 buffer of at least T * heads * NS * ATTN_RS (shared by attention segments that run one after another:
        the caller's dependency chain must order them), None: allocated here. also(COMB, d) puts d on the PART"""
        assert self.teams is None, 'the split attention pair: k3_run tapes only'
        G = ATTN_G_OF.get(self.module, ATTN_G)
        if dim != ATTN_D or kv_heads < 1 or heads != G * kv_heads:
            raise ValueError(f'k3 {self.module}: attention runs only as the split pair here (head dim {ATTN_D}, {G} '
                             f'query heads per kv head); got dim {dim}, heads {heads}, kv_heads {kv_heads}')
        self._dense_kv_format(q8)
        rows = self._dense_q8_rows(cache, kv_heads * dim) if self.module in Q35_KV_Q8_ALL else kv_rows(cache, kv_heads * dim, q8)
        if self.module in Q35_KV_Q8_ALL and rows < self.T:
            raise ValueError('k3 Q8 attention: fewer physical cache rows than pass tokens')
        longest = min(rows, 4 * QSA_TOPK + 3) if sel is not None else rows
        mc = longest if max_cells is None else max_cells
        if isinstance(mc, bool) or not isinstance(mc, (int, np.integer)) or not 1 <= int(mc) <= rows:
            raise ValueError(f'attn split: max_cells {max_cells!r} outside [1, {rows}] (the cache rows)')
        SS = ATTN_SS_OF.get(self.module, ATTN_SS)
        NS = (int(mc) + SS - 1) // SS
        need = self.T * heads * NS * ATTN_RS
        assert q.dtype == torch.float32 and q.is_contiguous() and q.numel() == self.T * heads * dim, (q.dtype, q.numel())
        assert out.dtype == torch.float32 and out.is_contiguous() and out.numel() == self.T * heads * dim, (out.dtype, out.numel())
        if part is None: part = torch.zeros(need, dtype=torch.float32, device=q.device)
        assert part.dtype == torch.float32 and part.is_contiguous() and part.numel() >= need, \
            f'attn split: the record buffer holds {part.numel()} floats < {need} (T {self.T} x {heads} heads x {NS} splits x {ATTN_RS})'
        packed = self.module in ATTN_PACK_MODULES
        if packed and (sel is not None or q8 or self.T > ATTN_PACK_T):
            raise ValueError(f'attn split on {self.module} (the packed PART): the identity list, f16 cache, T <= {ATTN_PACK_T} '
                             f'(sel {sel is not None}, q8 {bool(q8)}, T {self.T})')
        if self.module in Q35_KV_Q8_ALL:
            if sel is not None: raise ValueError('k3 Q8 dense attention: identity list only')
            from ..device.bufcheck import LaunchCheck
            LaunchCheck('k3 Q8 KV', align=4)(self.sync.device, 'attention',
                dict(q=(q, torch.float32, self.T * heads * dim, 16),
                     cache=(cache, torch.uint8, rows * kv_pos_bytes(kv_heads * dim, True), 2),
                     pos=(pos, torch.int32, 1), out=(out, torch.float32, self.T * heads * dim),
                     part=(part, torch.float32, need)), ('out', 'part'))
        self._guard_pos(pos, rows)   # (the guard bounds the rows it reads: every list cell <= pos)
        self.keep += [q, cache, pos, out, part] + ([] if sel is None else [sel])
        sp = None if sel is None else sel.data_ptr()
        self.segs.append(Seg(OP_ATTN_PART, NS * (1 if packed else self.T) * kv_heads, dep, 1, cache.data_ptr(), sp, q.data_ptr(), pos.data_ptr(),
                             part.data_ptr(), scale, self.T * heads, dim, 1, int(bool(q8)), -1, kv_heads, NS))
        pi = len(self.segs) - 1
        self.segs.append(Seg(OP_ATTN_COMB, self.T * heads, pi, 1, None, sp, part.data_ptr(), pos.data_ptr(), out.data_ptr(),
                             0.0, self.T * heads, dim, 1, int(bool(q8)), -1, kv_heads, NS))
        if not hasattr(self, '_split_part'): self._split_part = {}
        self._split_part[pi + 1] = pi
        return pi + 1

    def also(self, seg, dep2):
        """segment seg also waits for segment dep2 (k3_run: up to two dependencies per segment); returns seg. seg = a split
        attention pair's COMB: the PART gets it (it reads the inputs; the COMB waits for the PART)"""
        tgt = getattr(self, '_split_part', {}).get(seg, seg)
        assert 0 <= dep2 < tgt, (dep2, tgt)
        assert tgt == seg or self.segs[tgt].dep2p1 == 0, f'also: the split PART {tgt} waits for {self.segs[tgt].dep2p1 - 1} already'
        self.segs[tgt].dep2p1 = dep2 + 1
        return seg

    def split(self, cuts, order=None):
        """this built tape as consecutive launches: cuts = increasing positions (0 < c < len(segs)) in `order` (a permutation
        of the segment indices, each segment after every one it depends on; None: the tape's own order) where a launch ends
        and the next begins, so launch j runs segments order[b_j:b_j+1], on an Engine of its own (the same
        module, grid, bound, pass parameters, device bound guard and Q8 error word; its own sync block, a row of one
        tensor, which its last workgroup resets as k3_run does). Run one after another on one stream they are this tape:
        a dependency inside a launch is renumbered to its index there, one on an earlier launch becomes none (stream
        order: that launch finished before this one started), so every task reads the same inputs and the launches give
        this tape's bits (tests/engine/test_q35m_slices.py). A caller may run a launch of its own in place of one of them
        (Moe35Own: its decode attention kernel in place of the split pair's two segments). The cost is the launch
        boundaries: each launch's last task ends before the next launch's first starts, where one launch lets idle
        workgroups claim and prefetch the next segments while a slow one finishes.
        Returns (launches, block): block int32 [launches, SYNC_WORDS + 8] holds their sync blocks, one row each (the
        8 words past a row's Sync are free for the caller: zeroed with the row), so one copy reads every launch's
        status words; each launch's .base is its first position in `order`, its .orig the tape indices of its segments
        (Moe35Own moves each attention block's prefetch segment, which writes nothing, behind its split pair: a launch
        cannot end before its prefetch tasks have streamed their weights)."""
        assert self.teams is None and hasattr(self, 'tape'), 'split: a built k3_run tape'
        n = len(self.segs); b = [0] + [int(c) for c in cuts] + [n]
        if any(not b[i] < b[i + 1] for i in range(len(b) - 1)): raise ValueError(f'split: cuts {list(cuts)} must increase inside (0, {n})')
        order = list(range(n)) if order is None else [int(i) for i in order]
        if sorted(order) != list(range(n)): raise ValueError('split: order must be a permutation of the segment indices')
        at = {o: k for k, o in enumerate(order)}
        for k, o in enumerate(order):
            sg = self.segs[o]
            for d in (sg.dep, sg.dep2p1 - 1):
                if d >= 0 and at[d] >= k: raise ValueError(f'split: order puts segment {o} before its dependency {d}')
        q8 = self.kv_error is not None
        block = torch.zeros(len(b) - 1, SYNC_WORDS + 8, dtype=torch.int32, device=self.sync.device)
        out = []
        for j in range(len(b) - 1):
            lo, hi = b[j], b[j + 1]
            e = Engine(grid=self.grid, limit_us=self.limit_us, module=self.module, T=self.T, sync=block[j])
            assert e.module == self.module, (e.module, self.module)
            e.params, e.keep, e.base, e.orig = self.params, self.keep, lo, order[lo:hi]
            if q8: e.kv_error = self.kv_error   # (one sticky word per pass: the appends' Seg.gs names it, build checks it)
            e.guard_caps, e.guard_commit, e.guard_T, e.guard_launch = dict(self.guard_caps), self.guard_commit, self.guard_T, self.guard_launch
            e.team_fixed = {at[i] - lo for i in self.team_fixed if lo <= at[i] < hi}
            for i in order[lo:hi]:
                sg = Seg.from_buffer_copy(self.segs[i])
                d, d2 = (at[sg.dep] if sg.dep >= 0 else -1), (at[sg.dep2p1 - 1] if sg.dep2p1 > 0 else -1)
                sg.dep = d - lo if d >= lo else -1
                sg.dep2p1 = d2 - lo + 1 if d2 >= lo else 0
                e.segs.append(sg)
            e.build()
            out.append(e)
        return out, block

    def nop(self, ntask, work, dep=-1, team=-1):
        sink = torch.zeros(1, device='cuda'); self.keep.append(sink)
        self.segs.append(Seg(OP_NOP, ntask, dep, 0, None, None, None, None, sink.data_ptr(), 0.0, 0, 0, 0, work, team, 0, 0))
        return len(self.segs) - 1

    # ---- HGRN-Bit ops (kernels/ops_hgrn_bit.h, module 'dec_hgrn_bit', engine/hgrn_bit.py) ----
    def hgrn_emb(self, emb_bf16, tok_ptr, x_out, vocab, D, dep=-1):
        """OP_HGRN_EMB: copy BF16 embedding row emb_bf16[*tok_ptr] into FP32 x_out[0..D-1]"""
        vocab, D = int(vocab), int(D)
        assert emb_bf16.dtype in (torch.bfloat16, torch.uint16) and emb_bf16.is_contiguous() and emb_bf16.numel() >= vocab * D
        assert tok_ptr.dtype == torch.int32 and tok_ptr.is_contiguous() and tok_ptr.numel() >= 1
        assert x_out.dtype == torch.float32 and x_out.is_contiguous() and x_out.numel() >= D
        self.keep += [emb_bf16, tok_ptr, x_out]
        self.segs.append(Seg(OP_HGRN_EMB, 1, dep, 1, emb_bf16.data_ptr(), None, tok_ptr.data_ptr(), None,
                             x_out.data_ptr(), 0.0, vocab, D, 1, 0, -1, 0, 0))
        return len(self.segs) - 1

    def hgrn_add_rms(self, x_res, norm_w, h_out, eps, delta=None, dep=-1):
        """OP_HGRN_ADD_RMS: optional x_res += delta in place, then h_out = rms_norm(x_res, eps) * norm_w"""
        K = int(x_res.numel())
        assert x_res.dtype == norm_w.dtype == h_out.dtype == torch.float32
        assert x_res.is_contiguous() and norm_w.is_contiguous() and h_out.is_contiguous()
        assert norm_w.numel() == K and h_out.numel() >= K
        if delta is not None:
            assert delta.dtype == torch.float32 and delta.is_contiguous() and delta.numel() >= K
        self.keep += [x_res, norm_w, h_out] + ([] if delta is None else [delta])
        self.segs.append(Seg(OP_HGRN_ADD_RMS, 1, dep, 1, x_res.data_ptr(), norm_w.data_ptr(),
                             None if delta is None else delta.data_ptr(), None, h_out.data_ptr(),
                             float(eps), 1, K, 1, 0, -1, 0, 0))
        return len(self.segs) - 1

    def bit_quant(self, in_vec, norm_w, qa_out, meta_out, eps, dep=-1):
        """OP_BIT_QUANT: v = rms_norm(in_vec, eps) * norm_w -> int8 absmax quant qa_out + HgrnActMeta {act_scale, sum_qa}"""
        K = int(in_vec.numel())
        assert in_vec.dtype == norm_w.dtype == torch.float32 and in_vec.is_contiguous() and norm_w.is_contiguous()
        assert norm_w.numel() == K
        assert qa_out.dtype == torch.int8 and qa_out.is_contiguous() and qa_out.numel() >= K and qa_out.data_ptr() % 16 == 0
        assert meta_out.is_contiguous() and meta_out.numel() * meta_out.element_size() >= 8 and meta_out.data_ptr() % 4 == 0
        self.keep += [in_vec, norm_w, qa_out, meta_out]
        self.segs.append(Seg(OP_BIT_QUANT, 1, dep, 1, None, norm_w.data_ptr(), in_vec.data_ptr(), None,
                             qa_out.data_ptr(), float(eps), 1, K, 0, 0, -1, 0, 0, 0, meta_out.data_ptr()))
        return len(self.segs) - 1

    def bit_mv(self, w_packed, alpha, N, K, qa_in, meta_in, out_f32, rows_per_task=16, dep=-1, ntask=None):
        """OP_BIT_MV: packed 2-bit ternary matrix w_packed [N, K//16] (repack_ternary) x int8 qa_in [K] -> fp32 out_f32 [N].
        If ntask is given (and N % 8 == 0), uses 1-round balanced 8-row-stripe grid partition (sg.work = 1)."""
        N, K, rows_per_task = int(N), int(K), int(rows_per_task)
        assert N > 0 and K > 0 and K % 16 == 0
        assert w_packed.is_contiguous() and w_packed.numel() * w_packed.element_size() >= N * (K // 16) * 4 and w_packed.data_ptr() % 4 == 0
        assert qa_in.dtype == torch.int8 and qa_in.is_contiguous() and qa_in.numel() >= K and qa_in.data_ptr() % 16 == 0
        assert meta_in.is_contiguous() and meta_in.numel() * meta_in.element_size() >= 8 and meta_in.data_ptr() % 4 == 0
        assert out_f32.dtype == torch.float32 and out_f32.is_contiguous() and out_f32.numel() >= N
        self.keep += [w_packed, qa_in, meta_in, out_f32]
        if ntask is not None:
            ntask = int(ntask)
            assert N % 8 == 0 and 1 <= ntask <= N // 8, f'bit_mv balanced: N={N}, ntask={ntask}'
            s8 = N // 8
            base = (s8 // ntask) * 8
            rem = s8 % ntask
            self.segs.append(Seg(OP_BIT_MV, ntask, dep, base,
                                 w_packed.data_ptr(), None, qa_in.data_ptr(), None, out_f32.data_ptr(),
                                 float(alpha), N, K, 1, 1, -1, 0, rem, 0, meta_in.data_ptr()))
        else:
            assert (1 <= rows_per_task <= 4) or (rows_per_task >= 8 and rows_per_task % 8 == 0)
            self.segs.append(Seg(OP_BIT_MV, (N + rows_per_task - 1) // rows_per_task, dep, rows_per_task,
                                 w_packed.data_ptr(), None, qa_in.data_ptr(), None, out_f32.data_ptr(),
                                 float(alpha), N, K, 1, 0, -1, 0, 0, 0, meta_in.data_ptr()))
        return len(self.segs) - 1

    def bit_mv3(self, branches, D_branch, K, rows_per_task=16, dep=-1, tasks_per_branch=None):
        """OP_BIT_MV3: fused 3-branch (i/f/g) 2-bit ternary matvec in one segment.
        branches: sequence of 3 tuples (w_packed, alpha, qa_in, meta_in, out_f32).
        If tasks_per_branch is given (and D_branch % 8 == 0), uses 1-round balanced 8-row-stripe partition (sg.work = 1)."""
        D_branch, K, rows_per_task = int(D_branch), int(K), int(rows_per_task)
        assert len(branches) == 3 and D_branch > 0 and K > 0 and K % 16 == 0
        raw = bytearray()
        for w_packed, alpha, qa_in, meta_in, out_f32 in branches:
            assert w_packed.is_contiguous() and w_packed.numel() * w_packed.element_size() >= D_branch * (K // 16) * 4 and w_packed.data_ptr() % 4 == 0
            assert qa_in.dtype == torch.int8 and qa_in.is_contiguous() and qa_in.numel() >= K and qa_in.data_ptr() % 16 == 0
            assert meta_in.is_contiguous() and meta_in.numel() * meta_in.element_size() >= 8 and meta_in.data_ptr() % 4 == 0
            assert out_f32.dtype == torch.float32 and out_f32.is_contiguous() and out_f32.numel() >= D_branch
            self.keep += [w_packed, qa_in, meta_in, out_f32]
            raw += struct.pack('<QQQQfI', w_packed.data_ptr(), qa_in.data_ptr(), meta_in.data_ptr(),
                               out_f32.data_ptr(), float(alpha), 0)
        desc = torch.frombuffer(raw, dtype=torch.uint8).cuda()
        self.keep.append(desc)
        N_tot = 3 * D_branch
        if tasks_per_branch is not None:
            tpb = int(tasks_per_branch)
            assert D_branch % 8 == 0 and 1 <= tpb <= D_branch // 8
            s8 = D_branch // 8
            base = (s8 // tpb) * 8
            rem = s8 % tpb
            assert tpb < 32768 and rem < 65536, f'bit_mv3 balanced: tpb={tpb} rem={rem} overflow c_int pad2'
            self.segs.append(Seg(OP_BIT_MV3, 3 * tpb, dep, base,
                                 None, None, None, None, None, 0.0, N_tot, K, 1, 1, -1, D_branch, (tpb << 16) | rem, 0, desc.data_ptr()))
        else:
            assert (1 <= rows_per_task <= 4) or (rows_per_task >= 8 and rows_per_task % 8 == 0)
            assert D_branch % rows_per_task == 0, f'bit_mv3: D_branch={D_branch} must be divisible by rows_per_task={rows_per_task}'
            self.segs.append(Seg(OP_BIT_MV3, N_tot // rows_per_task, dep, rows_per_task,
                                 None, None, None, None, None, 0.0, N_tot, K, 1, 0, -1, D_branch, 0, 0, desc.data_ptr()))
        return len(self.segs) - 1

    def hgrn_add_rms_quant(self, x_res, norm_w1, norm_w2, qa_out, meta_out, eps, delta=None, dep=-1):
        """OP_HGRN_ADD_RMS_QUANT: fused optional x_res += delta, h = rms(x_res)*norm_w1, v = rms(h)*norm_w2 -> int8 qa + meta."""
        K = int(x_res.numel())
        assert x_res.dtype == norm_w1.dtype == norm_w2.dtype == torch.float32
        assert x_res.is_contiguous() and norm_w1.is_contiguous() and norm_w2.is_contiguous()
        assert norm_w1.numel() == K and norm_w2.numel() == K
        assert qa_out.dtype == torch.int8 and qa_out.is_contiguous() and qa_out.numel() >= K and qa_out.data_ptr() % 16 == 0
        assert meta_out.is_contiguous() and meta_out.numel() * meta_out.element_size() >= 8 and meta_out.data_ptr() % 4 == 0
        if delta is not None:
            assert delta.dtype == torch.float32 and delta.is_contiguous() and delta.numel() >= K
        self.keep += [x_res, norm_w1, norm_w2, qa_out, meta_out] + ([] if delta is None else [delta])
        self.segs.append(Seg(OP_HGRN_ADD_RMS_QUANT, 1, dep, 1, x_res.data_ptr(), norm_w1.data_ptr(),
                             None if delta is None else delta.data_ptr(), norm_w2.data_ptr(), qa_out.data_ptr(),
                             float(eps), 1, K, 0, 0, -1, 0, 0, 0, meta_out.data_ptr()))
        return len(self.segs) - 1

    def hgrn_add_rms_quant3(self, x_res, attn_norm_w, norm_ws, qa_outs, meta_outs, eps, delta=None, dep=-1):
        """OP_HGRN_ADD_RMS_QUANT3: fused optional x_res += delta, h = rms(x_res)*attn_norm_w, + 3 BitLinear quants (i/f/g)."""
        K = int(x_res.numel())
        assert x_res.dtype == attn_norm_w.dtype == torch.float32 and x_res.is_contiguous() and attn_norm_w.is_contiguous()
        assert attn_norm_w.numel() == K and len(norm_ws) == len(qa_outs) == len(meta_outs) == 3
        if delta is not None:
            assert delta.dtype == torch.float32 and delta.is_contiguous() and delta.numel() >= K
        ptrs = []
        for nw in norm_ws:
            assert nw.dtype == torch.float32 and nw.is_contiguous() and nw.numel() == K
            ptrs.append(nw.data_ptr())
        for qa in qa_outs:
            assert qa.dtype == torch.int8 and qa.is_contiguous() and qa.numel() >= K and qa.data_ptr() % 16 == 0
            ptrs.append(qa.data_ptr())
        for mt in meta_outs:
            assert mt.is_contiguous() and mt.numel() * mt.element_size() >= 8 and mt.data_ptr() % 4 == 0
            ptrs.append(mt.data_ptr())
        desc = torch.frombuffer(bytearray(struct.pack('<9Q', *ptrs)), dtype=torch.uint8).cuda()
        self.keep += [x_res, attn_norm_w, desc] + list(norm_ws) + list(qa_outs) + list(meta_outs) + ([] if delta is None else [delta])
        self.segs.append(Seg(OP_HGRN_ADD_RMS_QUANT3, 1, dep, 1, x_res.data_ptr(), attn_norm_w.data_ptr(),
                             None if delta is None else delta.data_ptr(), None, None,
                             float(eps), 1, K, 0, 0, -1, 0, 0, 0, desc.data_ptr()))
        return len(self.segs) - 1

    def hgrn_recurr_quant(self, i_in, f_in, g_in, lb_in, h_cur, h_next, g_norm_w, o_norm_w,
                          qa_out, meta_out, params, eps, dep=-1):
        """OP_HGRN_RECURR_QUANT: fused HGRN_STEP (lazy commit) + HGRN_GNORM (rms(g)*g_norm * silu(h_next)) + BIT_QUANT(o_proj)."""
        K = int(i_in.numel())
        for t in (i_in, f_in, g_in, h_cur, h_next, g_norm_w, o_norm_w):
            assert t.dtype == torch.float32 and t.is_contiguous() and t.numel() >= K
        if lb_in is not None:
            assert lb_in.dtype == torch.float32 and lb_in.is_contiguous() and lb_in.numel() >= K
        assert qa_out.dtype == torch.int8 and qa_out.is_contiguous() and qa_out.numel() >= K and qa_out.data_ptr() % 16 == 0
        assert meta_out.is_contiguous() and meta_out.numel() * meta_out.element_size() >= 8 and meta_out.data_ptr() % 4 == 0
        assert params.dtype == torch.int32 and params.is_contiguous() and params.numel() >= 2
        self._guard_replay()
        ptrs = [
            i_in.data_ptr(), f_in.data_ptr(), g_in.data_ptr(), 0 if lb_in is None else lb_in.data_ptr(),
            h_cur.data_ptr(), h_next.data_ptr(), g_norm_w.data_ptr(), o_norm_w.data_ptr(),
            qa_out.data_ptr(), meta_out.data_ptr(), params.data_ptr(),
        ]
        desc = torch.frombuffer(bytearray(struct.pack('<11Q', *ptrs)), dtype=torch.uint8).cuda()
        self.keep += [i_in, f_in, g_in, h_cur, h_next, g_norm_w, o_norm_w, qa_out, meta_out, params, desc]
        if lb_in is not None:
            self.keep.append(lb_in)
        self.segs.append(Seg(OP_HGRN_RECURR_QUANT, 1, dep, 1, None, None, None, None, None,
                             float(eps), 1, K, 0, 0, -1, 0, 0, 0, desc.data_ptr()))
        return len(self.segs) - 1

    def hgrn_swiglu_quant(self, gate_up, down_norm_w, qa_out, meta_out, eps, dep=-1):
        """OP_HGRN_SWIGLU_QUANT: fused sw = silu(gate_up[:K])*gate_up[K:] + rms(sw)*down_norm_w -> int8 qa + meta."""
        K = int(down_norm_w.numel())
        assert gate_up.dtype == down_norm_w.dtype == torch.float32 and gate_up.is_contiguous() and down_norm_w.is_contiguous()
        assert gate_up.numel() >= 2 * K
        assert qa_out.dtype == torch.int8 and qa_out.is_contiguous() and qa_out.numel() >= K and qa_out.data_ptr() % 16 == 0
        assert meta_out.is_contiguous() and meta_out.numel() * meta_out.element_size() >= 8 and meta_out.data_ptr() % 4 == 0
        self.keep += [gate_up, down_norm_w, qa_out, meta_out]
        self.segs.append(Seg(OP_HGRN_SWIGLU_QUANT, 1, dep, 1, None, down_norm_w.data_ptr(), gate_up.data_ptr(), None,
                             qa_out.data_ptr(), float(eps), 1, K, 0, 0, -1, 0, 0, 0, meta_out.data_ptr()))
        return len(self.segs) - 1

    def hgrn_step(self, i_in, f_in, lb_in, h_cur, h_next, params, dep=-1):
        """OP_HGRN_STEP: recurrent HGRN update with lazy commit (commit = params[1]); lb_in None for layer 0"""
        K = int(i_in.numel())
        assert i_in.dtype == f_in.dtype == h_cur.dtype == h_next.dtype == torch.float32
        assert i_in.is_contiguous() and f_in.is_contiguous() and h_cur.is_contiguous() and h_next.is_contiguous()
        assert f_in.numel() == K and h_cur.numel() >= K and h_next.numel() >= K
        if lb_in is not None:
            assert lb_in.dtype == torch.float32 and lb_in.is_contiguous() and lb_in.numel() >= K
        assert params.dtype == torch.int32 and params.is_contiguous() and params.numel() >= 2
        self._guard_replay()
        self.keep += [i_in, f_in, h_cur, h_next, params] + ([] if lb_in is None else [lb_in])
        self.segs.append(Seg(OP_HGRN_STEP, 1, dep, 1, h_cur.data_ptr(), f_in.data_ptr(), i_in.data_ptr(),
                             params.data_ptr(), h_next.data_ptr(), 0.0, 1, K, 1, 0, -1, 0, 0, 0,
                             None if lb_in is None else lb_in.data_ptr()))
        return len(self.segs) - 1

    def hgrn_gnorm(self, g_in, o_hgrn, g_norm_w, out, eps, dep=-1):
        """OP_HGRN_GNORM: out = (rms_norm(g_in, eps) * g_norm_w) * silu(o_hgrn)"""
        K = int(g_in.numel())
        assert g_in.dtype == o_hgrn.dtype == g_norm_w.dtype == out.dtype == torch.float32
        assert g_in.is_contiguous() and o_hgrn.is_contiguous() and g_norm_w.is_contiguous() and out.is_contiguous()
        assert o_hgrn.numel() >= K and g_norm_w.numel() == K and out.numel() >= K
        self.keep += [g_in, o_hgrn, g_norm_w, out]
        self.segs.append(Seg(OP_HGRN_GNORM, 1, dep, 1, o_hgrn.data_ptr(), g_norm_w.data_ptr(), g_in.data_ptr(),
                             None, out.data_ptr(), float(eps), 1, K, 1, 0, -1, 0, 0))
        return len(self.segs) - 1

    def hgrn_swiglu(self, gate_up, out, dep=-1):
        """OP_HGRN_SWIGLU: out[j] = silu(gate_up[j]) * gate_up[K + j]"""
        K = int(out.numel())
        assert gate_up.dtype == out.dtype == torch.float32 and gate_up.is_contiguous() and out.is_contiguous()
        assert gate_up.numel() >= 2 * K
        self.keep += [gate_up, out]
        self.segs.append(Seg(OP_HGRN_SWIGLU, 1, dep, 1, None, None, gate_up.data_ptr(), None,
                             out.data_ptr(), 0.0, 1, K, 1, 0, -1, 0, 0))
        return len(self.segs) - 1

    def hgrn_argmax(self, logits, out2, dep=-1):
        """OP_HGRN_ARGMAX: single-WG argmax over fp32 logits [N] -> int32[2] {float_bits(max_val), argmax_idx}."""
        N = int(logits.numel())
        assert N > 0 and logits.dtype == torch.float32 and logits.is_contiguous()
        assert out2.is_contiguous() and out2.numel() * out2.element_size() >= 8 and out2.data_ptr() % 4 == 0
        self.keep += [logits, out2]
        self.segs.append(Seg(OP_HGRN_ARGMAX, 1, dep, 1, None, None, logits.data_ptr(), None,
                             out2.data_ptr(), 0.0, N, 1, 0, 0, -1, 0, 0))
        return len(self.segs) - 1

    # ---- Muse-Glimmer-1.5-30B-INT4 ops (kernels/ops_muse_glimmer.h, dec_muse_glimmer{,_ver}) ----
    def mg_emb(self, w_packed, w_so, tok_ids, x_out, vocab, D, eps=1e-5, apply_norm=True, dep=-1, team=-1):
        """OP_MG_EMB: raw fractional_q4 g=256 embedding lookup + optional weightless RMSNorm (apply_norm=True for target,
        False for raw un-normed DFlash-2 lookup)."""
        if D % 256 != 0:
            raise ValueError(f'mg_emb: D={D} must be a multiple of 256')
        assert x_out.dtype == torch.float32 and x_out.numel() >= self.T * D
        assert tok_ids.dtype == torch.int32 and tok_ids.numel() >= self.T
        self.keep += [w_packed, w_so, tok_ids, x_out]
        self.segs.append(Seg(OP_MG_EMB, self.T, dep, 1, w_packed.data_ptr(), w_so.data_ptr(), None,
                             tok_ids.data_ptr(), x_out.data_ptr(), float(eps), int(vocab), int(D),
                             1, int(bool(apply_norm)), team, 0, 0))
        return len(self.segs) - 1

    def mg_rms_quant(self, x_res, norm_w, h_tmp, qa_out, meta_out, D, norm_eps=1e-5, centered=True,
                     delta=None, post_w=None, post_eps=1e-8, tap_out=None, tap_stride=0, tap_offset=0,
                     dep=-1, team=-1):
        """OP_MG_RMS_QUANT: optional residual add (CenteredRMSNorm(delta, post_w, post_eps)) + optional fp16 tap copy
        + RMSNorm (centered=True -> *(1+w), False -> *w for final norm) -> dynamic RTNE int8 + sum_qa[D/256]."""
        if D % 256 != 0 or D // 256 > 80:
            raise ValueError(f'mg_rms_quant: D={D} must be a multiple of 256 and <= 20480')
        if (delta is None) != (post_w is None):
            raise ValueError('mg_rms_quant: delta and post_w must both be provided or both None')
        assert x_res.dtype == torch.float32 and x_res.numel() >= self.T * D
        assert qa_out.dtype == torch.int8 and qa_out.numel() >= self.T * D
        assert meta_out.numel() * meta_out.element_size() >= self.T * MG_ACT_META_BYTES
        desc = MgRmsQuantDesc(
            x_res=x_res.data_ptr(),
            delta=0 if delta is None else delta.data_ptr(),
            post_w=0 if post_w is None else post_w.data_ptr(),
            norm_w=norm_w.data_ptr(),
            h_tmp=h_tmp.data_ptr(),
            qa_out=qa_out.data_ptr(),
            meta_out=meta_out.data_ptr(),
            tap_out=0 if tap_out is None else tap_out.data_ptr(),
            post_eps=float(post_eps),
            norm_eps=float(norm_eps),
            tap_stride=int(tap_stride),
            tap_offset=int(tap_offset),
            flags=1 if centered else 0,
            pad=0,
        )
        desc_dev = torch.frombuffer(bytearray(bytes(desc)), dtype=torch.uint8).to(device=x_res.device)
        self.keep += [x_res, norm_w, h_tmp, qa_out, meta_out, desc_dev]
        if delta is not None:
            self.keep += [delta, post_w]
        if tap_out is not None:
            self.keep.append(tap_out)
        self.segs.append(Seg(OP_MG_RMS_QUANT, self.T, dep, 1, None, None, None, None, None,
                             0.0, int(D), int(D), 1, 0, team, 0, 0, 0, desc_dev.data_ptr()))
        return len(self.segs) - 1

    def mg_fq4_mv(self, w_packed, w_so, qa, meta, out, N, K, rows_per_task=32, rs=1.0, softcap=0.0,
                  dep=-1, team=-1):
        """OP_MG_FQ4_MV: W4A8 fractional_q4 g=256 matvec (T=1) / multi-token verify (T=1..16) with optional
        output_multiplier (rs) and final_logit_softcapping (softcap > 0 -> softcap * tanh(v / softcap))."""
        if K % 256 != 0 or N < 1 or rows_per_task < 1:
            raise ValueError(f'mg_fq4_mv: invalid shape N={N}, K={K}, rows_per_task={rows_per_task}')
        assert qa.dtype == torch.int8 and qa.numel() >= self.T * K and qa.data_ptr() % 8 == 0
        assert out.dtype == torch.float32 and out.numel() >= self.T * N
        assert meta.numel() * meta.element_size() >= self.T * MG_ACT_META_BYTES
        sc_bits = int(np.array([softcap], dtype=np.float32).view(np.int32)[0])
        self.keep += [w_packed, w_so, qa, meta, out]
        self.segs.append(Seg(OP_MG_FQ4_MV, (int(N) + int(rows_per_task) - 1) // int(rows_per_task), dep,
                             int(rows_per_task), w_packed.data_ptr(), w_so.data_ptr(), qa.data_ptr(), None,
                             out.data_ptr(), float(rs), int(N), int(K), 1, 0, team, 0, sc_bits, 0, meta.data_ptr()))
        return len(self.segs) - 1

    def mg_fq4_mv16(self, w_packed, w_so, x16, out, N, K, is_bf16=False, rows_per_task=32, rs=1.0, softcap=0.0,
                    dep=-1, team=-1):
        """OP_MG_FQ4_MV16: W4A16 weight-only fractional_q4 g=256 GEMV/GEMM (FP16 or BF16 act, for #515 DFlash-2)."""
        if K % 256 != 0 or N < 1 or rows_per_task < 1:
            raise ValueError(f'mg_fq4_mv16: invalid shape N={N}, K={K}, rows_per_task={rows_per_task}')
        want_dt = torch.bfloat16 if is_bf16 else torch.float16
        assert x16.dtype == want_dt and x16.numel() >= self.T * K and x16.data_ptr() % 16 == 0
        assert out.dtype == torch.float32 and out.numel() >= self.T * N
        sc_bits = int(np.array([softcap], dtype=np.float32).view(np.int32)[0])
        self.keep += [w_packed, w_so, x16, out]
        self.segs.append(Seg(OP_MG_FQ4_MV16, (int(N) + int(rows_per_task) - 1) // int(rows_per_task), dep,
                             int(rows_per_task), w_packed.data_ptr(), w_so.data_ptr(), x16.data_ptr(), None,
                             out.data_ptr(), float(rs), int(N), int(K), 1, int(bool(is_bf16)), team, 0, sc_bits))
        return len(self.segs) - 1

    def mg_qk_rope_kv(self, qkvg, kv_cache, pos, nh, nkv, hd, qkvg_stride, qk_scale=3.87, eps=1e-5,
                      is_global=False, rope_inv_freq=None, ring_mask=4095, dep=-1, team=-1):
        """OP_MG_QK_ROPE_KV: weightless QK-norm (Q*3.87, K*1.0) + SWA (rotate_half RoPE + BF16 ring) or
        Global NoPE (no RoPE + fractional_q4 g=32 KV quant & append)."""
        if hd != 128 or nh % nkv != 0:
            raise ValueError(f'mg_qk_rope_kv: requires hd=128 and nh % nkv == 0 (got nh={nh}, nkv={nkv}, hd={hd})')
        if not is_global:
            if rope_inv_freq is None or rope_inv_freq.numel() < hd // 2:
                raise ValueError('mg_qk_rope_kv: SWA layer requires rope_inv_freq[64]')
            if (ring_mask + 1) & ring_mask != 0:
                raise ValueError(f'mg_qk_rope_kv: ring_mask={ring_mask} must be power-of-two minus 1')
        else:
            row_bytes = 2 * int(nkv) * MG_KV_HEAD_BYTES
            rows = (kv_cache.numel() * kv_cache.element_size()) // row_bytes
            self._guard_pos(pos, rows)
        eps_bits = int(np.array([eps], dtype=np.float32).view(np.int32)[0])
        self.keep += [qkvg, kv_cache, pos] + ([] if rope_inv_freq is None else [rope_inv_freq])
        self.segs.append(Seg(OP_MG_QK_ROPE_KV, self.T, dep, 1, None,
                             None if rope_inv_freq is None else rope_inv_freq.data_ptr(),
                             qkvg.data_ptr(), pos.data_ptr(), kv_cache.data_ptr(), float(qk_scale),
                             int(nh), int(hd), eps_bits, int(bool(is_global)), team, int(nkv), int(qkvg_stride),
                             0, 0 if is_global else int(ring_mask)))
        return len(self.segs) - 1

    def mg_attn_swa(self, qkvg, ring_cache, pos, attn_out, nh, nkv, hd, qkvg_stride,
                    window=2048, ring_mask=4095, scale=None, dep=-1, team=-1):
        """OP_MG_ATTN_SWA: causal sliding-window attention over BF16 ring [max(0, p - W + 1), p]."""
        if hd != 128 or nh % nkv != 0:
            raise ValueError(f'mg_attn_swa: requires hd=128 and nh % nkv == 0')
        if scale is None:
            scale = 1.0 / (float(hd) ** 0.5)
        self.keep += [qkvg, ring_cache, pos, attn_out]
        self.segs.append(Seg(OP_MG_ATTN_SWA, self.T * int(nh), dep, 1, ring_cache.data_ptr(), None,
                             qkvg.data_ptr(), pos.data_ptr(), attn_out.data_ptr(), float(scale),
                             int(nh), int(hd), int(qkvg_stride), 0, team, int(nkv), int(window),
                             0, int(ring_mask)))
        return len(self.segs) - 1

    def mg_attn_global_q4(self, qkvg, kv_cache, pos, attn_out, nh, nkv, hd, qkvg_stride,
                          scale=None, dep=-1, team=-1):
        """OP_MG_ATTN_GLOBAL_Q4: causal full attention over Global NoPE fractional_q4 g=32 KV cache [0, p]."""
        if hd != 128 or nh % nkv != 0:
            raise ValueError(f'mg_attn_global_q4: requires hd=128 and nh % nkv == 0')
        if scale is None:
            scale = 1.0 / (float(hd) ** 0.5)
        row_bytes = 2 * int(nkv) * MG_KV_HEAD_BYTES
        rows = (kv_cache.numel() * kv_cache.element_size()) // row_bytes
        self._guard_pos(pos, rows)
        self.keep += [qkvg, kv_cache, pos, attn_out]
        self.segs.append(Seg(OP_MG_ATTN_GLOBAL_Q4, self.T * int(nh), dep, 1, kv_cache.data_ptr(), None,
                             qkvg.data_ptr(), pos.data_ptr(), attn_out.data_ptr(), float(scale),
                             int(nh), int(hd), int(qkvg_stride), 0, team, int(nkv), 0))
        return len(self.segs) - 1

    def mg_gate_quant(self, attn_out, qkvg, h_tmp, qa_out, meta_out, M, qkvg_stride, gate_offset,
                      dep=-1, team=-1):
        """OP_MG_GATE_QUANT: attn_out * sigmoid(gate) -> dynamic RTNE int8 + sum_qa[M/256]."""
        if M % 256 != 0 or M // 256 > 80:
            raise ValueError(f'mg_gate_quant: M={M} must be a multiple of 256 and <= 20480')
        self.keep += [attn_out, qkvg, h_tmp, qa_out, meta_out]
        self.segs.append(Seg(OP_MG_GATE_QUANT, self.T, dep, 1, qkvg.data_ptr(), h_tmp.data_ptr(),
                             attn_out.data_ptr(), None, qa_out.data_ptr(), 0.0,
                             int(M), int(M), 1, 0, team, int(qkvg_stride), int(gate_offset),
                             0, meta_out.data_ptr()))
        return len(self.segs) - 1

    def mg_swiglu_quant(self, gu_out, h_tmp, qa_out, meta_out, ffn, dep=-1, team=-1):
        """OP_MG_SWIGLU_QUANT: silu(gate) * up -> dynamic RTNE int8 + sum_qa[ffn/256]."""
        if ffn % 256 != 0 or ffn // 256 > 80:
            raise ValueError(f'mg_swiglu_quant: ffn={ffn} must be a multiple of 256 and <= 20480')
        self.keep += [gu_out, h_tmp, qa_out, meta_out]
        self.segs.append(Seg(OP_MG_SWIGLU_QUANT, self.T, dep, 1, None, h_tmp.data_ptr(),
                             gu_out.data_ptr(), None, qa_out.data_ptr(), 0.0,
                             int(ffn), int(ffn), 1, 0, team, 0, 0, 0, meta_out.data_ptr()))
        return len(self.segs) - 1

    # ---- Muse-Glimmer-1.5-30B-INT4 official DFlash-2 drafter ops (kernels/ops_mg_dflash.h, dec_mg_dflash) ----
    def mgdf_rms_norm(self, x, w, D, eps=1e-5, out_f32=None, out_bf16=None, dep=-1, team=-1):
        """OP_MGDF_RMS_NORM: Standard Qwen3 RMSNorm (* w, NOT 1+w, eps=1e-5) -> optional fp32 and/or bf16."""
        if out_f32 is None and out_bf16 is None:
            raise ValueError('mgdf_rms_norm: at least one of out_f32 or out_bf16 must be provided')
        assert x.dtype == torch.float32 and x.numel() >= self.T * D and w.dtype == torch.float32 and w.numel() == D
        if out_f32 is not None:
            assert out_f32.dtype == torch.float32 and out_f32.numel() >= self.T * D
        if out_bf16 is not None:
            assert out_bf16.dtype == torch.bfloat16 and out_bf16.numel() >= self.T * D and out_bf16.data_ptr() % 16 == 0
        self.keep += [x, w] + ([out_f32] if out_f32 is not None else []) + ([out_bf16] if out_bf16 is not None else [])
        self.segs.append(Seg(OP_MGDF_RMS_NORM, self.T, dep, 1, w.data_ptr(),
                             None if out_bf16 is None else out_bf16.data_ptr(),
                             x.data_ptr(), None, None if out_f32 is None else out_f32.data_ptr(),
                             float(eps), int(D), int(D), 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def mgdf_bf16_mv(self, w_bf16, x, out, N, K, rows_per_task=16, dep=-1, team=-1):
        """OP_MGDF_BF16_MV: unquantized BF16 weight [N, K] x fp32 act [T, K] -> fp32 [T, N] (T = 1..16)."""
        if K % 2 != 0 or N < 1 or rows_per_task < 1:
            raise ValueError(f'mgdf_bf16_mv: invalid shape N={N}, K={K}, rows_per_task={rows_per_task}')
        assert w_bf16.dtype in (torch.bfloat16, torch.uint16, torch.int16) and w_bf16.numel() == N * K and w_bf16.data_ptr() % 4 == 0
        assert x.dtype == torch.float32 and x.numel() >= self.T * K
        assert out.dtype == torch.float32 and out.numel() >= self.T * N
        self.keep += [w_bf16, x, out]
        self.segs.append(Seg(OP_MGDF_BF16_MV, (int(N) + int(rows_per_task) - 1) // int(rows_per_task), dep,
                             int(rows_per_task), w_bf16.data_ptr(), None, x.data_ptr(), None, out.data_ptr(),
                             0.0, int(N), int(K), 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def mgdf_conv(self, h, dyn, base, out, C, side, ks, gs, res=None, out_bf16=None, dep=-1, rpt=1024, team=-1):
        """OP_MGDF_CONV: DFlash-2 dynamic depthwise short conv over h [T, C] (+ optional residual & BF16 copy)."""
        if C % gs != 0 or rpt % 256 != 0:
            raise ValueError(f'mgdf_conv: C={C} must be divisible by gs={gs} and rpt={rpt} by 256')
        assert h.dtype == torch.float32 and h.numel() == self.T * C and out.dtype == torch.float32 and out.numel() == self.T * C
        assert dyn.dtype == torch.float32 and dyn.numel() == self.T * 2 * ks * (C // gs)
        assert base.dtype == torch.float32 and base.numel() == 2 * ks * C
        if res is not None:
            assert res.dtype == torch.float32 and res.numel() == self.T * C
        if out_bf16 is not None:
            assert out_bf16.dtype == torch.bfloat16 and out_bf16.numel() == self.T * C and out_bf16.data_ptr() % 16 == 0
        self.keep += [h, dyn, base, out] + ([res] if res is not None else []) + ([out_bf16] if out_bf16 is not None else [])
        self.segs.append(Seg(OP_MGDF_CONV, (self.T * C + rpt - 1) // rpt, dep, int(rpt),
                             base.data_ptr(), dyn.data_ptr(), h.data_ptr(),
                             None if out_bf16 is None else out_bf16.data_ptr(), out.data_ptr(),
                             0.0, int(self.T * C), int(C), 1, int(ks), team, int(side), int(gs),
                             0, None if res is None else res.data_ptr()))
        return len(self.segs) - 1

    def mgdf_qk_rope_ring(self, qkv, k_norm, rope_inv_freq, pos, ring, nh, nkv, hd, qkv_stride,
                          ring_mask=4095, q_norm=None, eps=1e-5, dep=-1, team=-1):
        """OP_MGDF_QK_ROPE_RING: Standard Q/K RMSNorm (* q_norm / * k_norm) + HF rotate_half RoPE + BF16 ring append."""
        if hd != 128 or (nh > 0 and nh % nkv != 0):
            raise ValueError(f'mgdf_qk_rope_ring: requires hd=128 and nh % nkv == 0 (nh={nh}, nkv={nkv}, hd={hd})')
        if (ring_mask + 1) & ring_mask != 0:
            raise ValueError(f'mgdf_qk_rope_ring: ring_mask={ring_mask} must be power-of-two minus 1')
        if nh > 0 and (q_norm is None or q_norm.numel() != hd):
            raise ValueError('mgdf_qk_rope_ring: nh > 0 requires q_norm[128]')
        assert k_norm.dtype == torch.float32 and k_norm.numel() == hd
        assert rope_inv_freq.dtype == torch.float32 and rope_inv_freq.numel() >= hd // 2
        assert pos.dtype == torch.int32 and pos.numel() >= 1
        assert ring.dtype in (torch.bfloat16, torch.uint16, torch.int16) and ring.numel() == (ring_mask + 1) * 2 * nkv * hd
        self.keep += [qkv, k_norm, rope_inv_freq, pos, ring] + ([q_norm] if q_norm is not None else [])
        self.segs.append(Seg(OP_MGDF_QK_ROPE_RING, self.T, dep, 1,
                             None if q_norm is None else q_norm.data_ptr(), k_norm.data_ptr(),
                             qkv.data_ptr(), pos.data_ptr(), ring.data_ptr(), float(eps),
                             int(nh), int(hd), int(qkv_stride), 0, team, int(nkv), int(ring_mask),
                             0, rope_inv_freq.data_ptr()))
        return len(self.segs) - 1

    def mgdf_attn_ring(self, qkv, ring, pos, nh, nkv, hd, qkv_stride, window=2048, ring_mask=4095,
                       scale=None, out_f32=None, out_bf16=None, dep=-1, team=-1):
        """OP_MGDF_ATTN_RING: non-causal sliding-window attention [max(0, p-W+1), pos0+T-1] over BF16 ring."""
        if hd != 128 or nh % nkv != 0:
            raise ValueError(f'mgdf_attn_ring: requires hd=128 and nh % nkv == 0')
        if (ring_mask + 1) & ring_mask != 0 or (ring_mask + 1) < int(window) + self.T:
            raise ValueError(f'mgdf_attn_ring: ring {ring_mask + 1} must be power-of-two >= window({window}) + T({self.T})')
        if out_f32 is None and out_bf16 is None:
            raise ValueError('mgdf_attn_ring: at least one of out_f32 or out_bf16 must be provided')
        if scale is None:
            scale = 1.0 / (float(hd) ** 0.5)
        assert ring.dtype in (torch.bfloat16, torch.uint16, torch.int16) and ring.numel() == (ring_mask + 1) * 2 * nkv * hd
        if out_f32 is not None:
            assert out_f32.dtype == torch.float32 and out_f32.numel() >= self.T * nh * hd
        if out_bf16 is not None:
            assert out_bf16.dtype == torch.bfloat16 and out_bf16.numel() >= self.T * nh * hd and out_bf16.data_ptr() % 16 == 0
        self.keep += [qkv, ring, pos] + ([out_f32] if out_f32 is not None else []) + ([out_bf16] if out_bf16 is not None else [])
        self.segs.append(Seg(OP_MGDF_ATTN_RING, self.T * int(nh), dep, 1,
                             ring.data_ptr(), None if out_bf16 is None else out_bf16.data_ptr(),
                             qkv.data_ptr(), pos.data_ptr(), None if out_f32 is None else out_f32.data_ptr(),
                             float(scale), int(nh), int(hd), int(qkv_stride), int(ring_mask), team,
                             int(nkv), int(window)))
        return len(self.segs) - 1

    def mgdf_swiglu_bf16(self, gu_out, out_bf16, ffn, rows_per_task=1024, dep=-1, team=-1):
        """OP_MGDF_SWIGLU_BF16: to_bf16(silu(gate) * up) from fused [T, 2*ffn] fp32."""
        if ffn < 1 or rows_per_task < 256:
            raise ValueError(f'mgdf_swiglu_bf16: invalid ffn={ffn}, rows_per_task={rows_per_task}')
        N = self.T * int(ffn)
        assert gu_out.dtype == torch.float32 and gu_out.numel() >= 2 * N
        assert out_bf16.dtype == torch.bfloat16 and out_bf16.numel() >= N and out_bf16.data_ptr() % 16 == 0
        self.keep += [gu_out, out_bf16]
        self.segs.append(Seg(OP_MGDF_SWIGLU_BF16, (N + int(rows_per_task) - 1) // int(rows_per_task), dep,
                             int(rows_per_task), None, None, gu_out.data_ptr(), None, out_bf16.data_ptr(),
                             0.0, int(N), int(ffn), 1, 0, team, 0, 0))
        return len(self.segs) - 1

    def mgdf_topk_scan(self, logits, row_len, col0, ncols, row0, out, K, dep=-1, team=-1):
        """OP_MGDF_TOPK work 0: top K of columns [col0, col0+ncols) of rows row0..T-1 of logits [T, row_len]."""
        nch = (int(ncols) + MGDF_CHUNK - 1) // MGDF_CHUNK
        nr = self.T - int(row0)
        if not 1 <= int(K) <= MGDF_MAX_KC or int(ncols) < int(K):
            raise ValueError(f'mgdf_topk_scan: need 1 <= K({K}) <= {MGDF_MAX_KC} and ncols({ncols}) >= K')
        if nch * int(K) > MGDF_MERGE_MAX:
            raise ValueError(f'mgdf_topk_scan: nch*K={nch * int(K)} > MGDF_MERGE_MAX={MGDF_MERGE_MAX}')
        if int(col0) < 0 or int(col0) + int(ncols) > int(row_len) or int(row_len) >= (1 << 24):
            raise ValueError(f'mgdf_topk_scan: col span [{col0}, {col0 + ncols}) outside row_len={row_len} (< 2^24)')
        assert logits.dtype == torch.float32 and out.dtype == torch.int32 and out.numel() >= nr * nch * int(K) * 2
        self.keep += [logits, out]
        self.segs.append(Seg(OP_MGDF_TOPK, nr * nch, dep, 1, None, None,
                             logits.data_ptr() + int(col0) * 4, None, out.data_ptr(),
                             0.0, int(ncols), int(K), int(row_len), 0, team, int(nch), int(row0),
                             0, int(col0)))
        return len(self.segs) - 1, nch

    def mgdf_topk_merge(self, pairs, nrows, n, out, K, dep=-1, parts=4, team=-1):
        """OP_MGDF_TOPK work 1: merge n (key, id) int pairs per row -> top K (val, float(id)) float pairs."""
        if not 1 <= int(n) <= MGDF_MERGE_MAX or not 1 <= int(K) <= MGDF_MAX_KC or int(parts) < 1:
            raise ValueError(f'mgdf_topk_merge: n={n} (<= {MGDF_MERGE_MAX}), K={K}, parts={parts}')
        assert pairs.dtype == torch.int32 and pairs.numel() >= int(nrows) * int(n) * 2
        assert out.dtype == torch.float32 and out.numel() >= int(nrows) * int(K) * 2
        self.keep += [pairs, out]
        self.segs.append(Seg(OP_MGDF_TOPK, int(nrows) * int(parts), dep, 1, None, None,
                             pairs.data_ptr(), None, out.data_ptr(),
                             0.0, int(n), int(K), 1, 1, team, int(parts), 0))
        return len(self.segs) - 1

    def mgdf_select(self, cand, halves, sel_prev, sel_next, gate, anchor, out, rank, kc, vocab, dep=-1, team=-1):
        """OP_MGDF_SELECT: merge H candidate halves + BF16 predecessor/successor codebook walk for k = T-1 <= 15."""
        k = self.T - 1
        if not 1 <= k <= MGDF_MAX_K or not 1 <= int(kc) <= MGDF_MAX_KC or not 1 <= int(halves) <= 3:
            raise ValueError(f'mgdf_select: k={k} (1..{MGDF_MAX_K}), kc={kc} (1..{MGDF_MAX_KC}), halves={halves} (1..3)')
        if not 1 <= int(rank) <= MGDF_MAX_RANK or not 0 < int(vocab) < (1 << 24):
            raise ValueError(f'mgdf_select: rank={rank} (1..{MGDF_MAX_RANK}), vocab={vocab} (< 2^24)')
        if 2 * k * int(kc) + int(kc) + 1 > 512 or 512 + 2 * k * int(halves) * int(kc) > 2048:
            raise ValueError(f'mgdf_select: LDS overflow for k={k}, halves={halves}, kc={kc}')
        assert cand.dtype == torch.float32 and cand.numel() >= int(halves) * k * int(kc) * 2
        assert gate.dtype == torch.float32 and gate.numel() >= self.T * int(rank)
        assert anchor.dtype == torch.int32 and anchor.numel() >= 1
        assert out.dtype == torch.int32 and out.numel() >= k + 3 * k * int(kc)
        assert sel_prev.dtype in (torch.bfloat16, torch.uint16, torch.int16) and sel_prev.numel() == int(vocab) * int(rank)
        assert sel_next.dtype in (torch.bfloat16, torch.uint16, torch.int16) and sel_next.numel() == int(vocab) * int(rank)
        self.keep += [cand, sel_prev, sel_next, gate, anchor, out]
        self.segs.append(Seg(OP_MGDF_SELECT, 1, dep, 1, sel_prev.data_ptr(), sel_next.data_ptr(),
                             cand.data_ptr(), anchor.data_ptr(), out.data_ptr(), 0.0,
                             int(k), int(rank), int(vocab), 0, team, int(halves), int(kc),
                             0, gate.data_ptr()))
        return len(self.segs) - 1

    def inventory(self):
        """{(op, format): segment count} of the formatted segments"""
        inv = {}
        for sg in self.segs:
            kd = seg_kind(sg)
            if kd: inv[kd] = inv.get(kd, 0) + 1
        return inv

    def unsupported(self):
        """the tape's (op, format) pairs its module does not implement (empty for modules without a capability set)"""
        return set() if self.caps is None else set(self.inventory()) - self.caps

    def pending(self):
        """the tape's whitelisted pairs its module has no device code for yet (PENDING)"""
        return set(self.inventory()) & PENDING.get(self.module, frozenset())

    def build(self, strict=True):
        """strict: refuse (ValueError) a tape with (op, format) pairs its module does not implement; strict=False builds it
        anyway (to inspect: inventory()) and run() refuses it instead"""
        assert len(self.segs) <= MAXSEG, f'k3: {len(self.segs)} segments > MAXSEG {MAXSEG} (the sync arrays would overflow)'
        if self.module in DRAFT_MODULES:   # (only the drafter's ops are compiled into its module; trunk ops need their flags)
            for i, sg in enumerate(self.segs):
                flagged = {OP_RMS_MUL: sg.aux, OP_QK_NR: sg.aux, OP_KV_APPEND: sg.aux, OP_ATTN_DEC: sg.pad2}.get(sg.op, 1)
                if sg.op not in DRAFT_OPS or not flagged:
                    raise ValueError(f'k3: module {self.module} has no op {sg.op} (segment {i}{"" if flagged else ", unflagged"})')
        if self.module not in Q3M_TP_MODULES:   # (op 56 is compiled into the two-card qwen3moe builds only: elsewhere a no-op)
            for i, sg in enumerate(self.segs):
                if sg.op == OP_OWN_SLOT_SUM:
                    raise ValueError(f'k3: module {self.module} has no op {sg.op} (OP_OWN_SLOT_SUM, segment {i}): the two-card qwen3moe modules only')
        if self.module in Q3M_LEAN_MODULES + Q3M_TP_MODULES + Q3M_VER_MODULES + Q3M_IQ_MODULES + tuple(Q3M_RS_MODULES):   # (only the decode tape's ops are compiled into its k3_run)
            ops = Q3M_TP_OPS if self.module in Q3M_TP_MODULES else Q3M_LEAN_OPS   # (the two-card builds: + OP_XCHG, OP_OWN_SLOT_SUM)
            for i, sg in enumerate(self.segs):
                if sg.op not in ops:
                    raise ValueError(f'k3: module {self.module} has no op {sg.op} (segment {i}): the lean decode module runs '
                                     f'only {sorted(ops)}; use dec_q3m_gg for the other tape forms')
                if sg.op == OP_XCHG and sg.pad2:   # (K3_XCHG_PUSH_ONLY: the device would push and read its own slot)
                    raise ValueError(f'k3: module {self.module}: the exchange is push-only (segment {i} has pull_mode {sg.pad2})')
        if self.module in Q3M_IQ_MODULES:
            # the grids this tape's matvecs read, into the launch hook's word (kernels/ops_own.h own_iq_stage). A grid
            # tile on a tape that did not stage its grid would read whatever the local memory holds: wrong sums, no
            # fault. So the bits come from the segments themselves, here, and a tape the hook cannot serve is refused.
            bits = 0
            for sg in self.segs:
                if sg.op == OP_OWN_MV: bits |= OWN_IQ_STAGE.get(sg.work, 0)
            if bits and (not self.segs or self.segs[0].op != OP_OWN_EMB):
                raise ValueError(f'k3: module {self.module}: a tape with grid formats starts with OP_OWN_EMB (its Seg.out_f32 '
                                 f'carries the grids to stage); this one starts with op {self.segs[0].op if self.segs else None}')
            if bits & 4 and bits & 3:
                raise ValueError(f'k3: module {self.module}: IQ2_XXS and an IQ3 format on one tape (their grids share the '
                                 f"workgroup's local memory: kernels/quant_iq.h)")
            if self.segs and self.segs[0].op == OP_OWN_EMB: self.segs[0].out_f32 = bits
        if self.module in Q35T_MODULES:   # (the grids its matvecs read, as Q3M_IQ_MODULES' launch hook: kernels/ops_q35_tcap.h q35t_stage)
            bits = 0
            for sg in self.segs:
                if sg.op == OP_OWN_MV: bits |= OWN_Q35T_STAGE.get(sg.work, 0)
            if bits and (not self.segs or self.segs[0].op != OP_OWN_EMB):
                raise ValueError(f'k3: module {self.module}: a tape with grid formats starts with OP_OWN_EMB (its Seg.out_f32 '
                                 f'carries the grids to stage); this one starts with op {self.segs[0].op if self.segs else None}')
            if self.segs and self.segs[0].op == OP_OWN_EMB: self.segs[0].out_f32 = bits
        if self.module in MG_MODULES:
            if self.T > 1 and (self.module not in MG_VER_MODULES or self.T > MG_MAX_VER_T):
                raise ValueError(f'k3: module {self.module} cannot run T={self.T} (use {MG_VER_MODULES}, T <= {MG_MAX_VER_T})')
            for i, sg in enumerate(self.segs):
                if sg.op not in MG_OPS:
                    raise ValueError(f'k3: module {self.module} has no op {sg.op} (segment {i}): runs only {sorted(MG_OPS)}')
        if self.module in MGDF_MODULES:
            if not 1 <= self.T <= MG_MAX_VER_T:
                raise ValueError(f'k3: module {self.module} requires 1 <= T <= {MG_MAX_VER_T} (got T={self.T})')
            for i, sg in enumerate(self.segs):
                if sg.op not in MGDF_OPS:
                    raise ValueError(f'k3: module {self.module} has no op {sg.op} (segment {i}): runs only {sorted(MGDF_OPS)}')
        if self.module in Q35_MODULES + Q35MOE_MODULES:   # (as the lean qwen3moe module: an op outside its dispatch would run as a no-op)
            for i, sg in enumerate(self.segs):
                ops = Q35MOE_OPS if self.module in Q35MOE_MODULES else Q35TM_OPS if self.module in Q35TM_MODULES else Q35M_OPS if self.module in Q35M_MODULES else Q35DF_OPS if self.module in Q35DF_ALL else Q35S_OPS
                if self.module in Q35_KV_Q8_ALL: ops = ops | {OP_HADAMARD}
                if sg.op not in ops and not (sg.op == OP_XCHG and self.module in Q35_TP_MODULES + Q35TPV_MODULES):
                    raise ValueError(f'k3: module {self.module} has no op {sg.op} (segment {i}): it runs only {sorted(ops)}')
                if sg.op in (OP_KV_APPEND, OP_ATTN_DEC, OP_ATTN_PART, OP_ATTN_COMB):
                    want = self.module in Q35_KV_Q8_ALL
                    if sg.work != int(want):
                        raise ValueError(f'k3: module {self.module}: {"Q8" if want else "F16"} KV cache only (segment {i})')
                    if want and sg.op == OP_KV_APPEND and sg.gs != self.kv_error.data_ptr():
                        raise ValueError('k3 Q8 KV: append must retain its dedicated numerical error pointer')
        q = [i for i, sg in enumerate(self.segs) if sg.op in QSA_OPS]
        if q and (self.module not in QSA_MODULES or self.teams is not None):   # (k3_run elsewhere runs them as nops)
            raise ValueError(f'k3: module {self.module} has no QSA ops (segments {q[:8]}; k3_run in {QSA_MODULES} only)')
        sa = [i for i, sg in enumerate(self.segs) if sg.op in ATTN_SPLIT_OPS]
        if sa and (self.module not in ATTN_SPLIT_MODULES or self.teams is not None):
            raise ValueError(f'k3: module {self.module} has no split attention ops (segments {sa[:8]}; k3_run in {ATTN_SPLIT_MODULES} only)')
        da = [i for i, sg in enumerate(self.segs) if sg.op in (OP_ATTN_DEC, OP_ATTN_SEL)]
        if da and self.module in ATTN_SPLIT_MODULES:
            raise ValueError(f'k3: module {self.module} runs attention only as the split pair (segments {da[:8]} are '
                             f'OP_ATTN_DEC / OP_ATTN_SEL: no device code there; Engine.attn_dec / attn_sel emit the pair)')
        if self.module in HGRN_BIT_MODULES:
            if self.T != 1 or self.teams is not None:
                raise ValueError(f'k3: module {self.module} runs T = 1 k3_run tapes only (got T {self.T}, teams {self.teams})')
            for i, sg in enumerate(self.segs):
                if sg.op not in HGRN_BIT_OPS:
                    raise ValueError(f'k3: module {self.module} has no op {sg.op} (segment {i}): it runs only {sorted(HGRN_BIT_OPS)}')
        hb = [i for i, sg in enumerate(self.segs) if sg.op in HGRN_BIT_OP_NAMES]
        if hb and (self.module not in HGRN_BIT_MODULES or self.teams is not None):
            raise ValueError(f'k3: module {self.module} has no HGRN-Bit ops (segments {hb[:8]}; k3_run in {HGRN_BIT_MODULES} only)')
        bad, pend = self.unsupported(), self.pending()
        self.refuse = (f'k3: module {self.module} does not implement {sorted(bad)}' if bad else
                       f'k3: module {self.module} has no device code yet for {sorted(pend)}' if pend else None)
        if bad and strict: raise ValueError(self.refuse)
        if self.T > 1:
            assert self.teams is None, 'T > 1 uses the team field (k3_run only)'
            for i, sg in enumerate(self.segs):
                if i not in self.team_fixed: sg.team = self.T
        raw = bytes(b''.join(bytes(s) for s in self.segs))
        self.tape = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()
        return self

    def check_kv_error(self):
        """After waiting for this engine's launch, reject every numerical-error bit.

        Does not wait itself or clear the sticky word. Call before timeout retry,
        status clearing or consuming logits; a failed append may be partial.
        """
        if self.kv_error is not None: self.check_kv_code(int(self.kv_error[0].item()))

    def check_kv_code(self, code):
        """the error word's value already read back (with the status words, in one copy: Engine.status_words): raise
        InvalidKVEncoding when it is set"""
        if code:
            from ..errors import InvalidKVEncoding
            raise InvalidKVEncoding(f'k3 {self.module}: invalid KV encoding (error {code:#x}); cache result is unusable')

    def status_words(self):
        """the Sync slice a pass's status is read from: the STATUS_WORDS words, and on a Q8 KV engine the error word right
        after them (sync[SYNC_WORDS], contiguous), so one copy brings both"""
        return self.sync[2 * MAXSEG:2 * MAXSEG + STATUS_WORDS + (self.kv_error is not None)]

    def run(self, check=True, trace=None):
        if self.refuse: raise RuntimeError(self.refuse + ' (refusing to launch)')
        if trace is not None:
            need_bytes = self.grid * len(self.segs) * 8 * 8
            if (not isinstance(trace, torch.Tensor) or not trace.is_cuda or not trace.is_contiguous()
                    or trace.device != self.sync.device):
                raise ValueError(f'k3: trace buffer must be a contiguous CUDA tensor on {self.sync.device}')
            if trace.data_ptr() % 8 != 0:
                raise ValueError(f'k3: trace buffer must be 8-byte aligned (ptr={trace.data_ptr():#x})')
            got_bytes = trace.numel() * trace.element_size()
            if got_bytes < need_bytes:
                raise ValueError(
                    f'k3: trace buffer too small ({got_bytes} B < {need_bytes} B = '
                    f'grid {self.grid} x nseg {len(self.segs)} x 8 uint64)'
                )
        check_resident(self.module, self.grid, 'k3_run2' if self.teams is not None else 'k3_run')
        gk = (self.guard_commit, tuple((k, c) for k, (_, c) in self.guard_caps.items()))   # the guard's bounds now
        if self.teams is not None or len(self.guard_caps) > 1 or self.guard_launch:
            self._guard(torch.cuda.current_stream().cuda_stream)   # the separate guard launch first, on the launch's stream
        # k3_run's own guard (its prologue): the one position word with its cache's rows, params when the commit is replayed
        g1 = next(iter(self.guard_caps.values()), None)
        garg = (g1[0].data_ptr() if g1 else 0, self.params.data_ptr() if self.guard_commit else 0, g1[1] if g1 else 0, self.guard_T or self.T)
        if self.teams is None and trace is None:
            # the same launch as below with its argument array built once (rebuilt when any argument or the stream changes)
            from ..device.hip import hip, check as hip_check
            s = torch.cuda.current_stream().cuda_stream
            key = (torch.cuda.current_device(), s, self.tape.data_ptr(), len(self.segs), self.sync.data_ptr(), self.limit_us, self.grid, gk,
                   garg)
            lc = getattr(self, '_lc', None)
            if lc is None or lc[0] != key:
                vals = [ctypes.c_void_p(self.tape.data_ptr()), ctypes.c_int(len(self.segs)), ctypes.c_void_p(self.sync.data_ptr()),
                        ctypes.c_int(self.limit_us), ctypes.c_void_p(0), ctypes.c_void_p(garg[0]), ctypes.c_void_p(garg[1]),
                        ctypes.c_int(garg[2]), ctypes.c_int(garg[3])]
                params = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in vals])
                lc = self._lc = (key, _m(self.module).k3_run.fn, vals, params, ctypes.c_void_p(s))
            hip_check(hip().hipModuleLaunchKernel(lc[1], self.grid, 1, 1, 256, 1, 1, 0, lc[4], lc[3], None))
        elif self.teams is None:
            _m(self.module).k3_run((self.grid,), (256,), self.tape, ctypes.c_int(len(self.segs)), self.sync, ctypes.c_int(self.limit_us),
                                   ctypes.c_void_p(0 if trace is None else trace.data_ptr()), ctypes.c_void_p(garg[0]),
                                   ctypes.c_void_p(garg[1]), ctypes.c_int(garg[2]), ctypes.c_int(garg[3]))
        else:
            tb, acc = [], 0
            for n in self.teams[:-1]: acc += n; tb.append(acc)
            tb = (tb + [self.grid] * 3)[:3]
            _m(self.module).k3_run2((self.grid,), (256,), self.tape, ctypes.c_int(len(self.segs)), self.sync, ctypes.c_int(self.limit_us),
                                    *(ctypes.c_int(v) for v in tb))
        if check:
            torch.cuda.synchronize()
            st = self.status_words().tolist()      # exit, err, err_seg, err_seen, bnd, bnd_what, bnd_val, bnd_cap (+ the KV error word)
            if self.kv_error is not None: self.check_kv_code(st[STATUS_WORDS])   # (first: the paths below zero Sync)
            b = bounds_status(st)
            if b:   # the bound guard refused a position / commit: never retried (the host checks should have caught it)
                self.sync.zero_()
                raise ContextBoundsError(f'k3: the device bound guard caught an out-of-range value: {b}')
            if st[1]:
                diag = self.stall_report()
                self.sync.zero_()   # err would otherwise stay set and fail every later launch at once
                raise RuntimeError(f'k3: a wait gave up at segment {st[2]} (done count seen {st[3]}); {diag}')


def key_token(k):
    """the token of an own_argmax key (an int64 as read back from the device)"""
    return int((~int(k)) & 0xffffffff)
