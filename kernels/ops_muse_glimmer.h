// Muse-Glimmer-1.5-30B-INT4 persistent K3 decode & parallel verify ops (kernels/dec_muse_glimmer.hip).
// Clean own-code header (zero ggml includes), sharing one compact 4.5 KiB LDS buffer (MG_LDS[1152]).
//
// Op numbers 80..88 (disjoint from dec_core 0..57 and HGRNBit 60..71):
//   OP_MG_EMB            = 80   raw fractional_q4 g=256 embed lookup + optional weightless embed_norm
//   OP_MG_RMS_QUANT      = 81   optional CenteredRMSNorm residual add + optional DFlash-2 tap_buf fp16 copy
//                               + Centered/Standard RMSNorm + dynamic RTNE INT8 quant + sum_qa[K/256]
//   OP_MG_FQ4_MV         = 82   W4A8 fractional_q4 g=256 matvec (T=1) / multi-token verify (T=1..16 under K3_MG_VER)
//                               with optional output_multiplier and final_logit_softcapping
//   OP_MG_QK_ROPE_KV     = 83   weightless QK-norm (Q * 3.87, K * 1.0) + SWA (rotate_half RoPE + BF16 ring append)
//                               OR Global NoPE (no RoPE + fractional_q4 g=32 KV quantize & append)
//   OP_MG_ATTN_SWA       = 84   causal SWA attention over BF16 ring [max(0, p-W+1), p], 8-wave online softmax
//   OP_MG_ATTN_GLOBAL_Q4 = 85   causal Global NoPE attention over fractional_q4 g=32 KV [0, p], 8-wave online softmax
//   OP_MG_GATE_QUANT     = 86   attn_out * sigmoid(gate) -> dynamic RTNE INT8 + sum_qa[K/256]
//   OP_MG_SWIGLU_QUANT   = 87   silu(gate) * up -> dynamic RTNE INT8 + sum_qa[K/256]
//   OP_MG_FQ4_MV16       = 88   W4A16 fractional_q4 g=256 GEMV/GEMM (reusable by #515 DFlash-2 assistant)
#pragma once
#include <stdint.h>
#include "quant_fq4.h"

enum {
    OP_MG_EMB            = 80,
    OP_MG_RMS_QUANT      = 81,
    OP_MG_FQ4_MV         = 82,
    OP_MG_QK_ROPE_KV     = 83,
    OP_MG_ATTN_SWA       = 84,
    OP_MG_ATTN_GLOBAL_Q4 = 85,
    OP_MG_GATE_QUANT     = 86,
    OP_MG_SWIGLU_QUANT   = 87,
    OP_MG_FQ4_MV16       = 88,
};

struct MgRmsQuantDesc {
    float * x_res;          // [T, D] in/out residual stream
    const float * delta;    // [T, D] optional o_out / down_out (nullptr if no residual add)
    const float * post_w;   // [D] optional post_attention / post_feedforward layernorm weight (CenteredRMSNorm)
    const float * norm_w;   // [D] output layernorm weight (Centered or Standard per flags bit 0)
    float * h_tmp;          // [T, D] scratch fp32 buffer for normed output before RTNE INT8 quant
    int8_t * qa_out;        // [T, D] quantized RTNE INT8 output
    MgActMeta * meta_out;   // [T] per-token act_scale + sum_qa[D/256]
    _Float16 * tap_out;     // optional tap_buf base [T, n_taps, D] fp16 (nullptr if layer not tapped)
    float post_eps;         // post_norm_eps = 1e-8f
    float norm_eps;         // rms_norm_eps = 1e-5f
    int32_t tap_stride;     // n_taps * D (elements between tokens in tap_out)
    int32_t tap_offset;     // tap_idx * D (element offset of this tap within a token)
    int32_t flags;          // bit 0: 1 = CenteredRMSNorm *(1 + w), 0 = StandardRMSNorm * w (final norm)
    int32_t pad;
};
static_assert(sizeof(MgRmsQuantDesc) == 88, "MgRmsQuantDesc must be 88 bytes");

typedef __attribute__((address_space(4))) const MgRmsQuantDesc MgCRmsQuantDesc;

// Shared 4.5 KiB LDS buffer: 8 waves x 128 floats (attention merge / K-norm staging) + 128 floats (reductions).
__shared__ uint32_t MG_LDS[1152];

__device__ __forceinline__ int mg_T(const Seg & sg) {
#ifdef K3_MG_VER
    return sg.team > 1 ? sg.team : 1;
#else
    return 1;
#endif
}

__device__ __forceinline__ float mg_expf(float x) {
    x = fminf(fmaxf(x, -80.0f), 80.0f);
    const float k = rintf(x * 1.4426950408889634f);
    float r = __builtin_fmaf(k, -0.693145751953125f, x);
    r = __builtin_fmaf(k, -1.428606765330187e-6f, r);
    float p = 0.00019841270f;
    p = __builtin_fmaf(p, r, 0.0013888889f);
    p = __builtin_fmaf(p, r, 0.0083333338f);
    p = __builtin_fmaf(p, r, 0.041666668f);
    p = __builtin_fmaf(p, r, 0.16666667f);
    p = __builtin_fmaf(p, r, 0.5f);
    p = __builtin_fmaf(p, r, 1.0f);
    p = __builtin_fmaf(p, r, 1.0f);
    return __builtin_amdgcn_ldexpf(p, (int)k);
}

__device__ __forceinline__ float mg_rcp(float d) {
    float r = __builtin_amdgcn_rcpf(d);
    return __builtin_fmaf(__builtin_fmaf(-d, r, 1.0f), r, r);
}

__device__ __forceinline__ float mg_wg_sum_f32(float x, int wave, int lane) {
    x = fq4_wsum_f32(x);
    if (lane == 0) MG_LDS[wave] = __builtin_bit_cast(uint32_t, x);
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; w++) tot += __builtin_bit_cast(float, MG_LDS[w]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float mg_wg_max_f32(float x, int wave, int lane) {
    x = fq4_wmax_f32(x);
    if (lane == 0) MG_LDS[wave] = __builtin_bit_cast(uint32_t, x);
    __syncthreads();
    float mx = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; w++) mx = fmaxf(mx, __builtin_bit_cast(float, MG_LDS[w]));
    __syncthreads();
    return mx;
}

__device__ __forceinline__ int32_t mg_wg_sum_i32(int32_t x, int wave, int lane) {
    x = fq4_wsum_i32(x);
    if (lane == 0) MG_LDS[wave] = (uint32_t)x;
    __syncthreads();
    int32_t tot = 0;
#pragma unroll
    for (int w = 0; w < 8; w++) tot += (int32_t)MG_LDS[w];
    __syncthreads();
    return tot;
}

// Quantize one token's fp32 vector h_in[K] (K multiple of 256) into RTNE int8 qa_out[K] + MgActMeta.
// Computes exact int32 per-group sum_qa[g] with ONE SINGLE barrier across all G groups (down from 2*G barriers!),
// storing per-wave sums into MG_LDS[g * 8 + wave] (max 78 * 8 = 624 uint32 <= MG_LDS[1152]).
__device__ __forceinline__ void mg_quantize_token_rtne(const MgGF * h_in, float amax, int K,
                                                       MgGI8W * qa_out, MgActMeta * meta,
                                                       int tid, int wave, int lane) {
    const float scale = fq4_rtne_i8_scale(amax);
    const int G = K >> 8;
    for (int g = 0; g < G; g++) {
        const int j = (g << 8) + tid;
        const int32_t q = fq4_rtne_i8(h_in[j], scale);
        qa_out[j] = (int8_t)q;
        const int32_t ws = fq4_wsum_i32(q);
        if (lane == 0) MG_LDS[g * 8 + wave] = (uint32_t)ws;
    }
    __syncthreads();
    if (tid < G) {
        int32_t tot = 0;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += (int32_t)MG_LDS[tid * 8 + w];
        meta->sum_qa[tid] = tot;
    }
    __syncthreads();
    if (tid == 0) {
        meta->act_scale = scale;
        meta->ngroups = G;
    }
}

// ---- OP_MG_EMB (80): raw fractional_q4 g=256 embedding lookup + optional weightless embed_norm ----
// Seg.W = embed_packed (uint32 [vocab, D/8]), Seg.gs = embed_so (uint32 [vocab, D/256]),
// Seg.asum = int32 tok_ids[T], Seg.y = fp32 x_out[T, D], Seg.N = vocab, Seg.K = D,
// Seg.rs = eps (1e-5f), Seg.work = apply_embed_norm (1 = target normed, 0 = raw for #515 DFlash-2).
__device__ __forceinline__ void op_mg_emb(const Seg & sg, int tt) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int D = sg.K;
    const int G = D >> 8;
    const int K8 = D >> 3;
    int tok = ((const int32_t *)sg.asum)[tt];
    tok = min(max(tok, 0), sg.N - 1);
    const MgGU32 * wr = (const MgGU32 *)(uintptr_t)sg.W + (size_t)tok * (size_t)K8;
    const MgGU32 * sr = (const MgGU32 *)(uintptr_t)sg.gs + (size_t)tok * (size_t)G;
    MgGFW * out = (MgGFW *)(uintptr_t)sg.y + (size_t)tt * (size_t)D;

    // Thread tid decodes column (g*256 + tid): word u = tid >> 3, bit_idx = tid & 7.
    const int u = tid >> 3;
    const int bidx = tid & 7;
    const int shift = ((bidx & 3) << 3) + ((bidx >> 2) << 2);

    float ss = 0.0f;
    for (int g = 0; g < G; g++) {
        const uint32_t w = wr[(g << 5) + u];
        float sc, off;
        fq4_unpack_so(sr[g], sc, off);
        const uint32_t q = (w >> shift) & 0xFu;
        const float v = ((float)q + off) * sc;
        out[(g << 8) + tid] = v;
        ss = __builtin_fmaf(v, v, ss);
    }
    if (sg.work != 0) {
        const float rstd = rsqrtf(mg_wg_sum_f32(ss, wave, lane) / (float)D + sg.rs);
        for (int j = tid; j < D; j += 256) out[j] *= rstd;
    }
}

// ---- OP_MG_RMS_QUANT (81): optional post-norm residual add + optional tap copy + RMSNorm + RTNE INT8 quant ----
// ntask = T (1 workgroup per token tt). Seg.K = D, Seg.aux = const MgRmsQuantDesc *.
__device__ __forceinline__ void op_mg_rms_quant(const Seg & sg, int tt) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int D = sg.K;
    MgCRmsQuantDesc * desc = (MgCRmsQuantDesc *)(uintptr_t)sg.aux;

    MgGFW * x_res = (MgGFW *)(uintptr_t)desc->x_res + (size_t)tt * (size_t)D;
    const MgGF * delta = desc->delta ? ((const MgGF *)(uintptr_t)desc->delta + (size_t)tt * (size_t)D) : nullptr;
    const MgGF * post_w = (const MgGF *)(uintptr_t)desc->post_w;
    const MgGF * norm_w = (const MgGF *)(uintptr_t)desc->norm_w;
    MgGFW * h_tmp = (MgGFW *)(uintptr_t)desc->h_tmp + (size_t)tt * (size_t)D;
    MgGI8W * qa_out = (MgGI8W *)(uintptr_t)desc->qa_out + (size_t)tt * (size_t)D;
    MgActMeta * meta_out = desc->meta_out + tt;
    MgGF16W * tap_out = desc->tap_out
        ? ((MgGF16W *)(uintptr_t)desc->tap_out + (size_t)tt * (size_t)desc->tap_stride + (size_t)desc->tap_offset)
        : nullptr;

    float ss_x = 0.0f;
    if (delta != nullptr) {
        float ss_d = 0.0f;
        for (int j = tid; j < D; j += 256) {
            const float dv = delta[j];
            ss_d = __builtin_fmaf(dv, dv, ss_d);
        }
        const float rstd_d = rsqrtf(mg_wg_sum_f32(ss_d, wave, lane) / (float)D + desc->post_eps);
        for (int j = tid; j < D; j += 256) {
            const float xv = x_res[j] + (delta[j] * rstd_d) * (1.0f + post_w[j]);
            x_res[j] = xv;
            if (tap_out != nullptr) tap_out[j] = (_Float16)xv;
            ss_x = __builtin_fmaf(xv, xv, ss_x);
        }
    } else {
        for (int j = tid; j < D; j += 256) {
            const float xv = x_res[j];
            if (tap_out != nullptr) tap_out[j] = (_Float16)xv;
            ss_x = __builtin_fmaf(xv, xv, ss_x);
        }
    }

    const float rstd_x = rsqrtf(mg_wg_sum_f32(ss_x, wave, lane) / (float)D + desc->norm_eps);
    const bool centered = (desc->flags & 1) != 0;
    float amax = 0.0f;
    for (int j = tid; j < D; j += 256) {
        const float w = centered ? (1.0f + norm_w[j]) : norm_w[j];
        const float hv = (x_res[j] * rstd_x) * w;
        h_tmp[j] = hv;
        amax = fmaxf(amax, fabsf(hv));
    }
    amax = mg_wg_max_f32(amax, wave, lane);
    mg_quantize_token_rtne((const MgGF *)h_tmp, amax, D, qa_out, meta_out, tid, wave, lane);
}

// ---- OP_MG_FQ4_MV (82): W4A8 fractional_q4 g=256 matvec / multi-token verify ----
// Seg.W = repacked uint32 [N, K/8], Seg.gs = interleaved so uint32 [N, K/256],
// Seg.a = int8 qa [T, K], Seg.aux = MgActMeta [T], Seg.y = fp32 out [T, N],
// Seg.rs = output_multiplier (1.0f or 0.196116135f), Seg.pad2 = bitcast float softcap (0.0f or 20.0f).
__device__ __forceinline__ void op_mg_fq4_mv(const Seg & sg, int t) {
    t = (int)__builtin_amdgcn_readfirstlane(t);
    const int r0 = t * sg.rows_per_task;
    const int r1 = min(sg.N, r0 + sg.rows_per_task);
    const float softcap = __builtin_bit_cast(float, sg.pad2);
#ifdef K3_MG_VER
    fq4_mv_w4a8_mt((const MgGU32 *)(uintptr_t)sg.W, (const MgGU32 *)(uintptr_t)sg.gs,
                   (const MgGI2 *)(uintptr_t)sg.a, (const MgActMeta *)sg.aux,
                   (MgGFW *)(uintptr_t)sg.y, sg.N, sg.K, r0, r1, mg_T(sg), sg.rs, softcap, MG_LDS);
#else
    fq4_mv_w4a8_t1((const MgGU32 *)(uintptr_t)sg.W, (const MgGU32 *)(uintptr_t)sg.gs,
                   (const MgGI2 *)(uintptr_t)sg.a, (const MgActMeta *)sg.aux,
                   (MgGFW *)(uintptr_t)sg.y, sg.N, sg.K, r0, r1, sg.rs, softcap);
#endif
}

// ---- OP_MG_FQ4_MV16 (88): W4A16 fractional_q4 g=256 GEMV/GEMM (for #515 DFlash-2) ----
// Seg.work: 0 = FP16 activations, 1 = BF16 activations; Seg.rs = multiplier; Seg.pad2 = bitcast float softcap.
__device__ __forceinline__ void op_mg_fq4_mv16(const Seg & sg, int t) {
    t = (int)__builtin_amdgcn_readfirstlane(t);
    const int r0 = t * sg.rows_per_task;
    const int r1 = min(sg.N, r0 + sg.rows_per_task);
    const float softcap = __builtin_bit_cast(float, sg.pad2);
    fq4_mv_w4a16((const MgGU32 *)(uintptr_t)sg.W, (const MgGU32 *)(uintptr_t)sg.gs,
                 (const MgGU32x4 *)(uintptr_t)sg.a, (MgGFW *)(uintptr_t)sg.y,
                 sg.N, sg.K, r0, r1, mg_T(sg), sg.work != 0, sg.rs, softcap);
}

// ---- OP_MG_QK_ROPE_KV (83): weightless QK-norm + (SWA: rotate_half RoPE + BF16 ring | Global: FQ4 g=32 KV) ----
// ntask = T (1 workgroup per token tt).
// Seg.a = fp32 qkvg[T, pad2] (in-place Q update: [Q(nh*128) | K(nkv*128) | V(nkv*128) | gate(nh*128)])
// Seg.y = KV cache (SWA: uint16 BF16 [RING, 2*nkv*128] | Global: MgKvFq4Row [kv_rows])
// Seg.gs = fp32 rope_inv_freq[64] (SWA) or nullptr (Global)
// Seg.asum = int32 pos[1] (token tt is at p = pos[0] + tt)
// Seg.N = nh, Seg.pad1 = nkv, Seg.K = hd (128), Seg.pad2 = qkvg token stride
// Seg.rs = qk_scale_factor (3.87f), Seg.out_f32 = bitcast float eps (1e-5f)
// Seg.work = 0 (SWA) or 1 (Global NoPE), Seg.aux = (void*)(uintptr_t)ring_mask (SWA).
__device__ __forceinline__ void op_mg_qk_rope_kv(const Seg & sg, int tt) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int nh = sg.N;
    const int nkv = sg.pad1;
    const int stride = sg.pad2;
    const float qk_scale = sg.rs;
    const float eps = __builtin_bit_cast(float, sg.out_f32);
    const int p = ((const int32_t *)sg.asum)[0] + tt;
    const bool is_global = (sg.work != 0);
    const MgGF * inv_freq = (const MgGF *)(uintptr_t)sg.gs;

    MgGFW * tok_base = (MgGFW *)(uintptr_t)sg.a + (size_t)tt * (size_t)stride;
    MgGFW * q_base = tok_base;
    const MgGF * k_base = (const MgGF *)(tok_base + nh * 128);
    const MgGF * v_base = (const MgGF *)(tok_base + nh * 128 + nkv * 128);

    // Precompute cos/sin for this lane's two half-split pairs (lane, lane+64) and (lane+32, lane+96) on SWA layers.
    float c0 = 1.0f, s0 = 0.0f, c1 = 1.0f, s1 = 0.0f;
    if (!is_global) {
        const float pf = (float)p;
        sincosf(pf * inv_freq[lane], &s0, &c0);
        sincosf(pf * inv_freq[lane + 32], &s1, &c1);
    }

    // 1. Q heads: weightless RMSNorm * qk_scale (+ rotate_half RoPE on SWA layers).
    for (int h = wave; h < nh; h += 8) {
        MgGFW * qh = q_base + (size_t)h * 128;
        float q0 = qh[lane];
        float q1 = qh[lane + 64];
        float q2 = qh[lane + 32];
        float q3 = qh[lane + 96];
        const float ss = fq4_wsum_f32(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float sc = rsqrtf(ss * (1.0f / 128.0f) + eps) * qk_scale;
        q0 *= sc; q1 *= sc; q2 *= sc; q3 *= sc;
        if (!is_global) {
            const float r0 = q0 * c0 - q1 * s0;
            const float r1 = q1 * c0 + q0 * s0;
            const float r2 = q2 * c1 - q3 * s1;
            const float r3 = q3 * c1 + q2 * s1;
            q0 = r0; q1 = r1; q2 = r2; q3 = r3;
        }
        qh[lane]      = q0;
        qh[lane + 64] = q1;
        qh[lane + 32] = q2;
        qh[lane + 96] = q3;
    }

    // 2. K-norm (+ RoPE on SWA) & KV cache append.
    if (!is_global) {
        const uint32_t mask = (uint32_t)(uintptr_t)sg.aux;
        const uint32_t slot = (uint32_t)p & mask;
        const int M = nkv * 128;
        MgGU16W * dst = (MgGU16W *)(uintptr_t)sg.y + (size_t)slot * (size_t)(2 * M);
        for (int kv = wave; kv < nkv; kv += 8) {
            const MgGF * kh = k_base + (size_t)kv * 128;
            const MgGF * vh = v_base + (size_t)kv * 128;
            float k0 = kh[lane];
            float k1 = kh[lane + 64];
            float k2 = kh[lane + 32];
            float k3 = kh[lane + 96];
            const float ss = fq4_wsum_f32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float sc = rsqrtf(ss * (1.0f / 128.0f) + eps);
            k0 *= sc; k1 *= sc; k2 *= sc; k3 *= sc;
            const float r0 = k0 * c0 - k1 * s0;
            const float r1 = k1 * c0 + k0 * s0;
            const float r2 = k2 * c1 - k3 * s1;
            const float r3 = k3 * c1 + k2 * s1;
            MgGU16W * dk = dst + (size_t)kv * 128;
            MgGU16W * dv = dst + (size_t)M + (size_t)kv * 128;
            dk[lane]      = to_bf16(r0);
            dk[lane + 64] = to_bf16(r1);
            dk[lane + 32] = to_bf16(r2);
            dk[lane + 96] = to_bf16(r3);
            dv[lane]      = to_bf16(vh[lane]);
            dv[lane + 64] = to_bf16(vh[lane + 64]);
            dv[lane + 32] = to_bf16(vh[lane + 32]);
            dv[lane + 96] = to_bf16(vh[lane + 96]);
        }
    } else {
        // Global NoPE: weightless K-norm (NO RoPE) -> stage normed K in MG_LDS, then quantize K & V to FQ4 g=32.
        float * lds_k = (float *)MG_LDS;
        for (int kv = wave; kv < nkv; kv += 8) {
            const MgGF * kh = k_base + (size_t)kv * 128;
            float k0 = kh[lane];
            float k1 = kh[lane + 32];
            float k2 = kh[lane + 64];
            float k3 = kh[lane + 96];
            const float ss = fq4_wsum_f32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float sc = rsqrtf(ss * (1.0f / 128.0f) + eps);
            lds_k[kv * 128 + lane]      = k0 * sc;
            lds_k[kv * 128 + lane + 32] = k1 * sc;
            lds_k[kv * 128 + lane + 64] = k2 * sc;
            lds_k[kv * 128 + lane + 96] = k3 * sc;
        }
        __syncthreads();
        // Each row stores nkv K heads followed by nkv V heads, each MgKvFq4Head (80 bytes).
        MgKvFq4Head * row_heads = (MgKvFq4Head *)((uint8_t *)sg.y + (size_t)p * (size_t)(2 * nkv) * sizeof(MgKvFq4Head));
        const int total_groups = 2 * nkv * 4;
        for (int idx = wave; idx < total_groups; idx += 8) {
            const bool is_v = (idx >= nkv * 4);
            const int rem = is_v ? (idx - nkv * 4) : idx;
            const int kv = rem >> 2;
            const int g = rem & 3;
            const float x = is_v
                ? v_base[(size_t)kv * 128 + (g << 5) + lane]
                : lds_k[kv * 128 + (g << 5) + lane];
            MgKvFq4Head * dst_h = row_heads + (is_v ? (nkv + kv) : kv);
            fq4_kv_quant_group32(x, lane, (MgGU8W *)(uintptr_t)dst_h->packed + (g << 4), (MgGU32W *)(uintptr_t)&dst_h->so[g]);
        }
        __syncthreads();
    }
}

// ---- Shared 8-wave online softmax merge across MG_LDS for 128-dim attention ----
__device__ __forceinline__ void mg_attn_merge_8waves(float m_w, float l_w,
                                                     float a0, float a1, float a2, float a3,
                                                     MgGFW * out_h, int tid, int wave, int lane) {
    float * lm = (float *)MG_LDS;               // [0..7]: m_w, [8..15]: l_w
    float * la = (float *)(MG_LDS + 16);        // [8][128]: acc_w
    if (lane == 0) {
        lm[wave] = m_w;
        lm[8 + wave] = l_w;
    }
    la[wave * 128 + lane]      = a0;
    la[wave * 128 + lane + 32] = a1;
    la[wave * 128 + lane + 64] = a2;
    la[wave * 128 + lane + 96] = a3;
    __syncthreads();

    if (tid < 128) {
        float m_tot = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            if (lm[8 + w] > 0.0f) m_tot = fmaxf(m_tot, lm[w]);
        }
        float l_tot = 0.0f;
        float o = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            const float lw = lm[8 + w];
            if (lw > 0.0f) {
                const float c = expf(lm[w] - m_tot);
                l_tot = __builtin_fmaf(lw, c, l_tot);
                o = __builtin_fmaf(la[w * 128 + tid], c, o);
            }
        }
        out_h[tid] = o / l_tot;
    }
    __syncthreads();
}

// ---- OP_MG_ATTN_SWA (84): causal SWA over BF16 ring [max(0, p - W + 1), p], 8-wave online softmax ----
// ntask = T * nh (task = tt * nh + h).
// Seg.a = fp32 qkvg[T, out_f32] (Q at offset 0 of each token), Seg.W = uint16 BF16 ring [RING, 2*nkv*128],
// Seg.asum = int32 pos[1], Seg.y = fp32 attn_out[T, nh, 128],
// Seg.N = nh, Seg.pad1 = nkv, Seg.K = 128, Seg.pad2 = W (sliding_window),
// Seg.out_f32 = qkvg token stride, Seg.rs = 1/sqrt(128), Seg.aux = (void*)(uintptr_t)ring_mask.
__device__ __forceinline__ void op_mg_attn_swa(const Seg & sg, int task) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int nh = sg.N;
    const int nkv = sg.pad1;
    const int W = sg.pad2;
    const int q_stride = sg.out_f32;
    const int tt = task / nh;
    const int h = task - tt * nh;
    const int kv = h / (nh / nkv);
    const int p = ((const int32_t *)sg.asum)[0] + tt;
    const int lo = max(0, p - (W - 1));
    const uint32_t mask = (uint32_t)(uintptr_t)sg.aux;
    const int M = nkv * 128;

    const MgGF * qh = (const MgGF *)(uintptr_t)sg.a + (size_t)tt * (size_t)q_stride + (size_t)h * 128;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    const MgGU16 * ring = (const MgGU16 *)(uintptr_t)sg.W;
    float m_w = -INFINITY, l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int kp = lo + wave; kp <= p; kp += 8) {
        const size_t row_off = (size_t)((uint32_t)kp & mask) * (size_t)(2 * M);
        const MgGU16 * kr = ring + row_off + (size_t)kv * 128;
        const MgGU16 * vr = ring + row_off + (size_t)M + (size_t)kv * 128;
        float dot = q0 * fq4_from_bf16(kr[lane]);
        dot = __builtin_fmaf(q1, fq4_from_bf16(kr[lane + 32]), dot);
        dot = __builtin_fmaf(q2, fq4_from_bf16(kr[lane + 64]), dot);
        dot = __builtin_fmaf(q3, fq4_from_bf16(kr[lane + 96]), dot);
        const float sc = fq4_wsum_f32(dot) * sg.rs;
        const float mn = fmaxf(m_w, sc);
        const float alpha = (l_w > 0.0f) ? expf(m_w - mn) : 0.0f;
        const float prob = expf(sc - mn);
        m_w = mn;
        l_w = __builtin_fmaf(l_w, alpha, prob);
        a0 = __builtin_fmaf(a0, alpha, prob * fq4_from_bf16(vr[lane]));
        a1 = __builtin_fmaf(a1, alpha, prob * fq4_from_bf16(vr[lane + 32]));
        a2 = __builtin_fmaf(a2, alpha, prob * fq4_from_bf16(vr[lane + 64]));
        a3 = __builtin_fmaf(a3, alpha, prob * fq4_from_bf16(vr[lane + 96]));
    }

    mg_attn_merge_8waves(m_w, l_w, a0, a1, a2, a3, (MgGFW *)(uintptr_t)sg.y + (size_t)task * 128, tid, wave, lane);
}

// ---- OP_MG_ATTN_GLOBAL_Q4 (85): causal Global NoPE over fractional_q4 g=32 KV [0, p] ----
// ntask = T * nh (task = tt * nh + h).
// Seg.a = fp32 qkvg[T, out_f32], Seg.W = MgKvFq4Head [kv_rows, 2 * nkv], Seg.asum = int32 pos[1],
// Seg.y = fp32 attn_out[T, nh, 128], Seg.N = nh, Seg.pad1 = nkv, Seg.K = 128,
// Seg.out_f32 = qkvg token stride, Seg.rs = 1/sqrt(128).
__device__ __forceinline__ void op_mg_attn_global_q4(const Seg & sg, int task) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int nh = sg.N;
    const int nkv = sg.pad1;
    const int q_stride = sg.out_f32;
    const int tt = task / nh;
    const int h = task - tt * nh;
    const int kv = h / (nh / nkv);
    const int p = ((const int32_t *)sg.asum)[0] + tt;

    const MgGF * qh = (const MgGF *)(uintptr_t)sg.a + (size_t)tt * (size_t)q_stride + (size_t)h * 128;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    const uint8_t * cache = (const uint8_t *)sg.W;
    const size_t row_bytes = (size_t)(2 * nkv) * sizeof(MgKvFq4Head);
    float m_w = -INFINITY, l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int kp = wave; kp <= p; kp += 8) {
        const MgKvFq4Head * row_h = (const MgKvFq4Head *)(cache + (size_t)kp * row_bytes);
        float k0, k1, k2, k3;
        fq4_kv_dequant_lane4(row_h + kv, lane, k0, k1, k2, k3);
        float dot = q0 * k0;
        dot = __builtin_fmaf(q1, k1, dot);
        dot = __builtin_fmaf(q2, k2, dot);
        dot = __builtin_fmaf(q3, k3, dot);
        const float sc = fq4_wsum_f32(dot) * sg.rs;
        const float mn = fmaxf(m_w, sc);
        const float alpha = (l_w > 0.0f) ? expf(m_w - mn) : 0.0f;
        const float prob = expf(sc - mn);
        m_w = mn;
        l_w = __builtin_fmaf(l_w, alpha, prob);
        float v0, v1, v2, v3;
        fq4_kv_dequant_lane4(row_h + nkv + kv, lane, v0, v1, v2, v3);
        a0 = __builtin_fmaf(a0, alpha, prob * v0);
        a1 = __builtin_fmaf(a1, alpha, prob * v1);
        a2 = __builtin_fmaf(a2, alpha, prob * v2);
        a3 = __builtin_fmaf(a3, alpha, prob * v3);
    }

    mg_attn_merge_8waves(m_w, l_w, a0, a1, a2, a3, (MgGFW *)(uintptr_t)sg.y + (size_t)task * 128, tid, wave, lane);
}

// ---- OP_MG_GATE_QUANT (86): gated = attn_out * sigmoid(gate) -> RTNE INT8 + sum_qa ----
// ntask = T (1 workgroup per token tt).
// Seg.a = fp32 attn_out[T, K], Seg.W = fp32 qkvg[T, pad1] (gate starts at pad2),
// Seg.gs = fp32 h_tmp[T, K], Seg.y = int8 qa_out[T, K], Seg.aux = MgActMeta[T], Seg.K = nh * hd (4096).
__device__ __forceinline__ void op_mg_gate_quant(const Seg & sg, int tt) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int K = sg.K;
    const MgGF * attn = (const MgGF *)(uintptr_t)sg.a + (size_t)tt * (size_t)K;
    const MgGF * gate = (const MgGF *)(uintptr_t)sg.W + (size_t)tt * (size_t)sg.pad1 + (size_t)sg.pad2;
    MgGFW * h_tmp = (MgGFW *)(uintptr_t)sg.gs + (size_t)tt * (size_t)K;
    MgGI8W * qa_out = (MgGI8W *)(uintptr_t)sg.y + (size_t)tt * (size_t)K;
    MgActMeta * meta = (MgActMeta *)sg.aux + tt;

    float amax = 0.0f;
    const __attribute__((address_space(1))) float4 * a4 = (const __attribute__((address_space(1))) float4 *)(uintptr_t)attn;
    const __attribute__((address_space(1))) float4 * g4 = (const __attribute__((address_space(1))) float4 *)(uintptr_t)gate;
    __attribute__((address_space(1))) float4 * h4 = (__attribute__((address_space(1))) float4 *)(uintptr_t)h_tmp;
    const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) {
        const float4 av = a4[i];
        const float4 gv = g4[i];
        float4 ov;
        ov.x = av.x * mg_rcp(1.0f + mg_expf(-gv.x));
        ov.y = av.y * mg_rcp(1.0f + mg_expf(-gv.y));
        ov.z = av.z * mg_rcp(1.0f + mg_expf(-gv.z));
        ov.w = av.w * mg_rcp(1.0f + mg_expf(-gv.w));
        h4[i] = ov;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
    }
    amax = mg_wg_max_f32(amax, wave, lane);
    mg_quantize_token_rtne((const MgGF *)h_tmp, amax, K, qa_out, meta, tid, wave, lane);
}

// ---- OP_MG_SWIGLU_QUANT (87): swiglu = silu(gate) * up -> RTNE INT8 + sum_qa ----
// ntask = T (1 workgroup per token tt).
// Seg.a = fp32 gu_out[T, 2*K] (gate at [0..K), up at [K..2K)), Seg.gs = fp32 h_tmp[T, K],
// Seg.y = int8 qa_out[T, K], Seg.aux = MgActMeta[T], Seg.K = ffn (19968).
__device__ __forceinline__ void op_mg_swiglu_quant(const Seg & sg, int tt) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int K = sg.K;
    const MgGF * gu = (const MgGF *)(uintptr_t)sg.a + (size_t)tt * (size_t)(2 * K);
    MgGFW * h_tmp = (MgGFW *)(uintptr_t)sg.gs + (size_t)tt * (size_t)K;
    MgGI8W * qa_out = (MgGI8W *)(uintptr_t)sg.y + (size_t)tt * (size_t)K;
    MgActMeta * meta = (MgActMeta *)sg.aux + tt;

    float amax = 0.0f;
    const __attribute__((address_space(1))) float4 * g4 = (const __attribute__((address_space(1))) float4 *)(uintptr_t)gu;
    const __attribute__((address_space(1))) float4 * u4 = (const __attribute__((address_space(1))) float4 *)(uintptr_t)(gu + K);
    __attribute__((address_space(1))) float4 * h4 = (__attribute__((address_space(1))) float4 *)(uintptr_t)h_tmp;
    const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) {
        const float4 gv = g4[i];
        const float4 uv = u4[i];
        float4 ov;
        ov.x = (gv.x * mg_rcp(1.0f + mg_expf(-gv.x))) * uv.x;
        ov.y = (gv.y * mg_rcp(1.0f + mg_expf(-gv.y))) * uv.y;
        ov.z = (gv.z * mg_rcp(1.0f + mg_expf(-gv.z))) * uv.z;
        ov.w = (gv.w * mg_rcp(1.0f + mg_expf(-gv.w))) * uv.w;
        h4[i] = ov;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
    }
    amax = mg_wg_max_f32(amax, wave, lane);
    mg_quantize_token_rtne((const MgGF *)h_tmp, amax, K, qa_out, meta, tid, wave, lane);
}

// ---- K3 dispatch hooks ----

__device__ __forceinline__ void k3_extra_prefetch(const Seg &, int) {}
__device__ __forceinline__ uint32_t * k3_extra_warm(const Seg &) { return nullptr; }

__device__ __forceinline__ bool k3_extra_op(const Seg & sg, int t, bool, Sync *, int, int, uint64_t * = nullptr) {
    switch (sg.op) {
        case OP_MG_EMB:            op_mg_emb(sg, t);            return true;
        case OP_MG_RMS_QUANT:      op_mg_rms_quant(sg, t);      return true;
        case OP_MG_FQ4_MV:         op_mg_fq4_mv(sg, t);         return true;
        case OP_MG_QK_ROPE_KV:     op_mg_qk_rope_kv(sg, t);     return true;
        case OP_MG_ATTN_SWA:       op_mg_attn_swa(sg, t);       return true;
        case OP_MG_ATTN_GLOBAL_Q4: op_mg_attn_global_q4(sg, t); return true;
        case OP_MG_GATE_QUANT:     op_mg_gate_quant(sg, t);     return true;
        case OP_MG_SWIGLU_QUANT:   op_mg_swiglu_quant(sg, t);   return true;
        case OP_MG_FQ4_MV16:       op_mg_fq4_mv16(sg, t);       return true;
        default:                   return false;
    }
}
