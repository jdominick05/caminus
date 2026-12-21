// Muse-Glimmer-1.5-30B-INT4 official DFlash-2 speculative drafter persistent K3 ops
// (kernels/dec_mg_dflash.hip). Clean own-code header (zero ggml includes), reusing
// kernels/quant_fq4.h (W4A16 fractional_q4 g=256) and one 8 KiB LDS buffer (MGDF_LDS[2048]).
//
// Op numbers (disjoint from dec_core 0..57, HGRNBit 60..71, and target-only 81..87):
//   OP_MG_EMB            = 80   raw fractional_q4 g=256 embed lookup (work=0: raw un-normed for DFlash-2)
//   OP_MG_FQ4_MV16       = 88   W4A16 fractional_q4 g=256 GEMV/GEMM (T = 1..16, FP16 or BF16 act, no softcap)
//   OP_MGDF_RMS_NORM     = 90   Standard Qwen3 RMSNorm (* w, NOT 1+w, eps=1e-5) -> fp32 and/or bf16
//   OP_MGDF_BF16_MV      = 91   unquantized BF16 weight [N, K] x fp32 act [T, K] -> fp32 [T, N] (T = 1..16)
//   OP_MGDF_CONV         = 92   DFlash-2 dynamic depthwise short conv over [T, C] (+ optional residual & bf16 copy)
//   OP_MGDF_QK_ROPE_RING = 93   Standard Q/K RMSNorm (* q_norm / * k_norm) + HF rotate_half RoPE + BF16 ring append
//   OP_MGDF_ATTN_RING    = 94   non-causal sliding-window attention [max(0, p-W+1), pos0+T-1] over BF16 ring
//   OP_MGDF_SWIGLU_BF16  = 95   to_bf16(silu(gate) * up) from fused [T, 2*ffn] fp32
//   OP_MGDF_TOPK         = 96   two-phase top-K (<= 16) with total order (value desc, id asc)
//   OP_MGDF_SELECT       = 97   candidate merge + BF16 predecessor/successor codebook scoring + greedy walk (k <= 15)
#pragma once
#include <limits.h>
#include <stdint.h>
#include "quant_fq4.h"

#ifndef MGDF_NPT
#define MGDF_NPT 16   // logits per lane in OP_MGDF_TOPK scan (chunk = 256 * 16 = 4096 ids)
#endif
#define MGDF_CHUNK    (256 * MGDF_NPT)
#define MGDF_LDS_INTS 2048   // 8 KiB: supports attn merge (1040), topk merge (<=1024 pairs), select (k<=15, H<=3, KC<=16)

enum {
    OP_MG_EMB            = 80,
    OP_MG_FQ4_MV16       = 88,
    OP_MGDF_RMS_NORM     = 90,
    OP_MGDF_BF16_MV      = 91,
    OP_MGDF_CONV         = 92,
    OP_MGDF_QK_ROPE_RING = 93,
    OP_MGDF_ATTN_RING    = 94,
    OP_MGDF_SWIGLU_BF16  = 95,
    OP_MGDF_TOPK         = 96,
    OP_MGDF_SELECT       = 97,
};

__shared__ int MGDF_LDS[MGDF_LDS_INTS];

__device__ __forceinline__ int mgdf_T(const Seg & sg) {
    return sg.team > 1 ? sg.team : 1;
}

__device__ __forceinline__ float mgdf_wg_sum_f32(float x, int wave, int lane) {
    x = fq4_wsum_f32(x);
    if (lane == 0) MGDF_LDS[wave] = __builtin_bit_cast(int, x);
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; w++) tot += __builtin_bit_cast(float, MGDF_LDS[w]);
    __syncthreads();
    return tot;
}

// ---- OP_MG_EMB (80): raw fractional_q4 g=256 embedding lookup (work=0 raw un-normed for DFlash-2) ----
// Seg.W = embed_packed (uint32 [vocab, D/8]), Seg.gs = embed_so (uint32 [vocab, D/256]),
// Seg.asum = int32 tok_ids[T], Seg.y = fp32 x_out[T, D], Seg.N = vocab, Seg.K = D,
// Seg.rs = eps (1e-5f), Seg.work = apply_embed_norm (0 = raw un-normed, 1 = weightless RMSNorm).
__device__ __forceinline__ void op_mgdf_emb(const Seg & sg, int tt) {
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
        const float rstd = rsqrtf(mgdf_wg_sum_f32(ss, wave, lane) / (float)D + sg.rs);
        for (int j = tid; j < D; j += 256) out[j] *= rstd;
    }
}

// ---- OP_MG_FQ4_MV16 (88): W4A16 fractional_q4 g=256 GEMV/GEMM (FP16 or BF16 act, T = 1..16) ----
// For T >= 2 uses RDNA3 WMMA (f16_w32 for FP16 target tap_buf, bf16_w32 for BF16 assistant internal & lm_head)
// directly on repack_fq4_sudot4 weights with ZERO extra repack and ONE single weight read across all T <= 16 tokens.
// F16 (scale, offset) are applied bit-exactly per 256-col group via inline sum_x accumulation.
// Seg.work: 0 = FP16 activations, 1 = BF16 activations.
// Seg.rs = output_multiplier (1.0f), Seg.pad2 = bitcast float softcap (0.0f for DFlash-2).
typedef _Float16 mgdf_f16x2  __attribute__((ext_vector_type(2)));
typedef _Float16 mgdf_f16x16 __attribute__((ext_vector_type(16)));
typedef short    mgdf_bf16x16 __attribute__((ext_vector_type(16)));
typedef float    mgdf_f32x8  __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(1))) const uint2 MgDFGU2;
typedef __attribute__((address_space(1))) const u32x4 MgDFGU32x4;

__device__ __forceinline__ uint32_t mgdf_unpack4_bf16_lo(uint32_t w, uint32_t & p1) {
    // Low nibbles of bytes 0..3 hold consecutive cols [q0, q1, q2, q3]; bias +128.0 (0x4300) is exact in BF16.
    p1 = 0x43004300u | ((w >> 16) & 0x0000000Fu) | ((w >> 8) & 0x000F0000u);
    return 0x43004300u | (w & 0x0000000Fu) | ((w << 8) & 0x000F0000u);
}

__device__ __forceinline__ uint32_t mgdf_unpack4_bf16_hi(uint32_t w, uint32_t & p1) {
    // High nibbles of bytes 0..3 hold consecutive cols [q4, q5, q6, q7]; bias +128.0 (0x4300) is exact in BF16.
    p1 = 0x43004300u | ((w >> 20) & 0x0000000Fu) | ((w >> 12) & 0x000F0000u);
    return 0x43004300u | ((w >> 4) & 0x0000000Fu) | ((w << 4) & 0x000F0000u);
}

__device__ __forceinline__ mgdf_f16x2 mgdf_unpack2_f16_exact(uint32_t pair_bits) {
    // Subtract packed 1024.0h (0x6400) directly in FP16 -> EXACT [0.0h .. 15.0h] with zero bias error!
    const mgdf_f16x2 biased = __builtin_bit_cast(mgdf_f16x2, pair_bits);
    const mgdf_f16x2 sub1024 = {(_Float16)1024.0f, (_Float16)1024.0f};
    return biased - sub1024;
}

__device__ __forceinline__ void mgdf_unpack8_f16(uint32_t w, uint32_t * dst4) {
    const uint32_t p0 = 0x64006400u | (w & 0x0000000Fu) | ((w << 8) & 0x000F0000u);
    const uint32_t p1 = 0x64006400u | ((w >> 16) & 0x0000000Fu) | ((w >> 8) & 0x000F0000u);
    const uint32_t p2 = 0x64006400u | ((w >> 4) & 0x0000000Fu) | ((w << 4) & 0x000F0000u);
    const uint32_t p3 = 0x64006400u | ((w >> 20) & 0x0000000Fu) | ((w >> 12) & 0x000F0000u);
    dst4[0] = __builtin_bit_cast(uint32_t, mgdf_unpack2_f16_exact(p0));
    dst4[1] = __builtin_bit_cast(uint32_t, mgdf_unpack2_f16_exact(p1));
    dst4[2] = __builtin_bit_cast(uint32_t, mgdf_unpack2_f16_exact(p2));
    dst4[3] = __builtin_bit_cast(uint32_t, mgdf_unpack2_f16_exact(p3));
}

__device__ __forceinline__ void mgdf_unpack8_bf16(uint32_t w, uint32_t * dst4) {
    uint32_t p1, p3;
    dst4[0] = mgdf_unpack4_bf16_lo(w, p1);
    dst4[1] = p1;
    dst4[2] = mgdf_unpack4_bf16_hi(w, p3);
    dst4[3] = p3;
}

template <bool IS_BF16>
__device__ __forceinline__ void mgdf_fq4_mv_w4a16_wmma(const MgGU32 * W, const MgGU32 * SO,
                                                       const MgGU32x4 * xvec, MgGFW * out,
                                                       int N, int K, int r0, int r1,
                                                       int T, float rs, float softcap) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    int G = K >> 8;
    int K16 = K >> 4;
    asm volatile("" : "+s"(G), "+s"(K16));

    const MgDFGU2 * W2 = (const MgDFGU2 *)(uintptr_t)W;
    const MgDFGU32x4 * XV = (const MgDFGU32x4 *)(uintptr_t)xvec;
    const bool tok_valid = (l16 < T);
    const size_t t_base = (size_t)(tok_valid ? l16 : 0) * (size_t)(K16 << 1);
    const float bias_f = IS_BF16 ? 128.0f : 0.0f;

    for (int row_base = r0; row_base < r1; row_base += 16) {
        const int a_row = min(row_base + l16, N - 1);
        const MgDFGU2 * wr = W2 + (size_t)a_row * (size_t)K16;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int g = wave; g < G; g += 8) {
            mgdf_f32x8 dot_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int gbase = g << 4;
            const MgDFGU2 * wg = wr + gbase;
            const MgDFGU32x4 * xg = XV + t_base + (gbase << 1);
            float sum_x = 0.0f;

#pragma unroll 2
            for (int s = 0; s < 16; s++) {
                const uint2 ww = wg[s];
                uint32_t ap[8];
                if constexpr (IS_BF16) {
                    mgdf_unpack8_bf16(ww.x, ap);
                    mgdf_unpack8_bf16(ww.y, ap + 4);
                } else {
                    mgdf_unpack8_f16(ww.x, ap);
                    mgdf_unpack8_f16(ww.y, ap + 4);
                }

                uint32_t bp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                if (tok_valid) {
                    const u32x4 x0 = xg[s * 2 + 0];
                    const u32x4 x1 = xg[s * 2 + 1];
                    bp[0] = x0[0]; bp[1] = x0[1]; bp[2] = x0[2]; bp[3] = x0[3];
                    bp[4] = x1[0]; bp[5] = x1[1]; bp[6] = x1[2]; bp[7] = x1[3];
#pragma unroll
                    for (int j = 0; j < 8; j++) {
                        const uint16_t lo16 = (uint16_t)(bp[j] & 0xFFFFu);
                        const uint16_t hi16 = (uint16_t)(bp[j] >> 16);
                        if constexpr (IS_BF16) {
                            sum_x += fq4_from_bf16(lo16) + fq4_from_bf16(hi16);
                        } else {
                            sum_x += (float)__builtin_bit_cast(_Float16, lo16)
                                   + (float)__builtin_bit_cast(_Float16, hi16);
                        }
                    }
                }

                if constexpr (IS_BF16) {
                    const mgdf_bf16x16 av = __builtin_bit_cast(mgdf_bf16x16, *(const u32x4 (*)[2])ap);
                    const mgdf_bf16x16 bv = __builtin_bit_cast(mgdf_bf16x16, *(const u32x4 (*)[2])bp);
                    dot_g = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av, bv, dot_g);
                } else {
                    const mgdf_f16x16 av = __builtin_bit_cast(mgdf_f16x16, *(const u32x4 (*)[2])ap);
                    const mgdf_f16x16 bv = __builtin_bit_cast(mgdf_f16x16, *(const u32x4 (*)[2])bp);
                    dot_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(av, bv, dot_g);
                }
            }

            // Apply exact F16 (scale, offset) per 256-col group.
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int rr = min(row_base + 2 * i + hi, N - 1);
                float sc, off;
                fq4_unpack_so(SO[(size_t)rr * (size_t)G + g], sc, off);
                acc[i] = __builtin_fmaf(sc, __builtin_fmaf(off - bias_f, sum_x, dot_g[i]), acc[i]);
            }
        }

        // Single-pass 8-wave merge using all 2048 floats (8 KiB) of MGDF_LDS!
        float * lds_f = (float *)MGDF_LDS;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            lds_f[i * 256 + wave * 32 + lane] = acc[i];
        }
        __syncthreads();
        if (tok_valid) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int row = row_base + 2 * i + hi;
                if (row < r1) {
                    float tot = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; w++) tot += lds_f[i * 256 + w * 32 + lane];
                    out[(size_t)l16 * (size_t)N + row] = fq4_epilogue(tot, rs, softcap);
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void op_mgdf_fq4_mv16(const Seg & sg, int t) {
    t = (int)__builtin_amdgcn_readfirstlane(t);
    const int r0 = t * sg.rows_per_task;
    const int r1 = min(sg.N, r0 + sg.rows_per_task);
    const float softcap = __builtin_bit_cast(float, sg.pad2);
    const int T = mgdf_T(sg);
    if (T <= 1) {
        fq4_mv_w4a16((const MgGU32 *)(uintptr_t)sg.W, (const MgGU32 *)(uintptr_t)sg.gs,
                     (const MgGU32x4 *)(uintptr_t)sg.a, (MgGFW *)(uintptr_t)sg.y,
                     sg.N, sg.K, r0, r1, T, sg.work != 0, sg.rs, softcap);
    } else if (sg.work != 0) {
        mgdf_fq4_mv_w4a16_wmma<true>((const MgGU32 *)(uintptr_t)sg.W, (const MgGU32 *)(uintptr_t)sg.gs,
                                     (const MgGU32x4 *)(uintptr_t)sg.a, (MgGFW *)(uintptr_t)sg.y,
                                     sg.N, sg.K, r0, r1, T, sg.rs, softcap);
    } else {
        mgdf_fq4_mv_w4a16_wmma<false>((const MgGU32 *)(uintptr_t)sg.W, (const MgGU32 *)(uintptr_t)sg.gs,
                                      (const MgGU32x4 *)(uintptr_t)sg.a, (MgGFW *)(uintptr_t)sg.y,
                                      sg.N, sg.K, r0, r1, T, sg.rs, softcap);
    }
}

// ---- OP_MGDF_RMS_NORM (90): Standard Qwen3 RMSNorm (* w, NOT 1+w, eps=1e-5) ----
// ntask = T (1 workgroup per token tt).
// Seg.a = fp32 x[T, D], Seg.W = fp32 w[D], Seg.y = fp32 out_f32[T, D] (optional),
// Seg.gs = uint16 out_bf16[T, D] (optional), Seg.K = D, Seg.rs = eps (1e-5f).
__device__ __forceinline__ void op_mgdf_rms_norm(const Seg & sg, int tt) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int D = sg.K;
    const MgGF * x = (const MgGF *)(uintptr_t)sg.a + (size_t)tt * (size_t)D;
    const MgGF * w = (const MgGF *)(uintptr_t)sg.W;
    MgGFW * out_f32 = sg.y ? ((MgGFW *)(uintptr_t)sg.y + (size_t)tt * (size_t)D) : nullptr;
    MgGU16W * out_bf16 = sg.gs ? ((MgGU16W *)(uintptr_t)sg.gs + (size_t)tt * (size_t)D) : nullptr;

    float ss = 0.0f;
    for (int j = tid; j < D; j += 256) {
        const float v = x[j];
        ss = __builtin_fmaf(v, v, ss);
    }
    const float inv = rsqrtf(mgdf_wg_sum_f32(ss, wave, lane) / (float)D + sg.rs);
    for (int j = tid; j < D; j += 256) {
        const float o = (x[j] * inv) * w[j];
        if (out_f32) out_f32[j] = o;
        if (out_bf16) out_bf16[j] = to_bf16(o);
    }
}

// ---- OP_MGDF_BF16_MV (91): unquantized BF16 weight [N, K] x fp32 act [T, K] -> fp32 [T, N] ----
// Used for attention_conv/mlp_conv kernel_projection [1664, 6656] and selector hidden_projection [256, 6656].
// Seg.W = uint16 W[N, K] (K even, 4-byte aligned), Seg.a = fp32 X[T, K], Seg.y = fp32 Y[T, N], Seg.N = N, Seg.K = K.
__device__ __forceinline__ void op_mgdf_bf16_mv(const Seg & sg, int t) {
    t = (int)__builtin_amdgcn_readfirstlane(t);
    const int r0 = t * sg.rows_per_task;
    const int r1 = min(sg.N, r0 + sg.rows_per_task);
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int N = sg.N;
    const int K = sg.K;
    const int K2 = K >> 1;
    const int T = mgdf_T(sg);
    const MgGU32 * W2 = (const MgGU32 *)(uintptr_t)sg.W;
    const MgGF * X = (const MgGF *)(uintptr_t)sg.a;
    MgGFW * Y = (MgGFW *)(uintptr_t)sg.y;

    for (int base_r = r0; base_r < r1; base_r += 8) {
        const int row = base_r + wave;
        if (row >= r1) break;
        const MgGU32 * wb = W2 + (size_t)row * (size_t)K2;
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = min(8, T - t0);
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int k2 = lane; k2 < K2; k2 += 32) {
                const uint32_t wp = wb[k2];
                const float w0 = fq4_from_bf16((uint16_t)(wp & 0xFFFFu));
                const float w1 = fq4_from_bf16((uint16_t)(wp >> 16));
                const int col = k2 << 1;
#pragma unroll 1
                for (int dt = 0; dt < nt; dt++) {
                    const MgGF * xt = X + (size_t)(t0 + dt) * (size_t)K + col;
                    acc[dt] = __builtin_fmaf(w0, xt[0], acc[dt]);
                    acc[dt] = __builtin_fmaf(w1, xt[1], acc[dt]);
                }
            }
            for (int dt = 0; dt < nt; dt++) {
                const float v = fq4_wsum_f32(acc[dt]);
                if (lane == 0) Y[(size_t)(t0 + dt) * (size_t)N + row] = v;
            }
        }
    }
}

// ---- OP_MGDF_CONV (92): DFlash-2 dynamic depthwise short conv over [T, C] ----
// out[tt, c] = sum_{tap < min(ks, T)} (dyn[tt, g + ng * (tap + ks * side)] + base[c + C * (tap + ks * side)]) * h[tt - tap, c]
// optionally + res[tt, c], and optionally copies BF16 to Seg.asum (for next W4A16 matvec).
// Seg.a = h fp32 [T, C], Seg.gs = dyn fp32 [T, 2*ks*ng], Seg.W = base fp32 [2, ks, C],
// Seg.y = out fp32 [T, C], Seg.aux = res fp32 [T, C] or 0, Seg.asum = out_bf16 uint16 [T, C] or 0,
// Seg.N = T * C, Seg.K = C, Seg.pad1 = side, Seg.pad2 = gs, Seg.work = ks.
__device__ __forceinline__ void op_mgdf_conv(const Seg & sg, int t) {
#pragma clang fp contract(off)
    const int C = sg.K;
    const int gs = sg.pad2;
    const int ng = C / gs;
    const int ks = sg.work;
    const int side = sg.pad1;
    const int T = mgdf_T(sg);
    const int ntap = min(ks, T);
    const int ndyn = 2 * ks * ng;
    const float * h = (const float *)sg.a;
    const float * dyn = (const float *)sg.gs;
    const float * base = (const float *)sg.W;
    const float * res = (const float *)sg.aux;
    const int i0 = t * sg.rows_per_task;
    const int i1 = min(sg.N, i0 + sg.rows_per_task);
    for (int i = i0 + (int)K3TID; i < i1; i += blockDim.x) {
        const int tt = i / C;
        const int c = i - tt * C;
        const int g = c / gs;
        float acc = 0.0f;
        for (int tap = 0; tap < ntap; tap++) {
            const int k = tap + ks * side;
            const float w = dyn[(size_t)tt * ndyn + g + ng * k] + base[(size_t)c + (size_t)C * k];
            const float v = (tt - tap >= 0) ? h[(size_t)(tt - tap) * C + c] : 0.0f;
            const float term = w * v;
            acc = (tap == 0) ? term : (acc + term);
        }
        if (res) acc = acc + res[i];
        ((float *)sg.y)[i] = acc;
        if (sg.asum) ((uint16_t *)sg.asum)[i] = to_bf16(acc);
    }
}

// ---- OP_MGDF_QK_ROPE_RING (93): Standard Q/K RMSNorm (* q_norm / * k_norm) + HF rotate_half RoPE + BF16 ring append ----
// ntask = T (1 workgroup per token tt).
// Seg.a = fp32 qkv[T, out_f32] ([Q(nh*128) | K(nkv*128) | V(nkv*128)]; nh=0 for inject [K | V]),
// Seg.W = fp32 q_norm[128] (nullable when nh=0), Seg.gs = fp32 k_norm[128], Seg.aux = fp32 rope_inv_freq[64],
// Seg.asum = int32 pos[1] (p = pos[0] + tt), Seg.y = uint16 BF16 ring[RING, 2*nkv*128],
// Seg.N = nh, Seg.pad1 = nkv, Seg.K = 128, Seg.out_f32 = qkv token stride, Seg.pad2 = ring_mask, Seg.rs = eps (1e-5f).
__device__ __forceinline__ void op_mgdf_qk_rope_ring(const Seg & sg, int tt) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int nh = sg.N;
    const int nkv = sg.pad1;
    const int stride = sg.out_f32;
    const float eps = sg.rs;
    const int p = ((const int32_t *)sg.asum)[0] + tt;
    const MgGF * inv_freq = (const MgGF *)(uintptr_t)sg.aux;

    float c0, s0, c1, s1;
    const float pf = (float)p;
    sincosf(pf * inv_freq[lane], &s0, &c0);
    sincosf(pf * inv_freq[lane + 32], &s1, &c1);

    MgGFW * tok_base = (MgGFW *)(uintptr_t)sg.a + (size_t)tt * (size_t)stride;
    MgGFW * q_base = tok_base;
    const MgGF * k_base = (const MgGF *)(tok_base + nh * 128);
    const MgGF * v_base = (const MgGF *)(tok_base + (nh + nkv) * 128);

    // 1. Optional Q heads (nh > 0 in draft): Standard RMSNorm (* q_norm) + HF rotate_half RoPE, in-place.
    if (nh > 0) {
        const MgGF * qn = (const MgGF *)(uintptr_t)sg.W;
        const float qw0 = qn[lane], qw1 = qn[lane + 64], qw2 = qn[lane + 32], qw3 = qn[lane + 96];
        for (int h = wave; h < nh; h += 8) {
            MgGFW * qh = q_base + (size_t)h * 128;
            float q0 = qh[lane];
            float q1 = qh[lane + 64];
            float q2 = qh[lane + 32];
            float q3 = qh[lane + 96];
            const float ss = fq4_wsum_f32(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
            q0 = (q0 * inv) * qw0;
            q1 = (q1 * inv) * qw1;
            q2 = (q2 * inv) * qw2;
            q3 = (q3 * inv) * qw3;
            qh[lane]      = q0 * c0 - q1 * s0;
            qh[lane + 64] = q1 * c0 + q0 * s0;
            qh[lane + 32] = q2 * c1 - q3 * s1;
            qh[lane + 96] = q3 * c1 + q2 * s1;
        }
    }

    // 2. K heads (Standard RMSNorm * k_norm + HF rotate_half RoPE) and V heads -> BF16 ring slot (p & mask).
    const MgGF * kn = (const MgGF *)(uintptr_t)sg.gs;
    const float kw0 = kn[lane], kw1 = kn[lane + 64], kw2 = kn[lane + 32], kw3 = kn[lane + 96];
    const uint32_t mask = (uint32_t)sg.pad2;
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
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        k0 = (k0 * inv) * kw0;
        k1 = (k1 * inv) * kw1;
        k2 = (k2 * inv) * kw2;
        k3 = (k3 * inv) * kw3;
        MgGU16W * dk = dst + (size_t)kv * 128;
        MgGU16W * dv = dst + (size_t)M + (size_t)kv * 128;
        dk[lane]      = to_bf16(k0 * c0 - k1 * s0);
        dk[lane + 64] = to_bf16(k1 * c0 + k0 * s0);
        dk[lane + 32] = to_bf16(k2 * c1 - k3 * s1);
        dk[lane + 96] = to_bf16(k3 * c1 + k2 * s1);
        dv[lane]      = to_bf16(vh[lane]);
        dv[lane + 64] = to_bf16(vh[lane + 64]);
        dv[lane + 32] = to_bf16(vh[lane + 32]);
        dv[lane + 96] = to_bf16(vh[lane + 96]);
    }
}

// ---- OP_MGDF_ATTN_RING (94): non-causal sliding-window attention over BF16 ring [max(0, p-W+1), pos0+T-1] ----
// ntask = T * nh (task = tt * nh + h).
// Seg.a = fp32 qkv[T, out_f32] (Q at offset 0 of each token), Seg.W = uint16 BF16 ring[RING, 2*nkv*128],
// Seg.asum = int32 pos[1], Seg.y = fp32 attn_out[T, nh, 128] (optional), Seg.gs = uint16 attn_bf16[T, nh, 128] (optional),
// Seg.N = nh, Seg.pad1 = nkv, Seg.K = 128, Seg.pad2 = W (sliding_window=2048),
// Seg.out_f32 = qkv token stride, Seg.work = ring_mask (4095), Seg.rs = 1/sqrt(128).
__device__ __forceinline__ void op_mgdf_attn_ring(const Seg & sg, int task) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int nh = sg.N;
    const int nkv = sg.pad1;
    const int W = sg.pad2;
    const int q_stride = sg.out_f32;
    const int T = mgdf_T(sg);
    const int tt = task / nh;
    const int h = task - tt * nh;
    const int kv = h / (nh / nkv);
    const int pos0 = ((const int32_t *)sg.asum)[0];
    const int p = pos0 + tt;
    const int lo = (W > 0) ? max(0, p - (W - 1)) : 0;
    const int hi = pos0 + T - 1;   // non-causal: every row of the draft block attends up to pos0 + T - 1
    const uint32_t mask = (uint32_t)sg.work;
    const int M = nkv * 128;

    const MgGF * qh = (const MgGF *)(uintptr_t)sg.a + (size_t)tt * (size_t)q_stride + (size_t)h * 128;
    const float q0 = qh[lane];
    const float q1 = qh[lane + 32];
    const float q2 = qh[lane + 64];
    const float q3 = qh[lane + 96];

    const MgGU16 * ring = (const MgGU16 *)(uintptr_t)sg.W;
    float m_w = -INFINITY, l_w = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int kp = lo + wave; kp <= hi; kp += 8) {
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

    // 8-wave online softmax merge across MGDF_LDS (16 + 8*128 = 1040 floats <= 2048).
    float * lm = (float *)MGDF_LDS;
    float * la = (float *)(MGDF_LDS + 16);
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
        const float val = o / l_tot;
        if (sg.y) ((MgGFW *)(uintptr_t)sg.y)[(size_t)task * 128 + tid] = val;
        if (sg.gs) ((MgGU16W *)(uintptr_t)sg.gs)[(size_t)task * 128 + tid] = to_bf16(val);
    }
    __syncthreads();
}

// ---- OP_MGDF_SWIGLU_BF16 (95): to_bf16(silu(gate) * up) from fused [T, 2*ffn] fp32 ----
// Seg.a = fp32 gu[T, 2*ffn], Seg.y = uint16 out_bf16[T, ffn], Seg.N = T * ffn, Seg.K = ffn.
__device__ __forceinline__ void op_mgdf_swiglu_bf16(const Seg & sg, int t) {
    const int ffn = sg.K;
    const int i0 = t * sg.rows_per_task;
    const int i1 = min(sg.N, i0 + sg.rows_per_task);
    const MgGF * gu = (const MgGF *)(uintptr_t)sg.a;
    MgGU16W * out = (MgGU16W *)(uintptr_t)sg.y;
    for (int i = i0 + (int)K3TID; i < i1; i += 256) {
        const int tt = i / ffn;
        const int j = i - tt * ffn;
        const size_t base = (size_t)tt * (size_t)(2 * ffn);
        const float g = gu[base + j];
        const float u = gu[base + ffn + j];
        out[i] = to_bf16((g / (1.0f + expf(-g))) * u);
    }
}

// ---- Total-order top-k helpers: (value desc, id asc), NaN lowest ----
__device__ __forceinline__ int mgdf_key(float v) {
    if (v != v) return INT_MIN;   // NaN -> lowest possible key
    const int b = __builtin_bit_cast(int, v);
    return b >= 0 ? b : b ^ 0x7FFFFFFF;
}
__device__ __forceinline__ float mgdf_val(int k) {
    return __builtin_bit_cast(float, k >= 0 ? k : k ^ 0x7FFFFFFF);
}
__device__ __forceinline__ bool mgdf_better(int ka, int ia, int kb, int ib) {
    return ka > kb || (ka == kb && ia < ib);
}

__device__ __forceinline__ void mgdf_rank_out(const int * l, int n, int K, int * kv, float * fl) {
    for (int j = (int)K3TID; j < n; j += blockDim.x) {
        const int kj = l[2 * j], ij = l[2 * j + 1];
        int r = 0;
        for (int q = 0; q < n; q++) r += mgdf_better(l[2 * q], l[2 * q + 1], kj, ij);
        if (r < K) {
            if (kv) { kv[2 * r] = kj; kv[2 * r + 1] = ij; }
            else { fl[2 * r] = mgdf_val(kj); fl[2 * r + 1] = (float)ij; }
        }
    }
}

// ---- OP_MGDF_TOPK (96): two-phase top-K (<= 16) of logit rows ----
// work 0 (scan): task = (row - pad2) * nch + ch; Seg.a = logits fp32 slice at col0, Seg.y = int pairs
//   [rows - pad2][nch][K][2]; Seg.N = ncols, Seg.K = K, Seg.out_f32 = row_stride, Seg.pad1 = nch,
//   Seg.pad2 = first_row, Seg.aux = (void*)(uintptr_t)col0.
// work 1 (merge): task = row * parts + part; Seg.a = int pairs [nrows][N][2] (N <= 1024),
//   Seg.y = float pairs (val, float(id)) [nrows][K][2], Seg.N = N, Seg.K = K, Seg.pad1 = parts.
__device__ __forceinline__ void op_mgdf_topk(const Seg & sg, int t) {
    const int K = sg.K;
    const int tid = (int)K3TID;
    const int lane = tid & 31;
    const int wave = K3WAVE;
    int * l = MGDF_LDS;
    if (sg.work == 0) {
        const int nch = sg.pad1;
        const int row = sg.pad2 + t / nch;
        const int ch = t % nch;
        const int N = sg.N;
        const int off = (int)(size_t)sg.aux;
        const float * x = (const float *)sg.a + (size_t)row * (sg.out_f32 > 1 ? sg.out_f32 : N);
        const int b0 = ch * MGDF_CHUNK + wave * (32 * MGDF_NPT);
        int key[MGDF_NPT];
        unsigned taken = 0;
#pragma unroll
        for (int j = 0; j < MGDF_NPT; j++) {
            const int i = b0 + j * 32 + lane;
            key[j] = (i < N) ? mgdf_key(x[i]) : INT_MIN;
        }
        for (int r = 0; r < K; r++) {
            int bk = INT_MIN, bi = INT_MAX;
#pragma unroll
            for (int j = 0; j < MGDF_NPT; j++) {
                const int i = b0 + j * 32 + lane;
                const int id = (i < N) ? (off + i) : (INT_MAX - (b0 + j * 32 + lane));
                if (!((taken >> j) & 1u) && mgdf_better(key[j], id, bk, bi)) { bk = key[j]; bi = id; }
            }
#pragma unroll
            for (int m = 16; m >= 1; m >>= 1) {
                const int ok = __shfl_xor(bk, m, 32);
                const int oi = __shfl_xor(bi, m, 32);
                if (mgdf_better(ok, oi, bk, bi)) { bk = ok; bi = oi; }
            }
#pragma unroll
            for (int j = 0; j < MGDF_NPT; j++) {
                const int i = b0 + j * 32 + lane;
                const int id = (i < N) ? (off + i) : (INT_MAX - (b0 + j * 32 + lane));
                if (id == bi) taken |= 1u << j;
            }
            if (lane == 0) {
                l[2 * (wave * K + r)] = bk;
                l[2 * (wave * K + r) + 1] = bi;
            }
        }
        __syncthreads();
        mgdf_rank_out(l, 8 * K, K, (int *)sg.y + (size_t)((row - sg.pad2) * nch + ch) * K * 2, nullptr);
        __syncthreads();
        return;
    }
    const int N = sg.N;
    const int P = max(1, sg.pad1);
    const int row = t / P;
    const int part = t % P;
    const int * in = (const int *)sg.a + (size_t)row * N * 2;
    for (int j = tid; j < 2 * N; j += blockDim.x) l[j] = in[j];
    __syncthreads();
    float * fl = (float *)sg.y + (size_t)row * K * 2;
    const int j0 = part * N / P;
    const int j1 = (part + 1) * N / P;
    for (int j = j0 + tid; j < j1; j += blockDim.x) {
        const int kj = l[2 * j], ij = l[2 * j + 1];
        int r = 0;
        for (int q2 = 0; q2 < N; q2++) r += mgdf_better(l[2 * q2], l[2 * q2 + 1], kj, ij);
        if (r < K) {
            fl[2 * r] = mgdf_val(kj);
            fl[2 * r + 1] = (float)ij;
        }
    }
    __syncthreads();
}

// ---- OP_MGDF_SELECT (97): candidate merge + BF16 codebook scoring + greedy walk (k <= 15) ----
// Single task (ntask = 1).
// Seg.a = candidate float pairs [H = pad1][N = k][KC = pad2][2], Seg.asum = int32 anchor[1],
// Seg.W = uint16 predecessor_codebook[vocab][rank] (BF16), Seg.gs = uint16 successor_codebook[vocab][rank] (BF16),
// Seg.aux = fp32 gate[T][rank] (rows 1..N used), Seg.y = int32 out[N + 3*N*KC] (drafts, cand_ids, unary, scores),
// Seg.N = k (<= 15), Seg.K = rank (<= 1536), Seg.pad1 = H (<= 3), Seg.pad2 = KC (<= 16), Seg.out_f32 = vocab.
__device__ __forceinline__ void op_mgdf_select(const Seg & sg, int) {
#pragma clang fp contract(off)
    const int tid = (int)K3TID;
    const int lane = tid & 31;
    const int wave = K3WAVE;
    const int N = sg.N;
    const int KC = sg.pad2;
    const int H = sg.pad1;
    const int rank = sg.K;
    const int vocab = sg.out_f32;
    int * l = MGDF_LDS;
    int * out = (int *)sg.y;
    const float * cp = (const float *)sg.a;

    // LDS partition (MGDF_LDS_INTS = 2048):
    //   [0 .. N*KC)            : cand_id  (<= 240 for N=15, KC=16)
    //   [N*KC .. 2*N*KC)       : cand_val (<= 240, end <= 480)
    //   [2*N*KC .. 2*N*KC+KC]  : sc[KC+1] (<= 17,  end <= 497 <= 512)
    //   [512 .. 2048)          : scratch (1536 ints: merge pairs <= 2*15*3*16=1440, then cond[rank] <= 1536)
    int * in = l + 512;
    const int n = H * KC;
    const int tot = N * n;
    for (int j = tid; j < tot; j += blockDim.x) {
        const int w = j / n;
        const int r = j % n;
        const int hh = r / KC;
        const int s2 = r % KC;
        const float * p = cp + ((size_t)(hh * N + w) * KC + s2) * 2;
        const float fi = p[1];
        in[2 * j] = mgdf_key(p[0]);
        in[2 * j + 1] = (fi >= 0.0f && fi < (float)vocab) ? (int)fi : -1;
    }
    __syncthreads();
    for (int j = tid; j < tot; j += blockDim.x) {
        const int w = j / n;
        const int kj = in[2 * j], ij = in[2 * j + 1];
        int rk = 0;
        for (int q = w * n; q < w * n + n; q++) rk += mgdf_better(in[2 * q], in[2 * q + 1], kj, ij);
        if (rk < KC) {
            l[w * KC + rk] = ij;
            l[N * KC + w * KC + rk] = __builtin_bit_cast(int, mgdf_val(kj));
        }
    }
    __syncthreads();

    const float * gate = (const float *)sg.aux;
    const MgGU16 * Wp = (const MgGU16 *)(uintptr_t)sg.W;
    const MgGU16 * Ws = (const MgGU16 *)(uintptr_t)sg.gs;
    float * sc = (float *)(l + 2 * N * KC);
    float * cond = (float *)(l + 512);
    int pr = 0;

    for (int i = 0; i < N; i++) {
        const int pid = min(max(i == 0 ? ((const int *)sg.asum)[0] : l[(i - 1) * KC + pr], 0), vocab - 1);
        const MgGU16 * prow = Wp + (size_t)pid * (size_t)rank;
        const float * g = gate + (size_t)(i + 1) * (size_t)rank;
        for (int r = tid; r < rank; r += blockDim.x) {
            cond[r] = fq4_from_bf16(prow[r]) * g[r];
        }
        __syncthreads();

        for (int s = wave; s < KC; s += 8) {
            const int sid = min(max(l[i * KC + s], 0), vocab - 1);
            const MgGU16 * srow = Ws + (size_t)sid * (size_t)rank;
            float a = 0.0f;
#pragma unroll 1
            for (int r = lane; r < rank; r += 32) {
                a = a + fq4_from_bf16(srow[r]) * cond[r];
            }
            a = fq4_wsum_f32(a);
            if (lane == 0) sc[s] = a + __builtin_bit_cast(float, l[N * KC + i * KC + s]);
        }
        __syncthreads();

        if (tid == 0) {
            int b = 0;
            for (int s = 1; s < KC; s++) {
                if (sc[b] < sc[s]) b = s;   // first maximum on tie
            }
            sc[KC] = __builtin_bit_cast(float, b);
            out[i] = min(max(l[i * KC + b], 0), vocab - 1);
        }
        if (tid < KC) {
            out[N + i * KC + tid] = l[i * KC + tid];
            out[N + N * KC + i * KC + tid] = l[N * KC + i * KC + tid];
            out[N + 2 * N * KC + i * KC + tid] = __builtin_bit_cast(int, sc[tid]);
        }
        __syncthreads();
        pr = __builtin_bit_cast(int, sc[KC]);
        __syncthreads();
    }
}

// ---- K3 dispatch hooks ----

__device__ __forceinline__ void k3_extra_prefetch(const Seg &, int) {}
__device__ __forceinline__ uint32_t * k3_extra_warm(const Seg &) { return nullptr; }

__device__ __forceinline__ bool k3_extra_op(const Seg & sg, int t, bool, Sync *, int, int, uint64_t * = nullptr) {
    switch (sg.op) {
        case OP_MG_EMB:            op_mgdf_emb(sg, t);          return true;
        case OP_MG_FQ4_MV16:       op_mgdf_fq4_mv16(sg, t);     return true;
        case OP_MGDF_RMS_NORM:     op_mgdf_rms_norm(sg, t);     return true;
        case OP_MGDF_BF16_MV:      op_mgdf_bf16_mv(sg, t);      return true;
        case OP_MGDF_CONV:         op_mgdf_conv(sg, t);         return true;
        case OP_MGDF_QK_ROPE_RING: op_mgdf_qk_rope_ring(sg, t); return true;
        case OP_MGDF_ATTN_RING:    op_mgdf_attn_ring(sg, t);    return true;
        case OP_MGDF_SWIGLU_BF16:  op_mgdf_swiglu_bf16(sg, t);  return true;
        case OP_MGDF_TOPK:         op_mgdf_topk(sg, t);         return true;
        case OP_MGDF_SELECT:       op_mgdf_select(sg, t);       return true;
        default:                   return false;
    }
}
