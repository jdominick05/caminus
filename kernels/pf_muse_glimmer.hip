// Standalone batched RDNA3 (gfx1100, wave32) prefill kernels for Muse-Glimmer-1.5-30B-INT4.
// Compiled independently to build/pf_muse_glimmer.hsaco (never linked into persistent k3_run),
// keeping register budgets clean and zero VGPR spills / ScratchSize = 0 across all kernels.
//
// Operates directly on the existing MuseGlimmerEngine weight and KV layouts with ZERO repacking:
//   - Weights: repack_fq4_sudot4 uint32 [N, K/8] + interleaved fp16 (scale, offset) uint32 [N, K/256]
//   - Activations: dynamic symmetric RTNE int8 qa [M, K] + MgActMeta [M]
//   - SWA KV cache: BF16 ring [RING, 2 * nkv * 128]
//   - Global NoPE KV cache: fractional_q4 g=32 MgKvFq4Head [kv_rows, 2 * nkv] (320 B/row for nkv=2)
//
// Clean own-code file: zero ggml/llama.cpp includes.
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <math.h>

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#define K3TID  threadIdx.x
#define K3WAVE (threadIdx.x >> 5)
#include "quant_fq4.h"

typedef int32_t pf_i32x4 __attribute__((ext_vector_type(4)));
typedef int32_t pf_i32x8 __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(1))) const pf_i32x4 MgGI32x4;
typedef __attribute__((address_space(1))) const uint2 MgGU2;
typedef __attribute__((address_space(1))) const int32_t MgGI32;
typedef __attribute__((address_space(1))) const int8_t MgGI8;
typedef __attribute__((address_space(1))) const float4 MgGF4;
typedef __attribute__((address_space(1))) float4 MgGF4W;

__device__ __forceinline__ uint16_t pf_to_bf16(float v) {
    const uint32_t u = __builtin_bit_cast(uint32_t, v);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float pf_expf(float x) {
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

__device__ __forceinline__ float pf_rcp(float d) {
    float r = __builtin_amdgcn_rcpf(d);
    return __builtin_fmaf(__builtin_fmaf(-d, r, 1.0f), r, r);
}

__device__ __forceinline__ float pf_wg_sum_f32(float x, int wave, int lane, uint32_t * lds) {
    x = fq4_wsum_f32(x);
    if (lane == 0) lds[wave] = __builtin_bit_cast(uint32_t, x);
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; w++) tot += __builtin_bit_cast(float, lds[w]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float pf_wg_max_f32(float x, int wave, int lane, uint32_t * lds) {
    x = fq4_wmax_f32(x);
    if (lane == 0) lds[wave] = __builtin_bit_cast(uint32_t, x);
    __syncthreads();
    float mx = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; w++) mx = fmaxf(mx, __builtin_bit_cast(float, lds[w]));
    __syncthreads();
    return mx;
}

// Quantize one token's fp32 vector h_in[K] (K multiple of 256, G <= MG_MAX_GROUPS) into RTNE int8
// qa_out[K] + MgActMeta with ONE barrier across all G groups. lds must hold >= G * 8 uint32_t (640).
__device__ __forceinline__ void pf_quantize_token_rtne(const MgGF * h_in, float amax, int K,
                                                       MgGI8W * qa_out, MgActMeta * meta,
                                                       int tid, int wave, int lane, uint32_t * lds) {
    const float scale = fq4_rtne_i8_scale(amax);
    const int G = K >> 8;
    for (int g = 0; g < G; g++) {
        const int j = (g << 8) + tid;
        const int32_t q = fq4_rtne_i8(h_in[j], scale);
        qa_out[j] = (int8_t)q;
        const int32_t ws = fq4_wsum_i32(q);
        if (lane == 0) lds[g * 8 + wave] = (uint32_t)ws;
    }
    __syncthreads();
    if (tid < G) {
        int32_t tot = 0;
#pragma unroll
        for (int w = 0; w < 8; w++) tot += (int32_t)lds[tid * 8 + w];
        meta->sum_qa[tid] = tot;
    }
    __syncthreads();
    if (tid == 0) {
        meta->act_scale = scale;
        meta->ngroups = G;
    }
}

// =================================================================================================
// 1. Batched W4A8 fractional_q4 (g=256) WMMA GEMM
// =================================================================================================
// Direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 on repack_fq4_sudot4 weights.
// Verified gfx1100 bijection:
//   A = uint8 weights [16 N-rows, 16 K], B = int8 activations [16 M-tokens, 16 K]
//   lane l (l16 = l & 15, hi = l >> 4) outputs (row = 2*i + hi, tok = l16) for i = 0..7.
// Grid: (cdiv(M, BM), cdiv(N, BN)) so all M-blocks for the same weight strip N hit Infinity Cache
// consecutively. Double-buffered LDS with BK = 64 (4 sub-stages = 1 exact g=256 group) and padded
// row stride LDR = 80 bytes (16-byte aligned, bank-conflict-friendly).

template <int BM, int BN, int WM, int WN>
__device__ __forceinline__ void pf_fq4_w4a8_gemm_tile(
    const MgGU32 * __restrict__ W,
    const MgGU32 * __restrict__ SO,
    const int8_t * __restrict__ qa,
    const MgActMeta * __restrict__ meta,
    MgGFW * __restrict__ out,
    int M, int N, int K,
    float rs, float softcap)
{
    static_assert(WM * WN == 8, "requires 8 waves (256 threads)");
    constexpr int BK = 64;
    constexpr int LDR = BK + 16;   // 80 bytes = 5 int4s per row
    constexpr int WTM = BM / WM;
    constexpr int WTN = BN / WN;
    constexpr int TM = WTM / 16;
    constexpr int TN = WTN / 16;
    constexpr int CA = (BN * 4) / 256;   // 16-byte (16-col) chunks of W per thread
    constexpr int CB = (BM * 4) / 256;   // 16-byte (16-col) chunks of qa per thread

    __shared__ __attribute__((aligned(16))) uint8_t sA[2][BN * LDR];
    __shared__ __attribute__((aligned(16))) uint8_t sB[2][BM * LDR];

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wm = wave / WN;
    const int wn = wave % WN;

    const int m0 = (int)blockIdx.x * BM;
    const int n0 = (int)blockIdx.y * BN;
    const int G = K >> 8;
    const int K16 = K >> 4;
    const int KT = G << 2;   // number of BK=64 stages

    uint32_t mask0f = 0x0F0F0F0Fu;
    asm volatile("" : "+s"(mask0f));

    const MgGU2 * W2 = (const MgGU2 *)(uintptr_t)W;
    const MgGI32x4 * QA4 = (const MgGI32x4 *)(uintptr_t)qa;

    // Precompute per-thread global load addresses and bounds flags outside the K-loop.
    int a_row[CA], a_k16[CA];
    bool a_ok[CA];
    const MgGU2 * wp[CA];
#pragma unroll
    for (int j = 0; j < CA; j++) {
        const int c = tid + j * 256;
        a_row[j] = c >> 2;
        a_k16[j] = c & 3;
        const int gn = n0 + a_row[j];
        a_ok[j] = (gn < N);
        wp[j] = W2 + (size_t)(a_ok[j] ? gn : 0) * (size_t)K16 + a_k16[j];
    }

    int b_row[CB], b_k16[CB];
    bool b_ok[CB];
    const MgGI32x4 * qp[CB];
#pragma unroll
    for (int j = 0; j < CB; j++) {
        const int c = tid + j * 256;
        b_row[j] = c >> 2;
        b_k16[j] = c & 3;
        const int gm = m0 + b_row[j];
        b_ok[j] = (gm < M);
        qp[j] = QA4 + (size_t)(b_ok[j] ? gm : 0) * (size_t)K16 + b_k16[j];
    }

    uint2 ra_raw[CA];
    pf_i32x4 rb[CB];

    auto gload = [&](int k16_base) {
#pragma unroll
        for (int j = 0; j < CA; j++) {
            if (a_ok[j]) {
                ra_raw[j] = wp[j][k16_base];
            } else {
                ra_raw[j] = uint2{0u, 0u};
            }
        }
#pragma unroll
        for (int j = 0; j < CB; j++) {
            if (b_ok[j]) {
                rb[j] = qp[j][k16_base];
            } else {
                rb[j] = (pf_i32x4){0, 0, 0, 0};
            }
        }
    };

    auto sstore = [&](int buf) {
#pragma unroll
        for (int j = 0; j < CA; j++) {
            const uint2 ww = ra_raw[j];
            const pf_i32x4 av = {
                (int)(ww.x & mask0f), (int)((ww.x >> 4) & mask0f),
                (int)(ww.y & mask0f), (int)((ww.y >> 4) & mask0f)
            };
            *(pf_i32x4 *)&sA[buf][a_row[j] * LDR + a_k16[j] * 16] = av;
        }
#pragma unroll
        for (int j = 0; j < CB; j++) {
            *(pf_i32x4 *)&sB[buf][b_row[j] * LDR + b_k16[j] * 16] = rb[j];
        }
    };

    float acc[TM][TN][8];
#pragma unroll
    for (int im = 0; im < TM; im++)
#pragma unroll
        for (int in = 0; in < TN; in++)
#pragma unroll
            for (int i = 0; i < 8; i++)
                acc[im][in][i] = 0.0f;

    gload(0);
    sstore(0);
    __syncthreads();

    const int sa_base = (wn * WTN + l16) * LDR;
    const int sb_base = (wm * WTM + l16) * LDR;

    for (int g = 0; g < G; g++) {
        pf_i32x8 dot_g[TM][TN];
#pragma unroll
        for (int im = 0; im < TM; im++)
#pragma unroll
            for (int in = 0; in < TN; in++)
                dot_g[im][in] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
        for (int sub = 0; sub < 4; sub++) {
            const int kt = (g << 2) + sub;
            const int buf = kt & 1;
            if (kt + 1 < KT) gload((kt + 1) << 2);

#pragma unroll
            for (int ks = 0; ks < 4; ks++) {
                pf_i32x4 af[TN];
                pf_i32x4 bf[TM];
#pragma unroll
                for (int in = 0; in < TN; in++)
                    af[in] = *(const pf_i32x4 *)&sA[buf][sa_base + in * 16 * LDR + ks * 16];
#pragma unroll
                for (int im = 0; im < TM; im++)
                    bf[im] = *(const pf_i32x4 *)&sB[buf][sb_base + im * 16 * LDR + ks * 16];
#pragma unroll
                for (int im = 0; im < TM; im++)
#pragma unroll
                    for (int in = 0; in < TN; in++)
                        dot_g[im][in] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            false, af[in], true, bf[im], dot_g[im][in], false);
            }

            if (kt + 1 < KT) sstore(buf ^ 1);
            __syncthreads();
        }

        // Exact per-group g=256 float fold (ascending group order matches CPU ref & T=1 decode).
#pragma unroll
        for (int im = 0; im < TM; im++) {
            const int tok = m0 + wm * WTM + im * 16 + l16;
            const float sum_gf = (tok < M) ? (float)meta[tok].sum_qa[g] : 0.0f;
#pragma unroll
            for (int in = 0; in < TN; in++) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int row = n0 + wn * WTN + in * 16 + 2 * i + hi;
                    const uint32_t so_u = SO[(size_t)min(row, N - 1) * (size_t)G + g];
                    float sc, off;
                    fq4_unpack_so(so_u, sc, off);
                    acc[im][in][i] = __builtin_fmaf(
                        sc, __builtin_fmaf(off, sum_gf, (float)dot_g[im][in][i]), acc[im][in][i]);
                }
            }
        }
    }

#pragma unroll
    for (int im = 0; im < TM; im++) {
        const int tok = m0 + wm * WTM + im * 16 + l16;
        if (tok < M) {
            const float tok_scale = meta[tok].act_scale * rs;
            MgGFW * out_row = out + (size_t)tok * (size_t)N;
#pragma unroll
            for (int in = 0; in < TN; in++) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    const int row = n0 + wn * WTN + in * 16 + 2 * i + hi;
                    if (row < N) {
                        out_row[row] = fq4_epilogue(acc[im][in][i], tok_scale, softcap);
                    }
                }
            }
        }
    }
}

// Primary prefill tile (M >= 65): BM=128, BN=64, 8 waves (4x2), TM=2, TN=2.
// Grid: (cdiv(M, 128), cdiv(N, 64)), block: 256.
extern "C" __global__ void __launch_bounds__(256)
pf_fq4_w4a8_gemm_128x64(const uint32_t * W, const uint32_t * SO,
                        const int8_t * qa, const MgActMeta * meta,
                        float * out, int M, int N, int K,
                        float rs, float softcap)
{
    pf_fq4_w4a8_gemm_tile<128, 64, 4, 2>(
        (const MgGU32 *)W, (const MgGU32 *)SO, qa, meta, (MgGFW *)out, M, N, K, rs, softcap);
}

// Tail / small-batch tile (2 <= M <= 64): BM=64, BN=64, 8 waves (2x4), TM=2, TN=1.
// Grid: (cdiv(M, 64), cdiv(N, 64)), block: 256.
extern "C" __global__ void __launch_bounds__(256)
pf_fq4_w4a8_gemm_64x64(const uint32_t * W, const uint32_t * SO,
                       const int8_t * qa, const MgActMeta * meta,
                       float * out, int M, int N, int K,
                       float rs, float softcap)
{
    pf_fq4_w4a8_gemm_tile<64, 64, 2, 4>(
        (const MgGU32 *)W, (const MgGU32 *)SO, qa, meta, (MgGFW *)out, M, N, K, rs, softcap);
}

// Single-token fast path (M == 1, e.g. final-token lm_head [202048, 6656]):
// Reuses fq4_mv_w4a8_t1 from quant_fq4.h directly.
// Grid: (cdiv(N, rpt),), block: 256.
extern "C" __global__ void __launch_bounds__(256)
pf_fq4_w4a8_gemv_t1(const uint32_t * W, const uint32_t * SO,
                    const int8_t * qa, const MgActMeta * meta,
                    float * out, int N, int K, int rpt,
                    float rs, float softcap)
{
    const int r0 = (int)blockIdx.x * rpt;
    const int r1 = min(N, r0 + rpt);
    if (r0 >= r1) return;
    fq4_mv_w4a8_t1(
        (const MgGU32 *)W, (const MgGU32 *)SO, (const MgGI2 *)qa, meta,
        (MgGFW *)out, N, K, r0, r1, rs, softcap);
}

// =================================================================================================
// 2. pf_mg_embed: batched raw FQ4 embed_tokens lookup + weightless embed_norm (eps = 1e-5)
// =================================================================================================
// Grid: (M,), block: 256.
extern "C" __global__ void __launch_bounds__(256)
pf_mg_embed(const uint32_t * embed_w, const uint32_t * embed_so,
            const int32_t * tok_ids, float * x_out,
            int M, int vocab, int D, float eps)
{
    __shared__ uint32_t s_lds[16];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int G = D >> 8;
    const int K8 = D >> 3;
    int tok = ((const MgGI32 *)tok_ids)[m];
    tok = min(max(tok, 0), vocab - 1);

    const MgGU32 * wr = (const MgGU32 *)embed_w + (size_t)tok * (size_t)K8;
    const MgGU32 * sr = (const MgGU32 *)embed_so + (size_t)tok * (size_t)G;
    MgGFW * out = (MgGFW *)x_out + (size_t)m * (size_t)D;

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
    const float rstd = rsqrtf(pf_wg_sum_f32(ss, wave, lane, s_lds) / (float)D + eps);
    for (int j = tid; j < D; j += 256) out[j] *= rstd;
}

// =================================================================================================
// 3. pf_mg_post_norm_quant: optional post_norm add + optional DFlash-2 tap copy + norm + RTNE int8
// =================================================================================================
// Grid: (M,), block: 256.
// Safe when h_tmp == delta (delta is completely consumed before h_tmp is written).
// If tap_out != nullptr and tap_m0 <= m < tap_m1, writes fp16(x_res[m]) to
// tap_out[(m - tap_m0) * n_taps * D + tap_idx * D].
extern "C" __global__ void __launch_bounds__(256)
pf_mg_post_norm_quant(float * x_res, const float * delta, const float * post_w,
                      const float * norm_w, float * h_tmp, int8_t * qa_out,
                      MgActMeta * meta_out, _Float16 * tap_out,
                      int tap_idx, int n_taps, int tap_m0, int tap_m1,
                      int M, int D, float post_eps, float norm_eps, int centered)
{
    __shared__ uint32_t s_lds[640];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    MgGFW * xr = (MgGFW *)x_res + (size_t)m * (size_t)D;
    const MgGF * dlt = delta ? ((const MgGF *)delta + (size_t)m * (size_t)D) : nullptr;
    const MgGF * pw = (const MgGF *)post_w;
    const MgGF * nw = (const MgGF *)norm_w;
    MgGFW * ht = (MgGFW *)h_tmp + (size_t)m * (size_t)D;
    MgGI8W * qo = (MgGI8W *)qa_out + (size_t)m * (size_t)D;
    MgActMeta * mo = meta_out + m;
    MgGF16W * tp = (tap_out != nullptr && m >= tap_m0 && m < tap_m1)
        ? ((MgGF16W *)tap_out + (size_t)(m - tap_m0) * (size_t)(n_taps * D) + (size_t)(tap_idx * D))
        : nullptr;

    MgGF4W * xr4 = (MgGF4W *)xr;
    const int D4 = D >> 2;
    float ss_x = 0.0f;
    if (dlt != nullptr) {
        const MgGF4 * d4 = (const MgGF4 *)dlt;
        const MgGF4 * p4 = (const MgGF4 *)pw;
        float ss_d = 0.0f;
        for (int j = tid; j < D4; j += 256) {
            const float4 dv = d4[j];
            ss_d = __builtin_fmaf(dv.x, dv.x, ss_d);
            ss_d = __builtin_fmaf(dv.y, dv.y, ss_d);
            ss_d = __builtin_fmaf(dv.z, dv.z, ss_d);
            ss_d = __builtin_fmaf(dv.w, dv.w, ss_d);
        }
        const float rstd_d = rsqrtf(pf_wg_sum_f32(ss_d, wave, lane, s_lds) / (float)D + post_eps);
        for (int j = tid; j < D4; j += 256) {
            const float4 xv0 = xr4[j];
            const float4 dv = d4[j];
            const float4 pv = p4[j];
            float4 xv;
            xv.x = xv0.x + (dv.x * rstd_d) * (1.0f + pv.x);
            xv.y = xv0.y + (dv.y * rstd_d) * (1.0f + pv.y);
            xv.z = xv0.z + (dv.z * rstd_d) * (1.0f + pv.z);
            xv.w = xv0.w + (dv.w * rstd_d) * (1.0f + pv.w);
            xr4[j] = xv;
            if (tp != nullptr) {
                const int b = j << 2;
                tp[b + 0] = (_Float16)xv.x;
                tp[b + 1] = (_Float16)xv.y;
                tp[b + 2] = (_Float16)xv.z;
                tp[b + 3] = (_Float16)xv.w;
            }
            ss_x = __builtin_fmaf(xv.x, xv.x, ss_x);
            ss_x = __builtin_fmaf(xv.y, xv.y, ss_x);
            ss_x = __builtin_fmaf(xv.z, xv.z, ss_x);
            ss_x = __builtin_fmaf(xv.w, xv.w, ss_x);
        }
    } else {
        for (int j = tid; j < D4; j += 256) {
            const float4 xv = xr4[j];
            if (tp != nullptr) {
                const int b = j << 2;
                tp[b + 0] = (_Float16)xv.x;
                tp[b + 1] = (_Float16)xv.y;
                tp[b + 2] = (_Float16)xv.z;
                tp[b + 3] = (_Float16)xv.w;
            }
            ss_x = __builtin_fmaf(xv.x, xv.x, ss_x);
            ss_x = __builtin_fmaf(xv.y, xv.y, ss_x);
            ss_x = __builtin_fmaf(xv.z, xv.z, ss_x);
            ss_x = __builtin_fmaf(xv.w, xv.w, ss_x);
        }
    }

    const float rstd_x = rsqrtf(pf_wg_sum_f32(ss_x, wave, lane, s_lds) / (float)D + norm_eps);
    const bool is_cent = (centered != 0);
    const MgGF4 * n4 = (const MgGF4 *)nw;
    MgGF4W * h4 = (MgGF4W *)ht;
    float amax = 0.0f;
    for (int j = tid; j < D4; j += 256) {
        const float4 xv = xr4[j];
        const float4 nv = n4[j];
        float4 hv;
        hv.x = (xv.x * rstd_x) * (is_cent ? (1.0f + nv.x) : nv.x);
        hv.y = (xv.y * rstd_x) * (is_cent ? (1.0f + nv.y) : nv.y);
        hv.z = (xv.z * rstd_x) * (is_cent ? (1.0f + nv.z) : nv.z);
        hv.w = (xv.w * rstd_x) * (is_cent ? (1.0f + nv.w) : nv.w);
        h4[j] = hv;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(hv.x), fabsf(hv.y)), fmaxf(fabsf(hv.z), fabsf(hv.w))));
    }
    amax = pf_wg_max_f32(amax, wave, lane, s_lds);
    pf_quantize_token_rtne((const MgGF *)ht, amax, D, qo, mo, tid, wave, lane, s_lds);
}

// =================================================================================================
// 4. pf_mg_qk_rope_kv: batched weightless QK-norm + (SWA RoPE & BF16 ring | Global NoPE FQ4 KV)
// =================================================================================================
// Grid: (M,), block: 256.
extern "C" __global__ void __launch_bounds__(256)
pf_mg_qk_rope_kv(float * qkvg, void * kv_cache, const float * rope_inv_freq,
                 int pos0, int M, int nh, int nkv, int qkvg_stride,
                 float qk_scale, float eps, int is_global, uint32_t ring_mask)
{
    __shared__ float s_k[512];   // up to nkv=4 heads x 128 dims for Global NoPE K-norm staging
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int p = pos0 + m;

    MgGFW * tok_base = (MgGFW *)qkvg + (size_t)m * (size_t)qkvg_stride;
    MgGFW * q_base = tok_base;
    const MgGF * k_base = (const MgGF *)(tok_base + nh * 128);
    const MgGF * v_base = (const MgGF *)(tok_base + nh * 128 + nkv * 128);
    const MgGF * inv_freq = (const MgGF *)rope_inv_freq;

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
        const uint32_t slot = (uint32_t)p & ring_mask;
        const int kv_dim = nkv * 128;
        MgGU16W * dst = (MgGU16W *)kv_cache + (size_t)slot * (size_t)(2 * kv_dim);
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
            MgGU16W * dv = dst + (size_t)kv_dim + (size_t)kv * 128;
            dk[lane]      = pf_to_bf16(r0);
            dk[lane + 64] = pf_to_bf16(r1);
            dk[lane + 32] = pf_to_bf16(r2);
            dk[lane + 96] = pf_to_bf16(r3);
            dv[lane]      = pf_to_bf16(vh[lane]);
            dv[lane + 64] = pf_to_bf16(vh[lane + 64]);
            dv[lane + 32] = pf_to_bf16(vh[lane + 32]);
            dv[lane + 96] = pf_to_bf16(vh[lane + 96]);
        }
    } else {
        for (int kv = wave; kv < nkv; kv += 8) {
            const MgGF * kh = k_base + (size_t)kv * 128;
            float k0 = kh[lane];
            float k1 = kh[lane + 32];
            float k2 = kh[lane + 64];
            float k3 = kh[lane + 96];
            const float ss = fq4_wsum_f32(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float sc = rsqrtf(ss * (1.0f / 128.0f) + eps);
            s_k[kv * 128 + lane]      = k0 * sc;
            s_k[kv * 128 + lane + 32] = k1 * sc;
            s_k[kv * 128 + lane + 64] = k2 * sc;
            s_k[kv * 128 + lane + 96] = k3 * sc;
        }
        __syncthreads();
        MgKvFq4Head * row_heads = (MgKvFq4Head *)((uint8_t *)kv_cache + (size_t)p * (size_t)(2 * nkv) * sizeof(MgKvFq4Head));
        const int total_groups = 2 * nkv * 4;
        for (int idx = wave; idx < total_groups; idx += 8) {
            const bool is_v = (idx >= nkv * 4);
            const int rem = is_v ? (idx - nkv * 4) : idx;
            const int kv = rem >> 2;
            const int g = rem & 3;
            const float x = is_v
                ? v_base[(size_t)kv * 128 + (g << 5) + lane]
                : s_k[kv * 128 + (g << 5) + lane];
            MgKvFq4Head * dst_h = row_heads + (is_v ? (nkv + kv) : kv);
            fq4_kv_quant_group32(x, lane, (MgGU8W *)(uintptr_t)dst_h->packed + (g << 4), (MgGU32W *)(uintptr_t)&dst_h->so[g]);
        }
    }
}

// =================================================================================================
// 5. Batched Causal FlashAttention (SWA BF16 ring & Global NoPE FQ4 g=32) + fused sigmoid(gate)
// =================================================================================================
// 1 workgroup (256 threads = 8 waves) handles BM_Q = 2 query tokens x ALL G = nh/nkv query heads
// sharing one KV head kv!
// Key/Value tiles of TK = 16 positions are loaded (and dequantized for Global FQ4) ONCE into LDS
// (16 KiB total: sK[16][128] + sV[16][128] fp32), achieving up to 32x KV reuse per load (2 tokens
// x 16 query heads) with ZERO cross-wave softmax reduction.
// Specialized register-blocked fast path for G == 16 (Muse-Glimmer 32Q / 2KV) and clean general
// loop for any other G (e.g. synthetic G = 2).
// Grid: (cdiv(M, 2), nkv), block: 256.

template <bool IS_GLOBAL>
__device__ __forceinline__ void pf_mg_attn_body(
    const float * __restrict__ qkvg,
    const void * __restrict__ kv_cache,
    float * __restrict__ out_gated,
    int pos0, int M, int nh, int nkv, int qkvg_stride,
    int gate_offset, int window, uint32_t ring_mask, float scale)
{
    constexpr int TK = 16;
    __shared__ __attribute__((aligned(16))) float sK[TK][128];
    __shared__ __attribute__((aligned(16))) float sV[TK][128];

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int G = nh / nkv;
    const int m_base = (int)blockIdx.x * 2;
    const int kv = (int)blockIdx.y;
    if (m_base >= M) return;
    const int m_cnt = min(2, M - m_base);
    const int p0 = pos0 + m_base;
    const int p_max = pos0 + m_base + m_cnt - 1;
    const int lo_min = IS_GLOBAL ? 0 : max(0, p0 - (window - 1));
    const int lo0 = IS_GLOBAL ? 0 : max(0, p0 - (window - 1));
    const int lo1 = IS_GLOBAL ? 0 : max(0, (p0 + 1) - (window - 1));
    const int kv_dim = nkv * 128;
    const size_t row_bytes_q4 = (size_t)(2 * nkv) * sizeof(MgKvFq4Head);

    auto load_tile = [&](int kp_base, int nt) {
        if constexpr (!IS_GLOBAL) {
            // 256 threads load 16 positions x 128 dims of K and V (8 floats/thread for K, 8 for V).
            const MgGU16 * ring = (const MgGU16 *)kv_cache;
            for (int idx = tid; idx < nt * 128; idx += 256) {
                const int t = idx >> 7;
                const int d = idx & 127;
                const uint32_t slot = (uint32_t)(kp_base + t) & ring_mask;
                const size_t row_off = (size_t)slot * (size_t)(2 * kv_dim);
                sK[t][d] = fq4_from_bf16(ring[row_off + (size_t)kv * 128 + d]);
                sV[t][d] = fq4_from_bf16(ring[row_off + (size_t)kv_dim + (size_t)kv * 128 + d]);
            }
        } else {
            // 8 waves cooperatively dequantize 16 positions x (K, V) (2 positions per wave).
            const uint8_t * cache = (const uint8_t *)kv_cache;
            for (int t = wave; t < nt; t += 8) {
                const MgKvFq4Head * row_h = (const MgKvFq4Head *)(cache + (size_t)(kp_base + t) * row_bytes_q4);
                float k0, k1, k2, k3, v0, v1, v2, v3;
                fq4_kv_dequant_lane4(row_h + kv, lane, k0, k1, k2, k3);
                fq4_kv_dequant_lane4(row_h + nkv + kv, lane, v0, v1, v2, v3);
                sK[t][lane]      = k0;
                sK[t][lane + 32] = k1;
                sK[t][lane + 64] = k2;
                sK[t][lane + 96] = k3;
                sV[t][lane]      = v0;
                sV[t][lane + 32] = v1;
                sV[t][lane + 64] = v2;
                sV[t][lane + 96] = v3;
            }
        }
    };

    const int q_dim = nh * 128;

    if (G == 16) {
        // Fast path for Muse-Glimmer (32Q / 2KV): each wave owns 2 query heads (wave, wave + 8)
        // x 2 tokens (m_base, m_base + 1) = 4 heads fully resident in registers!
        float q0[4][4], a[4][4], mw[4], lw[4];
        const int h_lo = kv * 16 + wave;
        const int h_hi = kv * 16 + wave + 8;
#pragma unroll
        for (int s = 0; s < 4; s++) {
            const int qt = s >> 1;
            const int m = m_base + qt;
            const int h = (s & 1) ? h_hi : h_lo;
            if (qt < m_cnt) {
                const MgGF * qh = (const MgGF *)qkvg + (size_t)m * (size_t)qkvg_stride + (size_t)h * 128;
                q0[s][0] = qh[lane];
                q0[s][1] = qh[lane + 32];
                q0[s][2] = qh[lane + 64];
                q0[s][3] = qh[lane + 96];
            } else {
                q0[s][0] = q0[s][1] = q0[s][2] = q0[s][3] = 0.0f;
            }
            a[s][0] = a[s][1] = a[s][2] = a[s][3] = 0.0f;
            mw[s] = -INFINITY;
            lw[s] = 0.0f;
        }

        for (int kp_base = lo_min; kp_base <= p_max; kp_base += TK) {
            const int nt = min(TK, p_max - kp_base + 1);
            load_tile(kp_base, nt);
            __syncthreads();

            for (int t = 0; t < nt; t++) {
                const int kp = kp_base + t;
                const float k0 = sK[t][lane];
                const float k1 = sK[t][lane + 32];
                const float k2 = sK[t][lane + 64];
                const float k3 = sK[t][lane + 96];
                const float v0 = sV[t][lane];
                const float v1 = sV[t][lane + 32];
                const float v2 = sV[t][lane + 64];
                const float v3 = sV[t][lane + 96];

#pragma unroll
                for (int s = 0; s < 4; s++) {
                    const int qt = s >> 1;
                    const int pq = p0 + qt;
                    const int loq = (qt == 0) ? lo0 : lo1;
                    if (qt < m_cnt && kp >= loq && kp <= pq) {
                        float dot = q0[s][0] * k0;
                        dot = __builtin_fmaf(q0[s][1], k1, dot);
                        dot = __builtin_fmaf(q0[s][2], k2, dot);
                        dot = __builtin_fmaf(q0[s][3], k3, dot);
                        const float sc = fq4_wsum_f32(dot) * scale;
                        const float mn = fmaxf(mw[s], sc);
                        const float alpha = (lw[s] > 0.0f) ? expf(mw[s] - mn) : 0.0f;
                        const float prob = expf(sc - mn);
                        mw[s] = mn;
                        lw[s] = __builtin_fmaf(lw[s], alpha, prob);
                        a[s][0] = __builtin_fmaf(a[s][0], alpha, prob * v0);
                        a[s][1] = __builtin_fmaf(a[s][1], alpha, prob * v1);
                        a[s][2] = __builtin_fmaf(a[s][2], alpha, prob * v2);
                        a[s][3] = __builtin_fmaf(a[s][3], alpha, prob * v3);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int s = 0; s < 4; s++) {
            const int qt = s >> 1;
            if (qt < m_cnt) {
                const int m = m_base + qt;
                const int h = (s & 1) ? h_hi : h_lo;
                const float inv_l = 1.0f / lw[s];
                const MgGF * gh = (const MgGF *)qkvg + (size_t)m * (size_t)qkvg_stride + (size_t)(gate_offset + h * 128);
                MgGFW * oh = (MgGFW *)out_gated + (size_t)m * (size_t)q_dim + (size_t)h * 128;
                oh[lane]      = (a[s][0] * inv_l) * pf_rcp(1.0f + pf_expf(-gh[lane]));
                oh[lane + 32] = (a[s][1] * inv_l) * pf_rcp(1.0f + pf_expf(-gh[lane + 32]));
                oh[lane + 64] = (a[s][2] * inv_l) * pf_rcp(1.0f + pf_expf(-gh[lane + 64]));
                oh[lane + 96] = (a[s][3] * inv_l) * pf_rcp(1.0f + pf_expf(-gh[lane + 96]));
            }
        }
        return;
    }

    // General G fallback (e.g., synthetic tests with G = 2 or arbitrary G = nh / nkv).
    for (int qt = 0; qt < m_cnt; qt++) {
        const int m = m_base + qt;
        const int pq = p0 + qt;
        const int loq = IS_GLOBAL ? 0 : max(0, pq - (window - 1));
        for (int hg0 = 0; hg0 < G; hg0 += 8) {
            const int hg = hg0 + wave;
            const bool active = (hg < G);
            const int h = kv * G + (active ? hg : 0);
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            if (active) {
                const MgGF * qh = (const MgGF *)qkvg + (size_t)m * (size_t)qkvg_stride + (size_t)h * 128;
                q0 = qh[lane];
                q1 = qh[lane + 32];
                q2 = qh[lane + 64];
                q3 = qh[lane + 96];
            }
            float mw = -INFINITY, lw = 0.0f;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

            for (int kp_base = loq; kp_base <= pq; kp_base += TK) {
                const int nt = min(TK, pq - kp_base + 1);
                load_tile(kp_base, nt);
                __syncthreads();
                if (active) {
                    for (int t = 0; t < nt; t++) {
                        float dot = q0 * sK[t][lane];
                        dot = __builtin_fmaf(q1, sK[t][lane + 32], dot);
                        dot = __builtin_fmaf(q2, sK[t][lane + 64], dot);
                        dot = __builtin_fmaf(q3, sK[t][lane + 96], dot);
                        const float sc = fq4_wsum_f32(dot) * scale;
                        const float mn = fmaxf(mw, sc);
                        const float alpha = (lw > 0.0f) ? expf(mw - mn) : 0.0f;
                        const float prob = expf(sc - mn);
                        mw = mn;
                        lw = __builtin_fmaf(lw, alpha, prob);
                        a0 = __builtin_fmaf(a0, alpha, prob * sV[t][lane]);
                        a1 = __builtin_fmaf(a1, alpha, prob * sV[t][lane + 32]);
                        a2 = __builtin_fmaf(a2, alpha, prob * sV[t][lane + 64]);
                        a3 = __builtin_fmaf(a3, alpha, prob * sV[t][lane + 96]);
                    }
                }
                __syncthreads();
            }

            if (active) {
                const float inv_l = 1.0f / lw;
                const MgGF * gh = (const MgGF *)qkvg + (size_t)m * (size_t)qkvg_stride + (size_t)(gate_offset + h * 128);
                MgGFW * oh = (MgGFW *)out_gated + (size_t)m * (size_t)q_dim + (size_t)h * 128;
                oh[lane]      = (a0 * inv_l) * pf_rcp(1.0f + pf_expf(-gh[lane]));
                oh[lane + 32] = (a1 * inv_l) * pf_rcp(1.0f + pf_expf(-gh[lane + 32]));
                oh[lane + 64] = (a2 * inv_l) * pf_rcp(1.0f + pf_expf(-gh[lane + 64]));
                oh[lane + 96] = (a3 * inv_l) * pf_rcp(1.0f + pf_expf(-gh[lane + 96]));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
pf_mg_attn_swa(const float * qkvg, const uint16_t * ring, float * out_gated,
               int pos0, int M, int nh, int nkv, int qkvg_stride,
               int gate_offset, int window, uint32_t ring_mask, float scale)
{
    pf_mg_attn_body<false>(qkvg, ring, out_gated, pos0, M, nh, nkv, qkvg_stride,
                          gate_offset, window, ring_mask, scale);
}

extern "C" __global__ void __launch_bounds__(256)
pf_mg_attn_global(const float * qkvg, const uint8_t * cache, float * out_gated,
                  int pos0, int M, int nh, int nkv, int qkvg_stride,
                  int gate_offset, float scale)
{
    pf_mg_attn_body<true>(qkvg, cache, out_gated, pos0, M, nh, nkv, qkvg_stride,
                         gate_offset, 0, 0u, scale);
}

// =================================================================================================
// 6. pf_mg_quant_rtne: quantize fp32 [M, K] (e.g. fused gated attention output) -> RTNE int8
// =================================================================================================
// Grid: (M,), block: 256.
extern "C" __global__ void __launch_bounds__(256)
pf_mg_quant_rtne(const float * h_in, int8_t * qa_out, MgActMeta * meta_out, int M, int K)
{
    __shared__ uint32_t s_lds[640];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const MgGF * hi = (const MgGF *)h_in + (size_t)m * (size_t)K;
    MgGI8W * qo = (MgGI8W *)qa_out + (size_t)m * (size_t)K;
    MgActMeta * mo = meta_out + m;

    const MgGF4 * h4 = (const MgGF4 *)hi;
    const int K4 = K >> 2;
    float amax = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const float4 v = h4[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = pf_wg_max_f32(amax, wave, lane, s_lds);
    pf_quantize_token_rtne(hi, amax, K, qo, mo, tid, wave, lane, s_lds);
}

// =================================================================================================
// 7. pf_mg_swiglu_quant: silu(gate) * up -> RTNE int8 + MgActMeta (safe in-place h_tmp == gu_out!)
// =================================================================================================
// Grid: (M,), block: 256.
// Reads gu_out[m, 0..ffn) and gu_out[m, ffn..2*ffn), writes h_tmp[m, 0..ffn) (or gu_out[m, 0..ffn)
// when h_tmp == nullptr).
extern "C" __global__ void __launch_bounds__(256)
pf_mg_swiglu_quant(float * gu_out, float * h_tmp, int8_t * qa_out, MgActMeta * meta_out,
                   int M, int ffn)
{
    __shared__ uint32_t s_lds[640];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float * gu = gu_out + (size_t)m * (size_t)(2 * ffn);
    float * ht = h_tmp ? (h_tmp + (size_t)m * (size_t)ffn) : gu;
    MgGI8W * qo = (MgGI8W *)qa_out + (size_t)m * (size_t)ffn;
    MgActMeta * mo = meta_out + m;

    const MgGF4 * g4 = (const MgGF4 *)gu;
    const MgGF4 * u4 = (const MgGF4 *)(gu + ffn);
    MgGF4W * h4 = (MgGF4W *)ht;
    const int K4 = ffn >> 2;
    float amax = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const float4 gv = g4[i];
        const float4 uv = u4[i];
        float4 ov;
        ov.x = (gv.x * pf_rcp(1.0f + pf_expf(-gv.x))) * uv.x;
        ov.y = (gv.y * pf_rcp(1.0f + pf_expf(-gv.y))) * uv.y;
        ov.z = (gv.z * pf_rcp(1.0f + pf_expf(-gv.z))) * uv.z;
        ov.w = (gv.w * pf_rcp(1.0f + pf_expf(-gv.w))) * uv.w;
        h4[i] = ov;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
    }
    amax = pf_wg_max_f32(amax, wave, lane, s_lds);
    pf_quantize_token_rtne((const MgGF *)ht, amax, ffn, qo, mo, tid, wave, lane, s_lds);
}

// =================================================================================================
// 8. pf_mg_gate_quant: standalone attn_out * sigmoid(gate) -> RTNE int8 + MgActMeta (for unit tests)
// =================================================================================================
// Grid: (M,), block: 256.
extern "C" __global__ void __launch_bounds__(256)
pf_mg_gate_quant(const float * attn_out, const float * qkvg, float * h_tmp,
                 int8_t * qa_out, MgActMeta * meta_out,
                 int M, int q_dim, int qkvg_stride, int gate_offset)
{
    __shared__ uint32_t s_lds[640];
    const int m = (int)blockIdx.x;
    if (m >= M) return;
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const MgGF4 * a4 = (const MgGF4 *)(attn_out + (size_t)m * (size_t)q_dim);
    const MgGF4 * g4 = (const MgGF4 *)(qkvg + (size_t)m * (size_t)qkvg_stride + (size_t)gate_offset);
    MgGF4W * h4 = (MgGF4W *)(h_tmp + (size_t)m * (size_t)q_dim);
    MgGI8W * qo = (MgGI8W *)qa_out + (size_t)m * (size_t)q_dim;
    MgActMeta * mo = meta_out + m;

    const int K4 = q_dim >> 2;
    float amax = 0.0f;
    for (int i = tid; i < K4; i += 256) {
        const float4 av = a4[i];
        const float4 gv = g4[i];
        float4 ov;
        ov.x = av.x * pf_rcp(1.0f + pf_expf(-gv.x));
        ov.y = av.y * pf_rcp(1.0f + pf_expf(-gv.y));
        ov.z = av.z * pf_rcp(1.0f + pf_expf(-gv.z));
        ov.w = av.w * pf_rcp(1.0f + pf_expf(-gv.w));
        h4[i] = ov;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w))));
    }
    amax = pf_wg_max_f32(amax, wave, lane, s_lds);
    pf_quantize_token_rtne((const MgGF *)(h_tmp + (size_t)m * (size_t)q_dim), amax, q_dim, qo, mo, tid, wave, lane, s_lds);
}
