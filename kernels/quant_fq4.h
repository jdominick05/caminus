// fractional_q4 (g=256 weights, g=32 global NoPE KV) and dynamic symmetric RTNE INT8 activation
// primitives for AMD RDNA3 (gfx1100, wave32).
//
// Shared by:
//   - Muse-Glimmer-1.5-30B-INT4 target (W4A8 sudot4 + g=32 FQ4 global KV, #512)
//   - Muse-Glimmer-1.5-30B-INT4 official DFlash-2 drafter (W4A16 weight-only FQ4 g=256, #515)
//
// Repacked weight layout (repack_fq4_sudot4 in python/caminus/ref_muse_glimmer.py):
//   Raw safetensors uint8 [N, K/2] packs even col in low nibble, odd col in high nibble.
//   Repacked uint32 [N, K/8] packs 8 consecutive cols k..k+7 into 1 uint32 w:
//     byte j (0..3) = q[k + j] | (q[k + 4 + j] << 4)
//   so (w & 0x0F0F0F0F) holds contiguous [q0,q1,q2,q3] and ((w >> 4) & 0x0F0F0F0F) holds
//   contiguous [q4,q5,q6,q7]. One Wave32 (32 lanes x 8 cols) covers exactly one 256-col group!
//   Scales and offsets (fp16 [N, K/256]) are interleaved into uint32 [N, K/256] (low 16b = scale,
//   high 16b = offset) for single-instruction uniform loads.
#pragma once
#include <stdint.h>

#define FQ4_WEIGHT_GROUP 256
#define FQ4_KV_GROUP     32
#define MG_MAX_GROUPS    80     // K=19968 -> 78 groups; padded to 80 for 16-byte alignment
#define MG_MAX_VER_T     16     // max tokens per verify pass (DFlash-2 block_size = 16)

struct MgActMeta {
    float act_scale;                // float(fp16(max(amax / 127.0, 2^-24)))
    int32_t ngroups;                // K / 256
    int32_t sum_qa[MG_MAX_GROUPS];  // exact int32 per-group sum of qa codes
    int32_t pad[2];                 // 16-byte struct alignment
};
static_assert(sizeof(MgActMeta) == 336, "MgActMeta must be 336 bytes");

// Global NoPE KV head (128 dims = 4 groups of 32): 64 B packed uint4 + 16 B interleaved fp16 (scale, offset).
struct MgKvFq4Head {
    uint32_t packed[16];  // 4 groups x 4 uint32 (low nibble even col, high nibble odd col)
    uint32_t so[4];       // 4 groups x (fp16 scale | fp16 offset << 16)
};
static_assert(sizeof(MgKvFq4Head) == 80, "MgKvFq4Head must be 80 bytes");

// One global NoPE KV position for 2 KV heads (K then V): 320 bytes (64-byte aligned).
struct MgKvFq4Row {
    MgKvFq4Head k[2];
    MgKvFq4Head v[2];
};
static_assert(sizeof(MgKvFq4Row) == 320, "MgKvFq4Row must be 320 bytes");

typedef __attribute__((address_space(1))) const uint32_t MgGU32;
typedef __attribute__((address_space(1))) uint32_t MgGU32W;
typedef __attribute__((address_space(1))) const uint16_t MgGU16;
typedef __attribute__((address_space(1))) uint16_t MgGU16W;
typedef __attribute__((address_space(1))) const uint8_t MgGU8;
typedef __attribute__((address_space(1))) uint8_t MgGU8W;
typedef __attribute__((address_space(1))) const int2 MgGI2;
typedef __attribute__((address_space(1))) const u32x4 MgGU32x4;
typedef __attribute__((address_space(1))) const float MgGF;
typedef __attribute__((address_space(1))) float MgGFW;
typedef __attribute__((address_space(1))) const _Float16 MgGF16;
typedef __attribute__((address_space(1))) _Float16 MgGF16W;
typedef __attribute__((address_space(1))) int8_t MgGI8W;

// ---- Wave32 XOR-butterfly reductions (zero LDS round-trips on gfx1100) ----

template <int KIND>  // 0 = sum, 1 = max, 2 = min
__device__ __forceinline__ float fq4_wred_f32(float x) {
    unsigned lo = 0x76543210u, hi = 0xfedcba98u;
    asm volatile("" : "+s"(lo), "+s"(hi));
    auto combine = [](float a, float b) -> float {
        if constexpr (KIND == 0) return a + b;
        else if constexpr (KIND == 1) return fmaxf(a, b);
        else return fminf(a, b);
    };
    const unsigned u = __builtin_bit_cast(unsigned, x);
    float y = __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, lo, hi, false, false));
    x = combine(x, y);
    int xi = __builtin_bit_cast(int, x);
    y = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(xi, xi, 0x168, 0xf, 0xf, false));
    x = combine(x, y);
    xi = __builtin_bit_cast(int, x);
    y = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(xi, xi, 0x164, 0xf, 0xf, false));
    x = combine(x, y);
    xi = __builtin_bit_cast(int, x);
    y = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(xi, xi, 0x162, 0xf, 0xf, false));
    x = combine(x, y);
    xi = __builtin_bit_cast(int, x);
    y = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(xi, xi, 0x161, 0xf, 0xf, false));
    x = combine(x, y);
    return x;
}

__device__ __forceinline__ float fq4_wsum_f32(float x) { return fq4_wred_f32<0>(x); }
__device__ __forceinline__ float fq4_wmax_f32(float x) { return fq4_wred_f32<1>(x); }
__device__ __forceinline__ float fq4_wmin_f32(float x) { return fq4_wred_f32<2>(x); }

__device__ __forceinline__ int32_t fq4_wsum_i32(int32_t x) {
    unsigned lo = 0x76543210u, hi = 0xfedcba98u;
    asm volatile("" : "+s"(lo), "+s"(hi));
    x += (int32_t)__builtin_amdgcn_permlanex16((unsigned)x, (unsigned)x, lo, hi, false, false);
    x += __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, false);
    x += __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, false);
    x += __builtin_amdgcn_update_dpp(x, x, 0x162, 0xf, 0xf, false);
    x += __builtin_amdgcn_update_dpp(x, x, 0x161, 0xf, 0xf, false);
    return x;
}

// ---- Scalar conversion & quantization helpers ----

__device__ __forceinline__ float fq4_from_bf16(uint16_t u) {
    return __builtin_bit_cast(float, ((uint32_t)u) << 16);
}

__device__ __forceinline__ void fq4_unpack_so(uint32_t so, float & sc, float & off) {
    sc  = (float)__builtin_bit_cast(_Float16, (uint16_t)(so & 0xFFFFu));
    off = (float)__builtin_bit_cast(_Float16, (uint16_t)(so >> 16));
}

__device__ __forceinline__ uint32_t fq4_pack_so(_Float16 sc, _Float16 off) {
    return (uint32_t)__builtin_bit_cast(uint16_t, sc)
         | ((uint32_t)__builtin_bit_cast(uint16_t, off) << 16);
}

// Dynamic symmetric RTNE INT8 scale: fp16(max(amax / 127.0, 2^-24)) -> float32.
__device__ __forceinline__ float fq4_rtne_i8_scale(float amax) {
    const _Float16 s16 = (_Float16)fmaxf(amax / 127.0f, 0x1.0p-24f);
    return (float)s16;
}

// Dynamic symmetric RTNE INT8 code: clamp(rintf(x / scale), -127, 127).
__device__ __forceinline__ int32_t fq4_rtne_i8(float x, float scale) {
    return (int32_t)fminf(fmaxf(rintf(x / scale), -127.0f), 127.0f);
}

// ---- W4A8 8-element sudot4 primitives (1 lane of a 256-col group) ----

__device__ __forceinline__ int32_t fq4_dot8_i32(int2 a, uint32_t w, uint32_t mask0f) {
    int32_t d = __builtin_amdgcn_sudot4(true, a.x, false, (int)(w & mask0f), 0, false);
    d = __builtin_amdgcn_sudot4(true, a.y, false, (int)((w >> 4) & mask0f), d, false);
    return d;
}

__device__ __forceinline__ int32_t fq4_sum8_i32(int2 a) {
    int32_t s = __builtin_amdgcn_sudot4(true, a.x, true, 0x01010101, 0, false);
    s = __builtin_amdgcn_sudot4(true, a.y, true, 0x01010101, s, false);
    return s;
}

// Per-group exact int32 dot product using precomputed sum_qa[g] (useful for WMMA/verification).
__device__ __forceinline__ float fq4_group256_i32(int2 a, uint32_t w, uint32_t so, int32_t sum_qa_g, uint32_t mask0f) {
    const int32_t dot_g = fq4_wsum_i32(fq4_dot8_i32(a, w, mask0f));
    float sc, off;
    fq4_unpack_so(so, sc, off);
    return sc * __builtin_fmaf(off, (float)sum_qa_g, (float)dot_g);
}

// ---- W4A16 8-element primitives (FP16 or BF16 activations, reusable by #515 DFlash-2) ----

__device__ __forceinline__ float fq4_dot8_a16(u32x4 xvec, uint32_t w, bool is_bf16, float & sx8) {
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const uint32_t pair = xvec[j];
        const uint16_t lo16 = (uint16_t)(pair & 0xFFFFu);
        const uint16_t hi16 = (uint16_t)(pair >> 16);
        if (is_bf16) {
            x[2 * j + 0] = fq4_from_bf16(lo16);
            x[2 * j + 1] = fq4_from_bf16(hi16);
        } else {
            x[2 * j + 0] = (float)__builtin_bit_cast(_Float16, lo16);
            x[2 * j + 1] = (float)__builtin_bit_cast(_Float16, hi16);
        }
    }
    sx8 = (x[0] + x[1]) + (x[2] + x[3]) + (x[4] + x[5]) + (x[6] + x[7]);
    float d = 0.0f;
    d = __builtin_fmaf((float)(w & 0xFu),         x[0], d);
    d = __builtin_fmaf((float)((w >>  8) & 0xFu), x[1], d);
    d = __builtin_fmaf((float)((w >> 16) & 0xFu), x[2], d);
    d = __builtin_fmaf((float)((w >> 24) & 0xFu), x[3], d);
    d = __builtin_fmaf((float)((w >>  4) & 0xFu), x[4], d);
    d = __builtin_fmaf((float)((w >> 12) & 0xFu), x[5], d);
    d = __builtin_fmaf((float)((w >> 20) & 0xFu), x[6], d);
    d = __builtin_fmaf((float)((w >> 28) & 0xFu), x[7], d);
    return d;
}

// ---- Global NoPE fractional_q4 g=32 KV quant / dequant helpers ----

// Wave32 quantizes 32 elements (1 lane per element) into 16 packed bytes (4 uint32) + 1 so uint32.
__device__ __forceinline__ void fq4_kv_quant_group32(float x, int lane, MgGU8W * dst_bytes, MgGU32W * dst_so) {
    const float lo = fq4_wmin_f32(x);
    const float hi = fq4_wmax_f32(x);
    const float diff = hi - lo;
    const float span = (diff > 0.0f) ? diff : fabsf(hi);
    const _Float16 sc16 = (_Float16)fmaxf(span / 15.0f, 0x1.0p-24f);
    const float sc = (float)sc16;
    const float off_clamped = fminf(fmaxf(lo / sc, -65504.0f), 65504.0f);
    const _Float16 off16 = (_Float16)off_clamped;
    const float off = (float)off16;
    const uint32_t q = (uint32_t)(int)fminf(fmaxf(rintf(x / sc - off), 0.0f), 15.0f);
    // Pair even lane (low nibble) with odd lane (high nibble) via XOR-1 shuffle.
    const uint32_t q_peer = (uint32_t)__shfl_xor((int)q, 1, 32);
    if ((lane & 1) == 0) {
        dst_bytes[lane >> 1] = (uint8_t)(q | (q_peer << 4));
    }
    if (lane == 0) {
        *dst_so = fq4_pack_so(sc16, off16);
    }
}

// Dequantize lane's 4 dimensions (l, l+32, l+64, l+96) from one MgKvFq4Head (80 bytes).
__device__ __forceinline__ void fq4_kv_dequant_lane4(const MgKvFq4Head * head, int lane,
                                                     float & v0, float & v1, float & v2, float & v3) {
    const MgGU8 * bytes = (const MgGU8 *)(uintptr_t)head->packed;
    const MgGU32 * so = (const MgGU32 *)(uintptr_t)head->so;
    const int bidx = lane >> 1;
    const int shift = (lane & 1) << 2;
    float sc, off;
    fq4_unpack_so(so[0], sc, off);
    v0 = ((float)((bytes[0  + bidx] >> shift) & 0xFu) + off) * sc;
    fq4_unpack_so(so[1], sc, off);
    v1 = ((float)((bytes[16 + bidx] >> shift) & 0xFu) + off) * sc;
    fq4_unpack_so(so[2], sc, off);
    v2 = ((float)((bytes[32 + bidx] >> shift) & 0xFu) + off) * sc;
    fq4_unpack_so(so[3], sc, off);
    v3 = ((float)((bytes[48 + bidx] >> shift) & 0xFu) + off) * sc;
}

// ---- Output epilogue (optional output_multiplier already folded into total_scale + optional softcap) ----

__device__ __forceinline__ float fq4_epilogue(float v, float total_scale, float softcap) {
    v *= total_scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    return v;
}

// ---- W4A8 fractional_q4 g=256 GEMV (T = 1, 4/2/1-row/wave software-pipelined, zero LDS) ----

__device__ __forceinline__ void fq4_mv_w4a8_t1(const MgGU32 * W, const MgGU32 * SO,
                                               const MgGI2 * qa2, const MgActMeta * meta,
                                               MgGFW * out, int N, int K, int r0, int r1,
                                               float rs, float softcap) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int G = K >> 8;
    int K8 = K >> 3;
    asm volatile("" : "+s"(G), "+s"(K8));
    const float total_scale = __builtin_bit_cast(
        float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, meta->act_scale * rs)));
    uint32_t mask0f = 0x0F0F0F0Fu;
    asm volatile("" : "+s"(mask0f));

    int base_r = r0;
    const int s1 = K8, s2 = K8 * 2, s3 = K8 * 3;
    const int g1 = G, g2 = G * 2, g3 = G * 3;

    // 1. 4 rows per wave (32 rows per pass across 8 waves), software-pipelined across groups g.
    for (; base_r + 32 <= r1; base_r += 32) {
        const int row = base_r + wave * 4;
        const MgGU32 * wb = W + (size_t)row * (size_t)K8;
        const MgGU32 * sb = SO + (size_t)row * (size_t)G;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int2 cur_a = qa2[lane];
        uint32_t cw0 = wb[lane], cw1 = wb[s1 + lane], cw2 = wb[s2 + lane], cw3 = wb[s3 + lane];
        uint32_t cs0 = sb[0], cs1 = sb[g1], cs2 = sb[g2], cs3 = sb[g3];
        for (int g = 1; g < G; g++) {
            const int kl = g * 32 + lane;
            const int2 nxt_a = qa2[kl];
            const uint32_t nw0 = wb[kl], nw1 = wb[s1 + kl], nw2 = wb[s2 + kl], nw3 = wb[s3 + kl];
            const uint32_t ns0 = sb[g], ns1 = sb[g1 + g], ns2 = sb[g2 + g], ns3 = sb[g3 + g];
            const float sa = (float)fq4_sum8_i32(cur_a);
            float sc, off;
            fq4_unpack_so(cs0, sc, off);
            acc0 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw0, mask0f)), acc0);
            fq4_unpack_so(cs1, sc, off);
            acc1 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw1, mask0f)), acc1);
            fq4_unpack_so(cs2, sc, off);
            acc2 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw2, mask0f)), acc2);
            fq4_unpack_so(cs3, sc, off);
            acc3 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw3, mask0f)), acc3);
            cur_a = nxt_a;
            cw0 = nw0; cw1 = nw1; cw2 = nw2; cw3 = nw3;
            cs0 = ns0; cs1 = ns1; cs2 = ns2; cs3 = ns3;
        }
        {
            const float sa = (float)fq4_sum8_i32(cur_a);
            float sc, off;
            fq4_unpack_so(cs0, sc, off);
            acc0 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw0, mask0f)), acc0);
            fq4_unpack_so(cs1, sc, off);
            acc1 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw1, mask0f)), acc1);
            fq4_unpack_so(cs2, sc, off);
            acc2 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw2, mask0f)), acc2);
            fq4_unpack_so(cs3, sc, off);
            acc3 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw3, mask0f)), acc3);
        }
        acc0 = fq4_wsum_f32(acc0); acc1 = fq4_wsum_f32(acc1);
        acc2 = fq4_wsum_f32(acc2); acc3 = fq4_wsum_f32(acc3);
        if (lane == 0) {
            out[row + 0] = fq4_epilogue(acc0, total_scale, softcap);
            out[row + 1] = fq4_epilogue(acc1, total_scale, softcap);
            out[row + 2] = fq4_epilogue(acc2, total_scale, softcap);
            out[row + 3] = fq4_epilogue(acc3, total_scale, softcap);
        }
    }

    // 2. 2 rows per wave (16 rows)
    if (base_r + 16 <= r1) {
        const int row = base_r + wave * 2;
        const MgGU32 * wb = W + (size_t)row * (size_t)K8;
        const MgGU32 * sb = SO + (size_t)row * (size_t)G;
        float acc0 = 0.0f, acc1 = 0.0f;
        int2 cur_a = qa2[lane];
        uint32_t cw0 = wb[lane], cw1 = wb[s1 + lane];
        uint32_t cs0 = sb[0], cs1 = sb[g1];
        for (int g = 1; g < G; g++) {
            const int kl = g * 32 + lane;
            const int2 nxt_a = qa2[kl];
            const uint32_t nw0 = wb[kl], nw1 = wb[s1 + kl];
            const uint32_t ns0 = sb[g], ns1 = sb[g1 + g];
            const float sa = (float)fq4_sum8_i32(cur_a);
            float sc, off;
            fq4_unpack_so(cs0, sc, off);
            acc0 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw0, mask0f)), acc0);
            fq4_unpack_so(cs1, sc, off);
            acc1 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw1, mask0f)), acc1);
            cur_a = nxt_a;
            cw0 = nw0; cw1 = nw1;
            cs0 = ns0; cs1 = ns1;
        }
        {
            const float sa = (float)fq4_sum8_i32(cur_a);
            float sc, off;
            fq4_unpack_so(cs0, sc, off);
            acc0 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw0, mask0f)), acc0);
            fq4_unpack_so(cs1, sc, off);
            acc1 = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(cur_a, cw1, mask0f)), acc1);
        }
        acc0 = fq4_wsum_f32(acc0); acc1 = fq4_wsum_f32(acc1);
        if (lane == 0) {
            out[row + 0] = fq4_epilogue(acc0, total_scale, softcap);
            out[row + 1] = fq4_epilogue(acc1, total_scale, softcap);
        }
        base_r += 16;
    }

    // 3. Remaining 1..15 rows (1 row per wave)
    for (; base_r < r1; base_r += 8) {
        const int row = base_r + wave;
        if (row < r1) {
            const MgGU32 * wb = W + (size_t)row * (size_t)K8;
            const MgGU32 * sb = SO + (size_t)row * (size_t)G;
            float acc = 0.0f;
            for (int g = 0; g < G; g++) {
                const int kl = g * 32 + lane;
                const int2 a = qa2[kl];
                const float sa = (float)fq4_sum8_i32(a);
                float sc, off;
                fq4_unpack_so(sb[g], sc, off);
                acc = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)fq4_dot8_i32(a, wb[kl], mask0f)), acc);
            }
            acc = fq4_wsum_f32(acc);
            if (lane == 0) out[row] = fq4_epilogue(acc, total_scale, softcap);
        }
    }
}

// ---- W4A8 fractional_q4 g=256 multi-token GEMM (T = 1..16, single weight read, bitwise T=1) ----

__device__ __forceinline__ void fq4_mv_w4a8_mt(const MgGU32 * W, const MgGU32 * SO,
                                               const MgGI2 * qa2, const MgActMeta * meta,
                                               MgGFW * out, int N, int K, int r0, int r1,
                                               int T, float rs, float softcap) {
    if (T <= 1) {
        fq4_mv_w4a8_t1(W, SO, qa2, meta, out, N, K, r0, r1, rs, softcap);
        return;
    }
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int G = K >> 8;
    int K8 = K >> 3;
    asm volatile("" : "+s"(G), "+s"(K8));
    uint32_t mask0f = 0x0F0F0F0Fu;
    asm volatile("" : "+s"(mask0f));

    for (int base_r = r0; base_r < r1; base_r += 8) {
        const int row = base_r + wave;
        if (row >= r1) break;
        const MgGU32 * wb = W + (size_t)row * (size_t)K8;
        const MgGU32 * sb = SO + (size_t)row * (size_t)G;
        // Process in strips of up to 8 tokens to keep VGPRs well under 96 even for T=16.
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = min(8, T - t0);
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int g = 0; g < G; g++) {
                const int kl = g * 32 + lane;
                const uint32_t w = wb[kl];
                float sc, off;
                fq4_unpack_so(sb[g], sc, off);
                const uint32_t lo = w & mask0f;
                const uint32_t hi = (w >> 4) & mask0f;
#pragma unroll 1
                for (int dt = 0; dt < nt; dt++) {
                    const int2 a = qa2[(size_t)(t0 + dt) * (size_t)K8 + kl];
                    const float sa = (float)fq4_sum8_i32(a);
                    int32_t d = __builtin_amdgcn_sudot4(true, a.x, false, (int)lo, 0, false);
                    d = __builtin_amdgcn_sudot4(true, a.y, false, (int)hi, d, false);
                    acc[dt] = __builtin_fmaf(sc, __builtin_fmaf(off, sa, (float)d), acc[dt]);
                }
            }
            for (int dt = 0; dt < nt; dt++) {
                const float v = fq4_wsum_f32(acc[dt]);
                if (lane == 0) {
                    const float total_scale = meta[t0 + dt].act_scale * rs;
                    out[(size_t)(t0 + dt) * (size_t)N + row] = fq4_epilogue(v, total_scale, softcap);
                }
            }
        }
    }
}

// ---- W4A16 fractional_q4 g=256 GEMV/GEMM (for #515 official DFlash-2 assistant, FP16/BF16 act) ----

__device__ __forceinline__ void fq4_mv_w4a16(const MgGU32 * W, const MgGU32 * SO,
                                             const MgGU32x4 * xvec, MgGFW * out,
                                             int N, int K, int r0, int r1,
                                             int T, bool is_bf16, float rs, float softcap) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int G = K >> 8;
    int K8 = K >> 3;
    asm volatile("" : "+s"(G), "+s"(K8));

    for (int base_r = r0; base_r < r1; base_r += 8) {
        const int row = base_r + wave;
        if (row >= r1) break;
        const MgGU32 * wb = W + (size_t)row * (size_t)K8;
        const MgGU32 * sb = SO + (size_t)row * (size_t)G;
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = min(8, T - t0);
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int g = 0; g < G; g++) {
                const int kl = g * 32 + lane;
                const uint32_t w = wb[kl];
                float sc, off;
                fq4_unpack_so(sb[g], sc, off);
#pragma unroll 1
                for (int dt = 0; dt < nt; dt++) {
                    const u32x4 xv = xvec[(size_t)(t0 + dt) * (size_t)K8 + kl];
                    float sx8;
                    const float d8 = fq4_dot8_a16(xv, w, is_bf16, sx8);
                    acc[dt] = __builtin_fmaf(sc, __builtin_fmaf(off, sx8, d8), acc[dt]);
                }
            }
            for (int dt = 0; dt < nt; dt++) {
                const float v = fq4_wsum_f32(acc[dt]);
                if (lane == 0) {
                    out[(size_t)(t0 + dt) * (size_t)N + row] = fq4_epilogue(v, rs, softcap);
                }
            }
        }
    }
}
