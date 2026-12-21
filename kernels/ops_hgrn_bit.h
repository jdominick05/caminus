// HGRNBit (MMfreeLM-2.7B) decode ops for the persistent K3 engine (kernels/dec_hgrn_bit.hip).
// Ops 60..66: standalone building blocks (kept for unit tests and compatibility).
// Ops 67..71: fused register-cached vectorized glue ops (float2/float4, hardware v_exp_f32 + v_rcp_f32)
// + 3-branch fused matvec (OP_BIT_MV3) + optimized OP_BIT_MV with 4/2/1-row/wave software-pipelined loops,
// intra-WG K-split (rpt <= 4), and 1-round balanced grid partitioning (sg.work == 1).
// All ops share one 128-byte LDS buffer (HGRN_RED[32]) with 0 VGPR spills, 0 SGPR spills, and 0 scratch.
#pragma once
#include <stdint.h>

enum {
    OP_HGRN_EMB            = 60,
    OP_HGRN_ADD_RMS        = 61,
    OP_BIT_QUANT           = 62,
    OP_BIT_MV              = 63,
    OP_HGRN_STEP           = 64,
    OP_HGRN_GNORM          = 65,
    OP_HGRN_SWIGLU         = 66,
    OP_HGRN_ADD_RMS_QUANT  = 67,
    OP_HGRN_ADD_RMS_QUANT3 = 68,
    OP_HGRN_RECURR_QUANT   = 69,
    OP_HGRN_SWIGLU_QUANT   = 70,
    OP_BIT_MV3             = 71,
    OP_HGRN_ARGMAX         = 72,
};

struct HgrnActMeta {
    float act_scale;
    int32_t sum_qa;
};
static_assert(sizeof(HgrnActMeta) == 8, "HgrnActMeta must be 8 bytes");

struct HgrnQ3Desc {
    const float * norm_w[3];
    int8_t * qa_out[3];
    HgrnActMeta * meta_out[3];
};
static_assert(sizeof(HgrnQ3Desc) == 72, "HgrnQ3Desc must be 72 bytes");

struct HgrnRecurrDesc {
    const float * i_in;
    const float * f_in;
    const float * g_in;
    const float * lb_in;
    float * h_cur;
    float * h_next;
    const float * g_norm_w;
    const float * o_norm_w;
    int8_t * qa_out;
    HgrnActMeta * meta_out;
    const int32_t * params;
};
static_assert(sizeof(HgrnRecurrDesc) == 88, "HgrnRecurrDesc must be 88 bytes");

struct HgrnMv3Branch {
    const uint32_t * W;
    const int8_t * qa;
    const HgrnActMeta * meta;
    float * y;
    float alpha;
    int32_t pad;
};
struct HgrnMv3Desc {
    HgrnMv3Branch b[3];
};
static_assert(sizeof(HgrnMv3Branch) == 40, "HgrnMv3Branch must be 40 bytes");
static_assert(sizeof(HgrnMv3Desc) == 120, "HgrnMv3Desc must be 120 bytes");

typedef __attribute__((address_space(1))) const uint32_t HgrnGU32;
typedef __attribute__((address_space(1))) uint32_t HgrnGU32W;
typedef __attribute__((address_space(1))) uint16_t HgrnGU16W;
typedef __attribute__((address_space(1))) const i32x4 HgrnGI32x4;
typedef __attribute__((address_space(1))) const float HgrnGF;
typedef __attribute__((address_space(1))) float HgrnGFW;
typedef __attribute__((address_space(1))) const float2 HgrnGF2;
typedef __attribute__((address_space(1))) float2 HgrnGF2W;
typedef __attribute__((address_space(1))) const float4 HgrnGF4;
typedef __attribute__((address_space(1))) int8_t HgrnGI8W;
typedef __attribute__((address_space(1))) const uint16_t HgrnGU16;
typedef __attribute__((address_space(4))) const HgrnQ3Desc HgrnCQ3Desc;
typedef __attribute__((address_space(4))) const HgrnRecurrDesc HgrnCRecurrDesc;
typedef __attribute__((address_space(4))) const HgrnMv3Desc HgrnCMv3Desc;
typedef __attribute__((address_space(4))) const HgrnMv3Branch HgrnCMv3Branch;

// Shared 128-byte workgroup reduction buffer (32 dwords: 8 waves x 4 rows for K-split or 3 x 8 for QUANT3).
__shared__ uint32_t HGRN_RED[32];

// Hardware v_exp_f32 (~1 ULP on [-88, 88], 1 VALU op, zero branches/I-cache bloat) + exact 5-op hgrn_div_pos.
__device__ __forceinline__ float hgrn_expf(float x) {
    return __builtin_amdgcn_exp2f(fminf(fmaxf(x, -88.0f), 88.0f) * 1.4426950408889634f);
}
// Exact <=0.5-ULP branchless IEEE division a / d for normal d >= 1.0f (5 VALU ops, zero OCML branches).
__device__ __forceinline__ float hgrn_div_pos(float a, float d) {
    float r = __builtin_amdgcn_rcpf(d);
    r = __builtin_fmaf(__builtin_fmaf(-d, r, 1.0f), r, r);
    const float q = a * r;
    const float err = __builtin_fmaf(-d, q, a);
    return __builtin_fmaf(err, r, q);
}
__device__ __forceinline__ float hgrn_sigmoid(float x) {
    return hgrn_div_pos(1.0f, 1.0f + hgrn_expf(-x));
}
__device__ __forceinline__ float hgrn_silu(float x) {
    return hgrn_div_pos(x, 1.0f + hgrn_expf(-x));
}
__device__ __forceinline__ float hgrn_rsqrt(float x) {
    return rsqrtf(x);
}
__device__ __forceinline__ int32_t hgrn_q8(float v, float scale) {
    return (int32_t)fminf(fmaxf(roundf(v * scale), -128.0f), 127.0f);
}
__device__ __forceinline__ uint16_t hgrn_pack2_i8(int32_t q0, int32_t q1) {
    return (uint16_t)(((uint32_t)(uint8_t)(int8_t)q0) | (((uint32_t)(uint8_t)(int8_t)q1) << 8));
}
__device__ __forceinline__ uint32_t hgrn_pack4_i8(int32_t q0, int32_t q1, int32_t q2, int32_t q3) {
    return ((uint32_t)(uint8_t)(int8_t)q0)
         | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
         | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
         | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
}

// Wave32 XOR-butterfly reductions using VALU permlanex16 + DPP16 row_xmask (no LDS round trips).
template <bool MAX>
__device__ __forceinline__ float hgrn_wred(float x) {
    unsigned lo = 0x76543210u, hi = 0xfedcba98u;
    asm volatile("" : "+s"(lo), "+s"(hi));
    const unsigned u = __builtin_bit_cast(unsigned, x);
    float y = __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, lo, hi, false, false));
    x = MAX ? fmaxf(x, y) : x + y;
    int xi = __builtin_bit_cast(int, x);
    y = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(xi, xi, 0x168, 0xf, 0xf, false));
    x = MAX ? fmaxf(x, y) : x + y;
    xi = __builtin_bit_cast(int, x);
    y = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(xi, xi, 0x164, 0xf, 0xf, false));
    x = MAX ? fmaxf(x, y) : x + y;
    xi = __builtin_bit_cast(int, x);
    y = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(xi, xi, 0x162, 0xf, 0xf, false));
    x = MAX ? fmaxf(x, y) : x + y;
    xi = __builtin_bit_cast(int, x);
    y = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(xi, xi, 0x161, 0xf, 0xf, false));
    x = MAX ? fmaxf(x, y) : x + y;
    return x;
}
__device__ __forceinline__ float hgrn_wsum(float x) { return hgrn_wred<false>(x); }
__device__ __forceinline__ float hgrn_wmax(float x) { return hgrn_wred<true>(x); }

__device__ __forceinline__ int32_t hgrn_wsum_i32(int32_t x) {
    unsigned lo = 0x76543210u, hi = 0xfedcba98u;
    asm volatile("" : "+s"(lo), "+s"(hi));
    x += (int32_t)__builtin_amdgcn_permlanex16((unsigned)x, (unsigned)x, lo, hi, false, false);
    x += __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, false);
    x += __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, false);
    x += __builtin_amdgcn_update_dpp(x, x, 0x162, 0xf, 0xf, false);
    x += __builtin_amdgcn_update_dpp(x, x, 0x161, 0xf, 0xf, false);
    return x;
}

__device__ __forceinline__ float hgrn_wg_sum(float x, int wave, int lane) {
    x = hgrn_wsum(x);
    if (lane == 0) HGRN_RED[wave] = __builtin_bit_cast(uint32_t, x);
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; w++) tot += __builtin_bit_cast(float, HGRN_RED[w]);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float hgrn_wg_max(float x, int wave, int lane) {
    x = hgrn_wmax(x);
    if (lane == 0) HGRN_RED[wave] = __builtin_bit_cast(uint32_t, x);
    __syncthreads();
    float mx = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; w++) mx = fmaxf(mx, __builtin_bit_cast(float, HGRN_RED[w]));
    __syncthreads();
    return mx;
}

__device__ __forceinline__ void hgrn_wg_finish_meta(int32_t sq, float act_scale, HgrnActMeta * meta,
                                                    int tid, int wave, int lane) {
    sq = hgrn_wsum_i32(sq);
    if (lane == 0) HGRN_RED[wave] = (uint32_t)sq;
    __syncthreads();
    if (tid == 0) {
        int32_t sum_qa = 0;
#pragma unroll
        for (int w = 0; w < 8; w++) sum_qa += (int32_t)HGRN_RED[w];
        meta->act_scale = act_scale;
        meta->sum_qa = sum_qa;
    }
    __syncthreads();
}

// 16-weight 2-bit ternary dot product using 4 gfx11 v_dot4_i32_iu8 (in-place ww >>= 2, SGPR mask).
__device__ __forceinline__ int32_t hgrn_dot16(const i32x4 & a, uint32_t ww, uint32_t mask, int32_t acc) {
    acc = __builtin_amdgcn_sudot4(true, a[0], false, (int)(ww & mask), acc, false);
    ww >>= 2;
    acc = __builtin_amdgcn_sudot4(true, a[1], false, (int)(ww & mask), acc, false);
    ww >>= 2;
    acc = __builtin_amdgcn_sudot4(true, a[2], false, (int)(ww & mask), acc, false);
    ww >>= 2;
    acc = __builtin_amdgcn_sudot4(true, a[3], false, (int)(ww & mask), acc, false);
    return acc;
}

// ---- Unified 2-bit ternary matvec for BOTH OP_BIT_MV (63) and OP_BIT_MV3 (71) ----
// Supports:
//   - sg.work == 0: fixed rows_per_task (rpt <= 4: 8-wave K-split; rpt >= 8: 4/2/1-row/wave row-parallel)
//   - sg.work == 1: 1-round balanced 8-row-stripe grid partition (zero division, zero tail round!)
__device__ __forceinline__ void op_bit_mv_any(const Seg & sg, int t) {
    t = (int)__builtin_amdgcn_readfirstlane(t);
    const uint32_t * W;
    const HgrnGI32x4 * qa_vec;
    const HgrnActMeta * meta;
    HgrnGFW * out;
    float alpha;
    int r0, r1;
    int rpt = sg.rows_per_task;
    int K16 = sg.K >> 4;
    int mode = sg.work;
    asm volatile("" : "+s"(rpt), "+s"(K16), "+s"(mode));

    if (sg.op == OP_BIT_MV3) {
        const int D_br = sg.pad1;
        int br = 0;
        if (mode == 1) {
            const int tpb = sg.pad2 >> 16;
            const int rem = sg.pad2 & 0xFFFF;
            int lt = t;
            if (lt >= tpb) { lt -= tpb; br = 1; if (lt >= tpb) { lt -= tpb; br = 2; } }
            r0 = lt * rpt + min(lt, rem) * 8;
            r1 = r0 + rpt + (lt < rem ? 8 : 0);
        } else {
            r0 = t * rpt;
            if (r0 >= D_br) { r0 -= D_br; br = 1; if (r0 >= D_br) { r0 -= D_br; br = 2; } }
            r1 = min(D_br, r0 + rpt);
        }
        const HgrnCMv3Branch * b = &((HgrnCMv3Desc *)sg.aux)->b[br];
        W = b->W;
        qa_vec = (const HgrnGI32x4 *)b->qa;
        meta = b->meta;
        out = (HgrnGFW *)b->y;
        alpha = b->alpha;
    } else {
        if (mode == 1) {
            const int rem = sg.pad2;
            r0 = t * rpt + min(t, rem) * 8;
            r1 = r0 + rpt + (t < rem ? 8 : 0);
        } else {
            r0 = t * rpt;
            r1 = min(sg.N, r0 + rpt);
        }
        W = (const uint32_t *)sg.W;
        qa_vec = (const HgrnGI32x4 *)sg.a;
        meta = (const HgrnActMeta *)sg.aux;
        out = (HgrnGFW *)sg.y;
        alpha = sg.rs;
    }

    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    const int32_t sum_qa = (int32_t)__builtin_amdgcn_readfirstlane(meta->sum_qa);
    const float total_scale = __builtin_bit_cast(
        float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, alpha * meta->act_scale)));
    uint32_t mask = 0x03030303u;
    asm volatile("" : "+s"(mask));

    if (mode == 0 && rpt <= 4) {
        // Intra-WG K-split across all 8 waves for <= 4 rows/task.
        const int nrows = r1 - r0;
        const HgrnGU32 * wb = (const HgrnGU32 *)(W + (size_t)r0 * (size_t)K16);
        if (nrows == 4) {
            const int s1 = K16, s2 = K16 * 2, s3 = K16 * 3;
            int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
            const int k_first = wave * 32 + lane;
            if (k_first < K16) {
                i32x4 cur_a = qa_vec[k_first];
                uint32_t cw0 = wb[k_first], cw1 = wb[s1 + k_first], cw2 = wb[s2 + k_first], cw3 = wb[s3 + k_first];
                for (int kn = k_first + 256; kn < K16; kn += 256) {
                    const i32x4 nxt_a = qa_vec[kn];
                    const uint32_t nw0 = wb[kn], nw1 = wb[s1 + kn], nw2 = wb[s2 + kn], nw3 = wb[s3 + kn];
                    p0 = hgrn_dot16(cur_a, cw0, mask, p0);
                    p1 = hgrn_dot16(cur_a, cw1, mask, p1);
                    p2 = hgrn_dot16(cur_a, cw2, mask, p2);
                    p3 = hgrn_dot16(cur_a, cw3, mask, p3);
                    cur_a = nxt_a;
                    cw0 = nw0; cw1 = nw1; cw2 = nw2; cw3 = nw3;
                }
                p0 = hgrn_dot16(cur_a, cw0, mask, p0);
                p1 = hgrn_dot16(cur_a, cw1, mask, p1);
                p2 = hgrn_dot16(cur_a, cw2, mask, p2);
                p3 = hgrn_dot16(cur_a, cw3, mask, p3);
            }
            p0 = hgrn_wsum_i32(p0); p1 = hgrn_wsum_i32(p1); p2 = hgrn_wsum_i32(p2); p3 = hgrn_wsum_i32(p3);
            if (lane == 0) {
                HGRN_RED[wave * 4 + 0] = (uint32_t)p0;
                HGRN_RED[wave * 4 + 1] = (uint32_t)p1;
                HGRN_RED[wave * 4 + 2] = (uint32_t)p2;
                HGRN_RED[wave * 4 + 3] = (uint32_t)p3;
            }
            __syncthreads();
            if (tid < 4) {
                int32_t tot = 0;
#pragma unroll
                for (int w = 0; w < 8; w++) tot += (int32_t)HGRN_RED[w * 4 + tid];
                out[r0 + tid] = (float)(tot - sum_qa) * total_scale;
            }
        } else {
            for (int r = 0; r < nrows; r++) {
                const HgrnGU32 * wr = wb + (size_t)r * (size_t)K16;
                int32_t p = 0;
                for (int k = wave * 32 + lane; k < K16; k += 256)
                    p = hgrn_dot16(qa_vec[k], wr[k], mask, p);
                p = hgrn_wsum_i32(p);
                if (lane == 0) HGRN_RED[wave] = (uint32_t)p;
                __syncthreads();
                if (tid == 0) {
                    int32_t tot = 0;
#pragma unroll
                    for (int w = 0; w < 8; w++) tot += (int32_t)HGRN_RED[w];
                    out[r0 + r] = (float)(tot - sum_qa) * total_scale;
                }
                __syncthreads();
            }
        }
        return;
    }

    // Row-parallel over [r0, r1): decompose into 32-row blocks (4 rows/wave), optional 16-row (2 rows/wave),
    // and optional 1..15-row tail (1 row/wave). Zero LDS, zero __syncthreads__, full software pipelining!
    const int s1 = K16, s2 = K16 * 2, s3 = K16 * 3;
    int base_r = r0;

    // 1. Full 32-row chunks (4 contiguous rows/wave)
    const bool w_aligned16 = (((uintptr_t)W & 15u) == 0);
    for (; base_r + 32 <= r1; base_r += 32) {
        const int row = base_r + wave * 4;
        const HgrnGU32 * wb = (const HgrnGU32 *)(W + (size_t)row * (size_t)K16);
        int32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        if (K16 == 160 && w_aligned16) {
            // Specialized K==2560 (640 B/row = 128 u32 as 32x u32x4 + 32 u32 tail):
            // 1) Load 2.5 KB L0-hot qa FIRST so compute starts as soon as row 0's b128 returns (no FIFO wait on all 4 rows!).
            // 2) Only 4x global_load_b128 + 4x global_load_b32 = 8 VMEM weight loads for 2,560 B (2.5x fewer VMEM ops!).
            const i32x4 a0 = qa_vec[lane * 4 + 0];
            const i32x4 a1 = qa_vec[lane * 4 + 1];
            const i32x4 a2 = qa_vec[lane * 4 + 2];
            const i32x4 a3 = qa_vec[lane * 4 + 3];
            const i32x4 a4 = qa_vec[128 + lane];
            typedef __attribute__((address_space(1))) const u32x4 HgrnGU32x4;
            const HgrnGU32x4 * wb4 = (const HgrnGU32x4 *)wb;
            const u32x4 w0 = wb4[lane];
            const u32x4 w1 = wb4[40 + lane];
            const u32x4 w2 = wb4[80 + lane];
            const u32x4 w3 = wb4[120 + lane];
            const uint32_t t0 = wb[128 + lane];
            const uint32_t t1 = wb[288 + lane];
            const uint32_t t2 = wb[448 + lane];
            const uint32_t t3 = wb[608 + lane];
            p0 = hgrn_dot16(a0, w0[0], mask, p0); p0 = hgrn_dot16(a1, w0[1], mask, p0);
            p0 = hgrn_dot16(a2, w0[2], mask, p0); p0 = hgrn_dot16(a3, w0[3], mask, p0);
            p1 = hgrn_dot16(a0, w1[0], mask, p1); p1 = hgrn_dot16(a1, w1[1], mask, p1);
            p1 = hgrn_dot16(a2, w1[2], mask, p1); p1 = hgrn_dot16(a3, w1[3], mask, p1);
            p2 = hgrn_dot16(a0, w2[0], mask, p2); p2 = hgrn_dot16(a1, w2[1], mask, p2);
            p2 = hgrn_dot16(a2, w2[2], mask, p2); p2 = hgrn_dot16(a3, w2[3], mask, p2);
            p3 = hgrn_dot16(a0, w3[0], mask, p3); p3 = hgrn_dot16(a1, w3[1], mask, p3);
            p3 = hgrn_dot16(a2, w3[2], mask, p3); p3 = hgrn_dot16(a3, w3[3], mask, p3);
            p0 = hgrn_dot16(a4, t0, mask, p0);
            p1 = hgrn_dot16(a4, t1, mask, p1);
            p2 = hgrn_dot16(a4, t2, mask, p2);
            p3 = hgrn_dot16(a4, t3, mask, p3);
        } else if (K16 == 432) {
            // Specialized K==6912 (down_proj, 4 rows/wave): 4 wave-uniform SGPR base pointers (zero 64-bit VGPR math!),
            // 2-step pipelined loads (8 weight loads = 1 KB in flight per wave) + unit-stride coalesced qa_vec b128.
            const HgrnGU32 * wb0 = wb;
            const HgrnGU32 * wb1 = wb + 432;
            const HgrnGU32 * wb2 = wb + 864;
            const HgrnGU32 * wb3 = wb + 1296;
            const HgrnGI32x4 * qa = qa_vec;
            i32x4 ca0 = qa[lane], ca1 = qa[32 + lane];
            uint32_t w00 = wb0[lane], w10 = wb1[lane], w20 = wb2[lane], w30 = wb3[lane];
            uint32_t w01 = wb0[32 + lane], w11 = wb1[32 + lane], w21 = wb2[32 + lane], w31 = wb3[32 + lane];
            for (int step = 0; step < 5; step++) {
                wb0 += 64; wb1 += 64; wb2 += 64; wb3 += 64; qa += 64;
                const i32x4 na0 = qa[lane];
                const uint32_t nw00 = wb0[lane], nw10 = wb1[lane], nw20 = wb2[lane], nw30 = wb3[lane];
                p0 = hgrn_dot16(ca0, w00, mask, p0); p1 = hgrn_dot16(ca0, w10, mask, p1);
                p2 = hgrn_dot16(ca0, w20, mask, p2); p3 = hgrn_dot16(ca0, w30, mask, p3);
                const i32x4 na1 = qa[32 + lane];
                const uint32_t nw01 = wb0[32 + lane], nw11 = wb1[32 + lane], nw21 = wb2[32 + lane], nw31 = wb3[32 + lane];
                p0 = hgrn_dot16(ca1, w01, mask, p0); p1 = hgrn_dot16(ca1, w11, mask, p1);
                p2 = hgrn_dot16(ca1, w21, mask, p2); p3 = hgrn_dot16(ca1, w31, mask, p3);
                ca0 = na0; ca1 = na1;
                w00 = nw00; w10 = nw10; w20 = nw20; w30 = nw30;
                w01 = nw01; w11 = nw11; w21 = nw21; w31 = nw31;
            }
            // Drain step 5 (k16=320..383) while prefetching step 6 (k16=384..415)
            wb0 += 64; wb1 += 64; wb2 += 64; wb3 += 64; qa += 64;
            const i32x4 na0 = qa[lane];
            const uint32_t nw00 = wb0[lane], nw10 = wb1[lane], nw20 = wb2[lane], nw30 = wb3[lane];
            p0 = hgrn_dot16(ca0, w00, mask, p0); p1 = hgrn_dot16(ca0, w10, mask, p1);
            p2 = hgrn_dot16(ca0, w20, mask, p2); p3 = hgrn_dot16(ca0, w30, mask, p3);
            p0 = hgrn_dot16(ca1, w01, mask, p0); p1 = hgrn_dot16(ca1, w11, mask, p1);
            p2 = hgrn_dot16(ca1, w21, mask, p2); p3 = hgrn_dot16(ca1, w31, mask, p3);
            p0 = hgrn_dot16(na0, nw00, mask, p0); p1 = hgrn_dot16(na0, nw10, mask, p1);
            p2 = hgrn_dot16(na0, nw20, mask, p2); p3 = hgrn_dot16(na0, nw30, mask, p3);
            if (lane < 16) {
                const i32x4 ta = qa[32 + lane];
                p0 = hgrn_dot16(ta, wb0[32 + lane], mask, p0);
                p1 = hgrn_dot16(ta, wb1[32 + lane], mask, p1);
                p2 = hgrn_dot16(ta, wb2[32 + lane], mask, p2);
                p3 = hgrn_dot16(ta, wb3[32 + lane], mask, p3);
            }
        } else {
            int k0 = 0;
            if (K16 >= 32) {
                i32x4 cur_a = qa_vec[lane];
                uint32_t cw0 = wb[lane], cw1 = wb[s1 + lane], cw2 = wb[s2 + lane], cw3 = wb[s3 + lane];
                for (k0 = 32; k0 + 32 <= K16; k0 += 32) {
                    const int kn = k0 + lane;
                    const i32x4 nxt_a = qa_vec[kn];
                    const uint32_t nw0 = wb[kn], nw1 = wb[s1 + kn], nw2 = wb[s2 + kn], nw3 = wb[s3 + kn];
                    p0 = hgrn_dot16(cur_a, cw0, mask, p0);
                    p1 = hgrn_dot16(cur_a, cw1, mask, p1);
                    p2 = hgrn_dot16(cur_a, cw2, mask, p2);
                    p3 = hgrn_dot16(cur_a, cw3, mask, p3);
                    cur_a = nxt_a;
                    cw0 = nw0; cw1 = nw1; cw2 = nw2; cw3 = nw3;
                }
                p0 = hgrn_dot16(cur_a, cw0, mask, p0);
                p1 = hgrn_dot16(cur_a, cw1, mask, p1);
                p2 = hgrn_dot16(cur_a, cw2, mask, p2);
                p3 = hgrn_dot16(cur_a, cw3, mask, p3);
            }
            if (k0 < K16) {
                const int k = k0 + lane;
                if (k < K16) {
                    const i32x4 a0 = qa_vec[k];
                    p0 = hgrn_dot16(a0, wb[k], mask, p0);
                    p1 = hgrn_dot16(a0, wb[s1 + k], mask, p1);
                    p2 = hgrn_dot16(a0, wb[s2 + k], mask, p2);
                    p3 = hgrn_dot16(a0, wb[s3 + k], mask, p3);
                }
            }
        }
        p0 = hgrn_wsum_i32(p0); p1 = hgrn_wsum_i32(p1); p2 = hgrn_wsum_i32(p2); p3 = hgrn_wsum_i32(p3);
        if (lane == 0) {
            out[row + 0] = (float)(p0 - sum_qa) * total_scale;
            out[row + 1] = (float)(p1 - sum_qa) * total_scale;
            out[row + 2] = (float)(p2 - sum_qa) * total_scale;
            out[row + 3] = (float)(p3 - sum_qa) * total_scale;
        }
    }

    // 2. Remaining 16..31 rows (one 16-row pass, 2 contiguous rows/wave)
    if (base_r + 16 <= r1) {
        const int row = base_r + wave * 2;
        const HgrnGU32 * wb = (const HgrnGU32 *)(W + (size_t)row * (size_t)K16);
        int32_t p0 = 0, p1 = 0;
        if (K16 == 160 && w_aligned16) {
            // Specialized K==2560 (o_proj): 2x b128 + 2x b32 = 4 VMEM weight loads for 1,280 B!
            const i32x4 a0 = qa_vec[lane * 4 + 0];
            const i32x4 a1 = qa_vec[lane * 4 + 1];
            const i32x4 a2 = qa_vec[lane * 4 + 2];
            const i32x4 a3 = qa_vec[lane * 4 + 3];
            const i32x4 a4 = qa_vec[128 + lane];
            typedef __attribute__((address_space(1))) const u32x4 HgrnGU32x4;
            const HgrnGU32x4 * wb4 = (const HgrnGU32x4 *)wb;
            const u32x4 w0 = wb4[lane];
            const u32x4 w1 = wb4[40 + lane];
            const uint32_t t0 = wb[128 + lane];
            const uint32_t t1 = wb[288 + lane];
            p0 = hgrn_dot16(a0, w0[0], mask, p0); p0 = hgrn_dot16(a1, w0[1], mask, p0);
            p0 = hgrn_dot16(a2, w0[2], mask, p0); p0 = hgrn_dot16(a3, w0[3], mask, p0);
            p1 = hgrn_dot16(a0, w1[0], mask, p1); p1 = hgrn_dot16(a1, w1[1], mask, p1);
            p1 = hgrn_dot16(a2, w1[2], mask, p1); p1 = hgrn_dot16(a3, w1[3], mask, p1);
            p0 = hgrn_dot16(a4, t0, mask, p0);
            p1 = hgrn_dot16(a4, t1, mask, p1);
        } else if (K16 == 432 && w_aligned16) {
            // Specialized K==6912 (down_proj, 432 u32 = 108 u32x4 = 3*32 u32x4 + 32 u32 + 16 u32):
            // Issue ALL 6x global_load_b128 + tail b32 upfront from ONE SGPR base pointer (zero loop, zero 64-bit VGPR math!).
            typedef __attribute__((address_space(1))) const u32x4 HgrnGU32x4;
            const HgrnGU32x4 * wb4 = (const HgrnGU32x4 *)wb;
            const i32x4 qa00 = qa_vec[lane * 4 + 0];
            const i32x4 qa01 = qa_vec[lane * 4 + 1];
            const i32x4 qa02 = qa_vec[lane * 4 + 2];
            const i32x4 qa03 = qa_vec[lane * 4 + 3];
            const u32x4 w00 = wb4[0 + lane],   w10 = wb4[108 + lane];
            const u32x4 w01 = wb4[32 + lane],  w11 = wb4[140 + lane];
            const u32x4 w02 = wb4[64 + lane],  w12 = wb4[172 + lane];
            const uint32_t t0a = wb[384 + lane], t1a = wb[816 + lane];
            uint32_t t0b = 0, t1b = 0;
            if (lane < 16) { t0b = wb[416 + lane]; t1b = wb[848 + lane]; }
            // Step 0: k16 = 0..127
            p0 = hgrn_dot16(qa00, w00[0], mask, p0); p1 = hgrn_dot16(qa00, w10[0], mask, p1);
            p0 = hgrn_dot16(qa01, w00[1], mask, p0); p1 = hgrn_dot16(qa01, w10[1], mask, p1);
            p0 = hgrn_dot16(qa02, w00[2], mask, p0); p1 = hgrn_dot16(qa02, w10[2], mask, p1);
            p0 = hgrn_dot16(qa03, w00[3], mask, p0); p1 = hgrn_dot16(qa03, w10[3], mask, p1);
            // Step 1: k16 = 128..255
            const i32x4 qa10 = qa_vec[128 + lane * 4 + 0];
            const i32x4 qa11 = qa_vec[128 + lane * 4 + 1];
            const i32x4 qa12 = qa_vec[128 + lane * 4 + 2];
            const i32x4 qa13 = qa_vec[128 + lane * 4 + 3];
            p0 = hgrn_dot16(qa10, w01[0], mask, p0); p1 = hgrn_dot16(qa10, w11[0], mask, p1);
            p0 = hgrn_dot16(qa11, w01[1], mask, p0); p1 = hgrn_dot16(qa11, w11[1], mask, p1);
            p0 = hgrn_dot16(qa12, w01[2], mask, p0); p1 = hgrn_dot16(qa12, w11[2], mask, p1);
            p0 = hgrn_dot16(qa13, w01[3], mask, p0); p1 = hgrn_dot16(qa13, w11[3], mask, p1);
            // Step 2: k16 = 256..383
            const i32x4 qa20 = qa_vec[256 + lane * 4 + 0];
            const i32x4 qa21 = qa_vec[256 + lane * 4 + 1];
            const i32x4 qa22 = qa_vec[256 + lane * 4 + 2];
            const i32x4 qa23 = qa_vec[256 + lane * 4 + 3];
            p0 = hgrn_dot16(qa20, w02[0], mask, p0); p1 = hgrn_dot16(qa20, w12[0], mask, p1);
            p0 = hgrn_dot16(qa21, w02[1], mask, p0); p1 = hgrn_dot16(qa21, w12[1], mask, p1);
            p0 = hgrn_dot16(qa22, w02[2], mask, p0); p1 = hgrn_dot16(qa22, w12[2], mask, p1);
            p0 = hgrn_dot16(qa23, w02[3], mask, p0); p1 = hgrn_dot16(qa23, w12[3], mask, p1);
            // Tail: k16 = 384..431
            const i32x4 qata = qa_vec[384 + lane];
            p0 = hgrn_dot16(qata, t0a, mask, p0); p1 = hgrn_dot16(qata, t1a, mask, p1);
            if (lane < 16) {
                const i32x4 qatb = qa_vec[416 + lane];
                p0 = hgrn_dot16(qatb, t0b, mask, p0); p1 = hgrn_dot16(qatb, t1b, mask, p1);
            }
        } else {
            int k0 = 0;
            if (K16 >= 32) {
                i32x4 cur_a = qa_vec[lane];
                uint32_t cw0 = wb[lane], cw1 = wb[s1 + lane];
                for (k0 = 32; k0 + 32 <= K16; k0 += 32) {
                    const int kn = k0 + lane;
                    const i32x4 nxt_a = qa_vec[kn];
                    const uint32_t nw0 = wb[kn], nw1 = wb[s1 + kn];
                    p0 = hgrn_dot16(cur_a, cw0, mask, p0);
                    p1 = hgrn_dot16(cur_a, cw1, mask, p1);
                    cur_a = nxt_a; cw0 = nw0; cw1 = nw1;
                }
                p0 = hgrn_dot16(cur_a, cw0, mask, p0);
                p1 = hgrn_dot16(cur_a, cw1, mask, p1);
            }
            if (k0 < K16) {
                const int k = k0 + lane;
                if (k < K16) {
                    const i32x4 a0 = qa_vec[k];
                    p0 = hgrn_dot16(a0, wb[k], mask, p0);
                    p1 = hgrn_dot16(a0, wb[s1 + k], mask, p1);
                }
            }
        }
        p0 = hgrn_wsum_i32(p0); p1 = hgrn_wsum_i32(p1);
        if (lane == 0) {
            out[row + 0] = (float)(p0 - sum_qa) * total_scale;
            out[row + 1] = (float)(p1 - sum_qa) * total_scale;
        }
        base_r += 16;
    }

    // 3. Remaining 1..15 rows (1 row/wave, handles rpt=8, 24, 56, 72, and non-multiple-of-8 tails like N=259)
    for (; base_r < r1; base_r += 8) {
        const int row = base_r + wave;
        if (row < r1) {
            const HgrnGU32 * wb = (const HgrnGU32 *)(W + (size_t)row * (size_t)K16);
            int32_t p0 = 0;
            int k0 = 0;
            if (K16 >= 32) {
                i32x4 cur_a = qa_vec[lane];
                uint32_t cw0 = wb[lane];
                for (k0 = 32; k0 + 32 <= K16; k0 += 32) {
                    const int kn = k0 + lane;
                    const i32x4 nxt_a = qa_vec[kn];
                    const uint32_t nw0 = wb[kn];
                    p0 = hgrn_dot16(cur_a, cw0, mask, p0);
                    cur_a = nxt_a;
                    cw0 = nw0;
                }
                p0 = hgrn_dot16(cur_a, cw0, mask, p0);
            }
            if (k0 < K16) {
                const int k = k0 + lane;
                if (k < K16) p0 = hgrn_dot16(qa_vec[k], wb[k], mask, p0);
            }
            p0 = hgrn_wsum_i32(p0);
            if (lane == 0) out[row] = (float)(p0 - sum_qa) * total_scale;
        }
    }
}

// ---- Fused register-cached vectorized glue ops (67..70) ----

// OP_HGRN_ADD_RMS_QUANT (67): optional x_res += delta, h = rms(x_res)*norm_w1, v = rms(h)*norm_w2 -> int8 qa + meta.
// K == 2560 fast path: stride-256 coalesced burst loads (128 B/wave, bit-identical FP32 reduction order to baseline)
// with norm_w1 & norm_w2 preloaded in Pass 1 (ZERO global loads in Pass 2/3/4!).
__device__ __forceinline__ void op_hgrn_add_rms_quant(const Seg & sg) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int K = sg.K;
    HgrnGFW * x_res = (HgrnGFW *)(uintptr_t)sg.W;
    HgrnGF * delta = (HgrnGF *)sg.a;
    HgrnGF * norm_w1 = (HgrnGF *)sg.gs;
    HgrnGF * norm_w2 = (HgrnGF *)sg.asum;
    HgrnGI8W * qa_out = (HgrnGI8W *)sg.y;
    HgrnActMeta * meta = (HgrnActMeta *)(uintptr_t)sg.aux;
    asm volatile("" : "+s"(K), "+s"(delta));

    if (K == 2560) {
        float reg[10], rw1[10], rw2[10];
        float ss1 = 0.0f;
        if (delta != nullptr) {
            float vd[10];
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const int j = tid + m * 256;
                reg[m] = x_res[j];
                vd[m] = delta[j];
                rw1[m] = norm_w1[j];
                rw2[m] = norm_w2[j];
            }
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const float xv = reg[m] + vd[m];
                x_res[tid + m * 256] = xv;
                reg[m] = xv;
                ss1 = __builtin_fmaf(xv, xv, ss1);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const int j = tid + m * 256;
                reg[m] = x_res[j];
                rw1[m] = norm_w1[j];
                rw2[m] = norm_w2[j];
            }
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const float xv = reg[m];
                ss1 = __builtin_fmaf(xv, xv, ss1);
            }
        }
        const float rstd1 = hgrn_rsqrt(hgrn_wg_sum(ss1, wave, lane) / 2560.0f + sg.rs);

        float ss2 = 0.0f;
#pragma unroll
        for (int m = 0; m < 10; m++) {
            const float h = (reg[m] * rstd1) * rw1[m];
            reg[m] = h;
            ss2 = __builtin_fmaf(h, h, ss2);
        }
        const float rstd2 = hgrn_rsqrt(hgrn_wg_sum(ss2, wave, lane) / 2560.0f + sg.rs);

        float mabs = 0.0f;
#pragma unroll
        for (int m = 0; m < 10; m++) {
            const float v = (reg[m] * rstd2) * rw2[m];
            reg[m] = v;
            mabs = fmaxf(mabs, fabsf(v));
        }
        const float max_abs = fmaxf(hgrn_wg_max(mabs, wave, lane), 1e-5f);
        const float scale = 127.0f / max_abs;

        int32_t sq = 0;
#pragma unroll
        for (int m = 0; m < 10; m++) {
            const int32_t q = hgrn_q8(reg[m], scale);
            qa_out[tid + m * 256] = (int8_t)q;
            sq += q;
        }
        hgrn_wg_finish_meta(sq, max_abs / 127.0f, meta, tid, wave, lane);
        return;
    }

    // General K fallback.
    float ss1 = 0.0f;
    for (int j = tid; j < K; j += 256) {
        float x = x_res[j];
        if (delta != nullptr) { x += delta[j]; x_res[j] = x; }
        ss1 = __builtin_fmaf(x, x, ss1);
    }
    const float rstd1 = rsqrtf(hgrn_wg_sum(ss1, wave, lane) / (float)K + sg.rs);

    float ss2 = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float h = (x_res[j] * rstd1) * norm_w1[j];
        ss2 = __builtin_fmaf(h, h, ss2);
    }
    const float rstd2 = rsqrtf(hgrn_wg_sum(ss2, wave, lane) / (float)K + sg.rs);

    float mabs = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float v = ((x_res[j] * rstd1) * norm_w1[j] * rstd2) * norm_w2[j];
        mabs = fmaxf(mabs, fabsf(v));
    }
    const float max_abs = fmaxf(hgrn_wg_max(mabs, wave, lane), 1e-5f);
    const float scale = 127.0f / max_abs;

    int32_t sq = 0;
    for (int j = tid; j < K; j += 256) {
        const float v = ((x_res[j] * rstd1) * norm_w1[j] * rstd2) * norm_w2[j];
        const int32_t q = hgrn_q8(v, scale);
        qa_out[j] = (int8_t)q;
        sq += q;
    }
    hgrn_wg_finish_meta(sq, max_abs / 127.0f, meta, tid, wave, lane);
}

// OP_HGRN_ADD_RMS_QUANT3 (68): fuses attn_norm + ALL 3 BitLinear quants (i/f/g) with batched reductions (4 syncs total!).
// K == 2560 fast path: stride-256 coalesced burst loads (bit-identical FP32 reduction order to baseline).
__device__ __forceinline__ void op_hgrn_add_rms_quant3(const Seg & sg) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int K = sg.K;
    HgrnGFW * x_res = (HgrnGFW *)(uintptr_t)sg.W;
    HgrnGF * delta = (HgrnGF *)sg.a;
    HgrnGF * attn_norm = (HgrnGF *)sg.gs;
    HgrnCQ3Desc * desc = (HgrnCQ3Desc *)sg.aux;
    asm volatile("" : "+s"(K), "+s"(delta));

    if (K == 2560) {
        float reg_h[10], raw[10];
        float ss1 = 0.0f;
        if (delta != nullptr) {
            float vd[10];
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const int j = tid + m * 256;
                reg_h[m] = x_res[j];
                vd[m] = delta[j];
                raw[m] = attn_norm[j];
            }
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const float xv = reg_h[m] + vd[m];
                x_res[tid + m * 256] = xv;
                reg_h[m] = xv;
                ss1 = __builtin_fmaf(xv, xv, ss1);
            }
        } else {
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const int j = tid + m * 256;
                reg_h[m] = x_res[j];
                raw[m] = attn_norm[j];
            }
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const float xv = reg_h[m];
                ss1 = __builtin_fmaf(xv, xv, ss1);
            }
        }
        const float rstd1 = hgrn_rsqrt(hgrn_wg_sum(ss1, wave, lane) / 2560.0f + sg.rs);

        float ss2 = 0.0f;
#pragma unroll
        for (int m = 0; m < 10; m++) {
            const float h = (reg_h[m] * rstd1) * raw[m];
            reg_h[m] = h;
            ss2 = __builtin_fmaf(h, h, ss2);
        }
        const float rstd2 = hgrn_rsqrt(hgrn_wg_sum(ss2, wave, lane) / 2560.0f + sg.rs);

        HgrnGF * nw0 = (HgrnGF *)desc->norm_w[0];
        HgrnGF * nw1 = (HgrnGF *)desc->norm_w[1];
        HgrnGF * nw2 = (HgrnGF *)desc->norm_w[2];
        float v0[10], v1[10], v2[10];
        float ma0 = 0.0f, ma1 = 0.0f, ma2 = 0.0f;
#pragma unroll
        for (int m = 0; m < 10; m++) {
            const int j = tid + m * 256;
            v0[m] = nw0[j];
            v1[m] = nw1[j];
            v2[m] = nw2[j];
        }
#pragma unroll
        for (int m = 0; m < 10; m++) {
            const float hr = reg_h[m] * rstd2;
            const float x0 = hr * v0[m], x1 = hr * v1[m], x2 = hr * v2[m];
            v0[m] = x0; v1[m] = x1; v2[m] = x2;
            ma0 = fmaxf(ma0, fabsf(x0));
            ma1 = fmaxf(ma1, fabsf(x1));
            ma2 = fmaxf(ma2, fabsf(x2));
        }
        ma0 = hgrn_wmax(ma0); ma1 = hgrn_wmax(ma1); ma2 = hgrn_wmax(ma2);
        if (lane == 0) {
            HGRN_RED[0 + wave]  = __builtin_bit_cast(uint32_t, ma0);
            HGRN_RED[8 + wave]  = __builtin_bit_cast(uint32_t, ma1);
            HGRN_RED[16 + wave] = __builtin_bit_cast(uint32_t, ma2);
        }
        __syncthreads();
        float mx0 = 0.0f, mx1 = 0.0f, mx2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; w++) {
            mx0 = fmaxf(mx0, __builtin_bit_cast(float, HGRN_RED[0 + w]));
            mx1 = fmaxf(mx1, __builtin_bit_cast(float, HGRN_RED[8 + w]));
            mx2 = fmaxf(mx2, __builtin_bit_cast(float, HGRN_RED[16 + w]));
        }
        __syncthreads();
        mx0 = fmaxf(mx0, 1e-5f); mx1 = fmaxf(mx1, 1e-5f); mx2 = fmaxf(mx2, 1e-5f);
        const float sc0 = 127.0f / mx0;
        const float sc1 = 127.0f / mx1;
        const float sc2 = 127.0f / mx2;

        HgrnGI8W * qa0 = (HgrnGI8W *)desc->qa_out[0];
        HgrnGI8W * qa1 = (HgrnGI8W *)desc->qa_out[1];
        HgrnGI8W * qa2 = (HgrnGI8W *)desc->qa_out[2];
        int32_t sq0 = 0, sq1 = 0, sq2 = 0;
#pragma unroll
        for (int m = 0; m < 10; m++) {
            const int j = tid + m * 256;
            const int32_t q0 = hgrn_q8(v0[m], sc0);
            const int32_t q1 = hgrn_q8(v1[m], sc1);
            const int32_t q2 = hgrn_q8(v2[m], sc2);
            qa0[j] = (int8_t)q0;
            qa1[j] = (int8_t)q1;
            qa2[j] = (int8_t)q2;
            sq0 += q0; sq1 += q1; sq2 += q2;
        }
        sq0 = hgrn_wsum_i32(sq0); sq1 = hgrn_wsum_i32(sq1); sq2 = hgrn_wsum_i32(sq2);
        if (lane == 0) {
            HGRN_RED[0 + wave]  = (uint32_t)sq0;
            HGRN_RED[8 + wave]  = (uint32_t)sq1;
            HGRN_RED[16 + wave] = (uint32_t)sq2;
        }
        __syncthreads();
        if (tid == 0) {
            int32_t s0 = 0, s1 = 0, s2 = 0;
#pragma unroll
            for (int w = 0; w < 8; w++) {
                s0 += (int32_t)HGRN_RED[0 + w];
                s1 += (int32_t)HGRN_RED[8 + w];
                s2 += (int32_t)HGRN_RED[16 + w];
            }
            desc->meta_out[0]->act_scale = mx0 / 127.0f; desc->meta_out[0]->sum_qa = s0;
            desc->meta_out[1]->act_scale = mx1 / 127.0f; desc->meta_out[1]->sum_qa = s1;
            desc->meta_out[2]->act_scale = mx2 / 127.0f; desc->meta_out[2]->sum_qa = s2;
        }
        __syncthreads();
        return;
    }

    // General K fallback.
    float ss1 = 0.0f;
    for (int j = tid; j < K; j += 256) {
        float x = x_res[j];
        if (delta != nullptr) { x += delta[j]; x_res[j] = x; }
        ss1 = __builtin_fmaf(x, x, ss1);
    }
    const float rstd1 = rsqrtf(hgrn_wg_sum(ss1, wave, lane) / (float)K + sg.rs);

    float ss2 = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float h = (x_res[j] * rstd1) * attn_norm[j];
        ss2 = __builtin_fmaf(h, h, ss2);
    }
    const float rstd2 = rsqrtf(hgrn_wg_sum(ss2, wave, lane) / (float)K + sg.rs);

    for (int b = 0; b < 3; b++) {
        const float * nw = desc->norm_w[b];
        int8_t * qa = desc->qa_out[b];
        float mabs = 0.0f;
        for (int j = tid; j < K; j += 256) {
            const float v = ((x_res[j] * rstd1) * attn_norm[j] * rstd2) * nw[j];
            mabs = fmaxf(mabs, fabsf(v));
        }
        const float max_abs = fmaxf(hgrn_wg_max(mabs, wave, lane), 1e-5f);
        const float scale = 127.0f / max_abs;
        int32_t sq = 0;
        for (int j = tid; j < K; j += 256) {
            const float v = ((x_res[j] * rstd1) * attn_norm[j] * rstd2) * nw[j];
            const int32_t q = hgrn_q8(v, scale);
            qa[j] = (int8_t)q;
            sq += q;
        }
        hgrn_wg_finish_meta(sq, max_abs / 127.0f, desc->meta_out[b], tid, wave, lane);
    }
}

// OP_HGRN_RECURR_QUANT (69): fuses HGRN_STEP + HGRN_GNORM (RMSNorm(g) * silu(h_next)) + BIT_QUANT(o_proj).
// K == 2560 fast path: stride-256 coalesced burst loads (bit-identical FP32 reduction order to baseline), branchless <0.5-ULP exp/rcp.
__device__ __forceinline__ void op_hgrn_recurr_quant(const Seg & sg) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int K = sg.K;
    HgrnCRecurrDesc * desc = (HgrnCRecurrDesc *)sg.aux;
    asm volatile("" : "+s"(K));

    if (K == 2560) {
        float reg_g[10], reg_os[10];
        float ss_g = 0.0f;
        {
            HgrnGF * i_in = (HgrnGF *)desc->i_in;
            HgrnGF * f_in = (HgrnGF *)desc->f_in;
            HgrnGF * g_in = (HgrnGF *)desc->g_in;
            HgrnGF * lb_in = (HgrnGF *)desc->lb_in;
            HgrnGFW * hc = (HgrnGFW *)desc->h_cur;
            HgrnGFW * hn = (HgrnGFW *)desc->h_next;
            const int32_t * params = desc->params;
            const int commit = params ? (int)__builtin_amdgcn_readfirstlane(params[1]) : 0;
            float vf[10], vi[10], vhp[10], vlb[10];
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const int j = tid + m * 256;
                vf[m] = f_in[j];
                vi[m] = i_in[j];
                reg_g[m] = g_in[j];
                vhp[m] = commit ? hn[j] : hc[j];
                vlb[m] = (lb_in != nullptr) ? lb_in[j] : 0.0f;
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const int j = tid + m * 256;
                float f = hgrn_sigmoid(vf[m]);
                if (lb_in != nullptr) f = vlb[m] + (1.0f - vlb[m]) * f;
                const float iv = hgrn_silu(vi[m]) * (1.0f - f);
                if (commit) hc[j] = vhp[m];
                const float hnv = __builtin_fmaf(f, vhp[m], iv);
                hn[j] = hnv;
                reg_os[m] = hgrn_silu(hnv);
                ss_g = __builtin_fmaf(reg_g[m], reg_g[m], ss_g);
                if (m & 1) __builtin_amdgcn_sched_barrier(0);
            }
        }
        const float rstd_g = hgrn_rsqrt(hgrn_wg_sum(ss_g, wave, lane) / 2560.0f + sg.rs);

        float row[10];
        float ss_o = 0.0f;
        {
            HgrnGF * gw = (HgrnGF *)desc->g_norm_w;
            HgrnGF * ow = (HgrnGF *)desc->o_norm_w;
            float rgw[10];
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const int j = tid + m * 256;
                rgw[m] = gw[j];
                row[m] = ow[j];
            }
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const float o = ((reg_g[m] * rstd_g) * rgw[m]) * reg_os[m];
                reg_g[m] = o;
                ss_o = __builtin_fmaf(o, o, ss_o);
            }
        }
        const float rstd_o = hgrn_rsqrt(hgrn_wg_sum(ss_o, wave, lane) / 2560.0f + sg.rs);

        float mabs = 0.0f;
#pragma unroll
        for (int m = 0; m < 10; m++) {
            const float v = (reg_g[m] * rstd_o) * row[m];
            reg_g[m] = v;
            mabs = fmaxf(mabs, fabsf(v));
        }
        const float max_abs = fmaxf(hgrn_wg_max(mabs, wave, lane), 1e-5f);
        const float scale = 127.0f / max_abs;

        int32_t sq = 0;
        {
            HgrnGI8W * qa_out = (HgrnGI8W *)desc->qa_out;
#pragma unroll
            for (int m = 0; m < 10; m++) {
                const int32_t q = hgrn_q8(reg_g[m], scale);
                qa_out[tid + m * 256] = (int8_t)q;
                sq += q;
            }
        }
        hgrn_wg_finish_meta(sq, max_abs / 127.0f, desc->meta_out, tid, wave, lane);
        return;
    }

    // General K fallback.
    float ss_g = 0.0f;
    {
        const float * i_in = desc->i_in, * f_in = desc->f_in, * g_in = desc->g_in, * lb_in = desc->lb_in;
        float * h_cur = desc->h_cur, * h_next = desc->h_next;
        const int32_t * params = desc->params;
        const int commit = params ? (int)__builtin_amdgcn_readfirstlane(params[1]) : 0;
        for (int j = tid; j < K; j += 256) {
            float f = 1.0f / (1.0f + expf(-f_in[j]));
            if (lb_in != nullptr) { const float lb = lb_in[j]; f = lb + (1.0f - lb) * f; }
            const float ii = i_in[j];
            const float iv = (ii / (1.0f + expf(-ii))) * (1.0f - f);
            const float hp = commit ? h_next[j] : h_cur[j];
            if (commit) h_cur[j] = hp;
            h_next[j] = __builtin_fmaf(f, hp, iv);
            const float gv = g_in[j];
            ss_g = __builtin_fmaf(gv, gv, ss_g);
        }
    }
    const float rstd_g = rsqrtf(hgrn_wg_sum(ss_g, wave, lane) / (float)K + sg.rs);

    float ss_o = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float hn = desc->h_next[j];
        const float o = ((desc->g_in[j] * rstd_g) * desc->g_norm_w[j]) * (hn / (1.0f + expf(-hn)));
        ss_o = __builtin_fmaf(o, o, ss_o);
    }
    const float rstd_o = rsqrtf(hgrn_wg_sum(ss_o, wave, lane) / (float)K + sg.rs);

    float mabs = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float hn = desc->h_next[j];
        const float o = ((desc->g_in[j] * rstd_g) * desc->g_norm_w[j]) * (hn / (1.0f + expf(-hn)));
        const float v = (o * rstd_o) * desc->o_norm_w[j];
        mabs = fmaxf(mabs, fabsf(v));
    }
    const float max_abs = fmaxf(hgrn_wg_max(mabs, wave, lane), 1e-5f);
    const float scale = 127.0f / max_abs;

    int32_t sq = 0;
    for (int j = tid; j < K; j += 256) {
        const float hn = desc->h_next[j];
        const float o = ((desc->g_in[j] * rstd_g) * desc->g_norm_w[j]) * (hn / (1.0f + expf(-hn)));
        const float v = (o * rstd_o) * desc->o_norm_w[j];
        const int32_t q = hgrn_q8(v, scale);
        desc->qa_out[j] = (int8_t)q;
        sq += q;
    }
    hgrn_wg_finish_meta(sq, max_abs / 127.0f, desc->meta_out, tid, wave, lane);
}

// OP_HGRN_SWIGLU_QUANT (70): fuses HGRN_SWIGLU + BIT_QUANT(down_proj).
// K == 6912 fast path: stride-256 coalesced burst loads (27 floats/thread, bit-identical FP32 reduction order to baseline,
// zero wave divergence!).
__device__ __forceinline__ void op_hgrn_swiglu_quant(const Seg & sg) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int K = sg.K;
    HgrnGF * gate_up = (HgrnGF *)sg.a;
    HgrnGF * norm_w = (HgrnGF *)sg.gs;
    HgrnGI8W * qa_out = (HgrnGI8W *)sg.y;
    HgrnActMeta * meta = (HgrnActMeta *)(uintptr_t)sg.aux;
    asm volatile("" : "+s"(K));

    if (K == 6912) {
        HgrnGF * u_ptr = gate_up + 6912;
        float reg[27];
        float ss = 0.0f;
        // 3 bursts of 9 stride-256 coalesced loads (128 B/wave each, zero divergence, bit-identical ss order!)
#pragma unroll
        for (int b = 0; b < 3; b++) {
            float lg[9], lu[9];
#pragma unroll
            for (int i = 0; i < 9; i++) {
                const int j = tid + (b * 9 + i) * 256;
                lg[i] = gate_up[j];
                lu[i] = u_ptr[j];
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 9; i++) {
                const float sw = hgrn_silu(lg[i]) * lu[i];
                reg[b * 9 + i] = sw;
                ss = __builtin_fmaf(sw, sw, ss);
                if ((i & 3) == 3) __builtin_amdgcn_sched_barrier(0);
            }
        }
        const float rstd = hgrn_rsqrt(hgrn_wg_sum(ss, wave, lane) / 6912.0f + sg.rs);

        float mabs = 0.0f;
#pragma unroll
        for (int b = 0; b < 3; b++) {
            float lw[9];
#pragma unroll
            for (int i = 0; i < 9; i++) lw[i] = norm_w[tid + (b * 9 + i) * 256];
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 9; i++) {
                const float v = (reg[b * 9 + i] * rstd) * lw[i];
                reg[b * 9 + i] = v;
                mabs = fmaxf(mabs, fabsf(v));
            }
        }
        const float max_abs = fmaxf(hgrn_wg_max(mabs, wave, lane), 1e-5f);
        const float scale = 127.0f / max_abs;

        int32_t sq = 0;
#pragma unroll
        for (int m = 0; m < 27; m++) {
            const int32_t q = hgrn_q8(reg[m], scale);
            qa_out[tid + m * 256] = (int8_t)q;
            sq += q;
        }
        hgrn_wg_finish_meta(sq, max_abs / 127.0f, meta, tid, wave, lane);
        return;
    }

    // General K fallback.
    float ss = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float g = gate_up[j];
        const float sw = (g / (1.0f + expf(-g))) * gate_up[K + j];
        ss = __builtin_fmaf(sw, sw, ss);
    }
    const float rstd = rsqrtf(hgrn_wg_sum(ss, wave, lane) / (float)K + sg.rs);

    float mabs = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float g = gate_up[j];
        const float sw = (g / (1.0f + expf(-g))) * gate_up[K + j];
        const float v = (sw * rstd) * norm_w[j];
        mabs = fmaxf(mabs, fabsf(v));
    }
    const float max_abs = fmaxf(hgrn_wg_max(mabs, wave, lane), 1e-5f);
    const float scale = 127.0f / max_abs;

    int32_t sq = 0;
    for (int j = tid; j < K; j += 256) {
        const float g = gate_up[j];
        const float sw = (g / (1.0f + expf(-g))) * gate_up[K + j];
        const float v = (sw * rstd) * norm_w[j];
        const int32_t q = hgrn_q8(v, scale);
        qa_out[j] = (int8_t)q;
        sq += q;
    }
    hgrn_wg_finish_meta(sq, max_abs / 127.0f, meta, tid, wave, lane);
}

// ---- Standalone ops (60..62, 64..66) kept intact for unit tests and compatibility ----

__device__ __forceinline__ void op_hgrn_emb(const Seg & sg) {
    const int tid = (int)K3TID;
    int tok = ((const int32_t *)sg.a)[0];
    int N = sg.N, K = sg.K;
    asm volatile("" : "+s"(N), "+s"(K));
    if (N > 0) tok = min(max(tok, 0), N - 1);
    tok = (int)__builtin_amdgcn_readfirstlane(tok);
    HgrnGU16 * row = (HgrnGU16 *)sg.W + (size_t)tok * (size_t)K;
    HgrnGFW * out = (HgrnGFW *)sg.y;
    for (int j = tid; j < K; j += 256) {
        const uint32_t bits = (uint32_t)row[j] << 16;
        out[j] = __builtin_bit_cast(float, bits);
    }
}

__device__ __forceinline__ void op_hgrn_add_rms(const Seg & sg) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int K = sg.K;
    HgrnGF * delta = (HgrnGF *)sg.a;
    HgrnGFW * x_res = (HgrnGFW *)(uintptr_t)sg.W;
    HgrnGF * norm_w = (HgrnGF *)sg.gs;
    HgrnGFW * h_out = (HgrnGFW *)sg.y;
    asm volatile("" : "+s"(K), "+s"(delta), "+s"(norm_w));

    float ss = 0.0f;
    for (int j = tid; j < K; j += 256) {
        float x = x_res[j];
        if (delta != nullptr) {
            x += delta[j];
            x_res[j] = x;
        }
        ss = __builtin_fmaf(x, x, ss);
    }
    const float rstd = rsqrtf(hgrn_wg_sum(ss, wave, lane) / (float)K + sg.rs);
    for (int j = tid; j < K; j += 256) {
        const float w = norm_w ? norm_w[j] : 1.0f;
        h_out[j] = (x_res[j] * rstd) * w;
    }
}

__device__ __forceinline__ void op_bit_quant(const Seg & sg) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int K = sg.K;
    const float * in_vec = (const float *)sg.a;
    const float * norm_w = sg.gs;
    int8_t * qa_out = (int8_t *)sg.y;
    asm volatile("" : "+s"(K), "+s"(norm_w));

    float ss = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float x = in_vec[j];
        ss = __builtin_fmaf(x, x, ss);
    }
    const float rstd = rsqrtf(hgrn_wg_sum(ss, wave, lane) / (float)K + sg.rs);

    float mabs = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float w = norm_w ? norm_w[j] : 1.0f;
        const float v = (in_vec[j] * rstd) * w;
        mabs = fmaxf(mabs, fabsf(v));
    }
    const float max_abs = fmaxf(hgrn_wg_max(mabs, wave, lane), 1e-5f);
    const float scale = 127.0f / max_abs;

    int32_t sq = 0;
    for (int j = tid; j < K; j += 256) {
        const float w = norm_w ? norm_w[j] : 1.0f;
        const float v = (in_vec[j] * rstd) * w;
        const int32_t q = hgrn_q8(v, scale);
        qa_out[j] = (int8_t)q;
        sq += q;
    }
    hgrn_wg_finish_meta(sq, max_abs / 127.0f, (HgrnActMeta *)(uintptr_t)sg.aux, tid, wave, lane);
}

__device__ __forceinline__ void op_hgrn_step(const Seg & sg) {
    const int tid = (int)K3TID;
    int K = sg.K;
    HgrnGF * i_in = (HgrnGF *)sg.a;
    HgrnGF * f_in = (HgrnGF *)sg.gs;
    HgrnGF * lb_in = (HgrnGF *)sg.aux;
    HgrnGFW * h_cur = (HgrnGFW *)(uintptr_t)sg.W;
    HgrnGFW * h_next = (HgrnGFW *)sg.y;
    const int32_t * params = sg.asum;
    asm volatile("" : "+s"(K), "+s"(lb_in), "+s"(params));
    const int commit = params ? (int)__builtin_amdgcn_readfirstlane(params[1]) : 0;

    for (int j = tid; j < K; j += 256) {
        float f = 1.0f / (1.0f + expf(-f_in[j]));
        if (lb_in != nullptr) {
            const float lb = lb_in[j];
            f = lb + (1.0f - lb) * f;
        }
        const float ii = i_in[j];
        const float iv = (ii / (1.0f + expf(-ii))) * (1.0f - f);
        const float hp = commit ? h_next[j] : h_cur[j];
        if (commit) h_cur[j] = hp;
        h_next[j] = __builtin_fmaf(f, hp, iv);
    }
}

__device__ __forceinline__ void op_hgrn_gnorm(const Seg & sg) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int K = sg.K;
    HgrnGF * g_in = (HgrnGF *)sg.a;
    HgrnGF * o_hgrn = (HgrnGF *)sg.W;
    HgrnGF * g_norm_w = (HgrnGF *)sg.gs;
    HgrnGFW * out = (HgrnGFW *)sg.y;
    asm volatile("" : "+s"(K), "+s"(g_norm_w));

    float ss = 0.0f;
    for (int j = tid; j < K; j += 256) {
        const float g = g_in[j];
        ss = __builtin_fmaf(g, g, ss);
    }
    const float rstd = rsqrtf(hgrn_wg_sum(ss, wave, lane) / (float)K + sg.rs);
    for (int j = tid; j < K; j += 256) {
        const float w = g_norm_w ? g_norm_w[j] : 1.0f;
        const float gn = (g_in[j] * rstd) * w;
        const float o = o_hgrn[j];
        out[j] = gn * (o / (1.0f + expf(-o)));
    }
}

__device__ __forceinline__ void op_hgrn_swiglu(const Seg & sg) {
    const int tid = (int)K3TID;
    int K = sg.K;
    const float * gate_up = (const float *)sg.a;
    float * out = (float *)sg.y;
    asm volatile("" : "+s"(K));
    for (int j = tid; j < K; j += 256) {
        const float g = gate_up[j];
        const float u = gate_up[K + j];
        out[j] = (g / (1.0f + expf(-g))) * u;
    }
}

// OP_HGRN_ARGMAX (72): single-WG argmax over FP32 logits [N] -> uint32_t out[2] = {float_bits(max_val), argmax_idx}.
// Exact lowest-index tie-breaking + NaN propagation (matches torch.max(logits, dim=1) without a second kernel launch).
__device__ __forceinline__ void op_hgrn_argmax(const Seg & sg) {
    const int tid = (int)K3TID;
    const int wave = K3WAVE;
    const int lane = tid & 31;
    int N = sg.N;
    HgrnGF * logits = (HgrnGF *)sg.a;
    uint32_t * out2 = (uint32_t *)sg.y;
    asm volatile("" : "+s"(N));

    float bv = -__builtin_inff();
    int32_t bi = 0;
    uint32_t any_nan = 0;
    if ((N & 3) == 0 && (((uintptr_t)logits & 15u) == 0)) {
        // Vectorized float4 scan (4x global_load_b128): scans 32000 L2-hot logits in ~3-4 us!
        const int N4 = N >> 2;
        HgrnGF4 * lg4 = (HgrnGF4 *)logits;
        int j4 = tid;
        for (; j4 + 768 < N4; j4 += 1024) {
            const float4 v0 = lg4[j4];
            const float4 v1 = lg4[j4 + 256];
            const float4 v2 = lg4[j4 + 512];
            const float4 v3 = lg4[j4 + 768];
#define HGRN_AM_CHK4(V, BASE) do { \
                const int b = (BASE) * 4; \
                if ((V).x != (V).x || (V).y != (V).y || (V).z != (V).z || (V).w != (V).w) any_nan = 1u; \
                if ((V).x > bv) { bv = (V).x; bi = b + 0; } \
                if ((V).y > bv) { bv = (V).y; bi = b + 1; } \
                if ((V).z > bv) { bv = (V).z; bi = b + 2; } \
                if ((V).w > bv) { bv = (V).w; bi = b + 3; } \
            } while (0)
            HGRN_AM_CHK4(v0, j4);
            HGRN_AM_CHK4(v1, j4 + 256);
            HGRN_AM_CHK4(v2, j4 + 512);
            HGRN_AM_CHK4(v3, j4 + 768);
        }
        for (; j4 < N4; j4 += 256) {
            const float4 v0 = lg4[j4];
            HGRN_AM_CHK4(v0, j4);
        }
#undef HGRN_AM_CHK4
    } else {
        for (int j = tid; j < N; j += 256) {
            const float v = logits[j];
            if (v != v) {
                any_nan = 1u;
            } else if (v > bv) {
                bv = v;
                bi = j;
            }
        }
    }
    // Wave32 reduction with lowest-index tie-breaking
    unsigned lo = 0x76543210u, hi = 0xfedcba98u;
    asm volatile("" : "+s"(lo), "+s"(hi));
    {
        const unsigned uv = __builtin_bit_cast(unsigned, bv);
        const float ov = __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(uv, uv, lo, hi, false, false));
        const int32_t oi = (int32_t)__builtin_amdgcn_permlanex16((unsigned)bi, (unsigned)bi, lo, hi, false, false);
        any_nan |= __builtin_amdgcn_permlanex16(any_nan, any_nan, lo, hi, false, false);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
#define HGRN_AM_DPP(MASK) do { \
        const int iv = __builtin_bit_cast(int, bv); \
        const float ov = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(iv, iv, (MASK), 0xf, 0xf, false)); \
        const int32_t oi = __builtin_amdgcn_update_dpp(bi, bi, (MASK), 0xf, 0xf, false); \
        any_nan |= (uint32_t)__builtin_amdgcn_update_dpp((int)any_nan, (int)any_nan, (MASK), 0xf, 0xf, false); \
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } \
    } while (0)
    HGRN_AM_DPP(0x168);
    HGRN_AM_DPP(0x164);
    HGRN_AM_DPP(0x162);
    HGRN_AM_DPP(0x161);
#undef HGRN_AM_DPP
    if (lane == 0) {
        HGRN_RED[wave * 2 + 0] = __builtin_bit_cast(uint32_t, bv);
        HGRN_RED[wave * 2 + 1] = (uint32_t)bi;
        HGRN_RED[16 + wave]    = any_nan;
    }
    __syncthreads();
    if (tid == 0) {
        float mv = __builtin_bit_cast(float, HGRN_RED[0]);
        int32_t mi = (int32_t)HGRN_RED[1];
        uint32_t nanf = HGRN_RED[16];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            const float wv = __builtin_bit_cast(float, HGRN_RED[w * 2 + 0]);
            const int32_t wi = (int32_t)HGRN_RED[w * 2 + 1];
            nanf |= HGRN_RED[16 + w];
            if (wv > mv || (wv == mv && wi < mi)) { mv = wv; mi = wi; }
        }
        if (nanf) mv = __builtin_nanf("");
        out2[0] = __builtin_bit_cast(uint32_t, mv);
        out2[1] = (uint32_t)mi;
    }
    __syncthreads();
}

// ---- K3_EXTRA_OPS_HEADER hooks (called from kernels/dec_core.hip) ----

// Prefetch-before-wait is disabled: on RX 7900 XT, 209+ idle WGs touching cold weights thrash the 6 MB L2
// and stall the single WG running fused glue ops (+50..103 us net slowdown).
__device__ __forceinline__ void k3_extra_prefetch(const Seg &, int) {}

__device__ __forceinline__ uint32_t * k3_extra_warm(const Seg &) { return nullptr; }

__device__ __forceinline__ bool k3_extra_op(const Seg & sg, int t, bool fresh, Sync * sy, int limit_us, int seg,
                                            uint64_t * tr = nullptr) {
    (void)fresh; (void)sy; (void)limit_us; (void)seg; (void)tr;
    if (sg.op == OP_BIT_MV || sg.op == OP_BIT_MV3) { op_bit_mv_any(sg, t);       return true; }
    if (sg.op == OP_HGRN_ADD_RMS_QUANT)            { op_hgrn_add_rms_quant(sg);  return true; }
    if (sg.op == OP_HGRN_ADD_RMS_QUANT3)           { op_hgrn_add_rms_quant3(sg); return true; }
    if (sg.op == OP_HGRN_RECURR_QUANT)             { op_hgrn_recurr_quant(sg);   return true; }
    if (sg.op == OP_HGRN_SWIGLU_QUANT)             { op_hgrn_swiglu_quant(sg);   return true; }
    if (sg.op == OP_HGRN_ARGMAX)                   { op_hgrn_argmax(sg);         return true; }
    if (sg.op == OP_HGRN_EMB)                      { op_hgrn_emb(sg);            return true; }
    if (sg.op == OP_BIT_QUANT)                     { op_bit_quant(sg);           return true; }
    if (sg.op == OP_HGRN_ADD_RMS)                  { op_hgrn_add_rms(sg);        return true; }
    if (sg.op == OP_HGRN_STEP)                     { op_hgrn_step(sg);           return true; }
    if (sg.op == OP_HGRN_GNORM)                    { op_hgrn_gnorm(sg);          return true; }
    if (sg.op == OP_HGRN_SWIGLU)                   { op_hgrn_swiglu(sg);         return true; }
    return false;
}
