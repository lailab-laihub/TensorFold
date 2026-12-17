// Native Blackwell sm_121a Block-Sparse MXFP8 FlashAttention-2 (D=128) + VSA 4x4x4 cube routing for MiniMax-H3 Turbo.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

namespace tf_h3v_vsa {

constexpr int D = 128;
constexpr int BN = 64;
constexpr int FP8_ROW_U4 = 8;
constexpr int SLOT_DATA_U4 = BN * FP8_ROW_U4;       // 512 uint4 = 8 KiB
constexpr int SLOT_STRIDE_U4 = SLOT_DATA_U4 + 16;   // 528 uint4 = 8448 B (data + 256B scales)
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ int sw8(int r, int c) { return r * FP8_ROW_U4 + (c ^ (r & 7)); }

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(src));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* p) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void mma_mx_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
                                            uint32_t sa, uint32_t sb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
}

__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ int fp8_exp(float amax) {
    const float p = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    const uint32_t b = __float_as_uint(p);
    int e = (int)((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    if (e < -120) e = -120;
    if (e > 120) e = 120;
    return e;
}
__device__ __forceinline__ float pow2_f32(int e) {
    if (e < -126) return 0.0f;
    return __uint_as_float((uint32_t)(e + 127) << 23);
}
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

} // namespace tf_h3v_vsa

extern "C" {

// Swap 4-bit nibbles in-place on GPU for comfy_kitchen NVFP4 checkpoints (even=high -> cublasLt even=low).
__global__ void tf_h3v_swap_nibbles_u8(uint8_t* __restrict__ data, int64_t count) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n4 = count >> 2;
    uint32_t* p4 = reinterpret_cast<uint32_t*>(data);
    for (int64_t idx = i; idx < n4; idx += (int64_t)gridDim.x * blockDim.x) {
        uint32_t v = p4[idx];
        p4[idx] = ((v & 0x0F0F0F0Fu) << 4) | ((v & 0xF0F0F0F0u) >> 4);
    }
}

// Pool 64-token tiles of Q, K, V [S, H, 128] bf16 -> QP, KP, VP [H, tiles, 128] f32 (coalesced uint4).
__global__ void tf_h3v_pool64_qkv(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    const int* __restrict__ block_len,
    float* __restrict__ QP,
    float* __restrict__ KP,
    float* __restrict__ VP,
    int S,
    int H,
    int tiles) {
    int tile = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x; // 0..127 -> 8 rows x 16 uint4s (128 dims)
    int rg = tid >> 4;     // 0..7
    int c8 = tid & 15;     // 0..15 (8 dims each)
    int base = tile * 64;
    int len = block_len ? block_len[tile] : min(64, max(0, S - base));

    float sq[8] = {0}, sk[8] = {0}, sv[8] = {0};
    for (int r = rg; r < len; r += 8) {
        size_t off = ((size_t)(base + r) * H + head) * 128 + c8 * 8;
        uint4 uq = *reinterpret_cast<const uint4*>(Q + off);
        uint4 uk = *reinterpret_cast<const uint4*>(K + off);
        uint4 uv = *reinterpret_cast<const uint4*>(V + off);
        const __nv_bfloat162* bq = reinterpret_cast<const __nv_bfloat162*>(&uq);
        const __nv_bfloat162* bk = reinterpret_cast<const __nv_bfloat162*>(&uk);
        const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fq = __bfloat1622float2(bq[j]);
            float2 fk = __bfloat1622float2(bk[j]);
            float2 fv = __bfloat1622float2(bv[j]);
            sq[j * 2 + 0] += fq.x; sq[j * 2 + 1] += fq.y;
            sk[j * 2 + 0] += fk.x; sk[j * 2 + 1] += fk.y;
            sv[j * 2 + 0] += fv.x; sv[j * 2 + 1] += fv.y;
        }
    }
    __shared__ float sm[3][8][128];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sm[0][rg][c8 * 8 + j] = sq[j];
        sm[1][rg][c8 * 8 + j] = sk[j];
        sm[2][rg][c8 * 8 + j] = sv[j];
    }
    __syncthreads();
    float inv = (len > 0) ? (1.0f / (float)len) : 0.0f;
    float oq = 0.0f, ok = 0.0f, ov = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        oq += sm[0][r][tid];
        ok += sm[1][r][tid];
        ov += sm[2][r][tid];
    }
    size_t out_off = ((size_t)head * tiles + tile) * 128 + tid;
    QP[out_off] = oq * inv;
    KP[out_off] = ok * inv;
    VP[out_off] = ov * inv;
}

// Compute tile-vs-tile scores, optional coarse output C[H, tiles, 128], and top-K selected video tiles.
__global__ void tf_h3v_vsa_route_and_coarse(
    const float* __restrict__ QP,
    const float* __restrict__ KP,
    const float* __restrict__ VP,
    int* __restrict__ idx_out,
    float* __restrict__ C_out,
    int tiles,
    int p0_tiles,
    int keep) {
    int qt = blockIdx.x;
    int head = blockIdx.y;
    int lane = threadIdx.x;
    if (qt >= tiles || head >= gridDim.y) return;

    __shared__ float s_sc[2048];
    const float* q_ptr = QP + ((size_t)head * tiles + qt) * 128 + lane * 4;
    float qv[4] = { q_ptr[0], q_ptr[1], q_ptr[2], q_ptr[3] };

    float top = -3.0e38f;
    for (int kt = 0; kt < tiles; ++kt) {
        const float* k_ptr = KP + ((size_t)head * tiles + kt) * 128 + lane * 4;
        float dot = qv[0] * k_ptr[0] + qv[1] * k_ptr[1] + qv[2] * k_ptr[2] + qv[3] * k_ptr[3];
        dot = tf_h3v_vsa::warp_sum(dot) * 0.08838834764831845f;
        if (lane == 0) s_sc[kt] = dot;
        top = fmaxf(top, dot);
    }
    __syncwarp();
    top = __shfl_sync(0xffffffffu, top, 0);

    if (C_out) {
        float mass = 0.0f;
        for (int kt = lane; kt < tiles; kt += 32) mass += expf(s_sc[kt] - top);
        float inv = 1.0f / tf_h3v_vsa::warp_sum(mass);
        float acc[4] = {0, 0, 0, 0};
        for (int kt = 0; kt < tiles; ++kt) {
            float w = expf(s_sc[kt] - top);
            const float* vp = VP + ((size_t)head * tiles + kt) * 128 + lane * 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += w * vp[j];
        }
        float* co = C_out + ((size_t)head * tiles + qt) * 128 + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) co[j] = acc[j] * inv;
    }

    if (qt < p0_tiles) return;
    int nv = tiles - p0_tiles;
    int vq = qt - p0_tiles;
    int* out = idx_out + ((size_t)head * nv + vq) * (p0_tiles + keep);
    for (int i = lane; i < p0_tiles; i += 32) out[i] = i;

    auto key = [&](int j) -> uint32_t {
        float v = s_sc[p0_tiles + j];
        if (j == vq) v = 1.0e30f;
        uint32_t b = __float_as_uint(isnan(v) ? -INFINITY : v);
        return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    };
    uint32_t thr = 0;
    for (int bit = 31; bit >= 0; --bit) {
        uint32_t cand = thr | (1u << bit);
        uint32_t mine = 0;
        for (int j = lane; j < nv; j += 32) mine += (key(j) >= cand);
        if (__reduce_add_sync(0xffffffffu, mine) >= (uint32_t)keep) thr = cand;
    }
    uint32_t above = 0;
    for (int j = lane; j < nv; j += 32) above += (key(j) > thr);
    int ties = keep - (int)__reduce_add_sync(0xffffffffu, above);
    int kept = 0, tied = 0;
    for (int j0 = 0; j0 < nv; j0 += 32) {
        int j = j0 + lane;
        uint32_t k = (j < nv) ? key(j) : 0u;
        uint32_t eq = __ballot_sync(0xffffffffu, j < nv && k == thr);
        uint32_t gt = __ballot_sync(0xffffffffu, j < nv && k > thr);
        int my_tie = tied + __popc(eq & ((1u << lane) - 1));
        uint32_t take = __ballot_sync(0xffffffffu, ((gt >> lane) & 1u) || (((eq >> lane) & 1u) && my_tie < ties));
        if ((take >> lane) & 1u) out[p0_tiles + kept + __popc(take & ((1u << lane) - 1))] = p0_tiles + j;
        kept += __popc(take);
        tied += __popc(eq);
    }
}

// Blackwell sm_121a Block-Sparse Pre-Packed MXFP8 FlashAttention-2 (D=128, BM=64, 4 warps).
__global__ void __launch_bounds__(128, 2)
tf_h3v_fa2_mxfp8_sparse_w4(
    const bf16* __restrict__ q,
    const uint4* __restrict__ k_fp8,
    const uint8_t* __restrict__ k_sc,
    const uint4* __restrict__ v_fp8,
    const uint8_t* __restrict__ v_sc,
    const int* __restrict__ idx_table,
    const int* __restrict__ block_len,
    const float* __restrict__ C_coarse,
    const bf16* __restrict__ G_gate,
    bf16* __restrict__ out,
    uint32_t* __restrict__ amax_u32,
    int W,
    int H,
    int tiles,
    int p0_tiles,
    int n_keep,
    float scale) {
    using namespace tf_h3v_vsa;

    extern __shared__ uint4 smem[];
    auto slot_data = [&](int s) -> uint4* { return smem + s * SLOT_STRIDE_U4; };
    auto slot_sc = [&](int s) -> const uint8_t* { return reinterpret_cast<const uint8_t*>(smem + s * SLOT_STRIDE_U4 + SLOT_DATA_U4); };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int mt = lane >> 3;
    const int qt = blockIdx.x;
    const int hd = blockIdx.y;
    const int row0 = qt * BN;
    const int wrow = row0 + warp * 16;
    if (row0 >= W || qt >= tiles) return;

    const bool is_prefix = (qt < p0_tiles);
    const int n_iter = is_prefix ? tiles : n_keep;
    const int nv = tiles - p0_tiles;
    const int* my_idx = is_prefix ? nullptr : (idx_table + ((size_t)hd * nv + (qt - p0_tiles)) * n_keep);
    auto tile_at = [&](int i) -> int { return is_prefix ? i : my_idx[i]; };

    const float scale_l2 = scale * LOG2E;
    const size_t hd_base = (size_t)hd * tiles;

    auto stage_packed = [&](int s, const uint4* src_d, const uint8_t* src_s, int t_idx) {
        const size_t tidx = hd_base + t_idx;
        const uint4* sd = src_d + tidx * SLOT_DATA_U4;
        const uint4* ss = reinterpret_cast<const uint4*>(src_s + tidx * 256);
        uint4* dst = slot_data(s);
        #pragma unroll
        for (int u = 0; u < 4; ++u) cp16(dst + threadIdx.x + u * 128, sd + threadIdx.x + u * 128);
        if (threadIdx.x < 16) cp16(dst + SLOT_DATA_U4 + threadIdx.x, ss + threadIdx.x);
    };

    const int t0_id = tile_at(0);
    stage_packed(0, k_fp8, k_sc, t0_id);
    commit();
    stage_packed(1, v_fp8, v_sc, t0_id);
    commit();

    uint32_t qa[4][4];
    uint32_t q_sa[4];
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
    const bf16* q0_ptr = q + ((int64_t)min(r0, W - 1) * H + hd) * D;
    const bf16* q1_ptr = q + ((int64_t)min(r1, W - 1) * H + hd) * D;
    #pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
        float a0[8] = {0}, a1[8] = {0};
        float mx0 = 0.0f, mx1 = 0.0f;
        if (r0 < W) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + 16 + tq * 4);
            const bf16* b_lo = reinterpret_cast<const bf16*>(&u_lo);
            const bf16* b_hi = reinterpret_cast<const bf16*>(&u_hi);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a0[i] = __bfloat162float(b_lo[i]);
                a0[i + 4] = __bfloat162float(b_hi[i]);
                mx0 = fmaxf(mx0, fmaxf(fabsf(a0[i]), fabsf(a0[i + 4])));
            }
        }
        if (r1 < W) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + 16 + tq * 4);
            const bf16* b_lo = reinterpret_cast<const bf16*>(&u_lo);
            const bf16* b_hi = reinterpret_cast<const bf16*>(&u_hi);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a1[i] = __bfloat162float(b_lo[i]);
                a1[i + 4] = __bfloat162float(b_hi[i]);
                mx1 = fmaxf(mx1, fmaxf(fabsf(a1[i]), fabsf(a1[i + 4])));
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        int e0 = fp8_exp(mx0), e1 = fp8_exp(mx1);
        float inv0 = pow2_f32(-e0), inv1 = pow2_f32(-e1);
        qa[k32][0] = pack_e4m3x4(a0[0] * inv0, a0[1] * inv0, a0[2] * inv0, a0[3] * inv0);
        qa[k32][1] = pack_e4m3x4(a1[0] * inv1, a1[1] * inv1, a1[2] * inv1, a1[3] * inv1);
        qa[k32][2] = pack_e4m3x4(a0[4] * inv0, a0[5] * inv0, a0[6] * inv0, a0[7] * inv0);
        qa[k32][3] = pack_e4m3x4(a1[4] * inv1, a1[5] * inv1, a1[6] * inv1, a1[7] * inv1);
        q_sa[k32] = ((tq & 1) == 0) ? (uint32_t)(e0 + 127) : (uint32_t)(e1 + 127);
    }

    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (int iter = 0; iter < n_iter; ++iter) {
        const int cur_t = tile_at(iter);
        const int sk = (2 * iter) % 3;
        const int sv = (2 * iter + 1) % 3;
        const int sfree = (2 * iter + 2) % 3;

        cp_wait<1>();
        __syncthreads();
        const uint4* kd = slot_data(sk);
        const uint8_t* ks = slot_sc(sk);

        float sc[8][4];
        #pragma unroll
        for (int n = 0; n < 8; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            #pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, kd + sw8(8 * (n + mt / 2) + lane % 8, 2 * k32 + mt % 2));
                uint32_t sb0 = ks[(8 * n + g) * 4 + k32];
                uint32_t sb1 = ks[(8 * (n + 1) + g) * 4 + k32];
                uint32_t b_lo[2] = {b[0], b[1]};
                uint32_t b_hi[2] = {b[2], b[3]};
                mma_mx_e4m3(sc[n], qa[k32], b_lo, q_sa[k32], sb0);
                mma_mx_e4m3(sc[n + 1], qa[k32], b_hi, q_sa[k32], sb1);
            }
        }

        const int valid_k = block_len ? block_len[cur_t] : min(BN, max(0, W - cur_t * BN));
        float tm0 = -INFINITY, tm1 = -INFINITY;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int c0 = n * 8 + tq * 2;
            int c1 = c0 + 1;
            if (c0 >= valid_k) { sc[n][0] = -INFINITY; sc[n][2] = -INFINITY; }
            if (c1 >= valid_k) { sc[n][1] = -INFINITY; sc[n][3] = -INFINITY; }
            tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
            tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float n0 = fmaxf(m0, tm0);
        const float n1 = fmaxf(m1, tm1);
        const bool chg0 = (iter > 0) && __any_sync(0xffffffffu, n0 > m0);
        const bool chg1 = (iter > 0) && __any_sync(0xffffffffu, n1 > m1);
        const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
        const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
        const float neg_n0_s8 = -n0 * scale_l2 + 8.0f;
        const float neg_n1_s8 = -n1 * scale_l2 + 8.0f;

        float c0 = 0.0f, c1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int col0 = n * 8 + tq * 2;
            sc[n][0] = (col0 < valid_k) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s8)) : 0.0f;
            sc[n][1] = (col0 + 1 < valid_k) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s8)) : 0.0f;
            sc[n][2] = (col0 < valid_k) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s8)) : 0.0f;
            sc[n][3] = (col0 + 1 < valid_k) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s8)) : 0.0f;
            c0 += sc[n][0] + sc[n][1];
            c1 += sc[n][2] + sc[n][3];
        }
        c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
        c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
        c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
        c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
        if (iter == 0) {
            l0 = c0;
            l1 = c1;
        } else {
            l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
            l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
            if (chg0) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
            }
            if (chg1) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
            }
        }
        m0 = n0;
        m1 = n1;

        uint32_t pa[2][4];
        #pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            const int b = 4 * kg;
            pa[kg][0] = pack_e4m3x4(sc[b + 0][0], sc[b + 0][1], sc[b + 1][0], sc[b + 1][1]);
            pa[kg][1] = pack_e4m3x4(sc[b + 0][2], sc[b + 0][3], sc[b + 1][2], sc[b + 1][3]);
            pa[kg][2] = pack_e4m3x4(sc[b + 2][0], sc[b + 2][1], sc[b + 3][0], sc[b + 3][1]);
            pa[kg][3] = pack_e4m3x4(sc[b + 2][2], sc[b + 2][3], sc[b + 3][2], sc[b + 3][3]);
        }

        if (iter + 1 < n_iter) {
            stage_packed(sfree, k_fp8, k_sc, tile_at(iter + 1));
            commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const uint4* vd = slot_data(sv);
        const uint8_t* vs = slot_sc(sv);

        #pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            #pragma unroll
            for (int i = 0; i < 16; i += 2) {
                const int d_lo = 8 * i;
                const int half_d = d_lo >> 6;
                const int r_base = d_lo & 63;
                uint32_t b[4];
                ldmatrix4(b, vd + sw8(r_base + 8 * (mt / 2) + lane % 8, half_d * 4 + kg * 2 + mt % 2));
                const uint32_t sb0 = vs[kg * 128 + d_lo + g];
                const uint32_t sb1 = vs[kg * 128 + d_lo + 8 + g];
                const uint32_t b_lo[2] = {b[0], b[1]};
                const uint32_t b_hi[2] = {b[2], b[3]};
                mma_mx_e4m3(o[i], pa[kg], b_lo, 119u, sb0);
                mma_mx_e4m3(o[i + 1], pa[kg], b_hi, 119u, sb1);
            }
        }

        if (iter + 1 < n_iter) {
            stage_packed(sk, v_fp8, v_sc, tile_at(iter + 1));
            commit();
        }
    }

    cp_wait<0>();
    const float inv0 = (l0 > 0.0f) ? (256.0f * __frcp_rn(l0)) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (256.0f * __frcp_rn(l1)) : 0.0f;

    const float* c_ptr = C_coarse ? (C_coarse + ((size_t)hd * tiles + qt) * D) : nullptr;
    float wmax = 0.0f;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        int c = d * 8 + tq * 2;
        if (r0 < W) {
            float v0 = o[d][0] * inv0;
            float v1 = o[d][1] * inv0;
            size_t off0 = ((size_t)r0 * H + hd) * D + c;
            if (c_ptr && G_gate) {
                v0 += c_ptr[c] * __bfloat162float(G_gate[off0]);
                v1 += c_ptr[c + 1] * __bfloat162float(G_gate[off0 + 1]);
            }
            __nv_bfloat162 b2 = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(out + off0) = *reinterpret_cast<const uint32_t*>(&b2);
            if (amax_u32) {
                float2 pf = __bfloat1622float2(b2);
                wmax = fmaxf(wmax, fmaxf(fabsf(pf.x), fabsf(pf.y)));
            }
        }
        if (r1 < W) {
            float v2 = o[d][2] * inv1;
            float v3 = o[d][3] * inv1;
            size_t off1 = ((size_t)r1 * H + hd) * D + c;
            if (c_ptr && G_gate) {
                v2 += c_ptr[c] * __bfloat162float(G_gate[off1]);
                v3 += c_ptr[c + 1] * __bfloat162float(G_gate[off1 + 1]);
            }
            __nv_bfloat162 b2 = __floats2bfloat162_rn(v2, v3);
            *reinterpret_cast<uint32_t*>(out + off1) = *reinterpret_cast<const uint32_t*>(&b2);
            if (amax_u32) {
                float2 pf = __bfloat1622float2(b2);
                wmax = fmaxf(wmax, fmaxf(fabsf(pf.x), fabsf(pf.y)));
            }
        }
    }
    if (amax_u32) {
        wmax = tf_h3v_vsa::warp_max(wmax);
        if (lane == 0 && wmax > 0.0f) atomicMax(amax_u32, __float_as_uint(wmax));
    }
}


// Gather rows into VSA padded tile order (src_idx[r] < 0 writes zeros). cols must be multiple of 8.
__global__ void tf_h3v_gather_bf16(
    const bf16* __restrict__ src,
    const int* __restrict__ src_idx,
    bf16* __restrict__ dst,
    int n_pad,
    int cols) {
    int r = blockIdx.x;
    if (r >= n_pad) return;
    int s = src_idx[r];
    int c8 = cols >> 3;
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)r * cols);
    if (s < 0) {
        uint4 z = {0, 0, 0, 0};
        for (int i = threadIdx.x; i < c8; i += blockDim.x) d4[i] = z;
    } else {
        const uint4* s4 = reinterpret_cast<const uint4*>(src + (size_t)s * cols);
        for (int i = threadIdx.x; i < c8; i += blockDim.x) d4[i] = s4[i];
    }
}

// Scatter rows from VSA padded order back to packed sequence order, optionally tracking absmax for NVFP4.
__global__ void tf_h3v_scatter_bf16_amax(
    const bf16* __restrict__ src_pad,
    const int* __restrict__ inv_idx,
    bf16* __restrict__ dst,
    uint32_t* __restrict__ amax_u32,
    int seq_len,
    int cols) {
    int r = blockIdx.x;
    if (r >= seq_len) return;
    int sp = inv_idx[r];
    int c8 = cols >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src_pad + (size_t)sp * cols);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)r * cols);
    float mx = 0.0f;
    for (int i = threadIdx.x; i < c8; i += blockDim.x) {
        uint4 v = s4[i];
        d4[i] = v;
        if (amax_u32) {
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(b[k]);
                mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
    }
    if (amax_u32) {
        mx = tf_h3v_vsa::warp_max(mx);
        if ((threadIdx.x & 31) == 0 && mx > 0.0f) atomicMax(amax_u32, __float_as_uint(mx));
    }
}

} // extern "C"
