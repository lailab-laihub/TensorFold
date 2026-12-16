// Blackwell sm_121a NVFP4 PTX quantization + SWIZZLE_32_4_4 scales + 1-pass fusions (width=4608, 12288)
// + Pre-Packed 2-Kernel D=256 MXFP8 FlashAttention-2 for Ideogram 4.6 dev.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"
#include "common/qmm_frag.cuh"
#include "common/cp_async.cuh"
#include "common/block_scale_mma.cuh"

namespace tf_id46_fp4 {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }

using tf_common::warp_sum;

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float even_v, float odd_v) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 tmp;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n\t"
        "cvt.u32.u8 %0, tmp;\n\t"
        "}" : "=r"(out) : "f"(even_v), "f"(odd_v));
    return static_cast<uint8_t>(out);
}

__device__ __forceinline__ void emit_nvfp4_16(const float (&v)[16], float t_s, int r, int cb, int g, int n_cb,
                                              int K, uint8_t* q_out, uint8_t* s_out, float& bmax_out) {
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    bmax_out = bmax;

    const float scaled_bs = fminf(fmaxf(bmax * __frcp_rn(6.0f * t_s), 0.015625f), 448.0f);
    const __nv_fp8_storage_t bs_fp8 = __nv_cvt_float_to_fp8(scaled_bs, __NV_SATFINITE, __NV_E4M3);
    const float bs_f32 = __half2float(__half(__nv_cvt_fp8_to_halfraw(bs_fp8, __NV_E4M3)));
    const float recip = __frcp_rn(t_s * bs_f32);

    uint8_t packed_bytes[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        packed_bytes[p] = pack_e2m1x2(v[2 * p] * recip, v[2 * p + 1] * recip);
    }
    const int col_blk = cb * 4 + g;
    *reinterpret_cast<uint64_t*>(q_out + (size_t)r * (K / 2) + col_blk * 8) =
        *reinterpret_cast<const uint64_t*>(packed_bytes);

    const uint32_t lane_b = static_cast<uint32_t>(static_cast<uint8_t>(bs_fp8));
    const int lbase = (threadIdx.x & 31) & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, lane_b, lbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, lane_b, lbase + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, lane_b, lbase + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, lane_b, lbase + 3);
    if (g == 0) {
        const int rb = r >> 7, r_hi = (r >> 5) & 3, r_lo = r & 31;
        const size_t s_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_base) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

__device__ __forceinline__ void emit_zero_row(int r, int cb, int g, int n_cb, int K, uint8_t* q_out, uint8_t* s_out) {
    const int col_blk = cb * 4 + g;
    *reinterpret_cast<uint64_t*>(q_out + (size_t)r * (K / 2) + col_blk * 8) = 0ull;
    if (g == 0) {
        const int rb = r >> 7, r_hi = (r >> 5) & 3, r_lo = r & 31;
        const size_t s_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_base) = 0u;
    }
}

}  // namespace tf_id46_fp4

using namespace tf_id46_fp4;

// Vectorized absmax over BF16 tensor [count] -> atomicMax into zero-initialized amax_u32
extern "C" __global__ void __launch_bounds__(256)
tf_id46_absmax_bf16(const bf16* __restrict__ X, uint32_t* __restrict__ amax_u32, int64_t count) {
    __shared__ float smax[8];
    const int64_t tid = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * 256;
    const int64_t n8 = count / 8;
    const uint4* xv = reinterpret_cast<const uint4*>(X);
    float vmax = 0.0f;
    for (int64_t i = tid; i < n8; i += stride) {
        const uint4 w = xv[i];
        const bf16* b = reinterpret_cast<const bf16*>(&w);
#pragma unroll
        for (int j = 0; j < 8; ++j) vmax = fmaxf(vmax, fabsf(__bfloat162float(b[j])));
    }
    if (blockIdx.x == 0) {
        for (int64_t i = n8 * 8 + threadIdx.x; i < count; i += 256) vmax = fmaxf(vmax, fabsf(ld(X + i)));
    }
    vmax = warp_max(vmax);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = vmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = smax[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
    }
}

// Generic BF16 -> NVFP4 + SWIZZLE_32_4_4 quantizer (identical layout for K=4608 or K=12288)
extern "C" __global__ void __launch_bounds__(128)
tf_id46_quant_nvfp4(const bf16* __restrict__ X, const uint32_t* __restrict__ amax_u32, const float* __restrict__ w_t_scale,
                    uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out, float* __restrict__ t_scale_out,
                    float* __restrict__ alpha_out, uint32_t* __restrict__ reset_amax_u32, int M, int K, int M_pad) {
    const float amax = __uint_as_float(*amax_u32);
    const float t_s = fmaxf(amax / (448.0f * 6.0f), 1e-12f);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        if (t_scale_out) *t_scale_out = t_s;
        if (alpha_out && w_t_scale) *alpha_out = t_s * (*w_t_scale);
        if (reset_amax_u32) *reset_amax_u32 = 0u;
    }

    const int n_cb = K / 64;
    const int rb = blockIdx.x >> 2;
    const int r_hi = blockIdx.x & 3;
    const int r_lo = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int row = (int)blockIdx.x * 32 + r_lo;
    const int cb = blockIdx.y;
    const int col_base = cb * 64 + g * 16;

    float v[16];
    float bmax = 0.0f;
    if (row < M) {
        const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)row * K + col_base);
        const uint4 w0 = xp[0];
        const uint4 w1 = xp[1];
        const bf16* b0 = reinterpret_cast<const bf16*>(&w0);
        const bf16* b1 = reinterpret_cast<const bf16*>(&w1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __bfloat162float(b0[i]);
            v[i + 8] = __bfloat162float(b1[i]);
            bmax = fmaxf(bmax, fmaxf(fabsf(v[i]), fabsf(v[i + 8])));
        }
    } else if (row < M_pad) {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    } else {
        return;
    }

    const float scaled_bs = fminf(fmaxf(bmax * __frcp_rn(6.0f * t_s), 0.015625f), 448.0f);
    const __nv_fp8_storage_t bs_fp8 = __nv_cvt_float_to_fp8(scaled_bs, __NV_SATFINITE, __NV_E4M3);
    const float bs_f32 = __half2float(__half(__nv_cvt_fp8_to_halfraw(bs_fp8, __NV_E4M3)));
    const float recip = __frcp_rn(t_s * bs_f32);

    uint8_t packed_bytes[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        packed_bytes[p] = pack_e2m1x2(v[2 * p] * recip, v[2 * p + 1] * recip);
    }
    *reinterpret_cast<uint64_t*>(q_out + (size_t)row * (K / 2) + (size_t)(cb * 4 + g) * 8) =
        *reinterpret_cast<const uint64_t*>(packed_bytes);

    const uint32_t lane_b = static_cast<uint32_t>(static_cast<uint8_t>(bs_fp8));
    const int lbase = threadIdx.x & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, lane_b, lbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, lane_b, lbase + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, lane_b, lbase + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, lane_b, lbase + 3);
    if (g == 0) {
        const size_t s_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_base) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// 1-pass Pre-Attn modulated RMSNorm -> Direct NVFP4 (width=4608, 288 threads = 9 warps, 72 cb).
// Zero intermediate BF16 DRAM write. Uses 1.25x safety-margined prev_amax_u32 while tracking true next_amax_u32.
extern "C" __global__ void __launch_bounds__(288)
tf_id46_mod_rmsnorm_nvfp4(const bf16* __restrict__ X, const bf16* __restrict__ W, const bf16* __restrict__ S,
                          const uint32_t* __restrict__ prev_amax_u32, const float* __restrict__ w_t_scale,
                          uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out, float* __restrict__ alpha_out,
                          uint32_t* __restrict__ next_amax_u32, int M, float eps) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int cb = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int n_cb = 4608 / 64; // 72
    if (r == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (r >= M) {
        emit_zero_row(r, cb, g, n_cb, 4608, q_out, s_out);
        return;
    }

    __shared__ float part[9];
    const int base = threadIdx.x * 16;
    const bf16* x = X + (size_t)r * 4608 + base;
    const uint4 xw0 = *reinterpret_cast<const uint4*>(x);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(x + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    float xs[16], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xs[i] = __bfloat162float(xb0[i]);
        xs[i + 8] = __bfloat162float(xb1[i]);
        ss += xs[i] * xs[i] + xs[i + 8] * xs[i + 8];
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) tot += part[w];
    const float inv = rsqrtf(tot / 4608.0f + eps);

    const uint4 ww0 = *reinterpret_cast<const uint4*>(W + base);
    const uint4 ww1 = *reinterpret_cast<const uint4*>(W + base + 8);
    const uint4 sw0 = *reinterpret_cast<const uint4*>(S + base);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(S + base + 8);
    const bf16* wb0 = reinterpret_cast<const bf16*>(&ww0);
    const bf16* wb1 = reinterpret_cast<const bf16*>(&ww1);
    const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
    const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0 = bf(xs[i] * inv) * __bfloat162float(wb0[i]);
        const float n1 = bf(xs[i + 8] * inv) * __bfloat162float(wb1[i]);
        v[i] = bf(bf(n0) * (1.0f + __bfloat162float(sb0[i])));
        v[i + 8] = bf(bf(n1) * (1.0f + __bfloat162float(sb1[i])));
    }

    float bmax = 0.0f;
    emit_nvfp4_16(v, t_s, r, cb, g, n_cb, 4608, q_out, s_out, bmax);
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 9; ++w) m = fmaxf(m, part[w]);
        if (m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

// 1-pass Sandwich Post-Op + Next Mod-RMSNorm -> Direct NVFP4 (width=4608, 288 threads).
// X += G * rms_norm(Y, W2, eps)
// Quantizes rms_norm(X, Wnext, eps) * (1 + Snext) directly to q_out, s_out!
extern "C" __global__ void __launch_bounds__(288)
tf_id46_sandwich_add_mod_rmsnorm_nvfp4(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ W2,
                                       const bf16* __restrict__ G, const bf16* __restrict__ Wnext,
                                       const bf16* __restrict__ Snext, const uint32_t* __restrict__ prev_amax_u32,
                                       const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out,
                                       uint8_t* __restrict__ s_out, float* __restrict__ alpha_out,
                                       uint32_t* __restrict__ next_amax_u32, int M, float eps) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int cb = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int n_cb = 72;
    if (r == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (r >= M) {
        emit_zero_row(r, cb, g, n_cb, 4608, q_out, s_out);
        return;
    }

    __shared__ float part[9];
    const int base = threadIdx.x * 16;
    bf16* xp = X + (size_t)r * 4608 + base;
    const bf16* yp = Y + (size_t)r * 4608 + base;

    const uint4 yw0 = *reinterpret_cast<const uint4*>(yp);
    const uint4 yw1 = *reinterpret_cast<const uint4*>(yp + 8);
    const bf16* yb0 = reinterpret_cast<const bf16*>(&yw0);
    const bf16* yb1 = reinterpret_cast<const bf16*>(&yw1);
    float ys[16], yss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ys[i] = __bfloat162float(yb0[i]);
        ys[i + 8] = __bfloat162float(yb1[i]);
        yss += ys[i] * ys[i] + ys[i + 8] * ys[i + 8];
    }
    yss = warp_sum(yss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = yss;
    __syncthreads();
    float ytot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) ytot += part[w];
    const float yinv = rsqrtf(ytot / 4608.0f + eps);

    const uint4 xw0 = *reinterpret_cast<const uint4*>(xp);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(xp + 8);
    const uint4 w2w0 = *reinterpret_cast<const uint4*>(W2 + base);
    const uint4 w2w1 = *reinterpret_cast<const uint4*>(W2 + base + 8);
    const uint4 gw0 = *reinterpret_cast<const uint4*>(G + base);
    const uint4 gw1 = *reinterpret_cast<const uint4*>(G + base + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    const bf16* w2b0 = reinterpret_cast<const bf16*>(&w2w0);
    const bf16* w2b1 = reinterpret_cast<const bf16*>(&w2w1);
    const bf16* gb0 = reinterpret_cast<const bf16*>(&gw0);
    const bf16* gb1 = reinterpret_cast<const bf16*>(&gw1);

    float xs[16], xss = 0.0f;
    uint4 out_xw0, out_xw1;
    bf16* oxb0 = reinterpret_cast<bf16*>(&out_xw0);
    bf16* oxb1 = reinterpret_cast<bf16*>(&out_xw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0 = bf(bf(ys[i] * yinv) * __bfloat162float(w2b0[i]));
        const float n1 = bf(bf(ys[i + 8] * yinv) * __bfloat162float(w2b1[i]));
        const float xv0 = bf(__bfloat162float(xb0[i]) + bf(__bfloat162float(gb0[i]) * n0));
        const float xv1 = bf(__bfloat162float(xb1[i]) + bf(__bfloat162float(gb1[i]) * n1));
        xs[i] = xv0;
        xs[i + 8] = xv1;
        xss += xv0 * xv0 + xv1 * xv1;
        oxb0[i] = __float2bfloat16_rn(xv0);
        oxb1[i] = __float2bfloat16_rn(xv1);
    }
    *reinterpret_cast<uint4*>(xp) = out_xw0;
    *reinterpret_cast<uint4*>(xp + 8) = out_xw1;

    __syncthreads();
    xss = warp_sum(xss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = xss;
    __syncthreads();
    float xtot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) xtot += part[w];
    const float xinv = rsqrtf(xtot / 4608.0f + eps);

    const uint4 wnw0 = *reinterpret_cast<const uint4*>(Wnext + base);
    const uint4 wnw1 = *reinterpret_cast<const uint4*>(Wnext + base + 8);
    const uint4 snw0 = *reinterpret_cast<const uint4*>(Snext + base);
    const uint4 snw1 = *reinterpret_cast<const uint4*>(Snext + base + 8);
    const bf16* wnb0 = reinterpret_cast<const bf16*>(&wnw0);
    const bf16* wnb1 = reinterpret_cast<const bf16*>(&wnw1);
    const bf16* snb0 = reinterpret_cast<const bf16*>(&snw0);
    const bf16* snb1 = reinterpret_cast<const bf16*>(&snw1);
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float nn0 = bf(xs[i] * xinv) * __bfloat162float(wnb0[i]);
        const float nn1 = bf(xs[i + 8] * xinv) * __bfloat162float(wnb1[i]);
        v[i] = bf(bf(nn0) * (1.0f + __bfloat162float(snb0[i])));
        v[i + 8] = bf(bf(nn1) * (1.0f + __bfloat162float(snb1[i])));
    }

    float bmax = 0.0f;
    emit_nvfp4_16(v, t_s, r, cb, g, n_cb, 4608, q_out, s_out, bmax);
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 9; ++w) m = fmaxf(m, part[w]);
        if (m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

// 1-pass SwiGLU (silu(w1) * w3) -> Direct NVFP4 (width=12288, Grid=(M_pad, 3), Block=256).
extern "C" __global__ void __launch_bounds__(256)
tf_id46_swiglu_nvfp4(const bf16* __restrict__ W13, const uint32_t* __restrict__ prev_amax_u32,
                     const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out,
                     float* __restrict__ alpha_out, uint32_t* __restrict__ next_amax_u32, int M, int width) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int tid = blockIdx.y * 256 + threadIdx.x;
    const int c = tid * 16;
    const int cb = tid >> 2;
    const int g = tid & 3;
    const int n_cb = width / 64;
    if (r == 0 && blockIdx.y == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (c >= width) return;
    if (r >= M) {
        emit_zero_row(r, cb, g, n_cb, width, q_out, s_out);
        return;
    }

    const size_t row_off = (size_t)r * 2 * width + c;
    const uint4 gw0 = *reinterpret_cast<const uint4*>(W13 + row_off);
    const uint4 gw1 = *reinterpret_cast<const uint4*>(W13 + row_off + 8);
    const uint4 uw0 = *reinterpret_cast<const uint4*>(W13 + row_off + width);
    const uint4 uw1 = *reinterpret_cast<const uint4*>(W13 + row_off + width + 8);
    const bf16* gb0 = reinterpret_cast<const bf16*>(&gw0);
    const bf16* gb1 = reinterpret_cast<const bf16*>(&gw1);
    const bf16* ub0 = reinterpret_cast<const bf16*>(&uw0);
    const bf16* ub1 = reinterpret_cast<const bf16*>(&uw1);

    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g0 = __bfloat162float(gb0[i]);
        const float u0 = __bfloat162float(ub0[i]);
        v[i] = bf(bf(__fdividef(g0, 1.0f + __expf(-g0))) * u0);
        const float g1 = __bfloat162float(gb1[i]);
        const float u1 = __bfloat162float(ub1[i]);
        v[i + 8] = bf(bf(__fdividef(g1, 1.0f + __expf(-g1))) * u1);
    }

    float bmax = 0.0f;
    emit_nvfp4_16(v, t_s, r, cb, g, n_cb, width, q_out, s_out, bmax);

    __shared__ float smax[8];
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = smax[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

// ============================================================================
// Pre-Packed 2-Kernel Blackwell sm_121a D=256 MXFP8 FlashAttention-2
// ============================================================================
namespace tf_id46_fa2_fp8 {

using qmm_frag::commit;
using qmm_frag::cp16;
using qmm_frag::cp16z;
using qmm_frag::ldmatrix4;
using tf_common::cp_wait;
using tf_common::mma_mx_e4m3;

constexpr int D = 256;
constexpr int C32 = D / 8;     // 32 uint4s per BF16 row
constexpr int C16 = D / 16;    // 16 uint4s per FP8 row
constexpr int BN = 64;         // keys per tile
constexpr int SLOT_DATA_U4 = 1024; // 64 * 16 uint4 = 16 KiB
constexpr int SLOT_SC_U4 = 32;     // 512 uint8 = 32 uint4 = 512 B
constexpr int SLOT_STRIDE_U4 = SLOT_DATA_U4 + SLOT_SC_U4; // 1056 uint4 = 16896 B (3 slots = 50688 B)
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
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
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float v0, float v1, float v2, float v3) {
    const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t p1_0 = __nv_cvt_float_to_fp8(v2, __NV_SATFINITE, __NV_E4M3);
    (void)p1_0;
    const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)p0 | ((uint32_t)p1 << 16);
}

__device__ __forceinline__ int sw32(int r, int c) { return r * C32 + (c ^ (r & 7)); }
__device__ __forceinline__ int sw16(int r, int c) { return r * C16 + (c ^ (r & 7)); }

}  // namespace tf_id46_fa2_fp8

extern "C" __global__ void __launch_bounds__(256)
tf_id46_pack_kv_mxfp8_d256(const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
                           uint4* __restrict__ k_fp8, uint8_t* __restrict__ k_sc, uint4* __restrict__ v_fp8,
                           uint8_t* __restrict__ v_sc, int limit, int H, int tiles) {
    using namespace tf_id46_fa2_fp8;
    constexpr int BF16_SLOT_U4 = BN * C32; // 2048 uint4 = 32 KiB
    extern __shared__ uint4 v_smem[];

    const int tile = blockIdx.x;
    const int hd = blockIdx.y;
    const int key0 = tile * BN;
    const size_t tile_idx = (size_t)hd * tiles + tile;

    // 1. Async stage V tile into 32 KiB SMEM
    for (int i = threadIdx.x; i < BF16_SLOT_U4; i += 256) {
        const int r = i / C32;
        const int c = i % C32;
        const int key = key0 + r;
        const bool in = key < limit;
        const int safe_key = in ? key : 0;
        cp16z(v_smem + sw32(r, c), vc + ((int64_t)safe_key * H + hd) * D + c * 8, in);
    }
    commit();

    // 2. Overlap with global K -> MXFP8 direct quantization (zero SMEM, 64 keys x 8 k32 = 512 tasks -> 2 per thread)
    uint4* k_dst = k_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* ks_dst = k_sc + tile_idx * 512;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int task = half * 256 + threadIdx.x;
        const int kr = task >> 3; // 0..63
        const int kg = task & 7;  // 0..7
        const int key = key0 + kr;
        if (key < limit) {
            const __nv_bfloat16* kp = kc + ((int64_t)key * H + hd) * D + kg * 32;
            float kf[32];
            float kmx = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 w = *reinterpret_cast<const uint4*>(kp + c * 8);
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float fv = __bfloat162float(kb[i]);
                    kf[c * 8 + i] = fv;
                    kmx = fmaxf(kmx, fabsf(fv));
                }
            }
            const int ek = fp8_exp(kmx);
            const float invk = pow2_f32(-ek);
            uint4 u0, u1;
            uint32_t* p0_u = reinterpret_cast<uint32_t*>(&u0);
            uint32_t* p1_u = reinterpret_cast<uint32_t*>(&u1);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                p0_u[c] = pack_e4m3x4(kf[4 * c + 0] * invk, kf[4 * c + 1] * invk,
                                      kf[4 * c + 2] * invk, kf[4 * c + 3] * invk);
                p1_u[c] = pack_e4m3x4(kf[16 + 4 * c + 0] * invk, kf[16 + 4 * c + 1] * invk,
                                      kf[16 + 4 * c + 2] * invk, kf[16 + 4 * c + 3] * invk);
            }
            k_dst[sw16(kr, 2 * kg + 0)] = u0;
            k_dst[sw16(kr, 2 * kg + 1)] = u1;
            ks_dst[kr * 8 + kg] = (uint8_t)(ek + 127);
        } else {
            k_dst[sw16(kr, 2 * kg + 0)] = make_uint4(0u, 0u, 0u, 0u);
            k_dst[sw16(kr, 2 * kg + 1)] = make_uint4(0u, 0u, 0u, 0u);
            ks_dst[kr * 8 + kg] = 127u;
        }
    }

    cp_wait<0>();
    __syncthreads();

    // 3. Quantize + transpose + permute V across two kg=0..1 halves of 32 keys each
    // 256 threads handle exact d = threadIdx.x (0..255). Read both kg=0 and kg=1 before overwriting v_smem!
    uint4* v_dst = v_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* vs_dst = v_sc + tile_idx * 512;
    const int d = threadIdx.x;
    const int d8 = d >> 3;
    const int dr = d & 7;
    uint4 u_kg[2][2];
    int ev_kg[2];
#pragma unroll
    for (int kg = 0; kg < 2; ++kg) {
        float vf[32], vmx = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(v_smem + sw32(32 * kg + r, d8));
            const float fv = __bfloat162float(vp[dr]);
            vf[r] = fv;
            vmx = fmaxf(vmx, fabsf(fv));
        }
        const int ev = fp8_exp(vmx);
        const float invv = pow2_f32(-ev);
        ev_kg[kg] = ev;
        uint32_t* w0 = reinterpret_cast<uint32_t*>(&u_kg[kg][0]);
        uint32_t* w1 = reinterpret_cast<uint32_t*>(&u_kg[kg][1]);
        w0[0] = pack_e4m3x4(vf[0] * invv, vf[1] * invv, vf[8] * invv, vf[9] * invv);
        w0[1] = pack_e4m3x4(vf[2] * invv, vf[3] * invv, vf[10] * invv, vf[11] * invv);
        w0[2] = pack_e4m3x4(vf[4] * invv, vf[5] * invv, vf[12] * invv, vf[13] * invv);
        w0[3] = pack_e4m3x4(vf[6] * invv, vf[7] * invv, vf[14] * invv, vf[15] * invv);
        w1[0] = pack_e4m3x4(vf[16] * invv, vf[17] * invv, vf[24] * invv, vf[25] * invv);
        w1[1] = pack_e4m3x4(vf[18] * invv, vf[19] * invv, vf[26] * invv, vf[27] * invv);
        w1[2] = pack_e4m3x4(vf[20] * invv, vf[21] * invv, vf[28] * invv, vf[29] * invv);
        w1[3] = pack_e4m3x4(vf[22] * invv, vf[23] * invv, vf[30] * invv, vf[31] * invv);
    }

    __syncthreads();
    const int r_v = d & 63;
    const int q_d = d >> 6; // 0..3
    v_smem[sw16(r_v, q_d * 4 + 0)] = u_kg[0][0];
    v_smem[sw16(r_v, q_d * 4 + 1)] = u_kg[0][1];
    v_smem[sw16(r_v, q_d * 4 + 2)] = u_kg[1][0];
    v_smem[sw16(r_v, q_d * 4 + 3)] = u_kg[1][1];
    vs_dst[0 * 256 + d] = (uint8_t)(ev_kg[0] + 127);
    vs_dst[1 * 256 + d] = (uint8_t)(ev_kg[1] + 127);
    __syncthreads();
    for (int j = 0; j < 4; ++j) {
        v_dst[threadIdx.x + j * 256] = v_smem[threadIdx.x + j * 256];
    }
}

extern "C" __global__ void __launch_bounds__(256, 1)
tf_id46_fa2_mxfp8_prepacked_d256_w8(const __nv_bfloat16* __restrict__ q, const uint4* __restrict__ k_fp8,
                                    const uint8_t* __restrict__ k_sc, const uint4* __restrict__ v_fp8,
                                    const uint8_t* __restrict__ v_sc, __nv_bfloat16* __restrict__ out,
                                    int L, int H, int tiles, float scale) {
    using namespace tf_id46_fa2_fp8;
    constexpr int WARPS = 8;

    extern __shared__ uint4 smem[];
    auto slot_data = [&](int s) -> uint4* { return smem + s * SLOT_STRIDE_U4; };
    auto slot_sc = [&](int s) -> const uint8_t* {
        return reinterpret_cast<const uint8_t*>(smem + s * SLOT_STRIDE_U4 + SLOT_DATA_U4);
    };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= L) return;

    const int full_tiles = L / BN;
    const float scale_l2 = scale * LOG2E;
    const size_t hd_base = (size_t)hd * tiles;

    auto stage_packed = [&](int s, const uint4* src_d, const uint8_t* src_s, int t_idx) {
        const size_t tidx = hd_base + t_idx;
        const uint4* sd = src_d + tidx * SLOT_DATA_U4;
        const uint4* ss = reinterpret_cast<const uint4*>(src_s + tidx * 512);
        uint4* dst = slot_data(s);
#pragma unroll
        for (int j = 0; j < 4; ++j) cp16(dst + threadIdx.x + j * 256, sd + threadIdx.x + j * 256);
        if (threadIdx.x < 32) cp16(dst + SLOT_DATA_U4 + threadIdx.x, ss + threadIdx.x);
    };

    stage_packed(0, k_fp8, k_sc, 0);
    commit();
    stage_packed(1, v_fp8, v_sc, 0);
    commit();

    uint32_t qa[8][4];
    uint32_t q_sa[8];
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
    const __nv_bfloat16* q0_ptr = q + ((int64_t)min(r0, L - 1) * H + hd) * D;
    const __nv_bfloat16* q1_ptr = q + ((int64_t)min(r1, L - 1) * H + hd) * D;
#pragma unroll
    for (int k32 = 0; k32 < 8; ++k32) {
        float a0[8] = {0}, a1[8] = {0};
        float mx0 = 0.0f, mx1 = 0.0f;
        if (r0 < L) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + 16 + tq * 4);
            const __nv_bfloat16* b_lo = reinterpret_cast<const __nv_bfloat16*>(&u_lo);
            const __nv_bfloat16* b_hi = reinterpret_cast<const __nv_bfloat16*>(&u_hi);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a0[i] = __bfloat162float(b_lo[i]);
                a0[i + 4] = __bfloat162float(b_hi[i]);
                mx0 = fmaxf(mx0, fmaxf(fabsf(a0[i]), fabsf(a0[i + 4])));
            }
        }
        if (r1 < L) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + 16 + tq * 4);
            const __nv_bfloat16* b_lo = reinterpret_cast<const __nv_bfloat16*>(&u_lo);
            const __nv_bfloat16* b_hi = reinterpret_cast<const __nv_bfloat16*>(&u_hi);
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
        const int e0 = fp8_exp(mx0);
        const int e1 = fp8_exp(mx1);
        const float inv0 = pow2_f32(-e0);
        const float inv1 = pow2_f32(-e1);
        qa[k32][0] = pack_e4m3x4(a0[0] * inv0, a0[1] * inv0, a0[2] * inv0, a0[3] * inv0);
        qa[k32][1] = pack_e4m3x4(a1[0] * inv1, a1[1] * inv1, a1[2] * inv1, a1[3] * inv1);
        qa[k32][2] = pack_e4m3x4(a0[4] * inv0, a0[5] * inv0, a0[6] * inv0, a0[7] * inv0);
        qa[k32][3] = pack_e4m3x4(a1[4] * inv1, a1[5] * inv1, a1[6] * inv1, a1[7] * inv1);
        q_sa[k32] = ((tq & 1) == 0) ? (uint32_t)(e0 + 127) : (uint32_t)(e1 + 127);
    }

    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (int t = 0; t < tiles; ++t) {
        const int sk = (2 * t) % 3;
        const int sv = (2 * t + 1) % 3;
        const int sfree = (2 * t + 2) % 3;

        cp_wait<1>();
        __syncthreads();
        const uint4* kd = slot_data(sk);
        const uint8_t* ks = slot_sc(sk);

        float sc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
#pragma unroll
        for (int k32 = 0; k32 < 8; ++k32) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, kd + sw16(8 * (n + mt / 2) + lane % 8, 2 * k32 + mt % 2));
                const uint32_t sb0 = ks[(8 * n + g) * 8 + k32];
                const uint32_t sb1 = ks[(8 * (n + 1) + g) * 8 + k32];
                const uint32_t b_lo[2] = {b[0], b[1]};
                const uint32_t b_hi[2] = {b[2], b[3]};
                mma_mx_e4m3(sc[n], qa[k32], b_lo, q_sa[k32], sb0);
                mma_mx_e4m3(sc[n + 1], qa[k32], b_hi, q_sa[k32], sb1);
            }
        }

        uint32_t pa[2][4];
        if (t < full_tiles) {
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s8 = -n0 * scale_l2 + 8.0f;
            const float neg_n1_s8 = -n1 * scale_l2 + 8.0f;
            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                sc[n][0] = ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s8));
                sc[n][1] = ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s8));
                sc[n][2] = ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s8));
                sc[n][3] = ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s8));
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        } else {
            const int kb = t * BN + 2 * tq;
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                if (c >= L) sc[n][0] = -INFINITY, sc[n][2] = -INFINITY;
                if (c + 1 >= L) sc[n][1] = -INFINITY, sc[n][3] = -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s8 = -n0 * scale_l2 + 8.0f;
            const float neg_n1_s8 = -n1 * scale_l2 + 8.0f;
            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < L) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][1] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][2] = (c < L) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s8)) : 0.0f;
                sc[n][3] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s8)) : 0.0f;
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        }

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            const int b = 4 * kg;
            pa[kg][0] = pack_e4m3x4(sc[b + 0][0], sc[b + 0][1], sc[b + 1][0], sc[b + 1][1]);
            pa[kg][1] = pack_e4m3x4(sc[b + 0][2], sc[b + 0][3], sc[b + 1][2], sc[b + 1][3]);
            pa[kg][2] = pack_e4m3x4(sc[b + 2][0], sc[b + 2][1], sc[b + 3][0], sc[b + 3][1]);
            pa[kg][3] = pack_e4m3x4(sc[b + 2][2], sc[b + 2][3], sc[b + 3][2], sc[b + 3][3]);
        }

        if (t + 1 < tiles) stage_packed(sfree, k_fp8, k_sc, t + 1);
        commit();

        cp_wait<1>();
        __syncthreads();
        const uint4* vd = slot_data(sv);
        const uint8_t* vs = slot_sc(sv);

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
                const int d_lo = 8 * i;
                const int q_d = d_lo >> 6; // 0..3
                const int r_base = d_lo & 63;
                uint32_t b[4];
                ldmatrix4(b, vd + sw16(r_base + 8 * (mt / 2) + lane % 8, q_d * 4 + kg * 2 + mt % 2));
                const uint32_t sb0 = vs[kg * 256 + d_lo + g];
                const uint32_t sb1 = vs[kg * 256 + d_lo + 8 + g];
                const uint32_t b_lo[2] = {b[0], b[1]};
                const uint32_t b_hi[2] = {b[2], b[3]};
                mma_mx_e4m3(o[i], pa[kg], b_lo, 119u, sb0);
                mma_mx_e4m3(o[i + 1], pa[kg], b_hi, 119u, sb1);
            }
        }

        if (t + 1 < tiles) stage_packed(sk, v_fp8, v_sc, t + 1);
        commit();
    }

    cp_wait<0>();
    const float inv0 = (l0 > 0.0f) ? (256.0f * __frcp_rn(l0)) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (256.0f * __frcp_rn(l1)) : 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int d = 8 * i + 2 * tq;
        if (r0 < L) {
            const __nv_bfloat162 pv = __floats2bfloat162_rn(o[i][0] * inv0, o[i][1] * inv0);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
        }
        if (r1 < L) {
            const __nv_bfloat162 pv = __floats2bfloat162_rn(o[i][2] * inv1, o[i][3] * inv1);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
        }
    }
}

// Fused Q/K RMSNorm (D=256) + split-half MRoPE -> BF16 Qout + packed MXFP8 K_fp8/K_sc & V_fp8/V_sc directly from QKV!
extern "C" __global__ void __launch_bounds__(256)
tf_id46_qk_mrope_pack_mxfp8_d256(const __nv_bfloat16* __restrict__ QKV,
                                 const __nv_bfloat16* __restrict__ NQ, const __nv_bfloat16* __restrict__ NK,
                                 const float* __restrict__ CS, const float* __restrict__ SN,
                                 __nv_bfloat16* __restrict__ Qout,
                                 uint4* __restrict__ k_fp8, uint8_t* __restrict__ k_sc,
                                 uint4* __restrict__ v_fp8, uint8_t* __restrict__ v_sc,
                                 int L, int H, int tiles, float eps) {
    using namespace tf_id46_fa2_fp8;
    constexpr int BF16_SLOT_U4 = BN * C32; // 2048 uint4 = 32 KiB
    extern __shared__ uint4 v_smem[];

    const int tile = blockIdx.x;
    const int hd = blockIdx.y;
    const int key0 = tile * BN;
    const int hidden = H * D;
    const size_t tile_idx = (size_t)hd * tiles + tile;

    // 1. Async stage V tile straight from QKV + 2*hidden into 32 KiB SMEM
    for (int i = threadIdx.x; i < BF16_SLOT_U4; i += 256) {
        const int r = i / C32;
        const int c = i % C32;
        const int key = key0 + r;
        const bool in = key < L;
        const int safe_key = in ? key : 0;
        cp16z(v_smem + sw32(r, c), QKV + ((int64_t)safe_key * 3 * hidden + 2 * hidden + hd * D) + c * 8, in);
    }
    commit();

    // 2. Overlap V copy with 8 warps processing Q/K RMSNorm + MRoPE across 64 rows -> BF16 Qout + MXFP8 k_fp8/k_sc
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lane_g = lane & 3;
    const int kg = lane >> 2;
    const float sign = (lane < 16) ? -1.0f : 1.0f;
    const int j_base = (lane & 15) * 8;

    const uint4 nqr = *reinterpret_cast<const uint4*>(NQ + lane * 8);
    const uint4 nkr = *reinterpret_cast<const uint4*>(NK + lane * 8);
    const __nv_bfloat16* nqb = reinterpret_cast<const __nv_bfloat16*>(&nqr);
    const __nv_bfloat16* nkb = reinterpret_cast<const __nv_bfloat16*>(&nkr);
    float nqf[8], nkf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nqf[i] = __bfloat162float(nqb[i]);
        nkf[i] = __bfloat162float(nkb[i]);
    }

    uint4* k_dst = k_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* ks_dst = k_sc + tile_idx * 512;

#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int kr = warp + step * 8;
        const int r = key0 + kr;
        if (r < L) {
            const size_t in_off = ((size_t)r * 3 * hidden + hd * D) + lane * 8;
            const uint4 qraw = *reinterpret_cast<const uint4*>(QKV + in_off);
            const uint4 kraw = *reinterpret_cast<const uint4*>(QKV + in_off + hidden);
            const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qraw);
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kraw);

            float q[8], k[8], qss = 0.0f, kss = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = __bfloat162float(qb[i]);
                k[i] = __bfloat162float(kb[i]);
                qss += q[i] * q[i];
                kss += k[i] * k[i];
            }
            qss = warp_sum(qss);
            kss = warp_sum(kss);
            const float qinv = rsqrtf(qss / 256.0f + eps);
            const float kinv = rsqrtf(kss / 256.0f + eps);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = bf(q[i] * qinv) * nqf[i];
                k[i] = bf(k[i] * kinv) * nkf[i];
            }

            const float* cs_row = CS + (size_t)r * 128 + j_base;
            const float* sn_row = SN + (size_t)r * 128 + j_base;
            uint4 qo_w;
            __nv_bfloat16* qob = reinterpret_cast<__nv_bfloat16*>(&qo_w);
            float ko[8];
            float kmx = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qp = sign * __shfl_xor_sync(0xffffffffu, q[i], 16);
                const float kp = sign * __shfl_xor_sync(0xffffffffu, k[i], 16);
                const float c = cs_row[i];
                const float s = sn_row[i];
                qob[i] = __float2bfloat16_rn(q[i] * c + qp * s);
                ko[i] = bf(k[i] * c + kp * s);
                kmx = fmaxf(kmx, fabsf(ko[i]));
            }
            *reinterpret_cast<uint4*>(Qout + ((size_t)r * hidden + hd * D) + lane * 8) = qo_w;

            // Reduce 4 lanes (32 elements per MXFP8 K-block)
            kmx = fmaxf(kmx, __shfl_xor_sync(0xffffffffu, kmx, 1));
            kmx = fmaxf(kmx, __shfl_xor_sync(0xffffffffu, kmx, 2));
            const int ek = fp8_exp(kmx);
            const float invk = pow2_f32(-ek);
            const uint32_t p0 = pack_e4m3x4(ko[0] * invk, ko[1] * invk, ko[2] * invk, ko[3] * invk);
            const uint32_t p1 = pack_e4m3x4(ko[4] * invk, ko[5] * invk, ko[6] * invk, ko[7] * invk);
            *reinterpret_cast<uint2*>(reinterpret_cast<uint64_t*>(k_dst + sw16(kr, 2 * kg + (lane_g >> 1))) + (lane_g & 1)) =
                make_uint2(p0, p1);
            if (lane_g == 0) ks_dst[kr * 8 + kg] = (uint8_t)(ek + 127);
        } else {
            *reinterpret_cast<uint2*>(reinterpret_cast<uint64_t*>(k_dst + sw16(kr, 2 * kg + (lane_g >> 1))) + (lane_g & 1)) =
                make_uint2(0u, 0u);
            if (lane_g == 0) ks_dst[kr * 8 + kg] = 127u;
        }
    }

    cp_wait<0>();
    __syncthreads();

    // 3. Quantize + transpose + permute V across two kg=0..1 halves of 32 keys each
    uint4* v_dst = v_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* vs_dst = v_sc + tile_idx * 512;
    const int d = threadIdx.x;
    const int d8 = d >> 3;
    const int dr = d & 7;
    uint4 u_kg[2][2];
    int ev_kg[2];
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        float vf[32], vmx = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(v_smem + sw32(32 * kv + r, d8));
            const float fv = __bfloat162float(vp[dr]);
            vf[r] = fv;
            vmx = fmaxf(vmx, fabsf(fv));
        }
        const int ev = fp8_exp(vmx);
        const float invv = pow2_f32(-ev);
        ev_kg[kv] = ev;
        uint32_t* w0 = reinterpret_cast<uint32_t*>(&u_kg[kv][0]);
        uint32_t* w1 = reinterpret_cast<uint32_t*>(&u_kg[kv][1]);
        w0[0] = pack_e4m3x4(vf[0] * invv, vf[1] * invv, vf[8] * invv, vf[9] * invv);
        w0[1] = pack_e4m3x4(vf[2] * invv, vf[3] * invv, vf[10] * invv, vf[11] * invv);
        w0[2] = pack_e4m3x4(vf[4] * invv, vf[5] * invv, vf[12] * invv, vf[13] * invv);
        w0[3] = pack_e4m3x4(vf[6] * invv, vf[7] * invv, vf[14] * invv, vf[15] * invv);
        w1[0] = pack_e4m3x4(vf[16] * invv, vf[17] * invv, vf[24] * invv, vf[25] * invv);
        w1[1] = pack_e4m3x4(vf[18] * invv, vf[19] * invv, vf[26] * invv, vf[27] * invv);
        w1[2] = pack_e4m3x4(vf[20] * invv, vf[21] * invv, vf[28] * invv, vf[29] * invv);
        w1[3] = pack_e4m3x4(vf[22] * invv, vf[23] * invv, vf[30] * invv, vf[31] * invv);
    }

    __syncthreads();
    const int r_v = d & 63;
    const int q_d = d >> 6;
    v_smem[sw16(r_v, q_d * 4 + 0)] = u_kg[0][0];
    v_smem[sw16(r_v, q_d * 4 + 1)] = u_kg[0][1];
    v_smem[sw16(r_v, q_d * 4 + 2)] = u_kg[1][0];
    v_smem[sw16(r_v, q_d * 4 + 3)] = u_kg[1][1];
    vs_dst[0 * 256 + d] = (uint8_t)(ev_kg[0] + 127);
    vs_dst[1 * 256 + d] = (uint8_t)(ev_kg[1] + 127);
    __syncthreads();
    for (int j = 0; j < 4; ++j) {
        v_dst[threadIdx.x + j * 256] = v_smem[threadIdx.x + j * 256];
    }
}

// Fused D=256 MXFP8 FlashAttention-2 + Direct-to-NVFP4 epilogue for o_proj
extern "C" __global__ void __launch_bounds__(256, 1)
tf_id46_fa2_mxfp8_prepacked_d256_w8_nvfp4(
    const __nv_bfloat16* __restrict__ q, const uint4* __restrict__ k_fp8,
    const uint8_t* __restrict__ k_sc, const uint4* __restrict__ v_fp8,
    const uint8_t* __restrict__ v_sc,
    const uint32_t* __restrict__ prev_amax_u32, const float* __restrict__ w_t_scale,
    uint8_t* __restrict__ fp4_q, uint8_t* __restrict__ fp4_s, float* __restrict__ alpha_out,
    uint32_t* __restrict__ next_amax_u32, int L, int H, int tiles, float scale) {
    using namespace tf_id46_fa2_fp8;
    constexpr int WARPS = 8;

    extern __shared__ uint4 smem[];
    auto slot_data = [&](int s) -> uint4* { return smem + s * SLOT_STRIDE_U4; };
    auto slot_sc = [&](int s) -> const uint8_t* {
        return reinterpret_cast<const uint8_t*>(smem + s * SLOT_STRIDE_U4 + SLOT_DATA_U4);
    };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= L) return;

    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    if (blockIdx.x == 0 && hd == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }

    const int full_tiles = L / BN;
    const float scale_l2 = scale * LOG2E;
    const size_t hd_base = (size_t)hd * tiles;

    auto stage_packed = [&](int s, const uint4* src_d, const uint8_t* src_s, int t_idx) {
        const size_t tidx = hd_base + t_idx;
        const uint4* sd = src_d + tidx * SLOT_DATA_U4;
        const uint4* ss = reinterpret_cast<const uint4*>(src_s + tidx * 512);
        uint4* dst = slot_data(s);
#pragma unroll
        for (int j = 0; j < 4; ++j) cp16(dst + threadIdx.x + j * 256, sd + threadIdx.x + j * 256);
        if (threadIdx.x < 32) cp16(dst + SLOT_DATA_U4 + threadIdx.x, ss + threadIdx.x);
    };

    stage_packed(0, k_fp8, k_sc, 0);
    commit();
    stage_packed(1, v_fp8, v_sc, 0);
    commit();

    uint32_t qa[8][4];
    uint32_t q_sa[8];
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
    const __nv_bfloat16* q0_ptr = q + ((int64_t)min(r0, L - 1) * H + hd) * D;
    const __nv_bfloat16* q1_ptr = q + ((int64_t)min(r1, L - 1) * H + hd) * D;
#pragma unroll
    for (int k32 = 0; k32 < 8; ++k32) {
        float a0[8] = {0}, a1[8] = {0};
        float mx0 = 0.0f, mx1 = 0.0f;
        if (r0 < L) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + 16 + tq * 4);
            const __nv_bfloat16* b_lo = reinterpret_cast<const __nv_bfloat16*>(&u_lo);
            const __nv_bfloat16* b_hi = reinterpret_cast<const __nv_bfloat16*>(&u_hi);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                a0[c] = __bfloat162float(b_lo[c]);
                a0[c + 4] = __bfloat162float(b_hi[c]);
                mx0 = fmaxf(mx0, fmaxf(fabsf(a0[c]), fabsf(a0[c + 4])));
            }
        }
        if (r1 < L) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + 16 + tq * 4);
            const __nv_bfloat16* b_lo = reinterpret_cast<const __nv_bfloat16*>(&u_lo);
            const __nv_bfloat16* b_hi = reinterpret_cast<const __nv_bfloat16*>(&u_hi);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                a1[c] = __bfloat162float(b_lo[c]);
                a1[c + 4] = __bfloat162float(b_hi[c]);
                mx1 = fmaxf(mx1, fmaxf(fabsf(a1[c]), fabsf(a1[c + 4])));
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const int e0 = fp8_exp(mx0);
        const int e1 = fp8_exp(mx1);
        const float inv_s0 = pow2_f32(-e0);
        const float inv_s1 = pow2_f32(-e1);
        qa[k32][0] = pack_e4m3x4(a0[0] * inv_s0, a0[1] * inv_s0, a0[2] * inv_s0, a0[3] * inv_s0);
        qa[k32][1] = pack_e4m3x4(a1[0] * inv_s1, a1[1] * inv_s1, a1[2] * inv_s1, a1[3] * inv_s1);
        qa[k32][2] = pack_e4m3x4(a0[4] * inv_s0, a0[5] * inv_s0, a0[6] * inv_s0, a0[7] * inv_s0);
        qa[k32][3] = pack_e4m3x4(a1[4] * inv_s1, a1[5] * inv_s1, a1[6] * inv_s1, a1[7] * inv_s1);
        q_sa[k32] = ((tq & 1) == 0) ? (uint32_t)(e0 + 127) : (uint32_t)(e1 + 127);
    }

    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (int t = 0; t < tiles; ++t) {
        const int sk = (2 * t) % 3;
        const int sv = (2 * t + 1) % 3;
        const int sfree = (2 * t + 2) % 3;

        cp_wait<1>();
        __syncthreads();
        const uint4* kd = slot_data(sk);
        const uint8_t* ks = slot_sc(sk);

        float sc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;

#pragma unroll
        for (int k32 = 0; k32 < 8; ++k32) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, kd + sw16(8 * (n + mt / 2) + lane % 8, 2 * k32 + mt % 2));
                const uint32_t sb0 = ks[(8 * n + g) * 8 + k32];
                const uint32_t sb1 = ks[(8 * (n + 1) + g) * 8 + k32];
                const uint32_t b_lo[2] = {b[0], b[1]};
                const uint32_t b_hi[2] = {b[2], b[3]};
                mma_mx_e4m3(sc[n], qa[k32], b_lo, q_sa[k32], sb0);
                mma_mx_e4m3(sc[n + 1], qa[k32], b_hi, q_sa[k32], sb1);
            }
        }

        uint32_t pa[2][4];
        if (t < full_tiles) {
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s8 = -n0 * scale_l2 + 8.0f;
            const float neg_n1_s8 = -n1 * scale_l2 + 8.0f;
            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                sc[n][0] = ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s8));
                sc[n][1] = ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s8));
                sc[n][2] = ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s8));
                sc[n][3] = ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s8));
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        } else {
            const int kb = t * BN + 2 * tq;
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                if (c >= L) sc[n][0] = -INFINITY, sc[n][2] = -INFINITY;
                if (c + 1 >= L) sc[n][1] = -INFINITY, sc[n][3] = -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s8 = -n0 * scale_l2 + 8.0f;
            const float neg_n1_s8 = -n1 * scale_l2 + 8.0f;
            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < L) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][1] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][2] = (c < L) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s8)) : 0.0f;
                sc[n][3] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s8)) : 0.0f;
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        }

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            const int b = 4 * kg;
            pa[kg][0] = pack_e4m3x4(sc[b + 0][0], sc[b + 0][1], sc[b + 1][0], sc[b + 1][1]);
            pa[kg][1] = pack_e4m3x4(sc[b + 0][2], sc[b + 0][3], sc[b + 1][2], sc[b + 1][3]);
            pa[kg][2] = pack_e4m3x4(sc[b + 2][0], sc[b + 2][1], sc[b + 3][0], sc[b + 3][1]);
            pa[kg][3] = pack_e4m3x4(sc[b + 2][2], sc[b + 2][3], sc[b + 3][2], sc[b + 3][3]);
        }

        if (t + 1 < tiles) stage_packed(sfree, k_fp8, k_sc, t + 1);
        commit();

        cp_wait<1>();
        __syncthreads();
        const uint4* vd = slot_data(sv);
        const uint8_t* vs = slot_sc(sv);

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
                const int d_lo = 8 * i;
                const int q_d = d_lo >> 6;
                const int r_base = d_lo & 63;
                uint32_t b[4];
                ldmatrix4(b, vd + sw16(r_base + 8 * (mt / 2) + lane % 8, q_d * 4 + kg * 2 + mt % 2));
                const uint32_t sb0 = vs[kg * 256 + d_lo + g];
                const uint32_t sb1 = vs[kg * 256 + d_lo + 8 + g];
                const uint32_t b_lo[2] = {b[0], b[1]};
                const uint32_t b_hi[2] = {b[2], b[3]};
                mma_mx_e4m3(o[i], pa[kg], b_lo, 119u, sb0);
                mma_mx_e4m3(o[i + 1], pa[kg], b_hi, 119u, sb1);
            }
        }

        if (t + 1 < tiles) stage_packed(sk, v_fp8, v_sc, t + 1);
        commit();
    }

    cp_wait<0>();
    __syncthreads();

    // Epilogue: reuse SMEM (`50688 B` >= `18432 B`) for coalesced direct-to-NVFP4 writeout
    uint64_t* q_s64 = reinterpret_cast<uint64_t*>(smem);            // [128][16] = 16384 B
    uint8_t* s_s8 = reinterpret_cast<uint8_t*>(smem) + 16384;       // [128][16] = 2048 B
    float* smax_blk = reinterpret_cast<float*>(s_s8 + 2048);        // [8] = 32 B

    const float inv0 = (l0 > 0.0f) ? (256.0f * __frcp_rn(l0)) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (256.0f * __frcp_rn(l1)) : 0.0f;
    const int lbase = (threadIdx.x & 31) & ~3;
    float rmax = 0.0f;

    auto quant_pair = [&](int j, float v0, float v1, float v2, float v3, bool valid, int lr) {
        if (!valid) { v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f; }
        float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        if (valid) rmax = fmaxf(rmax, bmax);

        const float scaled_bs = fminf(fmaxf(bmax * __frcp_rn(6.0f * t_s), 0.015625f), 448.0f);
        const __nv_fp8_storage_t bs_fp8 = __nv_cvt_float_to_fp8(scaled_bs, __NV_SATFINITE, __NV_E4M3);
        const float bs_f32 = __half2float(__half(__nv_cvt_fp8_to_halfraw(bs_fp8, __NV_E4M3)));
        const float recip = __frcp_rn(t_s * bs_f32);

        const uint32_t blo = (uint32_t)pack_e2m1x2(v0 * recip, v1 * recip);
        const uint32_t bhi = (uint32_t)pack_e2m1x2(v2 * recip, v3 * recip);

        const uint32_t b0 = __shfl_sync(0xffffffffu, blo, lbase + 0);
        const uint32_t b1 = __shfl_sync(0xffffffffu, blo, lbase + 1);
        const uint32_t b2 = __shfl_sync(0xffffffffu, blo, lbase + 2);
        const uint32_t b3 = __shfl_sync(0xffffffffu, blo, lbase + 3);
        const uint32_t b4 = __shfl_sync(0xffffffffu, bhi, lbase + 0);
        const uint32_t b5 = __shfl_sync(0xffffffffu, bhi, lbase + 1);
        const uint32_t b6 = __shfl_sync(0xffffffffu, bhi, lbase + 2);
        const uint32_t b7 = __shfl_sync(0xffffffffu, bhi, lbase + 3);
        if (tq == 0) {
            const uint32_t lo32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const uint32_t hi32 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
            q_s64[lr * 16 + j] = valid ? ((uint64_t)lo32 | ((uint64_t)hi32 << 32)) : 0ull;
            s_s8[lr * 16 + j] = valid ? static_cast<uint8_t>(bs_fp8) : 0u;
        }
    };

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i0 = 2 * j;
        const int i1 = i0 + 1;
        quant_pair(j, o[i0][0] * inv0, o[i0][1] * inv0, o[i1][0] * inv0, o[i1][1] * inv0, r0 < L, warp * 16 + g);
        quant_pair(j, o[i0][2] * inv1, o[i0][3] * inv1, o[i1][2] * inv1, o[i1][3] * inv1, r1 < L, warp * 16 + 8 + g);
    }

    rmax = warp_max(rmax);
    if (lane == 0) smax_blk[warp] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = smax_blk[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }

    const int K_total = H * D;
    const int n_cb = K_total / 64;
    const uint4* q_s128 = reinterpret_cast<const uint4*>(q_s64);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + threadIdx.x;
        const int lr = idx >> 3;
        const int lc = idx & 7;
        const int gr = row0 + lr;
        *reinterpret_cast<uint4*>(fp4_q + (size_t)gr * (K_total / 2) + hd * 128 + lc * 16) = q_s128[idx];
    }

    const uint32_t* s_s32 = reinterpret_cast<const uint32_t*>(s_s8);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = it * 256 + threadIdx.x;
        const int lr = idx >> 2;
        const int cb_off = idx & 3;
        const int cb = hd * 4 + cb_off;
        const int r_hi = lr >> 5;
        const int r_lo = lr & 31;
        const size_t s_base = ((size_t)blockIdx.x * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(fp4_s + s_base) = s_s32[idx];
    }
}
