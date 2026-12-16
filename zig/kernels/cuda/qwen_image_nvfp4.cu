// Blackwell sm_121a NVFP4 PTX quantization + SWIZZLE_32_4_4 scales + fused epilogue/absmax kernels.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"
#include "common/qmm_frag.cuh"
#include "common/cp_async.cuh"
#include "common/block_scale_mma.cuh"

namespace tf_qi_fp4 {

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

}  // namespace tf_qi_fp4

using namespace tf_qi_fp4;

// Vectorized global absmax(X) on BF16 tensor [count] -> atomicMax into zero-initialized uint32_t *amax_u32.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_absmax_bf16(const bf16* __restrict__ X, uint32_t* __restrict__ amax_u32, int64_t count) {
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
        const int64_t base = n8 * 8;
        for (int64_t i = base + threadIdx.x; i < count; i += 256) vmax = fmaxf(vmax, fabsf(ld(X + i)));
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

// Quantize BF16 [M, K] -> packed NVFP4 uint8 [M_pad, K/2] + SWIZZLE_32_4_4 UE4M3 scales [M_pad/128 * (K/64) * 512].
// Also writes *t_scale_out = max(amax / (448*6), 1e-12), resets *next_amax_u32 = 0 if provided, and computes *alpha_out = t_s * (*w_t_scale).
// Grid: ((M_pad / 32), (K / 64)), Block: 128 threads (r_lo = tid/4 in 0..31, g = tid%4 in 0..3).
extern "C" __global__ void __launch_bounds__(128)
tf_qi_quant_nvfp4(const bf16* __restrict__ X, const uint32_t* __restrict__ amax_u32, const float* __restrict__ w_t_scale,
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
            bmax = fmaxf(bmax, fabsf(v[i]));
            bmax = fmaxf(bmax, fabsf(v[i + 8]));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }

    const float scaled_bs = fminf(fmaxf(bmax * __frcp_rn(6.0f * t_s), 0.015625f), 448.0f);
    const __nv_fp8_storage_t bs_fp8 = __nv_cvt_float_to_fp8(scaled_bs, __NV_SATFINITE, __NV_E4M3);
    const float bs_f32 = __half2float(__half(__nv_cvt_fp8_to_halfraw(bs_fp8, __NV_E4M3)));
    const float recip = __frcp_rn(t_s * bs_f32);

    uint8_t packed_bytes[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        packed_bytes[p] = (row < M) ? pack_e2m1x2(v[2 * p] * recip, v[2 * p + 1] * recip) : 0u;
    }

    const size_t q_off = (size_t)row * (K / 2) + cb * 32 + g * 8;
    *reinterpret_cast<uint64_t*>(q_out + q_off) = *reinterpret_cast<const uint64_t*>(packed_bytes);

    const uint32_t lane_b = static_cast<uint32_t>(static_cast<uint8_t>(bs_fp8));
    const int lbase = (threadIdx.x & 31) & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, lane_b, lbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, lane_b, lbase + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, lane_b, lbase + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, lane_b, lbase + 3);
    if (g == 0) {
        const size_t s_idx_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_idx_base) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Fused Modulated LayerNorm + global absmax tracking (uint4 vectorized for width==4096).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_mod_norm_absmax(const bf16* __restrict__ X, const bf16* __restrict__ S, bf16* __restrict__ Y,
                      uint32_t* __restrict__ amax_u32, int width, int batch_rows, int mod_stride, float eps) {
    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int r = blockIdx.x;
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    const bf16* x = X + (size_t)r * width;
    const bf16* s = S + (size_t)b * mod_stride;
    bf16* y = Y + (size_t)r * width;
    float xs[16];
    float sum = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 xw0 = *reinterpret_cast<const uint4*>(x + base);
        const uint4 xw1 = *reinterpret_cast<const uint4*>(x + base + 8);
        const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
        const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xs[i] = __bfloat162float(xb0[i]);
            xs[i + 8] = __bfloat162float(xb1[i]);
            sum += xs[i] + xs[i + 8];
        }
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float v = ld(x + i);
            xs[nloc++] = v;
            sum += v;
        }
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;
    float vsum = 0.0f;
    if (width == 4096) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = xs[i] - mean;
            vsum += d * d;
        }
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float d = xs[nloc++] - mean;
            vsum += d * d;
        }
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);
    float rmax = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
        const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
        const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
        const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
        uint4 yw0, yw1;
        bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
        bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float n0 = bf((xs[i] - mean) * inv);
            const float n1 = bf((xs[i + 8] - mean) * inv);
            const bf16 o0 = __float2bfloat16_rn(n0 * (1.0f + __bfloat162float(sb0[i])));
            const bf16 o1 = __float2bfloat16_rn(n1 * (1.0f + __bfloat162float(sb1[i])));
            yb0[i] = o0;
            yb1[i] = o1;
            rmax = fmaxf(rmax, fmaxf(fabsf(__bfloat162float(o0)), fabsf(__bfloat162float(o1))));
        }
        *reinterpret_cast<uint4*>(y + base) = yw0;
        *reinterpret_cast<uint4*>(y + base + 8) = yw1;
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float sc = 1.0f + ld(s + i);
            const float norm_v = bf((xs[nloc++] - mean) * inv);
            const bf16 out_b = __float2bfloat16_rn(norm_v * sc);
            y[i] = out_b;
            rmax = fmaxf(rmax, fabsf(__bfloat162float(out_b)));
        }
    }
    rmax = warp_max(rmax);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = part_sum[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
    }
}

// Fused gate_add + mod_norm + global absmax tracking into zero-initialized uint32_t *amax_u32.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_gate_add_mod_norm_absmax(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ G,
                                const bf16* __restrict__ S, bf16* __restrict__ Out, uint32_t* __restrict__ amax_u32,
                                int width, int batch_rows, int mod_stride, float eps) {
    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int r = blockIdx.x;
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    bf16* x = X + (size_t)r * width;
    const bf16* y = Y + (size_t)r * width;
    const bf16* g = G + (size_t)b * mod_stride;
    const bf16* s = S + (size_t)b * mod_stride;
    bf16* out = Out + (size_t)r * width;
    float xs[16];
    float sum = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 xw0 = *reinterpret_cast<const uint4*>(x + base);
        const uint4 xw1 = *reinterpret_cast<const uint4*>(x + base + 8);
        const uint4 yw0 = *reinterpret_cast<const uint4*>(y + base);
        const uint4 yw1 = *reinterpret_cast<const uint4*>(y + base + 8);
        const uint4 gw0 = *reinterpret_cast<const uint4*>(g + base);
        const uint4 gw1 = *reinterpret_cast<const uint4*>(g + base + 8);
        const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
        const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
        const bf16* yb0 = reinterpret_cast<const bf16*>(&yw0);
        const bf16* yb1 = reinterpret_cast<const bf16*>(&yw1);
        const bf16* gb0 = reinterpret_cast<const bf16*>(&gw0);
        const bf16* gb1 = reinterpret_cast<const bf16*>(&gw1);
        uint4 hw0, hw1;
        bf16* hb0 = reinterpret_cast<bf16*>(&hw0);
        bf16* hb1 = reinterpret_cast<bf16*>(&hw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v0 = bf(__bfloat162float(xb0[i]) + __bfloat162float(yb0[i]) * __bfloat162float(gb0[i]));
            const float v1 = bf(__bfloat162float(xb1[i]) + __bfloat162float(yb1[i]) * __bfloat162float(gb1[i]));
            xs[i] = v0;
            xs[i + 8] = v1;
            sum += v0 + v1;
            hb0[i] = __float2bfloat16_rn(v0);
            hb1[i] = __float2bfloat16_rn(v1);
        }
        *reinterpret_cast<uint4*>(x + base) = hw0;
        *reinterpret_cast<uint4*>(x + base + 8) = hw1;
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float v = bf(ld(x + i) + ld(y + i) * ld(g + i));
            x[i] = __float2bfloat16_rn(v);
            xs[nloc++] = v;
            sum += v;
        }
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;
    float vsum = 0.0f;
    if (width == 4096) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = xs[i] - mean;
            vsum += d * d;
        }
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float d = xs[nloc++] - mean;
            vsum += d * d;
        }
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);
    float rmax = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
        const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
        const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
        const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
        uint4 yw0, yw1;
        bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
        bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float n0 = bf((xs[i] - mean) * inv);
            const float n1 = bf((xs[i + 8] - mean) * inv);
            const bf16 o0 = __float2bfloat16_rn(n0 * (1.0f + __bfloat162float(sb0[i])));
            const bf16 o1 = __float2bfloat16_rn(n1 * (1.0f + __bfloat162float(sb1[i])));
            yb0[i] = o0;
            yb1[i] = o1;
            rmax = fmaxf(rmax, fmaxf(fabsf(__bfloat162float(o0)), fabsf(__bfloat162float(o1))));
        }
        *reinterpret_cast<uint4*>(out + base) = yw0;
        *reinterpret_cast<uint4*>(out + base + 8) = yw1;
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float sc = 1.0f + ld(s + i);
            const float norm_v = bf((xs[nloc++] - mean) * inv);
            const bf16 out_b = __float2bfloat16_rn(norm_v * sc);
            out[i] = out_b;
            rmax = fmaxf(rmax, fabsf(__bfloat162float(out_b)));
        }
    }
    rmax = warp_max(rmax);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = part_sum[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
    }
}

// Fused SwiGLU + global absmax tracking into zero-initialized uint32_t *amax_u32.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_swiglu_absmax(const bf16* __restrict__ GU, bf16* __restrict__ O, uint32_t* __restrict__ amax_u32, int width,
                    int rows) {
    __shared__ float smax[8];
    const int c = (blockIdx.y * 256 + threadIdx.x) * 8;
    const int r = blockIdx.x;
    float v = 0.0f;
    if (c < width && r < rows) {
        const size_t row_off = (size_t)r * 2 * width + c;
        const uint4 gw = *reinterpret_cast<const uint4*>(GU + row_off);
        const uint4 uw = *reinterpret_cast<const uint4*>(GU + row_off + width);
        const bf16* gb = reinterpret_cast<const bf16*>(&gw);
        const bf16* ub = reinterpret_cast<const bf16*>(&uw);
        uint4 ow;
        bf16* ob = reinterpret_cast<bf16*>(&ow);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = __bfloat162float(gb[i]);
            const float u = __bfloat162float(ub[i]);
            const float sg = bf(__fdividef(g, 1.0f + __expf(-g)));
            const bf16 val = __float2bfloat16_rn(sg * u);
            ob[i] = val;
            v = fmaxf(v, fabsf(__bfloat162float(val)));
        }
        *reinterpret_cast<uint4*>(O + (size_t)r * width + c) = ow;
    }
    v = warp_max(v);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = smax[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
    }
}

// ============================================================================
// Native non-causal rectangular FlashAttention-2 (D=128, BF16, 3-slot pipeline)
// Optional fused global absmax accumulation into pre-zeroed amax_u32.
// ============================================================================
namespace tf_qi_fa2 {

using qmm_frag::commit;
using qmm_frag::cp16z;
using qmm_frag::ldmatrix4;
using qmm_frag::ldmatrix4t;
using qmm_frag::mma;
using qmm_frag::mma0;
using tf_common::cp_wait;

constexpr int D = 128;
constexpr int C = D / 8;    // 16 uint4s per row
constexpr int K16 = D / 16; // 8
constexpr int NB = D / 8;   // 16
constexpr int BN = 64;      // keys per tile
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ int sw(int r, int c) { return r * C + (c ^ (r & 7)); }

template <int WARPS>
__device__ __forceinline__ void fa2_rect_body(const __nv_bfloat16* __restrict__ q,
                                              const __nv_bfloat16* __restrict__ kc,
                                              const __nv_bfloat16* __restrict__ vc,
                                              __nv_bfloat16* __restrict__ out,
                                              uint32_t* __restrict__ amax_u32,
                                              int p0, int W, int H, float scale) {
    constexpr int THREADS = 32 * WARPS;
    constexpr int SLOT_U4 = BN * C; // 64 * 16 = 1024 uint4s = 16 KiB
    extern __shared__ uint4 smem[];
    auto slot_ptr = [&](int s) -> uint4* { return smem + s * SLOT_U4; };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int qd = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= W) return;

    const int limit = p0 + W;
    const int tiles = (limit + BN - 1) / BN;
    const int full_tiles = limit / BN;
    const float scale_l2 = scale * LOG2E;

    auto stage_tile = [&](uint4* dst, const __nv_bfloat16* src, int key0, bool check_bounds) {
        if (check_bounds) {
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                const int key = key0 + r;
                const bool in = key < limit;
                const int safe_key = in ? key : 0;
                cp16z(dst + sw(r, c), src + ((int64_t)safe_key * H + hd) * D + c * 8, in);
            }
        } else {
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                const int key = key0 + r;
                cp16z(dst + sw(r, c), src + ((int64_t)key * H + hd) * D + c * 8, true);
            }
        }
    };

    // Prologue: launch K0 -> slot 0, V0 -> slot 1, overlap with register Q loads
    stage_tile(slot_ptr(0), kc, 0, full_tiles == 0);
    commit();
    if (tiles > 0) {
        stage_tile(slot_ptr(1), vc, 0, full_tiles == 0);
    }
    commit();

    uint32_t qa[K16][4];
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
    const uint32_t* q0 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r0, W - 1) * H + hd) * D);
    const uint32_t* q1 = reinterpret_cast<const uint32_t*>(q + ((int64_t)min(r1, W - 1) * H + hd) * D);
#pragma unroll
    for (int k = 0; k < K16; ++k) {
        qa[k][0] = (r0 < W) ? q0[8 * k + qd] : 0u;
        qa[k][1] = (r1 < W) ? q1[8 * k + qd] : 0u;
        qa[k][2] = (r0 < W) ? q0[8 * k + qd + 4] : 0u;
        qa[k][3] = (r1 < W) ? q1[8 * k + qd + 4] : 0u;
    }

    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (int t = 0; t < tiles; ++t) {
        const int sk = (2 * t) % 3;
        const int sv = (2 * t + 1) % 3;
        const int sfree = (2 * t + 2) % 3;

        cp_wait<1>();
        __syncthreads();
        const uint4* ks = slot_ptr(sk);

        float sc[8][4];
#pragma unroll
        for (int k = 0; k < K16; ++k) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma0(sc[n], qa[k], b[0], b[1]);
                    mma0(sc[n + 1], qa[k], b[2], b[3]);
                } else {
                    mma(sc[n], qa[k], b[0], b[1]);
                    mma(sc[n + 1], qa[k], b[2], b[3]);
                }
            }
        }

        uint32_t pa[4][4];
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
            const float neg_n0_s = -n0 * scale_l2;
            const float neg_n1_s = -n1 * scale_l2;

            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                sc[n][0] = ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s));
                sc[n][1] = ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s));
                sc[n][2] = ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s));
                sc[n][3] = ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s));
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
                    for (int i = 0; i < NB; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        } else {
            const int kb = t * BN + 2 * qd;
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                if (c >= limit) sc[n][0] = -INFINITY, sc[n][2] = -INFINITY;
                if (c + 1 >= limit) sc[n][1] = -INFINITY, sc[n][3] = -INFINITY;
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
            const float neg_n0_s = -n0 * scale_l2;
            const float neg_n1_s = -n1 * scale_l2;

            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < limit) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][1] = (c + 1 < limit) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][2] = (c < limit) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s)) : 0.0f;
                sc[n][3] = (c + 1 < limit) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s)) : 0.0f;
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
                    for (int i = 0; i < NB; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }

        if (t + 1 < tiles) {
            stage_tile(slot_ptr(sfree), kc, (t + 1) * BN, (t + 1) == tiles - 1);
        }
        commit();

        cp_wait<1>();
        __syncthreads();
        const uint4* vs = slot_ptr(sv);

#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw(16 * kg + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], pa[kg], b[0], b[1]);
                mma(o[i + 1], pa[kg], b[2], b[3]);
            }
        }

        if (t + 1 < tiles) {
            stage_tile(slot_ptr(sk), vc, (t + 1) * BN, (t + 1) == tiles - 1);
        }
        commit();
    }

    cp_wait<0>();
    const float inv0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < C; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < W) {
            const float x0 = o[i][0] * inv0;
            const float x1 = o[i][1] * inv0;
            const __nv_bfloat162 pv = __floats2bfloat162_rn(x0, x1);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
            if (amax_u32) {
                const float2 pf = __bfloat1622float2(pv);
                rmax = fmaxf(rmax, fmaxf(fabsf(pf.x), fabsf(pf.y)));
            }
        }
        if (r1 < W) {
            const float x2 = o[i][2] * inv1;
            const float x3 = o[i][3] * inv1;
            const __nv_bfloat162 pv = __floats2bfloat162_rn(x2, x3);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
            if (amax_u32) {
                const float2 pf = __bfloat1622float2(pv);
                rmax = fmaxf(rmax, fmaxf(fabsf(pf.x), fabsf(pf.y)));
            }
        }
    }

    if (amax_u32) {
        __shared__ float smax[WARPS];
        rmax = warp_max(rmax);
        if (lane == 0) smax[warp] = rmax;
        __syncthreads();
        if (threadIdx.x < WARPS) {
            float m = smax[threadIdx.x];
            if constexpr (WARPS == 8) m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
            if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
        }
    }
}

}  // namespace tf_qi_fa2

extern "C" __global__ void __launch_bounds__(128, 2)
tf_qi_fa2_rect_w4(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                  const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                  uint32_t* __restrict__ amax_u32, int p0, int W, int H, float scale) {
    tf_qi_fa2::fa2_rect_body<4>(q, kc, vc, out, amax_u32, p0, W, H, scale);
}

extern "C" __global__ void __launch_bounds__(256, 1)
tf_qi_fa2_rect_w8(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                  const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                  uint32_t* __restrict__ amax_u32, int p0, int W, int H, float scale) {
    tf_qi_fa2::fa2_rect_body<8>(q, kc, vc, out, amax_u32, p0, W, H, scale);
}

// ============================================================================
// Step 3: 1-pass Fused Direct-to-NVFP4 kernels (Zero BF16 xn_buf/act_buf traffic)
// Uses 1.25x safety-margined previous-step amax while recording true current amax.
// ============================================================================
namespace tf_qi_fused_fp4 {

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

}  // namespace tf_qi_fused_fp4

extern "C" __global__ void __launch_bounds__(256)
tf_qi_mod_norm_nvfp4(const bf16* __restrict__ X, const bf16* __restrict__ S, const uint32_t* __restrict__ prev_amax_u32,
                     const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out,
                     float* __restrict__ alpha_out, uint32_t* __restrict__ next_amax_u32, int M, int width,
                     int batch_rows, int mod_stride, float eps) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int cb = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int n_cb = width / 64;
    if (r == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (r >= M) {
        tf_qi_fused_fp4::emit_zero_row(r, cb, g, n_cb, width, q_out, s_out);
        return;
    }

    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    const bf16* x = X + (size_t)r * width;
    const bf16* s = S + (size_t)b * mod_stride;
    const int base = threadIdx.x * 16;

    float xs[16];
    float sum = 0.0f;
    const uint4 xw0 = *reinterpret_cast<const uint4*>(x + base);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(x + base + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xs[i] = __bfloat162float(xb0[i]);
        xs[i + 8] = __bfloat162float(xb1[i]);
        sum += xs[i] + xs[i + 8];
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;

    float vsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float d = xs[i] - mean;
        vsum += d * d;
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);

    const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
    const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
    const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = bf(bf((xs[i] - mean) * inv) * (1.0f + __bfloat162float(sb0[i])));
        v[i + 8] = bf(bf((xs[i + 8] - mean) * inv) * (1.0f + __bfloat162float(sb1[i])));
    }

    float bmax = 0.0f;
    tf_qi_fused_fp4::emit_nvfp4_16(v, t_s, r, cb, g, n_cb, width, q_out, s_out, bmax);
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = part_sum[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_qi_gate_add_mod_norm_nvfp4(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ G,
                              const bf16* __restrict__ S, const uint32_t* __restrict__ prev_amax_u32,
                              const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out,
                              uint8_t* __restrict__ s_out, float* __restrict__ alpha_out,
                              uint32_t* __restrict__ next_amax_u32, int M, int width, int batch_rows,
                              int mod_stride, float eps) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int cb = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int n_cb = width / 64;
    if (r == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (r >= M) {
        tf_qi_fused_fp4::emit_zero_row(r, cb, g, n_cb, width, q_out, s_out);
        return;
    }

    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    bf16* x = X + (size_t)r * width;
    const bf16* y = Y + (size_t)r * width;
    const bf16* gptr = G + (size_t)b * mod_stride;
    const bf16* s = S + (size_t)b * mod_stride;
    const int base = threadIdx.x * 16;

    float xs[16];
    float sum = 0.0f;
    const uint4 xw0 = *reinterpret_cast<const uint4*>(x + base);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(x + base + 8);
    const uint4 yw0 = *reinterpret_cast<const uint4*>(y + base);
    const uint4 yw1 = *reinterpret_cast<const uint4*>(y + base + 8);
    const uint4 gw0 = *reinterpret_cast<const uint4*>(gptr + base);
    const uint4 gw1 = *reinterpret_cast<const uint4*>(gptr + base + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    const bf16* yb0 = reinterpret_cast<const bf16*>(&yw0);
    const bf16* yb1 = reinterpret_cast<const bf16*>(&yw1);
    const bf16* gb0 = reinterpret_cast<const bf16*>(&gw0);
    const bf16* gb1 = reinterpret_cast<const bf16*>(&gw1);
    uint4 hw0, hw1;
    bf16* hb0 = reinterpret_cast<bf16*>(&hw0);
    bf16* hb1 = reinterpret_cast<bf16*>(&hw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v0 = bf(__bfloat162float(xb0[i]) + __bfloat162float(yb0[i]) * __bfloat162float(gb0[i]));
        const float v1 = bf(__bfloat162float(xb1[i]) + __bfloat162float(yb1[i]) * __bfloat162float(gb1[i]));
        xs[i] = v0;
        xs[i + 8] = v1;
        sum += v0 + v1;
        hb0[i] = __float2bfloat16_rn(v0);
        hb1[i] = __float2bfloat16_rn(v1);
    }
    *reinterpret_cast<uint4*>(x + base) = hw0;
    *reinterpret_cast<uint4*>(x + base + 8) = hw1;

    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;

    float vsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float d = xs[i] - mean;
        vsum += d * d;
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);

    const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
    const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
    const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = bf(bf((xs[i] - mean) * inv) * (1.0f + __bfloat162float(sb0[i])));
        v[i + 8] = bf(bf((xs[i + 8] - mean) * inv) * (1.0f + __bfloat162float(sb1[i])));
    }

    float bmax = 0.0f;
    tf_qi_fused_fp4::emit_nvfp4_16(v, t_s, r, cb, g, n_cb, width, q_out, s_out, bmax);
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = part_sum[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

extern "C" __global__ void __launch_bounds__(128)
tf_qi_swiglu_nvfp4(const bf16* __restrict__ GU, const uint32_t* __restrict__ prev_amax_u32,
                   const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out,
                   float* __restrict__ alpha_out, uint32_t* __restrict__ next_amax_u32, int M, int width) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int tid = blockIdx.y * 128 + threadIdx.x;
    const int c = tid * 16;
    const int cb = tid >> 2;
    const int g = tid & 3;
    const int n_cb = width / 64;
    if (r == 0 && blockIdx.y == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (c >= width) return;
    if (r >= M) {
        tf_qi_fused_fp4::emit_zero_row(r, cb, g, n_cb, width, q_out, s_out);
        return;
    }

    const size_t row_off = (size_t)r * 2 * width + c;
    const uint4 gw0 = *reinterpret_cast<const uint4*>(GU + row_off);
    const uint4 gw1 = *reinterpret_cast<const uint4*>(GU + row_off + 8);
    const uint4 uw0 = *reinterpret_cast<const uint4*>(GU + row_off + width);
    const uint4 uw1 = *reinterpret_cast<const uint4*>(GU + row_off + width + 8);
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
    tf_qi_fused_fp4::emit_nvfp4_16(v, t_s, r, cb, g, n_cb, width, q_out, s_out, bmax);

    __shared__ float smax[4];
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 4) {
        float m = smax[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xfu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xfu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

// ============================================================================
// Step 1 (v3): Pre-Packed 2-Kernel Blackwell sm_121a MXFP8 FlashAttention-2
// 1. tf_qi_pack_kv_mxfp8: runs ONCE per call (quantizes K directly from global,
//    quantizes+transposes+permutes V via 16 KiB SMEM).
// 2. tf_qi_fa2_mxfp8_prepacked_w8: 3 slots x (8 KiB + 256 B) = 26 KiB SMEM,
//    linear cp16 loads, 2 barriers per 64-key tile, 64 full-rate mxf8f6f4 MMAs.
// ============================================================================
namespace tf_qi_fa2_fp8 {

using qmm_frag::commit;
using qmm_frag::cp16;
using qmm_frag::cp16z;
using qmm_frag::ldmatrix4;
using tf_common::cp_wait;
using tf_common::mma_mx_e4m3;

constexpr int D = 128;
constexpr int C16 = D / 8;    // 16 uint4s per BF16 row
constexpr int C8 = D / 16;    // 8 uint4s per FP8 row
constexpr int BN = 64;        // keys per tile
constexpr int SLOT_DATA_U4 = 512; // 64 * 8 uint4 = 8 KiB
constexpr int SLOT_SC_U4 = 16;    // 256 uint8 = 16 uint4
constexpr int SLOT_STRIDE_U4 = SLOT_DATA_U4 + SLOT_SC_U4; // 528 uint4 = 8448 B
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
    const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)p0 | ((uint32_t)p1 << 16);
}

__device__ __forceinline__ int sw16(int r, int c) { return r * C16 + (c ^ (r & 7)); }
__device__ __forceinline__ int sw8(int r, int c) { return r * C8 + (c ^ (r & 7)); }

}  // namespace tf_qi_fa2_fp8

extern "C" __global__ void __launch_bounds__(256)
tf_qi_pack_kv_mxfp8(const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
                    uint4* __restrict__ k_fp8, uint8_t* __restrict__ k_sc, uint4* __restrict__ v_fp8,
                    uint8_t* __restrict__ v_sc, int limit, int H, int tiles) {
    using namespace tf_qi_fa2_fp8;
    constexpr int BF16_SLOT_U4 = BN * C16; // 1024 uint4 = 16 KiB
    extern __shared__ uint4 v_smem[];

    const int tile = blockIdx.x;
    const int hd = blockIdx.y;
    const int key0 = tile * BN;
    const size_t tile_idx = (size_t)hd * tiles + tile;

    // Step 1: async stage V tile into 16 KiB SMEM
    for (int i = threadIdx.x; i < BF16_SLOT_U4; i += 256) {
        const int r = i / C16;
        const int c = i % C16;
        const int key = key0 + r;
        const bool in = key < limit;
        const int safe_key = in ? key : 0;
        cp16z(v_smem + sw16(r, c), vc + ((int64_t)safe_key * H + hd) * D + c * 8, in);
    }
    commit();

    // Step 2: overlap with global K -> MXFP8 direct quantization (zero SMEM)
    uint4* k_dst = k_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* ks_dst = k_sc + tile_idx * 256;
    {
        const int kr = threadIdx.x >> 2;
        const int kg = threadIdx.x & 3;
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
            k_dst[sw8(kr, 2 * kg + 0)] = u0;
            k_dst[sw8(kr, 2 * kg + 1)] = u1;
            ks_dst[kr * 4 + kg] = (uint8_t)(ek + 127);
        } else {
            k_dst[sw8(kr, 2 * kg + 0)] = make_uint4(0u, 0u, 0u, 0u);
            k_dst[sw8(kr, 2 * kg + 1)] = make_uint4(0u, 0u, 0u, 0u);
            ks_dst[kr * 4 + kg] = 127u;
        }
    }

    // Step 3: wait for V SMEM stage
    cp_wait<0>();
    __syncthreads();

    // Step 4: quantize + transpose + key-permute V from v_smem
    uint4* v_dst = v_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* vs_dst = v_sc + tile_idx * 256;
    {
        const int kg = threadIdx.x >> 7;
        const int d = threadIdx.x & 127;
        const int d8 = d >> 3;
        const int dr = d & 7;
        float vf[32];
        float vmx = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(v_smem + sw16(32 * kg + r, d8));
            const float fv = __bfloat162float(vp[dr]);
            vf[r] = fv;
            vmx = fmaxf(vmx, fabsf(fv));
        }
        const int ev = fp8_exp(vmx);
        const float invv = pow2_f32(-ev);
        uint4 u0, u1;
        uint32_t* w0 = reinterpret_cast<uint32_t*>(&u0);
        uint32_t* w1 = reinterpret_cast<uint32_t*>(&u1);
        w0[0] = pack_e4m3x4(vf[0] * invv, vf[1] * invv, vf[8] * invv, vf[9] * invv);
        w0[1] = pack_e4m3x4(vf[2] * invv, vf[3] * invv, vf[10] * invv, vf[11] * invv);
        w0[2] = pack_e4m3x4(vf[4] * invv, vf[5] * invv, vf[12] * invv, vf[13] * invv);
        w0[3] = pack_e4m3x4(vf[6] * invv, vf[7] * invv, vf[14] * invv, vf[15] * invv);
        w1[0] = pack_e4m3x4(vf[16] * invv, vf[17] * invv, vf[24] * invv, vf[25] * invv);
        w1[1] = pack_e4m3x4(vf[18] * invv, vf[19] * invv, vf[26] * invv, vf[27] * invv);
        w1[2] = pack_e4m3x4(vf[20] * invv, vf[21] * invv, vf[28] * invv, vf[29] * invv);
        w1[3] = pack_e4m3x4(vf[22] * invv, vf[23] * invv, vf[30] * invv, vf[31] * invv);

        __syncthreads();
        const int r_v = d & 63;
        const int c_base = (d >> 6) * 4 + kg * 2;
        v_smem[sw8(r_v, c_base + 0)] = u0;
        v_smem[sw8(r_v, c_base + 1)] = u1;
        vs_dst[kg * 128 + d] = (uint8_t)(ev + 127);
        __syncthreads();
        v_dst[threadIdx.x] = v_smem[threadIdx.x];
        v_dst[threadIdx.x + 256] = v_smem[threadIdx.x + 256];
    }
}

extern "C" __global__ void __launch_bounds__(256, 1)
tf_qi_fa2_mxfp8_prepacked_w8(const __nv_bfloat16* __restrict__ q, const uint4* __restrict__ k_fp8,
                             const uint8_t* __restrict__ k_sc, const uint4* __restrict__ v_fp8,
                             const uint8_t* __restrict__ v_sc, __nv_bfloat16* __restrict__ out,
                             uint32_t* __restrict__ amax_u32, int p0, int W, int H, int tiles, float scale) {
    using namespace tf_qi_fa2_fp8;
    constexpr int WARPS = 8;

    extern __shared__ uint4 smem[];
    auto slot_data = [&](int s) -> uint4* { return smem + s * SLOT_STRIDE_U4; };
    auto slot_sc = [&](int s) -> const uint8_t* { return reinterpret_cast<const uint8_t*>(smem + s * SLOT_STRIDE_U4 + SLOT_DATA_U4); };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= W) return;

    const int limit = p0 + W;
    const int full_tiles = limit / BN;
    const float scale_l2 = scale * LOG2E;
    const size_t hd_base = (size_t)hd * tiles;

    auto stage_packed = [&](int s, const uint4* src_d, const uint8_t* src_s, int t_idx) {
        const size_t tidx = hd_base + t_idx;
        const uint4* sd = src_d + tidx * SLOT_DATA_U4;
        const uint4* ss = reinterpret_cast<const uint4*>(src_s + tidx * 256);
        uint4* dst = slot_data(s);
        cp16(dst + threadIdx.x, sd + threadIdx.x);
        cp16(dst + threadIdx.x + 256, sd + threadIdx.x + 256);
        if (threadIdx.x < 16) cp16(dst + SLOT_DATA_U4 + threadIdx.x, ss + threadIdx.x);
    };

    // Prologue: launch K0 -> slot 0, V0 -> slot 1, overlap with register Q MXFP8 quant
    stage_packed(0, k_fp8, k_sc, 0);
    commit();
    stage_packed(1, v_fp8, v_sc, 0);
    commit();

    uint32_t qa[4][4];
    uint32_t q_sa[4];
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
    const __nv_bfloat16* q0_ptr = q + ((int64_t)min(r0, W - 1) * H + hd) * D;
    const __nv_bfloat16* q1_ptr = q + ((int64_t)min(r1, W - 1) * H + hd) * D;
#pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
        float a0[8] = {0}, a1[8] = {0};
        float mx0 = 0.0f, mx1 = 0.0f;
        if (r0 < W) {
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
        if (r1 < W) {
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

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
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
        for (int k32 = 0; k32 < 4; ++k32) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, kd + sw8(8 * (n + mt / 2) + lane % 8, 2 * k32 + mt % 2));
                const uint32_t sb0 = ks[(8 * n + g) * 4 + k32];
                const uint32_t sb1 = ks[(8 * (n + 1) + g) * 4 + k32];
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
                    for (int i = 0; i < 16; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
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
                if (c >= limit) sc[n][0] = -INFINITY, sc[n][2] = -INFINITY;
                if (c + 1 >= limit) sc[n][1] = -INFINITY, sc[n][3] = -INFINITY;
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
                sc[n][0] = (c < limit) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][1] = (c + 1 < limit) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][2] = (c < limit) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s8)) : 0.0f;
                sc[n][3] = (c + 1 < limit) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s8)) : 0.0f;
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
                    for (int i = 0; i < 16; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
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

        if (t + 1 < tiles) stage_packed(sk, v_fp8, v_sc, t + 1);
        commit();
    }

    cp_wait<0>();
    const float inv0 = (l0 > 0.0f) ? (256.0f * __frcp_rn(l0)) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (256.0f * __frcp_rn(l1)) : 0.0f;
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < C16; ++i) {
        const int d = 8 * i + 2 * tq;
        if (r0 < W) {
            const float x0 = o[i][0] * inv0;
            const float x1 = o[i][1] * inv0;
            const __nv_bfloat162 pv = __floats2bfloat162_rn(x0, x1);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
            if (amax_u32) {
                const float2 pf = __bfloat1622float2(pv);
                rmax = fmaxf(rmax, fmaxf(fabsf(pf.x), fabsf(pf.y)));
            }
        }
        if (r1 < W) {
            const float x2 = o[i][2] * inv1;
            const float x3 = o[i][3] * inv1;
            const __nv_bfloat162 pv = __floats2bfloat162_rn(x2, x3);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
            if (amax_u32) {
                const float2 pf = __bfloat1622float2(pv);
                rmax = fmaxf(rmax, fmaxf(fabsf(pf.x), fabsf(pf.y)));
            }
        }
    }

    if (amax_u32) {
        __shared__ float smax[WARPS];
        rmax = warp_max(rmax);
        if (lane == 0) smax[warp] = rmax;
        __syncthreads();
        if (threadIdx.x < WARPS) {
            float m = smax[threadIdx.x];
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
            if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
        }
    }
}
