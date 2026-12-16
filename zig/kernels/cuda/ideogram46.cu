// Native CUDA kernels for Ideogram 4.6 dev (sm_121 BF16 pipeline + D=256 FlashAttention-2).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/reduce.cuh"
#include "common/qmm_frag.cuh"
#include "common/cp_async.cuh"

namespace tf_id46 {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }

using tf_common::warp_sum;

}  // namespace tf_id46

using namespace tf_id46;

// Row-wise RMSNorm for width == 4608 (288 threads = 9 warps, 16 cols/thread).
extern "C" __global__ void __launch_bounds__(288)
tf_id46_rmsnorm_4608(const bf16* __restrict__ X, const bf16* __restrict__ W, bf16* __restrict__ Y, float eps) {
    __shared__ float part[9];
    const int r = blockIdx.x;
    const int base = threadIdx.x * 16;
    const bf16* x = X + (size_t)r * 4608 + base;
    bf16* y = Y + (size_t)r * 4608 + base;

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
    const bf16* wb0 = reinterpret_cast<const bf16*>(&ww0);
    const bf16* wb1 = reinterpret_cast<const bf16*>(&ww1);
    uint4 yw0, yw1;
    bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
    bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        yb0[i] = __float2bfloat16_rn(bf(xs[i] * inv) * __bfloat162float(wb0[i]));
        yb1[i] = __float2bfloat16_rn(bf(xs[i + 8] * inv) * __bfloat162float(wb1[i]));
    }
    *reinterpret_cast<uint4*>(y) = yw0;
    *reinterpret_cast<uint4*>(y + 8) = yw1;
}

// Generic vectorized RMSNorm (e.g., llm_cond_norm width=53248, eps=1e-6). 256 threads/row.
extern "C" __global__ void __launch_bounds__(256)
tf_id46_rmsnorm(const bf16* __restrict__ X, const bf16* __restrict__ W, bf16* __restrict__ Y, int width, float eps) {
    __shared__ float part[8];
    const bf16* x = X + (size_t)blockIdx.x * width;
    bf16* y = Y + (size_t)blockIdx.x * width;
    float ss = 0.0f;
    const int n8 = width / 8;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n8; i += 256) {
        const uint4 xw = xv[i];
        const bf16* xb = reinterpret_cast<const bf16*>(&xw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = __bfloat162float(xb[j]);
            ss += v * v;
        }
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += part[w];
    const float inv = rsqrtf(tot / (float)width + eps);
    const uint4* wv = reinterpret_cast<const uint4*>(W);
    uint4* yv = reinterpret_cast<uint4*>(y);
    for (int i = threadIdx.x; i < n8; i += 256) {
        const uint4 xw = xv[i];
        const uint4 ww = wv[i];
        const bf16* xb = reinterpret_cast<const bf16*>(&xw);
        const bf16* wb = reinterpret_cast<const bf16*>(&ww);
        uint4 yw;
        bf16* yb = reinterpret_cast<bf16*>(&yw);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            yb[j] = __float2bfloat16_rn(bf(__bfloat162float(xb[j]) * inv) * __bfloat162float(wb[j]));
        }
        yv[i] = yw;
    }
}

// Elementwise SiLU: Y = bf16(x / (1 + expf(-x)))
extern "C" __global__ void __launch_bounds__(256)
tf_id46_silu(const bf16* __restrict__ X, bf16* __restrict__ Y, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const float x = ld(X + i);
    Y[i] = __float2bfloat16_rn(x / (1.0f + expf(-x)));
}

// Vectorized SwiGLU: out = bf16(silu(w1) * w3)
// W13_out: [rows, 2 * width] ([w1 | w3] per row), Out: [rows, width]
extern "C" __global__ void __launch_bounds__(256)
tf_id46_swiglu(const bf16* __restrict__ W13, bf16* __restrict__ Out, int width, int rows) {
    const int r = blockIdx.x;
    const int base = (blockIdx.y * 256 + threadIdx.x) * 8;
    if (r >= rows || base >= width) return;
    const size_t row_off = (size_t)r * 2 * width + base;
    const uint4 w1v = *reinterpret_cast<const uint4*>(W13 + row_off);
    const uint4 w3v = *reinterpret_cast<const uint4*>(W13 + row_off + width);
    const bf16* w1b = reinterpret_cast<const bf16*>(&w1v);
    const bf16* w3b = reinterpret_cast<const bf16*>(&w3v);
    uint4 ov;
    bf16* ob = reinterpret_cast<bf16*>(&ov);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = __bfloat162float(w1b[i]);
        const float u = __bfloat162float(w3b[i]);
        ob[i] = __float2bfloat16_rn(bf(g / (1.0f + expf(-g))) * u);
    }
    *reinterpret_cast<uint4*>(Out + (size_t)r * width + base) = ov;
}

// Residual add in-place: X += Y
extern "C" __global__ void __launch_bounds__(256)
tf_id46_residual_add(bf16* __restrict__ X, const bf16* __restrict__ Y, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    X[i] = __float2bfloat16_rn(ld(X + i) + ld(Y + i));
}

// Gather stacked Qwen3-VL hidden state layers into interleaved [L, hidden * num_taps] BF16:
// dest[row, d * num_taps + tap_idx] = src_taps[tap_idx][row, d]
// Grid: (rows, 16), Block: 256 (1 d per thread: b_y * 256 + tid -> d in 0..4095)
extern "C" __global__ void __launch_bounds__(256)
tf_id46_stack_te_taps(const bf16* const* __restrict__ taps, bf16* __restrict__ out, int rows, int hidden, int num_taps) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || d >= hidden) return;
    bf16* dst = out + ((size_t)r * hidden + d) * num_taps;
    const size_t src_idx = (size_t)r * hidden + d;
    for (int t = 0; t < num_taps; ++t) {
        dst[t] = taps[t][src_idx];
    }
}

// Mask indicator and combine H = cond_bias + (r >= cond_len ? Xproj : 0) for width=4608.
extern "C" __global__ void __launch_bounds__(288)
tf_id46_combine_step_input(const bf16* __restrict__ Xproj, const bf16* __restrict__ CondBias,
                           bf16* __restrict__ H, int cond_len, int rows) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int base = threadIdx.x * 16;
    const uint4 cw0 = *reinterpret_cast<const uint4*>(CondBias + (size_t)r * 4608 + base);
    const uint4 cw1 = *reinterpret_cast<const uint4*>(CondBias + (size_t)r * 4608 + base + 8);
    if (r < cond_len) {
        *reinterpret_cast<uint4*>(H + (size_t)r * 4608 + base) = cw0;
        *reinterpret_cast<uint4*>(H + (size_t)r * 4608 + base + 8) = cw1;
        return;
    }
    const uint4 xw0 = *reinterpret_cast<const uint4*>(Xproj + (size_t)r * 4608 + base);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(Xproj + (size_t)r * 4608 + base + 8);
    const bf16* cb0 = reinterpret_cast<const bf16*>(&cw0);
    const bf16* cb1 = reinterpret_cast<const bf16*>(&cw1);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    uint4 hw0, hw1;
    bf16* hb0 = reinterpret_cast<bf16*>(&hw0);
    bf16* hb1 = reinterpret_cast<bf16*>(&hw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        hb0[i] = __float2bfloat16_rn(__bfloat162float(xb0[i]) + __bfloat162float(cb0[i]));
        hb1[i] = __float2bfloat16_rn(__bfloat162float(xb1[i]) + __bfloat162float(cb1[i]));
    }
    *reinterpret_cast<uint4*>(H + (size_t)r * 4608 + base) = hw0;
    *reinterpret_cast<uint4*>(H + (size_t)r * 4608 + base + 8) = hw1;
}

// Compute cos/sin [L, 128] f32 for Ideogram MRoPE from position_ids [L, 3] i32 and inv_freq [128] f32.
extern "C" __global__ void __launch_bounds__(128)
tf_id46_build_mrope(const int* __restrict__ pos_ids, const float* __restrict__ inv_freq,
                    float* __restrict__ cos_out, float* __restrict__ sin_out, int L) {
    const int r = blockIdx.x;
    const int j = threadIdx.x;
    if (r >= L || j >= 128) return;
    int axis = 0;
    if (j < 60) {
        const int rem = j % 3;
        if (rem == 1) axis = 1;
        else if (rem == 2) axis = 2;
    }
    const float p = (float)pos_ids[(size_t)r * 3 + axis];
    const float ang = p * inv_freq[j];
    float s, c;
    __sincosf(ang, &s, &c);
    cos_out[(size_t)r * 128 + j] = c;
    sin_out[(size_t)r * 128 + j] = s;
}

// Compute Ideogram4_6EmbedScalar sinusoidal input [4608] in BF16.
extern "C" __global__ void __launch_bounds__(256)
tf_id46_t_sinusoidal(float t_scalar, bf16* __restrict__ out) {
    const int half = 2304;
    const float t_bf = bf(t_scalar);
    const float scaled = 1.0e4f * t_bf;
    const float log_1e4 = logf(1.0e4f);
    for (int i = blockIdx.x * 256 + threadIdx.x; i < half; i += gridDim.x * 256) {
        const float freq = expf(-log_1e4 * ((float)i / (float)(half - 1)));
        const float ang = scaled * freq;
        out[i] = __float2bfloat16_rn(sinf(ang));
        out[i + half] = __float2bfloat16_rn(cosf(ang));
    }
}

// Modulated tanh on adaln_modulation output [18432]: chunks [scale_msa | gate_msa | scale_mlp | gate_mlp].
extern "C" __global__ void __launch_bounds__(256)
tf_id46_mod_tanh(bf16* __restrict__ mod) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= 4608) return;
    bf16* g1 = mod + 4608 + c;
    bf16* g2 = mod + 3 * 4608 + c;
    *g1 = __float2bfloat16_rn(tanhf(ld(g1)));
    *g2 = __float2bfloat16_rn(tanhf(ld(g2)));
}

// BF16 Pre-Attn modulated RMSNorm: Y = bf16(bf16(rms_norm(X, eps) * W_norm) * (1 + S))
extern "C" __global__ void __launch_bounds__(288)
tf_id46_mod_rmsnorm(const bf16* __restrict__ X, const bf16* __restrict__ W, const bf16* __restrict__ S,
                    bf16* __restrict__ Y, float eps) {
    __shared__ float part[9];
    const int r = blockIdx.x;
    const int base = threadIdx.x * 16;
    const bf16* x = X + (size_t)r * 4608 + base;
    bf16* y = Y + (size_t)r * 4608 + base;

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
    uint4 yw0, yw1;
    bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
    bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0 = bf(xs[i] * inv) * __bfloat162float(wb0[i]);
        const float n1 = bf(xs[i + 8] * inv) * __bfloat162float(wb1[i]);
        yb0[i] = __float2bfloat16_rn(bf(n0) * (1.0f + __bfloat162float(sb0[i])));
        yb1[i] = __float2bfloat16_rn(bf(n1) * (1.0f + __bfloat162float(sb1[i])));
    }
    *reinterpret_cast<uint4*>(y) = yw0;
    *reinterpret_cast<uint4*>(y + 8) = yw1;
}

// BF16 Sandwich Post-Op + Next Mod-RMSNorm:
// X += G * rms_norm(Y, W2, eps)
// Out = rms_norm(X, Wnext, eps) * (1 + Snext)   [or skip Out if Wnext == nullptr]
extern "C" __global__ void __launch_bounds__(288)
tf_id46_sandwich_add_mod_rmsnorm(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ W2,
                                 const bf16* __restrict__ G, const bf16* __restrict__ Wnext,
                                 const bf16* __restrict__ Snext, bf16* __restrict__ Out, float eps) {
    __shared__ float part[9];
    const int r = blockIdx.x;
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
    if (!Wnext || !Out) return;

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
    uint4 ow0, ow1;
    bf16* ob0 = reinterpret_cast<bf16*>(&ow0);
    bf16* ob1 = reinterpret_cast<bf16*>(&ow1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float nn0 = bf(xs[i] * xinv) * __bfloat162float(wnb0[i]);
        const float nn1 = bf(xs[i + 8] * xinv) * __bfloat162float(wnb1[i]);
        ob0[i] = __float2bfloat16_rn(bf(nn0) * (1.0f + __bfloat162float(snb0[i])));
        ob1[i] = __float2bfloat16_rn(bf(nn1) * (1.0f + __bfloat162float(snb1[i])));
    }
    bf16* outp = Out + (size_t)r * 4608 + base;
    *reinterpret_cast<uint4*>(outp) = ow0;
    *reinterpret_cast<uint4*>(outp + 8) = ow1;
}

// Final LayerNorm(4608, elementwise_affine=False, eps=1e-6) * (1 + scale)
extern "C" __global__ void __launch_bounds__(288)
tf_id46_final_norm_mod(const bf16* __restrict__ X, const bf16* __restrict__ S, bf16* __restrict__ Out, float eps) {
    __shared__ float part_sum[9];
    __shared__ float part_sq[9];
    const int r = blockIdx.x;
    const int base = threadIdx.x * 16;
    const bf16* x = X + (size_t)r * 4608 + base;

    const uint4 xw0 = *reinterpret_cast<const uint4*>(x);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(x + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    float xs[16], sum = 0.0f;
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
    for (int w = 0; w < 9; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / 4608.0f;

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
    for (int w = 0; w < 9; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / 4608.0f + eps);

    const uint4 sw0 = *reinterpret_cast<const uint4*>(S + base);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(S + base + 8);
    const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
    const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
    uint4 ow0, ow1;
    bf16* ob0 = reinterpret_cast<bf16*>(&ow0);
    bf16* ob1 = reinterpret_cast<bf16*>(&ow1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0 = bf((xs[i] - mean) * inv);
        const float n1 = bf((xs[i + 8] - mean) * inv);
        ob0[i] = __float2bfloat16_rn(n0 * (1.0f + __bfloat162float(sb0[i])));
        ob1[i] = __float2bfloat16_rn(n1 * (1.0f + __bfloat162float(sb1[i])));
    }
    bf16* outp = Out + (size_t)r * 4608 + base;
    *reinterpret_cast<uint4*>(outp) = ow0;
    *reinterpret_cast<uint4*>(outp + 8) = ow1;
}

// Per-head Q/K RMSNorm (D=256) + split-half rotate ((-x2, x1), half=128) 3D MRoPE + V scatter.
extern "C" __global__ void __launch_bounds__(256)
tf_id46_qk_mrope_d256(const bf16* __restrict__ QKV, const bf16* __restrict__ NQ, const bf16* __restrict__ NK,
                      const float* __restrict__ CS, const float* __restrict__ SN, bf16* __restrict__ Qout,
                      bf16* __restrict__ Kout, bf16* __restrict__ Vout, int rows, int heads, float eps) {
    const int r = blockIdx.x;
    const int h = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= rows || h >= heads) return;
    const int hidden = heads * 256;
    const size_t in_off = (size_t)r * 3 * hidden + h * 256 + lane * 8;
    const uint4 qraw = *reinterpret_cast<const uint4*>(QKV + in_off);
    const uint4 kraw = *reinterpret_cast<const uint4*>(QKV + in_off + hidden);
    const uint4 vraw = *reinterpret_cast<const uint4*>(QKV + in_off + 2 * hidden);
    const size_t out_off = (size_t)r * hidden + h * 256 + lane * 8;
    *reinterpret_cast<uint4*>(Vout + out_off) = vraw;

    const uint4 nqr = *reinterpret_cast<const uint4*>(NQ + lane * 8);
    const uint4 nkr = *reinterpret_cast<const uint4*>(NK + lane * 8);
    const bf16* qb = reinterpret_cast<const bf16*>(&qraw);
    const bf16* kb = reinterpret_cast<const bf16*>(&kraw);
    const bf16* nqb = reinterpret_cast<const bf16*>(&nqr);
    const bf16* nkb = reinterpret_cast<const bf16*>(&nkr);

    float q[8], k[8], qq = 0.0f, kk = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = __bfloat162float(qb[i]);
        k[i] = __bfloat162float(kb[i]);
        qq += q[i] * q[i];
        kk += k[i] * k[i];
    }
    const float qinv = rsqrtf(warp_sum(qq) / 256.0f + eps);
    const float kinv = rsqrtf(warp_sum(kk) / 256.0f + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = bf(q[i] * qinv * __bfloat162float(nqb[i]));
        k[i] = bf(k[i] * kinv * __bfloat162float(nkb[i]));
    }

    const float sign = (lane < 16) ? -1.0f : 1.0f;
    const int j_base = (lane & 15) * 8;
    const float* cs_row = CS + (size_t)r * 128 + j_base;
    const float* sn_row = SN + (size_t)r * 128 + j_base;
    uint4 qo_w, ko_w;
    bf16* qob = reinterpret_cast<bf16*>(&qo_w);
    bf16* kob = reinterpret_cast<bf16*>(&ko_w);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float qp = sign * __shfl_xor_sync(0xffffffffu, q[i], 16);
        const float kp = sign * __shfl_xor_sync(0xffffffffu, k[i], 16);
        const float c = cs_row[i];
        const float s = sn_row[i];
        qob[i] = __float2bfloat16_rn(q[i] * c + qp * s);
        kob[i] = __float2bfloat16_rn(k[i] * c + kp * s);
    }
    *reinterpret_cast<uint4*>(Qout + out_off) = qo_w;
    *reinterpret_cast<uint4*>(Kout + out_off) = ko_w;
}

// Non-causal BF16 FlashAttention-2 for D=256 (H=18).
// BN=32 keys/tile (4 n-tiles of m16n8k16), Q staged in SMEM and streamed via ldmatrix4 -> zero Q register pressure!
namespace tf_id46_fa2 {

using qmm_frag::commit;
using qmm_frag::cp16;
using qmm_frag::cp16z;
using qmm_frag::ldmatrix4;
using qmm_frag::ldmatrix4t;
using qmm_frag::mma;
using tf_common::cp_wait;

__device__ __forceinline__ uint32_t pack2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

constexpr int D = 256;
constexpr int BN = 32;
constexpr int C = D / 8;        // 32 uint4s per BF16 row
constexpr int K16 = D / 16;     // 16 MMA K-slices
constexpr int NB = D / 8;       // 32 MMA N-tiles (o[32][4])
constexpr int SLOT_U4 = BN * C; // 1024 uint4s = 16 KiB
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ int sw(int r, int c) { return r * C + (c ^ (r & 7)); }

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

template <int WARPS>
__device__ __forceinline__ void fa2_d256_body(const __nv_bfloat16* __restrict__ q,
                                              const __nv_bfloat16* __restrict__ kc,
                                              const __nv_bfloat16* __restrict__ vc,
                                              __nv_bfloat16* __restrict__ out,
                                              int L, int H, float scale) {
    constexpr int THREADS = 32 * WARPS;
    extern __shared__ uint4 smem[];
    auto slot_ptr = [&](int s) -> uint4* { return smem + s * SLOT_U4; };
    uint4* q_smem = smem + 3 * SLOT_U4; // 4096 u4? For w4: 64*32 = 2048 u4 = 32 KiB -> total 80 KiB

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int qd = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= L) return;

    const int tiles = (L + BN - 1) / BN;
    const int full_tiles = L / BN;
    const float scale_l2 = scale * LOG2E;

    auto stage_tile = [&](uint4* dst, const __nv_bfloat16* src, int key0, bool tail) {
        if (!tail) {
#pragma unroll
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                cp16(dst + sw(r, c), src + ((int64_t)(key0 + r) * H + hd) * D + c * 8);
            }
        } else {
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                const int key = key0 + r;
                const bool in = key < L;
                const int safe_key = in ? key : 0;
                cp16z(dst + sw(r, c), src + ((int64_t)safe_key * H + hd) * D + c * 8, in);
            }
        }
    };

    for (int i = threadIdx.x; i < WARPS * 16 * C; i += THREADS) {
        const int r = i / C;
        const int c = i % C;
        const int qr = row0 + r;
        cp16z(q_smem + sw(r, c), q + ((int64_t)min(qr, L - 1) * H + hd) * D + c * 8, qr < L);
    }
    commit();
    cp_wait<0>();
    __syncthreads();

    stage_tile(slot_ptr(0), kc, 0, full_tiles == 0);
    commit();
    if (tiles > 0) stage_tile(slot_ptr(1), vc, 0, full_tiles == 0);
    commit();

    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const uint4* qw_smem = q_smem + warp * 16 * C;

    for (int t = 0; t < tiles; ++t) {
        const int sk = (2 * t) % 3;
        const int sv = (2 * t + 1) % 3;
        const int sfree = (2 * t + 2) % 3;

        cp_wait<1>();
        __syncthreads();
        const uint4* ks = slot_ptr(sk);

        float sc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;

#pragma unroll
        for (int k = 0; k < K16; ++k) {
            uint32_t qa[4];
            ldmatrix4(qa, qw_smem + sw(lane % 16, 2 * k + (lane >> 4)));
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                mma(sc[n], qa, b[0], b[1]);
                mma(sc[n + 1], qa, b[2], b[3]);
            }
        }

        uint32_t pa[2][4];
        if (t < full_tiles) {
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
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
            for (int n = 0; n < 4; ++n) {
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
            for (int n = 0; n < 4; ++n) {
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
            const float neg_n0_s = -n0 * scale_l2;
            const float neg_n1_s = -n1 * scale_l2;
            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < L) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][1] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][2] = (c < L) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s)) : 0.0f;
                sc[n][3] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s)) : 0.0f;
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
        for (int j = 0; j < 2; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }

        if (t + 1 < tiles) stage_tile(slot_ptr(sfree), kc, (t + 1) * BN, (t + 1) == tiles - 1);
        commit();

        cp_wait<1>();
        __syncthreads();
        const uint4* vs = slot_ptr(sv);

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw(16 * kg + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], pa[kg], b[0], b[1]);
                mma(o[i + 1], pa[kg], b[2], b[3]);
            }
        }

        if (t + 1 < tiles) stage_tile(slot_ptr(sk), vc, (t + 1) * BN, (t + 1) == tiles - 1);
        commit();
    }

    cp_wait<0>();
    const float inv0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int d = 8 * i + 2 * qd;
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

}  // namespace tf_id46_fa2

extern "C" __global__ void __launch_bounds__(128, 1)
tf_id46_fa2_bf16_d256_w4(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                         const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                         int L, int H, float scale) {
    tf_id46_fa2::fa2_d256_body<4>(q, kc, vc, out, L, H, scale);
}

namespace tf_id46_fa2 {

// 2-slot double-buffered WARPS=8 (Br=128, BN=32, 96 KiB SMEM): 2x KV reuse vs w4 and 2x warp occupancy.
__device__ __forceinline__ void fa2_d256_w8_2slot_body(const __nv_bfloat16* __restrict__ q,
                                                       const __nv_bfloat16* __restrict__ kc,
                                                       const __nv_bfloat16* __restrict__ vc,
                                                       __nv_bfloat16* __restrict__ out,
                                                       int L, int H, float scale) {
    constexpr int WARPS = 8;
    constexpr int THREADS = 32 * WARPS;
    extern __shared__ uint4 smem[];
    auto slot_ptr = [&](int s) -> uint4* { return smem + s * SLOT_U4; };
    uint4* q_smem = smem + 2 * SLOT_U4; // 8*16*32 = 4096 u4 (64 KiB) + 2*16 KiB = 96 KiB

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int qd = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= L) return;

    const int tiles = (L + BN - 1) / BN;
    const int full_tiles = L / BN;
    const float scale_l2 = scale * LOG2E;

    auto stage_tile = [&](uint4* dst, const __nv_bfloat16* src, int key0, bool tail) {
        if (!tail) {
#pragma unroll
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                cp16(dst + sw(r, c), src + ((int64_t)(key0 + r) * H + hd) * D + c * 8);
            }
        } else {
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                const int key = key0 + r;
                const bool in = key < L;
                const int safe_key = in ? key : 0;
                cp16z(dst + sw(r, c), src + ((int64_t)safe_key * H + hd) * D + c * 8, in);
            }
        }
    };

    for (int i = threadIdx.x; i < WARPS * 16 * C; i += THREADS) {
        const int r = i / C;
        const int c = i % C;
        const int qr = row0 + r;
        cp16z(q_smem + sw(r, c), q + ((int64_t)min(qr, L - 1) * H + hd) * D + c * 8, qr < L);
    }
    commit();
    cp_wait<0>();
    __syncthreads();

    stage_tile(slot_ptr(0), kc, 0, full_tiles == 0);
    commit();
    stage_tile(slot_ptr(1), vc, 0, full_tiles == 0);
    commit();

    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const uint4* qw_smem = q_smem + warp * 16 * C;

    for (int t = 0; t < tiles; ++t) {
        cp_wait<1>();
        __syncthreads();
        const uint4* ks = slot_ptr(0);

        float sc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;

#pragma unroll
        for (int k = 0; k < K16; ++k) {
            uint32_t qa[4];
            ldmatrix4(qa, qw_smem + sw(lane % 16, 2 * k + (lane >> 4)));
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                mma(sc[n], qa, b[0], b[1]);
                mma(sc[n + 1], qa, b[2], b[3]);
            }
        }

        uint32_t pa[2][4];
        if (t < full_tiles) {
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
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
            for (int n = 0; n < 4; ++n) {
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
            for (int n = 0; n < 4; ++n) {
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
            const float neg_n0_s = -n0 * scale_l2;
            const float neg_n1_s = -n1 * scale_l2;
            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < L) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][1] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][2] = (c < L) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s)) : 0.0f;
                sc[n][3] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s)) : 0.0f;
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
        for (int j = 0; j < 2; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }

        __syncthreads();
        if (t + 1 < tiles) {
            stage_tile(slot_ptr(0), kc, (t + 1) * BN, (t + 1) == tiles - 1);
            commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const uint4* vs = slot_ptr(1);

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw(16 * kg + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], pa[kg], b[0], b[1]);
                mma(o[i + 1], pa[kg], b[2], b[3]);
            }
        }

        if (t + 1 < tiles) {
            __syncthreads();
            stage_tile(slot_ptr(1), vc, (t + 1) * BN, (t + 1) == tiles - 1);
            commit();
        }
    }

    const float inv0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int d = 8 * i + 2 * qd;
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

}  // namespace tf_id46_fa2

extern "C" __global__ void __launch_bounds__(256, 1)
tf_id46_fa2_bf16_d256_w8(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                         const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                         int L, int H, float scale) {
    tf_id46_fa2::fa2_d256_w8_2slot_body(q, kc, vc, out, L, H, scale);
}

// Re-quantize / copy helper? Wait: what about Q in registers for W8? Test W4 (80 KiB SMEM) first!

// Add bias row broadcast: Y[r, c] += B[c]
extern "C" __global__ void __launch_bounds__(256)
tf_id46_add_bias(const __nv_bfloat16* __restrict__ B, __nv_bfloat16* __restrict__ Y, int rows, int width) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || c >= width) return;
    __nv_bfloat16* p = Y + (size_t)r * width + c;
    *p = __float2bfloat16_rn(__bfloat162float(*p) + __bfloat162float(B[c]));
}

// Scatter 1 Qwen3-VL tap [rows, 4096] into interleaved [rows, 4096 * num_taps] at tap_idx:
// dst[r, d * num_taps + tap_idx] = src[r, d]
extern "C" __global__ void __launch_bounds__(256)
tf_id46_scatter_tap(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                    int rows, int hidden, int num_taps, int tap_idx) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || d >= hidden) return;
    dst[((size_t)r * hidden + d) * num_taps + tap_idx] = src[(size_t)r * hidden + d];
}

// Embedding gather [rows, width] from i32 token ids
extern "C" __global__ void __launch_bounds__(256)
tf_id46_embed_gather(const int* __restrict__ ids, const __nv_bfloat16* __restrict__ emb,
                     __nv_bfloat16* __restrict__ y, int width, int rows) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || c >= width) return;
    const int id = ids[r];
    y[(size_t)r * width + c] = emb[(size_t)id * width + c];
}

// Qwen3-VL TE per-head Q/K RMSNorm + split-half (j, j+64) 1D RoPE + V scatter
extern "C" __global__ void __launch_bounds__(256)
tf_id46_qwen3_qk_rope(const __nv_bfloat16* __restrict__ QKV, const __nv_bfloat16* __restrict__ NQ,
                      const __nv_bfloat16* __restrict__ NK, const float* __restrict__ CS,
                      const float* __restrict__ SN, __nv_bfloat16* __restrict__ Qout,
                      __nv_bfloat16* __restrict__ Kout, __nv_bfloat16* __restrict__ Vout,
                      int rows, int h_q, int h_kv, float eps) {
    const int r = blockIdx.x;
    const int ghead = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_heads = h_q + 2 * h_kv;
    if (r >= rows || ghead >= total_heads) return;

    const size_t src_off = ((size_t)r * total_heads + ghead) * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(QKV + src_off);
    if (ghead >= h_q + h_kv) {
        const int hv = ghead - h_q - h_kv;
        *reinterpret_cast<uint2*>(Vout + ((size_t)r * h_kv + hv) * 128 + lane * 4) = raw;
        return;
    }

    const bool is_k = ghead >= h_q;
    const __nv_bfloat16* norm_w = is_k ? NK : NQ;
    const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + lane * 4);
    const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&raw);
    const __nv_bfloat16* nwb = reinterpret_cast<const __nv_bfloat16*>(&nw_raw);

    float val[4], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        val[i] = __bfloat162float(rb[i]);
        ss += val[i] * val[i];
    }
    const float inv = rsqrtf(warp_sum(ss) / 128.0f + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        val[i] = bf(val[i] * inv * __bfloat162float(nwb[i]));
    }

    const float sign = (lane < 16) ? -1.0f : 1.0f;
    uint2 out_w;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_w);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = sign * __shfl_xor_sync(0xffffffffu, val[i], 16);
        const int j = (lane & 15) * 4 + i;
        const float c = CS[(size_t)r * 64 + j];
        const float s = SN[(size_t)r * 64 + j];
        ob[i] = __float2bfloat16_rn(val[i] * c + partner * s);
    }

    if (is_k) {
        const int hk = ghead - h_q;
        *reinterpret_cast<uint2*>(Kout + ((size_t)r * h_kv + hk) * 128 + lane * 4) = out_w;
    } else {
        *reinterpret_cast<uint2*>(Qout + ((size_t)r * h_q + ghead) * 128 + lane * 4) = out_w;
    }
}

// Prepare static cond_bias[L, 4608] from:
//   llm_proj[cond_len, 4608], ref_proj[cond_len, 4608] (nullable), img_ind_emb[2, 4608], ref_ind_emb[2, 4608],
//   indicator[L] i32 (3=LLM, 5=REF, 2=OUT_IMG, -1=PAD)
extern "C" __global__ void __launch_bounds__(288)
tf_id46_prepare_cond_bias(const __nv_bfloat16* __restrict__ llm_proj, const __nv_bfloat16* __restrict__ ref_proj,
                          const __nv_bfloat16* __restrict__ img_ind, const __nv_bfloat16* __restrict__ ref_ind,
                          const int* __restrict__ indicator, __nv_bfloat16* __restrict__ cond_bias,
                          int cond_len, int L) {
    const int r = blockIdx.x;
    if (r >= L) return;
    const int base = threadIdx.x * 16;
    const int ind = indicator[r];
    const int img_idx = (ind == 2) ? 1 : 0;
    const int ref_idx = (ind == 5) ? 1 : 0;

    const uint4 iw0 = *reinterpret_cast<const uint4*>(img_ind + (size_t)img_idx * 4608 + base);
    const uint4 iw1 = *reinterpret_cast<const uint4*>(img_ind + (size_t)img_idx * 4608 + base + 8);
    const uint4 rw0 = *reinterpret_cast<const uint4*>(ref_ind + (size_t)ref_idx * 4608 + base);
    const uint4 rw1 = *reinterpret_cast<const uint4*>(ref_ind + (size_t)ref_idx * 4608 + base + 8);
    const __nv_bfloat16* ib0 = reinterpret_cast<const __nv_bfloat16*>(&iw0);
    const __nv_bfloat16* ib1 = reinterpret_cast<const __nv_bfloat16*>(&iw1);
    const __nv_bfloat16* rb0 = reinterpret_cast<const __nv_bfloat16*>(&rw0);
    const __nv_bfloat16* rb1 = reinterpret_cast<const __nv_bfloat16*>(&rw1);

    float acc0[8], acc1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = __bfloat162float(ib0[i]) + __bfloat162float(rb0[i]);
        acc1[i] = __bfloat162float(ib1[i]) + __bfloat162float(rb1[i]);
    }
    if (ind == 3 && llm_proj && r < cond_len) {
        const uint4 lw0 = *reinterpret_cast<const uint4*>(llm_proj + (size_t)r * 4608 + base);
        const uint4 lw1 = *reinterpret_cast<const uint4*>(llm_proj + (size_t)r * 4608 + base + 8);
        const __nv_bfloat16* lb0 = reinterpret_cast<const __nv_bfloat16*>(&lw0);
        const __nv_bfloat16* lb1 = reinterpret_cast<const __nv_bfloat16*>(&lw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __bfloat162float(lb0[i]);
            acc1[i] += __bfloat162float(lb1[i]);
        }
    } else if (ind == 5 && ref_proj && r < cond_len) {
        const uint4 rpw0 = *reinterpret_cast<const uint4*>(ref_proj + (size_t)r * 4608 + base);
        const uint4 rpw1 = *reinterpret_cast<const uint4*>(ref_proj + (size_t)r * 4608 + base + 8);
        const __nv_bfloat16* rpb0 = reinterpret_cast<const __nv_bfloat16*>(&rpw0);
        const __nv_bfloat16* rpb1 = reinterpret_cast<const __nv_bfloat16*>(&rpw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __bfloat162float(rpb0[i]);
            acc1[i] += __bfloat162float(rpb1[i]);
        }
    }
    uint4 ow0, ow1;
    __nv_bfloat16* ob0 = reinterpret_cast<__nv_bfloat16*>(&ow0);
    __nv_bfloat16* ob1 = reinterpret_cast<__nv_bfloat16*>(&ow1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob0[i] = __float2bfloat16_rn(acc0[i]);
        ob1[i] = __float2bfloat16_rn(acc1[i]);
    }
    *reinterpret_cast<uint4*>(cond_bias + (size_t)r * 4608 + base) = ow0;
    *reinterpret_cast<uint4*>(cond_bias + (size_t)r * 4608 + base + 8) = ow1;
}

// Convert F32 latent [n_tok, 128] -> packed BF16 [L, 128] (rows 0..cond_len-1 = 0, rows cond_len..L-1 = BF16(z))
extern "C" __global__ void __launch_bounds__(128)
tf_id46_pack_z_bf16(const float* __restrict__ z_f32, __nv_bfloat16* __restrict__ x_bf16, int cond_len, int L) {
    const int r = blockIdx.x;
    const int c = threadIdx.x;
    if (r >= L || c >= 128) return;
    if (r < cond_len) {
        x_bf16[(size_t)r * 128 + c] = __float2bfloat16_rn(0.0f);
    } else {
        x_bf16[(size_t)r * 128 + c] = __float2bfloat16_rn(z_f32[(size_t)(r - cond_len) * 128 + c]);
    }
}

// Extract v0 [n_tok, 128] f32 from final_out [L, 128] bf16 and update z_f32 += v * delta
extern "C" __global__ void __launch_bounds__(128)
tf_id46_slice_v_euler_f32(const __nv_bfloat16* __restrict__ final_out, float* __restrict__ v_out,
                          float* __restrict__ z_f32, int cond_len, int n_tok, float delta) {
    const int r = blockIdx.x;
    const int c = threadIdx.x;
    if (r >= n_tok || c >= 128) return;
    const size_t idx = (size_t)r * 128 + c;
    const float v = __bfloat162float(final_out[(size_t)(cond_len + r) * 128 + c]);
    if (v_out) v_out[idx] = v;
    if (z_f32) z_f32[idx] += v * delta;
}

extern "C" __global__ void __launch_bounds__(256)
tf_id46_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < count) dst[i] = __float2bfloat16_rn(src[i]);
}
