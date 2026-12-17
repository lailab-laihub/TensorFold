// Native CUDA kernels for MiniMax-H3 Qwen3-VL-32B Text Encoder (BF16 + NVFP4-AWQ) & 27-layer Vision Tower.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;

namespace tf_h3t {
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        v = (lane < nw) ? sm[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    return sm[0];
}
} // namespace tf_h3t

extern "C" {

// Gather BF16 token embeddings: ids[S] -> out[S, D].
__global__ void tf_h3t_embed_bf16(const int* __restrict__ ids, const bf16* __restrict__ table, bf16* __restrict__ out, int S, int D) {
    int r = blockIdx.x;
    if (r >= S) return;
    int id = ids[r];
    int d8 = D >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(table + (size_t)id * D);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * D);
    for (int i = threadIdx.x; i < d8; i += blockDim.x) dst[i] = src[i];
}

// Gather INT8 row-scaled token embeddings: ids[S] -> table_i8[V, D] * scale_f32[V] -> out[S, D] bf16.
__global__ void tf_h3t_embed_i8(const int* __restrict__ ids, const int8_t* __restrict__ table, const float* __restrict__ scale, bf16* __restrict__ out, int S, int D) {
    int r = blockIdx.x;
    if (r >= S) return;
    int id = ids[r];
    float sc = scale[id];
    const int8_t* src = table + (size_t)id * D;
    bf16* dst = out + (size_t)r * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn((float)src[i] * sc);
    }
}

// RMSNorm [S, D] bf16 with optional fused amax_u32 for NVFP4 runtime quantization.
__global__ void tf_h3t_rmsnorm_bf16(const bf16* __restrict__ x, const bf16* __restrict__ w, bf16* __restrict__ out, uint32_t* __restrict__ amax_u32, int S, int D, float eps) {
    int r = blockIdx.x;
    if (r >= S) return;
    const bf16* xr = x + (size_t)r * D;
    bf16* yr = out + (size_t)r * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        ss += v * v;
    }
    float inv = rsqrtf(tf_h3t::block_sum(ss) / (float)D + eps);
    float mx = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float y = __bfloat162float(xr[i]) * inv * __bfloat162float(w[i]);
        bf16 b = __float2bfloat16_rn(y);
        yr[i] = b;
        if (amax_u32) mx = fmaxf(mx, fabsf(__bfloat162float(b)));
    }
    if (amax_u32) {
        mx = tf_h3t::warp_max(mx);
        if ((threadIdx.x & 31) == 0 && mx > 0.0f) atomicMax(amax_u32, __float_as_uint(mx));
    }
}

// Per-head Q/K RMSNorm + split-half MRoPE (D=128) on separate Q [S, Hq, 128] and K [S, Hkv, 128] buffers (in-place...
__global__ void tf_h3t_qk_norm_mrope_bf16(
    const bf16* __restrict__ q_in,
    const bf16* __restrict__ k_in,
    const bf16* __restrict__ q_norm_w,
    const bf16* __restrict__ k_norm_w,
    const float* __restrict__ cos_tab, // [S, 64]
    const float* __restrict__ sin_tab, // [S, 64]
    bf16* __restrict__ q_out,
    bf16* __restrict__ k_out,
    int S,
    int Hq,
    int Hkv,
    float eps) {
    int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int h_tot = Hq + Hkv;
    if (wg >= S * h_tot) return;
    int s = wg / h_tot;
    int hh = wg - s * h_tot;
    bool is_q = (hh < Hq);
    int h = is_q ? hh : (hh - Hq);
    int H = is_q ? Hq : Hkv;
    const bf16* src = (is_q ? q_in : k_in) + ((size_t)s * H + h) * 128;
    const bf16* nw = is_q ? q_norm_w : k_norm_w;
    bf16* dst = (is_q ? q_out : k_out) + ((size_t)s * H + h) * 128;

    float v0 = __bfloat162float(src[lane]);
    float v1 = __bfloat162float(src[lane + 32]);
    float v2 = __bfloat162float(src[lane + 64]);
    float v3 = __bfloat162float(src[lane + 96]);
    float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    float inv = rsqrtf(tf_h3t::warp_sum(ss) * (1.0f / 128.0f) + eps);
    v0 *= inv * __bfloat162float(nw[lane]);
    v1 *= inv * __bfloat162float(nw[lane + 32]);
    v2 *= inv * __bfloat162float(nw[lane + 64]);
    v3 *= inv * __bfloat162float(nw[lane + 96]);

    const float* c = cos_tab + (size_t)s * 64;
    const float* sn = sin_tab + (size_t)s * 64;
    float c0 = c[lane], s0 = sn[lane];
    float c1 = c[lane + 32], s1 = sn[lane + 32];
    dst[lane]      = __float2bfloat16_rn(v0 * c0 - v2 * s0);
    dst[lane + 64] = __float2bfloat16_rn(v2 * c0 + v0 * s0);
    dst[lane + 32] = __float2bfloat16_rn(v1 * c1 - v3 * s1);
    dst[lane + 96] = __float2bfloat16_rn(v3 * c1 + v1 * s1);
}

// Multiply [S, D] bf16 by per-channel scale [D] bf16 (AWQ pre_quant_scale) + optional amax_u32.
__global__ void tf_h3t_mul_scale_amax_bf16(const bf16* __restrict__ x, const bf16* __restrict__ sc, bf16* __restrict__ out, uint32_t* __restrict__ amax_u32, int S, int D) {
    int r = blockIdx.x;
    if (r >= S) return;
    const bf16* xr = x + (size_t)r * D;
    bf16* yr = out + (size_t)r * D;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __bfloat162float(xr[i]);
        if (sc) v *= __bfloat162float(sc[i]);
        bf16 b = __float2bfloat16_rn(v);
        yr[i] = b;
        if (amax_u32) mx = fmaxf(mx, fabsf(__bfloat162float(b)));
    }
    if (amax_u32) {
        mx = tf_h3t::warp_max(mx);
        if ((threadIdx.x & 31) == 0 && mx > 0.0f) atomicMax(amax_u32, __float_as_uint(mx));
    }
}

// Fused SwiGLU on separate gate/up [S, I] bf16 + optional AWQ pre_quant_scale [I] + optional amax_u32.
__global__ void tf_h3t_swiglu_sep_bf16(const bf16* __restrict__ gate, const bf16* __restrict__ up, const bf16* __restrict__ pqs, bf16* __restrict__ out, uint32_t* __restrict__ amax_u32, int S, int I) {
    int r = blockIdx.x;
    if (r >= S) return;
    const bf16* gr = gate + (size_t)r * I;
    const bf16* ur = up + (size_t)r * I;
    bf16* yr = out + (size_t)r * I;
    float mx = 0.0f;
    for (int i = threadIdx.x; i < I; i += blockDim.x) {
        float g = __bfloat162float(gr[i]);
        float u = __bfloat162float(ur[i]);
        float y = (g / (1.0f + expf(-g))) * u;
        if (pqs) y *= __bfloat162float(pqs[i]);
        bf16 b = __float2bfloat16_rn(y);
        yr[i] = b;
        if (amax_u32) mx = fmaxf(mx, fabsf(__bfloat162float(b)));
    }
    if (amax_u32) {
        mx = tf_h3t::warp_max(mx);
        if ((threadIdx.x & 31) == 0 && mx > 0.0f) atomicMax(amax_u32, __float_as_uint(mx));
    }
}

// Residual add: h[i] += delta[i] (for S * D elements, D multiple of 2).
__global__ void tf_h3t_add_bf16(bf16* __restrict__ h, const bf16* __restrict__ delta, int64_t count) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (count >> 1)) return;
    __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(h);
    const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(delta);
    float2 a = __bfloat1622float2(hp[i]);
    float2 b = __bfloat1622float2(dp[i]);
    hp[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
}

// Vision LayerNorm [S, D] bf16 with weight & bias.
__global__ void tf_h3t_layernorm_bf16(const bf16* __restrict__ x, const bf16* __restrict__ w, const bf16* __restrict__ b, bf16* __restrict__ out, int S, int D, float eps) {
    int r = blockIdx.x;
    if (r >= S) return;
    const bf16* xr = x + (size_t)r * D;
    bf16* yr = out + (size_t)r * D;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sum += __bfloat162float(xr[i]);
    float mean = tf_h3t::block_sum(sum) / (float)D;
    float vs = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float d = __bfloat162float(xr[i]) - mean;
        vs += d * d;
    }
    float inv = rsqrtf(tf_h3t::block_sum(vs) / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float y = (__bfloat162float(xr[i]) - mean) * inv * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        yr[i] = __float2bfloat16_rn(y);
    }
}

// Add bias [D] bf16 to [S, D] bf16 in-place (optional GELU: mode 0=none, 1=tanh gelu, 2=exact erff gelu).
__global__ void tf_h3t_bias_act_bf16(bf16* __restrict__ x, const bf16* __restrict__ bias, int S, int D, int act_mode) {
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= S || c >= D) return;
    size_t idx = (size_t)r * D + c;
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[c]);
    if (act_mode == 1) {
        v = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    } else if (act_mode == 2) {
        v = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
    }
    x[idx] = __float2bfloat16_rn(v);
}

// Vision QKV bias + split [S, 3, H=16, D=72] + 2D split-half RoPE (cos/sin [S, 36]).
__global__ void tf_h3t_vis_qkv_rope_bf16(
    const bf16* __restrict__ qkv,
    const bf16* __restrict__ bias,
    const float* __restrict__ cos_tab, // [S, 36]
    const float* __restrict__ sin_tab, // [S, 36]
    bf16* __restrict__ q_out,
    bf16* __restrict__ k_out,
    bf16* __restrict__ v_out,
    int S,
    int H,
    int D) {
    int s = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..D/2-1 (36 threads)
    int half = D >> 1;
    if (s >= S || h >= H || d >= half) return;
    int inner = H * D;
    const bf16* row = qkv + (size_t)s * (3 * inner);
    float c = cos_tab[(size_t)s * half + d];
    float sn = sin_tab[(size_t)s * half + d];
    int b0 = h * D + d, b1 = b0 + half;
    float q0 = __bfloat162float(row[b0]) + __bfloat162float(bias[b0]);
    float q1 = __bfloat162float(row[b1]) + __bfloat162float(bias[b1]);
    float k0 = __bfloat162float(row[inner + b0]) + __bfloat162float(bias[inner + b0]);
    float k1 = __bfloat162float(row[inner + b1]) + __bfloat162float(bias[inner + b1]);
    float v0 = __bfloat162float(row[2 * inner + b0]) + __bfloat162float(bias[2 * inner + b0]);
    float v1 = __bfloat162float(row[2 * inner + b1]) + __bfloat162float(bias[2 * inner + b1]);
    size_t oo = ((size_t)s * H + h) * D;
    q_out[oo + d]        = __float2bfloat16_rn(q0 * c - q1 * sn);
    q_out[oo + d + half] = __float2bfloat16_rn(q1 * c + q0 * sn);
    k_out[oo + d]        = __float2bfloat16_rn(k0 * c - k1 * sn);
    k_out[oo + d + half] = __float2bfloat16_rn(k1 * c + k0 * sn);
    v_out[oo + d]        = __float2bfloat16_rn(v0);
    v_out[oo + d + half] = __float2bfloat16_rn(v1);
}

// Exact bidirectional FP32-accum attention for Qwen3-VL Vision Tower (H=16, D=72, S <= ~4096).
__global__ void tf_h3t_vis_attn_bf16(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    bf16* __restrict__ out,
    int S,
    int H,
    int D,
    float scale) {
    int qi = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x; // 0..D-1 (72)
    if (qi >= S || h >= H || d >= D) return;

    float qv = __bfloat162float(Q[((size_t)qi * H + h) * D + d]);
    float m = -1.0e30f;
    float l = 0.0f;
    float acc = 0.0f;
    __shared__ float sm[3];

    for (int ki = 0; ki < S; ++ki) {
        size_t koff = ((size_t)ki * H + h) * D + d;
        float p = qv * __bfloat162float(K[koff]);
        // Reduce across 72 threads (3 warps: 32 + 32 + 8)
        int lane = d & 31, wid = d >> 5;
        unsigned mask = (wid < 2) ? 0xffffffffu : 0x000000ffu;
        for (int o = (wid < 2 ? 16 : 4); o > 0; o >>= 1) p += __shfl_xor_sync(mask, p, o);
        if (lane == 0) sm[wid] = p;
        __syncthreads();
        float dot = (sm[0] + sm[1] + sm[2]) * scale;
        float nm = fmaxf(m, dot);
        float a = expf(m - nm);
        float w = expf(dot - nm);
        acc = acc * a + w * __bfloat162float(V[koff]);
        l = l * a + w;
        m = nm;
    }
    out[((size_t)qi * H + h) * D + d] = __float2bfloat16_rn(acc / l);
}


// Exact causal GQA attention for Qwen3-VL-32B (Hq=64, Hkv=8, D=128, any G=Hq/Hkv).
__global__ void tf_h3t_causal_gqa_bf16(
    const bf16* __restrict__ Q,
    const bf16* __restrict__ K,
    const bf16* __restrict__ V,
    bf16* __restrict__ out,
    int S,
    int Hq,
    int Hkv,
    float scale) {
    int qi = blockIdx.x;
    int hq = blockIdx.y;
    int d = threadIdx.x; // 0..127
    if (qi >= S || hq >= Hq || d >= 128) return;
    int g = Hq / Hkv;
    int hkv = hq / g;

    float qv = __bfloat162float(Q[((size_t)qi * Hq + hq) * 128 + d]);
    float m = -1.0e30f;
    float l = 0.0f;
    float acc = 0.0f;
    __shared__ float sm[4];
    int lane = d & 31, wid = d >> 5;

    for (int ki = 0; ki <= qi; ++ki) {
        size_t koff = ((size_t)ki * Hkv + hkv) * 128 + d;
        float p = qv * __bfloat162float(K[koff]);
        p = tf_h3t::warp_sum(p);
        if (lane == 0) sm[wid] = p;
        __syncthreads();
        float dot = (sm[0] + sm[1] + sm[2] + sm[3]) * scale;
        float nm = fmaxf(m, dot);
        float a = expf(m - nm);
        float w = expf(dot - nm);
        acc = acc * a + w * __bfloat162float(V[koff]);
        l = l * a + w;
        m = nm;
    }
    out[((size_t)qi * Hq + hq) * 128 + d] = __float2bfloat16_rn(acc / l);
}


// Transpose [S, H, D] -> [H, S, D] bf16 (or reverse when inv=1) for Tensor-Core batched vision attention.
__global__ void tf_h3t_transpose_shd_bf16(const bf16* __restrict__ src, bf16* __restrict__ dst, int S, int H, int D, int inv) {
    int s = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (s >= S || h >= H || d >= D) return;
    size_t a = ((size_t)s * H + h) * D + d;
    size_t b = ((size_t)h * S + s) * D + d;
    if (inv) dst[a] = src[b];
    else dst[b] = src[a];
}

// Row-wise scaled softmax [M, N] bf16 in-place (for vision attention scores [S, S], N <= 8192).
__global__ void tf_h3t_softmax_scale_bf16(bf16* __restrict__ x, int M, int N, float scale, int causal) {
    int r = blockIdx.x;
    if (r >= M) return;
    bf16* row = x + (size_t)r * N;
    int lim = causal ? (r + 1) : N;
    float mx = -1.0e30f;
    for (int i = threadIdx.x; i < lim; i += blockDim.x) mx = fmaxf(mx, __bfloat162float(row[i]) * scale);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    mx = tf_h3t::warp_max(mx);
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : -1.0e30f;
        v = tf_h3t::warp_max(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    mx = sm[0];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < lim; i += blockDim.x) sum += expf(__bfloat162float(row[i]) * scale - mx);
    float inv = 1.0f / tf_h3t::block_sum(sum);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        row[i] = (i < lim) ? __float2bfloat16_rn(expf(__bfloat162float(row[i]) * scale - mx) * inv) : __float2bfloat16_rn(0.0f);
    }
}

// Transpose [S, D] -> [D, S] bf16 (per head) so cublasLt gemms.run(P, V^T) computes P @ V!
__global__ void tf_h3t_transpose_2d_bf16(const bf16* __restrict__ src, bf16* __restrict__ dst, int rows, int cols) {
    int r = blockIdx.y * 16 + threadIdx.y;
    int c = blockIdx.x * 16 + threadIdx.x;
    if (r < rows && c < cols) dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
}

} // extern "C"
