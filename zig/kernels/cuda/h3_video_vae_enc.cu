// Native CUDA kernels for single-frame I2V Video VAE EncoderFCN3D (t=1 2D-collapsed CausalConv3d, FP16/FP32).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace tf_h3ve {
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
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
__device__ __forceinline__ int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}
} // namespace tf_h3ve

extern "C" {

// Normalize input image [3, H, W] f32 in [-1, 1] -> ImageNet-normalized [3, H, W] f16.
__global__ void tf_h3ve_norm_img_f32_to_f16(const float* __restrict__ in, __half* __restrict__ out, int H, int W) {
    static constexpr float mean[3] = { 0.485f, 0.456f, 0.406f };
    static constexpr float stdv[3] = { 0.229f, 0.224f, 0.225f };
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int hw = H * W;
    if (idx >= 3 * hw) return;
    int c = idx / hw;
    float v = (in[idx] + 1.0f) * 0.5f;
    v = (v - mean[c]) / stdv[c];
    out[idx] = __float2half_rn(v);
}

// GroupNorm(G=32, eps=1e-6) + SiLU on CHW [C, H, W] f16 -> CHW [C, H, W] f16. Grid: G=32, Block: 256.
__global__ void tf_h3ve_groupnorm_silu_f16(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    const __half* __restrict__ b,
    __half* __restrict__ out,
    int C,
    int HW,
    int G,
    float eps) {
    int g = blockIdx.x;
    if (g >= G) return;
    int cpg = C / G;
    int c0 = g * cpg;
    int elems = cpg * HW;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < elems; i += blockDim.x) {
        sum += __half2float(x[(size_t)c0 * HW + i]);
    }
    float mean = tf_h3ve::block_sum(sum) / (float)elems;

    float vs = 0.0f;
    for (int i = threadIdx.x; i < elems; i += blockDim.x) {
        float d = __half2float(x[(size_t)c0 * HW + i]) - mean;
        vs += d * d;
    }
    float inv = rsqrtf(tf_h3ve::block_sum(vs) / (float)elems + eps);

    for (int i = threadIdx.x; i < elems; i += blockDim.x) {
        int c = c0 + i / HW;
        float v = (__half2float(x[(size_t)c0 * HW + i]) - mean) * inv * __half2float(w[c]) + __half2float(b[c]);
        v = v / (1.0f + expf(-v)); // SiLU
        out[(size_t)c0 * HW + i] = __float2half_rn(v);
    }
}

// 2D im2col with reflect spatial padding for single-frame CausalConv3d:
__global__ void tf_h3ve_im2col_reflect_f16(
    const __half* __restrict__ x,
    __half* __restrict__ col,
    int Cin,
    int H,
    int W,
    int Hout,
    int Wout,
    int stride,
    int pad_top,
    int pad_left) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)Hout * Wout * Cin * 9;
    if (idx >= total) return;
    int kdim = Cin * 9;
    int pos = (int)(idx / kdim);
    int k = (int)(idx - (int64_t)pos * kdim);
    int oy = pos / Wout;
    int ox = pos - oy * Wout;
    int c = k / 9;
    int kk = k - c * 9;
    int ky = kk / 3;
    int kx = kk - ky * 3;
    int iy = tf_h3ve::reflect_idx(oy * stride - pad_top + ky, H);
    int ix = tf_h3ve::reflect_idx(ox * stride - pad_left + kx, W);
    col[idx] = x[((size_t)c * H + iy) * W + ix];
}

// Transpose GEMM output [HW, Cout] f16 -> CHW [Cout, HW] f16, adding bias [Cout] and optional residual [Cout, HW].
__global__ void tf_h3ve_bias_res_hwc_to_chw_f16(
    const __half* __restrict__ src_hwc,
    const __half* __restrict__ bias,
    const __half* __restrict__ res_chw,
    __half* __restrict__ dst_chw,
    int Cout,
    int HW) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)Cout * HW;
    if (idx >= total) return;
    int c = (int)(idx / HW);
    int p = (int)(idx - (int64_t)c * HW);
    float v = __half2float(src_hwc[(size_t)p * Cout + c]) + __half2float(bias[c]);
    if (res_chw) v += __half2float(res_chw[idx]);
    dst_chw[idx] = __float2half_rn(v);
}

// 1x1 conv (nin_shortcut): CHW [Cin, HW] f16 -> HWC [HW, Cin] f16 so cublasLt GEMM can run directly.
__global__ void tf_h3ve_chw_to_hwc_f16(const __half* __restrict__ src, __half* __restrict__ dst, int C, int HW) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)C * HW;
    if (idx >= total) return;
    int c = (int)(idx / HW);
    int p = (int)(idx - (int64_t)c * HW);
    dst[(size_t)p * C + c] = src[idx];
}

// Finalize single-frame moments [48, H_lat, W_lat] f16 -> normalized latents [24, H_lat, W_lat] f32.
__global__ void tf_h3ve_finalize_latent_f32(
    const __half* __restrict__ moments,
    const float* __restrict__ mean24,
    const float* __restrict__ std24,
    float* __restrict__ out,
    int HW) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 24 * HW) return;
    int c = idx / HW;
    float v = __half2float(moments[idx]);
    out[idx] = (v - mean24[c]) / std24[c];
}

} // extern "C"
