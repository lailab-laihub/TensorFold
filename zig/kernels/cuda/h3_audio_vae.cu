// Native CUDA kernels for MiniMax-H3 BigVGAN stereo 32 kHz Audio VAE decoder (FP32, [C, S, L] layout).
#include <cuda_runtime.h>
#include <math.h>

extern "C" {

// Input z [C, S, T] -> out [C, S, T]: z * std[c] + mean[c].
__global__ void tf_h3_audio_denorm_stereo(
    const float* __restrict__ z,
    const float* __restrict__ mean,
    const float* __restrict__ std_v,
    float* __restrict__ out,
    int C,
    int S,
    int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * S * T;
    if (idx >= total) return;
    int c = idx / (S * T);
    out[idx] = z[idx] * std_v[c] + mean[c];
}

// im2col1d: x [C, S, L] -> col [C * K, S, L] with zero padding per stereo channel.
__global__ void tf_h3_audio_im2col1d(
    const float* __restrict__ x,
    float* __restrict__ col,
    int C,
    int S,
    int L,
    int K,
    int dil,
    int pad) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int cs = blockIdx.y;
    if (t >= L || cs >= C * S) return;
    int c = cs / S;
    int s = cs - c * S;
    const float* x_row = x + ((size_t)c * S + s) * L;
    int SL = S * L;
    for (int k = 0; k < K; ++k) {
        int ti = t - pad + k * dil;
        float v = (ti >= 0 && ti < L) ? x_row[ti] : 0.0f;
        col[((size_t)(c * K + k) * SL) + (size_t)s * L + t] = v;
    }
}

// col2im1d + bias for ConvTranspose1d: col [C_out * K, S, L_in] -> y [C_out, S, L_in * stride].
__global__ void tf_h3_audio_col2im1d_bias(
    const float* __restrict__ col,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int C_out,
    int S,
    int L_in,
    int K,
    int stride,
    int pad) {
    int L_out = L_in * stride;
    int t_out = blockIdx.x * blockDim.x + threadIdx.x;
    int cs = blockIdx.y;
    if (t_out >= L_out || cs >= C_out * S) return;
    int c = cs / S;
    int s = cs - c * S;
    float acc = bias ? bias[c] : 0.0f;
    int num = t_out + pad;
    int k0 = num % stride;
    size_t SL_in = (size_t)S * L_in;
    for (int k = k0; k < K; k += stride) {
        int t_in = (num - k) / stride;
        if (t_in >= 0 && t_in < L_in) {
            acc += col[((size_t)(c * K + k) * SL_in) + (size_t)s * L_in + t_in];
        }
    }
    y[((size_t)c * S + s) * L_out + t_out] = acc;
}

// In-place add optional bias[c], optional residual[idx], and optional clamp[-1, 1].
__global__ void tf_h3_audio_bias_res_clamp(
    float* __restrict__ y,
    const float* __restrict__ bias,
    const float* __restrict__ res,
    int C,
    int S,
    int L,
    int do_clamp) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int cs = blockIdx.y;
    if (t >= L || cs >= C * S) return;
    int c = cs / S;
    size_t idx = ((size_t)cs) * L + t;
    float v = y[idx];
    if (bias) v += bias[c];
    if (res) v += res[idx];
    if (do_clamp) v = fminf(1.0f, fmaxf(-1.0f, v));
    y[idx] = v;
}

// 3-way average for BigVGAN resblock sum: out = (a + b + c) / 3.
__global__ void tf_h3_audio_avg3(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ c,
    float* __restrict__ out,
    int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    out[i] = (a[i] + b[i] + c[i]) * (1.0f / 3.0f);
}

// Fused Activation1d(SnakeBeta): UpSample1d(x2, k=12) -> SnakeBeta -> DownSample1d(/2, k=12).
__global__ void tf_h3_audio_act1d_snake_beta(
    const float* __restrict__ x,
    float* __restrict__ out,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ f_up,
    const float* __restrict__ f_down,
    int C,
    int S,
    int L) {
    constexpr int BT = 256;
    constexpr int HALO_L = 6;
    constexpr int X_TILE = BT + 12;      // 268
    constexpr int YA_TILE = 2 * BT + 11; // 523
    __shared__ float s_x[X_TILE];
    __shared__ float s_ya[YA_TILE];
    __shared__ float s_up[12];
    __shared__ float s_dn[12];

    int tid = threadIdx.x;
    int t0 = blockIdx.x * BT;
    int cs = blockIdx.y;
    if (cs >= C * S) return;
    int c = cs / S;

    if (tid < 12) {
        s_up[tid] = f_up[tid];
        s_dn[tid] = f_down[tid];
    }

    const float* x_row = x + (size_t)cs * L;
    for (int i = tid; i < X_TILE; i += BT) {
        int ti = t0 - HALO_L + i;
        if (ti < 0) ti = 0;
        if (ti >= L) ti = L - 1;
        s_x[i] = x_row[ti];
    }
    __syncthreads();

    float a = expf(alpha[c]);
    float b_inv = 1.0f / (expf(beta[c]) + 1e-9f);
    int max_u = 2 * L - 1;
    int base_t = t0 - HALO_L;

    for (int j = tid; j < YA_TILE; j += BT) {
        int u = 2 * t0 - 5 + j;
        if (u < 0) u = 0;
        if (u > max_u) u = max_u;
        int tu = u >> 1;
        int odd = u & 1;
        float up = 0.0f;
        if (!odd) {
            #pragma unroll
            for (int r = 0; r < 6; ++r) {
                int idx = tu + 2 - r;
                if (idx < 0) idx = 0;
                if (idx >= L) idx = L - 1;
                up += s_x[idx - base_t] * s_up[2 * r + 1];
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 6; ++r) {
                int idx = tu + 3 - r;
                if (idx < 0) idx = 0;
                if (idx >= L) idx = L - 1;
                up += s_x[idx - base_t] * s_up[2 * r];
            }
        }
        up *= 2.0f;
        float sn = sinf(a * up);
        s_ya[j] = up + (sn * sn) * b_inv;
    }
    __syncthreads();

    int t = t0 + tid;
    if (t < L) {
        float acc = 0.0f;
        int base_j = 2 * tid;
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            acc += s_ya[base_j + k] * s_dn[k];
        }
        out[(size_t)cs * L + t] = acc;
    }
}

} // extern "C"
