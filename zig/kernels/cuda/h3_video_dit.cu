// Native CUDA kernels for MiniMax-H3 50-layer Video+Audio DiT (BF16 Lossless & NVFP4/MXFP8 glue).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void atomic_max_f32(uint32_t* addr, float val) {
    if (val > 0.0f) atomicMax(addr, __float_as_uint(val));
}

} // namespace

extern "C" {

// Vectorized bf162 RMSNorm: x [rows, D] -> out [rows, D] (D=5376, 256 threads/row).
__global__ void tf_h3v_rmsnorm_bf16(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16* __restrict__ out,
    int rows,
    int D,
    float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int D2 = D >> 1;
    const bf162* xr = reinterpret_cast<const bf162*>(x + (size_t)row * D);
    const bf162* wr = reinterpret_cast<const bf162*>(w);
    bf162* yr = reinterpret_cast<bf162*>(out + (size_t)row * D);

    float sum = 0.0f;
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        sum += f.x * f.x + f.y * f.y;
    }
    sum = warp_sum(sum);
    __shared__ float sw[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sw[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sw[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sw[0];
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        float2 wf = __bfloat1622float2(wr[i]);
        yr[i] = __floats2bfloat162_rn(f.x * inv * wf.x, f.y * inv * wf.y);
    }
}

// Per-token modulated RMSNorm:
__global__ void tf_h3v_mod_rmsnorm_bf16(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    const bf16* __restrict__ mod_table,
    const uint16_t* __restrict__ mod_idx,
    bf16* __restrict__ out,
    uint32_t* __restrict__ amax_u32,
    int rows,
    int D,
    int slot_shift,
    int slot_scale,
    float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int D2 = D >> 1;
    int mrow = (int)mod_idx[row];

    const bf162* xr = reinterpret_cast<const bf162*>(x + (size_t)row * D);
    const bf162* wr = reinterpret_cast<const bf162*>(w);
    const bf162* sh = reinterpret_cast<const bf162*>(mod_table + ((size_t)mrow * 6 + slot_shift) * D);
    const bf162* sc = reinterpret_cast<const bf162*>(mod_table + ((size_t)mrow * 6 + slot_scale) * D);
    bf162* yr = reinterpret_cast<bf162*>(out + (size_t)row * D);

    float sum = 0.0f;
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        sum += f.x * f.x + f.y * f.y;
    }
    sum = warp_sum(sum);
    __shared__ float sw[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sw[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sw[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sw[0];

    float vmax = 0.0f;
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        float2 wf = __bfloat1622float2(wr[i]);
        float2 sf = __bfloat1622float2(sc[i]);
        float2 hf = __bfloat1622float2(sh[i]);
        // Match PyTorch: bf16(rmsnorm) * (1 + scale) + shift
        float n0 = __bfloat162float(__float2bfloat16_rn(f.x * inv * wf.x));
        float n1 = __bfloat162float(__float2bfloat16_rn(f.y * inv * wf.y));
        float o0 = n0 * (1.0f + sf.x) + hf.x;
        float o1 = n1 * (1.0f + sf.y) + hf.y;
        bf162 b2 = __floats2bfloat162_rn(o0, o1);
        yr[i] = b2;
        if (amax_u32) {
            float2 bf = __bfloat1622float2(b2);
            vmax = fmaxf(vmax, fmaxf(fabsf(bf.x), fabsf(bf.y)));
        }
    }
    if (amax_u32) {
        vmax = warp_max(vmax);
        if (lane == 0) sw[wid] = vmax;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
            m = warp_max(m);
            if (lane == 0) atomic_max_f32(amax_u32, m);
        }
    }
}

// Fused gated residual add + optional next modulated RMSNorm (saves a full read+write of x [S, 5376]):
__global__ void tf_h3v_gate_add_mod_rmsnorm_bf16(
    bf16* __restrict__ x,
    const bf16* __restrict__ y,
    const bf16* __restrict__ mod_cur,
    const bf16* __restrict__ mod_next,
    const uint16_t* __restrict__ mod_idx,
    const bf16* __restrict__ next_w,
    bf16* __restrict__ out,
    uint32_t* __restrict__ amax_u32,
    int rows,
    int D,
    int slot_gate,
    int next_slot_shift,
    int next_slot_scale,
    float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int D2 = D >> 1;
    int mrow = (int)mod_idx[row];

    bf162* xr = reinterpret_cast<bf162*>(x + (size_t)row * D);
    const bf162* yr = reinterpret_cast<const bf162*>(y + (size_t)row * D);
    const bf162* gr = reinterpret_cast<const bf162*>(mod_cur + ((size_t)mrow * 6 + slot_gate) * D);

    float sum = 0.0f;
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 xv = __bfloat1622float2(xr[i]);
        float2 yv = __bfloat1622float2(yr[i]);
        float2 gv = __bfloat1622float2(gr[i]);
        bf162 nx = __floats2bfloat162_rn(xv.x + yv.x * gv.x, xv.y + yv.y * gv.y);
        xr[i] = nx;
        if (next_w) {
            float2 nf = __bfloat1622float2(nx);
            sum += nf.x * nf.x + nf.y * nf.y;
        }
    }
    if (!next_w) return;

    sum = warp_sum(sum);
    __shared__ float sw[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sw[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sw[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sw[0];

    const bf162* wr = reinterpret_cast<const bf162*>(next_w);
    const bf162* sh = reinterpret_cast<const bf162*>(mod_next + ((size_t)mrow * 6 + next_slot_shift) * D);
    const bf162* sc = reinterpret_cast<const bf162*>(mod_next + ((size_t)mrow * 6 + next_slot_scale) * D);
    bf162* orow = reinterpret_cast<bf162*>(out + (size_t)row * D);

    float vmax = 0.0f;
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        float2 wf = __bfloat1622float2(wr[i]);
        float2 sf = __bfloat1622float2(sc[i]);
        float2 hf = __bfloat1622float2(sh[i]);
        float n0 = __bfloat162float(__float2bfloat16_rn(f.x * inv * wf.x));
        float n1 = __bfloat162float(__float2bfloat16_rn(f.y * inv * wf.y));
        bf162 b2 = __floats2bfloat162_rn(n0 * (1.0f + sf.x) + hf.x, n1 * (1.0f + sf.y) + hf.y);
        orow[i] = b2;
        if (amax_u32) {
            float2 bf = __bfloat1622float2(b2);
            vmax = fmaxf(vmax, fmaxf(fabsf(bf.x), fabsf(bf.y)));
        }
    }
    if (amax_u32) {
        vmax = warp_max(vmax);
        if (lane == 0) sw[wid] = vmax;
        __syncthreads();
        if (wid == 0) {
            float m = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
            m = warp_max(m);
            if (lane == 0) atomic_max_f32(amax_u32, m);
        }
    }
}

// QKV unpack [S, 3, H=56, D=128] -> Q, K, V [S, H=56, D=128] + affine QK RMSNorm + optional split-half 3D RoPE (ro...
__global__ void tf_h3v_qkv_norm_rope_bf16(
    const bf16* __restrict__ qkv,
    const bf16* __restrict__ q_norm_w,
    const bf16* __restrict__ k_norm_w,
    const float* __restrict__ rope_cs, // [S, 48, 2] (cos, sin) or nullptr (for TokenRefiner)
    const int* __restrict__ dst_row_map,
    bf16* __restrict__ q_out,
    bf16* __restrict__ k_out,
    bf16* __restrict__ v_out,
    int S,
    int H,
    float eps) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= S * H) return;

    int s = warp_global / H;
    int h = warp_global - s * H;
    int inner = H * 128;
    const bf16* row_in = qkv + (size_t)s * (3 * inner);
    const bf16* q_in = row_in + (size_t)h * 128;
    const bf16* k_in = row_in + inner + (size_t)h * 128;
    const bf16* v_in = row_in + 2 * inner + (size_t)h * 128;
    int dst_s = dst_row_map ? dst_row_map[s] : s;
    size_t out_off = ((size_t)dst_s * H + h) * 128;

    float qv[4], kv[4];
    float qss = 0.0f, kss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        float qx = __bfloat162float(q_in[d]);
        float kx = __bfloat162float(k_in[d]);
        qv[k] = qx;
        kv[k] = kx;
        qss += qx * qx;
        kss += kx * kx;
        v_out[out_off + d] = v_in[d];
    }
    float q_inv = rsqrtf(warp_sum(qss) * (1.0f / 128.0f) + eps);
    float k_inv = rsqrtf(warp_sum(kss) * (1.0f / 128.0f) + eps);

    if (!rope_cs) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int d = lane + k * 32;
            q_out[out_off + d] = __float2bfloat16_rn(qv[k] * q_inv * __bfloat162float(q_norm_w[d]));
            k_out[out_off + d] = __float2bfloat16_rn(kv[k] * k_inv * __bfloat162float(k_norm_w[d]));
        }
        return;
    }

    __shared__ float s_qk[8][2][128];
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = lane + k * 32;
        s_qk[wid][0][d] = qv[k] * q_inv * __bfloat162float(q_norm_w[d]);
        s_qk[wid][1][d] = kv[k] * k_inv * __bfloat162float(k_norm_w[d]);
    }
    __syncwarp();

    const float* cs = rope_cs + (size_t)s * 96;
    // Rotate 48 pairs: lane 0..31 handles pairs 0..31; lane 0..15 handles pairs 32..47; lane 16..31 handles untouc...
    {
        int p = lane;
        float c = cs[p * 2 + 0], sn = cs[p * 2 + 1];
        float qa = s_qk[wid][0][p], qb = s_qk[wid][0][p + 48];
        q_out[out_off + p] = __float2bfloat16_rn(c * qa - sn * qb);
        q_out[out_off + p + 48] = __float2bfloat16_rn(sn * qa + c * qb);
        float ka = s_qk[wid][1][p], kb = s_qk[wid][1][p + 48];
        k_out[out_off + p] = __float2bfloat16_rn(c * ka - sn * kb);
        k_out[out_off + p + 48] = __float2bfloat16_rn(sn * ka + c * kb);
    }
    if (lane < 16) {
        int p = 32 + lane;
        float c = cs[p * 2 + 0], sn = cs[p * 2 + 1];
        float qa = s_qk[wid][0][p], qb = s_qk[wid][0][p + 48];
        q_out[out_off + p] = __float2bfloat16_rn(c * qa - sn * qb);
        q_out[out_off + p + 48] = __float2bfloat16_rn(sn * qa + c * qb);
        float ka = s_qk[wid][1][p], kb = s_qk[wid][1][p + 48];
        k_out[out_off + p] = __float2bfloat16_rn(c * ka - sn * kb);
        k_out[out_off + p + 48] = __float2bfloat16_rn(sn * ka + c * kb);
    } else {
        int u0 = 96 + (lane - 16) * 2;
        q_out[out_off + u0] = __float2bfloat16_rn(s_qk[wid][0][u0]);
        q_out[out_off + u0 + 1] = __float2bfloat16_rn(s_qk[wid][0][u0 + 1]);
        k_out[out_off + u0] = __float2bfloat16_rn(s_qk[wid][1][u0]);
        k_out[out_off + u0 + 1] = __float2bfloat16_rn(s_qk[wid][1][u0 + 1]);
    }
}

// FinalLayer norm + modulation -> FP32 output [seg_len, D] for FP32 video_out / audio_out heads.
__global__ void tf_h3v_final_mod_norm_f32(
    const bf16* __restrict__ x,
    const bf16* __restrict__ norm_w,
    const bf16* __restrict__ shift,
    const bf16* __restrict__ scale,
    float* __restrict__ out_f32,
    int rows,
    int D,
    float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int D2 = D >> 1;
    const bf162* xr = reinterpret_cast<const bf162*>(x + (size_t)row * D);
    const bf162* wr = reinterpret_cast<const bf162*>(norm_w);
    const bf162* sh = reinterpret_cast<const bf162*>(shift);
    const bf162* sc = reinterpret_cast<const bf162*>(scale);
    float2* yr = reinterpret_cast<float2*>(out_f32 + (size_t)row * D);

    float sum = 0.0f;
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        sum += f.x * f.x + f.y * f.y;
    }
    sum = warp_sum(sum);
    __shared__ float sw[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) sw[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sw[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = sw[0];
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __bfloat1622float2(xr[i]);
        float2 wf = __bfloat1622float2(wr[i]);
        float2 sf = __bfloat1622float2(sc[i]);
        float2 hf = __bfloat1622float2(sh[i]);
        float n0 = __bfloat162float(__float2bfloat16_rn(f.x * inv * wf.x));
        float n1 = __bfloat162float(__float2bfloat16_rn(f.y * inv * wf.y));
        float o0 = __bfloat162float(__float2bfloat16_rn(n0 * (1.0f + sf.x) + hf.x));
        float o1 = __bfloat162float(__float2bfloat16_rn(n1 * (1.0f + sf.y) + hf.y));
        yr[i] = make_float2(o0, o1);
    }
}

// Add bias [D] to [rows, D] bf16 in place.
__global__ void tf_h3v_add_bias_bf16(bf16* __restrict__ x, const bf16* __restrict__ b, int rows, int D) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= D || row >= rows) return;
    size_t idx = (size_t)row * D + col;
    x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(b[col]));
}

// Add bias [D] to [rows, D] f32 and optionally cast to bf16 out (if out_bf16 != nullptr) or write f32 in place.
__global__ void tf_h3v_add_bias_f32_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ b,
    bf16* __restrict__ out_bf16,
    int rows,
    int D) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= D || row >= rows) return;
    size_t idx = (size_t)row * D + col;
    out_bf16[idx] = __float2bfloat16_rn(x[idx] + b[col]);
}

// Add bias [D] to [rows, D] f32 in place.
__global__ void tf_h3v_add_bias_f32(float* __restrict__ x, const float* __restrict__ b, int rows, int D) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= D || row >= rows) return;
    size_t idx = (size_t)row * D + col;
    x[idx] = x[idx] + b[col];
}

// Patchify video latent [24, T, H, W] f32 -> [T * (H/2) * (W/2), 96] f32 (patch 1x2x2: c, ph, pw).
__global__ void tf_h3v_patchify_video_f32(
    const float* __restrict__ vid,
    float* __restrict__ rows_out,
    int T,
    int H,
    int W) {
    int hp = H >> 1, wp = W >> 1;
    int n_rows = T * hp * wp;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * 96) return;
    int r = idx / 96;
    int k = idx - r * 96;
    int t = r / (hp * wp);
    int rem = r - t * (hp * wp);
    int h = rem / wp;
    int w = rem - h * wp;
    int c = k >> 2;
    int py = (k >> 1) & 1;
    int px = k & 1;
    size_t src = (((size_t)c * T + t) * H + (h * 2 + py)) * W + (w * 2 + px);
    rows_out[idx] = vid[src];
}

// Unpatchify + negate video velocity [T * (H/2) * (W/2), 96] (+ bias [96]) -> [24, T, H, W] f32 (-v).
__global__ void tf_h3v_unpatchify_neg_video_f32(
    const float* __restrict__ rows_in,
    const float* __restrict__ bias,
    float* __restrict__ vid_out,
    int T,
    int H,
    int W) {
    int hp = H >> 1, wp = W >> 1;
    int n_rows = T * hp * wp;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_rows * 96) return;
    int r = idx / 96;
    int k = idx - r * 96;
    int t = r / (hp * wp);
    int rem = r - t * (hp * wp);
    int h = rem / wp;
    int w = rem - h * wp;
    int c = k >> 2;
    int py = (k >> 1) & 1;
    int px = k & 1;
    size_t dst = (((size_t)c * T + t) * H + (h * 2 + py)) * W + (w * 2 + px);
    vid_out[dst] = -(rows_in[idx] + bias[k]);
}

// Pack audio latent [32, 2, T] f32 -> [2*T, 32] f32 (channel-major: ch0 t0..T-1, ch1 t0..T-1).
__global__ void tf_h3v_pack_audio_f32(const float* __restrict__ aud, float* __restrict__ rows_out, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * T * 32) return;
    int r = idx >> 5;
    int c = idx & 31;
    int s = r / T;
    int t = r - s * T;
    rows_out[idx] = aud[((size_t)c * 2 + s) * T + t];
}

// Unpack + negate audio velocity [2*T, 32] (+ bias [32]) -> [32, 2, T] f32 (-a).
__global__ void tf_h3v_unpack_neg_audio_f32(
    const float* __restrict__ rows_in,
    const float* __restrict__ bias,
    float* __restrict__ aud_out,
    int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * T * 32) return;
    int r = idx >> 5;
    int c = idx & 31;
    int s = r / T;
    int t = r - s * T;
    aud_out[((size_t)c * 2 + s) * T + t] = -(rows_in[idx] + bias[c]);
}

// Residual add in-place for TokenRefiner: x[i] += y[i].
__global__ void tf_h3v_residual_add_bf16(bf16* __restrict__ x, const bf16* __restrict__ y, int64_t count) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (count >> 1)) return;
    bf162* x2 = reinterpret_cast<bf162*>(x);
    const bf162* y2 = reinterpret_cast<const bf162*>(y);
    float2 a = __bfloat1622float2(x2[i]);
    float2 b = __bfloat1622float2(y2[i]);
    x2[i] = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
}


// Per-tensor BF16 -> FP8 E4M3 quantization using precomputed amax_u32 (writes scale = amax / 448.0).
__global__ void tf_h3v_quant_fp8_e4m3(
    const bf16* __restrict__ x,
    const uint32_t* __restrict__ amax_u32,
    uint8_t* __restrict__ q_out,
    float* __restrict__ scale_out,
    int64_t count) {
    float amax = __uint_as_float(*amax_u32);
    float sc = fmaxf(amax, 1.0e-6f) * (1.0f / 448.0f);
    float inv = 1.0f / sc;
    if (blockIdx.x == 0 && threadIdx.x == 0) *scale_out = sc;
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t n2 = count >> 1;
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(x);
    uint16_t* qp = reinterpret_cast<uint16_t*>(q_out);
    for (int64_t idx = i; idx < n2; idx += (int64_t)gridDim.x * blockDim.x) {
        float2 f = __bfloat1622float2(xp[idx]);
        qp[idx] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f.x * inv, f.y * inv), __NV_SATFINITE, __NV_E4M3));
    }
}

} // extern "C"
