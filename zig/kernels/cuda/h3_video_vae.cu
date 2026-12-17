// Native CUDA kernels for MiniMax-H3 ViT3D Video VAE Decoder (FP16 Tensor Core FA2 D=64 + 3D RoPE).
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t pack_h2(half a, half b) {
    __half2 h2 = __halves2half2(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t pack_f2_h2(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

} // namespace

extern "C" {

__global__ void tf_h3_vvae_pack_tiles_f16(
    const float* __restrict__ z,
    const float* __restrict__ mean,
    const float* __restrict__ std_v,
    const int* __restrict__ tile_yx,
    half* __restrict__ out,
    int B,
    int T_tot,
    int H_lat,
    int W_lat,
    int t0,
    int T_tile,
    int H_tile,
    int W_tile) {
    int num_patches = T_tile * H_tile * W_tile;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B * num_patches) return;
    int b = row / num_patches;
    int p = row - b * num_patches;
    int t_local = p / (H_tile * W_tile);
    int rem = p - t_local * (H_tile * W_tile);
    int h_local = rem / W_tile;
    int w_local = rem - h_local * W_tile;
    int t = t0 + t_local;
    if (t >= T_tot) t = T_tot - 1;
    int h = tile_yx[b * 2 + 0] + h_local;
    int w = tile_yx[b * 2 + 1] + w_local;
    size_t hw = (size_t)H_lat * W_lat;
    size_t thw = (size_t)T_tot * hw;
    size_t pos = (size_t)t * hw + (size_t)h * W_lat + w;
    half* dst = out + (size_t)row * 24;
    for (int c = 0; c < 24; ++c) {
        float v = z[(size_t)c * thw + pos];
        if (mean) v = v * std_v[c] + mean[c];
        dst[c] = __float2half_rn(v);
    }
}

__global__ void tf_h3_vvae_add_bias_f16(
    half* __restrict__ x,
    const half* __restrict__ bias,
    int rows,
    int D) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= D || row >= rows) return;
    size_t idx = (size_t)row * D + col;
    x[idx] = __float2half_rn(__half2float(x[idx]) + __half2float(bias[col]));
}

__global__ void tf_h3_vvae_append_suffix_f16(
    const half* __restrict__ x_emb,
    const half* __restrict__ bias,
    const half* __restrict__ reg_tokens,
    half* __restrict__ out,
    int B,
    int num_patches,
    int D) {
    int S = num_patches + 5;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (col >= D || row >= B * S) return;
    int b = row / S;
    int s = row - b * S;
    half v;
    if (s < num_patches) {
        float x = __half2float(x_emb[((size_t)b * num_patches + s) * D + col]);
        v = __float2half_rn(x + __half2float(bias[col]));
    } else if (s < num_patches + 4) {
        v = reg_tokens[(size_t)(s - num_patches) * D + col];
    } else {
        v = __float2half_rn(0.0f);
    }
    out[(size_t)row * D + col] = v;
}

// Vectorized half2 RMSNorm f16 -> f16 (D=2048, 256 threads, 4 half2 per thread).
__global__ void tf_h3_vvae_rmsnorm_f16(
    const half* __restrict__ x,
    const half* __restrict__ w,
    half* __restrict__ out,
    int rows,
    int D,
    float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int D2 = D >> 1;
    const __half2* xr = reinterpret_cast<const __half2*>(x + (size_t)row * D);
    const __half2* wr = reinterpret_cast<const __half2*>(w);
    __half2* yr = reinterpret_cast<__half2*>(out + (size_t)row * D);
    float sum = 0.0f;
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __half22float2(xr[i]);
        sum += f.x * f.x + f.y * f.y;
    }
    sum = warp_sum(sum);
    __shared__ float s_warp[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_warp[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = s_warp[0];
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __half22float2(xr[i]);
        float2 wf = __half22float2(wr[i]);
        yr[i] = __floats2half2_rn(f.x * inv * wf.x, f.y * inv * wf.y);
    }
}

// Fused QKV bias + unpack [B, S, H, 3, 64] -> Q/K/V [B*H, S, 64] + non-affine QK RMSNorm + partial split-half 3D R...
__global__ void tf_h3_vvae_qkv_norm_rope_f16(
    const half* __restrict__ qkv,
    const half* __restrict__ bias,
    const float* __restrict__ rope_cs,
    half* __restrict__ q_out,
    half* __restrict__ k_out,
    half* __restrict__ v_out,
    int B,
    int S,
    int H,
    float eps) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= B * S * H) return;

    int h = warp_global % H;
    int bs = warp_global / H;
    int b = bs / S;
    int s = bs - b * S;

    size_t in_base = ((size_t)bs * H + h) * 192;
    size_t b_base = (size_t)h * 192;
    size_t out_base = (((size_t)b * H + h) * S + s) * 64;

    int i0 = lane;
    int i1 = lane + 32;

    float q0 = __half2float(qkv[in_base + i0]) + __half2float(bias[b_base + i0]);
    float q1 = __half2float(qkv[in_base + i1]) + __half2float(bias[b_base + i1]);
    float q_inv = rsqrtf(warp_sum(q0 * q0 + q1 * q1) * (1.0f / 64.0f) + eps);
    q0 *= q_inv;
    q1 *= q_inv;

    float k0 = __half2float(qkv[in_base + 64 + i0]) + __half2float(bias[b_base + 64 + i0]);
    float k1 = __half2float(qkv[in_base + 64 + i1]) + __half2float(bias[b_base + 64 + i1]);
    float k_inv = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.0f / 64.0f) + eps);
    k0 *= k_inv;
    k1 *= k_inv;

    float v0 = __half2float(qkv[in_base + 128 + i0]) + __half2float(bias[b_base + 128 + i0]);
    float v1 = __half2float(qkv[in_base + 128 + i1]) + __half2float(bias[b_base + 128 + i1]);
    v_out[out_base + i0] = __float2half_rn(v0);
    v_out[out_base + i1] = __float2half_rn(v1);

    __shared__ float s_qk[8][2][64];
    int wid = threadIdx.x >> 5;
    s_qk[wid][0][i0] = q0;
    s_qk[wid][0][i1] = q1;
    s_qk[wid][1][i0] = k0;
    s_qk[wid][1][i1] = k1;
    __syncwarp();

    const float* cs = rope_cs + (size_t)s * 48;
    if (lane < 24) {
        float c = cs[lane * 2 + 0];
        float sn = cs[lane * 2 + 1];
        float qa = s_qk[wid][0][lane];
        float qb = s_qk[wid][0][lane + 24];
        q_out[out_base + lane] = __float2half_rn(c * qa - sn * qb);
        q_out[out_base + lane + 24] = __float2half_rn(sn * qa + c * qb);
        float ka = s_qk[wid][1][lane];
        float kb = s_qk[wid][1][lane + 24];
        k_out[out_base + lane] = __float2half_rn(c * ka - sn * kb);
        k_out[out_base + lane + 24] = __float2half_rn(sn * ka + c * kb);
    } else {
        int u0 = 48 + (lane - 24) * 2;
        q_out[out_base + u0] = __float2half_rn(s_qk[wid][0][u0]);
        q_out[out_base + u0 + 1] = __float2half_rn(s_qk[wid][0][u0 + 1]);
        k_out[out_base + u0] = __float2half_rn(s_qk[wid][1][u0]);
        k_out[out_base + u0 + 1] = __float2half_rn(s_qk[wid][1][u0 + 1]);
    }
}

// High-throughput FP16 Tensor Core FlashAttention-2 for D=64:
__global__ void tf_h3_vvae_fa2_d64_f16(
    const half* __restrict__ Q,
    const half* __restrict__ K,
    const half* __restrict__ V,
    half* __restrict__ O,
    int B,
    int H,
    int S,
    float scale) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int D = 64;
    constexpr int STR = D + 8;

    __shared__ __align__(16) half sK[BN * STR];
    __shared__ __align__(16) half sV[BN * STR];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int q_tile = blockIdx.x * BM;
    int bh = blockIdx.y;
    if (bh >= B * H || q_tile >= S) return;
    int b = bh / H;
    int h = bh - b * H;

    const half* Qh = Q + (size_t)bh * S * D;
    const half* Kh = K + (size_t)bh * S * D;
    const half* Vh = V + (size_t)bh * S * D;

    // Load Q directly into registers: 4 kt-tiles x 4 uint32 = 16 regs per thread!
    uint32_t q_reg[4][4];
    int qr0 = q_tile + wid * 16 + g;
    int qr1 = qr0 + 8;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = kt * 16;
        if (qr0 < S) {
            q_reg[kt][0] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)qr0 * D + kc + t * 2);
            q_reg[kt][2] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)qr0 * D + kc + 8 + t * 2);
        } else {
            q_reg[kt][0] = 0;
            q_reg[kt][2] = 0;
        }
        if (qr1 < S) {
            q_reg[kt][1] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)qr1 * D + kc + t * 2);
            q_reg[kt][3] = *reinterpret_cast<const uint32_t*>(Qh + (size_t)qr1 * D + kc + 8 + t * 2);
        } else {
            q_reg[kt][1] = 0;
            q_reg[kt][3] = 0;
        }
    }

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;
    float o[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;

    // 256 threads load 64x64 halfs = 512 uint4s (2 uint4s per thread!)
    int l_row0 = tid >> 3;           // 0..31
    int l_col = (tid & 7) << 3;      // 0, 8, 16, ..., 56
    const uint4 zero4 = make_uint4(0, 0, 0, 0);

    for (int kv = 0; kv < S; kv += BN) {
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int r = l_row0 + step * 32;
            int kr = kv + r;
            uint4 kv4 = (kr < S) ? *reinterpret_cast<const uint4*>(Kh + (size_t)kr * D + l_col) : zero4;
            uint4 vv4 = (kr < S) ? *reinterpret_cast<const uint4*>(Vh + (size_t)kr * D + l_col) : zero4;
            *reinterpret_cast<uint4*>(sK + r * STR + l_col) = kv4;
            *reinterpret_cast<uint4*>(sV + r * STR + l_col) = vv4;
        }
        __syncthreads();

        float sc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
            int kr0 = nt * 8 + g;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int kc = kt * 16;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK + kr0 * STR + kc + t * 2);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK + kr0 * STR + kc + 8 + t * 2);
                mma_m16n8k16_f16(sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                                 q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
            }
            int c0 = kv + nt * 8 + t * 2;
            int c1 = c0 + 1;
            sc[nt][0] = (c0 < S) ? sc[nt][0] * scale : -1e30f;
            sc[nt][1] = (c1 < S) ? sc[nt][1] * scale : -1e30f;
            sc[nt][2] = (c0 < S) ? sc[nt][2] * scale : -1e30f;
            sc[nt][3] = (c1 < S) ? sc[nt][3] * scale : -1e30f;
        }

        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
            rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        float nm0 = fmaxf(m0, rm0);
        float nm1 = fmaxf(m1, rm1);
        float alpha0 = expf(m0 - nm0);
        float alpha1 = expf(m1 - nm1);

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o[dt][0] *= alpha0;
            o[dt][1] *= alpha0;
            o[dt][2] *= alpha1;
            o[dt][3] *= alpha1;
        }

        // Pack P directly into m16n8k16 A-fragments in registers (ZERO sP shared memory!)
        uint32_t p_reg[4][4];
        float rl0 = 0.0f, rl1 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int n0 = kt * 2;
            int n1 = n0 + 1;
            float p00 = expf(sc[n0][0] - nm0), p01 = expf(sc[n0][1] - nm0);
            float p02 = expf(sc[n0][2] - nm1), p03 = expf(sc[n0][3] - nm1);
            float p10 = expf(sc[n1][0] - nm0), p11 = expf(sc[n1][1] - nm0);
            float p12 = expf(sc[n1][2] - nm1), p13 = expf(sc[n1][3] - nm1);
            rl0 += p00 + p01 + p10 + p11;
            rl1 += p02 + p03 + p12 + p13;
            p_reg[kt][0] = pack_f2_h2(p00, p01);
            p_reg[kt][1] = pack_f2_h2(p02, p03);
            p_reg[kt][2] = pack_f2_h2(p10, p11);
            p_reg[kt][3] = pack_f2_h2(p12, p13);
        }
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        l0 = l0 * alpha0 + rl0;
        l1 = l1 * alpha1 + rl1;
        m0 = nm0;
        m1 = nm1;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 8 + g;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int kc = kt * 16;
                uint32_t b0 = pack_h2(sV[(kc + t * 2) * STR + d_col], sV[(kc + t * 2 + 1) * STR + d_col]);
                uint32_t b1 = pack_h2(sV[(kc + 8 + t * 2) * STR + d_col], sV[(kc + 8 + t * 2 + 1) * STR + d_col]);
                mma_m16n8k16_f16(o[dt][0], o[dt][1], o[dt][2], o[dt][3],
                                 p_reg[kt][0], p_reg[kt][1], p_reg[kt][2], p_reg[kt][3], b0, b1);
            }
        }
        __syncthreads();
    }

    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    size_t hd = (size_t)H * D;
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        int c0 = dt * 8 + t * 2;
        if (qr0 < S) {
            float v0 = o[dt][0] * inv0, v1 = o[dt][1] * inv0;
            if (isnan(v0)) v0 = 0.0f;
            if (isnan(v1)) v1 = 0.0f;
            *reinterpret_cast<__half2*>(O + ((size_t)b * S + qr0) * hd + (size_t)h * D + c0) = __floats2half2_rn(v0, v1);
        }
        if (qr1 < S) {
            float v2 = o[dt][2] * inv1, v3 = o[dt][3] * inv1;
            if (isnan(v2)) v2 = 0.0f;
            if (isnan(v3)) v3 = 0.0f;
            *reinterpret_cast<__half2*>(O + ((size_t)b * S + qr1) * hd + (size_t)h * D + c0) = __floats2half2_rn(v2, v3);
        }
    }
}

// Vectorized half2 fused residual epilogue + optional next RMSNorm.
__global__ void tf_h3_vvae_res_scale_rmsnorm_f16(
    half* __restrict__ x,
    const half* __restrict__ y,
    const half* __restrict__ bias,
    const half* __restrict__ scale,
    const half* __restrict__ next_norm_w,
    half* __restrict__ norm_out,
    int rows,
    int D,
    float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int D2 = D >> 1;
    __half2* xr = reinterpret_cast<__half2*>(x + (size_t)row * D);
    const __half2* yr = reinterpret_cast<const __half2*>(y + (size_t)row * D);
    const __half2* br = reinterpret_cast<const __half2*>(bias);
    const __half2* sr = reinterpret_cast<const __half2*>(scale);

    float sum = 0.0f;
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 xv = __half22float2(xr[i]);
        float2 yv = __half22float2(yr[i]);
        float2 bv = __half22float2(br[i]);
        float2 sv = __half22float2(sr[i]);
        float o0 = xv.x + sv.x * (yv.x + bv.x);
        float o1 = xv.y + sv.y * (yv.y + bv.y);
        xr[i] = __floats2half2_rn(o0, o1);
        sum += o0 * o0 + o1 * o1;
    }
    if (!next_norm_w) return;
    sum = warp_sum(sum);
    __shared__ float s_warp[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) s_warp[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_warp[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = s_warp[0];
    const __half2* nw = reinterpret_cast<const __half2*>(next_norm_w);
    __half2* nr = reinterpret_cast<__half2*>(norm_out + (size_t)row * D);
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 xv = __half22float2(xr[i]);
        float2 wf = __half22float2(nw[i]);
        nr[i] = __floats2half2_rn(xv.x * inv * wf.x, xv.y * inv * wf.y);
    }
}

// Vectorized half2 fused bias + SwiGLU: w1 [rows, 2*F] + bias [2*F] -> out [rows, F].
__global__ void tf_h3_vvae_bias_swiglu_f16(
    const half* __restrict__ w1,
    const half* __restrict__ bias,
    half* __restrict__ out,
    int rows,
    int F) {
    int F2 = F >> 1;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (c >= F2 || r >= rows) return;
    const __half2* row_in = reinterpret_cast<const __half2*>(w1 + (size_t)r * (2 * F));
    const __half2* b2 = reinterpret_cast<const __half2*>(bias);
    __half2* row_out = reinterpret_cast<__half2*>(out + (size_t)r * F);
    float2 g = __half22float2(row_in[c]);
    float2 gb = __half22float2(b2[c]);
    float2 u = __half22float2(row_in[c + F2]);
    float2 ub = __half22float2(b2[c + F2]);
    float g0 = g.x + gb.x, g1 = g.y + gb.y;
    float u0 = u.x + ub.x, u1 = u.y + ub.y;
    float o0 = (g0 / (1.0f + expf(-g0))) * u0;
    float o1 = (g1 / (1.0f + expf(-g1))) * u1;
    row_out[c] = __floats2half2_rn(o0, o1);
}

__global__ void tf_h3_vvae_layernorm_patches_f16(
    const half* __restrict__ h,
    const half* __restrict__ w,
    const half* __restrict__ b,
    half* __restrict__ out,
    int B,
    int S,
    int num_patches,
    int D,
    float eps) {
    int out_row = blockIdx.x;
    if (out_row >= B * num_patches) return;
    int batch = out_row / num_patches;
    int p = out_row - batch * num_patches;
    int tid = threadIdx.x;
    int D2 = D >> 1;
    const __half2* xr = reinterpret_cast<const __half2*>(h + ((size_t)batch * S + p) * D);
    const __half2* wr = reinterpret_cast<const __half2*>(w);
    const __half2* br = reinterpret_cast<const __half2*>(b);
    __half2* yr = reinterpret_cast<__half2*>(out + (size_t)out_row * D);

    float s1 = 0.0f, s2 = 0.0f;
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __half22float2(xr[i]);
        s1 += f.x + f.y;
        s2 += f.x * f.x + f.y * f.y;
    }
    s1 = warp_sum(s1);
    s2 = warp_sum(s2);
    __shared__ float sw1[8], sw2[8];
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { sw1[wid] = s1; sw2[wid] = s2; }
    __syncthreads();
    if (wid == 0) {
        float t1 = (lane < (blockDim.x >> 5)) ? sw1[lane] : 0.0f;
        float t2 = (lane < (blockDim.x >> 5)) ? sw2[lane] : 0.0f;
        t1 = warp_sum(t1);
        t2 = warp_sum(t2);
        if (lane == 0) {
            float mean = t1 / (float)D;
            float var = fmaxf(t2 / (float)D - mean * mean, 0.0f);
            sw1[0] = mean;
            sw2[0] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    float mean = sw1[0], inv = sw2[0];
    for (int i = tid; i < D2; i += blockDim.x) {
        float2 f = __half22float2(xr[i]);
        float2 wf = __half22float2(wr[i]);
        float2 bf = __half22float2(br[i]);
        yr[i] = __floats2half2_rn((f.x - mean) * inv * wf.x + bf.x, (f.y - mean) * inv * wf.y + bf.y);
    }
}

__global__ void tf_h3_vvae_unpatchify_f32(
    const half* __restrict__ proj,
    const half* __restrict__ bias,
    float* __restrict__ out,
    int B,
    int T_tile,
    int H_tile,
    int W_tile) {
    int F_out = T_tile * 4;
    int H_out = H_tile * 16;
    int W_out = W_tile * 16;
    size_t total = (size_t)B * 3 * F_out * H_out * W_out;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int x = (int)(idx % W_out);
    size_t rem = idx / W_out;
    int y = (int)(rem % H_out);
    rem /= H_out;
    int f = (int)(rem % F_out);
    rem /= F_out;
    int c = (int)(rem % 3);
    int b = (int)(rem / 3);

    int pt = f >> 2, ft = f & 3;
    int ph = y >> 4, fy = y & 15;
    int pw = x >> 4, fx = x & 15;
    int patch_idx = ((b * T_tile + pt) * H_tile + ph) * W_tile + pw;
    int chan_idx = (((c * 4 + ft) * 16 + fy) * 16) + fx;
    out[idx] = __half2float(proj[(size_t)patch_idx * 3072 + chan_idx]) + __half2float(bias[chan_idx]);
}

} // extern "C"
