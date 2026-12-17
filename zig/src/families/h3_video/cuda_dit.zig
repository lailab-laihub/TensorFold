//! Native CUDA MiniMax-H3 50-layer Video+Audio DiT (Arm 1 Lossless BF16 + Arm 2 NVFP4+MXFP8 + Arm 3 FastH3 NVFP4).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lt = cuda.cublaslt;
const fp4 = @import("cuda_nvfp4.zig");
const dw = @import("cuda_dit_weights.zig");
pub const vsa = @import("cuda_dit_vsa.zig");

const H = dw.hidden;
const L = dw.num_layers;
const HEADS = dw.num_heads;
const D = dw.head_dim;
const INNER = dw.inner_dim;
const FFN = dw.ffn_dim;
const norm_eps: f32 = 1e-5;
const frame_rescale: f64 = 5.0 / 3.0;
const frame_per_token = [5]f64{ 1.0, 4.0, 4.0, 4.0, 4.0 };

pub fn timeShiftSigma(sigma: f64, from_shift: f64, to_shift: f64) f64 {
    const base = sigma / (from_shift + sigma * (1.0 - from_shift));
    return to_shift * base / (1.0 + (to_shift - 1.0) * base);
}

pub fn bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

pub fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

const GemmKey = struct { m: u64, n: u64, k: u64, dt: lt.DataType };

const DitKernels = struct {
    mod: cuda.Module,
    rmsnorm: cuda.Function,
    mod_rmsnorm: cuda.Function,
    gate_add_mod_rmsnorm: cuda.Function,
    qkv_norm_rope: cuda.Function,
    final_mod_norm_f32: cuda.Function,
    add_bias_bf16: cuda.Function,
    add_bias_f32_to_bf16: cuda.Function,
    add_bias_f32: cuda.Function,
    patchify_video: cuda.Function,
    unpatchify_neg_video: cuda.Function,
    pack_audio: cuda.Function,
    unpack_neg_audio: cuda.Function,
    residual_add: cuda.Function,
    quant_fp8: cuda.Function,

    fn load(d: *const cuda.Driver) !DitKernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.h3_video_dit);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .rmsnorm = try mod.function("tf_h3v_rmsnorm_bf16"),
            .mod_rmsnorm = try mod.function("tf_h3v_mod_rmsnorm_bf16"),
            .gate_add_mod_rmsnorm = try mod.function("tf_h3v_gate_add_mod_rmsnorm_bf16"),
            .qkv_norm_rope = try mod.function("tf_h3v_qkv_norm_rope_bf16"),
            .final_mod_norm_f32 = try mod.function("tf_h3v_final_mod_norm_f32"),
            .add_bias_bf16 = try mod.function("tf_h3v_add_bias_bf16"),
            .add_bias_f32_to_bf16 = try mod.function("tf_h3v_add_bias_f32_to_bf16"),
            .add_bias_f32 = try mod.function("tf_h3v_add_bias_f32"),
            .patchify_video = try mod.function("tf_h3v_patchify_video_f32"),
            .unpatchify_neg_video = try mod.function("tf_h3v_unpatchify_neg_video_f32"),
            .pack_audio = try mod.function("tf_h3v_pack_audio_f32"),
            .unpack_neg_audio = try mod.function("tf_h3v_unpack_neg_audio_f32"),
            .residual_add = try mod.function("tf_h3v_residual_add_bf16"),
            .quant_fp8 = try mod.function("tf_h3v_quant_fp8_e4m3"),
        };
    }

    fn unload(k: *DitKernels) void {
        k.mod.unload();
    }
};

pub fn ceilDiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

pub fn cInt(v: usize) c_int {
    return @intCast(v);
}

pub const ForwardParams = struct {
    text_len: usize,
    text_tags: ?[]const i32 = null, // [text_len] 0=vision_pad, 1=text (null => all 1)
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    audio_t: usize,
    has_cond_video: bool = false,
    cond_t: usize = 0,
    cond_frame_index: usize = 0,
    sigma_v: f64,
    shift_video: f64 = 12.0,
    shift_audio: f64 = 3.0,
    visual_cond_noise_aug: f64 = 0.999,
    use_mxfp8_attn: bool = false,
    sparse_mode: vsa.SparseMode = .dense,
    sparse_keep_ratio: f32 = 0.10,
    // Optional debug dumps (host buffers)
    dump_refined_text: ?[]u16 = null,
    dump_block0: ?[]u16 = null,
    dump_block49: ?[]u16 = null,
};

pub const Dit = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    dk: DitKernels,
    qk: fp4.QuantKernels,
    vk: vsa.VsaKernels,
    vsa_scratch: vsa.VsaScratch,
    lt_lib: lt.Library,
    lt_handle: lt.Handle,
    lt_ws: cuda.DeviceBuffer,
    gemm_cache: std.AutoHashMapUnmanaged(GemmKey, lt.Gemm) = .empty,
    fp4_gemms: fp4.Fp4Gemms,
    fp8_gemms: fp4.Fp8Gemms,
    w: *dw.Weights,

    // Reusable activation buffers grown to max seq_len S
    cap_s: usize = 0,
    cap_txt: usize = 0,
    cached_t: [max_unique_t]f64 = .{ -1, -1, -1, -1 },
    cached_t_len: usize = 0,
    sched_t_vals: std.ArrayList(f64) = .empty,
    sched_mod_tables: cuda.DeviceBuffer, // [L, sched_n, 18 * H] bf16
    sched_fin_mod: cuda.DeviceBuffer, // [sched_n, 2 * H] bf16
    h_buf: cuda.DeviceBuffer, // [S, 5376] bf16
    norm_buf: cuda.DeviceBuffer, // [S, 5376] bf16
    qkv_buf: cuda.DeviceBuffer, // [S, 21504] bf16
    q_buf: cuda.DeviceBuffer, // [S, 7168] bf16
    k_buf: cuda.DeviceBuffer, // [S, 7168] bf16
    v_buf: cuda.DeviceBuffer, // [S, 7168] bf16
    attn_out: cuda.DeviceBuffer, // [S, 7168] bf16
    ff_fc1: cuda.DeviceBuffer, // [S, 28672] bf16
    ff_sw: cuda.DeviceBuffer, // [S, 14336] bf16
    rope_dev: cuda.DeviceBuffer, // [S, 96] f32
    mod_idx_dev: cuda.DeviceBuffer, // [S] u16
    // NVFP4 runtime quant scratch + MXFP8 KV scratch
    x_q_buf: cuda.DeviceBuffer,
    x_s_buf: cuda.DeviceBuffer,
    amax_dev: cuda.DeviceBuffer, // [2] u32
    alpha_dev: cuda.DeviceBuffer, // [1] f32
    k_fp8_buf: cuda.DeviceBuffer,
    k_sc_buf: cuda.DeviceBuffer,
    v_fp8_buf: cuda.DeviceBuffer,
    v_sc_buf: cuda.DeviceBuffer,
    // Small I/O + AdaLN streaming staging
    adaln_stage: cuda.DeviceBuffer, // 500 MiB reusable staging for mmap'd [96768, 2688] bf16
    mod_tables: cuda.DeviceBuffer, // [50, max_m * 3, 6, 5376] bf16
    fin_mod_dev: cuda.DeviceBuffer, // [max_m, 2, 5376] bf16
    t_emb_dev: cuda.DeviceBuffer, // [max_m, 2688] bf16
    fin_f32_buf: cuda.DeviceBuffer, // [max_seg, 5376] f32
    io_f32_a: cuda.DeviceBuffer,
    io_f32_b: cuda.DeviceBuffer,
    txt_in_dev: cuda.DeviceBuffer,

    const lt_ws_bytes: usize = 32 << 20;
    pub const max_unique_t: usize = 4;

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, path: []const u8, precision: fp4.Precision) !*Dit {
        return loadWithLora(gpa, io, ctx, path, null, precision);
    }

    pub fn loadWithLora(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, path: []const u8, lora_path: ?[]const u8, precision: fp4.Precision) !*Dit {
        const d = ctx.d;
        var stream = try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var dk = try DitKernels.load(d);
        errdefer dk.unload();
        var qk = try fp4.QuantKernels.load(d);
        errdefer qk.unload();
        var vk = try vsa.VsaKernels.load(d);
        errdefer vk.unload();
        var lt_lib = try lt.Library.open();
        errdefer lt_lib.close();
        const lt_handle = try lt.createHandle(&lt_lib);
        errdefer _ = lt_lib.api.cublasLtDestroy(lt_handle);
        var lt_ws = try cuda.DeviceBuffer.alloc(d, lt_ws_bytes);
        errdefer lt_ws.free();
        var fp4_gemms = try fp4.Fp4Gemms.init(gpa, d, &lt_lib);
        errdefer fp4_gemms.deinit();
        var fp8_gemms = try fp4.Fp8Gemms.init(gpa, d, &lt_lib);
        errdefer fp8_gemms.deinit();

        const lt_ctx: dw.LtCtx = .{ .lib = &lt_lib, .handle = lt_handle, .ws = lt_ws };
        const w = try dw.Weights.loadWithLora(gpa, io, d, stream, &qk, lt_ctx, vk.swap_nibbles, dk.quant_fp8, path, lora_path, precision);
        errdefer w.deinit();

        const m = try gpa.create(Dit);
        errdefer gpa.destroy(m);
        const empty = cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
        m.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .dk = dk,
            .qk = qk,
            .vk = vk,
            .vsa_scratch = vsa.VsaScratch.init(d),
            .lt_lib = lt_lib,
            .lt_handle = lt_handle,
            .lt_ws = lt_ws,
            .fp4_gemms = fp4_gemms,
            .fp8_gemms = fp8_gemms,
            .w = w,
            .h_buf = empty,
            .norm_buf = empty,
            .qkv_buf = empty,
            .q_buf = empty,
            .k_buf = empty,
            .v_buf = empty,
            .attn_out = empty,
            .ff_fc1 = empty,
            .ff_sw = empty,
            .rope_dev = empty,
            .mod_idx_dev = empty,
            .x_q_buf = empty,
            .x_s_buf = empty,
            .amax_dev = try cuda.DeviceBuffer.alloc(d, 8),
            .alpha_dev = try cuda.DeviceBuffer.alloc(d, 4),
            .k_fp8_buf = empty,
            .k_sc_buf = empty,
            .v_fp8_buf = empty,
            .v_sc_buf = empty,
            .adaln_stage = if (!w.use_adaln_curves) try cuda.DeviceBuffer.alloc(d, 18 * H * dw.time_dim * 2) else empty,
            .mod_tables = try cuda.DeviceBuffer.alloc(d, L * max_unique_t * 18 * H * 2),
            .fin_mod_dev = try cuda.DeviceBuffer.alloc(d, max_unique_t * 2 * H * 2),
            .t_emb_dev = try cuda.DeviceBuffer.alloc(d, max_unique_t * dw.time_dim * 2),
            .fin_f32_buf = empty,
            .io_f32_a = empty,
            .io_f32_b = empty,
            .txt_in_dev = empty,
            .sched_mod_tables = empty,
            .sched_fin_mod = empty,
        };
        m.fp4_gemms.lt = &m.lt_lib;
        m.fp8_gemms.lt = &m.lt_lib;
        return m;
    }

    pub fn deinit(m: *Dit) void {
        var it = m.gemm_cache.valueIterator();
        while (it.next()) |g| g.deinit();
        m.gemm_cache.deinit(m.gpa);
        m.sched_t_vals.deinit(m.gpa);
        for ([_]*cuda.DeviceBuffer{
            &m.sched_fin_mod, &m.sched_mod_tables, &m.txt_in_dev, &m.io_f32_b,    &m.io_f32_a, &m.fin_f32_buf,
            &m.t_emb_dev,     &m.fin_mod_dev,      &m.mod_tables, &m.adaln_stage, &m.v_sc_buf, &m.v_fp8_buf,
            &m.k_sc_buf,      &m.k_fp8_buf,        &m.alpha_dev,  &m.amax_dev,    &m.x_s_buf,  &m.x_q_buf,
            &m.mod_idx_dev,   &m.rope_dev,         &m.ff_sw,      &m.ff_fc1,      &m.attn_out, &m.v_buf,
            &m.k_buf,         &m.q_buf,            &m.qkv_buf,    &m.norm_buf,    &m.h_buf,
        }) |b| b.free();
        m.w.deinit();
        m.fp8_gemms.deinit();
        m.fp4_gemms.deinit();
        m.lt_ws.free();
        _ = m.lt_lib.api.cublasLtDestroy(m.lt_handle);
        m.lt_lib.close();
        m.vsa_scratch.deinit();
        m.vk.unload();
        m.qk.unload();
        m.dk.unload();
        m.stream.deinit();
        m.gpa.destroy(m);
    }

    pub fn ensureScratch(m: *Dit, seq_len: usize, need_mxfp8: bool) !void {
        const s_pad = fp4.pad128(seq_len);
        if (s_pad > m.cap_s) {
            for ([_]*cuda.DeviceBuffer{
                &m.fin_f32_buf, &m.x_s_buf, &m.x_q_buf, &m.mod_idx_dev,
                &m.rope_dev,    &m.ff_sw,   &m.ff_fc1,  &m.attn_out,
                &m.v_buf,       &m.k_buf,   &m.q_buf,   &m.qkv_buf,
                &m.norm_buf,    &m.h_buf,
            }) |b| b.free();
            m.h_buf = try cuda.DeviceBuffer.alloc(m.d, s_pad * H * 2);
            m.norm_buf = try cuda.DeviceBuffer.alloc(m.d, s_pad * H * 2);
            m.qkv_buf = try cuda.DeviceBuffer.alloc(m.d, s_pad * INNER * 3 * 2);
            m.q_buf = try cuda.DeviceBuffer.alloc(m.d, s_pad * INNER * 2);
            m.k_buf = try cuda.DeviceBuffer.alloc(m.d, s_pad * INNER * 2);
            m.v_buf = try cuda.DeviceBuffer.alloc(m.d, s_pad * INNER * 2);
            m.attn_out = try cuda.DeviceBuffer.alloc(m.d, s_pad * INNER * 2);
            m.ff_fc1 = try cuda.DeviceBuffer.alloc(m.d, s_pad * FFN * 2 * 2);
            m.ff_sw = try cuda.DeviceBuffer.alloc(m.d, s_pad * FFN * 2);
            m.rope_dev = try cuda.DeviceBuffer.alloc(m.d, s_pad * 96 * 4);
            m.mod_idx_dev = try cuda.DeviceBuffer.alloc(m.d, s_pad * 2);
            m.fin_f32_buf = try cuda.DeviceBuffer.alloc(m.d, s_pad * H * 4);
            if (m.w.precision != .bf16) {
                // Max K across qkv(5376), out(7168), fc1(5376), fc2(14336) is 14336
                m.x_q_buf = try cuda.DeviceBuffer.alloc(m.d, if (m.w.precision == .fp8) s_pad * FFN else s_pad * FFN / 2);
                m.x_s_buf = try cuda.DeviceBuffer.alloc(m.d, fp4.scaleBytes(s_pad, FFN));
            }
            m.cap_s = s_pad;
        }
        if (need_mxfp8) try m.ensureMxfp8Tiles((seq_len + 63) / 64);
    }

    pub fn ensureMxfp8Tiles(m: *Dit, tiles: usize) !void {
        const fp8_bytes = HEADS * tiles * 64 * D;
        const sc_bytes = HEADS * tiles * 64 * 4;
        if (m.k_fp8_buf.len < fp8_bytes) {
            m.k_fp8_buf.free();
            m.v_fp8_buf.free();
            m.k_sc_buf.free();
            m.v_sc_buf.free();
            m.k_fp8_buf = try cuda.DeviceBuffer.alloc(m.d, fp8_bytes);
            m.v_fp8_buf = try cuda.DeviceBuffer.alloc(m.d, fp8_bytes);
            m.k_sc_buf = try cuda.DeviceBuffer.alloc(m.d, sc_bytes);
            m.v_sc_buf = try cuda.DeviceBuffer.alloc(m.d, sc_bytes);
        }
    }

    pub fn runLinear(m: *Dit, x: u64, w_ptr: u64, y: u64, rows: usize, n_out: usize, k_in: usize, dt: lt.DataType) !void {
        const key: GemmKey = .{ .m = n_out, .n = rows, .k = k_in, .dt = dt };
        const entry = try m.gemm_cache.getOrPut(m.gpa, key);
        if (!entry.found_existing) {
            errdefer _ = m.gemm_cache.remove(key);
            entry.value_ptr.* = try lt.Gemm.init(&m.lt_lib, m.lt_handle, .{
                .ta = .t,
                .tb = .n,
                .m = n_out,
                .n = rows,
                .k = k_in,
                .a = dt,
                .b = dt,
                .c = dt,
                .lda = k_in,
                .ldb = k_in,
                .ldc = n_out,
            }, m.lt_ws.len);
        }
        try entry.value_ptr.run(1.0, w_ptr, x, 0.0, y, m.lt_ws.ptr, m.lt_ws.len, m.stream.handle);
    }

    pub fn runFp4Linear(m: *Dit, x_bf16: u64, amax_u32: u64, w: fp4.Fp4Weight, y_bf16: u64, rows: usize, m_pad: usize) !void {
        try m.qk.runQuant(m.stream, x_bf16, amax_u32, w.t, m.x_q_buf.ptr, m.x_s_buf.ptr, 0, m.alpha_dev.ptr, 0, rows, w.k, m_pad);
        try m.fp4_gemms.run(m.stream, m.x_q_buf.ptr, m.x_s_buf.ptr, w, m.alpha_dev.ptr, y_bf16, m_pad);
    }

    pub fn runFp8Linear(m: *Dit, x_bf16: u64, amax_u32: u64, w: fp4.Fp8Weight, y_bf16: u64, rows: usize) !void {
        const cnt = rows * w.k;
        var qa: cuda.Args = .{};
        for ([_]u64{ x_bf16, amax_u32, m.x_q_buf.ptr, m.alpha_dev.ptr }) |ptr| qa.add(ptr);
        qa.add(@as(i64, @intCast(cnt)));
        const blks: u32 = @intCast(@min(@as(usize, 4096), ((cnt / 2) + 255) / 256));
        try cuda.launch.launch(m.dk.quant_fp8, .{ .grid = .{ .x = @max(blks, 1) }, .block = .{ .x = 256 } }, m.stream, &qa);
        try m.fp8_gemms.run(m.stream, m.x_q_buf.ptr, m.alpha_dev.ptr, w, y_bf16, rows);
    }

    pub fn prepareSchedule(m: *Dit, sigmas: []const f64, shift_video: f64, shift_audio: f64, has_cond_video: bool, visual_cond_noise_aug: f64) !void {
        return @import("cuda_dit_schedule.zig").prepareSchedule(m, sigmas, shift_video, shift_audio, has_cond_video, visual_cond_noise_aug);
    }

    pub fn runAttention(m: *Dit, seq_len: usize, use_mxfp8: bool, amax_u32: u64) !void {
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
        if (amax_u32 != 0) try m.d.check(m.d.api.cuMemsetD32Async(amax_u32, 0, 1, m.stream.handle), "zero attn amax");
        if (use_mxfp8) {
            try m.qk.runFa2Mxfp8(m.stream, m.q_buf.ptr, m.k_buf.ptr, m.v_buf.ptr, m.k_fp8_buf.ptr, m.k_sc_buf.ptr, m.v_fp8_buf.ptr, m.v_sc_buf.ptr, m.attn_out.ptr, amax_u32, 0, seq_len, HEADS, scale);
        } else {
            try m.qk.runFa2Rect(m.stream, m.q_buf.ptr, m.k_buf.ptr, m.v_buf.ptr, m.attn_out.ptr, amax_u32, 0, seq_len, HEADS, scale, seq_len >= 256);
        }
    }

    pub fn forwardStep(m: *Dit, p: ForwardParams, context_bf16: []const u16, video_x_f32: []const f32, audio_x_f32: []const f32, cond_video_f32: ?[]const f32, out_video_f32: []f32, out_audio_f32: []f32) !void {
        return @import("cuda_dit_step.zig").forwardStep(m, p, context_bf16, video_x_f32, audio_x_f32, cond_video_f32, out_video_f32, out_audio_f32);
    }
};
