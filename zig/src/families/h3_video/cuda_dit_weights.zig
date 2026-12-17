//! Direct mmap safetensors loader for MiniMax-H3 50-layer Video+Audio DiT (BF16 Lossless, NVFP4, FastH3 NVFP4, LoRA).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fp4 = @import("cuda_nvfp4.zig");

pub const hidden: usize = 5376;
pub const num_layers: usize = 50;
pub const refiner_layers: usize = 2;
pub const num_heads: usize = 56;
pub const head_dim: usize = 128;
pub const inner_dim: usize = num_heads * head_dim; // 7168
pub const ffn_dim: usize = 14336;
pub const video_patch_dim: usize = 96; // 24 * 1 * 2 * 2
pub const audio_dim: usize = 32;
pub const text_dim: usize = 5120;
pub const time_freq_dim: usize = 256;
pub const time_hidden: usize = 5376;
pub const time_dim: usize = 2688;
pub const rope_inv_freq_len: usize = 16;

pub const RefinerBlockW = struct {
    norm1: u64,
    norm2: u64,
    qkv_w: u64,
    q_norm: u64,
    k_norm: u64,
    out_w: u64,
    fc1_w: u64,
    fc2_w: u64,
};

pub const DitBlockW = struct {
    norm1: u64,
    norm2: u64,
    q_norm: u64,
    k_norm: u64,
    qkv_w: u64 = 0,
    out_w: u64 = 0,
    fc1_w: u64 = 0,
    fc2_w: u64 = 0,
    qkv_fp4: ?fp4.Fp4Weight = null,
    out_fp4: ?fp4.Fp4Weight = null,
    fc1_fp4: ?fp4.Fp4Weight = null,
    fc2_fp4: ?fp4.Fp4Weight = null,
    gate_compress_fp4: ?fp4.Fp4Weight = null,
    qkv_fp8: ?fp4.Fp8Weight = null,
    out_fp8: ?fp4.Fp8Weight = null,
    fc1_fp8: ?fp4.Fp8Weight = null,
    fc2_fp8: ?fp4.Fp8Weight = null,
    // For pruned / FastH3 curve checkpoints: tiny [96768, curve_dim] + bias resident on GPU.
    adaln_w: u64 = 0,
    adaln_b: u64 = 0,
};

pub const LtCtx = struct {
    lib: *const cuda.cublaslt.Library,
    handle: cuda.cublaslt.Handle,
    ws: cuda.DeviceBuffer,
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    ck: core.Checkpoint,
    precision: fp4.Precision,
    use_adaln_curves: bool = false,
    adaln_curve_grid: usize = 0,
    adaln_curve_dim: usize = 0,
    adaln_t_table_host: []f32 = &.{},
    rope_inv_freq_host: [rope_inv_freq_len]f32 = undefined,

    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,

    // Embedders & text refiner
    video_patch_w: u64 = 0, // [5376, 96] f32
    video_patch_b: u64 = 0, // [5376] f32
    audio_patch_w: u64 = 0, // [5376, 32] f32
    audio_patch_b: u64 = 0, // [5376] f32
    cond_proj_w: u64 = 0, // [5376, 5120] bf16
    cond_proj_b: u64 = 0, // [5376] bf16
    time_in_w: u64 = 0, // [5376, 256] f32
    time_in_b: u64 = 0, // [5376] f32
    time_out_w: u64 = 0, // [2688, 5376] f32
    time_out_b: u64 = 0, // [2688] f32

    refiner: [refiner_layers]RefinerBlockW = undefined,
    refiner_final_norm: u64 = 0,
    blocks: [num_layers]DitBlockW = undefined,

    final_norm: u64 = 0,
    final_adaln_w: u64 = 0, // [10752, t_dim] bf16 or f16/f32
    final_adaln_b: u64 = 0, // [10752]
    final_video_w: u64 = 0, // [96, 5376] f32
    final_video_b: u64 = 0, // [96] f32
    final_audio_w: u64 = 0, // [32, 5376] f32
    final_audio_b: u64 = 0, // [32] f32

    pub fn deinit(w: *Weights) void {
        if (w.adaln_t_table_host.len > 0) w.gpa.free(w.adaln_t_table_host);
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.ck.close();
        w.gpa.destroy(w);
    }

    fn allocBuf(w: *Weights, byte_len: usize) !cuda.DeviceBuffer {
        const b = try cuda.DeviceBuffer.alloc(w.d, byte_len);
        errdefer {
            var o = b;
            o.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += byte_len;
        return b;
    }

    fn takeExact(w: *Weights, name: []const u8, dtype: core.safetensors.DType, elems: usize) !u64 {
        const t = try w.ck.get(name);
        const esz: usize = switch (dtype) {
            .f32 => 4,
            .bf16, .f16 => 2,
            .u8, .f8_e4m3 => 1,
            else => return error.UnexpectedTensor,
        };
        if (t.dtype != dtype or t.bytes.len != elems * esz) {
            std.log.err("h3_dit: tensor {s} mismatch (dtype={s}, bytes={d}, want={d})", .{
                name, @tagName(t.dtype), t.bytes.len, elems * esz,
            });
            return error.UnexpectedTensor;
        }
        const b = try cuda.DeviceBuffer.fromHost(w.d, t.bytes);
        errdefer {
            var o = b;
            o.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.ptr;
    }

    /// Take a 1D/2D tensor and convert F16/F32 -> BF16 on host if needed (used for pruned/FastH3 curve checkpoints).
    fn takeAsBf16(w: *Weights, name: []const u8, elems: usize) !u64 {
        const t = try w.ck.get(name);
        if (t.dtype == .bf16 and t.bytes.len == elems * 2) {
            return w.takeExact(name, .bf16, elems);
        }
        const tmp = try w.gpa.alloc(u16, elems);
        defer w.gpa.free(tmp);
        if (t.dtype == .f32 and t.bytes.len == elems * 4) {
            const src: []align(1) const f32 = std.mem.bytesAsSlice(f32, t.bytes);
            for (src, tmp) |v, *dst| {
                const u: u32 = @bitCast(v);
                dst.* = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
            }
        } else if (t.dtype == .f16 and t.bytes.len == elems * 2) {
            const src: []align(1) const f16 = std.mem.bytesAsSlice(f16, t.bytes);
            for (src, tmp) |v, *dst| {
                const fv: f32 = @floatCast(v);
                const u: u32 = @bitCast(fv);
                dst.* = @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
            }
        } else {
            std.log.err("h3_dit: takeAsBf16 {s} unsupported dtype={s} bytes={d}", .{ name, @tagName(t.dtype), t.bytes.len });
            return error.UnexpectedTensor;
        }
        const b = try cuda.DeviceBuffer.fromHost(w.d, std.mem.sliceAsBytes(tmp));
        errdefer {
            var o = b;
            o.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.ptr;
    }

    fn takeAsF32(w: *Weights, name: []const u8, elems: usize) !u64 {
        const t = try w.ck.get(name);
        if (t.dtype == .f32 and t.bytes.len == elems * 4) return w.takeExact(name, .f32, elems);
        const tmp = try w.gpa.alloc(f32, elems);
        defer w.gpa.free(tmp);
        if (t.dtype == .bf16 and t.bytes.len == elems * 2) {
            const src: []align(1) const u16 = std.mem.bytesAsSlice(u16, t.bytes);
            for (src, tmp) |u, *dst| dst.* = @bitCast(@as(u32, u) << 16);
        } else if (t.dtype == .f16 and t.bytes.len == elems * 2) {
            const src: []align(1) const f16 = std.mem.bytesAsSlice(f16, t.bytes);
            for (src, tmp) |v, *dst| dst.* = @floatCast(v);
        } else return error.UnexpectedTensor;
        const b = try cuda.DeviceBuffer.fromHost(w.d, std.mem.sliceAsBytes(tmp));
        errdefer {
            var o = b;
            o.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += b.len;
        return b.ptr;
    }

    fn quantizeBf16ToFp4(
        w: *Weights,
        s: cuda.Stream,
        qk: *const fp4.QuantKernels,
        amax_u32: u64,
        staging: *cuda.DeviceBuffer,
        name: []const u8,
        n: usize,
        kin: usize,
    ) !fp4.Fp4Weight {
        const t = try w.ck.get(name);
        if (t.dtype != .bf16 or t.bytes.len != n * kin * 2) {
            std.log.err("h3_dit: quantize {s} mismatch", .{name});
            return error.UnexpectedTensor;
        }
        try staging.uploadAsync(0, t.bytes, s.handle);
        const q_buf = try w.allocBuf(n * kin / 2);
        const s_buf = try w.allocBuf(fp4.scaleBytes(n, kin));
        const t_buf = try w.allocBuf(4);
        try qk.runAbsmax(w.d, s, staging.ptr, amax_u32, n * kin);
        try qk.runQuant(s, staging.ptr, amax_u32, 0, q_buf.ptr, s_buf.ptr, t_buf.ptr, 0, 0, n, kin, n);
        try s.synchronize();
        return .{ .q = q_buf.ptr, .s = s_buf.ptr, .t = t_buf.ptr, .n = n, .k = kin };
    }

    fn takePreQuantFp4(w: *Weights, s: cuda.Stream, swap_fn: ?cuda.Function, prefix: []const u8, n: usize, kin: usize) !fp4.Fp4Weight {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        // comfy_kitchen packs even col in high nibble [7:4] and odd in low [3:0]; swap to match cublasLt/cvt.e2m1x...
        const tq = try w.ck.get(try std.fmt.bufPrint(&b0, "{s}.weight", .{prefix}));
        if (tq.dtype != .u8 or tq.bytes.len != n * kin / 2) return error.UnexpectedTensor;
        const q_ptr = blk_q: {
            if (swap_fn) |sf| {
                const q_buf = try w.allocBuf(tq.bytes.len);
                try q_buf.uploadAsync(0, tq.bytes, s.handle);
                var sa: cuda.Args = .{};
                sa.add(q_buf.ptr);
                sa.add(@as(i64, @intCast(tq.bytes.len)));
                const blocks: u32 = @intCast(@min(@as(usize, 4096), ((tq.bytes.len / 4) + 255) / 256));
                try cuda.launch.launch(sf, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, s, &sa);
                break :blk_q q_buf.ptr;
            }
            const q_swapped = try w.gpa.alloc(u8, tq.bytes.len);
            defer w.gpa.free(q_swapped);
            for (tq.bytes, q_swapped) |b, *dst| dst.* = (b >> 4) | (b << 4);
            const q_buf = try cuda.DeviceBuffer.fromHost(w.d, q_swapped);
            errdefer {
                var o = q_buf;
                o.free();
            }
            try w.buffers.append(w.gpa, q_buf);
            w.bytes += q_buf.len;
            break :blk_q q_buf.ptr;
        };
        const ts = try w.ck.get(try std.fmt.bufPrint(&b1, "{s}.weight_scale", .{prefix}));
        if (ts.bytes.len != n * (kin / 16)) return error.UnexpectedTensor;
        const s_buf = try cuda.DeviceBuffer.fromHost(w.d, ts.bytes);
        errdefer {
            var o = s_buf;
            o.free();
        }
        try w.buffers.append(w.gpa, s_buf);
        w.bytes += s_buf.len;
        const t_ptr = try w.takeExact(try std.fmt.bufPrint(&b2, "{s}.weight_scale_2", .{prefix}), .f32, 1);
        return .{ .q = q_ptr, .s = s_buf.ptr, .t = t_ptr, .n = n, .k = kin };
    }

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        s: cuda.Stream,
        qk: *const fp4.QuantKernels,
        path: []const u8,
        precision: fp4.Precision,
    ) !*Weights {
        return loadWithLora(gpa, io, d, s, qk, null, null, null, path, null, precision);
    }

    fn applyLoraBf16(
        w: *Weights,
        s: cuda.Stream,
        qk: *const fp4.QuantKernels,
        lt_lib: *const cuda.cublaslt.Library,
        lt_handle: cuda.cublaslt.Handle,
        lt_ws: cuda.DeviceBuffer,
        lora_ck: *core.Checkpoint,
        lora_prefix: []const u8,
        w_dev: u64,
        n_out: usize,
        k_in: usize,
    ) !void {
        var b0: [192]u8 = undefined;
        var b1: [192]u8 = undefined;
        var b2: [192]u8 = undefined;
        const a_name = try std.fmt.bufPrint(&b0, "diffusion_model.{s}.lora_A.weight", .{lora_prefix});
        if (!lora_ck.has(a_name)) return;
        const ta = try lora_ck.get(a_name);
        const tb = try lora_ck.get(try std.fmt.bufPrint(&b1, "diffusion_model.{s}.lora_B.weight", .{lora_prefix}));
        const talp = try lora_ck.get(try std.fmt.bufPrint(&b2, "diffusion_model.{s}.alpha", .{lora_prefix}));
        const rank = ta.shape[0];
        const alpha: f32 = std.mem.bytesAsSlice(f32, talp.bytes)[0];
        const scale: f32 = alpha / @as(f32, @floatFromInt(rank));

        var d_a = try cuda.DeviceBuffer.fromHost(w.d, ta.bytes);
        defer d_a.free();
        var d_b = try cuda.DeviceBuffer.fromHost(w.d, tb.bytes);
        defer d_b.free();
        var d_delta = try cuda.DeviceBuffer.alloc(w.d, n_out * k_in * 4);
        defer d_delta.free();

        // Delta[n_out, k_in] f32 = B[n_out, rank] bf16 @ A[rank, k_in] bf16
        var gemm = try cuda.cublaslt.Gemm.init(lt_lib, lt_handle, .{
            .ta = .n,
            .tb = .n,
            .m = k_in,
            .n = n_out,
            .k = rank,
            .a = .bf16,
            .b = .bf16,
            .c = .f32,
            .lda = k_in,
            .ldb = rank,
            .ldc = k_in,
        }, lt_ws.len);
        defer gemm.deinit();
        try gemm.run(1.0, d_a.ptr, d_b.ptr, 0.0, d_delta.ptr, lt_ws.ptr, lt_ws.len, s.handle);
        var args: cuda.Args = .{};
        args.add(w_dev);
        args.add(d_delta.ptr);
        args.add(@as(i64, @intCast(n_out * k_in)));
        args.add(scale);
        const cnt: usize = n_out * k_in;
        const blocks: u32 = @intCast((cnt + 255) / 256);
        try cuda.launch.launch(qk.lora_add, .{ .grid = .{ .x = blocks }, .block = .{ .x = 256 } }, s, &args);
        try s.synchronize();
    }

    pub fn loadWithLora(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        s: cuda.Stream,
        qk: *const fp4.QuantKernels,
        lt_ctx: ?LtCtx,
        swap_fn: ?cuda.Function,
        quant_fp8_fn: ?cuda.Function,
        path: []const u8,
        lora_path: ?[]const u8,
        precision: fp4.Precision,
    ) !*Weights {
        const w = try gpa.create(Weights);
        errdefer gpa.destroy(w);
        w.* = .{
            .gpa = gpa,
            .d = d,
            .ck = .{ .gpa = gpa, .io = io },
            .precision = precision,
        };
        errdefer w.deinit();

        try w.ck.add(std.fs.path.dirname(path) orelse ".", std.fs.path.basename(path));
        var lora_ck: core.Checkpoint = .{ .gpa = gpa, .io = io };
        defer lora_ck.close();
        const has_lora = lora_path != null and lt_ctx != null;
        if (lora_path) |lp| try lora_ck.add(std.fs.path.dirname(lp) orelse ".", std.fs.path.basename(lp));

        // Read rope.inv_freq [16] f32 to host
        const rope_t = try w.ck.get("rope.inv_freq");
        if (rope_t.dtype != .f32 or rope_t.bytes.len != rope_inv_freq_len * 4) return error.UnexpectedTensor;
        @memcpy(std.mem.sliceAsBytes(&w.rope_inv_freq_host), rope_t.bytes);

        // Detect full TimeEmbedder vs pruned adaln_t_table curve
        if (w.ck.has("adaln_t_table")) {
            const tt = try w.ck.get("adaln_t_table");
            w.use_adaln_curves = true;
            w.adaln_curve_grid = tt.shape[0];
            w.adaln_curve_dim = tt.shape[1];
            const elems = w.adaln_curve_grid * w.adaln_curve_dim;
            w.adaln_t_table_host = try gpa.alloc(f32, elems);
            if (tt.dtype == .f32) {
                @memcpy(std.mem.sliceAsBytes(w.adaln_t_table_host), tt.bytes);
            } else if (tt.dtype == .f16) {
                const src: []align(1) const f16 = std.mem.bytesAsSlice(f16, tt.bytes);
                for (src, w.adaln_t_table_host) |v, *dst| dst.* = @floatCast(v);
            } else return error.UnexpectedTensor;
        } else {
            w.use_adaln_curves = false;
            w.time_in_w = try w.takeAsF32("time_embedder.proj_in.weight", time_hidden * time_freq_dim);
            w.time_in_b = try w.takeAsF32("time_embedder.proj_in.bias", time_hidden);
            w.time_out_w = try w.takeAsF32("time_embedder.proj_out.weight", time_dim * time_hidden);
            w.time_out_b = try w.takeAsF32("time_embedder.proj_out.bias", time_dim);
        }

        w.video_patch_w = try w.takeAsF32("video_patch_proj.weight", hidden * video_patch_dim);
        w.video_patch_b = try w.takeAsF32("video_patch_proj.bias", hidden);
        w.audio_patch_w = try w.takeAsF32("audio_patch_proj.weight", hidden * audio_dim);
        w.audio_patch_b = try w.takeAsF32("audio_patch_proj.bias", hidden);
        w.cond_proj_w = try w.takeAsBf16("condition_proj.weight", hidden * text_dim);
        w.cond_proj_b = try w.takeAsBf16("condition_proj.bias", hidden);

        var pbuf: [160]u8 = undefined;
        for (0..refiner_layers) |i| {
            w.refiner[i] = .{
                .norm1 = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.norm1.weight", .{i}), hidden),
                .norm2 = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.norm2.weight", .{i}), hidden),
                .qkv_w = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.attn.qkv_proj.weight", .{i}), inner_dim * 3 * hidden),
                .q_norm = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.attn.q_norm.weight", .{i}), head_dim),
                .k_norm = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.attn.k_norm.weight", .{i}), head_dim),
                .out_w = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.attn.out_proj.weight", .{i}), hidden * inner_dim),
                .fc1_w = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.mlp.fc1.weight", .{i}), ffn_dim * 2 * hidden),
                .fc2_w = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.mlp.fc2.weight", .{i}), hidden * ffn_dim),
            };
        }
        if (has_lora) {
            const lc = lt_ctx.?;
            for (0..refiner_layers) |i| {
                try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.attn.qkv_proj", .{i}), w.refiner[i].qkv_w, inner_dim * 3, hidden);
                try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.attn.out_proj", .{i}), w.refiner[i].out_w, hidden, inner_dim);
                try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.mlp.fc1", .{i}), w.refiner[i].fc1_w, ffn_dim * 2, hidden);
                try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, try std.fmt.bufPrint(&pbuf, "token_refiner.blocks.{d}.mlp.fc2", .{i}), w.refiner[i].fc2_w, hidden, ffn_dim);
            }
        }
        w.refiner_final_norm = try w.takeAsBf16("token_refiner.final_norm.weight", hidden);

        // Staging buffer for on-the-fly BF16 -> NVFP4 quantization (max weight: fc1 [28672, 5376] bf16 = 294 MiB).
        var staging = if (precision == .nvfp4 or precision == .fp8) try cuda.DeviceBuffer.alloc(d, ffn_dim * 2 * hidden * 2) else cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
        defer staging.free();
        var amax_buf = if (precision == .nvfp4 or precision == .fp8) try cuda.DeviceBuffer.alloc(d, 4) else cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
        defer amax_buf.free();

        for (0..num_layers) |i| {
            var blk: DitBlockW = .{
                .norm1 = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.norm1.weight", .{i}), hidden),
                .norm2 = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.norm2.weight", .{i}), hidden),
                .q_norm = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.q_norm.weight", .{i}), head_dim),
                .k_norm = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.k_norm.weight", .{i}), head_dim),
                .adaln_b = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.adaln_proj.linear.bias", .{i}), 18 * hidden),
            };
            if (w.use_adaln_curves) {
                blk.adaln_w = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.adaln_proj.linear.weight", .{i}), 18 * hidden * w.adaln_curve_dim);
            }
            switch (precision) {
                .bf16 => {
                    blk.qkv_w = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.qkv_proj.weight", .{i}), inner_dim * 3 * hidden);
                    blk.out_w = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.out_proj.weight", .{i}), hidden * inner_dim);
                    blk.fc1_w = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.mlp.fc1.weight", .{i}), ffn_dim * 2 * hidden);
                    blk.fc2_w = try w.takeAsBf16(try std.fmt.bufPrint(&pbuf, "blocks.{d}.mlp.fc2.weight", .{i}), hidden * ffn_dim);
                    if (has_lora) {
                        const lc = lt_ctx.?;
                        try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.qkv_proj", .{i}), blk.qkv_w, inner_dim * 3, hidden);
                        try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.out_proj", .{i}), blk.out_w, hidden, inner_dim);
                        try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, try std.fmt.bufPrint(&pbuf, "blocks.{d}.mlp.fc1", .{i}), blk.fc1_w, ffn_dim * 2, hidden);
                        try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, try std.fmt.bufPrint(&pbuf, "blocks.{d}.mlp.fc2", .{i}), blk.fc2_w, hidden, ffn_dim);
                    }
                },
                .fp8 => {
                    const qf = quant_fp8_fn orelse return error.BuiltWithoutKernels;
                    const specs = [_]struct { suf: []const u8, n: usize, k: usize }{
                        .{ .suf = "attn.qkv_proj", .n = inner_dim * 3, .k = hidden },
                        .{ .suf = "attn.out_proj", .n = hidden, .k = inner_dim },
                        .{ .suf = "mlp.fc1", .n = ffn_dim * 2, .k = hidden },
                        .{ .suf = "mlp.fc2", .n = hidden, .k = ffn_dim },
                    };
                    var outs: [4]fp4.Fp8Weight = undefined;
                    for (specs, 0..) |sp, si| {
                        const w_name = try std.fmt.bufPrint(&pbuf, "blocks.{d}.{s}.weight", .{ i, sp.suf });
                        const t = try w.ck.get(w_name);
                        try staging.uploadAsync(0, t.bytes, s.handle);
                        if (has_lora) {
                            const lc = lt_ctx.?;
                            const l_pfx = try std.fmt.bufPrint(&pbuf, "blocks.{d}.{s}", .{ i, sp.suf });
                            try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, l_pfx, staging.ptr, sp.n, sp.k);
                        }
                        const q_buf = try w.allocBuf(sp.n * sp.k);
                        const s_buf = try w.allocBuf(4);
                        try qk.runAbsmax(w.d, s, staging.ptr, amax_buf.ptr, sp.n * sp.k);
                        var qa: cuda.Args = .{};
                        for ([_]u64{ staging.ptr, amax_buf.ptr, q_buf.ptr, s_buf.ptr }) |ptr| qa.add(ptr);
                        qa.add(@as(i64, @intCast(sp.n * sp.k)));
                        const blks: u32 = @intCast(@min(@as(usize, 4096), ((sp.n * sp.k / 2) + 255) / 256));
                        try cuda.launch.launch(qf, .{ .grid = .{ .x = @max(blks, 1) }, .block = .{ .x = 256 } }, s, &qa);
                        try s.synchronize();
                        outs[si] = .{ .q = q_buf.ptr, .s = s_buf.ptr, .n = sp.n, .k = sp.k };
                    }
                    blk.qkv_fp8 = outs[0];
                    blk.out_fp8 = outs[1];
                    blk.fc1_fp8 = outs[2];
                    blk.fc2_fp8 = outs[3];
                },
                .nvfp4 => {
                    const specs = [_]struct { suf: []const u8, n: usize, k: usize }{
                        .{ .suf = "attn.qkv_proj", .n = inner_dim * 3, .k = hidden },
                        .{ .suf = "attn.out_proj", .n = hidden, .k = inner_dim },
                        .{ .suf = "mlp.fc1", .n = ffn_dim * 2, .k = hidden },
                        .{ .suf = "mlp.fc2", .n = hidden, .k = ffn_dim },
                    };
                    var outs: [4]fp4.Fp4Weight = undefined;
                    for (specs, 0..) |sp, si| {
                        const w_name = try std.fmt.bufPrint(&pbuf, "blocks.{d}.{s}.weight", .{ i, sp.suf });
                        const t = try w.ck.get(w_name);
                        try staging.uploadAsync(0, t.bytes, s.handle);
                        if (has_lora) {
                            const lc = lt_ctx.?;
                            const l_pfx = try std.fmt.bufPrint(&pbuf, "blocks.{d}.{s}", .{ i, sp.suf });
                            try w.applyLoraBf16(s, qk, lc.lib, lc.handle, lc.ws, &lora_ck, l_pfx, staging.ptr, sp.n, sp.k);
                        }
                        const q_buf = try w.allocBuf(sp.n * sp.k / 2);
                        const s_buf = try w.allocBuf(fp4.scaleBytes(sp.n, sp.k));
                        const t_buf = try w.allocBuf(4);
                        try qk.runAbsmax(w.d, s, staging.ptr, amax_buf.ptr, sp.n * sp.k);
                        try qk.runQuant(s, staging.ptr, amax_buf.ptr, 0, q_buf.ptr, s_buf.ptr, t_buf.ptr, 0, 0, sp.n, sp.k, sp.n);
                        try s.synchronize();
                        outs[si] = .{ .q = q_buf.ptr, .s = s_buf.ptr, .t = t_buf.ptr, .n = sp.n, .k = sp.k };
                    }
                    blk.qkv_fp4 = outs[0];
                    blk.out_fp4 = outs[1];
                    blk.fc1_fp4 = outs[2];
                    blk.fc2_fp4 = outs[3];
                },
                .fasth3_nvfp4 => {
                    blk.qkv_fp4 = try w.takePreQuantFp4(s, swap_fn, try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.qkv_proj", .{i}), inner_dim * 3, hidden);
                    blk.out_fp4 = try w.takePreQuantFp4(s, swap_fn, try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.out_proj", .{i}), hidden, inner_dim);
                    blk.fc1_fp4 = try w.takePreQuantFp4(s, swap_fn, try std.fmt.bufPrint(&pbuf, "blocks.{d}.mlp.fc1", .{i}), ffn_dim * 2, hidden);
                    blk.fc2_fp4 = try w.takePreQuantFp4(s, swap_fn, try std.fmt.bufPrint(&pbuf, "blocks.{d}.mlp.fc2", .{i}), hidden, ffn_dim);
                    const gc_name = try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.to_gate_compress.weight", .{i});
                    if (w.ck.has(gc_name)) {
                        blk.gate_compress_fp4 = try w.takePreQuantFp4(s, swap_fn, try std.fmt.bufPrint(&pbuf, "blocks.{d}.attn.to_gate_compress", .{i}), inner_dim, hidden);
                    }
                },
            }
            w.blocks[i] = blk;
        }

        const fin_tdim = if (w.use_adaln_curves) w.adaln_curve_dim else time_dim;
        w.final_norm = try w.takeAsBf16("final_layer.norm.weight", hidden);
        w.final_adaln_w = try w.takeAsBf16("final_layer.adaln_proj.linear.weight", 2 * hidden * fin_tdim);
        w.final_adaln_b = try w.takeAsBf16("final_layer.adaln_proj.linear.bias", 2 * hidden);
        w.final_video_w = try w.takeAsF32("final_layer.video_out.weight", video_patch_dim * hidden);
        w.final_video_b = try w.takeAsF32("final_layer.video_out.bias", video_patch_dim);
        w.final_audio_w = try w.takeAsF32("final_layer.audio_out.weight", audio_dim * hidden);
        w.final_audio_b = try w.takeAsF32("final_layer.audio_out.bias", audio_dim);
        return w;
    }
};
