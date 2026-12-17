//! Native CUDA 27-layer Qwen3-VL Vision Tower + DeepStack mergers [8, 16, 24] for MiniMax-H3 I2VA.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

pub const vis_hidden: usize = 1152;
pub const vis_heads: usize = 16;
pub const vis_head_dim: usize = 72;
pub const vis_inter: usize = 4304;
pub const vis_depth: usize = 27;
pub const vis_patch_size: usize = 16;
pub const vis_merge_size: usize = 2;
pub const vis_merge_dim: usize = vis_hidden * vis_merge_size * vis_merge_size; // 4608
pub const vis_patch_in: usize = 3 * 2 * vis_patch_size * vis_patch_size; // 1536
pub const vis_pos_grid: usize = 48; // sqrt(2304)
pub const lm_hidden: usize = 5120;
pub const deepstack_layers = [3]usize{ 8, 16, 24 };
pub const eps: f32 = 1e-6;

pub const TeKernels = struct {
    mod: cuda.Module,
    embed_bf16: cuda.Function,
    embed_i8: cuda.Function,
    rmsnorm: cuda.Function,
    qk_norm_mrope: cuda.Function,
    mul_scale_amax: cuda.Function,
    swiglu_sep: cuda.Function,
    add_bf16: cuda.Function,
    layernorm: cuda.Function,
    bias_act: cuda.Function,
    vis_qkv_rope: cuda.Function,
    vis_attn: cuda.Function,
    causal_gqa: cuda.Function,
    transpose_shd: cuda.Function,
    softmax_scale: cuda.Function,
    transpose_2d: cuda.Function,

    pub fn load(d: *const cuda.Driver) !TeKernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.h3_video_te);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .embed_bf16 = try mod.function("tf_h3t_embed_bf16"),
            .embed_i8 = try mod.function("tf_h3t_embed_i8"),
            .rmsnorm = try mod.function("tf_h3t_rmsnorm_bf16"),
            .qk_norm_mrope = try mod.function("tf_h3t_qk_norm_mrope_bf16"),
            .mul_scale_amax = try mod.function("tf_h3t_mul_scale_amax_bf16"),
            .swiglu_sep = try mod.function("tf_h3t_swiglu_sep_bf16"),
            .add_bf16 = try mod.function("tf_h3t_add_bf16"),
            .layernorm = try mod.function("tf_h3t_layernorm_bf16"),
            .bias_act = try mod.function("tf_h3t_bias_act_bf16"),
            .vis_qkv_rope = try mod.function("tf_h3t_vis_qkv_rope_bf16"),
            .vis_attn = try mod.function("tf_h3t_vis_attn_bf16"),
            .causal_gqa = try mod.function("tf_h3t_causal_gqa_bf16"),
            .transpose_shd = try mod.function("tf_h3t_transpose_shd_bf16"),
            .softmax_scale = try mod.function("tf_h3t_softmax_scale_bf16"),
            .transpose_2d = try mod.function("tf_h3t_transpose_2d_bf16"),
        };
    }

    pub fn unload(k: *TeKernels) void {
        k.mod.unload();
    }
};

const VisBlockW = struct {
    norm1_w: u64,
    norm1_b: u64,
    norm2_w: u64,
    norm2_b: u64,
    qkv_w: u64,
    qkv_b: u64,
    proj_w: u64,
    proj_b: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
};

const MergerW = struct {
    norm_w: u64,
    norm_b: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
};

pub const VisionOut = struct {
    merged: cuda.DeviceBuffer, // [n_merged, 5120] bf16
    deepstack: [3]cuda.DeviceBuffer, // 3 x [n_merged, 5120] bf16
    grid_h: usize,
    grid_w: usize,
    n_merged: usize,

    pub fn deinit(v: *VisionOut) void {
        v.merged.free();
        for (&v.deepstack) |*b| b.free();
    }
};

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

pub const VisionTower = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,

    patch_w: u64 = 0,
    patch_b: u64 = 0,
    pos_embed_host: []u16 = &.{}, // [2304 * 1152] bf16
    blocks: [vis_depth]VisBlockW = undefined,
    merger: MergerW = undefined,
    deepstack: [3]MergerW = undefined,

    fn takeBf16(v: *VisionTower, ck: *core.Checkpoint, name: []const u8, elems: usize) !u64 {
        const t = try ck.get(name);
        if (t.dtype != .bf16 or t.bytes.len != elems * 2) return error.UnexpectedTensor;
        const b = try cuda.DeviceBuffer.fromHost(v.d, t.bytes);
        errdefer {
            var o = b;
            o.free();
        }
        try v.buffers.append(v.gpa, b);
        v.bytes += b.len;
        return b.ptr;
    }

    pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, ck: *core.Checkpoint) !VisionTower {
        var v: VisionTower = .{ .gpa = gpa, .d = d };
        errdefer v.deinit();

        v.patch_w = try v.takeBf16(ck, "visual.patch_embed.proj.weight", vis_hidden * vis_patch_in);
        v.patch_b = try v.takeBf16(ck, "visual.patch_embed.proj.bias", vis_hidden);
        const tp = try ck.get("visual.pos_embed.weight");
        if (tp.dtype != .bf16 or tp.bytes.len != vis_pos_grid * vis_pos_grid * vis_hidden * 2) return error.UnexpectedTensor;
        v.pos_embed_host = try gpa.alloc(u16, vis_pos_grid * vis_pos_grid * vis_hidden);
        @memcpy(std.mem.sliceAsBytes(v.pos_embed_host), tp.bytes);

        var nb: [128]u8 = undefined;
        for (0..vis_depth) |i| {
            v.blocks[i] = .{
                .norm1_w = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.norm1.weight", .{i}), vis_hidden),
                .norm1_b = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.norm1.bias", .{i}), vis_hidden),
                .norm2_w = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.norm2.weight", .{i}), vis_hidden),
                .norm2_b = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.norm2.bias", .{i}), vis_hidden),
                .qkv_w = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.qkv.weight", .{i}), vis_hidden * 3 * vis_hidden),
                .qkv_b = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.qkv.bias", .{i}), vis_hidden * 3),
                .proj_w = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.proj.weight", .{i}), vis_hidden * vis_hidden),
                .proj_b = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.attn.proj.bias", .{i}), vis_hidden),
                .fc1_w = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.linear_fc1.weight", .{i}), vis_inter * vis_hidden),
                .fc1_b = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.linear_fc1.bias", .{i}), vis_inter),
                .fc2_w = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.linear_fc2.weight", .{i}), vis_hidden * vis_inter),
                .fc2_b = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.blocks.{d}.mlp.linear_fc2.bias", .{i}), vis_hidden),
            };
        }
        v.merger = .{
            .norm_w = try v.takeBf16(ck, "visual.merger.norm.weight", vis_hidden),
            .norm_b = try v.takeBf16(ck, "visual.merger.norm.bias", vis_hidden),
            .fc1_w = try v.takeBf16(ck, "visual.merger.linear_fc1.weight", vis_merge_dim * vis_merge_dim),
            .fc1_b = try v.takeBf16(ck, "visual.merger.linear_fc1.bias", vis_merge_dim),
            .fc2_w = try v.takeBf16(ck, "visual.merger.linear_fc2.weight", lm_hidden * vis_merge_dim),
            .fc2_b = try v.takeBf16(ck, "visual.merger.linear_fc2.bias", lm_hidden),
        };
        for (0..3) |di| {
            v.deepstack[di] = .{
                .norm_w = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.deepstack_merger_list.{d}.norm.weight", .{di}), vis_merge_dim),
                .norm_b = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.deepstack_merger_list.{d}.norm.bias", .{di}), vis_merge_dim),
                .fc1_w = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.deepstack_merger_list.{d}.linear_fc1.weight", .{di}), vis_merge_dim * vis_merge_dim),
                .fc1_b = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.deepstack_merger_list.{d}.linear_fc1.bias", .{di}), vis_merge_dim),
                .fc2_w = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.deepstack_merger_list.{d}.linear_fc2.weight", .{di}), lm_hidden * vis_merge_dim),
                .fc2_b = try v.takeBf16(ck, try std.fmt.bufPrint(&nb, "visual.deepstack_merger_list.{d}.linear_fc2.bias", .{di}), lm_hidden),
            };
        }
        return v;
    }

    pub fn deinit(v: *VisionTower) void {
        if (v.pos_embed_host.len > 0) v.gpa.free(v.pos_embed_host);
        for (v.buffers.items) |*b| b.free();
        v.buffers.deinit(v.gpa);
    }

    fn runBiasAct(tk: *const TeKernels, stream: cuda.Stream, x: u64, bias: u64, rows: usize, cols: usize, act: i32) !void {
        var a: cuda.Args = .{};
        a.add(x);
        a.add(bias);
        a.add(@as(c_int, @intCast(rows)));
        a.add(@as(c_int, @intCast(cols)));
        a.add(@as(c_int, @intCast(act)));
        const gx: u32 = @intCast((cols + 255) / 256);
        try cuda.launch.launch(tk.bias_act, .{ .grid = .{ .x = gx, .y = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
    }

    fn runMerger(
        v: *const VisionTower,
        tk: *const TeKernels,
        gemms: *cuda.vit.Gemms,
        stream: cuda.Stream,
        mw: MergerW,
        x_in: u64,
        tmp_norm: u64,
        tmp_fc1: u64,
        n_patches: usize,
        n_merged: usize,
        post_shuffle_norm: bool,
    ) !cuda.DeviceBuffer {
        var out = try cuda.DeviceBuffer.alloc(v.d, n_merged * lm_hidden * 2);
        errdefer out.free();
        {
            const rows = if (post_shuffle_norm) n_merged else n_patches;
            const dim = if (post_shuffle_norm) vis_merge_dim else vis_hidden;
            var a: cuda.Args = .{};
            for ([_]u64{ x_in, mw.norm_w, mw.norm_b, tmp_norm }) |p| a.add(p);
            a.add(@as(c_int, @intCast(rows)));
            a.add(@as(c_int, @intCast(dim)));
            a.add(eps);
            try cuda.launch.launch(tk.layernorm, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
        }
        try gemms.run(stream, tmp_norm, mw.fc1_w, tmp_fc1, n_merged, vis_merge_dim, vis_merge_dim, .bf16);
        try runBiasAct(tk, stream, tmp_fc1, mw.fc1_b, n_merged, vis_merge_dim, 2); // exact GELU
        try gemms.run(stream, tmp_fc1, mw.fc2_w, out.ptr, n_merged, lm_hidden, vis_merge_dim, .bf16);
        try runBiasAct(tk, stream, out.ptr, mw.fc2_b, n_merged, lm_hidden, 0);
        return out;
    }

    /// Encode single RGB image `[H, W, 3]` f32 in `[0, 1]` -> VisionOut (merged + 3 DeepStack tensors on GPU).
    pub fn encodeImage(
        v: *const VisionTower,
        tk: *const TeKernels,
        gemms: *cuda.vit.Gemms,
        stream: cuda.Stream,
        img_hwc01: []const f32,
        height: usize,
        width: usize,
    ) !VisionOut {
        const factor: usize = vis_patch_size * vis_merge_size; // 32
        var h_bar: usize = @max(factor, ((height + factor / 2) / factor) * factor);
        var w_bar: usize = @max(factor, ((width + factor / 2) / factor) * factor);
        if (h_bar * w_bar > 12845056) {
            const beta = @sqrt(@as(f64, @floatFromInt(height * width)) / 12845056.0);
            h_bar = @max(factor, @as(usize, @intFromFloat(@floor(@as(f64, @floatFromInt(height)) / beta / @as(f64, factor)))) * factor);
            w_bar = @max(factor, @as(usize, @intFromFloat(@floor(@as(f64, @floatFromInt(width)) / beta / @as(f64, factor)))) * factor);
        }

        const resized = try v.gpa.alloc(f32, h_bar * w_bar * 3);
        defer v.gpa.free(resized);
        if (h_bar == height and w_bar == width) {
            for (img_hwc01, resized) |x, *d| d.* = (x - 0.5) * 2.0;
        } else {
            const sy = @as(f64, @floatFromInt(height)) / @as(f64, @floatFromInt(h_bar));
            const sx = @as(f64, @floatFromInt(width)) / @as(f64, @floatFromInt(w_bar));
            for (0..h_bar) |y| {
                const fy = (@as(f64, @floatFromInt(y)) + 0.5) * sy - 0.5;
                const y0: usize = @intFromFloat(@max(0.0, @floor(fy)));
                const y1: usize = @min(height - 1, y0 + 1);
                const wy: f32 = @floatCast(@max(0.0, fy - @floor(fy)));
                for (0..w_bar) |x| {
                    const fx = (@as(f64, @floatFromInt(x)) + 0.5) * sx - 0.5;
                    const x0: usize = @intFromFloat(@max(0.0, @floor(fx)));
                    const x1: usize = @min(width - 1, x0 + 1);
                    const wx: f32 = @floatCast(@max(0.0, fx - @floor(fx)));
                    for (0..3) |c| {
                        const v00 = img_hwc01[(y0 * width + x0) * 3 + c];
                        const v01 = img_hwc01[(y0 * width + x1) * 3 + c];
                        const v10 = img_hwc01[(y1 * width + x0) * 3 + c];
                        const v11 = img_hwc01[(y1 * width + x1) * 3 + c];
                        const val = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                        resized[(y * w_bar + x) * 3 + c] = (val - 0.5) * 2.0;
                    }
                }
            }
        }

        const gh = h_bar / vis_patch_size;
        const gw = w_bar / vis_patch_size;
        const mh = gh / vis_merge_size;
        const mw = gw / vis_merge_size;
        const n_patches = gh * gw;
        const n_merged = mh * mw;

        const patches_h = try v.gpa.alloc(u16, n_patches * vis_patch_in);
        defer v.gpa.free(patches_h);
        var p_idx: usize = 0;
        for (0..mh) |bh| {
            for (0..mw) |bw| {
                for (0..vis_merge_size) |mr| {
                    const gy = bh * vis_merge_size + mr;
                    for (0..vis_merge_size) |mc| {
                        const gx = bw * vis_merge_size + mc;
                        const dst = patches_h[p_idx * vis_patch_in .. (p_idx + 1) * vis_patch_in];
                        var k: usize = 0;
                        for (0..3) |c| {
                            for (0..2) |_| {
                                for (0..vis_patch_size) |py| {
                                    const iy = gy * vis_patch_size + py;
                                    for (0..vis_patch_size) |px| {
                                        const ix = gx * vis_patch_size + px;
                                        dst[k] = f32ToBf16(resized[(iy * w_bar + ix) * 3 + c]);
                                        k += 1;
                                    }
                                }
                            }
                        }
                        p_idx += 1;
                    }
                }
            }
        }

        const pos_h = try v.gpa.alloc(u16, n_patches * vis_hidden);
        defer v.gpa.free(pos_h);
        const half_d = vis_head_dim / 2;
        const rope_h = try v.gpa.alloc(f32, 2 * n_patches * half_d);
        defer v.gpa.free(rope_h);
        const cos_h = rope_h[0 .. n_patches * half_d];
        const sin_h = rope_h[n_patches * half_d .. 2 * n_patches * half_d];

        var inv_freq: [18]f64 = undefined;
        for (0..18) |j| inv_freq[j] = 1.0 / std.math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * j)) / 36.0);

        const max_g: f64 = @floatFromInt(vis_pos_grid - 1);
        p_idx = 0;
        for (0..mh) |bh| {
            for (0..mw) |bw| {
                for (0..vis_merge_size) |mr| {
                    const gy = bh * vis_merge_size + mr;
                    const fy = if (gh > 1) @as(f64, @floatFromInt(gy)) * max_g / @as(f64, @floatFromInt(gh - 1)) else 0.0;
                    const y0: usize = @intFromFloat(@floor(fy));
                    const y1: usize = @min(vis_pos_grid - 1, y0 + 1);
                    const dh: f32 = @floatCast(fy - @floor(fy));
                    for (0..vis_merge_size) |mc| {
                        const gx = bw * vis_merge_size + mc;
                        const fx = if (gw > 1) @as(f64, @floatFromInt(gx)) * max_g / @as(f64, @floatFromInt(gw - 1)) else 0.0;
                        const x0: usize = @intFromFloat(@floor(fx));
                        const x1: usize = @min(vis_pos_grid - 1, x0 + 1);
                        const dw_f: f32 = @floatCast(fx - @floor(fx));

                        const w00 = (1.0 - dh) * (1.0 - dw_f);
                        const w01 = (1.0 - dh) * dw_f;
                        const w10 = dh * (1.0 - dw_f);
                        const w11 = dh * dw_f;
                        const r00 = v.pos_embed_host[(y0 * vis_pos_grid + x0) * vis_hidden ..][0..vis_hidden];
                        const r01 = v.pos_embed_host[(y0 * vis_pos_grid + x1) * vis_hidden ..][0..vis_hidden];
                        const r10 = v.pos_embed_host[(y1 * vis_pos_grid + x0) * vis_hidden ..][0..vis_hidden];
                        const r11 = v.pos_embed_host[(y1 * vis_pos_grid + x1) * vis_hidden ..][0..vis_hidden];
                        const dst = pos_h[p_idx * vis_hidden .. (p_idx + 1) * vis_hidden];
                        for (0..vis_hidden) |c| {
                            const val = bf16ToF32(r00[c]) * w00 + bf16ToF32(r01[c]) * w01 + bf16ToF32(r10[c]) * w10 + bf16ToF32(r11[c]) * w11;
                            dst[c] = f32ToBf16(val);
                        }
                        for (0..18) |j| {
                            const ay: f32 = @floatCast(@as(f64, @floatFromInt(gy)) * inv_freq[j]);
                            const ax: f32 = @floatCast(@as(f64, @floatFromInt(gx)) * inv_freq[j]);
                            cos_h[p_idx * half_d + j] = @cos(ay);
                            sin_h[p_idx * half_d + j] = @sin(ay);
                            cos_h[p_idx * half_d + 18 + j] = @cos(ax);
                            sin_h[p_idx * half_d + 18 + j] = @sin(ax);
                        }
                        p_idx += 1;
                    }
                }
            }
        }

        var patches_d = try cuda.DeviceBuffer.fromHost(v.d, std.mem.sliceAsBytes(patches_h));
        defer patches_d.free();
        var pos_d = try cuda.DeviceBuffer.fromHost(v.d, std.mem.sliceAsBytes(pos_h));
        defer pos_d.free();
        var rope_d = try cuda.DeviceBuffer.fromHost(v.d, std.mem.sliceAsBytes(rope_h));
        defer rope_d.free();
        var x_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 2);
        defer x_d.free();
        var xn_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 2);
        defer xn_d.free();
        var qkv_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 3 * 2);
        defer qkv_d.free();
        var q_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 2);
        defer q_d.free();
        var k_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 2);
        defer k_d.free();
        var v_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 2);
        defer v_d.free();
        var attn_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 2);
        defer attn_d.free();
        var mlp_d = try cuda.DeviceBuffer.alloc(v.d, @max(n_patches * vis_inter, n_merged * vis_merge_dim) * 2);
        defer mlp_d.free();
        var qh_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 2);
        defer qh_d.free();
        var kh_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 2);
        defer kh_d.free();
        var vh_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_hidden * 2);
        defer vh_d.free();
        var scores_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * n_patches * 2);
        defer scores_d.free();
        var vt_d = try cuda.DeviceBuffer.alloc(v.d, n_patches * vis_head_dim * 2);
        defer vt_d.free();

        try gemms.run(stream, patches_d.ptr, v.patch_w, x_d.ptr, n_patches, vis_hidden, vis_patch_in, .bf16);
        try runBiasAct(tk, stream, x_d.ptr, v.patch_b, n_patches, vis_hidden, 0);
        {
            const cnt = n_patches * vis_hidden;
            var a: cuda.Args = .{};
            a.add(x_d.ptr);
            a.add(pos_d.ptr);
            a.add(@as(i64, @intCast(cnt)));
            try cuda.launch.launch(tk.add_bf16, .{ .grid = .{ .x = @intCast((cnt / 2 + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
        }

        const cos_ptr = rope_d.ptr;
        const sin_ptr = rope_d.ptr + n_patches * half_d * 4;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(vis_head_dim)));
        var ds_out: [3]cuda.DeviceBuffer = .{
            .{ .d = v.d, .ptr = 0, .len = 0 },
            .{ .d = v.d, .ptr = 0, .len = 0 },
            .{ .d = v.d, .ptr = 0, .len = 0 },
        };
        errdefer for (&ds_out) |*b| b.free();

        for (0..vis_depth) |li| {
            const b = v.blocks[li];
            {
                var a: cuda.Args = .{};
                for ([_]u64{ x_d.ptr, b.norm1_w, b.norm1_b, xn_d.ptr }) |p| a.add(p);
                a.add(@as(c_int, @intCast(n_patches)));
                a.add(@as(c_int, @intCast(vis_hidden)));
                a.add(eps);
                try cuda.launch.launch(tk.layernorm, .{ .grid = .{ .x = @intCast(n_patches) }, .block = .{ .x = 256 } }, stream, &a);
            }
            try gemms.run(stream, xn_d.ptr, b.qkv_w, qkv_d.ptr, n_patches, vis_hidden * 3, vis_hidden, .bf16);
            {
                var a: cuda.Args = .{};
                for ([_]u64{ qkv_d.ptr, b.qkv_b, cos_ptr, sin_ptr, q_d.ptr, k_d.ptr, v_d.ptr }) |p| a.add(p);
                a.add(@as(c_int, @intCast(n_patches)));
                a.add(@as(c_int, @intCast(vis_heads)));
                a.add(@as(c_int, @intCast(vis_head_dim)));
                try cuda.launch.launch(tk.vis_qkv_rope, .{ .grid = .{ .x = @intCast(n_patches), .y = vis_heads }, .block = .{ .x = half_d } }, stream, &a);
            }
            // Fast Tensor-Core BF16 vision attention per head: [S,72] @ [S,72]^T -> softmax -> @ [S,72] (~25 ms total!)
            for ([_][2]u64{ .{ q_d.ptr, qh_d.ptr }, .{ k_d.ptr, kh_d.ptr }, .{ v_d.ptr, vh_d.ptr } }) |pr| {
                var ta: cuda.Args = .{};
                ta.add(pr[0]);
                ta.add(pr[1]);
                ta.add(@as(c_int, @intCast(n_patches)));
                ta.add(@as(c_int, @intCast(vis_heads)));
                ta.add(@as(c_int, @intCast(vis_head_dim)));
                ta.add(@as(c_int, 0));
                try cuda.launch.launch(tk.transpose_shd, .{ .grid = .{ .x = @intCast(n_patches), .y = vis_heads }, .block = .{ .x = vis_head_dim } }, stream, &ta);
            }
            const hd_bytes = n_patches * vis_head_dim * 2;
            for (0..vis_heads) |hi| {
                const q_ptr = qh_d.ptr + hi * hd_bytes;
                const k_ptr = kh_d.ptr + hi * hd_bytes;
                const v_ptr = vh_d.ptr + hi * hd_bytes;
                try gemms.run(stream, q_ptr, k_ptr, scores_d.ptr, n_patches, n_patches, vis_head_dim, .bf16);
                {
                    var sa: cuda.Args = .{};
                    sa.add(scores_d.ptr);
                    sa.add(@as(c_int, @intCast(n_patches)));
                    sa.add(@as(c_int, @intCast(n_patches)));
                    sa.add(scale);
                    sa.add(@as(c_int, 0));
                    try cuda.launch.launch(tk.softmax_scale, .{ .grid = .{ .x = @intCast(n_patches) }, .block = .{ .x = 256 } }, stream, &sa);
                }
                {
                    var ta: cuda.Args = .{};
                    ta.add(v_ptr);
                    ta.add(vt_d.ptr);
                    ta.add(@as(c_int, @intCast(n_patches)));
                    ta.add(@as(c_int, @intCast(vis_head_dim)));
                    try cuda.launch.launch(tk.transpose_2d, .{ .grid = .{ .x = @intCast((vis_head_dim + 15) / 16), .y = @intCast((n_patches + 15) / 16) }, .block = .{ .x = 16, .y = 16 } }, stream, &ta);
                }
                try gemms.run(stream, scores_d.ptr, vt_d.ptr, q_ptr, n_patches, vis_head_dim, n_patches, .bf16);
            }
            {
                var ta: cuda.Args = .{};
                ta.add(qh_d.ptr);
                ta.add(attn_d.ptr);
                ta.add(@as(c_int, @intCast(n_patches)));
                ta.add(@as(c_int, @intCast(vis_heads)));
                ta.add(@as(c_int, @intCast(vis_head_dim)));
                ta.add(@as(c_int, 1));
                try cuda.launch.launch(tk.transpose_shd, .{ .grid = .{ .x = @intCast(n_patches), .y = vis_heads }, .block = .{ .x = vis_head_dim } }, stream, &ta);
            }
            try gemms.run(stream, attn_d.ptr, b.proj_w, xn_d.ptr, n_patches, vis_hidden, vis_hidden, .bf16);
            try runBiasAct(tk, stream, xn_d.ptr, b.proj_b, n_patches, vis_hidden, 0);
            {
                const cnt = n_patches * vis_hidden;
                var a: cuda.Args = .{};
                a.add(x_d.ptr);
                a.add(xn_d.ptr);
                a.add(@as(i64, @intCast(cnt)));
                try cuda.launch.launch(tk.add_bf16, .{ .grid = .{ .x = @intCast((cnt / 2 + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
            }
            {
                var a: cuda.Args = .{};
                for ([_]u64{ x_d.ptr, b.norm2_w, b.norm2_b, xn_d.ptr }) |p| a.add(p);
                a.add(@as(c_int, @intCast(n_patches)));
                a.add(@as(c_int, @intCast(vis_hidden)));
                a.add(eps);
                try cuda.launch.launch(tk.layernorm, .{ .grid = .{ .x = @intCast(n_patches) }, .block = .{ .x = 256 } }, stream, &a);
            }
            try gemms.run(stream, xn_d.ptr, b.fc1_w, mlp_d.ptr, n_patches, vis_inter, vis_hidden, .bf16);
            try runBiasAct(tk, stream, mlp_d.ptr, b.fc1_b, n_patches, vis_inter, 1);
            try gemms.run(stream, mlp_d.ptr, b.fc2_w, xn_d.ptr, n_patches, vis_hidden, vis_inter, .bf16);
            try runBiasAct(tk, stream, xn_d.ptr, b.fc2_b, n_patches, vis_hidden, 0);
            {
                const cnt = n_patches * vis_hidden;
                var a: cuda.Args = .{};
                a.add(x_d.ptr);
                a.add(xn_d.ptr);
                a.add(@as(i64, @intCast(cnt)));
                try cuda.launch.launch(tk.add_bf16, .{ .grid = .{ .x = @intCast((cnt / 2 + 255) / 256) }, .block = .{ .x = 256 } }, stream, &a);
            }
            for (deepstack_layers, 0..) |dl, di| {
                if (li == dl) {
                    ds_out[di] = try v.runMerger(tk, gemms, stream, v.deepstack[di], x_d.ptr, xn_d.ptr, mlp_d.ptr, n_patches, n_merged, true);
                }
            }
        }

        const merged = try v.runMerger(tk, gemms, stream, v.merger, x_d.ptr, xn_d.ptr, mlp_d.ptr, n_patches, n_merged, false);
        return .{ .merged = merged, .deepstack = ds_out, .grid_h = gh, .grid_w = gw, .n_merged = n_merged };
    }
};
