//! Native CUDA MiniMax-H3 BigVGAN 32 kHz Stereo Audio VAE decoder (FP32, [C, S, L] layout).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lt = cuda.cublaslt;

pub const latent_channels: usize = 32;
pub const stereo_channels: usize = 2;
pub const samples_per_latent: usize = 800;
pub const sample_rate: u32 = 32000;

const num_upsamples: usize = 7;
const num_kernels: usize = 3;
const num_dilations: usize = 3;
const upsample_rates = [num_upsamples]usize{ 5, 5, 2, 2, 2, 2, 2 };
const upsample_kernels = [num_upsamples]usize{ 9, 9, 4, 4, 4, 4, 4 };
const res_kernels = [num_kernels]usize{ 3, 7, 11 };
const res_dilations = [num_dilations]usize{ 1, 3, 5 };

const Conv1d = struct {
    w: u64, // [c_out, c_in * k] f32
    b: u64, // [c_out] f32 or 0
    c_in: usize,
    c_out: usize,
    k: usize,
    dil: usize,
    pad: usize,
};

const ConvT1d = struct {
    w: u64, // [c_in, c_out * k] f32
    b: u64, // [c_out] f32
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
};

const Act1d = struct {
    alpha: u64,
    beta: u64,
    f_up: u64,
    f_down: u64,
};

const AmpBlock = struct {
    convs1: [num_dilations]Conv1d,
    convs2: [num_dilations]Conv1d,
    acts: [num_dilations * 2]Act1d,
};

const GemmKey = struct {
    m: u64,
    n: u64,
    k: u64,
    tb_t: bool,
};

const Kernels = struct {
    mod: cuda.Module,
    denorm_stereo: cuda.Function,
    im2col1d: cuda.Function,
    col2im1d_bias: cuda.Function,
    bias_res_clamp: cuda.Function,
    avg3: cuda.Function,
    act1d_snake_beta: cuda.Function,

    fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.h3_audio_vae);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .denorm_stereo = try mod.function("tf_h3_audio_denorm_stereo"),
            .im2col1d = try mod.function("tf_h3_audio_im2col1d"),
            .col2im1d_bias = try mod.function("tf_h3_audio_col2im1d_bias"),
            .bias_res_clamp = try mod.function("tf_h3_audio_bias_res_clamp"),
            .avg3 = try mod.function("tf_h3_audio_avg3"),
            .act1d_snake_beta = try mod.function("tf_h3_audio_act1d_snake_beta"),
        };
    }

    fn unload(k: *Kernels) void {
        k.mod.unload();
    }
};

fn ceilDiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

fn cInt(v: usize) c_int {
    return @intCast(v);
}

pub const AudioVae = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: Kernels,
    lt_lib: lt.Library,
    lt_handle: lt.Handle,
    lt_ws: cuda.DeviceBuffer,
    gemm_cache: std.AutoHashMapUnmanaged(GemmKey, lt.Gemm) = .empty,
    ck: core.Checkpoint,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,

    latents_mean: u64 = 0,
    latents_std: u64 = 0,
    dec_in_proj: Conv1d = undefined,
    conv_pre: Conv1d = undefined,
    ups: [num_upsamples]ConvT1d = undefined,
    resblocks: [num_upsamples * num_kernels]AmpBlock = undefined,
    act_post: Act1d = undefined,
    conv_post: Conv1d = undefined,

    // Reusable scratch buffers grown lazily to max latent length T.
    cap_t: usize = 0,
    z_in_dev: cuda.DeviceBuffer,
    cur_a: cuda.DeviceBuffer,
    cur_b: cuda.DeviceBuffer,
    rb_out: [num_kernels]cuda.DeviceBuffer,
    rb_tmp1: cuda.DeviceBuffer,
    rb_tmp2: cuda.DeviceBuffer,
    col_buf: cuda.DeviceBuffer,

    const lt_ws_bytes: usize = 32 << 20;

    fn takeF32(v: *AudioVae, name: []const u8, expected_elems: usize) !u64 {
        const t = try v.ck.get(name);
        if (t.dtype != .f32 or t.bytes.len != expected_elems * 4) {
            std.log.err("h3_audio_vae: tensor {s} mismatch (dtype={s}, bytes={d}, want={d})", .{
                name, @tagName(t.dtype), t.bytes.len, expected_elems * 4,
            });
            return error.UnexpectedTensor;
        }
        const b = try cuda.DeviceBuffer.fromHost(v.d, t.bytes);
        errdefer {
            var o = b;
            o.free();
        }
        try v.buffers.append(v.gpa, b);
        v.bytes += b.len;
        return b.ptr;
    }

    fn takeConv1d(v: *AudioVae, prefix: []const u8, c_in: usize, c_out: usize, k: usize, dil: usize, has_bias: bool) !Conv1d {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        const w = try v.takeF32(try std.fmt.bufPrint(&b0, "{s}.weight", .{prefix}), c_out * c_in * k);
        const b = if (has_bias)
            try v.takeF32(try std.fmt.bufPrint(&b1, "{s}.bias", .{prefix}), c_out)
        else
            0;
        return .{ .w = w, .b = b, .c_in = c_in, .c_out = c_out, .k = k, .dil = dil, .pad = (k * dil - dil) / 2 };
    }

    fn takeConvT1d(v: *AudioVae, prefix: []const u8, c_in: usize, c_out: usize, k: usize, stride: usize) !ConvT1d {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .w = try v.takeF32(try std.fmt.bufPrint(&b0, "{s}.weight", .{prefix}), c_in * c_out * k),
            .b = try v.takeF32(try std.fmt.bufPrint(&b1, "{s}.bias", .{prefix}), c_out),
            .c_in = c_in,
            .c_out = c_out,
            .k = k,
            .stride = stride,
            .pad = (k - stride) / 2,
        };
    }

    fn takeAct1d(v: *AudioVae, prefix: []const u8, ch: usize) !Act1d {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        var b3: [160]u8 = undefined;
        return .{
            .alpha = try v.takeF32(try std.fmt.bufPrint(&b0, "{s}.act.alpha", .{prefix}), ch),
            .beta = try v.takeF32(try std.fmt.bufPrint(&b1, "{s}.act.beta", .{prefix}), ch),
            .f_up = try v.takeF32(try std.fmt.bufPrint(&b2, "{s}.upsample.filter", .{prefix}), 12),
            .f_down = try v.takeF32(try std.fmt.bufPrint(&b3, "{s}.downsample.lowpass.filter", .{prefix}), 12),
        };
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, path: []const u8) !*AudioVae {
        const d = ctx.d;
        var stream = try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var k = try Kernels.load(d);
        errdefer k.unload();
        var lt_lib = try lt.Library.open();
        errdefer lt_lib.close();
        const lt_handle = try lt.createHandle(&lt_lib);
        errdefer _ = lt_lib.api.cublasLtDestroy(lt_handle);
        var lt_ws = try cuda.DeviceBuffer.alloc(d, lt_ws_bytes);
        errdefer lt_ws.free();

        const v = try gpa.create(AudioVae);
        errdefer gpa.destroy(v);
        const empty = cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
        v.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .k = k,
            .lt_lib = lt_lib,
            .lt_handle = lt_handle,
            .lt_ws = lt_ws,
            .ck = .{ .gpa = gpa, .io = io },
            .z_in_dev = empty,
            .cur_a = empty,
            .cur_b = empty,
            .rb_out = .{ empty, empty, empty },
            .rb_tmp1 = empty,
            .rb_tmp2 = empty,
            .col_buf = empty,
        };
        errdefer v.deinitInner();

        try v.ck.add(std.fs.path.dirname(path) orelse ".", std.fs.path.basename(path));
        v.latents_mean = try v.takeF32("latents_mean", latent_channels);
        v.latents_std = try v.takeF32("latents_std", latent_channels);
        v.dec_in_proj = try v.takeConv1d("dec_in_proj", 32, 2048, 1, 1, true);
        v.conv_pre = try v.takeConv1d("decoder.conv_pre", 2048, 1024, 7, 1, true);

        var pbuf: [160]u8 = undefined;
        for (0..num_upsamples) |i| {
            const c_in = @as(usize, 1024) >> @intCast(i);
            const c_out = c_in >> 1;
            const up_pfx = try std.fmt.bufPrint(&pbuf, "decoder.ups.{d}.0", .{i});
            v.ups[i] = try v.takeConvT1d(up_pfx, c_in, c_out, upsample_kernels[i], upsample_rates[i]);
            for (0..num_kernels) |j| {
                const rb_idx = i * num_kernels + j;
                const ks = res_kernels[j];
                var blk: AmpBlock = undefined;
                for (0..num_dilations) |di| {
                    blk.convs1[di] = try v.takeConv1d(
                        try std.fmt.bufPrint(&pbuf, "decoder.resblocks.{d}.convs1.{d}", .{ rb_idx, di }),
                        c_out,
                        c_out,
                        ks,
                        res_dilations[di],
                        true,
                    );
                    blk.convs2[di] = try v.takeConv1d(
                        try std.fmt.bufPrint(&pbuf, "decoder.resblocks.{d}.convs2.{d}", .{ rb_idx, di }),
                        c_out,
                        c_out,
                        ks,
                        1,
                        true,
                    );
                }
                for (0..num_dilations * 2) |ai| {
                    blk.acts[ai] = try v.takeAct1d(
                        try std.fmt.bufPrint(&pbuf, "decoder.resblocks.{d}.activations.{d}", .{ rb_idx, ai }),
                        c_out,
                    );
                }
                v.resblocks[rb_idx] = blk;
            }
        }
        v.act_post = try v.takeAct1d("decoder.activation_post", 8);
        v.conv_post = try v.takeConv1d("decoder.conv_post", 8, 1, 7, 1, false);
        return v;
    }

    fn deinitInner(v: *AudioVae) void {
        var it = v.gemm_cache.valueIterator();
        while (it.next()) |g| g.deinit();
        v.gemm_cache.deinit(v.gpa);
        v.col_buf.free();
        v.rb_tmp2.free();
        v.rb_tmp1.free();
        for (&v.rb_out) |*b| b.free();
        v.cur_b.free();
        v.cur_a.free();
        v.z_in_dev.free();
        for (v.buffers.items) |*b| b.free();
        v.buffers.deinit(v.gpa);
        v.ck.close();
        v.lt_ws.free();
        _ = v.lt_lib.api.cublasLtDestroy(v.lt_handle);
        v.lt_lib.close();
        v.k.unload();
        v.stream.deinit();
    }

    pub fn deinit(v: *AudioVae) void {
        const gpa = v.gpa;
        v.deinitInner();
        gpa.destroy(v);
    }

    fn ensureScratch(v: *AudioVae, t_lat: usize) !void {
        if (t_lat <= v.cap_t) return;
        v.col_buf.free();
        v.rb_tmp2.free();
        v.rb_tmp1.free();
        for (&v.rb_out) |*b| b.free();
        v.cur_b.free();
        v.cur_a.free();
        v.z_in_dev.free();

        // Peak tensor size across stages: Stage 1..6 all have C * L = 6400 * T * S floats.
        const max_feat = @as(usize, 6400) * stereo_channels * t_lat * 4;
        // Peak im2col size: C * L * K(11) = 70400 * T * S floats (112 MB at T=200).
        const max_col = @as(usize, 70400) * stereo_channels * t_lat * 4;
        v.z_in_dev = try cuda.DeviceBuffer.alloc(v.d, latent_channels * stereo_channels * t_lat * 4);
        v.cur_a = try cuda.DeviceBuffer.alloc(v.d, max_feat);
        v.cur_b = try cuda.DeviceBuffer.alloc(v.d, max_feat);
        for (&v.rb_out) |*b| b.* = try cuda.DeviceBuffer.alloc(v.d, max_feat);
        v.rb_tmp1 = try cuda.DeviceBuffer.alloc(v.d, max_feat);
        v.rb_tmp2 = try cuda.DeviceBuffer.alloc(v.d, max_feat);
        v.col_buf = try cuda.DeviceBuffer.alloc(v.d, max_col);
        v.cap_t = t_lat;
    }

    fn runGemm(v: *AudioVae, a: u64, b: u64, c: u64, m: usize, n: usize, k_dim: usize, tb_t: bool) !void {
        const key: GemmKey = .{ .m = m, .n = n, .k = k_dim, .tb_t = tb_t };
        const entry = try v.gemm_cache.getOrPut(v.gpa, key);
        if (!entry.found_existing) {
            errdefer _ = v.gemm_cache.remove(key);
            entry.value_ptr.* = try lt.Gemm.init(&v.lt_lib, v.lt_handle, .{
                .ta = .n,
                .tb = if (tb_t) .t else .n,
                .m = m,
                .n = n,
                .k = k_dim,
                .a = .f32,
                .b = .f32,
                .c = .f32,
                .lda = m,
                .ldb = if (tb_t) n else k_dim,
                .ldc = m,
            }, v.lt_ws.len);
        }
        try entry.value_ptr.run(1.0, a, b, 0.0, c, v.lt_ws.ptr, v.lt_ws.len, v.stream.handle);
    }

    fn runAct1d(v: *AudioVae, x: u64, out: u64, act: Act1d, c: usize, l: usize) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ x, out, act.alpha, act.beta, act.f_up, act.f_down }) |p| args.add(p);
        args.add(cInt(c));
        args.add(cInt(stereo_channels));
        args.add(cInt(l));
        try cuda.launch.launch(v.k.act1d_snake_beta, .{
            .grid = .{ .x = ceilDiv(l, 256), .y = @intCast(c * stereo_channels) },
            .block = .{ .x = 256 },
        }, v.stream, &args);
    }

    fn runConv1d(v: *AudioVae, conv: Conv1d, x: u64, y: u64, res: u64, l: usize, do_clamp: bool) !void {
        const sl = stereo_channels * l;
        const x_mat = if (conv.k == 1 and conv.dil == 1 and conv.pad == 0) x else blk: {
            var a: cuda.Args = .{};
            a.add(x);
            a.add(v.col_buf.ptr);
            a.add(cInt(conv.c_in));
            a.add(cInt(stereo_channels));
            a.add(cInt(l));
            a.add(cInt(conv.k));
            a.add(cInt(conv.dil));
            a.add(cInt(conv.pad));
            try cuda.launch.launch(v.k.im2col1d, .{
                .grid = .{ .x = ceilDiv(l, 256), .y = @intCast(conv.c_in * stereo_channels) },
                .block = .{ .x = 256 },
            }, v.stream, &a);
            break :blk v.col_buf.ptr;
        };
        try v.runGemm(x_mat, conv.w, y, sl, conv.c_out, conv.c_in * conv.k, false);
        if (conv.b != 0 or res != 0 or do_clamp) {
            var a: cuda.Args = .{};
            a.add(y);
            a.add(conv.b);
            a.add(res);
            a.add(cInt(conv.c_out));
            a.add(cInt(stereo_channels));
            a.add(cInt(l));
            a.add(@as(c_int, if (do_clamp) 1 else 0));
            try cuda.launch.launch(v.k.bias_res_clamp, .{
                .grid = .{ .x = ceilDiv(l, 256), .y = @intCast(conv.c_out * stereo_channels) },
                .block = .{ .x = 256 },
            }, v.stream, &a);
        }
    }

    fn runConvT1d(v: *AudioVae, up: ConvT1d, x: u64, y: u64, l_in: usize) !void {
        const sl_in = stereo_channels * l_in;
        try v.runGemm(x, up.w, v.col_buf.ptr, sl_in, up.c_out * up.k, up.c_in, true);
        const l_out = l_in * up.stride;
        var a: cuda.Args = .{};
        a.add(v.col_buf.ptr);
        a.add(up.b);
        a.add(y);
        a.add(cInt(up.c_out));
        a.add(cInt(stereo_channels));
        a.add(cInt(l_in));
        a.add(cInt(up.k));
        a.add(cInt(up.stride));
        a.add(cInt(up.pad));
        try cuda.launch.launch(v.k.col2im1d_bias, .{
            .grid = .{ .x = ceilDiv(l_out, 256), .y = @intCast(up.c_out * stereo_channels) },
            .block = .{ .x = 256 },
        }, v.stream, &a);
    }

    /// Decode normalized audio latents `[1, 32, 2, T]` (f32) into stereo PCM `[2, T * 800]` (f32 in [-1, 1]).
    pub fn decode(v: *AudioVae, z_host: []const f32, t_lat: usize, out_host: []f32) !void {
        if (z_host.len != latent_channels * stereo_channels * t_lat) return error.InvalidShape;
        const out_samples = stereo_channels * t_lat * samples_per_latent;
        if (out_host.len != out_samples) return error.InvalidShape;
        try v.ensureScratch(t_lat);

        try v.z_in_dev.uploadAsync(0, std.mem.sliceAsBytes(z_host), v.stream.handle);
        {
            const total = latent_channels * stereo_channels * t_lat;
            var a: cuda.Args = .{};
            for ([_]u64{ v.z_in_dev.ptr, v.latents_mean, v.latents_std, v.cur_a.ptr }) |p| a.add(p);
            a.add(cInt(latent_channels));
            a.add(cInt(stereo_channels));
            a.add(cInt(t_lat));
            try cuda.launch.launch(v.k.denorm_stereo, .{ .grid = .{ .x = ceilDiv(total, 256) }, .block = .{ .x = 256 } }, v.stream, &a);
        }

        // dec_in_proj (32 -> 2048, k=1) then conv_pre (2048 -> 1024, k=7).
        try v.runConv1d(v.dec_in_proj, v.cur_a.ptr, v.cur_b.ptr, 0, t_lat, false);
        try v.runConv1d(v.conv_pre, v.cur_b.ptr, v.cur_a.ptr, 0, t_lat, false);

        var cur_l = t_lat;
        for (0..num_upsamples) |i| {
            const up = v.ups[i];
            try v.runConvT1d(up, v.cur_a.ptr, v.cur_b.ptr, cur_l);
            cur_l *= up.stride;
            const ch = up.c_out;
            const elems = ch * stereo_channels * cur_l;

            for (0..num_kernels) |j| {
                const blk = v.resblocks[i * num_kernels + j];
                var x_in = v.cur_b.ptr;
                var x_dst = v.rb_out[j].ptr;
                for (0..num_dilations) |di| {
                    try v.runAct1d(x_in, v.rb_tmp1.ptr, blk.acts[di * 2], ch, cur_l);
                    try v.runConv1d(blk.convs1[di], v.rb_tmp1.ptr, v.rb_tmp2.ptr, 0, cur_l, false);
                    try v.runAct1d(v.rb_tmp2.ptr, v.rb_tmp1.ptr, blk.acts[di * 2 + 1], ch, cur_l);
                    // Write convs2 into a non-aliasing buffer when di > 0 (ping-pong with cur_a)
                    const out_ptr = if (di == 1) v.cur_a.ptr else x_dst;
                    try v.runConv1d(blk.convs2[di], v.rb_tmp1.ptr, out_ptr, x_in, cur_l, false);
                    x_in = out_ptr;
                    _ = &x_dst;
                }
            }
            var a: cuda.Args = .{};
            a.add(v.rb_out[0].ptr);
            a.add(v.rb_out[1].ptr);
            a.add(v.rb_out[2].ptr);
            a.add(v.cur_a.ptr);
            a.add(cInt(elems));
            try cuda.launch.launch(v.k.avg3, .{ .grid = .{ .x = ceilDiv(elems, 256) }, .block = .{ .x = 256 } }, v.stream, &a);
        }

        try v.runAct1d(v.cur_a.ptr, v.cur_b.ptr, v.act_post, 8, cur_l);
        try v.runConv1d(v.conv_post, v.cur_b.ptr, v.cur_a.ptr, 0, cur_l, true);
        try v.cur_a.downloadAsync(0, std.mem.sliceAsBytes(out_host), v.stream.handle);
        try v.stream.synchronize();
    }
};
