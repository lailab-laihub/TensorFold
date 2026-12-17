//! Native CUDA single-frame I2V Video VAE Encoder (EncoderFCN3D collapsed to 2D Conv2d, FP16 Tensor Cores).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lt = cuda.cublaslt;

pub const latents_mean = [24]f32{
    0.858090341091156,    -0.9606591463088989, 1.0661640167236328,   -0.5090325474739075,
    -0.2727581858634949,  -1.3675414323806763, -0.2553254961967468,  -0.26907554268836975,
    -0.5376840829849243,  -0.0464097298681736, 0.6657370328903198,   0.19690127670764923,
    -0.5460608005523682,  -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607,   -1.1206848621368408,  0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942,  0.22864092886447906,  0.7056031823158264,
};

pub const latents_std = [24]f32{
    1.2223774194717407, 1.2767263650894165,  1.68317747116088865, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665,   0.96531379222869875, 1.05698859691619875,
    0.841948926448822,  0.7729952931404114,  1.8955937623977661,  0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745,  0.69362932443618775,
    2.961095094680786,  2.7694199085235595,  3.0496184825897215,  2.1088054180145265,
    3.276226282119751,  3.1627357006073,     2.28168129920959475, 2.6127843856811525,
};

const level_ch = [6]usize{ 128, 256, 256, 512, 512, 1024 };
const level_down = [6]bool{ true, true, true, true, false, false };
const gn_eps: f32 = 1e-6;

const ResBlockW = struct {
    in_c: usize,
    out_c: usize,
    norm1_w: u64,
    norm1_b: u64,
    conv1_w: u64, // [out_c, in_c * 9] f16 (temporal tap t=2!)
    conv1_b: u64,
    norm2_w: u64,
    norm2_b: u64,
    conv2_w: u64, // [out_c, out_c * 9] f16
    conv2_b: u64,
    sc_w: u64 = 0, // [out_c, in_c] f16 if in_c != out_c
    sc_b: u64 = 0,
};

const LevelW = struct {
    blocks: [2]ResBlockW,
    down_w: u64 = 0, // [c, c * 9] f16
    down_b: u64 = 0,
};

const EncKernels = struct {
    mod: cuda.Module,
    norm_img: cuda.Function,
    groupnorm_silu: cuda.Function,
    im2col_reflect: cuda.Function,
    bias_res_hwc_to_chw: cuda.Function,
    chw_to_hwc: cuda.Function,
    finalize_latent: cuda.Function,

    fn load(d: *const cuda.Driver) !EncKernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.h3_video_vae_enc);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .norm_img = try mod.function("tf_h3ve_norm_img_f32_to_f16"),
            .groupnorm_silu = try mod.function("tf_h3ve_groupnorm_silu_f16"),
            .im2col_reflect = try mod.function("tf_h3ve_im2col_reflect_f16"),
            .bias_res_hwc_to_chw = try mod.function("tf_h3ve_bias_res_hwc_to_chw_f16"),
            .chw_to_hwc = try mod.function("tf_h3ve_chw_to_hwc_f16"),
            .finalize_latent = try mod.function("tf_h3ve_finalize_latent_f32"),
        };
    }

    fn unload(k: *EncKernels) void {
        k.mod.unload();
    }
};

const GemmKey = struct { m: usize, n: usize, k: usize };

pub const VideoVaeEncoder = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: EncKernels,
    lt_lib: lt.Library,
    lt_handle: lt.Handle,
    lt_ws: cuda.DeviceBuffer,
    gemm_cache: std.AutoHashMapUnmanaged(GemmKey, lt.Gemm) = .empty,
    ck: core.Checkpoint,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,

    conv_in_w: u64 = 0,
    conv_in_b: u64 = 0,
    levels: [6]LevelW = undefined,
    norm_out_w: u64 = 0,
    norm_out_b: u64 = 0,
    conv_out_w: u64 = 0,
    conv_out_b: u64 = 0,
    quant_conv_w: u64 = 0,
    quant_conv_b: u64 = 0,
    mean24_dev: u64 = 0,
    std24_dev: u64 = 0,

    const ws_bytes: usize = 32 << 20;

    fn uploadNew(e: *VideoVaeEncoder, raw: []const u8) !u64 {
        const b = try cuda.DeviceBuffer.fromHost(e.d, raw);
        errdefer {
            var o = b;
            o.free();
        }
        try e.buffers.append(e.gpa, b);
        e.bytes += b.len;
        return b.ptr;
    }

    /// Extract temporal tap t=2 (last slice of [Cout, Cin, 3, 3, 3] f16) -> [Cout, Cin * 9] f16!
    fn takeConv3dLastTap(e: *VideoVaeEncoder, name: []const u8, cout: usize, cin: usize) !u64 {
        const t = try e.ck.get(name);
        if (t.dtype != .f16 or t.bytes.len != cout * cin * 27 * 2) return error.UnexpectedTensor;
        const src = std.mem.bytesAsSlice(u16, t.bytes);
        const dst = try e.gpa.alloc(u16, cout * cin * 9);
        defer e.gpa.free(dst);
        for (0..cout) |oc| {
            for (0..cin) |ic| {
                const s_base = ((oc * cin + ic) * 3 + 2) * 9; // tap t=2!
                const d_base = (oc * cin + ic) * 9;
                @memcpy(dst[d_base .. d_base + 9], src[s_base .. s_base + 9]);
            }
        }
        return e.uploadNew(std.mem.sliceAsBytes(dst));
    }

    fn takeF16(e: *VideoVaeEncoder, name: []const u8, elems: usize) !u64 {
        const t = try e.ck.get(name);
        if (t.dtype != .f16 or t.bytes.len != elems * 2) return error.UnexpectedTensor;
        return e.uploadNew(t.bytes);
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, path: []const u8) !*VideoVaeEncoder {
        const d = ctx.d;
        var stream = try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var k = try EncKernels.load(d);
        errdefer k.unload();
        var lt_lib = try lt.Library.open();
        errdefer lt_lib.close();
        const lt_handle = try lt.createHandle(&lt_lib);
        errdefer _ = lt_lib.api.cublasLtDestroy(lt_handle);
        var lt_ws = try cuda.DeviceBuffer.alloc(d, ws_bytes);
        errdefer lt_ws.free();

        const e = try gpa.create(VideoVaeEncoder);
        errdefer gpa.destroy(e);
        e.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .k = k,
            .lt_lib = lt_lib,
            .lt_handle = lt_handle,
            .lt_ws = lt_ws,
            .ck = .{ .gpa = gpa, .io = io },
        };
        errdefer e.deinit();

        const dir = std.fs.path.dirname(path) orelse ".";
        const base = std.fs.path.basename(path);
        try e.ck.add(dir, base);

        e.conv_in_w = try e.takeConv3dLastTap("encoder.conv_in.weight", 128, 3);
        e.conv_in_b = try e.takeF16("encoder.conv_in.bias", 128);
        e.mean24_dev = try e.uploadNew(std.mem.sliceAsBytes(&latents_mean));
        e.std24_dev = try e.uploadNew(std.mem.sliceAsBytes(&latents_std));

        var nb: [128]u8 = undefined;
        var prev_c: usize = 128;
        for (0..6) |li| {
            const out_c = level_ch[li];
            var lv: LevelW = .{ .blocks = undefined };
            for (0..2) |bi| {
                const in_c = if (bi == 0) prev_c else out_c;
                var rb: ResBlockW = .{
                    .in_c = in_c,
                    .out_c = out_c,
                    .norm1_w = try e.takeF16(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.norm1.weight", .{ li, bi }), in_c),
                    .norm1_b = try e.takeF16(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.norm1.bias", .{ li, bi }), in_c),
                    .conv1_w = try e.takeConv3dLastTap(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.conv1.weight", .{ li, bi }), out_c, in_c),
                    .conv1_b = try e.takeF16(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.conv1.bias", .{ li, bi }), out_c),
                    .norm2_w = try e.takeF16(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.norm2.weight", .{ li, bi }), out_c),
                    .norm2_b = try e.takeF16(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.norm2.bias", .{ li, bi }), out_c),
                    .conv2_w = try e.takeConv3dLastTap(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.conv2.weight", .{ li, bi }), out_c, out_c),
                    .conv2_b = try e.takeF16(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.conv2.bias", .{ li, bi }), out_c),
                };
                if (in_c != out_c) {
                    rb.sc_w = try e.takeF16(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.nin_shortcut.weight", .{ li, bi }), out_c * in_c);
                    rb.sc_b = try e.takeF16(try std.fmt.bufPrint(&nb, "encoder.down.{d}.block.{d}.nin_shortcut.bias", .{ li, bi }), out_c);
                }
                lv.blocks[bi] = rb;
            }
            if (level_down[li]) {
                lv.down_w = try e.takeConv3dLastTap(try std.fmt.bufPrint(&nb, "encoder.down.{d}.downsample.conv.weight", .{li}), out_c, out_c);
                lv.down_b = try e.takeF16(try std.fmt.bufPrint(&nb, "encoder.down.{d}.downsample.conv.bias", .{li}), out_c);
            }
            e.levels[li] = lv;
            prev_c = out_c;
        }
        e.norm_out_w = try e.takeF16("encoder.norm_out.weight", 1024);
        e.norm_out_b = try e.takeF16("encoder.norm_out.bias", 1024);
        e.conv_out_w = try e.takeConv3dLastTap("encoder.conv_out.weight", 48, 1024);
        e.conv_out_b = try e.takeF16("encoder.conv_out.bias", 48);
        e.quant_conv_w = try e.takeF16("quant_conv.weight", 48 * 48);
        e.quant_conv_b = try e.takeF16("quant_conv.bias", 48);
        return e;
    }

    pub fn deinit(e: *VideoVaeEncoder) void {
        var it = e.gemm_cache.valueIterator();
        while (it.next()) |g| g.deinit();
        e.gemm_cache.deinit(e.gpa);
        for (e.buffers.items) |*b| b.free();
        e.buffers.deinit(e.gpa);
        e.ck.close();
        e.lt_ws.free();
        _ = e.lt_lib.api.cublasLtDestroy(e.lt_handle);
        e.lt_lib.close();
        e.k.unload();
        e.stream.deinit();
        e.gpa.destroy(e);
    }

    fn runGemmF16(e: *VideoVaeEncoder, x_row: u64, w_row: u64, y_row: u64, rows: usize, n_out: usize, k_in: usize) !void {
        // y[rows, n_out] = x[rows, k_in] @ w[n_out, k_in]^T -> col-major: Y_cm[n_out, rows] = W_cm^T @ X_cm
        const key: GemmKey = .{ .m = n_out, .n = rows, .k = k_in };
        const got = try e.gemm_cache.getOrPut(e.gpa, key);
        if (!got.found_existing) {
            errdefer _ = e.gemm_cache.remove(key);
            got.value_ptr.* = try lt.Gemm.init(&e.lt_lib, e.lt_handle, .{
                .ta = .t,
                .tb = .n,
                .m = n_out,
                .n = rows,
                .k = k_in,
                .a = .f16,
                .b = .f16,
                .c = .f16,
                .lda = k_in,
                .ldb = k_in,
                .ldc = n_out,
            }, e.lt_ws.len);
        }
        try got.value_ptr.run(1.0, w_row, x_row, 0.0, y_row, e.lt_ws.ptr, e.lt_ws.len, e.stream.handle);
    }

    fn runConv2d(
        e: *VideoVaeEncoder,
        x_chw: u64,
        w: u64,
        b: u64,
        res_chw: u64,
        out_chw: u64,
        col_buf: u64,
        gemm_out: u64,
        cin: usize,
        cout: usize,
        h: usize,
        w_dim: usize,
        stride: usize,
        pad_top: usize,
        pad_left: usize,
    ) !void {
        const hout = h / stride;
        const wout = w_dim / stride;
        const hw_out = hout * wout;
        {
            const tot = hw_out * cin * 9;
            var a: cuda.Args = .{};
            a.add(x_chw);
            a.add(col_buf);
            for ([_]usize{ cin, h, w_dim, hout, wout, stride, pad_top, pad_left }) |v| a.add(@as(c_int, @intCast(v)));
            try cuda.launch.launch(e.k.im2col_reflect, .{ .grid = .{ .x = @intCast((tot + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &a);
        }
        try e.runGemmF16(col_buf, w, gemm_out, hw_out, cout, cin * 9);
        {
            const tot = cout * hw_out;
            var a: cuda.Args = .{};
            for ([_]u64{ gemm_out, b, res_chw, out_chw }) |p| a.add(p);
            a.add(@as(c_int, @intCast(cout)));
            a.add(@as(c_int, @intCast(hw_out)));
            try cuda.launch.launch(e.k.bias_res_hwc_to_chw, .{ .grid = .{ .x = @intCast((tot + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &a);
        }
    }

    fn runGnSilu(e: *VideoVaeEncoder, x: u64, w: u64, b: u64, out: u64, c: usize, hw: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, w, b, out }) |p| a.add(p);
        a.add(@as(c_int, @intCast(c)));
        a.add(@as(c_int, @intCast(hw)));
        a.add(@as(c_int, 32));
        a.add(gn_eps);
        try cuda.launch.launch(e.k.groupnorm_silu, .{ .grid = .{ .x = 32 }, .block = .{ .x = 256 } }, e.stream, &a);
    }

    /// Encode single image `[3, H, W]` f32 in `[-1, 1]` -> normalized latent `[24, 1, H/16, W/16]` f32.
    pub fn encodeSingleFrame(e: *VideoVaeEncoder, img_chw_m1_1: []const f32, height: usize, width: usize, out_latent: []f32) !void {
        const hw0 = height * width;
        const h_lat = height / 16;
        const w_lat = width / 16;
        const hw_lat = h_lat * w_lat;

        // Worst-case scratch: level 0 has 128 * H * W (~256 MiB at 768x1344), im2col has 128*9 * H * W (~2.3 GiB a...
        var img_f32 = try cuda.DeviceBuffer.fromHost(e.d, std.mem.sliceAsBytes(img_chw_m1_1));
        defer img_f32.free();
        var buf_a = try cuda.DeviceBuffer.alloc(e.d, @max(128 * hw0, 1024 * hw_lat) * 2);
        defer buf_a.free();
        var buf_b = try cuda.DeviceBuffer.alloc(e.d, @max(128 * hw0, 1024 * hw_lat) * 2);
        defer buf_b.free();
        var buf_sc = try cuda.DeviceBuffer.alloc(e.d, @max(128 * hw0, 1024 * hw_lat) * 2);
        defer buf_sc.free();
        var col_buf = try cuda.DeviceBuffer.alloc(e.d, 128 * 9 * hw0 * 2);
        defer col_buf.free();
        var gemm_out = try cuda.DeviceBuffer.alloc(e.d, @max(128 * hw0, 1024 * hw_lat) * 2);
        defer gemm_out.free();
        var lat_dev = try cuda.DeviceBuffer.alloc(e.d, 24 * hw_lat * 4);
        defer lat_dev.free();

        // 1. ImageNet normalize -> conv_in (3 -> 128)
        {
            var a: cuda.Args = .{};
            a.add(img_f32.ptr);
            a.add(buf_b.ptr);
            a.add(@as(c_int, @intCast(height)));
            a.add(@as(c_int, @intCast(width)));
            try cuda.launch.launch(e.k.norm_img, .{ .grid = .{ .x = @intCast((3 * hw0 + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &a);
        }
        try e.runConv2d(buf_b.ptr, e.conv_in_w, e.conv_in_b, 0, buf_a.ptr, col_buf.ptr, gemm_out.ptr, 3, 128, height, width, 1, 1, 1);

        // 2. 6 Encoder levels
        var cur_h = height;
        var cur_w = width;
        for (0..6) |li| {
            const lv = e.levels[li];
            for (lv.blocks) |rb| {
                const hw = cur_h * cur_w;
                try e.runGnSilu(buf_a.ptr, rb.norm1_w, rb.norm1_b, buf_b.ptr, rb.in_c, hw);
                try e.runConv2d(buf_b.ptr, rb.conv1_w, rb.conv1_b, 0, buf_sc.ptr, col_buf.ptr, gemm_out.ptr, rb.in_c, rb.out_c, cur_h, cur_w, 1, 1, 1);
                var res_ptr = buf_a.ptr;
                if (rb.in_c != rb.out_c) {
                    // 1x1 nin_shortcut
                    const tot = rb.in_c * hw;
                    var ta: cuda.Args = .{};
                    ta.add(buf_a.ptr);
                    ta.add(col_buf.ptr);
                    ta.add(@as(c_int, @intCast(rb.in_c)));
                    ta.add(@as(c_int, @intCast(hw)));
                    try cuda.launch.launch(e.k.chw_to_hwc, .{ .grid = .{ .x = @intCast((tot + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &ta);
                    try e.runGemmF16(col_buf.ptr, rb.sc_w, gemm_out.ptr, hw, rb.out_c, rb.in_c);
                    var ba: cuda.Args = .{};
                    for ([_]u64{ gemm_out.ptr, rb.sc_b, @as(u64, 0), buf_b.ptr }) |p| ba.add(p);
                    ba.add(@as(c_int, @intCast(rb.out_c)));
                    ba.add(@as(c_int, @intCast(hw)));
                    try cuda.launch.launch(e.k.bias_res_hwc_to_chw, .{ .grid = .{ .x = @intCast((rb.out_c * hw + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &ba);
                    // Now buf_b holds shortcut, buf_sc holds conv1 output; run norm2 into col_buf? No, norm2 -> bu...
                    try e.runGnSilu(buf_sc.ptr, rb.norm2_w, rb.norm2_b, buf_a.ptr, rb.out_c, hw);
                    try e.runConv2d(buf_a.ptr, rb.conv2_w, rb.conv2_b, buf_b.ptr, buf_sc.ptr, col_buf.ptr, gemm_out.ptr, rb.out_c, rb.out_c, cur_h, cur_w, 1, 1, 1);
                    try buf_a.copyFrom(0, buf_sc.ptr, rb.out_c * hw * 2, e.stream.handle);
                    continue;
                }
                res_ptr = buf_a.ptr;
                try e.runGnSilu(buf_sc.ptr, rb.norm2_w, rb.norm2_b, buf_b.ptr, rb.out_c, hw);
                try e.runConv2d(buf_b.ptr, rb.conv2_w, rb.conv2_b, res_ptr, buf_sc.ptr, col_buf.ptr, gemm_out.ptr, rb.out_c, rb.out_c, cur_h, cur_w, 1, 1, 1);
                try buf_a.copyFrom(0, buf_sc.ptr, rb.out_c * hw * 2, e.stream.handle);
            }
            if (level_down[li]) {
                // Downsample3D: spatial_pad=(0,1,0,1) -> pad_top=0, pad_left=0, stride=2!
                try e.runConv2d(buf_a.ptr, lv.down_w, lv.down_b, 0, buf_b.ptr, col_buf.ptr, gemm_out.ptr, level_ch[li], level_ch[li], cur_h, cur_w, 2, 0, 0);
                cur_h /= 2;
                cur_w /= 2;
                try buf_a.copyFrom(0, buf_b.ptr, level_ch[li] * cur_h * cur_w * 2, e.stream.handle);
            }
        }

        // 3. norm_out -> SiLU -> conv_out (1024 -> 48) -> quant_conv (48 -> 48 1x1) -> finalize first 24 channels
        try e.runGnSilu(buf_a.ptr, e.norm_out_w, e.norm_out_b, buf_b.ptr, 1024, hw_lat);
        try e.runConv2d(buf_b.ptr, e.conv_out_w, e.conv_out_b, 0, buf_a.ptr, col_buf.ptr, gemm_out.ptr, 1024, 48, h_lat, w_lat, 1, 1, 1);
        {
            var ta: cuda.Args = .{};
            ta.add(buf_a.ptr);
            ta.add(col_buf.ptr);
            ta.add(@as(c_int, 48));
            ta.add(@as(c_int, @intCast(hw_lat)));
            try cuda.launch.launch(e.k.chw_to_hwc, .{ .grid = .{ .x = @intCast((48 * hw_lat + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &ta);
            try e.runGemmF16(col_buf.ptr, e.quant_conv_w, gemm_out.ptr, hw_lat, 48, 48);
            var ba: cuda.Args = .{};
            for ([_]u64{ gemm_out.ptr, e.quant_conv_b, @as(u64, 0), buf_b.ptr }) |ptr| ba.add(ptr);
            ba.add(@as(c_int, 48));
            ba.add(@as(c_int, @intCast(hw_lat)));
            try cuda.launch.launch(e.k.bias_res_hwc_to_chw, .{ .grid = .{ .x = @intCast((48 * hw_lat + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &ba);
        }
        {
            var a: cuda.Args = .{};
            for ([_]u64{ buf_b.ptr, e.mean24_dev, e.std24_dev, lat_dev.ptr }) |p| a.add(p);
            a.add(@as(c_int, @intCast(hw_lat)));
            try cuda.launch.launch(e.k.finalize_latent, .{ .grid = .{ .x = @intCast((24 * hw_lat + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &a);
        }
        try lat_dev.downloadAsync(0, std.mem.sliceAsBytes(out_latent), e.stream.handle);
        try e.stream.synchronize();
    }
};
