//! Native CUDA AutoencoderKLFlux2 2D VAE Decoder & Encoder for Ideogram 4.6 dev (NHWC BF16 + tiled Mid-Attn).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

pub const latent_shift = [128]f32{
    0.01984364,  0.10149707,  0.29689495,  0.27188619,  -0.21445648, -0.15979549, 0.05021099,  -0.15083604,
    -0.15360136, -0.20131799, 0.01922352,  0.0622626,   0.10140969,  -0.06739428, 0.3758261,   -0.233712,
    0.35164491,  -0.02590912, -0.0271935,  -0.10833897, -0.1476848,  -0.01130957, -0.2298372,  0.23526423,
    -0.10893522, 0.11957631,  0.04047799,  0.3134589,   -0.17225064, -0.18646109, -0.34691978, -0.03571246,
    0.02583857,  0.10190072,  0.28402294,  0.26952152,  -0.21634675, -0.17938656, 0.04358909,  -0.15007621,
    -0.1548502,  -0.18971131, 0.02710861,  0.05609494,  0.10697846,  -0.06854968, 0.38167698,  -0.24269937,
    0.35705471,  -0.03063305, -0.02946109, -0.11244286, -0.14336038, -0.01362137, -0.21863696, 0.23228983,
    -0.11739769, 0.11693044,  0.02563311,  0.31356594,  -0.17420591, -0.19006285, -0.34905377, -0.04025005,
    0.01924137,  0.07652984,  0.2995608,   0.2628057,   -0.22011674, -0.12715361, 0.04879879,  -0.14075719,
    -0.15935895, -0.2123584,  0.01974813,  0.05523547,  0.10011992,  -0.06428964, 0.37781868,  -0.21491644,
    0.34254215,  -0.03153528, -0.0310082,  -0.10761415, -0.14730405, -0.02475182, -0.2285588,  0.2515081,
    -0.10445128, 0.12446,     0.07062869,  0.30880162,  -0.18016875, -0.18869164, -0.34533499, -0.0129177,
    0.02578168,  0.07993659,  0.28642181,  0.26038408,  -0.22459419, -0.14820155, 0.04059549,  -0.14043529,
    -0.16111187, -0.2020305,  0.02602069,  0.04852717,  0.10432153,  -0.06309942, 0.38402443,  -0.22397003,
    0.34814481,  -0.03774432, -0.03381438, -0.11245691, -0.14128767, -0.02853208, -0.21752016, 0.24872463,
    -0.11399775, 0.1222687,   0.05620835,  0.309178,    -0.18065738, -0.19401479, -0.34495114, -0.01760592,
};

pub const latent_scale = [128]f32{
    1.63933691, 1.70204478, 1.73642566, 1.90004803, 1.6675316,  1.69059584, 1.56853198, 1.62314944,
    1.89106626, 1.58086668, 1.60822129, 1.60962993, 1.63322129, 1.56074359, 1.73419528, 1.7919265,
    1.64040632, 1.66802808, 1.60390303, 1.75480492, 1.63187587, 1.64334594, 1.61722884, 1.60146046,
    1.63459219, 1.55291476, 1.68771497, 1.68415657, 1.78966054, 1.66631641, 1.65626686, 1.65976433,
    1.63487607, 1.69513249, 1.72933756, 1.91310663, 1.67035057, 1.72286863, 1.56719251, 1.61934825,
    1.88628859, 1.56911539, 1.59455129, 1.60829869, 1.62470611, 1.56052853, 1.73677003, 1.77563606,
    1.63732541, 1.66370527, 1.59508952, 1.75153949, 1.63029275, 1.64517667, 1.61659342, 1.59722044,
    1.64103121, 1.5408531,  1.68610394, 1.67772755, 1.78998563, 1.66621713, 1.65458955, 1.66041308,
    1.64710857, 1.68163503, 1.74000294, 1.92784786, 1.67411194, 1.67395548, 1.57406532, 1.62199356,
    1.87618195, 1.5584375,  1.57438785, 1.61711053, 1.63094305, 1.55644029, 1.73124302, 1.80666627,
    1.6463621,  1.65932006, 1.60816188, 1.75682671, 1.64695873, 1.63121722, 1.61380832, 1.60478651,
    1.63396035, 1.53505068, 1.65534289, 1.67132281, 1.80317197, 1.6767314,  1.65700938, 1.68426259,
    1.65339716, 1.67540638, 1.73298504, 1.94067348, 1.67893609, 1.70635117, 1.5730906,  1.61928553,
    1.87148809, 1.56244866, 1.56697152, 1.61584394, 1.62759496, 1.55480378, 1.73484107, 1.79055143,
    1.64688773, 1.66121492, 1.60135887, 1.75254572, 1.64798332, 1.62989921, 1.61381592, 1.60792883,
    1.63939668, 1.53075757, 1.65371318, 1.66801185, 1.80029087, 1.67591476, 1.65655173, 1.68533454,
};

const Kernels = struct {
    mod: cuda.Module,
    unpatchify: cuda.Function,
    patchify_ref: cuda.Function,
    gn_stats_vec8: cuda.Function,
    gn_apply_f64: cuda.Function,
    im2col_s1_vec8: cuda.Function,
    im2col_s1: cuda.Function,
    im2col_s2_asym_vec8: cuda.Function,
    add_bias_res: cuda.Function,
    add_bias_res_vec8: cuda.Function,
    upsample2x: cuda.Function,
    transpose_bf16: cuda.Function,
    softmax_rows: cuda.Function,
    nhwc_to_u8: cuda.Function,
    u8_to_nhwc: cuda.Function,

    fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.ideogram46_vae);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .unpatchify = try mod.function("tf_id46_vae_unpatchify"),
            .patchify_ref = try mod.function("tf_id46_vae_patchify_ref"),
            .gn_stats_vec8 = try mod.function("tf_id46_vae_gn_stats_vec8"),
            .gn_apply_f64 = try mod.function("tf_id46_vae_gn_apply_f64"),
            .im2col_s1_vec8 = try mod.function("tf_id46_vae_im2col_3x3_s1_vec8"),
            .im2col_s1 = try mod.function("tf_id46_vae_im2col_3x3_s1"),
            .im2col_s2_asym_vec8 = try mod.function("tf_id46_vae_im2col_3x3_s2_asym_vec8"),
            .add_bias_res = try mod.function("tf_id46_vae_add_bias_res"),
            .add_bias_res_vec8 = try mod.function("tf_id46_vae_add_bias_res_vec8"),
            .upsample2x = try mod.function("tf_id46_vae_upsample2x"),
            .transpose_bf16 = try mod.function("tf_id46_vae_transpose_bf16"),
            .softmax_rows = try mod.function("tf_id46_vae_softmax_rows"),
            .nhwc_to_u8 = try mod.function("tf_id46_vae_nhwc_to_u8"),
            .u8_to_nhwc = try mod.function("tf_id46_vae_u8_to_nhwc"),
        };
    }

    fn unload(k: *Kernels) void {
        k.mod.unload();
    }
};

const ConvWeight = struct {
    w: u64,
    b: u64,
    c_out: usize,
    c_in: usize,
};

const NormWeight = struct {
    w: u64,
    b: u64,
};

const ResBlock = struct {
    norm1: NormWeight,
    conv1: ConvWeight,
    norm2: NormWeight,
    conv2: ConvWeight,
    shortcut: ?ConvWeight,
};

const AttnBlock = struct {
    norm: NormWeight,
    to_q: ConvWeight,
    to_k: ConvWeight,
    to_v: ConvWeight,
    to_out: ConvWeight,
};

const UpBlock = struct {
    resnets: [3]ResBlock,
    upsample: ?ConvWeight,
};

const DownBlock = struct {
    resnets: [2]ResBlock,
    downsample: ?ConvWeight,
};

pub const Vae = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: Kernels,
    gemms: cuda.vit.Gemms,
    ck: core.Checkpoint,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,

    shift_dev: u64 = 0,
    scale_dev: u64 = 0,

    post_quant_conv: ConvWeight = undefined,
    dec_conv_in: ConvWeight = undefined,
    dec_mid_res0: ResBlock = undefined,
    dec_mid_attn: AttnBlock = undefined,
    dec_mid_res1: ResBlock = undefined,
    dec_up: [4]UpBlock = undefined,
    dec_norm_out: NormWeight = undefined,
    dec_conv_out: ConvWeight = undefined,

    quant_conv: ConvWeight = undefined,
    enc_conv_in: ConvWeight = undefined,
    enc_down: [4]DownBlock = undefined,
    enc_mid_res0: ResBlock = undefined,
    enc_mid_attn: AttnBlock = undefined,
    enc_mid_res1: ResBlock = undefined,
    enc_norm_out: NormWeight = undefined,
    enc_conv_out: ConvWeight = undefined,

    col_buf: cuda.DeviceBuffer,
    stats_buf: cuda.DeviceBuffer,
    max_work_bytes: usize = 0,
    max_pix_cap: usize = 0,
    buf_a: cuda.DeviceBuffer,
    buf_b: cuda.DeviceBuffer,
    buf_norm: cuda.DeviceBuffer,
    buf_res: cuda.DeviceBuffer,
    io_u8_dev: cuda.DeviceBuffer,
    lat_f32_dev: cuda.DeviceBuffer,

    const col_buf_bytes: usize = 256 << 20;

    fn takeRaw(v: *Vae, name: []const u8) !u64 {
        const t = try v.ck.get(name);
        if (t.dtype != .bf16) return error.UnexpectedTensor;
        const b = try cuda.DeviceBuffer.fromHost(v.d, t.bytes);
        errdefer {
            var o = b;
            o.free();
        }
        try v.buffers.append(v.gpa, b);
        v.bytes += b.len;
        return b.ptr;
    }

    fn takeNorm(v: *Vae, prefix: []const u8) !NormWeight {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .w = try v.takeRaw(try std.fmt.bufPrint(&b0, "{s}.weight", .{prefix})),
            .b = try v.takeRaw(try std.fmt.bufPrint(&b1, "{s}.bias", .{prefix})),
        };
    }

    fn takeConv3x3(v: *Vae, w_name: []const u8, b_name: []const u8, c_out: usize, c_in: usize) !ConvWeight {
        const tw = try v.ck.get(w_name);
        const tb = try v.ck.get(b_name);
        const expected = c_out * c_in * 9;
        if (tw.dtype != .bf16 or tb.dtype != .bf16 or tw.bytes.len != expected * 2 or tb.bytes.len != c_out * 2) {
            std.log.err("vae conv3x3 {s} shape mismatch", .{w_name});
            return error.UnexpectedTensor;
        }
        const src: []align(1) const u16 = @alignCast(std.mem.bytesAsSlice(u16, tw.bytes));
        const tmp = try v.gpa.alloc(u16, expected);
        defer v.gpa.free(tmp);
        for (0..c_out) |co| {
            for (0..c_in) |ci| {
                for (0..9) |tap| {
                    tmp[(co * 9 + tap) * c_in + ci] = src[(co * c_in + ci) * 9 + tap];
                }
            }
        }
        const bw = try cuda.DeviceBuffer.fromHost(v.d, std.mem.sliceAsBytes(tmp));
        errdefer {
            var o = bw;
            o.free();
        }
        try v.buffers.append(v.gpa, bw);
        v.bytes += bw.len;
        const bb = try v.takeRaw(b_name);
        return .{ .w = bw.ptr, .b = bb, .c_out = c_out, .c_in = c_in };
    }

    fn takeConv1x1(v: *Vae, w_name: []const u8, b_name: []const u8, c_out: usize, c_in: usize) !ConvWeight {
        const tw = try v.ck.get(w_name);
        const tb = try v.ck.get(b_name);
        if (tw.dtype != .bf16 or tb.dtype != .bf16 or tw.bytes.len != c_out * c_in * 2 or tb.bytes.len != c_out * 2) {
            std.log.err("vae conv1x1 {s} shape mismatch", .{w_name});
            return error.UnexpectedTensor;
        }
        return .{ .w = try v.takeRaw(w_name), .b = try v.takeRaw(b_name), .c_out = c_out, .c_in = c_in };
    }

    fn loadResBlock(v: *Vae, prefix: []const u8, c_in: usize, c_out: usize) !ResBlock {
        var p: [160]u8 = undefined;
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .norm1 = try v.takeNorm(try std.fmt.bufPrint(&p, "{s}.norm1", .{prefix})),
            .conv1 = try v.takeConv3x3(
                try std.fmt.bufPrint(&b0, "{s}.conv1.weight", .{prefix}),
                try std.fmt.bufPrint(&b1, "{s}.conv1.bias", .{prefix}),
                c_out,
                c_in,
            ),
            .norm2 = try v.takeNorm(try std.fmt.bufPrint(&p, "{s}.norm2", .{prefix})),
            .conv2 = try v.takeConv3x3(
                try std.fmt.bufPrint(&b0, "{s}.conv2.weight", .{prefix}),
                try std.fmt.bufPrint(&b1, "{s}.conv2.bias", .{prefix}),
                c_out,
                c_out,
            ),
            .shortcut = if (c_in != c_out) try v.takeConv1x1(
                try std.fmt.bufPrint(&b0, "{s}.conv_shortcut.weight", .{prefix}),
                try std.fmt.bufPrint(&b1, "{s}.conv_shortcut.bias", .{prefix}),
                c_out,
                c_in,
            ) else null,
        };
    }

    fn loadAttnBlock(v: *Vae, prefix: []const u8, c: usize) !AttnBlock {
        var p: [160]u8 = undefined;
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        return .{
            .norm = try v.takeNorm(try std.fmt.bufPrint(&p, "{s}.group_norm", .{prefix})),
            .to_q = try v.takeConv1x1(try std.fmt.bufPrint(&b0, "{s}.to_q.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_q.bias", .{prefix}), c, c),
            .to_k = try v.takeConv1x1(try std.fmt.bufPrint(&b0, "{s}.to_k.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_k.bias", .{prefix}), c, c),
            .to_v = try v.takeConv1x1(try std.fmt.bufPrint(&b0, "{s}.to_v.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_v.bias", .{prefix}), c, c),
            .to_out = try v.takeConv1x1(try std.fmt.bufPrint(&b0, "{s}.to_out.0.weight", .{prefix}), try std.fmt.bufPrint(&b1, "{s}.to_out.0.bias", .{prefix}), c, c),
        };
    }

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, vae_path: []const u8) !*Vae {
        const d = ctx.d;
        var stream = try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var k = try Kernels.load(d);
        errdefer k.unload();
        var gemms = try cuda.vit.Gemms.init(gpa, d);
        errdefer gemms.deinit();

        const v = try gpa.create(Vae);
        errdefer gpa.destroy(v);
        const empty = cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
        v.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .k = k,
            .gemms = gemms,
            .ck = .{ .gpa = gpa, .io = io },
            .col_buf = try cuda.DeviceBuffer.alloc(d, col_buf_bytes),
            .stats_buf = try cuda.DeviceBuffer.alloc(d, 64 * 8),
            .buf_a = empty,
            .buf_b = empty,
            .buf_norm = empty,
            .buf_res = empty,
            .io_u8_dev = empty,
            .lat_f32_dev = empty,
        };
        errdefer {
            v.lat_f32_dev.free();
            v.io_u8_dev.free();
            v.buf_res.free();
            v.buf_norm.free();
            v.buf_b.free();
            v.buf_a.free();
            v.stats_buf.free();
            v.col_buf.free();
            for (v.buffers.items) |*b| b.free();
            v.buffers.deinit(gpa);
            v.ck.close();
        }

        const dir = std.fs.path.dirname(vae_path) orelse ".";
        const base = std.fs.path.basename(vae_path);
        try v.ck.add(dir, base);

        const bs = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&latent_shift));
        try v.buffers.append(gpa, bs);
        v.shift_dev = bs.ptr;
        const bsc = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&latent_scale));
        try v.buffers.append(gpa, bsc);
        v.scale_dev = bsc.ptr;

        // Decoder weights
        v.post_quant_conv = try v.takeConv1x1("post_quant_conv.weight", "post_quant_conv.bias", 32, 32);
        v.dec_conv_in = try v.takeConv3x3("decoder.conv_in.weight", "decoder.conv_in.bias", 512, 32);
        v.dec_mid_res0 = try v.loadResBlock("decoder.mid_block.resnets.0", 512, 512);
        v.dec_mid_attn = try v.loadAttnBlock("decoder.mid_block.attentions.0", 512);
        v.dec_mid_res1 = try v.loadResBlock("decoder.mid_block.resnets.1", 512, 512);

        const up_specs = [4]struct { ci: usize, co: usize, has_up: bool }{
            .{ .ci = 512, .co = 512, .has_up = true },
            .{ .ci = 512, .co = 512, .has_up = true },
            .{ .ci = 512, .co = 256, .has_up = true },
            .{ .ci = 256, .co = 128, .has_up = false },
        };
        var p: [160]u8 = undefined;
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        for (up_specs, 0..) |sp, idx| {
            v.dec_up[idx] = .{
                .resnets = .{
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "decoder.up_blocks.{d}.resnets.0", .{idx}), sp.ci, sp.co),
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "decoder.up_blocks.{d}.resnets.1", .{idx}), sp.co, sp.co),
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "decoder.up_blocks.{d}.resnets.2", .{idx}), sp.co, sp.co),
                },
                .upsample = if (sp.has_up) try v.takeConv3x3(
                    try std.fmt.bufPrint(&b0, "decoder.up_blocks.{d}.upsamplers.0.conv.weight", .{idx}),
                    try std.fmt.bufPrint(&b1, "decoder.up_blocks.{d}.upsamplers.0.conv.bias", .{idx}),
                    sp.co,
                    sp.co,
                ) else null,
            };
        }
        v.dec_norm_out = try v.takeNorm("decoder.conv_norm_out");
        v.dec_conv_out = try v.takeConv3x3("decoder.conv_out.weight", "decoder.conv_out.bias", 3, 128);

        // Encoder weights
        v.quant_conv = try v.takeConv1x1("quant_conv.weight", "quant_conv.bias", 64, 64);
        v.enc_conv_in = try v.takeConv3x3("encoder.conv_in.weight", "encoder.conv_in.bias", 128, 3);
        const down_specs = [4]struct { ci: usize, co: usize, has_down: bool }{
            .{ .ci = 128, .co = 128, .has_down = true },
            .{ .ci = 128, .co = 256, .has_down = true },
            .{ .ci = 256, .co = 512, .has_down = true },
            .{ .ci = 512, .co = 512, .has_down = false },
        };
        for (down_specs, 0..) |sp, idx| {
            v.enc_down[idx] = .{
                .resnets = .{
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "encoder.down_blocks.{d}.resnets.0", .{idx}), sp.ci, sp.co),
                    try v.loadResBlock(try std.fmt.bufPrint(&p, "encoder.down_blocks.{d}.resnets.1", .{idx}), sp.co, sp.co),
                },
                .downsample = if (sp.has_down) try v.takeConv3x3(
                    try std.fmt.bufPrint(&b0, "encoder.down_blocks.{d}.downsamplers.0.conv.weight", .{idx}),
                    try std.fmt.bufPrint(&b1, "encoder.down_blocks.{d}.downsamplers.0.conv.bias", .{idx}),
                    sp.co,
                    sp.co,
                ) else null,
            };
        }
        v.enc_mid_res0 = try v.loadResBlock("encoder.mid_block.resnets.0", 512, 512);
        v.enc_mid_attn = try v.loadAttnBlock("encoder.mid_block.attentions.0", 512);
        v.enc_mid_res1 = try v.loadResBlock("encoder.mid_block.resnets.1", 512, 512);
        v.enc_norm_out = try v.takeNorm("encoder.conv_norm_out");
        v.enc_conv_out = try v.takeConv3x3("encoder.conv_out.weight", "encoder.conv_out.bias", 64, 512);

        try v.stream.synchronize();
        try v.ensureScratch(1024, 1024);
        return v;
    }

    pub fn deinit(v: *Vae) void {
        v.lat_f32_dev.free();
        v.io_u8_dev.free();
        v.buf_res.free();
        v.buf_norm.free();
        v.buf_b.free();
        v.buf_a.free();
        v.stats_buf.free();
        v.col_buf.free();
        for (v.buffers.items) |*b| b.free();
        v.buffers.deinit(v.gpa);
        v.ck.close();
        v.gemms.deinit();
        v.k.unload();
        v.stream.deinit();
        v.gpa.destroy(v);
    }

    fn ensureScratch(v: *Vae, out_h: usize, out_w: usize) !void {
        const out_pix = out_h * out_w;
        const work_bytes = out_pix * 256 * 2;
        const res_bytes = out_pix * 128 * 2;
        if (work_bytes > v.max_work_bytes) {
            v.buf_res.free();
            v.buf_norm.free();
            v.buf_b.free();
            v.buf_a.free();
            v.buf_a = try cuda.DeviceBuffer.alloc(v.d, work_bytes);
            v.buf_b = try cuda.DeviceBuffer.alloc(v.d, work_bytes);
            v.buf_norm = try cuda.DeviceBuffer.alloc(v.d, work_bytes);
            v.buf_res = try cuda.DeviceBuffer.alloc(v.d, res_bytes);
            v.max_work_bytes = work_bytes;
        }
        if (out_pix > v.max_pix_cap) {
            v.io_u8_dev.free();
            v.lat_f32_dev.free();
            v.io_u8_dev = try cuda.DeviceBuffer.alloc(v.d, out_pix * 4); // supports RGB or RGBA input
            v.lat_f32_dev = try cuda.DeviceBuffer.alloc(v.d, (out_pix / 256) * 512 * 4);
            v.max_pix_cap = out_pix;
        }
    }

    fn groupNorm(v: *Vae, x: u64, nw: NormWeight, y: u64, n_pix: usize, c: usize, do_swish: bool) !void {
        try v.d.check(v.d.api.cuMemsetD32Async(v.stats_buf.ptr, 0, 128, v.stream.handle), "zero gn stats");
        const n_vec = (n_pix * c) >> 3;
        const stat_blocks: u32 = @intCast(@min(@as(usize, 1024), (n_vec + 255) / 256));
        var a_stat: cuda.Args = .{};
        a_stat.add(x);
        a_stat.add(v.stats_buf.ptr);
        a_stat.add(@as(c_int, @intCast(n_pix)));
        a_stat.add(@as(c_int, @intCast(c)));
        try cuda.launch.launch(v.k.gn_stats_vec8, .{ .grid = .{ .x = @max(stat_blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &a_stat);

        const apply_blocks: u32 = @intCast(@min(@as(usize, 4096), (n_vec + 255) / 256));
        var a_app: cuda.Args = .{};
        for ([_]u64{ x, v.stats_buf.ptr, nw.w, nw.b, y }) |p| a_app.add(p);
        a_app.add(@as(c_int, @intCast(n_pix)));
        a_app.add(@as(c_int, @intCast(c)));
        a_app.add(@as(f32, 1e-6));
        a_app.add(@as(c_int, @intFromBool(do_swish)));
        try cuda.launch.launch(v.k.gn_apply_f64, .{ .grid = .{ .x = @max(apply_blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &a_app);
    }

    fn addBiasRes(v: *Vae, out: u64, bias: u64, res: ?u64, n_pix: usize, c: usize) !void {
        var a: cuda.Args = .{};
        a.add(out);
        a.add(bias);
        a.add(res orelse @as(u64, 0));
        a.add(@as(c_int, @intCast(n_pix)));
        a.add(@as(c_int, @intCast(c)));
        a.add(@as(c_int, @intFromBool(res != null)));
        if ((c % 8) == 0 and c <= 512) {
            const n_vec = (n_pix * c) >> 3;
            const blocks: u32 = @intCast(@min(@as(usize, 4096), (n_vec + 255) / 256));
            try cuda.launch.launch(v.k.add_bias_res_vec8, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &a);
        } else {
            const total = n_pix * c;
            const blocks: u32 = @intCast(@min(@as(usize, 4096), (total + 255) / 256));
            try cuda.launch.launch(v.k.add_bias_res, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &a);
        }
    }

    fn conv1x1(v: *Vae, x: u64, cw: ConvWeight, out: u64, res: ?u64, n_pix: usize) !void {
        try v.gemms.run(v.stream, x, cw.w, out, n_pix, cw.c_out, cw.c_in, .bf16);
        try v.addBiasRes(out, cw.b, res, n_pix, cw.c_out);
    }

    fn conv3x3(v: *Vae, x: u64, cw: ConvWeight, out: u64, res: ?u64, h: usize, w: usize) !void {
        const k_dim = 9 * cw.c_in;
        const row_bytes = w * k_dim * 2;
        const strip_h = @max(@as(usize, 1), @min(h, col_buf_bytes / row_bytes));
        const vec8 = (cw.c_in % 8) == 0;
        const gy: u32 = if (vec8) @intCast((9 * (cw.c_in >> 3) + 255) / 256) else @intCast((k_dim + 255) / 256);
        const im_fn = if (vec8) v.k.im2col_s1_vec8 else v.k.im2col_s1;

        var y0: usize = 0;
        while (y0 < h) {
            const sh = @min(strip_h, h - y0);
            const spix = sh * w;
            var a: cuda.Args = .{};
            a.add(x);
            a.add(v.col_buf.ptr);
            for ([_]usize{ h, w, cw.c_in, y0, sh }) |val| a.add(@as(c_int, @intCast(val)));
            try cuda.launch.launch(im_fn, .{ .grid = .{ .x = @intCast(spix), .y = gy }, .block = .{ .x = 256 } }, v.stream, &a);

            const out_off = out + y0 * w * cw.c_out * 2;
            const res_off: ?u64 = if (res) |rp| rp + y0 * w * cw.c_out * 2 else null;
            try v.gemms.run(v.stream, v.col_buf.ptr, cw.w, out_off, spix, cw.c_out, k_dim, .bf16);
            try v.addBiasRes(out_off, cw.b, res_off, spix, cw.c_out);
            y0 += sh;
        }
    }

    fn conv3x3Down2Asym(v: *Vae, x: u64, cw: ConvWeight, out: u64, h_in: usize, w_in: usize) !void {
        const h_out = h_in / 2;
        const w_out = w_in / 2;
        const k_dim = 9 * cw.c_in;
        const row_bytes = w_out * k_dim * 2;
        const strip_h = @max(@as(usize, 1), @min(h_out, col_buf_bytes / row_bytes));
        const gy: u32 = @intCast((9 * (cw.c_in >> 3) + 255) / 256);

        var y0: usize = 0;
        while (y0 < h_out) {
            const sh = @min(strip_h, h_out - y0);
            const spix = sh * w_out;
            var a: cuda.Args = .{};
            a.add(x);
            a.add(v.col_buf.ptr);
            for ([_]usize{ h_in, w_in, h_out, w_out, cw.c_in, y0, sh }) |val| a.add(@as(c_int, @intCast(val)));
            try cuda.launch.launch(v.k.im2col_s2_asym_vec8, .{ .grid = .{ .x = @intCast(spix), .y = gy }, .block = .{ .x = 256 } }, v.stream, &a);

            const out_off = out + y0 * w_out * cw.c_out * 2;
            try v.gemms.run(v.stream, v.col_buf.ptr, cw.w, out_off, spix, cw.c_out, k_dim, .bf16);
            try v.addBiasRes(out_off, cw.b, null, spix, cw.c_out);
            y0 += sh;
        }
    }

    fn runResBlock(v: *Vae, cur: u64, rb: ResBlock, out: u64, h: usize, w: usize) !void {
        const n_pix = h * w;
        const c_in = rb.conv1.c_in;
        const c_out = rb.conv1.c_out;
        if (rb.shortcut) |sc| {
            try v.conv1x1(cur, sc, v.buf_res.ptr, null, n_pix);
        }
        const skip_ptr = if (rb.shortcut != null) v.buf_res.ptr else cur;
        try v.groupNorm(cur, rb.norm1, v.buf_norm.ptr, n_pix, c_in, true);
        try v.conv3x3(v.buf_norm.ptr, rb.conv1, out, null, h, w);
        try v.groupNorm(out, rb.norm2, v.buf_norm.ptr, n_pix, c_out, true);
        try v.conv3x3(v.buf_norm.ptr, rb.conv2, out, skip_ptr, h, w);
    }

    fn runMidAttn(v: *Vae, cur: u64, ab: AttnBlock, out: u64, h: usize, w: usize) !void {
        const n_pix = h * w;
        const c: usize = 512;
        const kv_bytes = n_pix * c * 2;
        // cur holds x; v.buf_norm holds GN(x); Q->out, K->v.buf_res, V->col_buf[0..kv], V_T->col_buf[kv..2*kv]
        try v.groupNorm(cur, ab.norm, v.buf_norm.ptr, n_pix, c, false);
        try v.conv1x1(v.buf_norm.ptr, ab.to_q, out, null, n_pix);
        try v.conv1x1(v.buf_norm.ptr, ab.to_k, v.buf_res.ptr, null, n_pix);
        const v_ptr = v.col_buf.ptr;
        const vt_ptr = v.col_buf.ptr + kv_bytes;
        try v.conv1x1(v.buf_norm.ptr, ab.to_v, v_ptr, null, n_pix);

        var a_tr: cuda.Args = .{};
        a_tr.add(v_ptr);
        a_tr.add(vt_ptr);
        a_tr.add(@as(c_int, @intCast(n_pix)));
        a_tr.add(@as(c_int, @intCast(c)));
        try cuda.launch.launch(
            v.k.transpose_bf16,
            .{ .grid = .{ .x = @intCast((c + 31) / 32), .y = @intCast((n_pix + 31) / 32) }, .block = .{ .x = 256 } },
            v.stream,
            &a_tr,
        );

        // Tile Q in chunks of b_q rows across remaining col_buf space (`col_buf_bytes - 2*kv_bytes`)
        const rem = col_buf_bytes - 2 * kv_bytes;
        const b_q = @max(@as(usize, 64), @min(n_pix, @min(@as(usize, 512), rem / (n_pix * 6))));
        const scores_ptr = vt_ptr + kv_bytes;
        const probs_ptr = scores_ptr + b_q * n_pix * 4;
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c))));

        var q0: usize = 0;
        while (q0 < n_pix) {
            const bh = @min(b_q, n_pix - q0);
            try v.gemms.run(v.stream, out + q0 * c * 2, v.buf_res.ptr, scores_ptr, bh, n_pix, c, .f32);
            var a_sm: cuda.Args = .{};
            a_sm.add(scores_ptr);
            a_sm.add(probs_ptr);
            a_sm.add(@as(c_int, @intCast(bh)));
            a_sm.add(@as(c_int, @intCast(n_pix)));
            a_sm.add(scale);
            try cuda.launch.launch(v.k.softmax_rows, .{ .grid = .{ .x = @intCast(bh) }, .block = .{ .x = 256 } }, v.stream, &a_sm);
            try v.gemms.run(v.stream, probs_ptr, vt_ptr, v.buf_norm.ptr + q0 * c * 2, bh, c, n_pix, .bf16);
            q0 += bh;
        }

        try v.conv1x1(v.buf_norm.ptr, ab.to_out, out, cur, n_pix);
    }

    pub fn decodeRgb(v: *Vae, a: std.mem.Allocator, z_f32_host: []align(1) const f32, grid_h: usize, grid_w: usize) ![]u8 {
        const out_h = grid_h * 16;
        const out_w = grid_w * 16;
        try v.ensureScratch(out_h, out_w);
        const lh = grid_h * 2;
        const lw = grid_w * 2;
        const n_tok = grid_h * grid_w;

        try v.lat_f32_dev.uploadAsync(0, std.mem.sliceAsBytes(z_f32_host), v.stream.handle);

        var a_unp: cuda.Args = .{};
        for ([_]u64{ v.lat_f32_dev.ptr, v.scale_dev, v.shift_dev, v.buf_a.ptr }) |p| a_unp.add(p);
        a_unp.add(@as(c_int, @intCast(grid_h)));
        a_unp.add(@as(c_int, @intCast(grid_w)));
        try cuda.launch.launch(v.k.unpatchify, .{ .grid = .{ .x = @intCast(n_tok) }, .block = .{ .x = 128 } }, v.stream, &a_unp);

        var cur = v.buf_a.ptr;
        var alt = v.buf_b.ptr;
        const swap = struct {
            fn go(p: *u64, q: *u64) void {
                const tmp = p.*;
                p.* = q.*;
                q.* = tmp;
            }
        }.go;

        var h = lh;
        var w = lw;
        try v.conv1x1(cur, v.post_quant_conv, alt, null, h * w);
        swap(&cur, &alt);
        try v.conv3x3(cur, v.dec_conv_in, alt, null, h, w);
        swap(&cur, &alt);

        try v.runResBlock(cur, v.dec_mid_res0, alt, h, w);
        swap(&cur, &alt);
        try v.runMidAttn(cur, v.dec_mid_attn, alt, h, w);
        swap(&cur, &alt);
        try v.runResBlock(cur, v.dec_mid_res1, alt, h, w);
        swap(&cur, &alt);

        for (v.dec_up) |ub| {
            for (ub.resnets) |rb| {
                try v.runResBlock(cur, rb, alt, h, w);
                swap(&cur, &alt);
            }
            if (ub.upsample) |up| {
                const c = up.c_in;
                const tot_vec = (h * 2) * (w * 2) * (c >> 3);
                const blocks: u32 = @intCast(@min(@as(usize, 4096), (tot_vec + 255) / 256));
                var au: cuda.Args = .{};
                au.add(cur);
                au.add(alt);
                au.add(@as(c_int, @intCast(h)));
                au.add(@as(c_int, @intCast(w)));
                au.add(@as(c_int, @intCast(c)));
                try cuda.launch.launch(v.k.upsample2x, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, v.stream, &au);
                h *= 2;
                w *= 2;
                swap(&cur, &alt);
                try v.conv3x3(cur, up, alt, null, h, w);
                swap(&cur, &alt);
            }
        }

        try v.groupNorm(cur, v.dec_norm_out, v.buf_norm.ptr, h * w, 128, true);
        try v.conv3x3(v.buf_norm.ptr, v.dec_conv_out, alt, null, h, w);

        const total_rgb = h * w * 3;
        var a_u8: cuda.Args = .{};
        a_u8.add(alt);
        a_u8.add(v.io_u8_dev.ptr);
        a_u8.add(@as(c_int, @intCast(total_rgb)));
        try cuda.launch.launch(v.k.nhwc_to_u8, .{ .grid = .{ .x = @intCast((total_rgb + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &a_u8);

        try v.stream.synchronize();
        const rgb = try a.alloc(u8, total_rgb);
        errdefer a.free(rgb);
        try cuda.memory.download(v.d, v.io_u8_dev.ptr, rgb);
        return rgb;
    }

    pub fn encodeReference(v: *Vae, a: std.mem.Allocator, pix_bytes: []const u8, in_w: usize, in_h: usize, in_channels: usize) ![]f32 {
        if (in_h % 32 != 0 or in_w % 32 != 0) return error.InvalidReferenceSize;
        try v.ensureScratch(in_h, in_w);
        const n_pix = in_h * in_w;
        try v.io_u8_dev.uploadAsync(0, pix_bytes[0 .. n_pix * in_channels], v.stream.handle);

        var a_in: cuda.Args = .{};
        a_in.add(v.io_u8_dev.ptr);
        a_in.add(v.buf_a.ptr);
        a_in.add(@as(c_int, @intCast(n_pix)));
        a_in.add(@as(c_int, @intCast(in_channels)));
        try cuda.launch.launch(v.k.u8_to_nhwc, .{ .grid = .{ .x = @intCast((n_pix + 255) / 256) }, .block = .{ .x = 256 } }, v.stream, &a_in);

        var cur = v.buf_a.ptr;
        var alt = v.buf_b.ptr;
        const swap = struct {
            fn go(p: *u64, q: *u64) void {
                const tmp = p.*;
                p.* = q.*;
                q.* = tmp;
            }
        }.go;

        var h = in_h;
        var w = in_w;
        try v.conv3x3(cur, v.enc_conv_in, alt, null, h, w);
        swap(&cur, &alt);

        for (v.enc_down) |db| {
            for (db.resnets) |rb| {
                try v.runResBlock(cur, rb, alt, h, w);
                swap(&cur, &alt);
            }
            if (db.downsample) |ds| {
                try v.conv3x3Down2Asym(cur, ds, alt, h, w);
                h /= 2;
                w /= 2;
                swap(&cur, &alt);
            }
        }

        try v.runResBlock(cur, v.enc_mid_res0, alt, h, w);
        swap(&cur, &alt);
        try v.runMidAttn(cur, v.enc_mid_attn, alt, h, w);
        swap(&cur, &alt);
        try v.runResBlock(cur, v.enc_mid_res1, alt, h, w);
        swap(&cur, &alt);

        try v.groupNorm(cur, v.enc_norm_out, v.buf_norm.ptr, h * w, 512, true);
        try v.conv3x3(v.buf_norm.ptr, v.enc_conv_out, alt, null, h, w);
        swap(&cur, &alt);
        try v.conv1x1(cur, v.quant_conv, alt, null, h * w);

        const ref_gh = h / 4;
        const ref_gw = w / 4;
        const n_ref = ref_gh * ref_gw;
        var a_pk: cuda.Args = .{};
        for ([_]u64{ alt, v.scale_dev, v.shift_dev, v.lat_f32_dev.ptr }) |p| a_pk.add(p);
        a_pk.add(@as(c_int, @intCast(ref_gh)));
        a_pk.add(@as(c_int, @intCast(ref_gw)));
        try cuda.launch.launch(v.k.patchify_ref, .{ .grid = .{ .x = @intCast(n_ref) }, .block = .{ .x = 512 } }, v.stream, &a_pk);

        try v.stream.synchronize();
        const ref_out = try a.alloc(f32, n_ref * 512);
        errdefer a.free(ref_out);
        try cuda.memory.download(v.d, v.lat_f32_dev.ptr, std.mem.sliceAsBytes(ref_out));
        return ref_out;
    }
};
