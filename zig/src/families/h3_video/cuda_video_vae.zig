//! Native CUDA MiniMax-H3 36-layer ViT3D Video VAE Decoder (FP16 Tensor Core GEMM + FA2 D=64 + tiled/temporal).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lt = cuda.cublaslt;

pub const latent_channels: usize = 24;
pub const out_channels: usize = 3;
pub const vae_ratio: usize = 16;
pub const vae_ratio_t: usize = 4;
pub const clip_length: usize = 17;
pub const token_drop: usize = 3;
pub const frame_pre_padding: usize = 3; // (-17) mod 4
pub const tokens_chunk_size: usize = 5; // ceil(17 / 4)
pub const token_overlap: usize = 2; // (-3) mod 5
pub const frame_overlap: usize = 5; // 2 * 4 - 3
pub const tile_size_px: usize = 256;
pub const tile_overlap_min_px: usize = 64;

const num_layers: usize = 36;
const dim: usize = 2048;
const heads: usize = 32;
const dim_head: usize = 64;
const ffn_dim: usize = 8192;
const norm_eps: f32 = 1e-5;
pub const max_tile_batch: usize = 8;

pub const latents_mean = [latent_channels]f32{
    0.858090341091156,    -0.9606591463088989, 1.0661640167236328,   -0.5090325474739075,
    -0.2727581858634949,  -1.3675414323806763, -0.2553254961967468,  -0.26907554268836975,
    -0.5376840829849243,  -0.0464097298681736, 0.6657370328903198,   0.19690127670764923,
    -0.5460608005523682,  -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607,   -1.1206848621368408,  0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942,  0.22864092886447906,  0.7056031823158264,
};

pub const latents_std = [latent_channels]f32{
    1.2223774194717407, 1.2767263650894165,  1.68317747116088865, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665,   0.96531379222869875, 1.05698859691619875,
    0.841948926448822,  0.7729952931404114,  1.8955937623977661,  0.946841835975647,
    0.7996809482574463, 0.44988900423049925, 0.7197399735450745,  0.69362932443618775,
    2.961095094680786,  2.7694199085235595,  3.0496184825897215,  2.1088054180145265,
    3.276226282119751,  3.1627357006073,     2.28168129920959475, 2.6127843856811525,
};

pub const pixel_mean = [3]f32{ 0.485, 0.456, 0.406 };
pub const pixel_std = [3]f32{ 0.229, 0.224, 0.225 };

const Block = struct {
    norm1: u64,
    scale1: u64,
    qkv_w: u64,
    qkv_b: u64,
    out_w: u64,
    out_b: u64,
    norm2: u64,
    scale2: u64,
    w1_w: u64,
    w1_b: u64,
    w2_w: u64,
    w2_b: u64,
};

const GemmKey = struct { m: u64, n: u64, k: u64 };
const RopeKey = struct { t: u32, h: u32, w: u32 };

const Kernels = struct {
    mod: cuda.Module,
    pack_tiles: cuda.Function,
    add_bias: cuda.Function,
    append_suffix: cuda.Function,
    rmsnorm: cuda.Function,
    qkv_norm_rope: cuda.Function,
    fa2_d64: cuda.Function,
    res_scale_rmsnorm: cuda.Function,
    bias_swiglu: cuda.Function,
    layernorm_patches: cuda.Function,
    unpatchify: cuda.Function,

    fn load(d: *const cuda.Driver) !Kernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.h3_video_vae);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .pack_tiles = try mod.function("tf_h3_vvae_pack_tiles_f16"),
            .add_bias = try mod.function("tf_h3_vvae_add_bias_f16"),
            .append_suffix = try mod.function("tf_h3_vvae_append_suffix_f16"),
            .rmsnorm = try mod.function("tf_h3_vvae_rmsnorm_f16"),
            .qkv_norm_rope = try mod.function("tf_h3_vvae_qkv_norm_rope_f16"),
            .fa2_d64 = try mod.function("tf_h3_vvae_fa2_d64_f16"),
            .res_scale_rmsnorm = try mod.function("tf_h3_vvae_res_scale_rmsnorm_f16"),
            .bias_swiglu = try mod.function("tf_h3_vvae_bias_swiglu_f16"),
            .layernorm_patches = try mod.function("tf_h3_vvae_layernorm_patches_f16"),
            .unpatchify = try mod.function("tf_h3_vvae_unpatchify_f32"),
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

pub fn decodeTemporalChunks(z_len: usize) struct { pad_tokens: usize, num_chunks: usize } {
    var pseudo = z_len + token_drop;
    var pad_tokens = (tokens_chunk_size - (pseudo % tokens_chunk_size)) % tokens_chunk_size;
    pseudo += pad_tokens;
    var num_chunks = pseudo / tokens_chunk_size - 1;
    if (num_chunks < 1) {
        pad_tokens += tokens_chunk_size;
        num_chunks += 1;
    }
    return .{ .pad_tokens = pad_tokens, .num_chunks = num_chunks };
}

pub fn decodeOutputFrames(z_len: usize) usize {
    if (z_len == 1) return 1;
    const plan = decodeTemporalChunks(z_len);
    const z_pad = z_len + plan.pad_tokens;
    const chunk_dec = tokens_chunk_size * vae_ratio_t;
    var total: usize = 0;
    var final_ov: usize = 0;
    for (0..plan.num_chunks) |i| {
        const t0 = i * tokens_chunk_size;
        const t1 = t0 + tokens_chunk_size + token_overlap;
        const clip_tok = @min(t1, z_pad) -| @min(t0, z_pad);
        const clip_f = clip_tok * vae_ratio_t;
        for (0..2) |j| {
            const f0 = j * chunk_dec;
            const f1 = @min(f0 + chunk_dec, clip_f);
            const cf = (f1 -| f0) -| frame_pre_padding;
            if (j == 0) total += cf else final_ov = cf;
        }
    }
    total += final_ov;
    const intra_tail = clip_length % vae_ratio_t;
    var pad_frames: usize = 0;
    for (0..plan.pad_tokens) |k| {
        pad_frames += if ((z_len + k) % tokens_chunk_size == 0) intra_tail else vae_ratio_t;
    }
    return total - pad_frames;
}

pub const VideoVae = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: Kernels,
    lt_lib: lt.Library,
    lt_handle: lt.Handle,
    lt_ws: cuda.DeviceBuffer,
    gemm_cache: std.AutoHashMapUnmanaged(GemmKey, lt.Gemm) = .empty,
    rope_cache: std.AutoHashMapUnmanaged(RopeKey, cuda.DeviceBuffer) = .empty,
    ck: core.Checkpoint,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,
    fp16_accum: bool = true,

    mean_dev: u64 = 0,
    std_dev: u64 = 0,
    pq_w: u64 = 0,
    pq_b: u64 = 0,
    x_emb_w: u64 = 0,
    x_emb_b: u64 = 0,
    reg_tokens: u64 = 0,
    blocks: [num_layers]Block = undefined,
    norm_out_w: u64 = 0,
    norm_out_b: u64 = 0,
    proj_out_w: u64 = 0,
    proj_out_b: u64 = 0,

    cap_bs: usize = 0,
    cap_bpatches: usize = 0,
    z_dev: cuda.DeviceBuffer,
    tile_yx_dev: cuda.DeviceBuffer,
    in24_a: cuda.DeviceBuffer,
    in24_b: cuda.DeviceBuffer,
    x_emb_buf: cuda.DeviceBuffer,
    h_buf: cuda.DeviceBuffer,
    norm_buf: cuda.DeviceBuffer,
    qkv_buf: cuda.DeviceBuffer,
    q_buf: cuda.DeviceBuffer,
    k_buf: cuda.DeviceBuffer,
    v_buf: cuda.DeviceBuffer,
    attn_out: cuda.DeviceBuffer,
    ff_w1_buf: cuda.DeviceBuffer,
    ff_sw_buf: cuda.DeviceBuffer,
    proj_buf: cuda.DeviceBuffer,
    out_f32_buf: cuda.DeviceBuffer,

    const lt_ws_bytes: usize = 32 << 20;

    fn takeF16(v: *VideoVae, name: []const u8, elems: usize) !u64 {
        const t = try v.ck.get(name);
        if (t.dtype != .f16 or t.bytes.len != elems * 2) {
            std.log.err("h3_video_vae: tensor {s} mismatch (dtype={s}, bytes={d}, want={d})", .{
                name, @tagName(t.dtype), t.bytes.len, elems * 2,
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

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, path: []const u8) !*VideoVae {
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

        const v = try gpa.create(VideoVae);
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
            .z_dev = empty,
            .tile_yx_dev = try cuda.DeviceBuffer.alloc(d, max_tile_batch * 2 * 4),
            .in24_a = empty,
            .in24_b = empty,
            .x_emb_buf = empty,
            .h_buf = empty,
            .norm_buf = empty,
            .qkv_buf = empty,
            .q_buf = empty,
            .k_buf = empty,
            .v_buf = empty,
            .attn_out = empty,
            .ff_w1_buf = empty,
            .ff_sw_buf = empty,
            .proj_buf = empty,
            .out_f32_buf = empty,
        };
        errdefer v.deinitInner();

        try v.ck.add(std.fs.path.dirname(path) orelse ".", std.fs.path.basename(path));
        const bm = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&latents_mean));
        try v.buffers.append(gpa, bm);
        v.mean_dev = bm.ptr;
        const bs = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&latents_std));
        try v.buffers.append(gpa, bs);
        v.std_dev = bs.ptr;

        v.pq_w = try v.takeF16("post_quant_conv.weight", 24 * 24);
        v.pq_b = try v.takeF16("post_quant_conv.bias", 24);
        v.x_emb_w = try v.takeF16("decoder.x_embedder.weight", dim * 24);
        v.x_emb_b = try v.takeF16("decoder.x_embedder.bias", dim);
        v.reg_tokens = try v.takeF16("decoder.register_tokens", 4 * dim);

        var pbuf: [160]u8 = undefined;
        for (0..num_layers) |i| {
            v.blocks[i] = .{
                .norm1 = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.norm1.weight", .{i}), dim),
                .scale1 = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.scale1", .{i}), dim),
                .qkv_w = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.attn.to_qkv.weight", .{i}), dim * 3 * dim),
                .qkv_b = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.attn.to_qkv.bias", .{i}), dim * 3),
                .out_w = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.attn.to_out.weight", .{i}), dim * dim),
                .out_b = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.attn.to_out.bias", .{i}), dim),
                .norm2 = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.norm2.weight", .{i}), dim),
                .scale2 = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.scale2", .{i}), dim),
                .w1_w = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.ff.w1.weight", .{i}), ffn_dim * 2 * dim),
                .w1_b = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.ff.w1.bias", .{i}), ffn_dim * 2),
                .w2_w = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.ff.w2.weight", .{i}), dim * ffn_dim),
                .w2_b = try v.takeF16(try std.fmt.bufPrint(&pbuf, "decoder.transformer_blocks.{d}.ff.w2.bias", .{i}), dim),
            };
        }
        v.norm_out_w = try v.takeF16("decoder.norm_out.weight", dim);
        v.norm_out_b = try v.takeF16("decoder.norm_out.bias", dim);
        v.proj_out_w = try v.takeF16("decoder.proj_out.weight", 3072 * dim);
        v.proj_out_b = try v.takeF16("decoder.proj_out.bias", 3072);
        return v;
    }

    fn deinitInner(v: *VideoVae) void {
        var git = v.gemm_cache.valueIterator();
        while (git.next()) |g| g.deinit();
        v.gemm_cache.deinit(v.gpa);
        var rit = v.rope_cache.valueIterator();
        while (rit.next()) |b| b.free();
        v.rope_cache.deinit(v.gpa);
        for ([_]*cuda.DeviceBuffer{
            &v.out_f32_buf, &v.proj_buf, &v.ff_sw_buf,   &v.ff_w1_buf,
            &v.attn_out,    &v.v_buf,    &v.k_buf,       &v.q_buf,
            &v.qkv_buf,     &v.norm_buf, &v.h_buf,       &v.x_emb_buf,
            &v.in24_b,      &v.in24_a,   &v.tile_yx_dev, &v.z_dev,
        }) |b| b.free();
        for (v.buffers.items) |*b| b.free();
        v.buffers.deinit(v.gpa);
        v.ck.close();
        v.lt_ws.free();
        _ = v.lt_lib.api.cublasLtDestroy(v.lt_handle);
        v.lt_lib.close();
        v.k.unload();
        v.stream.deinit();
    }

    pub fn deinit(v: *VideoVae) void {
        const gpa = v.gpa;
        v.deinitInner();
        gpa.destroy(v);
    }

    fn ensureScratch(v: *VideoVae, bs: usize, b_patches: usize) !void {
        if (bs <= v.cap_bs and b_patches <= v.cap_bpatches) return;
        for ([_]*cuda.DeviceBuffer{
            &v.out_f32_buf, &v.proj_buf, &v.ff_sw_buf, &v.ff_w1_buf,
            &v.attn_out,    &v.v_buf,    &v.k_buf,     &v.q_buf,
            &v.qkv_buf,     &v.norm_buf, &v.h_buf,     &v.x_emb_buf,
            &v.in24_b,      &v.in24_a,
        }) |b| b.free();
        v.in24_a = try cuda.DeviceBuffer.alloc(v.d, b_patches * 24 * 2);
        v.in24_b = try cuda.DeviceBuffer.alloc(v.d, b_patches * 24 * 2);
        v.x_emb_buf = try cuda.DeviceBuffer.alloc(v.d, b_patches * dim * 2);
        v.h_buf = try cuda.DeviceBuffer.alloc(v.d, bs * dim * 2);
        v.norm_buf = try cuda.DeviceBuffer.alloc(v.d, bs * dim * 2);
        v.qkv_buf = try cuda.DeviceBuffer.alloc(v.d, bs * dim * 3 * 2);
        v.q_buf = try cuda.DeviceBuffer.alloc(v.d, bs * dim * 2);
        v.k_buf = try cuda.DeviceBuffer.alloc(v.d, bs * dim * 2);
        v.v_buf = try cuda.DeviceBuffer.alloc(v.d, bs * dim * 2);
        v.attn_out = try cuda.DeviceBuffer.alloc(v.d, bs * dim * 2);
        v.ff_w1_buf = try cuda.DeviceBuffer.alloc(v.d, bs * ffn_dim * 2 * 2);
        v.ff_sw_buf = try cuda.DeviceBuffer.alloc(v.d, bs * ffn_dim * 2);
        v.proj_buf = try cuda.DeviceBuffer.alloc(v.d, b_patches * 3072 * 2);
        v.out_f32_buf = try cuda.DeviceBuffer.alloc(v.d, b_patches * 3072 * 4);
        v.cap_bs = bs;
        v.cap_bpatches = b_patches;
    }

    fn runLinearF16(v: *VideoVae, x: u64, w: u64, y: u64, rows: usize, n_out: usize, k_in: usize) !void {
        const key: GemmKey = .{ .m = n_out, .n = rows, .k = k_in };
        const entry = try v.gemm_cache.getOrPut(v.gpa, key);
        if (!entry.found_existing) {
            errdefer _ = v.gemm_cache.remove(key);
            entry.value_ptr.* = try lt.Gemm.init(&v.lt_lib, v.lt_handle, .{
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
                .compute = if (v.fp16_accum and k_in >= 256) lt.compute_16f else lt.compute_32f,
            }, v.lt_ws.len);
        }
        try entry.value_ptr.run(1.0, w, x, 0.0, y, v.lt_ws.ptr, v.lt_ws.len, v.stream.handle);
    }

    fn getRope(v: *VideoVae, t_tile: usize, h_tile: usize, w_tile: usize) !u64 {
        const key: RopeKey = .{ .t = @intCast(t_tile), .h = @intCast(h_tile), .w = @intCast(w_tile) };
        const entry = try v.rope_cache.getOrPut(v.gpa, key);
        if (entry.found_existing) return entry.value_ptr.ptr;
        errdefer _ = v.rope_cache.remove(key);

        const num_patches = t_tile * h_tile * w_tile;
        const seq_len = num_patches + 5;
        const host = try v.gpa.alloc(f32, seq_len * 48);
        defer v.gpa.free(host);

        var inv_freq: [8]f64 = undefined;
        for (0..8) |fi| inv_freq[fi] = 1.0 / std.math.pow(f64, 100.0, @as(f64, @floatFromInt(fi)) * 0.125);
        const two_pi: f64 = 2.0 * std.math.pi;

        for (0..num_patches) |p| {
            const pt = p / (h_tile * w_tile);
            const rem = p % (h_tile * w_tile);
            const ph = rem / w_tile;
            const pw = rem % w_tile;
            const coords = [3]f64{
                @as(f16, @floatCast(2.0 * ((@as(f64, @floatFromInt(pt)) + 0.5) / @as(f64, @floatFromInt(t_tile))) - 1.0)),
                @as(f16, @floatCast(2.0 * ((@as(f64, @floatFromInt(ph)) + 0.5) / @as(f64, @floatFromInt(h_tile))) - 1.0)),
                @as(f16, @floatCast(2.0 * ((@as(f64, @floatFromInt(pw)) + 0.5) / @as(f64, @floatFromInt(w_tile))) - 1.0)),
            };
            for (0..3) |ax| {
                for (0..8) |fi| {
                    const ang = two_pi * coords[ax] * inv_freq[fi];
                    const pair = ax * 8 + fi;
                    host[p * 48 + pair * 2 + 0] = @floatCast(@as(f16, @floatCast(@cos(ang))));
                    host[p * 48 + pair * 2 + 1] = @floatCast(@as(f16, @floatCast(@sin(ang))));
                }
            }
        }
        for (num_patches..seq_len) |p| {
            for (0..24) |pair| {
                host[p * 48 + pair * 2 + 0] = 1.0;
                host[p * 48 + pair * 2 + 1] = 0.0;
            }
        }
        entry.value_ptr.* = try cuda.DeviceBuffer.fromHost(v.d, std.mem.sliceAsBytes(host));
        return entry.value_ptr.ptr;
    }

    pub fn decodeTileBatch(
        v: *VideoVae,
        z_dev_ptr: u64,
        apply_denorm: bool,
        t_tot: usize,
        h_lat: usize,
        w_lat: usize,
        t0: usize,
        t_tile: usize,
        h_tile: usize,
        w_tile: usize,
        tile_yx: []const i32,
        out_tiles: []f32,
    ) !void {
        const b = tile_yx.len / 2;
        const num_patches = t_tile * h_tile * w_tile;
        const seq_len = num_patches + 5;
        const bs = b * seq_len;
        const bs_pad = (bs + 15) & ~@as(usize, 15);
        const b_patches = b * num_patches;
        const bp_pad = (b_patches + 15) & ~@as(usize, 15);
        try v.ensureScratch(bs_pad, bp_pad);

        const rope_ptr = try v.getRope(t_tile, h_tile, w_tile);
        try v.tile_yx_dev.uploadAsync(0, std.mem.sliceAsBytes(tile_yx), v.stream.handle);

        {
            var a: cuda.Args = .{};
            a.add(z_dev_ptr);
            a.add(if (apply_denorm) v.mean_dev else @as(u64, 0));
            a.add(if (apply_denorm) v.std_dev else @as(u64, 0));
            a.add(v.tile_yx_dev.ptr);
            a.add(v.in24_a.ptr);
            for ([_]usize{ b, t_tot, h_lat, w_lat, t0, t_tile, h_tile, w_tile }) |x| a.add(cInt(x));
            try cuda.launch.launch(v.k.pack_tiles, .{ .grid = .{ .x = ceilDiv(b_patches, 256) }, .block = .{ .x = 256 } }, v.stream, &a);
        }
        try v.runLinearF16(v.in24_a.ptr, v.pq_w, v.in24_b.ptr, b_patches, 24, 24);
        {
            var a: cuda.Args = .{};
            a.add(v.in24_b.ptr);
            a.add(v.pq_b);
            a.add(cInt(b_patches));
            a.add(cInt(24));
            try cuda.launch.launch(v.k.add_bias, .{ .grid = .{ .x = 1, .y = @intCast(b_patches) }, .block = .{ .x = 32 } }, v.stream, &a);
        }
        try v.runLinearF16(v.in24_b.ptr, v.x_emb_w, v.x_emb_buf.ptr, b_patches, dim, 24);
        {
            var a: cuda.Args = .{};
            for ([_]u64{ v.x_emb_buf.ptr, v.x_emb_b, v.reg_tokens, v.h_buf.ptr }) |p| a.add(p);
            for ([_]usize{ b, num_patches, dim }) |x| a.add(cInt(x));
            try cuda.launch.launch(v.k.append_suffix, .{ .grid = .{ .x = ceilDiv(dim, 256), .y = @intCast(bs) }, .block = .{ .x = 256 } }, v.stream, &a);
        }

        {
            var a: cuda.Args = .{};
            for ([_]u64{ v.h_buf.ptr, v.blocks[0].norm1, v.norm_buf.ptr }) |p| a.add(p);
            a.add(cInt(bs));
            a.add(cInt(dim));
            a.add(norm_eps);
            try cuda.launch.launch(v.k.rmsnorm, .{ .grid = .{ .x = @intCast(bs) }, .block = .{ .x = 256 } }, v.stream, &a);
        }

        for (0..num_layers) |li| {
            const blk = v.blocks[li];
            try v.runLinearF16(v.norm_buf.ptr, blk.qkv_w, v.qkv_buf.ptr, bs_pad, dim * 3, dim);
            {
                var a: cuda.Args = .{};
                for ([_]u64{ v.qkv_buf.ptr, blk.qkv_b, rope_ptr, v.q_buf.ptr, v.k_buf.ptr, v.v_buf.ptr }) |p| a.add(p);
                for ([_]usize{ b, seq_len, heads }) |x| a.add(cInt(x));
                a.add(norm_eps);
                try cuda.launch.launch(v.k.qkv_norm_rope, .{ .grid = .{ .x = ceilDiv(bs * heads, 8) }, .block = .{ .x = 256 } }, v.stream, &a);
            }
            {
                var a: cuda.Args = .{};
                for ([_]u64{ v.q_buf.ptr, v.k_buf.ptr, v.v_buf.ptr, v.attn_out.ptr }) |p| a.add(p);
                for ([_]usize{ b, heads, seq_len }) |x| a.add(cInt(x));
                a.add(@as(f32, 0.125));
                try cuda.launch.launch(v.k.fa2_d64, .{
                    .grid = .{ .x = ceilDiv(seq_len, 128), .y = @intCast(b * heads) },
                    .block = .{ .x = 256 },
                }, v.stream, &a);
            }
            try v.runLinearF16(v.attn_out.ptr, blk.out_w, v.qkv_buf.ptr, bs_pad, dim, dim);
            {
                var a: cuda.Args = .{};
                for ([_]u64{ v.h_buf.ptr, v.qkv_buf.ptr, blk.out_b, blk.scale1, blk.norm2, v.norm_buf.ptr }) |p| a.add(p);
                a.add(cInt(bs));
                a.add(cInt(dim));
                a.add(norm_eps);
                try cuda.launch.launch(v.k.res_scale_rmsnorm, .{ .grid = .{ .x = @intCast(bs) }, .block = .{ .x = 256 } }, v.stream, &a);
            }
            try v.runLinearF16(v.norm_buf.ptr, blk.w1_w, v.ff_w1_buf.ptr, bs_pad, ffn_dim * 2, dim);
            {
                var a: cuda.Args = .{};
                for ([_]u64{ v.ff_w1_buf.ptr, blk.w1_b, v.ff_sw_buf.ptr }) |p| a.add(p);
                a.add(cInt(bs));
                a.add(cInt(ffn_dim));
                try cuda.launch.launch(v.k.bias_swiglu, .{ .grid = .{ .x = ceilDiv(ffn_dim / 2, 256), .y = @intCast(bs) }, .block = .{ .x = 256 } }, v.stream, &a);
            }
            try v.runLinearF16(v.ff_sw_buf.ptr, blk.w2_w, v.qkv_buf.ptr, bs_pad, dim, ffn_dim);
            {
                const next_norm: u64 = if (li + 1 < num_layers) v.blocks[li + 1].norm1 else 0;
                var a: cuda.Args = .{};
                for ([_]u64{ v.h_buf.ptr, v.qkv_buf.ptr, blk.w2_b, blk.scale2, next_norm, v.norm_buf.ptr }) |p| a.add(p);
                a.add(cInt(bs));
                a.add(cInt(dim));
                a.add(norm_eps);
                try cuda.launch.launch(v.k.res_scale_rmsnorm, .{ .grid = .{ .x = @intCast(bs) }, .block = .{ .x = 256 } }, v.stream, &a);
            }
        }

        {
            var a: cuda.Args = .{};
            for ([_]u64{ v.h_buf.ptr, v.norm_out_w, v.norm_out_b, v.norm_buf.ptr }) |p| a.add(p);
            for ([_]usize{ b, seq_len, num_patches, dim }) |x| a.add(cInt(x));
            a.add(norm_eps);
            try cuda.launch.launch(v.k.layernorm_patches, .{ .grid = .{ .x = @intCast(b_patches) }, .block = .{ .x = 256 } }, v.stream, &a);
        }
        try v.runLinearF16(v.norm_buf.ptr, v.proj_out_w, v.proj_buf.ptr, bp_pad, 3072, dim);
        {
            const out_elems = b_patches * 3072;
            var a: cuda.Args = .{};
            for ([_]u64{ v.proj_buf.ptr, v.proj_out_b, v.out_f32_buf.ptr }) |p| a.add(p);
            for ([_]usize{ b, t_tile, h_tile, w_tile }) |x| a.add(cInt(x));
            try cuda.launch.launch(v.k.unpatchify, .{ .grid = .{ .x = ceilDiv(out_elems, 256) }, .block = .{ .x = 256 } }, v.stream, &a);
        }

        try v.out_f32_buf.downloadAsync(0, std.mem.sliceAsBytes(out_tiles), v.stream.handle);
        try v.stream.synchronize();
    }

    pub fn decodeRawSingleTile(v: *VideoVae, z_host: []const f32, t_lat: usize, h_lat: usize, w_lat: usize, out_host: []f32) !void {
        const z_bytes = z_host.len * 4;
        if (v.z_dev.len < z_bytes) {
            v.z_dev.free();
            v.z_dev = try cuda.DeviceBuffer.alloc(v.d, z_bytes);
        }
        try v.z_dev.uploadAsync(0, std.mem.sliceAsBytes(z_host), v.stream.handle);
        const yx = [2]i32{ 0, 0 };
        try v.decodeTileBatch(v.z_dev.ptr, false, t_lat, h_lat, w_lat, 0, t_lat, h_lat, w_lat, &yx, out_host);
    }

    pub fn decode(v: *VideoVae, z_host: []const f32, t_lat: usize, h_lat: usize, w_lat: usize, out_host: []f32) !void {
        return @import("cuda_video_vae_tiles.zig").decode(v, z_host, t_lat, h_lat, w_lat, out_host);
    }
};
