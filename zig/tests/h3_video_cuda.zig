//! Native CUDA CLI, Parity Verifier & Benchmark Harness for MiniMax-H3 Video + Audio.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const h3v = @import("h3_video");

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn cosineSimF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    return dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
}

fn cosineSimBf16(a: []const u16, b: []const u16) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        const xf: f64 = bf16ToF32(x);
        const yf: f64 = bf16ToF32(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    return dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
}

fn maxAbsErrF32(a: []const f32, b: []const f32) f64 {
    var mx: f64 = 0;
    for (a, b) |x, y| {
        const d = @abs(@as(f64, x) - @as(f64, y));
        if (d > mx) mx = d;
    }
    return mx;
}

fn psnrF32(a: []const f32, b: []const f32, peak: f64) f64 {
    var mse: f64 = 0;
    for (a, b) |x, y| {
        const d = @as(f64, x) - @as(f64, y);
        mse += d * d;
    }
    mse /= @floatFromInt(a.len);
    if (mse <= 1e-20) return 120.0;
    return 10.0 * std.math.log10((peak * peak) / mse);
}

fn readTyped(comptime T: type, io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]T {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(512 << 20));
    defer gpa.free(raw);
    if (raw.len % @sizeOf(T) != 0) return error.InvalidFile;
    const out = try gpa.alloc(T, raw.len / @sizeOf(T));
    @memcpy(std.mem.sliceAsBytes(out), raw);
    return out;
}

fn testAudioVae(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, ckpt: []const u8, ref_dir: []const u8) !void {
    const t0 = std.Io.Clock.awake.now(io);
    const vae = try h3v.audio_vae.AudioVae.load(gpa, io, ctx, ckpt);
    defer vae.deinit();
    const t_load = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
    std.debug.print("AudioVae loaded ({d:.1} MiB) in {d:.1} ms\n", .{ @as(f64, @floatFromInt(vae.bytes)) / (1024 * 1024), t_load });
    const z_5 = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/z_1x32x2x200.f32", .{ref_dir}));
    defer gpa.free(z_5);
    const y_5_ref = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/y_1x2x160000.f32", .{ref_dir}));
    defer gpa.free(y_5_ref);
    const y_5_got = try gpa.alloc(f32, y_5_ref.len);
    defer gpa.free(y_5_got);
    for (0..3) |_| try vae.decode(z_5, 200, y_5_got);
    std.debug.print("[T=200 5s parity] cos={d:.8} psnr={d:.2} dB max_err={e:.3}\n", .{
        cosineSimF32(y_5_got, y_5_ref), psnrF32(y_5_got, y_5_ref, 2.0), maxAbsErrF32(y_5_got, y_5_ref),
    });
}

fn testVideoVae(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, ckpt: []const u8, ref_dir: []const u8, quick: bool) !void {
    const t0 = std.Io.Clock.awake.now(io);
    const vae = try h3v.video_vae.VideoVae.load(gpa, io, ctx, ckpt);
    defer vae.deinit();
    const t_load = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
    std.debug.print("VideoVae loaded ({d:.1} MiB) in {d:.1} ms\n", .{ @as(f64, @floatFromInt(vae.bytes)) / (1024 * 1024), t_load });
    const z_vid = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/z_vid_1x24x7x24x32.f32", .{ref_dir}));
    defer gpa.free(z_vid);
    const y_vid_ref = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/y_vid_1x3x22x384x512.f32", .{ref_dir}));
    defer gpa.free(y_vid_ref);
    const y_vid_got = try gpa.alloc(f32, y_vid_ref.len);
    defer gpa.free(y_vid_got);
    try vae.decode(z_vid, 7, 24, 32, y_vid_got);
    std.debug.print("[full tiled+temp 22x384x512] cos={d:.8} psnr={d:.2} dB max_err={e:.3}\n", .{
        cosineSimF32(y_vid_got, y_vid_ref), psnrF32(y_vid_got, y_vid_ref, 1.0), maxAbsErrF32(y_vid_got, y_vid_ref),
    });
    if (quick) return;
}

fn testDit(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, mode: []const u8, ckpt: []const u8, ref_dir: []const u8, lora_path: ?[]const u8, do_bench: bool) !void {
    const prec: h3v.nvfp4.Precision = if (std.mem.eql(u8, mode, "bf16") or std.mem.eql(u8, mode, "lora4-bf16"))
        .bf16
    else if (std.mem.eql(u8, mode, "fp8"))
        .fp8
    else if (std.mem.eql(u8, mode, "nvfp4") or std.mem.eql(u8, mode, "nvfp4-mxfp8") or std.mem.eql(u8, mode, "lora4-nvfp4-sla"))
        .nvfp4
    else if (std.mem.eql(u8, mode, "fasth3") or std.mem.eql(u8, mode, "fasth3-vsa"))
        .fasth3_nvfp4
    else
        return error.InvalidMode;
    const use_mxfp8 = prec != .bf16;
    const sparse_mode: h3v.dit.vsa.SparseMode = if (std.mem.eql(u8, mode, "fasth3-vsa"))
        .vsa
    else if (std.mem.eql(u8, mode, "lora4-nvfp4-sla"))
        .sla
    else
        .dense;
    const keep_ratio: f32 = if (sparse_mode == .vsa) 0.10 else 0.15;

    const t0 = std.Io.Clock.awake.now(io);
    const dit = try h3v.dit.Dit.loadWithLora(gpa, io, ctx, ckpt, lora_path, prec);
    defer dit.deinit();
    const t_load = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    std.debug.print("DiT[{s}] loaded ({d:.2} GiB resident GPU weights) in {d:.2} s\n", .{
        mode, @as(f64, @floatFromInt(dit.w.bytes)) / (1024 * 1024 * 1024), t_load,
    });

    // 1. Surgical Parity Fixture (text=64, cond=1x16x16, audio=20, video=5x16x16 -> S=488)
    const ctx_in = try readTyped(u16, io, gpa, try std.fmt.allocPrint(gpa, "{s}/context_64x5120.bf16", .{ref_dir}));
    defer gpa.free(ctx_in);
    const tags = try readTyped(i32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/text_tags_64.i32", .{ref_dir}));
    defer gpa.free(tags);
    const vid_x = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/video_x_1x24x5x16x16.f32", .{ref_dir}));
    defer gpa.free(vid_x);
    const aud_x = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/audio_x_1x32x2x20.f32", .{ref_dir}));
    defer gpa.free(aud_x);
    const cond_v = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/cond_vid_1x24x1x16x16.f32", .{ref_dir}));
    defer gpa.free(cond_v);

    const ref_txt = try readTyped(u16, io, gpa, try std.fmt.allocPrint(gpa, "{s}/refined_text_64x5376.bf16", .{ref_dir}));
    defer gpa.free(ref_txt);
    const ref_b0 = try readTyped(u16, io, gpa, try std.fmt.allocPrint(gpa, "{s}/block0_488x5376.bf16", .{ref_dir}));
    defer gpa.free(ref_b0);
    const ref_b49 = try readTyped(u16, io, gpa, try std.fmt.allocPrint(gpa, "{s}/block49_488x5376.bf16", .{ref_dir}));
    defer gpa.free(ref_b49);
    const ref_v = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/out_v_1x24x5x16x16.f32", .{ref_dir}));
    defer gpa.free(ref_v);
    const ref_a = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/out_a_1x32x2x20.f32", .{ref_dir}));
    defer gpa.free(ref_a);

    const got_txt = try gpa.alloc(u16, ref_txt.len);
    defer gpa.free(got_txt);
    const got_b0 = try gpa.alloc(u16, ref_b0.len);
    defer gpa.free(got_b0);
    const got_b49 = try gpa.alloc(u16, ref_b49.len);
    defer gpa.free(got_b49);
    const got_v = try gpa.alloc(f32, ref_v.len);
    defer gpa.free(got_v);
    const got_a = try gpa.alloc(f32, ref_a.len);
    defer gpa.free(got_a);

    try dit.forwardStep(.{
        .text_len = 64,
        .text_tags = tags,
        .latent_t = 5,
        .latent_h = 16,
        .latent_w = 16,
        .audio_t = 20,
        .has_cond_video = true,
        .cond_t = 1,
        .cond_frame_index = 0,
        .sigma_v = 0.85,
        .visual_cond_noise_aug = 1.0,
        .use_mxfp8_attn = use_mxfp8,
        .dump_refined_text = got_txt,
        .dump_block0 = got_b0,
        .dump_block49 = got_b49,
    }, ctx_in, vid_x, aud_x, cond_v, got_v, got_a);

    std.debug.print("[DiT {s} parity] refined_text_cos={d:.6} block0_cos={d:.6} block49_cos={d:.6}\n", .{
        mode, cosineSimBf16(got_txt, ref_txt), cosineSimBf16(got_b0, ref_b0), cosineSimBf16(got_b49, ref_b49),
    });
    std.debug.print("[DiT {s} parity] out_v_cos={d:.6} (max_err={e:.3}) out_a_cos={d:.6} (max_err={e:.3})\n", .{
        mode, cosineSimF32(got_v, ref_v), maxAbsErrF32(got_v, ref_v), cosineSimF32(got_a, ref_a), maxAbsErrF32(got_a, ref_a),
    });

    if (sparse_mode != .dense) {
        // Gate #1: Sparse kernel at keep=100% (SLA) vs Dense MXFP8!
        const eq_v = try gpa.alloc(f32, ref_v.len);
        defer gpa.free(eq_v);
        const eq_a = try gpa.alloc(f32, ref_a.len);
        defer gpa.free(eq_a);
        try dit.forwardStep(.{
            .text_len = 64,
            .text_tags = tags,
            .latent_t = 5,
            .latent_h = 16,
            .latent_w = 16,
            .audio_t = 20,
            .has_cond_video = true,
            .cond_t = 1,
            .cond_frame_index = 0,
            .sigma_v = 0.85,
            .visual_cond_noise_aug = 1.0,
            .use_mxfp8_attn = true,
            .sparse_mode = .sla,
            .sparse_keep_ratio = 1.0,
        }, ctx_in, vid_x, aud_x, cond_v, eq_v, eq_a);
        std.debug.print("[Sparse-100% vs Dense MXFP8] out_v_cos={d:.6} (max_err={e:.3}) out_a_cos={d:.6} (max_err={e:.3})\n", .{
            cosineSimF32(eq_v, got_v), maxAbsErrF32(eq_v, got_v), cosineSimF32(eq_a, got_a), maxAbsErrF32(eq_a, got_a),
        });
    }

    if (!do_bench) return;

    // 2. Real Full-Resolution Benchmarks matching PyTorch baseline shapes!
    const shapes = [_]struct { name: []const u8, tl: usize, hl: usize, wl: usize, at: usize, txt: usize }{
        .{ .name = "768x448_T31", .tl = 31, .hl = 28, .wl = 48, .at = 200, .txt = 128 },
        .{ .name = "1344x768_T37_5s", .tl = 37, .hl = 48, .wl = 84, .at = 200, .txt = 128 },
    };
    for (shapes) |sh| {
        const cb = try gpa.alloc(u16, sh.txt * 5120);
        defer gpa.free(cb);
        @memset(cb, 0x3C00);
        const vx = try gpa.alloc(f32, 24 * sh.tl * sh.hl * sh.wl);
        defer gpa.free(vx);
        @memset(vx, 0.1);
        const ax = try gpa.alloc(f32, 32 * 2 * sh.at);
        defer gpa.free(ax);
        @memset(ax, 0.1);
        const ov = try gpa.alloc(f32, vx.len);
        defer gpa.free(ov);
        const oa = try gpa.alloc(f32, ax.len);
        defer gpa.free(oa);

        const fp: h3v.dit.ForwardParams = .{
            .text_len = sh.txt,
            .latent_t = sh.tl,
            .latent_h = sh.hl,
            .latent_w = sh.wl,
            .audio_t = sh.at,
            .sigma_v = 0.85,
            .use_mxfp8_attn = use_mxfp8,
            .sparse_mode = sparse_mode,
            .sparse_keep_ratio = keep_ratio,
        };
        // Warmup (also autotunes Fp4Linear plans!)
        try dit.forwardStep(fp, cb, vx, ax, null, ov, oa);
        const s0 = std.Io.Clock.awake.now(io);
        try dit.forwardStep(fp, cb, vx, ax, null, ov, oa);
        const dt = @as(f64, @floatFromInt(s0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
        std.debug.print("[TF DiT {s} {s}] 1 step = {d:.2} s (weights={d:.2} GiB)\n", .{
            mode, sh.name, dt, @as(f64, @floatFromInt(dit.w.bytes)) / (1024 * 1024 * 1024),
        });
    }
}

fn testTe(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, ckpt: []const u8, tok_json: []const u8, ref_dir: []const u8) !void {
    const t0 = std.Io.Clock.awake.now(io);
    const enc = try h3v.te.TextEncoder.load(gpa, io, ctx, ckpt, tok_json, true);
    defer enc.deinit();
    const t_load = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    std.debug.print("TE[{s}] loaded ({d:.2} GiB GPU) in {d:.2} s\n", .{
        if (enc.is_nvfp4) "nvfp4-awq" else "bf16",
        @as(f64, @floatFromInt(enc.bytes)) / (1024 * 1024 * 1024),
        t_load,
    });

    const cases = [_]struct { name: []const u8, prompt: []const u8 }{
        .{ .name = "en", .prompt = "A golden retriever puppy running across a sunlit green meadow, birds chirping and wind rustling through the grass." },
        .{ .name = "de", .prompt = "Ein junger Hund rennt über eine sonnige Sommerwiese, man hört fröhliches Vogelgezwitscher und sanften Wind im Gras." },
        .{ .name = "empty", .prompt = "" },
    };
    for (cases) |c| {
        const ref_cond = try readTyped(u16, io, gpa, try std.fmt.allocPrint(gpa, "{s}/{s}_cond.bf16", .{ ref_dir, c.name }));
        defer gpa.free(ref_cond);
        const ref_ids = try readTyped(i32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/{s}_ids.i32", .{ ref_dir, c.name }));
        defer gpa.free(ref_ids);
        // Warmup + timed run
        const w_res = try enc.encodeText(gpa, c.prompt);
        w_res.deinit(gpa);
        const s0 = std.Io.Clock.awake.now(io);
        const res = try enc.encodeText(gpa, c.prompt);
        defer res.deinit(gpa);
        const ms = @as(f64, @floatFromInt(s0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
        std.debug.print("  [TE {s}] seq={d} (ref={d}) time={d:.1} ms cond_cos={d:.6}\n", .{
            c.name, res.seq_len, ref_ids.len, ms, cosineSimBf16(res.cond_bf16, ref_cond),
        });
    }

    // I2V case
    const img_hwc = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/i2v_img_768x1344x3.f32", .{ref_dir}));
    defer gpa.free(img_hwc);
    const ref_i2v = try readTyped(u16, io, gpa, try std.fmt.allocPrint(gpa, "{s}/i2v_cond.bf16", .{ref_dir}));
    defer gpa.free(ref_i2v);
    const ref_tags = try readTyped(i32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/i2v_tags.i32", .{ref_dir}));
    defer gpa.free(ref_tags);
    const i2v_prompt = "The camera slowly pans right as gentle ocean waves roll onto the shore.";
    const w_i2v = try enc.encodeTextWithImage(gpa, i2v_prompt, img_hwc, 768, 1344);
    w_i2v.deinit(gpa);
    const s0 = std.Io.Clock.awake.now(io);
    const res_i2v = try enc.encodeTextWithImage(gpa, i2v_prompt, img_hwc, 768, 1344);
    defer res_i2v.deinit(gpa);
    const ms = @as(f64, @floatFromInt(s0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
    const tags_ok = std.mem.eql(i32, res_i2v.tags, ref_tags);
    std.debug.print("  [TE i2v] seq={d} (ref={d}) tags_exact={} time={d:.1} ms cond_cos={d:.6} pre={d:.6} vis={d:.6} post={d:.6}\n", .{
        res_i2v.seq_len,                                                         ref_tags.len,                                                                                tags_ok,                                                                   ms, cosineSimBf16(res_i2v.cond_bf16, ref_i2v),
        cosineSimBf16(res_i2v.cond_bf16[0 .. 7 * 5120], ref_i2v[0 .. 7 * 5120]), cosineSimBf16(res_i2v.cond_bf16[7 * 5120 .. 1015 * 5120], ref_i2v[7 * 5120 .. 1015 * 5120]), cosineSimBf16(res_i2v.cond_bf16[1015 * 5120 ..], ref_i2v[1015 * 5120 ..]),
    });
}

fn testVideoVaeEnc(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, ckpt: []const u8, ref_dir: []const u8) !void {
    const t0 = std.Io.Clock.awake.now(io);
    const enc = try h3v.video_vae_enc.VideoVaeEncoder.load(gpa, io, ctx, ckpt);
    defer enc.deinit();
    const t_load = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
    std.debug.print("VideoVaeEncoder loaded ({d:.1} MiB GPU) in {d:.2} s\n", .{ @as(f64, @floatFromInt(enc.bytes)) / (1024 * 1024), t_load });
    const img = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/img_i2v_1x3x1x768x1344.f32", .{ref_dir}));
    defer gpa.free(img);
    const ref_z = try readTyped(f32, io, gpa, try std.fmt.allocPrint(gpa, "{s}/z_i2v_1x24x1x48x84.f32", .{ref_dir}));
    defer gpa.free(ref_z);
    const got_z = try gpa.alloc(f32, ref_z.len);
    defer gpa.free(got_z);
    try enc.encodeSingleFrame(img, 768, 1344, got_z);
    const s0 = std.Io.Clock.awake.now(io);
    try enc.encodeSingleFrame(img, 768, 1344, got_z);
    const ms = @as(f64, @floatFromInt(s0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e6;
    std.debug.print("[VideoVaeEncoder 768x1344 I2V] time={d:.1} ms cos={d:.6} max_err={e:.3}\n", .{
        ms, cosineSimF32(got_z, ref_z), maxAbsErrF32(got_z, ref_z),
    });
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();

    if (args.len >= 2 and (std.mem.eql(u8, args[1], "serve") or std.mem.eql(u8, args[1], "--serve"))) {
        try h3v.cli.runServe(gpa, io, &ctx, args);
        return;
    }
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--generate")) {
        try h3v.cli.runGenerate(gpa, io, &ctx, args);
        return;
    }
    if (args.len >= 5 and std.mem.eql(u8, args[1], "--test-te")) {
        try testTe(gpa, io, &ctx, args[2], args[3], args[4]);
        return;
    }
    if (args.len >= 4 and std.mem.eql(u8, args[1], "--test-video-vae-enc")) {
        try testVideoVaeEnc(gpa, io, &ctx, args[2], args[3]);
        return;
    }
    if (args.len >= 4 and std.mem.eql(u8, args[1], "--test-audio-vae")) {
        try testAudioVae(gpa, io, &ctx, args[2], args[3]);
        return;
    }
    if (args.len >= 4 and std.mem.eql(u8, args[1], "--test-video-vae")) {
        try testVideoVae(gpa, io, &ctx, args[2], args[3], args.len >= 5 and std.mem.eql(u8, args[4], "--quick"));
        return;
    }
    if (args.len >= 5 and std.mem.eql(u8, args[1], "--test-dit")) {
        var bench = false;
        var lora_path: ?[]const u8 = null;
        var ai: usize = 5;
        while (ai < args.len) : (ai += 1) {
            if (std.mem.eql(u8, args[ai], "--bench")) {
                bench = true;
            } else if (std.mem.eql(u8, args[ai], "--lora") and ai + 1 < args.len) {
                ai += 1;
                lora_path = args[ai];
            }
        }
        try testDit(gpa, io, &ctx, args[2], args[3], args[4], lora_path, bench);
        return;
    }
    std.debug.print("Usage: tf-h3-video serve|--generate|--test-audio-vae|--test-video-vae|--test-dit\n", .{});
}
