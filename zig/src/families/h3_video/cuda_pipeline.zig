//! Complete 100% zero-Python End-to-End MiniMax-H3 Video+Audio Pipeline (Lossless BF16, FP8+MXFP8, Turbo FastH3/LoRA4).
const std = @import("std");
const cuda = @import("cuda");
const fp4 = @import("cuda_nvfp4.zig");
const dit_m = @import("cuda_dit.zig");
const te_m = @import("cuda_te.zig");
const vvae_m = @import("cuda_video_vae.zig");
const venc_m = @import("cuda_video_vae_enc.zig");
const avae_m = @import("cuda_audio_vae.zig");
const mux = @import("mp4_mux.zig");

pub const Sampler = enum { euler, res_multistep };

pub const GenConfig = struct {
    arm: []const u8 = "turbo-fasth3", // lossless | fp8 | nvfp4 | turbo-fasth3 | turbo-lora4
    te_ckpt: []const u8,
    tok_json: []const u8,
    dit_ckpt: []const u8,
    lora_ckpt: ?[]const u8 = null,
    video_vae_ckpt: []const u8,
    audio_vae_ckpt: []const u8,
    prompt: []const u8,
    neg_prompt: []const u8 = "",
    image_path: ?[]const u8 = null,
    out_mp4: []const u8,
    width: usize = 768,
    height: usize = 448,
    frames: usize = 124, // aligned to 17k+5 (56=2.3s, 73=3.0s, 124=5.17s)
    steps: usize = 8,
    cfg_scale: f32 = 1.0,
    shift_video: f64 = 12.0,
    shift_audio: f64 = 3.0,
    sampler: Sampler = .res_multistep,
    sparse_mode: dit_m.vsa.SparseMode = .vsa,
    sparse_keep: f32 = 0.10,
    sparse_start_step: usize = 1, // step 0 stays dense (start_percent ~0.2)
    seed: u64 = 42,
    wrap_h3_prompt: bool = true,
    sequential: bool = false, // unload TE before DiT to minimize peak RAM on Lossless BF16
};

pub const GenMetrics = struct {
    load_te_s: f64 = 0,
    encode_te_s: f64 = 0,
    load_dit_s: f64 = 0,
    adaln_prep_s: f64 = 0,
    dit_steps_s: f64 = 0,
    video_vae_s: f64 = 0,
    audio_vae_s: f64 = 0,
    mux_s: f64 = 0,
    total_s: f64 = 0,
    n_frames: usize = 0,
    n_samples: usize = 0,
    latent_t: usize = 0,
    audio_t: usize = 0,
};

pub fn precisionForArm(arm: []const u8) fp4.Precision {
    if (std.mem.eql(u8, arm, "lossless")) return .bf16;
    if (std.mem.eql(u8, arm, "fp8")) return .fp8;
    if (std.mem.eql(u8, arm, "turbo-fasth3")) return .fasth3_nvfp4;
    return .nvfp4;
}

pub fn alignFrameCount(n_in: usize) usize {
    var n = @max(n_in, 5);
    while (n % 17 != 5) n += 1;
    return n;
}

pub fn videoLatentT(frame_count: usize) usize {
    return if (frame_count <= 5) 2 else ((frame_count - 5) / 17) * 5 + 2;
}

pub fn audioLatentT(frame_count: usize) usize {
    return @intFromFloat(@round(@as(f64, @floatFromInt(frame_count)) * 40.0 / 24.0));
}

fn timeShift(shift: f64, t: f64) f64 {
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return (shift * t) / (1.0 + (shift - 1.0) * t);
}

fn timeShiftSigma(sv: f64, shift_v: f64, shift_a: f64) f64 {
    return std.math.clamp(dit_m.timeShiftSigma(sv, shift_v, shift_a), 1e-6, 1.0);
}

fn formatH3Prompt(gpa: std.mem.Allocator, raw: []const u8, has_image: bool) ![]u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.indexOf(u8, trimmed, "integrated_multimodal_description:") != null or
        std.mem.indexOf(u8, trimmed, "subject_definitions:") != null)
    {
        return gpa.dupe(u8, trimmed);
    }
    const end_dot = if (trimmed.len == 0 or trimmed[trimmed.len - 1] == '.' or trimmed[trimmed.len - 1] == '!' or trimmed[trimmed.len - 1] == '?') "" else ".";
    if (has_image) {
        return std.fmt.allocPrint(
            gpa,
            "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.\n" ++
                "integrated_multimodal_description: [Shot 1] The video opens exactly on <Picture 1>. {s}{s}\n\n" ++
                "overall_soundscape: Natural ambient sound that matches the scene.\n\nnon_diegetic_music: N/A",
            .{ trimmed, end_dot },
        );
    }
    return std.fmt.allocPrint(
        gpa,
        "integrated_multimodal_description: [Shot 1] {s}{s}\n\n" ++
            "overall_soundscape: Natural ambient sound that matches the scene.\n\nnon_diegetic_music: N/A",
        .{ trimmed, end_dot },
    );
}

fn fillGaussian(buf: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var i: usize = 0;
    while (i < buf.len) : (i += 2) {
        var ur1 = rng.float(f64);
        if (ur1 < 1e-12) ur1 = 1e-12;
        const ur2 = rng.float(f64);
        const r = @sqrt(-2.0 * @log(ur1));
        const th = 2.0 * std.math.pi * ur2;
        buf[i] = @floatCast(r * @cos(th));
        if (i + 1 < buf.len) buf[i + 1] = @floatCast(r * @sin(th));
    }
}

fn nowSec(io: std.Io, start: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds)) / 1e9;
}

fn encodeCondImage(
    gpa: std.mem.Allocator,
    io: std.Io,
    venc: *venc_m.VideoVaeEncoder,
    image_path: []const u8,
    width: usize,
    height: usize,
    seed: u64,
) !struct { img: mux.LoadedImage, z: []f32 } {
    const img = try mux.loadImageRgb(gpa, io, image_path, width, height);
    errdefer img.deinit(gpa);
    const cz = try gpa.alloc(f32, 24 * (height / 16) * (width / 16));
    errdefer gpa.free(cz);
    try venc.encodeSingleFrame(img.chw_m1_1, height, width, cz);
    // Apply visual_cond_noise_aug=0.999 matching MiniMaxH3Model._cond_video_rows
    const aug_noise = try gpa.alloc(f32, cz.len);
    defer gpa.free(aug_noise);
    fillGaussian(aug_noise, seed +% 777);
    for (cz, aug_noise) |*z, n| z.* = 0.999 * z.* + 0.001 * n;
    return .{ .img = img, .z = cz };
}

fn runDenoiseLoop(
    gpa: std.mem.Allocator,
    io: std.Io,
    dit: *dit_m.Dit,
    cfg: GenConfig,
    pos_res: te_m.EncodeResult,
    neg_res: ?te_m.EncodeResult,
    cond_video_z: ?[]const f32,
    sigmas: []const f64,
    latent_t: usize,
    h_lat: usize,
    w_lat: usize,
    audio_t: usize,
    x_v: []f32,
    y_a: []f32,
) !void {
    const use_cfg = cfg.cfg_scale > 1.001;
    const use_mxfp8 = precisionForArm(cfg.arm) != .bf16;
    const has_img = cond_video_z != null;
    const x_a_in = try gpa.alloc(f32, y_a.len);
    defer gpa.free(x_a_in);
    const v_v = try gpa.alloc(f32, x_v.len);
    defer gpa.free(v_v);
    const v_a = try gpa.alloc(f32, y_a.len);
    defer gpa.free(v_a);
    const u_v: []f32 = if (use_cfg) try gpa.alloc(f32, x_v.len) else &.{};
    defer if (use_cfg) gpa.free(u_v);
    const u_a: []f32 = if (use_cfg) try gpa.alloc(f32, y_a.len) else &.{};
    defer if (use_cfg) gpa.free(u_a);
    const den_v = try gpa.alloc(f32, x_v.len);
    defer gpa.free(den_v);
    const den_a = try gpa.alloc(f32, y_a.len);
    defer gpa.free(den_a);
    const old_den_v = try gpa.alloc(f32, x_v.len);
    defer gpa.free(old_den_v);
    const old_den_a = try gpa.alloc(f32, y_a.len);
    defer gpa.free(old_den_a);
    var have_old_den = false;

    fillGaussian(x_v, cfg.seed);
    fillGaussian(y_a, cfg.seed +% 1);

    const audio_scale: f64 = cfg.shift_video / cfg.shift_audio;
    const t_steps0 = std.Io.Clock.awake.now(io);
    for (0..cfg.steps) |si| {
        const sv = sigmas[si];
        const sv_next = sigmas[si + 1];
        const sa = timeShiftSigma(sv, cfg.shift_video, cfg.shift_audio);
        const carry: f32 = @floatCast(sa / @max(sv, 1e-6));
        for (y_a, x_a_in) |ya, *xa| xa.* = ya * carry;

        const step_sparse: dit_m.vsa.SparseMode = if (si >= cfg.sparse_start_step) cfg.sparse_mode else .dense;
        const fp_pos: dit_m.ForwardParams = .{
            .text_len = pos_res.seq_len,
            .text_tags = pos_res.tags,
            .latent_t = latent_t,
            .latent_h = h_lat,
            .latent_w = w_lat,
            .audio_t = audio_t,
            .has_cond_video = has_img,
            .cond_t = if (has_img) 1 else 0,
            .cond_frame_index = 0,
            .sigma_v = sv,
            .shift_video = cfg.shift_video,
            .shift_audio = cfg.shift_audio,
            .visual_cond_noise_aug = 0.999,
            .use_mxfp8_attn = use_mxfp8,
            .sparse_mode = step_sparse,
            .sparse_keep_ratio = cfg.sparse_keep,
        };
        try dit.forwardStep(fp_pos, pos_res.cond_bf16, x_v, x_a_in, cond_video_z, v_v, v_a);

        // Convert audio velocity to carried d/d(sigma_v) matching MiniMaxH3Model.forward
        const c1: f32 = @floatCast(1.0 - audio_scale);
        const c2: f32 = @floatCast(1.0 + (audio_scale - 1.0) * sa);
        for (v_a, x_a_in) |*va, xa| va.* = c1 * xa + c2 * va.*;

        if (use_cfg) {
            const nr = neg_res.?;
            var fp_neg = fp_pos;
            fp_neg.text_len = nr.seq_len;
            fp_neg.text_tags = nr.tags;
            try dit.forwardStep(fp_neg, nr.cond_bf16, x_v, x_a_in, cond_video_z, u_v, u_a);
            for (u_a, x_a_in) |*ua, xa| ua.* = c1 * xa + c2 * ua.*;
            const g = cfg.cfg_scale;
            for (v_v, u_v) |*vc, vu| vc.* = vu + g * (vc.* - vu);
            for (v_a, u_a) |*vc, vu| vc.* = vu + g * (vc.* - vu);
        }

        const sv_f: f32 = @floatCast(sv);
        for (x_v, v_v, den_v) |x, v, *d| d.* = x - sv_f * v;
        for (y_a, v_a, den_a) |x, v, *d| d.* = x - sv_f * v;

        if (cfg.sampler == .euler or sv_next <= 1e-12 or !have_old_den) {
            if (sv_next <= 1e-12) {
                @memcpy(x_v, den_v);
                @memcpy(y_a, den_a);
            } else {
                const dt: f32 = @floatCast(sv_next - sv);
                for (x_v, v_v) |*x, v| x.* += v * dt;
                for (y_a, v_a) |*x, v| x.* += v * dt;
            }
        } else {
            // Exact 2nd-order res_multistep (eta = 0) matching comfy/k_diffusion/sampling.py
            const t_cur = -@log(sv);
            const t_prev = -@log(sigmas[si - 1]);
            const t_next = -@log(sv_next);
            const h_step = t_next - t_cur;
            const c2_r = (t_prev - t_cur) / h_step;
            const nh = -h_step;
            const phi1 = std.math.expm1(nh) / nh;
            const phi2 = (phi1 - 1.0) / nh;
            const b1: f32 = @floatCast(phi1 - phi2 / c2_r);
            const b2: f32 = @floatCast(phi2 / c2_r);
            const exp_nh: f32 = @floatCast(@exp(nh));
            const hf: f32 = @floatCast(h_step);
            for (x_v, den_v, old_den_v) |*x, d0, d1| x.* = exp_nh * x.* + hf * (b1 * d0 + b2 * d1);
            for (y_a, den_a, old_den_a) |*x, d0, d1| x.* = exp_nh * x.* + hf * (b1 * d0 + b2 * d1);
        }
        @memcpy(old_den_v, den_v);
        @memcpy(old_den_a, den_a);
        have_old_den = true;
        std.debug.print("  [H3 {s}] step {d}/{d} sigma_v={d:.4} sigma_a={d:.4} sparse={s} elapsed={d:.1}s\n", .{
            cfg.arm, si + 1, cfg.steps, sv, sa, @tagName(step_sparse), nowSec(io, t_steps0),
        });
    }
    const inv_asc: f32 = @floatCast(1.0 / audio_scale);
    for (y_a) |*v| v.* *= inv_asc;
}

/// Persistent warm-resident GPU engine for HTTP serving (0 s model load + cached AdaLN schedule).
pub const WarmEngine = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    ctx: *const cuda.Context,
    arm: []const u8,
    te_ckpt: []const u8,
    tok_json: []const u8,
    video_vae_ckpt: []const u8,
    sequential: bool,
    te: ?*te_m.TextEncoder,
    dit: *dit_m.Dit,
    vvae: *vvae_m.VideoVae,
    avae: *avae_m.AudioVae,
    venc: ?*venc_m.VideoVaeEncoder,
    sched_steps: usize = 0,
    sched_sv: f64 = 0,
    sched_sa: f64 = 0,
    sched_has_img: bool = false,
    load_total_s: f64 = 0,
    resident_bytes: usize = 0,

    pub const LoadCfg = struct {
        arm: []const u8,
        te_ckpt: []const u8,
        tok_json: []const u8,
        dit_ckpt: []const u8,
        lora_ckpt: ?[]const u8 = null,
        video_vae_ckpt: []const u8,
        audio_vae_ckpt: []const u8,
        sequential: bool = false,
    };

    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, cfg: LoadCfg) !*WarmEngine {
        const t0 = std.Io.Clock.awake.now(io);
        const self = try gpa.create(WarmEngine);
        errdefer gpa.destroy(self);

        var bytes: usize = 0;
        var te_opt: ?*te_m.TextEncoder = null;
        if (!cfg.sequential) {
            te_opt = try te_m.TextEncoder.load(gpa, io, ctx, cfg.te_ckpt, cfg.tok_json, true);
            bytes += te_opt.?.bytes;
        }
        errdefer if (te_opt) |t| t.deinit();

        const dit = try dit_m.Dit.loadWithLora(gpa, io, ctx, cfg.dit_ckpt, cfg.lora_ckpt, precisionForArm(cfg.arm));
        errdefer dit.deinit();
        bytes += dit.w.bytes;

        const vvae = try vvae_m.VideoVae.load(gpa, io, ctx, cfg.video_vae_ckpt);
        errdefer vvae.deinit();
        bytes += vvae.bytes;

        const avae = try avae_m.AudioVae.load(gpa, io, ctx, cfg.audio_vae_ckpt);
        errdefer avae.deinit();
        bytes += avae.bytes;

        const venc = try venc_m.VideoVaeEncoder.load(gpa, io, ctx, cfg.video_vae_ckpt);
        errdefer venc.deinit();
        bytes += venc.bytes;

        self.* = .{
            .gpa = gpa,
            .io = io,
            .ctx = ctx,
            .arm = cfg.arm,
            .te_ckpt = cfg.te_ckpt,
            .tok_json = cfg.tok_json,
            .video_vae_ckpt = cfg.video_vae_ckpt,
            .sequential = cfg.sequential,
            .te = te_opt,
            .dit = dit,
            .vvae = vvae,
            .avae = avae,
            .venc = venc,
            .load_total_s = nowSec(io, t0),
            .resident_bytes = bytes,
        };
        return self;
    }

    pub fn deinit(self: *WarmEngine) void {
        if (self.venc) |v| v.deinit();
        self.avae.deinit();
        self.vvae.deinit();
        self.dit.deinit();
        if (self.te) |t| t.deinit();
        self.gpa.destroy(self);
    }

    pub fn generate(self: *WarmEngine, cfg: GenConfig) !GenMetrics {
        const gpa = self.gpa;
        const io = self.io;
        const t_all = std.Io.Clock.awake.now(io);
        var metrics: GenMetrics = .{};

        const frame_count = alignFrameCount(cfg.frames);
        const latent_t = videoLatentT(frame_count);
        const audio_t = audioLatentT(frame_count);
        const h_lat = cfg.height / 16;
        const w_lat = cfg.width / 16;
        metrics.latent_t = latent_t;
        metrics.audio_t = audio_t;

        const has_img = cfg.image_path != null;
        const prompt_final = if (cfg.wrap_h3_prompt) try formatH3Prompt(gpa, cfg.prompt, has_img) else try gpa.dupe(u8, cfg.prompt);
        defer gpa.free(prompt_final);

        var loaded_img: ?mux.LoadedImage = null;
        defer if (loaded_img) |im| im.deinit(gpa);
        var cond_video_z: ?[]f32 = null;
        defer if (cond_video_z) |cz| gpa.free(cz);

        if (cfg.image_path) |ip| {
            const ci = try encodeCondImage(gpa, io, self.venc.?, ip, cfg.width, cfg.height, cfg.seed);
            loaded_img = ci.img;
            cond_video_z = ci.z;
        }

        // Text (+Vision) encode: use resident TE or temporary sequential TE
        var temp_te: ?*te_m.TextEncoder = null;
        defer if (temp_te) |t| t.deinit();
        const te_ptr: *te_m.TextEncoder = if (self.te) |t| t else blk: {
            const t_te0 = std.Io.Clock.awake.now(io);
            temp_te = try te_m.TextEncoder.load(gpa, io, self.ctx, self.te_ckpt, self.tok_json, has_img);
            metrics.load_te_s = nowSec(io, t_te0);
            break :blk temp_te.?;
        };

        const t_enc0 = std.Io.Clock.awake.now(io);
        const pos_res = if (loaded_img) |im|
            try te_ptr.encodeTextWithImage(gpa, prompt_final, im.hwc_01, cfg.height, cfg.width)
        else
            try te_ptr.encodeText(gpa, prompt_final);
        defer pos_res.deinit(gpa);

        var neg_res: ?te_m.EncodeResult = null;
        defer if (neg_res) |nr| nr.deinit(gpa);
        if (cfg.cfg_scale > 1.001) neg_res = try te_ptr.encodeText(gpa, cfg.neg_prompt);
        metrics.encode_te_s = nowSec(io, t_enc0);

        if (temp_te) |t| {
            t.deinit();
            temp_te = null;
        }

        const sigmas = try gpa.alloc(f64, cfg.steps + 1);
        defer gpa.free(sigmas);
        for (0..cfg.steps) |i| {
            const t_lin = 1.0 - @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(cfg.steps));
            sigmas[i] = timeShift(cfg.shift_video, t_lin);
        }
        sigmas[cfg.steps] = 0.0;

        if (self.sched_steps != cfg.steps or self.sched_sv != cfg.shift_video or
            self.sched_sa != cfg.shift_audio or self.sched_has_img != has_img)
        {
            const t_ap0 = std.Io.Clock.awake.now(io);
            try self.dit.prepareSchedule(sigmas, cfg.shift_video, cfg.shift_audio, has_img, 0.999);
            metrics.adaln_prep_s = nowSec(io, t_ap0);
            self.sched_steps = cfg.steps;
            self.sched_sv = cfg.shift_video;
            self.sched_sa = cfg.shift_audio;
            self.sched_has_img = has_img;
        }

        const x_v = try gpa.alloc(f32, 24 * latent_t * h_lat * w_lat);
        defer gpa.free(x_v);
        const y_a = try gpa.alloc(f32, 32 * 2 * audio_t);
        defer gpa.free(y_a);

        const t_steps0 = std.Io.Clock.awake.now(io);
        try runDenoiseLoop(gpa, io, self.dit, cfg, pos_res, neg_res, cond_video_z, sigmas, latent_t, h_lat, w_lat, audio_t, x_v, y_a);
        metrics.dit_steps_s = nowSec(io, t_steps0);

        const t_vv0 = std.Io.Clock.awake.now(io);
        const n_frames = vvae_m.decodeOutputFrames(latent_t);
        metrics.n_frames = n_frames;
        const vid_rgb = try gpa.alloc(f32, 3 * n_frames * cfg.height * cfg.width);
        defer gpa.free(vid_rgb);
        try self.vvae.decode(x_v, latent_t, h_lat, w_lat, vid_rgb);
        metrics.video_vae_s = nowSec(io, t_vv0);

        const t_av0 = std.Io.Clock.awake.now(io);
        const n_samples = audio_t * 800;
        metrics.n_samples = n_samples;
        const aud_wav = try gpa.alloc(f32, 2 * n_samples);
        defer gpa.free(aud_wav);
        try self.avae.decode(y_a, audio_t, aud_wav);
        metrics.audio_vae_s = nowSec(io, t_av0);

        const t_mux0 = std.Io.Clock.awake.now(io);
        try mux.muxMp4(gpa, io, vid_rgb, n_frames, cfg.height, cfg.width, aud_wav, n_samples, cfg.out_mp4);
        metrics.mux_s = nowSec(io, t_mux0);
        metrics.total_s = nowSec(io, t_all);
        return metrics;
    }
};

pub fn generateVideo(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, cfg: GenConfig) !GenMetrics {
    const t_all = std.Io.Clock.awake.now(io);
    var metrics: GenMetrics = .{};

    const frame_count = alignFrameCount(cfg.frames);
    const latent_t = videoLatentT(frame_count);
    const audio_t = audioLatentT(frame_count);
    const h_lat = cfg.height / 16;
    const w_lat = cfg.width / 16;
    metrics.latent_t = latent_t;
    metrics.audio_t = audio_t;

    const has_img = cfg.image_path != null;
    const prompt_final = if (cfg.wrap_h3_prompt) try formatH3Prompt(gpa, cfg.prompt, has_img) else try gpa.dupe(u8, cfg.prompt);
    defer gpa.free(prompt_final);

    var loaded_img: ?mux.LoadedImage = null;
    defer if (loaded_img) |im| im.deinit(gpa);
    var cond_video_z: ?[]f32 = null;
    defer if (cond_video_z) |cz| gpa.free(cz);

    if (cfg.image_path) |ip| {
        const venc = try venc_m.VideoVaeEncoder.load(gpa, io, ctx, cfg.video_vae_ckpt);
        defer venc.deinit();
        const ci = try encodeCondImage(gpa, io, venc, ip, cfg.width, cfg.height, cfg.seed);
        loaded_img = ci.img;
        cond_video_z = ci.z;
    }

    const t_te0 = std.Io.Clock.awake.now(io);
    var te_opt: ?*te_m.TextEncoder = try te_m.TextEncoder.load(gpa, io, ctx, cfg.te_ckpt, cfg.tok_json, has_img);
    defer if (te_opt) |t| t.deinit();
    metrics.load_te_s = nowSec(io, t_te0);

    const t_enc0 = std.Io.Clock.awake.now(io);
    const pos_res = if (loaded_img) |im|
        try te_opt.?.encodeTextWithImage(gpa, prompt_final, im.hwc_01, cfg.height, cfg.width)
    else
        try te_opt.?.encodeText(gpa, prompt_final);
    defer pos_res.deinit(gpa);

    var neg_res: ?te_m.EncodeResult = null;
    defer if (neg_res) |nr| nr.deinit(gpa);
    if (cfg.cfg_scale > 1.001) neg_res = try te_opt.?.encodeText(gpa, cfg.neg_prompt);
    metrics.encode_te_s = nowSec(io, t_enc0);

    if (cfg.sequential) {
        te_opt.?.deinit();
        te_opt = null;
    }

    const t_dit0 = std.Io.Clock.awake.now(io);
    const dit = try dit_m.Dit.loadWithLora(gpa, io, ctx, cfg.dit_ckpt, cfg.lora_ckpt, precisionForArm(cfg.arm));
    defer dit.deinit();
    metrics.load_dit_s = nowSec(io, t_dit0);

    const sigmas = try gpa.alloc(f64, cfg.steps + 1);
    defer gpa.free(sigmas);
    for (0..cfg.steps) |i| {
        const t_lin = 1.0 - @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(cfg.steps));
        sigmas[i] = timeShift(cfg.shift_video, t_lin);
    }
    sigmas[cfg.steps] = 0.0;

    const t_ap0 = std.Io.Clock.awake.now(io);
    try dit.prepareSchedule(sigmas, cfg.shift_video, cfg.shift_audio, has_img, 0.999);
    metrics.adaln_prep_s = nowSec(io, t_ap0);

    const x_v = try gpa.alloc(f32, 24 * latent_t * h_lat * w_lat);
    defer gpa.free(x_v);
    const y_a = try gpa.alloc(f32, 32 * 2 * audio_t);
    defer gpa.free(y_a);

    const t_steps0 = std.Io.Clock.awake.now(io);
    try runDenoiseLoop(gpa, io, dit, cfg, pos_res, neg_res, cond_video_z, sigmas, latent_t, h_lat, w_lat, audio_t, x_v, y_a);
    metrics.dit_steps_s = nowSec(io, t_steps0);

    const t_vv0 = std.Io.Clock.awake.now(io);
    const vvae = try vvae_m.VideoVae.load(gpa, io, ctx, cfg.video_vae_ckpt);
    defer vvae.deinit();
    const n_frames = vvae_m.decodeOutputFrames(latent_t);
    metrics.n_frames = n_frames;
    const vid_rgb = try gpa.alloc(f32, 3 * n_frames * cfg.height * cfg.width);
    defer gpa.free(vid_rgb);
    try vvae.decode(x_v, latent_t, h_lat, w_lat, vid_rgb);
    metrics.video_vae_s = nowSec(io, t_vv0);

    const t_av0 = std.Io.Clock.awake.now(io);
    const avae = try avae_m.AudioVae.load(gpa, io, ctx, cfg.audio_vae_ckpt);
    defer avae.deinit();
    const n_samples = audio_t * 800;
    metrics.n_samples = n_samples;
    const aud_wav = try gpa.alloc(f32, 2 * n_samples);
    defer gpa.free(aud_wav);
    try avae.decode(y_a, audio_t, aud_wav);
    metrics.audio_vae_s = nowSec(io, t_av0);

    const t_mux0 = std.Io.Clock.awake.now(io);
    try mux.muxMp4(gpa, io, vid_rgb, n_frames, cfg.height, cfg.width, aud_wav, n_samples, cfg.out_mp4);
    metrics.mux_s = nowSec(io, t_mux0);
    metrics.total_s = nowSec(io, t_all);
    return metrics;
}
