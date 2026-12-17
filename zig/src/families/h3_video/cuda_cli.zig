//! CLI argument and environment resolution for MiniMax-H3 Video + Audio (--generate and serve).
const std = @import("std");
const cuda = @import("cuda");
const pipe = @import("cuda_pipeline.zig");
const vsa = @import("cuda_dit_vsa.zig");
const srv = @import("cuda_server.zig");

const ResolvedPaths = struct {
    te: []const u8,
    tok: []const u8,
    dit: []const u8,
    lora: ?[]const u8,
    vvae: []const u8,
    avae: []const u8,
    owned: [6]?[]u8 = .{ null, null, null, null, null, null },

    fn deinit(self: ResolvedPaths, gpa: std.mem.Allocator) void {
        for (self.owned) |o| if (o) |b| gpa.free(b);
    }
};

fn resolvePaths(
    gpa: std.mem.Allocator,
    arm: []const u8,
    model_root: []const u8,
    te_o: ?[]const u8,
    tok_o: ?[]const u8,
    dit_o: ?[]const u8,
    lora_o: ?[]const u8,
    vvae_o: ?[]const u8,
    avae_o: ?[]const u8,
) !ResolvedPaths {
    const is_lossless = std.mem.eql(u8, arm, "lossless");
    const is_fasth3 = std.mem.eql(u8, arm, "turbo-fasth3");
    const is_lora4 = std.mem.eql(u8, arm, "turbo-lora4");
    var r: ResolvedPaths = .{ .te = "", .tok = "", .dit = "", .lora = null, .vvae = "", .avae = "" };
    if (te_o) |v| {
        r.te = v;
    } else {
        r.owned[0] = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ model_root, if (is_lossless) "comfy/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors" else "fasth3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" });
        r.te = r.owned[0].?;
    }
    if (tok_o) |v| {
        r.tok = v;
    } else {
        r.owned[1] = try std.fmt.allocPrint(gpa, "{s}/minimax-h3-ref/FL2VA/tokenizer/tokenizer.json", .{model_root});
        r.tok = r.owned[1].?;
    }
    if (dit_o) |v| {
        r.dit = v;
    } else {
        r.owned[2] = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ model_root, if (is_fasth3) "fasth3/diffusion_models/fastvideo_fasth3_8step_v2_pruned_nvfp4.safetensors" else "comfy/diffusion_models/minimax_h3_fl2va_bf16.safetensors" });
        r.dit = r.owned[2].?;
    }
    if (lora_o) |v| {
        r.lora = v;
    } else if (is_lora4) {
        r.owned[3] = try std.fmt.allocPrint(gpa, "{s}/lora/minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors", .{model_root});
        r.lora = r.owned[3].?;
    }
    if (vvae_o) |v| {
        r.vvae = v;
    } else {
        r.owned[4] = try std.fmt.allocPrint(gpa, "{s}/fasth3/vae/minimax_h3_video_vae_fp16.safetensors", .{model_root});
        r.vvae = r.owned[4].?;
    }
    if (avae_o) |v| {
        r.avae = v;
    } else {
        r.owned[5] = try std.fmt.allocPrint(gpa, "{s}/fasth3/vae/minimax_h3_audio_vae_fp32.safetensors", .{model_root});
        r.avae = r.owned[5].?;
    }
    return r;
}

pub fn runGenerate(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, args: []const [:0]const u8) !void {
    var arm: []const u8 = "turbo-fasth3";
    var prompt: []const u8 = "A golden retriever puppy running happily across a sunlit green meadow, birds chirping and wind rustling through the grass.";
    var image_path: ?[]const u8 = null;
    var out_mp4: []const u8 = "/tmp/h3_out.mp4";
    var width: usize = 768;
    var height: usize = 448;
    var frames: usize = 73;
    var steps_opt: ?usize = null;
    var cfg_opt: ?f32 = null;
    var seed: u64 = 42;
    var sequential = false;
    var model_root: []const u8 = "/models";
    var te_o: ?[]const u8 = null;
    var tok_o: ?[]const u8 = null;
    var dit_o: ?[]const u8 = null;
    var lora_o: ?[]const u8 = null;
    var vvae_o: ?[]const u8 = null;
    var avae_o: ?[]const u8 = null;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--arm") and i + 1 < args.len) {
            i += 1;
            arm = args[i];
        } else if (std.mem.eql(u8, a, "--prompt") and i + 1 < args.len) {
            i += 1;
            prompt = args[i];
        } else if (std.mem.eql(u8, a, "--image") and i + 1 < args.len) {
            i += 1;
            image_path = args[i];
        } else if (std.mem.eql(u8, a, "--out") and i + 1 < args.len) {
            i += 1;
            out_mp4 = args[i];
        } else if (std.mem.eql(u8, a, "--width") and i + 1 < args.len) {
            i += 1;
            width = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--height") and i + 1 < args.len) {
            i += 1;
            height = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--frames") and i + 1 < args.len) {
            i += 1;
            frames = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--steps") and i + 1 < args.len) {
            i += 1;
            steps_opt = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--cfg") and i + 1 < args.len) {
            i += 1;
            cfg_opt = try std.fmt.parseFloat(f32, args[i]);
        } else if (std.mem.eql(u8, a, "--seed") and i + 1 < args.len) {
            i += 1;
            seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, a, "--model-root") and i + 1 < args.len) {
            i += 1;
            model_root = args[i];
        } else if (std.mem.eql(u8, a, "--te") and i + 1 < args.len) {
            i += 1;
            te_o = args[i];
        } else if (std.mem.eql(u8, a, "--tok") and i + 1 < args.len) {
            i += 1;
            tok_o = args[i];
        } else if (std.mem.eql(u8, a, "--dit") and i + 1 < args.len) {
            i += 1;
            dit_o = args[i];
        } else if (std.mem.eql(u8, a, "--lora") and i + 1 < args.len) {
            i += 1;
            lora_o = args[i];
        } else if (std.mem.eql(u8, a, "--vvae") and i + 1 < args.len) {
            i += 1;
            vvae_o = args[i];
        } else if (std.mem.eql(u8, a, "--avae") and i + 1 < args.len) {
            i += 1;
            avae_o = args[i];
        } else if (std.mem.eql(u8, a, "--sequential")) {
            sequential = true;
        }
    }

    const is_lossless = std.mem.eql(u8, arm, "lossless");
    const is_fasth3 = std.mem.eql(u8, arm, "turbo-fasth3");
    const is_lora4 = std.mem.eql(u8, arm, "turbo-lora4");
    const rp = try resolvePaths(gpa, arm, model_root, te_o, tok_o, dit_o, lora_o, vvae_o, avae_o);
    defer rp.deinit(gpa);

    const steps = steps_opt orelse (if (is_lora4) @as(usize, 4) else if (is_fasth3) @as(usize, 8) else @as(usize, 25));
    const cfg_scale = cfg_opt orelse (if (is_lora4 or is_fasth3) @as(f32, 1.0) else @as(f32, 3.5));
    const sampler: pipe.Sampler = if (is_fasth3) .res_multistep else .euler;
    const sparse_mode: vsa.SparseMode = if (is_fasth3) .vsa else if (is_lora4) .sla else .dense;
    const sparse_keep: f32 = if (is_fasth3) 0.10 else 0.15;

    const m = try pipe.generateVideo(gpa, io, ctx, .{
        .arm = arm,
        .te_ckpt = rp.te,
        .tok_json = rp.tok,
        .dit_ckpt = rp.dit,
        .lora_ckpt = rp.lora,
        .video_vae_ckpt = rp.vvae,
        .audio_vae_ckpt = rp.avae,
        .prompt = prompt,
        .image_path = image_path,
        .out_mp4 = out_mp4,
        .width = width,
        .height = height,
        .frames = frames,
        .steps = steps,
        .cfg_scale = cfg_scale,
        .sampler = sampler,
        .sparse_mode = sparse_mode,
        .sparse_keep = sparse_keep,
        .seed = seed,
        .sequential = sequential or is_lossless,
    });
    std.debug.print(
        "[H3 DONE arm={s} {d}x{d} {d}f] te_load={d:.2}s te_enc={d:.2}s dit_load={d:.2}s adaln={d:.2}s dit={d:.2}s vvae={d:.2}s avae={d:.2}s mux={d:.2}s TOTAL={d:.2}s -> {s}\n",
        .{ arm, width, height, m.n_frames, m.load_te_s, m.encode_te_s, m.load_dit_s, m.adaln_prep_s, m.dit_steps_s, m.video_vae_s, m.audio_vae_s, m.mux_s, m.total_s, out_mp4 },
    );
}

pub fn runServe(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, args: []const [:0]const u8) !void {
    var arm: []const u8 = "turbo-fasth3";
    var host: []const u8 = "0.0.0.0";
    var port: u16 = 8000;
    var model_name: []const u8 = "minimax-h3";
    var model_root: []const u8 = "/models";
    var sequential = false;
    var te_o: ?[]const u8 = null;
    var tok_o: ?[]const u8 = null;
    var dit_o: ?[]const u8 = null;
    var lora_o: ?[]const u8 = null;
    var vvae_o: ?[]const u8 = null;
    var avae_o: ?[]const u8 = null;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--arm") and i + 1 < args.len) {
            i += 1;
            arm = args[i];
        } else if (std.mem.eql(u8, a, "--host") and i + 1 < args.len) {
            i += 1;
            host = args[i];
        } else if (std.mem.eql(u8, a, "--port") and i + 1 < args.len) {
            i += 1;
            port = try std.fmt.parseInt(u16, args[i], 10);
        } else if ((std.mem.eql(u8, a, "--name") or std.mem.eql(u8, a, "--model-name")) and i + 1 < args.len) {
            i += 1;
            model_name = args[i];
        } else if (std.mem.eql(u8, a, "--model-root") and i + 1 < args.len) {
            i += 1;
            model_root = args[i];
        } else if (std.mem.eql(u8, a, "--te") and i + 1 < args.len) {
            i += 1;
            te_o = args[i];
        } else if (std.mem.eql(u8, a, "--tok") and i + 1 < args.len) {
            i += 1;
            tok_o = args[i];
        } else if (std.mem.eql(u8, a, "--dit") and i + 1 < args.len) {
            i += 1;
            dit_o = args[i];
        } else if (std.mem.eql(u8, a, "--lora") and i + 1 < args.len) {
            i += 1;
            lora_o = args[i];
        } else if (std.mem.eql(u8, a, "--vvae") and i + 1 < args.len) {
            i += 1;
            vvae_o = args[i];
        } else if (std.mem.eql(u8, a, "--avae") and i + 1 < args.len) {
            i += 1;
            avae_o = args[i];
        } else if (std.mem.eql(u8, a, "--sequential")) {
            sequential = true;
        }
    }

    const is_lossless = std.mem.eql(u8, arm, "lossless");
    const is_fasth3 = std.mem.eql(u8, arm, "turbo-fasth3");
    const is_lora4 = std.mem.eql(u8, arm, "turbo-lora4");
    const rp = try resolvePaths(gpa, arm, model_root, te_o, tok_o, dit_o, lora_o, vvae_o, avae_o);
    defer rp.deinit(gpa);

    try srv.serve(gpa, io, ctx, .{
        .host = host,
        .port = port,
        .model_name = model_name,
        .arm = arm,
        .te_ckpt = rp.te,
        .tok_json = rp.tok,
        .dit_ckpt = rp.dit,
        .lora_ckpt = rp.lora,
        .video_vae_ckpt = rp.vvae,
        .audio_vae_ckpt = rp.avae,
        .default_frames = if (is_fasth3 or is_lora4) 124 else 73,
        .default_steps = if (is_lora4) 4 else if (is_fasth3) 8 else 25,
        .default_cfg = if (is_lora4 or is_fasth3) 1.0 else 3.5,
        .sampler = if (is_fasth3) .res_multistep else .euler,
        .sparse_mode = if (is_fasth3) .vsa else if (is_lora4) .sla else .dense,
        .sparse_keep = if (is_fasth3) 0.10 else 0.15,
        .sequential = sequential or is_lossless,
    });
}
