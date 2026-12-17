//! Zero-Python OpenAI-compatible HTTP server for MiniMax-H3 Video + Audio (/health, /v1/models, /v1/videos/generat...
const std = @import("std");
const cuda = @import("cuda");
const pipe = @import("cuda_pipeline.zig");
const posix = std.posix;

pub const ServerConfig = struct {
    host: []const u8 = "0.0.0.0",
    port: u16 = 8095,
    model_name: []const u8 = "minimax-h3",
    arm: []const u8 = "turbo-fasth3",
    te_ckpt: []const u8,
    tok_json: []const u8,
    dit_ckpt: []const u8,
    lora_ckpt: ?[]const u8 = null,
    video_vae_ckpt: []const u8,
    audio_vae_ckpt: []const u8,
    default_width: usize = 768,
    default_height: usize = 448,
    default_frames: usize = 124,
    default_steps: usize = 8,
    default_cfg: f32 = 1.0,
    sampler: pipe.Sampler = .res_multistep,
    sparse_mode: @import("cuda_dit_vsa.zig").SparseMode = .vsa,
    sparse_keep: f32 = 0.10,
    sequential: bool = false,
};

const GenReq = struct {
    prompt: []const u8 = "",
    negative_prompt: []const u8 = "",
    width: ?usize = null,
    height: ?usize = null,
    frames: ?usize = null,
    steps: ?usize = null,
    cfg: ?f32 = null,
    guidance_scale: ?f32 = null,
    seed: ?u64 = null,
    image_b64: ?[]const u8 = null,
    first_frame: ?[]const u8 = null,
    response_format: []const u8 = "b64_json",
};

fn parseIpv4(host: []const u8) [4]u8 {
    if (std.mem.eql(u8, host, "localhost")) return .{ 127, 0, 0, 1 };
    var out: [4]u8 = .{ 0, 0, 0, 0 };
    var it = std.mem.splitScalar(u8, host, '.');
    for (0..4) |i| {
        const part = it.next() orelse return .{ 0, 0, 0, 0 };
        out[i] = std.fmt.parseInt(u8, part, 10) catch return .{ 0, 0, 0, 0 };
    }
    return out;
}

fn openListenSocket(host: []const u8, port: u16) !posix.socket_t {
    const rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (posix.errno(rc) != .SUCCESS) return error.SocketFailed;
    const fd: posix.socket_t = @intCast(rc);
    errdefer _ = posix.system.close(fd);
    const one: c_int = 1;
    try posix.setsockopt(fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, std.mem.asBytes(&one));
    const ip = parseIpv4(host);
    var addr: posix.sockaddr.in = .{
        .family = posix.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast(ip),
        .zero = @splat(0),
    };
    if (posix.errno(posix.system.bind(fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in))) != .SUCCESS) {
        return error.BindFailed;
    }
    if (posix.errno(posix.system.listen(fd, 64)) != .SUCCESS) return error.ListenFailed;
    return fd;
}

fn writeAllFd(fd: posix.socket_t, data: []const u8) void {
    var off: usize = 0;
    while (off < data.len) {
        const n = posix.system.write(fd, data[off..].ptr, data.len - off);
        if (n <= 0) return;
        off += @intCast(n);
    }
}

fn sendResponse(fd: posix.socket_t, status: []const u8, ctype: []const u8, body: []const u8) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n",
        .{ status, ctype, body.len },
    ) catch return;
    writeAllFd(fd, hdr);
    writeAllFd(fd, body);
}

fn readHttpRequest(arena: std.mem.Allocator, fd: posix.socket_t) ![]u8 {
    var list: std.ArrayListUnmanaged(u8) = .empty;
    var tmp: [8192]u8 = undefined;
    var header_end: ?usize = null;
    var content_len: usize = 0;
    const max_bytes: usize = 32 * 1024 * 1024;

    while (list.items.len < max_bytes) {
        const n = posix.system.read(fd, &tmp, tmp.len);
        if (n <= 0) break;
        try list.appendSlice(arena, tmp[0..@intCast(n)]);
        if (header_end == null) {
            if (std.mem.indexOf(u8, list.items, "\r\n\r\n")) |idx| {
                header_end = idx + 4;
                var lines = std.mem.splitSequence(u8, list.items[0..idx], "\r\n");
                while (lines.next()) |line| {
                    if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
                        const v = std.mem.trim(u8, line[15..], " \t");
                        content_len = std.fmt.parseInt(usize, v, 10) catch 0;
                    }
                }
            }
        }
        if (header_end) |he| {
            if (list.items.len >= he + content_len) break;
        }
    }
    return list.items;
}

fn stripDataUrl(raw: []const u8) []const u8 {
    if (std.mem.startsWith(u8, raw, "data:")) {
        if (std.mem.indexOf(u8, raw, ",")) |comma| return raw[comma + 1 ..];
    }
    return raw;
}

fn decodeBase64ToFile(arena: std.mem.Allocator, io: std.Io, b64_in: []const u8, path: []const u8) !void {
    const clean = std.mem.trim(u8, stripDataUrl(b64_in), " \t\r\n");
    const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(clean);
    const out = try arena.alloc(u8, dec_len);
    try std.base64.standard.Decoder.decode(out, clean);
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, out);
}

fn roundUp32(v: usize) usize {
    return @max(@as(usize, 64), ((v + 15) / 32) * 32);
}

pub fn serve(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, cfg: ServerConfig) !void {
    std.debug.print("[H3 server] loading warm engine arm={s} sequential={}...\n", .{ cfg.arm, cfg.sequential });
    const eng = try pipe.WarmEngine.load(gpa, io, ctx, .{
        .arm = cfg.arm,
        .te_ckpt = cfg.te_ckpt,
        .tok_json = cfg.tok_json,
        .dit_ckpt = cfg.dit_ckpt,
        .lora_ckpt = cfg.lora_ckpt,
        .video_vae_ckpt = cfg.video_vae_ckpt,
        .audio_vae_ckpt = cfg.audio_vae_ckpt,
        .sequential = cfg.sequential,
    });
    defer eng.deinit();

    const listen_fd = try openListenSocket(cfg.host, cfg.port);
    defer _ = posix.system.close(listen_fd);
    std.debug.print("[H3 server] ready in {d:.2} s ({d:.2} GiB resident) on http://{s}:{d}\n", .{
        eng.load_total_s,
        @as(f64, @floatFromInt(eng.resident_bytes)) / (1024 * 1024 * 1024),
        cfg.host,
        cfg.port,
    });

    var req_seq: u64 = 0;
    while (true) {
        const c_rc = posix.system.accept(listen_fd, null, null);
        if (posix.errno(c_rc) != .SUCCESS) continue;
        const cfd: posix.socket_t = @intCast(c_rc);
        defer _ = posix.system.close(cfd);

        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const raw = readHttpRequest(arena, cfd) catch {
            sendResponse(cfd, "400 Bad Request", "application/json", "{\"error\":\"read failed\"}");
            continue;
        };
        const hdr_end = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse {
            sendResponse(cfd, "400 Bad Request", "application/json", "{\"error\":\"malformed http\"}");
            continue;
        };
        const first_line = raw[0 .. std.mem.indexOf(u8, raw, "\r\n") orelse hdr_end];
        var parts = std.mem.splitScalar(u8, first_line, ' ');
        const method = parts.next() orelse "";
        const target = parts.next() orelse "";
        const path = target[0 .. std.mem.indexOfScalar(u8, target, '?') orelse target.len];
        const body = raw[hdr_end + 4 ..];

        if (std.mem.eql(u8, method, "OPTIONS")) {
            sendResponse(cfd, "204 No Content", "text/plain", "");
            continue;
        }
        if (std.mem.eql(u8, method, "GET") and (std.mem.eql(u8, path, "/health") or std.mem.eql(u8, path, "/healthz"))) {
            const resp = try std.fmt.allocPrint(
                arena,
                "{{\"status\":\"ok\",\"ready\":true,\"engine\":\"tensorfold-h3-video\",\"zero_python\":true,\"arm\":\"{s}\",\"model\":\"{s}\",\"resident_gib\":{d:.2},\"load_s\":{d:.2}}}",
                .{ cfg.arm, cfg.model_name, @as(f64, @floatFromInt(eng.resident_bytes)) / (1024 * 1024 * 1024), eng.load_total_s },
            );
            sendResponse(cfd, "200 OK", "application/json", resp);
            continue;
        }
        if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) {
            const resp = try std.fmt.allocPrint(
                arena,
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"{s}\",\"object\":\"model\",\"owned_by\":\"minimax-h3-tensorfold\",\"arm\":\"{s}\"}}]}}",
                .{ cfg.model_name, cfg.arm },
            );
            sendResponse(cfd, "200 OK", "application/json", resp);
            continue;
        }
        if (std.mem.eql(u8, method, "POST") and (std.mem.eql(u8, path, "/v1/videos/generations") or std.mem.eql(u8, path, "/v1/videos"))) {
            req_seq += 1;
            const parsed = std.json.parseFromSlice(GenReq, arena, body, .{ .ignore_unknown_fields = true }) catch {
                sendResponse(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"invalid JSON body\"}}");
                continue;
            };
            const req = parsed.value;
            if (req.prompt.len == 0) {
                sendResponse(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"prompt is required\"}}");
                continue;
            }
            const width = roundUp32(req.width orelse cfg.default_width);
            const height = roundUp32(req.height orelse cfg.default_height);
            const frames = req.frames orelse cfg.default_frames;
            const steps = req.steps orelse cfg.default_steps;
            const cfg_scale = req.cfg orelse req.guidance_scale orelse cfg.default_cfg;
            const seed = req.seed orelse 42;

            var img_path_opt: ?[]const u8 = null;
            if (req.image_b64 orelse req.first_frame) |b64| {
                const ip = try std.fmt.allocPrint(arena, "/tmp/tf_h3_in_{d}.img", .{req_seq});
                decodeBase64ToFile(arena, io, b64, ip) catch {
                    sendResponse(cfd, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"invalid base64 image\"}}");
                    continue;
                };
                img_path_opt = ip;
            }
            defer if (img_path_opt) |ip| {
                std.Io.Dir.cwd().deleteFile(io, ip) catch {};
            };

            const out_mp4 = try std.fmt.allocPrint(arena, "/tmp/tf_h3_out_{d}.mp4", .{req_seq});
            defer std.Io.Dir.cwd().deleteFile(io, out_mp4) catch {};

            const m = eng.generate(.{
                .arm = cfg.arm,
                .te_ckpt = cfg.te_ckpt,
                .tok_json = cfg.tok_json,
                .dit_ckpt = cfg.dit_ckpt,
                .lora_ckpt = cfg.lora_ckpt,
                .video_vae_ckpt = cfg.video_vae_ckpt,
                .audio_vae_ckpt = cfg.audio_vae_ckpt,
                .prompt = req.prompt,
                .neg_prompt = req.negative_prompt,
                .image_path = img_path_opt,
                .out_mp4 = out_mp4,
                .width = width,
                .height = height,
                .frames = frames,
                .steps = steps,
                .cfg_scale = cfg_scale,
                .sampler = cfg.sampler,
                .sparse_mode = cfg.sparse_mode,
                .sparse_keep = cfg.sparse_keep,
                .seed = seed,
                .sequential = cfg.sequential,
            }) catch |err| {
                const msg = std.fmt.allocPrint(arena, "{{\"error\":{{\"message\":\"generation failed: {s}\"}}}}", .{@errorName(err)}) catch "{\"error\":\"failed\"}";
                sendResponse(cfd, "500 Internal Server Error", "application/json", msg);
                continue;
            };

            const mp4_bytes = std.Io.Dir.cwd().readFileAlloc(io, out_mp4, arena, .unlimited) catch {
                sendResponse(cfd, "500 Internal Server Error", "application/json", "{\"error\":{\"message\":\"mp4 read failed\"}}");
                continue;
            };
            if (std.mem.eql(u8, req.response_format, "mp4")) {
                sendResponse(cfd, "200 OK", "video/mp4", mp4_bytes);
            } else {
                const enc_len = std.base64.standard.Encoder.calcSize(mp4_bytes.len);
                const b64_buf = try arena.alloc(u8, enc_len);
                const b64 = std.base64.standard.Encoder.encode(b64_buf, mp4_bytes);
                const resp = try std.fmt.allocPrint(
                    arena,
                    "{{\"created\":{d},\"model\":\"{s}\",\"arm\":\"{s}\",\"data\":[{{\"b64_json\":\"{s}\",\"mime_type\":\"video/mp4\",\"width\":{d},\"height\":{d},\"frames\":{d},\"fps\":24}}],\"timings\":{{\"load_te_s\":{d:.3},\"encode_te_s\":{d:.3},\"adaln_prep_s\":{d:.3},\"dit_steps_s\":{d:.3},\"video_vae_s\":{d:.3},\"audio_vae_s\":{d:.3},\"mux_s\":{d:.3},\"total_s\":{d:.3}}}}}",
                    .{ req_seq, cfg.model_name, cfg.arm, b64, width, height, m.n_frames, m.load_te_s, m.encode_te_s, m.adaln_prep_s, m.dit_steps_s, m.video_vae_s, m.audio_vae_s, m.mux_s, m.total_s },
                );
                sendResponse(cfd, "200 OK", "application/json", resp);
            }
            continue;
        }
        sendResponse(cfd, "404 Not Found", "application/json", "{\"error\":{\"message\":\"not found\"}}");
    }
}
