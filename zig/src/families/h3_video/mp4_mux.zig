//! Zero-Python RGB24 + 32 kHz Stereo PCM WAV -> H.264/AAC MP4 muxer (and input image decoder) via ffmpeg.
const std = @import("std");

const ffmpeg_bins = [_][]const u8{
    "/usr/local/bin/ffmpeg",
    "/usr/bin/ffmpeg",
    "ffmpeg",
};

fn writeAllFile(io: std.Io, path: []const u8, data: []const u8) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, data);
}

fn readAllFile(io: std.Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
}

fn runFfmpeg(io: std.Io, argv_tail: []const []const u8) !void {
    var argv_buf: [48][]const u8 = undefined;
    if (argv_tail.len + 1 > argv_buf.len) return error.TooManyArgs;
    for (ffmpeg_bins) |bin| {
        argv_buf[0] = bin;
        @memcpy(argv_buf[1 .. 1 + argv_tail.len], argv_tail);
        var child = std.process.spawn(io, .{
            .argv = argv_buf[0 .. 1 + argv_tail.len],
            .stdin = .ignore,
            .stdout = .ignore,
            .stderr = .ignore,
        }) catch continue;
        const term = try child.wait(io);
        switch (term) {
            .exited => |code| if (code == 0) return else return error.FfmpegFailed,
            else => return error.FfmpegFailed,
        }
    }
    return error.FfmpegNotFound;
}

/// Write a 32 kHz 16-bit Stereo PCM WAV file from planar `[2, n_samples]` f32 in `[-1, 1]`.
pub fn writeWav32kStereo(gpa: std.mem.Allocator, io: std.Io, stereo_planar: []const f32, n_samples: usize, path: []const u8) !void {
    const data_bytes: u32 = @intCast(n_samples * 2 * 2);
    const total_bytes: usize = 44 + data_bytes;
    const buf = try gpa.alloc(u8, total_bytes);
    defer gpa.free(buf);

    @memcpy(buf[0..4], "RIFF");
    std.mem.writeInt(u32, buf[4..8], 36 + data_bytes, .little);
    @memcpy(buf[8..12], "WAVE");
    @memcpy(buf[12..16], "fmt ");
    std.mem.writeInt(u32, buf[16..20], 16, .little);
    std.mem.writeInt(u16, buf[20..22], 1, .little); // PCM
    std.mem.writeInt(u16, buf[22..24], 2, .little); // stereo
    std.mem.writeInt(u32, buf[24..28], 32000, .little); // sample rate
    std.mem.writeInt(u32, buf[28..32], 32000 * 4, .little); // byte rate
    std.mem.writeInt(u16, buf[32..34], 4, .little); // block align
    std.mem.writeInt(u16, buf[34..36], 16, .little); // bits per sample
    @memcpy(buf[36..40], "data");
    std.mem.writeInt(u32, buf[40..44], data_bytes, .little);

    const pcm = std.mem.bytesAsSlice(i16, buf[44..]);
    const ch0 = stereo_planar[0..n_samples];
    const ch1 = stereo_planar[n_samples .. 2 * n_samples];
    for (0..n_samples) |i| {
        const l = std.math.clamp(ch0[i], -1.0, 1.0);
        const r = std.math.clamp(ch1[i], -1.0, 1.0);
        pcm[i * 2 + 0] = @intFromFloat(@round(l * 32767.0));
        pcm[i * 2 + 1] = @intFromFloat(@round(r * 32767.0));
    }
    try writeAllFile(io, path, buf);
}

/// Mux planar `[3, T, H, W]` f32 video in `[0, 1]` (24 fps) + `[2, N]` f32 stereo audio (32 kHz) -> H.264/AAC MP4.
pub fn muxMp4(
    gpa: std.mem.Allocator,
    io: std.Io,
    video_cthw: []const f32,
    n_frames: usize,
    height: usize,
    width: usize,
    audio_planar: []const f32,
    n_samples: usize,
    out_mp4_path: []const u8,
) !void {
    const hw = height * width;
    const thw = n_frames * hw;
    const rgb = try gpa.alloc(u8, thw * 3);
    defer gpa.free(rgb);

    for (0..n_frames) |t| {
        const f_off = t * hw * 3;
        for (0..hw) |p| {
            inline for (0..3) |c| {
                const v = std.math.clamp(video_cthw[c * thw + t * hw + p], 0.0, 1.0);
                rgb[f_off + p * 3 + c] = @intFromFloat(@round(v * 255.0));
            }
        }
    }

    const rgb_path = try std.fmt.allocPrint(gpa, "{s}.tmp.rgb", .{out_mp4_path});
    defer gpa.free(rgb_path);
    const wav_path = try std.fmt.allocPrint(gpa, "{s}.tmp.wav", .{out_mp4_path});
    defer gpa.free(wav_path);
    defer std.Io.Dir.cwd().deleteFile(io, rgb_path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, wav_path) catch {};

    try writeAllFile(io, rgb_path, rgb);
    try writeWav32kStereo(gpa, io, audio_planar, n_samples, wav_path);

    const size_str = try std.fmt.allocPrint(gpa, "{d}x{d}", .{ width, height });
    defer gpa.free(size_str);
    try runFfmpeg(io, &.{
        "-y",        "-loglevel",  "error",
        "-f",        "rawvideo",   "-pix_fmt",
        "rgb24",     "-s",         size_str,
        "-r",        "24",         "-i",
        rgb_path,    "-i",         wav_path,
        "-c:v",      "libx264",    "-pix_fmt",
        "yuv420p",   "-crf",       "18",
        "-preset",   "fast",       "-c:a",
        "aac",       "-b:a",       "192k",
        "-shortest", out_mp4_path,
    });
}

pub const LoadedImage = struct {
    chw_m1_1: []f32, // [3, H, W] in [-1, 1] for VideoVaeEncoder
    hwc_01: []f32, // [H, W, 3] in [0, 1] for Qwen3-VL VisionTower

    pub fn deinit(img: LoadedImage, gpa: std.mem.Allocator) void {
        gpa.free(img.chw_m1_1);
        gpa.free(img.hwc_01);
    }
};

/// Decode any PNG/JPG/WebP image via ffmpeg and resize (Lanczos) to `width x height` for I2VA.
pub fn loadImageRgb(gpa: std.mem.Allocator, io: std.Io, img_path: []const u8, width: usize, height: usize) !LoadedImage {
    const tmp = try std.fmt.allocPrint(gpa, "{s}.h3tmp.rgb", .{img_path});
    defer gpa.free(tmp);
    defer std.Io.Dir.cwd().deleteFile(io, tmp) catch {};
    const vf = try std.fmt.allocPrint(gpa, "scale={d}:{d}:flags=lanczos", .{ width, height });
    defer gpa.free(vf);
    try runFfmpeg(io, &.{ "-y", "-loglevel", "error", "-i", img_path, "-vf", vf, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", tmp });
    const raw = try readAllFile(io, gpa, tmp);
    defer gpa.free(raw);
    const hw = height * width;
    if (raw.len < hw * 3) return error.ImageDecodeFailed;

    const chw = try gpa.alloc(f32, 3 * hw);
    errdefer gpa.free(chw);
    const hwc = try gpa.alloc(f32, 3 * hw);
    errdefer gpa.free(hwc);
    for (0..hw) |p| {
        inline for (0..3) |c| {
            const v01: f32 = @as(f32, @floatFromInt(raw[p * 3 + c])) / 255.0;
            hwc[p * 3 + c] = v01;
            chw[c * hw + p] = v01 * 2.0 - 1.0;
        }
    }
    return .{ .chw_m1_1 = chw, .hwc_01 = hwc };
}
