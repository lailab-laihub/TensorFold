//! Spatial tiling and temporal overlap-add blending for MiniMax-H3 Video VAE Decoder.
const std = @import("std");
const cuda = @import("cuda");
const vvae = @import("cuda_video_vae.zig");
const VideoVae = vvae.VideoVae;
const out_channels = vvae.out_channels;
const vae_ratio = vvae.vae_ratio;
const vae_ratio_t = vvae.vae_ratio_t;
const clip_length = vvae.clip_length;
const token_drop = vvae.token_drop;
const frame_pre_padding = vvae.frame_pre_padding;
const tokens_chunk_size = vvae.tokens_chunk_size;
const token_overlap = vvae.token_overlap;
const frame_overlap = vvae.frame_overlap;
const max_tile_batch = vvae.max_tile_batch;
const decodeTemporalChunks = vvae.decodeTemporalChunks;
const decodeOutputFrames = vvae.decodeOutputFrames;
const latent_channels = vvae.latent_channels;
const pixel_mean = vvae.pixel_mean;
const pixel_std = vvae.pixel_std;
const tile_size_px = vvae.tile_size_px;
const tile_overlap_min_px = vvae.tile_overlap_min_px;

const TileSplit = struct {
    starts: [16]usize = undefined,
    lens: [16]usize = undefined,
    overlaps: [16]usize = undefined,
    count: usize = 0,
};

pub fn splitTiles(input_len: usize) TileSplit {
    var r: TileSplit = .{};
    if (tile_size_px >= input_len) {
        r.count = 1;
        r.starts[0] = 0;
        r.lens[0] = input_len;
        return r;
    }
    var n = (input_len + tile_size_px - 1) / tile_size_px;
    while (true) {
        const ov_sum = tile_overlap_min_px * (n - 1);
        if (tile_size_px * n < ov_sum + input_len) {
            n += 1;
        } else break;
    }
    const rem = tile_size_px * n - tile_overlap_min_px * (n - 1) - input_len;
    const rem_units = rem / vae_ratio;
    for (0..n - 1) |i| r.overlaps[i] = tile_overlap_min_px;
    for (0..rem_units) |i| r.overlaps[i % (n - 1)] += vae_ratio;
    r.count = n;
    r.starts[0] = 0;
    for (0..n) |i| r.lens[i] = tile_size_px;
    for (0..n - 1) |i| r.starts[i + 1] = r.starts[i] + tile_size_px - r.overlaps[i];
    return r;
}

fn blendSpatialRow(
    canvas: []f32,
    strip: []f32,
    new_strip: []f32,
    row_tiles: []const f32,
    frames: usize,
    height: usize,
    width: usize,
    x_sp: TileSplit,
    y_idx: usize,
    y_count: usize,
    y_ov_prev: usize,
    y_ov_next: usize,
    out_y: usize,
    tile_h: usize,
    tile_w: usize,
    tmp_tile: []f32,
    left_tail: []f32,
) usize {
    var out_x: usize = 0;
    var out_h: usize = 0;
    const tile_elems = 3 * frames * tile_h * tile_w;
    for (0..x_sp.count) |j| {
        @memcpy(tmp_tile, row_tiles[j * tile_elems .. (j + 1) * tile_elems]);
        if (y_idx > 0 and y_ov_prev > 0) {
            const x0 = x_sp.starts[j];
            for (0..3) |c| {
                for (0..frames) |f| {
                    for (0..y_ov_prev) |yy| {
                        const wb = @as(f32, @floatFromInt(yy)) / @as(f32, @floatFromInt(y_ov_prev));
                        const wa = 1.0 - wb;
                        const s_off = ((c * frames + f) * y_ov_prev + yy) * width + x0;
                        const t_off = ((c * frames + f) * tile_h + yy) * tile_w;
                        for (0..tile_w) |xx| {
                            tmp_tile[t_off + xx] = strip[s_off + xx] * wa + tmp_tile[t_off + xx] * wb;
                        }
                    }
                }
            }
        }
        if (j > 0) {
            const xov = x_sp.overlaps[j - 1];
            for (0..3) |c| {
                for (0..frames) |f| {
                    for (0..tile_h) |yy| {
                        const l_off = ((c * frames + f) * tile_h + yy) * xov;
                        const t_off = ((c * frames + f) * tile_h + yy) * tile_w;
                        for (0..xov) |xx| {
                            const wb = @as(f32, @floatFromInt(xx)) / @as(f32, @floatFromInt(xov));
                            tmp_tile[t_off + xx] = left_tail[l_off + xx] * (1.0 - wb) + tmp_tile[t_off + xx] * wb;
                        }
                    }
                }
            }
        }
        const trim_r = if (j + 1 < x_sp.count) x_sp.overlaps[j] else 0;
        if (trim_r > 0) {
            for (0..3) |c| {
                for (0..frames) |f| {
                    for (0..tile_h) |yy| {
                        const src_off = ((c * frames + f) * tile_h + yy) * tile_w + (tile_w - trim_r);
                        const dst_off = ((c * frames + f) * tile_h + yy) * trim_r;
                        @memcpy(left_tail[dst_off .. dst_off + trim_r], tmp_tile[src_off .. src_off + trim_r]);
                    }
                }
            }
        }
        const keep_w = tile_w - trim_r;
        const trim_b = if (y_idx + 1 < y_count) y_ov_next else 0;
        const keep_h = tile_h - trim_b;
        out_h = keep_h;
        if (trim_b > 0) {
            for (0..3) |c| {
                for (0..frames) |f| {
                    for (0..trim_b) |yy| {
                        const src_off = ((c * frames + f) * tile_h + (keep_h + yy)) * tile_w;
                        const dst_off = ((c * frames + f) * trim_b + yy) * width + out_x;
                        @memcpy(new_strip[dst_off .. dst_off + keep_w], tmp_tile[src_off .. src_off + keep_w]);
                    }
                }
            }
        }
        for (0..3) |c| {
            for (0..frames) |f| {
                for (0..keep_h) |yy| {
                    const src_off = ((c * frames + f) * tile_h + yy) * tile_w;
                    const dst_off = ((c * frames + f) * height + (out_y + yy)) * width + out_x;
                    @memcpy(canvas[dst_off .. dst_off + keep_w], tmp_tile[src_off .. src_off + keep_w]);
                }
            }
        }
        out_x += keep_w;
    }
    return out_h;
}

fn decodeSpatialTiledClip(v: *VideoVae, t_tot: usize, h_lat: usize, w_lat: usize, t0: usize, t_tile: usize, canvas: []f32) !void {
    const height = h_lat * vae_ratio;
    const width = w_lat * vae_ratio;
    const frames = t_tile * vae_ratio_t;
    const y_sp = splitTiles(height);
    const x_sp = splitTiles(width);
    const tile_h = y_sp.lens[0];
    const tile_w = x_sp.lens[0];
    const h_tile = tile_h / vae_ratio;
    const w_tile = tile_w / vae_ratio;

    const max_y_ov = if (y_sp.count > 1) blk: {
        var m: usize = 0;
        for (0..y_sp.count - 1) |i| m = @max(m, y_sp.overlaps[i]);
        break :blk m;
    } else 1;
    const max_x_ov = if (x_sp.count > 1) blk: {
        var m: usize = 0;
        for (0..x_sp.count - 1) |i| m = @max(m, x_sp.overlaps[i]);
        break :blk m;
    } else 1;

    const row_tiles = try v.gpa.alloc(f32, x_sp.count * 3 * frames * tile_h * tile_w);
    defer v.gpa.free(row_tiles);
    const tmp_tile = try v.gpa.alloc(f32, 3 * frames * tile_h * tile_w);
    defer v.gpa.free(tmp_tile);
    const left_tail = try v.gpa.alloc(f32, 3 * frames * tile_h * max_x_ov);
    defer v.gpa.free(left_tail);
    var strip_a = try v.gpa.alloc(f32, 3 * frames * max_y_ov * width);
    defer v.gpa.free(strip_a);
    var strip_b = try v.gpa.alloc(f32, 3 * frames * max_y_ov * width);
    defer v.gpa.free(strip_b);

    var out_y: usize = 0;
    var yx_buf: [max_tile_batch * 2]i32 = undefined;
    const tile_elems = 3 * frames * tile_h * tile_w;

    for (0..y_sp.count) |i| {
        var j: usize = 0;
        while (j < x_sp.count) {
            const batch = @min(max_tile_batch, x_sp.count - j);
            for (0..batch) |bi| {
                yx_buf[bi * 2 + 0] = @intCast(y_sp.starts[i] / vae_ratio);
                yx_buf[bi * 2 + 1] = @intCast(x_sp.starts[j + bi] / vae_ratio);
            }
            try v.decodeTileBatch(
                v.z_dev.ptr,
                true,
                t_tot,
                h_lat,
                w_lat,
                t0,
                t_tile,
                h_tile,
                w_tile,
                yx_buf[0 .. batch * 2],
                row_tiles[j * tile_elems .. (j + batch) * tile_elems],
            );
            j += batch;
        }
        const y_ov_prev = if (i > 0) y_sp.overlaps[i - 1] else 0;
        const y_ov_next = if (i + 1 < y_sp.count) y_sp.overlaps[i] else 0;
        const keep_h = blendSpatialRow(
            canvas,
            strip_a,
            strip_b,
            row_tiles,
            frames,
            height,
            width,
            x_sp,
            i,
            y_sp.count,
            y_ov_prev,
            y_ov_next,
            out_y,
            tile_h,
            tile_w,
            tmp_tile,
            left_tail,
        );
        std.mem.swap([]f32, &strip_a, &strip_b);
        out_y += keep_h;
    }
}

fn writeFinalizedFrames(out: []f32, out_frames: usize, write_pos: *usize, part: []const f32, part_frames: usize, height: usize, width: usize) void {
    const hw = height * width;
    const copy_f = @min(part_frames, out_frames -| write_pos.*);
    if (copy_f == 0) return;
    for (0..3) |c| {
        const pm = pixel_mean[c];
        const ps = pixel_std[c];
        for (0..copy_f) |f| {
            const src = part[(c * part_frames + f) * hw .. (c * part_frames + f + 1) * hw];
            const dst = out[(c * out_frames + write_pos.* + f) * hw .. (c * out_frames + write_pos.* + f + 1) * hw];
            for (src, dst) |sv, *dv| {
                dv.* = std.math.clamp(sv * ps + pm, 0.0, 1.0);
            }
        }
    }
    write_pos.* += copy_f;
}

pub fn decode(v: *VideoVae, z_host: []const f32, t_lat: usize, h_lat: usize, w_lat: usize, out_host: []f32) !void {
    const out_frames = decodeOutputFrames(t_lat);
    const height = h_lat * vae_ratio;
    const width = w_lat * vae_ratio;
    if (z_host.len != latent_channels * t_lat * h_lat * w_lat) return error.InvalidShape;
    if (out_host.len != 3 * out_frames * height * width) return error.InvalidShape;

    const z_bytes = z_host.len * 4;
    if (v.z_dev.len < z_bytes) {
        v.z_dev.free();
        v.z_dev = try cuda.DeviceBuffer.alloc(v.d, z_bytes);
    }
    try v.z_dev.uploadAsync(0, std.mem.sliceAsBytes(z_host), v.stream.handle);

    const hw = height * width;
    if (t_lat == 1) {
        const clip_frames = tokens_chunk_size * vae_ratio_t;
        const canvas = try v.gpa.alloc(f32, 3 * clip_frames * hw);
        defer v.gpa.free(canvas);
        try decodeSpatialTiledClip(v, 1, h_lat, w_lat, 0, tokens_chunk_size, canvas);
        var wp: usize = 0;
        const single = try v.gpa.alloc(f32, 3 * hw);
        defer v.gpa.free(single);
        for (0..3) |c| {
            const src = canvas[(c * clip_frames + frame_pre_padding) * hw .. (c * clip_frames + frame_pre_padding + 1) * hw];
            @memcpy(single[c * hw .. (c + 1) * hw], src);
        }
        writeFinalizedFrames(out_host, 1, &wp, single, 1, height, width);
        return;
    }

    const plan = decodeTemporalChunks(t_lat);
    const clip_t = tokens_chunk_size + token_overlap;
    const clip_f = clip_t * vae_ratio_t;
    const chunk_dec = tokens_chunk_size * vae_ratio_t;
    const part0_f = chunk_dec - frame_pre_padding;
    const part1_f = (clip_f - chunk_dec) - frame_pre_padding;

    const canvas = try v.gpa.alloc(f32, 3 * clip_f * hw);
    defer v.gpa.free(canvas);
    const part0 = try v.gpa.alloc(f32, 3 * part0_f * hw);
    defer v.gpa.free(part0);
    const overlap = try v.gpa.alloc(f32, 3 * part1_f * hw);
    defer v.gpa.free(overlap);

    var has_overlap = false;
    var write_pos: usize = 0;
    for (0..plan.num_chunks) |i| {
        const t0 = i * tokens_chunk_size;
        try decodeSpatialTiledClip(v, t_lat, h_lat, w_lat, t0, clip_t, canvas);
        for (0..3) |c| {
            const src = canvas[(c * clip_f + frame_pre_padding) * hw .. (c * clip_f + chunk_dec) * hw];
            @memcpy(part0[c * part0_f * hw .. (c + 1) * part0_f * hw], src);
        }
        if (has_overlap) {
            for (0..3) |c| {
                for (0..frame_overlap) |f| {
                    const wb = @as(f32, @floatFromInt(f)) / @as(f32, @floatFromInt(frame_overlap));
                    const wa = 1.0 - wb;
                    const ov_s = overlap[(c * part1_f + f) * hw .. (c * part1_f + f + 1) * hw];
                    const p0_s = part0[(c * part0_f + f) * hw .. (c * part0_f + f + 1) * hw];
                    for (ov_s, p0_s) |a, *b| b.* = a * wa + b.* * wb;
                }
            }
            has_overlap = false;
        }
        writeFinalizedFrames(out_host, out_frames, &write_pos, part0, part0_f, height, width);

        for (0..3) |c| {
            const src = canvas[(c * clip_f + chunk_dec + frame_pre_padding) * hw .. (c * clip_f + clip_f) * hw];
            @memcpy(overlap[c * part1_f * hw .. (c + 1) * part1_f * hw], src);
        }
        has_overlap = true;
        if (i + 1 == plan.num_chunks and has_overlap) {
            writeFinalizedFrames(out_host, out_frames, &write_pos, overlap, part1_f, height, width);
        }
    }
}
