//! AdaLN schedule precomputation, timestep embeddings, and 3D RoPE / token layout for MiniMax-H3 DiT.
const std = @import("std");
const cuda = @import("cuda");
const lt = cuda.cublaslt;
const dw = @import("cuda_dit_weights.zig");
const dit_m = @import("cuda_dit.zig");
const Dit = dit_m.Dit;
const ForwardParams = dit_m.ForwardParams;
const timeShiftSigma = dit_m.timeShiftSigma;
const bf16FromF32 = dit_m.bf16FromF32;
const f32FromBf16 = dit_m.f32FromBf16;
const ceilDiv = dit_m.ceilDiv;
const cInt = dit_m.cInt;
const max_unique_t = Dit.max_unique_t;
const H = dw.hidden;
const L = dw.num_layers;
const frame_rescale: f64 = 5.0 / 3.0;
const frame_per_token = [5]f64{ 1.0, 4.0, 4.0, 4.0, 4.0 };

fn computeTimeEmbHost(m: *Dit, t_vals: []const f64) ![]u16 {
    const nm = t_vals.len;
    const t_dim = if (m.w.use_adaln_curves) m.w.adaln_curve_dim else dw.time_dim;
    const t_emb_bf16 = try m.gpa.alloc(u16, nm * t_dim);
    errdefer m.gpa.free(t_emb_bf16);

    if (m.w.use_adaln_curves) {
        const g = m.w.adaln_curve_grid;
        for (t_vals, 0..) |tv, mi| {
            const pos = std.math.clamp(tv, 0.0, 1.0) * @as(f64, @floatFromInt(g - 1));
            const idx0 = @min(@as(usize, @intFromFloat(@floor(pos))), g - 2);
            const frac: f32 = @floatCast(pos - @as(f64, @floatFromInt(idx0)));
            for (0..t_dim) |c| {
                const a = m.w.adaln_t_table_host[idx0 * t_dim + c];
                const b = m.w.adaln_t_table_host[(idx0 + 1) * t_dim + c];
                t_emb_bf16[mi * t_dim + c] = bf16FromF32(a + (b - a) * frac);
            }
        }
        return t_emb_bf16;
    }

    const sin_h = try m.gpa.alloc(f32, nm * dw.time_freq_dim);
    defer m.gpa.free(sin_h);
    const half = dw.time_freq_dim / 2;
    const ln10000: f64 = @log(@as(f64, 10000.0));
    for (t_vals, 0..) |tv, mi| {
        for (0..half) |fi| {
            const freq = @exp(-ln10000 * @as(f64, @floatFromInt(fi)) / @as(f64, @floatFromInt(half)));
            const arg = tv * freq;
            sin_h[mi * dw.time_freq_dim + fi] = @floatCast(@cos(arg));
            sin_h[mi * dw.time_freq_dim + half + fi] = @floatCast(@sin(arg));
        }
    }
    var d_in = try cuda.DeviceBuffer.fromHost(m.d, std.mem.sliceAsBytes(sin_h));
    defer d_in.free();
    var d_mid = try cuda.DeviceBuffer.alloc(m.d, nm * dw.time_hidden * 4);
    defer d_mid.free();
    var d_out = try cuda.DeviceBuffer.alloc(m.d, nm * dw.time_dim * 4);
    defer d_out.free();

    try m.runLinear(d_in.ptr, m.w.time_in_w, d_mid.ptr, nm, dw.time_hidden, dw.time_freq_dim, .f32);
    {
        var a: cuda.Args = .{};
        a.add(d_mid.ptr);
        a.add(m.w.time_in_b);
        a.add(cInt(nm));
        a.add(cInt(dw.time_hidden));
        try cuda.launch.launch(m.dk.add_bias_f32, .{ .grid = .{ .x = ceilDiv(dw.time_hidden, 256), .y = @intCast(nm) }, .block = .{ .x = 256 } }, m.stream, &a);
    }
    const mid_h = try m.gpa.alloc(f32, nm * dw.time_hidden);
    defer m.gpa.free(mid_h);
    try d_mid.downloadAsync(0, std.mem.sliceAsBytes(mid_h), m.stream.handle);
    try m.stream.synchronize();
    for (mid_h) |*v| v.* = v.* / (1.0 + @exp(-v.*));
    try d_mid.uploadAsync(0, std.mem.sliceAsBytes(mid_h), m.stream.handle);

    try m.runLinear(d_mid.ptr, m.w.time_out_w, d_out.ptr, nm, dw.time_dim, dw.time_hidden, .f32);
    {
        var a: cuda.Args = .{};
        a.add(d_out.ptr);
        a.add(m.w.time_out_b);
        a.add(cInt(nm));
        a.add(cInt(dw.time_dim));
        try cuda.launch.launch(m.dk.add_bias_f32, .{ .grid = .{ .x = ceilDiv(dw.time_dim, 256), .y = @intCast(nm) }, .block = .{ .x = 256 } }, m.stream, &a);
    }
    const out_h = try m.gpa.alloc(f32, nm * dw.time_dim);
    defer m.gpa.free(out_h);
    try d_out.downloadAsync(0, std.mem.sliceAsBytes(out_h), m.stream.handle);
    try m.stream.synchronize();
    for (out_h, t_emb_bf16) |v, *dst| {
        const vb = f32FromBf16(bf16FromF32(v));
        dst.* = bf16FromF32(vb / (1.0 + @exp(-vb)));
    }
    return t_emb_bf16;
}

/// Precompute ALL modulation rows for an entire denoising schedule in ONE single mmap pass (saves 24 GiB x N_steps!).
pub fn prepareSchedule(
    m: *Dit,
    sigmas_v: []const f64,
    shift_video: f64,
    shift_audio: f64,
    has_cond_video: bool,
    visual_cond_noise_aug: f64,
) !void {
    var all_t: std.ArrayList(f64) = .empty;
    defer all_t.deinit(m.gpa);
    const addUniq = struct {
        fn f(gpa: std.mem.Allocator, list: *std.ArrayList(f64), v: f64) !void {
            for (list.items) |e| if (@abs(e - v) < 1e-12) return;
            try list.append(gpa, v);
        }
    }.f;
    for (sigmas_v) |sv| {
        if (sv <= 0.0) continue;
        const sv_c = @max(sv, 1e-6);
        const tv = 1.0 - sv_c;
        const ta = 1.0 - timeShiftSigma(sv_c, shift_video, shift_audio);
        try addUniq(m.gpa, &all_t, tv);
        try addUniq(m.gpa, &all_t, ta);
        if (has_cond_video) try addUniq(m.gpa, &all_t, @max(tv, visual_cond_noise_aug));
    }
    std.mem.sort(f64, all_t.items, {}, std.sort.asc(f64));
    if (all_t.items.len == m.sched_t_vals.items.len) {
        var same = true;
        for (all_t.items, m.sched_t_vals.items) |a, b| if (@abs(a - b) > 1e-12) {
            same = false;
            break;
        };
        if (same) return;
    }
    const nm = all_t.items.len;
    if (nm == 0) return;

    const t_dim = if (m.w.use_adaln_curves) m.w.adaln_curve_dim else dw.time_dim;
    const t_emb = try computeTimeEmbHost(m, all_t.items);
    defer m.gpa.free(t_emb);
    var t_dev = try cuda.DeviceBuffer.fromHost(m.d, std.mem.sliceAsBytes(t_emb));
    defer t_dev.free();

    const row_bytes = 18 * H * 2;
    const layer_bytes = nm * row_bytes;
    m.sched_mod_tables.free();
    m.sched_fin_mod.free();
    m.sched_mod_tables = try cuda.DeviceBuffer.alloc(m.d, L * layer_bytes);
    m.sched_fin_mod = try cuda.DeviceBuffer.alloc(m.d, nm * 2 * H * 2);

    var pbuf: [128]u8 = undefined;
    for (0..L) |li| {
        const dst = m.sched_mod_tables.ptr + li * layer_bytes;
        const w_ptr = if (m.w.use_adaln_curves) m.w.blocks[li].adaln_w else blk_up: {
            const t = try m.w.ck.get(try std.fmt.bufPrint(&pbuf, "blocks.{d}.adaln_proj.linear.weight", .{li}));
            try m.adaln_stage.uploadAsync(0, t.bytes, m.stream.handle);
            break :blk_up m.adaln_stage.ptr;
        };
        try m.runLinear(t_dev.ptr, w_ptr, dst, nm, 18 * H, t_dim, .bf16);
        var a: cuda.Args = .{};
        a.add(dst);
        a.add(m.w.blocks[li].adaln_b);
        a.add(cInt(nm));
        a.add(cInt(18 * H));
        try cuda.launch.launch(m.dk.add_bias_bf16, .{ .grid = .{ .x = ceilDiv(18 * H, 256), .y = @intCast(nm) }, .block = .{ .x = 256 } }, m.stream, &a);
    }
    try m.runLinear(t_dev.ptr, m.w.final_adaln_w, m.sched_fin_mod.ptr, nm, 2 * H, t_dim, .bf16);
    {
        var a: cuda.Args = .{};
        a.add(m.sched_fin_mod.ptr);
        a.add(m.w.final_adaln_b);
        a.add(cInt(nm));
        a.add(cInt(2 * H));
        try cuda.launch.launch(m.dk.add_bias_bf16, .{ .grid = .{ .x = ceilDiv(2 * H, 256), .y = @intCast(nm) }, .block = .{ .x = 256 } }, m.stream, &a);
    }
    try m.stream.synchronize();
    m.sched_t_vals.clearRetainingCapacity();
    try m.sched_t_vals.appendSlice(m.gpa, all_t.items);
}

pub fn computeTimeAndModTables(m: *Dit, unique_t: []const f64) !void {
    if (unique_t.len == m.cached_t_len and std.mem.eql(f64, unique_t, m.cached_t[0..m.cached_t_len])) return;
    const nm = unique_t.len;
    const per_layer_bytes = max_unique_t * 18 * H * 2;
    const row_bytes = 18 * H * 2;
    const fin_row_bytes = 2 * H * 2;

    if (m.sched_t_vals.items.len > 0) {
        var idxs: [max_unique_t]usize = undefined;
        var all_hit = true;
        for (unique_t, 0..) |tv, mi| {
            var found: ?usize = null;
            for (m.sched_t_vals.items, 0..) |st, si| {
                if (@abs(st - tv) < 1e-12) {
                    found = si;
                    break;
                }
            }
            if (found) |fi| idxs[mi] = fi else {
                all_hit = false;
                break;
            }
        }
        if (all_hit) {
            const sn = m.sched_t_vals.items.len;
            for (0..L) |li| {
                const src_l = m.sched_mod_tables.ptr + li * sn * row_bytes;
                const dst_l = m.mod_tables.ptr + li * per_layer_bytes;
                for (0..nm) |mi| {
                    try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(dst_l + mi * row_bytes, src_l + idxs[mi] * row_bytes, row_bytes, m.stream.handle), "dtod mod");
                }
            }
            for (0..nm) |mi| {
                try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(m.fin_mod_dev.ptr + mi * fin_row_bytes, m.sched_fin_mod.ptr + idxs[mi] * fin_row_bytes, fin_row_bytes, m.stream.handle), "dtod fin");
            }
            @memcpy(m.cached_t[0..nm], unique_t);
            m.cached_t_len = nm;
            return;
        }
    }

    const t_dim = if (m.w.use_adaln_curves) m.w.adaln_curve_dim else dw.time_dim;
    const t_emb_bf16 = try computeTimeEmbHost(m, unique_t);
    defer m.gpa.free(t_emb_bf16);
    try m.t_emb_dev.uploadAsync(0, std.mem.sliceAsBytes(t_emb_bf16), m.stream.handle);

    var pbuf: [128]u8 = undefined;
    for (0..L) |li| {
        const dst = m.mod_tables.ptr + li * per_layer_bytes;
        const w_ptr = if (m.w.use_adaln_curves) m.w.blocks[li].adaln_w else blk_up: {
            const t = try m.w.ck.get(try std.fmt.bufPrint(&pbuf, "blocks.{d}.adaln_proj.linear.weight", .{li}));
            try m.adaln_stage.uploadAsync(0, t.bytes, m.stream.handle);
            break :blk_up m.adaln_stage.ptr;
        };
        try m.runLinear(m.t_emb_dev.ptr, w_ptr, dst, nm, 18 * H, t_dim, .bf16);
        var a: cuda.Args = .{};
        a.add(dst);
        a.add(m.w.blocks[li].adaln_b);
        a.add(cInt(nm));
        a.add(cInt(18 * H));
        try cuda.launch.launch(m.dk.add_bias_bf16, .{ .grid = .{ .x = ceilDiv(18 * H, 256), .y = @intCast(nm) }, .block = .{ .x = 256 } }, m.stream, &a);
    }

    try m.runLinear(m.t_emb_dev.ptr, m.w.final_adaln_w, m.fin_mod_dev.ptr, nm, 2 * H, t_dim, .bf16);
    {
        var a: cuda.Args = .{};
        a.add(m.fin_mod_dev.ptr);
        a.add(m.w.final_adaln_b);
        a.add(cInt(nm));
        a.add(cInt(2 * H));
        try cuda.launch.launch(m.dk.add_bias_bf16, .{ .grid = .{ .x = ceilDiv(2 * H, 256), .y = @intCast(nm) }, .block = .{ .x = 256 } }, m.stream, &a);
    }
    @memcpy(m.cached_t[0..nm], unique_t);
    m.cached_t_len = nm;
}

pub fn buildRopeAndModLayout(
    m: *Dit,
    p: ForwardParams,
    unique_t_out: *[max_unique_t]f64,
    unique_t_len: *usize,
    video_seg_start: *usize,
    audio_seg_start: *usize,
    video_t_idx: *usize,
    audio_t_idx: *usize,
) !usize {
    const hp = p.latent_h / 2;
    const wp = p.latent_w / 2;
    const frame_rows = hp * wp;
    const n_cond = if (p.has_cond_video) p.cond_t * frame_rows else 0;
    const n_aud = p.audio_t * 2;
    const n_vid = p.latent_t * frame_rows;
    const seq_len = p.text_len + n_cond + n_aud + n_vid;
    try m.ensureScratch(seq_len, p.use_mxfp8_attn);

    // Unique sorted timesteps (matches model.py lines 675-715)
    const t_v = 1.0 - @max(p.sigma_v, 1e-6);
    const t_a = 1.0 - timeShiftSigma(@max(p.sigma_v, 1e-6), p.shift_video, p.shift_audio);
    const t_cond = @max(t_v, p.visual_cond_noise_aug);

    var ut: [max_unique_t]f64 = undefined;
    var un: usize = 0;
    const cands = if (p.has_cond_video) [_]f64{ t_v, t_a, t_cond } else [_]f64{ t_v, t_a, t_v };
    const n_cands: usize = if (p.has_cond_video) 3 else 2;
    for (cands[0..n_cands]) |tv| {
        var exists = false;
        for (ut[0..un]) |e| {
            if (e == tv) exists = true;
        }
        if (!exists) {
            ut[un] = tv;
            un += 1;
        }
    }
    std.mem.sort(f64, ut[0..un], {}, std.sort.asc(f64));
    unique_t_out.* = ut;
    unique_t_len.* = un;

    const findT = struct {
        fn f(arr: []const f64, val: f64) usize {
            for (arr, 0..) |e, idx| if (e == val) return idx;
            unreachable;
        }
    }.f;
    const tv_i = findT(ut[0..un], t_v);
    const ta_i = findT(ut[0..un], t_a);
    const tc_i = if (p.has_cond_video) findT(ut[0..un], t_cond) else tv_i;
    video_t_idx.* = tv_i;
    audio_t_idx.* = ta_i;

    // Build per-token mod_idx [seq_len] u16 and position_ids [seq_len, 3] f64 -> rope_cs [seq_len, 48, 2] f32
    const mod_idx = try m.gpa.alloc(u16, seq_len);
    defer m.gpa.free(mod_idx);
    const rope_cs = try m.gpa.alloc(f32, seq_len * 96);
    defer m.gpa.free(rope_cs);

    const area = @sqrt(@as(f64, @floatFromInt(p.latent_h * p.latent_w)));
    const h_ratio = @as(f64, @floatFromInt(p.latent_h)) / area;
    const w_ratio = @as(f64, @floatFromInt(p.latent_w)) / area;
    const h_axis = try m.gpa.alloc(f64, hp);
    defer m.gpa.free(h_axis);
    const w_axis = try m.gpa.alloc(f64, wp);
    defer m.gpa.free(w_axis);
    for (0..hp) |i| h_axis[i] = (@as(f64, @floatFromInt(i)) * (h_ratio / @as(f64, @floatFromInt(hp))) + (1.0 - h_ratio) / 2.0) * 32.0;
    for (0..wp) |i| w_axis[i] = (@as(f64, @floatFromInt(i)) * (w_ratio / @as(f64, @floatFromInt(wp))) + (1.0 - w_ratio) / 2.0) * 32.0;

    const writeRope = struct {
        fn f(dst: []f32, inv: *const [dw.rope_inv_freq_len]f32, pt: f64, ph: f64, pw: f64) void {
            const coords = [3]f32{ @floatCast(pt), @floatCast(ph), @floatCast(pw) };
            for (0..3) |ax| {
                for (0..dw.rope_inv_freq_len) |fi| {
                    const ang: f32 = coords[ax] * inv[fi];
                    const pair = ax * dw.rope_inv_freq_len + fi;
                    // Match ComfyUI rope_rotation_table(...).to(bf16)
                    dst[pair * 2 + 0] = f32FromBf16(bf16FromF32(@cos(ang)));
                    dst[pair * 2 + 1] = f32FromBf16(bf16FromF32(@sin(ang)));
                }
            }
        }
    }.f;

    var row: usize = 0;
    // 1. Text segment
    for (0..p.text_len) |i| {
        const tag: usize = if (p.text_tags) |tt| @intCast(tt[i]) else 1;
        mod_idx[row] = @intCast(tv_i * 3 + tag);
        writeRope(rope_cs[row * 96 .. (row + 1) * 96], &m.w.rope_inv_freq_host, @floatFromInt(i), 0.0, 0.0);
        row += 1;
    }
    const cursor: f64 = @floatFromInt(p.text_len);

    // 2. Optional I2V cond video segment
    if (p.has_cond_video) {
        var cur_t = cursor + frame_rescale * @as(f64, @floatFromInt(p.cond_frame_index));
        for (0..p.cond_t) |ti| {
            for (0..hp) |hi| {
                for (0..wp) |wi| {
                    mod_idx[row] = @intCast(tc_i * 3 + 0);
                    writeRope(rope_cs[row * 96 .. (row + 1) * 96], &m.w.rope_inv_freq_host, cur_t, h_axis[hi], w_axis[wi]);
                    row += 1;
                }
            }
            cur_t += frame_rescale * frame_per_token[ti % 5];
        }
    }

    // 3. Target audio segment (channel-major: ch0 t=0..audio_t-1 at w_low, ch1 at w_high)
    audio_seg_start.* = row;
    for (0..2) |ch| {
        const w_val = if (ch == 0) w_axis[0] else w_axis[wp - 1];
        for (0..p.audio_t) |ti| {
            mod_idx[row] = @intCast(ta_i * 3 + 2);
            writeRope(rope_cs[row * 96 .. (row + 1) * 96], &m.w.rope_inv_freq_host, cursor + @as(f64, @floatFromInt(ti)), 0.0, w_val);
            row += 1;
        }
    }

    // 4. Target video segment
    video_seg_start.* = row;
    var cur_t = cursor;
    for (0..p.latent_t) |ti| {
        for (0..hp) |hi| {
            for (0..wp) |wi| {
                mod_idx[row] = @intCast(tv_i * 3 + 0);
                writeRope(rope_cs[row * 96 .. (row + 1) * 96], &m.w.rope_inv_freq_host, cur_t, h_axis[hi], w_axis[wi]);
                row += 1;
            }
        }
        cur_t += frame_rescale * frame_per_token[ti % 5];
    }

    try m.mod_idx_dev.uploadAsync(0, std.mem.sliceAsBytes(mod_idx), m.stream.handle);
    try m.rope_dev.uploadAsync(0, std.mem.sliceAsBytes(rope_cs), m.stream.handle);
    return seq_len;
}
