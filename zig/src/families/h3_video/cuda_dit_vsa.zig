//! Video Sparse Attention (VSA 4x4x4 cube tiling + coarse gate) and SLA block-sparse MXFP8 FA2 for MiniMax-H3 DiT.
const std = @import("std");
const cuda = @import("cuda");
const fp4 = @import("cuda_nvfp4.zig");
const dw = @import("cuda_dit_weights.zig");

pub const SparseMode = enum { dense, vsa, sla };

pub const VsaKernels = struct {
    mod: cuda.Module,
    swap_nibbles: cuda.Function,
    pool64_qkv: cuda.Function,
    route_and_coarse: cuda.Function,
    fa2_mxfp8_sparse_w4: cuda.Function,
    gather_bf16: cuda.Function,
    scatter_bf16_amax: cuda.Function,

    pub fn load(d: *const cuda.Driver) !VsaKernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, cuda.kernels.h3_video_vsa);
        errdefer mod.unload();
        const fa2 = try mod.function("tf_h3v_fa2_mxfp8_sparse_w4");
        try fa2.allowDynamicShared(fp4.fa2_mxfp8_shared_bytes);
        return .{
            .mod = mod,
            .swap_nibbles = try mod.function("tf_h3v_swap_nibbles_u8"),
            .pool64_qkv = try mod.function("tf_h3v_pool64_qkv"),
            .route_and_coarse = try mod.function("tf_h3v_vsa_route_and_coarse"),
            .fa2_mxfp8_sparse_w4 = fa2,
            .gather_bf16 = try mod.function("tf_h3v_gather_bf16"),
            .scatter_bf16_amax = try mod.function("tf_h3v_scatter_bf16_amax"),
        };
    }

    pub fn unload(k: *VsaKernels) void {
        k.mod.unload();
    }
};

pub const PlanKey = struct {
    mode: SparseMode = .dense,
    text_len: usize = 0,
    cond_len: usize = 0,
    audio_len: usize = 0,
    latent_t: usize = 0,
    hp: usize = 0,
    wp: usize = 0,

    pub fn eql(a: PlanKey, b: PlanKey) bool {
        return a.mode == b.mode and a.text_len == b.text_len and a.cond_len == b.cond_len and
            a.audio_len == b.audio_len and a.latent_t == b.latent_t and a.hp == b.hp and a.wp == b.wp;
    }
};

pub const VsaScratch = struct {
    d: *const cuda.Driver,
    key: PlanKey = .{},
    n_pad: usize = 0,
    tiles: usize = 0,
    p0_tiles: usize = 0,
    cap_pad: usize = 0,
    cap_tiles: usize = 0,
    cap_idx: usize = 0,
    cap_gate_raw: usize = 0,

    src_idx_dev: cuda.DeviceBuffer,
    inv_idx_dev: cuda.DeviceBuffer,
    block_len_dev: cuda.DeviceBuffer,
    q_pad: cuda.DeviceBuffer,
    k_pad: cuda.DeviceBuffer,
    v_pad: cuda.DeviceBuffer,
    out_pad: cuda.DeviceBuffer,
    gate_raw: cuda.DeviceBuffer,
    gate_pad: cuda.DeviceBuffer,
    qp_dev: cuda.DeviceBuffer,
    kp_dev: cuda.DeviceBuffer,
    vp_dev: cuda.DeviceBuffer,
    c_coarse_dev: cuda.DeviceBuffer,
    idx_table_dev: cuda.DeviceBuffer,

    pub fn init(d: *const cuda.Driver) VsaScratch {
        const z = cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
        return .{
            .d = d,
            .src_idx_dev = z,
            .inv_idx_dev = z,
            .block_len_dev = z,
            .q_pad = z,
            .k_pad = z,
            .v_pad = z,
            .out_pad = z,
            .gate_raw = z,
            .gate_pad = z,
            .qp_dev = z,
            .kp_dev = z,
            .vp_dev = z,
            .c_coarse_dev = z,
            .idx_table_dev = z,
        };
    }

    pub fn deinit(s: *VsaScratch) void {
        inline for (.{
            &s.src_idx_dev,  &s.inv_idx_dev,   &s.block_len_dev,
            &s.q_pad,        &s.k_pad,         &s.v_pad,
            &s.out_pad,      &s.gate_raw,      &s.gate_pad,
            &s.qp_dev,       &s.kp_dev,        &s.vp_dev,
            &s.c_coarse_dev, &s.idx_table_dev,
        }) |b| b.free();
    }

    fn grow(d: *const cuda.Driver, buf: *cuda.DeviceBuffer, bytes: usize) !void {
        if (buf.len >= bytes) return;
        buf.free();
        buf.* = try cuda.DeviceBuffer.alloc(d, bytes);
    }

    /// Build or reuse VSA 4x4x4 cube tiling plan (for .vsa) or flat 64-tile plan (for .sla).
    pub fn prepare(
        s: *VsaScratch,
        gpa: std.mem.Allocator,
        stream: cuda.Stream,
        k: PlanKey,
        seq_len: usize,
        vid_start: usize,
        need_gate: bool,
    ) !void {
        if (!s.key.eql(k)) {
            if (k.mode == .vsa) {
                const segs = [_][2]usize{
                    .{ 0, k.text_len },
                    .{ k.text_len, k.text_len + k.cond_len },
                    .{ k.text_len + k.cond_len, vid_start },
                };
                var p0_tiles: usize = 0;
                for (segs) |sg| {
                    const n = sg[1] - sg[0];
                    if (n > 0) p0_tiles += (n + 63) / 64;
                }
                const pt = ((k.latent_t + 3) / 4) * 4;
                const ph = ((k.hp + 3) / 4) * 4;
                const pw = ((k.wp + 3) / 4) * 4;
                const vid_tiles = (pt / 4) * (ph / 4) * (pw / 4);
                const tiles = p0_tiles + vid_tiles;
                const n_pad = tiles * 64;

                const src_idx = try gpa.alloc(i32, n_pad);
                defer gpa.free(src_idx);
                @memset(src_idx, -1);
                const inv_idx = try gpa.alloc(i32, seq_len);
                defer gpa.free(inv_idx);
                @memset(inv_idx, 0);
                const blen = try gpa.alloc(i32, tiles);
                defer gpa.free(blen);

                var t_cur: usize = 0;
                for (segs) |sg| {
                    const n = sg[1] - sg[0];
                    if (n == 0) continue;
                    const m = (n + 63) / 64;
                    for (0..m) |ti| {
                        const base = ti * 64;
                        const cnt = @min(@as(usize, 64), n - base);
                        blen[t_cur] = @intCast(cnt);
                        for (0..cnt) |j| {
                            const orig = sg[0] + base + j;
                            const dst_r = t_cur * 64 + j;
                            src_idx[dst_r] = @intCast(orig);
                            inv_idx[orig] = @intCast(dst_r);
                        }
                        t_cur += 1;
                    }
                }
                // Video 4x4x4 cubes with live tokens packed at front of each 64-row cube
                for (0..pt / 4) |ct| {
                    for (0..ph / 4) |ch| {
                        for (0..pw / 4) |cw| {
                            var live: usize = 0;
                            for (0..4) |dt| {
                                const ti = ct * 4 + dt;
                                for (0..4) |dh| {
                                    const hi = ch * 4 + dh;
                                    for (0..4) |dw_i| {
                                        const wi = cw * 4 + dw_i;
                                        if (ti < k.latent_t and hi < k.hp and wi < k.wp) {
                                            const orig = vid_start + (ti * k.hp + hi) * k.wp + wi;
                                            const dst_r = t_cur * 64 + live;
                                            src_idx[dst_r] = @intCast(orig);
                                            inv_idx[orig] = @intCast(dst_r);
                                            live += 1;
                                        }
                                    }
                                }
                            }
                            blen[t_cur] = @intCast(live);
                            t_cur += 1;
                        }
                    }
                }
                s.n_pad = n_pad;
                s.tiles = tiles;
                s.p0_tiles = p0_tiles;
                try grow(s.d, &s.src_idx_dev, n_pad * 4);
                try grow(s.d, &s.inv_idx_dev, seq_len * 4);
                try grow(s.d, &s.block_len_dev, tiles * 4);
                try s.src_idx_dev.uploadAsync(0, std.mem.sliceAsBytes(src_idx), stream.handle);
                try s.inv_idx_dev.uploadAsync(0, std.mem.sliceAsBytes(inv_idx), stream.handle);
                try s.block_len_dev.uploadAsync(0, std.mem.sliceAsBytes(blen), stream.handle);
            } else {
                // SLA: zero permutation, flat 64-token tiles, prefix = [0 .. ceil(vid_start/64))
                s.n_pad = seq_len;
                s.tiles = (seq_len + 63) / 64;
                s.p0_tiles = (vid_start + 63) / 64;
            }
            s.key = k;
        }

        if (k.mode == .vsa and s.cap_pad < s.n_pad) {
            const bytes = s.n_pad * dw.inner_dim * 2;
            try grow(s.d, &s.q_pad, bytes);
            try grow(s.d, &s.k_pad, bytes);
            try grow(s.d, &s.v_pad, bytes);
            try grow(s.d, &s.out_pad, bytes);
            s.cap_pad = s.n_pad;
        }

        if (need_gate) {
            const s_pad = fp4.pad128(seq_len);
            if (s.cap_gate_raw < s_pad) {
                try grow(s.d, &s.gate_raw, s_pad * dw.inner_dim * 2);
                s.cap_gate_raw = s_pad;
            }
            if (k.mode == .vsa) try grow(s.d, &s.gate_pad, s.n_pad * dw.inner_dim * 2);
        }
        if (s.cap_tiles < s.tiles) {
            const pool_bytes = dw.num_heads * s.tiles * dw.head_dim * 4;
            try grow(s.d, &s.qp_dev, pool_bytes);
            try grow(s.d, &s.kp_dev, pool_bytes);
            try grow(s.d, &s.vp_dev, pool_bytes);
            try grow(s.d, &s.c_coarse_dev, pool_bytes);
            s.cap_tiles = s.tiles;
        }
    }

    pub fn runAttention(
        s: *VsaScratch,
        stream: cuda.Stream,
        vk: *const VsaKernels,
        qk: *const fp4.QuantKernels,
        q_in: u64,
        k_in: u64,
        v_in: u64,
        k_fp8: u64,
        k_sc: u64,
        v_fp8: u64,
        v_sc: u64,
        out_dst: u64,
        amax_u32: u64,
        seq_len: usize,
        keep_ratio: f32,
        has_gate: bool,
    ) !void {
        const is_vsa = s.key.mode == .vsa;
        const n_eff = s.n_pad;
        const tiles = s.tiles;
        const p0 = s.p0_tiles;
        const nv = if (tiles > p0) tiles - p0 else 0;
        const keep: usize = if (nv == 0) 0 else @min(nv, @max(@as(usize, 1), @as(usize, @intFromFloat(@round(@as(f32, @floatFromInt(nv)) * keep_ratio)))));
        const n_keep = p0 + keep;

        const idx_need = dw.num_heads * @max(nv, 1) * @max(n_keep, 1) * 4;
        if (s.cap_idx < idx_need) {
            try grow(s.d, &s.idx_table_dev, idx_need);
            s.cap_idx = idx_need;
        }

        // 1. Gather Q, K, V (and gate if VSA) into padded 4x4x4 cube order
        const q_use = if (is_vsa) s.q_pad.ptr else q_in;
        const k_use = if (is_vsa) s.k_pad.ptr else k_in;
        const v_use = if (is_vsa) s.v_pad.ptr else v_in;
        const g_use: u64 = if (!has_gate) 0 else (if (is_vsa) s.gate_pad.ptr else s.gate_raw.ptr);
        const out_use = if (is_vsa) s.out_pad.ptr else out_dst;
        const blen_ptr: u64 = if (is_vsa) s.block_len_dev.ptr else 0;

        if (is_vsa) {
            for ([_][2]u64{ .{ q_in, s.q_pad.ptr }, .{ k_in, s.k_pad.ptr }, .{ v_in, s.v_pad.ptr } }) |pair| {
                var ga: cuda.Args = .{};
                ga.add(pair[0]);
                ga.add(s.src_idx_dev.ptr);
                ga.add(pair[1]);
                ga.add(@as(c_int, @intCast(n_eff)));
                ga.add(@as(c_int, @intCast(dw.inner_dim)));
                try cuda.launch.launch(vk.gather_bf16, .{ .grid = .{ .x = @intCast(n_eff) }, .block = .{ .x = 256 } }, stream, &ga);
            }
            if (has_gate) {
                var ga: cuda.Args = .{};
                ga.add(s.gate_raw.ptr);
                ga.add(s.src_idx_dev.ptr);
                ga.add(s.gate_pad.ptr);
                ga.add(@as(c_int, @intCast(n_eff)));
                ga.add(@as(c_int, @intCast(dw.inner_dim)));
                try cuda.launch.launch(vk.gather_bf16, .{ .grid = .{ .x = @intCast(n_eff) }, .block = .{ .x = 256 } }, stream, &ga);
            }
        }

        // 2. Pool 64-token tiles -> QP, KP, VP [H, tiles, 128] f32
        {
            var pa: cuda.Args = .{};
            for ([_]u64{ q_use, k_use, v_use, blen_ptr, s.qp_dev.ptr, s.kp_dev.ptr, s.vp_dev.ptr }) |p| pa.add(p);
            pa.add(@as(c_int, @intCast(n_eff)));
            pa.add(@as(c_int, @intCast(dw.num_heads)));
            pa.add(@as(c_int, @intCast(tiles)));
            try cuda.launch.launch(vk.pool64_qkv, .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(dw.num_heads) }, .block = .{ .x = 128 } }, stream, &pa);
        }

        // 3. Route top-K video tiles (+ compute coarse branch C_out when has_gate)
        const c_out_ptr: u64 = if (has_gate) s.c_coarse_dev.ptr else 0;
        {
            var ra: cuda.Args = .{};
            for ([_]u64{ s.qp_dev.ptr, s.kp_dev.ptr, s.vp_dev.ptr, s.idx_table_dev.ptr, c_out_ptr }) |p| ra.add(p);
            ra.add(@as(c_int, @intCast(tiles)));
            ra.add(@as(c_int, @intCast(p0)));
            ra.add(@as(c_int, @intCast(keep)));
            try cuda.launch.launch(vk.route_and_coarse, .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(dw.num_heads) }, .block = .{ .x = 32 } }, stream, &ra);
        }

        // 4. Pre-pack K, V into MXFP8 tiles (exact same layout as dense MXFP8 FA2)
        {
            var pkv: cuda.Args = .{};
            for ([_]u64{ k_use, v_use, k_fp8, k_sc, v_fp8, v_sc }) |p| pkv.add(p);
            pkv.add(@as(c_int, @intCast(n_eff)));
            pkv.add(@as(c_int, @intCast(dw.num_heads)));
            pkv.add(@as(c_int, @intCast(tiles)));
            try cuda.launch.launch(qk.pack_kv_mxfp8, .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(dw.num_heads) }, .block = .{ .x = 256 }, .shared = fp4.pack_kv_shared_bytes }, stream, &pkv);
        }

        // 5. Block-sparse sm_121a MXFP8 FA2 (fused coarse gate epilogue + amax_u32 if not VSA)
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dw.head_dim)));
        if (amax_u32 != 0) try s.d.check(s.d.api.cuMemsetD32Async(amax_u32, 0, 1, stream.handle), "zero sparse amax");
        {
            var fa: cuda.Args = .{};
            for ([_]u64{ q_use, k_fp8, k_sc, v_fp8, v_sc, s.idx_table_dev.ptr, blen_ptr, c_out_ptr, g_use, out_use, if (is_vsa) @as(u64, 0) else amax_u32 }) |p| fa.add(p);
            fa.add(@as(c_int, @intCast(n_eff)));
            fa.add(@as(c_int, @intCast(dw.num_heads)));
            fa.add(@as(c_int, @intCast(tiles)));
            fa.add(@as(c_int, @intCast(p0)));
            fa.add(@as(c_int, @intCast(n_keep)));
            fa.add(scale);
            try cuda.launch.launch(vk.fa2_mxfp8_sparse_w4, .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(dw.num_heads) }, .block = .{ .x = 128 }, .shared = fp4.fa2_mxfp8_shared_bytes }, stream, &fa);
        }

        // 6. Scatter padded VSA output back to packed sequence order (+ fused amax_u32 for out_proj)
        if (is_vsa) {
            var sa: cuda.Args = .{};
            sa.add(s.out_pad.ptr);
            sa.add(s.inv_idx_dev.ptr);
            sa.add(out_dst);
            sa.add(amax_u32);
            sa.add(@as(c_int, @intCast(seq_len)));
            sa.add(@as(c_int, @intCast(dw.inner_dim)));
            try cuda.launch.launch(vk.scatter_bf16_amax, .{ .grid = .{ .x = @intCast(seq_len) }, .block = .{ .x = 256 } }, stream, &sa);
        }
    }
};
