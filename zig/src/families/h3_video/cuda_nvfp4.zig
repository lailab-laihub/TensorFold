//! Blackwell sm_121a NVFP4 runtime quantization, D=128 BF16/MXFP8 FA2, and cached cublasLt Fp4Linear runner for Mi...
const std = @import("std");
const cuda = @import("cuda");

pub const Precision = enum { bf16, fp8, nvfp4, fasth3_nvfp4 };

pub fn pad128(n: usize) usize {
    return ((n + 127) / 128) * 128;
}

pub fn scaleBytes(m_pad: usize, k: usize) usize {
    return (m_pad / 128) * (k / 64) * 512;
}

pub const Fp4Weight = struct {
    q: u64,
    s: u64,
    t: u64,
    n: usize,
    k: usize,
};

pub const fa2_shared_bytes: u32 = 48 * 1024;
pub const pack_kv_shared_bytes: u32 = 16 * 1024;
pub const fa2_mxfp8_shared_bytes: u32 = 26 * 1024;

pub const QuantKernels = struct {
    mod_fp4: cuda.Module,
    mod_qi: cuda.Module,
    absmax: cuda.Function,
    quant: cuda.Function,
    swiglu: cuda.Function,
    swiglu_absmax: cuda.Function,
    swiglu_nvfp4: cuda.Function,
    lora_add: cuda.Function,
    fa2_rect_w4: cuda.Function,
    fa2_rect_w8: cuda.Function,
    pack_kv_mxfp8: cuda.Function,
    fa2_mxfp8_prepacked_w8: cuda.Function,

    pub fn load(d: *const cuda.Driver) !QuantKernels {
        if (!cuda.kernels.available) return error.BuiltWithoutKernels;
        var mod_fp4 = try cuda.Module.load(d, cuda.kernels.qwen_image_nvfp4);
        errdefer mod_fp4.unload();
        var mod_qi = try cuda.Module.load(d, cuda.kernels.qwen_image);
        errdefer mod_qi.unload();
        const w4 = try mod_fp4.function("tf_qi_fa2_rect_w4");
        const w8 = try mod_fp4.function("tf_qi_fa2_rect_w8");
        const pkv = try mod_fp4.function("tf_qi_pack_kv_mxfp8");
        const fp8_w8 = try mod_fp4.function("tf_qi_fa2_mxfp8_prepacked_w8");
        try w4.allowDynamicShared(fa2_shared_bytes);
        try w8.allowDynamicShared(fa2_shared_bytes);
        try pkv.allowDynamicShared(pack_kv_shared_bytes);
        try fp8_w8.allowDynamicShared(fa2_mxfp8_shared_bytes);
        return .{
            .mod_fp4 = mod_fp4,
            .mod_qi = mod_qi,
            .absmax = try mod_fp4.function("tf_qi_absmax_bf16"),
            .quant = try mod_fp4.function("tf_qi_quant_nvfp4"),
            .swiglu = try mod_qi.function("tf_qi_swiglu"),
            .swiglu_absmax = try mod_fp4.function("tf_qi_swiglu_absmax"),
            .swiglu_nvfp4 = try mod_fp4.function("tf_qi_swiglu_nvfp4"),
            .lora_add = try mod_qi.function("tf_qi_lora_add"),
            .fa2_rect_w4 = w4,
            .fa2_rect_w8 = w8,
            .pack_kv_mxfp8 = pkv,
            .fa2_mxfp8_prepacked_w8 = fp8_w8,
        };
    }

    pub fn unload(k: *QuantKernels) void {
        k.mod_qi.unload();
        k.mod_fp4.unload();
    }

    pub fn runAbsmax(k: *const QuantKernels, d: *const cuda.Driver, s: cuda.Stream, x: u64, amax_u32: u64, count: usize) !void {
        try d.check(d.api.cuMemsetD32Async(amax_u32, 0, 1, s.handle), "zero amax");
        var a: cuda.Args = .{};
        a.add(x);
        a.add(amax_u32);
        a.add(@as(i64, @intCast(count)));
        const blocks: u32 = @intCast(@min(@as(usize, 256), (count + 2047) / 2048));
        try cuda.launch.launch(k.absmax, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn runQuant(k: *const QuantKernels, s: cuda.Stream, x: u64, amax_u32: u64, w_t_scale: u64, q_out: u64, s_out: u64, t_scale_out: u64, alpha_out: u64, reset_amax_u32: u64, m: usize, kk: usize, m_pad: usize) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ x, amax_u32, w_t_scale, q_out, s_out, t_scale_out, alpha_out, reset_amax_u32 }) |p| a.add(p);
        for ([_]usize{ m, kk, m_pad }) |n| a.add(@as(c_int, @intCast(n)));
        try cuda.launch.launch(k.quant, .{ .grid = .{ .x = @intCast(m_pad / 32), .y = @intCast(kk / 64) }, .block = .{ .x = 128 } }, s, &a);
    }

    pub fn runSwiglu(k: *const QuantKernels, s: cuda.Stream, gu: u64, o: u64, rows: usize, width: usize) !void {
        var a: cuda.Args = .{};
        a.add(gu);
        a.add(o);
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(rows)));
        const gy: u32 = @intCast((width / 8 + 255) / 256);
        try cuda.launch.launch(k.swiglu, .{ .grid = .{ .x = @intCast(rows), .y = gy }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn runSwigluAbsmax(k: *const QuantKernels, d: *const cuda.Driver, s: cuda.Stream, gu: u64, o: u64, amax_u32: u64, rows: usize, width: usize) !void {
        try d.check(d.api.cuMemsetD32Async(amax_u32, 0, 1, s.handle), "zero amax");
        var a: cuda.Args = .{};
        for ([_]u64{ gu, o, amax_u32 }) |p| a.add(p);
        a.add(@as(c_int, @intCast(width)));
        a.add(@as(c_int, @intCast(rows)));
        const gy: u32 = @intCast((width / 8 + 255) / 256);
        try cuda.launch.launch(k.swiglu_absmax, .{ .grid = .{ .x = @intCast(rows), .y = gy }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn runFa2Rect(k: *const QuantKernels, s: cuda.Stream, q: u64, kc: u64, vc: u64, out: u64, amax_u32: u64, p0: usize, w_tok: usize, h_heads: usize, scale: f32, use_w8: bool) !void {
        var a: cuda.Args = .{};
        for ([_]u64{ q, kc, vc, out, amax_u32 }) |p| a.add(p);
        a.add(@as(c_int, @intCast(p0)));
        a.add(@as(c_int, @intCast(w_tok)));
        a.add(@as(c_int, @intCast(h_heads)));
        a.add(scale);
        const br: usize = if (use_w8) 128 else 64;
        const threads: u32 = if (use_w8) 256 else 128;
        const gx: u32 = @intCast((w_tok + br - 1) / br);
        try cuda.launch.launch(
            if (use_w8) k.fa2_rect_w8 else k.fa2_rect_w4,
            .{ .grid = .{ .x = gx, .y = @intCast(h_heads) }, .block = .{ .x = threads }, .shared = fa2_shared_bytes },
            s,
            &a,
        );
    }

    pub fn runFa2Mxfp8(k: *const QuantKernels, s: cuda.Stream, q: u64, kc: u64, vc: u64, k_fp8: u64, k_sc: u64, v_fp8: u64, v_sc: u64, out: u64, amax_u32: u64, p0: usize, w_tok: usize, h_heads: usize, scale: f32) !void {
        const limit = p0 + w_tok;
        const tiles: usize = (limit + 63) / 64;
        var pa: cuda.Args = .{};
        for ([_]u64{ kc, vc, k_fp8, k_sc, v_fp8, v_sc }) |p| pa.add(p);
        pa.add(@as(c_int, @intCast(limit)));
        pa.add(@as(c_int, @intCast(h_heads)));
        pa.add(@as(c_int, @intCast(tiles)));
        try cuda.launch.launch(k.pack_kv_mxfp8, .{ .grid = .{ .x = @intCast(tiles), .y = @intCast(h_heads) }, .block = .{ .x = 256 }, .shared = pack_kv_shared_bytes }, s, &pa);

        var fa: cuda.Args = .{};
        for ([_]u64{ q, k_fp8, k_sc, v_fp8, v_sc, out, amax_u32 }) |p| fa.add(p);
        fa.add(@as(c_int, @intCast(p0)));
        fa.add(@as(c_int, @intCast(w_tok)));
        fa.add(@as(c_int, @intCast(h_heads)));
        fa.add(@as(c_int, @intCast(tiles)));
        fa.add(scale);
        const gx: u32 = @intCast((w_tok + 127) / 128);
        try cuda.launch.launch(k.fa2_mxfp8_prepacked_w8, .{ .grid = .{ .x = gx, .y = @intCast(h_heads) }, .block = .{ .x = 256 }, .shared = fa2_mxfp8_shared_bytes }, s, &fa);
    }
};

/// Convert row-major `[N, K/16]` FP8_E4M3 block scales to Blackwell SWIZZLE_32_4_4 layout for cublasLt Fp4Linear.
pub fn swizzleScalesHost(src: []const u8, dst: []u8, n: usize, k: usize) void {
    @memset(dst, 0);
    const n_cb = k / 64;
    const k_blks = k / 16;
    for (0..n) |r| {
        const rb = r / 128;
        const r_lo = r % 32;
        const r_hi = (r % 128) / 32;
        for (0..k_blks) |kb| {
            const cb = kb / 4;
            const g = kb % 4;
            const d_idx = ((rb * n_cb + cb) * 512 + r_lo * 16 + r_hi * 4) + g;
            dst[d_idx] = src[r * k_blks + kb];
        }
    }
}

pub const workspace_bytes: usize = 32 << 20;

pub const Fp4Gemms = struct {
    gpa: std.mem.Allocator,
    lt: *const cuda.cublaslt.Library,
    workspace: cuda.DeviceBuffer,
    zero_dev: cuda.DeviceBuffer,
    plans: std.AutoHashMapUnmanaged([3]u64, cuda.cublaslt.Fp4Linear) = .empty,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, lt_lib: *const cuda.cublaslt.Library) !Fp4Gemms {
        const z = try cuda.DeviceBuffer.alloc(d, 4);
        errdefer {
            var owned = z;
            owned.free();
        }
        const zf = [1]f32{0.0};
        try z.upload(0, std.mem.sliceAsBytes(&zf));
        const ws = try cuda.DeviceBuffer.alloc(d, workspace_bytes);
        return .{ .gpa = gpa, .lt = lt_lib, .workspace = ws, .zero_dev = z };
    }

    pub fn deinit(g: *Fp4Gemms) void {
        var it = g.plans.valueIterator();
        while (it.next()) |p| p.deinit();
        g.plans.deinit(g.gpa);
        g.workspace.free();
        g.zero_dev.free();
    }

    pub fn run(g: *Fp4Gemms, s: cuda.Stream, x_q: u64, x_s: u64, w: Fp4Weight, alpha_dev: u64, y: u64, m_pad: usize) !void {
        const key = [3]u64{ m_pad, w.n, w.k };
        const got = try g.plans.getOrPut(g.gpa, key);
        if (!got.found_existing) {
            const Sync = struct {
                fn wait(ptr: *anyopaque) void {
                    const st: *const cuda.Stream = @ptrCast(@alignCast(ptr));
                    st.synchronize() catch {};
                }
            };
            const tune: cuda.cublaslt.Fp4Linear.TuneBufs = .{
                .x = x_q,
                .sx = x_s,
                .w = w.q,
                .sw = w.s,
                .alpha = alpha_dev,
                .zero = g.zero_dev.ptr,
                .y = y,
                .stream = s.handle,
                .sync_fn = Sync.wait,
                .sync_ctx = @ptrCast(@constCast(&s)),
            };
            got.value_ptr.* = cuda.cublaslt.Fp4Linear.initTuned(g.lt, m_pad, w.n, w.k, .bf16, g.workspace.ptr, workspace_bytes, tune) catch |e| {
                g.plans.removeByPtr(got.key_ptr);
                return e;
            };
        }
        try got.value_ptr.run(x_q, x_s, w.q, w.s, alpha_dev, g.zero_dev.ptr, y, g.workspace.ptr, workspace_bytes, s.handle);
    }
};

pub const Fp8Weight = struct {
    q: u64, // [N, K] e4m3
    s: u64, // [1] f32 scale
    n: usize,
    k: usize,
};

pub const Fp8Gemms = struct {
    gpa: std.mem.Allocator,
    lt: *const cuda.cublaslt.Library,
    workspace: cuda.DeviceBuffer,
    plans: std.AutoHashMapUnmanaged([3]u64, cuda.cublaslt.Fp8Linear) = .empty,

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, lt_lib: *const cuda.cublaslt.Library) !Fp8Gemms {
        return .{ .gpa = gpa, .lt = lt_lib, .workspace = try cuda.DeviceBuffer.alloc(d, workspace_bytes) };
    }

    pub fn deinit(g: *Fp8Gemms) void {
        var it = g.plans.valueIterator();
        while (it.next()) |pl| pl.deinit();
        g.plans.deinit(g.gpa);
        g.workspace.free();
    }

    pub fn run(g: *Fp8Gemms, s: cuda.Stream, x_q: u64, x_s: u64, w: Fp8Weight, y: u64, m_rows: usize) !void {
        const key = [3]u64{ m_rows, w.n, w.k };
        const got = try g.plans.getOrPut(g.gpa, key);
        if (!got.found_existing) {
            errdefer _ = g.plans.remove(key);
            got.value_ptr.* = try cuda.cublaslt.Fp8Linear.init(g.lt, m_rows, w.n, w.k, .bf16, workspace_bytes);
        }
        try got.value_ptr.run(x_q, x_s, w.q, w.s, y, g.workspace.ptr, workspace_bytes, s.handle);
    }
};
