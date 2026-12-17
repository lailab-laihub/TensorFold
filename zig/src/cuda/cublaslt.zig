//! cuBLASLt opened at runtime: descriptors, layouts, heuristics, matmul with fp32 compute only (no TF32 or fast modes).

const std = @import("std");
const platform = @import("sys");
const abi = @import("abi.zig");

pub const Status = c_int;
pub const Handle = ?*opaque {};
pub const MatmulDesc = ?*opaque {};
pub const Layout = ?*opaque {};
pub const Preference = ?*opaque {};

pub const Algo = extern struct { data: [8]u64 };

pub const Heuristic = extern struct {
    algo: Algo,
    workspace_size: usize,
    state: Status,
    waves_count: f32,
    reserved: [4]c_int,
};

pub const DataType = enum(c_int) { f32 = 0, f16 = 2, bf16 = 14, e4m3 = 28, e2m1 = 33 };
pub const compute_16f: c_int = 64;
pub const compute_32f: c_int = 68;
pub const Op = enum(c_int) { n = 0, t = 1 };
pub const Order = enum(c_int) { col = 0, row = 1 };

pub const desc_transa: c_int = 3;
pub const desc_transb: c_int = 4;
pub const desc_epilogue: c_int = 7;
pub const desc_pointer_mode: c_int = 2;
pub const pointer_mode_device: c_int = 1;
pub const desc_bias_pointer: c_int = 8;
pub const desc_a_scale_pointer: c_int = 17;
pub const desc_b_scale_pointer: c_int = 18;
pub const desc_a_scale_mode: c_int = 31;
pub const desc_b_scale_mode: c_int = 32;
pub const scale_mode_vec16_ue4m3: c_int = 1;
pub const layout_order: c_int = 1;
pub const layout_batch_count: c_int = 5;
pub const layout_batch_stride: c_int = 6;
pub const pref_max_workspace_bytes: c_int = 1;

/// cublasLtMatrixLayoutAttribute_t's CUBLASLT_MATRIX_LAYOUT_COLS (cublasLt.h), a uint64_t.
pub const layout_cols: c_int = 3;

/// cublasLtMatmulAlgoConfigAttributes_t's split-K factor and reduction scheme, as ints.
pub const algo_config_splitk: c_int = 2;
pub const algo_config_reduction: c_int = 3;

/// What D gets after the product: nothing, or a bias over its columns added in f32 before D's one rounding.
pub const Epilogue = enum(u32) { none = 1, bias = 4 };

pub const Error = platform.optional_libraries.Failure || error{ LibraryUnavailable, MissingSymbol, CublasFailed, NoAlgorithm, Invalid };

const S = Status;
const CPtr = ?*const anyopaque;

/// Device pointers are declared as u64: the same register class as `void*` on every LP64 target.
pub const Api = struct {
    cublasLtCreate: *const fn (*Handle) callconv(.c) S,
    cublasLtDestroy: *const fn (Handle) callconv(.c) S,
    cublasLtGetVersion: *const fn () callconv(.c) usize,
    cublasLtGetStatusName: *const fn (S) callconv(.c) ?[*:0]const u8,
    cublasLtMatmulDescCreate: *const fn (*MatmulDesc, c_int, DataType) callconv(.c) S,
    cublasLtMatmulDescDestroy: *const fn (MatmulDesc) callconv(.c) S,
    cublasLtMatmulDescSetAttribute: *const fn (MatmulDesc, c_int, CPtr, usize) callconv(.c) S,
    cublasLtMatrixLayoutCreate: *const fn (*Layout, DataType, u64, u64, i64) callconv(.c) S,
    cublasLtMatrixLayoutDestroy: *const fn (Layout) callconv(.c) S,
    cublasLtMatrixLayoutSetAttribute: *const fn (Layout, c_int, CPtr, usize) callconv(.c) S,
    cublasLtMatmulPreferenceCreate: *const fn (*Preference) callconv(.c) S,
    cublasLtMatmulPreferenceDestroy: *const fn (Preference) callconv(.c) S,
    cublasLtMatmulPreferenceSetAttribute: *const fn (Preference, c_int, CPtr, usize) callconv(.c) S,
    cublasLtMatmulAlgoGetHeuristic: *const fn (Handle, MatmulDesc, Layout, Layout, Layout, Layout, Preference, c_int, [*]Heuristic, *c_int) callconv(.c) S,
    cublasLtMatmulAlgoCheck: *const fn (Handle, MatmulDesc, Layout, Layout, Layout, Layout, *const Algo, *Heuristic) callconv(.c) S,
    cublasLtMatmulAlgoConfigGetAttribute: *const fn (*const Algo, c_int, ?*anyopaque, usize, ?*usize) callconv(.c) S,
    cublasLtMatmulAlgoConfigSetAttribute: *const fn (*Algo, c_int, CPtr, usize) callconv(.c) S,
    cublasLtMatmul: *const fn (Handle, MatmulDesc, CPtr, abi.DevicePtr, Layout, abi.DevicePtr, Layout, CPtr, abi.DevicePtr, Layout, abi.DevicePtr, Layout, ?*const Algo, abi.DevicePtr, usize, abi.Stream) callconv(.c) S,
};

pub const Library = struct {
    lib: platform.DynLib,
    api: Api,

    /// The CUDA 13 soname first, then CUDA 12, then the unversioned link name; on Windows the toolkit's DLL.
    pub fn open() Error!Library {
        const names: []const []const u8 = if (@import("builtin").os.tag == .windows) &.{ "cublasLt64_13.dll", "cublasLt64_12.dll" } else &.{ "libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so" };
        for (names) |path| {
            return openCandidate(path) catch |e| switch (e) {
                error.LibraryUnavailable => continue,
                error.MissingSymbol => return platform.optional_libraries.unavailable(.cublaslt),
                else => return e,
            };
        }
        return platform.optional_libraries.unavailable(.cublaslt);
    }

    pub fn openPath(path: []const u8) Error!Library {
        return openCandidate(path) catch |e| switch (e) {
            error.LibraryUnavailable, error.MissingSymbol => platform.optional_libraries.unavailable(.cublaslt),
            else => e,
        };
    }

    fn openCandidate(path: []const u8) Error!Library {
        var lib = platform.DynLib.open(path) catch return error.LibraryUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        const info = @typeInfo(Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse {
                std.log.err("{s} has no {s}", .{ path, name });
                return error.MissingSymbol;
            };
        }
        return .{ .lib = lib, .api = api };
    }

    pub fn close(self: *Library) void {
        self.lib.close();
    }

    pub fn check(self: *const Library, s: Status, what: []const u8) Error!void {
        if (s == 0) return;
        const n = self.api.cublasLtGetStatusName(s);
        std.log.err("{s}: {s} ({d})", .{ what, if (n) |p| std.mem.span(p) else "?", s });
        return error.CublasFailed;
    }
};

/// One row-major product D[m,n] = X[m,k] . W[n,k]^T (a torch Linear), fp32 accumulate; bf16 inputs unless typed.
pub const Linear = struct {
    lt: *const Library,
    handle: Handle,
    desc: MatmulDesc,
    a: Layout,
    b: Layout,
    c: Layout,
    pref: Preference,
    algo: Algo,
    workspace_need: usize,
    epilogue: Epilogue, // fused into `algo`: `initEpilogue` asks, the algorithm decides

    /// Picks the heuristic's first algorithm for this shape once; `workspace_limit` bounds what it may ask for.
    pub fn init(lt: *const Library, m: u64, n: u64, k: u64, out: DataType, workspace_limit: usize) Error!Linear {
        return initEpilogue(lt, m, n, k, out, workspace_limit, .none);
    }

    /// `init`'s plan, its algorithm also running `epilogue` when it supports it (`epilogue` says if); see `runBias`.
    pub fn initEpilogue(lt: *const Library, m: u64, n: u64, k: u64, out: DataType, workspace_limit: usize, epilogue: Epilogue) Error!Linear {
        return initTyped(lt, m, n, k, .bf16, out, workspace_limit, epilogue);
    }

    /// `initEpilogue` with X and W of type `in` (bf16, fp16, or fp32 for true fp32 products), fp32 compute.
    pub fn initTyped(lt: *const Library, m: u64, n: u64, k: u64, in: DataType, out: DataType, workspace_limit: usize, epilogue: Epilogue) Error!Linear {
        var self: Linear = undefined;
        self.lt = lt;
        try lt.check(lt.api.cublasLtCreate(&self.handle), "cublasLtCreate");
        errdefer _ = lt.api.cublasLtDestroy(self.handle);
        try lt.check(lt.api.cublasLtMatmulDescCreate(&self.desc, compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = lt.api.cublasLtMatmulDescDestroy(self.desc);
        const ta: c_int = @backingInt(Op.t);
        const tb: c_int = @backingInt(Op.n);
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transb, &tb, @sizeOf(c_int)), "set transb");
        // column-major view: D^T[n,m] = W[n,k] (stored k x n, transposed) . X^T[k,m]
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.a, in, k, n, @intCast(k)), "layout W");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.a);
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.b, in, k, m, @intCast(k)), "layout X");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.b);
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.c, out, n, m, @intCast(n)), "layout D");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.c);
        try lt.check(lt.api.cublasLtMatmulPreferenceCreate(&self.pref), "cublasLtMatmulPreferenceCreate");
        errdefer _ = lt.api.cublasLtMatmulPreferenceDestroy(self.pref);
        const limit: u64 = workspace_limit;
        try lt.check(lt.api.cublasLtMatmulPreferenceSetAttribute(self.pref, pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");
        var found: [1]Heuristic = undefined;
        var count: c_int = 0;
        try lt.check(lt.api.cublasLtMatmulAlgoGetHeuristic(self.handle, self.desc, self.a, self.b, self.c, self.c, self.pref, 1, &found, &count), "cublasLtMatmulAlgoGetHeuristic");
        if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
        self.algo = found[0].algo;
        self.workspace_need = found[0].workspace_size;
        self.epilogue = .none;
        if (epilogue != .none) try self.fuse(epilogue, workspace_limit);
        return self;
    }

    pub fn deinit(self: *Linear) void {
        const api = self.lt.api;
        _ = api.cublasLtMatmulPreferenceDestroy(self.pref);
        _ = api.cublasLtMatrixLayoutDestroy(self.c);
        _ = api.cublasLtMatrixLayoutDestroy(self.b);
        _ = api.cublasLtMatrixLayoutDestroy(self.a);
        _ = api.cublasLtMatmulDescDestroy(self.desc);
        _ = api.cublasLtDestroy(self.handle);
        self.* = undefined;
    }

    /// D = X . W^T on `stream`; the workspace must hold `workspace_need` bytes.
    pub fn run(self: *const Linear, x: abi.DevicePtr, w: abi.DevicePtr, d: abi.DevicePtr, workspace: abi.DevicePtr, workspace_len: usize, stream: abi.Stream) Error!void {
        if (workspace_len < self.workspace_need) return error.Invalid;
        const one: f32 = 1;
        const zero: f32 = 0;
        try self.lt.check(self.lt.api.cublasLtMatmul(self.handle, self.desc, &one, w, self.a, x, self.b, &zero, d, self.c, d, self.c, &self.algo, workspace, workspace_len, stream), "cublasLtMatmul");
    }

    /// D = X . W^T + bias (bias [n], D's type) on a plan that fused `.bias`, one rounding to D.
    pub fn runBias(self: *const Linear, x: abi.DevicePtr, w: abi.DevicePtr, bias: abi.DevicePtr, d: abi.DevicePtr, workspace: abi.DevicePtr, workspace_len: usize, stream: abi.Stream) Error!void {
        if (self.epilogue != .bias) return error.Invalid;
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_bias_pointer, &bias, @sizeOf(abi.DevicePtr)), "set bias");
        try self.run(x, w, d, workspace, workspace_len, stream);
    }

    /// Fuses `epilogue` into the chosen algorithm when it supports it within `workspace_limit`; else leaves it unfused.
    fn fuse(self: *Linear, epilogue: Epilogue, workspace_limit: usize) Error!void {
        const api = self.lt.api;
        const e: u32 = @backingInt(epilogue);
        try self.lt.check(api.cublasLtMatmulDescSetAttribute(self.desc, desc_epilogue, &e, @sizeOf(u32)), "set epilogue");
        var checked: Heuristic = undefined;
        if (api.cublasLtMatmulAlgoCheck(self.handle, self.desc, self.a, self.b, self.c, self.c, &self.algo, &checked) == 0 and checked.state == 0 and checked.workspace_size <= workspace_limit) {
            self.epilogue = epilogue;
            self.workspace_need = @max(self.workspace_need, checked.workspace_size);
            return;
        }
        const none: u32 = @backingInt(Epilogue.none);
        try self.lt.check(api.cublasLtMatmulDescSetAttribute(self.desc, desc_epilogue, &none, @sizeOf(u32)), "unset epilogue");
    }
};

/// One column-major product `C = alpha op(A) op(B) + beta C`, C [m, n], batched with element strides; FP32 compute.
pub const Spec = struct {
    ta: Op = .n,
    tb: Op = .n,
    m: u64,
    n: u64,
    k: u64,
    a: DataType,
    b: DataType,
    c: DataType,
    lda: u64,
    ldb: u64,
    ldc: u64,
    batch: u32 = 1,
    sa: u64 = 0,
    sb: u64 = 0,
    sc: u64 = 0,
    compute: c_int = compute_32f,
};

/// A planned `Spec` on a shared handle: the heuristic's first algorithm within the workspace limit.
pub const Gemm = struct {
    lt: *const Library,
    handle: Handle,
    desc: MatmulDesc,
    a: Layout,
    b: Layout,
    c: Layout,
    algo: Algo,
    workspace_need: usize,
    compute: c_int = compute_32f,

    pub fn init(lt: *const Library, handle: Handle, s: Spec, workspace_limit: usize) Error!Gemm {
        if (s.m == 0 or s.n == 0 or s.k == 0 or s.batch == 0) return error.Invalid;
        var g: Gemm = undefined;
        g.lt = lt;
        g.handle = handle;
        const api = lt.api;
        const scale_dt: DataType = if (s.compute == compute_16f) .f16 else .f32;
        g.compute = s.compute;
        try lt.check(api.cublasLtMatmulDescCreate(&g.desc, s.compute, scale_dt), "cublasLtMatmulDescCreate");
        errdefer _ = api.cublasLtMatmulDescDestroy(g.desc);
        const ta: c_int = @backingInt(s.ta);
        const tb: c_int = @backingInt(s.tb);
        try lt.check(api.cublasLtMatmulDescSetAttribute(g.desc, desc_transa, &ta, @sizeOf(c_int)), "set transa");
        try lt.check(api.cublasLtMatmulDescSetAttribute(g.desc, desc_transb, &tb, @sizeOf(c_int)), "set transb");
        // op(A) is m x k and op(B) k x n: a transposed operand is stored the other way round
        g.a = try layout(lt, s.a, if (s.ta == .n) s.m else s.k, if (s.ta == .n) s.k else s.m, s.lda, s.batch, s.sa);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(g.a);
        g.b = try layout(lt, s.b, if (s.tb == .n) s.k else s.n, if (s.tb == .n) s.n else s.k, s.ldb, s.batch, s.sb);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(g.b);
        g.c = try layout(lt, s.c, s.m, s.n, s.ldc, s.batch, s.sc);
        errdefer _ = api.cublasLtMatrixLayoutDestroy(g.c);
        var pref: Preference = null;
        try lt.check(api.cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        const limit: u64 = workspace_limit;
        try lt.check(api.cublasLtMatmulPreferenceSetAttribute(pref, pref_max_workspace_bytes, &limit, @sizeOf(u64)), "set workspace");
        var found: [1]Heuristic = undefined;
        var count: c_int = 0;
        try lt.check(api.cublasLtMatmulAlgoGetHeuristic(handle, g.desc, g.a, g.b, g.c, g.c, pref, 1, &found, &count), "cublasLtMatmulAlgoGetHeuristic");
        if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
        g.algo = found[0].algo;
        g.workspace_need = found[0].workspace_size;
        return g;
    }

    pub fn deinit(g: *Gemm) void {
        const api = g.lt.api;
        _ = api.cublasLtMatrixLayoutDestroy(g.c);
        _ = api.cublasLtMatrixLayoutDestroy(g.b);
        _ = api.cublasLtMatrixLayoutDestroy(g.a);
        _ = api.cublasLtMatmulDescDestroy(g.desc);
        g.* = undefined;
    }

    /// C = alpha op(A) op(B) + beta C on `stream`, C read and written in place.
    pub fn run(g: *const Gemm, alpha: f32, a: abi.DevicePtr, b: abi.DevicePtr, beta: f32, c: abi.DevicePtr, workspace: abi.DevicePtr, workspace_len: usize, stream: abi.Stream) Error!void {
        if (workspace_len < g.workspace_need) return error.Invalid;
        if (g.compute == compute_16f) {
            const a16: f16 = @floatCast(alpha);
            const b16: f16 = @floatCast(beta);
            try g.lt.check(g.lt.api.cublasLtMatmul(g.handle, g.desc, &a16, a, g.a, b, g.b, &b16, c, g.c, c, g.c, &g.algo, workspace, workspace_len, stream), "cublasLtMatmul");
        } else {
            try g.lt.check(g.lt.api.cublasLtMatmul(g.handle, g.desc, &alpha, a, g.a, b, g.b, &beta, c, g.c, c, g.c, &g.algo, workspace, workspace_len, stream), "cublasLtMatmul");
        }
    }

    fn layout(lt: *const Library, t: DataType, rows: u64, cols: u64, ld: u64, batch: u32, stride: u64) Error!Layout {
        if (ld < rows) return error.Invalid;
        var l: Layout = null;
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&l, t, rows, cols, @intCast(ld)), "cublasLtMatrixLayoutCreate");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(l);
        if (batch > 1) {
            const n: i32 = @intCast(batch);
            const st: i64 = @intCast(stride);
            try lt.check(lt.api.cublasLtMatrixLayoutSetAttribute(l, layout_batch_count, &n, @sizeOf(i32)), "set batch count");
            try lt.check(lt.api.cublasLtMatrixLayoutSetAttribute(l, layout_batch_stride, &st, @sizeOf(i64)), "set batch stride");
        }
        return l;
    }
};

/// A handle for `Gemm` plans, which share it.
pub fn createHandle(lt: *const Library) Error!Handle {
    var h: Handle = null;
    try lt.check(lt.api.cublasLtCreate(&h), "cublasLtCreate");
    return h;
}

/// Native Blackwell NVFP4 Linear (VEC16_UE4M3, SWIZZLE_32_4_4) with device-side FP32 alpha/beta pointers.
pub const Fp4Linear = struct {
    lt: *const Library,
    handle: Handle,
    desc: MatmulDesc,
    a: Layout,
    b: Layout,
    c: Layout,
    algo: Algo,
    workspace_need: usize,

    pub fn init(lt: *const Library, m_pad: u64, n: u64, k: u64, out: DataType, workspace_ptr: abi.DevicePtr, workspace_limit: usize) Error!Fp4Linear {
        return initTuned(lt, m_pad, n, k, out, workspace_ptr, workspace_limit, null);
    }

    pub const TuneBufs = struct {
        x: abi.DevicePtr,
        sx: abi.DevicePtr,
        w: abi.DevicePtr,
        sw: abi.DevicePtr,
        alpha: abi.DevicePtr,
        zero: abi.DevicePtr,
        y: abi.DevicePtr,
        stream: abi.Stream,
        sync_fn: *const fn (*anyopaque) void,
        sync_ctx: *anyopaque,
    };

    pub fn initTuned(lt: *const Library, m_pad: u64, n: u64, k: u64, out: DataType, workspace_ptr: abi.DevicePtr, workspace_limit: usize, tune: ?TuneBufs) Error!Fp4Linear {
        if (m_pad % 128 != 0 or n % 128 != 0 or k % 64 != 0) return error.Invalid;
        var self: Fp4Linear = undefined;
        self.lt = lt;
        try lt.check(lt.api.cublasLtCreate(&self.handle), "cublasLtCreate");
        errdefer _ = lt.api.cublasLtDestroy(self.handle);
        try lt.check(lt.api.cublasLtMatmulDescCreate(&self.desc, compute_32f, .f32), "cublasLtMatmulDescCreate");
        errdefer _ = lt.api.cublasLtMatmulDescDestroy(self.desc);

        const ta: c_int = @backingInt(Op.t);
        const tb: c_int = @backingInt(Op.n);
        const pmode: c_int = pointer_mode_device;
        const smode: c_int = scale_mode_vec16_ue4m3;
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transa, &ta, @sizeOf(c_int)), "fp4 transa");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transb, &tb, @sizeOf(c_int)), "fp4 transb");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_pointer_mode, &pmode, @sizeOf(c_int)), "fp4 pointer_mode");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_mode, &smode, @sizeOf(c_int)), "fp4 a_scale_mode");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_mode, &smode, @sizeOf(c_int)), "fp4 b_scale_mode");

        const dummy_ptr: abi.DevicePtr = workspace_ptr;
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, @ptrCast(&dummy_ptr), @sizeOf(abi.DevicePtr)), "fp4 init a_scale_ptr");
        try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, @ptrCast(&dummy_ptr), @sizeOf(abi.DevicePtr)), "fp4 init b_scale_ptr");

        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.a, .e2m1, k, n, @intCast(k)), "fp4 layout W");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.a);
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.b, .e2m1, k, m_pad, @intCast(k)), "fp4 layout X");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.b);
        try lt.check(lt.api.cublasLtMatrixLayoutCreate(&self.c, out, n, m_pad, @intCast(n)), "fp4 layout Y");
        errdefer _ = lt.api.cublasLtMatrixLayoutDestroy(self.c);

        var pref: Preference = null;
        try lt.check(lt.api.cublasLtMatmulPreferenceCreate(&pref), "fp4 prefCreate");
        defer _ = lt.api.cublasLtMatmulPreferenceDestroy(pref);
        const limit: u64 = workspace_limit;
        try lt.check(lt.api.cublasLtMatmulPreferenceSetAttribute(pref, pref_max_workspace_bytes, &limit, @sizeOf(u64)), "fp4 set workspace");

        var found: [32]Heuristic = undefined;
        var count: c_int = 0;
        try lt.check(lt.api.cublasLtMatmulAlgoGetHeuristic(self.handle, self.desc, self.a, self.b, self.c, self.c, pref, 32, &found, &count), "fp4 heuristic");
        if (count < 1 or found[0].state != 0) return error.NoAlgorithm;
        self.algo = found[0].algo;
        self.workspace_need = found[0].workspace_size;

        if (tune) |tb_ctx| {
            const c_usize: usize = @intCast(count);
            try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, @ptrCast(&tb_ctx.sw), @sizeOf(abi.DevicePtr)), "tune sw");
            try lt.check(lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, @ptrCast(&tb_ctx.sx), @sizeOf(abi.DevicePtr)), "tune sx");
            var best_ns: i128 = std.math.maxInt(i128);
            var best_idx: usize = 0;
            for (0..c_usize) |idx| {
                if (found[idx].state != 0 or found[idx].workspace_size > workspace_limit) continue;
                const st = lt.api.cublasLtMatmul(self.handle, self.desc, @ptrFromInt(tb_ctx.alpha), tb_ctx.w, self.a, tb_ctx.x, self.b, @ptrFromInt(tb_ctx.zero), tb_ctx.y, self.c, tb_ctx.y, self.c, &found[idx].algo, workspace_ptr, workspace_limit, tb_ctx.stream);
                if (st != 0) continue;
                tb_ctx.sync_fn(tb_ctx.sync_ctx);
                var ts0: platform.c.timespec = undefined;
                var ts1: platform.c.timespec = undefined;
                _ = platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &ts0);
                for (0..3) |_| {
                    _ = lt.api.cublasLtMatmul(self.handle, self.desc, @ptrFromInt(tb_ctx.alpha), tb_ctx.w, self.a, tb_ctx.x, self.b, @ptrFromInt(tb_ctx.zero), tb_ctx.y, self.c, tb_ctx.y, self.c, &found[idx].algo, workspace_ptr, workspace_limit, tb_ctx.stream);
                }
                tb_ctx.sync_fn(tb_ctx.sync_ctx);
                _ = platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &ts1);
                const ns: i128 = (@as(i128, ts1.sec) - @as(i128, ts0.sec)) * 1_000_000_000 + (@as(i128, ts1.nsec) - @as(i128, ts0.nsec));
                if (ns < best_ns) {
                    best_ns = ns;
                    best_idx = idx;
                }
            }
            self.algo = found[best_idx].algo;
            self.workspace_need = found[best_idx].workspace_size;
            std.log.info("fp4 autotune ({d}x{d}x{d}): picked algo {d}/{d} ({d:.2}ms)", .{ m_pad, n, k, best_idx, c_usize, @as(f64, @floatFromInt(best_ns)) / 3_000_000.0 });
        }
        return self;
    }

    pub fn deinit(self: *Fp4Linear) void {
        _ = self.lt.api.cublasLtMatrixLayoutDestroy(self.c);
        _ = self.lt.api.cublasLtMatrixLayoutDestroy(self.b);
        _ = self.lt.api.cublasLtMatrixLayoutDestroy(self.a);
        _ = self.lt.api.cublasLtMatmulDescDestroy(self.desc);
        _ = self.lt.api.cublasLtDestroy(self.handle);
        self.* = undefined;
    }

    pub fn run(
        self: *const Fp4Linear,
        x: abi.DevicePtr,
        sx: abi.DevicePtr,
        w: abi.DevicePtr,
        sw: abi.DevicePtr,
        alpha_dev: abi.DevicePtr,
        zero_dev: abi.DevicePtr,
        y: abi.DevicePtr,
        workspace: abi.DevicePtr,
        workspace_len: usize,
        stream: abi.Stream,
    ) Error!void {
        if (workspace_len < self.workspace_need) return error.Invalid;
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, @ptrCast(&sw), @sizeOf(abi.DevicePtr)), "fp4 a_scale_ptr");
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, @ptrCast(&sx), @sizeOf(abi.DevicePtr)), "fp4 b_scale_ptr");
        try self.lt.check(self.lt.api.cublasLtMatmul(
            self.handle,
            self.desc,
            @ptrFromInt(alpha_dev),
            w,
            self.a,
            x,
            self.b,
            @ptrFromInt(zero_dev),
            y,
            self.c,
            y,
            self.c,
            &self.algo,
            workspace,
            workspace_len,
            stream,
        ), "cublasLtMatmul fp4");
    }
};

comptime {
    std.debug.assert(@sizeOf(Algo) == 64 and @sizeOf(Heuristic) == 96);
}

/// Per-tensor FP8 E4M3 x FP8 E4M3 -> BF16/F16 linear layer: Y[M, N] = (X[M, K] @ W[N, K]^T) * sx * sw.
pub const Fp8Linear = struct {
    lt: *const Library,
    handle: Handle,
    desc: MatmulDesc,
    w_layout: Layout,
    x_layout: Layout,
    y_layout: Layout,
    algo: Algo,

    pub fn init(lt_lib: *const Library, m: u64, n: u64, k: u64, out: DataType, workspace_limit: usize) Error!Fp8Linear {
        var self = Fp8Linear{
            .lt = lt_lib,
            .handle = null,
            .desc = null,
            .w_layout = null,
            .x_layout = null,
            .y_layout = null,
            .algo = .{ .data = @splat(0) },
        };
        try lt_lib.check(lt_lib.api.cublasLtCreate(&self.handle), "fp8 handle");
        errdefer _ = lt_lib.api.cublasLtDestroy(self.handle);
        try lt_lib.check(lt_lib.api.cublasLtMatmulDescCreate(&self.desc, compute_32f, .f32), "fp8 desc");
        errdefer _ = lt_lib.api.cublasLtMatmulDescDestroy(self.desc);
        const ta: c_int = @backingInt(Op.t);
        const tb: c_int = @backingInt(Op.n);
        try lt_lib.check(lt_lib.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transa, @ptrCast(&ta), @sizeOf(c_int)), "fp8 ta");
        try lt_lib.check(lt_lib.api.cublasLtMatmulDescSetAttribute(self.desc, desc_transb, @ptrCast(&tb), @sizeOf(c_int)), "fp8 tb");
        const dummy_ptr: abi.DevicePtr = 0x1000;
        try lt_lib.check(lt_lib.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, @ptrCast(&dummy_ptr), @sizeOf(abi.DevicePtr)), "fp8 a_sc");
        try lt_lib.check(lt_lib.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, @ptrCast(&dummy_ptr), @sizeOf(abi.DevicePtr)), "fp8 b_sc");

        try lt_lib.check(lt_lib.api.cublasLtMatrixLayoutCreate(&self.w_layout, .e4m3, k, n, @intCast(k)), "fp8 w");
        errdefer _ = lt_lib.api.cublasLtMatrixLayoutDestroy(self.w_layout);
        try lt_lib.check(lt_lib.api.cublasLtMatrixLayoutCreate(&self.x_layout, .e4m3, k, m, @intCast(k)), "fp8 x");
        errdefer _ = lt_lib.api.cublasLtMatrixLayoutDestroy(self.x_layout);
        try lt_lib.check(lt_lib.api.cublasLtMatrixLayoutCreate(&self.y_layout, out, n, m, @intCast(n)), "fp8 y");
        errdefer _ = lt_lib.api.cublasLtMatrixLayoutDestroy(self.y_layout);

        var pref: Preference = null;
        try lt_lib.check(lt_lib.api.cublasLtMatmulPreferenceCreate(&pref), "fp8 pref");
        defer _ = lt_lib.api.cublasLtMatmulPreferenceDestroy(pref);
        try lt_lib.check(lt_lib.api.cublasLtMatmulPreferenceSetAttribute(pref, pref_max_workspace_bytes, @ptrCast(&workspace_limit), @sizeOf(usize)), "fp8 ws");
        var res: [1]Heuristic = undefined;
        var found: c_int = 0;
        try lt_lib.check(lt_lib.api.cublasLtMatmulAlgoGetHeuristic(self.handle, self.desc, self.w_layout, self.x_layout, self.y_layout, self.y_layout, pref, 1, &res, &found), "fp8 heur");
        if (found == 0 or res[0].state != 0) return error.CublasFailed;
        self.algo = res[0].algo;
        return self;
    }

    pub fn deinit(self: *Fp8Linear) void {
        _ = self.lt.api.cublasLtMatrixLayoutDestroy(self.y_layout);
        _ = self.lt.api.cublasLtMatrixLayoutDestroy(self.x_layout);
        _ = self.lt.api.cublasLtMatrixLayoutDestroy(self.w_layout);
        _ = self.lt.api.cublasLtMatmulDescDestroy(self.desc);
        _ = self.lt.api.cublasLtDestroy(self.handle);
    }

    pub fn run(self: *const Fp8Linear, x: abi.DevicePtr, sx: abi.DevicePtr, w: abi.DevicePtr, sw: abi.DevicePtr, y: abi.DevicePtr, workspace: abi.DevicePtr, workspace_len: usize, stream: abi.Stream) Error!void {
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_a_scale_pointer, @ptrCast(&sw), @sizeOf(abi.DevicePtr)), "fp8 set sw");
        try self.lt.check(self.lt.api.cublasLtMatmulDescSetAttribute(self.desc, desc_b_scale_pointer, @ptrCast(&sx), @sizeOf(abi.DevicePtr)), "fp8 set sx");
        const alpha: f32 = 1.0;
        const beta: f32 = 0.0;
        try self.lt.check(self.lt.api.cublasLtMatmul(self.handle, self.desc, &alpha, w, self.w_layout, x, self.x_layout, &beta, y, self.y_layout, y, self.y_layout, &self.algo, workspace, workspace_len, stream), "fp8 matmul");
    }
};
