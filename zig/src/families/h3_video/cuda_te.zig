//! Native zero-Python CUDA Qwen3-VL-32B Text + Vision Encoder (50 layers, BF16 & NVFP4-AWQ) for MiniMax-H3.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tokenizer = @import("tokenizer");
const fp4 = @import("cuda_nvfp4.zig");
const vis = @import("cuda_te_vision.zig");

pub const vocab_size: usize = 151936;
pub const hidden: usize = 5120;
pub const intermediate: usize = 25600;
pub const num_layers: usize = 50;
pub const h_q: usize = 64;
pub const h_kv: usize = 8;
pub const head_dim: usize = 128;
pub const half: usize = head_dim / 2; // 64
pub const eps: f32 = 1e-6;
pub const rope_theta: f64 = 5_000_000.0;
pub const pad_token_id: i32 = 151643;
pub const vision_start_id: i32 = 151652;
pub const vision_end_id: i32 = 151653;

const extra_tokens = [_]struct { text: []const u8, id: i32 }{
    .{ .text = "<d>", .id = 151669 },
    .{ .text = "</d>", .id = 151670 },
    .{ .text = "<|cutoff|>", .id = 151671 },
    .{ .text = "<|lyrics_start|>", .id = 151672 },
    .{ .text = "<|lyrics_end|>", .id = 151673 },
    .{ .text = "<|caption_start|>", .id = 151674 },
    .{ .text = "<|caption_end|>", .id = 151675 },
};

const TeBlockW = struct {
    in_norm: u64,
    post_norm: u64,
    q_norm: u64,
    k_norm: u64,
    // BF16 weights (is_nvfp4 == false)
    q_w: u64 = 0,
    k_w: u64 = 0,
    v_w: u64 = 0,
    o_w: u64 = 0,
    gate_w: u64 = 0,
    up_w: u64 = 0,
    down_w: u64 = 0,
    // NVFP4-AWQ weights (is_nvfp4 == true)
    q_fp4: ?fp4.Fp4Weight = null,
    k_fp4: ?fp4.Fp4Weight = null,
    v_fp4: ?fp4.Fp4Weight = null,
    o_fp4: ?fp4.Fp4Weight = null,
    gate_fp4: ?fp4.Fp4Weight = null,
    up_fp4: ?fp4.Fp4Weight = null,
    down_fp4: ?fp4.Fp4Weight = null,
    o_pqs: u64 = 0, // optional pre_quant_scale [8192] bf16
    down_pqs: u64 = 0, // optional pre_quant_scale [25600] bf16
};

pub const EncodeResult = struct {
    cond_bf16: []u16, // [seq_len * 5120] bf16
    tags: []i32, // [seq_len] 0=vision, 1=text
    seq_len: usize,

    pub fn deinit(r: EncodeResult, gpa: std.mem.Allocator) void {
        gpa.free(r.cond_bf16);
        gpa.free(r.tags);
    }
};

pub const TextEncoder = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    tk: vis.TeKernels,
    qk: fp4.QuantKernels,
    vsa_mod: cuda.Module,
    swap_nibbles: cuda.Function,
    gemms: cuda.vit.Gemms,
    lt_lib: cuda.cublaslt.Library,
    fp4_gemms: fp4.Fp4Gemms,
    tok: tokenizer.Tokenizer,
    ck: core.Checkpoint,
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0,

    is_nvfp4: bool = false,
    embed_w: u64 = 0,
    embed_scale: u64 = 0, // F32 [151936] if is_nvfp4
    blocks: [num_layers]TeBlockW = undefined,
    vision: ?vis.VisionTower = null,

    cap_pad: usize = 0,
    ids_buf: cuda.DeviceBuffer,
    h_buf: cuda.DeviceBuffer,
    xn_buf: cuda.DeviceBuffer,
    q_buf: cuda.DeviceBuffer,
    k_buf: cuda.DeviceBuffer,
    v_buf: cuda.DeviceBuffer,
    attn_out: cuda.DeviceBuffer,
    scaled_buf: cuda.DeviceBuffer,
    proj_buf: cuda.DeviceBuffer,
    gate_buf: cuda.DeviceBuffer,
    up_buf: cuda.DeviceBuffer,
    act_buf: cuda.DeviceBuffer,
    rope_buf: cuda.DeviceBuffer,
    x_q_buf: cuda.DeviceBuffer,
    x_s_buf: cuda.DeviceBuffer,
    amax_dev: cuda.DeviceBuffer,
    alpha_dev: cuda.DeviceBuffer,

    fn allocBuf(e: *TextEncoder, len: usize) !cuda.DeviceBuffer {
        const b = try cuda.DeviceBuffer.alloc(e.d, len);
        errdefer {
            var o = b;
            o.free();
        }
        try e.buffers.append(e.gpa, b);
        e.bytes += len;
        return b;
    }

    fn takeExact(e: *TextEncoder, name: []const u8, dt: core.safetensors.DType, elems: usize) !u64 {
        const t = try e.ck.get(name);
        const esz: usize = switch (dt) {
            .f32 => 4,
            .bf16 => 2,
            .u8, .i8, .f8_e4m3 => 1,
            else => return error.UnexpectedTensor,
        };
        if (t.dtype != dt or t.bytes.len != elems * esz) return error.UnexpectedTensor;
        const b = try e.allocBuf(t.bytes.len);
        try b.uploadAsync(0, t.bytes, e.stream.handle);
        return b.ptr;
    }

    fn takePreQuantFp4(e: *TextEncoder, prefix: []const u8, n: usize, k: usize) !fp4.Fp4Weight {
        var b0: [160]u8 = undefined;
        var b1: [160]u8 = undefined;
        var b2: [160]u8 = undefined;
        const tq = try e.ck.get(try std.fmt.bufPrint(&b0, "{s}.weight", .{prefix}));
        if (tq.dtype != .u8 or tq.bytes.len != n * k / 2) return error.UnexpectedTensor;
        const q_buf = try e.allocBuf(tq.bytes.len);
        try q_buf.uploadAsync(0, tq.bytes, e.stream.handle);
        var sa: cuda.Args = .{};
        sa.add(q_buf.ptr);
        sa.add(@as(i64, @intCast(tq.bytes.len)));
        const blocks: u32 = @intCast(@min(@as(usize, 4096), ((tq.bytes.len / 4) + 255) / 256));
        try cuda.launch.launch(e.swap_nibbles, .{ .grid = .{ .x = @max(blocks, 1) }, .block = .{ .x = 256 } }, e.stream, &sa);

        const ts = try e.ck.get(try std.fmt.bufPrint(&b1, "{s}.weight_scale", .{prefix}));
        if (ts.bytes.len != n * (k / 16)) return error.UnexpectedTensor;
        const s_buf = try e.allocBuf(ts.bytes.len);
        try s_buf.uploadAsync(0, ts.bytes, e.stream.handle);
        const t_ptr = try e.takeExact(try std.fmt.bufPrint(&b2, "{s}.weight_scale_2", .{prefix}), .f32, 1);
        return .{ .q = q_buf.ptr, .s = s_buf.ptr, .t = t_ptr, .n = n, .k = k };
    }

    pub fn load(
        gpa: std.mem.Allocator,
        io: std.Io,
        ctx: *const cuda.Context,
        ckpt_path: []const u8,
        tok_json_path: []const u8,
        load_vision: bool,
    ) !*TextEncoder {
        const d = ctx.d;
        var stream = try cuda.Stream.init(d, true);
        errdefer stream.deinit();
        var tk = try vis.TeKernels.load(d);
        errdefer tk.unload();
        var qk = try fp4.QuantKernels.load(d);
        errdefer qk.unload();
        var vsa_mod = try cuda.Module.load(d, cuda.kernels.h3_video_vsa);
        errdefer vsa_mod.unload();
        const swap_fn = try vsa_mod.function("tf_h3v_swap_nibbles_u8");
        var gemms = try cuda.vit.Gemms.init(gpa, d);
        errdefer gemms.deinit();
        var lt_lib = try cuda.cublaslt.Library.open();
        errdefer lt_lib.close();
        var fp4_gemms = try fp4.Fp4Gemms.init(gpa, d, &lt_lib);
        errdefer fp4_gemms.deinit();
        var tok = try tokenizer.loadTokenizer(io, gpa, tok_json_path);
        errdefer tok.deinit();

        const e = try gpa.create(TextEncoder);
        errdefer gpa.destroy(e);
        const z = cuda.DeviceBuffer{ .d = d, .ptr = 0, .len = 0 };
        e.* = .{
            .gpa = gpa,
            .d = d,
            .stream = stream,
            .tk = tk,
            .qk = qk,
            .vsa_mod = vsa_mod,
            .swap_nibbles = swap_fn,
            .gemms = gemms,
            .lt_lib = lt_lib,
            .fp4_gemms = fp4_gemms,
            .tok = tok,
            .ck = .{ .gpa = gpa, .io = io },
            .ids_buf = z,
            .h_buf = z,
            .xn_buf = z,
            .q_buf = z,
            .k_buf = z,
            .v_buf = z,
            .attn_out = z,
            .scaled_buf = z,
            .proj_buf = z,
            .gate_buf = z,
            .up_buf = z,
            .act_buf = z,
            .rope_buf = z,
            .x_q_buf = z,
            .x_s_buf = z,
            .amax_dev = try cuda.DeviceBuffer.alloc(d, 8),
            .alpha_dev = try cuda.DeviceBuffer.alloc(d, 4),
        };
        e.fp4_gemms.lt = &e.lt_lib;
        errdefer e.deinit();

        const dir = std.fs.path.dirname(ckpt_path) orelse ".";
        const base = std.fs.path.basename(ckpt_path);
        try e.ck.add(dir, base);

        const emb_t = try e.ck.get("model.embed_tokens.weight");
        e.is_nvfp4 = (emb_t.dtype == .i8);
        if (e.is_nvfp4) {
            e.embed_w = try e.takeExact("model.embed_tokens.weight", .i8, vocab_size * hidden);
            e.embed_scale = try e.takeExact("model.embed_tokens.weight_scale", .f32, vocab_size);
        } else {
            e.embed_w = try e.takeExact("model.embed_tokens.weight", .bf16, vocab_size * hidden);
        }

        var nb: [160]u8 = undefined;
        for (0..num_layers) |li| {
            var b: TeBlockW = .{
                .in_norm = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.input_layernorm.weight", .{li}), .bf16, hidden),
                .post_norm = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.post_attention_layernorm.weight", .{li}), .bf16, hidden),
                .q_norm = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_norm.weight", .{li}), .bf16, head_dim),
                .k_norm = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.k_norm.weight", .{li}), .bf16, head_dim),
            };
            if (e.is_nvfp4) {
                b.q_fp4 = try e.takePreQuantFp4(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_proj", .{li}), h_q * head_dim, hidden);
                b.k_fp4 = try e.takePreQuantFp4(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.k_proj", .{li}), h_kv * head_dim, hidden);
                b.v_fp4 = try e.takePreQuantFp4(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.v_proj", .{li}), h_kv * head_dim, hidden);
                b.o_fp4 = try e.takePreQuantFp4(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.o_proj", .{li}), hidden, h_q * head_dim);
                b.gate_fp4 = try e.takePreQuantFp4(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate_proj", .{li}), intermediate, hidden);
                b.up_fp4 = try e.takePreQuantFp4(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.up_proj", .{li}), intermediate, hidden);
                b.down_fp4 = try e.takePreQuantFp4(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.down_proj", .{li}), hidden, intermediate);
                const opq = try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.o_proj.pre_quant_scale", .{li});
                if (e.ck.has(opq)) b.o_pqs = try e.takeExact(opq, .bf16, h_q * head_dim);
                const dpq = try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.down_proj.pre_quant_scale", .{li});
                if (e.ck.has(dpq)) b.down_pqs = try e.takeExact(dpq, .bf16, intermediate);
            } else {
                b.q_w = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_proj.weight", .{li}), .bf16, h_q * head_dim * hidden);
                b.k_w = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.k_proj.weight", .{li}), .bf16, h_kv * head_dim * hidden);
                b.v_w = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.v_proj.weight", .{li}), .bf16, h_kv * head_dim * hidden);
                b.o_w = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.o_proj.weight", .{li}), .bf16, hidden * h_q * head_dim);
                b.gate_w = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.gate_proj.weight", .{li}), .bf16, intermediate * hidden);
                b.up_w = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.up_proj.weight", .{li}), .bf16, intermediate * hidden);
                b.down_w = try e.takeExact(try std.fmt.bufPrint(&nb, "model.layers.{d}.mlp.down_proj.weight", .{li}), .bf16, hidden * intermediate);
            }
            e.blocks[li] = b;
        }
        if (load_vision and e.ck.has("visual.patch_embed.proj.weight")) {
            e.vision = try vis.VisionTower.load(gpa, d, &e.ck);
            e.bytes += e.vision.?.bytes;
        }
        try e.stream.synchronize();
        return e;
    }

    pub fn deinit(e: *TextEncoder) void {
        if (e.vision) |*v| v.deinit();
        for ([_]*cuda.DeviceBuffer{
            &e.alpha_dev, &e.amax_dev, &e.x_s_buf,  &e.x_q_buf,  &e.rope_buf,
            &e.act_buf,   &e.up_buf,   &e.gate_buf, &e.proj_buf, &e.scaled_buf,
            &e.attn_out,  &e.v_buf,    &e.k_buf,    &e.q_buf,    &e.xn_buf,
            &e.h_buf,     &e.ids_buf,
        }) |b| b.free();
        for (e.buffers.items) |*b| b.free();
        e.buffers.deinit(e.gpa);
        e.ck.close();
        e.tok.deinit();
        e.fp4_gemms.deinit();
        e.lt_lib.close();
        e.gemms.deinit();
        e.vsa_mod.unload();
        e.qk.unload();
        e.tk.unload();
        e.stream.deinit();
        e.gpa.destroy(e);
    }

    pub fn ensureScratch(e: *TextEncoder, seq_len: usize) !void {
        const s_pad = fp4.pad128(seq_len);
        if (s_pad <= e.cap_pad) return;
        for ([_]*cuda.DeviceBuffer{
            &e.x_s_buf,  &e.x_q_buf,  &e.rope_buf,   &e.act_buf,  &e.up_buf,
            &e.gate_buf, &e.proj_buf, &e.scaled_buf, &e.attn_out, &e.v_buf,
            &e.k_buf,    &e.q_buf,    &e.xn_buf,     &e.h_buf,    &e.ids_buf,
        }) |b| b.free();
        const d = e.d;
        e.ids_buf = try cuda.DeviceBuffer.alloc(d, s_pad * 4);
        e.h_buf = try cuda.DeviceBuffer.alloc(d, s_pad * hidden * 2);
        e.xn_buf = try cuda.DeviceBuffer.alloc(d, s_pad * hidden * 2);
        e.q_buf = try cuda.DeviceBuffer.alloc(d, s_pad * h_q * head_dim * 2);
        e.k_buf = try cuda.DeviceBuffer.alloc(d, s_pad * h_kv * head_dim * 2);
        e.v_buf = try cuda.DeviceBuffer.alloc(d, s_pad * h_kv * head_dim * 2);
        e.attn_out = try cuda.DeviceBuffer.alloc(d, s_pad * h_q * head_dim * 2);
        e.scaled_buf = try cuda.DeviceBuffer.alloc(d, s_pad * h_q * head_dim * 2);
        e.proj_buf = try cuda.DeviceBuffer.alloc(d, s_pad * hidden * 2);
        e.gate_buf = try cuda.DeviceBuffer.alloc(d, s_pad * intermediate * 2);
        e.up_buf = try cuda.DeviceBuffer.alloc(d, s_pad * intermediate * 2);
        e.act_buf = try cuda.DeviceBuffer.alloc(d, s_pad * intermediate * 2);
        e.rope_buf = try cuda.DeviceBuffer.alloc(d, s_pad * half * 4 * 2);
        if (e.is_nvfp4) {
            e.x_q_buf = try cuda.DeviceBuffer.alloc(d, s_pad * intermediate / 2);
            e.x_s_buf = try cuda.DeviceBuffer.alloc(d, fp4.scaleBytes(s_pad, intermediate));
        }
        e.cap_pad = s_pad;
    }

    /// Raw MiniMax-H3 tokenization (NO chat template, supports extra tokens, empty -> [151643]).
    pub fn tokenizeRaw(e: *TextEncoder, a: std.mem.Allocator, text: []const u8) ![]i32 {
        var out: std.ArrayList(i32) = .empty;
        errdefer out.deinit(a);
        var pos: usize = 0;
        while (pos < text.len) {
            var best_idx: usize = text.len;
            var best_len: usize = 0;
            var best_id: i32 = 0;
            for (extra_tokens) |et| {
                if (std.mem.indexOfPos(u8, text, pos, et.text)) |found| {
                    if (found < best_idx) {
                        best_idx = found;
                        best_len = et.text.len;
                        best_id = et.id;
                    }
                }
            }
            if (best_idx > pos) {
                const seg = try e.tok.encode(a, text[pos..best_idx]);
                defer a.free(seg);
                for (seg) |id| try out.append(a, @intCast(id));
            }
            if (best_len > 0) {
                try out.append(a, best_id);
                pos = best_idx + best_len;
            } else {
                break;
            }
        }
        return out.toOwnedSlice(a);
    }

    pub fn runFp4Linear(e: *TextEncoder, x_bf16: u64, amax_u32: u64, w: fp4.Fp4Weight, y_bf16: u64, rows: usize, m_pad: usize) !void {
        try e.qk.runQuant(e.stream, x_bf16, amax_u32, w.t, e.x_q_buf.ptr, e.x_s_buf.ptr, 0, e.alpha_dev.ptr, 0, rows, w.k, m_pad);
        try e.fp4_gemms.run(e.stream, e.x_q_buf.ptr, e.x_s_buf.ptr, w, e.alpha_dev.ptr, y_bf16, m_pad);
    }

    fn runLmLayers(e: *TextEncoder, a: std.mem.Allocator, seq_len: usize, pos_t: []const i32, pos_h: []const i32, pos_w: []const i32, vis_offset: usize, vis_out: ?*const vis.VisionOut) ![]u16 {
        return @import("cuda_te_lm.zig").runLmLayers(e, a, seq_len, pos_t, pos_h, pos_w, vis_offset, vis_out);
    }

    fn embedRows(e: *TextEncoder, ids: []const i32, dst_ptr: u64) !void {
        if (ids.len == 0) return;
        try e.ids_buf.uploadAsync(0, std.mem.sliceAsBytes(ids), e.stream.handle);
        var ar: cuda.Args = .{};
        if (e.is_nvfp4) {
            for ([_]u64{ e.ids_buf.ptr, e.embed_w, e.embed_scale, dst_ptr }) |p| ar.add(p);
            ar.add(@as(c_int, @intCast(ids.len)));
            ar.add(@as(c_int, @intCast(hidden)));
            try cuda.launch.launch(e.tk.embed_i8, .{ .grid = .{ .x = @intCast(ids.len) }, .block = .{ .x = 256 } }, e.stream, &ar);
        } else {
            for ([_]u64{ e.ids_buf.ptr, e.embed_w, dst_ptr }) |p| ar.add(p);
            ar.add(@as(c_int, @intCast(ids.len)));
            ar.add(@as(c_int, @intCast(hidden)));
            try cuda.launch.launch(e.tk.embed_bf16, .{ .grid = .{ .x = @intCast(ids.len) }, .block = .{ .x = 256 } }, e.stream, &ar);
        }
    }

    /// T2VA text encoding (raw prompt, empty -> [151643]).
    pub fn encodeText(e: *TextEncoder, a: std.mem.Allocator, prompt: []const u8) !EncodeResult {
        var ids = try e.tokenizeRaw(a, prompt);
        if (ids.len == 0) {
            a.free(ids);
            ids = try a.alloc(i32, 1);
            ids[0] = pad_token_id;
        }
        defer a.free(ids);
        const seq_len = ids.len;
        try e.ensureScratch(seq_len);
        try e.embedRows(ids, e.h_buf.ptr);

        const pos = try a.alloc(i32, seq_len);
        defer a.free(pos);
        for (0..seq_len) |i| pos[i] = @intCast(i);
        const cond = try e.runLmLayers(a, seq_len, pos, pos, pos, 0, null);
        const tags = try a.alloc(i32, seq_len);
        @memset(tags, 1);
        return .{ .cond_bf16 = cond, .tags = tags, .seq_len = seq_len };
    }

    /// I2VA (fl2va) encoding: "<Picture 1>: " <vision_start> <vision_tokens> <vision_end> <prompt>.
    pub fn encodeTextWithImage(
        e: *TextEncoder,
        a: std.mem.Allocator,
        prompt: []const u8,
        img_hwc01: []const f32,
        height: usize,
        width: usize,
    ) !EncodeResult {
        const vt = &(e.vision orelse return error.VisionNotLoaded);
        var vo = try vt.encodeImage(&e.tk, &e.gemms, e.stream, img_hwc01, height, width);
        defer vo.deinit();

        const pre_txt = try e.tokenizeRaw(a, "<Picture 1>: ");
        defer a.free(pre_txt);
        const post_txt = try e.tokenizeRaw(a, prompt);
        defer a.free(post_txt);

        // Layout: [pre_txt] [vision_start] [n_merged vision embeds] [vision_end] [post_txt]
        const pre_len = pre_txt.len + 1; // includes vision_start
        const post_len = 1 + post_txt.len; // includes vision_end
        const seq_len = pre_len + vo.n_merged + post_len;
        try e.ensureScratch(seq_len);

        const pre_ids = try a.alloc(i32, pre_len);
        defer a.free(pre_ids);
        @memcpy(pre_ids[0..pre_txt.len], pre_txt);
        pre_ids[pre_txt.len] = vision_start_id;
        try e.embedRows(pre_ids, e.h_buf.ptr);

        try e.h_buf.copyFrom(pre_len * hidden * 2, vo.merged.ptr, vo.n_merged * hidden * 2, e.stream.handle);

        const post_ids = try a.alloc(i32, post_len);
        defer a.free(post_ids);
        post_ids[0] = vision_end_id;
        @memcpy(post_ids[1..], post_txt);
        try e.embedRows(post_ids, e.h_buf.ptr + (pre_len + vo.n_merged) * hidden * 2);

        // MRoPE position_ids matching qwen2vl_mrope_position_ids
        const pt = try a.alloc(i32, seq_len);
        defer a.free(pt);
        const ph = try a.alloc(i32, seq_len);
        defer a.free(ph);
        const pw = try a.alloc(i32, seq_len);
        defer a.free(pw);
        const mh = vo.grid_h / 2;
        const mw = vo.grid_w / 2;
        const len_max = @max(mh, mw);
        for (0..pre_len) |i| {
            pt[i] = @intCast(i);
            ph[i] = @intCast(i);
            pw[i] = @intCast(i);
        }
        for (0..vo.n_merged) |k| {
            const r = pre_len + k;
            pt[r] = @intCast(pre_len);
            ph[r] = @intCast(pre_len + k / mw);
            pw[r] = @intCast(pre_len + k % mw);
        }
        const tail_start = pre_len + vo.n_merged;
        for (tail_start..seq_len) |i| {
            const p: i32 = @intCast(pre_len + len_max + (i - tail_start));
            pt[i] = p;
            ph[i] = p;
            pw[i] = p;
        }

        const cond = try e.runLmLayers(a, seq_len, pt, ph, pw, pre_len, &vo);
        const tags = try a.alloc(i32, seq_len);
        @memset(tags, 1);
        // Vision span including flanking vision_start & vision_end -> tag 0 (video modality)
        for (pre_len - 1..tail_start + 1) |i| tags[i] = 0;
        return .{ .cond_bf16 = cond, .tags = tags, .seq_len = seq_len };
    }
};
