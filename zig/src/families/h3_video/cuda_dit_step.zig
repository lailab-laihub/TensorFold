//! Single-step 50-layer forward pass for MiniMax-H3 DiT (BF16, FP8+MXFP8, NVFP4, VSA/SLA sparse).
const std = @import("std");
const cuda = @import("cuda");
const lt = cuda.cublaslt;
const fp4 = @import("cuda_nvfp4.zig");
const dw = @import("cuda_dit_weights.zig");
const vsa = @import("cuda_dit_vsa.zig");
const dit_m = @import("cuda_dit.zig");
const sched = @import("cuda_dit_schedule.zig");
const Dit = dit_m.Dit;
const ForwardParams = dit_m.ForwardParams;
const ceilDiv = dit_m.ceilDiv;
const cInt = dit_m.cInt;
const max_unique_t = Dit.max_unique_t;
const H = dw.hidden;
const L = dw.num_layers;
const HEADS = dw.num_heads;
const D = dw.head_dim;
const INNER = dw.inner_dim;
const FFN = dw.ffn_dim;
const norm_eps: f32 = 1e-5;

/// Run one DiT forward pass: context [text_len, 5120] bf16, video_x [24, T, H, W] f32, audio_x [32, 2, audio_t] f32.
pub fn forwardStep(
    m: *Dit,
    p: ForwardParams,
    context_bf16: []const u16,
    video_x_f32: []const f32,
    audio_x_f32: []const f32,
    cond_video_f32: ?[]const f32,
    out_video_f32: []f32,
    out_audio_f32: []f32,
) !void {
    var unique_t: [max_unique_t]f64 = undefined;
    var unique_t_len: usize = 0;
    var vid_start: usize = 0;
    var aud_start: usize = 0;
    var vid_ti: usize = 0;
    var aud_ti: usize = 0;
    const seq_len = try sched.buildRopeAndModLayout(m, p, &unique_t, &unique_t_len, &vid_start, &aud_start, &vid_ti, &aud_ti);
    const s_pad = fp4.pad128(seq_len);

    // Compute AdaLN modulation tables for this step's unique timesteps
    try sched.computeTimeAndModTables(m, unique_t[0..unique_t_len]);

    // 1. Condition projection + 2-layer TokenRefiner on text [text_len, 5120] -> h[0..text_len]
    const txt_bytes = p.text_len * dw.text_dim * 2;
    if (m.txt_in_dev.len < txt_bytes) {
        m.txt_in_dev.free();
        m.txt_in_dev = try cuda.DeviceBuffer.alloc(m.d, txt_bytes);
    }
    try m.txt_in_dev.uploadAsync(0, std.mem.sliceAsBytes(context_bf16), m.stream.handle);
    try m.runLinear(m.txt_in_dev.ptr, m.w.cond_proj_w, m.h_buf.ptr, p.text_len, H, dw.text_dim, .bf16);
    {
        var a: cuda.Args = .{};
        a.add(m.h_buf.ptr);
        a.add(m.w.cond_proj_b);
        a.add(cInt(p.text_len));
        a.add(cInt(H));
        try cuda.launch.launch(m.dk.add_bias_bf16, .{ .grid = .{ .x = ceilDiv(H, 256), .y = @intCast(p.text_len) }, .block = .{ .x = 256 } }, m.stream, &a);
    }
    for (0..dw.refiner_layers) |ri| {
        const rb = m.w.refiner[ri];
        // norm1 -> qkv -> qk_norm (no rope!) -> dense BF16 FA2 -> out_proj -> residual_add
        {
            var a: cuda.Args = .{};
            for ([_]u64{ m.h_buf.ptr, rb.norm1, m.norm_buf.ptr }) |ptr| a.add(ptr);
            a.add(cInt(p.text_len));
            a.add(cInt(H));
            a.add(norm_eps);
            try cuda.launch.launch(m.dk.rmsnorm, .{ .grid = .{ .x = @intCast(p.text_len) }, .block = .{ .x = 256 } }, m.stream, &a);
        }
        try m.runLinear(m.norm_buf.ptr, rb.qkv_w, m.qkv_buf.ptr, p.text_len, INNER * 3, H, .bf16);
        {
            var a: cuda.Args = .{};
            for ([_]u64{ m.qkv_buf.ptr, rb.q_norm, rb.k_norm, @as(u64, 0), @as(u64, 0), m.q_buf.ptr, m.k_buf.ptr, m.v_buf.ptr }) |ptr| a.add(ptr);
            a.add(cInt(p.text_len));
            a.add(cInt(HEADS));
            a.add(norm_eps);
            try cuda.launch.launch(m.dk.qkv_norm_rope, .{ .grid = .{ .x = ceilDiv(p.text_len * HEADS, 8) }, .block = .{ .x = 256 } }, m.stream, &a);
        }
        try m.runAttention(p.text_len, false, 0);
        try m.runLinear(m.attn_out.ptr, rb.out_w, m.norm_buf.ptr, p.text_len, H, INNER, .bf16);
        {
            const cnt = p.text_len * H;
            var a: cuda.Args = .{};
            a.add(m.h_buf.ptr);
            a.add(m.norm_buf.ptr);
            a.add(@as(i64, @intCast(cnt)));
            try cuda.launch.launch(m.dk.residual_add, .{ .grid = .{ .x = ceilDiv(cnt / 2, 256) }, .block = .{ .x = 256 } }, m.stream, &a);
        }
        // norm2 -> fc1 -> swiglu -> fc2 -> residual_add
        {
            var a: cuda.Args = .{};
            for ([_]u64{ m.h_buf.ptr, rb.norm2, m.norm_buf.ptr }) |ptr| a.add(ptr);
            a.add(cInt(p.text_len));
            a.add(cInt(H));
            a.add(norm_eps);
            try cuda.launch.launch(m.dk.rmsnorm, .{ .grid = .{ .x = @intCast(p.text_len) }, .block = .{ .x = 256 } }, m.stream, &a);
        }
        try m.runLinear(m.norm_buf.ptr, rb.fc1_w, m.ff_fc1.ptr, p.text_len, FFN * 2, H, .bf16);
        try m.qk.runSwiglu(m.stream, m.ff_fc1.ptr, m.ff_sw.ptr, p.text_len, FFN);
        try m.runLinear(m.ff_sw.ptr, rb.fc2_w, m.norm_buf.ptr, p.text_len, H, FFN, .bf16);
        {
            const cnt = p.text_len * H;
            var a: cuda.Args = .{};
            a.add(m.h_buf.ptr);
            a.add(m.norm_buf.ptr);
            a.add(@as(i64, @intCast(cnt)));
            try cuda.launch.launch(m.dk.residual_add, .{ .grid = .{ .x = ceilDiv(cnt / 2, 256) }, .block = .{ .x = 256 } }, m.stream, &a);
        }
    }
    // refiner final_norm -> write back into h_buf[0..text_len]
    {
        var a: cuda.Args = .{};
        for ([_]u64{ m.h_buf.ptr, m.w.refiner_final_norm, m.norm_buf.ptr }) |ptr| a.add(ptr);
        a.add(cInt(p.text_len));
        a.add(cInt(H));
        a.add(norm_eps);
        try cuda.launch.launch(m.dk.rmsnorm, .{ .grid = .{ .x = @intCast(p.text_len) }, .block = .{ .x = 256 } }, m.stream, &a);
        try m.h_buf.copyFrom(0, m.norm_buf.ptr, p.text_len * H * 2, m.stream.handle);
    }
    if (p.dump_refined_text) |dst| {
        try m.h_buf.downloadAsync(0, std.mem.sliceAsBytes(dst), m.stream.handle);
    }

    // 2. Patchify & project cond_video (optional), target audio, and target video into h_buf
    const n_vid_rows = p.latent_t * (p.latent_h / 2) * (p.latent_w / 2);
    const n_cond_rows = if (p.has_cond_video) p.cond_t * (p.latent_h / 2) * (p.latent_w / 2) else 0;
    const max_io_bytes = @max(video_x_f32.len, @max(audio_x_f32.len, n_vid_rows * dw.video_patch_dim)) * 4;
    if (m.io_f32_a.len < max_io_bytes) {
        m.io_f32_a.free();
        m.io_f32_b.free();
        m.io_f32_a = try cuda.DeviceBuffer.alloc(m.d, max_io_bytes);
        m.io_f32_b = try cuda.DeviceBuffer.alloc(m.d, max_io_bytes);
    }

    // Helper for video segment patchify -> FP32 linear -> bias+cast bf16 into h_buf
    if (p.has_cond_video) {
        const cv = cond_video_f32.?;
        try m.io_f32_a.uploadAsync(0, std.mem.sliceAsBytes(cv), m.stream.handle);
        {
            var a: cuda.Args = .{};
            a.add(m.io_f32_a.ptr);
            a.add(m.io_f32_b.ptr);
            for ([_]usize{ p.cond_t, p.latent_h, p.latent_w }) |x| a.add(cInt(x));
            try cuda.launch.launch(m.dk.patchify_video, .{ .grid = .{ .x = ceilDiv(n_cond_rows * 96, 256) }, .block = .{ .x = 256 } }, m.stream, &a);
        }
        try m.runLinear(m.io_f32_b.ptr, m.w.video_patch_w, m.fin_f32_buf.ptr, n_cond_rows, H, 96, .f32);
        var a: cuda.Args = .{};
        a.add(m.fin_f32_buf.ptr);
        a.add(m.w.video_patch_b);
        a.add(m.h_buf.ptr + p.text_len * H * 2);
        a.add(cInt(n_cond_rows));
        a.add(cInt(H));
        try cuda.launch.launch(m.dk.add_bias_f32_to_bf16, .{ .grid = .{ .x = ceilDiv(H, 256), .y = @intCast(n_cond_rows) }, .block = .{ .x = 256 } }, m.stream, &a);
    }

    // Target audio
    {
        const n_aud = p.audio_t * 2;
        try m.io_f32_a.uploadAsync(0, std.mem.sliceAsBytes(audio_x_f32), m.stream.handle);
        {
            var a: cuda.Args = .{};
            a.add(m.io_f32_a.ptr);
            a.add(m.io_f32_b.ptr);
            a.add(cInt(p.audio_t));
            try cuda.launch.launch(m.dk.pack_audio, .{ .grid = .{ .x = ceilDiv(n_aud * 32, 256) }, .block = .{ .x = 256 } }, m.stream, &a);
        }
        try m.runLinear(m.io_f32_b.ptr, m.w.audio_patch_w, m.fin_f32_buf.ptr, n_aud, H, 32, .f32);
        var a: cuda.Args = .{};
        a.add(m.fin_f32_buf.ptr);
        a.add(m.w.audio_patch_b);
        a.add(m.h_buf.ptr + aud_start * H * 2);
        a.add(cInt(n_aud));
        a.add(cInt(H));
        try cuda.launch.launch(m.dk.add_bias_f32_to_bf16, .{ .grid = .{ .x = ceilDiv(H, 256), .y = @intCast(n_aud) }, .block = .{ .x = 256 } }, m.stream, &a);
    }

    // Target video
    {
        try m.io_f32_a.uploadAsync(0, std.mem.sliceAsBytes(video_x_f32), m.stream.handle);
        {
            var a: cuda.Args = .{};
            a.add(m.io_f32_a.ptr);
            a.add(m.io_f32_b.ptr);
            for ([_]usize{ p.latent_t, p.latent_h, p.latent_w }) |x| a.add(cInt(x));
            try cuda.launch.launch(m.dk.patchify_video, .{ .grid = .{ .x = ceilDiv(n_vid_rows * 96, 256) }, .block = .{ .x = 256 } }, m.stream, &a);
        }
        try m.runLinear(m.io_f32_b.ptr, m.w.video_patch_w, m.fin_f32_buf.ptr, n_vid_rows, H, 96, .f32);
        var a: cuda.Args = .{};
        a.add(m.fin_f32_buf.ptr);
        a.add(m.w.video_patch_b);
        a.add(m.h_buf.ptr + vid_start * H * 2);
        a.add(cInt(n_vid_rows));
        a.add(cInt(H));
        try cuda.launch.launch(m.dk.add_bias_f32_to_bf16, .{ .grid = .{ .x = ceilDiv(H, 256), .y = @intCast(n_vid_rows) }, .block = .{ .x = 256 } }, m.stream, &a);
    }

    // 3. Initial mod_rmsnorm for block 0
    const per_layer_bytes = max_unique_t * 18 * H * 2;
    const use_fp4 = m.w.precision != .bf16;
    const amax0 = if (use_fp4) m.amax_dev.ptr else @as(u64, 0);
    if (use_fp4) try m.d.check(m.d.api.cuMemsetD32Async(amax0, 0, 1, m.stream.handle), "zero amax0");
    {
        var a: cuda.Args = .{};
        for ([_]u64{ m.h_buf.ptr, m.w.blocks[0].norm1, m.mod_tables.ptr, m.mod_idx_dev.ptr, m.norm_buf.ptr, amax0 }) |ptr| a.add(ptr);
        for ([_]usize{ seq_len, H, 0, 1 }) |x| a.add(cInt(x));
        a.add(norm_eps);
        try cuda.launch.launch(m.dk.mod_rmsnorm, .{ .grid = .{ .x = @intCast(seq_len) }, .block = .{ .x = 256 } }, m.stream, &a);
    }

    const use_sparse = (p.sparse_mode != .dense) and (seq_len >= 128);
    if (use_sparse) {
        const need_gate = (p.sparse_mode == .vsa) and (m.w.blocks[0].gate_compress_fp4 != null);
        try m.vsa_scratch.prepare(m.gpa, m.stream, .{
            .mode = p.sparse_mode,
            .text_len = p.text_len,
            .cond_len = n_cond_rows,
            .audio_len = p.audio_t * 2,
            .latent_t = p.latent_t,
            .hp = p.latent_h / 2,
            .wp = p.latent_w / 2,
        }, seq_len, vid_start, need_gate);
        try m.ensureMxfp8Tiles(m.vsa_scratch.tiles);
    }

    // 4. 50 DiT blocks
    const s_gemm = (seq_len + 15) & ~@as(usize, 15);
    for (0..L) |li| {
        const blk = m.w.blocks[li];
        const mod_cur = m.mod_tables.ptr + li * per_layer_bytes;
        const mod_next = if (li + 1 < L) m.mod_tables.ptr + (li + 1) * per_layer_bytes else @as(u64, 0);

        if (blk.qkv_fp8) |qw8| {
            try m.runFp8Linear(m.norm_buf.ptr, amax0, qw8, m.qkv_buf.ptr, s_gemm);
        } else if (blk.qkv_fp4) |qw| {
            try m.runFp4Linear(m.norm_buf.ptr, amax0, qw, m.qkv_buf.ptr, seq_len, s_pad);
            if (use_sparse and p.sparse_mode == .vsa) {
                if (blk.gate_compress_fp4) |gw| {
                    try m.runFp4Linear(m.norm_buf.ptr, amax0, gw, m.vsa_scratch.gate_raw.ptr, seq_len, s_pad);
                }
            }
        } else {
            try m.runLinear(m.norm_buf.ptr, blk.qkv_w, m.qkv_buf.ptr, s_gemm, INNER * 3, H, .bf16);
        }
        {
            var a: cuda.Args = .{};
            for ([_]u64{ m.qkv_buf.ptr, blk.q_norm, blk.k_norm, m.rope_dev.ptr, @as(u64, 0), m.q_buf.ptr, m.k_buf.ptr, m.v_buf.ptr }) |ptr| a.add(ptr);
            a.add(cInt(seq_len));
            a.add(cInt(HEADS));
            a.add(norm_eps);
            try cuda.launch.launch(m.dk.qkv_norm_rope, .{ .grid = .{ .x = ceilDiv(seq_len * HEADS, 8) }, .block = .{ .x = 256 } }, m.stream, &a);
        }
        if (use_sparse) {
            const has_gate = (p.sparse_mode == .vsa) and (blk.gate_compress_fp4 != null);
            try m.vsa_scratch.runAttention(
                m.stream,
                &m.vk,
                &m.qk,
                m.q_buf.ptr,
                m.k_buf.ptr,
                m.v_buf.ptr,
                m.k_fp8_buf.ptr,
                m.k_sc_buf.ptr,
                m.v_fp8_buf.ptr,
                m.v_sc_buf.ptr,
                m.attn_out.ptr,
                amax0,
                seq_len,
                p.sparse_keep_ratio,
                has_gate,
            );
        } else {
            try m.runAttention(seq_len, p.use_mxfp8_attn, amax0);
        }
        if (blk.out_fp8) |ow8| {
            try m.runFp8Linear(m.attn_out.ptr, amax0, ow8, m.qkv_buf.ptr, s_gemm);
        } else if (blk.out_fp4) |ow| {
            try m.runFp4Linear(m.attn_out.ptr, amax0, ow, m.qkv_buf.ptr, seq_len, s_pad);
        } else {
            try m.runLinear(m.attn_out.ptr, blk.out_w, m.qkv_buf.ptr, s_gemm, H, INNER, .bf16);
        }

        // Fused gate_msa residual + norm2 + shift/scale_mlp (+ amax0 for fc1!)
        if (use_fp4) try m.d.check(m.d.api.cuMemsetD32Async(amax0, 0, 1, m.stream.handle), "zero amax0");
        {
            var a: cuda.Args = .{};
            for ([_]u64{ m.h_buf.ptr, m.qkv_buf.ptr, mod_cur, mod_cur, m.mod_idx_dev.ptr, blk.norm2, m.norm_buf.ptr, amax0 }) |ptr| a.add(ptr);
            for ([_]usize{ seq_len, H, 2, 3, 4 }) |x| a.add(cInt(x));
            a.add(norm_eps);
            try cuda.launch.launch(m.dk.gate_add_mod_rmsnorm, .{ .grid = .{ .x = @intCast(seq_len) }, .block = .{ .x = 256 } }, m.stream, &a);
        }

        if (blk.fc1_fp8) |f1w8| {
            try m.runFp8Linear(m.norm_buf.ptr, amax0, f1w8, m.ff_fc1.ptr, s_gemm);
            try m.qk.runSwigluAbsmax(m.d, m.stream, m.ff_fc1.ptr, m.ff_sw.ptr, amax0, seq_len, FFN);
            try m.runFp8Linear(m.ff_sw.ptr, amax0, blk.fc2_fp8.?, m.qkv_buf.ptr, s_gemm);
        } else if (blk.fc1_fp4) |f1w| {
            try m.runFp4Linear(m.norm_buf.ptr, amax0, f1w, m.ff_fc1.ptr, seq_len, s_pad);
            try m.qk.runSwigluAbsmax(m.d, m.stream, m.ff_fc1.ptr, m.ff_sw.ptr, amax0, seq_len, FFN);
            try m.runFp4Linear(m.ff_sw.ptr, amax0, blk.fc2_fp4.?, m.qkv_buf.ptr, seq_len, s_pad);
        } else {
            try m.runLinear(m.norm_buf.ptr, blk.fc1_w, m.ff_fc1.ptr, s_gemm, FFN * 2, H, .bf16);
            try m.qk.runSwiglu(m.stream, m.ff_fc1.ptr, m.ff_sw.ptr, seq_len, FFN);
            try m.runLinear(m.ff_sw.ptr, blk.fc2_w, m.qkv_buf.ptr, s_gemm, H, FFN, .bf16);
        }

        // Fused gate_mlp residual + next block norm1 + shift/scale_msa
        const next_norm: u64 = if (li + 1 < L) m.w.blocks[li + 1].norm1 else 0;
        if (use_fp4 and next_norm != 0) try m.d.check(m.d.api.cuMemsetD32Async(amax0, 0, 1, m.stream.handle), "zero amax0");
        {
            var a: cuda.Args = .{};
            for ([_]u64{ m.h_buf.ptr, m.qkv_buf.ptr, mod_cur, mod_next, m.mod_idx_dev.ptr, next_norm, m.norm_buf.ptr, if (next_norm != 0) amax0 else @as(u64, 0) }) |ptr| a.add(ptr);
            for ([_]usize{ seq_len, H, 5, 0, 1 }) |x| a.add(cInt(x));
            a.add(norm_eps);
            try cuda.launch.launch(m.dk.gate_add_mod_rmsnorm, .{ .grid = .{ .x = @intCast(seq_len) }, .block = .{ .x = 256 } }, m.stream, &a);
        }

        if (li == 0) {
            if (p.dump_block0) |dst| try m.h_buf.downloadAsync(0, std.mem.sliceAsBytes(dst), m.stream.handle);
        } else if (li == L - 1) {
            if (p.dump_block49) |dst| try m.h_buf.downloadAsync(0, std.mem.sliceAsBytes(dst), m.stream.handle);
        }
    }

    // 5. FinalLayer: video_out + audio_out in FP32, unpatchify/unpack & negate
    {
        const sh = m.fin_mod_dev.ptr + (vid_ti * 2 + 0) * H * 2;
        const sc = m.fin_mod_dev.ptr + (vid_ti * 2 + 1) * H * 2;
        var a: cuda.Args = .{};
        for ([_]u64{ m.h_buf.ptr + vid_start * H * 2, m.w.final_norm, sh, sc, m.fin_f32_buf.ptr }) |ptr| a.add(ptr);
        a.add(cInt(n_vid_rows));
        a.add(cInt(H));
        a.add(norm_eps);
        try cuda.launch.launch(m.dk.final_mod_norm_f32, .{ .grid = .{ .x = @intCast(n_vid_rows) }, .block = .{ .x = 256 } }, m.stream, &a);
        try m.runLinear(m.fin_f32_buf.ptr, m.w.final_video_w, m.io_f32_a.ptr, n_vid_rows, 96, H, .f32);
        var ua: cuda.Args = .{};
        for ([_]u64{ m.io_f32_a.ptr, m.w.final_video_b, m.io_f32_b.ptr }) |ptr| ua.add(ptr);
        for ([_]usize{ p.latent_t, p.latent_h, p.latent_w }) |x| ua.add(cInt(x));
        try cuda.launch.launch(m.dk.unpatchify_neg_video, .{ .grid = .{ .x = ceilDiv(n_vid_rows * 96, 256) }, .block = .{ .x = 256 } }, m.stream, &ua);
        try m.io_f32_b.downloadAsync(0, std.mem.sliceAsBytes(out_video_f32), m.stream.handle);
    }
    // Audio head
    {
        const n_aud = p.audio_t * 2;
        const sh = m.fin_mod_dev.ptr + (aud_ti * 2 + 0) * H * 2;
        const sc = m.fin_mod_dev.ptr + (aud_ti * 2 + 1) * H * 2;
        var a: cuda.Args = .{};
        for ([_]u64{ m.h_buf.ptr + aud_start * H * 2, m.w.final_norm, sh, sc, m.fin_f32_buf.ptr }) |ptr| a.add(ptr);
        a.add(cInt(n_aud));
        a.add(cInt(H));
        a.add(norm_eps);
        try cuda.launch.launch(m.dk.final_mod_norm_f32, .{ .grid = .{ .x = @intCast(n_aud) }, .block = .{ .x = 256 } }, m.stream, &a);
        try m.runLinear(m.fin_f32_buf.ptr, m.w.final_audio_w, m.io_f32_a.ptr, n_aud, 32, H, .f32);
        var ua: cuda.Args = .{};
        for ([_]u64{ m.io_f32_a.ptr, m.w.final_audio_b, m.io_f32_b.ptr }) |ptr| ua.add(ptr);
        ua.add(cInt(p.audio_t));
        try cuda.launch.launch(m.dk.unpack_neg_audio, .{ .grid = .{ .x = ceilDiv(n_aud * 32, 256) }, .block = .{ .x = 256 } }, m.stream, &ua);
        try m.io_f32_b.downloadAsync(0, std.mem.sliceAsBytes(out_audio_f32), m.stream.handle);
    }
    try m.stream.synchronize();
}
