//! 50-layer Qwen3-VL-32B LM forward pass with interleaved MRoPE, Tensor-Core causal GQA-8, and DeepStack injection.
const std = @import("std");
const cuda = @import("cuda");
const fp4 = @import("cuda_nvfp4.zig");
const vis = @import("cuda_te_vision.zig");
const te_m = @import("cuda_te.zig");
const TextEncoder = te_m.TextEncoder;
const hidden = te_m.hidden;
const intermediate = te_m.intermediate;
const num_layers = te_m.num_layers;
const h_q = te_m.h_q;
const h_kv = te_m.h_kv;
const head_dim = te_m.head_dim;
const half = te_m.half;
const eps = te_m.eps;
const rope_theta = te_m.rope_theta;

pub fn runLmLayers(
    e: *TextEncoder,
    a: std.mem.Allocator,
    seq_len: usize,
    pos_t: []const i32,
    pos_h: []const i32,
    pos_w: []const i32,
    vis_start: usize,
    vis_out: ?*const vis.VisionOut,
) ![]u16 {
    const s_pad = fp4.pad128(seq_len);
    const rope_h = try a.alloc(f32, 2 * seq_len * half);
    defer a.free(rope_h);
    const cos_h = rope_h[0 .. seq_len * half];
    const sin_h = rope_h[seq_len * half .. 2 * seq_len * half];
    var omegas: [half]f64 = undefined;
    for (0..half) |j| omegas[j] = 1.0 / std.math.pow(f64, rope_theta, @as(f64, @floatFromInt(2 * j)) / @as(f64, @floatFromInt(head_dim)));
    for (0..seq_len) |r| {
        for (0..half) |j| {
            // Qwen3-VL interleaved MRoPE: rope_dims = [24, 20, 20] -> H at 1,4..58, W at 2,5..59, T elsewhere
            const p_val: f64 = if (j < 60 and j % 3 == 1)
                @floatFromInt(pos_h[r])
            else if (j < 60 and j % 3 == 2)
                @floatFromInt(pos_w[r])
            else
                @floatFromInt(pos_t[r]);
            const ang: f32 = @floatCast(p_val * omegas[j]);
            cos_h[r * half + j] = @cos(ang);
            sin_h[r * half + j] = @sin(ang);
        }
    }
    try e.rope_buf.uploadAsync(0, std.mem.sliceAsBytes(rope_h), e.stream.handle);
    const cos_ptr = e.rope_buf.ptr;
    const sin_ptr = e.rope_buf.ptr + seq_len * half * 4;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const amax0 = if (e.is_nvfp4) e.amax_dev.ptr else @as(u64, 0);

    for (0..num_layers) |li| {
        const b = e.blocks[li];
        // 1. input_layernorm -> Q, K, V
        if (e.is_nvfp4) try e.d.check(e.d.api.cuMemsetD32Async(amax0, 0, 1, e.stream.handle), "zero te amax");
        {
            var ar: cuda.Args = .{};
            for ([_]u64{ e.h_buf.ptr, b.in_norm, e.xn_buf.ptr, amax0 }) |p| ar.add(p);
            ar.add(@as(c_int, @intCast(seq_len)));
            ar.add(@as(c_int, @intCast(hidden)));
            ar.add(eps);
            try cuda.launch.launch(e.tk.rmsnorm, .{ .grid = .{ .x = @intCast(seq_len) }, .block = .{ .x = 256 } }, e.stream, &ar);
        }
        if (e.is_nvfp4) {
            try e.runFp4Linear(e.xn_buf.ptr, amax0, b.q_fp4.?, e.q_buf.ptr, seq_len, s_pad);
            try e.runFp4Linear(e.xn_buf.ptr, amax0, b.k_fp4.?, e.k_buf.ptr, seq_len, s_pad);
            try e.runFp4Linear(e.xn_buf.ptr, amax0, b.v_fp4.?, e.v_buf.ptr, seq_len, s_pad);
        } else {
            try e.gemms.run(e.stream, e.xn_buf.ptr, b.q_w, e.q_buf.ptr, seq_len, h_q * head_dim, hidden, .bf16);
            try e.gemms.run(e.stream, e.xn_buf.ptr, b.k_w, e.k_buf.ptr, seq_len, h_kv * head_dim, hidden, .bf16);
            try e.gemms.run(e.stream, e.xn_buf.ptr, b.v_w, e.v_buf.ptr, seq_len, h_kv * head_dim, hidden, .bf16);
        }
        // 2. Q/K RMSNorm + MRoPE + Causal GQA Attention
        {
            var ar: cuda.Args = .{};
            for ([_]u64{ e.q_buf.ptr, e.k_buf.ptr, b.q_norm, b.k_norm, cos_ptr, sin_ptr, e.q_buf.ptr, e.k_buf.ptr }) |p| ar.add(p);
            ar.add(@as(c_int, @intCast(seq_len)));
            ar.add(@as(c_int, @intCast(h_q)));
            ar.add(@as(c_int, @intCast(h_kv)));
            ar.add(eps);
            const gx: u32 = @intCast((seq_len * (h_q + h_kv) + 7) / 8);
            try cuda.launch.launch(e.tk.qk_norm_mrope, .{ .grid = .{ .x = gx }, .block = .{ .x = 256 } }, e.stream, &ar);
        }
        if (seq_len < 128) {
            var ar: cuda.Args = .{};
            for ([_]u64{ e.q_buf.ptr, e.k_buf.ptr, e.v_buf.ptr, e.attn_out.ptr }) |p| ar.add(p);
            ar.add(@as(c_int, @intCast(seq_len)));
            ar.add(@as(c_int, @intCast(h_q)));
            ar.add(@as(c_int, @intCast(h_kv)));
            ar.add(scale);
            try cuda.launch.launch(e.tk.causal_gqa, .{ .grid = .{ .x = @intCast(seq_len), .y = h_q }, .block = .{ .x = head_dim } }, e.stream, &ar);
        } else {
            // Fast Tensor-Core BF16 causal GQA (Hq=64, Hkv=8, D=128): reuse gate_buf/up_buf/act_buf as scratch!
            const qh_p = e.gate_buf.ptr;
            const kh_p = qh_p + h_q * seq_len * head_dim * 2;
            const vh_p = kh_p + h_kv * seq_len * head_dim * 2;
            const sc_p = e.up_buf.ptr; // up_buf has s_pad*25600*2 bytes (~58 MiB at S=1030, holds 8*S*S*2 = 16 MiB!)
            const vt_p = e.act_buf.ptr;
            const g_rep = h_q / h_kv; // 8
            for ([_]struct { src: u64, dst: u64, nh: usize }{
                .{ .src = e.q_buf.ptr, .dst = qh_p, .nh = h_q },
                .{ .src = e.k_buf.ptr, .dst = kh_p, .nh = h_kv },
                .{ .src = e.v_buf.ptr, .dst = vh_p, .nh = h_kv },
            }) |tr| {
                var ta: cuda.Args = .{};
                ta.add(tr.src);
                ta.add(tr.dst);
                ta.add(@as(c_int, @intCast(seq_len)));
                ta.add(@as(c_int, @intCast(tr.nh)));
                ta.add(@as(c_int, @intCast(head_dim)));
                ta.add(@as(c_int, 0));
                try cuda.launch.launch(e.tk.transpose_shd, .{ .grid = .{ .x = @intCast(seq_len), .y = @intCast(tr.nh) }, .block = .{ .x = head_dim } }, e.stream, &ta);
            }
            const hd_b = seq_len * head_dim * 2;
            for (0..h_kv) |hkv_i| {
                const kp = kh_p + hkv_i * hd_b;
                const vp = vh_p + hkv_i * hd_b;
                // Transpose V[S, 128] -> VT[128, S] once per KV head!
                {
                    var ta: cuda.Args = .{};
                    ta.add(vp);
                    ta.add(vt_p);
                    ta.add(@as(c_int, @intCast(seq_len)));
                    ta.add(@as(c_int, @intCast(head_dim)));
                    try cuda.launch.launch(e.tk.transpose_2d, .{ .grid = .{ .x = @intCast((head_dim + 15) / 16), .y = @intCast((seq_len + 15) / 16) }, .block = .{ .x = 16, .y = 16 } }, e.stream, &ta);
                }
                // All 8 Q heads in this GQA group share K and V -> 1 GEMM of [8*S, 128] @ [S, 128]^T = [8*S, S]!
                const qp_grp = qh_p + hkv_i * g_rep * hd_b;
                try e.gemms.run(e.stream, qp_grp, kp, sc_p, g_rep * seq_len, seq_len, head_dim, .bf16);
                for (0..g_rep) |gi| {
                    var sa: cuda.Args = .{};
                    sa.add(sc_p + gi * seq_len * seq_len * 2);
                    sa.add(@as(c_int, @intCast(seq_len)));
                    sa.add(@as(c_int, @intCast(seq_len)));
                    sa.add(scale);
                    sa.add(@as(c_int, 1));
                    try cuda.launch.launch(e.tk.softmax_scale, .{ .grid = .{ .x = @intCast(seq_len) }, .block = .{ .x = 256 } }, e.stream, &sa);
                }
                try e.gemms.run(e.stream, sc_p, vt_p, qp_grp, g_rep * seq_len, head_dim, seq_len, .bf16);
            }
            {
                var ta: cuda.Args = .{};
                ta.add(qh_p);
                ta.add(e.attn_out.ptr);
                ta.add(@as(c_int, @intCast(seq_len)));
                ta.add(@as(c_int, @intCast(h_q)));
                ta.add(@as(c_int, @intCast(head_dim)));
                ta.add(@as(c_int, 1));
                try cuda.launch.launch(e.tk.transpose_shd, .{ .grid = .{ .x = @intCast(seq_len), .y = h_q }, .block = .{ .x = head_dim } }, e.stream, &ta);
            }
        }
        // 3. o_proj (+ AWQ pre_quant_scale if NVFP4) + residual add
        if (e.is_nvfp4) {
            try e.d.check(e.d.api.cuMemsetD32Async(amax0, 0, 1, e.stream.handle), "zero te o amax");
            var ar: cuda.Args = .{};
            for ([_]u64{ e.attn_out.ptr, b.o_pqs, e.scaled_buf.ptr, amax0 }) |p| ar.add(p);
            ar.add(@as(c_int, @intCast(seq_len)));
            ar.add(@as(c_int, @intCast(h_q * head_dim)));
            try cuda.launch.launch(e.tk.mul_scale_amax, .{ .grid = .{ .x = @intCast(seq_len) }, .block = .{ .x = 256 } }, e.stream, &ar);
            try e.runFp4Linear(e.scaled_buf.ptr, amax0, b.o_fp4.?, e.proj_buf.ptr, seq_len, s_pad);
        } else {
            try e.gemms.run(e.stream, e.attn_out.ptr, b.o_w, e.proj_buf.ptr, seq_len, hidden, h_q * head_dim, .bf16);
        }
        {
            const cnt = seq_len * hidden;
            var ar: cuda.Args = .{};
            ar.add(e.h_buf.ptr);
            ar.add(e.proj_buf.ptr);
            ar.add(@as(i64, @intCast(cnt)));
            try cuda.launch.launch(e.tk.add_bf16, .{ .grid = .{ .x = @intCast((cnt / 2 + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &ar);
        }
        // 4. post_attention_layernorm -> gate/up -> SwiGLU (+ AWQ down_pqs) -> down_proj + residual add
        if (e.is_nvfp4) try e.d.check(e.d.api.cuMemsetD32Async(amax0, 0, 1, e.stream.handle), "zero te mlp amax");
        {
            var ar: cuda.Args = .{};
            for ([_]u64{ e.h_buf.ptr, b.post_norm, e.xn_buf.ptr, amax0 }) |p| ar.add(p);
            ar.add(@as(c_int, @intCast(seq_len)));
            ar.add(@as(c_int, @intCast(hidden)));
            ar.add(eps);
            try cuda.launch.launch(e.tk.rmsnorm, .{ .grid = .{ .x = @intCast(seq_len) }, .block = .{ .x = 256 } }, e.stream, &ar);
        }
        if (e.is_nvfp4) {
            try e.runFp4Linear(e.xn_buf.ptr, amax0, b.gate_fp4.?, e.gate_buf.ptr, seq_len, s_pad);
            try e.runFp4Linear(e.xn_buf.ptr, amax0, b.up_fp4.?, e.up_buf.ptr, seq_len, s_pad);
            try e.d.check(e.d.api.cuMemsetD32Async(amax0, 0, 1, e.stream.handle), "zero te act amax");
        } else {
            try e.gemms.run(e.stream, e.xn_buf.ptr, b.gate_w, e.gate_buf.ptr, seq_len, intermediate, hidden, .bf16);
            try e.gemms.run(e.stream, e.xn_buf.ptr, b.up_w, e.up_buf.ptr, seq_len, intermediate, hidden, .bf16);
        }
        {
            var ar: cuda.Args = .{};
            for ([_]u64{ e.gate_buf.ptr, e.up_buf.ptr, b.down_pqs, e.act_buf.ptr, amax0 }) |p| ar.add(p);
            ar.add(@as(c_int, @intCast(seq_len)));
            ar.add(@as(c_int, @intCast(intermediate)));
            try cuda.launch.launch(e.tk.swiglu_sep, .{ .grid = .{ .x = @intCast(seq_len) }, .block = .{ .x = 256 } }, e.stream, &ar);
        }
        if (e.is_nvfp4) {
            try e.runFp4Linear(e.act_buf.ptr, amax0, b.down_fp4.?, e.proj_buf.ptr, seq_len, s_pad);
        } else {
            try e.gemms.run(e.stream, e.act_buf.ptr, b.down_w, e.proj_buf.ptr, seq_len, hidden, intermediate, .bf16);
        }
        {
            const cnt = seq_len * hidden;
            var ar: cuda.Args = .{};
            ar.add(e.h_buf.ptr);
            ar.add(e.proj_buf.ptr);
            ar.add(@as(i64, @intCast(cnt)));
            try cuda.launch.launch(e.tk.add_bf16, .{ .grid = .{ .x = @intCast((cnt / 2 + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &ar);
        }
        // 5. DeepStack injection at layers 0, 1, 2 for I2VA
        if (vis_out) |vo| {
            if (li < 3) {
                const cnt = vo.n_merged * hidden;
                var ar: cuda.Args = .{};
                ar.add(e.h_buf.ptr + vis_start * hidden * 2);
                ar.add(vo.deepstack[li].ptr);
                ar.add(@as(i64, @intCast(cnt)));
                try cuda.launch.launch(e.tk.add_bf16, .{ .grid = .{ .x = @intCast((cnt / 2 + 255) / 256) }, .block = .{ .x = 256 } }, e.stream, &ar);
            }
        }
    }

    const out = try a.alloc(u16, seq_len * hidden);
    try e.h_buf.downloadAsync(0, std.mem.sliceAsBytes(out), e.stream.handle);
    try e.stream.synchronize();
    return out;
}
