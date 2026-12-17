//! Standalone CUDA tools for MiniMax-H3 Video + Audio (tf-h3-video).
const std = @import("std");

pub fn install(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: ?bool, cuda: *std.Build.Module, core: *std.Build.Module) void {
    const tokenizer = core.import_table.get("tokenizer").?;
    const h3v = b.createModule(.{
        .root_source_file = b.path("zig/src/families/h3_video/cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tokenizer },
        },
    });
    const exe_mod = b.createModule(.{
        .root_source_file = b.path("zig/tests/h3_video_cuda.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .imports = &.{
            .{ .name = "cuda", .module = cuda },
            .{ .name = "core", .module = core },
            .{ .name = "tokenizer", .module = tokenizer },
            .{ .name = "h3_video", .module = h3v },
        },
    });
    const exe = b.addExecutable(.{ .name = "tf-h3-video", .root_module = exe_mod });
    const inst = b.addInstallArtifact(exe, .{});
    b.getInstallStep().dependOn(&inst.step);
    b.step("h3-video-cuda", "Build tf-h3-video native CUDA MiniMax-H3 Video + Audio tool").dependOn(&inst.step);
}
