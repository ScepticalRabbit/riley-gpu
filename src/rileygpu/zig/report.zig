// --------------------------------------------------------------------------------------
// Riley GPU: Performance Reporting & Timing Infrastructure
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const buildconfig = @import("buildconfig.zig");
const rasterconfig = @import("rasterconfig.zig");

const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const OffLog = struct {};

pub const GlobalSubpxStats = struct {
    mode: rasterconfig.BufferMode = .global_subpx_stripe,
    output_w_subpx: usize = 0,
    output_h_subpx: usize = 0,
    outer_halo_subpx: usize = 0,
    tile_core_subpx: usize = 0,
    tile_scratch_subpx: usize = 0,
    tile_grid_count: usize = 0,
    active_tile_count: usize = 0,
    overlap_refs_total: usize = 0,
    overlap_refs_max: usize = 0,
    stripe_core_subpx: usize = 0,
    stripe_count: usize = 0,
    final_stripe_core_subpx: usize = 0,
    stripe_storage_w_subpx: usize = 0,
    stripe_storage_h_subpx: usize = 0,
    stripe_storage_samples_cleared: u64 = 0,
};

pub const GlobalSubpxTimes = struct {
    buffer_setup: F = 0,
    tile_raster: F = 0,
    resolve: F = 0,
};

pub const GeomTimes = struct {
    coord_ops: u64 = 0,
    cull_ops: u64 = 0,
    prep_hulls_shaders: u64 = 0,
    remap_inds: u64 = 0,
};

pub const FrameTimes = struct {
    setup_frame_buff: F = 0,
    prepare_frame_context: F = 0,
    geometry_prep: F = 0,
    geom_coord_ops: F = 0,
    geom_cull_ops: F = 0,
    geom_prep_hulls_shaders: F = 0,
    geom_remap_inds: F = 0,
    tile_overlap: F = 0,
    raster_loop: F = 0,
    raster_workers_requested: u16 = 0,
    raster_workers_used: u16 = 0,
    resolve_workers_requested: u16 = 0,
    resolve_workers_used: u16 = 0,
    cam_invert: F = 0,
    elem_loop: F = 0,
    scratch_resolve: F = 0,
    global_subpx_times: GlobalSubpxTimes = .{},
    global_subpx_stats: ?GlobalSubpxStats = null,
    save_frame: F = 0,
    active_time: F = 0,
    latency_time: F = 0,
    gpu_setup_h2d_ns: F = 0,
    gpu_upload_ns: F = 0,
    gpu_geom_ns: F = 0,
    gpu_binning_ns: F = 0,
    gpu_raster_ns: F = 0,
    gpu_psf_ns: F = 0,
    gpu_download_ns: F = 0,
};

pub const EndToEndTimes = struct {
    subtess_time: F = 0,
    setup_time: F = 0,
    setup_h2d_time: F = 0,
    setup_other_time: F = 0,
    setup_frame_buff_time: F = 0,
    dispatch_time: F = 0,
    total_time: F = 0,
};

pub const CoherentStats = struct {
    candidate_children: u64 = 0,
    cache_eligible: u64 = 0,
    cache_attempts: u64 = 0,
    cache_successes: u64 = 0,
    cache_failures: u64 = 0,
    extrap_attempts: u64 = 0,
    extrap_successes: u64 = 0,
    center_attempts: u64 = 0,
    center_successes: u64 = 0,
    center_failures: u64 = 0,
    reuse_recoveries: u64 = 0,
    bank_fallbacks: u64 = 0,
    bank_fallback_successes: u64 = 0,
    bank_improved: u64 = 0,
    bank_recovered: u64 = 0,
    bank_numerical_ties: u64 = 0,
    cross_child: u64 = 0,
};

pub const BenchLog = struct {
    frame_times: FrameTimes = .{},
    total_nodes: usize = 0,
    total_elems: usize = 0,
    vis_elems: usize = 0,
    solver_calls: u64 = 0,
    total_solver_iters: u64 = 0,
    solver_diverged: u64 = 0,
    coherent: CoherentStats = .{},
    multiroot_admitted: u64 = 0,
    multiroot_attempts: u64 = 0,
    multiroot_lane_slots: u64 = 0,
    multiroot_early: [9]u64 = @splat(0),
    tess_checks: u64 = 0,
    tess_passes: u64 = 0,
    total_shaded_px: u64 = 0,
    total_depth_test: u64 = 0,
    depth_tests_fail: u64 = 0,
    max_tile_elems: usize = 0,
    cam_time_ns: F = 0,
    elem_time_ns: F = 0,
    resolve_time_ns: F = 0,
};

pub const FrameBenchCapture = struct {
    camera_idx: usize,
    frame_idx: usize,
    bench_log: BenchLog,
};

pub const FrameReportStorage = union(rasterconfig.ReportMode) {
    off: OffLog,
    bench: BenchLog,
};

// --------------------------------------------------------------------------------------
// Public Helpers
// --------------------------------------------------------------------------------------

pub inline fn timestamp(
    io: std.Io,
    mode: rasterconfig.ReportMode,
) std.Io.Clock.Timestamp {
    return if (mode == .bench)
        std.Io.Clock.Timestamp.now(io, .awake)
    else
        .{ .raw = .zero, .clock = .awake };
}

pub fn calcBenchCaptureIdx(
    cameras_num: usize,
    camera_idx: usize,
    frame_idx: usize,
) usize {
    return frame_idx * cameras_num + camera_idx;
}

pub fn rasterStageTime(frame_times: FrameTimes) F {
    if (frame_times.global_subpx_stats != null) {
        return frame_times.tile_overlap +
            frame_times.global_subpx_times.buffer_setup +
            frame_times.global_subpx_times.tile_raster +
            frame_times.global_subpx_times.resolve;
    }
    return frame_times.raster_loop;
}

pub fn printFrameReport(
    io: std.Io,
    camera: *const luca.cameraprojops.CameraPrepared,
    camera_idx: usize,
    frame_idx: usize,
    bench_log: *const BenchLog,
    out_dir_path: ?[]const u8,
) !void {
    var buff: [1024]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &buff);
    const writer = &stdout_writer.interface;
    const stats_break: [80]u8 = @splat('=');
    const section_break: [80]u8 = @splat('-');
    const conv: F = 1.0 / 1.0e6;
    const ft = bench_log.frame_times;

    try writer.print("{s}\nRILEY GPU FRAME REPORT: Frame {d}, Camera {d}\n{s}\n", .{
        stats_break,
        frame_idx,
        camera_idx,
        stats_break,
    });
    try writer.print("Image Size                   = {d} x {d} px (SSAA {d}x{d})\n", .{
        camera.pixels_num[0],
        camera.pixels_num[1],
        camera.sub_sample,
        camera.sub_sample,
    });
    try writer.print("Nodes / Elems                = {d} / {d}\n", .{
        bench_log.total_nodes,
        bench_log.total_elems,
    });
    try writer.print("{s}\nGPU / WALL-CLOCK TIMINGS\n", .{section_break});
    try writer.print(
        "GPU Setup H2D                = {d:.3} ms\n",
        .{ft.gpu_setup_h2d_ns * conv},
    );
    try writer.print("GPU Upload                   = {d:.3} ms\n", .{ft.gpu_upload_ns * conv});
    try writer.print("GPU Geometry & Hulls         = {d:.3} ms\n", .{ft.gpu_geom_ns * conv});
    try writer.print(
        "GPU Tile Binning             = {d:.3} ms\n",
        .{ft.gpu_binning_ns * conv},
    );
    try writer.print("GPU Raster                   = {d:.3} ms\n", .{ft.gpu_raster_ns * conv});
    try writer.print("GPU PSF Resolve              = {d:.3} ms\n", .{ft.gpu_psf_ns * conv});
    try writer.print(
        "GPU Download                 = {d:.3} ms\n",
        .{ft.gpu_download_ns * conv},
    );
    try writer.print("Save Frame                   = {d:.3} ms\n", .{ft.save_frame * conv});
    try writer.print("Active Frame                 = {d:.3} ms\n", .{ft.active_time * conv});
    try writer.print("{s}\n", .{section_break});
    if (out_dir_path) |path| {
        try writer.print("Output Frame Path            = {s}\n", .{path});
    } else {
        try writer.print("Output Frame Path            = not written (memory output)\n", .{});
    }
    try writer.print("{s}\n", .{stats_break});
    try writer.flush();
}

pub fn printRenderSummary(
    io: std.Io,
    cameras: []const luca.cameraprojops.CameraPrepared,
    config: rasterconfig.RasterConfig,
    num_time: usize,
    report_mode: rasterconfig.ReportMode,
    end_to_end_times: EndToEndTimes,
    bench_capture: ?[]const FrameBenchCapture,
) !void {
    if (!config.report_console) {
        return;
    }
    if (report_mode == .off) {
        var brief_buff: [256]u8 = undefined;
        var brief_writer = std.Io.File.stdout().writer(io, &brief_buff);
        try brief_writer.interface.print(
            "Riley GPU render complete: {d} camera(s), {d} frame(s).\n",
            .{ cameras.len, num_time },
        );
        try brief_writer.interface.flush();
        return;
    }

    var total_pixels: usize = 0;
    for (cameras) |camera| {
        total_pixels += @as(usize, camera.pixels_num[0]) * @as(usize, camera.pixels_num[1]);
    }
    total_pixels *= num_time;

    const total_frames = cameras.len * num_time;
    const total_render_ms = end_to_end_times.total_time / 1e6;
    const total_render_sec = end_to_end_times.total_time / 1e9;
    const setup_ms = end_to_end_times.setup_time / 1e6;
    const dispatch_ms = end_to_end_times.dispatch_time / 1e6;
    const avg_frame_ms = total_render_ms / @as(F, @floatFromInt(total_frames));
    const avg_frame_mpx_sec = if (total_render_sec > 0)
        @as(F, @floatFromInt(total_pixels)) / (total_render_sec * 1e6)
    else
        0.0;

    var total_raster_ns: F = 0.0;
    if (bench_capture) |capture| {
        for (capture) |frame_capture| {
            total_raster_ns += rasterStageTime(frame_capture.bench_log.frame_times);
        }
    }
    const total_raster_sec = total_raster_ns / 1e9;
    const avg_raster_mpx_sec = if (total_raster_sec > 0)
        @as(F, @floatFromInt(total_pixels)) / (total_raster_sec * 1e6)
    else
        0.0;

    var buff: [1024]u8 = undefined;
    var stdout_writer = std.Io.File.stdout().writer(io, &buff);
    const writer = &stdout_writer.interface;
    const print_break: [80]u8 = @splat('=');

    try writer.print("{s}\nRILEY GPU RASTER RENDER SUMMARY\n{s}\n", .{
        print_break,
        print_break,
    });
    try writer.print("Buffer Mode             = {s}\n", .{
        @tagName(config.advanced.raster.buffer_mode),
    });
    try writer.print("Setup Time              = {d:.3} ms\n", .{setup_ms});
    if (end_to_end_times.subtess_time > 0) {
        const subtess_ms = end_to_end_times.subtess_time / 1e6;
        try writer.print("  Sub-tessellation Time = {d:.3} ms\n", .{subtess_ms});
    }
    try writer.print("Dispatch Time           = {d:.3} ms\n", .{dispatch_ms});
    try writer.print("Total Render Time       = {d:.3} ms\n", .{total_render_ms});
    try writer.print("Avg. Frame Time         = {d:.3} ms\n", .{avg_frame_ms});
    if (bench_capture != null) {
        try writer.print("Avg. Raster Throughput  = {d:.3} MPx/s\n", .{avg_raster_mpx_sec});
    }
    try writer.print("Avg. Frame Throughput   = {d:.3} MPx/s\n", .{avg_frame_mpx_sec});
    try writer.print("{s}\n", .{print_break});
    try writer.flush();
}
