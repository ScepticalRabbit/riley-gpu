// --------------------------------------------------------------------------------------
// Riley GPU: Raster Configuration
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const buildconfig = @import("buildconfig.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const RasterConfig = struct {
    pub const default_output_name_format =
        "cam{camera}_frame{frame}_field{field}";

    render_mode: RenderMode = .offline,
    parallel: ParallelConfig = .auto,
    save_strategy: SaveStrategy = .memory,
    output_name_format: []const u8 = default_output_name_format,
    output: OutputConfig = .{},
    report_perf: ReportMode = .off,
    report_console: bool = false,
    validation: ValidateInput = .fast,
    advanced: AdvancedConfig = .{},
};

pub const ParallelConfig = union(enum) {
    auto,
    serial,
    threads: u16,
};

pub const OutputConfig = struct {
    disk_save_overlap: bool = false,
    save_frame_buff_count: usize = buildconfig.SaveFrameBuffCount,
};

pub const AdvancedConfig = struct {
    raster: RasterTuning = .{},
    distortion: DistortionTuning = .{},
    solver: SolverTuning = .{},
};

pub const RasterTuning = struct {
    tile_size_override: ?u16 = null,
    tile_size_min: u16 = 8,
    tile_size_max: u16 = 32,
    buffer_mode: BufferMode = .tile_local,
};

pub const DistortionTuning = struct {
    edge_spacing_px: F = 1.0,
};

pub const SolverTuning = struct {
    mode: SolverMode = .multiroot_fast,
};

pub const SolverMode = enum {
    singleroot,
    multiroot_fast,
    multiroot_robust,
};

pub const ValidateInput = enum(u32) {
    off = 0,
    fast = 1,
    full = 2,
};

pub const BufferMode = enum {
    tile_local,
    global_subpx_full,
    global_subpx_stripe,
};

pub const RenderMode = enum {
    in_order,
    offline,
};

pub const SaveStrategy = enum {
    disk,
    memory,
    both,
    none,
};

pub const ReportMode = enum {
    off,
    bench,
};
