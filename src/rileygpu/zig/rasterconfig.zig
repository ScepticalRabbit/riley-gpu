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
    threading: ?AdvancedThreading = null,
};

pub const AdvancedThreading = struct {
    render_group_count: ?u16 = null,
    frame_batch_size_per_group: u16 = 1,
    max_geom_jobs_in_flight_per_group: u16 = 1,
    max_geom_workers_per_job: u16 = 1,
    geom_scheduling_mode: GeometrySchedulingMode = .auto,
    max_raster_workers_per_job: u16 = 1,
};

pub const RasterTuning = struct {
    tile_size_override: ?u16 = null,
    tile_size_min: u16 = 1,
    tile_size_max: u16 = 256,
    buffer_mode: BufferMode = .global_subpx_stripe,
    global_subpx_tile_size_override: ?u16 = null,
    global_subpx_tile_size_min: u16 = 64,
    global_subpx_tile_size_max: u16 = 1024,
    global_subpx_stripe_size_override: ?u16 = null,
    global_subpx_stripe_size_min: u16 = 256,
    global_subpx_stripe_size_max: u16 = 4096,
    raster_halo_px_override: ?u16 = null,
    gpu_cu_count: ?u16 = null,
};

pub const DistortionTuning = struct {
    edge_spacing_px: F = 1.0,
};

pub const SolverTuning = struct {
    mode: SolverMode = .multiroot_fast,
    oneroot: SolverTuningOneRoot = .{},
    multiroot: SolverTuningMultiroot = .{},
};

pub const SolverTuningOneRoot = struct {
    hull: SingleRootHullConfig = .{},
    edge_fun_mode: EdgeFunMode = .on_the_fly,
    newton_seed_mode: NewtonSeedMode = .centroid,
};

pub const SolverTuningMultiroot = struct {
    patch_certificate: MultirootPatchCertificate = .bernstein_solzhu,
    edge_fun_mode: EdgeFunMode = .pre_calc,
};

pub const NewtonProgress = struct {
    guaranteed_iters: u8 = 16,
    checkpoint_window: u8 = 8,
    min_improvement: F = 0.25,
};

pub fn multirootProgressRule(mode: SolverMode) ?NewtonProgress {
    if (buildconfig.F != f64 or
        buildconfig.config.newton_solver_mode != .fast)
    {
        return null;
    }
    return if (mode == .multiroot_robust) .{} else null;
}

pub const MultirootPatchCertificate = enum {
    bernstein,
    bernstein_solzhu,
};

pub const EdgeFunMode = enum {
    on_the_fly,
    pre_calc,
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

pub const GeometrySchedulingMode = enum {
    spread,
    pack,
    auto,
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

pub const SingleRootHullMode = enum {
    off,
    on_binning_only,
    on_binning_and_pre_newton,
};

pub const AdaptiveHullFallback = enum {
    none,
    convex,
};

pub const SingleRootHullConfig = struct {
    mode: SingleRootHullMode = .on_binning_and_pre_newton,
    fallback: AdaptiveHullFallback = .none,
    nodal_bbox_padding_fraction: F = 0.15,
};

pub const NewtonSeedMode = enum {
    centroid,
    hull,
};
