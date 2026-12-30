// --------------------------------------------------------------------------------------
// Riley GPU: A HIP GPU Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildoptions = @import("buildoptions.zig");
const build_options = @import("build_options").values;

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const Precision = buildoptions.Precision;
pub const NewtonSolverMode = buildoptions.NewtonSolverMode;
pub const TolTuning = buildoptions.TolTuning;

pub const default_precision = switch (build_options.precision) {
    .f32 => f32,
    .f64 => f64,
};

pub const F = default_precision;
pub const Scal = F;
pub const Scalar = Scal;

pub const default_newton_solver_mode: NewtonSolverMode =
    @field(NewtonSolverMode, @tagName(build_options.newton_solver));
pub const default_tol_tuning: TolTuning =
    @field(TolTuning, @tagName(build_options.tol_tuning));

pub const ShaderPipeConfig = struct {
    max_stages: comptime_int = 8,
    max_registers: comptime_int = 16,
    max_ops: comptime_int = 64,
    max_stack: comptime_int = 16,
};

pub const EdgeTol = struct {
    tri_weight_inclusion: Scal = 1e-9,
};

pub const HullTol = struct {
    scal_inclusion: Scal = 1.0e-6,
    corner_midside_ang_lower_deg: Scal = 20.0,
    corner_midside_ang_upper_deg: Scal = 180.0,
};

pub const CullingTol = struct {
    behind_camera_z: Scal = 1e-3,
    projected_jacobian_abs: Scal = 1e-3,
    tri3_signed_area: Scal = 1e-6,
    projective_z_min: Scal = 1e-12,
};

pub const NormalTol = struct {
    normalise_magnitude: Scal = 1e-12,
};

pub const NewtonTol = struct {
    resid: Scal = 1e-8,
    norm_resid: Scal = 3e-11,
    stagnation_norm_resid: Scal = 1e-10,
    rel_det: Scal = 1e-12,
    para_dom: Scal = 1e-9,
    para_step_abs: Scal = 1e-12,
    para_step_rel: Scal = 1e-12,
    max_para_step: Scal = 0.5,
};

pub const DistortTol = struct {
    resid: Scal = 1e-12,
    delta: Scal = 1e-10,
    det: Scal = 1e-12,
    tilt_identity: Scal = 1e-12,
};

pub const NewtonSeedTol = struct {
    det: Scal = 1e-10,
    para_dom: Scal = 1e-5,
    resid_sq: Scal = 1e-4,
};

pub const GeometryTol = struct {
    depth_buff_inv_z_cmp: Scal = 1e-12,
};

pub const ImageTol = struct {
    auto_scale_range: Scal = 1e-9,
};

pub const Tol = struct {
    edge: EdgeTol = .{},
    hull: HullTol = .{},
    culling: CullingTol = .{},
    normals: NormalTol = .{},
    newton: NewtonTol = .{},
    distort: DistortTol = .{},
    newton_seed: NewtonSeedTol = .{},
    geometry: GeometryTol = .{},
    image: ImageTol = .{},
};

pub const tol_f64: Tol = .{};
pub const tol_f64_fast: Tol = .{
    .newton = .{ .norm_resid = 3e-10 },
    .distort = .{ .resid = 5e-11 },
};

pub const tol_f32: Tol = .{
    .edge = .{
        .tri_weight_inclusion = 1e-6,
    },
    .hull = .{
        .scal_inclusion = 1.0e-5,
        .corner_midside_ang_lower_deg = 20.0,
        .corner_midside_ang_upper_deg = 180.0,
    },
    .culling = .{
        .behind_camera_z = 1e-3,
        .projected_jacobian_abs = 1e-3,
        .tri3_signed_area = 1e-5,
        .projective_z_min = 1e-9,
    },
    .normals = .{
        .normalise_magnitude = 1e-8,
    },
    .newton = .{
        .resid = 1e-4,
        .norm_resid = 1.5e-5,
        .stagnation_norm_resid = 7.5e-5,
        .rel_det = 1e-6,
        .para_dom = 5e-5,
        .para_step_abs = 2e-6,
        .para_step_rel = 2e-6,
        .max_para_step = 0.5,
    },
    .distort = .{
        .resid = 1e-5,
        .delta = 1e-5,
        .det = 1e-7,
        .tilt_identity = 1e-12,
    },
    .newton_seed = .{
        .det = 1e-6,
        .para_dom = 5e-4,
        .resid_sq = 1e-2,
    },
    .geometry = .{
        .depth_buff_inv_z_cmp = 1e-8,
    },
    .image = .{
        .auto_scale_range = 1e-6,
    },
};

pub const BuildConfig = struct {
    shaderpipe: ShaderPipeConfig = .{},
    precision: type = F,
    newton_solver_mode: NewtonSolverMode = default_newton_solver_mode,
    tol_tuning: TolTuning = default_tol_tuning,
    max_nodal_fields: comptime_int = 8,
    max_image_channels: comptime_int = 8,
    raster_newton_iter_max: comptime_int = 10,
    multiroot_newton_iter_max: comptime_int = 24,
    multiroot_seed_contraction: F = 0.95,
    multiroot_dual_corner_contractions: [2]F = .{ 0.75, 0.99 },
    distort_newton_iter_max: comptime_int = 15,
    save_frame_buff_count: comptime_int = 3,
    tol: Tol = defaultTolForPrecision(F),
};

pub fn defaultTolForPrecision(comptime precision: type) Tol {
    return switch (precision) {
        f32 => tol_f32,
        f64 => switch (default_tol_tuning) {
            .accurate => tol_f64,
            .fast => tol_f64_fast,
        },
        else => @compileError("Only f32 and f64 precision are supported."),
    };
}

pub const config: BuildConfig = .{
    .precision = F,
    .newton_solver_mode = default_newton_solver_mode,
    .tol_tuning = default_tol_tuning,
    .tol = defaultTolForPrecision(F),
};

pub const SaveFrameBuffCount = config.save_frame_buff_count;
