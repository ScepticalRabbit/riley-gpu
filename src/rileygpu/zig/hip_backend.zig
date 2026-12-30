// --------------------------------------------------------------------------------------
// Riley GPU: HIP Backend Zig Wrapper
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const hip_c = @import("riley_hip_c");
const buildconfig = @import("buildconfig.zig");
const rasterconfig = @import("rasterconfig.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const HipError = error{
    HipRuntimeError,
    HipInvalidArgument,
    HipUnsupportedConfig,
    OutOfMemory,
};

pub const ShaderSourceGpuDesc = struct {
    shader_kind: u32 = hip_c.RILEY_HIP_SHADER_CONSTANT,
    coord_mode: u32 = hip_c.RILEY_HIP_COORD_PARA,
    shader_channels: u32 = 1,
    uv_mode: u32 = 0,
    tex_rows: u32 = 0,
    tex_cols: u32 = 0,
    tex_chans: u32 = 0,
    tex_samp: u32 = 0,
    tex_dtype: u32 = hip_c.RILEY_HIP_TEX_DTYPE_FLOAT,
    shader_field: ?[]const F = null,
    uv_coords: ?[]const F = null,
    tex_data: ?[]const u8 = null,
    shader_const_val: F = 0.0,
    shader_linear_coeffs: [3]F = .{ 0.0, 0.0, 0.0 },
    shader_extra_params: [18]F = @splat(0.0),
    shader_coord_scale: [2]F = .{ 1.0, 1.0 },
    shader_coord_offset: [2]F = .{ 0.0, 0.0 },
    shader_scale_mul: F = 1.0,
    shader_scale_add: F = 0.0,
    shader_output_gain: F = 1.0,
    shader_output_offset: F = 0.0,
};

pub const PipeStageGpuDesc = struct {
    stage_kind: u32 = 0,
    src_reg_kind: u32 = 0,
    src_reg_idx: u32 = 0,
    src2_reg_kind: u32 = 0,
    src2_reg_idx: u32 = 0,
    alpha_reg_kind: u32 = 0,
    alpha_reg_idx: u32 = 0,
    dst_reg_kind: u32 = 0,
    dst_reg_idx: u32 = 0,
    source_idx: u32 = 0,
    lut_idx: u32 = 0,
    flags: u32 = 0,
    p0: F = 0.0,
    p1: F = 0.0,
    p2: F = 0.0,
    p3: F = 0.0,
};

pub const LutGpuDesc = struct {
    first: F = 0.0,
    step: F = 1.0,
    values: []const F = &.{},
};

pub const ResolverOpGpuDesc = struct {
    op_kind: u32 = 0,
    reg_kind: u32 = 0,
    reg_idx: u32 = 0,
    p0: F = 0.0,
    p1: F = 0.0,
};

pub const ShaderPipeGpuDesc = struct {
    stages: []const PipeStageGpuDesc = &.{},
    sources: []const ShaderSourceGpuDesc = &.{},
    luts: []const LutGpuDesc = &.{},
    constants: []const F = &.{},
    resolver_kind: u32 = hip_c.RILEY_HIP_RESOLVER_IDENTITY,
    res_regs_num: u32 = 0,
    res_aux_reg_kind: u32 = 0,
    res_aux_reg_idx: u32 = 0,
    res_lut_idx: u32 = 0,
    res_reg_kinds: [hip_c.RILEY_HIP_PIPE_MAX_REGS]u32 = @splat(0),
    res_reg_idxs: [hip_c.RILEY_HIP_PIPE_MAX_REGS]u32 = @splat(0),
    res_weights: [hip_c.RILEY_HIP_PIPE_MAX_REGS]F = @splat(0.0),
    res_p0: F = 0.0,
    res_p1: F = 0.0,
    expr_ops: []const ResolverOpGpuDesc = &.{},
    expr_consts: []const F = &.{},
};

pub const MeshGpuDesc = struct {
    mesh_type: u32,
    nodes_num: u32,
    elems_num: u32,
    nodes_per_elem: u32,
    shader_kind: u32,
    coord_mode: u32,
    shader_channels: u32,
    normal_mode: u32 = 0,
    uv_mode: u32 = 0,
    tex_rows: u32 = 0,
    tex_cols: u32 = 0,
    tex_chans: u32 = 0,
    tex_samp: u32 = 0,
    tex_dtype: u32 = hip_c.RILEY_HIP_TEX_DTYPE_FLOAT,
    normal_groups_num: u32 = 0,
    coords_xyz: []const F,
    disp_frame_xyz: ?[]const F,
    connect: []const u32,
    normal_groups: ?[]const u32 = null,
    shader_field: ?[]const F,
    uv_coords: ?[]const F = null,
    normals_xyz: ?[]const F = null,
    tex_data: ?[]const u8 = null,
    shader_const_val: F,
    shader_linear_coeffs: [3]F,
    shader_extra_params: [18]F = @splat(0.0),
    shader_coord_scale: [2]F,
    shader_coord_offset: [2]F,
    shader_scale_mul: F,
    shader_scale_add: F,
    shader_output_gain: F,
    shader_output_offset: F,
    shader_pipe: ?*const ShaderPipeGpuDesc = null,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub const FrameTimingGpu = struct {
    upload_ns: f64 = 0.0,
    geom_ns: f64 = 0.0,
    binning_ns: f64 = 0.0,
    raster_ns: f64 = 0.0,
    psf_ns: f64 = 0.0,
    download_ns: f64 = 0.0,
};

pub const GpuScene = struct {
    handle: *hip_c.RileyHipSceneHandle,
    setup_h2d_ns: f64 = 0.0,

    pub fn init(
        scratch_alloc: std.mem.Allocator,
        meshes: []const MeshGpuDesc,
    ) HipError!GpuScene {
        var handle_opt: ?*hip_c.RileyHipSceneHandle = null;
        var setup_h2d_ns: f64 = 0.0;
        if (F == f64) {
            const c_meshes = scratch_alloc.alloc(hip_c.RileyHipMeshF64, meshes.len) catch {
                return error.OutOfMemory;
            };
            defer scratch_alloc.free(c_meshes);
            for (meshes, 0..) |mesh_desc, mm| {
                c_meshes[mm] = try toCMesh(
                    f64,
                    hip_c.RileyHipMeshF64,
                    scratch_alloc,
                    mesh_desc,
                );
            }
            try checkStatus(hip_c.riley_hip_scene_create_f64(
                c_meshes.ptr,
                c_meshes.len,
                &handle_opt,
                &setup_h2d_ns,
            ));
        } else if (F == f32) {
            const c_meshes = scratch_alloc.alloc(hip_c.RileyHipMeshF32, meshes.len) catch {
                return error.OutOfMemory;
            };
            defer scratch_alloc.free(c_meshes);
            for (meshes, 0..) |mesh_desc, mm| {
                c_meshes[mm] = try toCMesh(
                    f32,
                    hip_c.RileyHipMeshF32,
                    scratch_alloc,
                    mesh_desc,
                );
            }
            try checkStatus(hip_c.riley_hip_scene_create_f32(
                c_meshes.ptr,
                c_meshes.len,
                &handle_opt,
                &setup_h2d_ns,
            ));
        } else {
            @compileError("Unsupported Riley GPU floating-point type.");
        }
        return .{
            .handle = handle_opt orelse return error.HipRuntimeError,
            .setup_h2d_ns = setup_h2d_ns,
        };
    }

    pub fn deinit(self: *GpuScene) void {
        if (F == f64) {
            hip_c.riley_hip_scene_destroy_f64(self.handle);
        } else if (F == f32) {
            hip_c.riley_hip_scene_destroy_f32(self.handle);
        }
    }

    pub fn rasterFrame(
        self: *GpuScene,
        scratch_alloc: std.mem.Allocator,
        camera: *const luca.cameraprojops.CameraPrepared,
        config: rasterconfig.RasterConfig,
        active_mesh_indices: []const u32,
        meshes: []const MeshGpuDesc,
        image_out: []F,
        timing_out: ?*FrameTimingGpu,
    ) HipError!void {
        const out_chans: usize = @intCast(camera.render_format.channels());
        const expected_px =
            out_chans * @as(usize, camera.pixels_num[0]) * @as(usize, camera.pixels_num[1]);
        if (image_out.len != expected_px) {
            return error.HipInvalidArgument;
        }

        var c_timing: hip_c.RileyHipFrameTiming = std.mem.zeroes(hip_c.RileyHipFrameTiming);
        const c_timing_ptr: ?*hip_c.RileyHipFrameTiming =
            if (timing_out != null) &c_timing else null;

        if (F == f64) {
            const c_cam = toCCamera(f64, hip_c.RileyHipCameraF64, camera, config);
            const c_meshes = scratch_alloc.alloc(hip_c.RileyHipMeshF64, meshes.len) catch {
                return error.OutOfMemory;
            };
            defer scratch_alloc.free(c_meshes);
            for (meshes, 0..) |mesh_desc, mm| {
                c_meshes[mm] = try toCMesh(
                    f64,
                    hip_c.RileyHipMeshF64,
                    scratch_alloc,
                    mesh_desc,
                );
            }
            const status = hip_c.riley_hip_scene_raster_frame_f64(
                self.handle,
                &c_cam,
                active_mesh_indices.ptr,
                c_meshes.ptr,
                c_meshes.len,
                image_out.ptr,
                c_timing_ptr,
            );
            try checkStatus(status);
        } else if (F == f32) {
            const c_cam = toCCamera(f32, hip_c.RileyHipCameraF32, camera, config);
            const c_meshes = scratch_alloc.alloc(hip_c.RileyHipMeshF32, meshes.len) catch {
                return error.OutOfMemory;
            };
            defer scratch_alloc.free(c_meshes);
            for (meshes, 0..) |mesh_desc, mm| {
                c_meshes[mm] = try toCMesh(
                    f32,
                    hip_c.RileyHipMeshF32,
                    scratch_alloc,
                    mesh_desc,
                );
            }
            const status = hip_c.riley_hip_scene_raster_frame_f32(
                self.handle,
                &c_cam,
                active_mesh_indices.ptr,
                c_meshes.ptr,
                c_meshes.len,
                image_out.ptr,
                c_timing_ptr,
            );
            try checkStatus(status);
        } else {
            @compileError("Unsupported Riley GPU floating-point type.");
        }

        if (timing_out) |dst| {
            dst.* = .{
                .upload_ns = c_timing.upload_ns,
                .geom_ns = c_timing.geom_ns,
                .binning_ns = c_timing.binning_ns,
                .raster_ns = c_timing.raster_ns,
                .psf_ns = c_timing.psf_ns,
                .download_ns = c_timing.download_ns,
            };
        }
    }
};

pub fn checkStatus(status: c_int) HipError!void {
    return switch (status) {
        hip_c.RILEY_HIP_OK => {},
        hip_c.RILEY_HIP_ERR_RUNTIME => error.HipRuntimeError,
        hip_c.RILEY_HIP_ERR_INVALID_ARG => error.HipInvalidArgument,
        hip_c.RILEY_HIP_ERR_UNSUPPORTED => error.HipUnsupportedConfig,
        hip_c.RILEY_HIP_ERR_OOM => error.OutOfMemory,
        else => error.HipRuntimeError,
    };
}

pub fn smokeAdd(
    comptime T: type,
    lhs: []const T,
    rhs: []const T,
    out: []T,
) HipError!void {
    if (lhs.len != rhs.len or lhs.len != out.len) {
        return error.HipInvalidArgument;
    }
    const status = switch (T) {
        f64 => hip_c.riley_hip_smoke_add_f64(lhs.ptr, rhs.ptr, out.ptr, lhs.len),
        f32 => hip_c.riley_hip_smoke_add_f32(lhs.ptr, rhs.ptr, out.ptr, lhs.len),
        else => @compileError("Unsupported Riley GPU floating-point type."),
    };
    try checkStatus(status);
}

pub fn rasterFrame(
    outer_alloc: std.mem.Allocator,
    camera: *const luca.cameraprojops.CameraPrepared,
    config: rasterconfig.RasterConfig,
    meshes: []const MeshGpuDesc,
    image_out: []F,
) HipError!void {
    const out_chans: usize = @intCast(camera.render_format.channels());
    const expected_px =
        out_chans * @as(usize, camera.pixels_num[0]) * @as(usize, camera.pixels_num[1]);
    if (image_out.len != expected_px) {
        return error.HipInvalidArgument;
    }

    if (F == f64) {
        const c_cam = toCCamera(f64, hip_c.RileyHipCameraF64, camera, config);
        const c_meshes = outer_alloc.alloc(hip_c.RileyHipMeshF64, meshes.len) catch {
            return error.OutOfMemory;
        };
        defer outer_alloc.free(c_meshes);

        for (meshes, 0..) |mesh_desc, mm| {
            c_meshes[mm] = try toCMesh(f64, hip_c.RileyHipMeshF64, outer_alloc, mesh_desc);
        }
        const status = hip_c.riley_hip_raster_frame_f64(
            &c_cam,
            c_meshes.ptr,
            c_meshes.len,
            image_out.ptr,
        );
        try checkStatus(status);
    } else if (F == f32) {
        const c_cam = toCCamera(f32, hip_c.RileyHipCameraF32, camera, config);
        const c_meshes = outer_alloc.alloc(hip_c.RileyHipMeshF32, meshes.len) catch {
            return error.OutOfMemory;
        };
        defer outer_alloc.free(c_meshes);

        for (meshes, 0..) |mesh_desc, mm| {
            c_meshes[mm] = try toCMesh(f32, hip_c.RileyHipMeshF32, outer_alloc, mesh_desc);
        }
        const status = hip_c.riley_hip_raster_frame_f32(
            &c_cam,
            c_meshes.ptr,
            c_meshes.len,
            image_out.ptr,
        );
        try checkStatus(status);
    } else {
        @compileError("Unsupported Riley GPU floating-point type.");
    }
}

// --------------------------------------------------------------------------------------
// Internal Marshalling Helpers
// --------------------------------------------------------------------------------------

fn toCCamera(
    comptime T: type,
    comptime CCamT: type,
    camera: *const luca.cameraprojops.CameraPrepared,
    config: rasterconfig.RasterConfig,
) CCamT {
    var mat_arr: [16]T = undefined;
    for (0..4) |rr| {
        for (0..4) |cc| {
            mat_arr[rr * 4 + cc] = @floatCast(camera.world_to_cam_mat.get(rr, cc));
        }
    }
    const focal_px = camera.calcFocalPx();

    const tile_size: u32 = if (config.advanced.raster.tile_size_override) |ts|
        @intCast(ts)
    else
        16;
    const solver_mode: u32 = switch (config.advanced.solver.mode) {
        .singleroot => hip_c.RILEY_HIP_SOLVER_SINGLEROOT,
        .multiroot_fast => hip_c.RILEY_HIP_SOLVER_MULTIROOT_FAST,
        .multiroot_robust => hip_c.RILEY_HIP_SOLVER_MULTIROOT_ROBUST,
    };
    const halo_px: u32 = if (config.advanced.raster.raster_halo_px_override) |halo_ov|
        @intCast(halo_ov)
    else
        @intCast(camera.prep_psf.halo_px);

    var out: CCamT = std.mem.zeroes(CCamT);
    out.pixels_num_x = camera.pixels_num[0];
    out.pixels_num_y = camera.pixels_num[1];
    out.sub_sample = camera.sub_sample;
    out.tile_size = tile_size;
    out.gpu_cu_count = if (config.advanced.raster.gpu_cu_count) |cu|
        @intCast(cu)
    else
        0;
    out.solver_mode = solver_mode;
    out.hull_mode = switch (config.advanced.solver.oneroot.hull.mode) {
        .off => hip_c.RILEY_HIP_HULL_OFF,
        .on_binning_only => hip_c.RILEY_HIP_HULL_BINNING_ONLY,
        .on_binning_and_pre_newton => hip_c.RILEY_HIP_HULL_BIN_AND_PRE_NEWTON,
    };
    out.hull_fallback = switch (config.advanced.solver.oneroot.hull.fallback) {
        .none => hip_c.RILEY_HIP_HULL_FALLBACK_NONE,
        .convex => hip_c.RILEY_HIP_HULL_FALLBACK_CONVEX,
    };
    out.oneroot_edge_fun_mode = switch (config.advanced.solver.oneroot.edge_fun_mode) {
        .on_the_fly => hip_c.RILEY_HIP_EDGE_ON_THE_FLY,
        .pre_calc => hip_c.RILEY_HIP_EDGE_PRE_CALC,
    };
    out.oneroot_seed_mode = switch (config.advanced.solver.oneroot.newton_seed_mode) {
        .centroid => hip_c.RILEY_HIP_SEED_CENTROID,
        .hull => hip_c.RILEY_HIP_SEED_HULL,
    };
    out.multiroot_patch_cert = switch (config.advanced.solver.multiroot.patch_certificate) {
        .bernstein => hip_c.RILEY_HIP_PATCH_CERT_BERNSTEIN,
        .bernstein_solzhu => hip_c.RILEY_HIP_PATCH_CERT_SOLZHU,
    };
    out.multiroot_edge_fun_mode = switch (config.advanced.solver.multiroot.edge_fun_mode) {
        .on_the_fly => hip_c.RILEY_HIP_EDGE_ON_THE_FLY,
        .pre_calc => hip_c.RILEY_HIP_EDGE_PRE_CALC,
    };
    out.buffer_mode = switch (config.advanced.raster.buffer_mode) {
        .tile_local => hip_c.RILEY_HIP_BUFFER_TILE_LOCAL,
        .global_subpx_full => hip_c.RILEY_HIP_BUFFER_GLOBAL_SUBPX_FULL,
        .global_subpx_stripe => hip_c.RILEY_HIP_BUFFER_GLOBAL_SUBPX_STRIPE,
    };
    out.stripe_size_override =
        if (config.advanced.raster.global_subpx_stripe_size_override) |s|
            @intCast(s)
        else
            0;
    out.stripe_size_min = @intCast(config.advanced.raster.global_subpx_stripe_size_min);
    out.stripe_size_max = @intCast(config.advanced.raster.global_subpx_stripe_size_max);
    out.out_channels = @intCast(camera.render_format.channels());
    out.psf_mode = switch (camera.prep_psf.mode) {
        .identity_fast => hip_c.RILEY_HIP_PSF_NONE,
        .separable => hip_c.RILEY_HIP_PSF_SEPARABLE,
        .nonseparable => hip_c.RILEY_HIP_PSF_NONSEPARABLE,
    };
    out.psf_halo_px = halo_px;
    out.psf_radius_x_subpx = @intCast(camera.prep_psf.radius_x_subpx);
    out.psf_radius_y_subpx = @intCast(camera.prep_psf.radius_y_subpx);
    out.psf_weights_x_len = @intCast(camera.prep_psf.weights_x.len);
    out.psf_weights_y_len = @intCast(camera.prep_psf.weights_y.len);
    out.psf_weights_2d_len = @intCast(camera.prep_psf.weights_2d.len);
    out.psf_weights_x = if (camera.prep_psf.weights_x.len > 0)
        camera.prep_psf.weights_x.ptr
    else
        null;
    out.psf_weights_y = if (camera.prep_psf.weights_y.len > 0)
        camera.prep_psf.weights_y.ptr
    else
        null;
    out.psf_weights_2d = if (camera.prep_psf.weights_2d.len > 0)
        camera.prep_psf.weights_2d.ptr
    else
        null;
    out.focal_px_x = @floatCast(focal_px.fx);
    out.focal_px_y = @floatCast(focal_px.fy);
    out.image_dist = @floatCast(camera.image_dist);
    out.image_dims_x = @floatCast(camera.image_dims[0]);
    out.image_dims_y = @floatCast(camera.image_dims[1]);
    out.principal_point_x = @floatCast(camera.principal_point_px[0]);
    out.principal_point_y = @floatCast(camera.principal_point_px[1]);
    out.background_value = @floatCast(camera.background_value);
    out.distort_edge_spacing_px = @floatCast(config.advanced.distortion.edge_spacing_px);
    out.nodal_bbox_padding_fraction = @floatCast(
        config.advanced.solver.oneroot.hull.nodal_bbox_padding_fraction,
    );
    if (camera.ideal_sensor_bounds) |sb| {
        out.has_ideal_sensor_bounds = 1;
        out.ideal_sensor_x_min = @floatCast(sb.x_min);
        out.ideal_sensor_x_max = @floatCast(sb.x_max);
        out.ideal_sensor_y_min = @floatCast(sb.y_min);
        out.ideal_sensor_y_max = @floatCast(sb.y_max);
    }
    out.world_to_cam_mat = mat_arr;

    switch (camera.distort) {
        .none => {
            out.distort_type = hip_c.RILEY_HIP_DISTORT_NONE;
        },
        .brown_con => |bc| {
            out.distort_type = hip_c.RILEY_HIP_DISTORT_BROWN_CON;
            out.distort_k[0] = @floatCast(bc.k1);
            out.distort_k[1] = @floatCast(bc.k2);
            out.distort_k[2] = @floatCast(bc.k3);
            out.distort_p[0] = @floatCast(bc.p1);
            out.distort_p[1] = @floatCast(bc.p2);
        },
        .brown_con_ext => |bce| {
            out.distort_type = hip_c.RILEY_HIP_DISTORT_BROWN_CON_EXT;
            fillBrownExt(CCamT, bce, &out);
        },
        .poly => |pm| {
            out.distort_type = hip_c.RILEY_HIP_DISTORT_POLY;
            fillPoly(CCamT, pm, &out);
        },
        .brown_con_poly => |bcp| {
            out.distort_type = hip_c.RILEY_HIP_DISTORT_BROWN_CON_POLY;
            out.distort_k[0] = @floatCast(bcp.brown_con.k1);
            out.distort_k[1] = @floatCast(bcp.brown_con.k2);
            out.distort_k[2] = @floatCast(bcp.brown_con.k3);
            out.distort_p[0] = @floatCast(bcp.brown_con.p1);
            out.distort_p[1] = @floatCast(bcp.brown_con.p2);
            fillPoly(CCamT, bcp.poly, &out);
        },
        .brown_con_ext_poly => |bcep| {
            out.distort_type = hip_c.RILEY_HIP_DISTORT_BROWN_CON_EXT_POLY;
            fillBrownExt(CCamT, bcep.brown_con_ext, &out);
            fillPoly(CCamT, bcep.poly, &out);
        },
    }

    return out;
}

fn fillBrownExt(
    comptime CCamT: type,
    bce: luca.cameramodels.BrownConExt,
    out: *CCamT,
) void {
    out.distort_k[0] = @floatCast(bce.params.k1);
    out.distort_k[1] = @floatCast(bce.params.k2);
    out.distort_k[2] = @floatCast(bce.params.k3);
    out.distort_k[3] = @floatCast(bce.params.k4);
    out.distort_k[4] = @floatCast(bce.params.k5);
    out.distort_k[5] = @floatCast(bce.params.k6);
    out.distort_p[0] = @floatCast(bce.params.p1);
    out.distort_p[1] = @floatCast(bce.params.p2);
    out.distort_s[0] = @floatCast(bce.params.s1);
    out.distort_s[1] = @floatCast(bce.params.s2);
    out.distort_s[2] = @floatCast(bce.params.s3);
    out.distort_s[3] = @floatCast(bce.params.s4);
    if (bce.tilt) |tilt_proj| {
        out.distort_has_tilt = 1;
        for (0..3) |rr| {
            for (0..3) |cc| {
                out.distort_tilt_ford[rr * 3 + cc] =
                    @floatCast(tilt_proj.ford_matrix.get(rr, cc));
                out.distort_tilt_inv[rr * 3 + cc] =
                    @floatCast(tilt_proj.inv_matrix.get(rr, cc));
            }
        }
    }
}

fn fillPoly(
    comptime CCamT: type,
    poly: luca.PolyMap,
    out: *CCamT,
) void {
    out.distort_poly_degree = @intCast(poly.degree);
    out.distort_poly_mode = @backingInt(poly.mode);
    const count = @min(poly.coeffs.len, hip_c.RILEY_HIP_POLY_MAX_COEFFS);
    for (0..count) |ii| {
        out.distort_poly_coeffs[ii] = @floatCast(poly.coeffs[ii]);
    }
}

fn PipeCType(comptime T: type) type {
    return if (T == f64) hip_c.RileyHipShaderPipeF64 else hip_c.RileyHipShaderPipeF32;
}

fn toCShaderPipe(
    comptime T: type,
    scratch_alloc: std.mem.Allocator,
    pipe: *const ShaderPipeGpuDesc,
) HipError!*const PipeCType(T) {
    const CPipeT = PipeCType(T);
    const CStageT = if (T == f64) hip_c.RileyHipPipeStageF64 else hip_c.RileyHipPipeStageF32;
    const CSrcT = if (T == f64)
        hip_c.RileyHipShaderSourceF64
    else
        hip_c.RileyHipShaderSourceF32;
    const CLutT = if (T == f64) hip_c.RileyHipLutF64 else hip_c.RileyHipLutF32;
    const COpT = if (T == f64) hip_c.RileyHipResolverOpF64 else hip_c.RileyHipResolverOpF32;

    const c_stages = scratch_alloc.alloc(CStageT, pipe.stages.len) catch {
        return error.OutOfMemory;
    };
    for (pipe.stages, 0..) |st, ii| {
        c_stages[ii] = .{
            .stage_kind = st.stage_kind,
            .src_reg_kind = st.src_reg_kind,
            .src_reg_idx = st.src_reg_idx,
            .src2_reg_kind = st.src2_reg_kind,
            .src2_reg_idx = st.src2_reg_idx,
            .alpha_reg_kind = st.alpha_reg_kind,
            .alpha_reg_idx = st.alpha_reg_idx,
            .dst_reg_kind = st.dst_reg_kind,
            .dst_reg_idx = st.dst_reg_idx,
            .source_idx = st.source_idx,
            .lut_idx = st.lut_idx,
            .flags = st.flags,
            .p0 = @floatCast(st.p0),
            .p1 = @floatCast(st.p1),
            .p2 = @floatCast(st.p2),
            .p3 = @floatCast(st.p3),
        };
    }

    const c_sources = scratch_alloc.alloc(CSrcT, pipe.sources.len) catch {
        return error.OutOfMemory;
    };
    for (pipe.sources, 0..) |src, ii| {
        var extra: [18]T = undefined;
        for (0..18) |kk| {
            extra[kk] = @floatCast(src.shader_extra_params[kk]);
        }
        c_sources[ii] = .{
            .shader_kind = src.shader_kind,
            .coord_mode = src.coord_mode,
            .shader_channels = src.shader_channels,
            .uv_mode = src.uv_mode,
            .tex_rows = src.tex_rows,
            .tex_cols = src.tex_cols,
            .tex_chans = src.tex_chans,
            .tex_samp = src.tex_samp,
            .tex_dtype = src.tex_dtype,
            .shader_field = if (src.shader_field) |f| f.ptr else null,
            .uv_coords = if (src.uv_coords) |u| u.ptr else null,
            .tex_data = if (src.tex_data) |t| @ptrCast(t.ptr) else null,
            .shader_const_val = @floatCast(src.shader_const_val),
            .shader_linear_coeffs = .{
                @floatCast(src.shader_linear_coeffs[0]),
                @floatCast(src.shader_linear_coeffs[1]),
                @floatCast(src.shader_linear_coeffs[2]),
            },
            .shader_extra_params = extra,
            .shader_coord_scale = .{
                @floatCast(src.shader_coord_scale[0]),
                @floatCast(src.shader_coord_scale[1]),
            },
            .shader_coord_offset = .{
                @floatCast(src.shader_coord_offset[0]),
                @floatCast(src.shader_coord_offset[1]),
            },
            .shader_scale_mul = @floatCast(src.shader_scale_mul),
            .shader_scale_add = @floatCast(src.shader_scale_add),
            .shader_output_gain = @floatCast(src.shader_output_gain),
            .shader_output_offset = @floatCast(src.shader_output_offset),
        };
    }

    const c_luts = scratch_alloc.alloc(CLutT, pipe.luts.len) catch {
        return error.OutOfMemory;
    };
    for (pipe.luts, 0..) |lut, ii| {
        c_luts[ii] = .{
            .first = @floatCast(lut.first),
            .step = @floatCast(lut.step),
            .len = @intCast(lut.values.len),
            .values = if (lut.values.len > 0) lut.values.ptr else null,
        };
    }

    const c_ops = scratch_alloc.alloc(COpT, pipe.expr_ops.len) catch {
        return error.OutOfMemory;
    };
    for (pipe.expr_ops, 0..) |op, ii| {
        c_ops[ii] = .{
            .op_kind = op.op_kind,
            .reg_kind = op.reg_kind,
            .reg_idx = op.reg_idx,
            .p0 = @floatCast(op.p0),
            .p1 = @floatCast(op.p1),
        };
    }

    const c_pipe = scratch_alloc.create(CPipeT) catch return error.OutOfMemory;
    c_pipe.* = std.mem.zeroes(CPipeT);
    c_pipe.stages_num = @intCast(pipe.stages.len);
    c_pipe.sources_num = @intCast(pipe.sources.len);
    c_pipe.luts_num = @intCast(pipe.luts.len);
    c_pipe.constants_num = @intCast(pipe.constants.len);
    c_pipe.resolver_kind = pipe.resolver_kind;
    c_pipe.res_regs_num = pipe.res_regs_num;
    c_pipe.res_aux_reg_kind = pipe.res_aux_reg_kind;
    c_pipe.res_aux_reg_idx = pipe.res_aux_reg_idx;
    c_pipe.res_lut_idx = pipe.res_lut_idx;
    c_pipe.expr_ops_num = @intCast(pipe.expr_ops.len);
    c_pipe.expr_consts_num = @intCast(pipe.expr_consts.len);
    c_pipe.res_reg_kinds = pipe.res_reg_kinds;
    c_pipe.res_reg_idxs = pipe.res_reg_idxs;
    for (0..hip_c.RILEY_HIP_PIPE_MAX_REGS) |ii| {
        c_pipe.res_weights[ii] = @floatCast(pipe.res_weights[ii]);
    }
    c_pipe.res_p0 = @floatCast(pipe.res_p0);
    c_pipe.res_p1 = @floatCast(pipe.res_p1);
    c_pipe.stages = if (c_stages.len > 0) c_stages.ptr else null;
    c_pipe.sources = if (c_sources.len > 0) c_sources.ptr else null;
    c_pipe.luts = if (c_luts.len > 0) c_luts.ptr else null;
    c_pipe.constants = if (pipe.constants.len > 0) pipe.constants.ptr else null;
    c_pipe.expr_ops = if (c_ops.len > 0) c_ops.ptr else null;
    c_pipe.expr_consts = if (pipe.expr_consts.len > 0) pipe.expr_consts.ptr else null;
    return c_pipe;
}

fn toCMesh(
    comptime T: type,
    comptime CMeshT: type,
    scratch_alloc: std.mem.Allocator,
    desc: MeshGpuDesc,
) HipError!CMeshT {
    const c_pipe = if (desc.shader_pipe) |pipe|
        try toCShaderPipe(T, scratch_alloc, pipe)
    else
        null;
    return .{
        .mesh_type = desc.mesh_type,
        .nodes_num = desc.nodes_num,
        .elems_num = desc.elems_num,
        .nodes_per_elem = desc.nodes_per_elem,
        .shader_kind = desc.shader_kind,
        .coord_mode = desc.coord_mode,
        .shader_channels = desc.shader_channels,
        .normal_mode = desc.normal_mode,
        .uv_mode = desc.uv_mode,
        .tex_rows = desc.tex_rows,
        .tex_cols = desc.tex_cols,
        .tex_chans = desc.tex_chans,
        .tex_samp = desc.tex_samp,
        .tex_dtype = desc.tex_dtype,
        .normal_groups_num = desc.normal_groups_num,
        .coords_xyz = desc.coords_xyz.ptr,
        .disp_frame_xyz = if (desc.disp_frame_xyz) |disp| disp.ptr else null,
        .connect = desc.connect.ptr,
        .normal_groups = if (desc.normal_groups) |grp| grp.ptr else null,
        .shader_field = if (desc.shader_field) |field| field.ptr else null,
        .uv_coords = if (desc.uv_coords) |uvs| uvs.ptr else null,
        .normals_xyz = if (desc.normals_xyz) |nrms| nrms.ptr else null,
        .tex_data = if (desc.tex_data) |td| @ptrCast(td.ptr) else null,
        .shader_const_val = @floatCast(desc.shader_const_val),
        .shader_linear_coeffs = .{
            @floatCast(desc.shader_linear_coeffs[0]),
            @floatCast(desc.shader_linear_coeffs[1]),
            @floatCast(desc.shader_linear_coeffs[2]),
        },
        .shader_extra_params = blk: {
            var arr: [18]if (CMeshT == hip_c.RileyHipMeshF64) f64 else f32 = undefined;
            for (0..18) |ii| {
                arr[ii] = @floatCast(desc.shader_extra_params[ii]);
            }
            break :blk arr;
        },
        .shader_coord_scale = .{
            @floatCast(desc.shader_coord_scale[0]),
            @floatCast(desc.shader_coord_scale[1]),
        },
        .shader_coord_offset = .{
            @floatCast(desc.shader_coord_offset[0]),
            @floatCast(desc.shader_coord_offset[1]),
        },
        .shader_scale_mul = @floatCast(desc.shader_scale_mul),
        .shader_scale_add = @floatCast(desc.shader_scale_add),
        .shader_output_gain = @floatCast(desc.shader_output_gain),
        .shader_output_offset = @floatCast(desc.shader_output_offset),
        .shader_pipe = c_pipe,
    };
}
