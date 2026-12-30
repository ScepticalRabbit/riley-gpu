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

pub const MeshGpuDesc = struct {
    mesh_type: u32,
    nodes_num: u32,
    elems_num: u32,
    nodes_per_elem: u32,
    shader_kind: u32,
    coord_mode: u32,
    shader_channels: u32,
    normal_mode: u32 = 0,
    tex_rows: u32 = 0,
    tex_cols: u32 = 0,
    tex_chans: u32 = 0,
    tex_samp: u32 = 0,
    coords_xyz: []const F,
    disp_frame_xyz: ?[]const F,
    connect: []const u32,
    shader_field: ?[]const F,
    uv_coords: ?[]const F = null,
    normals_xyz: ?[]const F = null,
    tex_data: ?[]const F = null,
    shader_const_val: F,
    shader_linear_coeffs: [3]F,
    shader_extra_params: [6]F = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 },
    shader_coord_scale: [2]F,
    shader_coord_offset: [2]F,
    shader_scale_mul: F,
    shader_scale_add: F,
    shader_output_gain: F,
    shader_output_offset: F,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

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
    tile_size: u32,
    solver_mode: u32,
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
        const c_cam = toCCamera(f64, hip_c.RileyHipCameraF64, camera, tile_size, solver_mode);
        const c_meshes = outer_alloc.alloc(hip_c.RileyHipMeshF64, meshes.len) catch {
            return error.OutOfMemory;
        };
        defer outer_alloc.free(c_meshes);

        for (meshes, 0..) |mesh_desc, mm| {
            c_meshes[mm] = toCMesh(hip_c.RileyHipMeshF64, mesh_desc);
        }
        const status = hip_c.riley_hip_raster_frame_f64(
            &c_cam,
            c_meshes.ptr,
            c_meshes.len,
            image_out.ptr,
        );
        try checkStatus(status);
    } else if (F == f32) {
        const c_cam = toCCamera(f32, hip_c.RileyHipCameraF32, camera, tile_size, solver_mode);
        const c_meshes = outer_alloc.alloc(hip_c.RileyHipMeshF32, meshes.len) catch {
            return error.OutOfMemory;
        };
        defer outer_alloc.free(c_meshes);

        for (meshes, 0..) |mesh_desc, mm| {
            c_meshes[mm] = toCMesh(hip_c.RileyHipMeshF32, mesh_desc);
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
    tile_size: u32,
    solver_mode: u32,
) CCamT {
    var mat_arr: [16]T = undefined;
    for (0..4) |rr| {
        for (0..4) |cc| {
            mat_arr[rr * 4 + cc] = @floatCast(camera.world_to_cam_mat.get(rr, cc));
        }
    }
    const focal_px = camera.calcFocalPx();

    var out: CCamT = std.mem.zeroes(CCamT);
    out.pixels_num_x = camera.pixels_num[0];
    out.pixels_num_y = camera.pixels_num[1];
    out.sub_sample = camera.sub_sample;
    out.tile_size = tile_size;
    out.solver_mode = solver_mode;
    out.out_channels = @intCast(camera.render_format.channels());
    out.focal_px_x = @floatCast(focal_px.fx);
    out.focal_px_y = @floatCast(focal_px.fy);
    out.image_dist = @floatCast(camera.image_dist);
    out.image_dims_x = @floatCast(camera.image_dims[0]);
    out.image_dims_y = @floatCast(camera.image_dims[1]);
    out.principal_point_x = @floatCast(camera.principal_point_px[0]);
    out.principal_point_y = @floatCast(camera.principal_point_px[1]);
    out.background_value = @floatCast(camera.background_value);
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
                out.distort_tilt_ford[rr * 3 + cc] = @floatCast(tilt_proj.ford_matrix.get(rr, cc));
                out.distort_tilt_inv[rr * 3 + cc] = @floatCast(tilt_proj.inv_matrix.get(rr, cc));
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
    out.distort_poly_mode = @intFromEnum(poly.mode);
    const count = @min(poly.coeffs.len, hip_c.RILEY_HIP_POLY_MAX_COEFFS);
    for (0..count) |ii| {
        out.distort_poly_coeffs[ii] = @floatCast(poly.coeffs[ii]);
    }
}

fn toCMesh(
    comptime CMeshT: type,
    desc: MeshGpuDesc,
) CMeshT {
    return .{
        .mesh_type = desc.mesh_type,
        .nodes_num = desc.nodes_num,
        .elems_num = desc.elems_num,
        .nodes_per_elem = desc.nodes_per_elem,
        .shader_kind = desc.shader_kind,
        .coord_mode = desc.coord_mode,
        .shader_channels = desc.shader_channels,
        .normal_mode = desc.normal_mode,
        .tex_rows = desc.tex_rows,
        .tex_cols = desc.tex_cols,
        .tex_chans = desc.tex_chans,
        .tex_samp = desc.tex_samp,
        .coords_xyz = desc.coords_xyz.ptr,
        .disp_frame_xyz = if (desc.disp_frame_xyz) |disp| disp.ptr else null,
        .connect = desc.connect.ptr,
        .shader_field = if (desc.shader_field) |field| field.ptr else null,
        .uv_coords = if (desc.uv_coords) |uvs| uvs.ptr else null,
        .normals_xyz = if (desc.normals_xyz) |nrms| nrms.ptr else null,
        .tex_data = if (desc.tex_data) |td| td.ptr else null,
        .shader_const_val = @floatCast(desc.shader_const_val),
        .shader_linear_coeffs = .{
            @floatCast(desc.shader_linear_coeffs[0]),
            @floatCast(desc.shader_linear_coeffs[1]),
            @floatCast(desc.shader_linear_coeffs[2]),
        },
        .shader_extra_params = .{
            @floatCast(desc.shader_extra_params[0]),
            @floatCast(desc.shader_extra_params[1]),
            @floatCast(desc.shader_extra_params[2]),
            @floatCast(desc.shader_extra_params[3]),
            @floatCast(desc.shader_extra_params[4]),
            @floatCast(desc.shader_extra_params[5]),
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
    };
}
