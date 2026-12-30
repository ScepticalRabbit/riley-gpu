// --------------------------------------------------------------------------------------
// Riley GPU: HIP Backend Zig Wrapper
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const hip_c = @import("riley_hip_c");
const buildconfig = @import("buildconfig.zig");
const luca = @import("luca/luca.zig");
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
    coords_xyz: []const F,
    disp_frame_xyz: ?[]const F,
    connect: []const u32,
    shader_field: ?[]const F,
    shader_const_val: F,
    shader_linear_coeffs: [3]F,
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
    camera: *const luca.CameraPrepared,
    tile_size: u32,
    meshes: []const MeshGpuDesc,
    image_out: []F,
) HipError!void {
    const expected_px = @as(usize, camera.pixels_num[0]) * @as(usize, camera.pixels_num[1]);
    if (image_out.len != expected_px) {
        return error.HipInvalidArgument;
    }

    if (F == f64) {
        const c_cam = toCCamera(f64, hip_c.RileyHipCameraF64, camera, tile_size);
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
        const c_cam = toCCamera(f32, hip_c.RileyHipCameraF32, camera, tile_size);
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
    camera: *const luca.CameraPrepared,
    tile_size: u32,
) CCamT {
    var mat_arr: [16]T = undefined;
    for (0..16) |ii| {
        mat_arr[ii] = @floatCast(camera.world_to_cam_mat.mat[ii]);
    }
    return .{
        .pixels_num_x = camera.pixels_num[0],
        .pixels_num_y = camera.pixels_num[1],
        .sub_sample = camera.sub_sample,
        .tile_size = tile_size,
        .image_dist = @floatCast(camera.image_dist),
        .image_dims_x = @floatCast(camera.image_dims[0]),
        .image_dims_y = @floatCast(camera.image_dims[1]),
        .principal_point_x = @floatCast(camera.principal_point_px[0]),
        .principal_point_y = @floatCast(camera.principal_point_px[1]),
        .background_value = @floatCast(camera.background_value),
        .world_to_cam_mat = mat_arr,
    };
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
        .coords_xyz = desc.coords_xyz.ptr,
        .disp_frame_xyz = if (desc.disp_frame_xyz) |disp| disp.ptr else null,
        .connect = desc.connect.ptr,
        .shader_field = if (desc.shader_field) |field| field.ptr else null,
        .shader_const_val = @floatCast(desc.shader_const_val),
        .shader_linear_coeffs = .{
            @floatCast(desc.shader_linear_coeffs[0]),
            @floatCast(desc.shader_linear_coeffs[1]),
            @floatCast(desc.shader_linear_coeffs[2]),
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
