// --------------------------------------------------------------------------------------
// Riley GPU: Input Validation
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca/luca.zig");
const rasterconfig = @import("rasterconfig.zig");

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const ValidationSummary = struct {
    frames_num: usize,
    img_dims: [5]usize,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn validateSceneInputs(
    cam_inps: []const luca.CameraInput,
    meshes: []const luca.MeshInput,
    config: rasterconfig.RasterConfig,
    out_dir_path: ?[]const u8,
) !ValidationSummary {
    if (cam_inps.len == 0) {
        return error.NoCameras;
    }
    if (meshes.len == 0) {
        return error.NoMeshes;
    }
    if ((config.save_strategy == .disk or config.save_strategy == .both) and
        out_dir_path == null)
    {
        return error.MissingOutputDirectory;
    }

    var max_rows: usize = 0;
    var max_cols: usize = 0;
    var max_channels: usize = 1;
    for (cam_inps) |cam_inp| {
        if (cam_inp.pixels_num[0] == 0 or cam_inp.pixels_num[1] == 0) {
            return error.InvalidCameraPixels;
        }
        if (cam_inp.sub_sample == 0) {
            return error.InvalidSubSample;
        }
        if (cam_inp.focal_length <= 0.0) {
            return error.InvalidFocalLength;
        }
        max_cols = @max(max_cols, @as(usize, cam_inp.pixels_num[0]));
        max_rows = @max(max_rows, @as(usize, cam_inp.pixels_num[1]));
        max_channels = @max(max_channels, @as(usize, cam_inp.render_format.channels()));
    }

    var frames_num: usize = 1;
    for (meshes) |mesh_inp| {
        const expected_nodes = mesh_inp.mesh_type.getNodesNum();
        if (mesh_inp.connect.getNodesPerElem() != expected_nodes) {
            return error.InvalidConnectivityNodeCount;
        }
        if (mesh_inp.disp) |disp| {
            if (disp.getCoordN() != mesh_inp.coords.getNodesNum()) {
                return error.InvalidDisplacementNodeCount;
            }
            if (disp.getFieldsN() != 3) {
                return error.InvalidDisplacementComponents;
            }
            frames_num = @max(frames_num, disp.getTimeN());
        }
        if (mesh_inp.shaders.mono_direct) |shader| {
            switch (shader) {
                .nodal => |nodal| {
                    if (nodal.field.getCoordN() != mesh_inp.coords.getNodesNum()) {
                        return error.InvalidNodalFieldNodeCount;
                    }
                    frames_num = @max(frames_num, nodal.field.getTimeN());
                },
                .elem => |elem_shader| {
                    if (elem_shader.field.getCoordN() != mesh_inp.connect.getElemsNum()) {
                        return error.InvalidElemFieldElemCount;
                    }
                    frames_num = @max(frames_num, elem_shader.field.getTimeN());
                },
                .func, .tex_u8, .tex_u16, .tex_f => {},
            }
        }
    }

    return .{
        .frames_num = frames_num,
        .img_dims = .{
            cam_inps.len,
            frames_num,
            max_channels,
            max_rows,
            max_cols,
        },
    };
}
