// --------------------------------------------------------------------------------------
// Riley GPU: Input Validation
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const lm = @import("luca").lagomath;
const buildconfig = @import("buildconfig.zig");
const rasterconfig = @import("rasterconfig.zig");
const F = buildconfig.F;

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
    images_arr: ?*const lm.NDArray(F),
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

    if (config.validation != .off) {
        try luca.validatearrays.checkRenderArrs(meshes);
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
        if (mesh_inp.disp) |disp| {
            frames_num = @max(frames_num, disp.getTimeN());
        }
        if (mesh_inp.shaders.mono_direct) |shader| {
            switch (shader) {
                .nodal => |nodal| frames_num = @max(frames_num, nodal.field.getTimeN()),
                .elem => |elem_s| frames_num = @max(frames_num, elem_s.field.getTimeN()),
                else => {},
            }
        }
        inline for (.{
            mesh_inp.shaders.mono_pipe,
            mesh_inp.shaders.rgb_pipe,
            mesh_inp.shaders.multifield_pipe,
        }) |pipe_opt| {
            if (pipe_opt) |pipe| {
                for (pipe.stages) |stage| {
                    if (stage == .shader) {
                        switch (stage.shader.shader) {
                            .nodal => |nodal| {
                                frames_num = @max(frames_num, nodal.field.getTimeN());
                            },
                            .elem => |elem_s| {
                                frames_num = @max(frames_num, elem_s.field.getTimeN());
                            },
                            else => {},
                        }
                    }
                }
            }
        }
    }

    const img_dims = [5]usize{
        cam_inps.len,
        frames_num,
        max_channels,
        max_rows,
        max_cols,
    };

    if (images_arr) |arr| {
        try luca.imageops.validateImageBatchArray(arr, img_dims);
    }

    return .{
        .frames_num = frames_num,
        .img_dims = img_dims,
    };
}
