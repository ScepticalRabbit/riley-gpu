// --------------------------------------------------------------------------------------
// Riley GPU: Quickstart HIP Demo
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const maths = rileygpu.maths;
const ops = rileygpu.ops;

pub fn main(init: std.process.Init) !void {
    // -------------------------------------------------------------------------
    // 1. Create a triangle mesh with a nodal gradient shader
    // -------------------------------------------------------------------------
    var coord_values = [_]maths.F{
        -1.0, -1.0, 0.0,
        1.0,  -1.0, 0.0,
        0.0,  1.0,  0.0,
    };
    var connect_values = [_]usize{ 0, 1, 2 };
    const coords = rileygpu.Coords.init(&coord_values, 3);
    const connect = rileygpu.Connect.init(&connect_values, 1, 3);

    var nodal_field = try rileygpu.Field.initAlloc(init.gpa, 1, 3, 1);
    defer nodal_field.deinit(init.gpa);
    nodal_field.array.set(&.{ 0, 0, 0 }, 0.15);
    nodal_field.array.set(&.{ 0, 1, 0 }, 0.65);
    nodal_field.array.set(&.{ 0, 2, 0 }, 1.0);

    const mesh_input = rileygpu.MeshInput{
        .mesh_type = .tri3opt,
        .coords = coords,
        .connect = connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .nodal = .{
            .field = nodal_field,
            .scaling = .auto,
        } } },
    };

    // -------------------------------------------------------------------------
    // 2. Configure and frame the camera
    // -------------------------------------------------------------------------
    const pixels_num = [2]u32{ 512, 512 };
    const pixels_size = [2]maths.F{ 0.02, 0.02 };
    const focal_length: maths.F = 1.0;
    const rotation = maths.Rotation.init(0.0, 0.0, 0.0);

    const target = ops.boundsCenter(&coords);
    const position = ops.posFillFrameFromRotAndTarg(
        &coords,
        target,
        pixels_num,
        pixels_size,
        focal_length,
        rotation,
        1.1,
    );

    const camera_input = rileygpu.CameraInput{
        .pixels_num = pixels_num,
        .pixels_size = pixels_size,
        .pos_world = position,
        .rot_world = rotation,
        .roi_cent_world = target,
        .focal_length = focal_length,
        .sub_sample = 4,
        .render_format = .mono,
        .output_files = &.{.{ .format = .bmp, .file_bits = 8, .scaling = .auto }},
    };

    // -------------------------------------------------------------------------
    // 3. Configure the raster engine and render on the HIP GPU
    // -------------------------------------------------------------------------
    const config = rileygpu.RasterConfig{
        .save_strategy = .disk,
    };

    const images = try rileygpu.rasterGPU(
        init.gpa,
        init.io,
        &.{camera_input},
        &.{mesh_input},
        config,
        "./out/demo00_quickstart_gpu",
    );

    if (images) |img| {
        init.gpa.free(img.slice);
        img.deinit(init.gpa);
    }
}
