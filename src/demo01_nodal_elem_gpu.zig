// --------------------------------------------------------------------------------------
// Riley GPU: Nodal & Element Shaders Across Rabbit Meshes Demo
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const maths = rileygpu.maths;
const datio = rileygpu.dataio;
const ops = rileygpu.ops;

pub fn main(init: std.process.Init) !void {
    var arena = std.heap.ArenaAllocator.init(init.gpa);
    defer arena.deinit();
    const alloc = arena.allocator();

    // -------------------------------------------------------------------------
    // 1. Load Riley (tri6, nodal shader) and Feebs (quad8, element shader)
    // -------------------------------------------------------------------------
    const riley_data = try datio.loadSimData(
        alloc,
        init.io,
        "data/rabbits/riley_tri6/coords.csv",
        "data/rabbits/riley_tri6/connectivity.csv",
        null,
        null,
    );
    const feebs_data = try datio.loadSimData(
        alloc,
        init.io,
        "data/rabbits/feebs_quad8/coords.csv",
        "data/rabbits/feebs_quad8/connectivity.csv",
        null,
        null,
    );

    const riley_bounds = ops.boundsForCoords(&riley_data.coords);
    const extent = @max(riley_bounds.extent[0], riley_bounds.extent[1]);

    // Shift Feebs slightly to the left and in front to demonstrate depth overlap.
    for (0..feebs_data.coords.getNodesNum()) |nn| {
        const pt = feebs_data.coords.getVecSlice(nn);
        pt[0] -= 0.15 * extent;
        pt[2] += 0.05 * extent;
    }

    // Build a smooth nodal field across Riley's nodes.
    const riley_nodes = riley_data.coords.getNodesNum();
    var riley_nodal = try rileygpu.Field.initAlloc(alloc, 1, riley_nodes, 1);
    for (0..riley_nodes) |nn| {
        const x_norm = (riley_data.coords.x(nn) - riley_bounds.min[0]) / extent;
        const y_norm = (riley_data.coords.y(nn) - riley_bounds.min[1]) / extent;
        riley_nodal.array.set(&.{ 0, nn, 0 }, 0.2 + 0.6 * x_norm + 0.2 * y_norm);
    }

    // Build a per-element field across Feebs's quad8 elements.
    const feebs_elems = feebs_data.connect.getElemsNum();
    var feebs_elem_field = try rileygpu.Field.initAlloc(alloc, 1, feebs_elems, 1);
    for (0..feebs_elems) |ee| {
        const val = 0.25 + 0.65 * (@as(maths.F, @floatFromInt(ee % 11)) / 10.0);
        feebs_elem_field.array.set(&.{ 0, ee, 0 }, val);
    }

    const mesh_riley = rileygpu.MeshInput{
        .mesh_type = .tri6,
        .coords = riley_data.coords,
        .connect = riley_data.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .nodal = .{
            .field = riley_nodal,
            .scaling = .none,
        } } },
    };

    const mesh_feebs = rileygpu.MeshInput{
        .mesh_type = .quad8,
        .coords = feebs_data.coords,
        .connect = feebs_data.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .elem = .{
            .field = feebs_elem_field,
            .scaling = .none,
        } } },
    };

    // -------------------------------------------------------------------------
    // 2. Configure and frame the camera
    // -------------------------------------------------------------------------
    const pixels_num = [2]u32{ 512, 512 };
    const pixels_size = [2]maths.F{ 0.02, 0.02 };
    const focal_length: maths.F = 1.0;
    const rotation = maths.Rotation.init(0.0, 0.0, 0.0);

    const target = ops.boundsCenter(&riley_data.coords);
    const position = ops.posFillFrameFromRotAndTarg(
        &riley_data.coords,
        target,
        pixels_num,
        pixels_size,
        focal_length,
        rotation,
        1.25,
    );

    const camera_input = rileygpu.CameraInput{
        .pixels_num = pixels_num,
        .pixels_size = pixels_size,
        .pos_world = position,
        .rot_world = rotation,
        .roi_cent_world = target,
        .focal_length = focal_length,
        .sub_sample = 4,
        .background_value = 0.05,
        .render_format = .mono,
        .output_files = &.{.{ .format = .bmp, .file_bits = 8, .scaling = .auto }},
    };

    // -------------------------------------------------------------------------
    // 3. Render on the HIP GPU
    // -------------------------------------------------------------------------
    const config = rileygpu.RasterConfig{
        .save_strategy = .disk,
    };

    _ = try rileygpu.rasterGPU(
        alloc,
        init.io,
        &.{camera_input},
        &.{ mesh_riley, mesh_feebs },
        config,
        "./out/demo01_nodal_elem_gpu",
    );
}
