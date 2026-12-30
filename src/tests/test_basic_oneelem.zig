// --------------------------------------------------------------------------------------
// Riley GPU: Basic Test Suite — One-Element Deformed Cases vs CPU Riley Gold
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const luca = rileygpu.luca;
const goldcmp = @import("../dev_support/goldcmp.zig");
const F = rileygpu.maths.F;

const pixel_num_oneelem = [2]u32{ 128, 128 };

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    if (F != f64) {
        return;
    }
    const midside_mesh_types = [_]luca.MeshType{ .tri6, .quad8, .quad9 };
    const full_mesh_types = [_]luca.MeshType{
        .tri3,
        .tri6,
        .quad4,
        .quad8,
        .quad9,
    };

    const cases = [_]struct {
        name: []const u8,
        mesh_types: []const luca.MeshType,
    }{
        .{ .name = "distort_rot", .mesh_types = &full_mesh_types },
        .{ .name = "distort_shear", .mesh_types = &full_mesh_types },
        .{ .name = "distort_stretch", .mesh_types = &full_mesh_types },
        .{ .name = "distort_bulge", .mesh_types = &midside_mesh_types },
        .{ .name = "distort_tan", .mesh_types = &midside_mesh_types },
        .{ .name = "vertbulge", .mesh_types = &midside_mesh_types },
        .{ .name = "bulgein_rot", .mesh_types = &midside_mesh_types },
        .{ .name = "bulgeout_rot", .mesh_types = &midside_mesh_types },
    };

    for (cases) |case| {
        for (case.mesh_types) |mesh_type| {
            try runOneElemCase(allocator, io, case.name, mesh_type);
        }
    }
}

// --------------------------------------------------------------------------------------
// Internal Helpers
// --------------------------------------------------------------------------------------

fn runOneElemCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    case_name: []const u8,
    mesh_type: luca.MeshType,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const data_dir = try std.fmt.allocPrint(
        alloc,
        "data/edge/{s}_{s}",
        .{ @tagName(mesh_type), case_name },
    );
    const coords_path = try std.fmt.allocPrint(alloc, "{s}/coords.csv", .{data_dir});
    const connect_path = try std.fmt.allocPrint(alloc, "{s}/connectivity.csv", .{data_dir});
    const field_paths = [_][]const u8{
        try std.fmt.allocPrint(alloc, "{s}/field_disp_x.csv", .{data_dir}),
        try std.fmt.allocPrint(alloc, "{s}/field_disp_y.csv", .{data_dir}),
        try std.fmt.allocPrint(alloc, "{s}/field_disp_z.csv", .{data_dir}),
    };

    const sim_data = try luca.meshio.loadSimData(
        alloc,
        io,
        coords_path,
        connect_path,
        field_paths[0..],
        null,
    );

    // Frame camera identically to riley-raster/src/dev_support/orchestration.zig.
    const time_steps = if (sim_data.field) |field| field.getTimeN() else 1;
    const rot = luca.Rotation.init(0.0, 0.0, 0.0);
    var roi_pos: rileygpu.maths.Vec3F = undefined;
    var cam_pos: rileygpu.maths.Vec3F = undefined;

    if (std.mem.startsWith(u8, case_name, "distort_")) {
        const frame_meshes = try alloc.alloc(luca.MeshInput, time_steps);
        for (0..time_steps) |tt| {
            var frame_coords = try luca.Coords.initAlloc(alloc, sim_data.coords.getNodesNum());
            for (0..sim_data.coords.getNodesNum()) |nn| {
                var cx = sim_data.coords.x(nn);
                var cy = sim_data.coords.y(nn);
                var cz = sim_data.coords.z(nn);
                if (sim_data.field) |field| {
                    cx += field.array.get(&.{ tt, nn, 0 });
                    cy += field.array.get(&.{ tt, nn, 1 });
                    cz += field.array.get(&.{ tt, nn, 2 });
                }
                frame_coords.mat.set(nn, 0, cx);
                frame_coords.mat.set(nn, 1, cy);
                frame_coords.mat.set(nn, 2, cz);
            }
            frame_meshes[tt] = .{
                .mesh_type = mesh_type,
                .coords = frame_coords,
                .connect = sim_data.connect,
                .disp = null,
                .shaders = .{ .mono_direct = .{ .func = .{
                    .coord_mode = .para,
                    .builtin = .constant,
                } } },
            };
        }
        roi_pos = luca.sceneops.boundsCenterOverMeshes(frame_meshes);
        cam_pos = luca.cameraframeops.posFillFrameFromRotOverMeshes(
            frame_meshes,
            pixel_num_oneelem,
            goldcmp.default_pixel_size,
            goldcmp.default_focal_length,
            rot,
            1.15,
        );
    } else {
        roi_pos = luca.sceneops.boundsCenter(&sim_data.coords);
        cam_pos = luca.cameraframeops.posFillFrameFromRotAndTarg(
            &sim_data.coords,
            roi_pos,
            pixel_num_oneelem,
            goldcmp.default_pixel_size,
            goldcmp.default_focal_length,
            rot,
            1.15,
        );
    }

    const mesh_input = luca.MeshInput{
        .mesh_type = mesh_type,
        .coords = sim_data.coords,
        .connect = sim_data.connect,
        .disp = sim_data.field,
        .shaders = .{ .mono_direct = .{ .func = .{
            .coord_mode = .para,
            .builtin = .checker,
            .params = .{
                .coord_scale = .{ 4.0, 4.0 },
                .settings = .{ .checker = .{} },
            },
            .output_gain = 255.0,
            .scaling = .auto,
        } } },
    };

    const camera_input = luca.CameraInput{
        .pixels_num = pixel_num_oneelem,
        .pixels_size = goldcmp.default_pixel_size,
        .pos_world = cam_pos,
        .rot_world = rot,
        .roi_cent_world = roi_pos,
        .focal_length = goldcmp.default_focal_length,
        .sub_sample = 1,
        .background_value = 127.5,
        .distort = .none,
    };

    const result_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &.{camera_input},
        &.{mesh_input},
        .{ .save_strategy = .memory },
        null,
    );
    const result = result_opt orelse return error.NoResult;

    const gold_dir = try std.fmt.allocPrint(
        alloc,
        "gold/basic/oneelem_{s}_{s}_func_checker",
        .{ case_name, @tagName(mesh_type) },
    );

    for (0..time_steps) |ff| {
        if (!goldcmp.isValidOneElemFrame(case_name, mesh_type, ff)) {
            continue;
        }
        const gold_path = try std.fmt.allocPrint(
            alloc,
            "{s}/cam0_frame{d}_field0.fimg",
            .{ gold_dir, ff },
        );
        try goldcmp.compareFrameToGoldFimg(
            alloc,
            io,
            &result,
            0,
            ff,
            0,
            1,
            gold_path,
            goldcmp.REL_TOL,
            goldcmp.ABS_TOL,
        );
    }
}
