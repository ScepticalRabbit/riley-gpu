// --------------------------------------------------------------------------------------
// Riley GPU: Verification Suite — Visibility & Depth Ordering
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const luca = rileygpu.luca;
const maths = rileygpu.maths;
const F = maths.F;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    try checkRabbitPair(.tri3, allocator, io);
    try checkRabbitPair(.tri6, allocator, io);
    try checkRabbitPair(.quad4, allocator, io);
    try checkRabbitPair(.quad8, allocator, io);
    try checkRabbitPair(.quad9, allocator, io);
    try checkSeamAndWinding(allocator, io);
}

// --------------------------------------------------------------------------------------
// Internal Verification Cases
// --------------------------------------------------------------------------------------

fn makeCamera(size: [2]u32, focal_px: F, principal: [2]F) luca.CameraInput {
    return .{
        .pixels_num = size,
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -1.0 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = focal_px,
        .principal_point_px = principal,
        .sub_sample = 1,
    };
}

fn makeMesh(
    element: luca.MeshType,
    coords: []F,
    connectivity: []usize,
    value: F,
) luca.MeshInput {
    const count = element.getNodesNum();
    return .{
        .mesh_type = element,
        .coords = luca.Coords.init(coords, coords.len / 3),
        .connect = luca.Connect.init(connectivity, connectivity.len / count, count),
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = value } } },
        } } },
    };
}

fn loadRabbit(
    comptime element: luca.MeshType,
    comptime model: []const u8,
    alloc: std.mem.Allocator,
    io: std.Io,
    value: F,
) !luca.MeshInput {
    const directory = "data/rabbits/" ++ model ++ "_" ++ @tagName(element) ++ "/";
    const data = try luca.meshio.loadSimData(
        alloc,
        io,
        directory ++ "coords.csv",
        directory ++ "connectivity.csv",
        null,
        null,
    );
    return .{
        .mesh_type = element,
        .coords = data.coords,
        .connect = data.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = value } } },
        } } },
    };
}

fn renderScene(
    alloc: std.mem.Allocator,
    io: std.Io,
    cameras: []const luca.CameraInput,
    meshes: []const luca.MeshInput,
) !rileygpu.lagomath.NDArray(F) {
    const result = try rileygpu.rasterGPU(
        alloc,
        io,
        cameras,
        meshes,
        .{
            .save_strategy = .memory,
            .advanced = .{ .solver = .{ .mode = .singleroot } },
        },
        null,
    );
    return result orelse error.NoVerificationImage;
}

fn checkRabbitPair(
    comptime other: luca.MeshType,
    allocator: std.mem.Allocator,
    io: std.Io,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const mesh_a = try loadRabbit(.tri3, "riley", alloc, io, 1.0);
    const mesh_b = try loadRabbit(other, "feebs", alloc, io, 0.5);
    const bounds = luca.sceneops.boundsForCoords(&mesh_a.coords);
    const extent = @max(bounds.extent[0], bounds.extent[1]);

    const pair = [_]luca.MeshInput{ mesh_a, mesh_b };
    const sides = [_]F{ 1.0, -1.0 };
    for (pair, sides) |rabbit, side| {
        for (0..rabbit.coords.mat.rows_num) |ii| {
            const x_val = rabbit.coords.mat.get(ii, 0);
            const y_val = rabbit.coords.mat.get(ii, 1);
            const z_val = rabbit.coords.mat.get(ii, 2);
            try std.testing.expectApproxEqAbs(@as(F, 0.0), z_val, 1e-6);
            const node_slice = rabbit.coords.getVecSlice(ii);
            node_slice[0] = (x_val - bounds.center[0] + side * 0.075 * bounds.extent[0]) / extent;
            node_slice[1] = (y_val - bounds.center[1] - side * 0.10 * bounds.extent[1]) / extent;
            node_slice[2] = -1.0;
        }
    }

    const depth_tol: F = if (F == f64) 1e-12 else 1e-5;
    const camera = makeCamera(.{ 120, 60 }, 54.0, .{ 60.0, 30.0 });
    const mask_a = try renderScene(alloc, io, &.{camera}, &.{mesh_a});

    const gaps = if (F == f64) [_]F{ 1e-3, 2.0 * depth_tol } else [_]F{ 1e-3, 1e-4 };
    const signs = [_]F{ -1.0, 1.0 };

    for (gaps) |gap| {
        for (signs) |sign| {
            var scratch = std.heap.ArenaAllocator.init(allocator);
            defer scratch.deinit();
            const local = scratch.allocator();

            const depth = 1.0 / (1.0 + sign * gap);
            for (0..mesh_b.coords.mat.rows_num) |ii| {
                mesh_b.coords.getVecSlice(ii)[2] = -depth;
            }
            const mask_b = try renderScene(local, io, &.{camera}, &.{mesh_b});
            const forward = try renderScene(local, io, &.{camera}, &.{ mesh_a, mesh_b });
            const reverse = try renderScene(local, io, &.{camera}, &.{ mesh_b, mesh_a });

            var overlap: usize = 0;
            for (mask_a.slice, mask_b.slice, forward.slice, reverse.slice) |ma, mb, fwd, rev| {
                overlap += @intFromBool(ma != 0.0 and mb != 0.0);
                const expected = if (ma != 0.0 and (mb == 0.0 or sign < 0.0)) ma else mb;
                try std.testing.expectEqual(expected, fwd);
                try std.testing.expectEqual(expected, rev);
            }
            try std.testing.expect(overlap > 10);
        }
    }
}

fn checkSeamAndWinding(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const camera = makeCamera(.{ 40, 32 }, 40.0, .{ 20.0, 16.0 });
    var coords = [_]F{
        -0.28, -0.27, -1.0,
        0.23,  -0.27, -1.0,
        0.23,  0.23,  -1.0,
        -0.28, 0.23,  -1.0,
    };
    var connect = [_]usize{ 0, 1, 2, 0, 2, 3 };
    const mesh = makeMesh(.tri3, &coords, &connect, 1.0);
    const image = try renderScene(alloc, io, &.{camera}, &.{mesh});

    for (8..22) |yy| {
        for (11..27) |xx| {
            try std.testing.expectEqual(@as(F, 1.0), image.get(&.{ 0, 0, 0, yy, xx }));
        }
    }

    connect = .{ 0, 2, 1, 0, 3, 2 };
    const reversed = try renderScene(alloc, io, &.{camera}, &.{mesh});
    for (reversed.slice) |val| {
        try std.testing.expectEqual(@as(F, 0.0), val);
    }
}
