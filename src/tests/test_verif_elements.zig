// --------------------------------------------------------------------------------------
// Riley GPU: Verification Suite — All 5 Element Types & Core Shaders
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
    inline for (.{
        luca.MeshType.tri3,
        luca.MeshType.tri3opt,
        luca.MeshType.tri6,
        luca.MeshType.quad4,
        luca.MeshType.quad8,
        luca.MeshType.quad9,
    }) |mesh_type| {
        try checkConstantShader(mesh_type, allocator, io);
        try checkNodalShader(mesh_type, allocator, io);
        try checkElemShader(mesh_type, allocator, io);
        try checkBackfaceCulling(mesh_type, allocator, io);
    }
    try checkCurvedQuad8Bulge(allocator, io);
    try checkMultiFrameDisplacement(allocator, io);
}

// --------------------------------------------------------------------------------------
// Internal Helpers
// --------------------------------------------------------------------------------------

fn makeUnitCamera(sub_sample: u32) luca.CameraInput {
    return .{
        .pixels_num = .{ 64, 64 },
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -1.0 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = 40.0,
        .principal_point_px = .{ 32.0, 32.0 },
        .sub_sample = sub_sample,
        .background_value = 0.0,
    };
}

fn buildCanonicalElem(
    comptime MT: luca.MeshType,
    alloc: std.mem.Allocator,
    scale_xy: F,
    z_depth: F,
    flip_winding: bool,
) !struct { coords: luca.Coords, connect: luca.Connect } {
    const N = comptime MT.getNodesNum();
    const ref_pts = comptime luca.shapefun.parentNodeCoords(N);

    var coords = try luca.Coords.initAlloc(alloc, N);
    var connect = try luca.Connect.initAlloc(alloc, 1, N);

    for (0..N) |nn| {
        const px_raw = if (N == 3 or N == 6)
            (ref_pts[nn][0] - 0.35) * scale_xy
        else
            ref_pts[nn][0] * (0.5 * scale_xy);
        const py_raw = if (N == 3 or N == 6)
            (ref_pts[nn][1] - 0.35) * scale_xy
        else
            ref_pts[nn][1] * (0.5 * scale_xy);

        coords.mat.set(nn, 0, if (flip_winding) -px_raw else px_raw);
        coords.mat.set(nn, 1, py_raw);
        coords.mat.set(nn, 2, -z_depth);
        connect.table_mem[nn] = nn;
    }

    return .{ .coords = coords, .connect = connect };
}

fn checkConstantShader(
    comptime MT: luca.MeshType,
    allocator: std.mem.Allocator,
    io: std.Io,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const geom = try buildCanonicalElem(MT, alloc, 0.8, 1.0, false);
    const mesh = luca.MeshInput{
        .mesh_type = MT,
        .coords = geom.coords,
        .connect = geom.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = 0.75 } } },
        } } },
    };

    const cam = makeUnitCamera(1);
    const img_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{ .save_strategy = .memory },
        null,
    );
    const img = img_opt orelse return error.NoImage;

    // Centre pixel (32, 32) is strictly inside the canonical element.
    const center_val = img.get(&.{ 0, 0, 0, 32, 32 });
    try std.testing.expectApproxEqAbs(@as(F, 0.75), center_val, 1e-6);

    // Corner pixel (0, 0) is strictly outside -> background 0.0.
    const corner_val = img.get(&.{ 0, 0, 0, 0, 0 });
    try std.testing.expectEqual(@as(F, 0.0), corner_val);
}

fn checkNodalShader(
    comptime MT: luca.MeshType,
    allocator: std.mem.Allocator,
    io: std.Io,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const N = comptime MT.getNodesNum();
    const geom = try buildCanonicalElem(MT, alloc, 0.8, 1.0, false);

    // Linear analytic field: f(x, y) = 2.0 + 3.0 * x - 1.5 * y.
    var field = try luca.Field.initAlloc(alloc, 1, N, 1);
    for (0..N) |nn| {
        const x_val = geom.coords.x(nn);
        const y_val = geom.coords.y(nn);
        const f_val = 2.0 + 3.0 * x_val - 1.5 * y_val;
        field.array.set(&.{ 0, nn, 0 }, f_val);
    }

    const mesh = luca.MeshInput{
        .mesh_type = MT,
        .coords = geom.coords,
        .connect = geom.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .nodal = .{
            .field = field,
            .scaling = .none,
        } } },
    };

    const cam = makeUnitCamera(1);
    const img_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{ .save_strategy = .memory },
        null,
    );
    const img = img_opt orelse return error.NoImage;

    // Pixel (32, 32) has centre (32.5, 32.5) -> world x = +0.5/40, y = -0.5/40 at z = -1.
    const expected_x: F = 0.5 / 40.0;
    const expected_y: F = -0.5 / 40.0;
    const expected_val: F = 2.0 + 3.0 * expected_x - 1.5 * expected_y;
    const actual_val = img.get(&.{ 0, 0, 0, 32, 32 });
    const tol_val: F = if (F == f64) 1e-10 else 1e-4;
    try std.testing.expectApproxEqAbs(expected_val, actual_val, tol_val);
}

fn checkElemShader(
    comptime MT: luca.MeshType,
    allocator: std.mem.Allocator,
    io: std.Io,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const geom = try buildCanonicalElem(MT, alloc, 0.8, 1.0, false);
    var elem_field = try luca.Field.initAlloc(alloc, 1, 1, 1);
    elem_field.array.set(&.{ 0, 0, 0 }, 42.5);

    const mesh = luca.MeshInput{
        .mesh_type = MT,
        .coords = geom.coords,
        .connect = geom.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .elem = .{
            .field = elem_field,
            .output_gain = 2.0,
            .output_offset = 1.0,
            .scaling = .none,
        } } },
    };

    const cam = makeUnitCamera(1);
    const img_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{ .save_strategy = .memory },
        null,
    );
    const img = img_opt orelse return error.NoImage;

    const actual_val = img.get(&.{ 0, 0, 0, 32, 32 });
    try std.testing.expectApproxEqAbs(@as(F, 86.0), actual_val, 1e-6);
}

fn checkBackfaceCulling(
    comptime MT: luca.MeshType,
    allocator: std.mem.Allocator,
    io: std.Io,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const geom = try buildCanonicalElem(MT, alloc, 0.8, 1.0, true);
    const mesh = luca.MeshInput{
        .mesh_type = MT,
        .coords = geom.coords,
        .connect = geom.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = 1.0 } } },
        } } },
    };

    const cam = makeUnitCamera(1);
    const img_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{ .save_strategy = .memory },
        null,
    );
    const img = img_opt orelse return error.NoImage;

    for (img.slice) |val| {
        try std.testing.expectEqual(@as(F, 0.0), val);
    }
}

fn checkCurvedQuad8Bulge(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var geom = try buildCanonicalElem(.quad8, alloc, 0.6, 1.0, false);
    // Bulge the top midside node (node 6, eta = +1) upward by +0.15 so the curved
    // silhouette extends beyond the corner nodal bbox.
    geom.coords.mat.set(6, 1, geom.coords.y(6) + 0.15);

    const mesh = luca.MeshInput{
        .mesh_type = .quad8,
        .coords = geom.coords,
        .connect = geom.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = 1.0 } } },
        } } },
    };

    const cam = makeUnitCamera(1);
    const img_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{ .save_strategy = .memory },
        null,
    );
    const img = img_opt orelse return error.NoImage;

    // Top corner y = +0.3 -> raster y = 32 - 40*0.3 = 20.
    // Top midside y = +0.45 -> raster y = 32 - 40*0.45 = 14.
    // Pixel (32, 16) is strictly inside the curved bulge above the corner chord!
    const bulge_val = img.get(&.{ 0, 0, 0, 16, 32 });
    try std.testing.expectEqual(@as(F, 1.0), bulge_val);
}

fn checkMultiFrameDisplacement(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const geom = try buildCanonicalElem(.quad4, alloc, 0.4, 1.0, false);
    var disp = try luca.Field.initAlloc(alloc, 2, 4, 3);
    for (0..4) |nn| {
        // Frame 0: zero displacement; Frame 1: shift +0.4 in x (+16 pixels).
        disp.array.set(&.{ 1, nn, 0 }, 0.4);
    }

    const mesh = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = geom.coords,
        .connect = geom.connect,
        .disp = disp,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = 1.0 } } },
        } } },
    };

    const cam = makeUnitCamera(2);
    const img_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{ .save_strategy = .memory },
        null,
    );
    const img = img_opt orelse return error.NoImage;

    // Frame 0 covers x=32, misses x=48. Frame 1 shifts +16px so covers x=48, misses x=24.
    try std.testing.expectEqual(@as(F, 1.0), img.get(&.{ 0, 0, 0, 32, 32 }));
    try std.testing.expectEqual(@as(F, 0.0), img.get(&.{ 0, 0, 0, 32, 48 }));
    try std.testing.expectEqual(@as(F, 1.0), img.get(&.{ 0, 1, 0, 32, 48 }));
    try std.testing.expectEqual(@as(F, 0.0), img.get(&.{ 0, 1, 0, 32, 24 }));
}
