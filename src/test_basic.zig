// --------------------------------------------------------------------------------------
// Riley GPU: Basic Test Suite
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const luca = rileygpu.luca;
const maths = rileygpu.maths;
const oneelem = @import("tests/test_basic_oneelem.zig");
const twoshapes = @import("tests/test_basic_twoshapes.zig");
const featurezoo = @import("tests/test_basic_featurezoo.zig");
const F = maths.F;

test "basic oneelem: 30 deformed single-element cases vs CPU Riley gold" {
    try oneelem.run(std.testing.allocator, std.testing.io);
}

test "basic twoshapes: 60 multi-shape shader & texture cases vs CPU Riley gold" {
    try twoshapes.run(std.testing.allocator, std.testing.io);
}

test "basic featurezoo: mixed 6-mesh mono & RGB scenes with distortion vs CPU Riley gold" {
    try featurezoo.run(std.testing.allocator, std.testing.io);
}

test "basic HIP smoke add f64 and f32" {
    const lhs_f64 = [_]f64{ 1.0, 2.5, -3.0, 4.25 };
    const rhs_f64 = [_]f64{ 0.5, -1.5, 3.0, 0.75 };
    var out_f64: [4]f64 = undefined;
    try rileygpu.smokeAddGPU(f64, &lhs_f64, &rhs_f64, &out_f64);
    for (lhs_f64, rhs_f64, out_f64) |lhs_val, rhs_val, out_val| {
        try std.testing.expectApproxEqAbs(lhs_val + rhs_val, out_val, 1e-12);
    }

    const lhs_f32 = [_]f32{ 1.0, 2.5, -3.0, 4.25 };
    const rhs_f32 = [_]f32{ 0.5, -1.5, 3.0, 0.75 };
    var out_f32: [4]f32 = undefined;
    try rileygpu.smokeAddGPU(f32, &lhs_f32, &rhs_f32, &out_f32);
    for (lhs_f32, rhs_f32, out_f32) |lhs_val, rhs_val, out_val| {
        try std.testing.expectApproxEqAbs(lhs_val + rhs_val, out_val, 1e-6);
    }
}

test "basic rasterIntoGPU with nodal and element shaders" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var coords_mem = [_]F{
        -0.5, -0.5, -1.0,
        0.5,  -0.5, -1.0,
        0.5,  0.5,  -1.0,
        -0.5, 0.5,  -1.0,
    };
    var connect_mem = [_]usize{ 0, 1, 2, 3 };
    const coords = luca.Coords.init(&coords_mem, 4);
    const connect = luca.Connect.init(&connect_mem, 1, 4);

    var nodal_field = try luca.Field.initAlloc(alloc, 1, 4, 1);
    nodal_field.array.set(&.{ 0, 0, 0 }, 0.0);
    nodal_field.array.set(&.{ 0, 1, 0 }, 1.0);
    nodal_field.array.set(&.{ 0, 2, 0 }, 1.0);
    nodal_field.array.set(&.{ 0, 3, 0 }, 0.0);

    const mesh = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = coords,
        .connect = connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .nodal = .{
            .field = nodal_field,
            .scaling = .auto,
            .output_gain = 100.0,
        } } },
    };

    const cam = luca.CameraInput{
        .pixels_num = .{ 64, 64 },
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -1.0 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = 40.0,
        .sub_sample = 2,
    };

    const cfg = rileygpu.RasterConfig{
        .save_strategy = .memory,
    };
    const dims = try rileygpu.calcAllFramesImageDims(&.{cam}, &.{mesh}, cfg);
    var images_arr = try rileygpu.lagomath.NDArray(F).initFlat(alloc, dims[0..]);

    try rileygpu.rasterIntoGPU(
        alloc,
        std.testing.io,
        &.{cam},
        &.{mesh},
        cfg,
        null,
        &images_arr,
    );

    // At x=0 (center between px 31 and 32), interpolated value is ~50.0.
    const left_val = images_arr.get(&.{ 0, 0, 0, 32, 24 });
    const right_val = images_arr.get(&.{ 0, 0, 0, 32, 40 });
    try std.testing.expect(left_val < right_val);
    try std.testing.expect(left_val > 10.0 and right_val < 90.0);
}
