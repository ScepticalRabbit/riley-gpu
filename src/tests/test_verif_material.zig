// --------------------------------------------------------------------------------------
// Riley GPU: Verification Suite — Analytic Material Reprojection (A1/C1)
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
        luca.MeshType.tri6,
        luca.MeshType.quad4,
        luca.MeshType.quad8,
        luca.MeshType.quad9,
    }) |mesh_type| {
        try checkPerspectiveTiltNodal(mesh_type, allocator, io);
    }
}

// --------------------------------------------------------------------------------------
// Internal Verification Cases
// --------------------------------------------------------------------------------------

/// Verify perspective-correct nodal interpolation on a tilted element where z varies
/// across the element surface.
fn checkPerspectiveTiltNodal(
    comptime MT: luca.MeshType,
    allocator: std.mem.Allocator,
    io: std.Io,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const N = comptime MT.getNodesNum();
    const ref_pts = comptime luca.shapefun.parentNodeCoords(N);

    var coords = try luca.Coords.initAlloc(alloc, N);
    var connect = try luca.Connect.initAlloc(alloc, 1, N);
    var field = try luca.Field.initAlloc(alloc, 1, N, 1);

    // Plane: z(x, y) = -1.5 + 0.35 * x - 0.20 * y (tilted in 3D!)
    // Analytic nodal field: g(x, y) = 1.25 + 2.0 * x - 1.0 * y
    const a_z: F = 0.35;
    const b_z: F = -0.20;
    const c_z: F = -1.5;

    for (0..N) |nn| {
        const wx: F = if (N == 3 or N == 6)
            (ref_pts[nn][0] - 0.35) * 0.9
        else
            ref_pts[nn][0] * 0.45;
        const wy: F = if (N == 3 or N == 6)
            (ref_pts[nn][1] - 0.35) * 0.9
        else
            ref_pts[nn][1] * 0.45;
        const wz: F = c_z + a_z * wx + b_z * wy;

        coords.mat.set(nn, 0, wx);
        coords.mat.set(nn, 1, wy);
        coords.mat.set(nn, 2, wz);
        connect.table_mem[nn] = nn;

        const field_val: F = 1.25 + 2.0 * wx - 1.0 * wy;
        field.array.set(&.{ 0, nn, 0 }, field_val);
    }

    const mesh = luca.MeshInput{
        .mesh_type = MT,
        .coords = coords,
        .connect = connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .nodal = .{
            .field = field,
            .scaling = .none,
        } } },
    };

    const focal_px: F = 60.0;
    const principal_x: F = 40.0;
    const principal_y: F = 40.0;
    const cam = luca.CameraInput{
        .pixels_num = .{ 80, 80 },
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -1.5 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = focal_px,
        .principal_point_px = .{ principal_x, principal_y },
        .sub_sample = 1,
        .background_value = -999.0,
    };

    const img_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{ .save_strategy = .memory },
        null,
    );
    const img = img_opt orelse return error.NoImage;

    // Intersect every hit pixel's ray with the exact analytic plane z = c_z + a_z*x + b_z*y.
    // Ray from origin: (x, y, z) = t * (u, v, -1) where u = (px - pp_x)/f, v = -(py - pp_y)/f.
    // -t = c_z + t * (a_z * u + b_z * v)  =>  t = -c_z / (1 + a_z * u + b_z * v).
    const tol_val: F = if (F == f64) 1e-10 else 1e-4;
    var hit_count: usize = 0;
    for (0..80) |yy| {
        for (0..80) |xx| {
            const actual = img.get(&.{ 0, 0, 0, yy, xx });
            if (actual < -500.0) {
                continue;
            }
            const px_center = @as(F, @floatFromInt(xx)) + 0.5;
            const py_center = @as(F, @floatFromInt(yy)) + 0.5;
            const ray_u = (px_center - principal_x) / focal_px;
            const ray_v = -(py_center - principal_y) / focal_px;
            const t_hit = -c_z / (1.0 + a_z * ray_u + b_z * ray_v);
            const hit_x = t_hit * ray_u;
            const hit_y = t_hit * ray_v;
            const expected = 1.25 + 2.0 * hit_x - 1.0 * hit_y;
            try std.testing.expectApproxEqAbs(expected, actual, tol_val);
            hit_count += 1;
        }
    }
    try std.testing.expect(hit_count > 50);
}
