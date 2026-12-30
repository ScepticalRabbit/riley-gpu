// --------------------------------------------------------------------------------------
// Riley GPU: Verification Suite — Distortion Oracle & GPU Distorted Reprojection (A2/C2)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const luca = rileygpu.luca;
const cm = luca.cameramodels;
const maths = rileygpu.maths;
const F = maths.F;

const cases_path = "gold/verif/distortion_oracle_cases.csv";
const points_path = "gold/verif/distortion_oracle_points.csv";
const jacobians_path = "gold/verif/distortion_oracle_jacobians.csv";
const case_cols_num: usize = 90;
const points_cols_num: usize = 8;
const jac_cols_num: usize = 8;
const brown_start: usize = 4;
const coeffs_start: usize = 18;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    if (F == f64) {
        try runOracleCsvSuite(allocator, io);
    }
    try runGpuDistortedRenderReprojection(allocator, io);
}

// --------------------------------------------------------------------------------------
// Oracle CSV Verification
// --------------------------------------------------------------------------------------

fn buildPoly(row: []const F) !luca.PolyMap {
    const degree: u8 = @intFromFloat(row[2]);
    const mode: luca.PolyMode = switch (@as(u8, @intFromFloat(row[3]))) {
        0 => .coordinate,
        1 => .displacement,
        else => return error.InvalidPolyMode,
    };
    const count = 2 * cm.polyTermCount(degree);
    return luca.PolyMap.init(degree, mode, row[coeffs_start..][0..count]);
}

fn buildBrown(row: []const F) luca.BrownConParams {
    return .{
        .k1 = row[brown_start + 0],
        .k2 = row[brown_start + 1],
        .k3 = row[brown_start + 4],
        .p1 = row[brown_start + 2],
        .p2 = row[brown_start + 3],
    };
}

fn buildBrownExt(row: []const F) luca.BrownConExtParams {
    return .{
        .k1 = row[brown_start + 0],
        .k2 = row[brown_start + 1],
        .k3 = row[brown_start + 4],
        .k4 = row[brown_start + 5],
        .k5 = row[brown_start + 6],
        .k6 = row[brown_start + 7],
        .p1 = row[brown_start + 2],
        .p2 = row[brown_start + 3],
        .s1 = row[brown_start + 8],
        .s2 = row[brown_start + 9],
        .s3 = row[brown_start + 10],
        .s4 = row[brown_start + 11],
        .tau_x = row[brown_start + 12],
        .tau_y = row[brown_start + 13],
    };
}

fn buildModel(row: []const F) !luca.DistortModel {
    const model_tag: u8 = @intFromFloat(row[1]);
    const params: luca.DistortParams = switch (model_tag) {
        0 => .none,
        1 => .{ .brown_con = buildBrown(row) },
        2 => .{ .brown_con_ext = buildBrownExt(row) },
        3 => .{ .poly = try buildPoly(row) },
        4 => .{ .brown_con_poly = .{
            .brown_con = buildBrown(row),
            .poly = try buildPoly(row),
        } },
        5 => .{ .brown_con_ext_poly = .{
            .brown_con_ext = buildBrownExt(row),
            .poly = try buildPoly(row),
        } },
        else => return error.InvalidOracleModel,
    };
    return luca.DistortModel.init(params);
}

fn runOracleCsvSuite(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const cases = try luca.csvio.loadScalarCsv2D(alloc, io, cases_path);
    const points = try luca.csvio.loadScalarCsv2D(alloc, io, points_path);
    const jacobians = try luca.csvio.loadScalarCsv2D(alloc, io, jacobians_path);

    for (0..points.dims[0]) |rr| {
        const pt_row = points.slice[rr * points_cols_num ..][0..points_cols_num];
        const case_id: usize = @intFromFloat(pt_row[0]);
        const case_row = cases.slice[case_id * case_cols_num ..][0..case_cols_num];
        const model = try buildModel(case_row);

        const actual_obs = cm.fordDistortModelScal(model, pt_row[2], pt_row[3]);
        try std.testing.expectApproxEqAbs(pt_row[4], actual_obs.x, 5.0e-12);
        try std.testing.expectApproxEqAbs(pt_row[5], actual_obs.y, 5.0e-12);

        const recovered = try cm.invDistortModelScal(model, pt_row[4], pt_row[5]);
        try std.testing.expectApproxEqAbs(pt_row[6], recovered.x, 2.0e-5);
        try std.testing.expectApproxEqAbs(pt_row[7], recovered.y, 2.0e-5);
    }

    for (0..jacobians.dims[0]) |rr| {
        const jac_row = jacobians.slice[rr * jac_cols_num ..][0..jac_cols_num];
        const case_id: usize = @intFromFloat(jac_row[0]);
        const case_row = cases.slice[case_id * case_cols_num ..][0..case_cols_num];
        const model = try buildModel(case_row);

        const res: cm.DistortFordJacResult = switch (model) {
            .none => .{ .coords = .{ .x = jac_row[2], .y = jac_row[3] }, .jac = luca.Mat22F.initIdentity() },
            .brown_con => |bc| cm.BrownCon.fordWithJac(bc, jac_row[2], jac_row[3]),
            .brown_con_ext => |bce| bce.fordWithJac(jac_row[2], jac_row[3]),
            .poly => |pm| pm.fordWithJac(jac_row[2], jac_row[3]),
            .brown_con_poly => |bcp| bcp.fordWithJac(jac_row[2], jac_row[3]),
            .brown_con_ext_poly => |bcep| bcep.fordWithJac(jac_row[2], jac_row[3]),
        };
        try std.testing.expectApproxEqAbs(jac_row[4], res.jac.get(0, 0), 2.0e-8);
        try std.testing.expectApproxEqAbs(jac_row[5], res.jac.get(0, 1), 2.0e-8);
        try std.testing.expectApproxEqAbs(jac_row[6], res.jac.get(1, 0), 2.0e-8);
        try std.testing.expectApproxEqAbs(jac_row[7], res.jac.get(1, 1), 2.0e-8);
    }
}

// --------------------------------------------------------------------------------------
// End-to-End GPU Distorted Material Reprojection (A2/C2)
// --------------------------------------------------------------------------------------

fn runGpuDistortedRenderReprojection(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // Quad8 planar element at z = -1.0 storing world (x, y, 1) as a 3-channel nodal field.
    const parents = comptime luca.shapefun.parentNodeCoords(8);
    var coords = try luca.Coords.initAlloc(alloc, 8);
    var connect = try luca.Connect.initAlloc(alloc, 1, 8);
    var field = try luca.Field.initAlloc(alloc, 1, 8, 3);

    for (parents, 0..) |pt, nn| {
        const wx: F = pt[0] * 0.45;
        const wy: F = pt[1] * 0.45;
        coords.mat.set(nn, 0, wx);
        coords.mat.set(nn, 1, wy);
        coords.mat.set(nn, 2, -1.0);
        connect.table_mem[nn] = nn;
        field.array.set(&.{ 0, nn, 0 }, wx);
        field.array.set(&.{ 0, nn, 1 }, wy);
        field.array.set(&.{ 0, nn, 2 }, 1.0);
    }

    var stages: [1]luca.ShaderPipeStageInput = undefined;
    const mesh = luca.MeshInput{
        .mesh_type = .quad8,
        .coords = coords,
        .connect = connect,
        .disp = null,
        .shaders = .{
            .multifield_pipe = luca.shaderops.identityMulti(
                3,
                .{ .nodal = .{ .field = field } },
                &stages,
            ),
        },
    };

    const distort_cases = [_]luca.DistortParams{
        .{ .brown_con = .{ .k1 = -0.18, .k2 = 0.04, .p1 = 0.002, .p2 = -0.0015 } },
        .{ .brown_con_ext = .{
            .k1 = -0.12,
            .k2 = 0.02,
            .k4 = 0.01,
            .p1 = 0.001,
            .s1 = 0.0005,
            .tau_x = 0.03,
            .tau_y = -0.02,
        } },
    };

    const focal_px: F = 80.0;
    const pp_x: F = 40.0;
    const pp_y: F = 40.0;
    const tol_val: F = if (F == f64) 1e-9 else 1e-4;

    for (distort_cases) |dist_params| {
        const cam = luca.CameraInput{
            .pixels_num = .{ 80, 80 },
            .pixels_size = .{ 1.0, 1.0 },
            .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
            .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -1.0 } },
            .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
            .focal_length = focal_px,
            .principal_point_px = .{ pp_x, pp_y },
            .sub_sample = 1,
            .distort = dist_params,
            .render_format = .{ .multifield = 3 },
        };
        const model = try luca.DistortModel.init(dist_params);

        const img_opt = try rileygpu.rasterGPU(
            alloc,
            io,
            &.{cam},
            &.{mesh},
            .{ .save_strategy = .memory },
            null,
        );
        const img = img_opt orelse return error.NoImage;

        var hit_count: usize = 0;
        for (0..80) |yy| {
            for (0..80) |xx| {
                const cov = img.get(&.{ 0, 0, 2, yy, xx });
                if (cov == 0.0) {
                    continue;
                }
                const obs_x = @as(F, @floatFromInt(xx)) + 0.5;
                const obs_y = @as(F, @floatFromInt(yy)) + 0.5;
                const nx_d = (obs_x - pp_x) / focal_px;
                const ny_d = (obs_y - pp_y) / focal_px;
                const ideal_norm = try cm.invDistortModelScal(model, nx_d, ny_d);
                // At z = -1, world x = ideal_norm.x, world y = -ideal_norm.y.
                const expected_wx = ideal_norm.x;
                const expected_wy = -ideal_norm.y;
                try std.testing.expectApproxEqAbs(
                    expected_wx,
                    img.get(&.{ 0, 0, 0, yy, xx }),
                    tol_val,
                );
                try std.testing.expectApproxEqAbs(
                    expected_wy,
                    img.get(&.{ 0, 0, 1, yy, xx }),
                    tol_val,
                );
                hit_count += 1;
            }
        }
        try std.testing.expect(hit_count > 500);
    }
}
