// --------------------------------------------------------------------------------------
// Riley GPU: Verification Suite — F Production Strip Folds (Multi-Root)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const luca = rileygpu.luca;
const maths = rileygpu.maths;
const F = maths.F;

const geometry_path = "gold/verif/fold_gate_geometry.csv";
const probes_path = "gold/verif/fold_gate_probes.csv";
const probes_per_case: usize = 5;
const sweep_geometry_path = "gold/verif/fold_sweep_geometry.csv";
const sweep_probes_path = "gold/verif/fold_sweep_probes.csv";
const probe_cols: usize = 11;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    if (F != f64) {
        return;
    }

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const geometries = try luca.csvio.loadScalarCsv2D(alloc, io, geometry_path);
    const probes = try luca.csvio.loadScalarCsv2D(alloc, io, probes_path);
    try std.testing.expectEqualSlices(usize, &.{ 18, 31 }, geometries.dims);
    try std.testing.expectEqualSlices(usize, &.{ 18 * probes_per_case, 11 }, probes.dims);

    for (0..geometries.dims[0]) |index| {
        const geometry = geometries.slice[index * 31 ..][0..31];
        const rows = probes.slice[index * probes_per_case * 11 ..][0 .. probes_per_case * 11];
        switch (@as(usize, @intFromFloat(geometry[0]))) {
            6 => try checkCase(.tri6, allocator, io, index, geometry, rows, 24),
            8 => try checkCase(.quad8, allocator, io, index, geometry, rows, 24),
            9 => try checkCase(.quad9, allocator, io, index, geometry, rows, 24),
            else => return error.InvalidFoldFixture,
        }
    }

    // Two polarities of the bilinear Quad4 fold.
    for ([_]F{ -1.0, 1.0 }, 18..) |polarity, index| {
        var geometry: [16]F = undefined;
        const focal: F = 100.0;
        geometry[3] = focal;
        const parents = luca.shapefun.parentNodeCoords(4);
        for (parents, 0..) |pt, ii| {
            const u_val = pt[0];
            const v_val = pt[1];
            geometry[4 + 3 * ii ..][0..3].* = .{
                20.0 * u_val * (v_val + 0.5) / focal,
                20.0 * polarity * v_val / focal,
                -(1.0 + 0.1 * u_val),
            };
        }
        const rays = [_][2]F{
            .{ 0.0, 20.0 },
            .{ 0.25, 5.0 },
            .{ -0.5, -0.4 },
            .{ -0.5, -0.01 },
            .{ -0.5, 0.01 },
        };
        const expected_counts = [_]F{ 0.0, 1.0, 2.0, 2.0, 0.0 };
        var rows: [probes_per_case][11]F = @splat(@splat(0.0));
        for (rays, &rows, expected_counts) |ray, *row, expected_count| {
            const w_val = ray[0];
            const x_val = ray[1];
            row[2] = x_val / focal;
            row[3] = -20.0 * polarity * w_val / focal;
            const a_c = 0.1 * w_val;
            const b_c = w_val + 0.5 - 0.1 * x_val / 20.0;
            const c_c = -x_val / 20.0;
            const disc = b_c * b_c - 4.0 * a_c * c_c;
            var count: usize = 0;
            if (disc >= 0.0) {
                const roots: []const F = if (a_c == 0.0)
                    &.{-c_c / b_c}
                else
                    &.{
                        (-b_c - @sqrt(disc)) / (2.0 * a_c),
                        (-b_c + @sqrt(disc)) / (2.0 * a_c),
                    };
                for (roots) |u_root| {
                    const depth = 1.0 + 0.1 * u_root;
                    const v_root = w_val * depth;
                    if (@abs(u_root) > 1.0 or @abs(v_root) > 1.0) {
                        continue;
                    }
                    row[5 + count * 3 ..][0..3].* = .{ depth, u_root, v_root };
                    count += 1;
                }
            }
            if (count == 2 and row[5] > row[8]) {
                std.mem.swap([3]F, row[5..8], row[8..11]);
            }
            row[4] = @floatFromInt(count);
            try std.testing.expectEqual(expected_count, row[4]);
        }
        try checkCase(
            .quad4,
            allocator,
            io,
            index,
            &geometry,
            @as(*const [probes_per_case * 11]F, @ptrCast(&rows)),
            24,
        );
    }

    try runSweep(alloc, allocator, io);
}

// --------------------------------------------------------------------------------------
// Internal Helpers
// --------------------------------------------------------------------------------------

fn runSweep(
    data_alloc: std.mem.Allocator,
    allocator: std.mem.Allocator,
    io: std.Io,
) !void {
    const geometries = try luca.csvio.loadScalarCsv2D(data_alloc, io, sweep_geometry_path);
    const probes = try luca.csvio.loadScalarCsv2D(data_alloc, io, sweep_probes_path);
    try std.testing.expectEqualSlices(usize, &.{ 54, 33 }, geometries.dims);
    try std.testing.expectEqualSlices(usize, &.{ 1096, probe_cols }, probes.dims);

    var cursor: usize = 0;
    for (0..geometries.dims[0]) |index| {
        const geometry = geometries.slice[index * 33 ..][0..33];
        const first = cursor;
        while (cursor < probes.dims[0]) : (cursor += 1) {
            const row = probes.slice[cursor * probe_cols ..][0..probe_cols];
            if (row[0] != @as(F, @floatFromInt(index))) {
                break;
            }
        }
        const rows = probes.slice[first * probe_cols .. cursor * probe_cols];
        switch (@as(usize, @intFromFloat(geometry[0]))) {
            6 => try checkCase(.tri6, allocator, io, index, geometry, rows, 40),
            8 => try checkCase(.quad8, allocator, io, index, geometry, rows, 40),
            9 => try checkCase(.quad9, allocator, io, index, geometry, rows, 40),
            else => return error.InvalidFoldFixture,
        }
    }
    try std.testing.expectEqual(probes.dims[0], cursor);
}

fn checkCase(
    comptime element: luca.MeshType,
    allocator: std.mem.Allocator,
    io: std.Io,
    index: usize,
    geometry: []const F,
    rows: []const F,
    crop: u32,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const node_count = comptime element.getNodesNum();
    const coords = try alloc.dupe(F, geometry[4..][0 .. 3 * node_count]);
    var connect: [node_count]usize = undefined;
    const parents = comptime luca.shapefun.parentNodeCoords(node_count);
    var fields = try luca.Field.initAlloc(alloc, 1, node_count, 4);

    for (parents, &connect, 0..) |parent, *node, ii| {
        node.* = ii;
        fields.array.set(&.{ 0, ii, 0 }, parent[0]);
        fields.array.set(&.{ 0, ii, 1 }, parent[1]);
        fields.array.set(&.{ 0, ii, 2 }, 1.0);
        fields.array.set(&.{ 0, ii, 3 }, -coords[3 * ii + 2]);
    }

    var stages: [1]luca.ShaderPipeStageInput = undefined;
    const mesh = luca.MeshInput{
        .mesh_type = element,
        .coords = luca.Coords.init(coords, node_count),
        .connect = luca.Connect.init(&connect, 1, node_count),
        .disp = null,
        .shaders = .{
            .multifield_pipe = luca.shaderops.identityMulti(
                4,
                .{ .nodal = .{ .field = fields } },
                &stages,
            ),
        },
    };

    const cameras = try alloc.alloc(luca.CameraInput, rows.len / probe_cols);
    const sample = crop / 2;
    const pixel_center = @as(F, @floatFromInt(sample)) + 0.5;
    const focal = geometry[3];

    for (cameras, 0..) |*cam, ii| {
        const row = rows[ii * probe_cols ..][0..probe_cols];
        cam.* = .{
            .pixels_num = .{ crop, crop },
            .pixels_size = .{ 1.0, 1.0 },
            .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
            .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -1.0 } },
            .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
            .focal_length = focal,
            .principal_point_px = .{
                pixel_center - focal * row[2],
                pixel_center - focal * row[3],
            },
            .sub_sample = 1,
            .render_format = .{ .multifield = 4 },
        };
    }

    const modes = [_]rileygpu.SolverMode{ .multiroot_fast, .multiroot_robust };
    for (modes) |mode| {
        const img_opt = try rileygpu.rasterGPU(
            alloc,
            io,
            cameras,
            &.{mesh},
            .{
                .save_strategy = .memory,
                .advanced = .{ .solver = .{ .mode = mode } },
            },
            null,
        );
        const image = img_opt orelse return error.NoImage;

        for (0..cameras.len) |ii| {
            const row = rows[ii * probe_cols ..][0..probe_cols];
            const expected_hit = row[4] != 0.0;
            const hit = image.get(&.{ ii, 0, 2, sample, sample }) != 0.0;
            errdefer std.debug.print(
                "F fixture {d} probe {d} mode {s}, roots={d}, hit={any}\n",
                .{ index, ii, @tagName(mode), row[4], hit },
            );
            try std.testing.expectEqual(expected_hit, hit);
            if (expected_hit) {
                try std.testing.expectApproxEqAbs(
                    row[6],
                    image.get(&.{ ii, 0, 0, sample, sample }),
                    2e-7,
                );
                try std.testing.expectApproxEqAbs(
                    row[7],
                    image.get(&.{ ii, 0, 1, sample, sample }),
                    2e-7,
                );
                try std.testing.expectApproxEqAbs(
                    row[5],
                    image.get(&.{ ii, 0, 3, sample, sample }),
                    1e-9,
                );
            }
        }
    }
}
