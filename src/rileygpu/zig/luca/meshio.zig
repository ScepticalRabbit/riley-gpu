// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Mesh I/O
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const csvio = @import("csvio.zig");
const meshtypes = @import("meshtypes.zig");
const fieldtypes = @import("fieldtypes.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const SimData = struct {
    coords: meshtypes.Coords,
    connect: meshtypes.Connect,
    field: ?fieldtypes.Field = null,
    disp: ?fieldtypes.Field = null,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn parseCoords(
    outer_alloc: std.mem.Allocator,
    csv_lines: *const std.ArrayList([]const u8),
) !meshtypes.Coords {
    const coord_count = csv_lines.items.len;
    var coords = try meshtypes.Coords.initAlloc(outer_alloc, coord_count);

    for (csv_lines.items, 0..) |line_str, ii| {
        var split_iter = std.mem.splitScalar(u8, line_str, ',');
        var col_idx: usize = 0;
        while (split_iter.next()) |num_str| {
            if (col_idx >= 3) {
                break;
            }
            const clean = std.mem.trim(u8, num_str, " \t\r");
            const num_val = try std.fmt.parseFloat(F, clean);
            coords.mat.set(ii, col_idx, num_val);
            col_idx += 1;
        }
    }

    return coords;
}

pub fn parseConnect(
    outer_alloc: std.mem.Allocator,
    csv_lines: *const std.ArrayList([]const u8),
) !meshtypes.Connect {
    const elem_count = csv_lines.items.len;
    var nodes_per_elem: usize = 0;
    var count_iter = std.mem.splitScalar(u8, csv_lines.items[0], ',');
    while (count_iter.next()) |_| {
        nodes_per_elem += 1;
    }

    const connect = try meshtypes.Connect.initAlloc(
        outer_alloc,
        elem_count,
        nodes_per_elem,
    );

    for (csv_lines.items, 0..) |line_str, ee| {
        var split_iter = std.mem.splitScalar(u8, line_str, ',');
        var local_node: usize = 0;
        while (split_iter.next()) |num_str| {
            const clean = std.mem.trim(u8, num_str, " \t\r");
            const num_f = try std.fmt.parseFloat(F, clean);
            const num_idx: usize = @intFromFloat(num_f);
            connect.table_mem[ee * nodes_per_elem + local_node] = num_idx;
            local_node += 1;
        }
    }

    return connect;
}

pub fn parseField(
    csv_lines: *const std.ArrayList([]const u8),
    field_idx: usize,
    field: *fieldtypes.Field,
) !void {
    for (csv_lines.items, 0..) |line_str, nn| {
        var split_iter = std.mem.splitScalar(u8, line_str, ',');
        var tt: usize = 0;
        while (split_iter.next()) |num_str| {
            const clean = std.mem.trim(u8, num_str, " \t\r");
            const num_val = try std.fmt.parseFloat(F, clean);
            field.array.set(&.{ tt, nn, field_idx }, num_val);
            tt += 1;
        }
    }
}

pub fn loadSimData(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    coords_path: []const u8,
    connect_path: []const u8,
    field_paths: ?[]const []const u8,
    disp_paths: ?[]const []const u8,
) !SimData {
    var coords_lines = try csvio.loadCsvLines(outer_alloc, user_io, coords_path);
    defer coords_lines.deinit(outer_alloc);
    const coords = try parseCoords(outer_alloc, &coords_lines);

    var connect_lines = try csvio.loadCsvLines(outer_alloc, user_io, connect_path);
    defer connect_lines.deinit(outer_alloc);
    const connect = try parseConnect(outer_alloc, &connect_lines);

    const field_opt = try loadFieldCsvGroup(outer_alloc, user_io, field_paths);
    const disp_opt = try loadFieldCsvGroup(outer_alloc, user_io, disp_paths);

    return .{
        .coords = coords,
        .connect = connect,
        .field = field_opt,
        .disp = disp_opt,
    };
}

fn loadFieldCsvGroup(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    paths_opt: ?[]const []const u8,
) !?fieldtypes.Field {
    const paths = paths_opt orelse return null;
    if (paths.len == 0) {
        return null;
    }

    var first_lines = try csvio.loadCsvLines(outer_alloc, user_io, paths[0]);
    defer first_lines.deinit(outer_alloc);

    var time_n: usize = 0;
    var time_iter = std.mem.splitScalar(u8, first_lines.items[0], ',');
    while (time_iter.next()) |_| {
        time_n += 1;
    }

    var field = try fieldtypes.Field.initAlloc(
        outer_alloc,
        time_n,
        first_lines.items.len,
        @intCast(paths.len),
    );
    try parseField(&first_lines, 0, &field);

    for (paths[1..], 1..) |path, ff| {
        var comp_lines = try csvio.loadCsvLines(outer_alloc, user_io, path);
        defer comp_lines.deinit(outer_alloc);
        try parseField(&comp_lines, ff, &field);
    }

    return field;
}
