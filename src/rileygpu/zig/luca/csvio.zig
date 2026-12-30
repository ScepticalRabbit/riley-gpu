// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca CSV I/O
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn loadCsvLines(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    file_path: []const u8,
) !std.ArrayList([]const u8) {
    const cwd = std.Io.Dir.cwd();
    const raw_bytes = try cwd.readFileAlloc(
        user_io,
        file_path,
        outer_alloc,
        .unlimited,
    );

    var lines = std.ArrayList([]const u8).empty;
    errdefer lines.deinit(outer_alloc);

    var line_iter = std.mem.splitScalar(u8, raw_bytes, '\n');
    while (line_iter.next()) |raw_line| {
        const trimmed = std.mem.trim(u8, raw_line, " \t\r");
        if (trimmed.len == 0) {
            continue;
        }
        try lines.append(outer_alloc, trimmed);
    }

    return lines;
}

pub fn loadScalarCsv2D(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    file_path: []const u8,
) !lagomath.NDArray(F) {
    var lines = try loadCsvLines(outer_alloc, user_io, file_path);
    defer lines.deinit(outer_alloc);

    if (lines.items.len == 0) {
        return error.EmptyCsvFile;
    }

    var cols_num: usize = 0;
    var first_iter = std.mem.splitScalar(u8, lines.items[0], ',');
    while (first_iter.next()) |_| {
        cols_num += 1;
    }

    const rows_num = lines.items.len;
    const dims = [2]usize{ rows_num, cols_num };
    var arr = try lagomath.NDArray(F).initFlat(outer_alloc, dims[0..]);

    for (lines.items, 0..) |line_str, rr| {
        var col_iter = std.mem.splitScalar(u8, line_str, ',');
        var cc: usize = 0;
        while (col_iter.next()) |tok| {
            const clean = std.mem.trim(u8, tok, " \t\r");
            const val = try std.fmt.parseFloat(F, clean);
            arr.slice[rr * cols_num + cc] = val;
            cc += 1;
        }
    }

    return arr;
}
