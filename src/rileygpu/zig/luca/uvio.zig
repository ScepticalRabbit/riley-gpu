// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca UV Map & I/O
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const csvio = @import("csvio.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const UVMap = struct {
    array: lagomath.NDArray(F),
    buff: []F,

    const Self = @This();

    pub fn init(outer_alloc: std.mem.Allocator, nodes_num: usize) !Self {
        const buff = try outer_alloc.alloc(F, nodes_num * 2);
        @memset(buff, 0.0);
        const dims = [2]usize{ nodes_num, 2 };
        const array = try lagomath.NDArray(F).init(outer_alloc, buff, dims[0..]);
        return .{
            .array = array,
            .buff = buff,
        };
    }

    pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
        self.array.deinit(outer_alloc);
        outer_alloc.free(self.buff);
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn loadUVs(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    file_path: []const u8,
) !lagomath.NDArray(F) {
    const uv_arr = try csvio.loadScalarCsv2D(outer_alloc, user_io, file_path);
    if (uv_arr.dims.len != 2 or uv_arr.dims[1] != 2) {
        outer_alloc.free(uv_arr.slice);
        uv_arr.deinit(outer_alloc);
        return error.InvalidCsvFormat;
    }
    return uv_arr;
}

pub fn loadUVMap(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    file_path: []const u8,
) !UVMap {
    const uv_arr = try loadUVs(outer_alloc, user_io, file_path);
    return .{
        .array = uv_arr,
        .buff = uv_arr.slice,
    };
}
