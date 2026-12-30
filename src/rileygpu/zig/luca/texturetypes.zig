// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Texture Types
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const TexSamp = enum(u8) {
    nearest = 0,
    linear = 1,
    cubic_catmull_rom = 2,
    cubic_mitchell_netravali = 3,
    cubic_bspline = 4,
};

pub const TexSampMode = enum(u8) {
    direct = 0,
    lut_lerp = 1,
};

pub const TexSampConfig = struct {
    sample: TexSamp = .cubic_catmull_rom,
    mode: TexSampMode = .direct,
};

pub fn TexDataFix(comptime T: type, comptime CHANNELS: usize) type {
    return struct {
        array: lagomath.NDArray(T),
        rows_num: usize,
        cols_num: usize,

        const Self = @This();
        pub const Storage = T;
        pub const channels = CHANNELS;

        pub fn init(
            outer_alloc: std.mem.Allocator,
            rows_num: usize,
            cols_num: usize,
        ) !Self {
            const dims = [3]usize{ CHANNELS, rows_num, cols_num };
            const array = try lagomath.NDArray(T).initFlat(outer_alloc, dims[0..]);
            return .{
                .array = array,
                .rows_num = rows_num,
                .cols_num = cols_num,
            };
        }

        pub fn deinit(self: *Self, outer_alloc: std.mem.Allocator) void {
            outer_alloc.free(self.array.slice);
            self.array.deinit(outer_alloc);
        }

        pub inline fn setVal(
            self: *Self,
            ch_idx: usize,
            row_idx: usize,
            col_idx: usize,
            value: T,
        ) void {
            self.array.set(&.{ ch_idx, row_idx, col_idx }, value);
        }

        pub inline fn getVal(
            self: Self,
            ch_idx: usize,
            row_idx: usize,
            col_idx: usize,
        ) F {
            const raw = self.array.get(&.{ ch_idx, row_idx, col_idx });
            return switch (@typeInfo(T)) {
                .int => @as(F, @floatFromInt(raw)),
                .float => @as(F, @floatCast(raw)),
                else => @compileError("Unsupported texture storage type"),
            };
        }
    };
}
