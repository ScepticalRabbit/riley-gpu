// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Lagomath Matrix View
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub fn MatView(comptime T: type) type {
    return struct {
        slice: []T,
        rows_num: usize,
        cols_num: usize,

        const Self = @This();

        pub fn init(mem: []T, rows_num: usize, cols_num: usize) Self {
            std.debug.assert(mem.len == rows_num * cols_num);
            return .{
                .slice = mem,
                .rows_num = rows_num,
                .cols_num = cols_num,
            };
        }

        pub inline fn get(self: Self, row_idx: usize, col_idx: usize) T {
            return self.slice[row_idx * self.cols_num + col_idx];
        }

        pub inline fn set(self: *Self, row_idx: usize, col_idx: usize, value: T) void {
            self.slice[row_idx * self.cols_num + col_idx] = value;
        }

        pub inline fn getSlice(self: Self, row_idx: usize) []T {
            const start_idx = row_idx * self.cols_num;
            return self.slice[start_idx .. start_idx + self.cols_num];
        }
    };
}
