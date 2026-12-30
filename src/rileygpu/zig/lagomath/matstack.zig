// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Lagomath Stack Matrix
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const vecstack = @import("vecstack.zig");

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub fn MatStack(comptime T: type, comptime ROWS: usize, comptime COLS: usize) type {
    return struct {
        mat: [ROWS * COLS]T,

        const Self = @This();

        pub fn initZeros() Self {
            return .{ .mat = @splat(0) };
        }

        pub fn initIdentity() Self {
            comptime {
                if (ROWS != COLS) {
                    @compileError("initIdentity requires a square MatStack");
                }
            }
            var out = Self.initZeros();
            for (0..ROWS) |ii| {
                out.set(ii, ii, 1);
            }
            return out;
        }

        pub inline fn get(self: Self, row_idx: usize, col_idx: usize) T {
            return self.mat[row_idx * COLS + col_idx];
        }

        pub inline fn set(self: *Self, row_idx: usize, col_idx: usize, value: T) void {
            self.mat[row_idx * COLS + col_idx] = value;
        }

        pub fn transpose(self: Self) MatStack(T, COLS, ROWS) {
            var out = MatStack(T, COLS, ROWS).initZeros();
            for (0..ROWS) |rr| {
                for (0..COLS) |cc| {
                    out.set(cc, rr, self.get(rr, cc));
                }
            }
            return out;
        }

        pub fn getColVec(self: Self, col_idx: usize) vecstack.VecStack(T, ROWS) {
            var out: vecstack.VecStack(T, ROWS) = undefined;
            for (0..ROWS) |rr| {
                out.vec[rr] = self.get(rr, col_idx);
            }
            return out;
        }

        pub fn insertColVec(
            self: *Self,
            col_idx: usize,
            row_start: usize,
            comptime VEC_LEN: usize,
            col_vec: vecstack.VecStack(T, VEC_LEN),
        ) void {
            std.debug.assert(row_start + VEC_LEN <= ROWS);
            for (0..VEC_LEN) |ii| {
                self.set(row_start + ii, col_idx, col_vec.vec[ii]);
            }
        }

        pub fn insertSubMat(
            self: *Self,
            row_start: usize,
            col_start: usize,
            comptime SUB_ROWS: usize,
            comptime SUB_COLS: usize,
            sub_mat: MatStack(T, SUB_ROWS, SUB_COLS),
        ) void {
            std.debug.assert(row_start + SUB_ROWS <= ROWS);
            std.debug.assert(col_start + SUB_COLS <= COLS);
            for (0..SUB_ROWS) |rr| {
                for (0..SUB_COLS) |cc| {
                    self.set(row_start + rr, col_start + cc, sub_mat.get(rr, cc));
                }
            }
        }

        pub fn mulVec(
            self: Self,
            vec_in: vecstack.VecStack(T, COLS),
        ) vecstack.VecStack(T, ROWS) {
            var out = vecstack.VecStack(T, ROWS).initZeros();
            for (0..ROWS) |rr| {
                var accum: T = 0;
                for (0..COLS) |cc| {
                    accum += self.get(rr, cc) * vec_in.vec[cc];
                }
                out.vec[rr] = accum;
            }
            return out;
        }

        pub fn mulMat(
            self: Self,
            comptime OTHER_COLS: usize,
            other: MatStack(T, COLS, OTHER_COLS),
        ) MatStack(T, ROWS, OTHER_COLS) {
            var out = MatStack(T, ROWS, OTHER_COLS).initZeros();
            for (0..ROWS) |rr| {
                for (0..OTHER_COLS) |cc| {
                    var accum: T = 0;
                    for (0..COLS) |kk| {
                        accum += self.get(rr, kk) * other.get(kk, cc);
                    }
                    out.set(rr, cc, accum);
                }
            }
            return out;
        }
    };
}
