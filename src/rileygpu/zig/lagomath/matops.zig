// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Lagomath 4x4 Matrix Inverse
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const matstack = @import("matstack.zig");

// --------------------------------------------------------------------------------------
// Public Operations
// --------------------------------------------------------------------------------------

pub const Mat44Ops = struct {
    pub fn inv(comptime T: type, mat_in: matstack.MatStack(T, 4, 4)) matstack.MatStack(T, 4, 4) {
        var aug: [4][8]T = undefined;
        for (0..4) |rr| {
            for (0..4) |cc| {
                aug[rr][cc] = mat_in.get(rr, cc);
                aug[rr][cc + 4] = if (rr == cc) 1.0 else 0.0;
            }
        }

        for (0..4) |col_idx| {
            var pivot_row = col_idx;
            var pivot_abs = @abs(aug[col_idx][col_idx]);
            for (col_idx + 1..4) |rr| {
                const candidate = @abs(aug[rr][col_idx]);
                if (candidate > pivot_abs) {
                    pivot_abs = candidate;
                    pivot_row = rr;
                }
            }
            if (pivot_row != col_idx) {
                for (0..8) |cc| {
                    const tmp = aug[col_idx][cc];
                    aug[col_idx][cc] = aug[pivot_row][cc];
                    aug[pivot_row][cc] = tmp;
                }
            }
            const inv_pivot = 1.0 / aug[col_idx][col_idx];
            for (0..8) |cc| {
                aug[col_idx][cc] *= inv_pivot;
            }
            for (0..4) |rr| {
                if (rr == col_idx) {
                    continue;
                }
                const factor = aug[rr][col_idx];
                for (0..8) |cc| {
                    aug[rr][cc] -= factor * aug[col_idx][cc];
                }
            }
        }

        var out = matstack.MatStack(T, 4, 4).initZeros();
        for (0..4) |rr| {
            for (0..4) |cc| {
                out.set(rr, cc, aug[rr][cc + 4]);
            }
        }
        return out;
    }
};
