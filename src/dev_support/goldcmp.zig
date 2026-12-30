// --------------------------------------------------------------------------------------
// Riley GPU: Gold Comparison & Test Support Helpers
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const luca = rileygpu.luca;
const lm = rileygpu.lm;
const F = rileygpu.maths.F;

// --------------------------------------------------------------------------------------
// Public Constants
// --------------------------------------------------------------------------------------

pub const REL_TOL: F = if (F == f32) 1.0e-3 else 1.0e-6;
pub const ABS_TOL: F = if (F == f32) 1.0e-3 else 1.0e-6;

pub const default_pixel_size = [2]F{ @floatCast(5.3e-6), @floatCast(5.3e-6) };
pub const default_focal_length: F = @floatCast(50.0e-3);

// --------------------------------------------------------------------------------------
// Public Functions
// --------------------------------------------------------------------------------------

pub fn isValidOneElemFrame(
    case_name: []const u8,
    mesh_type: luca.MeshType,
    frame_idx: usize,
) bool {
    if (std.mem.eql(u8, case_name, "distort_bulge")) {
        return switch (mesh_type) {
            .tri6 => frame_idx <= 8,
            .quad8, .quad9 => frame_idx >= 2 and frame_idx <= 10,
            else => true,
        };
    }
    if (std.mem.eql(u8, case_name, "distort_tan")) {
        return frame_idx >= 2 and frame_idx <= 10;
    }
    return true;
}

pub fn isApproxEqual(val_a: F, val_b: F, rel_tol: F, abs_tol: F) bool {
    if (val_a == val_b) {
        return true;
    }
    const diff = @abs(val_a - val_b);
    if (diff <= abs_tol) {
        return true;
    }
    const largest = @max(@abs(val_a), @abs(val_b));
    return (diff / largest) <= rel_tol;
}

pub fn compareFrameToGoldFimgAllowEdgePixels(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    result_arr: *const lm.NDArray(F),
    cam_idx: usize,
    frame_idx: usize,
    channel_start: usize,
    channels_num: usize,
    gold_path: []const u8,
    rel_tol: F,
    abs_tol: F,
    max_allowed_mismatches: usize,
) !void {
    const gold_arr = try luca.imageio.loadFIMG(outer_alloc, user_io, gold_path);
    defer {
        outer_alloc.free(gold_arr.slice);
        gold_arr.deinit(outer_alloc);
    }

    if (gold_arr.dims[0] != channels_num) {
        return error.GoldChannelMismatch;
    }
    const rows_num = gold_arr.dims[1];
    const cols_num = gold_arr.dims[2];

    var mismatch_count: usize = 0;
    var max_diff: F = 0.0;
    var first_rr: usize = 0;
    var first_cc: usize = 0;
    var first_ch: usize = 0;
    var first_actual: F = 0.0;
    var first_gold: F = 0.0;
    var last_rr: usize = 0;
    var last_cc: usize = 0;

    for (0..channels_num) |ch| {
        for (0..rows_num) |rr| {
            for (0..cols_num) |cc| {
                const actual = result_arr.get(&.{
                    cam_idx,
                    frame_idx,
                    channel_start + ch,
                    rr,
                    cc,
                });
                const expected = gold_arr.get(&.{ ch, rr, cc });
                if (!isApproxEqual(actual, expected, rel_tol, abs_tol)) {
                    const diff = @abs(actual - expected);
                    if (mismatch_count == 0) {
                        first_ch = ch;
                        first_rr = rr;
                        first_cc = cc;
                        first_actual = actual;
                        first_gold = expected;
                    }
                    last_rr = rr;
                    last_cc = cc;
                    if (diff > max_diff) {
                        max_diff = diff;
                    }
                    mismatch_count += 1;
                }
            }
        }
    }

    if (mismatch_count > max_allowed_mismatches) {
        std.debug.print(
            "\nGOLD MISMATCH ({s}): {d} pixels differ (allowed {d}), max_diff={e}, " ++
                "first at (ch={d}, row={d}, col={d}) actual={d} gold={d}, " ++
                "last at (row={d}, col={d})\n",
            .{
                gold_path,
                mismatch_count,
                max_allowed_mismatches,
                max_diff,
                first_ch,
                first_rr,
                first_cc,
                first_actual,
                first_gold,
                last_rr,
                last_cc,
            },
        );
        return error.GoldComparisonFailed;
    }
}

pub fn compareFrameToGoldFimg(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    result_arr: *const lm.NDArray(F),
    cam_idx: usize,
    frame_idx: usize,
    channel_start: usize,
    channels_num: usize,
    gold_path: []const u8,
    rel_tol: F,
    abs_tol: F,
) !void {
    return compareFrameToGoldFimgAllowEdgePixels(
        outer_alloc,
        user_io,
        result_arr,
        cam_idx,
        frame_idx,
        channel_start,
        channels_num,
        gold_path,
        rel_tol,
        abs_tol,
        0,
    );
}
