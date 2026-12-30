// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Lagomath Namespace
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const vecstack = @import("vecstack.zig");
const matstack = @import("matstack.zig");
const matview = @import("matview.zig");
const ndarray = @import("ndarray.zig");
const matops = @import("matops.zig");

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const VecStack = vecstack.VecStack;
pub const MatStack = matstack.MatStack;
pub const MatView = matview.MatView;
pub const NDArray = ndarray.NDArray;
pub const Mat44Ops = matops.Mat44Ops;

pub fn initVec3(
    comptime T: type,
    val_x: T,
    val_y: T,
    val_z: T,
) VecStack(T, 3) {
    return .{ .vec = .{ val_x, val_y, val_z } };
}

pub fn initVec4(
    comptime T: type,
    val_x: T,
    val_y: T,
    val_z: T,
    val_w: T,
) VecStack(T, 4) {
    return .{ .vec = .{ val_x, val_y, val_z, val_w } };
}
