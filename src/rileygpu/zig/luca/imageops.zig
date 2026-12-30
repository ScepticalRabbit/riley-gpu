// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Image Operations
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const F = buildconfig.F;
const tol = buildconfig.config.tol;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const ScaleStrategy = union(enum) {
    none,
    auto,
    fixed: [2]F,
    frac: [2]F,
};

pub const ScalingParams = struct {
    min: F,
    range: F,
};

pub const ScaleFactors = struct {
    mul: F,
    add: F,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn getScaleMax(bits: ?u8) F {
    if (bits) |bit_count| {
        const max_u32 = (@as(u32, 1) << @as(u5, @intCast(bit_count))) - 1;
        return @as(F, @floatFromInt(max_u32));
    }
    return 1.0;
}

pub fn getScaleFactors(
    strategy: ScaleStrategy,
    bits: ?u8,
    params: ScalingParams,
) ScaleFactors {
    if (strategy == .none) {
        return .{ .mul = 1.0, .add = 0.0 };
    }

    var mul: F = 1.0 / params.range;
    var add: F = -params.min / params.range;

    switch (strategy) {
        .frac => |frac_bounds| {
            const span = frac_bounds[1] - frac_bounds[0];
            mul = span / params.range;
            add = frac_bounds[0] - params.min * span / params.range;
        },
        else => {},
    }

    if (bits) |bit_count| {
        const scale_max = getScaleMax(bit_count);
        mul *= scale_max;
        add *= scale_max;
    }

    return .{ .mul = mul, .add = add };
}

pub fn calcScalingParamsSlice(
    values: []const F,
    strategy: ScaleStrategy,
) ScalingParams {
    switch (strategy) {
        .none => return .{ .min = 0.0, .range = 1.0 },
        .fixed => |bounds| {
            const span = bounds[1] - bounds[0];
            const safe_span = if (@abs(span) <= tol.image.auto_scale_range) 1.0 else span;
            return .{ .min = bounds[0], .range = safe_span };
        },
        .auto, .frac => {
            var val_min: F = std.math.inf(F);
            var val_max: F = -std.math.inf(F);
            for (values) |val| {
                if (val < val_min) {
                    val_min = val;
                }
                if (val > val_max) {
                    val_max = val;
                }
            }
            if (!std.math.isFinite(val_min) or !std.math.isFinite(val_max)) {
                return .{ .min = 0.0, .range = 1.0 };
            }
            const span = val_max - val_min;
            if (span <= tol.image.auto_scale_range) {
                return .{ .min = val_min, .range = 1.0 };
            }
            return .{ .min = val_min, .range = span };
        },
    }
}

pub fn initImageBatchArray(
    outer_alloc: std.mem.Allocator,
    img_dims: [5]usize,
) !lagomath.NDArray(F) {
    return try lagomath.NDArray(F).initFlat(outer_alloc, img_dims[0..]);
}
