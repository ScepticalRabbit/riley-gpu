// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Function Shader Types
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const buildconfig = @import("../buildconfig.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const FuncCoordMode = enum {
    uv,
    para,
    world_reference,
    world_deformed,
};

pub const FuncShaderBuiltin = enum {
    constant,
    linear,
    quadratic,
    sinusoidal,
    sinusoidal_approx,
    checker,
    checker_smooth,
    lambertian_normal_z,
    eggbox,
};

pub const ConstantParams = struct {
    value: F = 0.5,
    value_rgb: [3]F = .{ 0.2, 0.5, 0.8 },
};

pub const LinearParams = struct {
    coeffs: [3]F = .{ 0.5, 0.25, 0.2 },
    coeffs_rgb: [3][3]F = .{
        .{ 0.5, 0.25, 0.0 },
        .{ 0.5, 0.0, 0.25 },
        .{ 0.5, 0.15, -0.15 },
    },
};

pub const CheckerParams = struct {
    low: F = 0.0,
    high: F = 1.0,
    low_rgb: [3]F = .{ 0.1, 0.1, 0.1 },
    high_rgb: [3]F = .{ 0.9, 0.9, 0.9 },
};

pub const FuncShaderSettings = union(enum) {
    none,
    constant: ConstantParams,
    linear: LinearParams,
    checker: CheckerParams,
};

pub const FuncShaderParams = struct {
    coord_scale: [2]F = .{ 1.0, 1.0 },
    coord_offset: [2]F = .{ 0.0, 0.0 },
    settings: FuncShaderSettings = .none,
};
