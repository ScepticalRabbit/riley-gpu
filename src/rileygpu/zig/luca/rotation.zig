// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Rotation
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const F = buildconfig.F;

pub const Mat33F = lagomath.MatStack(F, 3, 3);

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

/// Intrinsic Z-Y-X Euler rotation in radians, with a cached 3x3 matrix
/// `Rz(alpha_z) * Ry(beta_y) * Rx(gamma_x)`.
pub const Rotation = struct {
    alpha_z: F = 0.0,
    beta_y: F = 0.0,
    gamma_x: F = 0.0,
    matrix: Mat33F = undefined,

    const Self = @This();

    pub fn init(alpha_z: F, beta_y: F, gamma_x: F) Self {
        var rot = Self{
            .alpha_z = alpha_z,
            .beta_y = beta_y,
            .gamma_x = gamma_x,
        };
        rot.calcRotMat();
        return rot;
    }

    pub fn calcRotMat(self: *Self) void {
        const cos_a = @cos(self.alpha_z);
        const sin_a = @sin(self.alpha_z);
        const cos_b = @cos(self.beta_y);
        const sin_b = @sin(self.beta_y);
        const cos_g = @cos(self.gamma_x);
        const sin_g = @sin(self.gamma_x);

        self.matrix.set(0, 0, cos_a * cos_b);
        self.matrix.set(0, 1, cos_a * sin_b * sin_g - sin_a * cos_g);
        self.matrix.set(0, 2, cos_a * sin_b * cos_g + sin_a * sin_g);

        self.matrix.set(1, 0, sin_a * cos_b);
        self.matrix.set(1, 1, sin_a * sin_b * sin_g + cos_a * cos_g);
        self.matrix.set(1, 2, sin_a * sin_b * cos_g - cos_a * sin_g);

        self.matrix.set(2, 0, -sin_b);
        self.matrix.set(2, 1, cos_b * sin_g);
        self.matrix.set(2, 2, cos_b * cos_g);
    }

    pub fn fromMat33(mat: Mat33F) Self {
        const r20 = mat.get(2, 0);
        const r21 = mat.get(2, 1);
        const r22 = mat.get(2, 2);
        const r10 = mat.get(1, 0);
        const r00 = mat.get(0, 0);

        const beta = std.math.asin(-r20);
        const cos_beta = @cos(beta);

        var alpha: F = 0.0;
        var gamma: F = 0.0;

        if (@abs(cos_beta) > 1e-6) {
            alpha = std.math.atan2(r10, r00);
            gamma = std.math.atan2(r21, r22);
        } else {
            gamma = std.math.atan2(-mat.get(0, 1), mat.get(1, 1));
        }

        return Self.init(alpha, beta, gamma);
    }
};
