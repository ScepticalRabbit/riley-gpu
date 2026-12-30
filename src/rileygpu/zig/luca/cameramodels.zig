// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Camera Distortion Models
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const F = buildconfig.F;
const tol = buildconfig.config.tol;

pub const Mat22F = lagomath.MatStack(F, 2, 2);
pub const Mat33F = lagomath.MatStack(F, 3, 3);
pub const Vec3F = lagomath.VecStack(F, 3);

// --------------------------------------------------------------------------------------
// Public Constants & Public Types
// --------------------------------------------------------------------------------------

pub const POLY_MAX_DEGREE: u8 = 7;
pub const DISTORT_NEWTON_ITER_MAX: usize = 15;

pub const DistortCoords = struct {
    x: F,
    y: F,
};

pub const DistortFordJacResult = struct {
    coords: DistortCoords,
    jac: Mat22F,
};

pub const BrownConParams = struct {
    k1: F = 0.0,
    k2: F = 0.0,
    k3: F = 0.0,
    p1: F = 0.0,
    p2: F = 0.0,
};

pub const BrownConExtParams = struct {
    k1: F = 0.0,
    k2: F = 0.0,
    k3: F = 0.0,
    k4: F = 0.0,
    k5: F = 0.0,
    k6: F = 0.0,
    p1: F = 0.0,
    p2: F = 0.0,
    s1: F = 0.0,
    s2: F = 0.0,
    s3: F = 0.0,
    s4: F = 0.0,
    tau_x: F = 0.0,
    tau_y: F = 0.0,
};

pub const PolyMode = enum(u8) {
    coordinate = 0,
    displacement = 1,
};

pub const PolyPowers = struct {
    px: u8,
    py: u8,
};

pub fn polyTermCount(degree: u8) usize {
    const deg: usize = degree;
    return (deg + 1) * (deg + 2) / 2;
}

fn generatePolyPowers() [polyTermCount(POLY_MAX_DEGREE)]PolyPowers {
    var out: [polyTermCount(POLY_MAX_DEGREE)]PolyPowers = undefined;
    var ii: usize = 0;
    for (0..POLY_MAX_DEGREE + 1) |total| {
        for (0..total + 1) |py| {
            out[ii] = .{
                .px = @intCast(total - py),
                .py = @intCast(py),
            };
            ii += 1;
        }
    }
    return out;
}

pub const poly_powers = generatePolyPowers();
const identity_poly_coeffs: [6]F = @splat(0.0);

pub const PolyMap = struct {
    degree: u8 = 1,
    mode: PolyMode = .displacement,
    coeffs: []const F = &identity_poly_coeffs,

    pub fn init(degree: u8, mode: PolyMode, coeffs: []const F) !PolyMap {
        const self = PolyMap{
            .degree = degree,
            .mode = mode,
            .coeffs = coeffs,
        };
        try self.validate();
        return self;
    }

    pub fn validate(self: PolyMap) !void {
        if (self.degree < 1 or self.degree > POLY_MAX_DEGREE) {
            return error.InvalidPolyDegree;
        }
        if (self.coeffs.len != 2 * polyTermCount(self.degree)) {
            return error.InvalidPolyCoeffCount;
        }
        for (self.coeffs) |coeff| {
            if (!std.math.isFinite(coeff)) {
                return error.NonFinitePolyCoeff;
            }
        }
    }

    pub fn ford(self: PolyMap, x: F, y: F) DistortCoords {
        return evalPoly(self, x, y).coords;
    }

    pub fn fordWithJac(self: PolyMap, x: F, y: F) DistortFordJacResult {
        return evalPoly(self, x, y);
    }

    pub fn inv(self: PolyMap, x_d: F, y_d: F) !DistortCoords {
        return invFromFordWithJac(PolyMap, self, x_d, y_d);
    }
};

pub const TiltProjection = struct {
    ford_matrix: Mat33F,
    inv_matrix: Mat33F,
};

pub const BrownCon = struct {
    pub const Params = BrownConParams;

    pub fn ford(params: Params, x: F, y: F) DistortCoords {
        const r2 = x * x + y * y;
        const r4 = r2 * r2;
        const r6 = r4 * r2;
        const radial_scale = 1.0 + params.k1 * r2 + params.k2 * r4 + params.k3 * r6;
        return distortFordFromRadialScale(x, y, radial_scale, params.p1, params.p2);
    }

    pub fn fordWithJac(params: Params, x: F, y: F) DistortFordJacResult {
        const r2 = x * x + y * y;
        const r4 = r2 * r2;
        const r6 = r4 * r2;
        const radial_scale = 1.0 + params.k1 * r2 + params.k2 * r4 + params.k3 * r6;
        const dradial_dr2 = params.k1 + 2.0 * params.k2 * r2 + 3.0 * params.k3 * r4;
        return distortFordWithJacFromRadialScale(
            x,
            y,
            radial_scale,
            dradial_dr2,
            params.p1,
            params.p2,
        );
    }

    pub fn inv(params: Params, x_d: F, y_d: F) !DistortCoords {
        return invFromFordWithJac(BrownCon, params, x_d, y_d);
    }
};

pub const BrownConExt = struct {
    pub const Params = BrownConExtParams;
    params: Params,
    tilt: ?TiltProjection = null,

    pub fn init(params: Params) !@This() {
        const active = @abs(params.tau_x) > tol.distort.tilt_identity or
            @abs(params.tau_y) > tol.distort.tilt_identity;
        if (!active) {
            return .{ .params = params, .tilt = null };
        }
        const ford_mat = calcTiltMatrix(params.tau_x, params.tau_y);
        const inv_mat = try invMat33Checked(ford_mat, tol.distort.det);
        return .{
            .params = params,
            .tilt = .{
                .ford_matrix = ford_mat,
                .inv_matrix = inv_mat,
            },
        };
    }

    pub fn ford(self: @This(), x: F, y: F) DistortCoords {
        const lens = fordLensWithJac(self.params, x, y);
        return applyTilt(self.tilt, lens.coords.x, lens.coords.y).coords;
    }

    pub fn fordWithJac(self: @This(), x: F, y: F) DistortFordJacResult {
        const lens = fordLensWithJac(self.params, x, y);
        const tilt_res = applyTilt(self.tilt, lens.coords.x, lens.coords.y);
        return .{
            .coords = tilt_res.coords,
            .jac = tilt_res.jac.mulMat(2, lens.jac),
        };
    }

    pub fn inv(self: @This(), x_d: F, y_d: F) !DistortCoords {
        const untilted = try removeTilt(self.tilt, x_d, y_d);
        return invFromFordWithJac(
            BrownConExt,
            BrownConExt{ .params = self.params, .tilt = null },
            untilted.x,
            untilted.y,
        );
    }
};

pub const BrownConPoly = struct {
    brown_con: BrownConParams = .{},
    poly: PolyMap = .{},

    pub fn ford(self: BrownConPoly, x: F, y: F) DistortCoords {
        const brown = BrownCon.ford(self.brown_con, x, y);
        return self.poly.ford(brown.x, brown.y);
    }

    pub fn fordWithJac(self: BrownConPoly, x: F, y: F) DistortFordJacResult {
        const brown = BrownCon.fordWithJac(self.brown_con, x, y);
        const poly = self.poly.fordWithJac(brown.coords.x, brown.coords.y);
        return .{
            .coords = poly.coords,
            .jac = poly.jac.mulMat(2, brown.jac),
        };
    }

    pub fn inv(self: BrownConPoly, x_d: F, y_d: F) !DistortCoords {
        const poly_inv = try self.poly.inv(x_d, y_d);
        return try BrownCon.inv(self.brown_con, poly_inv.x, poly_inv.y);
    }
};

pub const BrownConExtPolyParams = struct {
    brown_con_ext: BrownConExtParams = .{},
    poly: PolyMap = .{},
};

pub const BrownConExtPoly = struct {
    brown_con_ext: BrownConExt,
    poly: PolyMap = .{},

    pub fn init(params: BrownConExtPolyParams) !@This() {
        try params.poly.validate();
        return .{
            .brown_con_ext = try BrownConExt.init(params.brown_con_ext),
            .poly = params.poly,
        };
    }

    pub fn ford(self: @This(), x: F, y: F) DistortCoords {
        const brown = self.brown_con_ext.ford(x, y);
        return self.poly.ford(brown.x, brown.y);
    }

    pub fn fordWithJac(self: @This(), x: F, y: F) DistortFordJacResult {
        const brown = self.brown_con_ext.fordWithJac(x, y);
        const poly = self.poly.fordWithJac(brown.coords.x, brown.coords.y);
        return .{
            .coords = poly.coords,
            .jac = poly.jac.mulMat(2, brown.jac),
        };
    }

    pub fn inv(self: @This(), x_d: F, y_d: F) !DistortCoords {
        const poly_inv = try self.poly.inv(x_d, y_d);
        return try self.brown_con_ext.inv(poly_inv.x, poly_inv.y);
    }
};

pub const DistortParams = union(enum) {
    none,
    brown_con: BrownConParams,
    brown_con_ext: BrownConExtParams,
    poly: PolyMap,
    brown_con_poly: BrownConPoly,
    brown_con_ext_poly: BrownConExtPolyParams,
};

pub const DistortModel = union(enum) {
    none,
    brown_con: BrownConParams,
    brown_con_ext: BrownConExt,
    poly: PolyMap,
    brown_con_poly: BrownConPoly,
    brown_con_ext_poly: BrownConExtPoly,

    pub fn init(params: DistortParams) !DistortModel {
        return switch (params) {
            .none => .none,
            .brown_con => |bc| .{ .brown_con = bc },
            .brown_con_ext => |bce| .{ .brown_con_ext = try BrownConExt.init(bce) },
            .poly => |pm| blk: {
                try pm.validate();
                break :blk .{ .poly = pm };
            },
            .brown_con_poly => |bcp| blk: {
                try bcp.poly.validate();
                break :blk .{ .brown_con_poly = bcp };
            },
            .brown_con_ext_poly => |bcep| .{
                .brown_con_ext_poly = try BrownConExtPoly.init(bcep),
            },
        };
    }
};

// --------------------------------------------------------------------------------------
// Public Evaluation Functions
// --------------------------------------------------------------------------------------

pub fn fordDistortModelScal(model: DistortModel, x: F, y: F) DistortCoords {
    return switch (model) {
        .none => .{ .x = x, .y = y },
        .brown_con => |bc| BrownCon.ford(bc, x, y),
        .brown_con_ext => |bce| bce.ford(x, y),
        .poly => |pm| pm.ford(x, y),
        .brown_con_poly => |bcp| bcp.ford(x, y),
        .brown_con_ext_poly => |bcep| bcep.ford(x, y),
    };
}

pub fn fordDistortModelWithJacScal(model: DistortModel, x: F, y: F) DistortFordJacResult {
    return switch (model) {
        .none => .{ .coords = .{ .x = x, .y = y }, .jac = Mat22F.initIdentity() },
        .brown_con => |bc| BrownCon.fordWithJac(bc, x, y),
        .brown_con_ext => |bce| bce.fordWithJac(x, y),
        .poly => |pm| pm.fordWithJac(x, y),
        .brown_con_poly => |bcp| bcp.fordWithJac(x, y),
        .brown_con_ext_poly => |bcep| bcep.fordWithJac(x, y),
    };
}

pub fn invDistortModelScal(model: DistortModel, x_d: F, y_d: F) !DistortCoords {
    return switch (model) {
        .none => .{ .x = x_d, .y = y_d },
        .brown_con => |bc| BrownCon.inv(bc, x_d, y_d),
        .brown_con_ext => |bce| bce.inv(x_d, y_d),
        .poly => |pm| pm.inv(x_d, y_d),
        .brown_con_poly => |bcp| bcp.inv(x_d, y_d),
        .brown_con_ext_poly => |bcep| bcep.inv(x_d, y_d),
    };
}

// --------------------------------------------------------------------------------------
// Internal Math Helpers
// --------------------------------------------------------------------------------------

fn distortFordFromRadialScale(
    x: F,
    y: F,
    radial_scale: F,
    p1: F,
    p2: F,
) DistortCoords {
    const r2 = x * x + y * y;
    return .{
        .x = x * radial_scale + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
        .y = y * radial_scale + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
    };
}

fn distortFordWithJacFromRadialScale(
    x: F,
    y: F,
    radial_scale: F,
    dradial_dr2: F,
    p1: F,
    p2: F,
) DistortFordJacResult {
    const distorted = distortFordFromRadialScale(x, y, radial_scale, p1, p2);
    const dradial_dx = dradial_dr2 * 2.0 * x;
    const dradial_dy = dradial_dr2 * 2.0 * y;

    var jac = Mat22F.initZeros();
    jac.set(0, 0, radial_scale + x * dradial_dx + 2.0 * p1 * y + 6.0 * p2 * x);
    jac.set(0, 1, x * dradial_dy + 2.0 * p1 * x + 2.0 * p2 * y);
    jac.set(1, 0, y * dradial_dx + 2.0 * p1 * x + 2.0 * p2 * y);
    jac.set(1, 1, radial_scale + y * dradial_dy + 6.0 * p1 * y + 2.0 * p2 * x);

    return .{
        .coords = distorted,
        .jac = jac,
    };
}

fn fordLensWithJac(params: BrownConExtParams, x: F, y: F) DistortFordJacResult {
    const r2 = x * x + y * y;
    const r4 = r2 * r2;
    const r6 = r4 * r2;

    const num = 1.0 + params.k1 * r2 + params.k2 * r4 + params.k3 * r6;
    const den = 1.0 + params.k4 * r2 + params.k5 * r4 + params.k6 * r6;
    const dnum = params.k1 + 2.0 * params.k2 * r2 + 3.0 * params.k3 * r4;
    const dden = params.k4 + 2.0 * params.k5 * r2 + 3.0 * params.k6 * r4;

    const radial_scale = num / den;
    const dradial_dr2 = (dnum * den - num * dden) / (den * den);

    var res = distortFordWithJacFromRadialScale(
        x,
        y,
        radial_scale,
        dradial_dr2,
        params.p1,
        params.p2,
    );

    res.coords.x += params.s1 * r2 + params.s2 * r4;
    res.coords.y += params.s3 * r2 + params.s4 * r4;

    res.jac.set(0, 0, res.jac.get(0, 0) + 2.0 * x * (params.s1 + 2.0 * params.s2 * r2));
    res.jac.set(0, 1, res.jac.get(0, 1) + 2.0 * y * (params.s1 + 2.0 * params.s2 * r2));
    res.jac.set(1, 0, res.jac.get(1, 0) + 2.0 * x * (params.s3 + 2.0 * params.s4 * r2));
    res.jac.set(1, 1, res.jac.get(1, 1) + 2.0 * y * (params.s3 + 2.0 * params.s4 * r2));

    return res;
}

fn calcTiltMatrix(tau_x: F, tau_y: F) Mat33F {
    const cos_x = @cos(tau_x);
    const sin_x = @sin(tau_x);
    const cos_y = @cos(tau_y);
    const sin_y = @sin(tau_y);
    const r02 = -sin_y * cos_x;
    const r12 = sin_x;
    const r22 = cos_y * cos_x;

    var mat = Mat33F.initZeros();
    mat.set(0, 0, r22 * cos_y - r02 * sin_y);
    mat.set(0, 1, r22 * sin_y * sin_x + r02 * cos_y * sin_x);
    mat.set(0, 2, 0.0);
    mat.set(1, 0, -r12 * sin_y);
    mat.set(1, 1, r22 * cos_x + r12 * cos_y * sin_x);
    mat.set(1, 2, 0.0);
    mat.set(2, 0, sin_y);
    mat.set(2, 1, -cos_y * sin_x);
    mat.set(2, 2, r22);
    return mat;
}

fn invMat33Checked(mat: Mat33F, det_tol: F) !Mat33F {
    const m00 = mat.get(0, 0);
    const m01 = mat.get(0, 1);
    const m02 = mat.get(0, 2);
    const m10 = mat.get(1, 0);
    const m11 = mat.get(1, 1);
    const m12 = mat.get(1, 2);
    const m20 = mat.get(2, 0);
    const m21 = mat.get(2, 1);
    const m22 = mat.get(2, 2);

    const c00 = m11 * m22 - m12 * m21;
    const c01 = -(m10 * m22 - m12 * m20);
    const c02 = m10 * m21 - m11 * m20;
    const det = m00 * c00 + m01 * c01 + m02 * c02;

    if (!std.math.isFinite(det) or @abs(det) < det_tol) {
        return error.SingularTiltProjection;
    }

    const inv_det = 1.0 / det;
    var out = Mat33F.initZeros();
    out.set(0, 0, c00 * inv_det);
    out.set(1, 0, c01 * inv_det);
    out.set(2, 0, c02 * inv_det);
    out.set(0, 1, -(m01 * m22 - m02 * m21) * inv_det);
    out.set(1, 1, (m00 * m22 - m02 * m20) * inv_det);
    out.set(2, 1, -(m00 * m21 - m01 * m20) * inv_det);
    out.set(0, 2, (m01 * m12 - m02 * m11) * inv_det);
    out.set(1, 2, -(m00 * m12 - m02 * m10) * inv_det);
    out.set(2, 2, (m00 * m11 - m01 * m10) * inv_det);
    return out;
}

fn applyHomography(matrix: Mat33F, x: F, y: F) !DistortFordJacResult {
    const num_x = matrix.get(0, 0) * x + matrix.get(0, 1) * y + matrix.get(0, 2);
    const num_y = matrix.get(1, 0) * x + matrix.get(1, 1) * y + matrix.get(1, 2);
    const denom = matrix.get(2, 0) * x + matrix.get(2, 1) * y + matrix.get(2, 2);

    if (!std.math.isFinite(denom) or @abs(denom) < tol.distort.det) {
        return error.SingularTiltProjection;
    }
    const inv_d = 1.0 / denom;
    const inv_d2 = inv_d * inv_d;

    var jac = Mat22F.initZeros();
    jac.set(0, 0, (matrix.get(0, 0) * denom - num_x * matrix.get(2, 0)) * inv_d2);
    jac.set(0, 1, (matrix.get(0, 1) * denom - num_x * matrix.get(2, 1)) * inv_d2);
    jac.set(1, 0, (matrix.get(1, 0) * denom - num_y * matrix.get(2, 0)) * inv_d2);
    jac.set(1, 1, (matrix.get(1, 1) * denom - num_y * matrix.get(2, 1)) * inv_d2);

    return .{
        .coords = .{ .x = num_x * inv_d, .y = num_y * inv_d },
        .jac = jac,
    };
}

fn applyTilt(tilt: ?TiltProjection, x: F, y: F) DistortFordJacResult {
    const proj = tilt orelse return .{
        .coords = .{ .x = x, .y = y },
        .jac = Mat22F.initIdentity(),
    };
    return applyHomography(proj.ford_matrix, x, y) catch .{
        .coords = .{ .x = std.math.nan(F), .y = std.math.nan(F) },
        .jac = Mat22F.initZeros(),
    };
}

fn removeTilt(tilt: ?TiltProjection, x: F, y: F) !DistortCoords {
    const proj = tilt orelse return .{ .x = x, .y = y };
    return (try applyHomography(proj.inv_matrix, x, y)).coords;
}

fn evalPoly(poly: PolyMap, x: F, y: F) DistortFordJacResult {
    var xp: [POLY_MAX_DEGREE + 1]F = undefined;
    var yp: [POLY_MAX_DEGREE + 1]F = undefined;
    xp[0] = 1.0;
    yp[0] = 1.0;
    for (1..@as(usize, poly.degree) + 1) |ii| {
        xp[ii] = xp[ii - 1] * x;
        yp[ii] = yp[ii - 1] * y;
    }

    var out_x: F = 0.0;
    var out_y: F = 0.0;
    var jac_xx: F = 0.0;
    var jac_xy: F = 0.0;
    var jac_yx: F = 0.0;
    var jac_yy: F = 0.0;

    const terms = polyTermCount(poly.degree);
    for (poly_powers[0..terms], 0..) |powers, ii| {
        const cu = poly.coeffs[2 * ii];
        const cv = poly.coeffs[2 * ii + 1];
        const basis = xp[powers.px] * yp[powers.py];
        out_x += cu * basis;
        out_y += cv * basis;
        if (powers.px > 0) {
            const dx = @as(F, @floatFromInt(powers.px)) * xp[powers.px - 1] * yp[powers.py];
            jac_xx += cu * dx;
            jac_yx += cv * dx;
        }
        if (powers.py > 0) {
            const dy = @as(F, @floatFromInt(powers.py)) * xp[powers.px] * yp[powers.py - 1];
            jac_xy += cu * dy;
            jac_yy += cv * dy;
        }
    }

    if (poly.mode == .displacement) {
        out_x += x;
        out_y += y;
        jac_xx += 1.0;
        jac_yy += 1.0;
    }

    var jac = Mat22F.initZeros();
    jac.set(0, 0, jac_xx);
    jac.set(0, 1, jac_xy);
    jac.set(1, 0, jac_yx);
    jac.set(1, 1, jac_yy);

    return .{
        .coords = .{ .x = out_x, .y = out_y },
        .jac = jac,
    };
}

fn invFromFordWithJac(
    comptime Model: type,
    model_val: anytype,
    x_d: F,
    y_d: F,
) !DistortCoords {
    var x = x_d;
    var y = y_d;
    for (0..DISTORT_NEWTON_ITER_MAX) |_| {
        const eval = Model.fordWithJac(model_val, x, y);
        const rx = eval.coords.x - x_d;
        const ry = eval.coords.y - y_d;
        if (@abs(rx) <= tol.distort.resid and @abs(ry) <= tol.distort.resid) {
            return .{ .x = x, .y = y };
        }
        const j00 = eval.jac.get(0, 0);
        const j01 = eval.jac.get(0, 1);
        const j10 = eval.jac.get(1, 0);
        const j11 = eval.jac.get(1, 1);
        const det = j00 * j11 - j01 * j10;
        if (!std.math.isFinite(det) or @abs(det) < tol.distort.det) {
            return error.SingularDistortionJacobian;
        }
        const inv_det = 1.0 / det;
        const dx = (j11 * rx - j01 * ry) * inv_det;
        const dy = (-j10 * rx + j00 * ry) * inv_det;
        x -= dx;
        y -= dy;
        if (@abs(dx) <= tol.distort.delta and @abs(dy) <= tol.distort.delta) {
            return .{ .x = x, .y = y };
        }
    }
    return .{ .x = x, .y = y };
}
