// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Shape Functions
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const buildconfig = @import("../buildconfig.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn parentNodeCoords(comptime N: usize) [N][2]F {
    return switch (N) {
        3 => .{
            .{ 0.0, 0.0 },
            .{ 1.0, 0.0 },
            .{ 0.0, 1.0 },
        },
        4 => .{
            .{ -1.0, -1.0 },
            .{ 1.0, -1.0 },
            .{ 1.0, 1.0 },
            .{ -1.0, 1.0 },
        },
        6 => .{
            .{ 0.0, 0.0 },
            .{ 1.0, 0.0 },
            .{ 0.0, 1.0 },
            .{ 0.5, 0.0 },
            .{ 0.5, 0.5 },
            .{ 0.0, 0.5 },
        },
        8 => .{
            .{ -1.0, -1.0 },
            .{ 1.0, -1.0 },
            .{ 1.0, 1.0 },
            .{ -1.0, 1.0 },
            .{ 0.0, -1.0 },
            .{ 1.0, 0.0 },
            .{ 0.0, 1.0 },
            .{ -1.0, 0.0 },
        },
        9 => .{
            .{ -1.0, -1.0 },
            .{ 1.0, -1.0 },
            .{ 1.0, 1.0 },
            .{ -1.0, 1.0 },
            .{ 0.0, -1.0 },
            .{ 1.0, 0.0 },
            .{ 0.0, 1.0 },
            .{ -1.0, 0.0 },
            .{ 0.0, 0.0 },
        },
        else => @compileError("Unsupported number of element nodes"),
    };
}

pub fn shapeFunc(
    comptime N: usize,
    xi: F,
    eta: F,
    shape_vals: *[N]F,
    deriv_xi: *[N]F,
    deriv_eta: *[N]F,
) void {
    switch (N) {
        3 => shapeFunc3(xi, eta, shape_vals, deriv_xi, deriv_eta),
        4 => shapeFunc4(xi, eta, shape_vals, deriv_xi, deriv_eta),
        6 => shapeFunc6(xi, eta, shape_vals, deriv_xi, deriv_eta),
        8 => shapeFunc8(xi, eta, shape_vals, deriv_xi, deriv_eta),
        9 => shapeFunc9(xi, eta, shape_vals, deriv_xi, deriv_eta),
        else => @compileError("Unsupported number of element nodes"),
    }
}

pub fn shapeWeights(comptime N: usize, xi: F, eta: F) [N]F {
    var shape_vals: [N]F = undefined;
    var deriv_xi: [N]F = undefined;
    var deriv_eta: [N]F = undefined;
    shapeFunc(N, xi, eta, &shape_vals, &deriv_xi, &deriv_eta);
    return shape_vals;
}

// --------------------------------------------------------------------------------------
// Internal Shape Function Implementations
// --------------------------------------------------------------------------------------

fn shapeFunc3(
    xi: F,
    eta: F,
    shape_vals: *[3]F,
    deriv_xi: *[3]F,
    deriv_eta: *[3]F,
) void {
    shape_vals[0] = 1.0 - xi - eta;
    shape_vals[1] = xi;
    shape_vals[2] = eta;

    deriv_xi[0] = -1.0;
    deriv_xi[1] = 1.0;
    deriv_xi[2] = 0.0;

    deriv_eta[0] = -1.0;
    deriv_eta[1] = 0.0;
    deriv_eta[2] = 1.0;
}

fn shapeFunc4(
    xi: F,
    eta: F,
    shape_vals: *[4]F,
    deriv_xi: *[4]F,
    deriv_eta: *[4]F,
) void {
    shape_vals[0] = 0.25 * (1.0 - xi) * (1.0 - eta);
    shape_vals[1] = 0.25 * (1.0 + xi) * (1.0 - eta);
    shape_vals[2] = 0.25 * (1.0 + xi) * (1.0 + eta);
    shape_vals[3] = 0.25 * (1.0 - xi) * (1.0 + eta);

    deriv_xi[0] = -0.25 * (1.0 - eta);
    deriv_xi[1] = 0.25 * (1.0 - eta);
    deriv_xi[2] = 0.25 * (1.0 + eta);
    deriv_xi[3] = -0.25 * (1.0 + eta);

    deriv_eta[0] = -0.25 * (1.0 - xi);
    deriv_eta[1] = -0.25 * (1.0 + xi);
    deriv_eta[2] = 0.25 * (1.0 + xi);
    deriv_eta[3] = 0.25 * (1.0 - xi);
}

fn shapeFunc6(
    xi: F,
    eta: F,
    shape_vals: *[6]F,
    deriv_xi: *[6]F,
    deriv_eta: *[6]F,
) void {
    const lam1 = 1.0 - xi - eta;
    const lam2 = xi;
    const lam3 = eta;

    shape_vals[0] = lam1 * (2.0 * lam1 - 1.0);
    deriv_xi[0] = -(4.0 * lam1 - 1.0);
    deriv_eta[0] = -(4.0 * lam1 - 1.0);

    shape_vals[1] = lam2 * (2.0 * lam2 - 1.0);
    deriv_xi[1] = 4.0 * lam2 - 1.0;
    deriv_eta[1] = 0.0;

    shape_vals[2] = lam3 * (2.0 * lam3 - 1.0);
    deriv_xi[2] = 0.0;
    deriv_eta[2] = 4.0 * lam3 - 1.0;

    shape_vals[3] = 4.0 * lam1 * lam2;
    deriv_xi[3] = 4.0 * (lam1 - lam2);
    deriv_eta[3] = -4.0 * lam2;

    shape_vals[4] = 4.0 * lam2 * lam3;
    deriv_xi[4] = 4.0 * lam3;
    deriv_eta[4] = 4.0 * lam2;

    shape_vals[5] = 4.0 * lam3 * lam1;
    deriv_xi[5] = -4.0 * lam3;
    deriv_eta[5] = 4.0 * (lam1 - lam3);
}

fn shapeFunc8(
    xi: F,
    eta: F,
    shape_vals: *[8]F,
    deriv_xi: *[8]F,
    deriv_eta: *[8]F,
) void {
    shape_vals[0] = -0.25 * (1.0 - xi) * (1.0 - eta) * (1.0 + xi + eta);
    shape_vals[1] = -0.25 * (1.0 + xi) * (1.0 - eta) * (1.0 - xi + eta);
    shape_vals[2] = -0.25 * (1.0 + xi) * (1.0 + eta) * (1.0 - xi - eta);
    shape_vals[3] = -0.25 * (1.0 - xi) * (1.0 + eta) * (1.0 + xi - eta);
    shape_vals[4] = 0.5 * (1.0 - xi * xi) * (1.0 - eta);
    shape_vals[5] = 0.5 * (1.0 + xi) * (1.0 - eta * eta);
    shape_vals[6] = 0.5 * (1.0 - xi * xi) * (1.0 + eta);
    shape_vals[7] = 0.5 * (1.0 - xi) * (1.0 - eta * eta);

    deriv_xi[0] = 0.25 * (1.0 - eta) * (2.0 * xi + eta);
    deriv_xi[1] = 0.25 * (1.0 - eta) * (2.0 * xi - eta);
    deriv_xi[2] = 0.25 * (1.0 + eta) * (2.0 * xi + eta);
    deriv_xi[3] = 0.25 * (1.0 + eta) * (2.0 * xi - eta);
    deriv_xi[4] = -xi * (1.0 - eta);
    deriv_xi[5] = 0.5 * (1.0 - eta * eta);
    deriv_xi[6] = -xi * (1.0 + eta);
    deriv_xi[7] = -0.5 * (1.0 - eta * eta);

    deriv_eta[0] = 0.25 * (1.0 - xi) * (xi + 2.0 * eta);
    deriv_eta[1] = 0.25 * (1.0 + xi) * (2.0 * eta - xi);
    deriv_eta[2] = 0.25 * (1.0 + xi) * (xi + 2.0 * eta);
    deriv_eta[3] = 0.25 * (1.0 - xi) * (2.0 * eta - xi);
    deriv_eta[4] = -0.5 * (1.0 - xi * xi);
    deriv_eta[5] = -eta * (1.0 + xi);
    deriv_eta[6] = 0.5 * (1.0 - xi * xi);
    deriv_eta[7] = -eta * (1.0 - xi);
}

fn shapeFunc9(
    xi: F,
    eta: F,
    shape_vals: *[9]F,
    deriv_xi: *[9]F,
    deriv_eta: *[9]F,
) void {
    const phi = [3]F{
        0.5 * xi * (xi - 1.0),
        1.0 - xi * xi,
        0.5 * xi * (xi + 1.0),
    };
    const psi = [3]F{
        0.5 * eta * (eta - 1.0),
        1.0 - eta * eta,
        0.5 * eta * (eta + 1.0),
    };
    const dphi = [3]F{ xi - 0.5, -2.0 * xi, xi + 0.5 };
    const dpsi = [3]F{ eta - 0.5, -2.0 * eta, eta + 0.5 };

    shape_vals[0] = phi[0] * psi[0];
    shape_vals[1] = phi[2] * psi[0];
    shape_vals[2] = phi[2] * psi[2];
    shape_vals[3] = phi[0] * psi[2];
    shape_vals[4] = phi[1] * psi[0];
    shape_vals[5] = phi[2] * psi[1];
    shape_vals[6] = phi[1] * psi[2];
    shape_vals[7] = phi[0] * psi[1];
    shape_vals[8] = phi[1] * psi[1];

    deriv_xi[0] = dphi[0] * psi[0];
    deriv_xi[1] = dphi[2] * psi[0];
    deriv_xi[2] = dphi[2] * psi[2];
    deriv_xi[3] = dphi[0] * psi[2];
    deriv_xi[4] = dphi[1] * psi[0];
    deriv_xi[5] = dphi[2] * psi[1];
    deriv_xi[6] = dphi[1] * psi[2];
    deriv_xi[7] = dphi[0] * psi[1];
    deriv_xi[8] = dphi[1] * psi[1];

    deriv_eta[0] = phi[0] * dpsi[0];
    deriv_eta[1] = phi[2] * dpsi[0];
    deriv_eta[2] = phi[2] * dpsi[2];
    deriv_eta[3] = phi[0] * dpsi[2];
    deriv_eta[4] = phi[1] * dpsi[0];
    deriv_eta[5] = phi[2] * dpsi[1];
    deriv_eta[6] = phi[1] * dpsi[2];
    deriv_eta[7] = phi[0] * dpsi[1];
    deriv_eta[8] = phi[1] * dpsi[1];
}
