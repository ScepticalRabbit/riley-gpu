// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Surface Normals
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const meshtypes = @import("meshtypes.zig");
const shapefun = @import("shapefun.zig");
const F = buildconfig.F;
const tol = buildconfig.config.tol;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const NormalType = enum {
    none,
    exact,
    avg,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn normaliseNormal(normal_vec: *[3]F) void {
    const nx = normal_vec[0];
    const ny = normal_vec[1];
    const nz = normal_vec[2];
    const mag = @sqrt(nx * nx + ny * ny + nz * nz);
    if (mag > tol.normals.normalise_magnitude) {
        normal_vec[0] = nx / mag;
        normal_vec[1] = ny / mag;
        normal_vec[2] = nz / mag;
    }
}

/// Compute per-element-node unit normals (`[elem * N + local_node][3]`).
pub fn computeExactElemNormals(
    comptime N: usize,
    outer_alloc: std.mem.Allocator,
    coords_xyz: []const F,
    connect: *const meshtypes.Connect,
) ![]F {
    const elems_num = connect.getElemsNum();
    const out = try outer_alloc.alloc(F, elems_num * N * 3);
    const ref_pts = comptime shapefun.parentNodeCoords(N);

    var shape_vals: [N]F = undefined;
    var deriv_xi: [N]F = undefined;
    var deriv_eta: [N]F = undefined;

    for (0..elems_num) |ee| {
        const elem_nodes = connect.getElem(ee);
        var sx: [N]F = undefined;
        var sy: [N]F = undefined;
        var sz: [N]F = undefined;
        for (0..N) |nn| {
            const idx = elem_nodes[nn];
            sx[nn] = coords_xyz[idx * 3 + 0];
            sy[nn] = coords_xyz[idx * 3 + 1];
            sz[nn] = coords_xyz[idx * 3 + 2];
        }

        for (0..N) |ln| {
            shapefun.shapeFunc(
                N,
                ref_pts[ln][0],
                ref_pts[ln][1],
                &shape_vals,
                &deriv_xi,
                &deriv_eta,
            );
            var nrm = evalNormalFromDerivs(N, &sx, &sy, &sz, &deriv_xi, &deriv_eta);
            normaliseNormal(&nrm);
            const dst = (ee * N + ln) * 3;
            out[dst + 0] = nrm[0];
            out[dst + 1] = nrm[1];
            out[dst + 2] = nrm[2];
        }
    }
    return out;
}

/// Compute area-weighted averaged unit normals per geometry node (`[node][3]`).
pub fn computeAvgNodeNormals(
    comptime N: usize,
    outer_alloc: std.mem.Allocator,
    nodes_num: usize,
    coords_xyz: []const F,
    connect: *const meshtypes.Connect,
) ![]F {
    const out = try outer_alloc.alloc(F, nodes_num * 3);
    @memset(out, 0.0);

    const elems_num = connect.getElemsNum();
    const ref_pts = comptime shapefun.parentNodeCoords(N);

    var shape_vals: [N]F = undefined;
    var deriv_xi: [N]F = undefined;
    var deriv_eta: [N]F = undefined;

    for (0..elems_num) |ee| {
        const elem_nodes = connect.getElem(ee);
        var sx: [N]F = undefined;
        var sy: [N]F = undefined;
        var sz: [N]F = undefined;
        for (0..N) |nn| {
            const idx = elem_nodes[nn];
            sx[nn] = coords_xyz[idx * 3 + 0];
            sy[nn] = coords_xyz[idx * 3 + 1];
            sz[nn] = coords_xyz[idx * 3 + 2];
        }

        for (0..N) |ln| {
            shapefun.shapeFunc(
                N,
                ref_pts[ln][0],
                ref_pts[ln][1],
                &shape_vals,
                &deriv_xi,
                &deriv_eta,
            );
            const nrm = evalNormalFromDerivs(N, &sx, &sy, &sz, &deriv_xi, &deriv_eta);
            const node_idx = elem_nodes[ln];
            out[node_idx * 3 + 0] += nrm[0];
            out[node_idx * 3 + 1] += nrm[1];
            out[node_idx * 3 + 2] += nrm[2];
        }
    }

    for (0..nodes_num) |nn| {
        var nrm = [3]F{
            out[nn * 3 + 0],
            out[nn * 3 + 1],
            out[nn * 3 + 2],
        };
        normaliseNormal(&nrm);
        out[nn * 3 + 0] = nrm[0];
        out[nn * 3 + 1] = nrm[1];
        out[nn * 3 + 2] = nrm[2];
    }

    return out;
}

fn evalNormalFromDerivs(
    comptime N: usize,
    sx: *const [N]F,
    sy: *const [N]F,
    sz: *const [N]F,
    deriv_xi: *const [N]F,
    deriv_eta: *const [N]F,
) [3]F {
    var dx_dxi: F = 0.0;
    var dx_deta: F = 0.0;
    var dy_dxi: F = 0.0;
    var dy_deta: F = 0.0;
    var dz_dxi: F = 0.0;
    var dz_deta: F = 0.0;

    for (0..N) |nn| {
        const du = deriv_xi[nn];
        const dv = deriv_eta[nn];
        dx_dxi += du * sx[nn];
        dx_deta += dv * sx[nn];
        dy_dxi += du * sy[nn];
        dy_deta += dv * sy[nn];
        dz_dxi += du * sz[nn];
        dz_deta += dv * sz[nn];
    }

    return .{
        dy_dxi * dz_deta - dz_dxi * dy_deta,
        dz_dxi * dx_deta - dx_dxi * dz_deta,
        dx_dxi * dy_deta - dy_dxi * dx_deta,
    };
}
