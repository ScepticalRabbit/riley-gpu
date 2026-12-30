// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Scene Operations
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const meshtypes = @import("meshtypes.zig");
const rotation = @import("rotation.zig");
const F = buildconfig.F;

pub const Vec3F = lagomath.VecStack(F, 3);

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const Bounds3D = struct {
    min: [3]F,
    max: [3]F,
    center: [3]F,
    extent: [3]F,
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn boundsForCoords(coords: *const meshtypes.Coords) Bounds3D {
    var min_vals = [3]F{
        std.math.inf(F),
        std.math.inf(F),
        std.math.inf(F),
    };
    var max_vals = [3]F{
        -std.math.inf(F),
        -std.math.inf(F),
        -std.math.inf(F),
    };

    const nodes_num = coords.getNodesNum();
    for (0..nodes_num) |nn| {
        for (0..3) |aa| {
            const coord_val = coords.mat.get(nn, aa);
            if (coord_val < min_vals[aa]) {
                min_vals[aa] = coord_val;
            }
            if (coord_val > max_vals[aa]) {
                max_vals[aa] = coord_val;
            }
        }
    }

    var center_vals: [3]F = undefined;
    var extent_vals: [3]F = undefined;
    for (0..3) |aa| {
        center_vals[aa] = 0.5 * (min_vals[aa] + max_vals[aa]);
        extent_vals[aa] = max_vals[aa] - min_vals[aa];
    }

    return .{
        .min = min_vals,
        .max = max_vals,
        .center = center_vals,
        .extent = extent_vals,
    };
}

pub fn boundsCenter(coords: *const meshtypes.Coords) Vec3F {
    const bounds = boundsForCoords(coords);
    return .{ .vec = bounds.center };
}

pub fn extentInRotatedFrame(
    cam_rot: rotation.Rotation,
    coords: *const meshtypes.Coords,
) [2]F {
    const rot_t = cam_rot.matrix.transpose();
    var min_x: F = std.math.inf(F);
    var max_x: F = -std.math.inf(F);
    var min_y: F = std.math.inf(F);
    var max_y: F = -std.math.inf(F);

    const nodes_num = coords.getNodesNum();
    for (0..nodes_num) |nn| {
        const pt_rot = rot_t.mulVec(coords.getVec3(nn));
        min_x = @min(min_x, pt_rot.vec[0]);
        max_x = @max(max_x, pt_rot.vec[0]);
        min_y = @min(min_y, pt_rot.vec[1]);
        max_y = @max(max_y, pt_rot.vec[1]);
    }

    return .{ max_x - min_x, max_y - min_y };
}

pub fn boundsForMeshes(meshes: []const meshtypes.MeshInput) Bounds3D {
    var min_vals = [3]F{
        std.math.inf(F),
        std.math.inf(F),
        std.math.inf(F),
    };
    var max_vals = [3]F{
        -std.math.inf(F),
        -std.math.inf(F),
        -std.math.inf(F),
    };

    for (meshes) |mesh_inp| {
        const sub_bounds = boundsForCoords(&mesh_inp.coords);
        for (0..3) |aa| {
            min_vals[aa] = @min(min_vals[aa], sub_bounds.min[aa]);
            max_vals[aa] = @max(max_vals[aa], sub_bounds.max[aa]);
        }
    }

    var center_vals: [3]F = undefined;
    var extent_vals: [3]F = undefined;
    for (0..3) |aa| {
        center_vals[aa] = 0.5 * (min_vals[aa] + max_vals[aa]);
        extent_vals[aa] = max_vals[aa] - min_vals[aa];
    }

    return .{
        .min = min_vals,
        .max = max_vals,
        .center = center_vals,
        .extent = extent_vals,
    };
}

pub fn boundsCenterOverMeshes(meshes: []const meshtypes.MeshInput) Vec3F {
    const bounds = boundsForMeshes(meshes);
    return .{ .vec = bounds.center };
}

pub fn extentInRotatedFrameOverMeshes(
    cam_rot: rotation.Rotation,
    meshes: []const meshtypes.MeshInput,
) [2]F {
    const rot_t = cam_rot.matrix.transpose();
    var min_x: F = std.math.inf(F);
    var max_x: F = -std.math.inf(F);
    var min_y: F = std.math.inf(F);
    var max_y: F = -std.math.inf(F);

    for (meshes) |mesh_inp| {
        const nodes_num = mesh_inp.coords.getNodesNum();
        for (0..nodes_num) |nn| {
            const pt_rot = rot_t.mulVec(mesh_inp.coords.getVec3(nn));
            min_x = @min(min_x, pt_rot.vec[0]);
            max_x = @max(max_x, pt_rot.vec[0]);
            min_y = @min(min_y, pt_rot.vec[1]);
            max_y = @max(max_y, pt_rot.vec[1]);
        }
    }

    return .{ max_x - min_x, max_y - min_y };
}

pub fn centerMeshAt(mesh_inp: *meshtypes.MeshInput, target_center: [3]F) void {
    const bounds = boundsForCoords(&mesh_inp.coords);
    const dx = target_center[0] - bounds.center[0];
    const dy = target_center[1] - bounds.center[1];
    const dz = target_center[2] - bounds.center[2];
    const nodes_num = mesh_inp.coords.getNodesNum();
    for (0..nodes_num) |nn| {
        const pt = mesh_inp.coords.getVecSlice(nn);
        pt[0] += dx;
        pt[1] += dy;
        pt[2] += dz;
    }
}
