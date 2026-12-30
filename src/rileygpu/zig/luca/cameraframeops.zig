// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Camera Frame Operations
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const cameratypes = @import("cameratypes.zig");
const meshtypes = @import("meshtypes.zig");
const rotation = @import("rotation.zig");
const sceneops = @import("sceneops.zig");
const F = buildconfig.F;

pub const Vec3F = lagomath.VecStack(F, 3);

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn imageDistFromFov(
    pixels_num: [2]u32,
    pixels_size: [2]F,
    focal_leng: F,
    fov_leng: [2]F,
) [2]F {
    const sensor_size = cameratypes.calcSensorSize(pixels_num, pixels_size);
    const fov_angle_x = 2.0 * std.math.atan(sensor_size[0] / (2.0 * focal_leng));
    const fov_angle_y = 2.0 * std.math.atan(sensor_size[1] / (2.0 * focal_leng));

    return .{
        fov_leng[0] / (2.0 * std.math.tan(fov_angle_x / 2.0)),
        fov_leng[1] / (2.0 * std.math.tan(fov_angle_y / 2.0)),
    };
}

pub fn calcCamPos(
    roi_pos_world: Vec3F,
    cam_rot: rotation.Rotation,
    image_dist: F,
) Vec3F {
    const cam_z_axis = cam_rot.matrix.getColVec(2).mulScal(image_dist);
    return roi_pos_world.add(cam_z_axis);
}

pub fn posFillFrameFromRotAndTarg(
    coords_world: *const meshtypes.Coords,
    targ_world: Vec3F,
    pixels_num: [2]u32,
    pixels_size: [2]F,
    focal_leng: F,
    cam_rot: rotation.Rotation,
    fov_scale: F,
) Vec3F {
    const extent_xy = sceneops.extentInRotatedFrame(cam_rot, coords_world);
    const scaled_fov = [2]F{
        extent_xy[0] * fov_scale,
        extent_xy[1] * fov_scale,
    };
    const dists = imageDistFromFov(pixels_num, pixels_size, focal_leng, scaled_fov);
    const image_dist = @max(dists[0], dists[1]);
    return calcCamPos(targ_world, cam_rot, image_dist);
}

pub fn posFillFrameFromRotOverMeshes(
    meshes: []const meshtypes.MeshInput,
    pixels_num: [2]u32,
    pixels_size: [2]F,
    focal_leng: F,
    cam_rot: rotation.Rotation,
    fov_scale: F,
) Vec3F {
    const extent_xy = sceneops.extentInRotatedFrameOverMeshes(cam_rot, meshes);
    const scaled_fov = [2]F{
        extent_xy[0] * fov_scale,
        extent_xy[1] * fov_scale,
    };
    const dists = imageDistFromFov(pixels_num, pixels_size, focal_leng, scaled_fov);
    const image_dist = @max(dists[0], dists[1]);
    const center = sceneops.boundsCenterOverMeshes(meshes);
    return calcCamPos(center, cam_rot, image_dist);
}

pub fn posFillFrameFromRotOverMeshesAndTarg(
    meshes: []const meshtypes.MeshInput,
    targ_world: Vec3F,
    pixels_num: [2]u32,
    pixels_size: [2]F,
    focal_leng: F,
    cam_rot: rotation.Rotation,
    fov_scale: F,
) Vec3F {
    const rot_t = cam_rot.matrix.transpose();
    var max_abs_x: F = 0.0;
    var max_abs_y: F = 0.0;

    for (meshes) |mesh_inp| {
        const nodes_num = mesh_inp.coords.getNodesNum();
        for (0..nodes_num) |nn| {
            const rel = mesh_inp.coords.getVec3(nn).sub(targ_world);
            const pt_cam = rot_t.mulVec(rel);
            max_abs_x = @max(max_abs_x, @abs(pt_cam.vec[0]));
            max_abs_y = @max(max_abs_y, @abs(pt_cam.vec[1]));
        }
    }

    const fov_leng = [2]F{
        2.0 * fov_scale * max_abs_x,
        2.0 * fov_scale * max_abs_y,
    };
    const dists = imageDistFromFov(pixels_num, pixels_size, focal_leng, fov_leng);
    const image_dist = @max(dists[0], dists[1]);
    return calcCamPos(targ_world, cam_rot, image_dist);
}
