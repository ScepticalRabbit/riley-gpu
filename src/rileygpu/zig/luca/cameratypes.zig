// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Camera Types
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const rotation = @import("rotation.zig");
const cameramodels = @import("cameramodels.zig");
const shadertypes = @import("shadertypes.zig");
const imageio = @import("imageio.zig");
const F = buildconfig.F;

pub const Vec3F = lagomath.VecStack(F, 3);
pub const Mat44F = lagomath.MatStack(F, 4, 4);

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const CameraCoordSys = enum {
    opengl,
    opencv,
};

pub const SubPixelCenterMap = enum {
    full_in_mem,
    per_tile,
};

pub const DistortParams = cameramodels.DistortParams;
pub const DistortModel = cameramodels.DistortModel;

pub const RasterOffsets = struct {
    x_off: F,
    y_off: F,
};

pub const FOVScaling = struct {
    plane_dist: F,
    plane_size: [2]F,
    leng_per_pixel: [2]F,
    pixel_per_leng: [2]F,
};

pub const CameraInput = struct {
    pixels_num: [2]u32,
    pixels_size: [2]F,
    pos_world: Vec3F,
    rot_world: rotation.Rotation,
    roi_cent_world: Vec3F,
    focal_length: F,
    sub_sample: u32,
    principal_point_px: ?[2]F = null,
    background_value: F = 0.0,
    distort: DistortParams = .none,
    coord_sys: CameraCoordSys = .opengl,
    subpixel_center_map: SubPixelCenterMap = .per_tile,
    render_format: shadertypes.RenderFormat = .mono,
    output_files: []const imageio.ImageSaveOpts = &.{
        .{ .format = .bmp, .file_bits = 8, .scaling = .none },
    },

    pub fn calcPrincipalPoint(self: CameraInput) [2]F {
        return self.principal_point_px orelse .{
            0.5 * @as(F, @floatFromInt(self.pixels_num[0])),
            0.5 * @as(F, @floatFromInt(self.pixels_num[1])),
        };
    }
};

pub const CameraPrepared = struct {
    pixels_num: [2]u32,
    pixels_size: [2]F,
    pos_world: Vec3F,
    rot_world: rotation.Rotation,
    roi_cent_world: Vec3F,
    focal_length: F,
    sub_sample: u32,
    principal_point_px: [2]F,
    background_value: F,
    sensor_size: [2]F,
    image_dims: [2]F,
    image_dist: F,
    cam_to_world_mat: Mat44F,
    world_to_cam_mat: Mat44F,
    distort: DistortModel,
    coord_sys: CameraCoordSys,
    render_format: shadertypes.RenderFormat,
    output_files: []const imageio.ImageSaveOpts,

    const Self = @This();

    pub fn init(input: CameraInput) !Self {
        const principal_point_px = input.calcPrincipalPoint();
        if (!std.math.isFinite(principal_point_px[0]) or
            !std.math.isFinite(principal_point_px[1]))
        {
            return error.InvalidCameraPrincipalPoint;
        }
        const actual_sub_sample = if (input.sub_sample == 0)
            @as(u32, 2)
        else
            input.sub_sample;

        const sensor_size = calcSensorSize(input.pixels_num, input.pixels_size);
        const diff_vec = input.pos_world.sub(input.roi_cent_world);
        const raw_dist = diff_vec.vecLen();
        const image_dist: F = if (raw_dist > 0.0) raw_dist else 1.0;

        const image_dims = [2]F{
            (image_dist / input.focal_length) * sensor_size[0],
            (image_dist / input.focal_length) * sensor_size[1],
        };

        var cam_to_world_mat = Mat44F.initIdentity();
        cam_to_world_mat.insertColVec(3, 0, 3, input.pos_world);
        cam_to_world_mat.insertSubMat(0, 0, 3, 3, input.rot_world.matrix);

        const world_to_cam_mat = lagomath.Mat44Ops.inv(F, cam_to_world_mat);
        const distort = try DistortModel.init(input.distort);

        return .{
            .pixels_num = input.pixels_num,
            .pixels_size = input.pixels_size,
            .pos_world = input.pos_world,
            .rot_world = input.rot_world,
            .roi_cent_world = input.roi_cent_world,
            .focal_length = input.focal_length,
            .sub_sample = actual_sub_sample,
            .principal_point_px = principal_point_px,
            .background_value = input.background_value,
            .sensor_size = sensor_size,
            .image_dims = image_dims,
            .image_dist = image_dist,
            .cam_to_world_mat = cam_to_world_mat,
            .world_to_cam_mat = world_to_cam_mat,
            .distort = distort,
            .coord_sys = input.coord_sys,
            .render_format = input.render_format,
            .output_files = input.output_files,
        };
    }

    pub fn calcFocalPx(self: *const Self) struct { fx: F, fy: F } {
        return .{
            .fx = self.focal_length / self.pixels_size[0],
            .fy = self.focal_length / self.pixels_size[1],
        };
    }

    pub fn calcRasterOffsets(self: *const Self) RasterOffsets {
        return .{
            .x_off = self.principal_point_px[0],
            .y_off = self.principal_point_px[1],
        };
    }
};

// --------------------------------------------------------------------------------------
// Public Functions
// --------------------------------------------------------------------------------------

pub fn calcSensorSize(pixels_num: [2]u32, pixels_size: [2]F) [2]F {
    return .{
        @as(F, @floatFromInt(pixels_num[0])) * pixels_size[0],
        @as(F, @floatFromInt(pixels_num[1])) * pixels_size[1],
    };
}
