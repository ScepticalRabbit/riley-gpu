// --------------------------------------------------------------------------------------
// Riley GPU: Full Test Suite — Distortion x PSF x SSAA vs CPU Riley Gold
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rgpu = @import("rileygpu");
const luca = rgpu.luca;
const fullfixtures = @import("../dev_support/fullfixtures.zig");
const goldcmp = @import("../dev_support/goldcmp.zig");
const F = rgpu.maths.F;

const DistCase = struct {
    tag: []const u8,
    distort: luca.DistortParams,
};

const PsfCase = struct {
    tag: []const u8,
    psf: luca.PointSpreadFunc,
};

const dist_cases = [_]DistCase{
    .{ .tag = "dist_none", .distort = .none },
    .{ .tag = "dist_light_barrel_bc", .distort = .{ .brown_con = .{ .k1 = -1000.0 } } },
    .{ .tag = "dist_light_pincushion_bc", .distort = .{ .brown_con = .{ .k1 = 1000.0 } } },
    .{
        .tag = "dist_extreme_barrel_bc",
        .distort = .{ .brown_con = .{ .k1 = -2500.0, .k2 = 1.0e7 } },
    },
    .{
        .tag = "dist_extreme_pincushion_bc",
        .distort = .{ .brown_con = .{ .k1 = 2500.0, .k2 = 1.0e7 } },
    },
    .{ .tag = "dist_light_barrel_bce", .distort = .{ .brown_con_ext = .{ .k1 = -1000.0 } } },
    .{ .tag = "dist_light_pincushion_bce", .distort = .{ .brown_con_ext = .{ .k1 = 1000.0 } } },
    .{
        .tag = "dist_extreme_barrel_bce",
        .distort = .{ .brown_con_ext = .{ .k1 = -2500.0, .k2 = 1.0e7, .k4 = 500.0 } },
    },
    .{
        .tag = "dist_extreme_pincushion_bce",
        .distort = .{ .brown_con_ext = .{ .k1 = 2500.0, .k2 = 1.0e7, .k4 = 500.0 } },
    },
    .{
        .tag = "dist_poly_bc",
        .distort = .{ .brown_con_poly = .{
            .brown_con = .{ .k1 = -1000.0 },
            .poly = fullfixtures.getRepresentativePolyMap(),
        } },
    },
};

const psf_cases = [_]PsfCase{
    .{ .tag = "psf_box", .psf = .{ .pixel_box = .{} } },
    .{
        .tag = "psf_gauss_sep",
        .psf = .{ .gaussian = .{
            .sigma_px = 1.5,
            .supp_rad_px = 4.5,
            .separable = .yes,
        } },
    },
    .{
        .tag = "psf_gauss_nonsep",
        .psf = .{ .gaussian = .{
            .sigma_px = 1.5,
            .supp_rad_px = 4.5,
            .separable = .no,
        } },
    },
    .{
        .tag = "psf_aniso_gauss",
        .psf = .{ .anisotropic_gaussian = .{
            .sigma_x_px = 1.5,
            .sigma_y_px = 0.1,
            .theta_rad = 0.0,
            .supp_rad_px = 4.5,
            .separable = .no,
        } },
    },
};

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    if (F != f64) return;

    var scene = try fullfixtures.prepareScene1(allocator, io);
    defer scene.deinit(allocator);

    const mesh = luca.MeshInput{
        .mesh_type = .tri3,
        .coords = scene.coords,
        .connect = scene.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .uvs = .{ .nodal = scene.uvs.array },
            .builtin = .checker,
            .params = .{
                .coord_scale = .{ 24.0, 24.0 },
                .coord_offset = .{ 0.0, 0.0 },
                .settings = .{ .checker = .{} },
            },
            .coord_mode = .uv,
            .output_gain = 255.0,
            .scaling = .auto,
        } } },
    };

    const ssaa_levels = [_]u32{ 1, 4 };
    for (ssaa_levels) |ssaa| {
        for (dist_cases) |dc| {
            for (psf_cases) |pc| {
                var arena = std.heap.ArenaAllocator.init(allocator);
                defer arena.deinit();
                const aa = arena.allocator();

                var cam = scene.camera_input;
                cam.sub_sample = ssaa;
                cam.distort = dc.distort;
                cam.psf = pc.psf;
                cam.background_value = fullfixtures.grey_background_scene1;

                const res_opt = try rgpu.rasterGPU(
                    aa,
                    io,
                    &.{cam},
                    &.{mesh},
                    .{ .save_strategy = .memory },
                    null,
                );
                const result = res_opt orelse return error.NoResult;

                const gold_path = try std.fmt.allocPrint(
                    aa,
                    "{s}/full_dist_psf/cube_tri3_ssaa{d}_{s}_{s}/cam0_frame0_field0.fimg",
                    .{ fullfixtures.full_gold_root, ssaa, dc.tag, pc.tag },
                );
                try goldcmp.compareFrameToGoldFimg(
                    aa,
                    io,
                    &result,
                    0,
                    0,
                    0,
                    1,
                    gold_path,
                    goldcmp.REL_TOL,
                    goldcmp.ABS_TOL,
                );

                // Verify tile_local PSF buffer mode matches gold on ssaa4 cases.
                if (ssaa == 4 and std.mem.eql(u8, dc.tag, "none")) {
                    const tile_opt = try rgpu.rasterGPU(
                        aa,
                        io,
                        &.{cam},
                        &.{mesh},
                        .{
                            .save_strategy = .memory,
                            .advanced = .{ .raster = .{ .buffer_mode = .tile_local } },
                        },
                        null,
                    );
                    const tile_res = tile_opt orelse return error.NoResult;
                    try goldcmp.compareFrameToGoldFimg(
                        aa,
                        io,
                        &tile_res,
                        0,
                        0,
                        0,
                        1,
                        gold_path,
                        goldcmp.REL_TOL,
                        goldcmp.ABS_TOL,
                    );
                }
            }
        }
    }
}
