// --------------------------------------------------------------------------------------
// Riley GPU: Basic Test Suite — Feature Zoo (Mixed Meshes, Shaders & Distortion)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const luca = rileygpu.luca;
const goldcmp = @import("../dev_support/goldcmp.zig");
const F = rileygpu.maths.F;

const pixel_size_zoo = [2]F{ @floatCast(5.3e-6), @floatCast(5.3e-6) };
const focal_length_zoo: F = @floatCast(50.0e-3);

const ZooCase = struct {
    shape: []const u8,
    elem: []const u8,
    mesh_type: luca.MeshType,
};

const zoo_cases = [_]ZooCase{
    .{ .shape = "cube_surf", .elem = "quad9", .mesh_type = .quad9 },
    .{ .shape = "cube_surf", .elem = "tri6", .mesh_type = .tri6 },
    .{ .shape = "cylinder_surf", .elem = "quad8", .mesh_type = .quad8 },
    .{ .shape = "cylinder_surf", .elem = "tri6", .mesh_type = .tri6 },
    .{ .shape = "platewithhole_surf", .elem = "quad4", .mesh_type = .quad4 },
    .{ .shape = "platewithhole_surf", .elem = "tri3", .mesh_type = .tri3 },
};

const mesh_centers = [zoo_cases.len][3]F{
    .{ -0.015, 0.0075, 0.0 },
    .{ 0.0, 0.0075, 0.0 },
    .{ 0.015, 0.0075, 0.0 },
    .{ -0.015, -0.0075, 0.0 },
    .{ 0.0, -0.0075, 0.0 },
    .{ 0.015, -0.0075, 0.0 },
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    if (F != f64) {
        return;
    }
    try runZooColor(1, allocator, io);
    try runZooColor(3, allocator, io);
}

// --------------------------------------------------------------------------------------
// Internal Helpers
// --------------------------------------------------------------------------------------

fn sliceFieldToTwoFrames(alloc: std.mem.Allocator, field: luca.Field) !luca.Field {
    const time_n = field.getTimeN();
    const node_n = field.getCoordN();
    const chan_n = field.getFieldsN();
    const last_t = if (time_n > 1) time_n - 1 else 0;
    var out = try luca.Field.initAlloc(alloc, 2, node_n, chan_n);
    for (0..node_n) |nn| {
        for (0..chan_n) |cc| {
            out.array.set(&.{ 0, nn, cc }, field.array.get(&.{ 0, nn, cc }));
            out.array.set(&.{ 1, nn, cc }, field.array.get(&.{ last_t, nn, cc }));
        }
    }
    return out;
}

fn buildRgbFieldTwoFrames(
    alloc: std.mem.Allocator,
    temp: luca.Field,
    disp: luca.Field,
) !luca.Field {
    const node_n = temp.getCoordN();
    const last_temp = if (temp.getTimeN() > 1) temp.getTimeN() - 1 else 0;
    const last_disp = if (disp.getTimeN() > 1) disp.getTimeN() - 1 else 0;
    var out = try luca.Field.initAlloc(alloc, 2, node_n, 3);
    for (0..node_n) |nn| {
        out.array.set(&.{ 0, nn, 0 }, temp.array.get(&.{ 0, nn, 0 }));
        out.array.set(&.{ 0, nn, 1 }, disp.array.get(&.{ 0, nn, 0 }));
        out.array.set(&.{ 0, nn, 2 }, disp.array.get(&.{ 0, nn, 1 }));
        out.array.set(&.{ 1, nn, 0 }, temp.array.get(&.{ last_temp, nn, 0 }));
        out.array.set(&.{ 1, nn, 1 }, disp.array.get(&.{ last_disp, nn, 0 }));
        out.array.set(&.{ 1, nn, 2 }, disp.array.get(&.{ last_disp, nn, 1 }));
    }
    return out;
}

fn buildElemFieldFromNodal(
    alloc: std.mem.Allocator,
    connect: *const luca.Connect,
    nodal_field: *const luca.Field,
) !luca.Field {
    const time_n = nodal_field.getTimeN();
    const elems_num = connect.getElemsNum();
    const fields_n = nodal_field.getFieldsN();
    const nodes_per_elem = connect.getNodesPerElem();
    const inv_nodes: F = 1.0 / @as(F, @floatFromInt(nodes_per_elem));

    var out = try luca.Field.initAlloc(alloc, time_n, elems_num, fields_n);
    for (0..time_n) |tt| {
        for (0..elems_num) |ee| {
            const elem_nodes = connect.getElem(ee);
            for (0..@as(usize, fields_n)) |ff| {
                var sum: F = 0.0;
                for (elem_nodes) |node_idx| {
                    sum += nodal_field.array.get(&.{ tt, node_idx, ff });
                }
                out.array.set(&.{ tt, ee, ff }, sum * inv_nodes);
            }
        }
    }
    return out;
}

fn runZooColor(
    comptime C: usize,
    allocator: std.mem.Allocator,
    io: std.Io,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const tex_path = if (C == 1)
        "texture/speck128_mono_u8.bmp"
    else
        "texture/speck128_rgb_u8.bmp";
    const texture = try luca.imageio.loadImage(u8, C, alloc, io, tex_path, .bmp);

    var meshes: [zoo_cases.len]luca.MeshInput = undefined;
    for (zoo_cases, 0..) |case, idx| {
        const dir = try std.fmt.allocPrint(
            alloc,
            "data/shapes/{s}/{s}/",
            .{ case.shape, case.elem },
        );
        const temp_files = [_][]const u8{
            try std.fmt.allocPrint(alloc, "{s}temperature.csv", .{dir}),
        };
        const disp_files = [_][]const u8{
            try std.fmt.allocPrint(alloc, "{s}disp_x.csv", .{dir}),
            try std.fmt.allocPrint(alloc, "{s}disp_y.csv", .{dir}),
            try std.fmt.allocPrint(alloc, "{s}disp_z.csv", .{dir}),
        };
        const sim = try luca.meshio.loadSimData(
            alloc,
            io,
            try std.fmt.allocPrint(alloc, "{s}coords.csv", .{dir}),
            try std.fmt.allocPrint(alloc, "{s}connect.csv", .{dir}),
            temp_files[0..],
            disp_files[0..],
        );
        const uvs = try luca.uvio.loadUVMap(
            alloc,
            io,
            try std.fmt.allocPrint(alloc, "{s}uvs.csv", .{dir}),
        );
        const temp = try sliceFieldToTwoFrames(alloc, sim.field orelse return error.MissingTemp);
        const disp = try sliceFieldToTwoFrames(alloc, sim.disp orelse return error.MissingDisp);

        const shaders: luca.MeshShaderSetInput = if (C == 3) blk: {
            const pipe_source: luca.PipeSourceInput = switch (idx) {
                0, 2 => .{ .tex_rgb_u8 = .{
                    .uvs = .{ .nodal = uvs.array },
                    .tex = texture,
                    .samp_cfg = .{
                        .sample = if (idx == 0) .cubic_catmull_rom else .linear,
                        .mode = if (idx == 0) .lut_lerp else .direct,
                    },
                    .output_gain = 255.0,
                    .scaling = .auto,
                } },
                1 => .{ .nodal = .{
                    .field = try buildRgbFieldTwoFrames(alloc, temp, disp),
                    .output_gain = 255.0,
                    .scaling = .auto,
                    .scale_over = .over_frames,
                } },
                5 => blk_elem: {
                    const rgb_nodal = try buildRgbFieldTwoFrames(alloc, temp, disp);
                    break :blk_elem .{ .elem = .{
                        .field = try buildElemFieldFromNodal(alloc, &sim.connect, &rgb_nodal),
                        .output_gain = 255.0,
                        .scaling = .auto,
                        .scale_over = .within_frames,
                    } };
                },
                3 => .{ .func_rgb = .{
                    .coord_mode = .world_reference,
                    .builtin = .checker,
                    .params = .{
                        .coord_scale = .{ 1000.0, 1000.0 },
                        .settings = .{ .checker = .{} },
                    },
                    .output_gain = 255.0,
                    .scaling = .auto,
                } },
                4 => .{ .func_rgb = .{
                    .coord_mode = .world_deformed,
                    .builtin = .eggbox,
                    .params = .{
                        .coord_scale = .{ 1.0, 1.0 },
                        .settings = .{ .eggbox = .{ .pitch = .{ 0.005, 0.005 } } },
                    },
                    .output_gain = 255.0,
                    .scaling = .auto,
                } },
                else => unreachable,
            };
            const stages = try alloc.alloc(luca.ShaderPipeStageInput, 1);
            stages[0] = luca.shaderops.stageSource(pipe_source);
            break :blk .{
                .rgb_pipe = .{
                    .stages = stages,
                    .resolver = .{ .identity = luca.shaderpipe.identity_channels_3[0..3] },
                },
            };
        } else blk: {
            const mono_shader: luca.ShaderMonoInput = switch (idx) {
                0, 2 => .{ .tex_u8 = .{
                    .uvs = .{ .nodal = uvs.array },
                    .tex = texture,
                    .samp_cfg = .{
                        .sample = if (idx == 0) .cubic_catmull_rom else .linear,
                        .mode = if (idx == 0) .lut_lerp else .direct,
                    },
                    .output_gain = 255.0,
                    .scaling = .auto,
                } },
                1 => .{ .nodal = .{
                    .field = temp,
                    .output_gain = 255.0,
                    .scaling = .auto,
                    .scale_over = .over_frames,
                } },
                5 => .{ .elem = .{
                    .field = try buildElemFieldFromNodal(alloc, &sim.connect, &temp),
                    .output_gain = 255.0,
                    .scaling = .auto,
                    .scale_over = .within_frames,
                } },
                3 => .{ .func = .{
                    .coord_mode = .world_reference,
                    .builtin = .checker,
                    .params = .{
                        .coord_scale = .{ 1000.0, 1000.0 },
                        .settings = .{ .checker = .{} },
                    },
                    .output_gain = 255.0,
                    .scaling = .auto,
                } },
                4 => .{ .func = .{
                    .coord_mode = .world_deformed,
                    .builtin = .eggbox,
                    .params = .{
                        .coord_scale = .{ 1.0, 1.0 },
                        .settings = .{ .eggbox = .{ .pitch = .{ 0.005, 0.005 } } },
                    },
                    .output_gain = 255.0,
                    .scaling = .auto,
                } },
                else => unreachable,
            };
            break :blk .{ .mono_direct = mono_shader };
        };

        meshes[idx] = .{
            .mesh_type = case.mesh_type,
            .normals = .none,
            .coords = sim.coords,
            .connect = sim.connect,
            .disp = if (idx % 2 == 1) disp else null,
            .shaders = shaders,
        };
    }

    // Rotate plate (mesh 5) 90 degrees about Z, then centre all 6 meshes.
    for (0..meshes[5].coords.getNodesNum()) |nn| {
        const xx = meshes[5].coords.x(nn);
        const yy = meshes[5].coords.y(nn);
        meshes[5].coords.mat.set(nn, 0, -yy);
        meshes[5].coords.mat.set(nn, 1, xx);
    }
    for (mesh_centers, 0..) |center, ii| {
        luca.sceneops.centerMeshGroupAt(&meshes, luca.sceneops.meshGroupSingle(ii), center);
    }

    const deg = std.math.degreesToRadians;
    const brown: luca.DistortParams = .{ .brown_con = .{
        .k1 = -0.12,
        .k2 = 0.035,
        .p1 = 0.0002,
        .p2 = -0.0001,
    } };
    const gaussian: luca.PointSpreadFunc = .{ .gaussian = .{
        .sigma_px = 0.65,
        .supp_rad_px = 2.0,
    } };
    const aniso_gaussian: luca.PointSpreadFunc = .{ .anisotropic_gaussian = .{
        .sigma_x_px = 0.55,
        .sigma_y_px = 0.9,
        .theta_rad = deg(25.0),
        .supp_rad_px = 2.5,
    } };
    const target = luca.sceneops.boundsCenterOverMeshes(&meshes);

    const cam_specs = [_]struct {
        gold_cam_idx: usize,
        pixels_num: [2]u32,
        rot: luca.Rotation,
        sub_sample: u32,
        distort: luca.DistortParams,
        psf: luca.PointSpreadFunc,
    }{
        .{
            .gold_cam_idx = 0,
            .pixels_num = .{ 400, 250 },
            .rot = luca.Rotation.init(0.0, 0.0, 0.0),
            .sub_sample = 1,
            .distort = .none,
            .psf = .{ .pixel_box = .{} },
        },
        .{
            .gold_cam_idx = 1,
            .pixels_num = .{ 400, 250 },
            .rot = luca.Rotation.init(0.0, deg(25.0), 0.0),
            .sub_sample = 2,
            .distort = brown,
            .psf = .{ .pixel_box = .{} },
        },
        .{
            .gold_cam_idx = 2,
            .pixels_num = .{ 250, 400 },
            .rot = luca.Rotation.init(0.0, deg(-28.0), 0.0),
            .sub_sample = 2,
            .distort = .none,
            .psf = gaussian,
        },
        .{
            .gold_cam_idx = 3,
            .pixels_num = .{ 400, 250 },
            .rot = luca.Rotation.init(deg(90.0), deg(25.0), 0.0),
            .sub_sample = 2,
            .distort = brown,
            .psf = gaussian,
        },
        .{
            .gold_cam_idx = 4,
            .pixels_num = .{ 400, 250 },
            .rot = luca.Rotation.init(deg(18.0), deg(38.0), deg(26.0)),
            .sub_sample = 2,
            .distort = .none,
            .psf = aniso_gaussian,
        },
        .{
            .gold_cam_idx = 5,
            .pixels_num = .{ 400, 250 },
            .rot = luca.Rotation.init(deg(-90.0), deg(-20.0), deg(5.0)),
            .sub_sample = 2,
            .distort = brown,
            .psf = .{ .pixel_box = .{} },
        },
    };

    const cams_to_check: usize = if (C == 1) cam_specs.len else 2;
    const cameras = try alloc.alloc(luca.CameraInput, cams_to_check);
    for (cam_specs[0..cams_to_check], 0..) |spec, ii| {
        cameras[ii] = .{
            .pixels_num = spec.pixels_num,
            .pixels_size = pixel_size_zoo,
            .pos_world = luca.cameraframeops.posFillFrameFromRotOverMeshesAndTarg(
                &meshes,
                target,
                spec.pixels_num,
                pixel_size_zoo,
                focal_length_zoo,
                spec.rot,
                1.1,
            ),
            .rot_world = spec.rot,
            .roi_cent_world = target,
            .focal_length = focal_length_zoo,
            .sub_sample = spec.sub_sample,
            .background_value = 127.5,
            .distort = spec.distort,
            .psf = spec.psf,
            .render_format = if (C == 3) .rgb else .mono,
        };
    }

    const result_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        cameras,
        &meshes,
        .{ .save_strategy = .memory },
        null,
    );
    const result = result_opt orelse return error.NoResult;

    const gold_root = if (C == 1) "gold/basic/featurezoo_mono" else "gold/basic/featurezoo_rgb";
    for (cam_specs[0..cams_to_check], 0..) |spec, cc| {
        // Cam 3 has 1 steep-angle silhouette subpixel blurred across a 5x5 PSF footprint
        // (pending adaptive Bezier hull multiroot parity); all other 5 cameras require 0 diffs.
        const allowed_px: usize = if (spec.gold_cam_idx == 3) 25 else 0;
        for (0..2) |ff| {
            for (0..C) |ch| {
                const gold_path = try std.fmt.allocPrint(
                    alloc,
                    "{s}/cam{d}_frame{d}_field{d}.fimg",
                    .{ gold_root, spec.gold_cam_idx, ff, ch },
                );
                try goldcmp.compareFrameToGoldFimgAllowEdgePixels(
                    alloc,
                    io,
                    &result,
                    cc,
                    ff,
                    ch,
                    1,
                    gold_path,
                    goldcmp.REL_TOL,
                    goldcmp.ABS_TOL,
                    allowed_px,
                );
            }
        }
    }
}
