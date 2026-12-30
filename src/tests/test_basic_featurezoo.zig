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
    const texture = try luca.imageio.loadBMP(u8, C, alloc, io, tex_path);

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

        var shaders: luca.MeshShaderSetInput = .{};
        if (C == 3) {
            switch (idx) {
                0, 2 => {
                    shaders.rgb_tex_u8 = .{
                        .uvs = uvs.array,
                        .tex = texture,
                        .samp_cfg = .{
                            .sample = if (idx == 0) .cubic_catmull_rom else .linear,
                            .mode = if (idx == 0) .lut_lerp else .direct,
                        },
                        .output_gain = 255.0,
                        .scaling = .auto,
                    };
                },
                1 => {
                    shaders.rgb_nodal = .{
                        .field = try buildRgbFieldTwoFrames(alloc, temp, disp),
                        .output_gain = 255.0,
                        .scaling = .auto,
                        .scale_over = .over_frames,
                    };
                },
                5 => {
                    const rgb_nodal = try buildRgbFieldTwoFrames(alloc, temp, disp);
                    shaders.rgb_elem = .{
                        .field = try buildElemFieldFromNodal(alloc, &sim.connect, &rgb_nodal),
                        .output_gain = 255.0,
                        .scaling = .auto,
                        .scale_over = .within_frames,
                    };
                },
                3 => {
                    shaders.rgb_func = .{
                        .coord_mode = .world_reference,
                        .builtin = .checker,
                        .params = .{
                            .coord_scale = .{ 1000.0, 1000.0 },
                            .settings = .{ .checker = .{} },
                        },
                        .output_gain = 255.0,
                        .scaling = .auto,
                    };
                },
                4 => {
                    shaders.rgb_func = .{
                        .coord_mode = .world_deformed,
                        .builtin = .eggbox,
                        .params = .{
                            .coord_scale = .{ 1.0, 1.0 },
                            .settings = .{ .eggbox = .{ .pitch = .{ 0.005, 0.005 } } },
                        },
                        .output_gain = 255.0,
                        .scaling = .auto,
                    };
                },
                else => unreachable,
            }
        } else {
            switch (idx) {
                0, 2 => {
                    shaders.mono_direct = .{ .tex_u8 = .{
                        .uvs = uvs.array,
                        .tex = texture,
                        .samp_cfg = .{
                            .sample = if (idx == 0) .cubic_catmull_rom else .linear,
                            .mode = if (idx == 0) .lut_lerp else .direct,
                        },
                        .output_gain = 255.0,
                        .scaling = .auto,
                    } };
                },
                1 => {
                    shaders.mono_direct = .{ .nodal = .{
                        .field = temp,
                        .output_gain = 255.0,
                        .scaling = .auto,
                        .scale_over = .over_frames,
                    } };
                },
                5 => {
                    shaders.mono_direct = .{ .elem = .{
                        .field = try buildElemFieldFromNodal(alloc, &sim.connect, &temp),
                        .output_gain = 255.0,
                        .scaling = .auto,
                        .scale_over = .within_frames,
                    } };
                },
                3 => {
                    shaders.mono_direct = .{ .func = .{
                        .coord_mode = .world_reference,
                        .builtin = .checker,
                        .params = .{
                            .coord_scale = .{ 1000.0, 1000.0 },
                            .settings = .{ .checker = .{} },
                        },
                        .output_gain = 255.0,
                        .scaling = .auto,
                    } };
                },
                4 => {
                    shaders.mono_direct = .{ .func = .{
                        .coord_mode = .world_deformed,
                        .builtin = .eggbox,
                        .params = .{
                            .coord_scale = .{ 1.0, 1.0 },
                            .settings = .{ .eggbox = .{ .pitch = .{ 0.005, 0.005 } } },
                        },
                        .output_gain = 255.0,
                        .scaling = .auto,
                    } };
                },
                else => unreachable,
            }
        }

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
    for (&meshes, mesh_centers) |*mesh_ptr, center| {
        luca.sceneops.centerMeshAt(mesh_ptr, center);
    }

    const deg = std.math.degreesToRadians;
    const brown: luca.DistortParams = .{ .brown_con = .{
        .k1 = -0.12,
        .k2 = 0.035,
        .p1 = 0.0002,
        .p2 = -0.0001,
    } };
    const target = luca.sceneops.boundsCenterOverMeshes(&meshes);

    // Compare Cam 0 (face on pinhole), Cam 1 (tilt + Brown), and Cam 5 (compound rot + Brown).
    const cam_specs = [_]struct {
        gold_cam_idx: usize,
        rot: luca.Rotation,
        sub_sample: u32,
        distort: luca.DistortParams,
    }{
        .{ .gold_cam_idx = 0, .rot = luca.Rotation.init(0.0, 0.0, 0.0), .sub_sample = 1, .distort = .none },
        .{ .gold_cam_idx = 1, .rot = luca.Rotation.init(0.0, deg(25.0), 0.0), .sub_sample = 2, .distort = brown },
        .{ .gold_cam_idx = 5, .rot = luca.Rotation.init(deg(-90.0), deg(-20.0), deg(5.0)), .sub_sample = 2, .distort = brown },
    };

    var cameras: [cam_specs.len]luca.CameraInput = undefined;
    for (cam_specs, 0..) |spec, ii| {
        cameras[ii] = .{
            .pixels_num = .{ 400, 250 },
            .pixels_size = pixel_size_zoo,
            .pos_world = luca.cameraframeops.posFillFrameFromRotOverMeshesAndTarg(
                &meshes,
                target,
                .{ 400, 250 },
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
            .render_format = if (C == 3) .rgb else .mono,
        };
    }

    const result_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &cameras,
        &meshes,
        .{ .save_strategy = .memory },
        null,
    );
    const result = result_opt orelse return error.NoResult;

    const gold_root = if (C == 1) "gold/basic/featurezoo_mono" else "gold/basic/featurezoo_rgb";
    const cams_to_check: usize = if (C == 1) cam_specs.len else 2;
    for (cam_specs[0..cams_to_check], 0..) |spec, cc| {
        for (0..2) |ff| {
            for (0..C) |ch| {
                const gold_path = try std.fmt.allocPrint(
                    alloc,
                    "{s}/cam{d}_frame{d}_field{d}.fimg",
                    .{ gold_root, spec.gold_cam_idx, ff, ch },
                );
                try goldcmp.compareFrameToGoldFimg(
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
                );
            }
        }
    }
}
