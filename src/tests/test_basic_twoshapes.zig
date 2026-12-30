// --------------------------------------------------------------------------------------
// Riley GPU: Basic Test Suite — Two-Shapes Across Shaders & Mesh Types vs CPU Riley Gold
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rileygpu = @import("rileygpu");
const luca = rileygpu.luca;
const goldcmp = @import("../dev_support/goldcmp.zig");
const F = rileygpu.maths.F;

const pixel_num_twoshapes = [2]u32{ 160, 100 };
const pixel_size_twoshapes = [2]F{ @floatCast(5.3e-6), @floatCast(5.3e-6) };
const focal_length_twoshapes: F = @floatCast(50.0e-3);

const TwoShapesShaderKind = enum {
    nodal_grey,
    nodal_rgb,
    tex_u8_mono_catmull_direct,
    tex_u8_mono_catmull_lutlerp,
    tex_u8_mono_linear_direct,
    tex_u16_mono_catmull_direct,
    tex_f64_mono_catmull_direct,
    tex_u8_rgb_catmull_direct,
    func_checker_uvs,
    func_eggbox_worldc,
    func_lambertian_normavg,
    func_lambertian_normexact,
    func_rgb_checker_uvs,

    pub fn isRgb(self: TwoShapesShaderKind) bool {
        return switch (self) {
            .nodal_rgb, .tex_u8_rgb_catmull_direct, .func_rgb_checker_uvs => true,
            else => false,
        };
    }
};

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    if (F != f64) {
        return;
    }
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const tex_u8_grey = try luca.imageio.loadImage(
        u8,
        1,
        alloc,
        io,
        "texture/speck128_mono_u8.bmp",
        .bmp,
    );
    const tex_u8_rgb = try luca.imageio.loadImage(
        u8,
        3,
        alloc,
        io,
        "texture/speck128_rgb_u8.bmp",
        .bmp,
    );
    const tex_u16_grey = try luca.imageio.loadImage(
        u16,
        1,
        alloc,
        io,
        "texture/speck128_mono_u16.tiff",
        .tiff,
    );

    var tex_f64_grey = try luca.TexDataFix(F, 1).init(
        alloc,
        tex_u16_grey.rows_num,
        tex_u16_grey.cols_num,
    );
    for (tex_u16_grey.array.slice, 0..) |px_val, ii| {
        tex_f64_grey.array.slice[ii] = @as(F, @floatFromInt(px_val)) / 65535.0;
    }

    const mesh_types = [_]luca.MeshType{ .tri3, .tri6, .quad4, .quad8, .quad9 };
    const shader_kinds = std.enums.values(TwoShapesShaderKind);

    for (mesh_types) |mesh_type| {
        for (shader_kinds) |shader_kind| {
            try runTwoShapesCase(
                allocator,
                io,
                mesh_type,
                shader_kind,
                tex_u8_grey,
                tex_u8_rgb,
                tex_u16_grey,
                tex_f64_grey,
            );
        }
    }
}

// --------------------------------------------------------------------------------------
// Internal Helpers
// --------------------------------------------------------------------------------------

fn sliceFieldToSingleFrame(
    alloc: std.mem.Allocator,
    field: luca.Field,
) !luca.Field {
    const node_n = field.getCoordN();
    const chan_n = field.getFieldsN();
    var out = try luca.Field.initAlloc(alloc, 1, node_n, chan_n);
    for (0..node_n) |nn| {
        for (0..chan_n) |cc| {
            out.array.set(&.{ 0, nn, cc }, field.array.get(&.{ 0, nn, cc }));
        }
    }
    return out;
}

fn buildRgbField(
    alloc: std.mem.Allocator,
    temp: luca.Field,
    disp: luca.Field,
) !luca.Field {
    const time_n = temp.getTimeN();
    const node_n = temp.getCoordN();
    var out = try luca.Field.initAlloc(alloc, time_n, node_n, 3);
    for (0..time_n) |tt| {
        for (0..node_n) |nn| {
            out.array.set(&.{ tt, nn, 0 }, temp.array.get(&.{ tt, nn, 0 }));
            out.array.set(&.{ tt, nn, 1 }, disp.array.get(&.{ tt, nn, 0 }));
            out.array.set(&.{ tt, nn, 2 }, disp.array.get(&.{ tt, nn, 1 }));
        }
    }
    return out;
}

fn loadShapeMesh(
    alloc: std.mem.Allocator,
    io: std.Io,
    shape_name: []const u8,
    mesh_type: luca.MeshType,
    shader_kind: TwoShapesShaderKind,
    tex_u8_grey: luca.TexDataFix(u8, 1),
    tex_u8_rgb: luca.TexDataFix(u8, 3),
    tex_u16_grey: luca.TexDataFix(u16, 1),
    tex_f64_grey: luca.TexDataFix(F, 1),
) !luca.MeshInput {
    const dir = try std.fmt.allocPrint(
        alloc,
        "data/shapes/{s}/{s}/",
        .{ shape_name, @tagName(mesh_type) },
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

    const temp = try sliceFieldToSingleFrame(alloc, sim.field orelse return error.MissingTemp);
    const disp = try sliceFieldToSingleFrame(alloc, sim.disp orelse return error.MissingDisp);

    const shaders: luca.MeshShaderSetInput = if (shader_kind.isRgb()) blk: {
        const pipe_source: luca.PipeSourceInput = switch (shader_kind) {
            .nodal_rgb => .{ .nodal = .{
                .field = try buildRgbField(alloc, temp, disp),
                .output_gain = 255.0,
                .scaling = .auto,
                .scale_over = .over_frames,
            } },
            .tex_u8_rgb_catmull_direct => .{ .tex_rgb_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = tex_u8_rgb,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .direct },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .func_rgb_checker_uvs => .{ .func_rgb = .{
                .uvs = .{ .nodal = uvs.array },
                .coord_mode = .uv,
                .builtin = .checker,
                .params = .{
                    .coord_scale = .{ 20.0, 20.0 },
                    .settings = .{ .checker = .{} },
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
        const mono_shader: luca.ShaderMonoInput = switch (shader_kind) {
            .nodal_grey => .{ .nodal = .{
                .field = temp,
                .output_gain = 255.0,
                .scaling = .auto,
                .scale_over = .over_frames,
            } },
            .tex_u8_mono_catmull_direct => .{ .tex_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = tex_u8_grey,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .direct },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .tex_u8_mono_catmull_lutlerp => .{ .tex_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = tex_u8_grey,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .lut_lerp },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .tex_u8_mono_linear_direct => .{ .tex_u8 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = tex_u8_grey,
                .samp_cfg = .{ .sample = .linear, .mode = .direct },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .tex_u16_mono_catmull_direct => .{ .tex_u16 = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = tex_u16_grey,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .direct },
                .output_gain = 65535.0,
                .scaling = .auto,
            } },
            .tex_f64_mono_catmull_direct => .{ .tex_f = .{
                .uvs = .{ .nodal = uvs.array },
                .tex = tex_f64_grey,
                .samp_cfg = .{ .sample = .cubic_catmull_rom, .mode = .direct },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .func_checker_uvs => .{ .func = .{
                .uvs = .{ .nodal = uvs.array },
                .coord_mode = .uv,
                .builtin = .checker,
                .params = .{
                    .coord_scale = .{ 20.0, 20.0 },
                    .settings = .{ .checker = .{} },
                },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .func_eggbox_worldc => .{ .func = .{
                .coord_mode = .world_reference,
                .builtin = .eggbox,
                .params = .{
                    .coord_scale = .{ 1.0, 1.0 },
                    .settings = .{ .eggbox = .{ .pitch = .{ 0.005, 0.005 } } },
                },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .func_lambertian_normavg => .{ .func = .{
                .coord_mode = .para,
                .builtin = .lambertian_normal_z,
                .params = .{ .settings = .{ .lambertian_normal_z = .{} } },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            .func_lambertian_normexact => .{ .func = .{
                .coord_mode = .para,
                .builtin = .lambertian_normal_z,
                .params = .{ .settings = .{ .lambertian_normal_z = .{} } },
                .output_gain = 255.0,
                .scaling = .auto,
            } },
            else => unreachable,
        };
        break :blk .{ .mono_direct = mono_shader };
    };

    return .{
        .mesh_type = mesh_type,
        .normals = switch (shader_kind) {
            .func_lambertian_normavg => .{ .avg = null },
            .func_lambertian_normexact => .exact,
            else => .none,
        },
        .coords = sim.coords,
        .connect = sim.connect,
        .disp = disp,
        .shaders = shaders,
    };
}

fn runTwoShapesCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    mesh_type: luca.MeshType,
    shader_kind: TwoShapesShaderKind,
    tex_u8_grey: luca.TexDataFix(u8, 1),
    tex_u8_rgb: luca.TexDataFix(u8, 3),
    tex_u16_grey: luca.TexDataFix(u16, 1),
    tex_f64_grey: luca.TexDataFix(F, 1),
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var meshes = [_]luca.MeshInput{
        try loadShapeMesh(
            alloc,
            io,
            "cube_surf",
            mesh_type,
            shader_kind,
            tex_u8_grey,
            tex_u8_rgb,
            tex_u16_grey,
            tex_f64_grey,
        ),
        try loadShapeMesh(
            alloc,
            io,
            "sphere_surf",
            mesh_type,
            shader_kind,
            tex_u8_grey,
            tex_u8_rgb,
            tex_u16_grey,
            tex_f64_grey,
        ),
    };

    luca.sceneops.centerMeshGroupAt(&meshes, luca.sceneops.meshGroupSingle(0), .{ 0.0045, 0.0, -0.010 });
    luca.sceneops.centerMeshGroupAt(&meshes, luca.sceneops.meshGroupSingle(1), .{ -0.0045, 0.0, 0.0 });

    const target = luca.sceneops.boundsCenterOverMeshes(&meshes);
    const rot = luca.Rotation.init(
        0.0,
        std.math.degreesToRadians(20.0),
        std.math.degreesToRadians(-20.0),
    );
    const pos = luca.cameraframeops.posFillFrameFromRotOverMeshesAndTarg(
        &meshes,
        target,
        pixel_num_twoshapes,
        pixel_size_twoshapes,
        focal_length_twoshapes,
        rot,
        0.9,
    );

    const is_rgb = shader_kind.isRgb();
    const cam_inp = luca.CameraInput{
        .render_format = if (is_rgb) .rgb else .mono,
        .pixels_num = pixel_num_twoshapes,
        .pixels_size = pixel_size_twoshapes,
        .pos_world = pos,
        .rot_world = rot,
        .roi_cent_world = target,
        .focal_length = focal_length_twoshapes,
        .sub_sample = 2,
        .background_value = 127.5,
        .distort = .none,
    };

    const result_opt = try rileygpu.rasterGPU(
        alloc,
        io,
        &.{cam_inp},
        &meshes,
        .{ .save_strategy = .memory },
        null,
    );
    const result = result_opt orelse return error.NoResult;

    const chans_to_check: usize = if (is_rgb) 3 else 1;
    for (0..chans_to_check) |ch| {
        const gold_path = try std.fmt.allocPrint(
            alloc,
            "gold/basic/twoshapes_{s}_{s}/cam0_frame0_field{d}.fimg",
            .{ @tagName(mesh_type), @tagName(shader_kind), ch },
        );

        try goldcmp.compareFrameToGoldFimg(
            alloc,
            io,
            &result,
            0,
            0,
            ch,
            1,
            gold_path,
            goldcmp.REL_TOL,
            goldcmp.ABS_TOL,
        );
    }
}
