// --------------------------------------------------------------------------------------
// Riley GPU: Full Test Suite — All 8 Texture Samplers & All 9 Function Builtins vs Gold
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

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    try checkTextureSamplersGold(allocator, io);
    try checkFunctionBuiltinsGold(allocator, io);
    try checkElementalAndIndexedUVs(allocator, io);
}

fn checkTextureSamplersGold(allocator: std.mem.Allocator, io: std.Io) !void {
    if (F != f64) return;

    var textures = try fullfixtures.FullTextures.init(allocator, io);
    defer textures.deinit(allocator);
    var scene = try fullfixtures.prepareScene0(allocator, io, .quad4);
    defer scene.deinit(allocator);

    const samplers = [_]struct { tag: []const u8, cfg: luca.TexSampConfig }{
        .{ .tag = "nearest_direct", .cfg = .{ .sample = .nearest, .mode = .direct } },
        .{ .tag = "linear_direct", .cfg = .{ .sample = .linear, .mode = .direct } },
        .{ .tag = "cubic_catmull_rom_direct", .cfg = .{ .sample = .cubic_catmull_rom, .mode = .direct } },
        .{ .tag = "cubic_catmull_rom_lut_lerp", .cfg = .{ .sample = .cubic_catmull_rom, .mode = .lut_lerp } },
        .{ .tag = "cubic_mitchell_netravali_direct", .cfg = .{ .sample = .cubic_mitchell_netravali, .mode = .direct } },
        .{ .tag = "cubic_mitchell_netravali_lut_lerp", .cfg = .{ .sample = .cubic_mitchell_netravali, .mode = .lut_lerp } },
        .{ .tag = "cubic_bspline_direct", .cfg = .{ .sample = .cubic_bspline, .mode = .direct } },
        .{ .tag = "cubic_bspline_lut_lerp", .cfg = .{ .sample = .cubic_bspline, .mode = .lut_lerp } },
        .{ .tag = "lanczos2_direct", .cfg = .{ .sample = .lanczos2, .mode = .direct } },
        .{ .tag = "lanczos2_lut_lerp", .cfg = .{ .sample = .lanczos2, .mode = .lut_lerp } },
        .{ .tag = "lanczos3_direct", .cfg = .{ .sample = .lanczos3, .mode = .direct } },
        .{ .tag = "lanczos3_lut_lerp", .cfg = .{ .sample = .lanczos3, .mode = .lut_lerp } },
        .{ .tag = "quintic_bspline_direct", .cfg = .{ .sample = .quintic_bspline, .mode = .direct } },
        .{ .tag = "quintic_bspline_lut_lerp", .cfg = .{ .sample = .quintic_bspline, .mode = .lut_lerp } },
    };

    for (samplers) |sc| {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const meshes = [_]luca.MeshInput{
            .{
                .mesh_type = .quad4,
                .coords = scene.sphere_coords,
                .connect = scene.sphere_connect,
                .disp = scene.sphere_disp,
                .shaders = .{ .mono_direct = .{ .tex_f = .{
                    .uvs = .{ .nodal = scene.sphere_uvs.array },
                    .tex = textures.tex_f64_mono,
                    .samp_cfg = sc.cfg,
                    .scaling = .none,
                } } },
            },
            .{
                .mesh_type = .quad4,
                .coords = scene.cylinder_coords,
                .connect = scene.cylinder_connect,
                .disp = scene.cylinder_disp,
                .shaders = .{ .mono_direct = .{ .tex_f = .{
                    .uvs = .{ .nodal = scene.cylinder_uvs.array },
                    .tex = textures.tex_f64_mono,
                    .samp_cfg = sc.cfg,
                    .scaling = .none,
                } } },
            },
        };

        var cam = scene.camera_input;
        cam.render_format = .mono;
        const res_opt = try rgpu.rasterGPU(
            aa,
            io,
            &.{cam},
            &meshes,
            .{ .save_strategy = .memory },
            null,
        );
        const img = res_opt orelse return error.NoResult;

        const gold_path = try std.fmt.allocPrint(
            aa,
            "{s}/full_texture/scene0_quad4_tex_mono_f64_{s}/cam0_frame0_field0.fimg",
            .{ fullfixtures.full_gold_root, sc.tag },
        );
        try goldcmp.compareFrameToGoldFimg(
            aa,
            io,
            &img,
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

fn checkFunctionBuiltinsGold(allocator: std.mem.Allocator, io: std.Io) !void {
    if (F != f64) return;

    var scene = try fullfixtures.prepareScene0(allocator, io, .quad4);
    defer scene.deinit(allocator);

    const builtins = [_]luca.FuncShaderBuiltin{
        .constant,
        .linear,
        .quadratic,
        .sinusoidal,
        .sinusoidal_approx,
        .checker,
        .checker_smooth,
        .lambertian_normal_z,
        .eggbox,
    };

    for (builtins) |builtin| {
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const is_lamb = (builtin == .lambertian_normal_z);
        const normal_inp: luca.NormalInput = if (is_lamb) .{ .avg = null } else .none;
        const norm_tag = if (is_lamb) "normavg" else "normnone";

        const func_params = luca.shaderfunc.normFuncShaderParams(builtin, .{});

        // Mono check
        const mono_meshes = [_]luca.MeshInput{
            .{
                .mesh_type = .quad4,
                .normals = normal_inp,
                .coords = scene.sphere_coords,
                .connect = scene.sphere_connect,
                .disp = scene.sphere_disp,
                .shaders = .{ .mono_direct = .{ .func = .{
                    .builtin = builtin,
                    .params = func_params,
                    .coord_mode = .para,
                } } },
            },
            .{
                .mesh_type = .quad4,
                .normals = normal_inp,
                .coords = scene.cylinder_coords,
                .connect = scene.cylinder_connect,
                .disp = scene.cylinder_disp,
                .shaders = .{ .mono_direct = .{ .func = .{
                    .builtin = builtin,
                    .params = func_params,
                    .coord_mode = .para,
                } } },
            },
        };
        var cam_mono = scene.camera_input;
        cam_mono.render_format = .mono;
        const res_mono = (try rgpu.rasterGPU(
            aa,
            io,
            &.{cam_mono},
            &mono_meshes,
            .{ .save_strategy = .memory },
            null,
        )) orelse return error.NoResult;

        const gold_mono = try std.fmt.allocPrint(
            aa,
            "{s}/full_shader/scene0_quad4_func_mono_{s}_para_{s}/cam0_frame0_field0.fimg",
            .{ fullfixtures.full_gold_root, @tagName(builtin), norm_tag },
        );
        const tol: F = if (builtin == .sinusoidal_approx) 1e-4 else goldcmp.REL_TOL;
        try goldcmp.compareFrameToGoldFimg(
            aa,
            io,
            &res_mono,
            0,
            0,
            0,
            1,
            gold_mono,
            tol,
            tol,
        );

        // RGB check
        const rgb_stages = [_]luca.ShaderPipeStageInput{.{ .shader = .{
            .shader = .{ .func_rgb = .{
                .builtin = builtin,
                .params = func_params,
                .coord_mode = .para,
            } },
            .register_dest = .{ .kind = .channel, .index = 0 },
        } }};
        const rgb_pipe = luca.ShaderPipeInput{
            .stages = &rgb_stages,
            .resolver = .{ .identity = luca.shaderpipe.identityRegisters(3) },
        };
        const rgb_meshes = [_]luca.MeshInput{
            .{
                .mesh_type = .quad4,
                .normals = normal_inp,
                .coords = scene.sphere_coords,
                .connect = scene.sphere_connect,
                .disp = scene.sphere_disp,
                .shaders = .{ .rgb_pipe = rgb_pipe },
            },
            .{
                .mesh_type = .quad4,
                .normals = normal_inp,
                .coords = scene.cylinder_coords,
                .connect = scene.cylinder_connect,
                .disp = scene.cylinder_disp,
                .shaders = .{ .rgb_pipe = rgb_pipe },
            },
        };
        var cam_rgb = scene.camera_input;
        cam_rgb.render_format = .rgb;
        const res_rgb = (try rgpu.rasterGPU(
            aa,
            io,
            &.{cam_rgb},
            &rgb_meshes,
            .{ .save_strategy = .memory },
            null,
        )) orelse return error.NoResult;

        for (0..3) |ch| {
            const gold_rgb = try std.fmt.allocPrint(
                aa,
                "{s}/full_shader/scene0_quad4_func_rgb_{s}_para_{s}/cam0_frame0_field{d}.fimg",
                .{ fullfixtures.full_gold_root, @tagName(builtin), norm_tag, ch },
            );
            try goldcmp.compareFrameToGoldFimg(
                aa,
                io,
                &res_rgb,
                0,
                0,
                ch,
                1,
                gold_rgb,
                tol,
                tol,
            );
        }
    }
}

fn checkElementalAndIndexedUVs(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    var coords_mem = [_]F{
        -1.0, -1.0, -2.0,
        1.0,  -1.0, -2.0,
        1.0,  1.0,  -2.0,
        -1.0, 1.0,  -2.0,
    };
    var conn_mem = [_]usize{ 0, 1, 2, 3 };
    const coords = luca.Coords.init(&coords_mem, 4);
    const connect = luca.Connect.init(&conn_mem, 1, 4);

    var nodal_uvs = try rgpu.lm.NDArray(F).initFlat(aa, &.{ 4, 2 });
    const uv_vals = [4][2]F{ .{ 0.0, 0.0 }, .{ 1.0, 0.0 }, .{ 1.0, 1.0 }, .{ 0.0, 1.0 } };
    for (uv_vals, 0..) |uv, nn| {
        nodal_uvs.set(&.{ nn, 0 }, uv[0]);
        nodal_uvs.set(&.{ nn, 1 }, uv[1]);
    }

    var elem_uvs = try rgpu.lm.NDArray(F).initFlat(aa, &.{ 1, 4, 2 });
    for (uv_vals, 0..) |uv, nn| {
        elem_uvs.set(&.{ 0, nn, 0 }, uv[0]);
        elem_uvs.set(&.{ 0, nn, 1 }, uv[1]);
    }

    var idx_slice = [_]usize{ 0, 1, 2, 3 };
    const idx_table = luca.IndexTable.init(&idx_slice, 1, 4);

    const cam = luca.CameraInput{
        .pixels_num = .{ 32, 32 },
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -2.0 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = 20.0,
        .sub_sample = 2,
    };

    const layouts = [_]luca.UVInput{
        .{ .nodal = nodal_uvs },
        .{ .elemental = elem_uvs },
        .{ .indexed = .{ .values = nodal_uvs, .connect = idx_table } },
    };

    var ref_img: ?rgpu.lm.NDArray(F) = null;
    for (layouts) |uv_layout| {
        const mesh = luca.MeshInput{
            .mesh_type = .quad4,
            .coords = coords,
            .connect = connect,
            .disp = null,
            .shaders = .{ .mono_direct = .{ .func = .{
                .uvs = uv_layout,
                .builtin = .linear,
                .params = .{ .settings = .{ .linear = .{} } },
                .coord_mode = .uv,
            } } },
        };
        const img = (try rgpu.rasterGPU(
            aa,
            io,
            &.{cam},
            &.{mesh},
            .{ .save_strategy = .memory },
            null,
        )) orelse return error.NoResult;

        if (ref_img) |ref| {
            for (ref.slice, img.slice) |a, b| {
                try std.testing.expectApproxEqAbs(a, b, 1e-12);
            }
        } else {
            ref_img = img;
        }
    }
}
