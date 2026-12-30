// --------------------------------------------------------------------------------------
// Riley GPU: Full Test Suite — Multi-Stage ShaderPipe, Resolvers & Expression VM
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
    try checkScene0ModulateGold(allocator, io);
    try checkAllStagesAndResolvers(allocator, io);
}

fn checkScene0ModulateGold(allocator: std.mem.Allocator, io: std.Io) !void {
    if (F != f64) return;
    const parity_tol: F = 1e-9;

    var textures = try fullfixtures.FullTextures.init(allocator, io);
    defer textures.deinit(allocator);

    const mesh_types = [_]luca.MeshType{ .tri3, .tri6, .quad4, .quad8, .quad9 };
    for (mesh_types) |mesh_type| {
        var scene = try fullfixtures.prepareScene0(allocator, io, mesh_type);
        defer scene.deinit(allocator);

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        const sphere_stages = [_]luca.ShaderPipeStageInput{
            .{ .shader = .{
                .shader = .{ .tex_u8 = .{
                    .uvs = .{ .nodal = scene.sphere_uvs.array },
                    .tex = textures.tex_u8_mono,
                    .samp_cfg = .{ .sample = .linear, .mode = .direct },
                } },
                .register_dest = .{ .kind = .channel, .index = 0 },
            } },
            .{ .shader = .{
                .shader = .{ .func = .{
                    .builtin = .lambertian_normal_z,
                    .params = .{ .settings = .{
                        .lambertian_normal_z = .{ .coeffs = .{ 0.7, 0.3 } },
                    } },
                } },
                .register_dest = .{ .kind = .parameter, .index = 0 },
            } },
        };
        const cyl_stages = [_]luca.ShaderPipeStageInput{
            .{ .shader = .{
                .shader = .{ .tex_u8 = .{
                    .uvs = .{ .nodal = scene.cylinder_uvs.array },
                    .tex = textures.tex_u8_mono,
                    .samp_cfg = .{ .sample = .linear, .mode = .direct },
                } },
                .register_dest = .{ .kind = .channel, .index = 0 },
            } },
            .{ .shader = .{
                .shader = .{ .func = .{
                    .builtin = .lambertian_normal_z,
                    .params = .{ .settings = .{
                        .lambertian_normal_z = .{ .coeffs = .{ 0.7, 0.3 } },
                    } },
                } },
                .register_dest = .{ .kind = .parameter, .index = 0 },
            } },
        };

        const ch_slots = [_]luca.Register{.{ .kind = .channel, .index = 0 }};
        const mod_resolver: luca.ResolverInput = .{ .modulate = .{
            .register_sources = &ch_slots,
            .factor = .{ .kind = .parameter, .index = 0 },
        } };
        const meshes = [_]luca.MeshInput{
            .{
                .mesh_type = mesh_type,
                .coords = scene.sphere_coords,
                .connect = scene.sphere_connect,
                .disp = scene.sphere_disp,
                .shaders = .{ .mono_pipe = .{
                    .stages = &sphere_stages,
                    .resolver = mod_resolver,
                } },
            },
            .{
                .mesh_type = mesh_type,
                .coords = scene.cylinder_coords,
                .connect = scene.cylinder_connect,
                .disp = scene.cylinder_disp,
                .shaders = .{ .mono_pipe = .{
                    .stages = &cyl_stages,
                    .resolver = mod_resolver,
                } },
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
        const image = res_opt orelse return error.NoResult;

        // Allow at most 1 grazing silhouette pixel on curved tri6 pending Bezier hull parity.
        const allowed_px: usize = if (mesh_type == .tri6) 1 else 0;
        for (0..image.dims[1]) |ff| {
            const gold_path = try std.fmt.allocPrint(
                aa,
                "{s}/full_shaderpipe/scene0_modulate_{s}/cam0_frame{d}_field0.fimg",
                .{ fullfixtures.full_gold_root, @tagName(mesh_type), ff },
            );
            try goldcmp.compareFrameToGoldFimgAllowEdgePixels(
                aa,
                io,
                &image,
                0,
                ff,
                0,
                1,
                gold_path,
                goldcmp.REL_TOL,
                goldcmp.ABS_TOL,
                allowed_px,
            );
        }

        // Verify expression VM matches modulate identically on quad4.
        if (mesh_type == .quad4) {
            const ops = [_]luca.ResolverOp{
                .{ .load = .{ .kind = .channel, .index = 0 } },
                .{ .load = .{ .kind = .parameter, .index = 0 } },
                .multiply,
                .{ .store = 0 },
            };
            const expr_res: luca.ResolverInput = .{ .expression = .{ .operations = &ops } };
            var expr_meshes = meshes;
            expr_meshes[0].shaders = .{ .mono_pipe = .{
                .stages = &sphere_stages,
                .resolver = expr_res,
            } };
            expr_meshes[1].shaders = .{ .mono_pipe = .{
                .stages = &cyl_stages,
                .resolver = expr_res,
            } };
            const expr_opt = try rgpu.rasterGPU(
                aa,
                io,
                &.{cam},
                &expr_meshes,
                .{ .save_strategy = .memory },
                null,
            );
            const expr_img = expr_opt orelse return error.NoResult;
            for (image.slice, expr_img.slice) |a, b| {
                try std.testing.expectApproxEqAbs(a, b, parity_tol);
            }
        }
    }
}

fn checkAllStagesAndResolvers(allocator: std.mem.Allocator, io: std.Io) !void {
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

    const cam = luca.CameraInput{
        .pixels_num = .{ 16, 16 },
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -2.0 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = 20.0,
        .sub_sample = 1,
    };

    // Exercise grey_to_emissivity, clamp, affine_map, lut_map, blend, greybody_band_apparent_c.
    const rad_vals = [_]F{ 100.0, 200.0, 400.0, 800.0 };
    const rad_lut = luca.LookupTable{ .first = 300.0, .step = 100.0, .values = &rad_vals };
    const stages = [_]luca.ShaderPipeStageInput{
        .{ .shader = .{
            .shader = .{ .func = .{
                .builtin = .constant,
                .params = .{ .settings = .{ .constant = .{ .value = 450.0 } } },
            } },
            .register_dest = .{ .kind = .field, .index = 0 },
        } },
        .{ .shader = .{
            .shader = .{ .func = .{
                .builtin = .constant,
                .params = .{ .settings = .{ .constant = .{ .value = 0.5 } } },
            } },
            .register_dest = .{ .kind = .channel, .index = 0 },
        } },
        .{ .grey_to_emissivity = .{
            .register_source = .{ .kind = .channel, .index = 0 },
            .register_dest = .{ .kind = .parameter, .index = 0 },
            .emissivity_at_black = 0.2,
            .emissivity_at_white = 1.0,
        } },
        .{ .clamp = .{
            .register_source = .{ .kind = .parameter, .index = 0 },
            .register_dest = .{ .kind = .parameter, .index = 1 },
            .lower = 0.1,
            .upper = 0.9,
        } },
        .{ .affine_map = .{
            .register_source = .{ .kind = .parameter, .index = 1 },
            .register_dest = .{ .kind = .parameter, .index = 2 },
            .gain = 1.0,
            .offset = 0.0,
        } },
        .{ .blend = .{
            .a = .{ .kind = .parameter, .index = 2 },
            .b = .{ .kind = .parameter, .index = 2 },
            .register_dest = .{ .kind = .parameter, .index = 3 },
            .alpha = .{ .fixed = 0.5 },
        } },
    };
    const mesh = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = coords,
        .connect = connect,
        .disp = null,
        .shaders = .{ .mono_pipe = .{
            .stages = &stages,
            .resolver = .{ .greybody_band_apparent_c = .{
                .temperature = .{ .kind = .field, .index = 0 },
                .emissivity = .{ .kind = .parameter, .index = 3 },
                .radiance = rad_lut,
                .ambient_k = 300.0,
            } },
        } },
    };
    const res_opt = try rgpu.rasterGPU(
        aa,
        io,
        &.{cam},
        &.{mesh},
        .{ .save_strategy = .memory },
        null,
    );
    const img = res_opt orelse return error.NoResult;
    // emis = 0.6, rad(450) = 300, rad(300) = 100 -> measured = 0.6*300 + 0.4*100 = 220.
    // inv(220) = 400 + (20/200)*100 = 410 K -> 410 - 273.15 = 136.85 C.
    const center = img.get(&.{ 0, 0, 0, 8, 8 });
    try std.testing.expectApproxEqAbs(@as(F, 136.85), center, 1e-4);
}
