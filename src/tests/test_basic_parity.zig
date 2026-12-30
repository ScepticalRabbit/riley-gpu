// --------------------------------------------------------------------------------------
// Riley GPU: Core Parity Regression Tests
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rgpu = @import("rileygpu");
const luca = rgpu.luca;
const F = rgpu.maths.F;

const PARITY_TOL: F = if (F == f64) 1e-11 else 1e-4;

fn makeQuadCam(sub_sample: u32) luca.CameraInput {
    return .{
        .pixels_num = .{ 48, 48 },
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -1.0 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = 30.0,
        .sub_sample = sub_sample,
        .background_value = 0.0,
    };
}

fn expectSlicesApprox(a: []const F, b: []const F, tol: F) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |va, vb| {
        try std.testing.expectApproxEqAbs(va, vb, tol);
    }
}

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    try testPsfBufferModesParity(allocator, io);
    try testMultiCameraFilteringAndIrFrames(allocator, io);
    try testInputValidationTiers(allocator, io);
    try testTexMultiAndFuncScaling(allocator, io);
    try testAdaptiveHullAndSolverModes(allocator, io);
    try testTri3OptParityAndDistortReject(allocator, io);
    try testTimingAndAdvancedApi(allocator, io);
}

fn testPsfBufferModesParity(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var coords_mem = [_]F{
        -0.5, -0.5, -1.0,
        0.5,  -0.5, -1.0,
        0.5,  0.5,  -1.0,
        -0.5, 0.5,  -1.0,
    };
    var connect_mem = [_]usize{ 0, 1, 2, 3 };
    var uv_mem = [_]F{ 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0 };
    const uvs = try rgpu.maths.NDArray(F).init(alloc, &uv_mem, &.{ 4, 2 });

    const mesh = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = luca.Coords.init(&coords_mem, 4),
        .connect = luca.Connect.init(&connect_mem, 1, 4),
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .uvs = .{ .nodal = uvs },
            .builtin = .checker,
            .params = .{
                .coord_scale = .{ 8.0, 8.0 },
                .coord_offset = .{ 0.0, 0.0 },
                .settings = .{ .checker = .{} },
            },
            .coord_mode = .uv,
            .output_gain = 100.0,
        } } },
    };

    const psfs = [_]luca.PointSpreadFunc{
        .{ .gaussian = .{ .sigma_px = 0.8, .supp_rad_px = 2.0, .separable = .yes } },
        .{ .anisotropic_gaussian = .{
            .sigma_x_px = 0.9,
            .sigma_y_px = 0.5,
            .theta_rad = 0.4,
            .supp_rad_px = 2.0,
            .separable = .no,
        } },
    };

    for (psfs) |psf| {
        var cam = makeQuadCam(2);
        cam.psf = psf;

        const full_cfg = rgpu.RasterConfig{
            .save_strategy = .memory,
            .advanced = .{ .raster = .{ .buffer_mode = .global_subpx_full } },
        };
        const stripe_cfg = rgpu.RasterConfig{
            .save_strategy = .memory,
            .advanced = .{ .raster = .{
                .buffer_mode = .global_subpx_stripe,
                .global_subpx_stripe_size_min = 16,
                .global_subpx_stripe_size_override = 24,
            } },
        };
        const tile_cfg = rgpu.RasterConfig{
            .save_strategy = .memory,
            .advanced = .{ .raster = .{ .buffer_mode = .tile_local } },
        };

        const full_img = (try rgpu.rasterGPU(
            alloc,
            io,
            &.{cam},
            &.{mesh},
            full_cfg,
            null,
        )).?;
        const stripe_img = (try rgpu.rasterGPU(
            alloc,
            io,
            &.{cam},
            &.{mesh},
            stripe_cfg,
            null,
        )).?;
        const tile_img = (try rgpu.rasterGPU(
            alloc,
            io,
            &.{cam},
            &.{mesh},
            tile_cfg,
            null,
        )).?;

        try expectSlicesApprox(full_img.slice, stripe_img.slice, PARITY_TOL);
        try expectSlicesApprox(full_img.slice, tile_img.slice, PARITY_TOL);
    }
}

fn testMultiCameraFilteringAndIrFrames(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var coords_mem = [_]F{
        -0.5, -0.5, -1.0,
        0.5,  -0.5, -1.0,
        0.5,  0.5,  -1.0,
        -0.5, 0.5,  -1.0,
    };
    var connect_mem = [_]usize{ 0, 1, 2, 3 };

    var ir_field = try luca.Field.initAlloc(alloc, 2, 1, 1);
    ir_field.array.set(&.{ 0, 0, 0 }, 10.0);
    ir_field.array.set(&.{ 1, 0, 0 }, 20.0);

    const mesh_mono = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = luca.Coords.init(&coords_mem, 4),
        .connect = luca.Connect.init(&connect_mem, 1, 4),
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = 5.0 } } },
        } } },
    };
    const mesh_ir = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = luca.Coords.init(&coords_mem, 4),
        .connect = luca.Connect.init(&connect_mem, 1, 4),
        .disp = null,
        .shaders = .{ .ir_direct = .{ .elem = .{ .field = ir_field } } },
    };

    var cam_mono = makeQuadCam(1);
    cam_mono.render_format = .mono;
    var cam_ir = makeQuadCam(1);
    cam_ir.render_format = .ir;

    const cfg = rgpu.RasterConfig{ .save_strategy = .memory };
    const dims = try rgpu.calcAllFramesImageDims(
        &.{ cam_mono, cam_ir },
        &.{ mesh_mono, mesh_ir },
        cfg,
    );
    try std.testing.expectEqual(@as(usize, 2), dims[0]);
    try std.testing.expectEqual(@as(usize, 2), dims[1]);
    try std.testing.expectEqual(@as(usize, 1), dims[2]);

    const batch = (try rgpu.rasterGPU(
        alloc,
        io,
        &.{ cam_mono, cam_ir },
        &.{ mesh_mono, mesh_ir },
        cfg,
        null,
    )).?;

    try std.testing.expectApproxEqAbs(
        @as(F, 5.0),
        batch.get(&.{ 0, 0, 0, 24, 24 }),
        PARITY_TOL,
    );
    try std.testing.expectApproxEqAbs(
        @as(F, 10.0),
        batch.get(&.{ 1, 0, 0, 24, 24 }),
        PARITY_TOL,
    );
    try std.testing.expectApproxEqAbs(
        @as(F, 20.0),
        batch.get(&.{ 1, 1, 0, 24, 24 }),
        PARITY_TOL,
    );
}

fn testInputValidationTiers(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var coords_nan = [_]F{
        std.math.nan(F), -0.5, -1.0,
        0.5,             -0.5, -1.0,
        0.5,             0.5,  -1.0,
    };
    var connect_mem = [_]usize{ 0, 1, 2 };
    const mesh_nan = luca.MeshInput{
        .mesh_type = .tri3,
        .coords = luca.Coords.init(&coords_nan, 3),
        .connect = luca.Connect.init(&connect_mem, 1, 3),
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{ .builtin = .constant } } },
    };

    var cam = makeQuadCam(1);
    try std.testing.expectError(
        error.NonFiniteCoordinates,
        rgpu.rasterGPU(
            alloc,
            io,
            &.{cam},
            &.{mesh_nan},
            .{ .save_strategy = .none, .validation = .full },
            null,
        ),
    );

    // Invalid focal length (NaN) caught in .fast
    cam.focal_length = std.math.nan(F);
    try std.testing.expectError(
        error.InvalidCameraFocalLength,
        rgpu.rasterGPU(
            alloc,
            io,
            &.{cam},
            &.{mesh_nan},
            .{ .save_strategy = .none, .validation = .fast },
            null,
        ),
    );
}

fn testTexMultiAndFuncScaling(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var coords_mem = [_]F{
        -0.5, -0.5, -1.0,
        0.5,  -0.5, -1.0,
        0.5,  0.5,  -1.0,
        -0.5, 0.5,  -1.0,
    };
    var connect_mem = [_]usize{ 0, 1, 2, 3 };
    var uv_mem = [_]F{ 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0 };
    const uvs = try rgpu.maths.NDArray(F).init(alloc, &uv_mem, &.{ 4, 2 });

    var tex_dyn = try luca.TexDataDyn(u8).init(alloc, 2, 2, 2);
    for (0..2) |rr| {
        for (0..2) |cc| {
            tex_dyn.array.set(&.{ 0, rr, cc }, 50);
            tex_dyn.array.set(&.{ 1, rr, cc }, 150);
        }
    }

    const ch0 = luca.Register{ .kind = .channel, .index = 0 };
    const ch1 = luca.Register{ .kind = .channel, .index = 1 };
    const stages = [_]luca.ShaderPipeStageInput{
        .{ .shader = .{
            .shader = .{ .tex_multi_u8 = .{
                .uvs = .{ .nodal = uvs },
                .tex = tex_dyn,
                .samp_cfg = .{ .sample = .nearest, .mode = .direct },
            } },
            .register_dest = ch0,
        } },
    };
    const mesh_tex = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = luca.Coords.init(&coords_mem, 4),
        .connect = luca.Connect.init(&connect_mem, 1, 4),
        .disp = null,
        .shaders = .{ .multifield_pipe = .{
            .stages = &stages,
            .resolver = .{ .identity = &.{ ch0, ch1 } },
        } },
    };

    var cam = makeQuadCam(1);
    cam.render_format = .{ .multifield = 2 };
    const batch = (try rgpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh_tex},
        .{ .save_strategy = .memory },
        null,
    )).?;
    try std.testing.expectApproxEqAbs(
        @as(F, 50.0),
        batch.get(&.{ 0, 0, 0, 24, 24 }),
        PARITY_TOL,
    );
    try std.testing.expectApproxEqAbs(
        @as(F, 150.0),
        batch.get(&.{ 0, 0, 1, 24, 24 }),
        PARITY_TOL,
    );

    // FuncInput.scaling (.frac)
    const mesh_func = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = luca.Coords.init(&coords_mem, 4),
        .connect = luca.Connect.init(&connect_mem, 1, 4),
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = 0.5 } } },
            .scaling = .{ .frac = .{ 0.2, 0.6 } },
            .output_gain = 100.0,
        } } },
    };
    cam.render_format = .mono;
    const func_batch = (try rgpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh_func},
        .{ .save_strategy = .memory },
        null,
    )).?;
    // frac [0.2, 0.6] maps 0.5 -> 0.4, times output_gain 100 -> 40.0
    try std.testing.expectApproxEqAbs(
        @as(F, 40.0),
        func_batch.get(&.{ 0, 0, 0, 24, 24 }),
        PARITY_TOL,
    );
}

fn testAdaptiveHullAndSolverModes(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var coords_mem = [_]F{
        -0.5, -0.5, -1.0,
        0.5,  -0.5, -1.0,
        0.5,  0.5,  -1.0,
        -0.5, 0.5,  -1.0,
        0.0,  -0.6, -1.0,
        0.6,  0.0,  -1.0,
        0.0,  0.6,  -1.0,
        -0.6, 0.0,  -1.0,
    };
    var connect_mem = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const mesh = luca.MeshInput{
        .mesh_type = .quad8,
        .coords = luca.Coords.init(&coords_mem, 8),
        .connect = luca.Connect.init(&connect_mem, 1, 8),
        .disp = null,
        .normals = .exact,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .lambertian_normal_z,
            .params = .{ .settings = .{ .lambertian_normal_z = .{} } },
            .output_gain = 100.0,
        } } },
    };

    const cam = makeQuadCam(2);
    const ref_img = (try rgpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{
            .save_strategy = .memory,
            .advanced = .{ .solver = .{
                .mode = .singleroot,
                .oneroot = .{
                    .hull = .{ .mode = .off },
                },
            } },
        },
        null,
    )).?;

    const hull_img = (try rgpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{
            .save_strategy = .memory,
            .advanced = .{ .solver = .{
                .mode = .multiroot_robust,
                .oneroot = .{
                    .hull = .{ .mode = .on_binning_and_pre_newton, .fallback = .convex },
                    .edge_fun_mode = .pre_calc,
                    .newton_seed_mode = .hull,
                },
                .multiroot = .{
                    .patch_certificate = .bernstein_solzhu,
                    .edge_fun_mode = .pre_calc,
                },
            } },
        },
        null,
    )).?;

    try expectSlicesApprox(ref_img.slice, hull_img.slice, PARITY_TOL);
}

fn testTri3OptParityAndDistortReject(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var coords_mem = [_]F{
        -0.5, -0.5, -1.0,
        0.5,  -0.5, -1.0,
        0.0,  0.5,  -1.0,
    };
    var connect_mem = [_]usize{ 0, 1, 2 };
    const mesh_tri3 = luca.MeshInput{
        .mesh_type = .tri3,
        .coords = luca.Coords.init(&coords_mem, 3),
        .connect = luca.Connect.init(&connect_mem, 1, 3),
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .linear,
            .params = .{ .settings = .{ .linear = .{} } },
            .output_gain = 100.0,
        } } },
    };
    var mesh_opt = mesh_tri3;
    mesh_opt.mesh_type = .tri3opt;

    var cam = makeQuadCam(2);
    const img_tri3 = (try rgpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh_tri3},
        .{ .save_strategy = .memory },
        null,
    )).?;
    const img_opt = (try rgpu.rasterGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh_opt},
        .{ .save_strategy = .memory },
        null,
    )).?;
    try expectSlicesApprox(img_tri3.slice, img_opt.slice, PARITY_TOL);

    cam.distort = .{ .brown_con = .{ .k1 = -0.1 } };
    try std.testing.expectError(
        error.DistortNotSuppedWithTri3Opt,
        rgpu.rasterGPU(
            alloc,
            io,
            &.{cam},
            &.{mesh_opt},
            .{ .save_strategy = .none },
            null,
        ),
    );
}

fn testTimingAndAdvancedApi(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    var coords_mem = [_]F{
        -0.5, -0.5, -1.0,
        0.5,  -0.5, -1.0,
        0.5,  0.5,  -1.0,
        -0.5, 0.5,  -1.0,
    };
    var connect_mem = [_]usize{ 0, 1, 2, 3 };
    const mesh = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = luca.Coords.init(&coords_mem, 4),
        .connect = luca.Connect.init(&connect_mem, 1, 4),
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{ .builtin = .constant } } },
    };

    const cam = makeQuadCam(1);
    var bench_cap: [1]rgpu.FrameBenchCapture = undefined;
    var e2e_times = rgpu.EndToEndTimes{};

    _ = try rgpu.rasterAdvancedGPU(
        alloc,
        io,
        &.{cam},
        &.{mesh},
        .{
            .save_strategy = .none,
            .report_perf = .bench,
            .report_console = false,
        },
        null,
        .{
            .bench_capture = &bench_cap,
            .end_to_end_capture = &e2e_times,
        },
    );

    try std.testing.expect(e2e_times.total_time > 0.0);
    try std.testing.expect(e2e_times.dispatch_time > 0.0);
    try std.testing.expect(bench_cap[0].bench_log.frame_times.active_time > 0.0);
    try std.testing.expectEqual(@as(usize, 4), bench_cap[0].bench_log.total_nodes);
    try std.testing.expectEqual(@as(usize, 1), bench_cap[0].bench_log.total_elems);
}
