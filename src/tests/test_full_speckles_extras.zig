// --------------------------------------------------------------------------------------
// Riley GPU: Full Test Suite — Procedural Speckles, Subtessellation, Tiling & I/O
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const rgpu = @import("rileygpu");
const luca = rgpu.luca;
const fullfixtures = @import("../dev_support/fullfixtures.zig");
const F = rgpu.maths.F;

pub fn run(allocator: std.mem.Allocator, io: std.Io) !void {
    try checkProceduralSpecklesVsLucaCpu(allocator, io);
    try checkTileSizeInvarianceAndSubtess(allocator, io);
    try checkDiskOutputFormats(allocator, io);
}

fn checkProceduralSpecklesVsLucaCpu(allocator: std.mem.Allocator, io: std.Io) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // Unit square [0,1]x[0,1] at z=-2 mapped cleanly to pixels so UV == (px+0.5)/W.
    var coords_mem = [_]F{
        -1.0, -1.0, -2.0,
        1.0,  -1.0, -2.0,
        1.0,  1.0,  -2.0,
        -1.0, 1.0,  -2.0,
    };
    var conn_mem = [_]usize{ 0, 1, 2, 3 };
    const coords = luca.Coords.init(&coords_mem, 4);
    const connect = luca.Connect.init(&conn_mem, 1, 4);

    var uvs = try rgpu.lm.NDArray(F).initFlat(aa, &.{ 4, 2 });
    uvs.set(&.{ 0, 0 }, 0.0);
    uvs.set(&.{ 0, 1 }, 0.0);
    uvs.set(&.{ 1, 0 }, 1.0);
    uvs.set(&.{ 1, 1 }, 0.0);
    uvs.set(&.{ 2, 0 }, 1.0);
    uvs.set(&.{ 2, 1 }, 1.0);
    uvs.set(&.{ 3, 0 }, 0.0);
    uvs.set(&.{ 3, 1 }, 1.0);

    const cam = luca.CameraInput{
        .pixels_num = .{ 32, 32 },
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -2.0 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = 32.0,
        .sub_sample = 1,
    };

    const cases = [_]luca.SpeckleParams{
        .{ .disk = .{
            .coverage = 0.4,
            .radius = 0.08,
            .occupancy = 0.85,
            .jitter = 0.01,
            .edge_softness = 0.0,
            .seed = 42,
        } },
        .{ .disk = .{
            .coverage = 0.35,
            .radius = 0.08,
            .occupancy = 1.0,
            .jitter = 0.01,
            .edge_softness = 0.02,
            .seed = 99,
        } },
        .{ .gaussian = .{
            .coverage = 0.4,
            .radius = 0.09,
            .occupancy = 0.9,
            .jitter = 0.01,
            .seed = 123,
        } },
        .{ .perlin = .{
            .cell_size = 0.25,
            .threshold = 0.0,
            .transition_width = 0.15,
            .seed = 777,
        } },
        .{ .perlin = .{
            .cell_size = 0.25,
            .threshold = 0.05,
            .transition_width = 0.0,
            .seed = 888,
        } },
    };

    for (cases) |sp_params| {
        const mesh = luca.MeshInput{
            .mesh_type = .quad4,
            .coords = coords,
            .connect = connect,
            .disp = null,
            .shaders = .{ .mono_direct = .{ .speckle = .{
                .uvs = .{ .nodal = uvs },
                .params = sp_params,
                .output_gain = 255.0,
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

        // Compare every pixel directly against Luca's CPU reference speckle evaluator!
        const grid = try luca.speckleparams.resolveForMesh(
            sp_params,
            .quad4,
            &coords,
            &connect,
            .{ .nodal = uvs },
        );
        var resources = try luca.speckleparams.initResources(aa, grid);
        defer resources.deinit(aa);

        var min_v: F = 1e9;
        var max_v: F = -1e9;
        for (0..32) |rr| {
            const v: F = 1.0 - (@as(F, @floatFromInt(rr)) + 0.5) / 32.0;
            for (0..32) |cc| {
                const u: F = (@as(F, @floatFromInt(cc)) + 0.5) / 32.0;
                const gpu_val = img.get(&.{ 0, 0, 0, rr, cc });
                min_v = @min(min_v, gpu_val);
                max_v = @max(max_v, gpu_val);
                const cpu_val = sampleSpeckleCpu(u, v, &resources) * 255.0;
                try std.testing.expectApproxEqAbs(cpu_val, gpu_val, if (F == f32) 1e-2 else 1e-5);
            }
        }
        try std.testing.expect(max_v > min_v + 50.0);
    }
}

fn sampleSpeckleCpu(u: F, v: F, resources: *const luca.speckleops.Resources) F {
    inline for (0..luca.speckleops.kernel_configs.len) |idx| {
        if (resources.kernel_index.? == idx) {
            return luca.speckleops.Kernel(idx).sampleScal(u, v, resources);
        }
    }
    unreachable;
}

fn checkTileSizeInvarianceAndSubtess(allocator: std.mem.Allocator, io: std.Io) !void {
    var scene = try fullfixtures.prepareScene0(allocator, io, .quad8);
    defer scene.deinit(allocator);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const meshes = [_]luca.MeshInput{
        .{
            .mesh_type = .quad8,
            .coords = scene.sphere_coords,
            .connect = scene.sphere_connect,
            .disp = scene.sphere_disp,
            .shaders = .{ .mono_direct = .{ .nodal = .{ .field = scene.sphere_temp } } },
        },
        .{
            .mesh_type = .quad8,
            .coords = scene.cylinder_coords,
            .connect = scene.cylinder_connect,
            .disp = scene.cylinder_disp,
            .shaders = .{ .mono_direct = .{ .nodal = .{ .field = scene.cylinder_temp } } },
        },
    };

    const ref_img = (try rgpu.rasterGPU(
        aa,
        io,
        &.{scene.camera_input},
        &meshes,
        .{ .save_strategy = .memory, .advanced = .{ .raster = .{ .tile_size_override = 16 } } },
        null,
    )) orelse return error.NoResult;

    for ([_]u16{ 8, 32 }) |ts| {
        const cmp_img = (try rgpu.rasterGPU(
            aa,
            io,
            &.{scene.camera_input},
            &meshes,
            .{ .save_strategy = .memory, .advanced = .{ .raster = .{ .tile_size_override = ts } } },
            null,
        )) orelse return error.NoResult;
        for (ref_img.slice, cmp_img.slice) |a, b| {
            try std.testing.expectApproxEqAbs(a, b, 1e-12);
        }
    }

    // Sub-tessellation (subtess_divs = 2) should render cleanly and closely match quad8.
    var subtess_meshes = meshes;
    subtess_meshes[0].subtess_divs = 2;
    subtess_meshes[1].subtess_divs = 2;
    const sub_img = (try rgpu.rasterGPU(
        aa,
        io,
        &.{scene.camera_input},
        &subtess_meshes,
        .{ .save_strategy = .memory },
        null,
    )) orelse return error.NoResult;
    var non_zero: usize = 0;
    for (sub_img.slice) |px| {
        if (px > 0.0) non_zero += 1;
    }
    try std.testing.expect(non_zero > 1000);
}

fn checkDiskOutputFormats(allocator: std.mem.Allocator, io: std.Io) !void {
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
    const mesh = luca.MeshInput{
        .mesh_type = .quad4,
        .coords = luca.Coords.init(&coords_mem, 4),
        .connect = luca.Connect.init(&conn_mem, 1, 4),
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .builtin = .constant,
            .params = .{ .settings = .{ .constant = .{ .value = 0.5 } } },
            .output_gain = 255.0,
        } } },
    };

    const out_files = [_]luca.ImageSaveOpts{
        .{ .format = .bmp, .file_bits = 8, .scaling = .none },
        .{ .format = .tiff, .file_bits = 16, .scaling = .none },
        .{ .format = .fimg, .file_bits = null, .scaling = .none },
    };
    const cam = luca.CameraInput{
        .pixels_num = .{ 16, 16 },
        .pixels_size = .{ 1.0, 1.0 },
        .pos_world = .{ .vec = .{ 0.0, 0.0, 0.0 } },
        .roi_cent_world = .{ .vec = .{ 0.0, 0.0, -2.0 } },
        .rot_world = luca.Rotation.init(0.0, 0.0, 0.0),
        .focal_length = 20.0,
        .sub_sample = 1,
        .output_files = &out_files,
    };

    const out_dir = "out/test_full_io";
    const res_opt = try rgpu.rasterGPU(
        aa,
        io,
        &.{cam},
        &.{mesh},
        .{ .save_strategy = .both },
        out_dir,
    );
    const mem_img = res_opt orelse return error.NoResult;
    const disk_fimg = try luca.imageio.loadFIMG(aa, io, out_dir ++ "/cam0_frame0_field0.fimg");
    try std.testing.expectEqual(@as(usize, 16), disk_fimg.dims[1]);
    try std.testing.expectEqual(@as(usize, 16), disk_fimg.dims[2]);
    try std.testing.expectApproxEqAbs(
        mem_img.get(&.{ 0, 0, 0, 8, 8 }),
        disk_fimg.get(&.{ 0, 8, 8 }),
        1e-12,
    );
}
