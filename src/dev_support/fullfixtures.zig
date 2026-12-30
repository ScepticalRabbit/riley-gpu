// --------------------------------------------------------------------------------------
// Riley GPU: Full Test Suite Scene Fixtures
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const build_options = @import("build_options");
const rgpu = @import("rileygpu");
const luca = rgpu.luca;
const F = rgpu.maths.F;

pub const full_gold_root: []const u8 = build_options.full_gold_dir;

pub const pixel_num_scene0 = [_]u32{ 160, 100 };
pub const pixel_size_scene0 = [2]F{ @floatCast(5.3e-6), @floatCast(5.3e-6) };
pub const focal_length_scene0: F = @floatCast(50.0e-3);
pub const sphere_center_scene0 = [3]F{ -0.0043, 0.0, 0.0 };
pub const cylinder_center_scene0 = [3]F{ 0.0043, 0.0, -0.010 };

pub const pixel_num_scene1 = [_]u32{ 128, 128 };
pub const pixel_size_scene1 = [2]F{ @floatCast(5.3e-6), @floatCast(5.3e-6) };
pub const focal_length_scene1: F = @floatCast(50.0e-3);
pub const grey_background_scene1: F = 127.5;

pub const FullTextures = struct {
    tex_u8_mono: luca.TexDataFix(u8, 1),
    tex_u8_rgb: luca.TexDataFix(u8, 3),
    tex_u16_mono: luca.TexDataFix(u16, 1),
    tex_u16_rgb: luca.TexDataFix(u16, 3),
    tex_f64_mono: luca.TexDataFix(F, 1),
    tex_f64_rgb: luca.TexDataFix(F, 3),

    pub fn init(alloc: std.mem.Allocator, io: std.Io) !FullTextures {
        const tex_u8_mono = try luca.imageio.loadImage(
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
        const tex_u16_mono = try luca.imageio.loadImage(
            u16,
            1,
            alloc,
            io,
            "texture/speck128_mono_u16.tiff",
            .tiff,
        );

        var tex_u16_rgb = try luca.TexDataFix(u16, 3).init(
            alloc,
            tex_u8_rgb.rows_num,
            tex_u8_rgb.cols_num,
        );
        for (tex_u8_rgb.array.slice, 0..) |val, ii| {
            tex_u16_rgb.array.slice[ii] = @as(u16, val) * 257;
        }

        var tex_f64_mono = try luca.TexDataFix(F, 1).init(
            alloc,
            tex_u8_mono.rows_num,
            tex_u8_mono.cols_num,
        );
        for (tex_u8_mono.array.slice, 0..) |val, ii| {
            tex_f64_mono.array.slice[ii] = @as(F, @floatFromInt(val)) / 255.0;
        }

        var tex_f64_rgb = try luca.TexDataFix(F, 3).init(
            alloc,
            tex_u8_rgb.rows_num,
            tex_u8_rgb.cols_num,
        );
        for (tex_u8_rgb.array.slice, 0..) |val, ii| {
            tex_f64_rgb.array.slice[ii] = @as(F, @floatFromInt(val)) / 255.0;
        }

        return .{
            .tex_u8_mono = tex_u8_mono,
            .tex_u8_rgb = tex_u8_rgb,
            .tex_u16_mono = tex_u16_mono,
            .tex_u16_rgb = tex_u16_rgb,
            .tex_f64_mono = tex_f64_mono,
            .tex_f64_rgb = tex_f64_rgb,
        };
    }

    pub fn deinit(self: *FullTextures, alloc: std.mem.Allocator) void {
        self.tex_u8_mono.deinit(alloc);
        self.tex_u8_rgb.deinit(alloc);
        self.tex_u16_mono.deinit(alloc);
        self.tex_u16_rgb.deinit(alloc);
        self.tex_f64_mono.deinit(alloc);
        self.tex_f64_rgb.deinit(alloc);
    }
};

pub fn sliceFieldToTwoFrames(alloc: std.mem.Allocator, field: luca.Field) !luca.Field {
    const time_n = field.getTimeN();
    const node_n = field.getCoordN();
    const chan_n = field.getFieldsN();
    var result = try luca.Field.initAlloc(alloc, 2, node_n, chan_n);
    const max_time = if (time_n > 0) time_n - 1 else 0;
    for (0..node_n) |nn| {
        for (0..chan_n) |cc| {
            result.array.set(&.{ 0, nn, cc }, field.array.get(&.{ 0, nn, cc }));
            result.array.set(&.{ 1, nn, cc }, field.array.get(&.{ max_time, nn, cc }));
        }
    }
    return result;
}

pub fn loadShapeUVs(
    alloc: std.mem.Allocator,
    io: std.Io,
    shape_dir_name: []const u8,
    mesh_type: luca.MeshType,
) !luca.UVMap {
    const elem_str = if (mesh_type == .tri3opt) "tri3" else @tagName(mesh_type);
    const path = try std.fmt.allocPrint(
        alloc,
        "data/shapes/{s}/{s}/uvs.csv",
        .{ shape_dir_name, elem_str },
    );
    defer alloc.free(path);
    return luca.uvio.loadUVMap(alloc, io, path);
}

pub fn getRepresentativePolyMap() luca.PolyMap {
    return .{
        .degree = 2,
        .mode = .displacement,
        .coeffs = &.{ 0, 0, 0.03, 0, 0, -0.03, 0, 5, 5, 0, 0, 0 },
    };
}

pub const Scene0Prepared = struct {
    mesh_type: luca.MeshType,
    sphere_coords: luca.Coords,
    sphere_connect: luca.Connect,
    sphere_disp: luca.Field,
    sphere_uvs: luca.UVMap,
    sphere_temp: luca.Field,
    cylinder_coords: luca.Coords,
    cylinder_connect: luca.Connect,
    cylinder_disp: luca.Field,
    cylinder_uvs: luca.UVMap,
    cylinder_temp: luca.Field,
    camera_input: luca.CameraInput,

    pub fn deinit(self: *Scene0Prepared, alloc: std.mem.Allocator) void {
        alloc.free(self.sphere_coords.mem);
        self.sphere_connect.deinit(alloc);
        self.sphere_disp.deinit(alloc);
        self.sphere_uvs.deinit(alloc);
        self.sphere_temp.deinit(alloc);
        alloc.free(self.cylinder_coords.mem);
        self.cylinder_connect.deinit(alloc);
        self.cylinder_disp.deinit(alloc);
        self.cylinder_uvs.deinit(alloc);
        self.cylinder_temp.deinit(alloc);
    }
};

pub fn prepareScene0(
    alloc: std.mem.Allocator,
    io: std.Io,
    mesh_type: luca.MeshType,
) !Scene0Prepared {
    const elem_str = if (mesh_type == .tri3opt) "tri3" else @tagName(mesh_type);

    const sphere_dir = try std.fmt.allocPrint(alloc, "data/shapes/sphere_surf/{s}/", .{elem_str});
    defer alloc.free(sphere_dir);
    const s_coords_p = try std.fmt.allocPrint(alloc, "{s}coords.csv", .{sphere_dir});
    defer alloc.free(s_coords_p);
    const s_conn_p = try std.fmt.allocPrint(alloc, "{s}connect.csv", .{sphere_dir});
    defer alloc.free(s_conn_p);
    const s_temp_p = try std.fmt.allocPrint(alloc, "{s}temperature.csv", .{sphere_dir});
    defer alloc.free(s_temp_p);
    const s_dx = try std.fmt.allocPrint(alloc, "{s}disp_x.csv", .{sphere_dir});
    defer alloc.free(s_dx);
    const s_dy = try std.fmt.allocPrint(alloc, "{s}disp_y.csv", .{sphere_dir});
    defer alloc.free(s_dy);
    const s_dz = try std.fmt.allocPrint(alloc, "{s}disp_z.csv", .{sphere_dir});
    defer alloc.free(s_dz);

    const s_sim = try luca.meshio.loadSimData(
        alloc,
        io,
        s_coords_p,
        s_conn_p,
        &.{s_temp_p},
        &.{ s_dx, s_dy, s_dz },
    );
    var raw_s_disp = s_sim.disp orelse return error.MissingDisplacement;
    var raw_s_temp = s_sim.field orelse return error.MissingField;
    var sphere_coords = s_sim.coords;
    const sphere_disp = try sliceFieldToTwoFrames(alloc, raw_s_disp);
    raw_s_disp.deinit(alloc);
    const sphere_temp = try sliceFieldToTwoFrames(alloc, raw_s_temp);
    raw_s_temp.deinit(alloc);
    const sphere_uvs = try loadShapeUVs(alloc, io, "sphere_surf", mesh_type);

    const cyl_dir = try std.fmt.allocPrint(alloc, "data/shapes/cylinder_surf/{s}/", .{elem_str});
    defer alloc.free(cyl_dir);
    const c_coords_p = try std.fmt.allocPrint(alloc, "{s}coords.csv", .{cyl_dir});
    defer alloc.free(c_coords_p);
    const c_conn_p = try std.fmt.allocPrint(alloc, "{s}connect.csv", .{cyl_dir});
    defer alloc.free(c_conn_p);
    const c_temp_p = try std.fmt.allocPrint(alloc, "{s}temperature.csv", .{cyl_dir});
    defer alloc.free(c_temp_p);
    const c_dx = try std.fmt.allocPrint(alloc, "{s}disp_x.csv", .{cyl_dir});
    defer alloc.free(c_dx);
    const c_dy = try std.fmt.allocPrint(alloc, "{s}disp_y.csv", .{cyl_dir});
    defer alloc.free(c_dy);
    const c_dz = try std.fmt.allocPrint(alloc, "{s}disp_z.csv", .{cyl_dir});
    defer alloc.free(c_dz);

    const c_sim = try luca.meshio.loadSimData(
        alloc,
        io,
        c_coords_p,
        c_conn_p,
        &.{c_temp_p},
        &.{ c_dx, c_dy, c_dz },
    );
    var raw_c_disp = c_sim.disp orelse return error.MissingDisplacement;
    var raw_c_temp = c_sim.field orelse return error.MissingField;
    var cylinder_coords = c_sim.coords;
    const cylinder_disp = try sliceFieldToTwoFrames(alloc, raw_c_disp);
    raw_c_disp.deinit(alloc);
    const cylinder_temp = try sliceFieldToTwoFrames(alloc, raw_c_temp);
    raw_c_temp.deinit(alloc);
    const cylinder_uvs = try loadShapeUVs(alloc, io, "cylinder_surf", mesh_type);

    luca.sceneops.centerCoordsAt(&sphere_coords, sphere_center_scene0);
    luca.sceneops.centerCoordsAt(&cylinder_coords, cylinder_center_scene0);

    const dummy_meshes = [_]luca.MeshInput{
        .{
            .mesh_type = mesh_type,
            .coords = sphere_coords,
            .connect = s_sim.connect,
            .disp = sphere_disp,
            .shaders = .{ .mono_direct = .{ .nodal = .{ .field = sphere_temp } } },
        },
        .{
            .mesh_type = mesh_type,
            .coords = cylinder_coords,
            .connect = c_sim.connect,
            .disp = cylinder_disp,
            .shaders = .{ .mono_direct = .{ .nodal = .{ .field = cylinder_temp } } },
        },
    };
    const target = luca.sceneops.boundsCenterOverMeshes(&dummy_meshes);
    const rot = luca.Rotation.init(
        0.0,
        std.math.degreesToRadians(10.0),
        std.math.degreesToRadians(-10.0),
    );
    const pos = luca.cameraframeops.posFillFrameFromRotOverMeshesAndTarg(
        &dummy_meshes,
        target,
        pixel_num_scene0,
        pixel_size_scene0,
        focal_length_scene0,
        rot,
        0.98,
    );

    return .{
        .mesh_type = mesh_type,
        .sphere_coords = sphere_coords,
        .sphere_connect = s_sim.connect,
        .sphere_disp = sphere_disp,
        .sphere_uvs = sphere_uvs,
        .sphere_temp = sphere_temp,
        .cylinder_coords = cylinder_coords,
        .cylinder_connect = c_sim.connect,
        .cylinder_disp = cylinder_disp,
        .cylinder_uvs = cylinder_uvs,
        .cylinder_temp = cylinder_temp,
        .camera_input = .{
            .pixels_num = pixel_num_scene0,
            .pixels_size = pixel_size_scene0,
            .pos_world = pos,
            .rot_world = rot,
            .roi_cent_world = target,
            .focal_length = focal_length_scene0,
            .sub_sample = 2,
            .distort = .none,
        },
    };
}

pub const Scene1Prepared = struct {
    coords: luca.Coords,
    connect: luca.Connect,
    uvs: luca.UVMap,
    camera_input: luca.CameraInput,

    pub fn deinit(self: *Scene1Prepared, alloc: std.mem.Allocator) void {
        alloc.free(self.coords.mem);
        self.connect.deinit(alloc);
        self.uvs.deinit(alloc);
    }
};

pub fn prepareScene1(alloc: std.mem.Allocator, io: std.Io) !Scene1Prepared {
    const sim = try luca.meshio.loadSimData(
        alloc,
        io,
        "data/shapes/cube_surf/tri3/coords.csv",
        "data/shapes/cube_surf/tri3/connect.csv",
        null,
        null,
    );
    var coords = sim.coords;
    const uvs = try luca.uvio.loadUVMap(alloc, io, "data/shapes/cube_surf/tri3/uvs.csv");
    luca.sceneops.centerCoordsAt(&coords, .{ 0.0, 0.0, 0.0 });

    const dummy_meshes = [_]luca.MeshInput{.{
        .mesh_type = .tri3,
        .coords = coords,
        .connect = sim.connect,
        .disp = null,
        .shaders = .{ .mono_direct = .{ .func = .{
            .uvs = .{ .nodal = uvs.array },
            .builtin = .checker,
            .params = .{ .coord_scale = .{ 24.0, 24.0 }, .settings = .{ .checker = .{} } },
            .coord_mode = .uv,
            .output_gain = 255.0,
            .scaling = .auto,
        } } },
    }};
    const target = luca.sceneops.boundsCenterOverMeshes(&dummy_meshes);
    const rot = luca.Rotation.init(
        0.0,
        std.math.degreesToRadians(5.0),
        std.math.degreesToRadians(-5.0),
    );
    const pos = luca.cameraframeops.posFillFrameFromRotOverMeshesAndTarg(
        &dummy_meshes,
        target,
        pixel_num_scene1,
        pixel_size_scene1,
        focal_length_scene1,
        rot,
        0.95,
    );

    return .{
        .coords = coords,
        .connect = sim.connect,
        .uvs = uvs,
        .camera_input = .{
            .pixels_num = pixel_num_scene1,
            .pixels_size = pixel_size_scene1,
            .pos_world = pos,
            .rot_world = rot,
            .roi_cent_world = target,
            .focal_length = focal_length_scene1,
            .sub_sample = 1,
            .distort = .none,
        },
    };
}
