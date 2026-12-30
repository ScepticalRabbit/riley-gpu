// --------------------------------------------------------------------------------------
// Riley GPU: Public API & Render Entry Points
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const hip_c = @import("riley_hip_c");
const buildconfig = @import("buildconfig.zig");
const rasterconfig = @import("rasterconfig.zig");
const validateinput = @import("validateinput.zig");
const hip_backend = @import("hip_backend.zig");
pub const lagomath = @import("lagomath/lagomath.zig");
pub const luca = @import("luca/luca.zig");

const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Namespaces (Matching Riley API)
// --------------------------------------------------------------------------------------

pub const maths = struct {
    pub const F = buildconfig.F;
    pub const Scal = buildconfig.Scal;
    pub const VecStack = lagomath.VecStack;
    pub const MatStack = lagomath.MatStack;
    pub const MatView = lagomath.MatView;
    pub const NDArray = lagomath.NDArray;
    pub const Vec3F = lagomath.VecStack(buildconfig.F, 3);
    pub const Mat33F = lagomath.MatStack(buildconfig.F, 3, 3);
    pub const Mat44F = lagomath.MatStack(buildconfig.F, 4, 4);
    pub const Rotation = luca.Rotation;
    pub const initVec3 = lagomath.initVec3;
    pub const initVec4 = lagomath.initVec4;
};

pub const dataio = struct {
    pub const loadCsvLines = luca.csvio.loadCsvLines;
    pub const loadScalarCsv2D = luca.csvio.loadScalarCsv2D;
    pub const loadSimData = luca.meshio.loadSimData;
    pub const SimData = luca.meshio.SimData;
    pub const ImageFormat = luca.ImageFormat;
    pub const ImageSaveOpts = luca.ImageSaveOpts;
    pub const saveMonoImageBmp = luca.imageio.saveMonoImageBmp;
};

pub const ops = struct {
    pub const boundsForCoords = luca.sceneops.boundsForCoords;
    pub const boundsCenter = luca.sceneops.boundsCenter;
    pub const posFillFrameFromRotAndTarg = luca.cameraframeops.posFillFrameFromRotAndTarg;
    pub const calcCamPos = luca.cameraframeops.calcCamPos;
    pub const imageDistFromFov = luca.cameraframeops.imageDistFromFov;
};

// --------------------------------------------------------------------------------------
// Public Types (Matching Riley API)
// --------------------------------------------------------------------------------------

pub const MeshInput = luca.MeshInput;
pub const MeshType = luca.MeshType;
pub const Coords = luca.Coords;
pub const Connect = luca.Connect;
pub const Field = luca.Field;
pub const CameraInput = luca.CameraInput;
pub const CameraPrepared = luca.CameraPrepared;
pub const CameraCoordSys = luca.CameraCoordSys;
pub const SubPixelCenterMap = luca.SubPixelCenterMap;
pub const DistortParams = luca.DistortParams;
pub const FOVScaling = luca.FOVScaling;
pub const MeshShaderSetInput = luca.MeshShaderSetInput;
pub const ShaderMonoInput = luca.ShaderMonoInput;
pub const NodalInput = luca.NodalInput;
pub const ElemInput = luca.ElemInput;
pub const FuncInput = luca.FuncInput;
pub const FuncChannel = luca.FuncChannel;
pub const FuncMultiInput = luca.FuncMultiInput;
pub const RenderFormat = luca.RenderFormat;
pub const ScaleOver = luca.ScaleOver;
pub const ScaleStrategy = luca.ScaleStrategy;
pub const FuncCoordMode = luca.FuncCoordMode;
pub const FuncShaderBuiltin = luca.FuncShaderBuiltin;
pub const FuncShaderParams = luca.FuncShaderParams;
pub const RasterConfig = rasterconfig.RasterConfig;
pub const ParallelConfig = rasterconfig.ParallelConfig;
pub const OutputConfig = rasterconfig.OutputConfig;
pub const AdvancedConfig = rasterconfig.AdvancedConfig;
pub const RasterTuning = rasterconfig.RasterTuning;
pub const DistortionTuning = rasterconfig.DistortionTuning;
pub const SolverTuning = rasterconfig.SolverTuning;
pub const SolverMode = rasterconfig.SolverMode;
pub const BufferMode = rasterconfig.BufferMode;
pub const SaveStrategy = rasterconfig.SaveStrategy;
pub const RenderMode = rasterconfig.RenderMode;
pub const ReportMode = rasterconfig.ReportMode;
pub const ValidateInput = rasterconfig.ValidateInput;
pub const HipError = hip_backend.HipError;
pub const smokeAddGPU = hip_backend.smokeAdd;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

/// Return the image batch shape `[camera][frame][channel][row][column]`.
pub fn calcAllFramesImageDims(
    cam_inps: []const luca.CameraInput,
    meshes: []const luca.MeshInput,
    config: rasterconfig.RasterConfig,
) ![5]usize {
    const summary = try validateinput.validateSceneInputs(
        cam_inps,
        meshes,
        config,
        if (config.save_strategy == .disk or config.save_strategy == .both)
            "."
        else
            null,
    );
    return summary.img_dims;
}

/// Render the scene on the HIP GPU and return an image batch shaped by
/// `calcAllFramesImageDims` for `.memory` or `.both`; otherwise return `null`.
pub fn rasterGPU(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const luca.CameraInput,
    meshes: []const luca.MeshInput,
    config: rasterconfig.RasterConfig,
    out_dir_path: ?[]const u8,
) !?lagomath.NDArray(F) {
    const summary = try validateinput.validateSceneInputs(
        cam_inps,
        meshes,
        config,
        out_dir_path,
    );

    var images_arr_opt: ?lagomath.NDArray(F) = null;
    if (config.save_strategy == .memory or config.save_strategy == .both) {
        images_arr_opt = try luca.imageops.initImageBatchArray(
            outer_alloc,
            summary.img_dims,
        );
    }
    errdefer if (images_arr_opt) |*images_arr| {
        outer_alloc.free(images_arr.slice);
        images_arr.deinit(outer_alloc);
    };

    try rasterIntoGPU(
        outer_alloc,
        user_io,
        cam_inps,
        meshes,
        config,
        out_dir_path,
        if (images_arr_opt) |*images_arr| images_arr else null,
    );

    return images_arr_opt;
}

/// Render the scene on the HIP GPU into caller-owned `images_arr`.
pub fn rasterIntoGPU(
    outer_alloc: std.mem.Allocator,
    user_io: std.Io,
    cam_inps: []const luca.CameraInput,
    meshes: []const luca.MeshInput,
    config: rasterconfig.RasterConfig,
    out_dir_path: ?[]const u8,
    images_arr: ?*lagomath.NDArray(F),
) !void {
    const summary = try validateinput.validateSceneInputs(
        cam_inps,
        meshes,
        config,
        out_dir_path,
    );

    const tile_size: u32 = if (config.advanced.raster.tile_size_override) |ts|
        @intCast(ts)
    else
        16;

    // Convert mesh connectivity to packed u32 once per render call.
    var arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer arena.deinit();
    const scratch_alloc = arena.allocator();

    const packed_connects = try scratch_alloc.alloc([]u32, meshes.len);
    for (meshes, 0..) |mesh_inp, mm| {
        const total_indices = mesh_inp.connect.table_mem.len;
        const conn_u32 = try scratch_alloc.alloc(u32, total_indices);
        for (mesh_inp.connect.table_mem, 0..) |node_idx, ii| {
            conn_u32[ii] = @intCast(node_idx);
        }
        packed_connects[mm] = conn_u32;
    }

    const solver_mode: u32 = switch (config.advanced.solver.mode) {
        .singleroot => hip_c.RILEY_HIP_SOLVER_SINGLEROOT,
        .multiroot_fast => hip_c.RILEY_HIP_SOLVER_MULTIROOT_FAST,
        .multiroot_robust => hip_c.RILEY_HIP_SOLVER_MULTIROOT_ROBUST,
    };

    const mesh_descs = try scratch_alloc.alloc(hip_backend.MeshGpuDesc, meshes.len);

    for (cam_inps, 0..) |cam_inp, cc| {
        const cam_prep = try luca.CameraPrepared.init(cam_inp);
        const rows_num: usize = @intCast(cam_prep.pixels_num[1]);
        const cols_num: usize = @intCast(cam_prep.pixels_num[0]);
        const out_chans: usize = @intCast(cam_prep.render_format.channels());
        const plane_stride = rows_num * cols_num;
        const frame_buf = try scratch_alloc.alloc(F, out_chans * plane_stride);

        for (0..summary.frames_num) |ff| {
            for (meshes, 0..) |mesh_inp, mm| {
                mesh_descs[mm] = try buildMeshGpuDesc(
                    scratch_alloc,
                    &cam_prep,
                    &mesh_inp,
                    packed_connects[mm],
                    ff,
                );
            }

            try hip_backend.rasterFrame(
                scratch_alloc,
                &cam_prep,
                tile_size,
                solver_mode,
                mesh_descs,
                frame_buf,
            );

            if (images_arr) |out_arr| {
                for (0..out_chans) |ch| {
                    const plane_off = ch * plane_stride;
                    for (0..rows_num) |rr| {
                        for (0..cols_num) |col_idx| {
                            const val = frame_buf[plane_off + rr * cols_num + col_idx];
                            out_arr.set(&.{ cc, ff, ch, rr, col_idx }, val);
                        }
                    }
                }
            }

            if (config.save_strategy == .disk or config.save_strategy == .both) {
                const dir_path = out_dir_path orelse return error.MissingOutputDirectory;
                const file_path = try std.fmt.allocPrint(
                    scratch_alloc,
                    "{s}/cam{d}_frame{d}_field0.bmp",
                    .{ dir_path, cc, ff },
                );
                const scaling = if (cam_prep.output_files.len > 0)
                    cam_prep.output_files[0].scaling
                else
                    luca.ScaleStrategy.none;

                try luca.imageio.saveMonoImageBmp(
                    scratch_alloc,
                    user_io,
                    file_path,
                    rows_num,
                    cols_num,
                    frame_buf,
                    scaling,
                );
            }
        }
    }
}

// --------------------------------------------------------------------------------------
// Internal Helpers
// --------------------------------------------------------------------------------------

fn buildMeshGpuDesc(
    scratch_alloc: std.mem.Allocator,
    cam_prep: *const luca.CameraPrepared,
    mesh_inp: *const luca.MeshInput,
    connect_u32: []const u32,
    frame_idx: usize,
) !hip_backend.MeshGpuDesc {
    const render_format = cam_prep.render_format;
    const nodes_num = mesh_inp.coords.getNodesNum();
    const elems_num = mesh_inp.connect.getElemsNum();
    const nodes_per_elem = mesh_inp.mesh_type.getNodesNum();

    const disp_frame: ?[]const F = if (mesh_inp.disp) |disp| blk: {
        const clamped_frame = @min(frame_idx, disp.getTimeN() - 1);
        const frame_stride = nodes_num * 3;
        const start_off = clamped_frame * frame_stride;
        break :blk disp.array_mem[start_off .. start_off + frame_stride];
    } else null;

    var desc = hip_backend.MeshGpuDesc{
        .mesh_type = @intFromEnum(mesh_inp.mesh_type),
        .nodes_num = @intCast(nodes_num),
        .elems_num = @intCast(elems_num),
        .nodes_per_elem = @intCast(nodes_per_elem),
        .shader_kind = hip_c.RILEY_HIP_SHADER_CONSTANT,
        .coord_mode = hip_c.RILEY_HIP_COORD_PARA,
        .shader_channels = 1,
        .coords_xyz = mesh_inp.coords.mem,
        .disp_frame_xyz = disp_frame,
        .connect = connect_u32,
        .shader_field = null,
        .shader_const_val = 1.0,
        .shader_linear_coeffs = .{ 0.0, 0.0, 0.0 },
        .shader_coord_scale = .{ 1.0, 1.0 },
        .shader_coord_offset = .{ 0.0, 0.0 },
        .shader_scale_mul = 1.0,
        .shader_scale_add = 0.0,
        .shader_output_gain = 1.0,
        .shader_output_offset = 0.0,
    };

    if (render_format == .multifield) {
        if (mesh_inp.shaders.multifield_nodal) |nodal_inp| {
            applyNodalDesc(nodes_num, frame_idx, nodal_inp, &desc);
            return desc;
        }
    }
    if (render_format == .rgb) {
        if (mesh_inp.shaders.rgb_nodal) |nodal_inp| {
            applyNodalDesc(nodes_num, frame_idx, nodal_inp, &desc);
            return desc;
        }
        if (mesh_inp.shaders.rgb_elem) |elem_inp| {
            applyElemDesc(elems_num, frame_idx, elem_inp, &desc);
            return desc;
        }
        if (mesh_inp.shaders.rgb_tex_u8) |tex_inp| {
            try applyTexDesc(u8, 3, scratch_alloc, tex_inp, &desc);
            return desc;
        }
        if (mesh_inp.shaders.rgb_func) |func_inp| {
            try applyFuncDesc(scratch_alloc, cam_prep, mesh_inp, disp_frame, func_inp, true, &desc);
            return desc;
        }
    }

    const mono_shader = mesh_inp.shaders.mono_direct orelse return error.MissingMonoShader;
    switch (mono_shader) {
        .func => |func_inp| {
            try applyFuncDesc(scratch_alloc, cam_prep, mesh_inp, disp_frame, func_inp, false, &desc);
        },
        .nodal => |nodal_inp| {
            applyNodalDesc(nodes_num, frame_idx, nodal_inp, &desc);
        },
        .elem => |elem_inp| {
            applyElemDesc(elems_num, frame_idx, elem_inp, &desc);
        },
        .tex_u8 => |tex_inp| try applyTexDesc(u8, 1, scratch_alloc, tex_inp, &desc),
        .tex_u16 => |tex_inp| try applyTexDesc(u16, 1, scratch_alloc, tex_inp, &desc),
        .tex_f => |tex_inp| try applyTexDesc(F, 1, scratch_alloc, tex_inp, &desc),
    }

    return desc;
}

fn applyFuncDesc(
    scratch_alloc: std.mem.Allocator,
    cam_prep: *const luca.CameraPrepared,
    mesh_inp: *const luca.MeshInput,
    disp_frame: ?[]const F,
    func_inp: luca.FuncInput,
    is_rgb: bool,
    desc: *hip_backend.MeshGpuDesc,
) !void {
    desc.coord_mode = switch (func_inp.coord_mode) {
        .uv => hip_c.RILEY_HIP_COORD_UV,
        .para => hip_c.RILEY_HIP_COORD_PARA,
        .world_reference => hip_c.RILEY_HIP_COORD_WORLD_REF,
        .world_deformed => hip_c.RILEY_HIP_COORD_WORLD_DEF,
    };
    if (func_inp.uvs) |uv_arr| {
        desc.uv_coords = uv_arr.slice;
    }
    desc.shader_coord_scale = func_inp.params.coord_scale;
    desc.shader_coord_offset = func_inp.params.coord_offset;
    desc.shader_output_gain = func_inp.output_gain;
    desc.shader_output_offset = func_inp.output_offset;

    switch (func_inp.builtin) {
        .constant => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_CONSTANT;
            desc.shader_const_val = switch (func_inp.params.settings) {
                .constant => |cp| cp.value,
                else => 0.5,
            };
        },
        .linear => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_LINEAR;
            desc.shader_linear_coeffs = switch (func_inp.params.settings) {
                .linear => |lp| lp.coeffs,
                else => .{ 0.5, 0.25, 0.2 },
            };
        },
        .checker => {
            if (is_rgb) {
                desc.shader_kind = hip_c.RILEY_HIP_SHADER_CHECKER_RGB;
                desc.shader_channels = 3;
                const rgb_lvls = switch (func_inp.params.settings) {
                    .checker => |cp| cp.levels_rgb,
                    else => [2][3]F{ .{ 0.0, 0.0, 0.0 }, .{ 1.0, 1.0, 1.0 } },
                };
                desc.shader_extra_params = .{
                    rgb_lvls[0][0], rgb_lvls[0][1], rgb_lvls[0][2],
                    rgb_lvls[1][0], rgb_lvls[1][1], rgb_lvls[1][2],
                };
            } else {
                desc.shader_kind = hip_c.RILEY_HIP_SHADER_CHECKER;
                const levels = switch (func_inp.params.settings) {
                    .checker => |cp| cp.levels,
                    else => [2]F{ 0.0, 1.0 },
                };
                desc.shader_linear_coeffs = .{ levels[0], levels[1], 0.0 };
            }
        },
        .eggbox => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_EGBOX;
            const ep = switch (func_inp.params.settings) {
                .eggbox => |e| e,
                else => luca.shaderfunc.EggboxParams{},
            };
            desc.shader_extra_params = .{
                ep.pitch[0],
                ep.pitch[1],
                ep.phase[0],
                ep.phase[1],
                ep.mean,
                ep.contrast,
            };
        },
        .lambertian_normal_z => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_LAMBERTIAN;
            const lp = switch (func_inp.params.settings) {
                .lambertian_normal_z => |l| l,
                else => luca.shaderfunc.LambertianParams{},
            };
            desc.shader_linear_coeffs = .{ lp.coeffs[0], lp.coeffs[1], 0.0 };

            // Transform deformed world coordinates into projected space (raster for tri3,
            // clip-px-length for higher-order) matching Riley's meshpipeline.prepVisNormals.
            const nodes_num = mesh_inp.coords.getNodesNum();
            const proj_coords = try scratch_alloc.alloc(F, nodes_num * 3);
            const is_tri3 = (mesh_inp.mesh_type == .tri3 or mesh_inp.mesh_type == .tri3opt);
            const mat = cam_prep.world_to_cam_mat.mat;
            const px_x: F = @floatFromInt(cam_prep.pixels_num[0]);
            const px_y: F = @floatFromInt(cam_prep.pixels_num[1]);
            const x_scale = cam_prep.image_dist * px_x / cam_prep.image_dims[0];
            const y_scale = cam_prep.image_dist * px_y / cam_prep.image_dims[1];

            for (0..nodes_num) |nn| {
                const base = nn * 3;
                var wx = mesh_inp.coords.mem[base + 0];
                var wy = mesh_inp.coords.mem[base + 1];
                var wz = mesh_inp.coords.mem[base + 2];
                if (disp_frame) |disp| {
                    wx += disp[base + 0];
                    wy += disp[base + 1];
                    wz += disp[base + 2];
                }
                const cx = mat[0] * wx + mat[1] * wy + mat[2] * wz + mat[3];
                const cy = mat[4] * wx + mat[5] * wy + mat[6] * wz + mat[7];
                const cz = mat[8] * wx + mat[9] * wy + mat[10] * wz + mat[11];
                const depth = -cz;
                if (is_tri3) {
                    const inv_d = 1.0 / depth;
                    const rx = (cam_prep.image_dist * cx * inv_d) * (2.0 / cam_prep.image_dims[0]);
                    const ry = (cam_prep.image_dist * cy * inv_d) * (2.0 / cam_prep.image_dims[1]);
                    proj_coords[base + 0] = 0.5 * px_x * rx + cam_prep.principal_point_px[0];
                    proj_coords[base + 1] = cam_prep.principal_point_px[1] - 0.5 * px_y * ry;
                    proj_coords[base + 2] = depth;
                } else {
                    proj_coords[base + 0] = cx * x_scale;
                    proj_coords[base + 1] = -cy * y_scale;
                    proj_coords[base + 2] = depth;
                }
            }

            if (mesh_inp.normals == .avg) {
                desc.normal_mode = hip_c.RILEY_HIP_NORMAL_PER_NODE;
                desc.normals_xyz = switch (mesh_inp.mesh_type) {
                    .tri3, .tri3opt => try luca.normals.computeAvgNodeNormals(3, scratch_alloc, nodes_num, proj_coords, &mesh_inp.connect),
                    .quad4 => try luca.normals.computeAvgNodeNormals(4, scratch_alloc, nodes_num, proj_coords, &mesh_inp.connect),
                    .tri6 => try luca.normals.computeAvgNodeNormals(6, scratch_alloc, nodes_num, proj_coords, &mesh_inp.connect),
                    .quad8 => try luca.normals.computeAvgNodeNormals(8, scratch_alloc, nodes_num, proj_coords, &mesh_inp.connect),
                    .quad9 => try luca.normals.computeAvgNodeNormals(9, scratch_alloc, nodes_num, proj_coords, &mesh_inp.connect),
                };
            } else if (mesh_inp.normals == .exact) {
                desc.normal_mode = hip_c.RILEY_HIP_NORMAL_PER_ELEM_NODE;
                desc.normals_xyz = switch (mesh_inp.mesh_type) {
                    .tri3, .tri3opt => try luca.normals.computeExactElemNormals(3, scratch_alloc, proj_coords, &mesh_inp.connect),
                    .quad4 => try luca.normals.computeExactElemNormals(4, scratch_alloc, proj_coords, &mesh_inp.connect),
                    .tri6 => try luca.normals.computeExactElemNormals(6, scratch_alloc, proj_coords, &mesh_inp.connect),
                    .quad8 => try luca.normals.computeExactElemNormals(8, scratch_alloc, proj_coords, &mesh_inp.connect),
                    .quad9 => try luca.normals.computeExactElemNormals(9, scratch_alloc, proj_coords, &mesh_inp.connect),
                };
            }
        },
        else => return error.UnsupportedShaderBuiltin,
    }
}

fn applyTexDesc(
    comptime T: type,
    comptime CHANS: usize,
    scratch_alloc: std.mem.Allocator,
    tex_inp: luca.TexInput(luca.TexDataFix(T, CHANS)),
    desc: *hip_backend.MeshGpuDesc,
) !void {
    const tex_len = tex_inp.tex.array.slice.len;
    const tex_f = try scratch_alloc.alloc(F, tex_len);
    for (tex_inp.tex.array.slice, 0..) |sample, ii| {
        tex_f[ii] = switch (@typeInfo(T)) {
            .int => @as(F, @floatFromInt(sample)),
            .float => @as(F, @floatCast(sample)),
            else => @compileError("Unsupported texture storage type"),
        };
    }

    const scale_params = luca.imageops.calcScalingParamsSlice(tex_f, tex_inp.scaling);
    const factors = luca.imageops.getScaleFactors(tex_inp.scaling, null, scale_params);

    desc.shader_kind = hip_c.RILEY_HIP_SHADER_TEXTURE;
    desc.shader_channels = @intCast(CHANS);
    desc.uv_coords = tex_inp.uvs.slice;
    desc.tex_data = tex_f;
    desc.tex_rows = @intCast(tex_inp.tex.rows_num);
    desc.tex_cols = @intCast(tex_inp.tex.cols_num);
    desc.tex_chans = @intCast(CHANS);
    desc.tex_samp = if (tex_inp.samp_cfg.sample == .cubic_catmull_rom and
        tex_inp.samp_cfg.mode == .lut_lerp)
        3
    else
        @intFromEnum(tex_inp.samp_cfg.sample);
    desc.shader_scale_mul = factors.mul;
    desc.shader_scale_add = factors.add;
    desc.shader_output_gain = tex_inp.output_gain;
    desc.shader_output_offset = tex_inp.output_offset;
}

fn applyNodalDesc(
    nodes_num: usize,
    frame_idx: usize,
    nodal_inp: luca.NodalInput,
    desc: *hip_backend.MeshGpuDesc,
) void {
    desc.shader_kind = hip_c.RILEY_HIP_SHADER_NODAL;
    const clamped_frame = @min(frame_idx, nodal_inp.field.getTimeN() - 1);
    const comps = @as(usize, nodal_inp.field.getFieldsN());
    const frame_stride = nodes_num * comps;
    const start_off = clamped_frame * frame_stride;
    const frame_slice = nodal_inp.field.array_mem[start_off .. start_off + frame_stride];
    const scan_slice = if (nodal_inp.scale_over == .over_frames)
        nodal_inp.field.array_mem
    else
        frame_slice;
    const scale_params = luca.imageops.calcScalingParamsSlice(
        scan_slice,
        nodal_inp.scaling,
    );
    const factors = luca.imageops.getScaleFactors(
        nodal_inp.scaling,
        null,
        scale_params,
    );
    desc.shader_field = frame_slice;
    desc.shader_channels = @intCast(comps);
    desc.shader_scale_mul = factors.mul;
    desc.shader_scale_add = factors.add;
    desc.shader_output_gain = nodal_inp.output_gain;
    desc.shader_output_offset = nodal_inp.output_offset;
}

fn applyElemDesc(
    elems_num: usize,
    frame_idx: usize,
    elem_inp: luca.ElemInput,
    desc: *hip_backend.MeshGpuDesc,
) void {
    desc.shader_kind = hip_c.RILEY_HIP_SHADER_ELEM;
    const clamped_frame = @min(frame_idx, elem_inp.field.getTimeN() - 1);
    const comps = @as(usize, elem_inp.field.getFieldsN());
    const frame_stride = elems_num * comps;
    const start_off = clamped_frame * frame_stride;
    const frame_slice = elem_inp.field.array_mem[start_off .. start_off + frame_stride];
    const scan_slice = if (elem_inp.scale_over == .over_frames)
        elem_inp.field.array_mem
    else
        frame_slice;
    const scale_params = luca.imageops.calcScalingParamsSlice(
        scan_slice,
        elem_inp.scaling,
    );
    const factors = luca.imageops.getScaleFactors(
        elem_inp.scaling,
        null,
        scale_params,
    );
    desc.shader_field = frame_slice;
    desc.shader_channels = @intCast(comps);
    desc.shader_scale_mul = factors.mul;
    desc.shader_scale_add = factors.add;
    desc.shader_output_gain = elem_inp.output_gain;
    desc.shader_output_offset = elem_inp.output_offset;
}
