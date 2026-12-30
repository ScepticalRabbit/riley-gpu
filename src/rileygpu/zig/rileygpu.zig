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

    const mesh_descs = try scratch_alloc.alloc(hip_backend.MeshGpuDesc, meshes.len);

    for (cam_inps, 0..) |cam_inp, cc| {
        const cam_prep = try luca.CameraPrepared.init(cam_inp);
        const rows_num: usize = @intCast(cam_prep.pixels_num[1]);
        const cols_num: usize = @intCast(cam_prep.pixels_num[0]);
        const frame_buf = try scratch_alloc.alloc(F, rows_num * cols_num);

        for (0..summary.frames_num) |ff| {
            for (meshes, 0..) |mesh_inp, mm| {
                mesh_descs[mm] = try buildMeshGpuDesc(
                    &mesh_inp,
                    packed_connects[mm],
                    ff,
                );
            }

            try hip_backend.rasterFrame(
                scratch_alloc,
                &cam_prep,
                tile_size,
                mesh_descs,
                frame_buf,
            );

            if (images_arr) |out_arr| {
                for (0..rows_num) |rr| {
                    for (0..cols_num) |col_idx| {
                        const val = frame_buf[rr * cols_num + col_idx];
                        out_arr.set(&.{ cc, ff, 0, rr, col_idx }, val);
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
    mesh_inp: *const luca.MeshInput,
    connect_u32: []const u32,
    frame_idx: usize,
) !hip_backend.MeshGpuDesc {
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

    const mono_shader = mesh_inp.shaders.mono_direct orelse return error.MissingMonoShader;
    switch (mono_shader) {
        .func => |func_inp| {
            desc.coord_mode = switch (func_inp.coord_mode) {
                .uv => hip_c.RILEY_HIP_COORD_UV,
                .para => hip_c.RILEY_HIP_COORD_PARA,
                .world_reference => hip_c.RILEY_HIP_COORD_WORLD_REF,
                .world_deformed => hip_c.RILEY_HIP_COORD_WORLD_DEF,
            };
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
                else => return error.UnsupportedShaderBuiltin,
            }
        },
        .nodal => |nodal_inp| {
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
            desc.shader_scale_mul = factors.mul;
            desc.shader_scale_add = factors.add;
            desc.shader_output_gain = nodal_inp.output_gain;
            desc.shader_output_offset = nodal_inp.output_offset;
        },
        .elem => |elem_inp| {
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
            desc.shader_scale_mul = factors.mul;
            desc.shader_scale_add = factors.add;
            desc.shader_output_gain = elem_inp.output_gain;
            desc.shader_output_offset = elem_inp.output_offset;
        },
    }

    return desc;
}
