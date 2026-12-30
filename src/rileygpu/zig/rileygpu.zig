// --------------------------------------------------------------------------------------
// Riley GPU: Public API & Render Entry Points
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
pub const luca = @import("luca");
pub const lm = @import("luca").lagomath;
const hip_c = @import("riley_hip_c");
const buildconfig = @import("buildconfig.zig");
const rasterconfig = @import("rasterconfig.zig");
const validateinput = @import("validateinput.zig");
const hip_backend = @import("hip_backend.zig");

const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Namespaces (Matching Riley API)
// --------------------------------------------------------------------------------------

pub const maths = struct {
    pub const F = buildconfig.F;
    pub const Scal = buildconfig.Scal;
    pub const VecStack = lm.VecStack;
    pub const MatStack = lm.MatStack;
    pub const MatView = lm.MatView;
    pub const NDArray = lm.NDArray;
    pub const Vec3F = luca.Vec3F;
    pub const Mat33F = luca.Mat33F;
    pub const Mat44F = luca.Mat44F;
    pub const Rotation = luca.Rotation;
    pub const initVec3 = lm.initVec3;
    pub const initVec4 = lm.initVec4;
};

pub const dataio = struct {
    pub const loadCsvLines = luca.csvio.loadCsvLines;
    pub const loadScalarCsv2D = luca.csvio.loadScalarCsv2D;
    pub const SimDataFiles = luca.SimDataFiles;
    pub const SimData = luca.SimData;
    pub const loadSimData = luca.meshio.loadSimData;
    pub const loadMultiSimData = luca.meshio.loadMultiSimData;
    pub const UVMap = luca.UVMap;
    pub const loadUVMap = luca.uvio.loadUVMap;
    pub const ImageFormat = luca.ImageFormat;
    pub const ImageSaveOpts = luca.ImageSaveOpts;
    pub const CodePacking = luca.CodePacking;
    pub const loadImage = luca.imageio.loadImage;
    pub const saveImage = luca.imageio.saveImage;
    pub const loadFIMG = luca.imageio.loadFIMG;
    pub const saveCamera = luca.cameraio.saveCamera;
    pub const LoadedCamera = luca.LoadedCamera;
    pub const saveStereoPair = luca.cameraio.saveStereoPair;
    pub const LoadedStereoPair = luca.LoadedStereoPair;
};

pub const ops = struct {
    pub const AxisAnchor = luca.sceneops.AxisAnchor;
    pub const Bounds3D = luca.sceneops.Bounds3D;
    pub const MeshGroupSpan = luca.sceneops.MeshGroupSpan;
    pub const MeshGroup = luca.sceneops.MeshGroup;
    pub const GridSpec = luca.sceneops.GridSpec;
    pub const OverlapDirection = luca.sceneops.OverlapDirection;
    pub const BoundsOverlapSpec = luca.sceneops.BoundsOverlapSpec;
    pub const RadialAxis = luca.sceneops.RadialAxis;
    pub const RadialSpec = luca.sceneops.RadialSpec;
    pub const selectFirstLastFrameIndices = luca.sceneops.selectFirstLastFrameIndices;
    pub const selectEvenlySpacedFrameIndices = luca.sceneops.selectEvenlySpacedFrameIndices;
    pub const selectFieldFrames = luca.sceneops.selectFieldFrames;
    pub const meshGroupSpan = luca.sceneops.meshGroupSpan;
    pub const meshGroupSingle = luca.sceneops.meshGroupSingle;
    pub const meshGroupLen = luca.sceneops.meshGroupLen;
    pub const duplicateCoords = luca.sceneops.duplicateCoords;
    pub const duplicateMeshInstance = luca.sceneops.duplicateMeshInstance;
    pub const duplicateMeshInstances = luca.sceneops.duplicateMeshInstances;
    pub const duplicateMeshGroup = luca.sceneops.duplicateMeshGroup;
    pub const appendMeshGroupDuplicate = luca.sceneops.appendMeshGroupDuplicate;
    pub const boundsForCoords = luca.sceneops.boundsForCoords;
    pub const boundsForMeshes = luca.sceneops.boundsForMeshes;
    pub const boundsForMeshGroup = luca.sceneops.boundsForMeshGroup;
    pub const meanCenter = luca.sceneops.meanCenter;
    pub const boundsCenter = luca.sceneops.boundsCenter;
    pub const boundsCenterOverMeshes = luca.sceneops.boundsCenterOverMeshes;
    pub const extentInRotatedFrame = luca.sceneops.extentInRotatedFrame;
    pub const extentInRotatedFrameOverMeshes = luca.sceneops.extentInRotatedFrameOverMeshes;
    pub const transformCoords = luca.sceneops.transformCoords;
    pub const moveMesh = luca.sceneops.moveMesh;
    pub const moveMeshGroup = luca.sceneops.moveMeshGroup;
    pub const translateCoords = luca.sceneops.translateCoords;
    pub const translateMesh = luca.sceneops.translateMesh;
    pub const translateMeshes = luca.sceneops.translateMeshes;
    pub const translateMeshGroup = luca.sceneops.translateMeshGroup;
    pub const centerCoordsAt = luca.sceneops.centerCoordsAt;
    pub const centerMeshAt = luca.sceneops.centerMeshAt;
    pub const centerMeshGroupAt = luca.sceneops.centerMeshGroupAt;
    pub const positionCoordsRelative = luca.sceneops.positionCoordsRelative;
    pub const positionMeshRelative = luca.sceneops.positionMeshRelative;
    pub const alignMeshGroupToMeshGroup = luca.sceneops.alignMeshGroupToMeshGroup;
    pub const overlapMeshGroupBounds = luca.sceneops.overlapMeshGroupBounds;
    pub const arrangeMeshesGrid = luca.sceneops.arrangeMeshesGrid;
    pub const arrangeMeshGroupsGrid = luca.sceneops.arrangeMeshGroupsGrid;
    pub const arrangeMeshesLine = luca.sceneops.arrangeMeshesLine;
    pub const arrangeMeshGroupsLine = luca.sceneops.arrangeMeshGroupsLine;
    pub const arrangeMeshesRadial = luca.sceneops.arrangeMeshesRadial;
    pub const arrangeMeshGroupsRadial = luca.sceneops.arrangeMeshGroupsRadial;

    pub const toOpenGLInput = luca.cameraframeops.toOpenGLInput;
    pub const calcPlaneMetrics = luca.cameraframeops.calcPlaneMetrics;
    pub const coverageToFovScale = luca.cameraframeops.coverageToFovScale;
    pub const fovScaleToCoverage = luca.cameraframeops.fovScaleToCoverage;
    pub const fovFromCamRot = luca.cameraframeops.fovFromCamRot;
    pub const fovFromCamRotOverMeshes = luca.cameraframeops.fovFromCamRotOverMeshes;
    pub const calcSensorSize = luca.cameraframeops.calcSensorSize;
    pub const imageDistFromFov = luca.cameraframeops.imageDistFromFov;
    pub const calcFOVScaling = luca.cameraframeops.calcFOVScaling;
    pub const calcCamPos = luca.cameraframeops.calcCamPos;
    pub const lookAtPoint = luca.cameraframeops.lookAtPoint;
    pub const imageDistFrameCoords = luca.cameraframeops.imageDistFrameCoords;
    pub const imageDistFrameCoordsTarg = luca.cameraframeops.imageDistFrameCoordsTarg;
    pub const imageDistFrameMeshes = luca.cameraframeops.imageDistFrameMeshes;
    pub const imageDistFrameMeshesTarg = luca.cameraframeops.imageDistFrameMeshesTarg;
    pub const posFrameCoords = luca.cameraframeops.posFrameCoords;
    pub const posFrameCoordsTarg = luca.cameraframeops.posFrameCoordsTarg;
    pub const posFrameMesh = luca.cameraframeops.posFrameMesh;
    pub const posFrameMeshes = luca.cameraframeops.posFrameMeshes;
    pub const posFrameMeshesTarg = luca.cameraframeops.posFrameMeshesTarg;
    pub const posOrbitCam = luca.cameraframeops.posOrbitCam;
    pub const posStereoPair = luca.cameraframeops.posStereoPair;
    pub const calcPixelResolution = luca.cameraframeops.calcPixelResolution;
    pub const imageDistFillFrameFromRot = luca.cameraframeops.imageDistFillFrameFromRot;
    pub const posFillFrameFromRot = luca.cameraframeops.posFillFrameFromRot;
    pub const posFillFrameFromRotAndTarg = luca.cameraframeops.posFillFrameFromRotAndTarg;
    pub const posFillFrameFromRotOverMeshes = luca.cameraframeops.posFillFrameFromRotOverMeshes;
    pub const posFillFrameFromRotOverMeshesAndTarg =
        luca.cameraframeops.posFillFrameFromRotOverMeshesAndTarg;

    pub const stageSource = luca.shaderops.stageSource;
    pub const identityRGB = luca.shaderops.identityRGB;
    pub const identityMulti = luca.shaderops.identityMulti;
    pub const monoToPipeSource = luca.shaderops.monoToPipeSource;
    pub const resolverIdentity = luca.shaderpipe.resolverIdentity;
    pub const getScaleMax = luca.imageops.getScaleMax;
};

// --------------------------------------------------------------------------------------
// Public Types (Exact Riley / Luca Parity)
// --------------------------------------------------------------------------------------

pub const MeshInput = luca.MeshInput;
pub const MeshType = luca.MeshType;
pub const NormalType = luca.NormalType;
pub const NormalInput = luca.NormalInput;
pub const NormalConnect = luca.NormalConnect;
pub const UVInput = luca.UVInput;
pub const IndexTable = luca.IndexTable;
pub const Coords = luca.Coords;
pub const Connect = luca.Connect;
pub const Field = luca.Field;
pub const CameraInput = luca.CameraInput;
pub const StereoPairInput = luca.StereoPairInput;
pub const CameraCoordSys = luca.CameraCoordSys;
pub const SubPixelCenterMap = luca.SubPixelCenterMap;
pub const FOVScaling = luca.FOVScaling;
pub const BrownConParams = luca.BrownConParams;
pub const BrownConExtParams = luca.BrownConExtParams;
pub const BrownConPoly = luca.BrownConPoly;
pub const BrownConExtPolyParams = luca.BrownConExtPolyParams;
pub const PolyMap = luca.PolyMap;
pub const PolyMode = luca.PolyMode;
pub const DistortParams = luca.DistortParams;
pub const PointSpreadFunc = luca.PointSpreadFunc;
pub const MeshShaderSetInput = luca.MeshShaderSetInput;
pub const ShaderMonoInput = luca.ShaderMonoInput;
pub const ShaderPipeInput = luca.ShaderPipeInput;
pub const ShaderPipeStageInput = luca.ShaderPipeStageInput;
pub const PipeSourceInput = luca.PipeSourceInput;
pub const Register = luca.Register;
pub const RegisterKind = luca.RegisterKind;
pub const ResolverInput = luca.ResolverInput;
pub const ResolverOp = luca.ResolverOp;
pub const SpectralBandResponse = luca.SpectralBandResponse;
pub const LookupTable = luca.LookupTable;
pub const SeparablePSF = luca.SeparablePSF;
pub const PixelBoxPSF = luca.PixelBoxPSF;
pub const GaussianPSF = luca.GaussianPSF;
pub const AnisotropicGaussianPSF = luca.AnisotropicGaussianPSF;
pub const FrameFitMode = luca.FrameFitMode;
pub const OrbitCam = luca.OrbitCam;
pub const StereoPairPosRot = luca.StereoPairPosRot;
pub const CameraPlaneMetrics = luca.CameraPlaneMetrics;
pub const SpeckleInput = luca.SpeckleInput;
pub const SpeckleParams = luca.SpeckleParams;
pub const Disk2DParams = luca.Disk2DParams;
pub const Gaussian2DParams = luca.Gaussian2DParams;
pub const Perlin2DParams = luca.Perlin2DParams;
pub const NodalInput = luca.NodalInput;
pub const ElemInput = luca.ElemInput;
pub const FuncInput = luca.FuncInput;
pub const FuncChannel = luca.FuncChannel;
pub const FuncMultiInput = luca.FuncMultiInput;
pub const TexInput = luca.TexInput;
pub const TexSamp = luca.TexSamp;
pub const TexSampMode = luca.TexSampMode;
pub const TexSampConfig = luca.TexSampConfig;
pub const TexDataFix = luca.TexDataFix;
pub const TexDataDyn = luca.TexDataDyn;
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
// Public Entry-Point Functions (Exact Riley Signatures with GPU Suffix)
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
) !?lm.NDArray(F) {
    const summary = try validateinput.validateSceneInputs(
        cam_inps,
        meshes,
        config,
        out_dir_path,
        null,
    );

    var images_arr_opt: ?lm.NDArray(F) = null;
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
    images_arr: ?*lm.NDArray(F),
) !void {
    const summary = try validateinput.validateSceneInputs(
        cam_inps,
        meshes,
        config,
        out_dir_path,
        images_arr,
    );

    const tile_size: u32 = if (config.advanced.raster.tile_size_override) |ts|
        @intCast(ts)
    else
        16;

    const solver_mode: u32 = switch (config.advanced.solver.mode) {
        .singleroot => hip_c.RILEY_HIP_SOLVER_SINGLEROOT,
        .multiroot_fast => hip_c.RILEY_HIP_SOLVER_MULTIROOT_FAST,
        .multiroot_robust => hip_c.RILEY_HIP_SOLVER_MULTIROOT_ROBUST,
    };

    var arena = std.heap.ArenaAllocator.init(outer_alloc);
    defer arena.deinit();
    const scratch_alloc = arena.allocator();

    const active_meshes = try luca.meshsubtess.preprocessMeshes(scratch_alloc, meshes);

    const packed_connects = try scratch_alloc.alloc([]u32, active_meshes.len);
    for (active_meshes, 0..) |mesh_inp, mm| {
        const total_indices = mesh_inp.connect.table_mem.len;
        const conn_u32 = try scratch_alloc.alloc(u32, total_indices);
        for (mesh_inp.connect.table_mem, 0..) |node_idx, ii| {
            conn_u32[ii] = @intCast(node_idx);
        }
        packed_connects[mm] = conn_u32;
    }

    const mesh_descs = try scratch_alloc.alloc(hip_backend.MeshGpuDesc, active_meshes.len);

    var out_dir_opt: ?std.Io.Dir = null;
    defer if (out_dir_opt) |dir| dir.close(user_io);
    if (config.save_strategy == .disk or config.save_strategy == .both) {
        const dir_path = out_dir_path orelse return error.MissingOutputDirectory;
        try std.Io.Dir.cwd().createDirPath(user_io, dir_path);
        out_dir_opt = try std.Io.Dir.cwd().openDir(user_io, dir_path, .{});
    }

    for (cam_inps, 0..) |cam_inp, cc| {
        const cam_prep = try luca.cameraprojops.CameraPrepared.init(scratch_alloc, cam_inp);
        defer cam_prep.deinit(scratch_alloc);

        const rows_num: usize = @intCast(cam_prep.pixels_num[1]);
        const cols_num: usize = @intCast(cam_prep.pixels_num[0]);
        const out_chans: usize = @intCast(cam_prep.render_format.channels());
        const plane_stride = rows_num * cols_num;
        const frame_buf = try scratch_alloc.alloc(F, out_chans * plane_stride);

        for (0..summary.frames_num) |ff| {
            for (active_meshes, 0..) |mesh_inp, mm| {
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

            if (out_dir_opt) |out_dir| {
                const frame_dims = [3]usize{ out_chans, rows_num, cols_num };
                const frame_arr = try lm.NDArray(F).init(
                    scratch_alloc,
                    frame_buf,
                    frame_dims[0..],
                );
                try luca.imageio.saveImages(
                    user_io,
                    out_dir,
                    cc,
                    ff,
                    cam_prep.render_format.channels(),
                    &frame_arr,
                    if (cam_prep.render_format == .rgb) 3 else 1,
                    cam_prep.output_files,
                    config.output_name_format,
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
    cam_prep: *const luca.cameraprojops.CameraPrepared,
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

    // Handle shader pipes (mono_pipe, ir_pipe, rgb_pipe, multifield_pipe).
    const active_pipe: ?luca.ShaderPipeInput = switch (render_format) {
        .mono => mesh_inp.shaders.mono_pipe,
        .ir => mesh_inp.shaders.ir_pipe,
        .rgb => mesh_inp.shaders.rgb_pipe,
        .multifield => mesh_inp.shaders.multifield_pipe,
    };
    if (active_pipe) |pipe| {
        if (pipe.stages.len == 1 and
            pipe.stages[0] == .shader and
            pipe.resolver == .identity and
            pipe.stages[0].shader.shader != .func_multi)
        {
            try applyPipeSourceDesc(
                scratch_alloc,
                cam_prep,
                mesh_inp,
                disp_frame,
                pipe.stages[0].shader.shader,
                frame_idx,
                &desc,
            );
            return desc;
        }
        desc.shader_pipe = try buildShaderPipeGpuDesc(
            scratch_alloc,
            cam_prep,
            mesh_inp,
            disp_frame,
            pipe,
            frame_idx,
            &desc,
        );
        return desc;
    }

    const mono_shader = switch (render_format) {
        .ir => mesh_inp.shaders.ir_direct,
        else => mesh_inp.shaders.mono_direct,
    } orelse return error.MissingMonoShader;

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
        .tex_u8 => |tex_inp| try applyTexDesc(u8, 1, scratch_alloc, mesh_inp, tex_inp, &desc),
        .tex_u16 => |tex_inp| try applyTexDesc(u16, 1, scratch_alloc, mesh_inp, tex_inp, &desc),
        .tex_f => |tex_inp| try applyTexDesc(F, 1, scratch_alloc, mesh_inp, tex_inp, &desc),
        .speckle => |sp_inp| try applySpeckleDesc(scratch_alloc, mesh_inp, sp_inp, &desc),
    }

    return desc;
}

fn encodeRegKind(kind: luca.RegisterKind) u32 {
    return switch (kind) {
        .channel => hip_c.RILEY_HIP_REG_CHANNEL,
        .field => hip_c.RILEY_HIP_REG_FIELD,
        .parameter => hip_c.RILEY_HIP_REG_PARAMETER,
        .constant => hip_c.RILEY_HIP_REG_CONSTANT,
    };
}

fn meshDescToSource(desc: hip_backend.MeshGpuDesc) hip_backend.ShaderSourceGpuDesc {
    return .{
        .shader_kind = desc.shader_kind,
        .coord_mode = desc.coord_mode,
        .shader_channels = desc.shader_channels,
        .uv_mode = desc.uv_mode,
        .tex_rows = desc.tex_rows,
        .tex_cols = desc.tex_cols,
        .tex_chans = desc.tex_chans,
        .tex_samp = desc.tex_samp,
        .shader_field = desc.shader_field,
        .uv_coords = desc.uv_coords,
        .tex_data = desc.tex_data,
        .shader_const_val = desc.shader_const_val,
        .shader_linear_coeffs = desc.shader_linear_coeffs,
        .shader_extra_params = desc.shader_extra_params,
        .shader_coord_scale = desc.shader_coord_scale,
        .shader_coord_offset = desc.shader_coord_offset,
        .shader_scale_mul = desc.shader_scale_mul,
        .shader_scale_add = desc.shader_scale_add,
        .shader_output_gain = desc.shader_output_gain,
        .shader_output_offset = desc.shader_output_offset,
    };
}

fn buildShaderPipeGpuDesc(
    scratch_alloc: std.mem.Allocator,
    cam_prep: *const luca.cameraprojops.CameraPrepared,
    mesh_inp: *const luca.MeshInput,
    disp_frame: ?[]const F,
    pipe: luca.ShaderPipeInput,
    frame_idx: usize,
    mesh_desc: *hip_backend.MeshGpuDesc,
) !*const hip_backend.ShaderPipeGpuDesc {
    var stages_list = std.ArrayList(hip_backend.PipeStageGpuDesc).empty;
    var sources_list = std.ArrayList(hip_backend.ShaderSourceGpuDesc).empty;
    var luts_list = std.ArrayList(hip_backend.LutGpuDesc).empty;

    for (pipe.stages) |stage| {
        switch (stage) {
            .shader => |sh_stage| {
                if (sh_stage.shader == .func_multi) {
                    const fm = sh_stage.shader.func_multi;
                    for (fm.channels, 0..) |fch, ch_idx| {
                        var tmp = mesh_desc.*;
                        tmp.shader_extra_params = @splat(0.0);
                        try applyFuncDesc(
                            scratch_alloc,
                            cam_prep,
                            mesh_inp,
                            disp_frame,
                            .{
                                .uvs = fm.uvs,
                                .builtin = fch.builtin,
                                .params = fch.params,
                                .coord_mode = fm.coord_mode,
                                .output_gain = fch.output_gain,
                                .output_offset = fch.output_offset,
                                .scaling = fch.scaling,
                            },
                            false,
                            &tmp,
                        );
                        if (tmp.normals_xyz != null) {
                            mesh_desc.normal_mode = tmp.normal_mode;
                            mesh_desc.normals_xyz = tmp.normals_xyz;
                        }
                        const src_idx: u32 = @intCast(sources_list.items.len);
                        try sources_list.append(scratch_alloc, meshDescToSource(tmp));
                        try stages_list.append(scratch_alloc, .{
                            .stage_kind = hip_c.RILEY_HIP_STAGE_SHADER,
                            .dst_reg_kind = encodeRegKind(sh_stage.register_dest.kind),
                            .dst_reg_idx = @as(u32, sh_stage.register_dest.index) +
                                @as(u32, @intCast(ch_idx)),
                            .source_idx = src_idx,
                        });
                    }
                } else {
                    var tmp = mesh_desc.*;
                    tmp.shader_extra_params = @splat(0.0);
                    try applyPipeSourceDesc(
                        scratch_alloc,
                        cam_prep,
                        mesh_inp,
                        disp_frame,
                        sh_stage.shader,
                        frame_idx,
                        &tmp,
                    );
                    if (tmp.normals_xyz != null) {
                        mesh_desc.normal_mode = tmp.normal_mode;
                        mesh_desc.normals_xyz = tmp.normals_xyz;
                    }
                    const src_idx: u32 = @intCast(sources_list.items.len);
                    try sources_list.append(scratch_alloc, meshDescToSource(tmp));
                    try stages_list.append(scratch_alloc, .{
                        .stage_kind = hip_c.RILEY_HIP_STAGE_SHADER,
                        .dst_reg_kind = encodeRegKind(sh_stage.register_dest.kind),
                        .dst_reg_idx = @intCast(sh_stage.register_dest.index),
                        .source_idx = src_idx,
                    });
                }
            },
            .grey_to_emissivity => |g| {
                try stages_list.append(scratch_alloc, .{
                    .stage_kind = hip_c.RILEY_HIP_STAGE_GREY_TO_EMISSIVITY,
                    .src_reg_kind = encodeRegKind(g.register_source.kind),
                    .src_reg_idx = @intCast(g.register_source.index),
                    .dst_reg_kind = encodeRegKind(g.register_dest.kind),
                    .dst_reg_idx = @intCast(g.register_dest.index),
                    .p0 = g.emissivity_at_black,
                    .p1 = g.emissivity_at_white,
                    .p2 = g.greylevel_at_black,
                    .p3 = g.greylevel_at_white,
                });
            },
            .clamp => |c| {
                try stages_list.append(scratch_alloc, .{
                    .stage_kind = hip_c.RILEY_HIP_STAGE_CLAMP,
                    .src_reg_kind = encodeRegKind(c.register_source.kind),
                    .src_reg_idx = @intCast(c.register_source.index),
                    .dst_reg_kind = encodeRegKind(c.register_dest.kind),
                    .dst_reg_idx = @intCast(c.register_dest.index),
                    .p0 = c.lower,
                    .p1 = c.upper,
                });
            },
            .affine_map => |a| {
                try stages_list.append(scratch_alloc, .{
                    .stage_kind = hip_c.RILEY_HIP_STAGE_AFFINE_MAP,
                    .src_reg_kind = encodeRegKind(a.register_source.kind),
                    .src_reg_idx = @intCast(a.register_source.index),
                    .dst_reg_kind = encodeRegKind(a.register_dest.kind),
                    .dst_reg_idx = @intCast(a.register_dest.index),
                    .p0 = a.gain,
                    .p1 = a.offset,
                });
            },
            .lut_map => |l| {
                const lut_idx: u32 = @intCast(luts_list.items.len);
                try luts_list.append(scratch_alloc, .{
                    .first = l.lookup.first,
                    .step = l.lookup.step,
                    .values = l.lookup.values,
                });
                try stages_list.append(scratch_alloc, .{
                    .stage_kind = hip_c.RILEY_HIP_STAGE_LUT_MAP,
                    .src_reg_kind = encodeRegKind(l.register_source.kind),
                    .src_reg_idx = @intCast(l.register_source.index),
                    .dst_reg_kind = encodeRegKind(l.register_dest.kind),
                    .dst_reg_idx = @intCast(l.register_dest.index),
                    .lut_idx = lut_idx,
                });
            },
            .blend => |b| {
                const alpha_is_reg: u32 = if (b.alpha == .register) 1 else 0;
                try stages_list.append(scratch_alloc, .{
                    .stage_kind = hip_c.RILEY_HIP_STAGE_BLEND,
                    .src_reg_kind = encodeRegKind(b.a.kind),
                    .src_reg_idx = @intCast(b.a.index),
                    .src2_reg_kind = encodeRegKind(b.b.kind),
                    .src2_reg_idx = @intCast(b.b.index),
                    .alpha_reg_kind = if (b.alpha == .register)
                        encodeRegKind(b.alpha.register.kind)
                    else
                        0,
                    .alpha_reg_idx = if (b.alpha == .register)
                        @intCast(b.alpha.register.index)
                    else
                        0,
                    .dst_reg_kind = encodeRegKind(b.register_dest.kind),
                    .dst_reg_idx = @intCast(b.register_dest.index),
                    .flags = alpha_is_reg,
                    .p0 = if (b.alpha == .fixed) b.alpha.fixed else 0.0,
                });
            },
            .normalise => |n| {
                try stages_list.append(scratch_alloc, .{
                    .stage_kind = hip_c.RILEY_HIP_STAGE_NORMALISE,
                    .src_reg_kind = encodeRegKind(n.register_source.kind),
                    .src_reg_idx = @intCast(n.register_source.index),
                    .dst_reg_kind = encodeRegKind(n.register_dest.kind),
                    .dst_reg_idx = @intCast(n.register_dest.index),
                    .flags = @intCast(n.components),
                });
            },
        }
    }

    const out_pipe = try scratch_alloc.create(hip_backend.ShaderPipeGpuDesc);
    out_pipe.* = .{
        .constants = pipe.constants,
    };

    switch (pipe.resolver) {
        .identity => |regs| {
            out_pipe.resolver_kind = hip_c.RILEY_HIP_RESOLVER_IDENTITY;
            out_pipe.res_regs_num = @intCast(regs.len);
            for (regs, 0..) |r, ii| {
                out_pipe.res_reg_kinds[ii] = encodeRegKind(r.kind);
                out_pipe.res_reg_idxs[ii] = @intCast(r.index);
            }
        },
        .sum => |regs| {
            out_pipe.resolver_kind = hip_c.RILEY_HIP_RESOLVER_SUM;
            out_pipe.res_regs_num = @intCast(regs.len);
            for (regs, 0..) |r, ii| {
                out_pipe.res_reg_kinds[ii] = encodeRegKind(r.kind);
                out_pipe.res_reg_idxs[ii] = @intCast(r.index);
            }
        },
        .modulate => |m| {
            out_pipe.resolver_kind = hip_c.RILEY_HIP_RESOLVER_MODULATE;
            out_pipe.res_regs_num = @intCast(m.register_sources.len);
            for (m.register_sources, 0..) |r, ii| {
                out_pipe.res_reg_kinds[ii] = encodeRegKind(r.kind);
                out_pipe.res_reg_idxs[ii] = @intCast(r.index);
            }
            out_pipe.res_aux_reg_kind = encodeRegKind(m.factor.kind);
            out_pipe.res_aux_reg_idx = @intCast(m.factor.index);
            out_pipe.res_p0 = m.ambient;
            out_pipe.res_p1 = m.gain;
        },
        .weighted_sum => |w| {
            out_pipe.resolver_kind = hip_c.RILEY_HIP_RESOLVER_WEIGHTED_SUM;
            out_pipe.res_regs_num = @intCast(w.register_sources.len);
            for (w.register_sources, w.weights, 0..) |r, wt, ii| {
                out_pipe.res_reg_kinds[ii] = encodeRegKind(r.kind);
                out_pipe.res_reg_idxs[ii] = @intCast(r.index);
                out_pipe.res_weights[ii] = wt;
            }
        },
        .greybody_bolometric => |g| {
            out_pipe.resolver_kind = hip_c.RILEY_HIP_RESOLVER_GREYBODY_BOLOMETRIC;
            out_pipe.res_reg_kinds[0] = encodeRegKind(g.temperature.kind);
            out_pipe.res_reg_idxs[0] = @intCast(g.temperature.index);
            out_pipe.res_aux_reg_kind = encodeRegKind(g.emissivity.kind);
            out_pipe.res_aux_reg_idx = @intCast(g.emissivity.index);
        },
        .greybody_band => |g| {
            const lut_idx: u32 = @intCast(luts_list.items.len);
            try luts_list.append(scratch_alloc, .{
                .first = g.radiance.first,
                .step = g.radiance.step,
                .values = g.radiance.values,
            });
            out_pipe.resolver_kind = hip_c.RILEY_HIP_RESOLVER_GREYBODY_BAND;
            out_pipe.res_reg_kinds[0] = encodeRegKind(g.temperature.kind);
            out_pipe.res_reg_idxs[0] = @intCast(g.temperature.index);
            out_pipe.res_aux_reg_kind = encodeRegKind(g.emissivity.kind);
            out_pipe.res_aux_reg_idx = @intCast(g.emissivity.index);
            out_pipe.res_lut_idx = lut_idx;
        },
        .greybody_band_apparent_c => |g| {
            const lut_idx: u32 = @intCast(luts_list.items.len);
            try luts_list.append(scratch_alloc, .{
                .first = g.radiance.first,
                .step = g.radiance.step,
                .values = g.radiance.values,
            });
            out_pipe.resolver_kind = hip_c.RILEY_HIP_RESOLVER_GREYBODY_BAND_APPARENT_C;
            out_pipe.res_reg_kinds[0] = encodeRegKind(g.temperature.kind);
            out_pipe.res_reg_idxs[0] = @intCast(g.temperature.index);
            out_pipe.res_aux_reg_kind = encodeRegKind(g.emissivity.kind);
            out_pipe.res_aux_reg_idx = @intCast(g.emissivity.index);
            out_pipe.res_lut_idx = lut_idx;
            out_pipe.res_p0 = g.radiance.sample(g.ambient_k);
        },
        .expression => |expr| {
            out_pipe.resolver_kind = hip_c.RILEY_HIP_RESOLVER_EXPRESSION;
            const lut_base: u32 = @intCast(luts_list.items.len);
            for (expr.lookups) |lut| {
                try luts_list.append(scratch_alloc, .{
                    .first = lut.first,
                    .step = lut.step,
                    .values = lut.values,
                });
            }
            const ops_arr = try scratch_alloc.alloc(
                hip_backend.ResolverOpGpuDesc,
                expr.operations.len,
            );
            for (expr.operations, 0..) |op, ii| {
                ops_arr[ii] = switch (op) {
                    .load => |r| .{
                        .op_kind = hip_c.RILEY_HIP_OP_LOAD,
                        .reg_kind = encodeRegKind(r.kind),
                        .reg_idx = @intCast(r.index),
                    },
                    .add => .{ .op_kind = hip_c.RILEY_HIP_OP_ADD },
                    .subtract => .{ .op_kind = hip_c.RILEY_HIP_OP_SUBTRACT },
                    .multiply => .{ .op_kind = hip_c.RILEY_HIP_OP_MULTIPLY },
                    .divide => .{ .op_kind = hip_c.RILEY_HIP_OP_DIVIDE },
                    .power4 => .{ .op_kind = hip_c.RILEY_HIP_OP_POWER4 },
                    .clamp01 => .{ .op_kind = hip_c.RILEY_HIP_OP_CLAMP01 },
                    .clamp => |b| .{
                        .op_kind = hip_c.RILEY_HIP_OP_CLAMP,
                        .p0 = b.lower,
                        .p1 = b.upper,
                    },
                    .lut => |idx| .{
                        .op_kind = hip_c.RILEY_HIP_OP_LUT,
                        .reg_idx = lut_base + @as(u32, idx),
                    },
                    .store => |idx| .{
                        .op_kind = hip_c.RILEY_HIP_OP_STORE,
                        .reg_idx = @intCast(idx),
                    },
                };
            }
            out_pipe.expr_ops = ops_arr;
            out_pipe.expr_consts = expr.constants;
        },
    }

    out_pipe.stages = stages_list.items;
    out_pipe.sources = sources_list.items;
    out_pipe.luts = luts_list.items;
    return out_pipe;
}

fn applyPipeSourceDesc(
    scratch_alloc: std.mem.Allocator,
    cam_prep: *const luca.cameraprojops.CameraPrepared,
    mesh_inp: *const luca.MeshInput,
    disp_frame: ?[]const F,
    source: luca.PipeSourceInput,
    frame_idx: usize,
    desc: *hip_backend.MeshGpuDesc,
) !void {
    const nodes_num = mesh_inp.coords.getNodesNum();
    const elems_num = mesh_inp.connect.getElemsNum();
    switch (source) {
        .nodal => |nodal_inp| applyNodalDesc(nodes_num, frame_idx, nodal_inp, desc),
        .elem => |elem_inp| applyElemDesc(elems_num, frame_idx, elem_inp, desc),
        .tex_u8 => |tex_inp| try applyTexDesc(u8, 1, scratch_alloc, mesh_inp, tex_inp, desc),
        .tex_u16 => |tex_inp| try applyTexDesc(u16, 1, scratch_alloc, mesh_inp, tex_inp, desc),
        .tex_f => |tex_inp| try applyTexDesc(F, 1, scratch_alloc, mesh_inp, tex_inp, desc),
        .tex_rgb_u8 => |tex_inp| try applyTexDesc(u8, 3, scratch_alloc, mesh_inp, tex_inp, desc),
        .tex_rgb_u16 => |tex_inp| try applyTexDesc(u16, 3, scratch_alloc, mesh_inp, tex_inp, desc),
        .tex_rgb_f => |tex_inp| try applyTexDesc(F, 3, scratch_alloc, mesh_inp, tex_inp, desc),
        .func => |func_inp| try applyFuncDesc(
            scratch_alloc,
            cam_prep,
            mesh_inp,
            disp_frame,
            func_inp,
            false,
            desc,
        ),
        .func_rgb => |func_inp| try applyFuncDesc(
            scratch_alloc,
            cam_prep,
            mesh_inp,
            disp_frame,
            func_inp,
            true,
            desc,
        ),
        .speckle => |sp_inp| try applySpeckleDesc(scratch_alloc, mesh_inp, sp_inp, desc),
        else => return error.UnsupportedShaderType,
    }
}

fn packUvCoords(
    scratch_alloc: std.mem.Allocator,
    mesh_inp: *const luca.MeshInput,
    uv_inp: luca.UVInput,
    desc: *hip_backend.MeshGpuDesc,
) !void {
    const elems_num = mesh_inp.connect.getElemsNum();
    const n_per_elem = mesh_inp.mesh_type.getNodesNum();
    switch (uv_inp) {
        .nodal => |arr| {
            desc.uv_mode = hip_c.RILEY_HIP_UV_PER_NODE;
            desc.uv_coords = arr.slice;
        },
        .elemental => |arr| {
            const packed_uvs = try scratch_alloc.alloc(F, elems_num * n_per_elem * 2);
            for (0..elems_num) |ee| {
                for (0..n_per_elem) |nn| {
                    const dst = (ee * n_per_elem + nn) * 2;
                    packed_uvs[dst + 0] = arr.get(&.{ ee, nn, 0 });
                    packed_uvs[dst + 1] = arr.get(&.{ ee, nn, 1 });
                }
            }
            desc.uv_mode = hip_c.RILEY_HIP_UV_PER_ELEM_NODE;
            desc.uv_coords = packed_uvs;
        },
        .indexed => |indexed| {
            const packed_uvs = try scratch_alloc.alloc(F, elems_num * n_per_elem * 2);
            for (0..elems_num) |ee| {
                for (0..n_per_elem) |nn| {
                    const uv_idx = indexed.connect.slice[ee * n_per_elem + nn];
                    const dst = (ee * n_per_elem + nn) * 2;
                    packed_uvs[dst + 0] = indexed.values.get(&.{ uv_idx, 0 });
                    packed_uvs[dst + 1] = indexed.values.get(&.{ uv_idx, 1 });
                }
            }
            desc.uv_mode = hip_c.RILEY_HIP_UV_PER_ELEM_NODE;
            desc.uv_coords = packed_uvs;
        },
    }
}

fn applyFuncDesc(
    scratch_alloc: std.mem.Allocator,
    cam_prep: *const luca.cameraprojops.CameraPrepared,
    mesh_inp: *const luca.MeshInput,
    disp_frame: ?[]const F,
    func_inp: luca.FuncInput,
    is_rgb: bool,
    desc: *hip_backend.MeshGpuDesc,
) !void {
    const norm_params = luca.shaderfunc.normFuncShaderParams(func_inp.builtin, func_inp.params);
    desc.coord_mode = switch (func_inp.coord_mode) {
        .uv => hip_c.RILEY_HIP_COORD_UV,
        .para => hip_c.RILEY_HIP_COORD_PARA,
        .world_reference => hip_c.RILEY_HIP_COORD_WORLD_REF,
        .world_deformed => hip_c.RILEY_HIP_COORD_WORLD_DEF,
    };
    if (func_inp.uvs) |uv_inp| {
        try packUvCoords(scratch_alloc, mesh_inp, uv_inp, desc);
    }
    desc.shader_channels = if (is_rgb) 3 else 1;
    desc.shader_coord_scale = norm_params.coord_scale;
    desc.shader_coord_offset = norm_params.coord_offset;
    desc.shader_output_gain = func_inp.output_gain;
    desc.shader_output_offset = func_inp.output_offset;

    switch (func_inp.builtin) {
        .constant => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_CONSTANT;
            const cp = norm_params.settings.constant;
            desc.shader_const_val = cp.value;
            desc.shader_extra_params[0] = cp.value_rgb[0];
            desc.shader_extra_params[1] = cp.value_rgb[1];
            desc.shader_extra_params[2] = cp.value_rgb[2];
        },
        .linear => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_LINEAR;
            const lp = norm_params.settings.linear;
            desc.shader_linear_coeffs = lp.coeffs;
            for (0..3) |ch| {
                for (0..3) |kk| {
                    desc.shader_extra_params[ch * 3 + kk] = lp.coeffs_rgb[ch][kk];
                }
            }
        },
        .quadratic => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_QUADRATIC;
            const qp = norm_params.settings.quadratic;
            if (is_rgb) {
                for (0..3) |ch| {
                    for (0..6) |kk| {
                        desc.shader_extra_params[ch * 6 + kk] = qp.coeffs_rgb[ch][kk];
                    }
                }
            } else {
                for (0..6) |kk| {
                    desc.shader_extra_params[kk] = qp.coeffs[kk];
                }
            }
        },
        .sinusoidal, .sinusoidal_approx => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_SINUSOIDAL;
            const sp = if (func_inp.builtin == .sinusoidal)
                norm_params.settings.sinusoidal
            else
                norm_params.settings.sinusoidal_approx;
            if (is_rgb) {
                desc.shader_extra_params[0] = sp.wave_num_rgb[0];
                desc.shader_extra_params[1] = sp.wave_num_rgb[1];
                desc.shader_extra_params[2] = sp.wave_num_rgb[2];
                desc.shader_extra_params[3] = sp.bias_rgb[0];
                desc.shader_extra_params[4] = sp.bias_rgb[1];
                desc.shader_extra_params[5] = sp.bias_rgb[2];
                desc.shader_extra_params[6] = sp.amplitudes_rgb[0];
                desc.shader_extra_params[7] = sp.amplitudes_rgb[1];
                desc.shader_extra_params[8] = sp.amplitudes_rgb[2];
            } else {
                desc.shader_extra_params[0] = sp.wave_num_scalar[0];
                desc.shader_extra_params[1] = sp.wave_num_scalar[1];
                desc.shader_extra_params[2] = sp.bias;
                desc.shader_extra_params[3] = sp.amplitudes[0];
                desc.shader_extra_params[4] = sp.amplitudes[1];
            }
        },
        .checker => {
            const cp = norm_params.settings.checker;
            if (is_rgb) {
                desc.shader_kind = hip_c.RILEY_HIP_SHADER_CHECKER_RGB;
                desc.shader_extra_params[0] = cp.levels_rgb[0][0];
                desc.shader_extra_params[1] = cp.levels_rgb[0][1];
                desc.shader_extra_params[2] = cp.levels_rgb[0][2];
                desc.shader_extra_params[3] = cp.levels_rgb[1][0];
                desc.shader_extra_params[4] = cp.levels_rgb[1][1];
                desc.shader_extra_params[5] = cp.levels_rgb[1][2];
            } else {
                desc.shader_kind = hip_c.RILEY_HIP_SHADER_CHECKER;
                desc.shader_linear_coeffs = .{ cp.levels[0], cp.levels[1], 0.0 };
            }
        },
        .checker_smooth => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_CHECKER_SMOOTH;
            const csp = norm_params.settings.checker_smooth;
            desc.shader_extra_params[0] = csp.frequency;
        },
        .eggbox => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_EGBOX;
            const ep = norm_params.settings.eggbox;
            desc.shader_extra_params[0] = ep.pitch[0];
            desc.shader_extra_params[1] = ep.pitch[1];
            desc.shader_extra_params[2] = ep.phase[0];
            desc.shader_extra_params[3] = ep.phase[1];
            desc.shader_extra_params[4] = ep.mean;
            desc.shader_extra_params[5] = ep.contrast;
        },
        .lambertian_normal_z => {
            desc.shader_kind = hip_c.RILEY_HIP_SHADER_LAMBERTIAN;
            const lp = norm_params.settings.lambertian_normal_z;
            desc.shader_linear_coeffs = .{ lp.coeffs[0], lp.coeffs[1], 0.0 };
            for (0..3) |ch| {
                desc.shader_extra_params[ch * 2 + 0] = lp.coeffs_rgb[ch][0];
                desc.shader_extra_params[ch * 2 + 1] = lp.coeffs_rgb[ch][1];
            }
            try prepareProjectedNormals(scratch_alloc, cam_prep, mesh_inp, disp_frame, desc);
        },
    }
}

fn prepareProjectedNormals(
    scratch_alloc: std.mem.Allocator,
    cam_prep: *const luca.cameraprojops.CameraPrepared,
    mesh_inp: *const luca.MeshInput,
    disp_frame: ?[]const F,
    desc: *hip_backend.MeshGpuDesc,
) !void {
    if (mesh_inp.normals == .none) {
        return;
    }

    const nodes_num = mesh_inp.coords.getNodesNum();
    const elems_num = mesh_inp.connect.getElemsNum();
    var proj_coords = try luca.Coords.initAlloc(scratch_alloc, nodes_num);
    const is_tri3 = (mesh_inp.mesh_type == .tri3 or mesh_inp.mesh_type == .tri3opt);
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
        const m = cam_prep.world_to_cam_mat;
        const cx = m.get(0, 0) * wx + m.get(0, 1) * wy + m.get(0, 2) * wz + m.get(0, 3);
        const cy = m.get(1, 0) * wx + m.get(1, 1) * wy + m.get(1, 2) * wz + m.get(1, 3);
        const cz = m.get(2, 0) * wx + m.get(2, 1) * wy + m.get(2, 2) * wz + m.get(2, 3);
        const depth = -cz;
        if (is_tri3) {
            const inv_d = 1.0 / depth;
            const rx = (cam_prep.image_dist * cx * inv_d) * (2.0 / cam_prep.image_dims[0]);
            const ry = (cam_prep.image_dist * cy * inv_d) * (2.0 / cam_prep.image_dims[1]);
            proj_coords.mat.set(nn, 0, 0.5 * px_x * rx + cam_prep.principal_point_px[0]);
            proj_coords.mat.set(nn, 1, cam_prep.principal_point_px[1] - 0.5 * px_y * ry);
            proj_coords.mat.set(nn, 2, depth);
        } else {
            proj_coords.mat.set(nn, 0, cx * x_scale);
            proj_coords.mat.set(nn, 1, -cy * y_scale);
            proj_coords.mat.set(nn, 2, depth);
        }
    }

    const normal_static = try luca.normals.createNormalStaticFromInput(
        scratch_alloc,
        mesh_inp.normals,
        &mesh_inp.connect,
    );
    const vis_inds = try scratch_alloc.alloc(usize, elems_num);
    for (0..elems_num) |ee| {
        vis_inds[ee] = ee;
    }

    const mapped = switch (mesh_inp.mesh_type) {
        .tri3 => try luca.normals.prepVisNormals(
            .tri3,
            scratch_alloc,
            &proj_coords,
            &mesh_inp.connect,
            vis_inds,
            normal_static,
        ),
        .tri3opt => try luca.normals.prepVisNormals(
            .tri3opt,
            scratch_alloc,
            &proj_coords,
            &mesh_inp.connect,
            vis_inds,
            normal_static,
        ),
        .tri6 => try luca.normals.prepVisNormals(
            .tri6,
            scratch_alloc,
            &proj_coords,
            &mesh_inp.connect,
            vis_inds,
            normal_static,
        ),
        .quad4 => try luca.normals.prepVisNormals(
            .quad4,
            scratch_alloc,
            &proj_coords,
            &mesh_inp.connect,
            vis_inds,
            normal_static,
        ),
        .quad8 => try luca.normals.prepVisNormals(
            .quad8,
            scratch_alloc,
            &proj_coords,
            &mesh_inp.connect,
            vis_inds,
            normal_static,
        ),
        .quad9 => try luca.normals.prepVisNormals(
            .quad9,
            scratch_alloc,
            &proj_coords,
            &mesh_inp.connect,
            vis_inds,
            normal_static,
        ),
    };

    // Pack Luca's [elem][3][local_node] into [elem * N + local_node][3] for GPU.
    const n_per_elem = mesh_inp.mesh_type.getNodesNum();
    const packed_nrms = try scratch_alloc.alloc(F, elems_num * n_per_elem * 3);
    for (0..elems_num) |ee| {
        for (0..n_per_elem) |nn| {
            const dst = (ee * n_per_elem + nn) * 3;
            packed_nrms[dst + 0] = mapped.array.get(&.{ ee, 0, nn });
            packed_nrms[dst + 1] = mapped.array.get(&.{ ee, 1, nn });
            packed_nrms[dst + 2] = mapped.array.get(&.{ ee, 2, nn });
        }
    }
    desc.normal_mode = hip_c.RILEY_HIP_NORMAL_PER_ELEM_NODE;
    desc.normals_xyz = packed_nrms;
}

fn encodeTexSamp(cfg: luca.TexSampConfig) u32 {
    const base: u32 = switch (cfg.sample) {
        .nearest => hip_c.RILEY_HIP_TEX_SAMP_NEAREST,
        .linear => hip_c.RILEY_HIP_TEX_SAMP_LINEAR,
        .cubic_catmull_rom => hip_c.RILEY_HIP_TEX_SAMP_CATMULL_ROM,
        .cubic_mitchell_netravali => hip_c.RILEY_HIP_TEX_SAMP_MITCHELL_NETRAVALI,
        .cubic_bspline => hip_c.RILEY_HIP_TEX_SAMP_CUBIC_BSPLINE,
        .lanczos2 => hip_c.RILEY_HIP_TEX_SAMP_LANCZOS2,
        .lanczos3 => hip_c.RILEY_HIP_TEX_SAMP_LANCZOS3,
        .quintic_bspline => hip_c.RILEY_HIP_TEX_SAMP_QUINTIC_BSPLINE,
    };
    const lut_bit: u32 = if (cfg.mode == .lut_lerp) hip_c.RILEY_HIP_TEX_LUT_LERP_BIT else 0;
    return base | lut_bit;
}

fn applySpeckleDesc(
    scratch_alloc: std.mem.Allocator,
    mesh_inp: *const luca.MeshInput,
    sp_inp: luca.SpeckleInput,
    desc: *hip_backend.MeshGpuDesc,
) !void {
    const grid = try luca.speckleparams.resolveForMesh(
        sp_inp.params,
        mesh_inp.mesh_type,
        &mesh_inp.coords,
        &mesh_inp.connect,
        sp_inp.uvs,
    );
    const resolved_cfg = try grid.resolve();
    const nb_count: u32 = switch (resolved_cfg.neighborhood() orelse .nine) {
        .one => 1,
        .four => 4,
        .nine => 9,
    };

    const scale_factors = luca.imageops.getScaleFactors(
        sp_inp.scaling,
        sp_inp.bits,
        .{ .min = 0.0, .range = 1.0 },
    );

    desc.shader_kind = hip_c.RILEY_HIP_SHADER_SPECKLE;
    desc.shader_channels = 1;
    try packUvCoords(scratch_alloc, mesh_inp, sp_inp.uvs, desc);
    desc.shader_output_gain = scale_factors.mul * sp_inp.output_gain;
    desc.shader_output_offset = scale_factors.add * sp_inp.output_gain + sp_inp.output_offset;

    desc.shader_extra_params[0] = @floatFromInt(switch (grid.pattern) {
        .disk => @as(u32, 0),
        .gaussian => @as(u32, 1),
        .perlin => @as(u32, 2),
    });
    desc.shader_extra_params[2] = grid.cells_per_uv[0];
    desc.shader_extra_params[3] = grid.cells_per_uv[1];
    desc.shader_extra_params[4] = grid.occupancy;
    desc.shader_extra_params[5] = grid.radius_mean;
    desc.shader_extra_params[6] = grid.radius_jitter;
    desc.shader_extra_params[7] = grid.edge_softness;
    desc.shader_extra_params[8] = grid.perlin_coverage_threshold;
    desc.shader_extra_params[9] = grid.perlin_coverage_transition_width;
    desc.shader_extra_params[10] = grid.foreground;
    desc.shader_extra_params[11] = grid.background;
    desc.shader_extra_params[12] = @floatFromInt(nb_count);
    desc.shader_extra_params[13] = @floatFromInt(grid.seed & 0xffff);
    desc.shader_extra_params[14] = @floatFromInt(grid.seed >> 16);
}

fn applyTexDesc(
    comptime T: type,
    comptime CHANS: usize,
    scratch_alloc: std.mem.Allocator,
    mesh_inp: *const luca.MeshInput,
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

    const scale_params = luca.imageops.getScalingParamsTex(
        T,
        CHANS,
        &tex_inp.tex,
        tex_inp.scaling,
    );
    const factors = luca.imageops.getScaleFactors(tex_inp.scaling, null, scale_params);

    desc.shader_kind = hip_c.RILEY_HIP_SHADER_TEXTURE;
    desc.shader_channels = @intCast(CHANS);
    try packUvCoords(scratch_alloc, mesh_inp, tex_inp.uvs, desc);
    desc.tex_data = tex_f;
    desc.tex_rows = @intCast(tex_inp.tex.rows_num);
    desc.tex_cols = @intCast(tex_inp.tex.cols_num);
    desc.tex_chans = @intCast(CHANS);
    desc.tex_samp = encodeTexSamp(tex_inp.samp_cfg);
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
    const frame_opt: ?usize = if (nodal_inp.scale_over == .within_frames) clamped_frame else null;
    const scale_params = luca.imageops.getScalingParamsNDArray(
        &nodal_inp.field.array,
        frame_opt,
        nodal_inp.scaling,
    );
    const factors = luca.imageops.getScaleFactors(nodal_inp.scaling, null, scale_params);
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
    const frame_opt: ?usize = if (elem_inp.scale_over == .within_frames) clamped_frame else null;
    const scale_params = luca.imageops.getScalingParamsNDArray(
        &elem_inp.field.array,
        frame_opt,
        elem_inp.scaling,
    );
    const factors = luca.imageops.getScaleFactors(elem_inp.scaling, null, scale_params);
    desc.shader_field = frame_slice;
    desc.shader_channels = @intCast(comps);
    desc.shader_scale_mul = factors.mul;
    desc.shader_scale_add = factors.add;
    desc.shader_output_gain = elem_inp.output_gain;
    desc.shader_output_offset = elem_inp.output_offset;
}
