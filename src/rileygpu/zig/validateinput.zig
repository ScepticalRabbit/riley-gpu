// --------------------------------------------------------------------------------------
// Riley GPU: Input Validation
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const luca = @import("luca");
const lm = @import("luca").lagomath;
const buildconfig = @import("buildconfig.zig");
const rasterconfig = @import("rasterconfig.zig");

const F = buildconfig.F;
const pipe_cfg = buildconfig.config.shaderpipe;
const max_channels = buildconfig.config.max_image_channels;

// --------------------------------------------------------------------------------------
// File Constants & Tolerances
// --------------------------------------------------------------------------------------

const ROTATION_UNIT_TOLERANCE: F = 1.0e-2;
const ROTATION_ORTHO_TOLERANCE: F = 1.0e-2;
const ROTATION_DET_TOLERANCE: F = 1.0e-2;
const MIN_CAMERA_ROI_DIST: F = 1.0e-6;

// --------------------------------------------------------------------------------------
// Public Error Set & Summary Types
// --------------------------------------------------------------------------------------

pub const InputValidationError =
    luca.speckleparams.ValidationError ||
    luca.uvtypes.UVError ||
    error{
        NoCameras,
        InvalidCameraPixels,
        InvalidCameraPixelSize,
        InvalidCameraFocalLength,
        InvalidCameraSubSample,
        InvalidCameraRoi,
        InvalidCameraRotation,
        InvalidCameraDistort,
        InvalidCameraPsf,
        InvalidRenderFormatChannels,
        DistortNotSuppedWithTri3Opt,
        NoMeshes,
        ZeroCoordinateCount,
        ZeroElementCount,
        InvalidCoordinateDimensions,
        InvalidConnectivityDimensions,
        InvalidDisplacementDimensions,
        InvalidNodalFieldDimensions,
        InvalidElemFieldDimensions,
        InvalidTextureDimensions,
        InvalidTexSampleConfig,
        InvalidShaderOutputMap,
        InvalidSpeckleOutputTransform,
        InvalidShaderBitDepth,
        InvalidScalingBounds,
        InvalidFuncShaderParams,
        MissingNodalField,
        MissingUvs,
        InvalidMeshType,
        InvalidSubtessDivs,
        UnsupportedSubtessMeshType,
        InvalidTotalThreads,
        InvalidRenderGroupCount,
        InvalidFrameBatchSize,
        InvalidGeomJobsInFlight,
        InvalidGeomWorkersPerJob,
        InvalidRasterWorkersPerJob,
        InvalidTileSizeMin,
        InvalidTileSizeMax,
        InvalidTileSizeRange,
        InvalidTileSizeOverride,
        InvalidDistortEdgeSpacing,
        InvalidNodalBBoxPadding,
        InvalidGlobalSubpxTileSizeMin,
        InvalidGlobalSubpxTileSizeMax,
        InvalidGlobalSubpxTileSizeRange,
        InvalidGlobalSubpxTileSizeOverride,
        GlobalSubpxTileSizeNotAligned,
        InvalidGlobalSubpxStripeSizeMin,
        InvalidGlobalSubpxStripeSizeMax,
        InvalidGlobalSubpxStripeSizeRange,
        InvalidGlobalSubpxStripeSizeOverride,
        GlobalSubpxStripeSizeNotAligned,
        InvalidBackgroundValue,
        InvalidSaveFrameBuffCount,
        InvalidImageSaveOpts,
        InvalidOutputNameFormat,
        InvalidBenchCaptureBuff,
        InvalidRasterHaloPxOverride,
        UnsuppedImageModeFieldCount,
        InvalidOutputBuff,
        InvalidValidateInputMode,
        NoMeshFrames,
        NoOutputFields,
        InvalidShaderPipe,
        DuplicateShaderFormat,
        NoCompatibleShader,
        MissingOutputDirectory,
    };

pub const ValidSummary = struct {
    num_time: usize,
    raw_num_fields: u8,
    out_num_fields: u8,
    img_dims: [5]usize,
};

pub const RenderSummary = ValidSummary;
pub const ValidationSummary = ValidSummary;

// --------------------------------------------------------------------------------------
// Public Entry-Point Functions
// --------------------------------------------------------------------------------------

pub fn countFrames(
    meshes: []const luca.MeshInput,
    cameras: []const luca.CameraInput,
) usize {
    const dim_time_pre: usize = 0;
    var num_time: usize = 1;

    for (meshes) |mesh| {
        var selected = false;
        for (cameras) |camera| {
            if (luca.shaderops.hasShader(mesh.shaders, camera.render_format)) {
                selected = true;
            }
        }
        if (!selected) {
            continue;
        }

        if (mesh.disp) |field| {
            num_time = @max(num_time, field.array.dims[dim_time_pre]);
        }

        for (cameras) |camera| {
            const selected_shader = luca.shaderops.selectShader(
                luca.ShaderMonoInput,
                luca.ShaderPipeInput,
                &mesh.shaders,
                std.meta.activeTag(camera.render_format),
            ) orelse continue;

            switch (selected_shader) {
                .direct => |shader| switch (shader.*) {
                    .nodal => |nodal| {
                        num_time = @max(
                            num_time,
                            nodal.field.array.dims[dim_time_pre],
                        );
                    },
                    .elem => |elem| {
                        num_time = @max(
                            num_time,
                            elem.field.array.dims[dim_time_pre],
                        );
                    },
                    else => {},
                },
                .pipe => |pipe| {
                    for (pipe.stages) |stage| {
                        switch (stage) {
                            .shader => |src| switch (src.shader) {
                                .nodal => |nodal| {
                                    num_time = @max(
                                        num_time,
                                        nodal.field.array.dims[dim_time_pre],
                                    );
                                },
                                .elem => |elem| {
                                    num_time = @max(
                                        num_time,
                                        elem.field.array.dims[dim_time_pre],
                                    );
                                },
                                else => {},
                            },
                            else => {},
                        }
                    }
                },
            }
        }
    }

    return num_time;
}

pub fn countOutputFields(
    meshes: []const luca.MeshInput,
    cameras: []const luca.CameraInput,
) u8 {
    var num_fields: u8 = 0;
    for (meshes) |mesh| {
        for (cameras) |camera| {
            const selected_shader = luca.shaderops.selectShader(
                luca.ShaderMonoInput,
                luca.ShaderPipeInput,
                &mesh.shaders,
                std.meta.activeTag(camera.render_format),
            ) orelse continue;
            _ = selected_shader;
            const mesh_fields = camera.render_format.channels();
            num_fields = @max(num_fields, mesh_fields);
        }
    }
    return num_fields;
}

pub fn checkRenderInps(
    cam_inps: []const luca.CameraInput,
    meshes: []const luca.MeshInput,
    config: rasterconfig.RasterConfig,
    out_dir_path: ?[]const u8,
    imgs_arr: ?*const lm.NDArray(F),
    require_out_buff: bool,
    bench_capt_len: ?usize,
) InputValidationError!ValidSummary {
    if ((config.save_strategy == .disk or config.save_strategy == .both) and
        out_dir_path == null)
    {
        return error.MissingOutputDirectory;
    }

    try checkRasterConfig(config);
    try luca.imageio.validateOutputNameFormat(config.output_name_format);
    try checkMeshesMetadata(meshes, cam_inps);
    try checkCameras(cam_inps, config);
    try checkPipeCompatibility(cam_inps, meshes);

    const num_time = countFrames(meshes, cam_inps);
    if (num_time == 0) {
        return error.NoMeshFrames;
    }
    if (config.save_strategy == .disk or config.save_strategy == .both) {
        if (cam_inps.len > 1 and
            std.mem.indexOf(u8, config.output_name_format, "{camera") == null)
        {
            return error.InvalidOutputNameFormat;
        }
        if (num_time > 1 and
            std.mem.indexOf(u8, config.output_name_format, "{frame") == null)
        {
            return error.InvalidOutputNameFormat;
        }
        for (cam_inps) |camera_input| {
            if (camera_input.render_format == .multifield and
                camera_input.render_format.multifield > 1 and
                std.mem.indexOf(u8, config.output_name_format, "{field") == null)
            {
                return error.InvalidOutputNameFormat;
            }
        }
    }

    const raw_num_fields = countOutputFields(meshes, cam_inps);
    if (raw_num_fields == 0) {
        return error.NoOutputFields;
    }

    if (bench_capt_len) |capt_len| {
        if (config.report_perf != .bench or capt_len != cam_inps.len * num_time) {
            return error.InvalidBenchCaptureBuff;
        }
    }

    const out_num_fields = raw_num_fields;
    const img_dims = calcAllFramesImgDims(
        cam_inps,
        num_time,
        out_num_fields,
    );
    try validOutBuffErr(
        config,
        imgs_arr,
        require_out_buff,
        img_dims,
    );

    return .{
        .num_time = num_time,
        .raw_num_fields = raw_num_fields,
        .out_num_fields = out_num_fields,
        .img_dims = img_dims,
    };
}

pub fn summariseRenderInpsAssumeValid(
    cam_inps: []const luca.CameraInput,
    meshes: []const luca.MeshInput,
    config: rasterconfig.RasterConfig,
) ValidSummary {
    const num_time = if (meshes.len > 0) countFrames(meshes, cam_inps) else 1;
    const raw_num_fields = if (meshes.len > 0)
        countOutputFields(meshes, cam_inps)
    else
        1;
    const out_num_fields = raw_num_fields;
    _ = config;
    const img_dims = if (cam_inps.len > 0)
        calcAllFramesImgDims(cam_inps, num_time, out_num_fields)
    else
        [5]usize{ 1, num_time, out_num_fields, 1, 1 };

    return .{
        .num_time = num_time,
        .raw_num_fields = raw_num_fields,
        .out_num_fields = out_num_fields,
        .img_dims = img_dims,
    };
}

pub fn validateAndSummarise(
    cam_inps: []const luca.CameraInput,
    meshes: []const luca.MeshInput,
    config: rasterconfig.RasterConfig,
    out_dir_path: ?[]const u8,
    imgs_arr: ?*const lm.NDArray(F),
    require_out_buff: bool,
    bench_capt_len: ?usize,
) !ValidSummary {
    return switch (config.validation) {
        .off => summariseRenderInpsAssumeValid(cam_inps, meshes, config),
        .fast => try checkRenderInps(
            cam_inps,
            meshes,
            config,
            out_dir_path,
            imgs_arr,
            require_out_buff,
            bench_capt_len,
        ),
        .full => blk: {
            const summary = try checkRenderInps(
                cam_inps,
                meshes,
                config,
                out_dir_path,
                imgs_arr,
                require_out_buff,
                bench_capt_len,
            );
            try luca.validatearrays.checkRenderArrs(meshes);
            break :blk summary;
        },
    };
}

// --------------------------------------------------------------------------------------
// Config Checks
// --------------------------------------------------------------------------------------

fn checkRasterConfig(config: rasterconfig.RasterConfig) InputValidationError!void {
    const padding = config.advanced.solver.oneroot.hull.nodal_bbox_padding_fraction;
    if (!std.math.isFinite(padding) or padding < 0) {
        return error.InvalidNodalBBoxPadding;
    }
    if (!std.math.isFinite(config.advanced.distortion.edge_spacing_px) or
        config.advanced.distortion.edge_spacing_px <= 0.0)
    {
        return error.InvalidDistortEdgeSpacing;
    }
    switch (config.parallel) {
        .threads => |threads_num| if (threads_num == 0) {
            return error.InvalidTotalThreads;
        },
        else => {},
    }
    if (config.advanced.threading) |threading| {
        if (threading.render_group_count) |group_count| {
            if (group_count == 0) {
                return error.InvalidRenderGroupCount;
            }
        }
        if (threading.frame_batch_size_per_group == 0) {
            return error.InvalidFrameBatchSize;
        }
        if (threading.max_geom_jobs_in_flight_per_group == 0) {
            return error.InvalidGeomJobsInFlight;
        }
        if (threading.max_geom_workers_per_job == 0) {
            return error.InvalidGeomWorkersPerJob;
        }
        if (threading.max_raster_workers_per_job == 0) {
            return error.InvalidRasterWorkersPerJob;
        }
    }
    if (config.advanced.raster.tile_size_min == 0) {
        return error.InvalidTileSizeMin;
    }
    if (config.advanced.raster.tile_size_max == 0) {
        return error.InvalidTileSizeMax;
    }
    if (config.advanced.raster.tile_size_min > config.advanced.raster.tile_size_max) {
        return error.InvalidTileSizeRange;
    }
    if (config.advanced.raster.tile_size_override) |tile_size_override| {
        if (tile_size_override < config.advanced.raster.tile_size_min or
            tile_size_override > config.advanced.raster.tile_size_max)
        {
            return error.InvalidTileSizeOverride;
        }
    }
    if (config.advanced.raster.global_subpx_tile_size_min == 0) {
        return error.InvalidGlobalSubpxTileSizeMin;
    }
    if (config.advanced.raster.global_subpx_tile_size_max == 0) {
        return error.InvalidGlobalSubpxTileSizeMax;
    }
    if (config.advanced.raster.global_subpx_tile_size_min >
        config.advanced.raster.global_subpx_tile_size_max)
    {
        return error.InvalidGlobalSubpxTileSizeRange;
    }
    if (config.advanced.raster.global_subpx_tile_size_override) |tile_size_override| {
        if (tile_size_override < config.advanced.raster.global_subpx_tile_size_min or
            tile_size_override > config.advanced.raster.global_subpx_tile_size_max)
        {
            return error.InvalidGlobalSubpxTileSizeOverride;
        }
    }
    if (config.advanced.raster.global_subpx_stripe_size_min == 0) {
        return error.InvalidGlobalSubpxStripeSizeMin;
    }
    if (config.advanced.raster.global_subpx_stripe_size_max == 0) {
        return error.InvalidGlobalSubpxStripeSizeMax;
    }
    if (config.advanced.raster.global_subpx_stripe_size_min >
        config.advanced.raster.global_subpx_stripe_size_max)
    {
        return error.InvalidGlobalSubpxStripeSizeRange;
    }
    if (config.advanced.raster.global_subpx_stripe_size_override) |stripe_size_override| {
        if (stripe_size_override < config.advanced.raster.global_subpx_stripe_size_min or
            stripe_size_override > config.advanced.raster.global_subpx_stripe_size_max)
        {
            return error.InvalidGlobalSubpxStripeSizeOverride;
        }
    }
    if (config.output.save_frame_buff_count == 0) {
        return error.InvalidSaveFrameBuffCount;
    }
}

// --------------------------------------------------------------------------------------
// Mesh & Array Metadata Checks
// --------------------------------------------------------------------------------------

fn checkPipeCompatibility(
    cameras: []const luca.CameraInput,
    meshes: []const luca.MeshInput,
) InputValidationError!void {
    for (cameras) |camera| {
        var compatible = false;
        for (meshes) |mesh| {
            const selected = luca.shaderops.selectShader(
                luca.ShaderMonoInput,
                luca.ShaderPipeInput,
                &mesh.shaders,
                std.meta.activeTag(camera.render_format),
            ) orelse continue;
            compatible = true;
            const expected = camera.render_format.channels();
            switch (selected) {
                .direct => if (expected != 1) {
                    return error.UnsuppedImageModeFieldCount;
                },
                .pipe => {},
            }
        }
        if (!compatible) {
            return error.NoCompatibleShader;
        }
    }
}

fn checkMeshesMetadata(
    meshes: []const luca.MeshInput,
    cam_inps: []const luca.CameraInput,
) InputValidationError!void {
    if (meshes.len == 0) {
        return error.NoMeshes;
    }

    for (meshes) |mesh| {
        if (mesh.coords.mat.rows_num == 0) {
            return error.ZeroCoordinateCount;
        }
        if (mesh.coords.mat.cols_num != 3 or
            mesh.coords.mem.len != mesh.coords.mat.rows_num * 3)
        {
            return error.InvalidCoordinateDimensions;
        }

        const expected_nodes_per_elem = mesh.mesh_type.getNodesNum();
        if (mesh.connect.table.rows_num == 0) {
            return error.ZeroElementCount;
        }
        if (mesh.connect.table.cols_num != expected_nodes_per_elem or
            mesh.connect.table_mem.len !=
                mesh.connect.table.rows_num * mesh.connect.table.cols_num)
        {
            return error.InvalidConnectivityDimensions;
        }

        if (mesh.disp) |disp_field| {
            if (disp_field.array.dims.len != 3 or
                disp_field.array.dims[0] == 0 or
                disp_field.array.dims[1] != mesh.coords.mat.rows_num or
                disp_field.array.dims[2] != 3 or
                disp_field.array_mem.len !=
                    disp_field.array.dims[0] *
                        disp_field.array.dims[1] *
                        disp_field.array.dims[2])
            {
                return error.InvalidDisplacementDimensions;
            }
        }

        if (mesh.subtess_divs) |divs| {
            if (divs == 0) {
                return error.InvalidSubtessDivs;
            }
            if (mesh.mesh_type == .tri3 or mesh.mesh_type == .tri3opt) {
                return error.UnsupportedSubtessMeshType;
            }
        }

        if (mesh.mesh_type == .tri3opt) {
            for (cam_inps) |cam_inp| {
                if (!luca.cameraprojops.isNoDistort(cam_inp.distort)) {
                    return error.DistortNotSuppedWithTri3Opt;
                }
            }
        }

        const shaders = mesh.shaders;
        if (shaders.mono_direct == null and shaders.mono_pipe == null and
            shaders.ir_direct == null and shaders.ir_pipe == null and
            shaders.rgb_pipe == null and shaders.multifield_pipe == null)
        {
            return error.InvalidShaderPipe;
        }
        if ((shaders.mono_direct != null and shaders.mono_pipe != null) or
            (shaders.ir_direct != null and shaders.ir_pipe != null))
        {
            return error.DuplicateShaderFormat;
        }
        if (shaders.mono_direct) |shader| {
            try checkShaderMonoMetadata(shader, mesh.coords.mat.rows_num, &mesh.connect);
        }
        if (shaders.mono_pipe) |pipe| {
            try checkPipeMetadata(pipe, mesh.coords.mat.rows_num, &mesh.connect, 1);
        }
        if (shaders.rgb_pipe) |pipe| {
            try checkPipeMetadata(pipe, mesh.coords.mat.rows_num, &mesh.connect, 3);
        }
        if (shaders.ir_direct) |shader| {
            try checkShaderMonoMetadata(shader, mesh.coords.mat.rows_num, &mesh.connect);
        }
        if (shaders.ir_pipe) |pipe| {
            try checkPipeMetadata(pipe, mesh.coords.mat.rows_num, &mesh.connect, 1);
        }
        if (shaders.multifield_pipe) |pipe| {
            const written = try checkPipeStageMetadata(
                pipe,
                mesh.coords.mat.rows_num,
                &mesh.connect,
            );
            var checked_channels: [(max_channels + 1)]bool = @splat(false);
            for (cam_inps) |camera| {
                if (camera.render_format != .multifield) {
                    continue;
                }
                const channels = camera.render_format.multifield;
                if (channels == 0 or channels > max_channels) {
                    return error.InvalidRenderFormatChannels;
                }
                if (checked_channels[channels]) {
                    continue;
                }
                try checkPipeResolverMetadata(pipe, written, channels);
                checked_channels[channels] = true;
            }
        }
    }
}

fn pipeSourceChannels(source: luca.PipeSourceInput) u8 {
    return switch (source) {
        .nodal => |src| src.field.getFieldsN(),
        .elem => |src| src.field.getFieldsN(),
        .tex_u8, .tex_u16, .tex_f => 1,
        .tex_rgb_u8, .tex_rgb_u16, .tex_rgb_f => 3,
        .tex_multi_u8 => |tex_in| @intCast(tex_in.tex.array.dims[0]),
        .tex_multi_u16 => |tex_in| @intCast(tex_in.tex.array.dims[0]),
        .tex_multi_f => |tex_in| @intCast(tex_in.tex.array.dims[0]),
        .func, .speckle => 1,
        .func_rgb => 3,
        .func_multi => |fm| @intCast(fm.channels.len),
    };
}

// --------------------------------------------------------------------------------------
// Camera & PSF Checks
// --------------------------------------------------------------------------------------

fn checkCameras(
    cam_inps: []const luca.CameraInput,
    config: rasterconfig.RasterConfig,
) InputValidationError!void {
    if (cam_inps.len == 0) {
        return error.NoCameras;
    }
    for (cam_inps) |cam_inp| {
        try checkCamInp(cam_inp);
        if ((config.save_strategy == .disk or config.save_strategy == .both) and
            cam_inp.output_files.len == 0)
        {
            return error.InvalidImageSaveOpts;
        }
        for (cam_inp.output_files, 0..) |opts, ii| {
            try checkScaling(opts.scaling);
            if (cam_inp.render_format == .rgb and opts.format == .tiff) {
                return error.InvalidImageSaveOpts;
            }
            switch (opts.format) {
                .bmp, .ppm, .tiff => if (opts.file_bits != 8 and opts.file_bits != 16) {
                    return error.InvalidImageSaveOpts;
                },
                .fimg => if (opts.file_bits != null) {
                    return error.InvalidImageSaveOpts;
                },
                .csv => if (opts.file_bits != null and
                    opts.file_bits != 8 and
                    opts.file_bits != 16)
                {
                    return error.InvalidImageSaveOpts;
                },
            }
            if (opts.file_bits) |file_bits| {
                const adc_bits = opts.adc_bits orelse file_bits;
                if (adc_bits == 0 or adc_bits > file_bits) {
                    return error.InvalidImageSaveOpts;
                }
            } else if (opts.adc_bits != null or opts.packing != .spread) {
                return error.InvalidImageSaveOpts;
            }
            for (cam_inp.output_files[0..ii]) |previous| {
                if (previous.format == opts.format) {
                    return error.InvalidImageSaveOpts;
                }
            }
        }
        try checkGlobalSubpxAlignment(config, cam_inp.sub_sample);
    }
}

fn checkCamInp(cam_inp: luca.CameraInput) InputValidationError!void {
    if (cam_inp.render_format == .multifield and
        (cam_inp.render_format.multifield == 0 or
            cam_inp.render_format.multifield > max_channels))
    {
        return error.InvalidRenderFormatChannels;
    }
    if (cam_inp.pixels_num[0] == 0 or cam_inp.pixels_num[1] == 0) {
        return error.InvalidCameraPixels;
    }
    if (!isFiniteSlice(&cam_inp.pixels_size) or
        cam_inp.pixels_size[0] <= 0.0 or
        cam_inp.pixels_size[1] <= 0.0)
    {
        return error.InvalidCameraPixelSize;
    }
    if (!std.math.isFinite(cam_inp.focal_length) or
        cam_inp.focal_length <= 0.0)
    {
        return error.InvalidCameraFocalLength;
    }
    if (cam_inp.sub_sample == 0) {
        return error.InvalidCameraSubSample;
    }
    if (!std.math.isFinite(cam_inp.background_value)) {
        return error.InvalidBackgroundValue;
    }
    if (!isFiniteVec3(cam_inp.pos_world) or
        !isFiniteVec3(cam_inp.roi_cent_world))
    {
        return error.InvalidCameraRoi;
    }

    const dx = cam_inp.pos_world.get(0) - cam_inp.roi_cent_world.get(0);
    const dy = cam_inp.pos_world.get(1) - cam_inp.roi_cent_world.get(1);
    const dz = cam_inp.pos_world.get(2) - cam_inp.roi_cent_world.get(2);
    const dist_sq = dx * dx + dy * dy + dz * dz;
    if (dist_sq < MIN_CAMERA_ROI_DIST * MIN_CAMERA_ROI_DIST) {
        return error.InvalidCameraRoi;
    }

    if (!isFiniteSlice(@as(*const [9]F, @ptrCast(&cam_inp.rot_world.matrix.mat)))) {
        return error.InvalidCameraRotation;
    }
    if (!isValidRotationMatrix(cam_inp.rot_world.matrix)) {
        return error.InvalidCameraRotation;
    }
    if (!isValidDistort(cam_inp.distort)) {
        return error.InvalidCameraDistort;
    }
    if (!isValidPsf(cam_inp.psf)) {
        return error.InvalidCameraPsf;
    }
}

fn isValidRotationMatrix(mat: anytype) bool {
    const r00 = mat.get(0, 0);
    const r01 = mat.get(0, 1);
    const r02 = mat.get(0, 2);
    const r10 = mat.get(1, 0);
    const r11 = mat.get(1, 1);
    const r12 = mat.get(1, 2);
    const r20 = mat.get(2, 0);
    const r21 = mat.get(2, 1);
    const r22 = mat.get(2, 2);

    const norm_row0 = r00 * r00 + r01 * r01 + r02 * r02;
    const norm_row1 = r10 * r10 + r11 * r11 + r12 * r12;
    const norm_row2 = r20 * r20 + r21 * r21 + r22 * r22;

    if (@abs(norm_row0 - 1.0) > ROTATION_UNIT_TOLERANCE or
        @abs(norm_row1 - 1.0) > ROTATION_UNIT_TOLERANCE or
        @abs(norm_row2 - 1.0) > ROTATION_UNIT_TOLERANCE)
    {
        return false;
    }

    const dot01 = r00 * r10 + r01 * r11 + r02 * r12;
    const dot02 = r00 * r20 + r01 * r21 + r02 * r22;
    const dot12 = r10 * r20 + r11 * r21 + r12 * r22;

    if (@abs(dot01) > ROTATION_ORTHO_TOLERANCE or
        @abs(dot02) > ROTATION_ORTHO_TOLERANCE or
        @abs(dot12) > ROTATION_ORTHO_TOLERANCE)
    {
        return false;
    }

    const det = r00 * (r11 * r22 - r12 * r21) -
        r01 * (r10 * r22 - r12 * r20) +
        r02 * (r10 * r21 - r11 * r20);

    if (@abs(det - 1.0) > ROTATION_DET_TOLERANCE) {
        return false;
    }

    return true;
}

fn checkGlobalSubpxAlignment(
    config: rasterconfig.RasterConfig,
    sub_samp: u32,
) InputValidationError!void {
    if (config.advanced.raster.buffer_mode == .tile_local) {
        return;
    }
    if (config.advanced.raster.global_subpx_tile_size_override) |tile_size| {
        if (@mod(tile_size, sub_samp) != 0) {
            return error.GlobalSubpxTileSizeNotAligned;
        }
    }
    if (config.advanced.raster.buffer_mode == .global_subpx_stripe) {
        if (config.advanced.raster.global_subpx_stripe_size_override) |stripe_size| {
            if (@mod(stripe_size, sub_samp) != 0) {
                return error.GlobalSubpxStripeSizeNotAligned;
            }
        }
    }
}

// --------------------------------------------------------------------------------------
// Shader & Texture Metadata Checks
// --------------------------------------------------------------------------------------

fn checkPipeMetadata(
    pipe: luca.ShaderPipeInput,
    coords_num: usize,
    connect: *const luca.Connect,
    channels: u8,
) InputValidationError!void {
    const written = try checkPipeStageMetadata(pipe, coords_num, connect);
    try checkPipeResolverMetadata(pipe, written, channels);
}

fn checkPipeStageMetadata(
    pipe: luca.ShaderPipeInput,
    coords_num: usize,
    connect: *const luca.Connect,
) InputValidationError!luca.shaderpipe.RegistersWritten {
    if (pipe.stages.len == 0 or pipe.stages.len > pipe_cfg.max_stages) {
        return error.InvalidShaderPipe;
    }
    var written: luca.shaderpipe.RegistersWritten = .{};
    for (pipe.stages) |stage| {
        switch (stage) {
            .shader => |src| {
                try checkPipeSourceMetadata(src.shader, coords_num, connect);
                const count = pipeSourceChannels(src.shader);
                for (0..count) |offset| {
                    var dest = src.register_dest;
                    const index = @as(usize, dest.index) + offset;
                    if (index >= pipe_cfg.max_registers) {
                        return error.InvalidShaderPipe;
                    }
                    dest.index = @intCast(index);
                    written.recordWrite(dest) catch return error.InvalidShaderPipe;
                }
            },
            .grey_to_emissivity => |map_cfg| {
                if (!written.isWritten(map_cfg.register_source) or
                    map_cfg.register_source.kind != .channel or
                    map_cfg.register_dest.kind != .parameter or
                    !std.math.isFinite(map_cfg.emissivity_at_black) or
                    !std.math.isFinite(map_cfg.emissivity_at_white) or
                    !std.math.isFinite(map_cfg.greylevel_at_black) or
                    !std.math.isFinite(map_cfg.greylevel_at_white) or
                    map_cfg.greylevel_at_white <= map_cfg.greylevel_at_black or
                    map_cfg.emissivity_at_black < 0 or
                    map_cfg.emissivity_at_black > 1 or
                    map_cfg.emissivity_at_white < 0 or
                    map_cfg.emissivity_at_white > 1)
                {
                    return error.InvalidShaderPipe;
                }
                written.recordWrite(map_cfg.register_dest) catch {
                    return error.InvalidShaderPipe;
                };
            },
            .clamp => |clamp_cfg| {
                if (!written.isWritten(clamp_cfg.register_source) or
                    !std.math.isFinite(clamp_cfg.lower) or
                    !std.math.isFinite(clamp_cfg.upper) or
                    clamp_cfg.lower > clamp_cfg.upper)
                {
                    return error.InvalidShaderPipe;
                }
                written.recordWrite(clamp_cfg.register_dest) catch {
                    return error.InvalidShaderPipe;
                };
            },
            .affine_map => |affine_cfg| {
                if (!written.isWritten(affine_cfg.register_source) or
                    !std.math.isFinite(affine_cfg.gain) or
                    !std.math.isFinite(affine_cfg.offset))
                {
                    return error.InvalidShaderPipe;
                }
                written.recordWrite(affine_cfg.register_dest) catch {
                    return error.InvalidShaderPipe;
                };
            },
            .lut_map => |lut_cfg| {
                if (!written.isWritten(lut_cfg.register_source)) {
                    return error.InvalidShaderPipe;
                }
                lut_cfg.lookup.validate() catch return error.InvalidShaderPipe;
                written.recordWrite(lut_cfg.register_dest) catch {
                    return error.InvalidShaderPipe;
                };
            },
            .blend => |blend_cfg| {
                if (!written.isWritten(blend_cfg.a) or
                    !written.isWritten(blend_cfg.b))
                {
                    return error.InvalidShaderPipe;
                }
                switch (blend_cfg.alpha) {
                    .fixed => |alpha| if (!std.math.isFinite(alpha)) {
                        return error.InvalidShaderPipe;
                    },
                    .register => |register_ref| if (!written.isWritten(register_ref)) {
                        return error.InvalidShaderPipe;
                    },
                }
                written.recordWrite(blend_cfg.register_dest) catch {
                    return error.InvalidShaderPipe;
                };
            },
            .normalise => |norm_cfg| {
                if (norm_cfg.components != 2 and norm_cfg.components != 3) {
                    return error.InvalidShaderPipe;
                }
                if (norm_cfg.register_source.kind == .constant or
                    norm_cfg.register_dest.kind == .constant)
                {
                    return error.InvalidShaderPipe;
                }
                for (0..norm_cfg.components) |offset| {
                    const src_idx = @as(usize, norm_cfg.register_source.index) + offset;
                    const dst_idx = @as(usize, norm_cfg.register_dest.index) + offset;
                    if (src_idx >= pipe_cfg.max_registers or
                        dst_idx >= pipe_cfg.max_registers)
                    {
                        return error.InvalidShaderPipe;
                    }
                    var src = norm_cfg.register_source;
                    src.index = @intCast(src_idx);
                    if (!written.isWritten(src)) {
                        return error.InvalidShaderPipe;
                    }
                }
                for (0..norm_cfg.components) |offset| {
                    var dest = norm_cfg.register_dest;
                    dest.index += @intCast(offset);
                    written.recordWrite(dest) catch return error.InvalidShaderPipe;
                }
            },
        }
    }
    return written;
}

fn checkPipeResolverMetadata(
    pipe: luca.ShaderPipeInput,
    written: luca.shaderpipe.RegistersWritten,
    channels: u8,
) InputValidationError!void {
    pipe.resolver.validate(written, pipe.constants, channels) catch {
        return error.InvalidShaderPipe;
    };
}

fn checkShaderMonoMetadata(
    shader: luca.ShaderMonoInput,
    coords_num: usize,
    connect: *const luca.Connect,
) InputValidationError!void {
    switch (shader) {
        .tex_u8 => |tex_shader| try checkTexShaderMetadata(
            tex_shader,
            1,
            coords_num,
            connect,
        ),
        .speckle => |speckle| try checkSpeckleMetadata(speckle, coords_num, connect),
        .tex_u16 => |tex_shader| try checkTexShaderMetadata(
            tex_shader,
            1,
            coords_num,
            connect,
        ),
        .tex_f => |tex_shader| try checkTexShaderMetadata(
            tex_shader,
            1,
            coords_num,
            connect,
        ),
        .nodal => |nodal_shader| {
            try checkNodalShaderMetadata(nodal_shader, coords_num);
            if (nodal_shader.field.getFieldsN() != 1) {
                return error.UnsuppedImageModeFieldCount;
            }
        },
        .elem => |elem_shader| {
            try checkElemShaderMetadata(elem_shader, connect.getElemsNum());
            if (elem_shader.field.getFieldsN() != 1) {
                return error.UnsuppedImageModeFieldCount;
            }
        },
        .func => |func_shader| try checkFuncShaderMetadata(
            func_shader,
            coords_num,
            connect,
        ),
    }
}

fn checkPipeSourceMetadata(
    source: luca.PipeSourceInput,
    coords_num: usize,
    connect: *const luca.Connect,
) InputValidationError!void {
    switch (source) {
        .tex_u8 => |tex_shader| try checkTexShaderMetadata(
            tex_shader,
            1,
            coords_num,
            connect,
        ),
        .speckle => |speckle| try checkSpeckleMetadata(speckle, coords_num, connect),
        .tex_u16 => |tex_shader| try checkTexShaderMetadata(
            tex_shader,
            1,
            coords_num,
            connect,
        ),
        .tex_f => |tex_shader| try checkTexShaderMetadata(
            tex_shader,
            1,
            coords_num,
            connect,
        ),
        .tex_rgb_u8 => |tex_shader| try checkTexShaderMetadata(
            tex_shader,
            3,
            coords_num,
            connect,
        ),
        .tex_rgb_u16 => |tex_shader| try checkTexShaderMetadata(
            tex_shader,
            3,
            coords_num,
            connect,
        ),
        .tex_rgb_f => |tex_shader| try checkTexShaderMetadata(
            tex_shader,
            3,
            coords_num,
            connect,
        ),
        .tex_multi_u8 => |tex_in| try checkTexMultiMetadata(tex_in, coords_num, connect),
        .tex_multi_u16 => |tex_in| try checkTexMultiMetadata(tex_in, coords_num, connect),
        .tex_multi_f => |tex_in| try checkTexMultiMetadata(tex_in, coords_num, connect),
        .nodal => |nodal_shader| try checkNodalShaderMetadata(nodal_shader, coords_num),
        .elem => |elem_shader| try checkElemShaderMetadata(
            elem_shader,
            connect.getElemsNum(),
        ),
        .func, .func_rgb => |func_shader| try checkFuncShaderMetadata(
            func_shader,
            coords_num,
            connect,
        ),
        .func_multi => |multi| try checkFuncMultiShaderMetadata(
            multi,
            coords_num,
            connect,
        ),
    }
}

fn checkSpeckleMetadata(
    speckle: luca.SpeckleInput,
    coords_num: usize,
    connect: *const luca.Connect,
) InputValidationError!void {
    try luca.uvtypes.validateLayout(speckle.uvs, connect, coords_num);
    if (speckle.bits) |bits| {
        switch (bits) {
            8, 10, 12, 14, 16 => {},
            else => return error.InvalidShaderBitDepth,
        }
    }
    try checkScaling(speckle.scaling);
    if (!std.math.isFinite(speckle.output_gain) or
        !std.math.isFinite(speckle.output_offset))
    {
        return error.InvalidSpeckleOutputTransform;
    }
    try speckle.params.validate();
}

fn checkTexShaderMetadata(
    tex_shader: anytype,
    expected_channels: usize,
    coords_num: usize,
    connect: *const luca.Connect,
) InputValidationError!void {
    try checkTexMetadata(tex_shader.tex, expected_channels);
    try luca.uvtypes.validateLayout(tex_shader.uvs, connect, coords_num);
    try checkSampCfg(tex_shader.samp_cfg);
    if (!std.math.isFinite(tex_shader.output_gain) or
        !std.math.isFinite(tex_shader.output_offset))
    {
        return error.InvalidShaderOutputMap;
    }
    try checkScaling(tex_shader.scaling);
}

fn checkNodalShaderMetadata(
    nodal_shader: luca.NodalInput,
    coords_num: usize,
) InputValidationError!void {
    const field_dims = nodal_shader.field.array.dims;
    if (field_dims.len != 3 or
        field_dims[0] == 0 or
        field_dims[1] != coords_num or
        field_dims[2] == 0 or
        field_dims[2] > buildconfig.config.max_nodal_fields)
    {
        return error.InvalidNodalFieldDimensions;
    }
    if (!std.math.isFinite(nodal_shader.output_gain) or
        !std.math.isFinite(nodal_shader.output_offset))
    {
        return error.InvalidShaderOutputMap;
    }
    try checkScaling(nodal_shader.scaling);
}

fn checkElemShaderMetadata(
    elem_shader: luca.ElemInput,
    elems_num: usize,
) InputValidationError!void {
    const field_dims = elem_shader.field.array.dims;
    if (field_dims.len != 3 or
        field_dims[0] == 0 or
        field_dims[1] != elems_num or
        field_dims[2] == 0 or
        field_dims[2] > buildconfig.config.max_nodal_fields)
    {
        return error.InvalidElemFieldDimensions;
    }
    if (!std.math.isFinite(elem_shader.output_gain) or
        !std.math.isFinite(elem_shader.output_offset))
    {
        return error.InvalidShaderOutputMap;
    }
    try checkScaling(elem_shader.scaling);
}

fn checkFuncShaderMetadata(
    func_shader: anytype,
    coords_num: usize,
    connect: *const luca.Connect,
) InputValidationError!void {
    const require_uvs = func_shader.coord_mode == .uv;
    try checkOptionalUvMetadata(func_shader.uvs, coords_num, connect, require_uvs);
    if (!std.math.isFinite(func_shader.output_gain) or
        !std.math.isFinite(func_shader.output_offset))
    {
        return error.InvalidShaderOutputMap;
    }
    try checkScaling(func_shader.scaling);
    try checkFuncParams(func_shader.builtin, func_shader.params);
}

fn checkFuncMultiShaderMetadata(
    multi: luca.FuncMultiInput,
    coords_num: usize,
    connect: *const luca.Connect,
) InputValidationError!void {
    if (multi.channels.len == 0 or multi.channels.len > max_channels) {
        return error.UnsuppedImageModeFieldCount;
    }
    try checkOptionalUvMetadata(
        multi.uvs,
        coords_num,
        connect,
        multi.coord_mode == .uv,
    );
    for (multi.channels) |ch| {
        if (!std.math.isFinite(ch.output_gain) or
            !std.math.isFinite(ch.output_offset))
        {
            return error.InvalidShaderOutputMap;
        }
        try checkScaling(ch.scaling);
        try checkFuncParams(ch.builtin, ch.params);
    }
}

fn checkTexMultiMetadata(
    tex_in: anytype,
    coords_num: usize,
    connect: *const luca.Connect,
) InputValidationError!void {
    try luca.validatearrays.checkTexMultiLayout(tex_in.tex);
    try luca.uvtypes.validateLayout(tex_in.uvs, connect, coords_num);
    try checkSampCfg(tex_in.samp_cfg);
    if (!std.math.isFinite(tex_in.output_gain) or
        !std.math.isFinite(tex_in.output_offset))
    {
        return error.InvalidShaderOutputMap;
    }
    try checkScaling(tex_in.scaling);
}

fn checkTexMetadata(tex: anytype, expected_channels: usize) InputValidationError!void {
    const dims = tex.array.dims;
    if (dims.len != 3 or
        dims[0] != expected_channels or
        dims[1] == 0 or
        dims[2] == 0 or
        tex.rows_num != dims[1] or
        tex.cols_num != dims[2])
    {
        return error.InvalidTextureDimensions;
    }
}

fn checkOptionalUvMetadata(
    uvs_opt: ?luca.UVInput,
    coords_num: usize,
    connect: *const luca.Connect,
    required: bool,
) InputValidationError!void {
    if (uvs_opt) |uvs| {
        try luca.uvtypes.validateLayout(uvs, connect, coords_num);
    } else if (required) {
        return error.MissingUvs;
    }
}

fn checkSampCfg(samp_cfg: luca.TexSampConfig) InputValidationError!void {
    if (!samp_cfg.isValid()) {
        return error.InvalidTexSampleConfig;
    }
}

fn checkScaling(scaling: luca.ScaleStrategy) InputValidationError!void {
    switch (scaling) {
        .none, .auto => {},
        .fixed => |bounds| {
            if (!isFiniteSlice(&bounds) or bounds[0] > bounds[1]) {
                return error.InvalidScalingBounds;
            }
        },
        .frac => |bounds| {
            if (!isFiniteSlice(&bounds) or
                bounds[0] < 0.0 or
                bounds[1] > 1.0 or
                bounds[0] > bounds[1])
            {
                return error.InvalidScalingBounds;
            }
        },
    }
}

fn checkFuncParams(
    builtin: luca.FuncShaderBuiltin,
    params: luca.FuncShaderParams,
) InputValidationError!void {
    if (!isFiniteSlice(&params.coord_scale) or
        params.coord_scale[0] == 0.0 or
        params.coord_scale[1] == 0.0 or
        !isFiniteSlice(&params.coord_offset))
    {
        return error.InvalidFuncShaderParams;
    }

    if (std.meta.activeTag(params.settings) != builtin) {
        return error.InvalidFuncShaderParams;
    }

    switch (params.settings) {
        .constant => |const_cfg| {
            if (!std.math.isFinite(const_cfg.value) or
                !isFiniteSlice(&const_cfg.value_rgb))
            {
                return error.InvalidFuncShaderParams;
            }
        },
        .linear => |lin| {
            if (!isFiniteSlice(&lin.coeffs) or !isFinite2D(3, 3, &lin.coeffs_rgb)) {
                return error.InvalidFuncShaderParams;
            }
        },
        .quadratic => |quad| {
            if (!isFiniteSlice(&quad.coeffs) or !isFinite2D(3, 6, &quad.coeffs_rgb)) {
                return error.InvalidFuncShaderParams;
            }
        },
        .sinusoidal, .sinusoidal_approx => |sin_cfg| {
            if (!isFiniteSlice(&sin_cfg.wave_num_scalar) or
                !isFiniteSlice(&sin_cfg.wave_num_rgb) or
                !isFiniteSlice(&sin_cfg.amplitudes) or
                !isFiniteSlice(&sin_cfg.amplitudes_rgb) or
                !std.math.isFinite(sin_cfg.bias) or
                !isFiniteSlice(&sin_cfg.bias_rgb))
            {
                return error.InvalidFuncShaderParams;
            }
        },
        .checker => |chk| {
            if (!isFiniteSlice(&chk.levels) or !isFinite2D(2, 3, &chk.levels_rgb)) {
                return error.InvalidFuncShaderParams;
            }
        },
        .checker_smooth => |chk| {
            if (!std.math.isFinite(chk.frequency) or chk.frequency <= 0.0) {
                return error.InvalidFuncShaderParams;
            }
        },
        .lambertian_normal_z => |lam| {
            if (!isFiniteSlice(&lam.coeffs) or !isFinite2D(3, 2, &lam.coeffs_rgb)) {
                return error.InvalidFuncShaderParams;
            }
        },
        .eggbox => |egg| {
            if (!std.math.isFinite(egg.mean) or
                !std.math.isFinite(egg.contrast) or
                !isFiniteSlice(&egg.pitch) or
                egg.pitch[0] == 0.0 or
                egg.pitch[1] == 0.0 or
                !isFiniteSlice(&egg.phase))
            {
                return error.InvalidFuncShaderParams;
            }
        },
    }
}

// --------------------------------------------------------------------------------------
// Output & Save Checks
// --------------------------------------------------------------------------------------

fn calcAllFramesImgDims(
    cam_inps: []const luca.CameraInput,
    num_time: usize,
    out_num_fields: u8,
) [5]usize {
    std.debug.assert(cam_inps.len > 0);

    var max_pix_num = cam_inps[0].pixels_num;
    for (cam_inps[1..]) |cam_inp| {
        max_pix_num[0] = @max(max_pix_num[0], cam_inp.pixels_num[0]);
        max_pix_num[1] = @max(max_pix_num[1], cam_inp.pixels_num[1]);
    }

    return .{
        cam_inps.len,
        num_time,
        @as(usize, out_num_fields),
        max_pix_num[1],
        max_pix_num[0],
    };
}

fn validOutBuffErr(
    config: rasterconfig.RasterConfig,
    imgs_arr: ?*const lm.NDArray(F),
    require_out_buff: bool,
    exp_dims: [5]usize,
) InputValidationError!void {
    if (config.save_strategy == .memory or config.save_strategy == .both) {
        if (imgs_arr) |imgs_arr_req| {
            try validAllFramesBuff(imgs_arr_req, exp_dims);
        } else if (require_out_buff) {
            return error.InvalidOutputBuff;
        }
    } else if (imgs_arr != null) {
        return error.InvalidOutputBuff;
    }
}

fn validAllFramesBuff(
    imgs_arr: *const lm.NDArray(F),
    exp_dims: [5]usize,
) InputValidationError!void {
    luca.imageops.validateImageBatchArray(imgs_arr, exp_dims) catch {
        return error.InvalidOutputBuff;
    };
}

// --------------------------------------------------------------------------------------
// Low-Level Distortion & PSF Validators
// --------------------------------------------------------------------------------------

fn isValidPolyMap(map: luca.PolyMap) bool {
    map.validate() catch return false;
    return true;
}

fn isValidDistort(distort: luca.DistortParams) bool {
    return switch (distort) {
        .none => true,
        .brown_con => |bc| isFiniteSlice(&[_]F{
            bc.k1,
            bc.k2,
            bc.k3,
            bc.p1,
            bc.p2,
        }),
        .brown_con_ext => |bc| isFiniteSlice(&[_]F{
            bc.k1,
            bc.k2,
            bc.k3,
            bc.k4,
            bc.k5,
            bc.k6,
            bc.p1,
            bc.p2,
            bc.s1,
            bc.s2,
            bc.s3,
            bc.s4,
            bc.tau_x,
            bc.tau_y,
        }),
        .poly => |poly| isValidPolyMap(poly),
        .brown_con_poly => |chain| isFiniteSlice(&[_]F{
            chain.brown_con.k1,
            chain.brown_con.k2,
            chain.brown_con.k3,
            chain.brown_con.p1,
            chain.brown_con.p2,
        }) and isValidPolyMap(chain.poly),
        .brown_con_ext_poly => |chain| isFiniteSlice(&[_]F{
            chain.brown_con_ext.k1,
            chain.brown_con_ext.k2,
            chain.brown_con_ext.k3,
            chain.brown_con_ext.k4,
            chain.brown_con_ext.k5,
            chain.brown_con_ext.k6,
            chain.brown_con_ext.p1,
            chain.brown_con_ext.p2,
            chain.brown_con_ext.s1,
            chain.brown_con_ext.s2,
            chain.brown_con_ext.s3,
            chain.brown_con_ext.s4,
            chain.brown_con_ext.tau_x,
            chain.brown_con_ext.tau_y,
        }) and isValidPolyMap(chain.poly),
    };
}

fn isValidPsf(psf: luca.PointSpreadFunc) bool {
    return switch (psf) {
        .pixel_box => |box| std.math.isFinite(box.supp_rad_px) and
            box.supp_rad_px >= 0.0,
        .gaussian => |gauss| isFiniteSlice(&[_]F{
            gauss.sigma_px,
            gauss.supp_rad_px,
        }) and
            gauss.sigma_px > 0.0 and
            gauss.supp_rad_px >= 0.0,
        .anisotropic_gaussian => |gauss| isFiniteSlice(&[_]F{
            gauss.sigma_x_px,
            gauss.sigma_y_px,
            gauss.theta_rad,
            gauss.supp_rad_px,
        }) and
            gauss.sigma_x_px > 0.0 and
            gauss.sigma_y_px > 0.0 and
            gauss.supp_rad_px >= 0.0,
    };
}

// --------------------------------------------------------------------------------------
// Generic Low-Level Helpers
// --------------------------------------------------------------------------------------

fn isFiniteSlice(vals: []const F) bool {
    for (vals) |value| {
        if (!std.math.isFinite(value)) {
            return false;
        }
    }
    return true;
}

fn isFinite2D(comptime N1: usize, comptime N2: usize, arr: *const [N1][N2]F) bool {
    for (arr) |*row| {
        if (!isFiniteSlice(row)) {
            return false;
        }
    }
    return true;
}

fn isFiniteVec3(vec_val: anytype) bool {
    return isFiniteSlice(&vec_val.vec);
}
