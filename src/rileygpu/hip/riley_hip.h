// --------------------------------------------------------------------------------------
// Riley GPU: HIP C ABI Header
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_HIP_H
#define RILEY_HIP_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Status codes
#define RILEY_HIP_OK 0
#define RILEY_HIP_ERR_RUNTIME 1
#define RILEY_HIP_ERR_INVALID_ARG 2
#define RILEY_HIP_ERR_UNSUPPORTED 3
#define RILEY_HIP_ERR_OOM 4

// MeshType enum values matching luca.MeshType
#define RILEY_HIP_MESH_TRI3 0
#define RILEY_HIP_MESH_TRI3OPT 1
#define RILEY_HIP_MESH_TRI6 2
#define RILEY_HIP_MESH_QUAD4 4
#define RILEY_HIP_MESH_QUAD8 5
#define RILEY_HIP_MESH_QUAD9 6

// Shader kind tags
#define RILEY_HIP_SHADER_CONSTANT 0
#define RILEY_HIP_SHADER_NODAL 1
#define RILEY_HIP_SHADER_ELEM 2
#define RILEY_HIP_SHADER_LINEAR 3
#define RILEY_HIP_SHADER_CHECKER 4
#define RILEY_HIP_SHADER_EGBOX 5
#define RILEY_HIP_SHADER_LAMBERTIAN 6
#define RILEY_HIP_SHADER_TEXTURE 7
#define RILEY_HIP_SHADER_CHECKER_RGB 8
#define RILEY_HIP_SHADER_QUADRATIC 9
#define RILEY_HIP_SHADER_SINUSOIDAL 10
#define RILEY_HIP_SHADER_CHECKER_SMOOTH 11
#define RILEY_HIP_SHADER_SPECKLE 12

// UV layout tags
#define RILEY_HIP_UV_PER_NODE 0
#define RILEY_HIP_UV_PER_ELEM_NODE 1

// Texture storage dtype tags
#define RILEY_HIP_TEX_DTYPE_FLOAT 0
#define RILEY_HIP_TEX_DTYPE_U8 1
#define RILEY_HIP_TEX_DTYPE_U16 2

// Texture sampler base tags (+ RILEY_HIP_TEX_LUT_LERP_BIT for LUT lerp)
#define RILEY_HIP_TEX_SAMP_NEAREST 0
#define RILEY_HIP_TEX_SAMP_LINEAR 1
#define RILEY_HIP_TEX_SAMP_CATMULL_ROM 2
#define RILEY_HIP_TEX_SAMP_MITCHELL_NETRAVALI 3
#define RILEY_HIP_TEX_SAMP_CUBIC_BSPLINE 4
#define RILEY_HIP_TEX_SAMP_LANCZOS2 5
#define RILEY_HIP_TEX_SAMP_LANCZOS3 6
#define RILEY_HIP_TEX_SAMP_QUINTIC_BSPLINE 7
#define RILEY_HIP_TEX_LUT_LERP_BIT 16

// Normal layout tags
#define RILEY_HIP_NORMAL_NONE 0
#define RILEY_HIP_NORMAL_PER_ELEM_NODE 1
#define RILEY_HIP_NORMAL_PER_NODE 2
#define RILEY_HIP_NORMAL_EXACT 3
#define RILEY_HIP_NORMAL_AVG 4
#define RILEY_HIP_NORMAL_ANGLE_AVG 5

// Function coordinate mode tags
#define RILEY_HIP_COORD_UV 0
#define RILEY_HIP_COORD_PARA 1
#define RILEY_HIP_COORD_WORLD_REF 2
#define RILEY_HIP_COORD_WORLD_DEF 3

// Solver mode tags matching rasterconfig.SolverMode
#define RILEY_HIP_SOLVER_SINGLEROOT 0
#define RILEY_HIP_SOLVER_MULTIROOT_FAST 1
#define RILEY_HIP_SOLVER_MULTIROOT_ROBUST 2

// Single-root adaptive hull mode tags
#define RILEY_HIP_HULL_OFF 0
#define RILEY_HIP_HULL_BINNING_ONLY 1
#define RILEY_HIP_HULL_BIN_AND_PRE_NEWTON 2

// Single-root adaptive hull fallback tags
#define RILEY_HIP_HULL_FALLBACK_NONE 0
#define RILEY_HIP_HULL_FALLBACK_CONVEX 1

// Edge function evaluation mode tags
#define RILEY_HIP_EDGE_ON_THE_FLY 0
#define RILEY_HIP_EDGE_PRE_CALC 1

// Single-root Newton seed mode tags
#define RILEY_HIP_SEED_CENTROID 0
#define RILEY_HIP_SEED_HULL 1

// Multi-root patch certificate tags
#define RILEY_HIP_PATCH_CERT_BERNSTEIN 0
#define RILEY_HIP_PATCH_CERT_SOLZHU 1

// Subpixel buffer mode tags matching rasterconfig.BufferMode
#define RILEY_HIP_BUFFER_TILE_LOCAL 0
#define RILEY_HIP_BUFFER_GLOBAL_SUBPX_FULL 1
#define RILEY_HIP_BUFFER_GLOBAL_SUBPX_STRIPE 2

// Distortion model tags
#define RILEY_HIP_DISTORT_NONE 0
#define RILEY_HIP_DISTORT_BROWN_CON 1
#define RILEY_HIP_DISTORT_BROWN_CON_EXT 2
#define RILEY_HIP_DISTORT_POLY 3
#define RILEY_HIP_DISTORT_BROWN_CON_POLY 4
#define RILEY_HIP_DISTORT_BROWN_CON_EXT_POLY 5
#define RILEY_HIP_POLY_MAX_COEFFS 72

// PSF mode tags matching luca.PreparedPSFMode
#define RILEY_HIP_PSF_NONE 0
#define RILEY_HIP_PSF_SEPARABLE 1
#define RILEY_HIP_PSF_NONSEPARABLE 2

// ShaderPipe register bank tags matching luca.RegisterKind
#define RILEY_HIP_REG_CHANNEL 0
#define RILEY_HIP_REG_FIELD 1
#define RILEY_HIP_REG_PARAMETER 2
#define RILEY_HIP_REG_CONSTANT 3

// ShaderPipe stage tags
#define RILEY_HIP_STAGE_SHADER 0
#define RILEY_HIP_STAGE_GREY_TO_EMISSIVITY 1
#define RILEY_HIP_STAGE_CLAMP 2
#define RILEY_HIP_STAGE_AFFINE_MAP 3
#define RILEY_HIP_STAGE_LUT_MAP 4
#define RILEY_HIP_STAGE_BLEND 5
#define RILEY_HIP_STAGE_NORMALISE 6

// ShaderPipe resolver tags
#define RILEY_HIP_RESOLVER_IDENTITY 0
#define RILEY_HIP_RESOLVER_SUM 1
#define RILEY_HIP_RESOLVER_MODULATE 2
#define RILEY_HIP_RESOLVER_WEIGHTED_SUM 3
#define RILEY_HIP_RESOLVER_GREYBODY_BOLOMETRIC 4
#define RILEY_HIP_RESOLVER_GREYBODY_BAND 5
#define RILEY_HIP_RESOLVER_GREYBODY_BAND_APPARENT_C 6
#define RILEY_HIP_RESOLVER_EXPRESSION 7

// ShaderPipe resolver expression op tags
#define RILEY_HIP_OP_LOAD 0
#define RILEY_HIP_OP_ADD 1
#define RILEY_HIP_OP_SUBTRACT 2
#define RILEY_HIP_OP_MULTIPLY 3
#define RILEY_HIP_OP_DIVIDE 4
#define RILEY_HIP_OP_POWER4 5
#define RILEY_HIP_OP_CLAMP01 6
#define RILEY_HIP_OP_CLAMP 7
#define RILEY_HIP_OP_LUT 8
#define RILEY_HIP_OP_STORE 9

#define RILEY_HIP_PIPE_MAX_REGS 16
#define RILEY_HIP_PIPE_MAX_STACK 16

typedef struct RileyHipCameraF64 {
    uint32_t pixels_num_x;
    uint32_t pixels_num_y;
    uint32_t sub_sample;
    uint32_t tile_size;
    uint32_t gpu_cu_count;
    uint32_t solver_mode;
    uint32_t hull_mode;
    uint32_t hull_fallback;
    uint32_t oneroot_edge_fun_mode;
    uint32_t oneroot_seed_mode;
    uint32_t multiroot_patch_cert;
    uint32_t multiroot_edge_fun_mode;
    uint32_t buffer_mode;
    uint32_t stripe_size_override;
    uint32_t stripe_size_min;
    uint32_t stripe_size_max;
    uint32_t has_ideal_sensor_bounds;
    uint32_t out_channels;
    uint32_t distort_type;
    uint32_t distort_has_tilt;
    uint32_t distort_poly_degree;
    uint32_t distort_poly_mode;
    uint32_t psf_mode;
    uint32_t psf_halo_px;
    uint32_t psf_radius_x_subpx;
    uint32_t psf_radius_y_subpx;
    uint32_t psf_weights_x_len;
    uint32_t psf_weights_y_len;
    uint32_t psf_weights_2d_len;
    const double *psf_weights_x;
    const double *psf_weights_y;
    const double *psf_weights_2d;
    double focal_px_x;
    double focal_px_y;
    double image_dist;
    double image_dims_x;
    double image_dims_y;
    double principal_point_x;
    double principal_point_y;
    double background_value;
    double distort_edge_spacing_px;
    double nodal_bbox_padding_fraction;
    double ideal_sensor_x_min;
    double ideal_sensor_x_max;
    double ideal_sensor_y_min;
    double ideal_sensor_y_max;
    double world_to_cam_mat[16];
    double distort_k[6];
    double distort_p[2];
    double distort_s[4];
    double distort_tilt_ford[9];
    double distort_tilt_inv[9];
    double distort_poly_coeffs[RILEY_HIP_POLY_MAX_COEFFS];
} RileyHipCameraF64;

typedef struct RileyHipCameraF32 {
    uint32_t pixels_num_x;
    uint32_t pixels_num_y;
    uint32_t sub_sample;
    uint32_t tile_size;
    uint32_t gpu_cu_count;
    uint32_t solver_mode;
    uint32_t hull_mode;
    uint32_t hull_fallback;
    uint32_t oneroot_edge_fun_mode;
    uint32_t oneroot_seed_mode;
    uint32_t multiroot_patch_cert;
    uint32_t multiroot_edge_fun_mode;
    uint32_t buffer_mode;
    uint32_t stripe_size_override;
    uint32_t stripe_size_min;
    uint32_t stripe_size_max;
    uint32_t has_ideal_sensor_bounds;
    uint32_t out_channels;
    uint32_t distort_type;
    uint32_t distort_has_tilt;
    uint32_t distort_poly_degree;
    uint32_t distort_poly_mode;
    uint32_t psf_mode;
    uint32_t psf_halo_px;
    uint32_t psf_radius_x_subpx;
    uint32_t psf_radius_y_subpx;
    uint32_t psf_weights_x_len;
    uint32_t psf_weights_y_len;
    uint32_t psf_weights_2d_len;
    const float *psf_weights_x;
    const float *psf_weights_y;
    const float *psf_weights_2d;
    float focal_px_x;
    float focal_px_y;
    float image_dist;
    float image_dims_x;
    float image_dims_y;
    float principal_point_x;
    float principal_point_y;
    float background_value;
    float distort_edge_spacing_px;
    float nodal_bbox_padding_fraction;
    float ideal_sensor_x_min;
    float ideal_sensor_x_max;
    float ideal_sensor_y_min;
    float ideal_sensor_y_max;
    float world_to_cam_mat[16];
    float distort_k[6];
    float distort_p[2];
    float distort_s[4];
    float distort_tilt_ford[9];
    float distort_tilt_inv[9];
    float distort_poly_coeffs[RILEY_HIP_POLY_MAX_COEFFS];
} RileyHipCameraF32;

typedef struct RileyHipShaderSourceF64 {
    uint32_t shader_kind;
    uint32_t coord_mode;
    uint32_t shader_channels;
    uint32_t uv_mode;
    uint32_t tex_rows;
    uint32_t tex_cols;
    uint32_t tex_chans;
    uint32_t tex_samp;
    uint32_t tex_dtype;
    const double *shader_field;
    const double *uv_coords;
    const void *tex_data;
    double shader_const_val;
    double shader_linear_coeffs[3];
    double shader_extra_params[18];
    double shader_coord_scale[2];
    double shader_coord_offset[2];
    double shader_scale_mul;
    double shader_scale_add;
    double shader_output_gain;
    double shader_output_offset;
} RileyHipShaderSourceF64;

typedef struct RileyHipShaderSourceF32 {
    uint32_t shader_kind;
    uint32_t coord_mode;
    uint32_t shader_channels;
    uint32_t uv_mode;
    uint32_t tex_rows;
    uint32_t tex_cols;
    uint32_t tex_chans;
    uint32_t tex_samp;
    uint32_t tex_dtype;
    const float *shader_field;
    const float *uv_coords;
    const void *tex_data;
    float shader_const_val;
    float shader_linear_coeffs[3];
    float shader_extra_params[18];
    float shader_coord_scale[2];
    float shader_coord_offset[2];
    float shader_scale_mul;
    float shader_scale_add;
    float shader_output_gain;
    float shader_output_offset;
} RileyHipShaderSourceF32;

typedef struct RileyHipPipeStageF64 {
    uint32_t stage_kind;
    uint32_t src_reg_kind;
    uint32_t src_reg_idx;
    uint32_t src2_reg_kind;
    uint32_t src2_reg_idx;
    uint32_t alpha_reg_kind;
    uint32_t alpha_reg_idx;
    uint32_t dst_reg_kind;
    uint32_t dst_reg_idx;
    uint32_t source_idx;
    uint32_t lut_idx;
    uint32_t flags;
    double p0;
    double p1;
    double p2;
    double p3;
} RileyHipPipeStageF64;

typedef struct RileyHipPipeStageF32 {
    uint32_t stage_kind;
    uint32_t src_reg_kind;
    uint32_t src_reg_idx;
    uint32_t src2_reg_kind;
    uint32_t src2_reg_idx;
    uint32_t alpha_reg_kind;
    uint32_t alpha_reg_idx;
    uint32_t dst_reg_kind;
    uint32_t dst_reg_idx;
    uint32_t source_idx;
    uint32_t lut_idx;
    uint32_t flags;
    float p0;
    float p1;
    float p2;
    float p3;
} RileyHipPipeStageF32;

typedef struct RileyHipLutF64 {
    double first;
    double step;
    uint32_t len;
    const double *values;
} RileyHipLutF64;

typedef struct RileyHipLutF32 {
    float first;
    float step;
    uint32_t len;
    const float *values;
} RileyHipLutF32;

typedef struct RileyHipResolverOpF64 {
    uint32_t op_kind;
    uint32_t reg_kind;
    uint32_t reg_idx;
    double p0;
    double p1;
} RileyHipResolverOpF64;

typedef struct RileyHipResolverOpF32 {
    uint32_t op_kind;
    uint32_t reg_kind;
    uint32_t reg_idx;
    float p0;
    float p1;
} RileyHipResolverOpF32;

typedef struct RileyHipShaderPipeF64 {
    uint32_t stages_num;
    uint32_t sources_num;
    uint32_t luts_num;
    uint32_t constants_num;
    uint32_t resolver_kind;
    uint32_t res_regs_num;
    uint32_t res_aux_reg_kind;
    uint32_t res_aux_reg_idx;
    uint32_t res_lut_idx;
    uint32_t expr_ops_num;
    uint32_t expr_consts_num;
    uint32_t res_reg_kinds[RILEY_HIP_PIPE_MAX_REGS];
    uint32_t res_reg_idxs[RILEY_HIP_PIPE_MAX_REGS];
    double res_weights[RILEY_HIP_PIPE_MAX_REGS];
    double res_p0;
    double res_p1;
    const RileyHipPipeStageF64 *stages;
    const RileyHipShaderSourceF64 *sources;
    const RileyHipLutF64 *luts;
    const double *constants;
    const RileyHipResolverOpF64 *expr_ops;
    const double *expr_consts;
} RileyHipShaderPipeF64;

typedef struct RileyHipShaderPipeF32 {
    uint32_t stages_num;
    uint32_t sources_num;
    uint32_t luts_num;
    uint32_t constants_num;
    uint32_t resolver_kind;
    uint32_t res_regs_num;
    uint32_t res_aux_reg_kind;
    uint32_t res_aux_reg_idx;
    uint32_t res_lut_idx;
    uint32_t expr_ops_num;
    uint32_t expr_consts_num;
    uint32_t res_reg_kinds[RILEY_HIP_PIPE_MAX_REGS];
    uint32_t res_reg_idxs[RILEY_HIP_PIPE_MAX_REGS];
    float res_weights[RILEY_HIP_PIPE_MAX_REGS];
    float res_p0;
    float res_p1;
    const RileyHipPipeStageF32 *stages;
    const RileyHipShaderSourceF32 *sources;
    const RileyHipLutF32 *luts;
    const float *constants;
    const RileyHipResolverOpF32 *expr_ops;
    const float *expr_consts;
} RileyHipShaderPipeF32;

typedef struct RileyHipMeshF64 {
    uint32_t mesh_type;
    uint32_t nodes_num;
    uint32_t elems_num;
    uint32_t nodes_per_elem;
    uint32_t shader_kind;
    uint32_t coord_mode;
    uint32_t shader_channels;
    uint32_t normal_mode;
    uint32_t uv_mode;
    uint32_t tex_rows;
    uint32_t tex_cols;
    uint32_t tex_chans;
    uint32_t tex_samp;
    uint32_t tex_dtype;
    uint32_t normal_groups_num;
    const double *coords_xyz;
    const double *disp_frame_xyz;
    const uint32_t *connect;
    const uint32_t *normal_groups;
    const double *shader_field;
    const double *uv_coords;
    const double *normals_xyz;
    const void *tex_data;
    double shader_const_val;
    double shader_linear_coeffs[3];
    double shader_extra_params[18];
    double shader_coord_scale[2];
    double shader_coord_offset[2];
    double shader_scale_mul;
    double shader_scale_add;
    double shader_output_gain;
    double shader_output_offset;
    const RileyHipShaderPipeF64 *shader_pipe;
} RileyHipMeshF64;

typedef struct RileyHipMeshF32 {
    uint32_t mesh_type;
    uint32_t nodes_num;
    uint32_t elems_num;
    uint32_t nodes_per_elem;
    uint32_t shader_kind;
    uint32_t coord_mode;
    uint32_t shader_channels;
    uint32_t normal_mode;
    uint32_t uv_mode;
    uint32_t tex_rows;
    uint32_t tex_cols;
    uint32_t tex_chans;
    uint32_t tex_samp;
    uint32_t tex_dtype;
    uint32_t normal_groups_num;
    const float *coords_xyz;
    const float *disp_frame_xyz;
    const uint32_t *connect;
    const uint32_t *normal_groups;
    const float *shader_field;
    const float *uv_coords;
    const float *normals_xyz;
    const void *tex_data;
    float shader_const_val;
    float shader_linear_coeffs[3];
    float shader_extra_params[18];
    float shader_coord_scale[2];
    float shader_coord_offset[2];
    float shader_scale_mul;
    float shader_scale_add;
    float shader_output_gain;
    float shader_output_offset;
    const RileyHipShaderPipeF32 *shader_pipe;
} RileyHipMeshF32;

typedef struct RileyHipFrameTiming {
    double upload_ns;
    double geom_ns;
    double binning_ns;
    double raster_ns;
    double psf_ns;
    double download_ns;
} RileyHipFrameTiming;

typedef struct RileyHipSceneHandle RileyHipSceneHandle;

int riley_hip_smoke_add_f64(
    const double *lhs,
    const double *rhs,
    double *out,
    size_t count
);

int riley_hip_smoke_add_f32(
    const float *lhs,
    const float *rhs,
    float *out,
    size_t count
);

int riley_hip_raster_frame_f64(
    const RileyHipCameraF64 *camera,
    const RileyHipMeshF64 *meshes,
    size_t meshes_num,
    double *image_out
);

int riley_hip_raster_frame_f32(
    const RileyHipCameraF32 *camera,
    const RileyHipMeshF32 *meshes,
    size_t meshes_num,
    float *image_out
);

int riley_hip_scene_create_f64(
    const RileyHipMeshF64 *meshes,
    size_t meshes_num,
    RileyHipSceneHandle **out_handle,
    double *setup_h2d_ns_out
);

int riley_hip_scene_raster_frame_f64(
    RileyHipSceneHandle *handle,
    const RileyHipCameraF64 *camera,
    const uint32_t *active_mesh_indices,
    const RileyHipMeshF64 *meshes,
    size_t active_meshes_num,
    double *image_out,
    RileyHipFrameTiming *timing_out
);

void riley_hip_scene_destroy_f64(RileyHipSceneHandle *handle);

int riley_hip_scene_create_f32(
    const RileyHipMeshF32 *meshes,
    size_t meshes_num,
    RileyHipSceneHandle **out_handle,
    double *setup_h2d_ns_out
);

int riley_hip_scene_raster_frame_f32(
    RileyHipSceneHandle *handle,
    const RileyHipCameraF32 *camera,
    const uint32_t *active_mesh_indices,
    const RileyHipMeshF32 *meshes,
    size_t active_meshes_num,
    float *image_out,
    RileyHipFrameTiming *timing_out
);

void riley_hip_scene_destroy_f32(RileyHipSceneHandle *handle);

#ifdef __cplusplus
}
#endif

#endif // RILEY_HIP_H
