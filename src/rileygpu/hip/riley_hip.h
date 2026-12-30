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

// Normal layout tags
#define RILEY_HIP_NORMAL_NONE 0
#define RILEY_HIP_NORMAL_PER_ELEM_NODE 1
#define RILEY_HIP_NORMAL_PER_NODE 2

// Function coordinate mode tags
#define RILEY_HIP_COORD_UV 0
#define RILEY_HIP_COORD_PARA 1
#define RILEY_HIP_COORD_WORLD_REF 2
#define RILEY_HIP_COORD_WORLD_DEF 3

// Solver mode tags matching rasterconfig.SolverMode
#define RILEY_HIP_SOLVER_SINGLEROOT 0
#define RILEY_HIP_SOLVER_MULTIROOT_FAST 1
#define RILEY_HIP_SOLVER_MULTIROOT_ROBUST 2

// Distortion model tags
#define RILEY_HIP_DISTORT_NONE 0
#define RILEY_HIP_DISTORT_BROWN_CON 1
#define RILEY_HIP_DISTORT_BROWN_CON_EXT 2
#define RILEY_HIP_DISTORT_POLY 3
#define RILEY_HIP_DISTORT_BROWN_CON_POLY 4
#define RILEY_HIP_DISTORT_BROWN_CON_EXT_POLY 5
#define RILEY_HIP_POLY_MAX_COEFFS 72

typedef struct RileyHipCameraF64 {
    uint32_t pixels_num_x;
    uint32_t pixels_num_y;
    uint32_t sub_sample;
    uint32_t tile_size;
    uint32_t solver_mode;
    uint32_t out_channels;
    uint32_t distort_type;
    uint32_t distort_has_tilt;
    uint32_t distort_poly_degree;
    uint32_t distort_poly_mode;
    double focal_px_x;
    double focal_px_y;
    double image_dist;
    double image_dims_x;
    double image_dims_y;
    double principal_point_x;
    double principal_point_y;
    double background_value;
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
    uint32_t solver_mode;
    uint32_t out_channels;
    uint32_t distort_type;
    uint32_t distort_has_tilt;
    uint32_t distort_poly_degree;
    uint32_t distort_poly_mode;
    float focal_px_x;
    float focal_px_y;
    float image_dist;
    float image_dims_x;
    float image_dims_y;
    float principal_point_x;
    float principal_point_y;
    float background_value;
    float world_to_cam_mat[16];
    float distort_k[6];
    float distort_p[2];
    float distort_s[4];
    float distort_tilt_ford[9];
    float distort_tilt_inv[9];
    float distort_poly_coeffs[RILEY_HIP_POLY_MAX_COEFFS];
} RileyHipCameraF32;

typedef struct RileyHipMeshF64 {
    uint32_t mesh_type;
    uint32_t nodes_num;
    uint32_t elems_num;
    uint32_t nodes_per_elem;
    uint32_t shader_kind;
    uint32_t coord_mode;
    uint32_t shader_channels;
    uint32_t normal_mode;
    uint32_t tex_rows;
    uint32_t tex_cols;
    uint32_t tex_chans;
    uint32_t tex_samp;
    const double *coords_xyz;
    const double *disp_frame_xyz;
    const uint32_t *connect;
    const double *shader_field;
    const double *uv_coords;
    const double *normals_xyz;
    const double *tex_data;
    double shader_const_val;
    double shader_linear_coeffs[3];
    double shader_extra_params[6];
    double shader_coord_scale[2];
    double shader_coord_offset[2];
    double shader_scale_mul;
    double shader_scale_add;
    double shader_output_gain;
    double shader_output_offset;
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
    uint32_t tex_rows;
    uint32_t tex_cols;
    uint32_t tex_chans;
    uint32_t tex_samp;
    const float *coords_xyz;
    const float *disp_frame_xyz;
    const uint32_t *connect;
    const float *shader_field;
    const float *uv_coords;
    const float *normals_xyz;
    const float *tex_data;
    float shader_const_val;
    float shader_linear_coeffs[3];
    float shader_extra_params[6];
    float shader_coord_scale[2];
    float shader_coord_offset[2];
    float shader_scale_mul;
    float shader_scale_add;
    float shader_output_gain;
    float shader_output_offset;
} RileyHipMeshF32;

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

#ifdef __cplusplus
}
#endif

#endif // RILEY_HIP_H
