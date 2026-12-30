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

// Function coordinate mode tags
#define RILEY_HIP_COORD_UV 0
#define RILEY_HIP_COORD_PARA 1
#define RILEY_HIP_COORD_WORLD_REF 2
#define RILEY_HIP_COORD_WORLD_DEF 3

typedef struct RileyHipCameraF64 {
    uint32_t pixels_num_x;
    uint32_t pixels_num_y;
    uint32_t sub_sample;
    uint32_t tile_size;
    double image_dist;
    double image_dims_x;
    double image_dims_y;
    double principal_point_x;
    double principal_point_y;
    double background_value;
    double world_to_cam_mat[16];
} RileyHipCameraF64;

typedef struct RileyHipCameraF32 {
    uint32_t pixels_num_x;
    uint32_t pixels_num_y;
    uint32_t sub_sample;
    uint32_t tile_size;
    float image_dist;
    float image_dims_x;
    float image_dims_y;
    float principal_point_x;
    float principal_point_y;
    float background_value;
    float world_to_cam_mat[16];
} RileyHipCameraF32;

typedef struct RileyHipMeshF64 {
    uint32_t mesh_type;
    uint32_t nodes_num;
    uint32_t elems_num;
    uint32_t nodes_per_elem;
    uint32_t shader_kind;
    uint32_t coord_mode;
    const double *coords_xyz;
    const double *disp_frame_xyz;
    const uint32_t *connect;
    const double *shader_field;
    double shader_const_val;
    double shader_linear_coeffs[3];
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
    const float *coords_xyz;
    const float *disp_frame_xyz;
    const uint32_t *connect;
    const float *shader_field;
    float shader_const_val;
    float shader_linear_coeffs[3];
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
