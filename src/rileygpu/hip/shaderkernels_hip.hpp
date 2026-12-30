// --------------------------------------------------------------------------------------
// Riley GPU: Shader Kernels (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_SHADERKERNELS_HIP_HPP
#define RILEY_SHADERKERNELS_HIP_HPP

#include <hip/hip_runtime.h>
#include "riley_hip.h"

namespace riley_gpu {

template <typename T>
struct MeshDeviceView {
    uint32_t mesh_type;
    uint32_t nodes_num;
    uint32_t elems_num;
    uint32_t nodes_per_elem;
    uint32_t shader_kind;
    uint32_t coord_mode;
    const T *coords_ref_xyz;
    const T *coords_def_xyz;
    const T *coords_proj_xyz;
    const uint32_t *connect;
    const T *shader_field;
    T shader_const_val;
    T shader_linear_coeffs[3];
    T shader_coord_scale[2];
    T shader_coord_offset[2];
    T shader_scale_mul;
    T shader_scale_add;
    T shader_output_gain;
    T shader_output_offset;
};

template <typename T>
__device__ __forceinline__ T shade_hit_fragment(
    const MeshDeviceView<T> &mesh,
    const uint32_t elem_idx,
    const T weights[9],
    const T xi,
    const T eta,
    const T inv_z
) {
    const uint32_t nodes_per_elem = mesh.nodes_per_elem;
    const uint32_t *elem_nodes = mesh.connect + static_cast<size_t>(elem_idx) * nodes_per_elem;
    const bool is_tri3 = (mesh.mesh_type == RILEY_HIP_MESH_TRI3 ||
                          mesh.mesh_type == RILEY_HIP_MESH_TRI3OPT);

    if (mesh.shader_kind == RILEY_HIP_SHADER_CONSTANT) {
        return mesh.shader_const_val * mesh.shader_output_gain + mesh.shader_output_offset;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_ELEM) {
        const T raw_val = mesh.shader_field[elem_idx];
        const T scaled = raw_val * mesh.shader_scale_mul + mesh.shader_scale_add;
        return scaled * mesh.shader_output_gain + mesh.shader_output_offset;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_NODAL) {
        T accum = static_cast<T>(0.0);
        if (is_tri3) {
            // Perspective-correct interpolation for screen-space barycentric weights.
            for (uint32_t nn = 0; nn < 3; ++nn) {
                const uint32_t node_idx = elem_nodes[nn];
                const T node_z = mesh.coords_proj_xyz[static_cast<size_t>(node_idx) * 3 + 2];
                accum += weights[nn] * (mesh.shader_field[node_idx] / node_z);
            }
            accum /= inv_z;
        } else {
            for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
                const uint32_t node_idx = elem_nodes[nn];
                accum += weights[nn] * mesh.shader_field[node_idx];
            }
        }
        const T scaled = accum * mesh.shader_scale_mul + mesh.shader_scale_add;
        return scaled * mesh.shader_output_gain + mesh.shader_output_offset;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_LINEAR) {
        T coord_0 = xi;
        T coord_1 = eta;
        if (mesh.coord_mode == RILEY_HIP_COORD_WORLD_REF ||
            mesh.coord_mode == RILEY_HIP_COORD_WORLD_DEF)
        {
            const T *src_xyz = (mesh.coord_mode == RILEY_HIP_COORD_WORLD_DEF &&
                                mesh.coords_def_xyz != nullptr)
                ? mesh.coords_def_xyz
                : mesh.coords_ref_xyz;
            T wx = static_cast<T>(0.0);
            T wy = static_cast<T>(0.0);
            if (is_tri3) {
                for (uint32_t nn = 0; nn < 3; ++nn) {
                    const uint32_t node_idx = elem_nodes[nn];
                    const T node_z = mesh.coords_proj_xyz[static_cast<size_t>(node_idx) * 3 + 2];
                    const T w_over_z = weights[nn] / node_z;
                    wx += w_over_z * src_xyz[static_cast<size_t>(node_idx) * 3 + 0];
                    wy += w_over_z * src_xyz[static_cast<size_t>(node_idx) * 3 + 1];
                }
                wx /= inv_z;
                wy /= inv_z;
            } else {
                for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
                    const uint32_t node_idx = elem_nodes[nn];
                    wx += weights[nn] * src_xyz[static_cast<size_t>(node_idx) * 3 + 0];
                    wy += weights[nn] * src_xyz[static_cast<size_t>(node_idx) * 3 + 1];
                }
            }
            coord_0 = wx;
            coord_1 = wy;
        }
        const T scaled_0 = coord_0 * mesh.shader_coord_scale[0] + mesh.shader_coord_offset[0];
        const T scaled_1 = coord_1 * mesh.shader_coord_scale[1] + mesh.shader_coord_offset[1];
        const T val = mesh.shader_linear_coeffs[0] +
                      mesh.shader_linear_coeffs[1] * scaled_0 +
                      mesh.shader_linear_coeffs[2] * scaled_1;
        return val * mesh.shader_output_gain + mesh.shader_output_offset;
    }

    return static_cast<T>(0.0);
}

} // namespace riley_gpu

#endif // RILEY_SHADERKERNELS_HIP_HPP
