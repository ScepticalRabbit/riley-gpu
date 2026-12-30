// --------------------------------------------------------------------------------------
// Riley GPU: Shader Kernels (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_SHADERKERNELS_HIP_HPP
#define RILEY_SHADERKERNELS_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include "riley_hip.h"
#include "textureops_hip.hpp"

namespace riley_gpu {

template <typename T>
struct MeshDeviceView {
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
    const T *coords_ref_xyz;
    const T *coords_def_xyz;
    const T *coords_proj_xyz;
    const uint32_t *connect;
    const T *shader_field;
    const T *uv_coords;
    const T *normals_xyz;
    const T *tex_data;
    T shader_const_val;
    T shader_linear_coeffs[3];
    T shader_extra_params[6];
    T shader_coord_scale[2];
    T shader_coord_offset[2];
    T shader_scale_mul;
    T shader_scale_add;
    T shader_output_gain;
    T shader_output_offset;
};

template <typename T>
__device__ __forceinline__ void interp_nodal_vec2(
    const MeshDeviceView<T> &mesh,
    const uint32_t *elem_nodes,
    const bool is_tri3,
    const T weights[9],
    const T inv_z,
    const T *src_xy,
    const uint32_t stride,
    T &out_0,
    T &out_1
) {
    T a0 = static_cast<T>(0.0);
    T a1 = static_cast<T>(0.0);
    if (is_tri3) {
        for (uint32_t nn = 0; nn < 3; ++nn) {
            const uint32_t node_idx = elem_nodes[nn];
            const T node_z = mesh.coords_proj_xyz[static_cast<size_t>(node_idx) * 3 + 2];
            const T w_over_z = weights[nn] / node_z;
            a0 += w_over_z * src_xy[static_cast<size_t>(node_idx) * stride + 0];
            a1 += w_over_z * src_xy[static_cast<size_t>(node_idx) * stride + 1];
        }
        a0 /= inv_z;
        a1 /= inv_z;
    } else {
        for (uint32_t nn = 0; nn < mesh.nodes_per_elem; ++nn) {
            const uint32_t node_idx = elem_nodes[nn];
            a0 += weights[nn] * src_xy[static_cast<size_t>(node_idx) * stride + 0];
            a1 += weights[nn] * src_xy[static_cast<size_t>(node_idx) * stride + 1];
        }
    }
    out_0 = a0;
    out_1 = a1;
}

template <typename T>
__device__ __forceinline__ void shade_hit_fragment(
    const MeshDeviceView<T> &mesh,
    const uint32_t elem_idx,
    const uint32_t out_channels,
    const T weights[9],
    const T xi,
    const T eta,
    const T inv_z,
    T out_vals[8]
) {
    const uint32_t nodes_per_elem = mesh.nodes_per_elem;
    const uint32_t *elem_nodes = mesh.connect + static_cast<size_t>(elem_idx) * nodes_per_elem;
    const bool is_tri3 = (mesh.mesh_type == RILEY_HIP_MESH_TRI3 ||
                          mesh.mesh_type == RILEY_HIP_MESH_TRI3OPT);
    const uint32_t chans = (mesh.shader_channels > 0 && mesh.shader_channels <= 8)
        ? mesh.shader_channels
        : 1u;

    for (uint32_t ch = 0; ch < out_channels; ++ch) {
        out_vals[ch] = static_cast<T>(0.0);
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_CONSTANT) {
        const T val = mesh.shader_const_val * mesh.shader_output_gain + mesh.shader_output_offset;
        for (uint32_t ch = 0; ch < out_channels; ++ch) {
            out_vals[ch] = val;
        }
        return;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_ELEM) {
        for (uint32_t ch = 0; ch < out_channels && ch < chans; ++ch) {
            const T raw_val = mesh.shader_field[static_cast<size_t>(elem_idx) * chans + ch];
            const T scaled = raw_val * mesh.shader_scale_mul + mesh.shader_scale_add;
            out_vals[ch] = scaled * mesh.shader_output_gain + mesh.shader_output_offset;
        }
        return;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_NODAL) {
        for (uint32_t ch = 0; ch < out_channels && ch < chans; ++ch) {
            T accum = static_cast<T>(0.0);
            if (is_tri3) {
                for (uint32_t nn = 0; nn < 3; ++nn) {
                    const uint32_t node_idx = elem_nodes[nn];
                    const T node_z = mesh.coords_proj_xyz[static_cast<size_t>(node_idx) * 3 + 2];
                    const T f_val = mesh.shader_field[static_cast<size_t>(node_idx) * chans + ch];
                    accum += weights[nn] * (f_val / node_z);
                }
                accum /= inv_z;
            } else {
                for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
                    const uint32_t node_idx = elem_nodes[nn];
                    const T f_val = mesh.shader_field[static_cast<size_t>(node_idx) * chans + ch];
                    accum += weights[nn] * f_val;
                }
            }
            const T scaled = accum * mesh.shader_scale_mul + mesh.shader_scale_add;
            out_vals[ch] = scaled * mesh.shader_output_gain + mesh.shader_output_offset;
        }
        return;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_TEXTURE) {
        T u_val = xi;
        T v_val = eta;
        if (mesh.uv_coords != nullptr) {
            interp_nodal_vec2<T>(
                mesh, elem_nodes, is_tri3, weights, inv_z, mesh.uv_coords, 2u, u_val, v_val
            );
        }
        T sampled[8];
        luca_gpu::sample_texture_2d<T>(
            mesh.tex_data,
            mesh.tex_rows,
            mesh.tex_cols,
            mesh.tex_chans,
            mesh.tex_samp,
            u_val,
            v_val,
            sampled
        );
        for (uint32_t ch = 0; ch < out_channels && ch < mesh.tex_chans; ++ch) {
            const T scaled = sampled[ch] * mesh.shader_scale_mul + mesh.shader_scale_add;
            out_vals[ch] = scaled * mesh.shader_output_gain + mesh.shader_output_offset;
        }
        return;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_LAMBERTIAN) {
        T nz = static_cast<T>(1.0);
        if (mesh.normals_xyz != nullptr && mesh.normal_mode != RILEY_HIP_NORMAL_NONE) {
            nz = static_cast<T>(0.0);
            for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
                const size_t n_idx = (mesh.normal_mode == RILEY_HIP_NORMAL_PER_ELEM_NODE)
                    ? (static_cast<size_t>(elem_idx) * nodes_per_elem + nn)
                    : static_cast<size_t>(elem_nodes[nn]);
                nz += weights[nn] * mesh.normals_xyz[n_idx * 3 + 2];
            }
        }
        const T val = mesh.shader_linear_coeffs[0] + mesh.shader_linear_coeffs[1] * nz;
        const T out_v = val * mesh.shader_output_gain + mesh.shader_output_offset;
        for (uint32_t ch = 0; ch < out_channels; ++ch) {
            out_vals[ch] = out_v;
        }
        return;
    }

    // Coordinate-based function shaders: LINEAR, CHECKER, CHECKER_RGB, EGGBOX
    T coord_0 = xi;
    T coord_1 = eta;
    if (mesh.coord_mode == RILEY_HIP_COORD_UV && mesh.uv_coords != nullptr) {
        interp_nodal_vec2<T>(
            mesh, elem_nodes, is_tri3, weights, inv_z, mesh.uv_coords, 2u, coord_0, coord_1
        );
    } else if (mesh.coord_mode == RILEY_HIP_COORD_WORLD_REF ||
               mesh.coord_mode == RILEY_HIP_COORD_WORLD_DEF)
    {
        const T *src_xyz = (mesh.coord_mode == RILEY_HIP_COORD_WORLD_DEF &&
                            mesh.coords_def_xyz != nullptr)
            ? mesh.coords_def_xyz
            : mesh.coords_ref_xyz;
        interp_nodal_vec2<T>(
            mesh, elem_nodes, is_tri3, weights, inv_z, src_xyz, 3u, coord_0, coord_1
        );
    }

    const T scaled_0 = coord_0 * mesh.shader_coord_scale[0] + mesh.shader_coord_offset[0];
    const T scaled_1 = coord_1 * mesh.shader_coord_scale[1] + mesh.shader_coord_offset[1];

    if (mesh.shader_kind == RILEY_HIP_SHADER_CHECKER_RGB) {
        const int64_t cell_x = static_cast<int64_t>(floor(scaled_0));
        const int64_t cell_y = static_cast<int64_t>(floor(scaled_1));
        const bool even = (((cell_x + cell_y) & 1LL) == 0LL);
        for (uint32_t ch = 0; ch < out_channels && ch < 3u; ++ch) {
            const T lvl = even
                ? mesh.shader_extra_params[ch]
                : mesh.shader_extra_params[3 + ch];
            out_vals[ch] = lvl * mesh.shader_output_gain + mesh.shader_output_offset;
        }
        return;
    }

    T val = static_cast<T>(0.0);
    if (mesh.shader_kind == RILEY_HIP_SHADER_LINEAR) {
        val = mesh.shader_linear_coeffs[0] +
              mesh.shader_linear_coeffs[1] * scaled_0 +
              mesh.shader_linear_coeffs[2] * scaled_1;
    } else if (mesh.shader_kind == RILEY_HIP_SHADER_CHECKER) {
        const int64_t cell_x = static_cast<int64_t>(floor(scaled_0));
        const int64_t cell_y = static_cast<int64_t>(floor(scaled_1));
        val = (((cell_x + cell_y) & 1LL) == 0LL)
            ? mesh.shader_linear_coeffs[0]
            : mesh.shader_linear_coeffs[1];
    } else if (mesh.shader_kind == RILEY_HIP_SHADER_EGBOX) {
        constexpr T TWO_PI = static_cast<T>(6.283185307179586476925286766559);
        const T pitch_x = mesh.shader_extra_params[0];
        const T pitch_y = mesh.shader_extra_params[1];
        const T phase_x_off = mesh.shader_extra_params[2];
        const T phase_y_off = mesh.shader_extra_params[3];
        const T mean = mesh.shader_extra_params[4];
        const T contrast = mesh.shader_extra_params[5];
        const T phase_x = TWO_PI * (scaled_0 + phase_x_off) / pitch_x;
        const T phase_y = TWO_PI * (scaled_1 + phase_y_off) / pitch_y;
        val = mean +
              static_cast<T>(0.5) * contrast *
              (static_cast<T>(1.0) + cos(phase_x)) *
              (static_cast<T>(1.0) + cos(phase_y)) -
              contrast;
    }

    const T out_v = val * mesh.shader_output_gain + mesh.shader_output_offset;
    for (uint32_t ch = 0; ch < out_channels; ++ch) {
        out_vals[ch] = out_v;
    }
}

} // namespace riley_gpu

#endif // RILEY_SHADERKERNELS_HIP_HPP
