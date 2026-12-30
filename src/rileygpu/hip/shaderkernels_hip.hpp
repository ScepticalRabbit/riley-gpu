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
#include "speckleops_hip.hpp"
#include "shaderpipe_hip.hpp"
#include "hulladaptive_hip.hpp"
#include "hullmultiroot_hip.hpp"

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
    uint32_t uv_mode;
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
    T shader_extra_params[18];
    T shader_coord_scale[2];
    T shader_coord_offset[2];
    T shader_scale_mul;
    T shader_scale_add;
    T shader_output_gain;
    T shader_output_offset;
    const ShaderPipeDevice<T> *shader_pipe;
    const SingleRootHullDevice<T> *sr_hulls;
    const MultiRootLeavesDevice<T> *mr_leaves;
    const Tri3OptPrecalcDevice<T> *tri3opt_pre;
};

template <typename T>
__device__ __forceinline__ T cubic_smooth_step(const T val) {
    const T clamped = lagomath_gpu::max_val(
        static_cast<T>(0.0),
        lagomath_gpu::min_val(static_cast<T>(1.0), val)
    );
    return clamped * clamped * (static_cast<T>(3.0) - static_cast<T>(2.0) * clamped);
}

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
__device__ __forceinline__ void interp_uv_coords(
    const MeshDeviceView<T> &mesh,
    const uint32_t elem_idx,
    const uint32_t *elem_nodes,
    const bool is_tri3,
    const T weights[9],
    const T inv_z,
    T &out_u,
    T &out_v
) {
    if (mesh.uv_mode == RILEY_HIP_UV_PER_ELEM_NODE) {
        const size_t elem_base = static_cast<size_t>(elem_idx) * mesh.nodes_per_elem;
        T a0 = static_cast<T>(0.0);
        T a1 = static_cast<T>(0.0);
        if (is_tri3) {
            for (uint32_t nn = 0; nn < 3; ++nn) {
                const uint32_t node_idx = elem_nodes[nn];
                const T node_z = mesh.coords_proj_xyz[static_cast<size_t>(node_idx) * 3 + 2];
                const T w_over_z = weights[nn] / node_z;
                a0 += w_over_z * mesh.uv_coords[(elem_base + nn) * 2 + 0];
                a1 += w_over_z * mesh.uv_coords[(elem_base + nn) * 2 + 1];
            }
            a0 /= inv_z;
            a1 /= inv_z;
        } else {
            for (uint32_t nn = 0; nn < mesh.nodes_per_elem; ++nn) {
                a0 += weights[nn] * mesh.uv_coords[(elem_base + nn) * 2 + 0];
                a1 += weights[nn] * mesh.uv_coords[(elem_base + nn) * 2 + 1];
            }
        }
        out_u = a0;
        out_v = a1;
    } else {
        interp_nodal_vec2<T>(
            mesh, elem_nodes, is_tri3, weights, inv_z, mesh.uv_coords, 2u, out_u, out_v
        );
    }
}

template <typename T>
__device__ __forceinline__ void eval_shader_source_direct(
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
    const bool is_rgb = (chans == 3u);

    for (uint32_t ch = 0; ch < out_channels; ++ch) {
        out_vals[ch] = static_cast<T>(0.0);
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_CONSTANT) {
        if (is_rgb) {
            for (uint32_t ch = 0; ch < out_channels && ch < 3u; ++ch) {
                out_vals[ch] = mesh.shader_extra_params[ch] * mesh.shader_output_gain +
                               mesh.shader_output_offset;
            }
        } else {
            const T val =
                mesh.shader_const_val * mesh.shader_output_gain + mesh.shader_output_offset;
            for (uint32_t ch = 0; ch < out_channels; ++ch) {
                out_vals[ch] = val;
            }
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
            interp_uv_coords<T>(mesh, elem_idx, elem_nodes, is_tri3, weights, inv_z, u_val, v_val);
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

    if (mesh.shader_kind == RILEY_HIP_SHADER_SPECKLE) {
        T u_val = xi;
        T v_val = eta;
        if (mesh.uv_coords != nullptr) {
            interp_uv_coords<T>(mesh, elem_idx, elem_nodes, is_tri3, weights, inv_z, u_val, v_val);
        }
        const T raw = luca_gpu::eval_speckle_2d<T>(u_val, v_val, mesh.shader_extra_params);
        const T out_v = raw * mesh.shader_output_gain + mesh.shader_output_offset;
        for (uint32_t ch = 0; ch < out_channels; ++ch) {
            out_vals[ch] = out_v;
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
        if (is_rgb) {
            for (uint32_t ch = 0; ch < out_channels && ch < 3u; ++ch) {
                const T val =
                    mesh.shader_extra_params[ch * 2 + 0] + mesh.shader_extra_params[ch * 2 + 1] * nz;
                out_vals[ch] = val * mesh.shader_output_gain + mesh.shader_output_offset;
            }
        } else {
            const T val = mesh.shader_linear_coeffs[0] + mesh.shader_linear_coeffs[1] * nz;
            const T out_v = val * mesh.shader_output_gain + mesh.shader_output_offset;
            for (uint32_t ch = 0; ch < out_channels; ++ch) {
                out_vals[ch] = out_v;
            }
        }
        return;
    }

    // Coordinate-based function shaders
    T coord_0 = xi;
    T coord_1 = eta;
    if (mesh.coord_mode == RILEY_HIP_COORD_UV && mesh.uv_coords != nullptr) {
        interp_uv_coords<T>(mesh, elem_idx, elem_nodes, is_tri3, weights, inv_z, coord_0, coord_1);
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
    constexpr T PI = static_cast<T>(3.1415926535897932384626433832795);
    constexpr T TWO_PI = static_cast<T>(6.283185307179586476925286766559);

    if (mesh.shader_kind == RILEY_HIP_SHADER_CHECKER_RGB ||
        (mesh.shader_kind == RILEY_HIP_SHADER_CHECKER && is_rgb))
    {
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

    if (mesh.shader_kind == RILEY_HIP_SHADER_LINEAR && is_rgb) {
        for (uint32_t ch = 0; ch < out_channels && ch < 3u; ++ch) {
            const T *c = mesh.shader_extra_params + ch * 3;
            const T v = c[0] + c[1] * scaled_0 + c[2] * scaled_1;
            out_vals[ch] = v * mesh.shader_output_gain + mesh.shader_output_offset;
        }
        return;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_QUADRATIC) {
        if (is_rgb) {
            for (uint32_t ch = 0; ch < out_channels && ch < 3u; ++ch) {
                const T *c = mesh.shader_extra_params + ch * 6;
                const T v = c[0] +
                            scaled_0 * (c[1] + c[3] * scaled_0) +
                            scaled_1 * (c[2] + c[4] * scaled_0 + c[5] * scaled_1);
                out_vals[ch] = v * mesh.shader_output_gain + mesh.shader_output_offset;
            }
        } else {
            const T *c = mesh.shader_extra_params;
            const T v = c[0] +
                        scaled_0 * (c[1] + c[3] * scaled_0) +
                        scaled_1 * (c[2] + c[4] * scaled_0 + c[5] * scaled_1);
            const T out_v = v * mesh.shader_output_gain + mesh.shader_output_offset;
            for (uint32_t ch = 0; ch < out_channels; ++ch) {
                out_vals[ch] = out_v;
            }
        }
        return;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_SINUSOIDAL) {
        if (is_rgb) {
            // extra_params: [0..2]=wave_num_rgb, [3..5]=bias_rgb, [6..8]=amplitudes_rgb
            const T v0 = mesh.shader_extra_params[3] +
                         mesh.shader_extra_params[6] * sin(mesh.shader_extra_params[0] * scaled_0);
            const T v1 = mesh.shader_extra_params[4] +
                         mesh.shader_extra_params[7] * cos(mesh.shader_extra_params[1] * scaled_1);
            const T v2 = mesh.shader_extra_params[5] +
                         mesh.shader_extra_params[8] *
                             sin(mesh.shader_extra_params[2] * (scaled_0 + scaled_1));
            const T rgb[3] = { v0, v1, v2 };
            for (uint32_t ch = 0; ch < out_channels && ch < 3u; ++ch) {
                out_vals[ch] = rgb[ch] * mesh.shader_output_gain + mesh.shader_output_offset;
            }
        } else {
            // extra_params: [0..1]=wave_num_scalar, [2]=bias, [3..4]=amplitudes
            const T v = mesh.shader_extra_params[2] +
                        mesh.shader_extra_params[3] * sin(mesh.shader_extra_params[0] * scaled_0) +
                        mesh.shader_extra_params[4] * cos(mesh.shader_extra_params[1] * scaled_1);
            const T out_v = v * mesh.shader_output_gain + mesh.shader_output_offset;
            for (uint32_t ch = 0; ch < out_channels; ++ch) {
                out_vals[ch] = out_v;
            }
        }
        return;
    }

    if (mesh.shader_kind == RILEY_HIP_SHADER_CHECKER_SMOOTH) {
        const T freq = mesh.shader_extra_params[0];
        const T phase_x = static_cast<T>(0.5) + static_cast<T>(0.5) * sin(freq * PI * scaled_0);
        const T phase_y = static_cast<T>(0.5) + static_cast<T>(0.5) * sin(freq * PI * scaled_1);
        const T base = cubic_smooth_step(phase_x * phase_y);
        if (is_rgb) {
            const T rgb[3] = {
                base,
                cubic_smooth_step(static_cast<T>(1.0) - base),
                static_cast<T>(0.5) + static_cast<T>(0.5) * sin(TWO_PI * base)
            };
            for (uint32_t ch = 0; ch < out_channels && ch < 3u; ++ch) {
                out_vals[ch] = rgb[ch] * mesh.shader_output_gain + mesh.shader_output_offset;
            }
        } else {
            const T out_v = base * mesh.shader_output_gain + mesh.shader_output_offset;
            for (uint32_t ch = 0; ch < out_channels; ++ch) {
                out_vals[ch] = out_v;
            }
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
    if (mesh.shader_pipe == nullptr) {
        eval_shader_source_direct<T>(
            mesh, elem_idx, out_channels, weights, xi, eta, inv_z, out_vals
        );
        return;
    }

    const ShaderPipeDevice<T> &pipe = *mesh.shader_pipe;
    PipeRegFile<T> regs;
    for (uint32_t ii = 0; ii < RILEY_HIP_PIPE_MAX_REGS; ++ii) {
        regs.channel[ii] = static_cast<T>(0.0);
        regs.field[ii] = static_cast<T>(0.0);
        regs.parameter[ii] = static_cast<T>(0.0);
    }

    for (uint32_t ss = 0; ss < pipe.stages_num; ++ss) {
        const PipeStageDevice<T> &st = pipe.stages[ss];
        switch (st.stage_kind) {
            case RILEY_HIP_STAGE_SHADER: {
                const ShaderSourceDevice<T> &src = pipe.sources[st.source_idx];
                MeshDeviceView<T> sub_mesh = mesh;
                sub_mesh.shader_kind = src.shader_kind;
                sub_mesh.coord_mode = src.coord_mode;
                sub_mesh.shader_channels = src.shader_channels;
                sub_mesh.uv_mode = src.uv_mode;
                sub_mesh.tex_rows = src.tex_rows;
                sub_mesh.tex_cols = src.tex_cols;
                sub_mesh.tex_chans = src.tex_chans;
                sub_mesh.tex_samp = src.tex_samp;
                sub_mesh.shader_field = src.shader_field;
                sub_mesh.uv_coords = src.uv_coords;
                sub_mesh.tex_data = src.tex_data;
                sub_mesh.shader_const_val = src.shader_const_val;
                for (int kk = 0; kk < 3; ++kk) {
                    sub_mesh.shader_linear_coeffs[kk] = src.shader_linear_coeffs[kk];
                }
                for (int kk = 0; kk < 18; ++kk) {
                    sub_mesh.shader_extra_params[kk] = src.shader_extra_params[kk];
                }
                sub_mesh.shader_coord_scale[0] = src.shader_coord_scale[0];
                sub_mesh.shader_coord_scale[1] = src.shader_coord_scale[1];
                sub_mesh.shader_coord_offset[0] = src.shader_coord_offset[0];
                sub_mesh.shader_coord_offset[1] = src.shader_coord_offset[1];
                sub_mesh.shader_scale_mul = src.shader_scale_mul;
                sub_mesh.shader_scale_add = src.shader_scale_add;
                sub_mesh.shader_output_gain = src.shader_output_gain;
                sub_mesh.shader_output_offset = src.shader_output_offset;
                sub_mesh.shader_pipe = nullptr;

                const uint32_t n_ch = (src.shader_channels > 0 && src.shader_channels <= 8)
                    ? src.shader_channels
                    : 1u;
                T src_out[8];
                eval_shader_source_direct<T>(
                    sub_mesh, elem_idx, n_ch, weights, xi, eta, inv_z, src_out
                );
                for (uint32_t ch = 0; ch < n_ch; ++ch) {
                    regs.set(st.dst_reg_kind, st.dst_reg_idx + ch, src_out[ch]);
                }
                break;
            }
            case RILEY_HIP_STAGE_GREY_TO_EMISSIVITY: {
                const T src_v = regs.get(st.src_reg_kind, st.src_reg_idx, pipe.constants);
                const T raw_g = (src_v - st.p2) / (st.p3 - st.p2);
                const T grey = lagomath_gpu::min_val(
                    static_cast<T>(1.0),
                    lagomath_gpu::max_val(static_cast<T>(0.0), raw_g)
                );
                regs.set(st.dst_reg_kind, st.dst_reg_idx, st.p0 + grey * (st.p1 - st.p0));
                break;
            }
            case RILEY_HIP_STAGE_CLAMP: {
                const T src_v = regs.get(st.src_reg_kind, st.src_reg_idx, pipe.constants);
                const T clamped = lagomath_gpu::min_val(
                    st.p1, lagomath_gpu::max_val(st.p0, src_v)
                );
                regs.set(st.dst_reg_kind, st.dst_reg_idx, clamped);
                break;
            }
            case RILEY_HIP_STAGE_AFFINE_MAP: {
                const T src_v = regs.get(st.src_reg_kind, st.src_reg_idx, pipe.constants);
                regs.set(st.dst_reg_kind, st.dst_reg_idx, src_v * st.p0 + st.p1);
                break;
            }
            case RILEY_HIP_STAGE_LUT_MAP: {
                const T src_v = regs.get(st.src_reg_kind, st.src_reg_idx, pipe.constants);
                const T mapped = sample_lut_device<T>(pipe.luts[st.lut_idx], src_v);
                regs.set(st.dst_reg_kind, st.dst_reg_idx, mapped);
                break;
            }
            case RILEY_HIP_STAGE_BLEND: {
                const T a = regs.get(st.src_reg_kind, st.src_reg_idx, pipe.constants);
                const T b = regs.get(st.src2_reg_kind, st.src2_reg_idx, pipe.constants);
                const T alpha = (st.flags != 0u)
                    ? regs.get(st.alpha_reg_kind, st.alpha_reg_idx, pipe.constants)
                    : st.p0;
                regs.set(
                    st.dst_reg_kind,
                    st.dst_reg_idx,
                    (static_cast<T>(1.0) - alpha) * a + alpha * b
                );
                break;
            }
            case RILEY_HIP_STAGE_NORMALISE: {
                const uint32_t comps = st.flags;
                T vals[3] = { static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(0.0) };
                T sq = static_cast<T>(0.0);
                for (uint32_t cc = 0; cc < comps && cc < 3u; ++cc) {
                    vals[cc] = regs.get(st.src_reg_kind, st.src_reg_idx + cc, pipe.constants);
                    sq += vals[cc] * vals[cc];
                }
                constexpr T NORM_MAG_TOL =
                    (sizeof(T) == 4) ? static_cast<T>(1e-8) : static_cast<T>(1e-12);
                const T mag = sqrt(sq);
                const T inv_n = (mag > NORM_MAG_TOL)
                    ? (static_cast<T>(1.0) / mag)
                    : static_cast<T>(0.0);
                for (uint32_t cc = 0; cc < comps && cc < 3u; ++cc) {
                    regs.set(st.dst_reg_kind, st.dst_reg_idx + cc, vals[cc] * inv_n);
                }
                break;
            }
            default:
                break;
        }
    }

    for (uint32_t ch = 0; ch < out_channels; ++ch) {
        out_vals[ch] = static_cast<T>(0.0);
    }
    eval_resolver_device<T>(pipe, regs, out_channels, out_vals);
}

} // namespace riley_gpu

#endif // RILEY_SHADERKERNELS_HIP_HPP
