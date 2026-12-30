// --------------------------------------------------------------------------------------
// Riley GPU: Projected Surface Normal Kernels (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_NORMALS_HIP_HPP
#define RILEY_NORMALS_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include "riley_hip.h"
#include "luca_hip.hpp"

namespace riley_gpu {

template <typename T>
__device__ __forceinline__ T normal_mag_tol() {
    return (sizeof(T) == 4) ? static_cast<T>(1e-8) : static_cast<T>(1e-12);
}

template <typename T>
__device__ __forceinline__ void get_node_para_coords(
    const uint32_t nodes_per_elem,
    const uint32_t node_local,
    T &xi,
    T &eta
) {
    if (nodes_per_elem == 3 || nodes_per_elem == 6) {
        constexpr T tri_xi[6] = {
            static_cast<T>(0.0), static_cast<T>(1.0), static_cast<T>(0.0),
            static_cast<T>(0.5), static_cast<T>(0.5), static_cast<T>(0.0)
        };
        constexpr T tri_eta[6] = {
            static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(1.0),
            static_cast<T>(0.0), static_cast<T>(0.5), static_cast<T>(0.5)
        };
        xi = tri_xi[node_local];
        eta = tri_eta[node_local];
    } else {
        constexpr T quad_xi[9] = {
            static_cast<T>(-1.0), static_cast<T>(1.0), static_cast<T>(1.0),
            static_cast<T>(-1.0), static_cast<T>(0.0), static_cast<T>(1.0),
            static_cast<T>(0.0), static_cast<T>(-1.0), static_cast<T>(0.0)
        };
        constexpr T quad_eta[9] = {
            static_cast<T>(-1.0), static_cast<T>(-1.0), static_cast<T>(1.0),
            static_cast<T>(1.0), static_cast<T>(-1.0), static_cast<T>(0.0),
            static_cast<T>(1.0), static_cast<T>(0.0), static_cast<T>(0.0)
        };
        xi = quad_xi[node_local];
        eta = quad_eta[node_local];
    }
}

template <typename T>
__device__ __forceinline__ void calc_elem_node_normal_gpu(
    const uint32_t nodes_per_elem,
    const T sx[9],
    const T sy[9],
    const T sz[9],
    const uint32_t node_local,
    T &nx,
    T &ny,
    T &nz
) {
    T xi = static_cast<T>(0.0);
    T eta = static_cast<T>(0.0);
    get_node_para_coords<T>(nodes_per_elem, node_local, xi, eta);

    T shape_vals[9];
    T d_xi[9];
    T d_eta[9];
    if (nodes_per_elem == 3) {
        luca_gpu::eval_shape_func_3<T>(xi, eta, shape_vals, d_xi, d_eta);
    } else if (nodes_per_elem == 4) {
        luca_gpu::eval_shape_func_4<T>(xi, eta, shape_vals, d_xi, d_eta);
    } else if (nodes_per_elem == 6) {
        luca_gpu::eval_shape_func_6<T>(xi, eta, shape_vals, d_xi, d_eta);
    } else if (nodes_per_elem == 8) {
        luca_gpu::eval_shape_func_8<T>(xi, eta, shape_vals, d_xi, d_eta);
    } else {
        luca_gpu::eval_shape_func_9<T>(xi, eta, shape_vals, d_xi, d_eta);
    }

    T dx_dxi = static_cast<T>(0.0);
    T dx_deta = static_cast<T>(0.0);
    T dy_dxi = static_cast<T>(0.0);
    T dy_deta = static_cast<T>(0.0);
    T dz_dxi = static_cast<T>(0.0);
    T dz_deta = static_cast<T>(0.0);
    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        dx_dxi += d_xi[nn] * sx[nn];
        dx_deta += d_eta[nn] * sx[nn];
        dy_dxi += d_xi[nn] * sy[nn];
        dy_deta += d_eta[nn] * sy[nn];
        dz_dxi += d_xi[nn] * sz[nn];
        dz_deta += d_eta[nn] * sz[nn];
    }

    nx = dy_dxi * dz_deta - dz_dxi * dy_deta;
    ny = dz_dxi * dx_deta - dx_dxi * dz_deta;
    nz = dx_dxi * dy_deta - dy_dxi * dx_deta;
}

template <typename T>
__device__ __forceinline__ void normalise_vec3_gpu(T &nx, T &ny, T &nz) {
    const T mag = sqrt(nx * nx + ny * ny + nz * nz);
    if (mag > normal_mag_tol<T>()) {
        const T inv_mag = static_cast<T>(1.0) / mag;
        nx *= inv_mag;
        ny *= inv_mag;
        nz *= inv_mag;
    }
}

template <typename T>
__global__ void compute_exact_normals_kernel(
    const uint32_t elems_num,
    const uint32_t nodes_per_elem,
    const T *coords_proj_xyz,
    const uint32_t *connect,
    T *out_elem_normals_xyz
) {
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    const uint32_t *elem_nodes = connect + static_cast<size_t>(elem_idx) * nodes_per_elem;
    T sx[9], sy[9], sz[9];
    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        const size_t n_base = static_cast<size_t>(elem_nodes[nn]) * 3;
        sx[nn] = coords_proj_xyz[n_base + 0];
        sy[nn] = coords_proj_xyz[n_base + 1];
        sz[nn] = coords_proj_xyz[n_base + 2];
    }

    const size_t out_base = static_cast<size_t>(elem_idx) * nodes_per_elem * 3;
    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        T nx = static_cast<T>(0.0);
        T ny = static_cast<T>(0.0);
        T nz = static_cast<T>(0.0);
        calc_elem_node_normal_gpu<T>(nodes_per_elem, sx, sy, sz, nn, nx, ny, nz);
        normalise_vec3_gpu<T>(nx, ny, nz);
        out_elem_normals_xyz[out_base + nn * 3 + 0] = nx;
        out_elem_normals_xyz[out_base + nn * 3 + 1] = ny;
        out_elem_normals_xyz[out_base + nn * 3 + 2] = nz;
    }
}

template <typename T>
__global__ void accum_avg_normals_kernel(
    const uint32_t elems_num,
    const uint32_t nodes_per_elem,
    const T *coords_proj_xyz,
    const uint32_t *connect,
    const uint32_t *normal_groups,
    T *group_normals_xyz
) {
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    const uint32_t *elem_nodes = connect + static_cast<size_t>(elem_idx) * nodes_per_elem;
    const uint32_t *elem_groups = (normal_groups != nullptr)
        ? (normal_groups + static_cast<size_t>(elem_idx) * nodes_per_elem)
        : elem_nodes;

    T sx[9], sy[9], sz[9];
    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        const size_t n_base = static_cast<size_t>(elem_nodes[nn]) * 3;
        sx[nn] = coords_proj_xyz[n_base + 0];
        sy[nn] = coords_proj_xyz[n_base + 1];
        sz[nn] = coords_proj_xyz[n_base + 2];
    }

    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        T nx = static_cast<T>(0.0);
        T ny = static_cast<T>(0.0);
        T nz = static_cast<T>(0.0);
        calc_elem_node_normal_gpu<T>(nodes_per_elem, sx, sy, sz, nn, nx, ny, nz);
        const size_t g_base = static_cast<size_t>(elem_groups[nn]) * 3;
        atomicAdd(&group_normals_xyz[g_base + 0], nx);
        atomicAdd(&group_normals_xyz[g_base + 1], ny);
        atomicAdd(&group_normals_xyz[g_base + 2], nz);
    }
}

template <typename T>
__global__ void accum_angle_avg_normals_kernel(
    const uint32_t elems_num,
    const uint32_t nodes_per_elem,
    const T *coords_proj_xyz,
    const uint32_t *connect,
    const uint32_t *normal_groups,
    T *group_normals_xyz
) {
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    const uint32_t *elem_nodes = connect + static_cast<size_t>(elem_idx) * nodes_per_elem;
    const uint32_t *elem_groups = (normal_groups != nullptr)
        ? (normal_groups + static_cast<size_t>(elem_idx) * nodes_per_elem)
        : elem_nodes;

    T sx[9], sy[9], sz[9];
    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        const size_t n_base = static_cast<size_t>(elem_nodes[nn]) * 3;
        sx[nn] = coords_proj_xyz[n_base + 0];
        sy[nn] = coords_proj_xyz[n_base + 1];
        sz[nn] = coords_proj_xyz[n_base + 2];
    }

    const bool is_tri = (nodes_per_elem == 3 || nodes_per_elem == 6);
    const uint32_t num_corners = is_tri ? 3u : 4u;
    const uint32_t prev_corners[4] = {
        is_tri ? 2u : 3u, 0u, 1u, 2u
    };
    const uint32_t next_corners[4] = {
        1u, 2u, is_tri ? 0u : 3u, 0u
    };
    const T eps = (sizeof(T) == 4) ? static_cast<T>(1e-18) : static_cast<T>(1e-30);

    T corner_contribs[4][3] = {
        { static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(0.0) },
        { static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(0.0) },
        { static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(0.0) },
        { static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(0.0) }
    };

    for (uint32_t cc = 0; cc < num_corners; ++cc) {
        const uint32_t prev_idx = prev_corners[cc];
        const uint32_t next_idx = next_corners[cc];

        const T e1x = sx[next_idx] - sx[cc];
        const T e1y = sy[next_idx] - sy[cc];
        const T e1z = sz[next_idx] - sz[cc];

        const T e2x = sx[prev_idx] - sx[cc];
        const T e2y = sy[prev_idx] - sy[cc];
        const T e2z = sz[prev_idx] - sz[cc];

        const T nx = e1y * e2z - e1z * e2y;
        const T ny = e1z * e2x - e1x * e2z;
        const T nz = e1x * e2y - e1y * e2x;

        const T n_len = sqrt(nx * nx + ny * ny + nz * nz);
        const T e1_len = sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
        const T e2_len = sqrt(e2x * e2x + e2y * e2y + e2z * e2z);

        if (n_len > eps && e1_len > eps && e2_len > eps) {
            const T dot_val = e1x * e2x + e1y * e2y + e1z * e2z;
            const T angle = atan2(n_len, dot_val);
            const T scale = angle / n_len;
            corner_contribs[cc][0] = nx * scale;
            corner_contribs[cc][1] = ny * scale;
            corner_contribs[cc][2] = nz * scale;
        }

        const size_t g_base = static_cast<size_t>(elem_groups[cc]) * 3;
        atomicAdd(&group_normals_xyz[g_base + 0], corner_contribs[cc][0]);
        atomicAdd(&group_normals_xyz[g_base + 1], corner_contribs[cc][1]);
        atomicAdd(&group_normals_xyz[g_base + 2], corner_contribs[cc][2]);
    }

    if (nodes_per_elem == 6) {
        const uint32_t tri_mids[3][3] = {
            { 3, 0, 1 }, { 4, 1, 2 }, { 5, 2, 0 }
        };
        for (int mm = 0; mm < 3; ++mm) {
            const size_t g_base = static_cast<size_t>(elem_groups[tri_mids[mm][0]]) * 3;
            const uint32_t ca = tri_mids[mm][1];
            const uint32_t cb = tri_mids[mm][2];
            atomicAdd(&group_normals_xyz[g_base + 0],
                      static_cast<T>(0.5) * (corner_contribs[ca][0] + corner_contribs[cb][0]));
            atomicAdd(&group_normals_xyz[g_base + 1],
                      static_cast<T>(0.5) * (corner_contribs[ca][1] + corner_contribs[cb][1]));
            atomicAdd(&group_normals_xyz[g_base + 2],
                      static_cast<T>(0.5) * (corner_contribs[ca][2] + corner_contribs[cb][2]));
        }
    } else if (nodes_per_elem == 8 || nodes_per_elem == 9) {
        const uint32_t quad_mids[4][3] = {
            { 4, 0, 1 }, { 5, 1, 2 }, { 6, 2, 3 }, { 7, 3, 0 }
        };
        for (int mm = 0; mm < 4; ++mm) {
            const size_t g_base = static_cast<size_t>(elem_groups[quad_mids[mm][0]]) * 3;
            const uint32_t ca = quad_mids[mm][1];
            const uint32_t cb = quad_mids[mm][2];
            atomicAdd(&group_normals_xyz[g_base + 0],
                      static_cast<T>(0.5) * (corner_contribs[ca][0] + corner_contribs[cb][0]));
            atomicAdd(&group_normals_xyz[g_base + 1],
                      static_cast<T>(0.5) * (corner_contribs[ca][1] + corner_contribs[cb][1]));
            atomicAdd(&group_normals_xyz[g_base + 2],
                      static_cast<T>(0.5) * (corner_contribs[ca][2] + corner_contribs[cb][2]));
        }
        if (nodes_per_elem == 9) {
            const size_t g_base = static_cast<size_t>(elem_groups[8]) * 3;
            atomicAdd(&group_normals_xyz[g_base + 0],
                      static_cast<T>(0.25) * (corner_contribs[0][0] + corner_contribs[1][0] +
                                              corner_contribs[2][0] + corner_contribs[3][0]));
            atomicAdd(&group_normals_xyz[g_base + 1],
                      static_cast<T>(0.25) * (corner_contribs[0][1] + corner_contribs[1][1] +
                                              corner_contribs[2][1] + corner_contribs[3][1]));
            atomicAdd(&group_normals_xyz[g_base + 2],
                      static_cast<T>(0.25) * (corner_contribs[0][2] + corner_contribs[1][2] +
                                              corner_contribs[2][2] + corner_contribs[3][2]));
        }
    }
}

template <typename T>
__global__ void scatter_group_normals_kernel(
    const uint32_t elems_num,
    const uint32_t nodes_per_elem,
    const uint32_t *connect,
    const uint32_t *normal_groups,
    const T *group_normals_xyz,
    T *out_elem_normals_xyz
) {
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    const uint32_t *elem_groups = (normal_groups != nullptr)
        ? (normal_groups + static_cast<size_t>(elem_idx) * nodes_per_elem)
        : (connect + static_cast<size_t>(elem_idx) * nodes_per_elem);
    const size_t out_base = static_cast<size_t>(elem_idx) * nodes_per_elem * 3;

    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        const size_t g_base = static_cast<size_t>(elem_groups[nn]) * 3;
        T nx = group_normals_xyz[g_base + 0];
        T ny = group_normals_xyz[g_base + 1];
        T nz = group_normals_xyz[g_base + 2];
        normalise_vec3_gpu<T>(nx, ny, nz);
        out_elem_normals_xyz[out_base + nn * 3 + 0] = nx;
        out_elem_normals_xyz[out_base + nn * 3 + 1] = ny;
        out_elem_normals_xyz[out_base + nn * 3 + 2] = nz;
    }
}

} // namespace riley_gpu

#endif // RILEY_NORMALS_HIP_HPP
