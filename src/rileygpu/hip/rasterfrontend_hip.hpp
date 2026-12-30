// --------------------------------------------------------------------------------------
// Riley GPU: Raster Frontend Kernels (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_RASTERFRONTEND_HIP_HPP
#define RILEY_RASTERFRONTEND_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include "riley_hip.h"
#include "lagomath_hip.hpp"
#include "luca_hip.hpp"
#include "geometrykernels_hip.hpp"
#include "elemfacing_hip.hpp"

namespace riley_gpu {

template <typename T>
struct ElemBoundsDevice {
    T x_min_f;
    T x_max_f;
    T y_min_f;
    T y_max_f;
    uint32_t tile_x_min;
    uint32_t tile_x_max;
    uint32_t tile_y_min;
    uint32_t tile_y_max;
    uint32_t visible;
    uint32_t root_class;
};

template <typename T>
__global__ void deform_and_transform_nodes_kernel(
    const luca_gpu::CameraDeviceParams<T> camera,
    const uint32_t mesh_type,
    const uint32_t nodes_num,
    const T *coords_ref_xyz,
    const T *disp_xyz,
    T *coords_def_xyz,
    T *coords_proj_xyz
) {
    const uint32_t node_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_idx >= nodes_num) {
        return;
    }

    const size_t base = static_cast<size_t>(node_idx) * 3;
    lagomath_gpu::Vec3<T> world_pt;
    world_pt.x = coords_ref_xyz[base + 0];
    world_pt.y = coords_ref_xyz[base + 1];
    world_pt.z = coords_ref_xyz[base + 2];

    if (disp_xyz != nullptr) {
        world_pt.x += disp_xyz[base + 0];
        world_pt.y += disp_xyz[base + 1];
        world_pt.z += disp_xyz[base + 2];
    }

    if (coords_def_xyz != nullptr) {
        coords_def_xyz[base + 0] = world_pt.x;
        coords_def_xyz[base + 1] = world_pt.y;
        coords_def_xyz[base + 2] = world_pt.z;
    }

    const bool is_tri3 = (mesh_type == RILEY_HIP_MESH_TRI3 ||
                          mesh_type == RILEY_HIP_MESH_TRI3OPT);
    const lagomath_gpu::Vec3<T> proj_pt = is_tri3
        ? luca_gpu::transform_world_to_raster(camera, world_pt)
        : luca_gpu::transform_world_to_clip_px(camera, world_pt);

    coords_proj_xyz[base + 0] = proj_pt.x;
    coords_proj_xyz[base + 1] = proj_pt.y;
    coords_proj_xyz[base + 2] = proj_pt.z;
}

template <typename T, int N>
__device__ __forceinline__ T eval_projected_jacobian_sign(
    const T node_x[N],
    const T node_y[N],
    const T node_z[N],
    const T xi,
    const T eta
) {
    T shape_vals[N];
    T deriv_xi[N];
    T deriv_eta[N];
    luca_gpu::eval_shape_func<T, N>(xi, eta, shape_vals, deriv_xi, deriv_eta);

    T px = static_cast<T>(0.0);
    T py = static_cast<T>(0.0);
    T pz = static_cast<T>(0.0);
    T dx_dxi = static_cast<T>(0.0);
    T dy_dxi = static_cast<T>(0.0);
    T dz_dxi = static_cast<T>(0.0);
    T dx_deta = static_cast<T>(0.0);
    T dy_deta = static_cast<T>(0.0);
    T dz_deta = static_cast<T>(0.0);

    #pragma unroll
    for (int nn = 0; nn < N; ++nn) {
        px += shape_vals[nn] * node_x[nn];
        py += shape_vals[nn] * node_y[nn];
        pz += shape_vals[nn] * node_z[nn];
        dx_dxi += deriv_xi[nn] * node_x[nn];
        dy_dxi += deriv_xi[nn] * node_y[nn];
        dz_dxi += deriv_xi[nn] * node_z[nn];
        dx_deta += deriv_eta[nn] * node_x[nn];
        dy_deta += deriv_eta[nn] * node_y[nn];
        dz_deta += deriv_eta[nn] * node_z[nn];
    }

    const T dux = dx_dxi * pz - px * dz_dxi;
    const T duy = dy_dxi * pz - py * dz_dxi;
    const T dvx = dx_deta * pz - px * dz_deta;
    const T dvy = dy_deta * pz - py * dz_deta;

    // Negative determinant in raster (+y down) space corresponds to front-facing.
    return -(dux * dvy - dvx * duy);
}

template <typename T>
__device__ __forceinline__ void expand_bbox_bezier_mid(
    const luca_gpu::CameraDeviceParams<T> &camera,
    const T x0, const T y0, const T z0,
    const T xm, const T ym, const T zm,
    const T x1, const T y1, const T z1,
    T &x_min, T &x_max, T &y_min, T &y_max
) {
    const T half = static_cast<T>(0.5);
    const T two = static_cast<T>(2.0);
    const T cx = two * xm - half * (x0 + x1);
    const T cy = two * ym - half * (y0 + y1);
    const T cz = two * zm - half * (z0 + z1);
    if (cz > TolParams<T>::PROJECTIVE_Z_MIN) {
        const T rx = cx / cz + camera.principal_point_x;
        const T ry = cy / cz + camera.principal_point_y;
        x_min = lagomath_gpu::min_val(x_min, rx);
        x_max = lagomath_gpu::max_val(x_max, rx);
        y_min = lagomath_gpu::min_val(y_min, ry);
        y_max = lagomath_gpu::max_val(y_max, ry);
    }
}

template <typename T>
__global__ void calc_elem_bounds_kernel(
    const luca_gpu::CameraDeviceParams<T> camera,
    const uint32_t mesh_type,
    const uint32_t elems_num,
    const uint32_t nodes_per_elem,
    const uint32_t tiles_x,
    const uint32_t tiles_y,
    const T *coords_proj_xyz,
    const uint32_t *connect,
    ElemBoundsDevice<T> *bounds_out
) {
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    ElemBoundsDevice<T> out;
    out.visible = 0;
    out.root_class = 0;

    T nx[9];
    T ny[9];
    T nz[9];
    const uint32_t *elem_nodes = connect + static_cast<size_t>(elem_idx) * nodes_per_elem;
    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        const size_t base = static_cast<size_t>(elem_nodes[nn]) * 3;
        nx[nn] = coords_proj_xyz[base + 0];
        ny[nn] = coords_proj_xyz[base + 1];
        nz[nn] = coords_proj_xyz[base + 2];
        if (nz[nn] <= TolParams<T>::BEHIND_CAMERA_Z ||
            nz[nn] <= TolParams<T>::PROJECTIVE_Z_MIN)
        {
            bounds_out[elem_idx] = out;
            return;
        }
    }

    const bool is_tri3 = (mesh_type == RILEY_HIP_MESH_TRI3 ||
                          mesh_type == RILEY_HIP_MESH_TRI3OPT);
    T x_min = static_cast<T>(1e30);
    T x_max = static_cast<T>(-1e30);
    T y_min = static_cast<T>(1e30);
    T y_max = static_cast<T>(-1e30);

    if (is_tri3) {
        const T signed_area = edge_fun_3(
            nx[0], ny[0], nx[1], ny[1], nx[2], ny[2]
        );
        if (signed_area <= TolParams<T>::TRI3_SIGNED_AREA) {
            bounds_out[elem_idx] = out;
            return;
        }
        for (int nn = 0; nn < 3; ++nn) {
            x_min = lagomath_gpu::min_val(x_min, nx[nn]);
            x_max = lagomath_gpu::max_val(x_max, nx[nn]);
            y_min = lagomath_gpu::min_val(y_min, ny[nn]);
            y_max = lagomath_gpu::max_val(y_max, ny[nn]);
        }
    } else {
        // Exact Bernstein control points & facing classification (matching elemfacing.zig).
        T ctrl_x[9];
        T ctrl_y[9];
        T ctrl_z[9];
        int ctrl_count = 0;
        uint32_t facing = FACING_UNCERTAIN;
        const double min_depth = static_cast<double>(TolParams<T>::PROJECTIVE_Z_MIN);

        if (mesh_type == RILEY_HIP_MESH_QUAD4) {
            ctrl_count = 4;
            bernstein_control_axis<T, 4>(nx, ctrl_x);
            bernstein_control_axis<T, 4>(ny, ctrl_y);
            bernstein_control_axis<T, 4>(nz, ctrl_z);
            facing = classify_elem_facing<T, 4>(ctrl_x, ctrl_y, ctrl_z, min_depth);
        } else if (mesh_type == RILEY_HIP_MESH_TRI6) {
            ctrl_count = 6;
            bernstein_control_axis<T, 6>(nx, ctrl_x);
            bernstein_control_axis<T, 6>(ny, ctrl_y);
            bernstein_control_axis<T, 6>(nz, ctrl_z);
            facing = classify_elem_facing<T, 6>(ctrl_x, ctrl_y, ctrl_z, min_depth);
        } else if (mesh_type == RILEY_HIP_MESH_QUAD8) {
            ctrl_count = 9;
            bernstein_control_axis<T, 8>(nx, ctrl_x);
            bernstein_control_axis<T, 8>(ny, ctrl_y);
            bernstein_control_axis<T, 8>(nz, ctrl_z);
            facing = classify_elem_facing<T, 8>(ctrl_x, ctrl_y, ctrl_z, min_depth);
        } else if (mesh_type == RILEY_HIP_MESH_QUAD9) {
            ctrl_count = 9;
            bernstein_control_axis<T, 9>(nx, ctrl_x);
            bernstein_control_axis<T, 9>(ny, ctrl_y);
            bernstein_control_axis<T, 9>(nz, ctrl_z);
            facing = classify_elem_facing<T, 9>(ctrl_x, ctrl_y, ctrl_z, min_depth);
        }

        if (facing == FACING_BACK) {
            bounds_out[elem_idx] = out;
            return;
        }
        out.root_class = (facing == FACING_UNCERTAIN) ? 1u : 0u;

        // Convex hull of Bernstein control points strictly encloses the rational patch!
        for (int kk = 0; kk < ctrl_count; ++kk) {
            if (ctrl_z[kk] > TolParams<T>::PROJECTIVE_Z_MIN) {
                const T rx = ctrl_x[kk] / ctrl_z[kk] + camera.principal_point_x;
                const T ry = ctrl_y[kk] / ctrl_z[kk] + camera.principal_point_y;
                x_min = lagomath_gpu::min_val(x_min, rx);
                x_max = lagomath_gpu::max_val(x_max, rx);
                y_min = lagomath_gpu::min_val(y_min, ry);
                y_max = lagomath_gpu::max_val(y_max, ry);
            }
        }
        for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
            const T rx = nx[nn] / nz[nn] + camera.principal_point_x;
            const T ry = ny[nn] / nz[nn] + camera.principal_point_y;
            x_min = lagomath_gpu::min_val(x_min, rx);
            x_max = lagomath_gpu::max_val(x_max, rx);
            y_min = lagomath_gpu::min_val(y_min, ry);
            y_max = lagomath_gpu::max_val(y_max, ry);
        }
        if (mesh_type != RILEY_HIP_MESH_QUAD4) {
            x_min -= static_cast<T>(1.0);
            x_max += static_cast<T>(1.0);
            y_min -= static_cast<T>(1.0);
            y_max += static_cast<T>(1.0);
        }
    }

    // Store ideal bounds for pre-Newton rejection in ideal raster space.
    out.x_min_f = x_min;
    out.x_max_f = x_max;
    out.y_min_f = y_min;
    out.y_max_f = y_max;

    // For distorted cameras, map the perimeter of the ideal AABB through forward
    // distortion to get the observed screen-space tile range.
    T obs_x_min = x_min;
    T obs_x_max = x_max;
    T obs_y_min = y_min;
    T obs_y_max = y_max;
    if (camera.distort.model_type != luca_gpu::DISTORT_NONE) {
        obs_x_min = static_cast<T>(1e30);
        obs_x_max = static_cast<T>(-1e30);
        obs_y_min = static_cast<T>(1e30);
        obs_y_max = static_cast<T>(-1e30);
        constexpr int SAMPLES = 16;
        const T dx = (x_max - x_min) / static_cast<T>(SAMPLES);
        const T dy = (y_max - y_min) / static_cast<T>(SAMPLES);
        for (int ss = 0; ss <= SAMPLES; ++ss) {
            const T s_f = static_cast<T>(ss);
            const T edge_pts[4][2] = {
                { x_min + s_f * dx, y_min },
                { x_min + s_f * dx, y_max },
                { x_min, y_min + s_f * dy },
                { x_max, y_min + s_f * dy }
            };
            for (int ee = 0; ee < 4; ++ee) {
                const T nx_i = (edge_pts[ee][0] - camera.principal_point_x) / camera.focal_px_x;
                const T ny_i = (edge_pts[ee][1] - camera.principal_point_y) / camera.focal_px_y;
                T nx_d = nx_i;
                T ny_d = ny_i;
                if (luca_gpu::distort_ford_norm<T>(camera.distort, nx_i, ny_i, nx_d, ny_d)) {
                    const T ox = nx_d * camera.focal_px_x + camera.principal_point_x;
                    const T oy = ny_d * camera.focal_px_y + camera.principal_point_y;
                    obs_x_min = lagomath_gpu::min_val(obs_x_min, ox);
                    obs_x_max = lagomath_gpu::max_val(obs_x_max, ox);
                    obs_y_min = lagomath_gpu::min_val(obs_y_min, oy);
                    obs_y_max = lagomath_gpu::max_val(obs_y_max, oy);
                }
            }
        }
        obs_x_min -= static_cast<T>(1.0);
        obs_x_max += static_cast<T>(1.0);
        obs_y_min -= static_cast<T>(1.0);
        obs_y_max += static_cast<T>(1.0);
    }

    const int32_t halo = static_cast<int32_t>(camera.psf_halo_px);
    const T min_x_bound = static_cast<T>(-halo);
    const T min_y_bound = static_cast<T>(-halo);
    const T max_x_bound = static_cast<T>(static_cast<int32_t>(camera.pixels_num_x) + halo);
    const T max_y_bound = static_cast<T>(static_cast<int32_t>(camera.pixels_num_y) + halo);
    if (obs_x_max < min_x_bound || obs_x_min > max_x_bound ||
        obs_y_max < min_y_bound || obs_y_min > max_y_bound)
    {
        bounds_out[elem_idx] = out;
        return;
    }

    const int32_t px_min = lagomath_gpu::max_val(
        -halo,
        static_cast<int32_t>(floor(obs_x_min))
    );
    const int32_t px_max = lagomath_gpu::min_val(
        static_cast<int32_t>(camera.pixels_num_x) + halo - 1,
        static_cast<int32_t>(ceil(obs_x_max))
    );
    const int32_t py_min = lagomath_gpu::max_val(
        -halo,
        static_cast<int32_t>(floor(obs_y_min))
    );
    const int32_t py_max = lagomath_gpu::min_val(
        static_cast<int32_t>(camera.pixels_num_y) + halo - 1,
        static_cast<int32_t>(ceil(obs_y_max))
    );

    if (px_min > px_max || py_min > py_max) {
        bounds_out[elem_idx] = out;
        return;
    }

    out.tile_x_min = static_cast<uint32_t>(px_min + halo) / camera.tile_size;
    out.tile_x_max = lagomath_gpu::min_val(
        tiles_x - 1,
        static_cast<uint32_t>(px_max + halo) / camera.tile_size
    );
    out.tile_y_min = static_cast<uint32_t>(py_min + halo) / camera.tile_size;
    out.tile_y_max = lagomath_gpu::min_val(
        tiles_y - 1,
        static_cast<uint32_t>(py_max + halo) / camera.tile_size
    );
    out.visible = 1;
    bounds_out[elem_idx] = out;
}

} // namespace riley_gpu

#endif // RILEY_RASTERFRONTEND_HIP_HPP
