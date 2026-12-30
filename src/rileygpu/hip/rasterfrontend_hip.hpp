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
        // Backface check at centroid + corner nodes.
        bool any_front = false;
        if (mesh_type == RILEY_HIP_MESH_QUAD4) {
            const T c_jac = eval_projected_jacobian_sign<T, 4>(
                nx, ny, nz, static_cast<T>(0.0), static_cast<T>(0.0)
            );
            any_front = (c_jac > static_cast<T>(0.0));
        } else if (mesh_type == RILEY_HIP_MESH_TRI6) {
            const T third = static_cast<T>(1.0) / static_cast<T>(3.0);
            any_front =
                (eval_projected_jacobian_sign<T, 6>(nx, ny, nz, third, third) > 0) ||
                (eval_projected_jacobian_sign<T, 6>(nx, ny, nz, 0, 0) > 0) ||
                (eval_projected_jacobian_sign<T, 6>(nx, ny, nz, 1, 0) > 0) ||
                (eval_projected_jacobian_sign<T, 6>(nx, ny, nz, 0, 1) > 0);
        } else if (mesh_type == RILEY_HIP_MESH_QUAD8) {
            any_front =
                (eval_projected_jacobian_sign<T, 8>(nx, ny, nz, 0, 0) > 0) ||
                (eval_projected_jacobian_sign<T, 8>(nx, ny, nz, -1, -1) > 0) ||
                (eval_projected_jacobian_sign<T, 8>(nx, ny, nz, 1, -1) > 0) ||
                (eval_projected_jacobian_sign<T, 8>(nx, ny, nz, 1, 1) > 0) ||
                (eval_projected_jacobian_sign<T, 8>(nx, ny, nz, -1, 1) > 0);
        } else if (mesh_type == RILEY_HIP_MESH_QUAD9) {
            any_front =
                (eval_projected_jacobian_sign<T, 9>(nx, ny, nz, 0, 0) > 0) ||
                (eval_projected_jacobian_sign<T, 9>(nx, ny, nz, -1, -1) > 0) ||
                (eval_projected_jacobian_sign<T, 9>(nx, ny, nz, 1, -1) > 0) ||
                (eval_projected_jacobian_sign<T, 9>(nx, ny, nz, 1, 1) > 0) ||
                (eval_projected_jacobian_sign<T, 9>(nx, ny, nz, -1, 1) > 0);
        }
        if (!any_front) {
            bounds_out[elem_idx] = out;
            return;
        }

        for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
            const T rx = nx[nn] / nz[nn] + camera.principal_point_x;
            const T ry = ny[nn] / nz[nn] + camera.principal_point_y;
            x_min = lagomath_gpu::min_val(x_min, rx);
            x_max = lagomath_gpu::max_val(x_max, rx);
            y_min = lagomath_gpu::min_val(y_min, ry);
            y_max = lagomath_gpu::max_val(y_max, ry);
        }

        if (mesh_type == RILEY_HIP_MESH_TRI6) {
            expand_bbox_bezier_mid(camera, nx[0], ny[0], nz[0], nx[3], ny[3], nz[3], nx[1], ny[1], nz[1], x_min, x_max, y_min, y_max);
            expand_bbox_bezier_mid(camera, nx[1], ny[1], nz[1], nx[4], ny[4], nz[4], nx[2], ny[2], nz[2], x_min, x_max, y_min, y_max);
            expand_bbox_bezier_mid(camera, nx[2], ny[2], nz[2], nx[5], ny[5], nz[5], nx[0], ny[0], nz[0], x_min, x_max, y_min, y_max);
        } else if (mesh_type == RILEY_HIP_MESH_QUAD8 || mesh_type == RILEY_HIP_MESH_QUAD9) {
            expand_bbox_bezier_mid(camera, nx[0], ny[0], nz[0], nx[4], ny[4], nz[4], nx[1], ny[1], nz[1], x_min, x_max, y_min, y_max);
            expand_bbox_bezier_mid(camera, nx[1], ny[1], nz[1], nx[5], ny[5], nz[5], nx[2], ny[2], nz[2], x_min, x_max, y_min, y_max);
            expand_bbox_bezier_mid(camera, nx[2], ny[2], nz[2], nx[6], ny[6], nz[6], nx[3], ny[3], nz[3], x_min, x_max, y_min, y_max);
            expand_bbox_bezier_mid(camera, nx[3], ny[3], nz[3], nx[7], ny[7], nz[7], nx[0], ny[0], nz[0], x_min, x_max, y_min, y_max);
        }

        if (mesh_type != RILEY_HIP_MESH_QUAD4) {
            x_min -= static_cast<T>(1.0);
            x_max += static_cast<T>(1.0);
            y_min -= static_cast<T>(1.0);
            y_max += static_cast<T>(1.0);
        }
    }

    const T width_f = static_cast<T>(camera.pixels_num_x);
    const T height_f = static_cast<T>(camera.pixels_num_y);
    if (x_max < static_cast<T>(0.0) || x_min > width_f ||
        y_max < static_cast<T>(0.0) || y_min > height_f)
    {
        bounds_out[elem_idx] = out;
        return;
    }

    const int32_t px_min = lagomath_gpu::max_val(
        static_cast<int32_t>(0),
        static_cast<int32_t>(floor(x_min))
    );
    const int32_t px_max = lagomath_gpu::min_val(
        static_cast<int32_t>(camera.pixels_num_x) - 1,
        static_cast<int32_t>(ceil(x_max))
    );
    const int32_t py_min = lagomath_gpu::max_val(
        static_cast<int32_t>(0),
        static_cast<int32_t>(floor(y_min))
    );
    const int32_t py_max = lagomath_gpu::min_val(
        static_cast<int32_t>(camera.pixels_num_y) - 1,
        static_cast<int32_t>(ceil(y_max))
    );

    if (px_min > px_max || py_min > py_max) {
        bounds_out[elem_idx] = out;
        return;
    }

    out.x_min_f = x_min;
    out.x_max_f = x_max;
    out.y_min_f = y_min;
    out.y_max_f = y_max;
    out.tile_x_min = static_cast<uint32_t>(px_min) / camera.tile_size;
    out.tile_x_max = lagomath_gpu::min_val(
        tiles_x - 1,
        static_cast<uint32_t>(px_max) / camera.tile_size
    );
    out.tile_y_min = static_cast<uint32_t>(py_min) / camera.tile_size;
    out.tile_y_max = lagomath_gpu::min_val(
        tiles_y - 1,
        static_cast<uint32_t>(py_max) / camera.tile_size
    );
    out.visible = 1;
    bounds_out[elem_idx] = out;
}

} // namespace riley_gpu

#endif // RILEY_RASTERFRONTEND_HIP_HPP
