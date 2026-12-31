// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Device Primitives (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_LUCA_HIP_HPP
#define RILEY_LUCA_HIP_HPP

#include <hip/hip_runtime.h>
#include <type_traits>
#include "lagomath_hip.hpp"
#include "cameramodels_hip.hpp"

namespace luca_gpu {

template <typename T>
struct CameraDeviceParams {
    uint32_t pixels_num_x;
    uint32_t pixels_num_y;
    uint32_t sub_sample;
    uint32_t tile_size;
    uint32_t solver_mode;
    uint32_t hull_mode;
    uint32_t hull_fallback;
    uint32_t oneroot_edge_fun_mode;
    uint32_t oneroot_seed_mode;
    uint32_t multiroot_patch_cert;
    uint32_t multiroot_edge_fun_mode;
    uint32_t has_ideal_sensor_bounds;
    uint32_t out_channels;
    uint32_t psf_halo_px;
    T focal_px_x;
    T focal_px_y;
    T image_dist;
    T image_dims_x;
    T image_dims_y;
    T principal_point_x;
    T principal_point_y;
    T background_value;
    T distort_edge_spacing_px;
    T nodal_bbox_padding_fraction;
    T ideal_sensor_x_min;
    T ideal_sensor_x_max;
    T ideal_sensor_y_min;
    T ideal_sensor_y_max;
    T world_to_cam_mat[16];
    DistortDeviceParams<T> distort;
};

#if !defined(RILEY_HIP_PRECISION_F64) || RILEY_HIP_PRECISION_F64 == 0
__constant__ CameraDeviceParams<float> g_cam_f32;
#endif

#if !defined(RILEY_HIP_PRECISION_F64) || RILEY_HIP_PRECISION_F64 == 1
__constant__ CameraDeviceParams<double> g_cam_f64;
#endif

template <typename T>
__device__ __forceinline__ const CameraDeviceParams<T> &get_const_camera() {
    if constexpr (std::is_same<T, float>::value) {
#if !defined(RILEY_HIP_PRECISION_F64) || RILEY_HIP_PRECISION_F64 == 0
        return g_cam_f32;
#endif
    } else {
#if !defined(RILEY_HIP_PRECISION_F64) || RILEY_HIP_PRECISION_F64 == 1
        return g_cam_f64;
#endif
    }
}

template <typename T>
__device__ __forceinline__ lagomath_gpu::Vec3<T> transform_world_to_raster(
    const CameraDeviceParams<T> &camera,
    const lagomath_gpu::Vec3<T> world_pt
) {
    const lagomath_gpu::Vec3<T> cam_pt =
        lagomath_gpu::mat44_mul_point(camera.world_to_cam_mat, world_pt);
    const T depth = -cam_pt.z;
    const T inv_neg_z = static_cast<T>(1.0) / depth;

    T rx = camera.image_dist * cam_pt.x * inv_neg_z;
    T ry = camera.image_dist * cam_pt.y * inv_neg_z;

    rx *= static_cast<T>(2.0) / camera.image_dims_x;
    ry *= static_cast<T>(2.0) / camera.image_dims_y;

    const T half_px_x = static_cast<T>(camera.pixels_num_x) * static_cast<T>(0.5);
    const T half_px_y = static_cast<T>(camera.pixels_num_y) * static_cast<T>(0.5);

    lagomath_gpu::Vec3<T> out;
    out.x = half_px_x * rx + camera.principal_point_x;
    out.y = camera.principal_point_y - half_px_y * ry;
    out.z = depth;
    return out;
}

template <typename T>
__device__ __forceinline__ lagomath_gpu::Vec3<T> transform_world_to_clip_px(
    const CameraDeviceParams<T> &camera,
    const lagomath_gpu::Vec3<T> world_pt
) {
    const lagomath_gpu::Vec3<T> cam_pt =
        lagomath_gpu::mat44_mul_point(camera.world_to_cam_mat, world_pt);
    const T x_scale =
        camera.image_dist * static_cast<T>(camera.pixels_num_x) / camera.image_dims_x;
    const T y_scale =
        camera.image_dist * static_cast<T>(camera.pixels_num_y) / camera.image_dims_y;

    lagomath_gpu::Vec3<T> out;
    out.x = cam_pt.x * x_scale;
    out.y = -cam_pt.y * y_scale;
    out.z = -cam_pt.z;
    return out;
}

// --------------------------------------------------------------------------------------
// Shape Functions (Exact match to luca/shapefun.zig)
// --------------------------------------------------------------------------------------

template <typename T, int N>
__device__ __forceinline__ void eval_shape_func(
    const T xi,
    const T eta,
    T shape_vals[N],
    T deriv_xi[N],
    T deriv_eta[N]
);

template <typename T>
__device__ __forceinline__ void eval_shape_func_3(
    const T xi,
    const T eta,
    T shape_vals[3],
    T deriv_xi[3],
    T deriv_eta[3]
) {
    shape_vals[0] = static_cast<T>(1.0) - xi - eta;
    shape_vals[1] = xi;
    shape_vals[2] = eta;

    deriv_xi[0] = static_cast<T>(-1.0);
    deriv_xi[1] = static_cast<T>(1.0);
    deriv_xi[2] = static_cast<T>(0.0);

    deriv_eta[0] = static_cast<T>(-1.0);
    deriv_eta[1] = static_cast<T>(0.0);
    deriv_eta[2] = static_cast<T>(1.0);
}

template <typename T>
__device__ __forceinline__ void eval_shape_func_4(
    const T xi,
    const T eta,
    T shape_vals[4],
    T deriv_xi[4],
    T deriv_eta[4]
) {
    const T quarter = static_cast<T>(0.25);
    const T one = static_cast<T>(1.0);
    const T om_xi = one - xi;
    const T op_xi = one + xi;
    const T om_eta = one - eta;
    const T op_eta = one + eta;

    shape_vals[0] = quarter * om_xi * om_eta;
    shape_vals[1] = quarter * op_xi * om_eta;
    shape_vals[2] = quarter * op_xi * op_eta;
    shape_vals[3] = quarter * om_xi * op_eta;

    deriv_xi[0] = -quarter * om_eta;
    deriv_xi[1] = quarter * om_eta;
    deriv_xi[2] = quarter * op_eta;
    deriv_xi[3] = -quarter * op_eta;

    deriv_eta[0] = -quarter * om_xi;
    deriv_eta[1] = -quarter * op_xi;
    deriv_eta[2] = quarter * op_xi;
    deriv_eta[3] = quarter * om_xi;
}

template <typename T>
__device__ __forceinline__ void eval_shape_func_6(
    const T xi,
    const T eta,
    T shape_vals[6],
    T deriv_xi[6],
    T deriv_eta[6]
) {
    const T one = static_cast<T>(1.0);
    const T two = static_cast<T>(2.0);
    const T four = static_cast<T>(4.0);
    const T lam1 = one - xi - eta;
    const T lam2 = xi;
    const T lam3 = eta;

    shape_vals[0] = lam1 * (two * lam1 - one);
    deriv_xi[0] = -(four * lam1 - one);
    deriv_eta[0] = -(four * lam1 - one);

    shape_vals[1] = lam2 * (two * lam2 - one);
    deriv_xi[1] = four * lam2 - one;
    deriv_eta[1] = static_cast<T>(0.0);

    shape_vals[2] = lam3 * (two * lam3 - one);
    deriv_xi[2] = static_cast<T>(0.0);
    deriv_eta[2] = four * lam3 - one;

    shape_vals[3] = four * lam1 * lam2;
    deriv_xi[3] = four * (lam1 - lam2);
    deriv_eta[3] = -four * lam2;

    shape_vals[4] = four * lam2 * lam3;
    deriv_xi[4] = four * lam3;
    deriv_eta[4] = four * lam2;

    shape_vals[5] = four * lam3 * lam1;
    deriv_xi[5] = -four * lam3;
    deriv_eta[5] = four * (lam1 - lam3);
}

template <typename T>
__device__ __forceinline__ void eval_shape_func_8(
    const T xi,
    const T eta,
    T shape_vals[8],
    T deriv_xi[8],
    T deriv_eta[8]
) {
    const T one = static_cast<T>(1.0);
    const T two = static_cast<T>(2.0);
    const T half = static_cast<T>(0.5);
    const T quarter = static_cast<T>(0.25);

    const T om_x = one - xi;
    const T op_x = one + xi;
    const T om_y = one - eta;
    const T op_y = one + eta;
    const T om_x2 = one - xi * xi;
    const T om_y2 = one - eta * eta;

    shape_vals[0] = -quarter * om_x * om_y * (one + xi + eta);
    shape_vals[1] = -quarter * op_x * om_y * (one - xi + eta);
    shape_vals[2] = -quarter * op_x * op_y * (one - xi - eta);
    shape_vals[3] = -quarter * om_x * op_y * (one + xi - eta);
    shape_vals[4] = half * om_x2 * om_y;
    shape_vals[5] = half * op_x * om_y2;
    shape_vals[6] = half * om_x2 * op_y;
    shape_vals[7] = half * om_x * om_y2;

    deriv_xi[0] = quarter * om_y * (two * xi + eta);
    deriv_xi[1] = quarter * om_y * (two * xi - eta);
    deriv_xi[2] = quarter * op_y * (two * xi + eta);
    deriv_xi[3] = quarter * op_y * (two * xi - eta);
    deriv_xi[4] = -xi * om_y;
    deriv_xi[5] = half * om_y2;
    deriv_xi[6] = -xi * op_y;
    deriv_xi[7] = -half * om_y2;

    deriv_eta[0] = quarter * om_x * (xi + two * eta);
    deriv_eta[1] = quarter * op_x * (two * eta - xi);
    deriv_eta[2] = quarter * op_x * (xi + two * eta);
    deriv_eta[3] = quarter * om_x * (two * eta - xi);
    deriv_eta[4] = -half * om_x2;
    deriv_eta[5] = -eta * op_x;
    deriv_eta[6] = half * om_x2;
    deriv_eta[7] = -eta * om_x;
}

template <typename T>
__device__ __forceinline__ void eval_shape_func_9(
    const T xi,
    const T eta,
    T shape_vals[9],
    T deriv_xi[9],
    T deriv_eta[9]
) {
    const T one = static_cast<T>(1.0);
    const T two = static_cast<T>(2.0);
    const T half = static_cast<T>(0.5);

    const T phi[3] = {
        half * xi * (xi - one),
        one - xi * xi,
        half * xi * (xi + one)
    };
    const T psi[3] = {
        half * eta * (eta - one),
        one - eta * eta,
        half * eta * (eta + one)
    };
    const T dphi[3] = { xi - half, -two * xi, xi + half };
    const T dpsi[3] = { eta - half, -two * eta, eta + half };

    shape_vals[0] = phi[0] * psi[0];
    shape_vals[1] = phi[2] * psi[0];
    shape_vals[2] = phi[2] * psi[2];
    shape_vals[3] = phi[0] * psi[2];
    shape_vals[4] = phi[1] * psi[0];
    shape_vals[5] = phi[2] * psi[1];
    shape_vals[6] = phi[1] * psi[2];
    shape_vals[7] = phi[0] * psi[1];
    shape_vals[8] = phi[1] * psi[1];

    deriv_xi[0] = dphi[0] * psi[0];
    deriv_xi[1] = dphi[2] * psi[0];
    deriv_xi[2] = dphi[2] * psi[2];
    deriv_xi[3] = dphi[0] * psi[2];
    deriv_xi[4] = dphi[1] * psi[0];
    deriv_xi[5] = dphi[2] * psi[1];
    deriv_xi[6] = dphi[1] * psi[2];
    deriv_xi[7] = dphi[0] * psi[1];
    deriv_xi[8] = dphi[1] * psi[1];

    deriv_eta[0] = phi[0] * dpsi[0];
    deriv_eta[1] = phi[2] * dpsi[0];
    deriv_eta[2] = phi[2] * dpsi[2];
    deriv_eta[3] = phi[0] * dpsi[2];
    deriv_eta[4] = phi[1] * dpsi[0];
    deriv_eta[5] = phi[2] * dpsi[1];
    deriv_eta[6] = phi[1] * dpsi[2];
    deriv_eta[7] = phi[0] * dpsi[1];
    deriv_eta[8] = phi[1] * dpsi[1];
}

template <typename T, int N>
__device__ __forceinline__ void eval_shape_func(
    const T xi,
    const T eta,
    T shape_vals[N],
    T deriv_xi[N],
    T deriv_eta[N]
) {
    if constexpr (N == 3) {
        eval_shape_func_3(xi, eta, shape_vals, deriv_xi, deriv_eta);
    } else if constexpr (N == 4) {
        eval_shape_func_4(xi, eta, shape_vals, deriv_xi, deriv_eta);
    } else if constexpr (N == 6) {
        eval_shape_func_6(xi, eta, shape_vals, deriv_xi, deriv_eta);
    } else if constexpr (N == 8) {
        eval_shape_func_8(xi, eta, shape_vals, deriv_xi, deriv_eta);
    } else if constexpr (N == 9) {
        eval_shape_func_9(xi, eta, shape_vals, deriv_xi, deriv_eta);
    }
}

template <typename T, int N>
__device__ __forceinline__ void eval_shape_vals(
    const T xi,
    const T eta,
    T shape_vals[N]
) {
    if constexpr (N == 3) {
        shape_vals[0] = static_cast<T>(1.0) - xi - eta;
        shape_vals[1] = xi;
        shape_vals[2] = eta;
    } else if constexpr (N == 4) {
        const T quarter = static_cast<T>(0.25);
        const T one = static_cast<T>(1.0);
        const T om_xi = one - xi;
        const T op_xi = one + xi;
        const T om_eta = one - eta;
        const T op_eta = one + eta;
        shape_vals[0] = quarter * om_xi * om_eta;
        shape_vals[1] = quarter * op_xi * om_eta;
        shape_vals[2] = quarter * op_xi * op_eta;
        shape_vals[3] = quarter * om_xi * op_eta;
    } else if constexpr (N == 6) {
        const T one = static_cast<T>(1.0);
        const T two = static_cast<T>(2.0);
        const T four = static_cast<T>(4.0);
        const T lam1 = one - xi - eta;
        shape_vals[0] = lam1 * (two * lam1 - one);
        shape_vals[1] = xi * (two * xi - one);
        shape_vals[2] = eta * (two * eta - one);
        shape_vals[3] = four * lam1 * xi;
        shape_vals[4] = four * xi * eta;
        shape_vals[5] = four * eta * lam1;
    } else if constexpr (N == 8) {
        const T one = static_cast<T>(1.0);
        const T half = static_cast<T>(0.5);
        const T quarter = static_cast<T>(0.25);
        const T om_x = one - xi;
        const T op_x = one + xi;
        const T om_y = one - eta;
        const T op_y = one + eta;
        const T om_x2 = one - xi * xi;
        const T om_y2 = one - eta * eta;
        shape_vals[0] = -quarter * om_x * om_y * (one + xi + eta);
        shape_vals[1] = -quarter * op_x * om_y * (one - xi + eta);
        shape_vals[2] = -quarter * op_x * op_y * (one - xi - eta);
        shape_vals[3] = -quarter * om_x * op_y * (one + xi - eta);
        shape_vals[4] = half * om_x2 * om_y;
        shape_vals[5] = half * op_x * om_y2;
        shape_vals[6] = half * om_x2 * op_y;
        shape_vals[7] = half * om_x * om_y2;
    } else if constexpr (N == 9) {
        const T one = static_cast<T>(1.0);
        const T half = static_cast<T>(0.5);
        const T phi0 = half * xi * (xi - one);
        const T phi1 = one - xi * xi;
        const T phi2 = half * xi * (xi + one);
        const T psi0 = half * eta * (eta - one);
        const T psi1 = one - eta * eta;
        const T psi2 = half * eta * (eta + one);
        shape_vals[0] = phi0 * psi0;
        shape_vals[1] = phi2 * psi0;
        shape_vals[2] = phi2 * psi2;
        shape_vals[3] = phi0 * psi2;
        shape_vals[4] = phi1 * psi0;
        shape_vals[5] = phi2 * psi1;
        shape_vals[6] = phi1 * psi2;
        shape_vals[7] = phi0 * psi1;
        shape_vals[8] = phi1 * psi1;
    }
}

} // namespace luca_gpu

#endif // RILEY_LUCA_HIP_HPP
