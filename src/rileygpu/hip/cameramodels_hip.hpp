// --------------------------------------------------------------------------------------
// Riley GPU: Camera Distortion Models (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_CAMERAMODELS_HIP_HPP
#define RILEY_CAMERAMODELS_HIP_HPP

#include <hip/hip_runtime.h>
#include <type_traits>
#include "lagomath_hip.hpp"

namespace luca_gpu {

constexpr uint32_t DISTORT_NONE = 0;
constexpr uint32_t DISTORT_BROWN_CON = 1;
constexpr uint32_t DISTORT_BROWN_CON_EXT = 2;
constexpr uint32_t DISTORT_POLY = 3;
constexpr uint32_t DISTORT_BROWN_CON_POLY = 4;
constexpr uint32_t DISTORT_BROWN_CON_EXT_POLY = 5;

constexpr int DISTORT_POLY_MAX_DEGREE = 7;
constexpr int DISTORT_POLY_MAX_TERMS = 36;
constexpr int DISTORT_NEWTON_MAX_ITERS = 15;

template <typename T>
struct DistortDeviceParams {
    uint32_t model_type;
    uint32_t has_tilt;
    uint32_t poly_degree;
    uint32_t poly_mode;
    T k1, k2, k3, k4, k5, k6;
    T p1, p2;
    T s1, s2, s3, s4;
    T tilt_ford[9];
    T tilt_inv[9];
    T poly_coeffs[DISTORT_POLY_MAX_TERMS * 2];
};

template <typename T>
__device__ __forceinline__ void distort_brown_with_jac(
    const DistortDeviceParams<T> &d,
    const bool is_ext,
    const T x,
    const T y,
    T &ox,
    T &oy,
    T &j00,
    T &j01,
    T &j10,
    T &j11
) {
    const T r2 = x * x + y * y;
    const T r4 = r2 * r2;
    const T r6 = r4 * r2;

    T radial_scale = static_cast<T>(1.0) + d.k1 * r2 + d.k2 * r4 + d.k3 * r6;
    T dradial_dr2 = d.k1 + static_cast<T>(2.0) * d.k2 * r2 + static_cast<T>(3.0) * d.k3 * r4;

    if (is_ext) {
        const T num = radial_scale;
        const T den = static_cast<T>(1.0) + d.k4 * r2 + d.k5 * r4 + d.k6 * r6;
        const T dnum = dradial_dr2;
        const T dden = d.k4 + static_cast<T>(2.0) * d.k5 * r2 + static_cast<T>(3.0) * d.k6 * r4;
        radial_scale = num / den;
        dradial_dr2 = (dnum * den - num * dden) / (den * den);
    }

    ox = x * radial_scale + static_cast<T>(2.0) * d.p1 * x * y + d.p2 * (r2 + static_cast<T>(2.0) * x * x);
    oy = y * radial_scale + d.p1 * (r2 + static_cast<T>(2.0) * y * y) + static_cast<T>(2.0) * d.p2 * x * y;

    const T dr_dx = dradial_dr2 * static_cast<T>(2.0) * x;
    const T dr_dy = dradial_dr2 * static_cast<T>(2.0) * y;

    j00 = radial_scale + x * dr_dx + static_cast<T>(2.0) * d.p1 * y + static_cast<T>(6.0) * d.p2 * x;
    j01 = x * dr_dy + static_cast<T>(2.0) * d.p1 * x + static_cast<T>(2.0) * d.p2 * y;
    j10 = y * dr_dx + static_cast<T>(2.0) * d.p1 * x + static_cast<T>(2.0) * d.p2 * y;
    j11 = radial_scale + y * dr_dy + static_cast<T>(6.0) * d.p1 * y + static_cast<T>(2.0) * d.p2 * x;

    if (is_ext) {
        ox += d.s1 * r2 + d.s2 * r4;
        oy += d.s3 * r2 + d.s4 * r4;
        const T dsx = d.s1 + static_cast<T>(2.0) * d.s2 * r2;
        const T dsy = d.s3 + static_cast<T>(2.0) * d.s4 * r2;
        j00 += static_cast<T>(2.0) * x * dsx;
        j01 += static_cast<T>(2.0) * y * dsx;
        j10 += static_cast<T>(2.0) * x * dsy;
        j11 += static_cast<T>(2.0) * y * dsy;
    }
}

template <typename T>
__device__ __forceinline__ void distort_poly_with_jac(
    const DistortDeviceParams<T> &d,
    const T x,
    const T y,
    T &ox,
    T &oy,
    T &j00,
    T &j01,
    T &j10,
    T &j11
) {
    T xp[DISTORT_POLY_MAX_DEGREE + 1];
    T yp[DISTORT_POLY_MAX_DEGREE + 1];
    xp[0] = static_cast<T>(1.0);
    yp[0] = static_cast<T>(1.0);
    for (uint32_t ii = 1; ii <= d.poly_degree; ++ii) {
        xp[ii] = xp[ii - 1] * x;
        yp[ii] = yp[ii - 1] * y;
    }

    ox = static_cast<T>(0.0);
    oy = static_cast<T>(0.0);
    j00 = static_cast<T>(0.0);
    j01 = static_cast<T>(0.0);
    j10 = static_cast<T>(0.0);
    j11 = static_cast<T>(0.0);

    uint32_t idx = 0;
    for (uint32_t total = 0; total <= d.poly_degree; ++total) {
        for (uint32_t py = 0; py <= total; ++py) {
            const uint32_t px = total - py;
            const T cu = d.poly_coeffs[2 * idx];
            const T cv = d.poly_coeffs[2 * idx + 1];
            const T basis = xp[px] * yp[py];
            ox += cu * basis;
            oy += cv * basis;
            if (px > 0) {
                const T dx = static_cast<T>(px) * xp[px - 1] * yp[py];
                j00 += cu * dx;
                j10 += cv * dx;
            }
            if (py > 0) {
                const T dy = static_cast<T>(py) * xp[px] * yp[py - 1];
                j01 += cu * dy;
                j11 += cv * dy;
            }
            ++idx;
        }
    }

    if (d.poly_mode == 1u) {
        ox += x;
        oy += y;
        j00 += static_cast<T>(1.0);
        j11 += static_cast<T>(1.0);
    }
}

template <typename T>
__device__ __forceinline__ bool apply_homography_3x3(
    const T mat[9],
    const T x,
    const T y,
    T &ox,
    T &oy
) {
    const T num_x = mat[0] * x + mat[1] * y + mat[2];
    const T num_y = mat[3] * x + mat[4] * y + mat[5];
    const T denom = mat[6] * x + mat[7] * y + mat[8];
    const T det_tol = std::is_same<T, double>::value
        ? static_cast<T>(1e-12) : static_cast<T>(1e-7);
    if (lagomath_gpu::abs_val(denom) < det_tol) {
        return false;
    }
    const T inv_d = static_cast<T>(1.0) / denom;
    ox = num_x * inv_d;
    oy = num_y * inv_d;
    return true;
}

template <typename T>
__device__ __forceinline__ bool distort_ford_norm(
    const DistortDeviceParams<T> &d,
    const T x_in,
    const T y_in,
    T &x_out,
    T &y_out
) {
    if (d.model_type == DISTORT_NONE) {
        x_out = x_in;
        y_out = y_in;
        return true;
    }

    T cx = x_in;
    T cy = y_in;
    T j00, j01, j10, j11;

    if (d.model_type == DISTORT_BROWN_CON || d.model_type == DISTORT_BROWN_CON_POLY) {
        distort_brown_with_jac<T>(d, false, cx, cy, cx, cy, j00, j01, j10, j11);
    } else if (d.model_type == DISTORT_BROWN_CON_EXT || d.model_type == DISTORT_BROWN_CON_EXT_POLY) {
        distort_brown_with_jac<T>(d, true, cx, cy, cx, cy, j00, j01, j10, j11);
        if (d.has_tilt != 0u) {
            if (!apply_homography_3x3<T>(d.tilt_ford, cx, cy, cx, cy)) {
                return false;
            }
        }
    }

    if (d.model_type == DISTORT_POLY ||
        d.model_type == DISTORT_BROWN_CON_POLY ||
        d.model_type == DISTORT_BROWN_CON_EXT_POLY)
    {
        distort_poly_with_jac<T>(d, cx, cy, cx, cy, j00, j01, j10, j11);
    }

    x_out = cx;
    y_out = cy;
    return true;
}

template <typename T>
__device__ __forceinline__ bool distort_inv_norm(
    const DistortDeviceParams<T> &d,
    const T x_d,
    const T y_d,
    T &x_out,
    T &y_out
) {
    if (d.model_type == DISTORT_NONE) {
        x_out = x_d;
        y_out = y_d;
        return true;
    }

#ifndef RILEY_HIP_TOL_FAST
#define RILEY_HIP_TOL_FAST 0
#endif

    constexpr T RESID_TOL = std::is_same<T, double>::value
        ? static_cast<T>(RILEY_HIP_TOL_FAST ? 5e-11 : 1e-12)
        : static_cast<T>(1e-5);
    constexpr T DELTA_TOL = std::is_same<T, double>::value
        ? static_cast<T>(1e-10) : static_cast<T>(1e-5);
    constexpr T DET_TOL = std::is_same<T, double>::value
        ? static_cast<T>(1e-12) : static_cast<T>(1e-7);

    T cx = x_d;
    T cy = y_d;

    // 1. Invert polynomial stage first if present.
    if (d.model_type == DISTORT_POLY ||
        d.model_type == DISTORT_BROWN_CON_POLY ||
        d.model_type == DISTORT_BROWN_CON_EXT_POLY)
    {
        T tx = cx;
        T ty = cy;
        for (int ii = 0; ii < DISTORT_NEWTON_MAX_ITERS; ++ii) {
            T fx, fy, j00, j01, j10, j11;
            distort_poly_with_jac<T>(d, tx, ty, fx, fy, j00, j01, j10, j11);
            const T rx = fx - cx;
            const T ry = fy - cy;
            if (lagomath_gpu::abs_val(rx) <= RESID_TOL &&
                lagomath_gpu::abs_val(ry) <= RESID_TOL)
            {
                break;
            }
            const T det = j00 * j11 - j01 * j10;
            if (lagomath_gpu::abs_val(det) < DET_TOL) {
                return false;
            }
            const T inv_det = static_cast<T>(1.0) / det;
            const T dx = (j11 * rx - j01 * ry) * inv_det;
            const T dy = (-j10 * rx + j00 * ry) * inv_det;
            tx -= dx;
            ty -= dy;
            if (lagomath_gpu::abs_val(dx) <= DELTA_TOL &&
                lagomath_gpu::abs_val(dy) <= DELTA_TOL)
            {
                break;
            }
        }
        cx = tx;
        cy = ty;
    }

    // 2. Invert Brown-Conrady / Extended stage if present.
    const bool is_ext = (d.model_type == DISTORT_BROWN_CON_EXT ||
                         d.model_type == DISTORT_BROWN_CON_EXT_POLY);
    const bool has_brown = is_ext ||
                           (d.model_type == DISTORT_BROWN_CON ||
                            d.model_type == DISTORT_BROWN_CON_POLY);
    if (has_brown) {
        if (is_ext && d.has_tilt != 0u) {
            if (!apply_homography_3x3<T>(d.tilt_inv, cx, cy, cx, cy)) {
                return false;
            }
        }
        T tx = cx;
        T ty = cy;
        for (int ii = 0; ii < DISTORT_NEWTON_MAX_ITERS; ++ii) {
            T fx, fy, j00, j01, j10, j11;
            distort_brown_with_jac<T>(d, is_ext, tx, ty, fx, fy, j00, j01, j10, j11);
            const T rx = fx - cx;
            const T ry = fy - cy;
            if (lagomath_gpu::abs_val(rx) <= RESID_TOL &&
                lagomath_gpu::abs_val(ry) <= RESID_TOL)
            {
                break;
            }
            const T det = j00 * j11 - j01 * j10;
            if (lagomath_gpu::abs_val(det) < DET_TOL) {
                return false;
            }
            const T inv_det = static_cast<T>(1.0) / det;
            const T dx = (j11 * rx - j01 * ry) * inv_det;
            const T dy = (-j10 * rx + j00 * ry) * inv_det;
            tx -= dx;
            ty -= dy;
            if (lagomath_gpu::abs_val(dx) <= DELTA_TOL &&
                lagomath_gpu::abs_val(dy) <= DELTA_TOL)
            {
                break;
            }
        }
        cx = tx;
        cy = ty;
    }

    x_out = cx;
    y_out = cy;
    return true;
}

} // namespace luca_gpu

#endif // RILEY_CAMERAMODELS_HIP_HPP
