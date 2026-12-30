// --------------------------------------------------------------------------------------
// Riley GPU: Adaptive Single-Root Hull & Tri3Opt Precomputed Edge Functions (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_HULLADAPTIVE_HIP_HPP
#define RILEY_HULLADAPTIVE_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include <type_traits>
#include "riley_hip.h"
#include "lagomath_hip.hpp"
#include "luca_hip.hpp"
#include "geometrykernels_hip.hpp"

namespace riley_gpu {

template <typename T>
struct HullEdge {
    T a;
    T b;
    T c;

    __device__ __forceinline__ void init(
        const T x0,
        const T y0,
        const T x1,
        const T y1,
        const T tol_pad
    ) {
        const T dy = y1 - y0;
        const T dx = x1 - x0;
        a = dy;
        b = -dx;
        c = -(x0 * dy - y0 * dx) + tol_pad;
    }

    __device__ __forceinline__ T eval(const T px, const T py) const {
        return fma(a, px, fma(b, py, c));
    }
};

template <typename T>
struct SingleRootHullDevice {
    uint8_t valid;
    uint8_t nh;
    T cx;
    T cy;
    T hx[8];
    T hy[8];
};

template <typename T>
struct Tri3OptPrecalcDevice {
    T edge_a[3];
    T edge_b[3];
    T edge_c[3];
    T inv_z[3];
};

template <typename T>
__device__ __forceinline__ T hull_scal_inclusion_tol() {
    return std::is_same<T, double>::value
        ? static_cast<T>(1.0e-6)
        : static_cast<T>(1.0e-5);
}

template <typename T>
__device__ __forceinline__ T bezier_edge_ctrl(const T start, const T mid, const T end) {
    return static_cast<T>(2.0) * mid - static_cast<T>(0.5) * (start + end);
}

template <typename T>
__device__ __forceinline__ bool calc_corner_midside_cos(
    const T cx, const T cy,
    const T px, const T py,
    const T nx, const T ny,
    T &cos_out
) {
    const T ax = px - cx;
    const T ay = py - cy;
    const T bx = nx - cx;
    const T by = ny - cy;
    const T a_sq = ax * ax + ay * ay;
    const T b_sq = bx * bx + by * by;
    if (a_sq <= static_cast<T>(0.0) || b_sq <= static_cast<T>(0.0)) {
        return false;
    }
    const T inv_a = static_cast<T>(1.0) / sqrt(a_sq);
    const T inv_b = static_cast<T>(1.0) / sqrt(b_sq);
    cos_out = (ax * inv_a) * (bx * inv_b) + (ay * inv_a) * (by * inv_b);
    return true;
}

template <typename T, int NH>
__device__ __forceinline__ void convexify_hull_in_place(T hull_x[NH], T hull_y[NH]) {
    for (int iter = 0; iter < 10; ++iter) {
        bool changed = false;
        for (int nn = 0; nn < NH; ++nn) {
            const int pp = (nn + NH - 1) % NH;
            const int mm = (nn + 1) % NH;
            const T val = edge_fun_3(
                hull_x[pp], hull_y[pp], hull_x[mm], hull_y[mm], hull_x[nn], hull_y[nn]
            );
            if (val > static_cast<T>(0.0)) {
                hull_x[nn] = static_cast<T>(0.5) * (hull_x[pp] + hull_x[mm]);
                hull_y[nn] = static_cast<T>(0.5) * (hull_y[pp] + hull_y[mm]);
                changed = true;
            }
        }
        if (!changed) {
            break;
        }
    }
}

template <typename T, int N>
__device__ __forceinline__ bool build_adaptive_hull_points(
    const luca_gpu::CameraDeviceParams<T> &camera,
    const T nx[N],
    const T ny[N],
    const T nz[N],
    const uint32_t fallback,
    T hull_x[8],
    T hull_y[8],
    int &nh_out
) {
    const T x_off = camera.principal_point_x;
    const T y_off = camera.principal_point_y;

    T lx[N];
    T ly[N];
    #pragma unroll
    for (int nn = 0; nn < N; ++nn) {
        lx[nn] = nx[nn] / nz[nn] + x_off;
        ly[nn] = ny[nn] / nz[nn] + y_off;
    }

    if constexpr (N == 4) {
        nh_out = 4;
        #pragma unroll
        for (int nn = 0; nn < 4; ++nn) {
            hull_x[nn] = lx[nn];
            hull_y[nn] = ly[nn];
        }
        return true;
    }

    constexpr int CORNERS = (N == 6) ? 3 : 4;
    constexpr int NH = CORNERS * 2;
    nh_out = NH;

    T hx[NH];
    T hy[NH];
    #pragma unroll
    for (int start = 0; start < CORNERS; ++start) {
        const int end = (start + 1) % CORNERS;
        const int mid = CORNERS + start;
        const T ctrl_z = bezier_edge_ctrl(nz[start], nz[mid], nz[end]);
        if (ctrl_z <= TolParams<T>::PROJECTIVE_Z_MIN) {
            return false;
        }
        hx[2 * start] = lx[start];
        hy[2 * start] = ly[start];
        const bool outward =
            edge_fun_3(lx[start], ly[start], lx[end], ly[end], lx[mid], ly[mid]) <
            static_cast<T>(0.0);
        if (outward) {
            hx[2 * start + 1] = bezier_edge_ctrl(nx[start], nx[mid], nx[end]) / ctrl_z + x_off;
            hy[2 * start + 1] = bezier_edge_ctrl(ny[start], ny[mid], ny[end]) / ctrl_z + y_off;
        } else {
            hx[2 * start + 1] = lx[mid];
            hy[2 * start + 1] = ly[mid];
        }
    }

    if (fallback == RILEY_HIP_HULL_FALLBACK_CONVEX) {
        // cos(20 deg) ~= 0.9396926207859084, cos(180 deg) = -1.0
        constexpr T COS_LOWER = static_cast<T>(0.9396926207859084);
        constexpr T COS_UPPER = static_cast<T>(-1.0);
        bool trigger = false;
        for (int cc = 0; cc < CORNERS; ++cc) {
            const int prev_mid = CORNERS + ((cc + CORNERS - 1) % CORNERS);
            const int next_mid = CORNERS + cc;
            T cos_theta = static_cast<T>(-2.0);
            (void)calc_corner_midside_cos<T>(
                lx[cc], ly[cc], lx[prev_mid], ly[prev_mid], lx[next_mid], ly[next_mid], cos_theta
            );
            if (cos_theta >= COS_LOWER || cos_theta <= COS_UPPER) {
                trigger = true;
                break;
            }
        }
        if (trigger) {
            convexify_hull_in_place<T, NH>(hx, hy);
        }
    }

    #pragma unroll
    for (int ii = 0; ii < NH; ++ii) {
        hull_x[ii] = hx[ii];
        hull_y[ii] = hy[ii];
    }
    return true;
}

template <typename T, int N>
__device__ __forceinline__ void make_adaptive_tessellation(
    const T hull_x[8],
    const T hull_y[8],
    SingleRootHullDevice<T> &out
) {
    out.valid = 1;
    if constexpr (N == 4) {
        out.nh = 4;
        out.cx = static_cast<T>(0.0);
        out.cy = static_cast<T>(0.0);
        #pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            out.hx[ii] = hull_x[ii];
            out.hy[ii] = hull_y[ii];
        }
    } else {
        constexpr int NH = (N == 6) ? 6 : 8;
        out.nh = NH;
        T cx = static_cast<T>(0.0);
        T cy = static_cast<T>(0.0);
        #pragma unroll
        for (int ii = 0; ii < NH; ++ii) {
            out.hx[ii] = hull_x[ii];
            out.hy[ii] = hull_y[ii];
            cx += hull_x[ii];
            cy += hull_y[ii];
        }
        const T inv_nh = static_cast<T>(1.0) / static_cast<T>(NH);
        out.cx = cx * inv_nh;
        out.cy = cy * inv_nh;
    }
}

template <typename T>
__device__ __forceinline__ bool test_single_root_hull(
    const SingleRootHullDevice<T> &hull,
    const uint32_t edge_fun_mode,
    const bool want_seed,
    const T px,
    const T py,
    T &seed_xi_out,
    T &seed_eta_out
) {
    (void)edge_fun_mode;
    if (hull.valid == 0) {
        return true;
    }
    const T eps = hull_scal_inclusion_tol<T>();
    if (hull.nh == 4) {
        const T x0 = hull.hx[0]; const T y0 = hull.hy[0];
        const T x1 = hull.hx[1]; const T y1 = hull.hy[1];
        const T x2 = hull.hx[2]; const T y2 = hull.hy[2];
        const T e0 = edge_fun_3(x0, y0, x1, y1, px, py);
        const T e1 = edge_fun_3(x1, y1, x2, y2, px, py);
        const T e2 = edge_fun_3(x2, y2, x0, y0, px, py);
        if (e0 >= -eps && e1 >= -eps && e2 >= -eps) {
            if (want_seed) {
                const T area = edge_fun_3(x0, y0, x1, y1, x2, y2);
                if (lagomath_gpu::abs_val(area) > TolParams<T>::PROJECTIVE_Z_MIN) {
                    const T inv_area = static_cast<T>(1.0) / area;
                    const T w0 = e1 * inv_area;
                    const T w1 = e2 * inv_area;
                    const T w2 = e0 * inv_area;
                    seed_xi_out = -w0 + w1 + w2;
                    seed_eta_out = -w0 - w1 + w2;
                }
            }
            return true;
        }
        const T x3 = hull.hx[3]; const T y3 = hull.hy[3];
        const T f0 = -e2;
        const T f1 = edge_fun_3(x2, y2, x3, y3, px, py);
        const T f2 = edge_fun_3(x3, y3, x0, y0, px, py);
        if (f0 >= -eps && f1 >= -eps && f2 >= -eps) {
            if (want_seed) {
                const T area = edge_fun_3(x0, y0, x2, y2, x3, y3);
                if (lagomath_gpu::abs_val(area) > TolParams<T>::PROJECTIVE_Z_MIN) {
                    const T inv_area = static_cast<T>(1.0) / area;
                    const T w0 = f1 * inv_area;
                    const T w1 = f2 * inv_area;
                    const T w2 = f0 * inv_area;
                    seed_xi_out = -w0 + w1 - w2;
                    seed_eta_out = -w0 + w1 + w2;
                }
            }
            return true;
        }
        return false;
    }

    const uint8_t nh = hull.nh;
    const T cx = hull.cx;
    const T cy = hull.cy;
    for (uint8_t ii = 0; ii < nh; ++ii) {
        const uint8_t jj = (ii + 1 < nh) ? (ii + 1) : 0u;
        const T xi_pt = hull.hx[ii];
        const T yi_pt = hull.hy[ii];
        const T xj_pt = hull.hx[jj];
        const T yj_pt = hull.hy[jj];
        const T e0 = edge_fun_3(cx, cy, xi_pt, yi_pt, px, py);
        if (e0 < -eps) {
            continue;
        }
        const T e1 = edge_fun_3(xi_pt, yi_pt, xj_pt, yj_pt, px, py);
        if (e1 < -eps) {
            continue;
        }
        const T e2 = edge_fun_3(xj_pt, yj_pt, cx, cy, px, py);
        if (e2 >= -eps) {
            if (want_seed) {
                const T area = edge_fun_3(cx, cy, xi_pt, yi_pt, xj_pt, yj_pt);
                if (lagomath_gpu::abs_val(area) > TolParams<T>::PROJECTIVE_Z_MIN) {
                    const T inv_area = static_cast<T>(1.0) / area;
                    const T w0 = e1 * inv_area;
                    const T w1 = e2 * inv_area;
                    const T w2 = e0 * inv_area;
                    if (nh == 6) {
                        const T tri6_xi[6] = {
                            static_cast<T>(0.0), static_cast<T>(0.5), static_cast<T>(1.0),
                            static_cast<T>(0.5), static_cast<T>(0.0), static_cast<T>(0.0)
                        };
                        const T tri6_eta[6] = {
                            static_cast<T>(0.0), static_cast<T>(0.0), static_cast<T>(0.0),
                            static_cast<T>(0.5), static_cast<T>(1.0), static_cast<T>(0.5)
                        };
                        const T c_p = static_cast<T>(1.0) / static_cast<T>(3.0);
                        seed_xi_out = w0 * c_p + w1 * tri6_xi[ii] + w2 * tri6_xi[jj];
                        seed_eta_out = w0 * c_p + w1 * tri6_eta[ii] + w2 * tri6_eta[jj];
                    } else {
                        const T quad_xi[8] = {
                            static_cast<T>(-1.0), static_cast<T>(0.0), static_cast<T>(1.0),
                            static_cast<T>(1.0), static_cast<T>(1.0), static_cast<T>(0.0),
                            static_cast<T>(-1.0), static_cast<T>(-1.0)
                        };
                        const T quad_eta[8] = {
                            static_cast<T>(-1.0), static_cast<T>(-1.0), static_cast<T>(-1.0),
                            static_cast<T>(0.0), static_cast<T>(1.0), static_cast<T>(1.0),
                            static_cast<T>(1.0), static_cast<T>(0.0)
                        };
                        seed_xi_out = w1 * quad_xi[ii] + w2 * quad_xi[jj];
                        seed_eta_out = w1 * quad_eta[ii] + w2 * quad_eta[jj];
                    }
                }
            }
            return true;
        }
    }
    return false;
}

template <typename T>
__device__ __forceinline__ void prepare_tri3opt_precalc(
    const T nx[3],
    const T ny[3],
    const T nz[3],
    const T signed_area,
    Tri3OptPrecalcDevice<T> &out
) {
    const T inv_area = static_cast<T>(1.0) / signed_area;
    // w0 = edge(1, 2, px, py) * inv_area
    // w1 = edge(2, 0, px, py) * inv_area
    // w2 = edge(0, 1, px, py) * inv_area
    const int i0[3] = { 1, 2, 0 };
    const int i1[3] = { 2, 0, 1 };
    #pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
        const T x0 = nx[i0[kk]];
        const T y0 = ny[i0[kk]];
        const T x1 = nx[i1[kk]];
        const T y1 = ny[i1[kk]];
        const T dy = y1 - y0;
        const T dx = x1 - x0;
        out.edge_a[kk] = dy * inv_area;
        out.edge_b[kk] = -dx * inv_area;
        out.edge_c[kk] = (y0 * dx - x0 * dy) * inv_area;
        out.inv_z[kk] = static_cast<T>(1.0) / nz[kk];
    }
}

template <typename T>
__device__ __forceinline__ bool solve_tri3opt_precalc(
    const Tri3OptPrecalcDevice<T> &pre,
    const T pixel_x,
    const T pixel_y,
    T weights_out[3],
    T &inv_z_out,
    T &xi_out,
    T &eta_out
) {
    const T w0 = fma(pre.edge_a[0], pixel_x, fma(pre.edge_b[0], pixel_y, pre.edge_c[0]));
    const T edge_tol = -TolParams<T>::TRI_WEIGHT_INCLUSION;
    if (w0 < edge_tol) {
        return false;
    }
    const T w1 = fma(pre.edge_a[1], pixel_x, fma(pre.edge_b[1], pixel_y, pre.edge_c[1]));
    if (w1 < edge_tol) {
        return false;
    }
    const T w2 = fma(pre.edge_a[2], pixel_x, fma(pre.edge_b[2], pixel_y, pre.edge_c[2]));
    if (w2 < edge_tol) {
        return false;
    }

    const T inv_z = fma(w0, pre.inv_z[0], fma(w1, pre.inv_z[1], w2 * pre.inv_z[2]));
    if (inv_z <= static_cast<T>(0.0)) {
        return false;
    }

    weights_out[0] = w0;
    weights_out[1] = w1;
    weights_out[2] = w2;
    inv_z_out = inv_z;
    const T z_interp = static_cast<T>(1.0) / inv_z;
    xi_out = (w1 * pre.inv_z[1]) * z_interp;
    eta_out = (w2 * pre.inv_z[2]) * z_interp;
    return true;
}

} // namespace riley_gpu

#endif // RILEY_HULLADAPTIVE_HIP_HPP
