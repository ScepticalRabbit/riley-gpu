// --------------------------------------------------------------------------------------
// Riley GPU: Geometry Kernels & Newton Solvers (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_GEOMETRYKERNELS_HIP_HPP
#define RILEY_GEOMETRYKERNELS_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include <type_traits>
#include "lagomath_hip.hpp"
#include "luca_hip.hpp"

#ifndef RILEY_HIP_NEWTON_ROBUST
#define RILEY_HIP_NEWTON_ROBUST 0
#endif

#ifndef RILEY_HIP_TOL_FAST
#define RILEY_HIP_TOL_FAST 0
#endif

namespace riley_gpu {

template <typename T>
struct TolParams {
    static constexpr T TRI_WEIGHT_INCLUSION =
        std::is_same<T, double>::value ? static_cast<T>(1e-9) : static_cast<T>(1e-6);
    static constexpr T BEHIND_CAMERA_Z = static_cast<T>(1e-3);
    static constexpr T TRI3_SIGNED_AREA =
        std::is_same<T, double>::value ? static_cast<T>(1e-6) : static_cast<T>(1e-5);
    static constexpr T PROJECTIVE_Z_MIN =
        std::is_same<T, double>::value ? static_cast<T>(1e-12) : static_cast<T>(1e-9);
    static constexpr T NEWTON_NORM_RESID =
        std::is_same<T, double>::value
            ? static_cast<T>(RILEY_HIP_TOL_FAST ? 3e-10 : 3e-11)
            : static_cast<T>(1.5e-5);
    static constexpr T NEWTON_STAG_NORM_RESID =
        std::is_same<T, double>::value ? static_cast<T>(1e-10) : static_cast<T>(7.5e-5);
    static constexpr T NEWTON_REL_DET =
        std::is_same<T, double>::value ? static_cast<T>(1e-12) : static_cast<T>(1e-6);
    static constexpr T NEWTON_PARA_DOM =
        std::is_same<T, double>::value ? static_cast<T>(1e-9) : static_cast<T>(5e-5);
    static constexpr T NEWTON_STEP_ABS =
        std::is_same<T, double>::value ? static_cast<T>(1e-12) : static_cast<T>(2e-6);
    static constexpr T NEWTON_STEP_REL =
        std::is_same<T, double>::value ? static_cast<T>(1e-12) : static_cast<T>(2e-6);
    static constexpr T NEWTON_MAX_PARA_STEP = static_cast<T>(0.5);
    static constexpr T DEPTH_BUFF_INV_Z_CMP =
        std::is_same<T, double>::value ? static_cast<T>(1e-12) : static_cast<T>(1e-8);
};

template <typename T>
__device__ __forceinline__ T edge_fun_3(
    const T x0,
    const T y0,
    const T x1,
    const T y1,
    const T px,
    const T py
) {
    return (px - x0) * (y1 - y0) - (py - y0) * (x1 - x0);
}

template <typename T, int N>
__device__ __forceinline__ bool is_in_para_dom(
    const T xi,
    const T eta,
    const T eps
) {
    if constexpr (N == 3 || N == 6) {
        return xi >= -eps && eta >= -eps && (xi + eta) <= (static_cast<T>(1.0) + eps);
    } else {
        const T limit = static_cast<T>(1.0) + eps;
        return xi >= -limit && xi <= limit && eta >= -limit && eta <= limit;
    }
}

template <typename T>
__device__ __forceinline__ bool solve_tri3_hyperb(
    const T node_x[3],
    const T node_y[3],
    const T node_z[3],
    const T pixel_x,
    const T pixel_y,
    T weights_out[3],
    T &inv_z_out,
    T &xi_out,
    T &eta_out
) {
    const T area = edge_fun_3(
        node_x[0],
        node_y[0],
        node_x[1],
        node_y[1],
        node_x[2],
        node_y[2]
    );
    if (area <= TolParams<T>::TRI3_SIGNED_AREA) {
        return false;
    }
    const T inv_area = static_cast<T>(1.0) / area;
    const T w0 = edge_fun_3(
        node_x[1], node_y[1], node_x[2], node_y[2], pixel_x, pixel_y
    ) * inv_area;
    const T w1 = edge_fun_3(
        node_x[2], node_y[2], node_x[0], node_y[0], pixel_x, pixel_y
    ) * inv_area;
    const T w2 = edge_fun_3(
        node_x[0], node_y[0], node_x[1], node_y[1], pixel_x, pixel_y
    ) * inv_area;

    const T edge_tol = -TolParams<T>::TRI_WEIGHT_INCLUSION;
    if (w0 < edge_tol || w1 < edge_tol || w2 < edge_tol) {
        return false;
    }

    weights_out[0] = w0;
    weights_out[1] = w1;
    weights_out[2] = w2;

    const T wz0 = w0 / node_z[0];
    const T wz1 = w1 / node_z[1];
    const T wz2 = w2 / node_z[2];
    const T inv_z = wz0 + wz1 + wz2;
    if (inv_z <= static_cast<T>(0.0)) {
        return false;
    }

    inv_z_out = inv_z;
    const T z_interp = static_cast<T>(1.0) / inv_z;
    xi_out = wz1 * z_interp;
    eta_out = wz2 * z_interp;
    return true;
}

template <typename T, int N, int ITER_MAX, bool NEED_NORM_RESID = true>
__device__ __forceinline__ bool solve_high_ord_newton_seeded(
    const T node_x[N],
    const T node_y[N],
    const T node_w[N],
    const T pixel_x,
    const T pixel_y,
    const T x_offset,
    const T y_offset,
    const T xi_seed,
    const T eta_seed,
    const bool use_progress_rule,
    T weights_out[N],
    T &inv_z_out,
    T &xi_out,
    T &eta_out,
    T &norm_resid_out
) {
    const T targ_x = pixel_x - x_offset;
    const T targ_y = pixel_y - y_offset;

    const T strict_resid_norm_tol = TolParams<T>::NEWTON_NORM_RESID;
    const T relaxed_resid_norm_tol = TolParams<T>::NEWTON_STAG_NORM_RESID;
    const T abs_det_tol = TolParams<T>::NEWTON_REL_DET;
    const T rel_det_tol_sq = abs_det_tol * abs_det_tol;
    const T eps = TolParams<T>::NEWTON_PARA_DOM;
    const T step_abs = TolParams<T>::NEWTON_STEP_ABS;
    const T step_rel = TolParams<T>::NEWTON_STEP_REL;
    const T max_para_step = TolParams<T>::NEWTON_MAX_PARA_STEP;

    constexpr bool ROBUST_MODE = (RILEY_HIP_NEWTON_ROBUST != 0);
    constexpr bool USE_COMPWISE_RESID = (!ROBUST_MODE) && std::is_same<T, double>::value;
    constexpr bool USE_RELAXED_RESID = ROBUST_MODE || std::is_same<T, float>::value;
    constexpr bool LIM_PARA_STEP = ROBUST_MODE || std::is_same<T, float>::value;

    T xi = xi_seed;
    T eta = eta_seed;
    T xi_prev = xi;
    T eta_prev = eta;
    T xi_two_back = static_cast<T>(0.0);
    T eta_two_back = static_cast<T>(0.0);
    bool has_two_back = false;

    // NewtonProgress stagnation checkpointing for multiroot_robust in f64 fast mode.
    constexpr int GUARANTEED_ITERS = 16;
    constexpr int CHECKPOINT_WINDOW = 8;
    constexpr T MIN_IMPROVEMENT = static_cast<T>(0.25);
    const bool enable_progress =
        (!ROBUST_MODE) && std::is_same<T, double>::value && use_progress_rule;
    T checkpoint_resid = static_cast<T>(1e30);

    T term_x[N];
    T term_y[N];
    #pragma unroll
    for (int nn = 0; nn < N; ++nn) {
        term_x[nn] = fma(targ_x, node_w[nn], -node_x[nn]);
        term_y[nn] = fma(targ_y, node_w[nn], -node_y[nn]);
    }

    T deriv_xi[N];
    T deriv_eta[N];

    for (int ii = 0; ii < ITER_MAX; ++ii) {
        luca_gpu::eval_shape_func<T, N>(xi, eta, weights_out, deriv_xi, deriv_eta);

        T resid_x = static_cast<T>(0.0);
        T resid_y = static_cast<T>(0.0);
        T interp_w = static_cast<T>(0.0);
        T jac_11 = static_cast<T>(0.0);
        T jac_12 = static_cast<T>(0.0);
        T jac_21 = static_cast<T>(0.0);
        T jac_22 = static_cast<T>(0.0);

        #pragma unroll
        for (int nn = 0; nn < N; ++nn) {
            resid_x = fma(weights_out[nn], term_x[nn], resid_x);
            resid_y = fma(weights_out[nn], term_y[nn], resid_y);
            interp_w = fma(weights_out[nn], node_w[nn], interp_w);
            jac_11 = fma(deriv_xi[nn], term_x[nn], jac_11);
            jac_12 = fma(deriv_eta[nn], term_x[nn], jac_12);
            jac_21 = fma(deriv_xi[nn], term_y[nn], jac_21);
            jac_22 = fma(deriv_eta[nn], term_y[nn], jac_22);
        }

        if constexpr (ROBUST_MODE) {
            if (!isfinite(resid_x) || !isfinite(resid_y) || !isfinite(interp_w) ||
                !isfinite(jac_11) || !isfinite(jac_12) ||
                !isfinite(jac_21) || !isfinite(jac_22))
            {
                return false;
            }
        }

        const T w_abs = lagomath_gpu::abs_val(interp_w);
        const T strict_w_scaled_tol = w_abs * strict_resid_norm_tol;
        const T resid_sq = resid_x * resid_x + resid_y * resid_y;

        bool strict_resid = false;
        if constexpr (USE_COMPWISE_RESID) {
            strict_resid =
                w_abs > static_cast<T>(0.0) &&
                lagomath_gpu::abs_val(resid_x) <= strict_w_scaled_tol &&
                lagomath_gpu::abs_val(resid_y) <= strict_w_scaled_tol;
        } else {
            strict_resid =
                w_abs > static_cast<T>(0.0) &&
                resid_sq <= strict_w_scaled_tol * strict_w_scaled_tol;
        }

        if (strict_resid) {
            if (!is_in_para_dom<T, N>(xi, eta, eps) || interp_w <= static_cast<T>(0.0)) {
                return false;
            }
            inv_z_out = static_cast<T>(1.0) / interp_w;
            xi_out = xi;
            eta_out = eta;
            if constexpr (NEED_NORM_RESID) {
                norm_resid_out = sqrt(resid_sq) / w_abs;
            }
            return true;
        }

        if (enable_progress && w_abs > static_cast<T>(0.0)) {
            const T cur_norm = sqrt(resid_sq) / w_abs;
            const int iter_num = ii + 1;
            if (iter_num == GUARANTEED_ITERS - CHECKPOINT_WINDOW) {
                checkpoint_resid = cur_norm;
            } else if (iter_num >= GUARANTEED_ITERS &&
                       ((iter_num - GUARANTEED_ITERS) % CHECKPOINT_WINDOW) == 0)
            {
                if (cur_norm > checkpoint_resid * (static_cast<T>(1.0) - MIN_IMPROVEMENT)) {
                    return false;
                }
                checkpoint_resid = cur_norm;
            }
        }

        if (ii + 1 == ITER_MAX) {
            break;
        }

        const T det = fma(jac_11, jac_22, -(jac_12 * jac_21));
        if constexpr (ROBUST_MODE) {
            const T col_xi_sq = fma(jac_11, jac_11, jac_21 * jac_21);
            const T col_eta_sq = fma(jac_12, jac_12, jac_22 * jac_22);
            if (!isfinite(det) || det * det <= rel_det_tol_sq * col_xi_sq * col_eta_sq) {
                return false;
            }
        } else {
            if (lagomath_gpu::abs_val(det) <= abs_det_tol) {
                return false;
            }
        }

        const T inv_det = static_cast<T>(1.0) / det;
        T step_xi = inv_det * fma(jac_22, resid_x, -(jac_12 * resid_y));
        T step_eta = inv_det * fma(jac_11, resid_y, -(jac_21 * resid_x));

        if constexpr (USE_RELAXED_RESID) {
            const T relaxed_w_scaled_tol = w_abs * relaxed_resid_norm_tol;
            const bool relaxed_resid =
                w_abs > static_cast<T>(0.0) &&
                resid_sq <= relaxed_w_scaled_tol * relaxed_w_scaled_tol;

            const T step_tol_xi =
                step_abs + step_rel * lagomath_gpu::max_val(
                    lagomath_gpu::abs_val(xi), static_cast<T>(1.0)
                );
            const T step_tol_eta =
                step_abs + step_rel * lagomath_gpu::max_val(
                    lagomath_gpu::abs_val(eta), static_cast<T>(1.0)
                );
            const bool met_step =
                lagomath_gpu::abs_val(step_xi) <= step_tol_xi &&
                lagomath_gpu::abs_val(step_eta) <= step_tol_eta;

            if (met_step && relaxed_resid) {
                if (!is_in_para_dom<T, N>(xi, eta, eps) ||
                    interp_w <= static_cast<T>(0.0))
                {
                    return false;
                }
                inv_z_out = static_cast<T>(1.0) / interp_w;
                xi_out = xi;
                eta_out = eta;
                if constexpr (NEED_NORM_RESID) {
                    norm_resid_out = sqrt(resid_sq) / w_abs;
                }
                return true;
            }
        }

        if constexpr (LIM_PARA_STEP) {
            const T max_comp = lagomath_gpu::max_val(
                lagomath_gpu::abs_val(step_xi),
                lagomath_gpu::abs_val(step_eta)
            );
            if (max_comp > max_para_step) {
                const T step_scale = max_para_step / max_comp;
                step_xi *= step_scale;
                step_eta *= step_scale;
            }
        }

        T next_xi = xi - step_xi;
        T next_eta = eta - step_eta;
        if constexpr (ROBUST_MODE) {
            if (has_two_back) {
                const T d_osc_x = lagomath_gpu::abs_val(next_xi - xi_two_back);
                const T d_osc_y = lagomath_gpu::abs_val(next_eta - eta_two_back);
                if (d_osc_x <= step_abs && d_osc_y <= step_abs) {
                    next_xi = static_cast<T>(0.5) * (xi + next_xi);
                    next_eta = static_cast<T>(0.5) * (eta + next_eta);
                }
            }
            if (ii >= 1) {
                xi_two_back = xi_prev;
                eta_two_back = eta_prev;
                has_two_back = true;
            }
            xi_prev = xi;
            eta_prev = eta;
        }
        xi = next_xi;
        eta = next_eta;
    }

    return false;
}

template <typename T, int N, int ITER_MAX>
__device__ __forceinline__ bool solve_high_ord_newton(
    const T node_x[N],
    const T node_y[N],
    const T node_w[N],
    const T pixel_x,
    const T pixel_y,
    const T x_offset,
    const T y_offset,
    const T xi_seed,
    const T eta_seed,
    T weights_out[N],
    T &inv_z_out,
    T &xi_out,
    T &eta_out
) {
    T norm_resid = static_cast<T>(0.0);
    return solve_high_ord_newton_seeded<T, N, ITER_MAX, false>(
        node_x, node_y, node_w,
        pixel_x, pixel_y, x_offset, y_offset,
        xi_seed, eta_seed,
        false,
        weights_out, inv_z_out, xi_out, eta_out, norm_resid
    );
}

} // namespace riley_gpu

#endif // RILEY_GEOMETRYKERNELS_HIP_HPP
