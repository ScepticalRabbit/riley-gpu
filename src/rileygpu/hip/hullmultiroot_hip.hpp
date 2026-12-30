// --------------------------------------------------------------------------------------
// Riley GPU: 4-Patch Bezier Subdivision & Sottile-Zhu Injectivity Certificate (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_HULLMULTIROOT_HIP_HPP
#define RILEY_HULLMULTIROOT_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include <type_traits>
#include "riley_hip.h"
#include "lagomath_hip.hpp"
#include "luca_hip.hpp"
#include "geometrykernels_hip.hpp"
#include "elemfacing_hip.hpp"
#include "hulladaptive_hip.hpp"

namespace riley_gpu {

template <typename T>
struct BezierLeafDevice {
    uint8_t count;
    uint8_t injective;
    T x[9];
    T y[9];
    T tol_edge[9];
    HullEdge<T> edges[9];
    T bbox[4];
};

template <typename T>
struct MultiRootLeavesDevice {
    uint8_t valid;
    uint8_t injective_mask;
    BezierLeafDevice<T> leaves[4];
};

struct BezierPatchRegion {
    double origin[2];
    double axis_u[2];
    double axis_v[2];
};

__device__ __forceinline__ BezierPatchRegion fixed_child_region(
    const int N,
    const int child_idx
) {
    if (N == 6) {
        constexpr BezierPatchRegion tri_regions[4] = {
            { { 0.0, 0.0 }, { 0.5, 0.0 }, { 0.0, 0.5 } },
            { { 0.5, 0.0 }, { 0.5, 0.0 }, { 0.0, 0.5 } },
            { { 0.0, 0.5 }, { 0.5, 0.0 }, { 0.0, 0.5 } },
            { { 0.5, 0.0 }, { 0.0, 0.5 }, { -0.5, 0.5 } }
        };
        return tri_regions[child_idx];
    }
    const double u = ((child_idx & 1) == 0) ? -0.5 : 0.5;
    const double v = (child_idx < 2) ? -0.5 : 0.5;
    return { { u, v }, { 0.5, 0.0 }, { 0.0, 0.5 } };
}

__device__ __forceinline__ int solzhu_orient(
    const int a0, const int a1,
    const int b0, const int b1,
    const int c0, const int c1
) {
    return (b0 - a0) * (c1 - a1) - (b1 - a1) * (c0 - a0);
}

template <int N>
__device__ __forceinline__ bool is_injective_solzhu(
    const double ctrl_x[bernstein_control_count<N>()],
    const double ctrl_y[bernstein_control_count<N>()],
    const double ctrl_z[bernstein_control_count<N>()],
    const double parent_scale[3]
) {
    constexpr int K = bernstein_control_count<N>();
    double scale[3] = { parent_scale[0], parent_scale[1], parent_scale[2] };
    for (int ii = 0; ii < K; ++ii) {
        const double ax = fabs(ctrl_x[ii]);
        const double ay = fabs(ctrl_y[ii]);
        const double az = fabs(ctrl_z[ii]);
        if (ax > scale[0]) scale[0] = ax;
        if (ay > scale[1]) scale[1] = ay;
        if (az > scale[2]) scale[2] = az;
    }
    if (!(scale[0] < 1.2676506002282294e30 &&
          scale[1] < 1.2676506002282294e30 &&
          scale[2] < 1.2676506002282294e30))
    {
        return false;
    }

    constexpr double EPS_F64 = 2.2204460492503131e-16;
    const double depth_margin = 2048.0 * EPS_F64 * scale[2];
    const double near_z = 1e-12;
    for (int ii = 0; ii < K; ++ii) {
        if (!(ctrl_z[ii] > near_z + depth_margin)) {
            return false;
        }
    }

    int lat_u[9];
    int lat_v[9];
    if constexpr (N == 6) {
        const int u[6] = { 0, 2, 0, 1, 1, 0 };
        const int v[6] = { 0, 0, 2, 0, 1, 1 };
        for (int ii = 0; ii < 6; ++ii) { lat_u[ii] = u[ii]; lat_v[ii] = v[ii]; }
    } else if constexpr (N == 4) {
        const int u[4] = { 0, 1, 1, 0 };
        const int v[4] = { 0, 0, 1, 1 };
        for (int ii = 0; ii < 4; ++ii) { lat_u[ii] = u[ii]; lat_v[ii] = v[ii]; }
    } else {
        const int u[9] = { 0, 2, 2, 0, 1, 2, 1, 0, 1 };
        const int v[9] = { 0, 0, 2, 2, 0, 1, 2, 1, 1 };
        for (int ii = 0; ii < 9; ++ii) { lat_u[ii] = u[ii]; lat_v[ii] = v[ii]; }
    }

    const double margin = 32768.0 * EPS_F64 * scale[0] * scale[1] * scale[2];
    bool first = true;
    bool reflected = false;
    for (int ii = 0; ii < K; ++ii) {
        for (int jj = ii + 1; jj < K; ++jj) {
            for (int kk = jj + 1; kk < K; ++kk) {
                const int sgn = solzhu_orient(
                    lat_u[ii], lat_v[ii], lat_u[jj], lat_v[jj], lat_u[kk], lat_v[kk]
                );
                if (sgn == 0) {
                    continue;
                }
                const int a_id = ii;
                const int b_id = (sgn > 0) ? jj : kk;
                const int c_id = (sgn > 0) ? kk : jj;

                const double det =
                    ctrl_x[a_id] * (ctrl_y[b_id] * ctrl_z[c_id] - ctrl_z[b_id] * ctrl_y[c_id]) +
                    ctrl_y[a_id] * (ctrl_z[b_id] * ctrl_x[c_id] - ctrl_x[b_id] * ctrl_z[c_id]) +
                    ctrl_z[a_id] * (ctrl_x[b_id] * ctrl_y[c_id] - ctrl_y[b_id] * ctrl_x[c_id]);
                if (!(fabs(det) > margin)) {
                    return false;
                }
                if (first) {
                    reflected = (det < 0.0);
                    first = false;
                } else if ((det < 0.0) != reflected) {
                    return false;
                }
            }
        }
    }
    return true;
}

template <typename T>
__device__ __forceinline__ void convex_hull_from_points(
    const T pts_x_in[9],
    const T pts_y_in[9],
    const int n_pts,
    T out_x[9],
    T out_y[9],
    uint8_t &count_out
) {
    T px[9];
    T py[9];
    for (int ii = 0; ii < n_pts; ++ii) {
        px[ii] = pts_x_in[ii];
        py[ii] = pts_y_in[ii];
    }

    // Insertion sort lexicographically by (x, y).
    for (int ii = 1; ii < n_pts; ++ii) {
        const T kx = px[ii];
        const T ky = py[ii];
        int jj = ii - 1;
        while (jj >= 0 && (px[jj] > kx || (px[jj] == kx && py[jj] > ky))) {
            px[jj + 1] = px[jj];
            py[jj + 1] = py[jj];
            --jj;
        }
        px[jj + 1] = kx;
        py[jj + 1] = ky;
    }

    T ch_x[18];
    T ch_y[18];
    int count = 0;
    auto cross3 = [](const T ax, const T ay, const T bx, const T by, const T cx, const T cy) {
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
    };

    for (int ii = 0; ii < n_pts; ++ii) {
        while (count >= 2 &&
               cross3(ch_x[count - 2], ch_y[count - 2],
                      ch_x[count - 1], ch_y[count - 1],
                      px[ii], py[ii]) <= static_cast<T>(0.0))
        {
            --count;
        }
        ch_x[count] = px[ii];
        ch_y[count] = py[ii];
        ++count;
    }
    const int lower_count = count;
    for (int ii = n_pts - 1; ii >= 0; --ii) {
        while (count > lower_count &&
               cross3(ch_x[count - 2], ch_y[count - 2],
                      ch_x[count - 1], ch_y[count - 1],
                      px[ii], py[ii]) <= static_cast<T>(0.0))
        {
            --count;
        }
        ch_x[count] = px[ii];
        ch_y[count] = py[ii];
        ++count;
    }
    if (count > 1) {
        --count;
    }

    if (count < 3) {
        const T pad = lagomath_gpu::max_val(
            static_cast<T>(0.5),
            hull_scal_inclusion_tol<T>()
        );
        const T min_x = px[0] - pad;
        const T max_x = px[n_pts - 1] + pad;
        T min_y = py[0];
        T max_y = py[0];
        for (int ii = 1; ii < n_pts; ++ii) {
            min_y = lagomath_gpu::min_val(min_y, py[ii]);
            max_y = lagomath_gpu::max_val(max_y, py[ii]);
        }
        out_x[0] = min_x; out_y[0] = min_y - pad;
        out_x[1] = min_x; out_y[1] = max_y + pad;
        out_x[2] = max_x; out_y[2] = max_y + pad;
        out_x[3] = max_x; out_y[3] = min_y - pad;
        count_out = 4;
        return;
    }

    // Reverse to match edge_fun_3 CW winding.
    for (int nn = 0; nn < count; ++nn) {
        out_x[nn] = ch_x[count - 1 - nn];
        out_y[nn] = ch_y[count - 1 - nn];
    }
    count_out = static_cast<uint8_t>(count);
}

template <typename T, int N>
__device__ __forceinline__ void prepare_four_bezier_leaves(
    const luca_gpu::CameraDeviceParams<T> &camera,
    const T nx[N],
    const T ny[N],
    const T nz[N],
    const uint32_t patch_certificate,
    MultiRootLeavesDevice<T> &out
) {
    constexpr int K = bernstein_control_count<N>();
    const bool use_solzhu =
        std::is_same<T, double>::value &&
        (patch_certificate == RILEY_HIP_PATCH_CERT_SOLZHU);

    double parent_scale[3] = { 1e-30, 1e-30, 1e-30 };
    if (use_solzhu) {
        for (int ii = 0; ii < N; ++ii) {
            const double ax = fabs(static_cast<double>(nx[ii]));
            const double ay = fabs(static_cast<double>(ny[ii]));
            const double az = fabs(static_cast<double>(nz[ii]));
            if (ax > parent_scale[0]) parent_scale[0] = ax;
            if (ay > parent_scale[1]) parent_scale[1] = ay;
            if (az > parent_scale[2]) parent_scale[2] = az;
        }
    }

    out.valid = 1;
    out.injective_mask = 0;

    const T x_off = camera.principal_point_x;
    const T y_off = camera.principal_point_y;
    const T near_z = TolParams<T>::PROJECTIVE_Z_MIN;
    const T halo_f = static_cast<T>(camera.psf_halo_px);

    for (int child_idx = 0; child_idx < 4; ++child_idx) {
        const BezierPatchRegion region = fixed_child_region(N, child_idx);

        T child_x[N];
        T child_y[N];
        T child_z[N];
        for (int ii = 0; ii < N; ++ii) {
            T node_u = static_cast<T>(0.0);
            T node_v = static_cast<T>(0.0);
            if constexpr (N == 6) {
                constexpr T tu[6] = { 0, 1, 0, 0.5, 0.5, 0 };
                constexpr T tv[6] = { 0, 0, 1, 0, 0.5, 0.5 };
                node_u = tu[ii];
                node_v = tv[ii];
            } else {
                constexpr T qu[9] = { -1, 1, 1, -1, 0, 1, 0, -1, 0 };
                constexpr T qv[9] = { -1, -1, 1, 1, -1, 0, 1, 0, 0 };
                node_u = qu[ii];
                node_v = qv[ii];
            }
            const T u = static_cast<T>(
                region.origin[0] + region.axis_u[0] * node_u + region.axis_v[0] * node_v
            );
            const T v = static_cast<T>(
                region.origin[1] + region.axis_u[1] * node_u + region.axis_v[1] * node_v
            );

            T w[N], du[N], dv[N];
            luca_gpu::eval_shape_func<T, N>(u, v, w, du, dv);
            T cx = static_cast<T>(0.0);
            T cy = static_cast<T>(0.0);
            T cz = static_cast<T>(0.0);
            #pragma unroll
            for (int nn = 0; nn < N; ++nn) {
                cx += w[nn] * nx[nn];
                cy += w[nn] * ny[nn];
                cz += w[nn] * nz[nn];
            }
            child_x[ii] = cx;
            child_y[ii] = cy;
            child_z[ii] = cz;
        }

        T ctrl_x[K];
        T ctrl_y[K];
        T ctrl_z[K];
        bernstein_control_axis<T, N>(child_x, ctrl_x);
        bernstein_control_axis<T, N>(child_y, ctrl_y);
        bernstein_control_axis<T, N>(child_z, ctrl_z);

        bool injective = false;
        if (use_solzhu) {
            double dx[K], dy[K], dz[K];
            for (int kk = 0; kk < K; ++kk) {
                dx[kk] = static_cast<double>(ctrl_x[kk]);
                dy[kk] = static_cast<double>(ctrl_y[kk]);
                dz[kk] = static_cast<double>(ctrl_z[kk]);
            }
            injective = is_injective_solzhu<N>(dx, dy, dz, parent_scale);
        }

        BezierLeafDevice<T> &leaf = out.leaves[child_idx];
        leaf.injective = injective ? 1u : 0u;
        if (injective) {
            out.injective_mask |= static_cast<uint8_t>(1u << child_idx);
        }

        T pts_x[9];
        T pts_y[9];
        bool all_pos = true;
        for (int kk = 0; kk < K; ++kk) {
            if (ctrl_z[kk] <= near_z) {
                all_pos = false;
            } else {
                pts_x[kk] = ctrl_x[kk] / ctrl_z[kk] + x_off;
                pts_y[kk] = ctrl_y[kk] / ctrl_z[kk] + y_off;
            }
        }

        if (all_pos) {
            convex_hull_from_points<T>(pts_x, pts_y, K, leaf.x, leaf.y, leaf.count);
        } else {
            // Clip positive-depth control polytope at near_z against sensor bounds.
            T bx_min = static_cast<T>(1e30);
            T bx_max = static_cast<T>(-1e30);
            T by_min = static_cast<T>(1e30);
            T by_max = static_cast<T>(-1e30);
            bool has_pt = false;
            for (int ii = 0; ii < K; ++ii) {
                if (ctrl_z[ii] > near_z) {
                    bx_min = lagomath_gpu::min_val(bx_min, pts_x[ii]);
                    bx_max = lagomath_gpu::max_val(bx_max, pts_x[ii]);
                    by_min = lagomath_gpu::min_val(by_min, pts_y[ii]);
                    by_max = lagomath_gpu::max_val(by_max, pts_y[ii]);
                    has_pt = true;
                }
                for (int jj = ii + 1; jj < K; ++jj) {
                    if ((ctrl_z[ii] > near_z) == (ctrl_z[jj] > near_z)) {
                        continue;
                    }
                    const T t = (near_z - ctrl_z[ii]) / (ctrl_z[jj] - ctrl_z[ii]);
                    const T ix = (ctrl_x[ii] + t * (ctrl_x[jj] - ctrl_x[ii])) / near_z + x_off;
                    const T iy = (ctrl_y[ii] + t * (ctrl_y[jj] - ctrl_y[ii])) / near_z + y_off;
                    bx_min = lagomath_gpu::min_val(bx_min, ix);
                    bx_max = lagomath_gpu::max_val(bx_max, ix);
                    by_min = lagomath_gpu::min_val(by_min, iy);
                    by_max = lagomath_gpu::max_val(by_max, iy);
                    has_pt = true;
                }
            }
            const T s_xmin = camera.has_ideal_sensor_bounds ? camera.ideal_sensor_x_min : -halo_f;
            const T s_xmax = camera.has_ideal_sensor_bounds
                ? camera.ideal_sensor_x_max
                : (static_cast<T>(camera.pixels_num_x) + halo_f);
            const T s_ymin = camera.has_ideal_sensor_bounds ? camera.ideal_sensor_y_min : -halo_f;
            const T s_ymax = camera.has_ideal_sensor_bounds
                ? camera.ideal_sensor_y_max
                : (static_cast<T>(camera.pixels_num_y) + halo_f);

            bx_min = lagomath_gpu::max_val(bx_min, s_xmin);
            bx_max = lagomath_gpu::min_val(bx_max, s_xmax);
            by_min = lagomath_gpu::max_val(by_min, s_ymin);
            by_max = lagomath_gpu::min_val(by_max, s_ymax);
            if (!has_pt || bx_min > bx_max || by_min > by_max) {
                leaf.count = 0;
            } else {
                leaf.x[0] = bx_min; leaf.y[0] = by_min;
                leaf.x[1] = bx_min; leaf.y[1] = by_max;
                leaf.x[2] = bx_max; leaf.y[2] = by_max;
                leaf.x[3] = bx_max; leaf.y[3] = by_min;
                leaf.count = 4;
            }
        }

        if (leaf.count >= 3) {
            T b0 = static_cast<T>(1e30);
            T b1 = static_cast<T>(-1e30);
            T b2 = static_cast<T>(1e30);
            T b3 = static_cast<T>(-1e30);
            T max_tol = static_cast<T>(0.0);
            const T scal_tol = hull_scal_inclusion_tol<T>();
            for (uint8_t ii = 0; ii < leaf.count; ++ii) {
                const uint8_t jj = static_cast<uint8_t>((ii + 1) % leaf.count);
                const T dx = leaf.x[jj] - leaf.x[ii];
                const T dy = leaf.y[jj] - leaf.y[ii];
                const T te = scal_tol * sqrt(dx * dx + dy * dy);
                leaf.tol_edge[ii] = te;
                leaf.edges[ii].init(leaf.x[ii], leaf.y[ii], leaf.x[jj], leaf.y[jj], te);
                b0 = lagomath_gpu::min_val(b0, leaf.x[ii]);
                b1 = lagomath_gpu::max_val(b1, leaf.x[ii]);
                b2 = lagomath_gpu::min_val(b2, leaf.y[ii]);
                b3 = lagomath_gpu::max_val(b3, leaf.y[ii]);
                max_tol = lagomath_gpu::max_val(max_tol, te);
            }
            leaf.bbox[0] = b0 - max_tol;
            leaf.bbox[1] = b1 + max_tol;
            leaf.bbox[2] = b2 - max_tol;
            leaf.bbox[3] = b3 + max_tol;
        } else {
            leaf.bbox[0] = static_cast<T>(1.0);
            leaf.bbox[1] = static_cast<T>(-1.0);
            leaf.bbox[2] = static_cast<T>(1.0);
            leaf.bbox[3] = static_cast<T>(-1.0);
        }
    }
}

template <typename T>
__device__ __forceinline__ uint8_t eval_multiroot_child_mask(
    const MultiRootLeavesDevice<T> &mr,
    const uint32_t edge_fun_mode,
    const T px,
    const T py
) {
    if (mr.valid == 0) {
        return 0x0Fu;
    }
    uint8_t mask = 0;
    for (int ii = 0; ii < 4; ++ii) {
        const BezierLeafDevice<T> &leaf = mr.leaves[ii];
        if (leaf.count < 3) {
            continue;
        }
        if (px < leaf.bbox[0] || px > leaf.bbox[1] ||
            py < leaf.bbox[2] || py > leaf.bbox[3])
        {
            continue;
        }
        bool inside = true;
        if (edge_fun_mode == RILEY_HIP_EDGE_PRE_CALC) {
            for (uint8_t ee = 0; ee < leaf.count; ++ee) {
                if (leaf.edges[ee].eval(px, py) < static_cast<T>(0.0)) {
                    inside = false;
                    break;
                }
            }
        } else {
            for (uint8_t ee = 0; ee < leaf.count; ++ee) {
                const uint8_t nxt = static_cast<uint8_t>((ee + 1) % leaf.count);
                const T val = edge_fun_3(
                    leaf.x[ee], leaf.y[ee], leaf.x[nxt], leaf.y[nxt], px, py
                );
                if (val < -leaf.tol_edge[ee]) {
                    inside = false;
                    break;
                }
            }
        }
        if (inside) {
            mask |= static_cast<uint8_t>(1u << ii);
        }
    }
    return mask;
}

template <typename T, int N>
__device__ __forceinline__ uint8_t retire_solzhu_child(
    const uint8_t remaining,
    const uint8_t unique_mask,
    const T xi,
    const T eta,
    const T norm_resid
) {
    if ((remaining & unique_mask) == 0 ||
        !(norm_resid <= TolParams<T>::NEWTON_NORM_RESID * static_cast<T>(0.01)))
    {
        return remaining;
    }
    constexpr T MARGIN = static_cast<T>(0.001);
    uint8_t child = 0;
    if constexpr (N == 6) {
        const T d_outer = lagomath_gpu::min_val(
            xi, lagomath_gpu::min_val(eta, static_cast<T>(1.0) - xi - eta)
        );
        const T d_inner = lagomath_gpu::min_val(
            lagomath_gpu::abs_val(xi - static_cast<T>(0.5)),
            lagomath_gpu::min_val(
                lagomath_gpu::abs_val(eta - static_cast<T>(0.5)),
                lagomath_gpu::abs_val(xi + eta - static_cast<T>(0.5))
            )
        );
        if (d_outer <= MARGIN || d_inner <= MARGIN) {
            return remaining;
        }
        if (xi > static_cast<T>(0.5)) child = 1;
        else if (eta > static_cast<T>(0.5)) child = 2;
        else if (xi + eta > static_cast<T>(0.5)) child = 3;
        else child = 0;
    } else {
        const T ax = lagomath_gpu::abs_val(xi);
        const T ay = lagomath_gpu::abs_val(eta);
        const T d_min = lagomath_gpu::min_val(
            lagomath_gpu::min_val(ax, ay),
            lagomath_gpu::min_val(static_cast<T>(1.0) - ax, static_cast<T>(1.0) - ay)
        );
        if (d_min <= MARGIN) {
            return remaining;
        }
        child = static_cast<uint8_t>((xi > static_cast<T>(0.0) ? 1u : 0u) +
                                     (eta > static_cast<T>(0.0) ? 2u : 0u));
    }
    return static_cast<uint8_t>(remaining & ~(unique_mask & static_cast<uint8_t>(1u << child)));
}

} // namespace riley_gpu

#endif // RILEY_HULLMULTIROOT_HIP_HPP
