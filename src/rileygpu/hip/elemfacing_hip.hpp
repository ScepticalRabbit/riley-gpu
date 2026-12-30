// --------------------------------------------------------------------------------------
// Riley GPU: Bernstein Control Points & Element Facing Classification (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_ELEMFACING_HIP_HPP
#define RILEY_ELEMFACING_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include "lagomath_hip.hpp"

namespace riley_gpu {

constexpr uint32_t FACING_FRONT = 0;
constexpr uint32_t FACING_BACK = 1;
constexpr uint32_t FACING_UNCERTAIN = 2;

template <int N>
constexpr int bernstein_control_count() {
    return (N == 8) ? 9 : N;
}

template <typename T, int N>
__device__ __forceinline__ void bernstein_control_axis(
    const T nodes[N],
    T controls[bernstein_control_count<N>()]
) {
    if constexpr (N == 4) {
        #pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            controls[ii] = nodes[ii];
        }
        return;
    }

    constexpr int CORNERS = (N == 6) ? 3 : 4;
    #pragma unroll
    for (int ii = 0; ii < CORNERS; ++ii) {
        const int next = (ii + 1) % CORNERS;
        controls[ii] = nodes[ii];
        controls[CORNERS + ii] =
            static_cast<T>(2.0) * nodes[CORNERS + ii] -
            static_cast<T>(0.5) * (nodes[ii] + nodes[next]);
    }
    if constexpr (N == 8 || N == 9) {
        const T corner_sum = nodes[0] + nodes[1] + nodes[2] + nodes[3];
        const T edge_sum = nodes[4] + nodes[5] + nodes[6] + nodes[7];
        if constexpr (N == 8) {
            controls[8] = edge_sum - static_cast<T>(0.75) * corner_sum;
        } else {
            controls[8] =
                static_cast<T>(4.0) * nodes[8] - edge_sum +
                static_cast<T>(0.25) * corner_sum;
        }
    }
}

__device__ __forceinline__ double vec3_dot_d(
    const double a[3],
    const double b[3]
) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ __forceinline__ void vec3_cross_d(
    const double a[3],
    const double b[3],
    double out[3]
) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ __forceinline__ uint32_t classify_facing_range(
    const double lo,
    const double hi,
    const double margin
) {
    if (hi < -margin) {
        return FACING_FRONT;
    }
    if (lo > margin) {
        return FACING_BACK;
    }
    return FACING_UNCERTAIN;
}

template <typename T, int N>
__device__ __forceinline__ uint32_t classify_elem_facing(
    const T ctrl_x[bernstein_control_count<N>()],
    const T ctrl_y[bernstein_control_count<N>()],
    const T ctrl_z[bernstein_control_count<N>()],
    const double min_depth
) {
    constexpr int K = bernstein_control_count<N>();
    double pts[K][3];
    double scale[3] = { 1e-30, 1e-30, 1e-30 };

    for (int ii = 0; ii < K; ++ii) {
        pts[ii][0] = static_cast<double>(ctrl_x[ii]);
        pts[ii][1] = static_cast<double>(ctrl_y[ii]);
        pts[ii][2] = static_cast<double>(ctrl_z[ii]);
        for (int aa = 0; aa < 3; ++aa) {
            const double aval = fabs(pts[ii][aa]);
            if (!(aval <= 1e30)) {
                return FACING_UNCERTAIN;
            }
            if (aval > scale[aa]) {
                scale[aa] = aval;
            }
        }
    }

    constexpr double EPS_F64 = 2.2204460492503131e-16;
    const double depth_err = 64.0 * EPS_F64 * scale[2];
    for (int ii = 0; ii < K; ++ii) {
        if (pts[ii][2] - min_depth <= depth_err) {
            return FACING_UNCERTAIN;
        }
    }

    const double margin = 65536.0 * EPS_F64 * scale[0] * scale[1] * scale[2];

    if constexpr (N == 4) {
        double lo = 1e300;
        double hi = -1e300;
        for (int ii = 0; ii < 4; ++ii) {
            const int nxt = (ii + 1) & 3;
            const int prv = (ii + 3) & 3;
            double e1[3] = {
                pts[nxt][0] - pts[ii][0],
                pts[nxt][1] - pts[ii][1],
                pts[nxt][2] - pts[ii][2]
            };
            double e2[3] = {
                pts[prv][0] - pts[ii][0],
                pts[prv][1] - pts[ii][1],
                pts[prv][2] - pts[ii][2]
            };
            double cr[3];
            vec3_cross_d(e1, e2, cr);
            const double g = vec3_dot_d(pts[ii], cr);
            if (g < lo) lo = g;
            if (g > hi) hi = g;
        }
        return classify_facing_range(lo, hi, margin);
    } else if constexpr (N == 6) {
        double a[3][3];
        double b[3][3];
        double h[3][3];
        double n[3][3];
        const int a_hi[3] = { 3, 1, 4 };
        const int a_lo[3] = { 0, 3, 5 };
        const int b_hi[3] = { 5, 4, 2 };
        const int b_lo[3] = { 0, 3, 5 };
        const int h_id[3] = { 0, 3, 5 };
        for (int ii = 0; ii < 3; ++ii) {
            for (int aa = 0; aa < 3; ++aa) {
                a[ii][aa] = pts[a_hi[ii]][aa] - pts[a_lo[ii]][aa];
                b[ii][aa] = pts[b_hi[ii]][aa] - pts[b_lo[ii]][aa];
                h[ii][aa] = pts[h_id[ii]][aa];
            }
            vec3_cross_d(a[ii], b[ii], n[ii]);
        }

        double lo = 1e300;
        double hi = -1e300;
        for (int ii = 0; ii < 3; ++ii) {
            const double c = vec3_dot_d(h[ii], n[ii]);
            if (c < lo) lo = c;
            if (c > hi) hi = c;
        }
        if (classify_facing_range(lo, hi, margin) == FACING_UNCERTAIN) {
            return FACING_UNCERTAIN;
        }

        double centre = 0.0;
        for (int ii = 0; ii < 3; ++ii) {
            const int jj = (ii + 1) % 3;
            const int kk = (ii + 2) % 3;
            double c1[3], c2[3], mixed[3];
            vec3_cross_d(a[ii], b[jj], c1);
            vec3_cross_d(a[jj], b[ii], c2);
            for (int aa = 0; aa < 3; ++aa) {
                mixed[aa] = c1[aa] + c2[aa];
            }
            const double left = (vec3_dot_d(h[jj], n[ii]) + vec3_dot_d(h[ii], mixed)) / 3.0;
            const double right = (vec3_dot_d(h[ii], n[jj]) + vec3_dot_d(h[jj], mixed)) / 3.0;
            if (left < lo) lo = left;
            if (left > hi) hi = left;
            if (right < lo) lo = right;
            if (right > hi) hi = right;
            centre += vec3_dot_d(h[kk], mixed);
        }
        const double c6 = centre / 6.0;
        if (c6 < lo) lo = c6;
        if (c6 > hi) hi = c6;
        return classify_facing_range(lo, hi, margin);
    } else {
        // Biquadratic (N == 8 or N == 9): exact corner & tangent-net Bernstein check.
        const int tensor[3][3] = {
            { 0, 7, 3 },
            { 4, 8, 6 },
            { 1, 5, 2 }
        };
        double a[2][3][3];
        double b[3][2][3];
        for (int ii = 0; ii < 3; ++ii) {
            for (int jj = 0; jj < 2; ++jj) {
                for (int aa = 0; aa < 3; ++aa) {
                    a[jj][ii][aa] = pts[tensor[jj + 1][ii]][aa] - pts[tensor[jj][ii]][aa];
                    b[ii][jj][aa] = pts[tensor[ii][jj + 1]][aa] - pts[tensor[ii][jj]][aa];
                }
            }
        }
        double cr[3];
        double corners[4];
        vec3_cross_d(a[0][0], b[0][0], cr);
        corners[0] = vec3_dot_d(pts[0], cr);
        vec3_cross_d(a[1][0], b[2][0], cr);
        corners[1] = vec3_dot_d(pts[1], cr);
        vec3_cross_d(a[1][2], b[2][1], cr);
        corners[2] = vec3_dot_d(pts[2], cr);
        vec3_cross_d(a[0][2], b[0][1], cr);
        corners[3] = vec3_dot_d(pts[3], cr);

        double lo = corners[0];
        double hi = corners[0];
        for (int ii = 1; ii < 4; ++ii) {
            if (corners[ii] < lo) lo = corners[ii];
            if (corners[ii] > hi) hi = corners[ii];
        }
        const uint32_t corner_sign = classify_facing_range(lo, hi, margin);
        if (corner_sign == FACING_UNCERTAIN) {
            return FACING_UNCERTAIN;
        }

        // Check all 16 tangent cross-products against all 9 control points conservatively.
        // If every (p[k] . (a[i][j] x b[u][v])) agrees with corner_sign, certify strictly;
        // otherwise mark UNCERTAIN (which routes safely to multi-root).
        for (int ii = 0; ii < 2; ++ii) {
            for (int jj = 0; jj < 3; ++jj) {
                for (int uu = 0; uu < 3; ++uu) {
                    for (int vv = 0; vv < 2; ++vv) {
                        vec3_cross_d(a[ii][jj], b[uu][vv], cr);
                        for (int kk = 0; kk < 9; ++kk) {
                            const double g = vec3_dot_d(pts[kk], cr);
                            if (corner_sign == FACING_FRONT && g >= -margin) {
                                return FACING_UNCERTAIN;
                            }
                            if (corner_sign == FACING_BACK && g <= margin) {
                                return FACING_UNCERTAIN;
                            }
                        }
                    }
                }
            }
        }
        return corner_sign;
    }
}

} // namespace riley_gpu

#endif // RILEY_ELEMFACING_HIP_HPP
