// --------------------------------------------------------------------------------------
// Riley GPU: Texture Sampling Kernels (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_TEXTUREOPS_HIP_HPP
#define RILEY_TEXTUREOPS_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include "lagomath_hip.hpp"

namespace luca_gpu {

constexpr uint32_t TEX_SAMP_NEAREST = 0;
constexpr uint32_t TEX_SAMP_LINEAR = 1;
constexpr uint32_t TEX_SAMP_CATMULL_ROM = 2;
constexpr uint32_t TEX_SAMP_MITCHELL_NETRAVALI = 3;
constexpr uint32_t TEX_SAMP_CUBIC_BSPLINE = 4;
constexpr uint32_t TEX_SAMP_LANCZOS2 = 5;
constexpr uint32_t TEX_SAMP_LANCZOS3 = 6;
constexpr uint32_t TEX_SAMP_QUINTIC_BSPLINE = 7;
constexpr uint32_t TEX_SAMP_LUT_LERP_BIT = 16;
constexpr int TEX_LUT_SIZE = 1024;

template <typename T>
__device__ __forceinline__ T catmull_rom_weight(const T x) {
    const T ax = lagomath_gpu::abs_val(x);
    if (ax <= static_cast<T>(1.0)) {
        return (static_cast<T>(1.5) * ax - static_cast<T>(2.5)) * ax * ax + static_cast<T>(1.0);
    }
    if (ax < static_cast<T>(2.0)) {
        return ((static_cast<T>(-0.5) * ax + static_cast<T>(2.5)) * ax - static_cast<T>(4.0)) * ax +
               static_cast<T>(2.0);
    }
    return static_cast<T>(0.0);
}

template <typename T>
__device__ __forceinline__ T mitchell_netravali_weight(const T x) {
    const T r = lagomath_gpu::abs_val(x);
    constexpr T B = static_cast<T>(1.0 / 3.0);
    constexpr T C = static_cast<T>(1.0 / 3.0);
    if (r < static_cast<T>(1.0)) {
        return ((static_cast<T>(12.0) - static_cast<T>(9.0) * B - static_cast<T>(6.0) * C) *
                    r * r * r +
                (static_cast<T>(-18.0) + static_cast<T>(12.0) * B + static_cast<T>(6.0) * C) *
                    r * r +
                (static_cast<T>(6.0) - static_cast<T>(2.0) * B)) /
               static_cast<T>(6.0);
    }
    if (r < static_cast<T>(2.0)) {
        return ((-B - static_cast<T>(6.0) * C) * r * r * r +
                (static_cast<T>(6.0) * B + static_cast<T>(30.0) * C) * r * r +
                (static_cast<T>(-12.0) * B - static_cast<T>(48.0) * C) * r +
                (static_cast<T>(8.0) * B + static_cast<T>(24.0) * C)) /
               static_cast<T>(6.0);
    }
    return static_cast<T>(0.0);
}

template <typename T>
__device__ __forceinline__ T cubic_bspline_weight(const T x) {
    const T r = lagomath_gpu::abs_val(x);
    if (r < static_cast<T>(1.0)) {
        return (static_cast<T>(3.0) * r * r * r - static_cast<T>(6.0) * r * r +
                static_cast<T>(4.0)) /
               static_cast<T>(6.0);
    }
    if (r < static_cast<T>(2.0)) {
        const T t = static_cast<T>(2.0) - r;
        return t * t * t / static_cast<T>(6.0);
    }
    return static_cast<T>(0.0);
}

template <typename T>
__device__ __forceinline__ T lanczos_weight(const T x, const T a) {
    const T ax = lagomath_gpu::abs_val(x);
    if (ax < static_cast<T>(1e-6)) {
        return static_cast<T>(1.0);
    }
    if (ax >= a) {
        return static_cast<T>(0.0);
    }
    constexpr T PI = static_cast<T>(3.1415926535897932384626433832795);
    const T pi_x = PI * x;
    const T pi_x_a = pi_x / a;
    return (sin(pi_x) / pi_x) * (sin(pi_x_a) / pi_x_a);
}

template <typename T>
__device__ __forceinline__ T quintic_bspline_weight(const T x) {
    const T r = lagomath_gpu::abs_val(x);
    if (r >= static_cast<T>(3.0)) {
        return static_cast<T>(0.0);
    }
    if (r <= static_cast<T>(1.0)) {
        return ((((static_cast<T>(-1.0 / 12.0) * r + static_cast<T>(1.0 / 4.0)) * r) * r -
                 static_cast<T>(1.0 / 2.0)) *
                r) *
                   r +
               static_cast<T>(11.0 / 20.0);
    }
    if (r <= static_cast<T>(2.0)) {
        const T t = r - static_cast<T>(1.0);
        return (((((static_cast<T>(1.0 / 24.0) * t - static_cast<T>(1.0 / 6.0)) * t +
                   static_cast<T>(1.0 / 6.0)) *
                      t +
                  static_cast<T>(1.0 / 6.0)) *
                     t -
                 static_cast<T>(5.0 / 12.0)) *
                t) +
               static_cast<T>(13.0 / 60.0);
    }
    const T u = r - static_cast<T>(2.0);
    return (((((static_cast<T>(-1.0 / 120.0) * u + static_cast<T>(1.0 / 24.0)) * u -
               static_cast<T>(1.0 / 12.0)) *
                  u +
              static_cast<T>(1.0 / 12.0)) *
                 u -
             static_cast<T>(1.0 / 24.0)) *
            u) +
           static_cast<T>(1.0 / 120.0);
}

template <typename T>
__device__ __forceinline__ T eval_tex_kernel_weight(const uint32_t base_samp, const T x) {
    switch (base_samp) {
        case TEX_SAMP_CATMULL_ROM:
            return catmull_rom_weight(x);
        case TEX_SAMP_MITCHELL_NETRAVALI:
            return mitchell_netravali_weight(x);
        case TEX_SAMP_CUBIC_BSPLINE:
            return cubic_bspline_weight(x);
        case TEX_SAMP_LANCZOS2:
            return lanczos_weight(x, static_cast<T>(2.0));
        case TEX_SAMP_LANCZOS3:
            return lanczos_weight(x, static_cast<T>(3.0));
        case TEX_SAMP_QUINTIC_BSPLINE:
            return quintic_bspline_weight(x);
        default:
            return catmull_rom_weight(x);
    }
}

template <typename T>
__device__ __forceinline__ T fetch_texel_clamped(
    const T *tex_data,
    const uint32_t rows_num,
    const uint32_t cols_num,
    const uint32_t ch_idx,
    const int32_t row_i,
    const int32_t col_i
) {
    const int32_t r_clamped = lagomath_gpu::max_val(
        static_cast<int32_t>(0),
        lagomath_gpu::min_val(row_i, static_cast<int32_t>(rows_num) - 1)
    );
    const int32_t c_clamped = lagomath_gpu::max_val(
        static_cast<int32_t>(0),
        lagomath_gpu::min_val(col_i, static_cast<int32_t>(cols_num) - 1)
    );
    const size_t plane = static_cast<size_t>(rows_num) * static_cast<size_t>(cols_num);
    return tex_data[
        static_cast<size_t>(ch_idx) * plane +
        static_cast<size_t>(r_clamped) * static_cast<size_t>(cols_num) +
        static_cast<size_t>(c_clamped)
    ];
}

template <typename T, int TAPS>
__device__ __forceinline__ void eval_convo_weights(
    const uint32_t base_samp,
    const bool use_lut_lerp,
    const T frac,
    T w_out[TAPS]
) {
    constexpr int HALF_TAP = (TAPS / 2) - 1;
    if (use_lut_lerp) {
        const T lut_max = static_cast<T>(TEX_LUT_SIZE - 1);
        const T lut_div = static_cast<T>(TEX_LUT_SIZE);
        const T s = frac * lut_max;
        const int32_t i0 = lagomath_gpu::max_val(
            static_cast<int32_t>(0),
            lagomath_gpu::min_val(static_cast<int32_t>(floor(s)), TEX_LUT_SIZE - 1)
        );
        const int32_t i1 = lagomath_gpu::min_val(i0 + 1, TEX_LUT_SIZE - 1);
        const T alpha = s - static_cast<T>(i0);
        const T t0 = static_cast<T>(i0) / lut_div;
        const T t1 = static_cast<T>(i1) / lut_div;
        #pragma unroll
        for (int kk = 0; kk < TAPS; ++kk) {
            const T tap = static_cast<T>(kk - HALF_TAP);
            w_out[kk] = eval_tex_kernel_weight(base_samp, tap - t0) * (static_cast<T>(1.0) - alpha) +
                        eval_tex_kernel_weight(base_samp, tap - t1) * alpha;
        }
    } else {
        #pragma unroll
        for (int kk = 0; kk < TAPS; ++kk) {
            const T tap = static_cast<T>(kk - HALF_TAP);
            w_out[kk] = eval_tex_kernel_weight(base_samp, tap - frac);
        }
    }
}

template <typename T, int TAPS>
__device__ __forceinline__ void sample_texture_convo(
    const T *tex_data,
    const uint32_t rows_num,
    const uint32_t cols_num,
    const uint32_t chans,
    const uint32_t base_samp,
    const bool use_lut_lerp,
    const int32_t tex_x_i,
    const int32_t tex_y_i,
    const T fx,
    const T fy,
    T out_vals[8]
) {
    constexpr int HALF_TAP = (TAPS / 2) - 1;
    T wx[TAPS];
    T wy[TAPS];
    eval_convo_weights<T, TAPS>(base_samp, use_lut_lerp, fx, wx);
    eval_convo_weights<T, TAPS>(base_samp, use_lut_lerp, fy, wy);

    T sum_wx = static_cast<T>(0.0);
    T sum_wy = static_cast<T>(0.0);
    #pragma unroll
    for (int kk = 0; kk < TAPS; ++kk) {
        sum_wx += wx[kk];
        sum_wy += wy[kk];
    }
    const T coeff_sum = sum_wx * sum_wy;
    const T inv_coeff_sum = (lagomath_gpu::abs_val(coeff_sum) < static_cast<T>(1e-6))
        ? static_cast<T>(1.0)
        : (static_cast<T>(1.0) / coeff_sum);

    for (uint32_t ch = 0; ch < chans; ++ch) {
        T sum = static_cast<T>(0.0);
        #pragma unroll
        for (int jj = 0; jj < TAPS; ++jj) {
            T row_sum = static_cast<T>(0.0);
            #pragma unroll
            for (int ii = 0; ii < TAPS; ++ii) {
                row_sum += wx[ii] * fetch_texel_clamped(
                    tex_data,
                    rows_num,
                    cols_num,
                    ch,
                    tex_y_i + jj - HALF_TAP,
                    tex_x_i + ii - HALF_TAP
                );
            }
            sum += wy[jj] * row_sum;
        }
        out_vals[ch] = sum * inv_coeff_sum;
    }
}

template <typename T>
__device__ __forceinline__ void sample_texture_2d(
    const T *tex_data,
    const uint32_t rows_num,
    const uint32_t cols_num,
    const uint32_t chans,
    const uint32_t samp_kind,
    const T u,
    const T v,
    T out_vals[8]
) {
    const T cols_m1 = static_cast<T>(cols_num - 1);
    const T rows_m1 = static_cast<T>(rows_num - 1);
    const T tex_x_f = u * cols_m1;
    const T tex_y_f = v * rows_m1;
    const int32_t tex_x_i = static_cast<int32_t>(floor(tex_x_f));
    const int32_t tex_y_i = static_cast<int32_t>(floor(tex_y_f));
    const T fx = tex_x_f - static_cast<T>(tex_x_i);
    const T fy = tex_y_f - static_cast<T>(tex_y_i);

    const uint32_t base_samp = samp_kind & 0x0Fu;
    const bool use_lut_lerp = (samp_kind & TEX_SAMP_LUT_LERP_BIT) != 0u;

    if (base_samp == TEX_SAMP_NEAREST) {
        const int32_t rx = static_cast<int32_t>(round(tex_x_f));
        const int32_t ry = static_cast<int32_t>(round(tex_y_f));
        for (uint32_t ch = 0; ch < chans; ++ch) {
            out_vals[ch] = fetch_texel_clamped(tex_data, rows_num, cols_num, ch, ry, rx);
        }
        return;
    }

    if (base_samp == TEX_SAMP_LINEAR) {
        const T om_fx = static_cast<T>(1.0) - fx;
        const T om_fy = static_cast<T>(1.0) - fy;
        for (uint32_t ch = 0; ch < chans; ++ch) {
            const T v00 = fetch_texel_clamped(tex_data, rows_num, cols_num, ch, tex_y_i, tex_x_i);
            const T v10 = fetch_texel_clamped(tex_data, rows_num, cols_num, ch, tex_y_i, tex_x_i + 1);
            const T v01 = fetch_texel_clamped(tex_data, rows_num, cols_num, ch, tex_y_i + 1, tex_x_i);
            const T v11 = fetch_texel_clamped(tex_data, rows_num, cols_num, ch, tex_y_i + 1, tex_x_i + 1);
            out_vals[ch] =
                om_fy * (om_fx * v00 + fx * v10) +
                fy * (om_fx * v01 + fx * v11);
        }
        return;
    }

    if (base_samp == TEX_SAMP_LANCZOS3 || base_samp == TEX_SAMP_QUINTIC_BSPLINE) {
        sample_texture_convo<T, 6>(
            tex_data, rows_num, cols_num, chans, base_samp, use_lut_lerp,
            tex_x_i, tex_y_i, fx, fy, out_vals
        );
        return;
    }

    sample_texture_convo<T, 4>(
        tex_data, rows_num, cols_num, chans, base_samp, use_lut_lerp,
        tex_x_i, tex_y_i, fx, fy, out_vals
    );
}

} // namespace luca_gpu

#endif // RILEY_TEXTUREOPS_HIP_HPP
