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
constexpr uint32_t TEX_SAMP_CATMULL_ROM_LUT_LERP = 3;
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

    if (samp_kind == TEX_SAMP_NEAREST) {
        const int32_t rx = static_cast<int32_t>(round(tex_x_f));
        const int32_t ry = static_cast<int32_t>(round(tex_y_f));
        for (uint32_t ch = 0; ch < chans; ++ch) {
            out_vals[ch] = fetch_texel_clamped(tex_data, rows_num, cols_num, ch, ry, rx);
        }
        return;
    }

    if (samp_kind == TEX_SAMP_LINEAR) {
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

    // Separable 4x4 Catmull-Rom bicubic convolution (direct or 1024-entry LUT lerp)
    T wx[4];
    T wy[4];
    if (samp_kind == TEX_SAMP_CATMULL_ROM_LUT_LERP) {
        const T lut_max = static_cast<T>(TEX_LUT_SIZE - 1);
        const T lut_div = static_cast<T>(TEX_LUT_SIZE);
        const T sx = fx * lut_max;
        const T sy = fy * lut_max;
        const int32_t ix0 = static_cast<int32_t>(floor(sx));
        const int32_t iy0 = static_cast<int32_t>(floor(sy));
        const int32_t ix1 = lagomath_gpu::min_val(ix0 + 1, TEX_LUT_SIZE - 1);
        const int32_t iy1 = lagomath_gpu::min_val(iy0 + 1, TEX_LUT_SIZE - 1);
        const T ax = sx - static_cast<T>(ix0);
        const T ay = sy - static_cast<T>(iy0);
        const T tx0 = static_cast<T>(ix0) / lut_div;
        const T tx1 = static_cast<T>(ix1) / lut_div;
        const T ty0 = static_cast<T>(iy0) / lut_div;
        const T ty1 = static_cast<T>(iy1) / lut_div;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const T tap = static_cast<T>(kk - 1);
            wx[kk] = catmull_rom_weight(tap - tx0) * (static_cast<T>(1.0) - ax) +
                     catmull_rom_weight(tap - tx1) * ax;
            wy[kk] = catmull_rom_weight(tap - ty0) * (static_cast<T>(1.0) - ay) +
                     catmull_rom_weight(tap - ty1) * ay;
        }
    } else {
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const T tap = static_cast<T>(kk - 1);
            wx[kk] = catmull_rom_weight(tap - fx);
            wy[kk] = catmull_rom_weight(tap - fy);
        }
    }

    for (uint32_t ch = 0; ch < chans; ++ch) {
        T sum = static_cast<T>(0.0);
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            T row_sum = static_cast<T>(0.0);
            #pragma unroll
            for (int ii = 0; ii < 4; ++ii) {
                row_sum += wx[ii] * fetch_texel_clamped(
                    tex_data,
                    rows_num,
                    cols_num,
                    ch,
                    tex_y_i + jj - 1,
                    tex_x_i + ii - 1
                );
            }
            sum += wy[jj] * row_sum;
        }
        out_vals[ch] = sum;
    }
}

} // namespace luca_gpu

#endif // RILEY_TEXTUREOPS_HIP_HPP
