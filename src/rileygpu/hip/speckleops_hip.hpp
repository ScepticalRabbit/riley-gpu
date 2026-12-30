// --------------------------------------------------------------------------------------
// Riley GPU: Procedural Speckle Evaluator (HIP)
//
// Matches luca/speckleops.zig (Wyhash + SplitMix64 occupancy + Disk/Gaussian/Perlin)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_SPECKLEOPS_HIP_HPP
#define RILEY_SPECKLEOPS_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include "lagomath_hip.hpp"

namespace luca_gpu {

constexpr uint32_t SPECKLE_PATTERN_DISK = 0;
constexpr uint32_t SPECKLE_PATTERN_GAUSSIAN = 1;
constexpr uint32_t SPECKLE_PATTERN_PERLIN = 2;

__device__ __forceinline__ void wyhash_mum(uint64_t &a, uint64_t &b) {
    const unsigned __int128 r =
        static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    a = static_cast<uint64_t>(r);
    b = static_cast<uint64_t>(r >> 64);
}

__device__ __forceinline__ uint64_t wyhash_mix(uint64_t a, uint64_t b) {
    wyhash_mum(a, b);
    return a ^ b;
}

__device__ __forceinline__ uint64_t hash_speckle_cell(
    const int64_t cell_x,
    const int64_t cell_y,
    const uint32_t seed_u32
) {
    constexpr uint64_t S0 = 0xa0761d6478bd642fULL;
    constexpr uint64_t S1 = 0xe7037ed1a0b428dbULL;
    const uint64_t seed = static_cast<uint64_t>(seed_u32);
    const uint64_t state0 = seed ^ wyhash_mix(seed ^ S0, S1);

    const uint64_t ux = static_cast<uint64_t>(cell_x);
    const uint64_t uy = static_cast<uint64_t>(cell_y);
    uint64_t a = ((ux & 0xffffffffULL) << 32) | (uy & 0xffffffffULL);
    uint64_t b = ((uy >> 32) << 32) | (ux >> 32);

    a ^= S1;
    b ^= state0;
    wyhash_mum(a, b);
    return wyhash_mix(a ^ S0 ^ 16ULL, b ^ S1);
}

__device__ __forceinline__ bool speckle_occupied(const uint64_t hash, const double probability) {
    if (probability == 1.0) return true;
    if (probability == 0.0) return false;
    uint64_t mixed = hash + 0x9e3779b97f4a7c15ULL;
    mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
    mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
    mixed ^= mixed >> 31;
    const double unit = static_cast<double>(mixed >> 11) * (1.0 / 9007199254740992.0);
    return unit < probability;
}

template <typename T>
__device__ __forceinline__ T speckle_smoothstep(const T val) {
    const T clamped = lagomath_gpu::max_val(
        static_cast<T>(0.0),
        lagomath_gpu::min_val(static_cast<T>(1.0), val)
    );
    return clamped * clamped * (static_cast<T>(3.0) - static_cast<T>(2.0) * clamped);
}

template <typename T>
__device__ __forceinline__ T perlin_grad_dot(
    const uint8_t grad_idx,
    const T dx,
    const T dy
) {
    const T d = static_cast<T>(0.70710678118654752440084436210485);
    switch (grad_idx & 7u) {
        case 0: return dx;
        case 1: return d * (dx + dy);
        case 2: return dy;
        case 3: return d * (-dx + dy);
        case 4: return -dx;
        case 5: return -d * (dx + dy);
        case 6: return -dy;
        default: return d * (dx - dy);
    }
}

template <typename T>
__device__ __forceinline__ T eval_speckle_2d(
    const T u,
    const T v,
    const T params[18]
) {
    // Packed GridParams in shader_extra_params[0..12]:
    // [0]=pattern (0=disk, 1=gaussian, 2=perlin)
    // [1]=seed (stored as exact integer in double/float, or bitcast via uint32)
    // [2]=cells_per_uv_x, [3]=cells_per_uv_y
    // [4]=occupancy
    // [5]=radius_mean, [6]=radius_jitter, [7]=edge_softness
    // [8]=perlin_threshold, [9]=perlin_transition_width
    // [10]=foreground, [11]=background
    // [12]=neighbor_count (1, 4, or 9)
    // [13]=seed_lo16, [14]=seed_hi16 (exact u32 reconstruction even in f32!)
    const uint32_t pattern = static_cast<uint32_t>(params[0] + static_cast<T>(0.5));
    const uint32_t seed_lo = static_cast<uint32_t>(params[13] + static_cast<T>(0.5));
    const uint32_t seed_hi = static_cast<uint32_t>(params[14] + static_cast<T>(0.5));
    const uint32_t seed = (seed_hi << 16) | (seed_lo & 0xffffu);

    const T cells_x = params[2];
    const T cells_y = params[3];
    const T fg = params[10];
    const T bg = params[11];

    const T u_clamped = lagomath_gpu::max_val(
        static_cast<T>(0.0), lagomath_gpu::min_val(static_cast<T>(1.0), u)
    );
    const T v_clamped = lagomath_gpu::max_val(
        static_cast<T>(0.0), lagomath_gpu::min_val(static_cast<T>(1.0), v)
    );
    const T proc_x = u_clamped * cells_x;
    const T proc_y = v_clamped * cells_y;
    const T cell_x_f = floor(proc_x);
    const T cell_y_f = floor(proc_y);
    const int64_t cell_x = static_cast<int64_t>(cell_x_f);
    const int64_t cell_y = static_cast<int64_t>(cell_y_f);
    const T frac_x = proc_x - cell_x_f;
    const T frac_y = proc_y - cell_y_f;

    if (pattern == SPECKLE_PATTERN_PERLIN) {
        const T fade_x = frac_x * frac_x * frac_x *
            (frac_x * (frac_x * static_cast<T>(6.0) - static_cast<T>(15.0)) + static_cast<T>(10.0));
        const T fade_y = frac_y * frac_y * frac_y *
            (frac_y * (frac_y * static_cast<T>(6.0) - static_cast<T>(15.0)) + static_cast<T>(10.0));
        const T n00 = perlin_grad_dot<T>(
            static_cast<uint8_t>(hash_speckle_cell(cell_x, cell_y, seed)),
            frac_x, frac_y
        );
        const T n10 = perlin_grad_dot<T>(
            static_cast<uint8_t>(hash_speckle_cell(cell_x + 1, cell_y, seed)),
            frac_x - static_cast<T>(1.0), frac_y
        );
        const T n01 = perlin_grad_dot<T>(
            static_cast<uint8_t>(hash_speckle_cell(cell_x, cell_y + 1, seed)),
            frac_x, frac_y - static_cast<T>(1.0)
        );
        const T n11 = perlin_grad_dot<T>(
            static_cast<uint8_t>(hash_speckle_cell(cell_x + 1, cell_y + 1, seed)),
            frac_x - static_cast<T>(1.0), frac_y - static_cast<T>(1.0)
        );
        const T nx0 = n00 + fade_x * (n10 - n00);
        const T nx1 = n01 + fade_x * (n11 - n01);
        const T noise = nx0 + fade_y * (nx1 - nx0);

        const T thresh = params[8];
        const T width = params[9];
        T cov = static_cast<T>(0.0);
        if (width == static_cast<T>(0.0)) {
            cov = (noise >= thresh) ? static_cast<T>(1.0) : static_cast<T>(0.0);
        } else {
            cov = speckle_smoothstep<T>((noise - thresh) / width + static_cast<T>(0.5));
        }
        return bg + cov * (fg - bg);
    }

    const double occupancy = static_cast<double>(params[4]);
    const T radius_mean = params[5];
    const T radius_jitter = params[6];
    const T edge_softness = (pattern == SPECKLE_PATTERN_DISK) ? params[7] : static_cast<T>(0.0);
    const uint32_t nb_count = static_cast<uint32_t>(params[12] + static_cast<T>(0.5));

    const int64_t off_min = (nb_count == 9u) ? -1 : 0;
    const int64_t off_max = (nb_count == 1u) ? 0 : 1;
    const T max_outer = radius_mean + radius_jitter + edge_softness;
    const T max_outer2 = max_outer * max_outer;

    T coverage = static_cast<T>(0.0);
    for (int64_t oy = off_min; oy <= off_max && coverage < static_cast<T>(1.0); ++oy) {
        const T min_dy = (oy == -1) ? frac_y : ((oy == 1) ? (cell_y_f + static_cast<T>(1.0) - proc_y) : static_cast<T>(0.0));
        for (int64_t ox = off_min; ox <= off_max; ++ox) {
            const T min_dx = (ox == -1) ? frac_x : ((ox == 1) ? (cell_x_f + static_cast<T>(1.0) - proc_x) : static_cast<T>(0.0));
            if (min_dx * min_dx + min_dy * min_dy > max_outer2) {
                continue;
            }
            const int64_t cx = cell_x + ox;
            const int64_t cy = cell_y + oy;
            const uint64_t h = hash_speckle_cell(cx, cy, seed);
            if (!speckle_occupied(h, occupancy)) {
                continue;
            }

            const T r_unit = static_cast<T>(static_cast<uint16_t>(h >> 48)) / static_cast<T>(65536.0);
            const T radius = radius_mean + radius_jitter * (static_cast<T>(2.0) * r_unit - static_cast<T>(1.0));
            const T support = radius + edge_softness;
            const T center_min = (nb_count == 1u) ? support : static_cast<T>(0.0);
            const T center_extent = (nb_count == 1u)
                ? (static_cast<T>(1.0) - static_cast<T>(2.0) * center_min)
                : ((nb_count == 4u) ? (static_cast<T>(1.0) - support) : static_cast<T>(1.0));

            const T ux = static_cast<T>(static_cast<uint16_t>(h >> 16)) / static_cast<T>(65536.0);
            const T uy = static_cast<T>(static_cast<uint16_t>(h >> 32)) / static_cast<T>(65536.0);
            const T center_x = static_cast<T>(cx) + center_min + ux * center_extent;
            const T center_y = static_cast<T>(cy) + center_min + uy * center_extent;

            const T dx = proc_x - center_x;
            const T dy = proc_y - center_y;
            const T dist2 = dx * dx + dy * dy;

            const T outer = (pattern == SPECKLE_PATTERN_DISK) ? (radius + edge_softness) : radius;
            const T outer2 = outer * outer;
            if (!(dist2 < outer2)) {
                continue;
            }

            T mask = static_cast<T>(1.0);
            if (pattern == SPECKLE_PATTERN_GAUSSIAN) {
                const T sigma = radius / static_cast<T>(3.0);
                mask = exp(static_cast<T>(-0.5) * dist2 / (sigma * sigma));
            } else if (edge_softness > static_cast<T>(0.0)) {
                const T inner = lagomath_gpu::max_val(static_cast<T>(0.0), radius - edge_softness);
                const T inner2 = inner * inner;
                if (dist2 > inner2) {
                    mask = static_cast<T>(1.0) -
                           speckle_smoothstep<T>((dist2 - inner2) / (outer2 - inner2));
                }
            }
            if (mask > coverage) {
                coverage = mask;
                if (coverage >= static_cast<T>(1.0)) {
                    break;
                }
            }
        }
    }

    return bg + coverage * (fg - bg);
}

} // namespace luca_gpu

#endif // RILEY_SPECKLEOPS_HIP_HPP
