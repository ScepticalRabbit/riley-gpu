// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Lagomath Device Helpers (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_LAGOMATH_HIP_HPP
#define RILEY_LAGOMATH_HIP_HPP

#include <hip/hip_runtime.h>

namespace lagomath_gpu {

template <typename T>
struct Vec3 {
    T x;
    T y;
    T z;
};

template <typename T>
__device__ __forceinline__ Vec3<T> mat44_mul_point(
    const T mat[16],
    const Vec3<T> pt
) {
    Vec3<T> out;
    out.x = mat[0] * pt.x + mat[1] * pt.y + mat[2] * pt.z + mat[3];
    out.y = mat[4] * pt.x + mat[5] * pt.y + mat[6] * pt.z + mat[7];
    out.z = mat[8] * pt.x + mat[9] * pt.y + mat[10] * pt.z + mat[11];
    return out;
}

template <typename T>
__device__ __forceinline__ T abs_val(const T val) {
    return val < static_cast<T>(0.0) ? -val : val;
}

template <typename T>
__device__ __forceinline__ T max_val(const T lhs, const T rhs) {
    return lhs > rhs ? lhs : rhs;
}

template <typename T>
__device__ __forceinline__ T min_val(const T lhs, const T rhs) {
    return lhs < rhs ? lhs : rhs;
}

} // namespace lagomath_gpu

#endif // RILEY_LAGOMATH_HIP_HPP
