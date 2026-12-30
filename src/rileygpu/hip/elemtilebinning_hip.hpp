// --------------------------------------------------------------------------------------
// Riley GPU: Element Tile Binning Kernels (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_ELEMTILEBINNING_HIP_HPP
#define RILEY_ELEMTILEBINNING_HIP_HPP

#include <hip/hip_runtime.h>
#include "rasterfrontend_hip.hpp"

namespace riley_gpu {

struct TileElemRef {
    uint32_t mesh_idx;
    uint32_t elem_idx;
};

template <typename T>
__global__ void count_tile_elems_kernel(
    const uint32_t elems_num,
    const uint32_t tiles_x,
    const ElemBoundsDevice<T> *bounds,
    uint32_t *tile_counts
) {
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    const ElemBoundsDevice<T> box = bounds[elem_idx];
    if (box.visible == 0) {
        return;
    }

    for (uint32_t ty = box.tile_y_min; ty <= box.tile_y_max; ++ty) {
        for (uint32_t tx = box.tile_x_min; tx <= box.tile_x_max; ++tx) {
            const uint32_t tile_id = ty * tiles_x + tx;
            atomicAdd(&tile_counts[tile_id], 1u);
        }
    }
}

template <typename T>
__global__ void scatter_tile_elems_kernel(
    const uint32_t mesh_idx,
    const uint32_t elems_num,
    const uint32_t tiles_x,
    const ElemBoundsDevice<T> *bounds,
    uint32_t *tile_cursors,
    TileElemRef *tile_elem_refs
) {
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    const ElemBoundsDevice<T> box = bounds[elem_idx];
    if (box.visible == 0) {
        return;
    }

    for (uint32_t ty = box.tile_y_min; ty <= box.tile_y_max; ++ty) {
        for (uint32_t tx = box.tile_x_min; tx <= box.tile_x_max; ++tx) {
            const uint32_t tile_id = ty * tiles_x + tx;
            const uint32_t write_pos = atomicAdd(&tile_cursors[tile_id], 1u);
            tile_elem_refs[write_pos].mesh_idx = mesh_idx;
            tile_elem_refs[write_pos].elem_idx = elem_idx;
        }
    }
}

} // namespace riley_gpu

#endif // RILEY_ELEMTILEBINNING_HIP_HPP
