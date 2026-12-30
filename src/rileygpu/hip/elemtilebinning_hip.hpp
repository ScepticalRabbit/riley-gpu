// --------------------------------------------------------------------------------------
// Riley GPU: Element Tile Binning & On-Device Prefix Sum Kernels (HIP)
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

constexpr uint32_t SCAN_BLOCK_THREADS = 256u;
constexpr uint32_t SCAN_BLOCK_ITEMS = 512u;

__global__ __launch_bounds__(256) void count_tile_elems_kernel(
    const uint32_t elems_num,
    const uint32_t tiles_x,
    const ElemBinBounds *bounds,
    uint32_t *tile_counts
) {
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    const ElemBinBounds box = bounds[elem_idx];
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

__global__ __launch_bounds__(256) void scatter_tile_elems_kernel(
    const uint32_t mesh_idx,
    const uint32_t elems_num,
    const uint32_t tiles_x,
    const uint32_t tile_refs_cap,
    const ElemBinBounds *bounds,
    uint32_t *tile_cursors,
    TileElemRef *tile_elem_refs
) {
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    const ElemBinBounds box = bounds[elem_idx];
    if (box.visible == 0) {
        return;
    }

    for (uint32_t ty = box.tile_y_min; ty <= box.tile_y_max; ++ty) {
        for (uint32_t tx = box.tile_x_min; tx <= box.tile_x_max; ++tx) {
            const uint32_t tile_id = ty * tiles_x + tx;
            const uint32_t write_pos = atomicAdd(&tile_cursors[tile_id], 1u);
            if (write_pos < tile_refs_cap) {
                tile_elem_refs[write_pos].mesh_idx = mesh_idx;
                tile_elem_refs[write_pos].elem_idx = elem_idx;
            }
        }
    }
}

// Blelloch exclusive scan of 512 uint32 elements in LDS. Returns total block sum on tid==0.
__device__ __forceinline__ uint32_t block_exclusive_scan_512(
    uint32_t sdata[SCAN_BLOCK_ITEMS],
    const uint32_t tid
) {
    uint32_t offset = 1u;
    for (uint32_t d = SCAN_BLOCK_THREADS; d > 0u; d >>= 1) {
        __syncthreads();
        if (tid < d) {
            const uint32_t ai = offset * (2u * tid + 1u) - 1u;
            const uint32_t bi = offset * (2u * tid + 2u) - 1u;
            sdata[bi] += sdata[ai];
        }
        offset <<= 1;
    }

    __syncthreads();
    const uint32_t total = sdata[SCAN_BLOCK_ITEMS - 1u];
    if (tid == 0u) {
        sdata[SCAN_BLOCK_ITEMS - 1u] = 0u;
    }

    for (uint32_t d = 1u; d < SCAN_BLOCK_ITEMS; d <<= 1) {
        offset >>= 1;
        __syncthreads();
        if (tid < d) {
            const uint32_t ai = offset * (2u * tid + 1u) - 1u;
            const uint32_t bi = offset * (2u * tid + 2u) - 1u;
            const uint32_t tmp = sdata[ai];
            sdata[ai] = sdata[bi];
            sdata[bi] += tmp;
        }
    }
    __syncthreads();
    return total;
}

// Pass 1: per-block exclusive scan of tile_counts -> tile_offsets (+ block_sums).
// When single_block is true (total_tiles <= 512), also writes tile_cursors and grand total.
__global__ __launch_bounds__(256) void scan_tile_counts_blocks_kernel(
    const uint32_t total_tiles,
    const uint32_t *tile_counts,
    uint32_t *tile_offsets,
    uint32_t *tile_cursors,
    uint32_t *block_sums,
    const bool single_block
) {
    __shared__ uint32_t sdata[SCAN_BLOCK_ITEMS];
    const uint32_t tid = threadIdx.x;
    const uint32_t block_base = blockIdx.x * SCAN_BLOCK_ITEMS;
    const uint32_t i0 = block_base + tid;
    const uint32_t i1 = block_base + tid + SCAN_BLOCK_THREADS;

    sdata[tid] = (i0 < total_tiles) ? tile_counts[i0] : 0u;
    sdata[tid + SCAN_BLOCK_THREADS] = (i1 < total_tiles) ? tile_counts[i1] : 0u;

    const uint32_t block_total = block_exclusive_scan_512(sdata, tid);

    if (i0 < total_tiles) {
        tile_offsets[i0] = sdata[tid];
        if (single_block) {
            tile_cursors[i0] = sdata[tid];
        }
    }
    if (i1 < total_tiles) {
        tile_offsets[i1] = sdata[tid + SCAN_BLOCK_THREADS];
        if (single_block) {
            tile_cursors[i1] = sdata[tid + SCAN_BLOCK_THREADS];
        }
    }

    if (tid == 0u) {
        if (single_block) {
            tile_offsets[total_tiles] = block_total;
        } else {
            block_sums[blockIdx.x] = block_total;
        }
    }
}

// Pass 2: single-block exclusive scan of block_sums (handles arbitrary num_blocks in chunks).
__global__ __launch_bounds__(256) void scan_block_sums_kernel(
    const uint32_t num_blocks,
    const uint32_t total_tiles,
    uint32_t *block_sums,
    uint32_t *tile_offsets
) {
    __shared__ uint32_t sdata[SCAN_BLOCK_ITEMS];
    const uint32_t tid = threadIdx.x;
    uint32_t running_total = 0u;

    for (uint32_t base = 0u; base < num_blocks; base += SCAN_BLOCK_ITEMS) {
        const uint32_t i0 = base + tid;
        const uint32_t i1 = base + tid + SCAN_BLOCK_THREADS;

        sdata[tid] = (i0 < num_blocks) ? block_sums[i0] : 0u;
        sdata[tid + SCAN_BLOCK_THREADS] = (i1 < num_blocks) ? block_sums[i1] : 0u;

        const uint32_t chunk_total = block_exclusive_scan_512(sdata, tid);

        if (i0 < num_blocks) {
            block_sums[i0] = sdata[tid] + running_total;
        }
        if (i1 < num_blocks) {
            block_sums[i1] = sdata[tid + SCAN_BLOCK_THREADS] + running_total;
        }
        running_total += chunk_total;
    }

    if (tid == 0u) {
        tile_offsets[total_tiles] = running_total;
    }
}

// Pass 3: add block prefix sums to tile_offsets and initialize tile_cursors on-device.
__global__ __launch_bounds__(256) void add_block_offsets_kernel(
    const uint32_t total_tiles,
    const uint32_t *block_offsets,
    uint32_t *tile_offsets,
    uint32_t *tile_cursors
) {
    const uint32_t block_off = block_offsets[blockIdx.x];
    const uint32_t block_base = blockIdx.x * SCAN_BLOCK_ITEMS;
    const uint32_t i0 = block_base + threadIdx.x;
    const uint32_t i1 = block_base + threadIdx.x + SCAN_BLOCK_THREADS;

    if (i0 < total_tiles) {
        const uint32_t val = tile_offsets[i0] + block_off;
        tile_offsets[i0] = val;
        tile_cursors[i0] = val;
    }
    if (i1 < total_tiles) {
        const uint32_t val = tile_offsets[i1] + block_off;
        tile_offsets[i1] = val;
        tile_cursors[i1] = val;
    }
}

} // namespace riley_gpu

#endif // RILEY_ELEMTILEBINNING_HIP_HPP
