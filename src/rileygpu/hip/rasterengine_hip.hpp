// --------------------------------------------------------------------------------------
// Riley GPU: Tile-Local Raster Engine Kernel (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_RASTERENGINE_HIP_HPP
#define RILEY_RASTERENGINE_HIP_HPP

#include <hip/hip_runtime.h>
#include "riley_hip.h"
#include "luca_hip.hpp"
#include "geometrykernels_hip.hpp"
#include "rasterfrontend_hip.hpp"
#include "elemtilebinning_hip.hpp"
#include "shaderkernels_hip.hpp"

namespace riley_gpu {

constexpr int RASTER_NEWTON_ITER_MAX = 10;

template <typename T>
__device__ __forceinline__ bool solve_elem_hit(
    const MeshDeviceView<T> &mesh,
    const uint32_t elem_idx,
    const T sub_x,
    const T sub_y,
    const T x_off,
    const T y_off,
    T weights_out[9],
    T &inv_z_out,
    T &xi_out,
    T &eta_out
) {
    const uint32_t nodes_per_elem = mesh.nodes_per_elem;
    const uint32_t *elem_nodes = mesh.connect + static_cast<size_t>(elem_idx) * nodes_per_elem;

    T nx[9];
    T ny[9];
    T nz[9];
    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        const size_t base = static_cast<size_t>(elem_nodes[nn]) * 3;
        nx[nn] = mesh.coords_proj_xyz[base + 0];
        ny[nn] = mesh.coords_proj_xyz[base + 1];
        nz[nn] = mesh.coords_proj_xyz[base + 2];
    }

    switch (mesh.mesh_type) {
        case RILEY_HIP_MESH_TRI3:
        case RILEY_HIP_MESH_TRI3OPT:
            return solve_tri3_hyperb<T>(
                nx, ny, nz, sub_x, sub_y, weights_out, inv_z_out, xi_out, eta_out
            );
        case RILEY_HIP_MESH_QUAD4:
            return solve_high_ord_newton<T, 4, RASTER_NEWTON_ITER_MAX>(
                nx, ny, nz, sub_x, sub_y, x_off, y_off, weights_out, inv_z_out, xi_out, eta_out
            );
        case RILEY_HIP_MESH_TRI6:
            return solve_high_ord_newton<T, 6, RASTER_NEWTON_ITER_MAX>(
                nx, ny, nz, sub_x, sub_y, x_off, y_off, weights_out, inv_z_out, xi_out, eta_out
            );
        case RILEY_HIP_MESH_QUAD8:
            return solve_high_ord_newton<T, 8, RASTER_NEWTON_ITER_MAX>(
                nx, ny, nz, sub_x, sub_y, x_off, y_off, weights_out, inv_z_out, xi_out, eta_out
            );
        case RILEY_HIP_MESH_QUAD9:
            return solve_high_ord_newton<T, 9, RASTER_NEWTON_ITER_MAX>(
                nx, ny, nz, sub_x, sub_y, x_off, y_off, weights_out, inv_z_out, xi_out, eta_out
            );
        default:
            return false;
    }
}

template <typename T>
__global__ void raster_tiles_kernel(
    const luca_gpu::CameraDeviceParams<T> camera,
    const uint32_t tiles_x,
    const MeshDeviceView<T> *meshes,
    const ElemBoundsDevice<T> *const *mesh_bounds,
    const uint32_t *tile_offsets,
    const TileElemRef *tile_elem_refs,
    T *image_out
) {
    const uint32_t tile_x = blockIdx.x;
    const uint32_t tile_y = blockIdx.y;
    const uint32_t px = tile_x * camera.tile_size + threadIdx.x;
    const uint32_t py = tile_y * camera.tile_size + threadIdx.y;

    if (px >= camera.pixels_num_x || py >= camera.pixels_num_y) {
        return;
    }

    const uint32_t tile_id = tile_y * tiles_x + tile_x;
    const uint32_t list_start = tile_offsets[tile_id];
    const uint32_t list_end = tile_offsets[tile_id + 1];

    const size_t pixel_idx =
        static_cast<size_t>(py) * static_cast<size_t>(camera.pixels_num_x) +
        static_cast<size_t>(px);

    if (list_start == list_end) {
        image_out[pixel_idx] = camera.background_value;
        return;
    }

    const uint32_t sub_samp = camera.sub_sample;
    const T sub_step = static_cast<T>(1.0) / static_cast<T>(sub_samp);
    const T half = static_cast<T>(0.5);
    const T depth_tol = TolParams<T>::DEPTH_BUFF_INV_Z_CMP;

    T pixel_accum = static_cast<T>(0.0);

    for (uint32_t sy = 0; sy < sub_samp; ++sy) {
        const T sub_y = static_cast<T>(py) + (static_cast<T>(sy) + half) * sub_step;
        for (uint32_t sx = 0; sx < sub_samp; ++sx) {
            const T sub_x = static_cast<T>(px) + (static_cast<T>(sx) + half) * sub_step;

            bool has_hit = false;
            T best_inv_z = static_cast<T>(0.0);
            uint32_t best_mesh_idx = 0;
            uint32_t best_elem_idx = 0;
            T best_weights[9];
            T best_xi = static_cast<T>(0.0);
            T best_eta = static_cast<T>(0.0);

            for (uint32_t ref_idx = list_start; ref_idx < list_end; ++ref_idx) {
                const TileElemRef ref = tile_elem_refs[ref_idx];
                const ElemBoundsDevice<T> box = mesh_bounds[ref.mesh_idx][ref.elem_idx];
                if (sub_x < box.x_min_f || sub_x > box.x_max_f ||
                    sub_y < box.y_min_f || sub_y > box.y_max_f)
                {
                    continue;
                }

                T cand_weights[9];
                T cand_inv_z = static_cast<T>(0.0);
                T cand_xi = static_cast<T>(0.0);
                T cand_eta = static_cast<T>(0.0);

                if (!solve_elem_hit<T>(
                        meshes[ref.mesh_idx],
                        ref.elem_idx,
                        sub_x,
                        sub_y,
                        camera.principal_point_x,
                        camera.principal_point_y,
                        cand_weights,
                        cand_inv_z,
                        cand_xi,
                        cand_eta))
                {
                    continue;
                }

                if (has_hit && (cand_inv_z + depth_tol < best_inv_z)) {
                    continue;
                }

                has_hit = true;
                best_inv_z = cand_inv_z;
                best_mesh_idx = ref.mesh_idx;
                best_elem_idx = ref.elem_idx;
                best_xi = cand_xi;
                best_eta = cand_eta;
                const uint32_t n_nodes = meshes[ref.mesh_idx].nodes_per_elem;
                for (uint32_t nn = 0; nn < n_nodes; ++nn) {
                    best_weights[nn] = cand_weights[nn];
                }
            }

            if (has_hit) {
                pixel_accum += shade_hit_fragment<T>(
                    meshes[best_mesh_idx],
                    best_elem_idx,
                    best_weights,
                    best_xi,
                    best_eta,
                    best_inv_z
                );
            } else {
                pixel_accum += camera.background_value;
            }
        }
    }

    const T inv_sub_total =
        static_cast<T>(1.0) / static_cast<T>(sub_samp * sub_samp);
    image_out[pixel_idx] = pixel_accum * inv_sub_total;
}

} // namespace riley_gpu

#endif // RILEY_RASTERENGINE_HIP_HPP
