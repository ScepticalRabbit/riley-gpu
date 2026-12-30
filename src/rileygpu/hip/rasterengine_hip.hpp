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
constexpr int MULTIROOT_NEWTON_ITER_MAX = 24;

template <typename T, int N>
__device__ __forceinline__ bool solve_high_ord_multiroot_certified(
    const luca_gpu::CameraDeviceParams<T> &camera,
    const MultiRootLeavesDevice<T> *mr_leaves,
    const T node_x[N],
    const T node_y[N],
    const T node_w[N],
    const T pixel_x,
    const T pixel_y,
    const T x_offset,
    const T y_offset,
    T weights_out[N],
    T &inv_z_out,
    T &xi_out,
    T &eta_out
) {
    uint8_t child_mask = 0x0Fu;
    uint8_t injective_mask = 0u;
    if (mr_leaves != nullptr && mr_leaves->valid != 0u) {
        child_mask = eval_multiroot_child_mask<T>(
            *mr_leaves, camera.multiroot_edge_fun_mode, pixel_x, pixel_y
        );
        if (child_mask == 0u) {
            return false;
        }
        injective_mask = mr_leaves->injective_mask;
    }

    const bool is_robust = (camera.solver_mode == RILEY_HIP_SOLVER_MULTIROOT_ROBUST);
    constexpr T CENT = (N == 6) ? (static_cast<T>(1.0) / static_cast<T>(3.0)) : static_cast<T>(0.0);

    T seed_xi[8];
    T seed_eta[8];
    int num_seeds = 0;

    if constexpr (N == 4) {
        num_seeds = 5;
        seed_xi[0] = static_cast<T>(0.0);  seed_eta[0] = static_cast<T>(0.0);
        seed_xi[1] = static_cast<T>(-0.5); seed_eta[1] = static_cast<T>(-0.5);
        seed_xi[2] = static_cast<T>(0.5);  seed_eta[2] = static_cast<T>(-0.5);
        seed_xi[3] = static_cast<T>(-0.5); seed_eta[3] = static_cast<T>(0.5);
        seed_xi[4] = static_cast<T>(0.5);  seed_eta[4] = static_cast<T>(0.5);
    } else if constexpr (N == 6) {
        const T corners[3][2] = { { 0, 0 }, { 1, 0 }, { 0, 1 } };
        if (is_robust) {
            num_seeds = 6;
            for (int ii = 0; ii < 3; ++ii) {
                seed_xi[ii] = CENT + static_cast<T>(0.75) * (corners[ii][0] - CENT);
                seed_eta[ii] = CENT + static_cast<T>(0.75) * (corners[ii][1] - CENT);
                seed_xi[ii + 3] = CENT + static_cast<T>(0.99) * (corners[ii][0] - CENT);
                seed_eta[ii + 3] = CENT + static_cast<T>(0.99) * (corners[ii][1] - CENT);
            }
        } else {
            num_seeds = 3;
            for (int ii = 0; ii < 3; ++ii) {
                seed_xi[ii] = CENT + static_cast<T>(0.95) * (corners[ii][0] - CENT);
                seed_eta[ii] = CENT + static_cast<T>(0.95) * (corners[ii][1] - CENT);
            }
        }
    } else {
        const T corners[4][2] = { { -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, 1 } };
        if (is_robust) {
            num_seeds = 8;
            for (int ii = 0; ii < 4; ++ii) {
                seed_xi[ii] = static_cast<T>(0.75) * corners[ii][0];
                seed_eta[ii] = static_cast<T>(0.75) * corners[ii][1];
                seed_xi[ii + 4] = static_cast<T>(0.99) * corners[ii][0];
                seed_eta[ii + 4] = static_cast<T>(0.99) * corners[ii][1];
            }
        } else {
            num_seeds = 4;
            for (int ii = 0; ii < 4; ++ii) {
                seed_xi[ii] = static_cast<T>(0.95) * corners[ii][0];
                seed_eta[ii] = static_cast<T>(0.95) * corners[ii][1];
            }
        }
    }

    bool found = false;
    T best_inv_z = static_cast<T>(0.0);
    T cand_weights[N];

    for (int ss = 0; ss < num_seeds; ++ss) {
        T cand_inv_z = static_cast<T>(0.0);
        T cand_xi = static_cast<T>(0.0);
        T cand_eta = static_cast<T>(0.0);
        T cand_norm_resid = static_cast<T>(0.0);

        if (solve_high_ord_newton_seeded<T, N, MULTIROOT_NEWTON_ITER_MAX>(
                node_x, node_y, node_w,
                pixel_x, pixel_y, x_offset, y_offset,
                seed_xi[ss], seed_eta[ss],
                is_robust,
                cand_weights, cand_inv_z, cand_xi, cand_eta, cand_norm_resid))
        {
            if (!found || cand_inv_z > best_inv_z) {
                found = true;
                best_inv_z = cand_inv_z;
                xi_out = cand_xi;
                eta_out = cand_eta;
                #pragma unroll
                for (int nn = 0; nn < N; ++nn) {
                    weights_out[nn] = cand_weights[nn];
                }
            }
            if (injective_mask != 0u) {
                child_mask = retire_solzhu_child<T, N>(
                    child_mask, injective_mask, cand_xi, cand_eta, cand_norm_resid
                );
                if (child_mask == 0u) {
                    break;
                }
            }
        }
    }

    if (found) {
        inv_z_out = best_inv_z;
    }
    return found;
}

template <typename T>
__device__ __forceinline__ bool solve_elem_hit(
    const luca_gpu::CameraDeviceParams<T> &camera,
    const MeshDeviceView<T> &mesh,
    const uint32_t elem_idx,
    const bool use_multiroot,
    const T sub_x,
    const T sub_y,
    const T x_off,
    const T y_off,
    T weights_out[9],
    T &inv_z_out,
    T &xi_out,
    T &eta_out
) {
    if (mesh.mesh_type == RILEY_HIP_MESH_TRI3OPT && mesh.tri3opt_pre != nullptr) {
        return solve_tri3opt_precalc<T>(
            mesh.tri3opt_pre[elem_idx], sub_x, sub_y, weights_out, inv_z_out, xi_out, eta_out
        );
    }

    // Single-root adaptive hull early-out & optional hull-based Newton seed.
    T sr_seed_xi = (mesh.mesh_type == RILEY_HIP_MESH_TRI6)
        ? (static_cast<T>(1.0) / static_cast<T>(3.0))
        : static_cast<T>(0.0);
    T sr_seed_eta = sr_seed_xi;
    const bool is_tri3 = (mesh.mesh_type == RILEY_HIP_MESH_TRI3 ||
                          mesh.mesh_type == RILEY_HIP_MESH_TRI3OPT);
    if (!is_tri3 && !use_multiroot &&
        camera.hull_mode == RILEY_HIP_HULL_BIN_AND_PRE_NEWTON &&
        mesh.sr_hulls != nullptr)
    {
        const bool want_seed = (camera.oneroot_seed_mode == RILEY_HIP_SEED_HULL);
        if (!test_single_root_hull<T>(
                mesh.sr_hulls[elem_idx],
                camera.oneroot_edge_fun_mode,
                want_seed,
                sub_x,
                sub_y,
                sr_seed_xi,
                sr_seed_eta))
        {
            return false;
        }
    }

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

    const MultiRootLeavesDevice<T> *mr =
        (mesh.mr_leaves != nullptr) ? &mesh.mr_leaves[elem_idx] : nullptr;

    switch (mesh.mesh_type) {
        case RILEY_HIP_MESH_TRI3:
        case RILEY_HIP_MESH_TRI3OPT:
            return solve_tri3_hyperb<T>(
                nx, ny, nz, sub_x, sub_y, weights_out, inv_z_out, xi_out, eta_out
            );
        case RILEY_HIP_MESH_QUAD4:
            if (use_multiroot) {
                return solve_high_ord_multiroot_certified<T, 4>(
                    camera, mr, nx, ny, nz, sub_x, sub_y, x_off, y_off,
                    weights_out, inv_z_out, xi_out, eta_out
                );
            }
            return solve_high_ord_newton<T, 4, RASTER_NEWTON_ITER_MAX>(
                nx, ny, nz, sub_x, sub_y, x_off, y_off, sr_seed_xi, sr_seed_eta,
                weights_out, inv_z_out, xi_out, eta_out
            );
        case RILEY_HIP_MESH_TRI6:
            if (use_multiroot) {
                return solve_high_ord_multiroot_certified<T, 6>(
                    camera, mr, nx, ny, nz, sub_x, sub_y, x_off, y_off,
                    weights_out, inv_z_out, xi_out, eta_out
                );
            }
            return solve_high_ord_newton<T, 6, RASTER_NEWTON_ITER_MAX>(
                nx, ny, nz, sub_x, sub_y, x_off, y_off, sr_seed_xi, sr_seed_eta,
                weights_out, inv_z_out, xi_out, eta_out
            );
        case RILEY_HIP_MESH_QUAD8:
            if (use_multiroot) {
                return solve_high_ord_multiroot_certified<T, 8>(
                    camera, mr, nx, ny, nz, sub_x, sub_y, x_off, y_off,
                    weights_out, inv_z_out, xi_out, eta_out
                );
            }
            return solve_high_ord_newton<T, 8, RASTER_NEWTON_ITER_MAX>(
                nx, ny, nz, sub_x, sub_y, x_off, y_off, sr_seed_xi, sr_seed_eta,
                weights_out, inv_z_out, xi_out, eta_out
            );
        case RILEY_HIP_MESH_QUAD9:
            if (use_multiroot) {
                return solve_high_ord_multiroot_certified<T, 9>(
                    camera, mr, nx, ny, nz, sub_x, sub_y, x_off, y_off,
                    weights_out, inv_z_out, xi_out, eta_out
                );
            }
            return solve_high_ord_newton<T, 9, RASTER_NEWTON_ITER_MAX>(
                nx, ny, nz, sub_x, sub_y, x_off, y_off, sr_seed_xi, sr_seed_eta,
                weights_out, inv_z_out, xi_out, eta_out
            );
        default:
            return false;
    }
}

template <typename T>
__device__ __forceinline__ void shade_subpixel(
    const luca_gpu::CameraDeviceParams<T> &camera,
    const MeshDeviceView<T> *meshes,
    const ElemBoundsDevice<T> *const *mesh_bounds,
    const TileElemRef *tile_elem_refs,
    const uint32_t list_start,
    const uint32_t list_end,
    const T obs_x,
    const T obs_y,
    const uint32_t out_chans,
    T out_vals[8]
) {
    const T depth_tol = TolParams<T>::DEPTH_BUFF_INV_Z_CMP;

    T sub_x = obs_x;
    T sub_y = obs_y;
    bool valid_ray = true;
    if (camera.distort.model_type != luca_gpu::DISTORT_NONE) {
        const T nx_d = (obs_x - camera.principal_point_x) / camera.focal_px_x;
        const T ny_d = (obs_y - camera.principal_point_y) / camera.focal_px_y;
        T nx_i = nx_d;
        T ny_i = ny_d;
        valid_ray = luca_gpu::distort_inv_norm<T>(
            camera.distort, nx_d, ny_d, nx_i, ny_i
        );
        sub_x = nx_i * camera.focal_px_x + camera.principal_point_x;
        sub_y = ny_i * camera.focal_px_y + camera.principal_point_y;
    }

    bool has_hit = false;
    T best_inv_z = static_cast<T>(0.0);
    uint32_t best_mesh_idx = 0;
    uint32_t best_elem_idx = 0;
    T best_weights[9];
    T best_xi = static_cast<T>(0.0);
    T best_eta = static_cast<T>(0.0);

    for (uint32_t ref_idx = list_start; valid_ray && ref_idx < list_end; ++ref_idx) {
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

        const bool use_multiroot =
            (camera.solver_mode != RILEY_HIP_SOLVER_SINGLEROOT) &&
            (box.root_class != 0);

        if (!solve_elem_hit<T>(
                camera,
                meshes[ref.mesh_idx],
                ref.elem_idx,
                use_multiroot,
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

        if (has_hit) {
            if (cand_inv_z + depth_tol < best_inv_z) {
                continue;
            }
            if (best_inv_z + depth_tol >= cand_inv_z) {
                if (ref.mesh_idx < best_mesh_idx ||
                    (ref.mesh_idx == best_mesh_idx && ref.elem_idx < best_elem_idx))
                {
                    continue;
                }
            }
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
        shade_hit_fragment<T>(
            meshes[best_mesh_idx],
            best_elem_idx,
            out_chans,
            best_weights,
            best_xi,
            best_eta,
            best_inv_z,
            out_vals
        );
    } else {
        for (uint32_t ch = 0; ch < out_chans; ++ch) {
            out_vals[ch] = camera.background_value;
        }
    }
}

template <typename T>
__global__ void raster_tiles_kernel(
    const uint32_t tiles_x,
    const MeshDeviceView<T> *meshes,
    const ElemBoundsDevice<T> *const *mesh_bounds,
    const uint32_t *tile_offsets,
    const TileElemRef *tile_elem_refs,
    T *image_out
) {
    const luca_gpu::CameraDeviceParams<T> &camera = luca_gpu::get_const_camera<T>();
    const uint32_t tile_x = blockIdx.x;
    const uint32_t tile_y = blockIdx.y;
    const uint32_t tile_id = tile_y * tiles_x + tile_x;
    const uint32_t list_start = tile_offsets[tile_id];
    const uint32_t list_end = tile_offsets[tile_id + 1];

    const size_t plane_stride =
        static_cast<size_t>(camera.pixels_num_x) * static_cast<size_t>(camera.pixels_num_y);
    const uint32_t out_chans = (camera.out_channels > 0 && camera.out_channels <= 8)
        ? camera.out_channels
        : 1u;

    const uint32_t sub_samp = camera.sub_sample;
    const T sub_step = static_cast<T>(1.0) / static_cast<T>(sub_samp);
    const T half = static_cast<T>(0.5);
    const T inv_sub_total =
        static_cast<T>(1.0) / static_cast<T>(sub_samp * sub_samp);

    for (uint32_t local_y = threadIdx.y; local_y < camera.tile_size; local_y += blockDim.y) {
        const uint32_t py = tile_y * camera.tile_size + local_y;
        if (py >= camera.pixels_num_y) {
            continue;
        }
        for (uint32_t local_x = threadIdx.x; local_x < camera.tile_size; local_x += blockDim.x) {
            const uint32_t px = tile_x * camera.tile_size + local_x;
            if (px >= camera.pixels_num_x) {
                continue;
            }

            const size_t pixel_idx =
                static_cast<size_t>(py) * static_cast<size_t>(camera.pixels_num_x) +
                static_cast<size_t>(px);

            if (list_start == list_end) {
                for (uint32_t ch = 0; ch < out_chans; ++ch) {
                    image_out[static_cast<size_t>(ch) * plane_stride + pixel_idx] =
                        camera.background_value;
                }
                continue;
            }

            T pixel_accum[8];
            for (uint32_t ch = 0; ch < out_chans; ++ch) {
                pixel_accum[ch] = static_cast<T>(0.0);
            }

            for (uint32_t sy = 0; sy < sub_samp; ++sy) {
                const T obs_y = static_cast<T>(py) + (static_cast<T>(sy) + half) * sub_step;
                for (uint32_t sx = 0; sx < sub_samp; ++sx) {
                    const T obs_x = static_cast<T>(px) + (static_cast<T>(sx) + half) * sub_step;
                    T frag_vals[8];
                    shade_subpixel<T>(
                        camera,
                        meshes,
                        mesh_bounds,
                        tile_elem_refs,
                        list_start,
                        list_end,
                        obs_x,
                        obs_y,
                        out_chans,
                        frag_vals
                    );
                    for (uint32_t ch = 0; ch < out_chans; ++ch) {
                        pixel_accum[ch] += frag_vals[ch];
                    }
                }
            }

            for (uint32_t ch = 0; ch < out_chans; ++ch) {
                image_out[static_cast<size_t>(ch) * plane_stride + pixel_idx] =
                    pixel_accum[ch] * inv_sub_total;
            }
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256) void raster_subpx_stripe_kernel(
    const uint32_t tiles_x,
    const uint32_t pad_w_px,
    const uint32_t stripe_y_offset_px,
    const uint32_t stripe_pad_h_px,
    const MeshDeviceView<T> *meshes,
    const ElemBoundsDevice<T> *const *mesh_bounds,
    const uint32_t *tile_offsets,
    const TileElemRef *tile_elem_refs,
    T *subpx_out
) {
    const luca_gpu::CameraDeviceParams<T> &camera = luca_gpu::get_const_camera<T>();
    const uint32_t ppx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t local_ppy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ppx >= pad_w_px || local_ppy >= stripe_pad_h_px) {
        return;
    }

    const uint32_t global_ppy = stripe_y_offset_px + local_ppy;
    const uint32_t tile_x = ppx / camera.tile_size;
    const uint32_t tile_y = global_ppy / camera.tile_size;
    const uint32_t tile_id = tile_y * tiles_x + tile_x;
    const uint32_t list_start = tile_offsets[tile_id];
    const uint32_t list_end = tile_offsets[tile_id + 1];

    const uint32_t sub_samp = camera.sub_sample;
    const size_t subpx_w = static_cast<size_t>(pad_w_px) * sub_samp;
    const size_t subpx_h = static_cast<size_t>(stripe_pad_h_px) * sub_samp;
    const size_t subpx_plane = subpx_w * subpx_h;
    const uint32_t out_chans = (camera.out_channels > 0 && camera.out_channels <= 8)
        ? camera.out_channels
        : 1u;

    const int32_t halo = static_cast<int32_t>(camera.psf_halo_px);
    const T px_obs = static_cast<T>(static_cast<int32_t>(ppx) - halo);
    const T py_obs = static_cast<T>(static_cast<int32_t>(global_ppy) - halo);
    const T sub_step = static_cast<T>(1.0) / static_cast<T>(sub_samp);
    const T half = static_cast<T>(0.5);

    if (list_start == list_end) {
        for (uint32_t sy = 0; sy < sub_samp; ++sy) {
            const size_t gy = static_cast<size_t>(local_ppy) * sub_samp + sy;
            for (uint32_t sx = 0; sx < sub_samp; ++sx) {
                const size_t gx = static_cast<size_t>(ppx) * sub_samp + sx;
                const size_t idx = gy * subpx_w + gx;
                for (uint32_t ch = 0; ch < out_chans; ++ch) {
                    subpx_out[static_cast<size_t>(ch) * subpx_plane + idx] =
                        camera.background_value;
                }
            }
        }
        return;
    }

    for (uint32_t sy = 0; sy < sub_samp; ++sy) {
        const T obs_y = py_obs + (static_cast<T>(sy) + half) * sub_step;
        const size_t gy = static_cast<size_t>(local_ppy) * sub_samp + sy;
        for (uint32_t sx = 0; sx < sub_samp; ++sx) {
            const T obs_x = px_obs + (static_cast<T>(sx) + half) * sub_step;
            const size_t gx = static_cast<size_t>(ppx) * sub_samp + sx;
            const size_t idx = gy * subpx_w + gx;
            T frag_vals[8];
            shade_subpixel<T>(
                camera,
                meshes,
                mesh_bounds,
                tile_elem_refs,
                list_start,
                list_end,
                obs_x,
                obs_y,
                out_chans,
                frag_vals
            );
            for (uint32_t ch = 0; ch < out_chans; ++ch) {
                subpx_out[static_cast<size_t>(ch) * subpx_plane + idx] = frag_vals[ch];
            }
        }
    }
}

template <typename T>
__global__ void psf_convolve_x_kernel(
    const T *subpx_src,
    const T *weights_x,
    const uint32_t out_chans,
    const uint32_t subpx_w,
    const uint32_t subpx_h,
    const uint32_t core_w_subpx,
    const uint32_t halo_subpx,
    const uint32_t radius_x,
    const T background_value,
    T *subpx_tmp
) {
    const uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    if (cx >= core_w_subpx || gy >= subpx_h) {
        return;
    }

    const size_t src_plane = static_cast<size_t>(subpx_w) * static_cast<size_t>(subpx_h);
    const size_t tmp_plane = static_cast<size_t>(core_w_subpx) * static_cast<size_t>(subpx_h);
    const int32_t src_x_center = static_cast<int32_t>(cx + halo_subpx);
    const uint32_t k_len = 2 * radius_x + 1;

    for (uint32_t ch = 0; ch < out_chans; ++ch) {
        const T *src_row =
            subpx_src + static_cast<size_t>(ch) * src_plane + static_cast<size_t>(gy) * subpx_w;
        T sum = static_cast<T>(0.0);
        for (uint32_t kk = 0; kk < k_len; ++kk) {
            const int32_t sx =
                src_x_center + static_cast<int32_t>(kk) - static_cast<int32_t>(radius_x);
            const T sample = (sx >= 0 && sx < static_cast<int32_t>(subpx_w))
                ? src_row[sx]
                : background_value;
            sum += weights_x[kk] * sample;
        }
        subpx_tmp[static_cast<size_t>(ch) * tmp_plane + static_cast<size_t>(gy) * core_w_subpx + cx] =
            sum;
    }
}

template <typename T>
__global__ void psf_convolve_y_downsample_kernel(
    const T *subpx_tmp,
    const T *weights_y,
    const uint32_t out_chans,
    const uint32_t pixels_num_x,
    const uint32_t pixels_num_y,
    const uint32_t stripe_core_y_start,
    const uint32_t stripe_core_h_px,
    const uint32_t sub_samp,
    const uint32_t subpx_h,
    const uint32_t halo_subpx,
    const uint32_t radius_y,
    const T background_value,
    T *image_out
) {
    const uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t local_py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= pixels_num_x || local_py >= stripe_core_h_px) {
        return;
    }
    const uint32_t py = stripe_core_y_start + local_py;
    if (py >= pixels_num_y) {
        return;
    }

    const uint32_t core_w_subpx = pixels_num_x * sub_samp;
    const size_t tmp_plane = static_cast<size_t>(core_w_subpx) * static_cast<size_t>(subpx_h);
    const size_t img_plane =
        static_cast<size_t>(pixels_num_x) * static_cast<size_t>(pixels_num_y);
    const size_t pixel_idx = static_cast<size_t>(py) * pixels_num_x + px;
    const uint32_t k_len = 2 * radius_y + 1;
    const T inv_sub_total = static_cast<T>(1.0) / static_cast<T>(sub_samp * sub_samp);

    for (uint32_t ch = 0; ch < out_chans; ++ch) {
        const T *tmp_ch = subpx_tmp + static_cast<size_t>(ch) * tmp_plane;
        T pixel_sum = static_cast<T>(0.0);
        for (uint32_t sy = 0; sy < sub_samp; ++sy) {
            const int32_t gy_center = static_cast<int32_t>(local_py * sub_samp + sy + halo_subpx);
            for (uint32_t sx = 0; sx < sub_samp; ++sx) {
                const uint32_t cx = px * sub_samp + sx;
                T sum_v = static_cast<T>(0.0);
                for (uint32_t kk = 0; kk < k_len; ++kk) {
                    const int32_t gy =
                        gy_center + static_cast<int32_t>(kk) - static_cast<int32_t>(radius_y);
                    const T sample = (gy >= 0 && gy < static_cast<int32_t>(subpx_h))
                        ? tmp_ch[static_cast<size_t>(gy) * core_w_subpx + cx]
                        : background_value;
                    sum_v += weights_y[kk] * sample;
                }
                pixel_sum += sum_v;
            }
        }
        image_out[static_cast<size_t>(ch) * img_plane + pixel_idx] = pixel_sum * inv_sub_total;
    }
}

template <typename T>
__global__ void psf_convolve_2d_downsample_kernel(
    const T *subpx_src,
    const T *weights_2d,
    const uint32_t out_chans,
    const uint32_t pixels_num_x,
    const uint32_t pixels_num_y,
    const uint32_t stripe_core_y_start,
    const uint32_t stripe_core_h_px,
    const uint32_t sub_samp,
    const uint32_t subpx_w,
    const uint32_t subpx_h,
    const uint32_t halo_subpx,
    const uint32_t radius_x,
    const uint32_t radius_y,
    const T background_value,
    T *image_out
) {
    const uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t local_py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= pixels_num_x || local_py >= stripe_core_h_px) {
        return;
    }
    const uint32_t py = stripe_core_y_start + local_py;
    if (py >= pixels_num_y) {
        return;
    }

    const size_t src_plane = static_cast<size_t>(subpx_w) * static_cast<size_t>(subpx_h);
    const size_t img_plane =
        static_cast<size_t>(pixels_num_x) * static_cast<size_t>(pixels_num_y);
    const size_t pixel_idx = static_cast<size_t>(py) * pixels_num_x + px;
    const uint32_t kw = 2 * radius_x + 1;
    const uint32_t kh = 2 * radius_y + 1;
    const T inv_sub_total = static_cast<T>(1.0) / static_cast<T>(sub_samp * sub_samp);

    for (uint32_t ch = 0; ch < out_chans; ++ch) {
        const T *src_ch = subpx_src + static_cast<size_t>(ch) * src_plane;
        T pixel_sum = static_cast<T>(0.0);
        for (uint32_t sy = 0; sy < sub_samp; ++sy) {
            const int32_t gy_center = static_cast<int32_t>(local_py * sub_samp + sy + halo_subpx);
            for (uint32_t sx = 0; sx < sub_samp; ++sx) {
                const int32_t gx_center = static_cast<int32_t>(px * sub_samp + sx + halo_subpx);
                T sum = static_cast<T>(0.0);
                for (uint32_t ky = 0; ky < kh; ++ky) {
                    const int32_t gy =
                        gy_center + static_cast<int32_t>(ky) - static_cast<int32_t>(radius_y);
                    const bool y_ok = (gy >= 0 && gy < static_cast<int32_t>(subpx_h));
                    const size_t w_row = static_cast<size_t>(ky) * kw;
                    const T *src_row =
                        y_ok ? (src_ch + static_cast<size_t>(gy) * subpx_w) : nullptr;
                    for (uint32_t kx = 0; kx < kw; ++kx) {
                        const int32_t gx =
                            gx_center + static_cast<int32_t>(kx) - static_cast<int32_t>(radius_x);
                        const T sample = (y_ok && gx >= 0 && gx < static_cast<int32_t>(subpx_w))
                            ? src_row[gx]
                            : background_value;
                        sum += weights_2d[w_row + kx] * sample;
                    }
                }
                pixel_sum += sum;
            }
        }
        image_out[static_cast<size_t>(ch) * img_plane + pixel_idx] = pixel_sum * inv_sub_total;
    }
}

// --------------------------------------------------------------------------------------
// Tile-Local PSF Batch Kernels (BufferMode::tile_local)
// --------------------------------------------------------------------------------------

template <typename T>
__global__ __launch_bounds__(256) void raster_tile_local_subpx_kernel(
    const uint32_t pad_tiles_x,
    const uint32_t pad_w_px,
    const uint32_t pad_h_px,
    const uint32_t core_tiles_x,
    const uint32_t batch_tile_start,
    const uint32_t tile_pad_px,
    const MeshDeviceView<T> *meshes,
    const ElemBoundsDevice<T> *const *mesh_bounds,
    const uint32_t *tile_offsets,
    const TileElemRef *tile_elem_refs,
    T *batch_subpx_out
) {
    const luca_gpu::CameraDeviceParams<T> &camera = luca_gpu::get_const_camera<T>();
    const uint32_t local_ppx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t local_ppy = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t batch_idx = blockIdx.z;
    if (local_ppx >= tile_pad_px || local_ppy >= tile_pad_px) {
        return;
    }

    const uint32_t core_tile_id = batch_tile_start + batch_idx;
    const uint32_t core_tx = core_tile_id % core_tiles_x;
    const uint32_t core_ty = core_tile_id / core_tiles_x;

    const uint32_t global_ppx = core_tx * camera.tile_size + local_ppx;
    const uint32_t global_ppy = core_ty * camera.tile_size + local_ppy;

    const uint32_t sub_samp = camera.sub_sample;
    const size_t tile_subpx_w = static_cast<size_t>(tile_pad_px) * sub_samp;
    const size_t tile_plane = tile_subpx_w * tile_subpx_w;
    const uint32_t out_chans = (camera.out_channels > 0 && camera.out_channels <= 8)
        ? camera.out_channels
        : 1u;
    T *tile_buf = batch_subpx_out + static_cast<size_t>(batch_idx) * out_chans * tile_plane;

    if (global_ppx >= pad_w_px || global_ppy >= pad_h_px) {
        for (uint32_t sy = 0; sy < sub_samp; ++sy) {
            const size_t gy = static_cast<size_t>(local_ppy) * sub_samp + sy;
            for (uint32_t sx = 0; sx < sub_samp; ++sx) {
                const size_t gx = static_cast<size_t>(local_ppx) * sub_samp + sx;
                const size_t idx = gy * tile_subpx_w + gx;
                for (uint32_t ch = 0; ch < out_chans; ++ch) {
                    tile_buf[static_cast<size_t>(ch) * tile_plane + idx] = camera.background_value;
                }
            }
        }
        return;
    }

    const uint32_t pad_tx = global_ppx / camera.tile_size;
    const uint32_t pad_ty = global_ppy / camera.tile_size;
    const uint32_t pad_tile_id = pad_ty * pad_tiles_x + pad_tx;
    const uint32_t list_start = tile_offsets[pad_tile_id];
    const uint32_t list_end = tile_offsets[pad_tile_id + 1];

    const int32_t halo = static_cast<int32_t>(camera.psf_halo_px);
    const T px_obs = static_cast<T>(static_cast<int32_t>(global_ppx) - halo);
    const T py_obs = static_cast<T>(static_cast<int32_t>(global_ppy) - halo);
    const T sub_step = static_cast<T>(1.0) / static_cast<T>(sub_samp);
    const T half = static_cast<T>(0.5);

    if (list_start == list_end) {
        for (uint32_t sy = 0; sy < sub_samp; ++sy) {
            const size_t gy = static_cast<size_t>(local_ppy) * sub_samp + sy;
            for (uint32_t sx = 0; sx < sub_samp; ++sx) {
                const size_t gx = static_cast<size_t>(local_ppx) * sub_samp + sx;
                const size_t idx = gy * tile_subpx_w + gx;
                for (uint32_t ch = 0; ch < out_chans; ++ch) {
                    tile_buf[static_cast<size_t>(ch) * tile_plane + idx] = camera.background_value;
                }
            }
        }
        return;
    }

    for (uint32_t sy = 0; sy < sub_samp; ++sy) {
        const T obs_y = py_obs + (static_cast<T>(sy) + half) * sub_step;
        const size_t gy = static_cast<size_t>(local_ppy) * sub_samp + sy;
        for (uint32_t sx = 0; sx < sub_samp; ++sx) {
            const T obs_x = px_obs + (static_cast<T>(sx) + half) * sub_step;
            const size_t gx = static_cast<size_t>(local_ppx) * sub_samp + sx;
            const size_t idx = gy * tile_subpx_w + gx;
            T frag_vals[8];
            shade_subpixel<T>(
                camera,
                meshes,
                mesh_bounds,
                tile_elem_refs,
                list_start,
                list_end,
                obs_x,
                obs_y,
                out_chans,
                frag_vals
            );
            for (uint32_t ch = 0; ch < out_chans; ++ch) {
                tile_buf[static_cast<size_t>(ch) * tile_plane + idx] = frag_vals[ch];
            }
        }
    }
}

template <typename T>
__global__ void psf_tile_local_x_kernel(
    const T *batch_subpx_src,
    const T *weights_x,
    const uint32_t out_chans,
    const uint32_t tile_subpx_w,
    const uint32_t tile_core_subpx,
    const uint32_t halo_subpx,
    const uint32_t radius_x,
    const T background_value,
    T *batch_subpx_tmp
) {
    const uint32_t cx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t gy = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t batch_idx = blockIdx.z;
    if (cx >= tile_core_subpx || gy >= tile_subpx_w) {
        return;
    }

    const size_t src_plane = static_cast<size_t>(tile_subpx_w) * tile_subpx_w;
    const size_t tmp_plane = static_cast<size_t>(tile_core_subpx) * tile_subpx_w;
    const T *src_base = batch_subpx_src + static_cast<size_t>(batch_idx) * out_chans * src_plane;
    T *tmp_base = batch_subpx_tmp + static_cast<size_t>(batch_idx) * out_chans * tmp_plane;
    const int32_t src_x_center = static_cast<int32_t>(cx + halo_subpx);
    const uint32_t k_len = 2 * radius_x + 1;

    for (uint32_t ch = 0; ch < out_chans; ++ch) {
        const T *src_row =
            src_base + static_cast<size_t>(ch) * src_plane + static_cast<size_t>(gy) * tile_subpx_w;
        T sum = static_cast<T>(0.0);
        for (uint32_t kk = 0; kk < k_len; ++kk) {
            const int32_t sx =
                src_x_center + static_cast<int32_t>(kk) - static_cast<int32_t>(radius_x);
            const T sample = (sx >= 0 && sx < static_cast<int32_t>(tile_subpx_w))
                ? src_row[sx]
                : background_value;
            sum += weights_x[kk] * sample;
        }
        tmp_base[static_cast<size_t>(ch) * tmp_plane +
                 static_cast<size_t>(gy) * tile_core_subpx + cx] = sum;
    }
}

template <typename T>
__global__ void psf_tile_local_y_downsample_kernel(
    const T *batch_subpx_tmp,
    const T *weights_y,
    const uint32_t out_chans,
    const uint32_t pixels_num_x,
    const uint32_t pixels_num_y,
    const uint32_t tile_size,
    const uint32_t core_tiles_x,
    const uint32_t batch_tile_start,
    const uint32_t sub_samp,
    const uint32_t tile_subpx_w,
    const uint32_t tile_core_subpx,
    const uint32_t halo_subpx,
    const uint32_t radius_y,
    const T background_value,
    T *image_out
) {
    const uint32_t local_px = threadIdx.x;
    const uint32_t local_py = threadIdx.y;
    const uint32_t batch_idx = blockIdx.x;
    if (local_px >= tile_size || local_py >= tile_size) {
        return;
    }

    const uint32_t core_tile_id = batch_tile_start + batch_idx;
    const uint32_t core_tx = core_tile_id % core_tiles_x;
    const uint32_t core_ty = core_tile_id / core_tiles_x;
    const uint32_t px = core_tx * tile_size + local_px;
    const uint32_t py = core_ty * tile_size + local_py;
    if (px >= pixels_num_x || py >= pixels_num_y) {
        return;
    }

    const size_t tmp_plane = static_cast<size_t>(tile_core_subpx) * tile_subpx_w;
    const T *tmp_base = batch_subpx_tmp + static_cast<size_t>(batch_idx) * out_chans * tmp_plane;
    const size_t img_plane =
        static_cast<size_t>(pixels_num_x) * static_cast<size_t>(pixels_num_y);
    const size_t pixel_idx = static_cast<size_t>(py) * pixels_num_x + px;
    const uint32_t k_len = 2 * radius_y + 1;
    const T inv_sub_total = static_cast<T>(1.0) / static_cast<T>(sub_samp * sub_samp);

    for (uint32_t ch = 0; ch < out_chans; ++ch) {
        const T *tmp_ch = tmp_base + static_cast<size_t>(ch) * tmp_plane;
        T pixel_sum = static_cast<T>(0.0);
        for (uint32_t sy = 0; sy < sub_samp; ++sy) {
            const int32_t gy_center = static_cast<int32_t>(local_py * sub_samp + sy + halo_subpx);
            for (uint32_t sx = 0; sx < sub_samp; ++sx) {
                const uint32_t cx = local_px * sub_samp + sx;
                T sum_v = static_cast<T>(0.0);
                for (uint32_t kk = 0; kk < k_len; ++kk) {
                    const int32_t gy =
                        gy_center + static_cast<int32_t>(kk) - static_cast<int32_t>(radius_y);
                    const T sample = (gy >= 0 && gy < static_cast<int32_t>(tile_subpx_w))
                        ? tmp_ch[static_cast<size_t>(gy) * tile_core_subpx + cx]
                        : background_value;
                    sum_v += weights_y[kk] * sample;
                }
                pixel_sum += sum_v;
            }
        }
        image_out[static_cast<size_t>(ch) * img_plane + pixel_idx] = pixel_sum * inv_sub_total;
    }
}

template <typename T>
__global__ void psf_tile_local_2d_downsample_kernel(
    const T *batch_subpx_src,
    const T *weights_2d,
    const uint32_t out_chans,
    const uint32_t pixels_num_x,
    const uint32_t pixels_num_y,
    const uint32_t tile_size,
    const uint32_t core_tiles_x,
    const uint32_t batch_tile_start,
    const uint32_t sub_samp,
    const uint32_t tile_subpx_w,
    const uint32_t halo_subpx,
    const uint32_t radius_x,
    const uint32_t radius_y,
    const T background_value,
    T *image_out
) {
    const uint32_t local_px = threadIdx.x;
    const uint32_t local_py = threadIdx.y;
    const uint32_t batch_idx = blockIdx.x;
    if (local_px >= tile_size || local_py >= tile_size) {
        return;
    }

    const uint32_t core_tile_id = batch_tile_start + batch_idx;
    const uint32_t core_tx = core_tile_id % core_tiles_x;
    const uint32_t core_ty = core_tile_id / core_tiles_x;
    const uint32_t px = core_tx * tile_size + local_px;
    const uint32_t py = core_ty * tile_size + local_py;
    if (px >= pixels_num_x || py >= pixels_num_y) {
        return;
    }

    const size_t src_plane = static_cast<size_t>(tile_subpx_w) * tile_subpx_w;
    const T *src_base = batch_subpx_src + static_cast<size_t>(batch_idx) * out_chans * src_plane;
    const size_t img_plane =
        static_cast<size_t>(pixels_num_x) * static_cast<size_t>(pixels_num_y);
    const size_t pixel_idx = static_cast<size_t>(py) * pixels_num_x + px;
    const uint32_t kw = 2 * radius_x + 1;
    const uint32_t kh = 2 * radius_y + 1;
    const T inv_sub_total = static_cast<T>(1.0) / static_cast<T>(sub_samp * sub_samp);

    for (uint32_t ch = 0; ch < out_chans; ++ch) {
        const T *src_ch = src_base + static_cast<size_t>(ch) * src_plane;
        T pixel_sum = static_cast<T>(0.0);
        for (uint32_t sy = 0; sy < sub_samp; ++sy) {
            const int32_t gy_center = static_cast<int32_t>(local_py * sub_samp + sy + halo_subpx);
            for (uint32_t sx = 0; sx < sub_samp; ++sx) {
                const int32_t gx_center =
                    static_cast<int32_t>(local_px * sub_samp + sx + halo_subpx);
                T sum = static_cast<T>(0.0);
                for (uint32_t ky = 0; ky < kh; ++ky) {
                    const int32_t gy =
                        gy_center + static_cast<int32_t>(ky) - static_cast<int32_t>(radius_y);
                    const bool y_ok = (gy >= 0 && gy < static_cast<int32_t>(tile_subpx_w));
                    const size_t w_row = static_cast<size_t>(ky) * kw;
                    const T *src_row =
                        y_ok ? (src_ch + static_cast<size_t>(gy) * tile_subpx_w) : nullptr;
                    for (uint32_t kx = 0; kx < kw; ++kx) {
                        const int32_t gx =
                            gx_center + static_cast<int32_t>(kx) - static_cast<int32_t>(radius_x);
                        const T sample = (y_ok && gx >= 0 && gx < static_cast<int32_t>(tile_subpx_w))
                            ? src_row[gx]
                            : background_value;
                        sum += weights_2d[w_row + kx] * sample;
                    }
                }
                pixel_sum += sum;
            }
        }
        image_out[static_cast<size_t>(ch) * img_plane + pixel_idx] = pixel_sum * inv_sub_total;
    }
}

} // namespace riley_gpu

#endif // RILEY_RASTERENGINE_HIP_HPP
