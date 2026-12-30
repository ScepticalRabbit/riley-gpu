// --------------------------------------------------------------------------------------
// Riley GPU: Raster Frontend Kernels (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_RASTERFRONTEND_HIP_HPP
#define RILEY_RASTERFRONTEND_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include "riley_hip.h"
#include "lagomath_hip.hpp"
#include "luca_hip.hpp"
#include "geometrykernels_hip.hpp"
#include "elemfacing_hip.hpp"
#include "hulladaptive_hip.hpp"
#include "hullmultiroot_hip.hpp"

namespace riley_gpu {

template <typename T>
struct ElemBoundsDevice {
    T x_min_f;
    T x_max_f;
    T y_min_f;
    T y_max_f;
    uint32_t tile_x_min;
    uint32_t tile_x_max;
    uint32_t tile_y_min;
    uint32_t tile_y_max;
    uint32_t visible;
    uint32_t root_class;
};

template <typename T>
__global__ __launch_bounds__(256) void deform_and_transform_nodes_kernel(
    const uint32_t mesh_type,
    const uint32_t nodes_num,
    const T *coords_ref_xyz,
    const T *disp_xyz,
    T *coords_def_xyz,
    T *coords_proj_xyz
) {
    const luca_gpu::CameraDeviceParams<T> &camera = luca_gpu::get_const_camera<T>();
    const uint32_t node_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_idx >= nodes_num) {
        return;
    }

    const size_t base = static_cast<size_t>(node_idx) * 3;
    lagomath_gpu::Vec3<T> world_pt;
    world_pt.x = coords_ref_xyz[base + 0];
    world_pt.y = coords_ref_xyz[base + 1];
    world_pt.z = coords_ref_xyz[base + 2];

    if (disp_xyz != nullptr) {
        world_pt.x += disp_xyz[base + 0];
        world_pt.y += disp_xyz[base + 1];
        world_pt.z += disp_xyz[base + 2];
    }

    if (coords_def_xyz != nullptr) {
        coords_def_xyz[base + 0] = world_pt.x;
        coords_def_xyz[base + 1] = world_pt.y;
        coords_def_xyz[base + 2] = world_pt.z;
    }

    const bool is_tri3 = (mesh_type == RILEY_HIP_MESH_TRI3 ||
                          mesh_type == RILEY_HIP_MESH_TRI3OPT);
    const lagomath_gpu::Vec3<T> proj_pt = is_tri3
        ? luca_gpu::transform_world_to_raster(camera, world_pt)
        : luca_gpu::transform_world_to_clip_px(camera, world_pt);

    coords_proj_xyz[base + 0] = proj_pt.x;
    coords_proj_xyz[base + 1] = proj_pt.y;
    coords_proj_xyz[base + 2] = proj_pt.z;
}

template <typename T>
__global__ __launch_bounds__(256) void calc_elem_bounds_kernel(
    const uint32_t mesh_type,
    const uint32_t elems_num,
    const uint32_t nodes_per_elem,
    const uint32_t tiles_x,
    const uint32_t tiles_y,
    const T *coords_proj_xyz,
    const uint32_t *connect,
    ElemBoundsDevice<T> *bounds_out,
    SingleRootHullDevice<T> *sr_hulls_out,
    MultiRootLeavesDevice<T> *mr_leaves_out,
    Tri3OptPrecalcDevice<T> *tri3opt_pre_out
) {
    const luca_gpu::CameraDeviceParams<T> &camera = luca_gpu::get_const_camera<T>();
    const uint32_t elem_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (elem_idx >= elems_num) {
        return;
    }

    ElemBoundsDevice<T> out;
    out.visible = 0;
    out.root_class = 0;

    T nx[9];
    T ny[9];
    T nz[9];
    const uint32_t *elem_nodes = connect + static_cast<size_t>(elem_idx) * nodes_per_elem;
    for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
        const size_t base = static_cast<size_t>(elem_nodes[nn]) * 3;
        nx[nn] = coords_proj_xyz[base + 0];
        ny[nn] = coords_proj_xyz[base + 1];
        nz[nn] = coords_proj_xyz[base + 2];
        if (nz[nn] <= TolParams<T>::BEHIND_CAMERA_Z ||
            nz[nn] <= TolParams<T>::PROJECTIVE_Z_MIN)
        {
            bounds_out[elem_idx] = out;
            return;
        }
    }

    const bool is_tri3 = (mesh_type == RILEY_HIP_MESH_TRI3 ||
                          mesh_type == RILEY_HIP_MESH_TRI3OPT);
    T x_min = static_cast<T>(1e30);
    T x_max = static_cast<T>(-1e30);
    T y_min = static_cast<T>(1e30);
    T y_max = static_cast<T>(-1e30);

    if (is_tri3) {
        const T signed_area = edge_fun_3(
            nx[0], ny[0], nx[1], ny[1], nx[2], ny[2]
        );
        if (signed_area <= TolParams<T>::TRI3_SIGNED_AREA) {
            bounds_out[elem_idx] = out;
            return;
        }
        for (int nn = 0; nn < 3; ++nn) {
            x_min = lagomath_gpu::min_val(x_min, nx[nn]);
            x_max = lagomath_gpu::max_val(x_max, nx[nn]);
            y_min = lagomath_gpu::min_val(y_min, ny[nn]);
            y_max = lagomath_gpu::max_val(y_max, ny[nn]);
        }
        if (mesh_type == RILEY_HIP_MESH_TRI3OPT && tri3opt_pre_out != nullptr) {
            prepare_tri3opt_precalc<T>(nx, ny, nz, signed_area, tri3opt_pre_out[elem_idx]);
        }
    } else {
        // Exact Bernstein control points & facing classification (matching elemfacing.zig).
        T ctrl_x[9];
        T ctrl_y[9];
        T ctrl_z[9];
        int ctrl_count = 0;
        uint32_t facing = FACING_UNCERTAIN;
        const double min_depth = static_cast<double>(TolParams<T>::PROJECTIVE_Z_MIN);

        if (mesh_type == RILEY_HIP_MESH_QUAD4) {
            ctrl_count = 4;
            bernstein_control_axis<T, 4>(nx, ctrl_x);
            bernstein_control_axis<T, 4>(ny, ctrl_y);
            bernstein_control_axis<T, 4>(nz, ctrl_z);
            facing = classify_elem_facing<T, 4>(ctrl_x, ctrl_y, ctrl_z, min_depth);
        } else if (mesh_type == RILEY_HIP_MESH_TRI6) {
            ctrl_count = 6;
            bernstein_control_axis<T, 6>(nx, ctrl_x);
            bernstein_control_axis<T, 6>(ny, ctrl_y);
            bernstein_control_axis<T, 6>(nz, ctrl_z);
            facing = classify_elem_facing<T, 6>(ctrl_x, ctrl_y, ctrl_z, min_depth);
        } else if (mesh_type == RILEY_HIP_MESH_QUAD8) {
            ctrl_count = 9;
            bernstein_control_axis<T, 8>(nx, ctrl_x);
            bernstein_control_axis<T, 8>(ny, ctrl_y);
            bernstein_control_axis<T, 8>(nz, ctrl_z);
            facing = classify_elem_facing<T, 8>(ctrl_x, ctrl_y, ctrl_z, min_depth);
        } else if (mesh_type == RILEY_HIP_MESH_QUAD9) {
            ctrl_count = 9;
            bernstein_control_axis<T, 9>(nx, ctrl_x);
            bernstein_control_axis<T, 9>(ny, ctrl_y);
            bernstein_control_axis<T, 9>(nz, ctrl_z);
            facing = classify_elem_facing<T, 9>(ctrl_x, ctrl_y, ctrl_z, min_depth);
        }

        if (facing == FACING_BACK) {
            bounds_out[elem_idx] = out;
            return;
        }
        out.root_class = (facing == FACING_UNCERTAIN) ? 1u : 0u;
        const bool use_multiroot =
            (camera.solver_mode != RILEY_HIP_SOLVER_SINGLEROOT) && (out.root_class != 0u);

        if (use_multiroot) {
            if (mr_leaves_out != nullptr) {
                MultiRootLeavesDevice<T> &mr = mr_leaves_out[elem_idx];
                if (mesh_type == RILEY_HIP_MESH_QUAD4) {
                    prepare_four_bezier_leaves<T, 4>(
                        camera, nx, ny, nz, camera.multiroot_patch_cert, mr
                    );
                } else if (mesh_type == RILEY_HIP_MESH_TRI6) {
                    prepare_four_bezier_leaves<T, 6>(
                        camera, nx, ny, nz, camera.multiroot_patch_cert, mr
                    );
                } else if (mesh_type == RILEY_HIP_MESH_QUAD8) {
                    prepare_four_bezier_leaves<T, 8>(
                        camera, nx, ny, nz, camera.multiroot_patch_cert, mr
                    );
                } else {
                    prepare_four_bezier_leaves<T, 9>(
                        camera, nx, ny, nz, camera.multiroot_patch_cert, mr
                    );
                }
                for (int ll = 0; ll < 4; ++ll) {
                    if (mr.leaves[ll].count >= 3) {
                        x_min = lagomath_gpu::min_val(x_min, mr.leaves[ll].bbox[0]);
                        x_max = lagomath_gpu::max_val(x_max, mr.leaves[ll].bbox[1]);
                        y_min = lagomath_gpu::min_val(y_min, mr.leaves[ll].bbox[2]);
                        y_max = lagomath_gpu::max_val(y_max, mr.leaves[ll].bbox[3]);
                    }
                }
            }
            // Fallback to Bernstein control hull if leaves were empty.
            if (x_min > x_max) {
                for (int kk = 0; kk < ctrl_count; ++kk) {
                    if (ctrl_z[kk] > TolParams<T>::PROJECTIVE_Z_MIN) {
                        const T rx = ctrl_x[kk] / ctrl_z[kk] + camera.principal_point_x;
                        const T ry = ctrl_y[kk] / ctrl_z[kk] + camera.principal_point_y;
                        x_min = lagomath_gpu::min_val(x_min, rx);
                        x_max = lagomath_gpu::max_val(x_max, rx);
                        y_min = lagomath_gpu::min_val(y_min, ry);
                        y_max = lagomath_gpu::max_val(y_max, ry);
                    }
                }
            }
        } else {
            // Single-root path: adaptive hull or padded nodal bbox.
            bool built_hull = false;
            if (camera.hull_mode != RILEY_HIP_HULL_OFF && sr_hulls_out != nullptr) {
                T hx[8];
                T hy[8];
                int nh = 0;
                if (mesh_type == RILEY_HIP_MESH_QUAD4) {
                    built_hull = build_adaptive_hull_points<T, 4>(
                        camera, nx, ny, nz, camera.hull_fallback, hx, hy, nh
                    );
                    if (built_hull) {
                        make_adaptive_tessellation<T, 4>(hx, hy, sr_hulls_out[elem_idx]);
                    }
                } else if (mesh_type == RILEY_HIP_MESH_TRI6) {
                    built_hull = build_adaptive_hull_points<T, 6>(
                        camera, nx, ny, nz, camera.hull_fallback, hx, hy, nh
                    );
                    if (built_hull) {
                        make_adaptive_tessellation<T, 6>(hx, hy, sr_hulls_out[elem_idx]);
                    }
                } else if (mesh_type == RILEY_HIP_MESH_QUAD8) {
                    built_hull = build_adaptive_hull_points<T, 8>(
                        camera, nx, ny, nz, camera.hull_fallback, hx, hy, nh
                    );
                    if (built_hull) {
                        make_adaptive_tessellation<T, 8>(hx, hy, sr_hulls_out[elem_idx]);
                    }
                } else {
                    built_hull = build_adaptive_hull_points<T, 9>(
                        camera, nx, ny, nz, camera.hull_fallback, hx, hy, nh
                    );
                    if (built_hull) {
                        make_adaptive_tessellation<T, 9>(hx, hy, sr_hulls_out[elem_idx]);
                    }
                }
                if (built_hull) {
                    for (int hh = 0; hh < nh; ++hh) {
                        x_min = lagomath_gpu::min_val(x_min, hx[hh]);
                        x_max = lagomath_gpu::max_val(x_max, hx[hh]);
                        y_min = lagomath_gpu::min_val(y_min, hy[hh]);
                        y_max = lagomath_gpu::max_val(y_max, hy[hh]);
                    }
                } else {
                    sr_hulls_out[elem_idx].valid = 0;
                }
            } else if (sr_hulls_out != nullptr) {
                sr_hulls_out[elem_idx].valid = 0;
            }

            if (!built_hull) {
                for (uint32_t nn = 0; nn < nodes_per_elem; ++nn) {
                    const T rx = nx[nn] / nz[nn] + camera.principal_point_x;
                    const T ry = ny[nn] / nz[nn] + camera.principal_point_y;
                    x_min = lagomath_gpu::min_val(x_min, rx);
                    x_max = lagomath_gpu::max_val(x_max, rx);
                    y_min = lagomath_gpu::min_val(y_min, ry);
                    y_max = lagomath_gpu::max_val(y_max, ry);
                }
                const T pad_frac = camera.nodal_bbox_padding_fraction;
                const T pad_x = (x_max - x_min) * pad_frac;
                const T pad_y = (y_max - y_min) * pad_frac;
                x_min -= pad_x;
                x_max += pad_x;
                y_min -= pad_y;
                y_max += pad_y;
            }
        }
    }

    // Store ideal bounds for pre-Newton rejection in ideal raster space.
    out.x_min_f = x_min;
    out.x_max_f = x_max;
    out.y_min_f = y_min;
    out.y_max_f = y_max;

    // For distorted cameras, intersect ideal bounds with ideal_sensor_bounds and
    // adaptively sample edges using distort_edge_spacing_px.
    T obs_x_min = x_min;
    T obs_x_max = x_max;
    T obs_y_min = y_min;
    T obs_y_max = y_max;
    if (camera.distort.model_type != luca_gpu::DISTORT_NONE) {
        T walk_x_min = x_min;
        T walk_x_max = x_max;
        T walk_y_min = y_min;
        T walk_y_max = y_max;
        if (camera.has_ideal_sensor_bounds != 0u) {
            walk_x_min = lagomath_gpu::max_val(walk_x_min, camera.ideal_sensor_x_min);
            walk_x_max = lagomath_gpu::min_val(walk_x_max, camera.ideal_sensor_x_max);
            walk_y_min = lagomath_gpu::max_val(walk_y_min, camera.ideal_sensor_y_min);
            walk_y_max = lagomath_gpu::min_val(walk_y_max, camera.ideal_sensor_y_max);
            if (walk_x_min > walk_x_max || walk_y_min > walk_y_max) {
                bounds_out[elem_idx] = out;
                return;
            }
        }

        obs_x_min = static_cast<T>(1e30);
        obs_x_max = static_cast<T>(-1e30);
        obs_y_min = static_cast<T>(1e30);
        obs_y_max = static_cast<T>(-1e30);

        const T spacing = (camera.distort_edge_spacing_px > static_cast<T>(0.0))
            ? camera.distort_edge_spacing_px
            : static_cast<T>(1.0);
        const T span_x = walk_x_max - walk_x_min;
        const T span_y = walk_y_max - walk_y_min;
        const int steps_x = lagomath_gpu::max_val(
            1,
            lagomath_gpu::min_val(256, static_cast<int>(ceil(span_x / spacing)))
        );
        const int steps_y = lagomath_gpu::max_val(
            1,
            lagomath_gpu::min_val(256, static_cast<int>(ceil(span_y / spacing)))
        );
        const T dx = span_x / static_cast<T>(steps_x);
        const T dy = span_y / static_cast<T>(steps_y);

        auto sample_pt = [&](const T ix, const T iy) {
            const T nx_i = (ix - camera.principal_point_x) / camera.focal_px_x;
            const T ny_i = (iy - camera.principal_point_y) / camera.focal_px_y;
            T nx_d = nx_i;
            T ny_d = ny_i;
            if (luca_gpu::distort_ford_norm<T>(camera.distort, nx_i, ny_i, nx_d, ny_d)) {
                const T ox = nx_d * camera.focal_px_x + camera.principal_point_x;
                const T oy = ny_d * camera.focal_px_y + camera.principal_point_y;
                obs_x_min = lagomath_gpu::min_val(obs_x_min, ox);
                obs_x_max = lagomath_gpu::max_val(obs_x_max, ox);
                obs_y_min = lagomath_gpu::min_val(obs_y_min, oy);
                obs_y_max = lagomath_gpu::max_val(obs_y_max, oy);
            }
        };

        for (int ss = 0; ss <= steps_x; ++ss) {
            const T sx = walk_x_min + static_cast<T>(ss) * dx;
            sample_pt(sx, walk_y_min);
            sample_pt(sx, walk_y_max);
        }
        for (int ss = 1; ss < steps_y; ++ss) {
            const T sy = walk_y_min + static_cast<T>(ss) * dy;
            sample_pt(walk_x_min, sy);
            sample_pt(walk_x_max, sy);
        }

        if (obs_x_min > obs_x_max || obs_y_min > obs_y_max) {
            bounds_out[elem_idx] = out;
            return;
        }
        obs_x_min -= static_cast<T>(1.0);
        obs_x_max += static_cast<T>(1.0);
        obs_y_min -= static_cast<T>(1.0);
        obs_y_max += static_cast<T>(1.0);
    }

    const int32_t halo = static_cast<int32_t>(camera.psf_halo_px);
    const T min_x_bound = static_cast<T>(-halo);
    const T min_y_bound = static_cast<T>(-halo);
    const T max_x_bound = static_cast<T>(static_cast<int32_t>(camera.pixels_num_x) + halo);
    const T max_y_bound = static_cast<T>(static_cast<int32_t>(camera.pixels_num_y) + halo);
    if (obs_x_max < min_x_bound || obs_x_min > max_x_bound ||
        obs_y_max < min_y_bound || obs_y_min > max_y_bound)
    {
        bounds_out[elem_idx] = out;
        return;
    }

    const int32_t px_min = lagomath_gpu::max_val(
        -halo,
        static_cast<int32_t>(floor(obs_x_min))
    );
    const int32_t px_max = lagomath_gpu::min_val(
        static_cast<int32_t>(camera.pixels_num_x) + halo - 1,
        static_cast<int32_t>(ceil(obs_x_max))
    );
    const int32_t py_min = lagomath_gpu::max_val(
        -halo,
        static_cast<int32_t>(floor(obs_y_min))
    );
    const int32_t py_max = lagomath_gpu::min_val(
        static_cast<int32_t>(camera.pixels_num_y) + halo - 1,
        static_cast<int32_t>(ceil(obs_y_max))
    );

    if (px_min > px_max || py_min > py_max) {
        bounds_out[elem_idx] = out;
        return;
    }

    out.tile_x_min = static_cast<uint32_t>(px_min + halo) / camera.tile_size;
    out.tile_x_max = lagomath_gpu::min_val(
        tiles_x - 1,
        static_cast<uint32_t>(px_max + halo) / camera.tile_size
    );
    out.tile_y_min = static_cast<uint32_t>(py_min + halo) / camera.tile_size;
    out.tile_y_max = lagomath_gpu::min_val(
        tiles_y - 1,
        static_cast<uint32_t>(py_max + halo) / camera.tile_size
    );
    out.visible = 1;
    bounds_out[elem_idx] = out;
}

} // namespace riley_gpu

#endif // RILEY_RASTERFRONTEND_HIP_HPP
