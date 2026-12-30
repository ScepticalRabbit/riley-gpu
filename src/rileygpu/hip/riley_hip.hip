// --------------------------------------------------------------------------------------
// Riley GPU: Top-Level HIP Host/Device Orchestration
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstring>

#include "riley_hip.h"
#include "lagomath_hip.hpp"
#include "luca_hip.hpp"
#include "geometrykernels_hip.hpp"
#include "shaderkernels_hip.hpp"
#include "rasterfrontend_hip.hpp"
#include "elemtilebinning_hip.hpp"
#include "rasterengine_hip.hpp"

namespace {

template <typename T>
__global__ void smoke_add_kernel(
    const T *lhs,
    const T *rhs,
    T *out,
    const size_t count
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        out[idx] = lhs[idx] + rhs[idx];
    }
}

template <typename T>
int run_smoke_add(
    const T *lhs,
    const T *rhs,
    T *out,
    const size_t count
) {
    if (lhs == nullptr || rhs == nullptr || out == nullptr) {
        return RILEY_HIP_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return RILEY_HIP_OK;
    }

    const size_t bytes = count * sizeof(T);
    T *d_lhs = nullptr;
    T *d_rhs = nullptr;
    T *d_out = nullptr;

    if (hipMalloc(&d_lhs, bytes) != hipSuccess ||
        hipMalloc(&d_rhs, bytes) != hipSuccess ||
        hipMalloc(&d_out, bytes) != hipSuccess)
    {
        if (d_lhs) (void)hipFree(d_lhs);
        if (d_rhs) (void)hipFree(d_rhs);
        if (d_out) (void)hipFree(d_out);
        return RILEY_HIP_ERR_OOM;
    }

    hipError_t err = hipMemcpy(d_lhs, lhs, bytes, hipMemcpyHostToDevice);
    if (err == hipSuccess) {
        err = hipMemcpy(d_rhs, rhs, bytes, hipMemcpyHostToDevice);
    }
    if (err == hipSuccess) {
        const dim3 block(256);
        const dim3 grid(static_cast<unsigned int>((count + 255) / 256));
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(smoke_add_kernel<T>),
            grid,
            block,
            0,
            0,
            d_lhs,
            d_rhs,
            d_out,
            count
        );
        err = hipGetLastError();
    }
    if (err == hipSuccess) {
        err = hipMemcpy(out, d_out, bytes, hipMemcpyDeviceToHost);
    }

    (void)hipFree(d_lhs);
    (void)hipFree(d_rhs);
    (void)hipFree(d_out);

    return (err == hipSuccess) ? RILEY_HIP_OK : RILEY_HIP_ERR_RUNTIME;
}

template <typename U>
struct HostBuffer {
    U *ptr = nullptr;

    explicit HostBuffer(const size_t count) {
        if (count > 0) {
            ptr = static_cast<U *>(std::calloc(count, sizeof(U)));
        }
    }

    ~HostBuffer() {
        if (ptr) {
            std::free(ptr);
        }
    }

    HostBuffer(const HostBuffer &) = delete;
    HostBuffer &operator=(const HostBuffer &) = delete;

    U &operator[](const size_t idx) { return ptr[idx]; }
    const U &operator[](const size_t idx) const { return ptr[idx]; }
    U *data() { return ptr; }
    bool valid() const { return ptr != nullptr; }
};

template <typename T>
struct MeshDeviceAlloc {
    T *d_coords_ref = nullptr;
    T *d_disp = nullptr;
    T *d_coords_def = nullptr;
    T *d_coords_proj = nullptr;
    uint32_t *d_connect = nullptr;
    T *d_shader_field = nullptr;
    T *d_uv_coords = nullptr;
    T *d_normals = nullptr;
    T *d_tex_data = nullptr;
    riley_gpu::ElemBoundsDevice<T> *d_bounds = nullptr;

    void release() {
        if (d_coords_ref) (void)hipFree(d_coords_ref);
        if (d_disp) (void)hipFree(d_disp);
        if (d_coords_def) (void)hipFree(d_coords_def);
        if (d_coords_proj) (void)hipFree(d_coords_proj);
        if (d_connect) (void)hipFree(d_connect);
        if (d_shader_field) (void)hipFree(d_shader_field);
        if (d_uv_coords) (void)hipFree(d_uv_coords);
        if (d_normals) (void)hipFree(d_normals);
        if (d_tex_data) (void)hipFree(d_tex_data);
        if (d_bounds) (void)hipFree(d_bounds);
    }
};

template <typename T, typename CCamT, typename CMeshT>
int run_raster_frame(
    const CCamT *camera_in,
    const CMeshT *meshes_in,
    const size_t meshes_num,
    T *image_out
) {
    if (camera_in == nullptr || meshes_in == nullptr || image_out == nullptr) {
        return RILEY_HIP_ERR_INVALID_ARG;
    }
    if (meshes_num == 0 || camera_in->pixels_num_x == 0 || camera_in->pixels_num_y == 0) {
        return RILEY_HIP_ERR_INVALID_ARG;
    }

    luca_gpu::CameraDeviceParams<T> cam;
    cam.pixels_num_x = camera_in->pixels_num_x;
    cam.pixels_num_y = camera_in->pixels_num_y;
    cam.sub_sample = camera_in->sub_sample;
    cam.tile_size = (camera_in->tile_size > 0 && camera_in->tile_size <= 32)
        ? camera_in->tile_size
        : 16u;
    cam.solver_mode = camera_in->solver_mode;
    cam.out_channels = (camera_in->out_channels > 0 && camera_in->out_channels <= 8)
        ? camera_in->out_channels
        : 1u;
    cam.focal_px_x = camera_in->focal_px_x;
    cam.focal_px_y = camera_in->focal_px_y;
    cam.image_dist = camera_in->image_dist;
    cam.image_dims_x = camera_in->image_dims_x;
    cam.image_dims_y = camera_in->image_dims_y;
    cam.principal_point_x = camera_in->principal_point_x;
    cam.principal_point_y = camera_in->principal_point_y;
    cam.background_value = camera_in->background_value;
    for (int ii = 0; ii < 16; ++ii) {
        cam.world_to_cam_mat[ii] = camera_in->world_to_cam_mat[ii];
    }
    cam.distort.model_type = camera_in->distort_type;
    cam.distort.has_tilt = camera_in->distort_has_tilt;
    cam.distort.poly_degree = camera_in->distort_poly_degree;
    cam.distort.poly_mode = camera_in->distort_poly_mode;
    cam.distort.k1 = camera_in->distort_k[0];
    cam.distort.k2 = camera_in->distort_k[1];
    cam.distort.k3 = camera_in->distort_k[2];
    cam.distort.k4 = camera_in->distort_k[3];
    cam.distort.k5 = camera_in->distort_k[4];
    cam.distort.k6 = camera_in->distort_k[5];
    cam.distort.p1 = camera_in->distort_p[0];
    cam.distort.p2 = camera_in->distort_p[1];
    cam.distort.s1 = camera_in->distort_s[0];
    cam.distort.s2 = camera_in->distort_s[1];
    cam.distort.s3 = camera_in->distort_s[2];
    cam.distort.s4 = camera_in->distort_s[3];
    for (int ii = 0; ii < 9; ++ii) {
        cam.distort.tilt_ford[ii] = camera_in->distort_tilt_ford[ii];
        cam.distort.tilt_inv[ii] = camera_in->distort_tilt_inv[ii];
    }
    for (int ii = 0; ii < RILEY_HIP_POLY_MAX_COEFFS; ++ii) {
        cam.distort.poly_coeffs[ii] = camera_in->distort_poly_coeffs[ii];
    }

    const uint32_t tiles_x = (cam.pixels_num_x + cam.tile_size - 1) / cam.tile_size;
    const uint32_t tiles_y = (cam.pixels_num_y + cam.tile_size - 1) / cam.tile_size;
    const uint32_t total_tiles = tiles_x * tiles_y;

    HostBuffer<MeshDeviceAlloc<T>> allocs(meshes_num);
    HostBuffer<riley_gpu::MeshDeviceView<T>> h_views(meshes_num);
    HostBuffer<riley_gpu::ElemBoundsDevice<T> *> h_bounds_ptrs(meshes_num);
    if (!allocs.valid() || !h_views.valid() || !h_bounds_ptrs.valid()) {
        return RILEY_HIP_ERR_OOM;
    }

    riley_gpu::MeshDeviceView<T> *d_views = nullptr;
    riley_gpu::ElemBoundsDevice<T> **d_bounds_ptrs = nullptr;
    uint32_t *d_tile_counts = nullptr;
    uint32_t *d_tile_offsets = nullptr;
    uint32_t *d_tile_cursors = nullptr;
    riley_gpu::TileElemRef *d_tile_refs = nullptr;
    T *d_image = nullptr;

    auto cleanup = [&]() {
        for (size_t mm = 0; mm < meshes_num; ++mm) {
            allocs[mm].release();
        }
        if (d_views) (void)hipFree(d_views);
        if (d_bounds_ptrs) (void)hipFree(d_bounds_ptrs);
        if (d_tile_counts) (void)hipFree(d_tile_counts);
        if (d_tile_offsets) (void)hipFree(d_tile_offsets);
        if (d_tile_cursors) (void)hipFree(d_tile_cursors);
        if (d_tile_refs) (void)hipFree(d_tile_refs);
        if (d_image) (void)hipFree(d_image);
    };

    const size_t img_count =
        static_cast<size_t>(cam.out_channels) *
        static_cast<size_t>(cam.pixels_num_x) *
        static_cast<size_t>(cam.pixels_num_y);
    if (hipMalloc(&d_tile_counts, total_tiles * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&d_tile_offsets, (total_tiles + 1) * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&d_tile_cursors, total_tiles * sizeof(uint32_t)) != hipSuccess ||
        hipMalloc(&d_views, meshes_num * sizeof(riley_gpu::MeshDeviceView<T>)) != hipSuccess ||
        hipMalloc(&d_bounds_ptrs, meshes_num * sizeof(riley_gpu::ElemBoundsDevice<T> *)) != hipSuccess ||
        hipMalloc(&d_image, img_count * sizeof(T)) != hipSuccess)
    {
        cleanup();
        return RILEY_HIP_ERR_OOM;
    }

    if (hipMemset(d_tile_counts, 0, total_tiles * sizeof(uint32_t)) != hipSuccess) {
        cleanup();
        return RILEY_HIP_ERR_RUNTIME;
    }

    // Upload meshes, transform nodes, compute bounds, and count tile overlaps.
    for (size_t mm = 0; mm < meshes_num; ++mm) {
        const CMeshT &src = meshes_in[mm];
        MeshDeviceAlloc<T> &dst = allocs[mm];

        const size_t coords_bytes = static_cast<size_t>(src.nodes_num) * 3 * sizeof(T);
        const size_t conn_bytes =
            static_cast<size_t>(src.elems_num) * src.nodes_per_elem * sizeof(uint32_t);
        const size_t bounds_bytes =
            static_cast<size_t>(src.elems_num) * sizeof(riley_gpu::ElemBoundsDevice<T>);

        if (hipMalloc(&dst.d_coords_ref, coords_bytes) != hipSuccess ||
            hipMalloc(&dst.d_coords_proj, coords_bytes) != hipSuccess ||
            hipMalloc(&dst.d_connect, conn_bytes) != hipSuccess ||
            hipMalloc(&dst.d_bounds, bounds_bytes) != hipSuccess)
        {
            cleanup();
            return RILEY_HIP_ERR_OOM;
        }

        if (hipMemcpy(dst.d_coords_ref, src.coords_xyz, coords_bytes, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(dst.d_connect, src.connect, conn_bytes, hipMemcpyHostToDevice) != hipSuccess)
        {
            cleanup();
            return RILEY_HIP_ERR_RUNTIME;
        }

        if (src.disp_frame_xyz != nullptr) {
            if (hipMalloc(&dst.d_disp, coords_bytes) != hipSuccess ||
                hipMalloc(&dst.d_coords_def, coords_bytes) != hipSuccess)
            {
                cleanup();
                return RILEY_HIP_ERR_OOM;
            }
            if (hipMemcpy(dst.d_disp, src.disp_frame_xyz, coords_bytes, hipMemcpyHostToDevice) != hipSuccess) {
                cleanup();
                return RILEY_HIP_ERR_RUNTIME;
            }
        }

        if (src.shader_field != nullptr) {
            const size_t field_items = (src.shader_kind == RILEY_HIP_SHADER_ELEM)
                ? static_cast<size_t>(src.elems_num)
                : static_cast<size_t>(src.nodes_num);
            const size_t field_chans = (src.shader_channels > 0) ? src.shader_channels : 1u;
            const size_t field_bytes = field_items * field_chans * sizeof(T);
            if (hipMalloc(&dst.d_shader_field, field_bytes) != hipSuccess) {
                cleanup();
                return RILEY_HIP_ERR_OOM;
            }
            if (hipMemcpy(dst.d_shader_field, src.shader_field, field_bytes, hipMemcpyHostToDevice) != hipSuccess) {
                cleanup();
                return RILEY_HIP_ERR_RUNTIME;
            }
        }

        if (src.uv_coords != nullptr) {
            const size_t uv_bytes = static_cast<size_t>(src.nodes_num) * 2 * sizeof(T);
            if (hipMalloc(&dst.d_uv_coords, uv_bytes) != hipSuccess) {
                cleanup();
                return RILEY_HIP_ERR_OOM;
            }
            if (hipMemcpy(dst.d_uv_coords, src.uv_coords, uv_bytes, hipMemcpyHostToDevice) != hipSuccess) {
                cleanup();
                return RILEY_HIP_ERR_RUNTIME;
            }
        }

        if (src.normals_xyz != nullptr && src.normal_mode != RILEY_HIP_NORMAL_NONE) {
            const size_t norm_count = (src.normal_mode == RILEY_HIP_NORMAL_PER_ELEM_NODE)
                ? (static_cast<size_t>(src.elems_num) * src.nodes_per_elem)
                : static_cast<size_t>(src.nodes_num);
            const size_t norm_bytes = norm_count * 3 * sizeof(T);
            if (hipMalloc(&dst.d_normals, norm_bytes) != hipSuccess) {
                cleanup();
                return RILEY_HIP_ERR_OOM;
            }
            if (hipMemcpy(dst.d_normals, src.normals_xyz, norm_bytes, hipMemcpyHostToDevice) != hipSuccess) {
                cleanup();
                return RILEY_HIP_ERR_RUNTIME;
            }
        }

        if (src.tex_data != nullptr && src.tex_rows > 0 && src.tex_cols > 0 && src.tex_chans > 0) {
            const size_t tex_bytes =
                static_cast<size_t>(src.tex_chans) *
                static_cast<size_t>(src.tex_rows) *
                static_cast<size_t>(src.tex_cols) *
                sizeof(T);
            if (hipMalloc(&dst.d_tex_data, tex_bytes) != hipSuccess) {
                cleanup();
                return RILEY_HIP_ERR_OOM;
            }
            if (hipMemcpy(dst.d_tex_data, src.tex_data, tex_bytes, hipMemcpyHostToDevice) != hipSuccess) {
                cleanup();
                return RILEY_HIP_ERR_RUNTIME;
            }
        }

        // Launch node transform kernel
        {
            const dim3 block(256);
            const dim3 grid((src.nodes_num + 255) / 256);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::deform_and_transform_nodes_kernel<T>),
                grid,
                block,
                0,
                0,
                cam,
                src.mesh_type,
                src.nodes_num,
                dst.d_coords_ref,
                dst.d_disp,
                dst.d_coords_def,
                dst.d_coords_proj
            );
        }

        // Launch element bounds & culling kernel
        {
            const dim3 block(256);
            const dim3 grid((src.elems_num + 255) / 256);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::calc_elem_bounds_kernel<T>),
                grid,
                block,
                0,
                0,
                cam,
                src.mesh_type,
                src.elems_num,
                src.nodes_per_elem,
                tiles_x,
                tiles_y,
                dst.d_coords_proj,
                dst.d_connect,
                dst.d_bounds
            );
        }

        // Launch tile count kernel
        {
            const dim3 block(256);
            const dim3 grid((src.elems_num + 255) / 256);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::count_tile_elems_kernel<T>),
                grid,
                block,
                0,
                0,
                src.elems_num,
                tiles_x,
                dst.d_bounds,
                d_tile_counts
            );
        }

        riley_gpu::MeshDeviceView<T> view;
        view.mesh_type = src.mesh_type;
        view.nodes_num = src.nodes_num;
        view.elems_num = src.elems_num;
        view.nodes_per_elem = src.nodes_per_elem;
        view.shader_kind = src.shader_kind;
        view.coord_mode = src.coord_mode;
        view.shader_channels = (src.shader_channels > 0) ? src.shader_channels : 1u;
        view.normal_mode = src.normal_mode;
        view.tex_rows = src.tex_rows;
        view.tex_cols = src.tex_cols;
        view.tex_chans = src.tex_chans;
        view.tex_samp = src.tex_samp;
        view.coords_ref_xyz = dst.d_coords_ref;
        view.coords_def_xyz = dst.d_coords_def;
        view.coords_proj_xyz = dst.d_coords_proj;
        view.connect = dst.d_connect;
        view.shader_field = dst.d_shader_field;
        view.uv_coords = dst.d_uv_coords;
        view.normals_xyz = dst.d_normals;
        view.tex_data = dst.d_tex_data;
        view.shader_const_val = src.shader_const_val;
        view.shader_linear_coeffs[0] = src.shader_linear_coeffs[0];
        view.shader_linear_coeffs[1] = src.shader_linear_coeffs[1];
        view.shader_linear_coeffs[2] = src.shader_linear_coeffs[2];
        for (int ii = 0; ii < 6; ++ii) {
            view.shader_extra_params[ii] = src.shader_extra_params[ii];
        }
        view.shader_coord_scale[0] = src.shader_coord_scale[0];
        view.shader_coord_scale[1] = src.shader_coord_scale[1];
        view.shader_coord_offset[0] = src.shader_coord_offset[0];
        view.shader_coord_offset[1] = src.shader_coord_offset[1];
        view.shader_scale_mul = src.shader_scale_mul;
        view.shader_scale_add = src.shader_scale_add;
        view.shader_output_gain = src.shader_output_gain;
        view.shader_output_offset = src.shader_output_offset;

        h_views[mm] = view;
        h_bounds_ptrs[mm] = dst.d_bounds;
    }

    if (hipGetLastError() != hipSuccess) {
        cleanup();
        return RILEY_HIP_ERR_RUNTIME;
    }

    // Exclusive prefix sum of tile counts (host-side for tiny tile arrays).
    HostBuffer<uint32_t> h_counts(total_tiles);
    HostBuffer<uint32_t> h_offsets(total_tiles + 1);
    if (!h_counts.valid() || !h_offsets.valid()) {
        cleanup();
        return RILEY_HIP_ERR_OOM;
    }
    if (hipMemcpy(
            h_counts.data(),
            d_tile_counts,
            total_tiles * sizeof(uint32_t),
            hipMemcpyDeviceToHost) != hipSuccess)
    {
        cleanup();
        return RILEY_HIP_ERR_RUNTIME;
    }

    uint32_t total_refs = 0;
    for (uint32_t tt = 0; tt < total_tiles; ++tt) {
        h_offsets[tt] = total_refs;
        total_refs += h_counts[tt];
    }
    h_offsets[total_tiles] = total_refs;

    if (hipMemcpy(
            d_tile_offsets,
            h_offsets.data(),
            (total_tiles + 1) * sizeof(uint32_t),
            hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(
            d_tile_cursors,
            h_offsets.data(),
            total_tiles * sizeof(uint32_t),
            hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(
            d_views,
            h_views.data(),
            meshes_num * sizeof(riley_gpu::MeshDeviceView<T>),
            hipMemcpyHostToDevice) != hipSuccess ||
        hipMemcpy(
            d_bounds_ptrs,
            h_bounds_ptrs.data(),
            meshes_num * sizeof(riley_gpu::ElemBoundsDevice<T> *),
            hipMemcpyHostToDevice) != hipSuccess)
    {
        cleanup();
        return RILEY_HIP_ERR_RUNTIME;
    }

    if (total_refs > 0) {
        if (hipMalloc(&d_tile_refs, total_refs * sizeof(riley_gpu::TileElemRef)) != hipSuccess) {
            cleanup();
            return RILEY_HIP_ERR_OOM;
        }

        for (size_t mm = 0; mm < meshes_num; ++mm) {
            const CMeshT &src = meshes_in[mm];
            const dim3 block(256);
            const dim3 grid((src.elems_num + 255) / 256);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::scatter_tile_elems_kernel<T>),
                grid,
                block,
                0,
                0,
                static_cast<uint32_t>(mm),
                src.elems_num,
                tiles_x,
                allocs[mm].d_bounds,
                d_tile_cursors,
                d_tile_refs
            );
        }
    }

    // Launch tile-local rasterisation kernel.
    {
        const dim3 block(cam.tile_size, cam.tile_size);
        const dim3 grid(tiles_x, tiles_y);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(riley_gpu::raster_tiles_kernel<T>),
            grid,
            block,
            0,
            0,
            cam,
            tiles_x,
            d_views,
            d_bounds_ptrs,
            d_tile_offsets,
            d_tile_refs,
            d_image
        );
    }

    hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        err = hipMemcpy(
            image_out,
            d_image,
            img_count * sizeof(T),
            hipMemcpyDeviceToHost
        );
    }

    cleanup();
    return (err == hipSuccess) ? RILEY_HIP_OK : RILEY_HIP_ERR_RUNTIME;
}

} // namespace

extern "C" {

int riley_hip_smoke_add_f64(
    const double *lhs,
    const double *rhs,
    double *out,
    size_t count
) {
    return run_smoke_add<double>(lhs, rhs, out, count);
}

int riley_hip_smoke_add_f32(
    const float *lhs,
    const float *rhs,
    float *out,
    size_t count
) {
    return run_smoke_add<float>(lhs, rhs, out, count);
}

int riley_hip_raster_frame_f64(
    const RileyHipCameraF64 *camera,
    const RileyHipMeshF64 *meshes,
    size_t meshes_num,
    double *image_out
) {
    return run_raster_frame<double, RileyHipCameraF64, RileyHipMeshF64>(
        camera,
        meshes,
        meshes_num,
        image_out
    );
}

int riley_hip_raster_frame_f32(
    const RileyHipCameraF32 *camera,
    const RileyHipMeshF32 *meshes,
    size_t meshes_num,
    float *image_out
) {
    return run_raster_frame<float, RileyHipCameraF32, RileyHipMeshF32>(
        camera,
        meshes,
        meshes_num,
        image_out
    );
}

} // extern "C"
