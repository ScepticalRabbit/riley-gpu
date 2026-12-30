// --------------------------------------------------------------------------------------
// Riley GPU: Top-Level HIP Host/Device Orchestration
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstring>
#include <time.h>

#include "riley_hip.h"
#include "lagomath_hip.hpp"
#include "luca_hip.hpp"
#include "geometrykernels_hip.hpp"
#include "normals_hip.hpp"
#include "shaderkernels_hip.hpp"
#include "rasterfrontend_hip.hpp"
#include "elemtilebinning_hip.hpp"
#include "rasterengine_hip.hpp"

namespace {

inline double now_ns() {
    struct timespec ts;
    (void)clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1.0e9 + static_cast<double>(ts.tv_nsec);
}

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
struct PipeDeviceAlloc {
    riley_gpu::ShaderPipeDevice<T> *d_pipe = nullptr;
    riley_gpu::PipeStageDevice<T> *d_stages = nullptr;
    riley_gpu::ShaderSourceDevice<T> *d_sources = nullptr;
    riley_gpu::LutDevice<T> *d_luts = nullptr;
    T *d_constants = nullptr;
    riley_gpu::ResolverOpDevice<T> *d_expr_ops = nullptr;
    T *d_expr_consts = nullptr;
    void **src_bufs = nullptr;
    size_t src_bufs_num = 0;

    void release() {
        if (src_bufs) {
            for (size_t ii = 0; ii < src_bufs_num; ++ii) {
                if (src_bufs[ii]) (void)hipFree(src_bufs[ii]);
            }
            std::free(src_bufs);
            src_bufs = nullptr;
            src_bufs_num = 0;
        }
        if (d_pipe) { (void)hipFree(d_pipe); d_pipe = nullptr; }
        if (d_stages) { (void)hipFree(d_stages); d_stages = nullptr; }
        if (d_sources) { (void)hipFree(d_sources); d_sources = nullptr; }
        if (d_luts) { (void)hipFree(d_luts); d_luts = nullptr; }
        if (d_constants) { (void)hipFree(d_constants); d_constants = nullptr; }
        if (d_expr_ops) { (void)hipFree(d_expr_ops); d_expr_ops = nullptr; }
        if (d_expr_consts) { (void)hipFree(d_expr_consts); d_expr_consts = nullptr; }
    }
};

template <typename T>
struct PersistentMeshAlloc {
    uint32_t mesh_type = 0;
    uint32_t nodes_num = 0;
    uint32_t elems_num = 0;
    uint32_t nodes_per_elem = 0;

    // Static geometry (uploaded once at scene creation)
    T *d_coords_ref = nullptr;
    uint32_t *d_connect = nullptr;

    // Reusable per-frame geometry & acceleration buffers
    T *d_disp = nullptr;
    T *d_coords_def = nullptr;
    T *d_coords_proj = nullptr;
    riley_gpu::ElemRasterBounds<T> *d_raster_bounds = nullptr;
    riley_gpu::ElemBinBounds *d_bin_bounds = nullptr;
    riley_gpu::SingleRootHullDevice<T> *d_sr_hulls = nullptr;
    riley_gpu::MultiRootLeavesDevice<T> *d_mr_leaves = nullptr;
    riley_gpu::Tri3OptPrecalcDevice<T> *d_tri3opt_pre = nullptr;

    // Cached shader/UV/texture/normal buffers (re-uploaded only when host ptr/size changes)
    T *d_shader_field = nullptr;
    const void *cached_field_ptr = nullptr;
    size_t cached_field_bytes = 0;

    T *d_uv_coords = nullptr;
    const void *cached_uv_ptr = nullptr;
    size_t cached_uv_bytes = 0;

    void *d_tex_data = nullptr;
    const void *cached_tex_ptr = nullptr;
    size_t cached_tex_bytes = 0;
    uint32_t cached_tex_dtype = 0;

    T *d_normals = nullptr;
    size_t normals_bytes_cap = 0;
    uint32_t *d_normal_groups = nullptr;
    const void *cached_norm_grp_ptr = nullptr;
    size_t cached_norm_grp_bytes = 0;
    T *d_group_normals = nullptr;
    size_t group_normals_bytes_cap = 0;

    PipeDeviceAlloc<T> pipe_alloc;

    void release() {
        pipe_alloc.release();
        if (d_coords_ref) (void)hipFree(d_coords_ref);
        if (d_connect) (void)hipFree(d_connect);
        if (d_disp) (void)hipFree(d_disp);
        if (d_coords_def) (void)hipFree(d_coords_def);
        if (d_coords_proj) (void)hipFree(d_coords_proj);
        if (d_raster_bounds) (void)hipFree(d_raster_bounds);
        if (d_bin_bounds) (void)hipFree(d_bin_bounds);
        if (d_sr_hulls) (void)hipFree(d_sr_hulls);
        if (d_mr_leaves) (void)hipFree(d_mr_leaves);
        if (d_tri3opt_pre) (void)hipFree(d_tri3opt_pre);
        if (d_shader_field) (void)hipFree(d_shader_field);
        if (d_uv_coords) (void)hipFree(d_uv_coords);
        if (d_tex_data) (void)hipFree(d_tex_data);
        if (d_normals) (void)hipFree(d_normals);
        if (d_normal_groups) (void)hipFree(d_normal_groups);
        if (d_group_normals) (void)hipFree(d_group_normals);
    }
};

template <typename T>
struct PersistentSceneState {
    PersistentMeshAlloc<T> *meshes = nullptr;
    size_t meshes_num = 0;

    // Reusable frame-level device buffers (grown on demand)
    riley_gpu::MeshDeviceView<T> *d_views = nullptr;
    size_t views_cap = 0;
    riley_gpu::ElemRasterBounds<T> **d_raster_bounds_ptrs = nullptr;
    riley_gpu::ElemBinBounds **d_bin_bounds_ptrs = nullptr;
    uint32_t *d_tile_counts = nullptr;
    uint32_t *d_tile_offsets = nullptr;
    uint32_t *d_tile_cursors = nullptr;
    size_t tiles_cap = 0;
    uint32_t *d_scan_block_sums = nullptr;
    size_t scan_blocks_cap = 0;
    riley_gpu::TileElemRef *d_tile_refs = nullptr;
    size_t tile_refs_cap = 0;
    T *d_image = nullptr;
    size_t image_cap = 0;

    // Reusable frame-level host buffers (grown on demand)
    riley_gpu::MeshDeviceView<T> *h_views = nullptr;
    riley_gpu::ElemRasterBounds<T> **h_raster_bounds_ptrs = nullptr;
    riley_gpu::ElemBinBounds **h_bin_bounds_ptrs = nullptr;
    size_t h_views_cap = 0;
    uint32_t *h_total_refs = nullptr;
    uint32_t *d_has_multiroot = nullptr;
    uint32_t *h_has_multiroot = nullptr;
    bool seen_multiroot = false;
    hipStream_t cu_stream = nullptr;
    uint32_t cached_cu_count = 0;
    hipEvent_t ev_geom_start = nullptr;
    hipEvent_t ev_geom_end = nullptr;
    hipEvent_t ev_rast_start = nullptr;
    hipEvent_t ev_rast_end = nullptr;
    hipEvent_t ev_dl_end = nullptr;
    bool events_ready = false;

    bool ensure_events() {
        if (events_ready) return true;
        if (hipEventCreate(&ev_geom_start) != hipSuccess ||
            hipEventCreate(&ev_geom_end) != hipSuccess ||
            hipEventCreate(&ev_rast_start) != hipSuccess ||
            hipEventCreate(&ev_rast_end) != hipSuccess ||
            hipEventCreate(&ev_dl_end) != hipSuccess)
        {
            return false;
        }
        events_ready = true;
        return true;
    }

    void release() {
        if (ev_geom_start) { (void)hipEventDestroy(ev_geom_start); ev_geom_start = nullptr; }
        if (ev_geom_end) { (void)hipEventDestroy(ev_geom_end); ev_geom_end = nullptr; }
        if (ev_rast_start) { (void)hipEventDestroy(ev_rast_start); ev_rast_start = nullptr; }
        if (ev_rast_end) { (void)hipEventDestroy(ev_rast_end); ev_rast_end = nullptr; }
        if (ev_dl_end) { (void)hipEventDestroy(ev_dl_end); ev_dl_end = nullptr; }
        events_ready = false;
        if (cu_stream != nullptr) {
            (void)hipStreamDestroy(cu_stream);
            cu_stream = nullptr;
            cached_cu_count = 0;
        }
        if (meshes) {
            for (size_t mm = 0; mm < meshes_num; ++mm) {
                meshes[mm].release();
            }
            std::free(meshes);
            meshes = nullptr;
            meshes_num = 0;
        }
        if (d_views) (void)hipFree(d_views);
        if (d_raster_bounds_ptrs) (void)hipFree(d_raster_bounds_ptrs);
        if (d_bin_bounds_ptrs) (void)hipFree(d_bin_bounds_ptrs);
        if (d_tile_counts) (void)hipFree(d_tile_counts);
        if (d_tile_offsets) (void)hipFree(d_tile_offsets);
        if (d_tile_cursors) (void)hipFree(d_tile_cursors);
        if (d_scan_block_sums) (void)hipFree(d_scan_block_sums);
        if (d_tile_refs) (void)hipFree(d_tile_refs);
        if (d_image) (void)hipFree(d_image);
        if (h_views) std::free(h_views);
        if (h_raster_bounds_ptrs) std::free(h_raster_bounds_ptrs);
        if (h_bin_bounds_ptrs) std::free(h_bin_bounds_ptrs);
        if (h_total_refs) (void)hipHostFree(h_total_refs);
        if (d_has_multiroot) (void)hipFree(d_has_multiroot);
        if (h_has_multiroot) (void)hipHostFree(h_has_multiroot);
    }
};

template <typename T>
inline size_t tex_dtype_elem_bytes(const uint32_t tex_dtype) {
    if (tex_dtype == RILEY_HIP_TEX_DTYPE_U8) return sizeof(uint8_t);
    if (tex_dtype == RILEY_HIP_TEX_DTYPE_U16) return sizeof(uint16_t);
    return sizeof(T);
}

template <typename T>
int ensure_cached_device_upload(
    const void *host_ptr,
    const size_t bytes,
    T *&d_ptr,
    const void *&cached_ptr,
    size_t &cached_bytes,
    const hipStream_t stream
) {
    if (host_ptr == nullptr || bytes == 0) {
        return RILEY_HIP_OK;
    }
    if (d_ptr != nullptr && cached_ptr == host_ptr && cached_bytes == bytes) {
        return RILEY_HIP_OK;
    }
    if (d_ptr == nullptr || cached_bytes < bytes) {
        if (d_ptr != nullptr) {
            (void)hipFree(d_ptr);
            d_ptr = nullptr;
        }
        if (hipMalloc(&d_ptr, bytes) != hipSuccess) {
            cached_ptr = nullptr;
            cached_bytes = 0;
            return RILEY_HIP_ERR_OOM;
        }
    }
    if (hipMemcpyAsync(d_ptr, host_ptr, bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
        cached_ptr = nullptr;
        return RILEY_HIP_ERR_RUNTIME;
    }
    cached_ptr = host_ptr;
    cached_bytes = bytes;
    return RILEY_HIP_OK;
}

inline int ensure_cached_tex_upload(
    const void *host_ptr,
    const size_t bytes,
    const uint32_t tex_dtype,
    void *&d_ptr,
    const void *&cached_ptr,
    size_t &cached_bytes,
    uint32_t &cached_dtype,
    const hipStream_t stream
) {
    if (host_ptr == nullptr || bytes == 0) {
        return RILEY_HIP_OK;
    }
    if (d_ptr != nullptr &&
        cached_ptr == host_ptr &&
        cached_bytes == bytes &&
        cached_dtype == tex_dtype)
    {
        return RILEY_HIP_OK;
    }
    if (d_ptr == nullptr || cached_bytes < bytes) {
        if (d_ptr != nullptr) {
            (void)hipFree(d_ptr);
            d_ptr = nullptr;
        }
        if (hipMalloc(&d_ptr, bytes) != hipSuccess) {
            cached_ptr = nullptr;
            cached_bytes = 0;
            return RILEY_HIP_ERR_OOM;
        }
    }
    if (hipMemcpyAsync(d_ptr, host_ptr, bytes, hipMemcpyHostToDevice, stream) != hipSuccess) {
        cached_ptr = nullptr;
        return RILEY_HIP_ERR_RUNTIME;
    }
    cached_ptr = host_ptr;
    cached_bytes = bytes;
    cached_dtype = tex_dtype;
    return RILEY_HIP_OK;
}

template <typename T, typename CPipeT>
int upload_shader_pipe(
    const CPipeT *h_pipe,
    const uint32_t nodes_num,
    const uint32_t elems_num,
    const uint32_t nodes_per_elem,
    PipeDeviceAlloc<T> &pa
) {
    pa.release();
    if (h_pipe == nullptr) {
        return RILEY_HIP_OK;
    }

    const size_t max_bufs = static_cast<size_t>(h_pipe->sources_num) * 3 + h_pipe->luts_num + 1;
    pa.src_bufs = static_cast<void **>(std::calloc(max_bufs, sizeof(void *)));
    if (pa.src_bufs == nullptr) {
        return RILEY_HIP_ERR_OOM;
    }
    auto track_buf = [&](void *ptr) {
        pa.src_bufs[pa.src_bufs_num++] = ptr;
    };

    riley_gpu::ShaderPipeDevice<T> dev_pipe;
    std::memset(&dev_pipe, 0, sizeof(dev_pipe));
    dev_pipe.stages_num = h_pipe->stages_num;
    dev_pipe.sources_num = h_pipe->sources_num;
    dev_pipe.luts_num = h_pipe->luts_num;
    dev_pipe.constants_num = h_pipe->constants_num;
    dev_pipe.resolver_kind = h_pipe->resolver_kind;
    dev_pipe.res_regs_num = h_pipe->res_regs_num;
    dev_pipe.res_aux_reg_kind = h_pipe->res_aux_reg_kind;
    dev_pipe.res_aux_reg_idx = h_pipe->res_aux_reg_idx;
    dev_pipe.res_lut_idx = h_pipe->res_lut_idx;
    dev_pipe.expr_ops_num = h_pipe->expr_ops_num;
    dev_pipe.expr_consts_num = h_pipe->expr_consts_num;
    for (int ii = 0; ii < RILEY_HIP_PIPE_MAX_REGS; ++ii) {
        dev_pipe.res_reg_kinds[ii] = h_pipe->res_reg_kinds[ii];
        dev_pipe.res_reg_idxs[ii] = h_pipe->res_reg_idxs[ii];
        dev_pipe.res_weights[ii] = h_pipe->res_weights[ii];
    }
    dev_pipe.res_p0 = h_pipe->res_p0;
    dev_pipe.res_p1 = h_pipe->res_p1;

    if (h_pipe->stages_num > 0) {
        HostBuffer<riley_gpu::PipeStageDevice<T>> h_st(h_pipe->stages_num);
        if (!h_st.valid()) return RILEY_HIP_ERR_OOM;
        for (uint32_t ii = 0; ii < h_pipe->stages_num; ++ii) {
            const auto &s = h_pipe->stages[ii];
            h_st[ii] = {
                s.stage_kind, s.src_reg_kind, s.src_reg_idx,
                s.src2_reg_kind, s.src2_reg_idx, s.alpha_reg_kind, s.alpha_reg_idx,
                s.dst_reg_kind, s.dst_reg_idx, s.source_idx, s.lut_idx, s.flags,
                s.p0, s.p1, s.p2, s.p3
            };
        }
        const size_t bytes = h_pipe->stages_num * sizeof(riley_gpu::PipeStageDevice<T>);
        if (hipMalloc(&pa.d_stages, bytes) != hipSuccess) return RILEY_HIP_ERR_OOM;
        if (hipMemcpy(pa.d_stages, h_st.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            return RILEY_HIP_ERR_RUNTIME;
        }
        dev_pipe.stages = pa.d_stages;
    }

    if (h_pipe->sources_num > 0) {
        HostBuffer<riley_gpu::ShaderSourceDevice<T>> h_src(h_pipe->sources_num);
        if (!h_src.valid()) return RILEY_HIP_ERR_OOM;
        for (uint32_t ii = 0; ii < h_pipe->sources_num; ++ii) {
            const auto &s = h_pipe->sources[ii];
            riley_gpu::ShaderSourceDevice<T> d;
            std::memset(&d, 0, sizeof(d));
            d.shader_kind = s.shader_kind;
            d.coord_mode = s.coord_mode;
            d.shader_channels = (s.shader_channels > 0) ? s.shader_channels : 1u;
            d.uv_mode = s.uv_mode;
            d.tex_rows = s.tex_rows;
            d.tex_cols = s.tex_cols;
            d.tex_chans = s.tex_chans;
            d.tex_samp = s.tex_samp;
            d.tex_dtype = s.tex_dtype;
            d.shader_const_val = s.shader_const_val;
            for (int kk = 0; kk < 3; ++kk) d.shader_linear_coeffs[kk] = s.shader_linear_coeffs[kk];
            for (int kk = 0; kk < 18; ++kk) d.shader_extra_params[kk] = s.shader_extra_params[kk];
            d.shader_coord_scale[0] = s.shader_coord_scale[0];
            d.shader_coord_scale[1] = s.shader_coord_scale[1];
            d.shader_coord_offset[0] = s.shader_coord_offset[0];
            d.shader_coord_offset[1] = s.shader_coord_offset[1];
            d.shader_scale_mul = s.shader_scale_mul;
            d.shader_scale_add = s.shader_scale_add;
            d.shader_output_gain = s.shader_output_gain;
            d.shader_output_offset = s.shader_output_offset;

            if (s.shader_field != nullptr) {
                const size_t count = (s.shader_kind == RILEY_HIP_SHADER_ELEM)
                    ? (static_cast<size_t>(elems_num) * d.shader_channels)
                    : (static_cast<size_t>(nodes_num) * d.shader_channels);
                T *d_ptr = nullptr;
                if (hipMalloc(&d_ptr, count * sizeof(T)) != hipSuccess) return RILEY_HIP_ERR_OOM;
                track_buf(d_ptr);
                if (hipMemcpy(d_ptr, s.shader_field, count * sizeof(T), hipMemcpyHostToDevice) !=
                    hipSuccess) return RILEY_HIP_ERR_RUNTIME;
                d.shader_field = d_ptr;
            }
            if (s.uv_coords != nullptr) {
                const size_t uv_elems = (s.uv_mode == RILEY_HIP_UV_PER_ELEM_NODE)
                    ? (static_cast<size_t>(elems_num) * nodes_per_elem)
                    : static_cast<size_t>(nodes_num);
                T *d_ptr = nullptr;
                if (hipMalloc(&d_ptr, uv_elems * 2 * sizeof(T)) != hipSuccess) {
                    return RILEY_HIP_ERR_OOM;
                }
                track_buf(d_ptr);
                if (hipMemcpy(d_ptr, s.uv_coords, uv_elems * 2 * sizeof(T), hipMemcpyHostToDevice) !=
                    hipSuccess) return RILEY_HIP_ERR_RUNTIME;
                d.uv_coords = d_ptr;
            }
            if (s.tex_data != nullptr && s.tex_rows > 0 && s.tex_cols > 0 && s.tex_chans > 0) {
                const size_t tex_count =
                    static_cast<size_t>(s.tex_chans) * s.tex_rows * s.tex_cols;
                const size_t tex_bytes = tex_count * tex_dtype_elem_bytes<T>(s.tex_dtype);
                void *d_ptr = nullptr;
                if (hipMalloc(&d_ptr, tex_bytes) != hipSuccess) {
                    return RILEY_HIP_ERR_OOM;
                }
                track_buf(d_ptr);
                if (hipMemcpy(d_ptr, s.tex_data, tex_bytes, hipMemcpyHostToDevice) !=
                    hipSuccess) return RILEY_HIP_ERR_RUNTIME;
                d.tex_data = d_ptr;
            }
            h_src[ii] = d;
        }
        const size_t bytes = h_pipe->sources_num * sizeof(riley_gpu::ShaderSourceDevice<T>);
        if (hipMalloc(&pa.d_sources, bytes) != hipSuccess) return RILEY_HIP_ERR_OOM;
        if (hipMemcpy(pa.d_sources, h_src.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            return RILEY_HIP_ERR_RUNTIME;
        }
        dev_pipe.sources = pa.d_sources;
    }

    if (h_pipe->luts_num > 0) {
        HostBuffer<riley_gpu::LutDevice<T>> h_luts(h_pipe->luts_num);
        if (!h_luts.valid()) return RILEY_HIP_ERR_OOM;
        for (uint32_t ii = 0; ii < h_pipe->luts_num; ++ii) {
            const auto &l = h_pipe->luts[ii];
            T *d_vals = nullptr;
            if (l.len > 0 && l.values != nullptr) {
                if (hipMalloc(&d_vals, l.len * sizeof(T)) != hipSuccess) return RILEY_HIP_ERR_OOM;
                track_buf(d_vals);
                if (hipMemcpy(d_vals, l.values, l.len * sizeof(T), hipMemcpyHostToDevice) !=
                    hipSuccess) return RILEY_HIP_ERR_RUNTIME;
            }
            h_luts[ii] = { l.first, l.step, l.len, d_vals };
        }
        const size_t bytes = h_pipe->luts_num * sizeof(riley_gpu::LutDevice<T>);
        if (hipMalloc(&pa.d_luts, bytes) != hipSuccess) return RILEY_HIP_ERR_OOM;
        if (hipMemcpy(pa.d_luts, h_luts.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            return RILEY_HIP_ERR_RUNTIME;
        }
        dev_pipe.luts = pa.d_luts;
    }

    if (h_pipe->constants_num > 0 && h_pipe->constants != nullptr) {
        const size_t bytes = h_pipe->constants_num * sizeof(T);
        if (hipMalloc(&pa.d_constants, bytes) != hipSuccess) return RILEY_HIP_ERR_OOM;
        if (hipMemcpy(pa.d_constants, h_pipe->constants, bytes, hipMemcpyHostToDevice) !=
            hipSuccess) return RILEY_HIP_ERR_RUNTIME;
        dev_pipe.constants = pa.d_constants;
    }

    if (h_pipe->expr_ops_num > 0 && h_pipe->expr_ops != nullptr) {
        HostBuffer<riley_gpu::ResolverOpDevice<T>> h_ops(h_pipe->expr_ops_num);
        if (!h_ops.valid()) return RILEY_HIP_ERR_OOM;
        for (uint32_t ii = 0; ii < h_pipe->expr_ops_num; ++ii) {
            const auto &op = h_pipe->expr_ops[ii];
            h_ops[ii] = { op.op_kind, op.reg_kind, op.reg_idx, op.p0, op.p1 };
        }
        const size_t bytes = h_pipe->expr_ops_num * sizeof(riley_gpu::ResolverOpDevice<T>);
        if (hipMalloc(&pa.d_expr_ops, bytes) != hipSuccess) return RILEY_HIP_ERR_OOM;
        if (hipMemcpy(pa.d_expr_ops, h_ops.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            return RILEY_HIP_ERR_RUNTIME;
        }
        dev_pipe.expr_ops = pa.d_expr_ops;
    }

    if (h_pipe->expr_consts_num > 0 && h_pipe->expr_consts != nullptr) {
        const size_t bytes = h_pipe->expr_consts_num * sizeof(T);
        if (hipMalloc(&pa.d_expr_consts, bytes) != hipSuccess) return RILEY_HIP_ERR_OOM;
        if (hipMemcpy(pa.d_expr_consts, h_pipe->expr_consts, bytes, hipMemcpyHostToDevice) !=
            hipSuccess) return RILEY_HIP_ERR_RUNTIME;
        dev_pipe.expr_consts = pa.d_expr_consts;
    }

    if (hipMalloc(&pa.d_pipe, sizeof(riley_gpu::ShaderPipeDevice<T>)) != hipSuccess) {
        return RILEY_HIP_ERR_OOM;
    }
    if (hipMemcpy(pa.d_pipe, &dev_pipe, sizeof(dev_pipe), hipMemcpyHostToDevice) != hipSuccess) {
        return RILEY_HIP_ERR_RUNTIME;
    }
    return RILEY_HIP_OK;
}

template <typename T, typename CMeshT>
int create_persistent_scene(
    const CMeshT *meshes_in,
    const size_t meshes_num,
    PersistentSceneState<T> **out_state,
    double *setup_h2d_ns_out
) {
    if (setup_h2d_ns_out != nullptr) {
        *setup_h2d_ns_out = 0.0;
    }
    if (meshes_in == nullptr || out_state == nullptr || meshes_num == 0) {
        return RILEY_HIP_ERR_INVALID_ARG;
    }
    auto *state = static_cast<PersistentSceneState<T> *>(
        std::calloc(1, sizeof(PersistentSceneState<T>))
    );
    if (state == nullptr) {
        return RILEY_HIP_ERR_OOM;
    }
    state->meshes = static_cast<PersistentMeshAlloc<T> *>(
        std::calloc(meshes_num, sizeof(PersistentMeshAlloc<T>))
    );
    if (state->meshes == nullptr) {
        std::free(state);
        return RILEY_HIP_ERR_OOM;
    }
    state->meshes_num = meshes_num;

    double h2d_ns_accum = 0.0;
    for (size_t mm = 0; mm < meshes_num; ++mm) {
        const CMeshT &src = meshes_in[mm];
        PersistentMeshAlloc<T> &dst = state->meshes[mm];
        dst.mesh_type = src.mesh_type;
        dst.nodes_num = src.nodes_num;
        dst.elems_num = src.elems_num;
        dst.nodes_per_elem = src.nodes_per_elem;

        const size_t coords_bytes = static_cast<size_t>(src.nodes_num) * 3 * sizeof(T);
        const size_t conn_bytes =
            static_cast<size_t>(src.elems_num) * src.nodes_per_elem * sizeof(uint32_t);
        const size_t rbounds_bytes =
            static_cast<size_t>(src.elems_num) * sizeof(riley_gpu::ElemRasterBounds<T>);
        const size_t bbounds_bytes =
            static_cast<size_t>(src.elems_num) * sizeof(riley_gpu::ElemBinBounds);

        if (hipMalloc(&dst.d_coords_ref, coords_bytes) != hipSuccess ||
            hipMalloc(&dst.d_coords_proj, coords_bytes) != hipSuccess ||
            hipMalloc(&dst.d_connect, conn_bytes) != hipSuccess ||
            hipMalloc(&dst.d_raster_bounds, rbounds_bytes) != hipSuccess ||
            hipMalloc(&dst.d_bin_bounds, bbounds_bytes) != hipSuccess)
        {
            state->release();
            std::free(state);
            return RILEY_HIP_ERR_OOM;
        }

        const double t0 = (setup_h2d_ns_out != nullptr) ? now_ns() : 0.0;
        if (hipMemcpy(dst.d_coords_ref, src.coords_xyz, coords_bytes, hipMemcpyHostToDevice) !=
                hipSuccess ||
            hipMemcpy(dst.d_connect, src.connect, conn_bytes, hipMemcpyHostToDevice) !=
                hipSuccess)
        {
            state->release();
            std::free(state);
            return RILEY_HIP_ERR_RUNTIME;
        }
        if (setup_h2d_ns_out != nullptr) {
            h2d_ns_accum += now_ns() - t0;
        }
    }

    if (setup_h2d_ns_out != nullptr) {
        *setup_h2d_ns_out = h2d_ns_accum;
    }
    *out_state = state;
    return RILEY_HIP_OK;
}

template <typename T, typename CCamT, typename CMeshT>
int run_scene_raster_frame(
    PersistentSceneState<T> *state,
    const CCamT *camera_in,
    const uint32_t *active_mesh_indices,
    const CMeshT *meshes_in,
    const size_t active_meshes_num,
    T *image_out,
    RileyHipFrameTiming *timing_out
) {
    if (state == nullptr || camera_in == nullptr || meshes_in == nullptr || image_out == nullptr) {
        return RILEY_HIP_ERR_INVALID_ARG;
    }
    if (active_meshes_num == 0 || camera_in->pixels_num_x == 0 || camera_in->pixels_num_y == 0) {
        return RILEY_HIP_ERR_INVALID_ARG;
    }

    const bool do_timing = (timing_out != nullptr);
    if (do_timing) {
        std::memset(timing_out, 0, sizeof(RileyHipFrameTiming));
    }

    luca_gpu::CameraDeviceParams<T> cam;
    cam.pixels_num_x = camera_in->pixels_num_x;
    cam.pixels_num_y = camera_in->pixels_num_y;
    cam.sub_sample = camera_in->sub_sample;
    cam.tile_size = (camera_in->tile_size > 0 && camera_in->tile_size <= 32)
        ? camera_in->tile_size
        : 16u;
    if (camera_in->psf_mode == RILEY_HIP_PSF_NONE &&
        (camera_in->tile_size == 0u || camera_in->tile_size == 16u))
    {
        cam.tile_size = 8u;
    }
    cam.solver_mode = camera_in->solver_mode;
    cam.hull_mode = camera_in->hull_mode;
    cam.hull_fallback = camera_in->hull_fallback;
    cam.oneroot_edge_fun_mode = camera_in->oneroot_edge_fun_mode;
    cam.oneroot_seed_mode = camera_in->oneroot_seed_mode;
    cam.multiroot_patch_cert = camera_in->multiroot_patch_cert;
    cam.multiroot_edge_fun_mode = camera_in->multiroot_edge_fun_mode;
    cam.has_ideal_sensor_bounds = camera_in->has_ideal_sensor_bounds;
    cam.out_channels = (camera_in->out_channels > 0 && camera_in->out_channels <= 8)
        ? camera_in->out_channels
        : 1u;
    cam.psf_halo_px = (camera_in->psf_mode != RILEY_HIP_PSF_NONE)
        ? camera_in->psf_halo_px
        : 0u;
    cam.focal_px_x = camera_in->focal_px_x;
    cam.focal_px_y = camera_in->focal_px_y;
    cam.image_dist = camera_in->image_dist;
    cam.image_dims_x = camera_in->image_dims_x;
    cam.image_dims_y = camera_in->image_dims_y;
    cam.principal_point_x = camera_in->principal_point_x;
    cam.principal_point_y = camera_in->principal_point_y;
    cam.background_value = camera_in->background_value;
    cam.distort_edge_spacing_px = camera_in->distort_edge_spacing_px;
    cam.nodal_bbox_padding_fraction = camera_in->nodal_bbox_padding_fraction;
    cam.ideal_sensor_x_min = camera_in->ideal_sensor_x_min;
    cam.ideal_sensor_x_max = camera_in->ideal_sensor_x_max;
    cam.ideal_sensor_y_min = camera_in->ideal_sensor_y_min;
    cam.ideal_sensor_y_max = camera_in->ideal_sensor_y_max;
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

    const uint32_t pad_w_px = cam.pixels_num_x + 2 * cam.psf_halo_px;
    const uint32_t pad_h_px = cam.pixels_num_y + 2 * cam.psf_halo_px;
    const uint32_t tiles_x = (pad_w_px + cam.tile_size - 1) / cam.tile_size;
    const uint32_t tiles_y = (pad_h_px + cam.tile_size - 1) / cam.tile_size;
    const uint32_t total_tiles = tiles_x * tiles_y;

    if (luca_gpu::ensure_tex_kernel_luts_initialized<T>() != hipSuccess) {
        return RILEY_HIP_ERR_RUNTIME;
    }

    uint64_t total_active_elems = 0;
    for (size_t mm = 0; mm < active_meshes_num; ++mm) {
        total_active_elems += meshes_in[mm].elems_num;
    }
    const bool skip_binning = (total_active_elems <= 64u);

    if (state->h_views_cap < active_meshes_num) {
        if (state->h_views) std::free(state->h_views);
        if (state->h_raster_bounds_ptrs) std::free(state->h_raster_bounds_ptrs);
        if (state->h_bin_bounds_ptrs) std::free(state->h_bin_bounds_ptrs);
        state->h_views = static_cast<riley_gpu::MeshDeviceView<T> *>(
            std::calloc(active_meshes_num, sizeof(riley_gpu::MeshDeviceView<T>))
        );
        state->h_raster_bounds_ptrs = static_cast<riley_gpu::ElemRasterBounds<T> **>(
            std::calloc(active_meshes_num, sizeof(riley_gpu::ElemRasterBounds<T> *))
        );
        state->h_bin_bounds_ptrs = static_cast<riley_gpu::ElemBinBounds **>(
            std::calloc(active_meshes_num, sizeof(riley_gpu::ElemBinBounds *))
        );
        if (state->h_views == nullptr ||
            state->h_raster_bounds_ptrs == nullptr ||
            state->h_bin_bounds_ptrs == nullptr)
        {
            state->h_views_cap = 0;
            return RILEY_HIP_ERR_OOM;
        }
        state->h_views_cap = active_meshes_num;
    }
    if (state->h_total_refs == nullptr) {
        if (hipHostMalloc(&state->h_total_refs, sizeof(uint32_t)) != hipSuccess) {
            return RILEY_HIP_ERR_OOM;
        }
        *state->h_total_refs = 0u;
    }
    if (state->d_has_multiroot == nullptr) {
        if (hipMalloc(&state->d_has_multiroot, sizeof(uint32_t)) != hipSuccess ||
            hipHostMalloc(&state->h_has_multiroot, sizeof(uint32_t)) != hipSuccess)
        {
            return RILEY_HIP_ERR_OOM;
        }
        *state->h_has_multiroot = 0u;
    }
    const bool use_optimistic_sr =
        (cam.distort.model_type == luca_gpu::DISTORT_NONE) &&
        (camera_in->psf_mode == RILEY_HIP_PSF_NONE) &&
        (!state->seen_multiroot || cam.solver_mode == RILEY_HIP_SOLVER_SINGLEROOT);
    riley_gpu::MeshDeviceView<T> *h_views = state->h_views;
    riley_gpu::ElemRasterBounds<T> **h_raster_bounds_ptrs = state->h_raster_bounds_ptrs;
    riley_gpu::ElemBinBounds **h_bin_bounds_ptrs = state->h_bin_bounds_ptrs;

    // Grow reusable frame-level buffers as needed.
    const size_t img_count =
        static_cast<size_t>(cam.out_channels) *
        static_cast<size_t>(cam.pixels_num_x) *
        static_cast<size_t>(cam.pixels_num_y);
    if (!skip_binning && state->tiles_cap < total_tiles) {
        if (state->d_tile_counts) (void)hipFree(state->d_tile_counts);
        if (state->d_tile_offsets) (void)hipFree(state->d_tile_offsets);
        if (state->d_tile_cursors) (void)hipFree(state->d_tile_cursors);
        state->d_tile_counts = nullptr;
        state->d_tile_offsets = nullptr;
        state->d_tile_cursors = nullptr;
        state->tiles_cap = 0;
        if (hipMalloc(&state->d_tile_counts, total_tiles * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&state->d_tile_offsets, (total_tiles + 1) * sizeof(uint32_t)) != hipSuccess ||
            hipMalloc(&state->d_tile_cursors, total_tiles * sizeof(uint32_t)) != hipSuccess)
        {
            return RILEY_HIP_ERR_OOM;
        }
        state->tiles_cap = total_tiles;
    }
    const uint32_t scan_num_blocks =
        (total_tiles + riley_gpu::SCAN_BLOCK_ITEMS - 1u) / riley_gpu::SCAN_BLOCK_ITEMS;
    if (!skip_binning && scan_num_blocks > 1u && state->scan_blocks_cap < scan_num_blocks) {
        if (state->d_scan_block_sums) (void)hipFree(state->d_scan_block_sums);
        state->d_scan_block_sums = nullptr;
        state->scan_blocks_cap = 0;
        if (hipMalloc(&state->d_scan_block_sums, scan_num_blocks * sizeof(uint32_t)) != hipSuccess) {
            return RILEY_HIP_ERR_OOM;
        }
        state->scan_blocks_cap = scan_num_blocks;
    }
    if (state->views_cap < active_meshes_num) {
        if (state->d_views) (void)hipFree(state->d_views);
        if (state->d_raster_bounds_ptrs) (void)hipFree(state->d_raster_bounds_ptrs);
        if (state->d_bin_bounds_ptrs) (void)hipFree(state->d_bin_bounds_ptrs);
        state->d_views = nullptr;
        state->d_raster_bounds_ptrs = nullptr;
        state->d_bin_bounds_ptrs = nullptr;
        state->views_cap = 0;
        if (hipMalloc(&state->d_views,
                      active_meshes_num * sizeof(riley_gpu::MeshDeviceView<T>)) != hipSuccess ||
            hipMalloc(&state->d_raster_bounds_ptrs,
                      active_meshes_num * sizeof(riley_gpu::ElemRasterBounds<T> *)) != hipSuccess ||
            hipMalloc(&state->d_bin_bounds_ptrs,
                      active_meshes_num * sizeof(riley_gpu::ElemBinBounds *)) != hipSuccess)
        {
            return RILEY_HIP_ERR_OOM;
        }
        state->views_cap = active_meshes_num;
    }
    if (state->image_cap < img_count) {
        if (state->d_image) (void)hipFree(state->d_image);
        state->d_image = nullptr;
        state->image_cap = 0;
        if (hipMalloc(&state->d_image, img_count * sizeof(T)) != hipSuccess) {
            return RILEY_HIP_ERR_OOM;
        }
        state->image_cap = img_count;
    }

    if (camera_in->gpu_cu_count != state->cached_cu_count) {
        if (state->cu_stream != nullptr) {
            (void)hipStreamDestroy(state->cu_stream);
            state->cu_stream = nullptr;
        }
        state->cached_cu_count = 0;
        if (camera_in->gpu_cu_count > 0) {
            uint32_t cu_mask[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const uint32_t max_bits = 256;
            const uint32_t limit = (camera_in->gpu_cu_count < max_bits)
                ? camera_in->gpu_cu_count
                : max_bits;
            for (uint32_t bit = 0; bit < limit; ++bit) {
                cu_mask[bit / 32] |= (1u << (bit % 32));
            }
            const uint32_t mask_words = (limit + 31) / 32;
            if (hipExtStreamCreateWithCUMask(
                    &state->cu_stream, mask_words, cu_mask
                ) != hipSuccess)
            {
                return RILEY_HIP_ERR_RUNTIME;
            }
            state->cached_cu_count = camera_in->gpu_cu_count;
        }
    }
    const hipStream_t stream = state->cu_stream;

    if constexpr (std::is_same<T, float>::value) {
#if !defined(RILEY_HIP_PRECISION_F64) || RILEY_HIP_PRECISION_F64 == 0
        if (hipMemcpyToSymbolAsync(
                HIP_SYMBOL(luca_gpu::g_cam_f32),
                &cam,
                sizeof(cam),
                0,
                hipMemcpyHostToDevice,
                stream) != hipSuccess)
        {
            return RILEY_HIP_ERR_RUNTIME;
        }
#endif
    } else {
#if !defined(RILEY_HIP_PRECISION_F64) || RILEY_HIP_PRECISION_F64 == 1
        if (hipMemcpyToSymbolAsync(
                HIP_SYMBOL(luca_gpu::g_cam_f64),
                &cam,
                sizeof(cam),
                0,
                hipMemcpyHostToDevice,
                stream) != hipSuccess)
        {
            return RILEY_HIP_ERR_RUNTIME;
        }
#endif
    }

    if (!skip_binning) {
        if (hipMemsetAsync(state->d_tile_counts, 0, total_tiles * sizeof(uint32_t), stream) !=
            hipSuccess)
        {
            return RILEY_HIP_ERR_RUNTIME;
        }
    }
    if (use_optimistic_sr && cam.solver_mode != RILEY_HIP_SOLVER_SINGLEROOT) {
        if (hipMemsetAsync(state->d_has_multiroot, 0, sizeof(uint32_t), stream) != hipSuccess) {
            return RILEY_HIP_ERR_RUNTIME;
        }
        *state->h_has_multiroot = 0u;
    }

    const double t_upload_start = do_timing ? now_ns() : 0.0;

    // Upload dynamic per-frame data and prepare persistent buffers.
    for (size_t mm = 0; mm < active_meshes_num; ++mm) {
        const uint32_t scene_idx = (active_mesh_indices != nullptr)
            ? active_mesh_indices[mm]
            : static_cast<uint32_t>(mm);
        if (scene_idx >= state->meshes_num) {
            return RILEY_HIP_ERR_INVALID_ARG;
        }
        const CMeshT &src = meshes_in[mm];
        PersistentMeshAlloc<T> &dst = state->meshes[scene_idx];

        const size_t coords_bytes = static_cast<size_t>(src.nodes_num) * 3 * sizeof(T);
        const size_t conn_bytes =
            static_cast<size_t>(src.elems_num) * src.nodes_per_elem * sizeof(uint32_t);

        const bool is_high_ord =
            (src.mesh_type != RILEY_HIP_MESH_TRI3 && src.mesh_type != RILEY_HIP_MESH_TRI3OPT);
        if ((src.mesh_type == RILEY_HIP_MESH_TRI3OPT ||
             (src.mesh_type == RILEY_HIP_MESH_TRI3 && src.elems_num <= 64u)) &&
            dst.d_tri3opt_pre == nullptr)
        {
            const size_t tri3_bytes =
                static_cast<size_t>(src.elems_num) * sizeof(riley_gpu::Tri3OptPrecalcDevice<T>);
            if (hipMalloc(&dst.d_tri3opt_pre, tri3_bytes) != hipSuccess) {
                return RILEY_HIP_ERR_OOM;
            }
        } else if (is_high_ord) {
            if (cam.hull_mode != RILEY_HIP_HULL_OFF && dst.d_sr_hulls == nullptr) {
                const size_t sr_bytes =
                    static_cast<size_t>(src.elems_num) *
                    sizeof(riley_gpu::SingleRootHullDevice<T>);
                if (hipMalloc(&dst.d_sr_hulls, sr_bytes) != hipSuccess) {
                    return RILEY_HIP_ERR_OOM;
                }
            }
            if (cam.solver_mode != RILEY_HIP_SOLVER_SINGLEROOT &&
                !use_optimistic_sr &&
                dst.d_mr_leaves == nullptr)
            {
                const size_t mr_bytes =
                    static_cast<size_t>(src.elems_num) *
                    sizeof(riley_gpu::MultiRootLeavesDevice<T>);
                if (hipMalloc(&dst.d_mr_leaves, mr_bytes) != hipSuccess) {
                    return RILEY_HIP_ERR_OOM;
                }
            }
        }

        if (src.disp_frame_xyz != nullptr) {
            if (dst.d_disp == nullptr) {
                if (hipMalloc(&dst.d_disp, coords_bytes) != hipSuccess ||
                    hipMalloc(&dst.d_coords_def, coords_bytes) != hipSuccess)
                {
                    return RILEY_HIP_ERR_OOM;
                }
            }
            if (hipMemcpyAsync(
                    dst.d_disp, src.disp_frame_xyz, coords_bytes, hipMemcpyHostToDevice, stream
                ) != hipSuccess)
            {
                return RILEY_HIP_ERR_RUNTIME;
            }
        }

        if (src.shader_field != nullptr) {
            const size_t field_items = (src.shader_kind == RILEY_HIP_SHADER_ELEM)
                ? static_cast<size_t>(src.elems_num)
                : static_cast<size_t>(src.nodes_num);
            const size_t field_chans = (src.shader_channels > 0) ? src.shader_channels : 1u;
            const size_t field_bytes = field_items * field_chans * sizeof(T);
            const int st = ensure_cached_device_upload<T>(
                src.shader_field, field_bytes,
                dst.d_shader_field, dst.cached_field_ptr, dst.cached_field_bytes,
                stream
            );
            if (st != RILEY_HIP_OK) return st;
        }

        if (src.uv_coords != nullptr) {
            const size_t uv_elems = (src.uv_mode == RILEY_HIP_UV_PER_ELEM_NODE)
                ? (static_cast<size_t>(src.elems_num) * src.nodes_per_elem)
                : static_cast<size_t>(src.nodes_num);
            const size_t uv_bytes = uv_elems * 2 * sizeof(T);
            const int st = ensure_cached_device_upload<T>(
                src.uv_coords, uv_bytes,
                dst.d_uv_coords, dst.cached_uv_ptr, dst.cached_uv_bytes,
                stream
            );
            if (st != RILEY_HIP_OK) return st;
        }

        if (src.tex_data != nullptr && src.tex_rows > 0 && src.tex_cols > 0 && src.tex_chans > 0) {
            const size_t tex_bytes =
                static_cast<size_t>(src.tex_chans) *
                static_cast<size_t>(src.tex_rows) *
                static_cast<size_t>(src.tex_cols) *
                tex_dtype_elem_bytes<T>(src.tex_dtype);
            const int st = ensure_cached_tex_upload(
                src.tex_data, tex_bytes, src.tex_dtype,
                dst.d_tex_data, dst.cached_tex_ptr, dst.cached_tex_bytes, dst.cached_tex_dtype,
                stream
            );
            if (st != RILEY_HIP_OK) return st;
        }

        const bool gpu_computed_normals =
            (src.normal_mode == RILEY_HIP_NORMAL_EXACT ||
             src.normal_mode == RILEY_HIP_NORMAL_AVG ||
             src.normal_mode == RILEY_HIP_NORMAL_ANGLE_AVG);
        if (gpu_computed_normals) {
            const size_t norm_bytes =
                static_cast<size_t>(src.elems_num) * src.nodes_per_elem * 3 * sizeof(T);
            if (dst.normals_bytes_cap < norm_bytes) {
                if (dst.d_normals) (void)hipFree(dst.d_normals);
                dst.d_normals = nullptr;
                dst.normals_bytes_cap = 0;
                if (hipMalloc(&dst.d_normals, norm_bytes) != hipSuccess) return RILEY_HIP_ERR_OOM;
                dst.normals_bytes_cap = norm_bytes;
            }
            if (src.normal_mode == RILEY_HIP_NORMAL_AVG ||
                src.normal_mode == RILEY_HIP_NORMAL_ANGLE_AVG)
            {
                const uint32_t groups_num = (src.normal_groups_num > 0)
                    ? src.normal_groups_num
                    : src.nodes_num;
                const size_t grp_bytes = static_cast<size_t>(groups_num) * 3 * sizeof(T);
                if (dst.group_normals_bytes_cap < grp_bytes) {
                    if (dst.d_group_normals) (void)hipFree(dst.d_group_normals);
                    dst.d_group_normals = nullptr;
                    dst.group_normals_bytes_cap = 0;
                    if (hipMalloc(&dst.d_group_normals, grp_bytes) != hipSuccess) {
                        return RILEY_HIP_ERR_OOM;
                    }
                    dst.group_normals_bytes_cap = grp_bytes;
                }
                if (hipMemsetAsync(dst.d_group_normals, 0, grp_bytes, stream) != hipSuccess) {
                    return RILEY_HIP_ERR_RUNTIME;
                }
                if (src.normal_groups != nullptr) {
                    const int st = ensure_cached_device_upload<uint32_t>(
                        src.normal_groups, conn_bytes,
                        dst.d_normal_groups, dst.cached_norm_grp_ptr, dst.cached_norm_grp_bytes,
                        stream
                    );
                    if (st != RILEY_HIP_OK) return st;
                }
            }
        } else if (src.normals_xyz != nullptr && src.normal_mode != RILEY_HIP_NORMAL_NONE) {
            const size_t norm_count = (src.normal_mode == RILEY_HIP_NORMAL_PER_ELEM_NODE)
                ? (static_cast<size_t>(src.elems_num) * src.nodes_per_elem)
                : static_cast<size_t>(src.nodes_num);
            const size_t norm_bytes = norm_count * 3 * sizeof(T);
            if (dst.normals_bytes_cap < norm_bytes) {
                if (dst.d_normals) (void)hipFree(dst.d_normals);
                dst.d_normals = nullptr;
                dst.normals_bytes_cap = 0;
                if (hipMalloc(&dst.d_normals, norm_bytes) != hipSuccess) return RILEY_HIP_ERR_OOM;
                dst.normals_bytes_cap = norm_bytes;
            }
            if (hipMemcpyAsync(
                    dst.d_normals, src.normals_xyz, norm_bytes, hipMemcpyHostToDevice, stream
                ) != hipSuccess)
            {
                return RILEY_HIP_ERR_RUNTIME;
            }
        }

        if (src.shader_pipe != nullptr) {
            const int pipe_status = upload_shader_pipe<T>(
                src.shader_pipe,
                src.nodes_num,
                src.elems_num,
                src.nodes_per_elem,
                dst.pipe_alloc
            );
            if (pipe_status != RILEY_HIP_OK) {
                return pipe_status;
            }
        } else {
            dst.pipe_alloc.release();
        }
    }

    const double t_geom_start = do_timing ? now_ns() : 0.0;
    const bool use_events = do_timing && state->ensure_events();
    if (do_timing) {
        timing_out->upload_ns = t_geom_start - t_upload_start;
    }
    if (use_events) {
        (void)hipEventRecord(state->ev_geom_start, stream);
    }

    // Launch geometry, normals, bounds/hulls, and tile count kernels.
    for (size_t mm = 0; mm < active_meshes_num; ++mm) {
        const uint32_t scene_idx = (active_mesh_indices != nullptr)
            ? active_mesh_indices[mm]
            : static_cast<uint32_t>(mm);
        const CMeshT &src = meshes_in[mm];
        PersistentMeshAlloc<T> &dst = state->meshes[scene_idx];

        const bool gpu_computed_normals =
            (src.normal_mode == RILEY_HIP_NORMAL_EXACT ||
             src.normal_mode == RILEY_HIP_NORMAL_AVG ||
             src.normal_mode == RILEY_HIP_NORMAL_ANGLE_AVG);

        {
            const dim3 block(256);
            const dim3 grid((src.nodes_num + 255) / 256);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::deform_and_transform_nodes_kernel<T>),
                grid,
                block,
                0,
                stream,
                src.mesh_type,
                src.nodes_num,
                dst.d_coords_ref,
                (src.disp_frame_xyz != nullptr) ? dst.d_disp : nullptr,
                (src.disp_frame_xyz != nullptr) ? dst.d_coords_def : nullptr,
                dst.d_coords_proj
            );
        }

        if (gpu_computed_normals) {
            const dim3 block(256);
            const dim3 grid((src.elems_num + 255) / 256);
            if (src.normal_mode == RILEY_HIP_NORMAL_EXACT) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(riley_gpu::compute_exact_normals_kernel<T>),
                    grid,
                    block,
                    0,
                    stream,
                    src.elems_num,
                    src.nodes_per_elem,
                    dst.d_coords_proj,
                    dst.d_connect,
                    dst.d_normals
                );
            } else {
                const uint32_t *d_ng = (src.normal_groups != nullptr)
                    ? dst.d_normal_groups
                    : nullptr;
                if (src.normal_mode == RILEY_HIP_NORMAL_AVG) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::accum_avg_normals_kernel<T>),
                        grid,
                        block,
                        0,
                        stream,
                        src.elems_num,
                        src.nodes_per_elem,
                        dst.d_coords_proj,
                        dst.d_connect,
                        d_ng,
                        dst.d_group_normals
                    );
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::accum_angle_avg_normals_kernel<T>),
                        grid,
                        block,
                        0,
                        stream,
                        src.elems_num,
                        src.nodes_per_elem,
                        dst.d_coords_proj,
                        dst.d_connect,
                        d_ng,
                        dst.d_group_normals
                    );
                }
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(riley_gpu::scatter_group_normals_kernel<T>),
                    grid,
                    block,
                    0,
                    stream,
                    src.elems_num,
                    src.nodes_per_elem,
                    dst.d_connect,
                    d_ng,
                    dst.d_group_normals,
                    dst.d_normals
                );
            }
        }

        {
            const dim3 block(256);
            const dim3 grid((src.elems_num + 255) / 256);
            const bool no_distort = (cam.distort.model_type == luca_gpu::DISTORT_NONE);
            const bool is_tri3 = (src.mesh_type == RILEY_HIP_MESH_TRI3 ||
                                  src.mesh_type == RILEY_HIP_MESH_TRI3OPT);
            if (no_distort && is_tri3) {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(riley_gpu::calc_elem_bounds_tri3_nodistort_kernel<T>),
                    grid,
                    block,
                    0,
                    stream,
                    src.mesh_type,
                    src.elems_num,
                    tiles_x,
                    tiles_y,
                    dst.d_coords_proj,
                    dst.d_connect,
                    dst.d_raster_bounds,
                    dst.d_bin_bounds,
                    dst.d_tri3opt_pre
                );
            } else if (no_distort && (cam.solver_mode == RILEY_HIP_SOLVER_SINGLEROOT || use_optimistic_sr)) {
                uint32_t *d_mr_flag = (cam.solver_mode != RILEY_HIP_SOLVER_SINGLEROOT)
                    ? state->d_has_multiroot
                    : nullptr;
                if (src.mesh_type == RILEY_HIP_MESH_QUAD4) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(
                            riley_gpu::calc_elem_bounds_highord_sr_nodistort_kernel<T, 4>
                        ),
                        grid, block, 0, stream,
                        src.elems_num, tiles_x, tiles_y,
                        dst.d_coords_proj, dst.d_connect,
                        dst.d_raster_bounds, dst.d_bin_bounds, dst.d_sr_hulls, d_mr_flag
                    );
                } else if (src.mesh_type == RILEY_HIP_MESH_TRI6) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(
                            riley_gpu::calc_elem_bounds_highord_sr_nodistort_kernel<T, 6>
                        ),
                        grid, block, 0, stream,
                        src.elems_num, tiles_x, tiles_y,
                        dst.d_coords_proj, dst.d_connect,
                        dst.d_raster_bounds, dst.d_bin_bounds, dst.d_sr_hulls, d_mr_flag
                    );
                } else if (src.mesh_type == RILEY_HIP_MESH_QUAD8) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(
                            riley_gpu::calc_elem_bounds_highord_sr_nodistort_kernel<T, 8>
                        ),
                        grid, block, 0, stream,
                        src.elems_num, tiles_x, tiles_y,
                        dst.d_coords_proj, dst.d_connect,
                        dst.d_raster_bounds, dst.d_bin_bounds, dst.d_sr_hulls, d_mr_flag
                    );
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(
                            riley_gpu::calc_elem_bounds_highord_sr_nodistort_kernel<T, 9>
                        ),
                        grid, block, 0, stream,
                        src.elems_num, tiles_x, tiles_y,
                        dst.d_coords_proj, dst.d_connect,
                        dst.d_raster_bounds, dst.d_bin_bounds, dst.d_sr_hulls, d_mr_flag
                    );
                }
            } else {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(riley_gpu::calc_elem_bounds_kernel<T>),
                    grid,
                    block,
                    0,
                    stream,
                    src.mesh_type,
                    src.elems_num,
                    src.nodes_per_elem,
                    tiles_x,
                    tiles_y,
                    dst.d_coords_proj,
                    dst.d_connect,
                    dst.d_raster_bounds,
                    dst.d_bin_bounds,
                    dst.d_sr_hulls,
                    dst.d_mr_leaves,
                    dst.d_tri3opt_pre
                );
            }
        }

        if (!skip_binning) {
            const dim3 block(256);
            const dim3 grid((src.elems_num + 255) / 256);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::count_tile_elems_kernel),
                grid,
                block,
                0,
                stream,
                src.elems_num,
                tiles_x,
                dst.d_bin_bounds,
                state->d_tile_counts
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
        view.normal_mode = gpu_computed_normals
            ? RILEY_HIP_NORMAL_PER_ELEM_NODE
            : src.normal_mode;
        view.uv_mode = src.uv_mode;
        view.tex_rows = src.tex_rows;
        view.tex_cols = src.tex_cols;
        view.tex_chans = src.tex_chans;
        view.tex_samp = src.tex_samp;
        view.tex_dtype = src.tex_dtype;
        view.coords_ref_xyz = dst.d_coords_ref;
        view.coords_def_xyz = (src.disp_frame_xyz != nullptr) ? dst.d_coords_def : nullptr;
        view.coords_proj_xyz = dst.d_coords_proj;
        view.connect = dst.d_connect;
        view.shader_field = (src.shader_field != nullptr) ? dst.d_shader_field : nullptr;
        view.uv_coords = (src.uv_coords != nullptr) ? dst.d_uv_coords : nullptr;
        view.normals_xyz = dst.d_normals;
        view.tex_data = (src.tex_data != nullptr) ? dst.d_tex_data : nullptr;
        view.shader_const_val = src.shader_const_val;
        view.shader_linear_coeffs[0] = src.shader_linear_coeffs[0];
        view.shader_linear_coeffs[1] = src.shader_linear_coeffs[1];
        view.shader_linear_coeffs[2] = src.shader_linear_coeffs[2];
        for (int ii = 0; ii < 18; ++ii) {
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
        view.shader_pipe = dst.pipe_alloc.d_pipe;
        view.sr_hulls = dst.d_sr_hulls;
        view.mr_leaves = dst.d_mr_leaves;
        view.tri3opt_pre = dst.d_tri3opt_pre;

        h_views[mm] = view;
        h_raster_bounds_ptrs[mm] = dst.d_raster_bounds;
        h_bin_bounds_ptrs[mm] = dst.d_bin_bounds;
    }

    if (hipGetLastError() != hipSuccess) {
        return RILEY_HIP_ERR_RUNTIME;
    }
    if (use_optimistic_sr && cam.solver_mode != RILEY_HIP_SOLVER_SINGLEROOT) {
        if (hipMemcpyAsync(
                state->h_has_multiroot,
                state->d_has_multiroot,
                sizeof(uint32_t),
                hipMemcpyDeviceToHost,
                stream) != hipSuccess)
        {
            return RILEY_HIP_ERR_RUNTIME;
        }
    }
    if (use_events) {
        (void)hipEventRecord(state->ev_geom_end, stream);
    } else if (do_timing) {
        (void)hipDeviceSynchronize();
    }
    const double t_bin_start = do_timing ? now_ns() : 0.0;
    if (do_timing && !use_events) {
        timing_out->geom_ns = t_bin_start - t_geom_start;
    }

    if (hipMemcpyAsync(
            state->d_views,
            h_views,
            active_meshes_num * sizeof(riley_gpu::MeshDeviceView<T>),
            hipMemcpyHostToDevice,
            stream) != hipSuccess ||
        hipMemcpyAsync(
            state->d_raster_bounds_ptrs,
            h_raster_bounds_ptrs,
            active_meshes_num * sizeof(riley_gpu::ElemRasterBounds<T> *),
            hipMemcpyHostToDevice,
            stream) != hipSuccess ||
        hipMemcpyAsync(
            state->d_bin_bounds_ptrs,
            h_bin_bounds_ptrs,
            active_meshes_num * sizeof(riley_gpu::ElemBinBounds *),
            hipMemcpyHostToDevice,
            stream) != hipSuccess)
    {
        return RILEY_HIP_ERR_RUNTIME;
    }

    // On-device GPU exclusive prefix sum + optimistic scatter (zero mid-frame CPU sync).
    auto launch_scatter_all = [&]() {
        for (size_t mm = 0; mm < active_meshes_num; ++mm) {
            const uint32_t scene_idx = (active_mesh_indices != nullptr)
                ? active_mesh_indices[mm]
                : static_cast<uint32_t>(mm);
            const CMeshT &src = meshes_in[mm];
            const dim3 block(256);
            const dim3 grid((src.elems_num + 255) / 256);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::scatter_tile_elems_kernel),
                grid,
                block,
                0,
                stream,
                static_cast<uint32_t>(mm),
                src.elems_num,
                tiles_x,
                static_cast<uint32_t>(state->tile_refs_cap),
                state->meshes[scene_idx].d_bin_bounds,
                state->d_tile_cursors,
                state->d_tile_refs
            );
        }
    };

    if (!skip_binning) {
        const size_t min_refs_cap =
            (total_active_elems * 4u > 65536u)
                ? static_cast<size_t>(total_active_elems * 4u)
                : 65536u;
        if (state->tile_refs_cap < min_refs_cap) {
            if (state->d_tile_refs) (void)hipFree(state->d_tile_refs);
            state->d_tile_refs = nullptr;
            state->tile_refs_cap = 0;
            if (hipMalloc(&state->d_tile_refs,
                          min_refs_cap * sizeof(riley_gpu::TileElemRef)) != hipSuccess)
            {
                return RILEY_HIP_ERR_OOM;
            }
            state->tile_refs_cap = min_refs_cap;
        }

        const bool single_block = (scan_num_blocks <= 1u);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(riley_gpu::scan_tile_counts_blocks_kernel),
            dim3(scan_num_blocks),
            dim3(riley_gpu::SCAN_BLOCK_THREADS),
            0,
            stream,
            total_tiles,
            state->d_tile_counts,
            state->d_tile_offsets,
            state->d_tile_cursors,
            state->d_scan_block_sums,
            single_block
        );
        if (!single_block) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::scan_block_sums_kernel),
                dim3(1),
                dim3(riley_gpu::SCAN_BLOCK_THREADS),
                0,
                stream,
                scan_num_blocks,
                total_tiles,
                state->d_scan_block_sums,
                state->d_tile_offsets
            );
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::add_block_offsets_kernel),
                dim3(scan_num_blocks),
                dim3(riley_gpu::SCAN_BLOCK_THREADS),
                0,
                stream,
                total_tiles,
                state->d_scan_block_sums,
                state->d_tile_offsets,
                state->d_tile_cursors
            );
        }

        launch_scatter_all();

        // Async readback of grand total_refs (checked at end of frame for overflow retry).
        if (hipMemcpyAsync(
                state->h_total_refs,
                state->d_tile_offsets + total_tiles,
                sizeof(uint32_t),
                hipMemcpyDeviceToHost,
                stream) != hipSuccess)
        {
            return RILEY_HIP_ERR_RUNTIME;
        }

        // For PSF modes, resolve any rare tile_refs overflow before PSF launches.
        if (camera_in->psf_mode != RILEY_HIP_PSF_NONE) {
            if (hipStreamSynchronize(stream) != hipSuccess) {
                return RILEY_HIP_ERR_RUNTIME;
            }
            const uint32_t needed_refs = *state->h_total_refs;
            if (needed_refs > state->tile_refs_cap) {
                const size_t new_cap = static_cast<size_t>(needed_refs) + needed_refs / 4u + 1024u;
                if (state->d_tile_refs) (void)hipFree(state->d_tile_refs);
                state->d_tile_refs = nullptr;
                state->tile_refs_cap = 0;
                if (hipMalloc(&state->d_tile_refs,
                              new_cap * sizeof(riley_gpu::TileElemRef)) != hipSuccess)
                {
                    return RILEY_HIP_ERR_OOM;
                }
                state->tile_refs_cap = new_cap;
                if (hipMemcpyAsync(
                        state->d_tile_cursors,
                        state->d_tile_offsets,
                        total_tiles * sizeof(uint32_t),
                        hipMemcpyDeviceToDevice,
                        stream) != hipSuccess)
                {
                    return RILEY_HIP_ERR_RUNTIME;
                }
                launch_scatter_all();
            }
        }
    }

    if (do_timing && !use_events) {
        (void)hipDeviceSynchronize();
    }
    const double t_rast_start = do_timing ? now_ns() : 0.0;
    if (do_timing && !use_events) {
        timing_out->binning_ns = t_rast_start - t_bin_start;
    }

    const uint32_t *active_tile_offsets = skip_binning ? nullptr : state->d_tile_offsets;
    const riley_gpu::TileElemRef *active_tile_refs = skip_binning ? nullptr : state->d_tile_refs;
    const uint32_t active_refs_cap =
        skip_binning ? 0u : static_cast<uint32_t>(state->tile_refs_cap);

    // Launch rasterisation (+ optional PSF convolution according to buffer_mode).
    T *d_subpx_buf = nullptr;
    T *d_subpx_tmp = nullptr;
    T *d_psf_wx = nullptr;
    T *d_psf_wy = nullptr;
    T *d_psf_w2d = nullptr;
    auto cleanup_psf = [&]() {
        if (d_subpx_buf) (void)hipFree(d_subpx_buf);
        if (d_subpx_tmp) (void)hipFree(d_subpx_tmp);
        if (d_psf_wx) (void)hipFree(d_psf_wx);
        if (d_psf_wy) (void)hipFree(d_psf_wy);
        if (d_psf_w2d) (void)hipFree(d_psf_w2d);
    };

    auto launch_raster_no_psf = [&](const uint32_t refs_cap_cur) {
        const uint32_t bx = (cam.tile_size < 16u) ? cam.tile_size : 16u;
        const dim3 block(bx, bx);
        const dim3 grid(tiles_x, tiles_y);

        const bool m0_is_tri3 =
            (meshes_in[0].mesh_type == RILEY_HIP_MESH_TRI3 ||
             meshes_in[0].mesh_type == RILEY_HIP_MESH_TRI3OPT);
        const bool can_fast =
            (active_meshes_num == 1u) &&
            (cam.distort.model_type == luca_gpu::DISTORT_NONE) &&
            (m0_is_tri3 || cam.solver_mode == RILEY_HIP_SOLVER_SINGLEROOT || use_optimistic_sr) &&
            (cam.out_channels == 1u) &&
            (meshes_in[0].shader_pipe == nullptr);
        const bool fast_nodal =
            can_fast &&
            (meshes_in[0].shader_kind == RILEY_HIP_SHADER_NODAL) &&
            (meshes_in[0].shader_channels <= 1u) &&
            (meshes_in[0].shader_field != nullptr);
        const bool fast_tex =
            can_fast &&
            (meshes_in[0].shader_kind == RILEY_HIP_SHADER_TEXTURE) &&
            (meshes_in[0].tex_chans == 1u) &&
            (meshes_in[0].tex_data != nullptr);

        if (fast_nodal || fast_tex) {
            const uint32_t scene_idx0 = (active_mesh_indices != nullptr)
                ? active_mesh_indices[0]
                : 0u;
            const riley_gpu::ElemRasterBounds<T> *rb0 =
                state->meshes[scene_idx0].d_raster_bounds;
            const uint32_t mtype = meshes_in[0].mesh_type;
            if (fast_nodal) {
                if (mtype == RILEY_HIP_MESH_TRI3 || mtype == RILEY_HIP_MESH_TRI3OPT) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 3, 0>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                } else if (mtype == RILEY_HIP_MESH_QUAD4) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 4, 0>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                } else if (mtype == RILEY_HIP_MESH_TRI6) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 6, 0>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                } else if (mtype == RILEY_HIP_MESH_QUAD8) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 8, 0>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 9, 0>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                }
            } else {
                if (mtype == RILEY_HIP_MESH_TRI3 || mtype == RILEY_HIP_MESH_TRI3OPT) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 3, 1>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                } else if (mtype == RILEY_HIP_MESH_QUAD4) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 4, 1>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                } else if (mtype == RILEY_HIP_MESH_TRI6) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 6, 1>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                } else if (mtype == RILEY_HIP_MESH_QUAD8) {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 8, 1>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::raster_tiles_fast_kernel<T, 9, 1>),
                        grid, block, 0, stream,
                        tiles_x, state->d_views, rb0,
                        active_tile_offsets, state->d_tile_refs, refs_cap_cur, state->d_image
                    );
                }
            }
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(riley_gpu::raster_tiles_kernel<T>),
                grid,
                block,
                0,
                stream,
                tiles_x,
                state->d_views,
                static_cast<uint32_t>(active_meshes_num),
                state->d_raster_bounds_ptrs,
                state->d_bin_bounds_ptrs,
                active_tile_offsets,
                state->d_tile_refs,
                refs_cap_cur,
                state->d_image
            );
        }
    };

    if (camera_in->psf_mode == RILEY_HIP_PSF_NONE) {
        if (use_events) {
            (void)hipEventRecord(state->ev_rast_start, stream);
        }
        launch_raster_no_psf(active_refs_cap);
        if (use_events) {
            (void)hipEventRecord(state->ev_rast_end, stream);
        } else if (do_timing) {
            (void)hipDeviceSynchronize();
            timing_out->raster_ns = now_ns() - t_rast_start;
        }
    } else {
        const uint32_t sub_samp = cam.sub_sample;
        const uint32_t halo_subpx = cam.psf_halo_px * sub_samp;
        const bool is_sep = (camera_in->psf_mode == RILEY_HIP_PSF_SEPARABLE);

        if (is_sep) {
            const size_t wx_bytes = camera_in->psf_weights_x_len * sizeof(T);
            const size_t wy_bytes = camera_in->psf_weights_y_len * sizeof(T);
            if (hipMalloc(&d_psf_wx, wx_bytes) != hipSuccess ||
                hipMalloc(&d_psf_wy, wy_bytes) != hipSuccess)
            {
                cleanup_psf();
                return RILEY_HIP_ERR_OOM;
            }
            if (hipMemcpyAsync(
                    d_psf_wx, camera_in->psf_weights_x, wx_bytes, hipMemcpyHostToDevice, stream
                ) != hipSuccess ||
                hipMemcpyAsync(
                    d_psf_wy, camera_in->psf_weights_y, wy_bytes, hipMemcpyHostToDevice, stream
                ) != hipSuccess)
            {
                cleanup_psf();
                return RILEY_HIP_ERR_RUNTIME;
            }
        } else {
            const size_t w2d_bytes = camera_in->psf_weights_2d_len * sizeof(T);
            if (hipMalloc(&d_psf_w2d, w2d_bytes) != hipSuccess) {
                cleanup_psf();
                return RILEY_HIP_ERR_OOM;
            }
            if (hipMemcpyAsync(
                    d_psf_w2d, camera_in->psf_weights_2d, w2d_bytes, hipMemcpyHostToDevice, stream
                ) != hipSuccess)
            {
                cleanup_psf();
                return RILEY_HIP_ERR_RUNTIME;
            }
        }

        size_t free_vram = 0;
        size_t total_vram = 0;
        if (hipMemGetInfo(&free_vram, &total_vram) != hipSuccess || free_vram == 0) {
            free_vram = 256ULL * 1024ULL * 1024ULL;
        }
        const size_t vram_budget =
            (free_vram / 4 > 16ULL * 1024ULL * 1024ULL)
                ? (free_vram / 4)
                : (16ULL * 1024ULL * 1024ULL);

        if (camera_in->buffer_mode == RILEY_HIP_BUFFER_TILE_LOCAL) {
            const uint32_t core_tiles_x = (cam.pixels_num_x + cam.tile_size - 1) / cam.tile_size;
            const uint32_t core_tiles_y = (cam.pixels_num_y + cam.tile_size - 1) / cam.tile_size;
            const uint32_t total_core_tiles = core_tiles_x * core_tiles_y;
            const uint32_t tile_pad_px = cam.tile_size + 2 * cam.psf_halo_px;
            const uint32_t tile_subpx_w = tile_pad_px * sub_samp;
            const uint32_t tile_core_subpx = cam.tile_size * sub_samp;

            const size_t tile_src_elems =
                static_cast<size_t>(cam.out_channels) * tile_subpx_w * tile_subpx_w;
            const size_t tile_tmp_elems = is_sep
                ? (static_cast<size_t>(cam.out_channels) * tile_core_subpx * tile_subpx_w)
                : 0;
            const size_t bytes_per_tile = (tile_src_elems + tile_tmp_elems) * sizeof(T);
            uint32_t batch_cap = (bytes_per_tile > 0)
                ? static_cast<uint32_t>(vram_budget / bytes_per_tile)
                : 64u;
            if (batch_cap == 0) batch_cap = 1u;
            if (batch_cap > 256u) batch_cap = 256u;
            if (batch_cap > total_core_tiles) batch_cap = total_core_tiles;

            if (hipMalloc(&d_subpx_buf, batch_cap * tile_src_elems * sizeof(T)) != hipSuccess) {
                cleanup_psf();
                return RILEY_HIP_ERR_OOM;
            }
            if (is_sep) {
                if (hipMalloc(&d_subpx_tmp, batch_cap * tile_tmp_elems * sizeof(T)) != hipSuccess) {
                    cleanup_psf();
                    return RILEY_HIP_ERR_OOM;
                }
            }

            const dim3 rblock(16, 16);
            const dim3 pblock(16, 16);
            const dim3 tblock(cam.tile_size, cam.tile_size);

            for (uint32_t b_start = 0; b_start < total_core_tiles; b_start += batch_cap) {
                const uint32_t b_len =
                    (b_start + batch_cap <= total_core_tiles)
                        ? batch_cap
                        : (total_core_tiles - b_start);

                const double tb0 = do_timing ? now_ns() : 0.0;
                const dim3 rgrid(
                    (tile_pad_px + 15) / 16,
                    (tile_pad_px + 15) / 16,
                    b_len
                );
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(riley_gpu::raster_tile_local_subpx_kernel<T>),
                    rgrid,
                    rblock,
                    0,
                    stream,
                    tiles_x,
                    pad_w_px,
                    pad_h_px,
                    core_tiles_x,
                    b_start,
                    tile_pad_px,
                    state->d_views,
                    static_cast<uint32_t>(active_meshes_num),
                    state->d_raster_bounds_ptrs,
                    state->d_bin_bounds_ptrs,
                    active_tile_offsets,
                    state->d_tile_refs,
                    static_cast<uint32_t>(state->tile_refs_cap),
                    d_subpx_buf
                );
                if (do_timing) {
                    (void)hipDeviceSynchronize();
                    timing_out->raster_ns += now_ns() - tb0;
                }

                const double tp0 = do_timing ? now_ns() : 0.0;
                if (is_sep) {
                    const dim3 xgrid(
                        (tile_core_subpx + 15) / 16,
                        (tile_subpx_w + 15) / 16,
                        b_len
                    );
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::psf_tile_local_x_kernel<T>),
                        xgrid,
                        pblock,
                        0,
                        stream,
                        d_subpx_buf,
                        d_psf_wx,
                        cam.out_channels,
                        tile_subpx_w,
                        tile_core_subpx,
                        halo_subpx,
                        camera_in->psf_radius_x_subpx,
                        cam.background_value,
                        d_subpx_tmp
                    );
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::psf_tile_local_y_downsample_kernel<T>),
                        dim3(b_len),
                        tblock,
                        0,
                        stream,
                        d_subpx_tmp,
                        d_psf_wy,
                        cam.out_channels,
                        cam.pixels_num_x,
                        cam.pixels_num_y,
                        cam.tile_size,
                        core_tiles_x,
                        b_start,
                        sub_samp,
                        tile_subpx_w,
                        tile_core_subpx,
                        halo_subpx,
                        camera_in->psf_radius_y_subpx,
                        cam.background_value,
                        state->d_image
                    );
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::psf_tile_local_2d_downsample_kernel<T>),
                        dim3(b_len),
                        tblock,
                        0,
                        stream,
                        d_subpx_buf,
                        d_psf_w2d,
                        cam.out_channels,
                        cam.pixels_num_x,
                        cam.pixels_num_y,
                        cam.tile_size,
                        core_tiles_x,
                        b_start,
                        sub_samp,
                        tile_subpx_w,
                        halo_subpx,
                        camera_in->psf_radius_x_subpx,
                        camera_in->psf_radius_y_subpx,
                        cam.background_value,
                        state->d_image
                    );
                }
                if (do_timing) {
                    (void)hipDeviceSynchronize();
                    timing_out->psf_ns += now_ns() - tp0;
                }
            }
        } else {
            // global_subpx_full or global_subpx_stripe (scaled based on available GPU VRAM)
            const uint32_t subpx_w = pad_w_px * sub_samp;
            const uint32_t core_w_subpx = cam.pixels_num_x * sub_samp;

            uint32_t stripe_core_h_px = cam.pixels_num_y;
            if (camera_in->buffer_mode == RILEY_HIP_BUFFER_GLOBAL_SUBPX_STRIPE) {
                if (camera_in->stripe_size_override > 0) {
                    stripe_core_h_px =
                        (camera_in->stripe_size_override >= sub_samp)
                            ? (camera_in->stripe_size_override / sub_samp)
                            : 1u;
                } else {
                    const size_t width_subpx_total =
                        static_cast<size_t>(subpx_w) +
                        (is_sep ? static_cast<size_t>(core_w_subpx) : 0);
                    const size_t bytes_per_px_row =
                        static_cast<size_t>(cam.out_channels) *
                        width_subpx_total *
                        static_cast<size_t>(sub_samp) *
                        sizeof(T);
                    const size_t max_pad_rows = (bytes_per_px_row > 0)
                        ? (vram_budget / bytes_per_px_row)
                        : cam.pixels_num_y;
                    const uint32_t min_px = (camera_in->stripe_size_min >= sub_samp)
                        ? (camera_in->stripe_size_min / sub_samp)
                        : 1u;
                    const uint32_t max_px = (camera_in->stripe_size_max >= sub_samp)
                        ? (camera_in->stripe_size_max / sub_samp)
                        : cam.pixels_num_y;
                    uint32_t vram_core_h = (max_pad_rows > 2 * cam.psf_halo_px)
                        ? static_cast<uint32_t>(max_pad_rows - 2 * cam.psf_halo_px)
                        : 1u;
                    if (vram_core_h < min_px) {
                        // Still respect VRAM if min_px would exceed budget, else clamp to min_px.
                        const size_t min_bytes =
                            static_cast<size_t>(min_px + 2 * cam.psf_halo_px) * bytes_per_px_row;
                        if (min_bytes <= vram_budget) {
                            vram_core_h = min_px;
                        }
                    }
                    if (vram_core_h > max_px) {
                        vram_core_h = max_px;
                    }
                    if (vram_core_h == 0) {
                        vram_core_h = 1u;
                    }
                    stripe_core_h_px = vram_core_h;
                }
                if (stripe_core_h_px > cam.pixels_num_y) {
                    stripe_core_h_px = cam.pixels_num_y;
                }
            }

            const uint32_t alloc_pad_h_px = stripe_core_h_px + 2 * cam.psf_halo_px;
            const uint32_t alloc_subpx_h = alloc_pad_h_px * sub_samp;
            const size_t subpx_count =
                static_cast<size_t>(cam.out_channels) *
                static_cast<size_t>(subpx_w) *
                static_cast<size_t>(alloc_subpx_h);
            if (hipMalloc(&d_subpx_buf, subpx_count * sizeof(T)) != hipSuccess) {
                cleanup_psf();
                return RILEY_HIP_ERR_OOM;
            }
            if (is_sep) {
                const size_t tmp_count =
                    static_cast<size_t>(cam.out_channels) *
                    static_cast<size_t>(core_w_subpx) *
                    static_cast<size_t>(alloc_subpx_h);
                if (hipMalloc(&d_subpx_tmp, tmp_count * sizeof(T)) != hipSuccess) {
                    cleanup_psf();
                    return RILEY_HIP_ERR_OOM;
                }
            }

            const dim3 pblock(16, 16);
            for (uint32_t y_start = 0; y_start < cam.pixels_num_y; y_start += stripe_core_h_px) {
                const uint32_t cur_core_h =
                    (y_start + stripe_core_h_px <= cam.pixels_num_y)
                        ? stripe_core_h_px
                        : (cam.pixels_num_y - y_start);
                const uint32_t cur_pad_h = cur_core_h + 2 * cam.psf_halo_px;
                const uint32_t cur_subpx_h = cur_pad_h * sub_samp;

                const double ts0 = do_timing ? now_ns() : 0.0;
                const dim3 sgrid((pad_w_px + 15) / 16, (cur_pad_h + 15) / 16);
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(riley_gpu::raster_subpx_stripe_kernel<T>),
                    sgrid,
                    pblock,
                    0,
                    stream,
                    tiles_x,
                    pad_w_px,
                    y_start,
                    cur_pad_h,
                    state->d_views,
                    static_cast<uint32_t>(active_meshes_num),
                    state->d_raster_bounds_ptrs,
                    state->d_bin_bounds_ptrs,
                    active_tile_offsets,
                    state->d_tile_refs,
                    static_cast<uint32_t>(state->tile_refs_cap),
                    d_subpx_buf
                );
                if (do_timing) {
                    (void)hipDeviceSynchronize();
                    timing_out->raster_ns += now_ns() - ts0;
                }

                const double tp0 = do_timing ? now_ns() : 0.0;
                const dim3 pgrid((cam.pixels_num_x + 15) / 16, (cur_core_h + 15) / 16);
                if (is_sep) {
                    const dim3 xgrid((core_w_subpx + 15) / 16, (cur_subpx_h + 15) / 16);
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::psf_convolve_x_kernel<T>),
                        xgrid,
                        pblock,
                        0,
                        stream,
                        d_subpx_buf,
                        d_psf_wx,
                        cam.out_channels,
                        subpx_w,
                        cur_subpx_h,
                        core_w_subpx,
                        halo_subpx,
                        camera_in->psf_radius_x_subpx,
                        cam.background_value,
                        d_subpx_tmp
                    );
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::psf_convolve_y_downsample_kernel<T>),
                        pgrid,
                        pblock,
                        0,
                        stream,
                        d_subpx_tmp,
                        d_psf_wy,
                        cam.out_channels,
                        cam.pixels_num_x,
                        cam.pixels_num_y,
                        y_start,
                        cur_core_h,
                        sub_samp,
                        cur_subpx_h,
                        halo_subpx,
                        camera_in->psf_radius_y_subpx,
                        cam.background_value,
                        state->d_image
                    );
                } else {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(riley_gpu::psf_convolve_2d_downsample_kernel<T>),
                        pgrid,
                        pblock,
                        0,
                        stream,
                        d_subpx_buf,
                        d_psf_w2d,
                        cam.out_channels,
                        cam.pixels_num_x,
                        cam.pixels_num_y,
                        y_start,
                        cur_core_h,
                        sub_samp,
                        subpx_w,
                        cur_subpx_h,
                        halo_subpx,
                        camera_in->psf_radius_x_subpx,
                        camera_in->psf_radius_y_subpx,
                        cam.background_value,
                        state->d_image
                    );
                }
                if (do_timing) {
                    (void)hipDeviceSynchronize();
                    timing_out->psf_ns += now_ns() - tp0;
                }
            }
        }
    }

    const double t_dl_start = do_timing ? now_ns() : 0.0;
    hipError_t err = hipGetLastError();
    if (err == hipSuccess) {
        if (use_events && camera_in->psf_mode == RILEY_HIP_PSF_NONE) {
            err = hipMemcpyAsync(
                image_out,
                state->d_image,
                img_count * sizeof(T),
                hipMemcpyDeviceToHost,
                stream
            );
            if (err == hipSuccess) {
                err = hipEventRecord(state->ev_dl_end, stream);
            }
            if (err == hipSuccess) {
                err = hipEventSynchronize(state->ev_dl_end);
            }
            if (err == hipSuccess &&
                use_optimistic_sr &&
                cam.solver_mode != RILEY_HIP_SOLVER_SINGLEROOT &&
                *state->h_has_multiroot != 0u)
            {
                state->seen_multiroot = true;
                cleanup_psf();
                return run_scene_raster_frame(
                    state, camera_in, active_mesh_indices, meshes_in,
                    active_meshes_num, image_out, timing_out
                );
            }
            // Rare overflow retry for optimistic scatter in no-PSF path.
            if (err == hipSuccess && !skip_binning &&
                *state->h_total_refs > state->tile_refs_cap)
            {
                const uint32_t needed_refs = *state->h_total_refs;
                const size_t new_cap =
                    static_cast<size_t>(needed_refs) + needed_refs / 4u + 1024u;
                if (state->d_tile_refs) (void)hipFree(state->d_tile_refs);
                state->d_tile_refs = nullptr;
                state->tile_refs_cap = 0;
                if (hipMalloc(&state->d_tile_refs,
                              new_cap * sizeof(riley_gpu::TileElemRef)) != hipSuccess)
                {
                    cleanup_psf();
                    return RILEY_HIP_ERR_OOM;
                }
                state->tile_refs_cap = new_cap;
                err = hipMemcpyAsync(
                    state->d_tile_cursors,
                    state->d_tile_offsets,
                    total_tiles * sizeof(uint32_t),
                    hipMemcpyDeviceToDevice,
                    stream
                );
                if (err == hipSuccess) {
                    launch_scatter_all();
                    (void)hipEventRecord(state->ev_rast_start, stream);
                    launch_raster_no_psf(static_cast<uint32_t>(state->tile_refs_cap));
                    (void)hipEventRecord(state->ev_rast_end, stream);
                    err = hipMemcpyAsync(
                        image_out,
                        state->d_image,
                        img_count * sizeof(T),
                        hipMemcpyDeviceToHost,
                        stream
                    );
                }
                if (err == hipSuccess) {
                    err = hipEventRecord(state->ev_dl_end, stream);
                }
                if (err == hipSuccess) {
                    err = hipEventSynchronize(state->ev_dl_end);
                }
            }
            if (err == hipSuccess) {
                float geom_ms = 0.0f;
                float bin_ms = 0.0f;
                float rast_ms = 0.0f;
                float dl_ms = 0.0f;
                (void)hipEventElapsedTime(&geom_ms, state->ev_geom_start, state->ev_geom_end);
                (void)hipEventElapsedTime(&bin_ms, state->ev_geom_end, state->ev_rast_start);
                (void)hipEventElapsedTime(&rast_ms, state->ev_rast_start, state->ev_rast_end);
                (void)hipEventElapsedTime(&dl_ms, state->ev_rast_end, state->ev_dl_end);
                timing_out->geom_ns = static_cast<double>(geom_ms) * 1.0e6;
                timing_out->binning_ns = static_cast<double>(bin_ms) * 1.0e6;
                timing_out->raster_ns = static_cast<double>(rast_ms) * 1.0e6;
                timing_out->download_ns = static_cast<double>(dl_ms) * 1.0e6;
            }
        } else {
            err = hipMemcpyAsync(
                image_out,
                state->d_image,
                img_count * sizeof(T),
                hipMemcpyDeviceToHost,
                stream
            );
            if (err == hipSuccess) {
                err = hipStreamSynchronize(stream);
            }
            if (err == hipSuccess &&
                use_optimistic_sr &&
                cam.solver_mode != RILEY_HIP_SOLVER_SINGLEROOT &&
                *state->h_has_multiroot != 0u)
            {
                state->seen_multiroot = true;
                cleanup_psf();
                return run_scene_raster_frame(
                    state, camera_in, active_mesh_indices, meshes_in,
                    active_meshes_num, image_out, timing_out
                );
            }
            if (err == hipSuccess &&
                camera_in->psf_mode == RILEY_HIP_PSF_NONE &&
                !skip_binning &&
                *state->h_total_refs > state->tile_refs_cap)
            {
                const uint32_t needed_refs = *state->h_total_refs;
                const size_t new_cap =
                    static_cast<size_t>(needed_refs) + needed_refs / 4u + 1024u;
                if (state->d_tile_refs) (void)hipFree(state->d_tile_refs);
                state->d_tile_refs = nullptr;
                state->tile_refs_cap = 0;
                if (hipMalloc(&state->d_tile_refs,
                              new_cap * sizeof(riley_gpu::TileElemRef)) != hipSuccess)
                {
                    cleanup_psf();
                    return RILEY_HIP_ERR_OOM;
                }
                state->tile_refs_cap = new_cap;
                err = hipMemcpyAsync(
                    state->d_tile_cursors,
                    state->d_tile_offsets,
                    total_tiles * sizeof(uint32_t),
                    hipMemcpyDeviceToDevice,
                    stream
                );
                if (err == hipSuccess) {
                    launch_scatter_all();
                    launch_raster_no_psf(static_cast<uint32_t>(state->tile_refs_cap));
                    err = hipMemcpyAsync(
                        image_out,
                        state->d_image,
                        img_count * sizeof(T),
                        hipMemcpyDeviceToHost,
                        stream
                    );
                }
                if (err == hipSuccess) {
                    err = hipStreamSynchronize(stream);
                }
            }
            if (do_timing) {
                if (use_events) {
                    float geom_ms = 0.0f;
                    (void)hipEventElapsedTime(&geom_ms, state->ev_geom_start, state->ev_geom_end);
                    timing_out->geom_ns = static_cast<double>(geom_ms) * 1.0e6;
                }
                timing_out->download_ns = now_ns() - t_dl_start;
            }
        }
    }

    cleanup_psf();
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

#if !defined(RILEY_HIP_PRECISION_F64) || RILEY_HIP_PRECISION_F64 == 1
int riley_hip_scene_create_f64(
    const RileyHipMeshF64 *meshes,
    size_t meshes_num,
    RileyHipSceneHandle **out_handle,
    double *setup_h2d_ns_out
) {
    PersistentSceneState<double> *state = nullptr;
    const int st = create_persistent_scene<double, RileyHipMeshF64>(
        meshes, meshes_num, &state, setup_h2d_ns_out
    );
    if (st == RILEY_HIP_OK) {
        *out_handle = reinterpret_cast<RileyHipSceneHandle *>(state);
    }
    return st;
}

int riley_hip_scene_raster_frame_f64(
    RileyHipSceneHandle *handle,
    const RileyHipCameraF64 *camera,
    const uint32_t *active_mesh_indices,
    const RileyHipMeshF64 *meshes,
    size_t active_meshes_num,
    double *image_out,
    RileyHipFrameTiming *timing_out
) {
    return run_scene_raster_frame<double, RileyHipCameraF64, RileyHipMeshF64>(
        reinterpret_cast<PersistentSceneState<double> *>(handle),
        camera,
        active_mesh_indices,
        meshes,
        active_meshes_num,
        image_out,
        timing_out
    );
}

void riley_hip_scene_destroy_f64(RileyHipSceneHandle *handle) {
    if (handle != nullptr) {
        auto *state = reinterpret_cast<PersistentSceneState<double> *>(handle);
        state->release();
        std::free(state);
    }
}

int riley_hip_raster_frame_f64(
    const RileyHipCameraF64 *camera,
    const RileyHipMeshF64 *meshes,
    size_t meshes_num,
    double *image_out
) {
    RileyHipSceneHandle *handle = nullptr;
    const int st = riley_hip_scene_create_f64(meshes, meshes_num, &handle, nullptr);
    if (st != RILEY_HIP_OK) {
        return st;
    }
    const int rc = riley_hip_scene_raster_frame_f64(
        handle, camera, nullptr, meshes, meshes_num, image_out, nullptr
    );
    riley_hip_scene_destroy_f64(handle);
    return rc;
}
#endif

#if !defined(RILEY_HIP_PRECISION_F64) || RILEY_HIP_PRECISION_F64 == 0
int riley_hip_scene_create_f32(
    const RileyHipMeshF32 *meshes,
    size_t meshes_num,
    RileyHipSceneHandle **out_handle,
    double *setup_h2d_ns_out
) {
    PersistentSceneState<float> *state = nullptr;
    const int st = create_persistent_scene<float, RileyHipMeshF32>(
        meshes, meshes_num, &state, setup_h2d_ns_out
    );
    if (st == RILEY_HIP_OK) {
        *out_handle = reinterpret_cast<RileyHipSceneHandle *>(state);
    }
    return st;
}

int riley_hip_scene_raster_frame_f32(
    RileyHipSceneHandle *handle,
    const RileyHipCameraF32 *camera,
    const uint32_t *active_mesh_indices,
    const RileyHipMeshF32 *meshes,
    size_t active_meshes_num,
    float *image_out,
    RileyHipFrameTiming *timing_out
) {
    return run_scene_raster_frame<float, RileyHipCameraF32, RileyHipMeshF32>(
        reinterpret_cast<PersistentSceneState<float> *>(handle),
        camera,
        active_mesh_indices,
        meshes,
        active_meshes_num,
        image_out,
        timing_out
    );
}

void riley_hip_scene_destroy_f32(RileyHipSceneHandle *handle) {
    if (handle != nullptr) {
        auto *state = reinterpret_cast<PersistentSceneState<float> *>(handle);
        state->release();
        std::free(state);
    }
}

int riley_hip_raster_frame_f32(
    const RileyHipCameraF32 *camera,
    const RileyHipMeshF32 *meshes,
    size_t meshes_num,
    float *image_out
) {
    RileyHipSceneHandle *handle = nullptr;
    const int st = riley_hip_scene_create_f32(meshes, meshes_num, &handle, nullptr);
    if (st != RILEY_HIP_OK) {
        return st;
    }
    const int rc = riley_hip_scene_raster_frame_f32(
        handle, camera, nullptr, meshes, meshes_num, image_out, nullptr
    );
    riley_hip_scene_destroy_f32(handle);
    return rc;
}
#endif

} // extern "C"
