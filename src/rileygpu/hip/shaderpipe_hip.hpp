// --------------------------------------------------------------------------------------
// Riley GPU: Multi-Stage Shader Pipe Device Evaluator (HIP)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
#ifndef RILEY_SHADERPIPE_HIP_HPP
#define RILEY_SHADERPIPE_HIP_HPP

#include <hip/hip_runtime.h>
#include <math.h>
#include "riley_hip.h"
#include "lagomath_hip.hpp"

namespace riley_gpu {

template <typename T>
struct ShaderSourceDevice {
    uint32_t shader_kind;
    uint32_t coord_mode;
    uint32_t shader_channels;
    uint32_t uv_mode;
    uint32_t tex_rows;
    uint32_t tex_cols;
    uint32_t tex_chans;
    uint32_t tex_samp;
    uint32_t tex_dtype;
    const T *shader_field;
    const T *uv_coords;
    const void *tex_data;
    T shader_const_val;
    T shader_linear_coeffs[3];
    T shader_extra_params[18];
    T shader_coord_scale[2];
    T shader_coord_offset[2];
    T shader_scale_mul;
    T shader_scale_add;
    T shader_output_gain;
    T shader_output_offset;
};

template <typename T>
struct PipeStageDevice {
    uint32_t stage_kind;
    uint32_t src_reg_kind;
    uint32_t src_reg_idx;
    uint32_t src2_reg_kind;
    uint32_t src2_reg_idx;
    uint32_t alpha_reg_kind;
    uint32_t alpha_reg_idx;
    uint32_t dst_reg_kind;
    uint32_t dst_reg_idx;
    uint32_t source_idx;
    uint32_t lut_idx;
    uint32_t flags;
    T p0;
    T p1;
    T p2;
    T p3;
};

template <typename T>
struct LutDevice {
    T first;
    T step;
    uint32_t len;
    const T *values;
};

template <typename T>
struct ResolverOpDevice {
    uint32_t op_kind;
    uint32_t reg_kind;
    uint32_t reg_idx;
    T p0;
    T p1;
};

template <typename T>
struct ShaderPipeDevice {
    uint32_t stages_num;
    uint32_t sources_num;
    uint32_t luts_num;
    uint32_t constants_num;
    uint32_t resolver_kind;
    uint32_t res_regs_num;
    uint32_t res_aux_reg_kind;
    uint32_t res_aux_reg_idx;
    uint32_t res_lut_idx;
    uint32_t expr_ops_num;
    uint32_t expr_consts_num;
    uint32_t res_reg_kinds[RILEY_HIP_PIPE_MAX_REGS];
    uint32_t res_reg_idxs[RILEY_HIP_PIPE_MAX_REGS];
    T res_weights[RILEY_HIP_PIPE_MAX_REGS];
    T res_p0;
    T res_p1;
    const PipeStageDevice<T> *stages;
    const ShaderSourceDevice<T> *sources;
    const LutDevice<T> *luts;
    const T *constants;
    const ResolverOpDevice<T> *expr_ops;
    const T *expr_consts;
};

template <typename T>
struct PipeRegFile {
    T channel[RILEY_HIP_PIPE_MAX_REGS];
    T field[RILEY_HIP_PIPE_MAX_REGS];
    T parameter[RILEY_HIP_PIPE_MAX_REGS];

    __device__ __forceinline__ T get(
        const uint32_t kind,
        const uint32_t idx,
        const T *constants
    ) const {
        if (kind == RILEY_HIP_REG_CHANNEL) return channel[idx];
        if (kind == RILEY_HIP_REG_FIELD) return field[idx];
        if (kind == RILEY_HIP_REG_PARAMETER) return parameter[idx];
        return (constants != nullptr) ? constants[idx] : static_cast<T>(0.0);
    }

    __device__ __forceinline__ void set(
        const uint32_t kind,
        const uint32_t idx,
        const T val
    ) {
        if (kind == RILEY_HIP_REG_CHANNEL) channel[idx] = val;
        else if (kind == RILEY_HIP_REG_FIELD) field[idx] = val;
        else if (kind == RILEY_HIP_REG_PARAMETER) parameter[idx] = val;
    }
};

template <typename T>
__device__ __forceinline__ T sample_lut_device(const LutDevice<T> &lut, const T val) {
    if (lut.len == 0 || lut.values == nullptr) {
        return static_cast<T>(0.0);
    }
    const uint32_t last = lut.len - 1;
    const T max_idx = static_cast<T>(last);
    T x = (val - lut.first) / lut.step;
    if (x < static_cast<T>(0.0)) x = static_cast<T>(0.0);
    if (x > max_idx) x = max_idx;
    const uint32_t idx = static_cast<uint32_t>(x);
    if (idx >= last) {
        return lut.values[last];
    }
    const T t = x - static_cast<T>(idx);
    return lut.values[idx] + t * (lut.values[idx + 1] - lut.values[idx]);
}

template <typename T>
__device__ __forceinline__ T inverse_monotonic_lut_device(const LutDevice<T> &lut, const T val) {
    if (lut.len == 0 || lut.values == nullptr) {
        return static_cast<T>(0.0);
    }
    if (val <= lut.values[0]) {
        return lut.first;
    }
    const uint32_t last = lut.len - 1;
    if (val >= lut.values[last]) {
        return lut.first + lut.step * static_cast<T>(last);
    }
    uint32_t lo = 0;
    uint32_t hi = last;
    while (lo + 1 < hi) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (lut.values[mid] <= val) lo = mid;
        else hi = mid;
    }
    const T frac = (val - lut.values[lo]) / (lut.values[hi] - lut.values[lo]);
    return lut.first + lut.step * (static_cast<T>(lo) + frac);
}

template <typename T>
__device__ __forceinline__ void eval_resolver_device(
    const ShaderPipeDevice<T> &pipe,
    const PipeRegFile<T> &regs,
    const uint32_t out_channels,
    T out_vals[8]
) {
    constexpr T STEFAN_BOLTZMANN = static_cast<T>(5.670374419e-8);
    constexpr T KELVIN_CELSIUS_OFFSET = static_cast<T>(273.15);

    switch (pipe.resolver_kind) {
        case RILEY_HIP_RESOLVER_IDENTITY: {
            for (uint32_t ii = 0; ii < pipe.res_regs_num && ii < out_channels; ++ii) {
                out_vals[ii] = regs.get(
                    pipe.res_reg_kinds[ii], pipe.res_reg_idxs[ii], pipe.constants
                );
            }
            break;
        }
        case RILEY_HIP_RESOLVER_SUM: {
            for (uint32_t ch = 0; ch < out_channels; ++ch) {
                out_vals[ch] = static_cast<T>(0.0);
            }
            for (uint32_t ii = 0; ii < pipe.res_regs_num; ++ii) {
                out_vals[ii % out_channels] += regs.get(
                    pipe.res_reg_kinds[ii], pipe.res_reg_idxs[ii], pipe.constants
                );
            }
            break;
        }
        case RILEY_HIP_RESOLVER_MODULATE: {
            const T factor = regs.get(
                pipe.res_aux_reg_kind, pipe.res_aux_reg_idx, pipe.constants
            );
            const T ambient = pipe.res_p0;
            const T gain = pipe.res_p1;
            for (uint32_t ii = 0; ii < pipe.res_regs_num && ii < out_channels; ++ii) {
                const T src = regs.get(
                    pipe.res_reg_kinds[ii], pipe.res_reg_idxs[ii], pipe.constants
                );
                out_vals[ii] = (src * factor + ambient) * gain;
            }
            break;
        }
        case RILEY_HIP_RESOLVER_WEIGHTED_SUM: {
            for (uint32_t ch = 0; ch < out_channels; ++ch) {
                out_vals[ch] = static_cast<T>(0.0);
            }
            for (uint32_t ii = 0; ii < pipe.res_regs_num; ++ii) {
                const T src = regs.get(
                    pipe.res_reg_kinds[ii], pipe.res_reg_idxs[ii], pipe.constants
                );
                out_vals[ii % out_channels] += src * pipe.res_weights[ii];
            }
            break;
        }
        case RILEY_HIP_RESOLVER_GREYBODY_BOLOMETRIC: {
            const T temp = regs.get(pipe.res_reg_kinds[0], pipe.res_reg_idxs[0], pipe.constants);
            const T emis = regs.get(pipe.res_aux_reg_kind, pipe.res_aux_reg_idx, pipe.constants);
            const T sq = temp * temp;
            out_vals[0] = emis * STEFAN_BOLTZMANN * sq * sq;
            break;
        }
        case RILEY_HIP_RESOLVER_GREYBODY_BAND: {
            const T temp = regs.get(pipe.res_reg_kinds[0], pipe.res_reg_idxs[0], pipe.constants);
            const T emis = regs.get(pipe.res_aux_reg_kind, pipe.res_aux_reg_idx, pipe.constants);
            const T rad = sample_lut_device<T>(pipe.luts[pipe.res_lut_idx], temp);
            out_vals[0] = emis * rad;
            break;
        }
        case RILEY_HIP_RESOLVER_GREYBODY_BAND_APPARENT_C: {
            const T temp = regs.get(pipe.res_reg_kinds[0], pipe.res_reg_idxs[0], pipe.constants);
            const T emis = regs.get(pipe.res_aux_reg_kind, pipe.res_aux_reg_idx, pipe.constants);
            const T rad = sample_lut_device<T>(pipe.luts[pipe.res_lut_idx], temp);
            const T measured = emis * rad + (static_cast<T>(1.0) - emis) * pipe.res_p0;
            out_vals[0] =
                inverse_monotonic_lut_device<T>(pipe.luts[pipe.res_lut_idx], measured) -
                KELVIN_CELSIUS_OFFSET;
            break;
        }
        case RILEY_HIP_RESOLVER_EXPRESSION: {
            T stack[RILEY_HIP_PIPE_MAX_STACK];
            uint32_t depth = 0;
            for (uint32_t ii = 0; ii < pipe.expr_ops_num; ++ii) {
                const ResolverOpDevice<T> &op = pipe.expr_ops[ii];
                switch (op.op_kind) {
                    case RILEY_HIP_OP_LOAD:
                        if (depth < RILEY_HIP_PIPE_MAX_STACK) {
                            stack[depth++] = (op.reg_kind == RILEY_HIP_REG_CONSTANT)
                                ? pipe.expr_consts[op.reg_idx]
                                : regs.get(op.reg_kind, op.reg_idx, pipe.constants);
                        }
                        break;
                    case RILEY_HIP_OP_ADD:
                        if (depth >= 2u) {
                            --depth;
                            stack[depth - 1] += stack[depth];
                        }
                        break;
                    case RILEY_HIP_OP_SUBTRACT:
                        if (depth >= 2u) {
                            --depth;
                            stack[depth - 1] -= stack[depth];
                        }
                        break;
                    case RILEY_HIP_OP_MULTIPLY:
                        if (depth >= 2u) {
                            --depth;
                            stack[depth - 1] *= stack[depth];
                        }
                        break;
                    case RILEY_HIP_OP_DIVIDE:
                        if (depth >= 2u) {
                            --depth;
                            stack[depth - 1] /= stack[depth];
                        }
                        break;
                    case RILEY_HIP_OP_POWER4:
                        if (depth >= 1u) {
                            const T v = stack[depth - 1];
                            stack[depth - 1] = (v * v) * (v * v);
                        }
                        break;
                    case RILEY_HIP_OP_CLAMP01:
                        if (depth >= 1u) {
                            stack[depth - 1] = lagomath_gpu::min_val(
                                static_cast<T>(1.0),
                                lagomath_gpu::max_val(static_cast<T>(0.0), stack[depth - 1])
                            );
                        }
                        break;
                    case RILEY_HIP_OP_CLAMP:
                        if (depth >= 1u) {
                            stack[depth - 1] = lagomath_gpu::min_val(
                                op.p1,
                                lagomath_gpu::max_val(op.p0, stack[depth - 1])
                            );
                        }
                        break;
                    case RILEY_HIP_OP_LUT:
                        if (depth >= 1u) {
                            stack[depth - 1] = sample_lut_device<T>(
                                pipe.luts[op.reg_idx], stack[depth - 1]
                            );
                        }
                        break;
                    case RILEY_HIP_OP_STORE:
                        if (depth >= 1u && op.reg_idx < out_channels) {
                            out_vals[op.reg_idx] = stack[depth - 1];
                        }
                        depth = 0;
                        break;
                    default:
                        break;
                }
            }
            break;
        }
        default:
            break;
    }
}

} // namespace riley_gpu

#endif // RILEY_SHADERPIPE_HIP_HPP
