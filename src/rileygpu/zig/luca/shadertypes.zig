// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Shader Types
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildconfig = @import("../buildconfig.zig");
const lagomath = @import("../lagomath/lagomath.zig");
const fieldtypes = @import("fieldtypes.zig");
const imageops = @import("imageops.zig");
const shaderfunc = @import("shaderfunc.zig");
const texturetypes = @import("texturetypes.zig");
const F = buildconfig.F;

// --------------------------------------------------------------------------------------
// Public Types
// --------------------------------------------------------------------------------------

pub const ScaleOver = enum {
    within_frames,
    over_frames,
};

pub const RenderFormat = union(enum) {
    mono,
    rgb,
    ir,
    multifield: u8,

    pub fn channels(self: @This()) u8 {
        return switch (self) {
            .mono, .ir => 1,
            .rgb => 3,
            .multifield => |count| count,
        };
    }
};

pub const RenderRole = std.meta.Tag(RenderFormat);

pub const NodalInput = struct {
    field: fieldtypes.Field,
    output_gain: F = 1.0,
    output_offset: F = 0.0,
    scaling: imageops.ScaleStrategy = .none,
    scale_over: ScaleOver = .over_frames,
};

pub const ElemInput = struct {
    field: fieldtypes.Field,
    output_gain: F = 1.0,
    output_offset: F = 0.0,
    scaling: imageops.ScaleStrategy = .none,
    scale_over: ScaleOver = .over_frames,
};

pub fn TexInput(comptime Texture: type) type {
    return struct {
        uvs: lagomath.NDArray(F),
        tex: Texture,
        samp_cfg: texturetypes.TexSampConfig = .{
            .sample = .cubic_catmull_rom,
            .mode = .direct,
        },
        output_gain: F = 1.0,
        output_offset: F = 0.0,
        scaling: imageops.ScaleStrategy = .none,
    };
}

pub const FuncInput = struct {
    uvs: ?lagomath.NDArray(F) = null,
    coord_mode: shaderfunc.FuncCoordMode = .para,
    builtin: shaderfunc.FuncShaderBuiltin,
    params: shaderfunc.FuncShaderParams = .{},
    output_gain: F = 1.0,
    output_offset: F = 0.0,
    scaling: imageops.ScaleStrategy = .none,
};

pub const FuncChannel = struct {
    builtin: shaderfunc.FuncShaderBuiltin,
    params: shaderfunc.FuncShaderParams = .{},
    scaling: imageops.ScaleStrategy = .none,
    output_gain: F = 1.0,
    output_offset: F = 0.0,
};

pub const FuncMultiInput = struct {
    coord_mode: shaderfunc.FuncCoordMode = .para,
    channels: []const FuncChannel,
};

pub const ShaderMonoInput = union(enum) {
    nodal: NodalInput,
    elem: ElemInput,
    func: FuncInput,
    tex_u8: TexInput(texturetypes.TexDataFix(u8, 1)),
    tex_u16: TexInput(texturetypes.TexDataFix(u16, 1)),
    tex_f: TexInput(texturetypes.TexDataFix(F, 1)),
};

pub const MeshShaderSetInput = struct {
    mono_direct: ?ShaderMonoInput = null,
    ir_direct: ?ShaderMonoInput = null,
    rgb_nodal: ?NodalInput = null,
    rgb_elem: ?ElemInput = null,
    rgb_tex_u8: ?TexInput(texturetypes.TexDataFix(u8, 3)) = null,
    rgb_func: ?FuncInput = null,
    multifield_nodal: ?NodalInput = null,
};
