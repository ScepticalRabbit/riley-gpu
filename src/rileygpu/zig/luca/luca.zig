// --------------------------------------------------------------------------------------
// Riley GPU: Isolated Luca Namespace
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher)
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
pub const lagomath = @import("../lagomath/lagomath.zig");

pub const rotation = @import("rotation.zig");
pub const cameramodels = @import("cameramodels.zig");
pub const fieldtypes = @import("fieldtypes.zig");
pub const imageops = @import("imageops.zig");
pub const imageio = @import("imageio.zig");
pub const shaderfunc = @import("shaderfunc.zig");
pub const shadertypes = @import("shadertypes.zig");
pub const meshtypes = @import("meshtypes.zig");
pub const cameratypes = @import("cameratypes.zig");
pub const shapefun = @import("shapefun.zig");
pub const sceneops = @import("sceneops.zig");
pub const cameraframeops = @import("cameraframeops.zig");
pub const csvio = @import("csvio.zig");
pub const meshio = @import("meshio.zig");
pub const uvio = @import("uvio.zig");
pub const texturetypes = @import("texturetypes.zig");
pub const normals = @import("normals.zig");

// --------------------------------------------------------------------------------------
// Re-Exported Public Types
// --------------------------------------------------------------------------------------

pub const Rotation = rotation.Rotation;
pub const Field = fieldtypes.Field;
pub const ScaleStrategy = imageops.ScaleStrategy;
pub const ImageFormat = imageio.ImageFormat;
pub const ImageSaveOpts = imageio.ImageSaveOpts;
pub const FuncCoordMode = shaderfunc.FuncCoordMode;
pub const FuncShaderBuiltin = shaderfunc.FuncShaderBuiltin;
pub const FuncShaderParams = shaderfunc.FuncShaderParams;
pub const ScaleOver = shadertypes.ScaleOver;
pub const RenderFormat = shadertypes.RenderFormat;
pub const RenderRole = shadertypes.RenderRole;
pub const NodalInput = shadertypes.NodalInput;
pub const ElemInput = shadertypes.ElemInput;
pub const FuncInput = shadertypes.FuncInput;
pub const FuncChannel = shadertypes.FuncChannel;
pub const FuncMultiInput = shadertypes.FuncMultiInput;
pub const ShaderMonoInput = shadertypes.ShaderMonoInput;
pub const MeshShaderSetInput = shadertypes.MeshShaderSetInput;
pub const MeshType = meshtypes.MeshType;
pub const Coords = meshtypes.Coords;
pub const Connect = meshtypes.Connect;
pub const MeshInput = meshtypes.MeshInput;
pub const CameraCoordSys = cameratypes.CameraCoordSys;
pub const SubPixelCenterMap = cameratypes.SubPixelCenterMap;
pub const DistortParams = cameramodels.DistortParams;
pub const DistortModel = cameramodels.DistortModel;
pub const BrownConParams = cameramodels.BrownConParams;
pub const BrownConExtParams = cameramodels.BrownConExtParams;
pub const PolyMap = cameramodels.PolyMap;
pub const PolyMode = cameramodels.PolyMode;
pub const BrownConPoly = cameramodels.BrownConPoly;
pub const BrownConExtPolyParams = cameramodels.BrownConExtPolyParams;
pub const FOVScaling = cameratypes.FOVScaling;
pub const CameraInput = cameratypes.CameraInput;
pub const CameraPrepared = cameratypes.CameraPrepared;
pub const Bounds3D = sceneops.Bounds3D;
pub const UVMap = uvio.UVMap;
pub const TexSamp = texturetypes.TexSamp;
pub const TexSampMode = texturetypes.TexSampMode;
pub const TexSampConfig = texturetypes.TexSampConfig;
pub const TexDataFix = texturetypes.TexDataFix;
pub const TexInput = shadertypes.TexInput;
pub const NormalType = normals.NormalType;
