// --------------------------------------------------------------------------------------
// Riley GPU: A HIP GPU Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------

pub const Precision = enum {
    f32,
    f64,
};

pub const NewtonSolverMode = enum {
    fast,
    robust,
};

pub const TolTuning = enum {
    accurate,
    fast,
};

pub const Options = struct {
    precision: Precision = .f64,
    newton_solver: NewtonSolverMode = .fast,
    tol_tuning: TolTuning = .accurate,
};
