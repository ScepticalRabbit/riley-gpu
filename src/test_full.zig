// --------------------------------------------------------------------------------------
// Riley GPU: Full Feature Parity Test Suite
//
// Compares against CPU Riley's full gold directory (configurable via -Dfull-gold-dir,
// defaulting to ../riley-raster/gold).
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const dist_psf = @import("tests/test_full_dist_psf.zig");
const shaderpipe = @import("tests/test_full_shaderpipe.zig");
const texture_shader = @import("tests/test_full_texture_shader.zig");
const speckles_extras = @import("tests/test_full_speckles_extras.zig");

test "full dist_psf: distortion x PSF x SSAA vs CPU Riley gold" {
    try dist_psf.run(std.testing.allocator, std.testing.io);
}

test "full shaderpipe: multi-stage pipes, resolvers & expression VM vs CPU Riley gold" {
    try shaderpipe.run(std.testing.allocator, std.testing.io);
}

test "full texture & shader: all 8 samplers (direct+LUT), all 9 builtins & UV layouts vs gold" {
    try texture_shader.run(std.testing.allocator, std.testing.io);
}

test "full speckles, subtess, tiling & IO: GPU parity checks" {
    try speckles_extras.run(std.testing.allocator, std.testing.io);
}
