// --------------------------------------------------------------------------------------
// Riley GPU: Analytic Verification Test Suite
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const visibility = @import("tests/test_verif_visibility.zig");
const elements = @import("tests/test_verif_elements.zig");
const material = @import("tests/test_verif_material.zig");

test "verif E: visibility, depth ordering, and winding" {
    try visibility.run(std.testing.allocator, std.testing.io);
}

test "verif core: all 5 element types and constant/nodal/elem shaders" {
    try elements.run(std.testing.allocator, std.testing.io);
}

test "verif A1/C1: perspective-tilted analytic nodal reprojection" {
    try material.run(std.testing.allocator, std.testing.io);
}
