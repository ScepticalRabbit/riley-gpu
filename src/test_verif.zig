// --------------------------------------------------------------------------------------
// Riley GPU: Analytic Verification Test Suite
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const testsuites = @import("dev_support/testsuites.zig");
const visibility = @import("tests/test_verif_visibility.zig");
const elements = @import("tests/test_verif_elements.zig");
const material = @import("tests/test_verif_material.zig");
const fold_gate = @import("tests/test_verif_fold_gate.zig");
const distort_oracle = @import("tests/test_verif_distortion_oracle.zig");

test "verification test suite" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    testsuites.beginSuiteRun();

    try testsuites.printStatus(io, "\nRunning GPU verification test suite.\n\n", .{});
    try testsuites.runCase("visibility", allocator, io, visibility.run);
    try testsuites.runCase("elements", allocator, io, elements.run);
    try testsuites.runCase("material", allocator, io, material.run);
    try testsuites.runCase("fold_gate", allocator, io, fold_gate.run);
    try testsuites.runCase("distortion_oracle", allocator, io, distort_oracle.run);

    const end = std.Io.Clock.Timestamp.now(io, .awake);
    const elapsed_s = testsuites.durationToSeconds(start, end);
    try testsuites.printStatus(
        io,
        "\nGPU verification test suite complete. Took {d:.3} seconds.\n\n",
        .{elapsed_s},
    );
    try testsuites.finishSuiteRun(io);
}
