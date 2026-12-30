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
const testsuites = @import("dev_support/testsuites.zig");
const dist_psf = @import("tests/test_full_dist_psf.zig");
const shaderpipe = @import("tests/test_full_shaderpipe.zig");
const texture_shader = @import("tests/test_full_texture_shader.zig");
const speckles_extras = @import("tests/test_full_speckles_extras.zig");

test "full test suite" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    testsuites.beginSuiteRun();

    try testsuites.printStatus(io, "\nRunning GPU full test suite.\n\n", .{});
    try testsuites.runSuite("dist_psf", allocator, io, dist_psf.run);
    try testsuites.runSuite("shaderpipe", allocator, io, shaderpipe.run);
    try testsuites.runSuite("texture_shader", allocator, io, texture_shader.run);
    try testsuites.runSuite("speckles_extras", allocator, io, speckles_extras.run);

    const end = std.Io.Clock.Timestamp.now(io, .awake);
    const elapsed_s = testsuites.durationToSeconds(start, end);
    try testsuites.printStatus(
        io,
        "\nGPU full test suite complete. Took {d:.3} seconds.\n\n",
        .{elapsed_s},
    );
    try testsuites.finishSuiteRun(io);
}
