// --------------------------------------------------------------------------------------
// Riley GPU: Test Runner Wrapper (Matching Riley)
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const default_runner = @import("default_test_runner");

pub const build_options = @import("build_options");
pub const main = default_runner.main;
pub const std_options = default_runner.std_options;
pub const fuzz = default_runner.fuzz;
