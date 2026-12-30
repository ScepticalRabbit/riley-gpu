// --------------------------------------------------------------------------------------
// Riley GPU: A HIP GPU Rasteriser for DIC UQ
//
// Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
// Licensed under the MIT License (see LICENSE file for details)
// --------------------------------------------------------------------------------------
const std = @import("std");
const buildoptions = @import("src/rileygpu/zig/buildoptions.zig");

const RunEntry = struct {
    step_name: []const u8,
    description: []const u8,
    source_path: []const u8,
};

const TestEntry = struct {
    step_name: []const u8,
    description: []const u8,
    source_path: []const u8,
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const defaults: buildoptions.Options = .{};

    const precision_opt = b.option(
        buildoptions.Precision,
        "precision",
        "Floating point precision: f64 or f32",
    ) orelse defaults.precision;

    const newton_solver_opt = b.option(
        buildoptions.NewtonSolverMode,
        "newton-solver",
        "Newton solver mode: fast or robust",
    ) orelse defaults.newton_solver;

    const tol_tuning_opt = b.option(
        buildoptions.TolTuning,
        "tol-tuning",
        "Newton convergence tolerances: accurate or fast",
    ) orelse defaults.tol_tuning;

    const rocm_path = b.option(
        []const u8,
        "rocm-path",
        "ROCm installation directory",
    ) orelse "/opt/rocm";

    const gpu_arch = b.option(
        []const u8,
        "gpu-arch",
        "AMD GPU offload architecture",
    ) orelse "gfx1103";

    const full_gold_dir = b.option(
        []const u8,
        "full-gold-dir",
        "Path to CPU Riley full gold directory (default: ../riley-raster/gold)",
    ) orelse "../riley-raster/gold";

    const opts = b.addOptions();
    opts.addOption(buildoptions.Options, "values", .{
        .precision = precision_opt,
        .newton_solver = newton_solver_opt,
        .tol_tuning = tol_tuning_opt,
    });
    opts.addOption([]const u8, "full_gold_dir", full_gold_dir);
    const build_options_mod = opts.createModule();

    const luca_dep = b.dependency("luca", .{
        .target = target,
        .optimize = optimize,
        .precision = precision_opt,
        .@"tol-tuning" = tol_tuning_opt,
    });
    const luca_mod = luca_dep.module("luca");
    build_options_mod.addImport("luca", luca_mod);

    // Compile HIP GPU object with hipcc (matching felix-dic integration).
    const rocm_lib = b.fmt("{s}/lib", .{rocm_path});
    const rocm_inc = b.fmt("{s}/include", .{rocm_path});
    const hipcc = b.fmt("{s}/bin/hipcc", .{rocm_path});

    const compile_hip = b.addSystemCommand(&.{
        hipcc,
        "-c",
        "-O2",
        "-std=c++17",
        "-x",
        "hip",
        "-MMD",
        "-MF",
    });
    _ = compile_hip.addDepFileOutputArg("riley_hip.d");
    compile_hip.addArgs(&.{
        b.fmt("--offload-arch={s}", .{gpu_arch}),
        b.fmt("-I{s}", .{rocm_inc}),
        "-Isrc/rileygpu/hip",
    });
    compile_hip.addFileArg(b.path("src/rileygpu/hip/riley_hip.hip"));
    compile_hip.addArg("-o");
    const hip_object = compile_hip.addOutputFileArg("riley_hip.o");

    const translated_hip_h = b.addTranslateC(.{
        .root_source_file = b.path("src/rileygpu/hip/riley_hip.h"),
        .target = target,
        .optimize = optimize,
    });
    const hip_c_mod = translated_hip_h.createModule();

    const rileygpu_mod = b.addModule("rileygpu", .{
        .root_source_file = b.path("src/rileygpu/zig/rileygpu.zig"),
        .target = target,
        .optimize = optimize,
    });
    rileygpu_mod.addImport("build_options", build_options_mod);
    rileygpu_mod.addImport("luca", luca_mod);
    rileygpu_mod.addImport("riley_hip_c", hip_c_mod);
    rileygpu_mod.addObjectFile(hip_object);
    rileygpu_mod.addLibraryPath(.{ .cwd_relative = rocm_lib });
    rileygpu_mod.addRPath(.{ .cwd_relative = rocm_lib });
    rileygpu_mod.linkSystemLibrary("amdhip64", .{ .use_pkg_config = .no });
    rileygpu_mod.link_libc = true;
    rileygpu_mod.link_libcpp = true;

    const demos = [_]RunEntry{
        .{
            .step_name = "demo00-quickstart-gpu",
            .description = "Run the quickstart HIP GPU rasterisation demo",
            .source_path = "src/demo00_quickstart_gpu.zig",
        },
        .{
            .step_name = "demo01-nodal-elem-gpu",
            .description = "Run nodal and element shader HIP GPU demo across all element types",
            .source_path = "src/demo01_nodal_elem_gpu.zig",
        },
    };

    for (demos) |entry| {
        const exe_mod = b.createModule(.{
            .root_source_file = b.path(entry.source_path),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "build_options", .module = build_options_mod },
                .{ .name = "luca", .module = luca_mod },
                .{ .name = "rileygpu", .module = rileygpu_mod },
            },
        });
        const exe = b.addExecutable(.{
            .name = entry.step_name,
            .root_module = exe_mod,
        });
        const run_cmd = b.addRunArtifact(exe);
        const step = b.step(entry.step_name, entry.description);
        step.dependOn(&run_cmd.step);
    }

    const tests = [_]TestEntry{
        .{
            .step_name = "test-verif",
            .description = "Run the GPU analytic verification suite",
            .source_path = "src/test_verif.zig",
        },
        .{
            .step_name = "test-basic",
            .description = "Run the GPU basic regression suite",
            .source_path = "src/test_basic.zig",
        },
        .{
            .step_name = "test-verif-basic",
            .description = "Run both verification and basic GPU test suites",
            .source_path = "src/test_verif_basic.zig",
        },
        .{
            .step_name = "test-full",
            .description = "Run the full GPU parity suite against CPU Riley full gold",
            .source_path = "src/test_full.zig",
        },
    };

    for (tests) |entry| {
        const test_mod = b.createModule(.{
            .root_source_file = b.path(entry.source_path),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "build_options", .module = build_options_mod },
                .{ .name = "luca", .module = luca_mod },
                .{ .name = "rileygpu", .module = rileygpu_mod },
            },
        });
        const test_exe = b.addTest(.{
            .root_module = test_mod,
        });
        const run_test = b.addRunArtifact(test_exe);
        const step = b.step(entry.step_name, entry.description);
        step.dependOn(&run_test.step);
    }
}
