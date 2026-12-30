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

    const cpu_riley_dir = b.option(
        []const u8,
        "cpu-riley-dir",
        "Path to CPU Riley checkout for demo parity checks (default: ../riley-raster)",
    ) orelse "../riley-raster";

    const opts = b.addOptions();
    opts.addOption(buildoptions.Options, "values", .{
        .precision = precision_opt,
        .newton_solver = newton_solver_opt,
        .tol_tuning = tol_tuning_opt,
    });
    opts.addOption([]const u8, "full_gold_dir", full_gold_dir);
    opts.addOption([]const u8, "cpu_riley_dir", cpu_riley_dir);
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
    const newton_robust_def: []const u8 = if (newton_solver_opt == .robust)
        "-DRILEY_HIP_NEWTON_ROBUST=1"
    else
        "-DRILEY_HIP_NEWTON_ROBUST=0";
    const tol_fast_def: []const u8 = if (tol_tuning_opt == .fast)
        "-DRILEY_HIP_TOL_FAST=1"
    else
        "-DRILEY_HIP_TOL_FAST=0";

    compile_hip.addArgs(&.{
        b.fmt("--offload-arch={s}", .{gpu_arch}),
        b.fmt("-I{s}", .{rocm_inc}),
        "-Isrc/rileygpu/hip",
        newton_robust_def,
        tol_fast_def,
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
            .step_name = "demo00-quickstart",
            .description = "Run quickstart demo on HIP GPU",
            .source_path = "src/demo00_quickstart.zig",
        },
        .{
            .step_name = "demo00b-procedural-quickstart",
            .description = "Run procedural speckle quickstart demo on HIP GPU",
            .source_path = "src/demo00b_procedural_quickstart.zig",
        },
        .{
            .step_name = "demo00-quickstart-gpu",
            .description = "Run the quickstart HIP GPU rasterisation demo",
            .source_path = "src/demo00_quickstart_gpu.zig",
        },
        .{
            .step_name = "demo01-sphere",
            .description = "Run sphere demo on HIP GPU",
            .source_path = "src/demo01_sphere.zig",
        },
        .{
            .step_name = "demo01b-procedural-sphere",
            .description = "Run procedural speckle sphere demo on HIP GPU",
            .source_path = "src/demo01b_procedural_sphere.zig",
        },
        .{
            .step_name = "demo01-nodal-elem-gpu",
            .description = "Run nodal and element shader HIP GPU demo across all element types",
            .source_path = "src/demo01_nodal_elem_gpu.zig",
        },
        .{
            .step_name = "demo02a-rabbits-mono",
            .description = "Run mono rabbits demo on HIP GPU",
            .source_path = "src/demo02a_rabbits_mono.zig",
        },
        .{
            .step_name = "demo02b-rabbits-rgb",
            .description = "Run RGB rabbits demo on HIP GPU",
            .source_path = "src/demo02b_rabbits_rgb.zig",
        },
        .{
            .step_name = "demo02c-rabbits-fields",
            .description = "Run multifield rabbits demo on HIP GPU",
            .source_path = "src/demo02c_rabbits_fields.zig",
        },
        .{
            .step_name = "demo02d-rabbit-procedural",
            .description = "Run procedural rabbit demo on HIP GPU",
            .source_path = "src/demo02d_rabbit_procedural.zig",
        },
        .{
            .step_name = "demo03-dicuq",
            .description = "Run stereo DIC UQ demo on HIP GPU",
            .source_path = "src/demo03_dicuq.zig",
        },
        .{
            .step_name = "demo04-stereocal",
            .description = "Run stereo calibration plate demo on HIP GPU",
            .source_path = "src/demo04_stereocal.zig",
        },
        .{
            .step_name = "demo05-cameramodels",
            .description = "Run camera distortion models demo on HIP GPU",
            .source_path = "src/demo05_cameramodels.zig",
        },
        .{
            .step_name = "demo06-featurezoo",
            .description = "Run 6-mesh feature zoo demo on HIP GPU",
            .source_path = "src/demo06_featurezoo.zig",
        },
        .{
            .step_name = "demo07-shaderpipe-quickstart",
            .description = "Run shader pipe quickstart demo on HIP GPU",
            .source_path = "src/demo07_shaderpipe_quickstart.zig",
        },
        .{
            .step_name = "demo08-shaderpipe-gallery",
            .description = "Run shader pipe gallery demo on HIP GPU",
            .source_path = "src/demo08_shaderpipe_gallery.zig",
        },
        .{
            .step_name = "demo09-diciruq",
            .description = "Run IR + DIC UQ demo on HIP GPU",
            .source_path = "src/demo09_diciruq.zig",
        },
        .{
            .step_name = "demo10-sphere-lit",
            .description = "Run lit sphere demo on HIP GPU",
            .source_path = "src/demo10_sphere_lit.zig",
        },
        .{
            .step_name = "run-all-demos",
            .description = "Run all 16 Riley demos on HIP GPU",
            .source_path = "src/run_all_demos.zig",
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
        .{
            .step_name = "test-demos",
            .description = "Run all migrated demos and verify parity against CPU Riley outputs",
            .source_path = "src/test_demos.zig",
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
        test_mod.addImport("default_test_runner", b.createModule(.{
            .root_source_file = std.Build.LazyPath.zig_lib.path(b, "compiler/test_runner.zig"),
            .target = target,
            .optimize = optimize,
        }));
        const test_exe = b.addTest(.{
            .name = entry.step_name,
            .root_module = test_mod,
            .test_runner = .{
                .path = b.path("src/dev_support/testrunner.zig"),
                .mode = .simple,
            },
        });
        const run_test = b.addRunArtifact(test_exe);
        run_test.stdio = .inherit;
        run_test.has_side_effects = true;
        const step = b.step(entry.step_name, entry.description);
        step.dependOn(&run_test.step);
    }

    const docs_obj = b.addObject(.{
        .name = "rileygpu-docs",
        .root_module = rileygpu_mod,
    });
    const install_docs = b.addInstallDirectory(.{
        .source_dir = docs_obj.getEmittedDocs(),
        .install_dir = .prefix,
        .install_subdir = "docs",
    });
    const docs_step = b.step("docs", "Generate Zig autodoc for rileygpu");
    docs_step.dependOn(&install_docs.step);
}
