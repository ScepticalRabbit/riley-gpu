#!/usr/bin/env python3
# --------------------------------------------------------------------------------------
# Riley GPU: A HIP GPU Rasteriser for DIC UQ
#
# Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
# Licensed under the MIT License (see LICENSE file for details)
#
# Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
# --------------------------------------------------------------------------------------
"""Run the GPU paper benchmark suite (Benchmarks 1-5)."""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

from bench_common import command_path
from benchmark_runner import run_command
from paper_bench_common import combined_case_dir_name
from paper_run_common import (
    GPU_CU_SWEEP,
    PAPER_BENCH_DIRS,
    PAPER_CYLINDER_RUN_DIR,
    ROOT,
    dicuq_dataset,
    new_run,
    paper_bin_dir,
    require_bench_binaries,
    write_version,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate GPU paper benchmark data (Benchmarks 1-5)."
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--precision", choices=("f64", "f32"), default="f64"
    )
    parser.add_argument(
        "--bin-dir", type=pathlib.Path, default=paper_bin_dir()
    )
    parser.add_argument(
        "--runs", type=int, help="Repetitions per case (paper default 25)"
    )
    parser.add_argument(
        "--out-dir", type=pathlib.Path, help="New directory for this run"
    )
    parser.add_argument(
        "--dicuq-data",
        type=pathlib.Path,
        help="Riley CSV dataset for benchmark 4",
    )
    parser.add_argument(
        "--dicuq-runs",
        type=int,
        default=None,
        help="Repetitions per Benchmark 4 case (defaults to --runs)",
    )
    parser.add_argument(
        "--cu-counts",
        type=int,
        nargs="+",
        default=None,
        help="GPU CU counts for Benchmark 4 sweep (default: 2 4 6 8 10 12)",
    )
    args = parser.parse_args()
    runs = args.runs if args.runs is not None else (1 if args.smoke else 25)
    if runs < 1:
        parser.error("--runs must be positive")
    bin_dir = args.bin_dir.resolve()
    binaries = require_bench_binaries(range(1, 6), bin_dir, args.precision)
    version_file = bin_dir / "paper-bench-version.txt"
    version = (
        version_file.read_text().strip() if version_file.is_file() else "unknown"
    )
    try:
        dicuq_data = dicuq_dataset(args.dicuq_data, args.smoke)
    except FileNotFoundError as error:
        parser.error(str(error))

    profile = "smoke" if args.smoke else "paper"
    run = new_run(
        args.out_dir,
        "benchmark",
        args.smoke,
        prefix=ROOT / "out" / f"benchmark_{profile}",
    )
    geom_suffix = "geom_1e2" if args.smoke else "geom_1e5"
    env = dict(
        os.environ,
        RILEY_PAPER_BENCH_ROOT=str(run),
        RILEY_PAPER_GEOM_SUFFIX=geom_suffix,
        RILEY_PAPER_BIN_DIR=str(bin_dir),
    )
    pixels = ["--pixels-x", "64", "--pixels-y", "40"] if args.smoke else []

    # Benchmarks 1-3: fullraster, geom, and sphere2000 (hull ablation only).
    for name in ("fullraster", "geom", "sphere2000"):
        tag = f"bench_{name}"
        hulls = ("on_no_fallback", "off") if name == "sphere2000" else (
            "on_no_fallback",
        )
        for hull in hulls:
            case_name = combined_case_dir_name(tag, "gpu", hull, "memory")
            case = run / PAPER_BENCH_DIRS[tag] / "experiment_1" / case_name
            options = [
                "--total-threads", "1",
                "--save-strategy", "memory",
                "--hull-mode", hull,
                "--sub-sample", "1",
                "--shader-subset", "paper",
                *pixels,
            ]
            if name == "geom":
                options += ["--data-suffix", geom_suffix]
            execute_case(run, case, binaries[name], runs, options, version)

    # Benchmark 4: GPU CU scaling + host threads / disk save overlap.
    dicuq_dir = run / PAPER_BENCH_DIRS["bench_dicuq"]
    image_dir = dicuq_dir / "images"
    dicuq_runs = args.dicuq_runs if args.dicuq_runs is not None else runs
    cu_counts = tuple(args.cu_counts) if args.cu_counts else (
        (2, 12) if args.smoke else GPU_CU_SWEEP
    )
    save_modes = (
        ("memory", False, 1),
        ("disk", False, 1),
        ("disk", True, 2),
    )
    for cu in cu_counts:
        for save_strategy, overlap, host_threads in save_modes:
            if args.smoke and save_strategy == "disk" and cu != cu_counts[-1]:
                continue
            ov_tag = "overlap" if overlap else "sync"
            case_name = (
                f"cu{cu:02d}_th{host_threads}_{save_strategy}_{ov_tag}"
            )
            case_dir = dicuq_dir / "experiment_cu_scaling" / case_name
            options = [
                "--gpu-cu-count", str(cu),
                "--total-threads", str(host_threads),
                "--save-strategy", save_strategy,
                "--disk-save-overlap", "true" if overlap else "false",
                "--sample-mode", "direct",
                "--data-dir", command_path(dicuq_data),
                "--image-out-dir", command_path(image_dir),
                *pixels,
            ]
            execute_case(
                run, case_dir, binaries["dicuq"], dicuq_runs, options, version
            )
    write_version(image_dir, version)

    # Benchmark 5: Cylinder sub-tessellation.
    cylinder_run = run / PAPER_CYLINDER_RUN_DIR
    cylinder_command = [
        sys.executable,
        str(ROOT / "scripts" / "bench_cylinder_tess.py"),
        "--view", "faceon",
        "--out-dir", str(cylinder_run),
        "--bin-dir", str(bin_dir),
        "--reps", str(runs),
    ]
    if args.smoke:
        cylinder_command.append("--smoke")
    print(f"Running {PAPER_CYLINDER_RUN_DIR}", flush=True)
    with (run / f"{PAPER_CYLINDER_RUN_DIR}.log").open("w") as cylinder_log:
        subprocess.run(
            cylinder_command,
            cwd=ROOT,
            env=env,
            stdout=cylinder_log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    write_version(cylinder_run, version)

    print(f"Completed GPU paper benchmark run: {run}")
    return 0


def execute_case(
    run: pathlib.Path,
    case: pathlib.Path,
    binary: pathlib.Path,
    runs: int,
    options: list[str],
    version: str,
) -> None:
    command = [
        str(binary), "--out-dir", command_path(case), "--runs", str(runs),
        *options,
    ]
    print(f"Running {case.relative_to(run)}", flush=True)
    try:
        run_command(command, case, {"binary": binary.name, "runs": runs})
    except subprocess.CalledProcessError:
        print(f"Benchmark failed. See {case / 'stderr.txt'}", file=sys.stderr)
        raise
    write_version(case, version)


if __name__ == "__main__":
    raise SystemExit(main())
