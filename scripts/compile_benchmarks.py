#!/usr/bin/env python3
# --------------------------------------------------------------------------------------
# Riley GPU: A HIP GPU Rasteriser for DIC UQ
#
# Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
# Licensed under the MIT License (see LICENSE file for details)
#
# Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
# --------------------------------------------------------------------------------------
"""Compile GPU benchmarks; defaults to the standard catalog and paper suite."""
import argparse
import pathlib
import shlex
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from bench_common import native_exe, repo_root
from benchmark_catalog import (
    BENCHMARKS,
    CYLINDER_TESS_BENCHMARKS,
    binary_name,
    build_command,
)
from paper_run_common import PAPER_BENCH_BINARIES, riley_version


ROOT = repo_root()
COMPILE_BENCHMARKS = (*BENCHMARKS, *CYLINDER_TESS_BENCHMARKS)
PAPER_BENCH = "paper_bench"


def compile_paper_bench(
    bin_dir: pathlib.Path,
    precision: str,
    optimize: str,
    gpu_arch: str | None,
    rocm_path: str | None,
    dry_run: bool,
) -> None:
    names = list(dict.fromkeys(
        name for cases in PAPER_BENCH_BINARIES.values() for name in cases
    ))
    targets = [f"install-bench-{name.replace('_', '-')}" for name in names]

    def build_cmd(prefix: pathlib.Path) -> list[str]:
        command = [
            "zig", "build", *targets, "--prefix", str(prefix),
            f"-Dprecision={precision}", f"-Doptimize={optimize}",
        ]
        if gpu_arch:
            command.append(f"-Dgpu-arch={gpu_arch}")
        if rocm_path:
            command.append(f"-Drocm-path={rocm_path}")
        return command

    if dry_run:
        print(shlex.join(build_cmd(bin_dir / ".paper_bench_build")), flush=True)
        return

    version = riley_version()
    bin_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bin_dir) as staging:
        prefix = pathlib.Path(staging)
        command = build_cmd(prefix)
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        for name in names:
            source = native_exe(
                prefix / "bin" / binary_name(name, precision=precision)
            )
            source.replace(bin_dir / source.name)
        metadata = prefix / "paper-bench-version.txt"
        metadata.write_text(version + "\n")
        metadata.replace(bin_dir / metadata.name)


def main() -> int:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "benchmarks",
        nargs="*",
        help=(
            f"Benchmark names, including {PAPER_BENCH}; "
            "omit to build the standard catalog and paper suite"
        ),
    )
    parser.add_argument("--precision", choices=("f64", "f32"), default="f64")
    parser.add_argument("--gpu-arch", help="AMD GPU offload arch (e.g. gfx1103)")
    parser.add_argument("--rocm-path", help="ROCm installation directory")
    parser.add_argument(
        "--jobs",
        type=int,
        default=2,
        help="Concurrent benchmark builds (default: 2)",
    )
    parser.add_argument(
        "--bin-dir",
        type=pathlib.Path,
        default=ROOT / "bin",
        help="Output directory for benchmark binaries",
    )
    parser.add_argument(
        "--optimize",
        choices=("Debug", "ReleaseSafe", "ReleaseFast", "ReleaseSmall"),
        default="ReleaseFast",
        help="Zig build mode",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    names = args.benchmarks or (*COMPILE_BENCHMARKS, PAPER_BENCH)
    bin_dir = args.bin_dir.resolve()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    for name in names:
        if name not in (*COMPILE_BENCHMARKS, PAPER_BENCH):
            parser.error(f"Unknown benchmark: {name}")

    if PAPER_BENCH in names:
        compile_paper_bench(
            bin_dir,
            args.precision,
            args.optimize,
            args.gpu_arch,
            args.rocm_path,
            args.dry_run,
        )

    def compile_one(name: str) -> None:
        command = build_command(
            name,
            precision=args.precision,
            gpu_arch=args.gpu_arch,
            rocm_path=args.rocm_path,
        )
        opt_idx = command.index("-Doptimize=ReleaseFast")
        command[opt_idx] = f"-Doptimize={args.optimize}"
        if bin_dir != ROOT / "bin":
            command.extend(("--prefix-exe-dir", str(bin_dir)))
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, check=True)

    standard_names = dict.fromkeys(
        name for name in names if name in COMPILE_BENCHMARKS
    )
    if PAPER_BENCH in names:
        for cases in PAPER_BENCH_BINARIES.values():
            for name in cases:
                standard_names.pop(name, None)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(compile_one, standard_names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
