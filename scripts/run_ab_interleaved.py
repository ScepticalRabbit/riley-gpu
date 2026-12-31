#!/usr/bin/env python3
"""Run interleaved AB/BA paired benchmarks and Wilcoxon signed-rank analysis."""

import argparse
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

def _geom_suite(size: str) -> tuple[str, str, list[str]]:
    return (
        "bench_geom_f32",
        f"gpu_bench2_geom_{size}",
        [
            "--runs", "1",
            "--total-threads", "1",
            "--save-strategy", "memory",
            "--hull-mode", "on_no_fallback",
            "--sub-sample", "1",
            "--shader-subset", "paper",
            "--data-suffix", f"geom_{size}",
        ],
    )


SUITES = {
    "fullraster": (
        "bench_fullraster_f32",
        "gpu_bench1_fullraster",
        [
            "--runs", "1",
            "--total-threads", "1",
            "--save-strategy", "memory",
            "--hull-mode", "on_no_fallback",
            "--sub-sample", "1",
            "--shader-subset", "paper",
        ],
    ),
    "geom": _geom_suite("1e5"),
    "geom_1e2": _geom_suite("1e2"),
    "geom_1e3": _geom_suite("1e3"),
    "geom_1e4": _geom_suite("1e4"),
    "geom_1e5": _geom_suite("1e5"),
}


def run_once(exe: Path, base_args: list[str], tmp_dir: Path) -> Path:
    """Run a benchmark binary once and return path to bench_run0.csv."""
    cmd = [str(exe), "--out-dir", str(tmp_dir), *base_args]
    subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    csv_path = tmp_dir / "bench_run0.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing expected output {csv_path}")
    return csv_path


def run_suite_interleaved(
    suite_name: str,
    bin_a: Path,
    bin_b: Path,
    out_a: Path,
    out_b: Path,
    pairs: int,
    seed: int,
) -> None:
    """Warm both binaries, then run randomized AB/BA paired blocks."""
    exe_name, sub_dir, base_args = SUITES[suite_name]
    exe_a = bin_a / exe_name
    exe_b = bin_b / exe_name
    if not exe_a.is_file() or not exe_b.is_file():
        raise FileNotFoundError(f"Missing binaries: {exe_a} or {exe_b}")

    dest_a = out_a / sub_dir
    dest_b = out_b / sub_dir
    dest_a.mkdir(parents=True, exist_ok=True)
    dest_b.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    print(f"Warming up {suite_name} (A and B)...", flush=True)
    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_path = Path(tmp_root)
        run_once(exe_a, base_args, tmp_path / "warm_a")
        run_once(exe_b, base_args, tmp_path / "warm_b")

        for ii in range(pairs):
            order = [("A", exe_a, dest_a), ("B", exe_b, dest_b)]
            if rng.random() < 0.5:
                order.reverse()
            tags = "".join(item[0] for item in order)
            print(
                f"  [{suite_name}] pair {ii + 1:2d}/{pairs} ({tags})",
                flush=True,
            )
            for tag, exe, dest in order:
                run_dir = tmp_path / f"p{ii}_{tag}"
                csv_src = run_once(exe, base_args, run_dir)
                shutil.copy2(csv_src, dest / f"bench_run{ii}.csv")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Interleaved AB/BA benchmark runner for Riley GPU."
    )
    parser.add_argument(
        "--bin-a", type=Path, required=True, help="Baseline bin dir."
    )
    parser.add_argument(
        "--bin-b", type=Path, required=True, help="Candidate bin dir."
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="Output root for A and B."
    )
    parser.add_argument(
        "--pairs", type=int, default=15, help="Number of paired AB/BA blocks."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="RNG seed for AB/BA order."
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["fullraster", "geom_1e2", "geom_1e3", "geom_1e4", "geom_1e5"],
        choices=list(SUITES.keys()),
        help="Suites to run.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["E2E Time [ms]", "Raster Time [ms]"],
        help="Metrics to pass to ab_wilcoxon.py.",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    out_a = args.out_dir / "A"
    out_b = args.out_dir / "B"
    if out_a.exists():
        shutil.rmtree(out_a)
    if out_b.exists():
        shutil.rmtree(out_b)

    for idx, suite_name in enumerate(args.suites):
        run_suite_interleaved(
            suite_name,
            args.bin_a,
            args.bin_b,
            out_a,
            out_b,
            args.pairs,
            args.seed + idx,
        )

    wilcoxon_script = Path(__file__).with_name("ab_wilcoxon.py")
    cmd = [
        sys.executable,
        str(wilcoxon_script),
        "--dir-a", str(out_a),
        "--dir-b", str(out_b),
        "--metrics", *args.metrics,
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
