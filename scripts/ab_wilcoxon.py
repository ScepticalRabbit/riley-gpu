#!/usr/bin/env python3
"""Wilcoxon signed-rank A/B comparison for Riley GPU benchmark runs."""

import argparse
import csv
import math
from pathlib import Path
from scipy import stats


def load_runs(bench_dir: Path) -> dict[str, dict[str, list[float]]]:
    """Load per-run CSVs (bench_run*.csv) grouped by case and metric."""
    run_files = sorted(
        bench_dir.glob("bench_run*.csv"),
        key=lambda p: int(p.stem.replace("bench_run", "")),
    )
    if not run_files:
        raise FileNotFoundError(f"No bench_run*.csv files in {bench_dir}")

    data: dict[str, dict[str, list[float]]] = {}
    for run_path in run_files:
        with run_path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                case = row["Case"]
                if case not in data:
                    data[case] = {}
                for key, val in row.items():
                    if key in ("Case", "Element", "Shader", "Interpolator"):
                        continue
                    try:
                        fval = float(val)
                    except ValueError:
                        continue
                    data[case].setdefault(key, []).append(fval)
    return data


def median(vals: list[float]) -> float:
    """Compute exact median of a non-empty list."""
    svals = sorted(vals)
    n = len(svals)
    mid = n // 2
    if n % 2 == 1:
        return svals[mid]
    return 0.5 * (svals[mid - 1] + svals[mid])


def sig_stars(pval: float) -> str:
    """Return significance marker for a p-value."""
    if math.isnan(pval):
        return "na"
    if pval < 0.001:
        return "***"
    if pval < 0.01:
        return "**"
    if pval < 0.05:
        return "*"
    return "ns"


def wilcoxon_test(
    a_vals: list[float], b_vals: list[float]
) -> tuple[float, float]:
    """Run two-sided Wilcoxon signed-rank test on paired samples."""
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    if all(d == 0.0 for d in diffs):
        return 0.0, 1.0
    res = stats.wilcoxon(
        a_vals, b_vals, zero_method="wilcox", alternative="two-sided"
    )
    return float(res.statistic), float(res.pvalue)


def compare_suite(
    title: str,
    dir_a: Path,
    dir_b: Path,
    metrics: list[str],
) -> None:
    """Compare two benchmark suite directories and print Markdown tables."""
    runs_a = load_runs(dir_a)
    runs_b = load_runs(dir_b)
    cases = [c for c in runs_a if c in runs_b]

    for metric in metrics:
        print(f"\n### {title} — `{metric}`\n")
        print(
            "| Case | A med (ms) | B med (ms) | Delta (ms) | "
            "% Chg | A/B | p-val | Sig |"
        )
        print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")

        ratios: list[float] = []
        n_faster_sig = 0
        n_slower_sig = 0
        for case in cases:
            a_vals = runs_a[case][metric]
            b_vals = runs_b[case][metric]
            n_pair = min(len(a_vals), len(b_vals))
            a_pair = a_vals[:n_pair]
            b_pair = b_vals[:n_pair]

            med_a = median(a_pair)
            med_b = median(b_pair)
            delta = med_b - med_a
            pct = (delta / med_a * 100.0) if med_a > 0.0 else 0.0
            ratio = (med_a / med_b) if med_b > 0.0 else 1.0
            ratios.append(ratio)

            _, pval = wilcoxon_test(a_pair, b_pair)
            sig = sig_stars(pval)
            if pval < 0.05:
                if delta < 0.0:
                    n_faster_sig += 1
                elif delta > 0.0:
                    n_slower_sig += 1

            print(
                f"| `{case}` | {med_a:.3f} | {med_b:.3f} | "
                f"{delta:+.3f} | {pct:+.2f}% | {ratio:.3f}x | "
                f"{pval:.4g} | {sig} |"
            )

        gmean = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        print(
            f"\nSummary ({len(cases)} cases): gmean A/B = **{gmean:.3f}x**, "
            f"sig faster (p<0.05) = **{n_faster_sig}**, "
            f"sig slower (p<0.05) = **{n_slower_sig}**."
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Wilcoxon signed-rank A/B test for Riley GPU benchmarks."
    )
    parser.add_argument(
        "--dir-a",
        type=Path,
        required=True,
        help="Baseline directory (contains gpu_bench1_fullraster, gpu_bench2_geom).",
    )
    parser.add_argument(
        "--dir-b",
        type=Path,
        required=True,
        help="Candidate directory (contains gpu_bench1_fullraster, gpu_bench2_geom).",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["E2E Time [ms]", "Raster Time [ms]", "Geom Time [ms]"],
        help="Metric columns to compare.",
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=None,
        help="Subdirectory names to compare (default: auto-discover).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    if args.suites:
        suites = args.suites
    else:
        default_order = [
            "gpu_bench1_fullraster",
            "gpu_bench2_geom_1e2",
            "gpu_bench2_geom_1e3",
            "gpu_bench2_geom_1e4",
            "gpu_bench2_geom_1e5",
            "gpu_bench2_geom",
        ]
        suites = [
            name for name in default_order
            if (args.dir_a / name).is_dir() and (args.dir_b / name).is_dir()
        ]
    for sub in suites:
        title = sub.removeprefix("gpu_")
        compare_suite(
            title,
            args.dir_a / sub,
            args.dir_b / sub,
            args.metrics,
        )


if __name__ == "__main__":
    main()
