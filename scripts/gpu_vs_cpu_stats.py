#!/usr/bin/env python3
"""Generate GPU vs CPU benchmark comparison CSVs and summary tables."""

import argparse
import csv
from pathlib import Path


def load_median_csv(csv_path: Path) -> dict[str, dict[str, str]]:
    """Load a bench_stats_median.csv file keyed by Case name."""
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        return {row["Case"]: row for row in csv.DictReader(handle)}


def write_csv(
    out_path: Path,
    fieldnames: list[str],
    rows: list[dict[str, object]],
) -> None:
    """Write comparison rows to a CSV file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_fullraster_rows(
    gpu_map: dict[str, dict[str, str]],
    cpu_map: dict[str, dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build incl-H2D and excl-H2D comparison rows for bench1_fullraster."""
    incl_rows: list[dict[str, object]] = []
    excl_rows: list[dict[str, object]] = []

    for case_name, gpu_row in gpu_map.items():
        if case_name not in cpu_map:
            continue
        cpu_row = cpu_map[case_name]
        gpu_e2e = float(gpu_row["E2E Time [ms]"])
        gpu_tp = float(gpu_row["E2E TP [MPx/s]"])
        gpu_excl_init = float(gpu_row["E2E Excl Init H2D [ms]"])
        gpu_excl_init_tp = float(gpu_row["E2E Excl Init H2D TP [MPx/s]"])
        setup_h2d = float(gpu_row["GPU Setup H2D [ms]"])
        frame_h2d = float(gpu_row["GPU Frame H2D [ms]"])
        total_px = float(gpu_row["Total Px"])
        gpu_excl_all = max(gpu_e2e - setup_h2d - frame_h2d, 1e-9)
        gpu_excl_all_tp = (total_px / 1e6) / (gpu_excl_all / 1e3)
        cpu_e2e = float(cpu_row["E2E Time [ms]"])
        cpu_tp = float(cpu_row["E2E TP [MPx/s]"])

        incl_rows.append(
            {
                "Case": case_name,
                "GPU E2E [ms]": f"{gpu_e2e:.3f}",
                "GPU E2E TP [MPx/s]": f"{gpu_tp:.2f}",
                "CPU E2E [ms]": f"{cpu_e2e:.3f}",
                "CPU E2E TP [MPx/s]": f"{cpu_tp:.2f}",
                "Speedup vs CPU": f"{cpu_e2e / gpu_e2e:.2f}",
            }
        )
        excl_rows.append(
            {
                "Case": case_name,
                "GPU Excl Init H2D [ms]": f"{gpu_excl_init:.3f}",
                "GPU Excl Init H2D TP [MPx/s]": f"{gpu_excl_init_tp:.2f}",
                "GPU Excl All H2D [ms]": f"{gpu_excl_all:.3f}",
                "GPU Excl All H2D TP [MPx/s]": f"{gpu_excl_all_tp:.2f}",
                "CPU E2E [ms]": f"{cpu_e2e:.3f}",
                "Speedup vs CPU (Excl Init H2D)": (
                    f"{cpu_e2e / gpu_excl_init:.2f}"
                ),
                "Speedup vs CPU (Excl All H2D)": (
                    f"{cpu_e2e / gpu_excl_all:.2f}"
                ),
            }
        )

    return incl_rows, excl_rows


def build_geom_rows(
    gpu_map: dict[str, dict[str, str]],
    cpu_map: dict[str, dict[str, str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build incl-H2D and excl-H2D comparison rows for bench2_geom."""
    incl_rows: list[dict[str, object]] = []
    excl_rows: list[dict[str, object]] = []

    for case_name, gpu_row in gpu_map.items():
        if case_name not in cpu_map:
            continue
        cpu_row = cpu_map[case_name]
        elems = float(gpu_row["Total Elems"])
        total_px = float(gpu_row["Total Px"])
        gpu_e2e = float(gpu_row["E2E Time [ms]"])
        gpu_tp = float(gpu_row["E2E TP [MPx/s]"])
        gpu_gtp = float(gpu_row["E2E Geom TP [MElem/s]"])
        gpu_excl_init = float(gpu_row["E2E Excl Init H2D [ms]"])
        gpu_excl_init_tp = float(gpu_row["E2E Excl Init H2D TP [MPx/s]"])
        gpu_excl_init_gtp = float(
            gpu_row["E2E Geom Excl Init H2D TP [MElem/s]"]
        )
        setup_h2d = float(gpu_row["GPU Setup H2D [ms]"])
        frame_h2d = float(gpu_row["GPU Frame H2D [ms]"])
        gpu_excl_all = max(gpu_e2e - setup_h2d - frame_h2d, 1e-9)
        gpu_excl_all_tp = (total_px / 1e6) / (gpu_excl_all / 1e3)
        gpu_excl_all_gtp = (elems / 1e6) / (gpu_excl_all / 1e3)
        cpu_e2e = float(cpu_row["E2E Time [ms]"])
        cpu_tp = float(cpu_row["E2E TP [MPx/s]"])
        cpu_gtp = (elems / 1e6) / (cpu_e2e / 1e3)

        incl_rows.append(
            {
                "Case": case_name,
                "GPU E2E [ms]": f"{gpu_e2e:.3f}",
                "GPU E2E TP [MPx/s]": f"{gpu_tp:.2f}",
                "GPU Geom TP [MElem/s]": f"{gpu_gtp:.2f}",
                "CPU E2E [ms]": f"{cpu_e2e:.3f}",
                "CPU E2E TP [MPx/s]": f"{cpu_tp:.2f}",
                "CPU Geom TP [MElem/s]": f"{cpu_gtp:.2f}",
                "Speedup vs CPU": f"{cpu_e2e / gpu_e2e:.2f}",
            }
        )
        excl_rows.append(
            {
                "Case": case_name,
                "GPU Excl Init H2D [ms]": f"{gpu_excl_init:.3f}",
                "GPU Excl Init H2D TP [MPx/s]": f"{gpu_excl_init_tp:.2f}",
                "GPU Excl Init Geom TP [MElem/s]": (
                    f"{gpu_excl_init_gtp:.2f}"
                ),
                "GPU Excl All H2D [ms]": f"{gpu_excl_all:.3f}",
                "GPU Excl All H2D TP [MPx/s]": f"{gpu_excl_all_tp:.2f}",
                "GPU Excl All Geom TP [MElem/s]": (
                    f"{gpu_excl_all_gtp:.2f}"
                ),
                "CPU E2E [ms]": f"{cpu_e2e:.3f}",
                "Speedup vs CPU (Excl Init H2D)": (
                    f"{cpu_e2e / gpu_excl_init:.2f}"
                ),
                "Speedup vs CPU (Excl All H2D)": (
                    f"{cpu_e2e / gpu_excl_all:.2f}"
                ),
            }
        )

    return incl_rows, excl_rows


def print_markdown_table(
    title: str,
    headers: list[str],
    rows: list[dict[str, object]],
) -> None:
    """Print rows as a GitHub-flavored Markdown table."""
    print(f"\n### {title}\n")
    print("| " + " | ".join(headers) + " |")
    align = [":---"] + ["---:"] * (len(headers) - 1)
    print("| " + " | ".join(align) + " |")
    for row in rows:
        vals = [str(row[col]) for col in headers]
        print("| " + " | ".join(vals) + " |")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare GPU benchmark medians against CPU Riley medians and "
            "write comparison CSVs."
        )
    )
    parser.add_argument(
        "--gpu-dir",
        type=Path,
        default=Path("out/perf_opt_t1_f32"),
        help="Directory containing gpu_bench1_fullraster and gpu_bench2_geom.",
    )
    parser.add_argument(
        "--cpu-dir",
        type=Path,
        default=Path("../riley-raster/out/gpu_compare"),
        help="Directory containing CPU comparison benchmark subdirectories.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("out/gpu_vs_cpu"),
        help="Output directory for comparison CSV files.",
    )
    parser.add_argument(
        "--precision",
        default="f32",
        help="Precision tag (default: f32).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=8,
        help="CPU thread count suffix in cpu-dir (default: 8).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point."""
    args = parse_args()
    prec = args.precision
    threads = args.cpu_threads

    gpu_fr = load_median_csv(
        args.gpu_dir / "gpu_bench1_fullraster" / "bench_stats_median.csv"
    )
    cpu_fr = load_median_csv(
        args.cpu_dir
        / f"bench1_fullraster_{prec}_{threads}t"
        / "bench_stats_median.csv"
    )
    gpu_geom = load_median_csv(
        args.gpu_dir / "gpu_bench2_geom" / "bench_stats_median.csv"
    )
    cpu_geom = load_median_csv(
        args.cpu_dir
        / f"bench2_geom_{prec}_{threads}t"
        / "bench_stats_median.csv"
    )

    fr_incl, fr_excl = build_fullraster_rows(gpu_fr, cpu_fr)
    geom_incl, geom_excl = build_geom_rows(gpu_geom, cpu_geom)

    fr_incl_cols = list(fr_incl[0].keys())
    fr_excl_cols = list(fr_excl[0].keys())
    geom_incl_cols = list(geom_incl[0].keys())
    geom_excl_cols = list(geom_excl[0].keys())

    tag = f"{prec}_vs_cpu{threads}t"
    write_csv(
        args.out_dir / f"bench1_fullraster_{tag}_incl_h2d.csv",
        fr_incl_cols,
        fr_incl,
    )
    write_csv(
        args.out_dir / f"bench1_fullraster_{tag}_excl_h2d.csv",
        fr_excl_cols,
        fr_excl,
    )
    write_csv(
        args.out_dir / f"bench2_geom_{tag}_incl_h2d.csv",
        geom_incl_cols,
        geom_incl,
    )
    write_csv(
        args.out_dir / f"bench2_geom_{tag}_excl_h2d.csv",
        geom_excl_cols,
        geom_excl,
    )

    print_markdown_table(
        f"Table 1a: bench1_fullraster ({prec}) vs CPU {threads}T (Incl. H2D)",
        fr_incl_cols,
        fr_incl,
    )
    print_markdown_table(
        f"Table 1b: bench2_geom ({prec}) vs CPU {threads}T (Incl. H2D)",
        geom_incl_cols,
        geom_incl,
    )
    print_markdown_table(
        f"Table 2a: bench1_fullraster ({prec}) vs CPU {threads}T (Excl. H2D)",
        fr_excl_cols,
        fr_excl,
    )
    print_markdown_table(
        f"Table 2b: bench2_geom ({prec}) vs CPU {threads}T (Excl. H2D)",
        geom_excl_cols,
        geom_excl,
    )
    print(f"\nWrote 4 CSVs to {args.out_dir}/")


if __name__ == "__main__":
    main()
