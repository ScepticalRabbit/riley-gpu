# --------------------------------------------------------------------------------------
# Riley GPU: A HIP GPU Rasteriser for DIC UQ
#
# Copyright (c) 2025-2026 scepticalrabbit (Lloyd Fletcher) and James Panayis
# Licensed under the MIT License (see LICENSE file for details)
#
# Authors: scepticalrabbit (Lloyd Fletcher), James Panayis
# --------------------------------------------------------------------------------------
"""Canonical native GPU benchmark targets, installed names and experiment adapters."""

BENCHMARKS = (
    "dicuq",
    "dicrep",
    "fullraster",
    "tiltraster",
    "geom",
    "sphere2000",
    "sphere2000zoom",
    "dist_psf",
    "multiroot_raster",
    "multiroot_meshes",
    "buffer_psf",
)
CYLINDER_TESS_BENCHMARKS = (
    "cylinder_tess_acc",
    "cylinder_tess_rend",
)
STUDIES = {
    "dicuq": "study_dicuq.py",
    "dist_psf": "study_dist_psf.py",
    "multiroot_raster": "study_multiroot_raster.py",
    "multiroot_meshes": "bench_multiroot_meshes.py",
    "buffer_psf": "study_buffer_psf.py",
    "tiltraster": "study_tiltraster.py",
}
EXPERIMENTS = {
    name: {
        "hulls": (
            ("--hull-mode", "on_convex_fallback"),
            ("--hull-mode", "on_no_fallback"),
        )
    }
    for name in BENCHMARKS
    if name not in ("multiroot_raster", "multiroot_meshes", "buffer_psf", "dist_psf")
}
EXPERIMENTS["geom"]["geomsweep"] = tuple(
    ("--data-suffix", f"geom_{size}", "--shader-subset", "paper")
    for size in ("1e2", "1e3", "1e4", "1e5")
)
EXPERIMENTS["multiroot_raster"] = {
    "scene_sizes": tuple(
        ("--elements-per-type", str(elements // 4), "--scene", scene)
        for elements in (96, 960, 9600)
        for scene in ("one_root", "multi_root")
    ),
    "solver": tuple(
        ("--mode", mode)
        for mode in ("singleroot", "multiroot_fast", "multiroot_robust")
    ),
    "shaders": tuple(
        ("--shader", shader)
        for shader in ("checker", "nodal", "texture", "pipe")
    ),
}
EXPERIMENTS["multiroot_meshes"] = {
    "spheres": tuple(
        (
            "--scene", scene,
            "--element-type", element,
            "--mode", mode,
            "--multi-root-edge-mode", "pre_calc",
        )
        for scene in ("sphere200", "sphere2000")
        for element in ("tri6", "quad8", "quad9")
        for mode in ("singleroot", "multiroot_fast", "multiroot_robust")
    ),
}
EXPERIMENTS["buffer_psf"] = {
    "buffers": tuple(
        ("--buffer-mode", mode)
        for mode in ("tile_local", "global_subpx_full", "global_subpx_stripe")
    ),
}
EXPERIMENTS["dist_psf"] = {
    "distortion": tuple(
        ("--distort", mode)
        for mode in ("none", "brown_pincushion", "brown_ext_pincushion")
    ),
}


def binary_name(
    name: str,
    precision: str = "f64",
    simd: str = "on",
    lanes: int | None = None,
) -> str:
    del simd, lanes
    return f"bench_{name}_{precision}"


def build_command(
    name: str,
    precision: str = "f64",
    gpu_arch: str | None = None,
    rocm_path: str | None = None,
) -> list[str]:
    command = [
        "zig", "build", "install-bench-" + name.replace("_", "-"),
        "--prefix", ".", "-Doptimize=ReleaseFast",
        f"-Dprecision={precision}",
    ]
    if gpu_arch:
        command.append(f"-Dgpu-arch={gpu_arch}")
    if rocm_path:
        command.append(f"-Drocm-path={rocm_path}")
    return command
