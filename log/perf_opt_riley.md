# Riley GPU — Performance Analysis & Optimisation Roadmap

**Current Status**: **Tier 2 complete** (`f32` Tier 2 results recorded in `out/perf_opt_t2_f32/`; `zig fmt --check .`, `zig build test-verif-basic` and `zig build test-full -Doptimize=ReleaseSafe` passing in both `f32` and `f64`). **Next up: Tier 3 (one-by-one A/B with Wilcoxon signed-rank tests).**

**Tier 3 Protocol**: Focus exclusively on maximizing `bench1_fullraster` and `bench2_geom` performance while maintaining correctness (`zig build test-verif-basic`). Do **not** run `f32` accuracy quantification against `f64` gold for now (user will evaluate accuracy separately later). Implement Tier 3 optimisations one at a time, A/B test each against the current baseline using a Wilcoxon signed-rank test across the 15 benchmark runs, and report results for a keep/revert decision before moving to the next item.

**Current Focus**: `bench1_fullraster` (raster engine throughput) and `bench2_geom` (geometry + dense-mesh raster throughput) on **AMD Ryzen 7 8845HS** + **Radeon 780M** (`gfx1103`, RDNA3 APU, 12 CUs, 2 SIMDs/CU, wave32, 2700 MHz max clock, 32 KB L1 / 2 MB L2, shared system memory).

**Guiding Engineering Discipline** (per [CAVL Performance Oriented Software Guide](file:///home/lloydf/styleguides/guides/performance_oriented_software_guide.md)):
1. **Correctness first**: verify every optimisation against `zig build test-verif-basic` (and numerical parity / accuracy bounds for any approximation or reduced-precision path).
2. **A/B test every change**: measure on `bench1_fullraster` and `bench2_geom`; keep only optimisations with verified gain and justifiable complexity.
3. **Data & memory first**: move fewer bytes, split hot/cold data, avoid per-frame allocations, and check recompute-vs-precompute trade-offs on memory-bound workloads.
4. **Resolve dispatch early without combinatorial bloat**: specialise kernels only where it eliminates spills/branches without exploding compile time or binary size.
5. **Minimal dependencies**: prefer small self-contained HIP kernels (e.g. prefix sum) over external libraries.

---

## 1. Baseline Performance Diagnosis (`f64`, `1600x1000`, `sub_sample = 1`, median of 25 runs)

### 1.1 `bench1_fullraster` — Raster Engine Baseline (1–2 full-frame elements)

| Case | GPU Geom (ms) | GPU Raster (ms) | GPU Frame (ms) | Unaccounted in Frame (ms) | CPU 1T Raster (ms) | CPU 1T Frame (ms) | GPU vs CPU 1T (Frame) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 1.58 | 31.64 | 36.31 | 3.09 | 6.10 | 10.28 | **0.28x (3.5x slower)** |
| `quad4_nodal_grey` | 1.53 | 22.91 | 27.46 | 3.02 | 17.58 | 21.91 | **0.80x (1.3x slower)** |
| `tri6_nodal_grey` | 1.43 | 28.57 | 33.14 | 3.13 | 29.71 | 33.92 | **1.02x** |
| `quad8_nodal_grey` | 1.34 | 26.85 | 31.19 | 3.01 | 28.21 | 32.30 | **1.04x** |
| `quad9_nodal_grey` | 1.52 | 27.86 | 32.40 | 3.02 | 28.99 | 33.16 | **1.02x** |
| `tri3_tex8_catmull_direct` | 3.60 | 38.88 | 64.79 | **22.30** | 23.98 | 28.20 | **0.44x (2.3x slower)** |
| `quad8_tex8_catmull_direct` | 3.47 | 42.01 | 67.40 | **21.93** | 46.97 | 51.12 | **0.76x (1.3x slower)** |
| `quad8_tex8_catmull_lut_lerp` | 3.48 | 46.20 | 71.70 | **22.02** | 57.20 | 61.39 | **0.86x (1.2x slower)** |

### 1.2 `bench2_geom` — Geometry + Dense-Mesh Raster Baseline (~100k elements, `nodal_grey`)

| Case | GPU Geom (ms) | CPU 1T Geom (ms) | Geom Speedup | GPU Raster (ms) | CPU 1T Raster (ms) | GPU Frame (ms) | CPU 1T Frame (ms) | Frame Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 1.46 | 11.79 | **8.06x** | 113.90 | 15.38 | 126.06 | 31.56 | **0.25x (4.0x slower)** |
| `quad4_nodal_grey` | 3.17 | 19.09 | **6.02x** | 107.19 | 52.15 | 126.73 | 75.57 | **0.60x (1.7x slower)** |
| `tri6_nodal_grey` | 7.71 | 27.89 | **3.62x** | 174.44 | 71.41 | 206.05 | 99.70 | **0.48x (2.1x slower)** |
| `quad8_nodal_grey` | 11.00 | 40.02 | **3.64x** | 166.76 | 83.59 | 201.98 | 128.89 | **0.64x (1.6x slower)** |
| `quad9_nodal_grey` | 11.19 | 42.59 | **3.81x** | 175.39 | 89.53 | 210.59 | 135.62 | **0.64x (1.6x slower)** |

### 1.3 Confirmed Bottlenecks (from `llvm-readelf --notes`, `rocminfo`, and Source Audit)

1. **Catastrophic scratch-memory spilling in monolithic uber-kernels**:
   - `raster_tiles_kernel<double>`: **128 VGPRs, 107 SGPRs, 2,032 bytes/lane scratch** (`65 KB`/wave32, `520 KB`/16×16 block).
   - `calc_elem_bounds_kernel<double>`: **128 VGPRs, 107 SGPRs, 1,792 bytes/lane scratch**.
   - `raster_tiles_kernel<float>`: **128 VGPRs, 107 SGPRs, 976 bytes/lane scratch**.
   - No `__launch_bounds__` (`max_flat_workgroup_size = 1024`) forces a 128-VGPR cap while all 6 element types, multi-root solvers, distortion models, texture samplers, and the `ShaderPipe` VM are `__forceinline__`'d into one kernel.
2. **Per-frame CPU `u8 -> f64` texture allocation/conversion & cache-busting H2D re-upload (~22 ms/frame)**:
   - `applyTexDesc()` in `src/rileygpu/zig/rileygpu.zig` allocates a new `[]f64` copy every frame, defeating `ensure_cached_device_upload()` in `riley_hip.hip`.
3. **Host-side binning round-trip & serial large-element atomics**:
   - `count_tile_elems_kernel` / `scatter_tile_elems_kernel` use 1 thread per element (6,300 serial global `atomicAdd`s on 1 thread for a full-screen element in `bench1_fullraster`) plus a D2H → CPU prefix sum → H2D sync stall mid-frame.
4. **Hot/cold data mixing & redundant global gathers in `bench2_geom`**:
   - Every pixel in a 16×16 tile redundantly reads 56-byte `ElemBoundsDevice<double>` (43% unused binning fields!) and 216 bytes of scattered node coords from global memory with no LDS staging.
5. **Host copy/sync overhead & `-O2` compiler flag**:
   - Triple-nested pixel copy into `images_arr`, per-frame `HostBuffer` `calloc`/`free`, `hipDeviceSynchronize()` stalls in `.bench` mode, and `hipcc -O2` instead of `-O3`.
6. **RDNA3 `gfx1103` FP64 hardware ratio (1:32 of FP32)**:
   - Consumer RDNA3 has ~259 GFLOP/s peak FP64 across 12 CUs vs ~8.3 TFLOP/s FP32, so eliminating unnecessary `f64` work (bounds, textures, shading, `sqrt`) and A/B testing `f32` / mixed-precision against accuracy tolerances is high-leverage.

### 1.4 Tier 0 Baseline Pass (`out/perf_opt_baseline_t0`, `f64`, `ReleaseFast`, 15 runs + 1 warmup)

**`bench1_fullraster` (selected paper cases)**

| Case | Setup H2D (ms) | Frame H2D (ms) | GPU Raster (ms) | GPU D2H (ms) | Frame (ms) | E2E (ms) | E2E TP (MPx/s) | E2E Excl Init H2D TP (MPx/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 0.090 | 0.067 | 32.20 | 0.347 | 36.78 | 37.12 | 43.10 | 43.21 |
| `quad4_nodal_grey` | 0.097 | 0.067 | 23.25 | 0.343 | 27.54 | 27.86 | 57.43 | 57.63 |
| `tri6_nodal_grey` | 0.090 | 0.068 | 28.25 | 0.349 | 32.57 | 32.85 | 48.71 | 48.84 |
| `quad8_nodal_grey` | 0.077 | 0.068 | 27.40 | 0.349 | 31.98 | 32.25 | 49.61 | 49.72 |
| `quad9_nodal_grey` | 0.077 | 0.067 | 28.29 | 0.348 | 32.40 | 32.70 | 48.94 | 49.08 |
| `tri3_tex8_catmull_direct` | 0.072 | **4.181** | 38.23 | 0.482 | 63.87 | 66.80 | 23.95 | 23.98 |
| `quad8_tex8_catmull_direct` | 0.072 | **4.150** | 41.76 | 0.461 | 67.13 | 70.23 | 22.78 | 22.81 |
| `quad8_tex8_catmull_lut_lerp` | 0.071 | **4.190** | 46.02 | 0.438 | 71.18 | 74.08 | 21.60 | 21.62 |

**`bench2_geom` (100k elements, `nodal_grey`)**

| Case | Setup H2D (ms) | Frame H2D + Alloc (ms) | GPU Raster (ms) | GPU D2H (ms) | E2E (ms) | E2E TP (MPx/s) | E2E Excl Init H2D TP (MPx/s) | E2E Geom TP (MElem/s) | E2E Geom Excl Init H2D TP (MElem/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 0.277 | 0.096 | 116.44 | 3.703 | 130.40 | 12.27 | 12.30 | 0.770 | 0.771 |
| `quad4_nodal_grey` | 0.361 | **13.249** | 107.87 | 0.356 | 130.01 | 12.31 | 12.34 | 0.768 | 0.770 |
| `tri6_nodal_grey` | 2.526 | **13.223** | 173.94 | 3.661 | 211.64 | 7.56 | 7.65 | 0.474 | 0.480 |
| `quad8_nodal_grey` | 2.909 | **13.463** | 166.20 | 3.657 | 208.48 | 7.67 | 7.78 | 0.479 | 0.486 |
| `quad9_nodal_grey` | 2.939 | **13.430** | 175.75 | 3.650 | 218.13 | 7.34 | 7.42 | 0.458 | 0.463 |

**New discoveries from Tier 0 instrumentation**:
- On `bench1_fullraster` `tex8_grey`, `Frame H2D` is `4.18 ms`, leaving **~17 ms** spent purely on the CPU inside `applyTexDesc` (`u8 -> f64` allocation + conversion) and **~3 ms** in the triple-nested `images_arr` pixel copy.
- On `bench2_geom` high-order elements, `Frame H2D` jumped from `0.10 ms` (`tri3`) to **`13.4 ms`**: `SingleRootHullDevice<double>` is **1,352 bytes/element** (`135 MB` for 100k elements!), so `hipMalloc(&dst.d_sr_hulls, 135 MB)` on frame 0 costs **~13.3 ms** alone.
- Note on `GPU Binning [ms]`: because `ev_geom_end` is now non-stalling, the synchronous `hipMemcpy(D2H)` of `d_tile_counts` waits for `calc_elem_bounds_kernel` to finish, so `GPU Binning` currently includes GPU geom wait time (this disappears once prefix sum moves on-device in Tier 2).

### 1.5 Tier 0 `f32` Baseline: GPU vs CPU 1-Thread SIMD (`out/perf_opt_baseline_t0_f32`, `ReleaseFast`, 15 runs)

**`bench1_fullraster` (`f32`)**

| Case | GPU Raster (ms) | CPU 1T Raster (ms) | Raster Speedup | GPU E2E (ms) | GPU E2E Excl Init H2D TP (MPx/s) | CPU 1T E2E (ms) | E2E Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 8.88 | 3.95 | **0.44x** | 15.18 | 105.97 | 6.11 | **0.40x** |
| `quad4_nodal_grey` | 6.99 | 17.75 | **2.54x** | 13.13 | 122.57 | 19.94 | **1.52x** |
| `tri6_nodal_grey` | 8.35 | 25.12 | **3.01x** | 14.17 | 113.57 | 27.23 | **1.92x** |
| `quad8_nodal_grey` | 9.17 | 27.90 | **3.04x** | 15.31 | 105.03 | 30.02 | **1.96x** |
| `quad9_nodal_grey` | 8.91 | 24.64 | **2.77x** | 15.20 | 105.97 | 26.80 | **1.76x** |
| `tri3_tex8_catmull_direct` | 11.30 | 17.23 | **1.52x** | 29.74 | 53.93 | 19.35 | **0.65x** |
| `quad8_tex8_catmull_direct` | 11.10 | 41.21 | **3.71x** | 29.34 | 54.67 | 43.41 | **1.48x** |
| `quad8_tex8_catmull_lut_lerp` | 12.56 | 51.17 | **4.07x** | 31.47 | 50.97 | 53.37 | **1.70x** |

**`bench2_geom` (`f32`, 100k elements, `nodal_grey`)**

| Case | GPU Geom (ms) | CPU 1T Geom (ms) | Geom Speedup | GPU Raster (ms) | CPU 1T Raster (ms) | Raster Speedup | GPU E2E (ms) | CPU 1T E2E (ms) | E2E Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 0.69 | 9.96 | **14.5x** | 36.59 | 20.82 | **0.57x** | 44.69 | 33.90 | **0.76x** |
| `quad4_nodal_grey` | 1.95 | 12.89 | **6.61x** | 32.24 | 61.78 | **1.92x** | 44.80 | 76.13 | **1.70x** |
| `tri6_nodal_grey` | 4.33 | 23.40 | **5.40x** | 49.97 | 79.67 | **1.59x** | 66.16 | 106.94 | **1.62x** |
| `quad8_nodal_grey` | 5.29 | 29.18 | **5.52x** | 45.43 | 86.72 | **1.91x** | 62.56 | 119.24 | **1.91x** |
| `quad9_nodal_grey` | 5.42 | 30.68 | **5.66x** | 46.44 | 89.10 | **1.92x** | 63.85 | 122.06 | **1.91x** |

---

## 2. Tier 0 — Benchmarking & Transfer Timing Instrumentation (Do First)

Establish clean, non-distorting measurements for `bench1_fullraster` and `bench2_geom` before optimising.

- [x] **Capture initial setup H2D transfer time separately from per-frame transfers**
  - Instrument `riley_hip_scene_create_*` (`d_coords_ref`, `d_connect`, and initial static texture/UV uploads) with explicit `setup_h2d_ns` in `EndToEndTimes` and `RileyHipSceneTiming`.
  - Keep per-frame `frame_h2d_ns` (`upload_ns`) and `frame_d2h_ns` (`download_ns`) distinct from kernel times.
- [x] **Calculate dual throughput metrics (`MPx/s` and `MElem/s`) in benchmark CSVs & summaries**
  - **True End-to-End (incl. initial H2D)**: `E2E Time [ms]`, `E2E TP [MPx/s]`, `E2E Geom TP [MElem/s]` (includes initial setup H2D + per-frame transfers + kernels + D2H).
  - **Excl. Initial H2D (steady-state)**: `E2E Excl Init H2D [ms]`, `E2E Excl Init H2D TP [MPx/s]`, `Geom Excl Init H2D TP [MElem/s]`.
- [x] **Replace mid-frame `hipDeviceSynchronize()` + `clock_gettime()` with `hipEvent_t` GPU timers**
  - Record `hipEventRecord` on `stream` around upload, geom, binning, raster, and download, and read elapsed times once at frame end so `.bench` mode does not inject 3–4 GPU pipeline drains per frame.
- [x] **Populate GPU stage breakdown columns in `bench_fullraster` and `bench_geom` CSVs**
  - Expose `GPU Setup H2D [ms]`, `GPU Frame H2D [ms]`, `GPU Geom [ms]`, `GPU Binning [ms]`, `GPU Raster [ms]`, `GPU D2H [ms]` in `benchstats.zig` / `benchcommon.zig`.
- [x] **Add a warmup run before timed runs in `bench_fullraster` and `bench_geom`**
  - Keep HIP context/JIT warmup out of measured runs and verify MAD/CoV stability.

---

## 3. Tier 1 — Easy-Win No-Brainers (High Impact, Low Effort)

- [x] **Fix per-frame CPU `u8 -> f64` texture allocation/conversion & cache-busting H2D re-upload (~22 ms/frame win on `bench1_fullraster` `tex8_grey`)**
  - Stopped allocating and converting `tex_f` in `applyTexDesc` / `applyTexMultiDesc` and zero-copy contiguous `.elemental` UVs in `packUvCoords` (`src/rileygpu/zig/rileygpu.zig`).
  - Device cache keys off caller's `(host_ptr, bytes, tex_dtype)` with zero per-frame host allocation.
- [x] **Store `u8` / `u16` textures natively on GPU instead of `f64` (8× / 4× less VRAM & cache traffic)**
  - Added `RILEY_HIP_TEX_DTYPE_{FLOAT,U8,U16}` and `const void *tex_data` across `riley_hip.h`, `hip_backend.zig`, `riley_hip.hip`, `shaderpipe_hip.hpp`, `shaderkernels_hip.hpp`, and `textureops_hip.hpp`, casting to `T` inside `fetch_texel_clamped()`.
- [x] **Upgrade `hipcc` from `-O2` to `-O3` and add `__launch_bounds__(256)`**
  - Updated `build.zig` to `-O3`.
  - Added `__launch_bounds__(256)` to `deform_and_transform_nodes_kernel`, `calc_elem_bounds_kernel` (VGPRs 128→252, scratch dropped to `160 B/lane`, `bench2_geom` high-order geom 1.40× faster), `raster_subpx_stripe_kernel`, and `raster_tile_local_subpx_kernel`.
  - **A/B finding on `raster_tiles_kernel`**: `__launch_bounds__(256)` doubled VGPRs (128→256, halving wave occupancy) and regressed `bench2_geom` high-order raster from `40–42 ms` to `62–68 ms`. Kept `raster_tiles_kernel` without `__launch_bounds__(256)` until Tier 2 eliminates its `1,744 B/lane` scratch spill.
- [x] **Eliminate the triple-nested pixel copy in `rileygpu.zig`**
  - `rasterAdvancedIntoGPU` now D2H-transfers directly into `images_arr.slice` when contiguous and `!use_overlap`, with `@memcpy` fallback otherwise.
- [x] **Eliminate per-frame host heap allocations (`HostBuffer` `calloc`/`free`) in `riley_hip.hip`**
  - Reused persistent `h_views`, `h_bounds_ptrs`, `h_counts`, and `h_offsets` inside `PersistentSceneState`.
- [x] **Fix `use_lut_lerp` in `textureops_hip.hpp` to use a real `__constant__` LUT**
  - Replaced double `eval_tex_kernel_weight` calls with symmetric 1D `__constant__` (`f32`) / `__device__` (`f64`) tables (`2049` entries/4-tap, `3073` entries/6-tap) initialized once via `hipMemcpyToSymbol`. `lut_lerp` is now consistently faster than `direct`.
- [x] **Move `CameraDeviceParams<T>` (~1.1 KB) out of by-value kernel arguments**
  - Stored in `__constant__` memory (`luca_gpu::g_cam_f32` / `g_cam_f64`) updated once per frame via `hipMemcpyToSymbolAsync`.
- [x] **Remove wasted `sqrt()` in single-root Newton & redundant divisions in `tri3` (`geometrykernels_hip.hpp`, `shaderkernels_hip.hpp`)**
  - Gated `norm_resid_out = sqrt(resid_sq) / w_abs` behind `constexpr bool NEED_NORM_RESID` (`false` for single-root).
  - Reused perspective-corrected `(1 - xi - eta, xi, eta)` weights in `tri3` nodal/UV/world-coord shaders, eliminating redundant per-pixel divisions and `coords_proj_xyz` loads.
- [x] **Guard `f64` vs `f32` kernel instantiation in `riley_hip.hip` via `build.zig`**
  - Passed `-DRILEY_HIP_PRECISION_F64=1/0` from `build.zig` to compile only the requested precision's scene/raster kernels.
- [x] **Compact `SingleRootHullDevice` (`1,352 B/elem` → `148 B/elem` in `f64`, `680 B` → `76 B` in `f32`)**
  - Replaced `tris[8]` (`SingleRootHullTri` with duplicated vertices, compile-time `xi/eta`, and `edges[3]`) with `{ valid, nh, cx, cy, hx[8], hy[8] }` (~9× smaller).
- [x] **Make all per-frame `hipMemset` / `hipMemcpy` calls stream-ordered (`*Async` on `stream`)**
  - Switched per-frame `hipMemset`/`hipMemcpy` in `run_scene_raster_frame` and `ensure_cached_*_upload` to `*Async` on `stream`.

### 3.1 Tier 1 Results (`out/perf_opt_t1_f32` vs CPU 8-Thread `~/riley-raster/out/gpu_compare/`, `f32`, `ReleaseFast`, median of 15 runs)

> **Reproducibility & Comparison Script**:
> CPU reference runs (1-thread and 8-thread) are stored in `~/riley-raster/out/gpu_compare/` (`bench1_fullraster_f32_{1t,8t}`, `bench2_geom_f32_{1t,8t}`).
> Run `python3 scripts/gpu_vs_cpu_stats.py` to regenerate the comparison CSVs in `out/gpu_vs_cpu/` (`bench1_fullraster_f32_vs_cpu8t_{incl,excl}_h2d.csv`, `bench2_geom_f32_vs_cpu8t_{incl,excl}_h2d.csv`) and print the Markdown summary tables (supports `--gpu-dir`, `--cpu-dir`, `--out-dir`, `--precision`, `--cpu-threads`).

#### Table 1 — GPU vs CPU 8T (`f32`) **Including Host-to-Device (H2D) Transfer** (True E2E)

**`bench1_fullraster` (`1600×1000`, `sub_sample = 1`, all 15 paper cases)**

| Case | GPU E2E (ms) | GPU E2E TP (MPx/s) | CPU 8T E2E (ms) | CPU 8T E2E TP (MPx/s) | GPU vs CPU 8T |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 9.153 | 174.80 | 4.182 | 382.64 | **0.46x** |
| `tri3_tex8_grey_cubic_catmull_rom_direct` | 14.516 | 110.23 | 5.819 | 274.96 | **0.40x** |
| `tri3_tex8_grey_cubic_catmull_rom_lut_lerp` | 11.519 | 138.90 | 6.523 | 245.30 | **0.57x** |
| `tri6_nodal_grey` | 6.229 | 256.86 | 5.516 | 290.09 | **0.89x** |
| `tri6_tex8_grey_cubic_catmull_rom_direct` | 13.319 | 120.13 | 7.286 | 219.60 | **0.55x** |
| `tri6_tex8_grey_cubic_catmull_rom_lut_lerp` | 13.203 | 121.19 | 8.920 | 179.38 | **0.68x** |
| `quad4_nodal_grey` | 5.511 | 290.31 | 6.107 | 261.98 | **1.11x** |
| `quad4_tex8_grey_cubic_catmull_rom_direct` | 11.785 | 135.76 | 7.950 | 201.26 | **0.67x** |
| `quad4_tex8_grey_cubic_catmull_rom_lut_lerp` | 10.854 | 147.41 | 9.544 | 167.64 | **0.88x** |
| `quad8_nodal_grey` | 6.022 | 265.71 | 7.713 | 207.44 | **1.28x** |
| `quad8_tex8_grey_cubic_catmull_rom_direct` | 13.114 | 122.01 | 9.582 | 166.98 | **0.73x** |
| `quad8_tex8_grey_cubic_catmull_rom_lut_lerp` | 12.801 | 124.99 | 10.834 | 147.68 | **0.85x** |
| `quad9_nodal_grey` | 6.041 | 264.85 | 7.077 | 226.07 | **1.17x** |
| `quad9_tex8_grey_cubic_catmull_rom_direct` | 15.968 | 100.20 | 9.085 | 176.11 | **0.57x** |
| `quad9_tex8_grey_cubic_catmull_rom_lut_lerp` | 13.010 | 122.98 | 10.480 | 152.67 | **0.81x** |

**`bench2_geom` (`1600×1000`, ~100k elements, `nodal_grey`)**

| Case | GPU E2E (ms) | GPU E2E TP (MPx/s) | GPU Geom TP (MElem/s) | CPU 8T E2E (ms) | CPU 8T E2E TP (MPx/s) | CPU 8T Geom TP (MElem/s) | GPU vs CPU 8T |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 25.491 | 62.77 | 3.94 | 10.597 | 150.99 | 9.47 | **0.42x** |
| `tri6_nodal_grey` | 53.919 | 29.67 | 1.86 | 23.707 | 67.49 | 4.23 | **0.44x** |
| `quad4_nodal_grey` | 33.034 | 48.44 | 3.02 | 14.405 | 111.08 | 6.93 | **0.44x** |
| `quad8_nodal_grey` | 52.099 | 30.71 | 1.92 | 22.594 | 70.82 | 4.42 | **0.43x** |
| `quad9_nodal_grey` | 53.435 | 29.94 | 1.87 | 23.202 | 68.96 | 4.30 | **0.43x** |

#### Table 2 — GPU vs CPU 8T (`f32`) **Excluding Host-to-Device (H2D) Transfer**

Note: `Excl Init H2D` subtracts one-time `GPU Setup H2D` (CSV column `E2E Excl Init H2D`); `Excl All H2D` subtracts both `GPU Setup H2D` and `GPU Frame H2D` (which includes first-frame `hipMalloc` for `d_sr_hulls` on `bench2_geom` and one-time texture upload on `bench1_fullraster`).

**`bench1_fullraster` (`1600×1000`, `sub_sample = 1`, all 15 paper cases)**

| Case | Excl Init H2D (ms) | Excl Init TP (MPx/s) | Excl All H2D (ms) | Excl All TP (MPx/s) | CPU 8T E2E (ms) | vs CPU 8T (Excl Init) | vs CPU 8T (Excl All H2D) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 9.066 | 176.48 | 9.067 | 176.46 | 4.182 | **0.46x** | **0.46x** |
| `tri3_tex8_grey_cubic_catmull_rom_direct` | 14.425 | 110.92 | 13.931 | 114.85 | 5.819 | **0.40x** | **0.42x** |
| `tri3_tex8_grey_cubic_catmull_rom_lut_lerp` | 11.459 | 139.63 | 10.926 | 146.44 | 6.523 | **0.57x** | **0.60x** |
| `tri6_nodal_grey` | 6.139 | 260.61 | 6.135 | 260.82 | 5.516 | **0.90x** | **0.90x** |
| `tri6_tex8_grey_cubic_catmull_rom_direct` | 13.232 | 120.92 | 12.732 | 125.67 | 7.286 | **0.55x** | **0.57x** |
| `tri6_tex8_grey_cubic_catmull_rom_lut_lerp` | 13.130 | 121.86 | 12.646 | 126.53 | 8.920 | **0.68x** | **0.71x** |
| `quad4_nodal_grey` | 5.448 | 293.69 | 5.416 | 295.40 | 6.107 | **1.12x** | **1.13x** |
| `quad4_tex8_grey_cubic_catmull_rom_direct` | 11.697 | 136.79 | 11.220 | 142.60 | 7.950 | **0.68x** | **0.71x** |
| `quad4_tex8_grey_cubic_catmull_rom_lut_lerp` | 10.765 | 148.63 | 10.282 | 155.62 | 9.544 | **0.89x** | **0.93x** |
| `quad8_nodal_grey` | 5.938 | 269.45 | 5.927 | 269.93 | 7.713 | **1.30x** | **1.30x** |
| `quad8_tex8_grey_cubic_catmull_rom_direct` | 13.072 | 122.40 | 12.545 | 127.54 | 9.582 | **0.73x** | **0.76x** |
| `quad8_tex8_grey_cubic_catmull_rom_lut_lerp` | 12.741 | 125.58 | 12.238 | 130.74 | 10.834 | **0.85x** | **0.89x** |
| `quad9_nodal_grey` | 5.952 | 268.81 | 5.948 | 269.00 | 7.077 | **1.19x** | **1.19x** |
| `quad9_tex8_grey_cubic_catmull_rom_direct` | 15.879 | 100.76 | 15.389 | 103.97 | 9.085 | **0.57x** | **0.59x** |
| `quad9_tex8_grey_cubic_catmull_rom_lut_lerp` | 12.920 | 123.84 | 12.415 | 128.88 | 10.480 | **0.81x** | **0.84x** |

**`bench2_geom` (`1600×1000`, ~100k elements, `nodal_grey`)**

| Case | Excl Init H2D (ms) | Excl Init TP (MPx/s) | Excl Init Geom TP (MElem/s) | Excl All H2D (ms) | Excl All TP (MPx/s) | Excl All Geom TP (MElem/s) | CPU 8T E2E (ms) | vs CPU 8T (Excl Init) | vs CPU 8T (Excl All H2D) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 25.218 | 63.45 | 3.98 | 25.212 | 63.46 | 3.98 | 10.597 | **0.42x** | **0.42x** |
| `tri6_nodal_grey` | 51.838 | 30.87 | 1.94 | 47.519 | 33.67 | 2.11 | 23.707 | **0.46x** | **0.50x** |
| `quad4_nodal_grey` | 32.757 | 48.84 | 3.05 | 28.424 | 56.29 | 3.51 | 14.405 | **0.44x** | **0.51x** |
| `quad8_nodal_grey` | 49.866 | 32.09 | 2.00 | 45.361 | 35.27 | 2.20 | 22.594 | **0.45x** | **0.50x** |
| `quad9_nodal_grey` | 51.181 | 31.26 | 1.95 | 46.702 | 34.26 | 2.14 | 23.202 | **0.45x** | **0.50x** |

---

## 4. Tier 2 — Medium-Effort, High-Impact GPU Architecture Wins

- [x] **Eliminate the 2,032 B/lane scratch spill in `raster_tiles_kernel` (BIGGEST RASTER WIN)**
  - Implemented 10 zero-spill fused fast-path kernels (`raster_tiles_fast_kernel<T, MESH_N, FAST_SHADER>`, `MESH_N ∈ {3,4,6,8,9}`, `FAST_SHADER ∈ {NODAL, TEXTURE}`) in `src/rileygpu/hip/rasterengine_hip.hpp` with optimistic single-root dispatch (GPU-side `d_has_multiroot` flag falls back to certified multi-root only when a frame actually contains `FACING_UNCERTAIN` elements, also avoiding eager `d_mr_leaves` allocation when unused).
  - Verified `private_segment_fixed_size == 0` via `llvm-readelf --notes` across all 10 fast-path kernels (`39–97` VGPRs in `f32`, down from `128 VGPRs + 1,776 B/lane` scratch).
- [x] **Split `calc_elem_bounds_kernel` by element family (`tri3` vs high-order single-root vs multi-root)**
  - Added `calc_elem_bounds_tri3_nodistort_kernel` (`41 VGPRs, 0 B scratch`) and `calc_elem_bounds_highord_sr_nodistort_kernel<T, N>` (`0 B scratch` for `N ∈ {4,6,8,9}`), keeping `calc_elem_bounds_kernel` as the distortion/multi-root fallback. Cut `bench2_geom` geometry time by ~2×.
- [x] **Split `ElemBoundsDevice` into hot raster bounds vs cold binning bounds (Data-Oriented Design)**
  - Split into `alignas(sizeof(T)*4) ElemRasterBounds<T>` (`16 B` in `f32`, `32 B` in `f64`) and `ElemBinBounds` (`24 B`), cutting raster-stage AABB memory traffic by >50%.
- [x] **On-device GPU prefix sum for tile offsets (self-contained kernel, no external dependency)**
  - Added 2-level Blelloch exclusive scan in `src/rileygpu/hip/elemtilebinning_hip.hpp` (`scan_tile_counts_blocks_kernel`, `scan_block_sums_kernel`, `add_block_offsets_kernel`) plus optimistic scatter with async `h_total_refs` overflow retry — eliminating the mid-frame D2H → CPU scan → H2D sync stall (`bench2_geom` binning `2.0 ms → 0.13 ms`).
- [x] **Fix large-element tile binning bottleneck (`bench1_fullraster` Geom Time: 1.5–3.6 ms → <0.1 ms)**
  - Added `skip_binning` fast path for `total_active_elems <= 64` (direct element loop, skipping `hipMemsetAsync`, `count_tile_elems_kernel`, prefix sum, and `scatter_tile_elems_kernel`). `bench1_fullraster` geom+binning dropped from `~1.7 ms` to `0.07 ms`.
- [x] **Pinned host memory (`hipHostMalloc`) & APU zero-copy (`hipHostMallocMapped`) A/B test**
  - Pinned `h_total_refs` and `h_has_multiroot` with `hipHostMalloc` for async 4-byte readbacks. `hipHostMallocMapped` for `d_image` failed without `hipDeviceMapHost` on `gfx1103` and is unnecessary because `hipMemcpyAsync` D2H is already `0.29 ms` (~22 GB/s), faster than an extra 6.4 MB CPU `memcpy`.
- [x] **A/B test `tri3` precomputed edge equations vs on-the-fly (`bench1_fullraster` vs `bench2_geom`)**
  - Confirmed classic compute-vs-bandwidth crossover: `Tri3OptPrecalcDevice` is ~16% faster on `bench1_fullraster` (`0.646 ms` vs `0.768 ms` raster), while on-the-fly `solve_tri3_hyperb` is faster on `bench2_geom` (`9.84 ms` vs `10.57 ms` E2E). Enabled precalc for `TRI3OPT` and small-mesh `TRI3` (`elems_num <= 64`).
- [x] **Tile size & wave32 layout sweep (`8×8`, `16×8`, `16×16`, `32×32`)**
  - Swept `t16_16x16` (`FR 4.83 ms / GM 21.00 ms`), `t16_16x8` (`4.60 / 18.84 ms`), `t8_8x8` (`4.53 / 15.62 ms`), and `t32_16x16` (`4.53 / 24.39 ms`). Set `8×8` tiles (`block(8, 8)`) as default for no-PSF frames (**34% faster** on `bench2_geom`, also fastest on `bench1_fullraster`).

### 4.1 Tier 2 Results (`out/perf_opt_t2_f32` vs CPU 8-Thread `~/riley-raster/out/gpu_compare/`, `f32`, `ReleaseFast`, median of 15 runs)

**Summary vs CPU 8T (`f32`)**:
- **Incl. H2D (True E2E)**: **1.60× geometric mean** (`1.65×` arithmetic mean) across all 20 cases — beating 8-thread CPU on **20/20 cases** (`bench1_fullraster`: **1.75× gmean**, range `1.25×–2.37×`; `bench2_geom`: **1.22× gmean**, range `1.06×–1.50×`).
- **Excl. All H2D**: **1.76× geometric mean** (`1.81×` arithmetic mean) across all 20 cases (`bench1_fullraster`: **1.92× gmean**, range `1.37×–2.67×`; `bench2_geom`: **1.36× gmean**, range `1.23×–1.62×`).

#### Table 1 — GPU vs CPU 8T (`f32`) **Including Host-to-Device (H2D) Transfer** (True E2E)

**`bench1_fullraster` (`1600×1000`, `sub_sample = 1`, all 15 paper cases)**

| Case | GPU E2E (ms) | GPU E2E TP (MPx/s) | CPU 8T E2E (ms) | CPU 8T E2E TP (MPx/s) | GPU vs CPU 8T |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 1.846 | 866.64 | 4.182 | 382.64 | **2.26x** |
| `tri3_tex8_grey_cubic_catmull_rom_direct` | 4.069 | 393.22 | 5.819 | 274.96 | **1.43x** |
| `tri3_tex8_grey_cubic_catmull_rom_lut_lerp` | 3.854 | 415.13 | 6.523 | 245.30 | **1.69x** |
| `tri6_nodal_grey` | 4.104 | 389.88 | 5.516 | 290.09 | **1.34x** |
| `tri6_tex8_grey_cubic_catmull_rom_direct` | 5.814 | 275.18 | 7.286 | 219.60 | **1.25x** |
| `tri6_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.625 | 284.46 | 8.920 | 179.38 | **1.59x** |
| `quad4_nodal_grey` | 2.579 | 620.39 | 6.107 | 261.98 | **2.37x** |
| `quad4_tex8_grey_cubic_catmull_rom_direct` | 4.317 | 370.65 | 7.950 | 201.26 | **1.84x** |
| `quad4_tex8_grey_cubic_catmull_rom_lut_lerp` | 4.131 | 387.30 | 9.544 | 167.64 | **2.31x** |
| `quad8_nodal_grey` | 4.255 | 376.00 | 7.713 | 207.44 | **1.81x** |
| `quad8_tex8_grey_cubic_catmull_rom_direct` | 5.960 | 268.46 | 9.582 | 166.98 | **1.61x** |
| `quad8_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.791 | 276.29 | 10.834 | 147.68 | **1.87x** |
| `quad9_nodal_grey` | 3.698 | 432.62 | 7.077 | 226.07 | **1.91x** |
| `quad9_tex8_grey_cubic_catmull_rom_direct` | 5.738 | 278.82 | 9.085 | 176.11 | **1.58x** |
| `quad9_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.505 | 290.66 | 10.480 | 152.67 | **1.90x** |

**`bench2_geom` (`1600×1000`, ~100k elements, `nodal_grey`)**

| Case | GPU E2E (ms) | GPU E2E TP (MPx/s) | GPU Geom TP (MElem/s) | CPU 8T E2E (ms) | CPU 8T E2E TP (MPx/s) | CPU 8T Geom TP (MElem/s) | GPU vs CPU 8T |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 7.861 | 203.53 | 12.77 | 10.597 | 150.99 | 9.47 | **1.35x** |
| `tri6_nodal_grey` | 20.082 | 79.67 | 5.00 | 23.707 | 67.49 | 4.23 | **1.18x** |
| `quad4_nodal_grey` | 9.592 | 166.80 | 10.41 | 14.405 | 111.08 | 6.93 | **1.50x** |
| `quad8_nodal_grey` | 21.292 | 75.15 | 4.69 | 22.594 | 70.82 | 4.42 | **1.06x** |
| `quad9_nodal_grey` | 21.604 | 74.06 | 4.62 | 23.202 | 68.96 | 4.30 | **1.07x** |

#### Table 2 — GPU vs CPU 8T (`f32`) **Excluding Host-to-Device (H2D) Transfer**

**`bench1_fullraster` (`1600×1000`, `sub_sample = 1`, all 15 paper cases)**

| Case | Excl Init H2D (ms) | Excl Init TP (MPx/s) | Excl All H2D (ms) | Excl All TP (MPx/s) | CPU 8T E2E (ms) | vs CPU 8T (Excl Init) | vs CPU 8T (Excl All H2D) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 1.771 | 903.49 | 1.767 | 905.48 | 4.182 | **2.36x** | **2.37x** |
| `tri3_tex8_grey_cubic_catmull_rom_direct` | 3.997 | 400.28 | 3.508 | 456.09 | 5.819 | **1.46x** | **1.66x** |
| `tri3_tex8_grey_cubic_catmull_rom_lut_lerp` | 3.781 | 423.20 | 3.275 | 488.55 | 6.523 | **1.73x** | **1.99x** |
| `tri6_nodal_grey` | 4.030 | 397.06 | 4.028 | 397.25 | 5.516 | **1.37x** | **1.37x** |
| `tri6_tex8_grey_cubic_catmull_rom_direct` | 5.742 | 278.67 | 5.241 | 305.26 | 7.286 | **1.27x** | **1.39x** |
| `tri6_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.552 | 288.16 | 5.060 | 316.21 | 8.920 | **1.61x** | **1.76x** |
| `quad4_nodal_grey` | 2.506 | 638.41 | 2.503 | 639.35 | 6.107 | **2.44x** | **2.44x** |
| `quad4_tex8_grey_cubic_catmull_rom_direct` | 4.239 | 377.45 | 3.750 | 426.67 | 7.950 | **1.88x** | **2.12x** |
| `quad4_tex8_grey_cubic_catmull_rom_lut_lerp` | 4.059 | 394.15 | 3.575 | 447.61 | 9.544 | **2.35x** | **2.67x** |
| `quad8_nodal_grey` | 4.184 | 382.37 | 4.179 | 382.87 | 7.713 | **1.84x** | **1.85x** |
| `quad8_tex8_grey_cubic_catmull_rom_direct` | 5.888 | 271.74 | 5.340 | 299.64 | 9.582 | **1.63x** | **1.79x** |
| `quad8_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.711 | 280.14 | 5.225 | 306.21 | 10.834 | **1.90x** | **2.07x** |
| `quad9_nodal_grey` | 3.624 | 441.49 | 3.622 | 441.81 | 7.077 | **1.95x** | **1.95x** |
| `quad9_tex8_grey_cubic_catmull_rom_direct` | 5.666 | 282.37 | 5.168 | 309.62 | 9.085 | **1.60x** | **1.76x** |
| `quad9_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.433 | 294.48 | 4.947 | 323.44 | 10.480 | **1.93x** | **2.12x** |

**`bench2_geom` (`1600×1000`, ~100k elements, `nodal_grey`)**

| Case | Excl Init H2D (ms) | Excl Init TP (MPx/s) | Excl Init Geom TP (MElem/s) | Excl All H2D (ms) | Excl All TP (MPx/s) | Excl All Geom TP (MElem/s) | CPU 8T E2E (ms) | vs CPU 8T (Excl Init) | vs CPU 8T (Excl All H2D) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 7.614 | 210.13 | 13.18 | 7.585 | 210.95 | 13.23 | 10.597 | **1.39x** | **1.40x** |
| `tri6_nodal_grey` | 18.045 | 88.66 | 5.56 | 17.487 | 91.50 | 5.74 | 23.707 | **1.31x** | **1.36x** |
| `quad4_nodal_grey` | 9.307 | 171.91 | 10.73 | 8.881 | 180.17 | 11.24 | 14.405 | **1.55x** | **1.62x** |
| `quad8_nodal_grey` | 19.031 | 84.07 | 5.25 | 18.323 | 87.32 | 5.45 | 22.594 | **1.19x** | **1.23x** |
| `quad9_nodal_grey` | 19.331 | 82.77 | 5.17 | 18.666 | 85.72 | 5.35 | 23.202 | **1.20x** | **1.24x** |

---

## 5. Tier 3 — Advanced & Algorithmic GPU Optimisations

- [x] **LDS (Shared Memory) cooperative staging of tile elements — TESTED & REVERTED** (`out/perf_opt_t3_1_lds_f32` vs `out/perf_opt_t2_f32`, 15 runs, Wilcoxon signed-rank)
  - Staged batches of 32 elements (`elem_idx`, `ElemRasterBounds<T>`, and `s_nx`/`s_ny`/`s_nz`) into `__shared__` in `raster_tiles_fast_kernel`.
  - **Massive regression on `bench1_fullraster`**: E2E gmean **0.893×** (`+5.2%` to `+19.8%`, 15/15 sig slower, `p <= 1.2e-4`), Raster gmean **0.848×** (`+6.9%` to `+31.3%`, 15/15 sig slower) due to `__shared__` occupancy/barrier overhead and `ds_read` latency on small-element (`direct_mode`) scenes already hot in L1/scalar cache.
  - **Slight benefit for larger element counts (`bench2_geom`, 100k elems)**: E2E gmean **1.056×** (3/5 sig faster: `tri3` `-4.9%`, `quad4` `-1.8%`, `quad9` `-8.8%`; 0 slower), Raster gmean **1.047×** (`tri3` `-12.9%`, `quad4` `-3.6%`, `quad9` `-2.2%`).
  - Reverted to keep `raster_tiles_fast_kernel` simple and regression-free on `bench1_fullraster`.
- [x] **SoA layout for `coords_proj_xyz` and hot `ElemBounds` — TESTED & REVERTED** (`out/perf_opt_t3_2_soa_f32` vs `out/perf_opt_t2_f32`, 15 runs, Wilcoxon signed-rank)
  - Split `coords_proj_xyz` into 3 128-byte-aligned SoA planes (`coords_proj_x/y/z`) inside `d_coords_proj`.
  - **Regressed across both suites**: `bench1_fullraster` E2E gmean **0.978×** (0 faster, 11/15 sig slower), Raster **0.969×** (15/15 sig slower); `bench2_geom` E2E gmean **0.977×** (0 faster, 3/5 sig slower), Raster **0.959×** (5/5 sig slower, `tri3` +11.8%), Geom **0.985×** (4/5 sig slower).
  - **Root cause**: Indexed node gathers (`connect[elem * N + nn]`) and uniform wave-wide node reads fetch `(x, y, z)` together; AoS keeps all 3 coords in 1 cacheline while SoA splits them across 3 separate cachelines. Same logic applies to 16-byte `float4` `ElemRasterBounds<T>`. Reverted.
- [ ] **Early-Z / per-element `max_inv_z` depth culling before Newton solves** *(deferred: `bench1_fullraster` and `bench2_geom` are flat single-layer scenes without occluded overlapping depth layers; revisit for complex 3D scenes)*
- [ ] **Evaluate mixed-precision (`f32` bounds/textures/shading + `f64` Newton) on `gfx1103`** *(deferred: `f32` accuracy quantification skipped for now; user will evaluate accuracy later)*
- [ ] **Hardware-accelerated `hipTextureObject_t` for texture sampling** *(note: hardware linear filtering is not useful — Riley users rely on cubic/higher-order interpolation, not linear; only 2D point-sampled `tex2D` cache tiling or cubic-sampler optimisations are relevant)*

---

## 6. Deferred / Out-of-Scope for Current Focus (`fullraster` & `geom` First)

Revisit after `bench1_fullraster` and `bench2_geom` hit target GPU speedups:
- [ ] Cache `ShaderPipe` device allocations across frames (`upload_shader_pipe` in `riley_hip.hip`)
- [ ] 1-thread-per-subpixel kernel mapping for high `sub_sample` (`bench_dicuq`, `bench_tiltraster`)
- [ ] Wave-coherent element-type / solver-mode bucketing for mixed-mesh scenes (`demo06`, `bench_multiroot_*`)
- [ ] Async multi-stream frame pipelining (overlapping H2D, compute, D2H, and disk save for 63-frame `bench_dicuq`)
- [ ] Dynamic active-tile workqueue / tile sorting for load-imbalanced curved scenes (`bench_sphere2000`, `bench_dicuq`)

---

## Texture Shaders

Targeted optimisations for cubic and higher-order texture sampling in `src/rileygpu/hip/textureops_hip.hpp` (`tri3_tex8_catmull_*` raster is currently `2.07–2.36 ms` vs `0.63 ms` for `tri3_nodal_grey`, leaving `~1.5 ms` in the 4×4 cubic sampler):

- [ ] **Hoist `tex_dtype` dispatch and row/col clamping out of the 4×4 / 6×6 fetch loop**
  - Currently `fetch_texel_clamped()` is called 16× (4-tap) or 36× (6-tap) per pixel, repeating a 3-way `tex_dtype` branch, redundant row/col clamping, and 64-bit `size_t` address arithmetic on every tap.
  - Hoist `tex_dtype` dispatch once outside the loop, precompute the 4 (or 6) clamped row pointers and column offsets, and add an unclamped interior fast path for the 99.9% non-border pixels.
- [ ] **Branchless direct cubic polynomial weights in `eval_convo_weights`**
  - Currently direct cubic kernels (`Catmull-Rom`, `Mitchell-Netravali`, `Cubic B-Spline`) run a 6-way `switch` + 2-way `if` per tap (8× per pixel).
  - Since `frac ∈ [0, 1)`, evaluate all 4 weights via branchless Horner polynomials in `f` with exact partition of unity (`sum == 1`, eliminating the normalisation division).
- [ ] **Point-sampled (`hipFilterModePoint`) 2D `hipTextureObject_t` for cubic texel gathers**
  - Hardware linear filtering is not useful for Riley's cubic/higher-order workloads, but 2D block-linear `hipTextureObject_t` with `hipFilterModePoint` can be A/B tested to accelerate exact integer texel fetches inside the 4×4 / 6×6 cubic convolution loop via the GPU's 2D texture cache and hardware clamping.

---

## Current State: GPU vs 8-Thread CPU (`f32`, `ReleaseFast`, `1600×1000`, `sub_sample = 1`, median of 15 runs)

Baseline: `out/perf_opt_t2_f32` vs CPU 8T `~/riley-raster/out/gpu_compare/`.
- **Incl. H2D (True E2E)**: **1.60× gmean** across all 20 cases (`bench1_fullraster`: **1.75× gmean**, `1.25×–2.37×`; `bench2_geom`: **1.22× gmean**, `1.06×–1.50×`).
- **Excl. All H2D**: **1.76× gmean** across all 20 cases (`bench1_fullraster`: **1.92× gmean**, `1.37×–2.67×`; `bench2_geom`: **1.36× gmean**, `1.23×–1.62×`).

### `bench1_fullraster` (1–2 full-frame elements)

| Case | GPU E2E (ms) | GPU Excl H2D (ms) | CPU 8T E2E (ms) | Speedup (Incl. H2D) | Speedup (Excl. H2D) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 1.846 | 1.767 | 4.182 | **2.26x** | **2.37x** |
| `tri3_tex8_catmull_direct` | 4.069 | 3.508 | 5.819 | **1.43x** | **1.66x** |
| `tri3_tex8_catmull_lut_lerp` | 3.854 | 3.275 | 6.523 | **1.69x** | **1.99x** |
| `tri6_nodal_grey` | 4.104 | 4.028 | 5.516 | **1.34x** | **1.37x** |
| `tri6_tex8_catmull_direct` | 5.814 | 5.241 | 7.286 | **1.25x** | **1.39x** |
| `tri6_tex8_catmull_lut_lerp` | 5.625 | 5.060 | 8.920 | **1.59x** | **1.76x** |
| `quad4_nodal_grey` | 2.579 | 2.503 | 6.107 | **2.37x** | **2.44x** |
| `quad4_tex8_catmull_direct` | 4.317 | 3.750 | 7.950 | **1.84x** | **2.12x** |
| `quad4_tex8_catmull_lut_lerp` | 4.131 | 3.575 | 9.544 | **2.31x** | **2.67x** |
| `quad8_nodal_grey` | 4.255 | 4.179 | 7.713 | **1.81x** | **1.85x** |
| `quad8_tex8_catmull_direct` | 5.960 | 5.340 | 9.582 | **1.61x** | **1.79x** |
| `quad8_tex8_catmull_lut_lerp` | 5.791 | 5.225 | 10.834 | **1.87x** | **2.07x** |
| `quad9_nodal_grey` | 3.698 | 3.622 | 7.077 | **1.91x** | **1.95x** |
| `quad9_tex8_catmull_direct` | 5.738 | 5.168 | 9.085 | **1.58x** | **1.76x** |
| `quad9_tex8_catmull_lut_lerp` | 5.505 | 4.947 | 10.480 | **1.90x** | **2.12x** |

### `bench2_geom` (~100k elements, `nodal_grey`)

| Case | GPU E2E (ms) | GPU Excl H2D (ms) | CPU 8T E2E (ms) | GPU Geom TP (MElem/s) | CPU 8T Geom TP (MElem/s) | Speedup (Incl. H2D) | Speedup (Excl. H2D) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 7.861 | 7.585 | 10.597 | 12.77 | 9.47 | **1.35x** | **1.40x** |
| `tri6_nodal_grey` | 20.082 | 17.487 | 23.707 | 5.00 | 4.23 | **1.18x** | **1.36x** |
| `quad4_nodal_grey` | 9.592 | 8.881 | 14.405 | 10.41 | 6.93 | **1.50x** | **1.62x** |
| `quad8_nodal_grey` | 21.292 | 18.323 | 22.594 | 4.69 | 4.42 | **1.06x** | **1.23x** |
| `quad9_nodal_grey` | 21.604 | 18.666 | 23.202 | 4.62 | 4.30 | **1.07x** | **1.24x** |

**Target**: Achieve a **3× speedup vs 8-thread CPU on `f32` across all `bench1_fullraster` and `bench2_geom` cases**.
