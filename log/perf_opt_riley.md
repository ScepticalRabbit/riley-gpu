# Riley GPU — Performance Analysis & Optimisation Roadmap

**Current Status**: **Tier 1 complete** (`f32` Tier 1 results recorded in `out/perf_opt_t1_f32/`; `zig fmt --check .`, `zig build test-verif-basic -Dprecision=f32`, and `zig build test-full -Dprecision=f32 -Doptimize=ReleaseSafe` passing). **Next up: Tier 2.**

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

### 3.1 Tier 1 Results (`out/perf_opt_t1_f32`, `f32`, `ReleaseFast`, median of 15 runs + 1 warmup)

#### Table 1 — GPU vs CPU 1T (`f32`) **Including Host-to-Device (H2D) Transfer** (True E2E)

**`bench1_fullraster` (`1600×1000`, `sub_sample = 1`, all 15 paper cases)**

| Case | GPU E2E (ms) | GPU E2E TP (MPx/s) | CPU 1T E2E (ms) | CPU 1T E2E TP (MPx/s) | GPU vs CPU 1T |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 9.15 | 174.80 | 6.11 | 261.97 | **0.67x** |
| `tri3_tex8_catmull_direct` | 14.52 | 110.23 | 19.35 | 82.71 | **1.33x** |
| `tri3_tex8_catmull_lut_lerp` | 11.52 | 138.90 | 33.45 | 47.83 | **2.90x** |
| `tri6_nodal_grey` | 6.23 | 256.86 | 27.23 | 58.76 | **4.37x** |
| `tri6_tex8_catmull_direct` | 13.32 | 120.13 | 40.20 | 39.80 | **3.02x** |
| `tri6_tex8_catmull_lut_lerp` | 13.20 | 121.19 | 50.20 | 31.87 | **3.80x** |
| `quad4_nodal_grey` | 5.51 | 290.31 | 19.94 | 80.24 | **3.62x** |
| `quad4_tex8_catmull_direct` | 11.79 | 135.76 | 32.79 | 48.79 | **2.78x** |
| `quad4_tex8_catmull_lut_lerp` | 10.85 | 147.41 | 42.21 | 37.91 | **3.89x** |
| `quad8_nodal_grey` | 6.02 | 265.71 | 30.02 | 53.30 | **4.98x** |
| `quad8_tex8_catmull_direct` | 13.11 | 122.01 | 43.41 | 36.86 | **3.31x** |
| `quad8_tex8_catmull_lut_lerp` | 12.80 | 124.99 | 53.37 | 29.98 | **4.17x** |
| `quad9_nodal_grey` | 6.04 | 264.85 | 26.80 | 59.69 | **4.44x** |
| `quad9_tex8_catmull_direct` | 15.97 | 100.20 | 40.26 | 39.74 | **2.52x** |
| `quad9_tex8_catmull_lut_lerp` | 13.01 | 122.98 | 49.77 | 32.15 | **3.83x** |

**`bench2_geom` (`1600×1000`, ~100k elements, `nodal_grey`)**

| Case | GPU E2E (ms) | GPU E2E TP (MPx/s) | GPU Geom TP (MElem/s) | CPU 1T E2E (ms) | CPU 1T E2E TP (MPx/s) | CPU 1T Geom TP (MElem/s) | GPU vs CPU 1T |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 25.49 | 62.77 | 3.94 | 33.90 | 47.20 | 2.96 | **1.33x** |
| `tri6_nodal_grey` | 53.92 | 29.67 | 1.86 | 106.94 | 14.96 | 0.94 | **1.98x** |
| `quad4_nodal_grey` | 33.03 | 48.44 | 3.02 | 76.13 | 21.02 | 1.31 | **2.30x** |
| `quad8_nodal_grey` | 52.10 | 30.71 | 1.92 | 119.24 | 13.42 | 0.84 | **2.29x** |
| `quad9_nodal_grey` | 53.43 | 29.94 | 1.87 | 122.06 | 13.11 | 0.82 | **2.28x** |

#### Table 2 — GPU vs CPU 1T (`f32`) **Excluding Host-to-Device (H2D) Transfer**

Note: `Excl Init H2D` subtracts one-time `GPU Setup H2D` (CSV column `E2E Excl Init H2D`); `Excl All H2D` subtracts both `GPU Setup H2D` and `GPU Frame H2D` (which includes first-frame `hipMalloc` for `d_sr_hulls` on `bench2_geom` and one-time texture upload on `bench1_fullraster`).

**`bench1_fullraster` (`1600×1000`, `sub_sample = 1`, all 15 paper cases)**

| Case | Excl Init H2D (ms) | Excl Init H2D TP (MPx/s) | Excl All H2D (ms) | Excl All H2D TP (MPx/s) | CPU 1T E2E (ms) | vs CPU (Excl Init H2D) | vs CPU (Excl All H2D) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 9.07 | 176.48 | 9.07 | 176.46 | 6.11 | **0.67x** | **0.67x** |
| `tri3_tex8_catmull_direct` | 14.43 | 110.92 | 13.93 | 114.85 | 19.35 | **1.34x** | **1.39x** |
| `tri3_tex8_catmull_lut_lerp` | 11.46 | 139.63 | 10.93 | 146.44 | 33.45 | **2.92x** | **3.06x** |
| `tri6_nodal_grey` | 6.14 | 260.61 | 6.13 | 260.82 | 27.23 | **4.44x** | **4.44x** |
| `tri6_tex8_catmull_direct` | 13.23 | 120.92 | 12.73 | 125.67 | 40.20 | **3.04x** | **3.16x** |
| `tri6_tex8_catmull_lut_lerp` | 13.13 | 121.86 | 12.65 | 126.53 | 50.20 | **3.82x** | **3.97x** |
| `quad4_nodal_grey` | 5.45 | 293.69 | 5.42 | 295.40 | 19.94 | **3.66x** | **3.68x** |
| `quad4_tex8_catmull_direct` | 11.70 | 136.79 | 11.22 | 142.60 | 32.79 | **2.80x** | **2.92x** |
| `quad4_tex8_catmull_lut_lerp` | 10.77 | 148.63 | 10.28 | 155.62 | 42.21 | **3.92x** | **4.11x** |
| `quad8_nodal_grey` | 5.94 | 269.45 | 5.93 | 269.93 | 30.02 | **5.06x** | **5.06x** |
| `quad8_tex8_catmull_direct` | 13.07 | 122.40 | 12.55 | 127.54 | 43.41 | **3.32x** | **3.46x** |
| `quad8_tex8_catmull_lut_lerp` | 12.74 | 125.58 | 12.24 | 130.74 | 53.37 | **4.19x** | **4.36x** |
| `quad9_nodal_grey` | 5.95 | 268.81 | 5.95 | 269.00 | 26.80 | **4.50x** | **4.51x** |
| `quad9_tex8_catmull_direct` | 15.88 | 100.76 | 15.39 | 103.97 | 40.26 | **2.54x** | **2.62x** |
| `quad9_tex8_catmull_lut_lerp` | 12.92 | 123.84 | 12.41 | 128.88 | 49.77 | **3.85x** | **4.01x** |

**`bench2_geom` (`1600×1000`, ~100k elements, `nodal_grey`)**

| Case | Excl Init H2D (ms) | Excl Init TP (MPx/s) | Excl Init Geom TP (MElem/s) | Excl All H2D (ms) | Excl All TP (MPx/s) | CPU 1T E2E (ms) | vs CPU (Excl Init H2D) | vs CPU (Excl All H2D) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tri3_nodal_grey` | 25.22 | 63.45 | 3.98 | 25.21 | 63.46 | 33.90 | **1.34x** | **1.34x** |
| `tri6_nodal_grey` | 51.84 | 30.87 | 1.94 | 47.52 | 33.67 | 106.94 | **2.06x** | **2.25x** |
| `quad4_nodal_grey` | 32.76 | 48.84 | 3.05 | 28.42 | 56.29 | 76.13 | **2.32x** | **2.68x** |
| `quad8_nodal_grey` | 49.87 | 32.09 | 2.00 | 45.36 | 35.27 | 119.24 | **2.39x** | **2.63x** |
| `quad9_nodal_grey` | 51.18 | 31.26 | 1.95 | 46.70 | 34.26 | 122.06 | **2.38x** | **2.61x** |

---

## 4. Tier 2 — Medium-Effort, High-Impact GPU Architecture Wins

- [ ] **Eliminate the 2,032 B/lane scratch spill in `raster_tiles_kernel` (BIGGEST RASTER WIN)**
  - Follow the style guide's *resolve dispatch early without combinatorial explosion* rule — avoid a 4D template grid. Evaluate two clean designs via A/B benchmark:
    - **Option A — Small set of fused fast-path kernels**: dispatch at launch time to dedicated zero-spill kernels for the common cases (`tri3`, high-order single-root `N ∈ {4,6,8,9}` with `{nodal, texture}` direct shader, no distortion, no `ShaderPipe`), falling back to the general kernel only when distortion / multi-root / `ShaderPipe` is active.
    - **Option B — Two-pass Visibility Buffer (Geometry Solve → Shade)**: Pass 1 (`5` tiny solver kernels, zero shader code) writes per-pixel hit `(elem_idx, xi, eta, inv_z)`; Pass 2 (`2–3` tiny shader kernels, zero solver code) shades hits. Eliminates multiplicative kernel combinations; A/B test memory-bandwidth cost vs Option A on both `bench1_fullraster` and `bench2_geom`.
  - Verify `private_segment_fixed_size == 0` via `llvm-readelf --notes` and measure CU scaling (`cu02` vs `cu12`).
- [ ] **Split `calc_elem_bounds_kernel` by element family (`tri3` vs high-order single-root vs multi-root)**
  - Eliminates the **1,792 B/lane scratch spill** in `bench2_geom` geometry prep (`quad8`/`quad9` currently 11 ms).
- [ ] **Split `ElemBoundsDevice` into hot raster bounds vs cold binning bounds (Data-Oriented Design)**
  - `raster_tiles_kernel` only reads `{x_min_f, x_max_f, y_min_f, y_max_f}` (32 B in `f64`, 16 B in `f32`); `tile_{x,y}_{min,max}` and `visible` (24 B) are only used in binning. Splitting them cuts raster AABB bandwidth by ~43% on `bench2_geom`.
- [ ] **On-device GPU prefix sum for tile offsets (self-contained kernel, no external dependency)**
  - Replace the D2H → CPU scan → H2D stall in `riley_hip.hip` with a small 2-level wave32/block exclusive scan kernel in HIP, keeping `d_tile_refs` pre-sized/grown only when needed.
- [ ] **Fix large-element tile binning bottleneck (`bench1_fullraster` Geom Time: 1.5–3.6 ms → <0.1 ms)**
  - In `count_tile_elems_kernel` / `scatter_tile_elems_kernel`, 1 thread currently runs 6,300 serial global `atomicAdd`s for a full-screen element.
  - Fast-path small element counts (`elems_num <= 64`: skip binning entirely and test tiles directly) and/or tile-parallel binning for large elements (`tile_area > 64`).
- [ ] **Pinned host memory (`hipHostMalloc`) & APU zero-copy (`hipHostMallocMapped`) A/B test**
  - Benchmark pinned staging buffers vs zero-copy mapped memory on the Radeon 780M APU (`Memory Properties: APU`) for H2D/D2H transfers.
- [ ] **A/B test `tri3` precomputed edge equations vs on-the-fly (`bench1_fullraster` vs `bench2_geom`)**
  - Per the style guide (recompute vs precompute when memory-bound): test routing `tri3` through precomputed edge equations + `1/z` (`Tri3OptPrecalcDevice`) vs compact node-coord recomputation on both `bench1_fullraster` (compute/L1-bound) and `bench2_geom` (100k elems, bandwidth-bound).
- [ ] **Tile size & wave32 layout sweep (`8×8`, `16×8`, `16×16`, `32×32`)**
  - Sweep block/tile dimensions separately on `bench1_fullraster` and `bench2_geom` to balance occupancy, tile-list length, and wave32 spatial coherence.

---

## 5. Tier 3 — Advanced & Algorithmic GPU Optimisations

- [ ] **LDS (Shared Memory) cooperative staging of tile elements (BIGGEST `bench2_geom` RASTER WIN)**
  - In `raster_tiles_kernel`, cooperatively load batches of 32 elements' hot AABBs + projected node coordinates into `__shared__` (LDS) once per tile batch, `__syncthreads()`, and have all threads in the tile test against LDS instead of 256× redundant scattered global gathers.
- [ ] **SoA layout for `coords_proj_xyz` and hot `ElemBounds` (matched to wave32 access patterns)**
  - A/B test separate `d_proj_x`, `d_proj_y`, `d_proj_z` and SoA hot AABB arrays for coalesced 128-byte cacheline fetches in `calc_elem_bounds_kernel` and `raster_tiles_kernel`.
- [ ] **Early-Z / per-element `max_inv_z` depth culling before Newton solves**
  - Store `max_inv_z` in the hot raster bounds struct; skip `solve_elem_hit` whenever `has_hit && elem_max_inv_z + depth_tol < best_inv_z`.
- [ ] **Evaluate `f32` and mixed-precision (`f32` bounds/textures/shading + `f64` Newton) on `gfx1103`**
  - Because RDNA3 FP32 is **32× faster** than FP64:
    - Benchmark `-Dprecision=f32` on `bench1_fullraster` and `bench2_geom` and measure exact pixel error vs `f64` gold against the `1e-4 px` DIC UQ contract.
    - Prototype hybrid precision (`f32` AABB/hull rejection + `f32` texture sampling/shading, `f64` Newton + depth) and A/B test runtime vs numerical error.
- [ ] **Hardware-accelerated `hipTextureObject_t` for texture sampling**
  - A/B test 2D block-linear `hipTextureObject_t` (using GPU texture L1 cache) for `tex8_grey` bicubic/Lanczos gathers against linear buffer loads, verifying exact numerical parity.

---

## 6. Deferred / Out-of-Scope for Current Focus (`fullraster` & `geom` First)

Revisit after `bench1_fullraster` and `bench2_geom` hit target GPU speedups:
- [ ] Cache `ShaderPipe` device allocations across frames (`upload_shader_pipe` in `riley_hip.hip`)
- [ ] 1-thread-per-subpixel kernel mapping for high `sub_sample` (`bench_dicuq`, `bench_tiltraster`)
- [ ] Wave-coherent element-type / solver-mode bucketing for mixed-mesh scenes (`demo06`, `bench_multiroot_*`)
- [ ] Async multi-stream frame pipelining (overlapping H2D, compute, D2H, and disk save for 63-frame `bench_dicuq`)
- [ ] Dynamic active-tile workqueue / tile sorting for load-imbalanced curved scenes (`bench_sphere2000`, `bench_dicuq`)
