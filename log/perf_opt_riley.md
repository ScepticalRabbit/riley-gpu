# Riley GPU — Performance Analysis & Optimisation Roadmap

**Current Status**: **Tier 0 complete** (`f64` and `f32` GPU vs CPU 1T baselines recorded in `out/perf_opt_baseline_t0/` and `out/perf_opt_baseline_t0_f32/`; `zig fmt --check .` and `zig build test-verif-basic` passing). **Next up: Tier 1.**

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

- [ ] **Fix per-frame CPU `u8 -> f64` texture allocation/conversion & cache-busting H2D re-upload (~22 ms/frame win on `bench1_fullraster` `tex8_grey`)**
  - Stop allocating and converting `tex_f` in `applyTexDesc` / `packUvCoords` on every frame (`src/rileygpu/zig/rileygpu.zig`).
  - Upload static textures and UVs once (or key the device cache off the caller's original slice pointer) with zero per-frame host allocation.
- [ ] **Store `u8` / `u16` textures natively on GPU instead of `f64` (8× / 4× less VRAM & cache traffic)**
  - Keep external `u8`/`u16` storage intact across the boundary and cast to `T` inside `fetch_texel_clamped()`. Cuts H2D transfer size and L1/L2 texture cache footprint by 8× for `tex8_grey`.
- [ ] **Upgrade `hipcc` from `-O2` to `-O3` and add `__launch_bounds__(256)`**
  - Update `build.zig` to `-O3`.
  - Add `__launch_bounds__(256)` to `raster_tiles_kernel` and `calc_elem_bounds_kernel` (blocks are 16×16 = 256 threads, not 1024). Measure VGPR/scratch change via `llvm-readelf --notes`.
- [ ] **Eliminate the triple-nested pixel copy in `rileygpu.zig`**
  - Replace the per-pixel `out_arr.set(...)` loop in `rasterAdvancedIntoGPU` with a contiguous `@memcpy` (or `hipMemcpy` D2H directly into `images_arr.slice` for the active frame).
- [ ] **Eliminate per-frame host heap allocations (`HostBuffer` `calloc`/`free`) in `riley_hip.hip`**
  - Reuse persistent host buffers (`h_views`, `h_bounds_ptrs`, `h_counts`, `h_offsets`) inside `PersistentSceneState` instead of allocating and freeing them on every frame.
- [ ] **Fix `use_lut_lerp` in `textureops_hip.hpp` to use a real `__constant__` LUT**
  - Currently `eval_convo_weights` calls `eval_tex_kernel_weight` *twice* per tap (making `lut_lerp` slower than `direct` in `bench1_fullraster`). Replace with a real precomputed 1024-entry `__constant__` table and A/B test both speed and accuracy against `direct`.
- [ ] **Move `CameraDeviceParams<T>` (~1.1 KB) out of by-value kernel arguments**
  - Pass via `__constant__` memory or a device pointer (splitting out optional distortion coefficients) to cut kernel argument and SGPR pressure.
- [ ] **Remove wasted `sqrt()` in single-root Newton & redundant divisions in `tri3` (`geometrykernels_hip.hpp`, `shaderkernels_hip.hpp`)**
  - Gate `norm_resid_out = sqrt(resid_sq) / w_abs` behind `constexpr bool NEED_NORM_RESID` so single-root `bench1_fullraster` / `bench2_geom` never pay an `f64` `sqrt` + divide on every hit.
  - Eliminate the ~11 per-pixel divisions in `tri3_nodal_grey` (`solve_tri3_hyperb` computes `1/area`, `1/z[0..2]`, `1/inv_z`, `w1/z1`, `w2/z2`, and `RILEY_HIP_SHADER_NODAL` divides by `z[0..2]` and `inv_z` again): store `1/z` once in `transform_world_to_raster` (or compute `w_over_z = w * inv_z` once) and skip unused `xi`/`eta` when not needed.
- [ ] **Guard `f64` vs `f32` kernel instantiation in `riley_hip.hip` via `build.zig`**
  - Pass `-DRILEY_HIP_PRECISION_F64=1/0` so `hipcc` only compiles the requested precision, halving build times during optimisation iterations.
- [ ] **Compact `SingleRootHullDevice` (`1,352 B/elem` → `~135 MB` for 100k elems = `13.3 ms` `hipMalloc` on `bench2_geom`)**
  - `SingleRootHullDevice<double>` embeds `tris[8]` × `168 B` = `1,352 B/elem` even for `quad4` (2 tris) or `tri6` (4 tris), and stores redundant `x[3], y[3], xi[3], eta[3]` alongside `edges[3]` even when `seed_mode == centroid` and `edge_fun_mode == pre_calc`. Compacting the hull representation slashes both the `13.3 ms` allocation and global memory traffic in `calc_elem_bounds_kernel` + `raster_tiles_kernel`.
- [ ] **Make all per-frame `hipMemset` / `hipMemcpy` calls stream-ordered (`*Async` on `stream`)**
  - Avoid implicit stream-0 sync stalls when running on `state->cu_stream`.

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
