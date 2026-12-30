# Riley GPU — Performance Benchmarks & GPU Optimisation TODO

Tracks the benchmark suite to port from `~/riley-raster` (`src/bench_*.zig` and `bench/run_bench*.py`) for direct apples-to-apples performance comparison against CPU Riley, plus GPU-specific optimisation items.

---

## 1. Core Paper Benchmarks to Port (`bench/run_bench*.py` & `src/bench_*.zig`)

### Paper Benchmark 1 — Full-Frame Rasteriser Throughput
- **Source**: `src/bench_fullraster.zig`, `bench/run_bench1_fullraster.py`
- **Workload**: `1600 x 1000`, `sub_sample = 1`, `data/bench/*_fullraster` across all 5 element types (`tri3`, `tri3opt`, `tri6`, `quad4`, `quad8`, `quad9`)
- **Goal**: Compare full-frame GPU rasterisation time (H2D + frontend + binning + raster/shade + D2H) vs CPU Riley SIMD + multithreaded throughput
- [ ] Port `bench_fullraster_gpu.zig` and Python runner script

### Paper Benchmark 2 — Geometry Processing Throughput
- **Source**: `src/bench_geom.zig`, `bench/run_bench2_geom.py`
- **Workload**: `1600 x 1000`, `sub_sample = 1`, `data/bench/*_geom` (high element count geometry-bound scenes)
- **Goal**: Isolate and compare GPU frontend (node transform, culling, bounds, tile binning) against CPU Riley geometry stage
- [ ] Port `bench_geom_gpu.zig` and Python runner script

### Paper Benchmark 3 — Sphere2000 & Zoom (Curved Mesh / Hull Ablation)
- **Source**: `src/bench_sphere2000.zig`, `src/bench_sphere2000zoom.zig`, `bench/run_bench3_sphere2000.py`
- **Workload**: `1600 x 1000`, `sub_sample = 1`, `data/bench/*_sphere2000` (curved 3D sphere meshes, full view and zoomed-in large-element view)
- **Goal**: Measure GPU warp divergence, tile load imbalance, and pre-Newton hull rejection effectiveness on curved high-order elements
- [ ] Port `bench_sphere2000_gpu.zig` and `bench_sphere2000zoom_gpu.zig`

### Paper Benchmark 4 — Stereo DIC UQ End-to-End (Pinhole & Distorted)
- **Source**: `src/bench_dicuq.zig`, `bench/run_bench4_dicuq_pinhole.py`, `bench/run_bench4_dicuq_distort.py`
- **Workload**: `2464 x 2056` (5 MP stereo pair), `sub_sample = 2`, 63-frame FE plate-with-hole dataset (`platehole3d_6mr_63f` from `~/riley-raster-data-fe/`), pinhole and `mild_barrel` distortion, texture/speckle shading
- **Goal**: Primary real-world DIC UQ benchmark comparing persistent-VRAM GPU multi-frame rendering against 1–64 CPU threads
- [ ] Port `bench_dicuq_gpu.zig` and comparison harness against CPU Riley

### Paper Benchmark 5 — Cylinder Sub-Tessellation (Accuracy & Speed)
- **Source**: `src/bench_cylinder_tess_acc.zig`, `src/bench_cylinder_tess_rend.zig`, `bench/run_bench5_cylinder_tess.py`
- **Workload**: `2464 x 2056`, `sub_sample = 2`, `data/FE/cylinder/cylinder_comp_out`, comparing native higher-order GPU rendering vs sub-tessellated `tri3` across subdivision counts
- **Goal**: Quantify whether native higher-order GPU Newton kernels beat sub-tessellated `tri3` at equivalent geometric accuracy
- [ ] Port `bench_cylinder_tess_acc_gpu.zig` and `bench_cylinder_tess_rend_gpu.zig`

---

## 2. Targeted Microbenchmarks to Port (`src/bench_*.zig`)

- [ ] **`bench_tiltraster.zig`** (`1600 x 1000`, `sub_sample = 2`): Tilted perspective geometry stress test for Newton convergence & perspective-correct shading
- [ ] **`bench_dist_psf.zig`** (`800 x 500`, `sub_sample = 2`): Camera distortion + PSF convolution overhead (`none`, `gaussian_1_0`, `gaussian_1_5`)
- [ ] **`bench_buffer_psf.zig`** (`512 x 512`): Dense vs sparse scene buffer strategies and PSF halo overhead
- [ ] **`bench_multiroot_meshes.zig` & `bench_multiroot_raster.zig`**: Folded/multi-root element classification and multi-seed Newton overhead on GPU
- [ ] **`bench_speckle_evaluators.zig`**: Procedural speckle shader throughput (disk, Gaussian, Perlin) on GPU vs CPU SIMD

---

## 3. GPU-Specific Optimisation Backlog (Post-Correctness)

- [ ] **Persistent GPU Workspace / VRAM Caching** (following `felix-dic`'s `Workspace` pattern):
  - Avoid per-frame `hipMalloc` / `hipFree` overhead
  - Upload static reference coordinates, connectivity, textures, and UVs once across frames/cameras; stream only per-frame displacements and shader fields
- [ ] **On-Device Prefix Sum & Indirect Binning**:
  - Replace host-side tile count prefix sum (`hipMemcpy` D2H -> scan -> H2D) with an on-device GPU scan (`rocPRIM` or custom block-scan kernel) to eliminate host-device sync stalls mid-frame
- [ ] **Tile Size & Occupancy Tuning**:
  - Sweep tile sizes (`8x8`, `16x16`, `32x32`) and register pressure on `gfx1103` (RDNA3 wave32) and discrete GPUs
  - Evaluate 1-thread-per-subpixel vs 1-thread-per-pixel for high `sub_sample` (`4x4`, `8x8`)
- [ ] **Warp Divergence & Element-Type Bucketing**:
  - Separate `tri3` and curved high-order (`tri6`/`quad4`/`quad8`/`quad9`) tile lists or sort tile references by `mesh_type` so threads in a wave execute the same solver kernel without divergence
- [ ] **LDS (Shared Memory) Caching**:
  - Cooperatively stage projected element vertices / bounding boxes for the current tile batch into LDS to cut global memory traffic in dense tiles
- [ ] **Async Streams & Disk-Save Overlap**:
  - Overlap GPU frame rendering with pinned-memory D2H transfers and host-side BMP/TIFF encoding using HIP streams
- [ ] **Precision / Hybrid Modes**:
  - Benchmark `f64` vs `f32` vs mixed precision (e.g., `f32` bounds/shading with `f64` Newton/depth where required by DIC UQ tolerances)
- [ ] **Stage Timing Instrumentation (`report.zig` + `hipEvent_t`)**:
  - Add per-stage GPU event timers (`H2D`, `frontend`, `binning`, `raster`, `D2H`) matching Riley's `FrameBenchCapture` / `EndToEndTimes` CSV format for direct plotting against CPU Riley
