# Riley GPU vs. CPU (`~/riley-raster`) Feature & Behaviour Parity Gap Analysis

**Date:** 2026-12-30  
**GPU Repository:** `/home/lloydf/riley-gpu` (`src/rileygpu/zig/`, `src/rileygpu/hip/`)  
**CPU Reference Repository:** `/home/lloydf/riley-raster` (`src/riley/zig/`, `src/riley/cython/`, `src/riley/python/`)

---

## Scope & Exclusions for Parity Implementation

**Target Scope:** Core Riley engine feature and behaviour parity with `~/riley-raster/src/riley/zig/` (Zig API, validation, rendering, shaders/textures/speckles, geometry/hulls/solvers, camera/distortion/PSF, timing/diagnostics infrastructure, persistent static GPU buffers, and core unit/parity tests). Maintain the `GPU` suffix on public entry-point functions (`rasterGPU`, `rasterIntoGPU`, `rasterAdvancedGPU`, `rasterAdvancedIntoGPU`). Stage 2 verification (`test-full`, `test-demos`, `-Dprecision=f32`) is authorised once Stage 1 passes.

**Explicitly Out of Scope:**
- **C ABI & Python/Cython (Section 9):** No public C ABI (`c_riley.zig`, `riley.h`, shared library) and no Python/Cython bindings, utilities, demos, or pytests.
- **Benchmarks & Paper Suites (Sections 8.2–8.3, 10):** No benchmark targets (`bench-*`, `install-bench-bins`), no `diag-badjac`, and no paper verification / capability render targets (`paper-verif`, `verif_atof_driver`, `paper-capability-renders`, `check-bench-cylinder-tess`). *(Note: Core timing/counter/reporting infrastructure in Section 8.1 IS in scope for future benchmarking.)*
- **Fixed-Point `tri3opt` (Section 4.1):** Do not implement the integer fixed-point `tri3opt` path; implement `tri3opt` using pure `f32`/`f64` optimised stepped kernels (and reject `tri3opt` with non-none distortion).
- **Newton Seed Reuse (Section 4.6):** Do not implement `NewtonSeedReuse` (`.last_conv` sequential pixel seed reuse). *(Adaptive hulls `SingleRootHullConfig`, `EdgeFunMode`, and Bernstein / 4-patch Bézier + SolZhu multi-root classifiers ARE in scope.)*
- **Experimental Procedural Speckle Evaluators (Section 3.4):** Do not implement experimental mask/classified-indexed speckle evaluators or build options (`-Denable-all-evaluators`, `-Dspeckle-mask-samples-per-cell`); production paths only.
- **Removing `GPU` Function Suffixes (Section 7.1):** Retain the `GPU` suffix on public raster entry points.

**Key Implementation Decisions Included in Scope:**
- **PSF `BufferMode` (Section 5.4):** Implement both `.tile_local` and `.global_subpx_stripe` (in addition to `.global_subpx_full`), with `.global_subpx_stripe` as the default (scaling stripe size based on available GPU VRAM), and reactivate PSF buffer-mode parity tests.
- **Persistent Static Device Buffers (Section 11.5):** Persist static mesh GPU buffers across frames and cameras to reduce host-to-device transfers.

---

## 1. Executive Summary

The HIP GPU implementation already covers the core rendering pipeline for all six element types (`tri3`, `tri3opt`, `tri6`, `quad4`, `quad8`, `quad9`), `f64` and `f32` precision, all five lens distortion models (+ tilt homography), separable and non-separable PSFs, direct shaders (nodal, elemental, textures with 8 samplers + LUT-lerp, built-in function shaders, procedural speckles), and multi-stage `ShaderPipe` evaluation with all 7 stage types and 8 resolver types.

However, there are significant feature, behavioural, validation, diagnostic, and ecosystem gaps compared to the CPU reference in `~/riley-raster`. The table below summarises parity by subsystem.

| Subsystem | Parity Status | Highest-Impact Gaps |
| :--- | :--- | :--- |
| **Scene & Multi-Camera Dispatch** | Partial | No per-camera mesh/shader filtering; `ir_direct`/`ir_pipe` omitted from frame counting; no async disk-save overlap. |
| **Shaders, Textures & Speckles** | Partial | `tex_multi_{u8,u16,f}` unsupported; `FuncInput.scaling` / `FuncChannel.scaling` ignored; host-side projected normals. |
| **Geometry, Culling & Solvers** | Partial | `tri3opt` not fixed-point; `-Dnewton-solver` & `-Dtol-tuning` ignored by HIP; `multiroot_robust` identical to `multiroot_fast`; no SolZhu patch certificate or adaptive/multi-root hulls. |
| **Camera, Distortion & PSF** | Partial | Distorted bounds skip `ideal_sensor_bounds` intersection and ignore `edge_spacing_px`; PSF always allocates full-frame subpixel buffer (OOM risk); no `raster_halo_px_override`. |
| **Input Validation** | Major Gap | Only ~6 checks vs. ~75 `InputValidationError` variants on CPU; `.fast` vs. `.full` semantics inverted (payload scan runs in `.fast`). |
| **Public Zig API & Config** | Partial | Missing `rasterAdvanced*`, `maths` exports, solver/hull tuning structs, `max_channels`/`max_registers`; many `RasterConfig` fields silently ignored. |
| **Diagnostics & Telemetry** | Missing | `report_perf` (`.bench`) and `report_console` completely unimplemented; no timing/counter capture or console reports. |
| **C ABI & Python/Cython** | Missing | No public C ABI (`c_riley`), shared library, or Python/Cython package. |
| **Tests, Verif & Benchmarks** | Partial | All 16 core demos migrated, but missing unit/ABI/config/input-verif/paper-verif suites and all 14 benchmark targets. |

---

## 2. Core Rendering & Multi-Mesh / Multi-Camera Behaviour

1. **No per-camera mesh/shader filtering (heterogeneous multi-camera scenes fail)**
   - **CPU (`riley.zig`, `initCameraMeshSelections`):** Selects only meshes that provide a shader compatible with each camera's `render_format` (e.g., a scene with both a `.mono` camera and an `.ir` camera where only some meshes define IR shaders).
   - **GPU (`rileygpu.zig:346-354`, `buildMeshGpuDesc`):** Iterates over *all* `active_meshes` for every camera and fails with `error.MissingMonoShader` if any mesh lacks a shader for that camera's `render_format`.
2. **IR shaders omitted from frame count calculation**
   - **CPU (`meshpipeline.zig:countFrames`):** Inspects `mono_direct`, `mono_pipe`, `ir_direct`, `ir_pipe`, `rgb_pipe`, and `multifield_pipe` (filtered by active cameras) when computing `frames_num`.
   - **GPU (`validateinput.zig:68-98`):** Only checks `disp`, `mono_direct`, `mono_pipe`, `rgb_pipe`, and `multifield_pipe`. Time-varying fields in `ir_direct` or `ir_pipe` are **not** counted toward `frames_num`, causing multi-frame IR-only renders to truncate to 1 frame.
   - Additionally, GPU counts frames from *all* meshes/pipes even if no camera uses that format, whereas CPU counts only shaders selected by at least one camera.
3. **`calcAllFramesImageDims` behaviour differences**
   - **CPU (`riley.zig:215-248`):** Validates scene counts, non-zero pixel dimensions, and that every camera has at least one compatible mesh shader, then computes `num_fields` from `countOutputFields` (selected camera/mesh pairs). Does not require `out_dir_path` or scan array payloads.
   - **GPU (`rileygpu.zig:228-242`):** Delegates to `validateSceneInputs`, which runs `luca.validatearrays.checkRenderArrs(meshes)` (an expensive full payload scan) when `config.validation != .off`, and uses a synthetic `"."` path for `.disk`/`.both`.
4. **Synchronous disk output only (`OutputConfig` ignored)**
   - **CPU (`saveoverlap.zig`):** Supports overlapped asynchronous disk saving (`config.output.disk_save_overlap`) with a configurable frame buffer pool (`config.output.save_frame_buff_count`).
   - **GPU (`rileygpu.zig:371-387`):** Ignores `disk_save_overlap` and `save_frame_buff_count`; every frame is saved synchronously on the main thread after device-to-host readback.

---

## 3. Shaders, Textures, Function Shaders & Procedural Speckles

1. **Multi-channel dynamic textures (`tex_multi_u8`, `tex_multi_u16`, `tex_multi_f`) unsupported**
   - **CPU (`meshpipeline.zig:621-642`, `shaderpipekernels.zig`):** Supports arbitrary-channel `TexDataDyn` textures in `ShaderPipe` via `TexMultiKernel`, converting `u8`/`u16` to `F` and applying per-texture scaling.
   - **GPU (`rileygpu.zig:848-891`, `applyPipeSourceDesc`):** Falls into `else => return error.UnsupportedShaderType` for `.tex_multi_u8`, `.tex_multi_u16`, and `.tex_multi_f`.
2. **`FuncInput.scaling` and `FuncChannel.scaling` silently ignored**
   - **CPU (`meshpipeline.zig:552-586`):** Computes `luca.imageops.getScaleFactors(input.scaling, null, .{ .min = 0, .range = 1 })` and folds `factors.mul` / `factors.add` into `scale_mul` and `scale_add` alongside `output_gain` and `output_offset`.
   - **GPU (`rileygpu.zig:948-956`, `applyFuncDesc`; `shaderkernels_hip.hpp`):** Never reads `func_inp.scaling` (or `fch.scaling` in `func_multi`). Only `output_gain` and `output_offset` are applied. Any function shader using `.auto`, `.manual`, `.frac`, or `.fixed` scaling will produce wrong values on GPU.
3. **`sinusoidal_approx` uses exact `sin`/`cos` instead of CPU approximation**
   - **CPU (`luca.shaderfunc`):** Provides `.sinusoidal_approx` as a distinct fast approximation builtin.
   - **GPU (`rileygpu.zig:994-1015`, `shaderkernels_hip.hpp:336-359`):** Maps both `.sinusoidal` and `.sinusoidal_approx` to `RILEY_HIP_SHADER_SINUSOIDAL` using standard device `sin()`/`cos()`. (Usually more accurate, but may differ slightly from CPU `.sinusoidal_approx` gold outputs.)
4. **Procedural speckle build-time evaluator options missing**
   - **CPU (`buildoptions.zig`, `buildconfig.zig`):** Exposes `-Denable-all-evaluators` and `-Dspeckle-mask-samples-per-cell={8,12,16}` for mask/classified-indexed speckle evaluators.
   - **GPU (`speckleops_hip.hpp`):** Implements only the direct hash-based evaluator (Disk, Gaussian, Perlin with 1/4/9 neighbourhood); experimental evaluator overrides and mask resolution options are not present.
5. **ShaderPipe `normalise` stage zero-length guard & `expression` resolver edge cases**
   - **CPU (`buildconfig.zig`, `luca.shaderpipe`):** Guards vector normalisation against `NormalTol.normalise_magnitude` (`1e-12` in `f64`, `1e-8` in `f32`).
   - **GPU (`shaderkernels_hip.hpp:542-555`):** Checks `sq > 0.0` instead of `NormalTol.normalise_magnitude`, which can amplify near-zero denormal noise.
   - **GPU (`shaderpipe_hip.hpp:305-311`, `RILEY_HIP_OP_STORE`):** Stores `stack[0]` and resets `depth = 0`, assuming the stack always has depth 1 at store time (no bounds check against `RILEY_HIP_PIPE_MAX_STACK`).
6. **Projected normals computed on CPU host, only for `.lambertian_normal_z`**
   - **GPU (`rileygpu.zig:1061-1169`, `prepareProjectedNormals`):** Transforms all mesh nodes on the CPU and calls `luca.normals.prepVisNormals` on the host every frame for every mesh using `.lambertian_normal_z`, then uploads `[elem * N][3]` to the GPU. This duplicates host-side projection work and does not run on the GPU.

---

## 4. Geometry, Visibility, Culling & Solver Kernels

1. **`tri3opt` lacks fixed-point rasterisation path**
   - **CPU (`buildconfig.zig:Tri3FixedConfig`, `geometrykernels.zig:Tri3OptKernel`):** Implements a dedicated fixed-point integer edge-function kernel (`i64`/`i128` in `f64`, `i32`/`i64` in `f32`) for `tri3opt` (and rejects `tri3opt` with non-none distortion).
   - **GPU (`rasterengine_hip.hpp:48-52`, `rasterfrontend_hip.hpp:185`):** Treats `RILEY_HIP_MESH_TRI3OPT` identically to `RILEY_HIP_MESH_TRI3` (floating-point `solve_tri3_hyperb`), and does not reject `tri3opt` with distortion.
2. **Build options `-Dnewton-solver` and `-Dtol-tuning` are ignored by HIP kernels**
   - **CPU (`buildconfig.zig`, `newton_*.zig`):** Applies `newton_solver` (`.fast` vs. `.robust`) and `tol_tuning` (`.accurate` vs. `.fast`, e.g., `norm_resid = 3e-10`, `distort.resid = 5e-11`) inside the Newton and distortion solvers.
   - **GPU (`build.zig:94-110`, `geometrykernels_hip.hpp:16-43`, `cameramodels_hip.hpp:244-249`):** `build.zig` parses `-Dnewton-solver` and `-Dtol-tuning` into Zig `build_options`, **never passes them to `hipcc` or the C ABI**, and `TolParams<T>` / `distort_inv_norm` hardcode `accurate` `f64`/`f32` constants.
3. **`SolverMode.multiroot_robust` is not differentiated from `multiroot_fast`**
   - **CPU (`rasterconfig.zig:multirootProgressRule`, `newton_*.zig`):** In `f64` fast-Newton mode, `.multiroot_robust` enables `NewtonProgress` stagnation/checkpointing (`guaranteed_iters = 16`, `checkpoint_window = 8`, `min_improvement = 0.25`) and full recovery.
   - **GPU (`rasterengine_hip.hpp:141-143`):** Only checks `camera.solver_mode != RILEY_HIP_SOLVER_SINGLEROOT`; `RILEY_HIP_SOLVER_MULTIROOT_FAST` and `RILEY_HIP_SOLVER_MULTIROOT_ROBUST` execute the exact same code path.
4. **Missing Bernstein/SolZhu patch certificate & subdivision multi-root hull**
   - **CPU (`patchcertificate.zig`, `hullmultiroot.zig`, `rasterconfig.zig:SolverTuningMultiroot`):** Uses Bernstein control-net subdivision and the SolZhu injectivity certificate (`MultirootPatchCertificate`: `.bernstein` vs. `.bernstein_solzhu`) to certify injective sub-patches, prune non-overlapping sub-patches, and seed Newton solves with minimal attempts.
   - **GPU (`geometrykernels_hip.hpp:314-444`):** Does not implement `patchcertificate` or `hullmultiroot`. Instead, `solve_high_ord_multiroot` runs a brute-force fixed seed bank + 5×5 (quad) or 5-level triangular (tri6) grid (up to 42 Newton solves per subpixel per element).
5. **Conservative biquadratic (`quad8`/`quad9`) facing classification**
   - **CPU (`elemfacing.zig:classifyBiquadratic`):** Evaluates the exact Bernstein coefficients of the perspective Jacobian determinant of the biquadratic patch.
   - **GPU (`elemfacing_hip.hpp:197-262`):** Tests all 16 tangent cross-products against all 9 control points conservatively. This is safe (false negatives route to `FACING_UNCERTAIN` → multi-root), but can over-classify front-facing curved quads as multi-root compared to CPU, impacting performance and potentially changing solver paths under `.singleroot`.
6. **Missing single-root adaptive hull, edge-function mode, and Newton seed policies**
   - **CPU (`hulladaptive.zig`, `rasterconfig.zig:SolverTuningOneRoot`):** Supports:
     - `SingleRootHullConfig` (`mode`: `.off`, `.on_binning_only`, `.on_binning_and_pre_newton`; `fallback`: `.none`, `.convex`; `nodal_bbox_padding_fraction`).
     - `EdgeFunMode` (`.on_the_fly` vs. `.pre_calc`).
     - `NewtonSeedMode` (`.centroid` vs. `.hull`) and `NewtonSeedReuse` (`.off` vs. `.last_conv`).
   - **GPU (`rasterfrontend_hip.hpp`, `rasterengine_hip.hpp`):** None of these are exposed or implemented. GPU uses the AABB of Bernstein control points (+ `±1.0 px` padding for non-`quad4` elements) for binning and pre-Newton rejection, and always seeds single-root Newton from the element centroid.
7. **Depth tie-breaking convention**
   - **GPU (`rasterengine_hip.hpp:163-173`):** Because `scatter_tile_elems_kernel` uses `atomicAdd`, tile element lists are unordered; GPU breaks depth ties within `DEPTH_BUFF_INV_Z_CMP` deterministically by keeping the **higher** `(mesh_idx, elem_idx)` pair. Verify this matches CPU's deterministic traversal order if exact tie-breaking parity is required on coplanar overlapping elements.

---

## 5. Camera, Distortion & PSF Pipeline

1. **Distorted element bounding boxes do not intersect `ideal_sensor_bounds`**
   - **CPU (`rasterfrontend.zig:97-105`):** Computes `const walk = ideal_bounds.intersect(ideal_sensor) orelse return null;` before forward-distorting edge samples. This prevents elements extending far outside the camera frustum from entering non-injective / foldback regions of polynomial or Brown-Conrady distortion models.
   - **GPU (`rasterfrontend_hip.hpp:268-305`):** Forward-distorts the perimeter of the unclamped `ideal_bounds` directly. Elements extending outside the valid distortion domain can produce folded or blown-up screen-space bounding boxes.
2. **Distorted edge sampling ignores `config.advanced.distortion.edge_spacing_px`**
   - **CPU (`rasterfrontend.zig:101`):** Samples edges adaptively via `luca.distortbounds.sampleRectEdges(camera, walk, edge_spacing_px)`.
   - **GPU (`rasterfrontend_hip.hpp:274`):** Hardcodes `constexpr int SAMPLES = 16` along each of the 4 AABB edges and pads by `±1.0 px`, completely ignoring `config.advanced.distortion.edge_spacing_px`. Large strongly distorted elements may under-sample curved edges.
3. **Missing `RasterTuning.raster_halo_px_override`**
   - **CPU (`rasterconfig.zig:95`):** Allows overriding the raster halo in pixels via `config.advanced.raster.raster_halo_px_override`.
   - **GPU (`rasterconfig.zig`, `hip_backend.zig`):** Field does not exist in `RasterTuning`; halo is always taken solely from `camera.prep_psf.halo_px`.
4. **PSF subpixel buffer ignores `BufferMode` and always allocates full-frame subpixel buffers**
   - **CPU (`rasterengine_tileloc.zig`, `rasterengine_globbuff.zig`, `subpxframe_globbuff.zig`):** Supports `.tile_local` (halo-padded per-tile scratch), `.global_subpx_full`, and `.global_subpx_stripe` (memory-bounded horizontal stripes with configurable `global_subpx_tile_size_*` and `global_subpx_stripe_size_*`).
   - **GPU (`riley_hip.hip:818-920`):** Ignores `config.advanced.raster.buffer_mode`. Whenever `psf_mode != RILEY_HIP_PSF_NONE`, GPU allocates a **full-frame** padded subpixel buffer (`out_channels * (W + 2*halo) * S * (H + 2*halo) * S * sizeof(T)`) plus a second full-height temp buffer for separable PSFs. For high-resolution multi-channel cameras with large `sub_sample` (e.g., 2048×2048 × 8×8 SSAA × 3ch × f64 ≈ 6+ GB), this can exceed GPU VRAM and fail with `OutOfMemory`.

---

## 6. Input Validation & Error Handling

CPU `validateinput.zig` is **1,458 lines** with **~75 distinct `InputValidationError` variants** and three strict tiers (`.off`, `.fast`, `.full`). GPU `validateinput.zig` is **119 lines** with only ~6 basic checks.

### Inverted `.fast` vs. `.full` semantics
- **CPU (`riley.zig:399-431`):**
  - `.off`: skips all checks, computes minimal summary.
  - `.fast`: runs all metadata, shape, config, camera, shader-pipe, and cross-object checks **without** scanning large array payloads.
  - `.full`: runs `.fast` **plus** `luca.validatearrays.checkRenderArrs(meshes)` (scans node/connect/field/UV/texture arrays for NaN/Inf/out-of-bounds indices).
- **GPU (`validateinput.zig:43-45`):**
  - Runs `luca.validatearrays.checkRenderArrs(meshes)` whenever `config.validation != .off` (so `.fast` pays the full payload-scan cost!), while skipping almost all of CPU's `.fast` metadata checks.

### Specific missing validation checks on GPU
- **Camera checks:**
  - `pixels_size` finite & `> 0` (`InvalidCameraPixelSize`).
  - `focal_length` finite (GPU only checks `<= 0.0`, which misses `NaN` — `InvalidCameraFocalLength`).
  - `background_value` finite (`InvalidBackgroundValue`).
  - `pos_world` / `roi_cent_world` finite and separated by `>= 1e-6` (`InvalidCameraRoi`).
  - `rot_world.matrix` finite, unit-length rows, orthogonal, `det ≈ +1` (`InvalidCameraRotation`).
  - `distort` parameter validity (`InvalidCameraDistort`).
  - `psf` parameter validity (`InvalidCameraPsf`).
  - `render_format.multifield` in `1..max_channels` (`InvalidRenderFormatChannels`).
  - `output_files` non-empty when saving to disk, valid `scaling`, valid `file_bits`/`adc_bits`/`packing` per format, no duplicate formats, no RGB TIFF (`InvalidImageSaveOpts`).
- **Mesh & scene checks:**
  - `coords` non-empty, `cols_num == 3`, contiguous length (`ZeroCoordinateCount`, `InvalidCoordinateDimensions`).
  - `connect` non-empty, `cols_num == mesh_type.getNodesNum()`, contiguous length (`ZeroElementCount`, `InvalidConnectivityDimensions`).
  - `disp` 3D shape `(frames, nodes, 3)` (`InvalidDisplacementDimensions`).
  - `subtess_divs > 0` and not used on `tri3`/`tri3opt` (`InvalidSubtessDivs`, `UnsupportedSubtessMeshType`).
  - `tri3opt` prohibited with non-none distortion (`DistortNotSuppedWithTri3Opt`).
  - At least one shader defined per mesh (`InvalidShaderPipe`), no duplicate `mono_direct`+`mono_pipe` or `ir_direct`+`ir_pipe` (`DuplicateShaderFormat`), every camera has at least one compatible mesh (`NoCompatibleShader`), direct shader requires 1-channel camera (`UnsuppedImageModeFieldCount`).
- **Shader & ShaderPipe checks:**
  - `pipe.stages.len` in `1..max_stages`, register-before-use tracking (`RegistersWritten`), register index `< max_registers`, valid `grey_to_emissivity`/`clamp`/`affine_map`/`lut_map`/`blend`/`normalise` parameters, `pipe.resolver.validate(...)` (`InvalidShaderPipe`).
  - Nodal/elem field dimensions, texture dimensions & sampler config, speckle UV layout/bit depth/scaling/params, func shader UVs/params/scaling/gain/offset (`InvalidNodalFieldDimensions`, `InvalidElemFieldDimensions`, `InvalidTextureDimensions`, `InvalidTexSampleConfig`, `InvalidFuncShaderParams`, `InvalidShaderBitDepth`, `InvalidScalingBounds`, `MissingUvs`, etc.).
- **Config & output naming checks:**
  - `luca.imageio.validateOutputNameFormat(config.output_name_format)` and presence of `{camera}`, `{frame}`, `{field}` placeholders when counts > 1 (`InvalidOutputNameFormat`).
  - `RasterConfig` bounds (`tile_size_min/max/override`, `edge_spacing_px`, `save_frame_buff_count`, `parallel.threads > 0`).
  - `images_arr` required for `.memory`/`.both` and rejected when mismatched (`InvalidOutputBuff`).

---

## 7. Public Zig API & Configuration Surface

1. **Entry point names & missing advanced entry points**
   - GPU exports `rasterGPU` and `rasterIntoGPU` (vs. CPU `raster` and `rasterInto`).
   - Missing `rasterAdvanced`, `rasterAdvancedInto`, and `RasterAdvancedOptions` (needed for `bench_capture` and `end_to_end_capture`).
2. **Missing `maths` namespace exports**
   - CPU `api/maths.zig` exports `Vec2F`, `Vec2T`, `Vec3T`, `Vec2Ops` (`cross2`, `cross3`), `Vec3Ops`, `Mat22F`, `MatSlice`, `MappedNDArray`.
   - GPU `rileygpu.zig` `maths` omits all of those (and exports `Scal`, `VecStack`, `MatStack`, `MatView`, `initVec3`, `initVec4` instead).
3. **Missing top-level public constants & types**
   - Missing `max_channels` and `max_registers`.
   - Missing solver/hull configuration types: `SolverTuningOneRoot`, `SolverTuningMultiroot`, `MultirootPatchCertificate`, `SingleRootHullMode`, `SingleRootHullConfig`, `AdaptiveHullFallback`, `EdgeFunMode`, `NewtonSeedMode`, `NewtonSeedReuse`, `AdvancedThreading`.
4. **`RasterConfig` fields present in struct but silently ignored on GPU**
   - `render_mode` (`.in_order` vs. `.offline`)
   - `parallel` (`.auto`, `.serial`, `.threads`)
   - `output.disk_save_overlap`, `output.save_frame_buff_count`
   - `report_perf`, `report_console`
   - `advanced.raster.tile_size_min`, `advanced.raster.tile_size_max` (GPU hardcodes default `16` and clamps `tile_size` to `1..32` in `riley_hip.hip:512`)
   - `advanced.raster.buffer_mode`
   - `advanced.distortion.edge_spacing_px`
5. **Missing `docs` build step**
   - CPU `build.zig` provides `zig build docs` to generate Zig autodoc from `api.zig`. GPU `build.zig` has no `docs` step.

---

## 8. Diagnostics, Performance Reporting & Benchmarking

1. **Performance reporting (`report.zig`, `rasterreport.zig`) completely absent**
   - CPU implements `ReportMode.bench` and `report_console = true` with detailed per-frame and end-to-end timing breakdowns (`FrameTimes`, `GeomTimes`, `GlobalSubpxTimes`, `GlobalSubpxStats`, `EndToEndTimes`), solver/tiling/depth/shading counters (`BenchLog`, `CoherentStats`), programmatic capture (`FrameBenchCapture`), and formatted console summaries (`standardReport`, `globalSubpxStandardReport`, `printRenderSummary`).
   - GPU accepts `report_perf` and `report_console` in `RasterConfig` but produces no timings, counters, or console output.
2. **No benchmark suite**
   - CPU `build.zig` defines 14 benchmark targets (`bench-speckle-evaluators`, `bench-dicuq`, `bench-fullraster`, `bench-tiltraster`, `bench-geom`, `bench-sphere2000`, `bench-sphere2000zoom`, `bench-thread-geom`, `bench-dist-psf`, `bench-multiroot-raster`, `bench-multiroot-meshes`, `bench-buffer-psf`, `bench-cylinder-tess-acc`, `bench-cylinder-tess-rend`) plus `install-bench-bins`.
   - GPU has **no** benchmark targets.
3. **No invalid-Jacobian diagnostic tool**
   - CPU has `diag-badjac` (`src/diag_badjac.zig`); GPU has none.

---

## 9. C ABI, Python / Cython Bindings & Packaging

1. **No public C ABI or shared library**
   - CPU provides `src/riley/zig/c_riley.zig`, `src/riley/cython/riley.h`, `libriley.so` / `libc_riley.so` (`python-library` build step), and `test-c-abi` (layout verification via `c_abi_layout.c`).
   - GPU has only an internal `riley_hip.h` C shim between Zig and HIP; it does not export a public C ABI or build a shared library.
2. **No Python / Cython bindings or Python utilities**
   - CPU provides `src/riley/cython/` (Cython wrapper), `src/riley/python/` (`exodusio.py`, `meshio.py`, `meshconv.py`, `meshconst.py`, `sceneops.py`, `textureio.py`), `src/riley/pydemos/`, and `src/riley/pytests/`.
   - GPU is Zig-only and has no Python/Cython layer.

---

## 10. Test, Verification & Demo Coverage Gaps

- **Demos:** All 16 core Riley demos (`demo00`–`demo10`, including procedural and rabbit variants) are migrated to GPU, plus 2 GPU-specific demos (`demo00_quickstart_gpu`, `demo01_nodal_elem_gpu`). Missing from GPU `build.zig`:
  - `check-bench-cylinder-tess`
  - `demos-check` (compile-only check for all demos)
  - `test-demo-cli` (CLI `--help` / invalid-arg verification for procedural demos)
  - `paper-capability-renders` (`--paper` / `--smoke` capability runs)
- **Build-level test suites missing on GPU:**
  - `test-unit` (gold-independent unit & integration tests)
  - `test-public-api` (compile-check of public API surface)
  - `test-c-abi`
  - `test-configs` (matrix across precision × evaluator configs)
  - `test-procedural-speckles` & `test-speckle-benchmark`
  - `paper-verif` (cases 1–6: solver, silhouette, AA convergence, depth, distortion roundtrip, distorted silhouette) and standalone `verif_atof_driver`
  - `gen-gold-*` generators (expected if CPU remains the gold oracle)
- **Individual `src/tests/` coverage gaps on GPU:**
  - Missing GPU equivalents for: `test_full_input_verif.zig`, `test_full_image_output.zig`, `test_full_camera_io.zig`, `test_full_dist_frontend.zig`, `test_full_hull.zig`, `test_full_tiling.zig`, `test_full_ssaa_pxmap.zig`, `test_full_scene_camera_threads.zig`, `test_uv_normals.zig`, `test_luca_io.zig`, `test_procedural_speckles_integration.zig`, `test_basic_shaderpipe.zig`, `test_distort_frontend.zig`, `test_verif_solver.zig`, `test_verif_silhouette.zig`, `test_verif_depth.zig`, `test_verif_multiroot.zig`, `test_verif_distortion_roundtrip.zig`, `test_verif_atoc.zig`, `test_verif_render.zig`.

---

## 11. Intentional CPU-vs-GPU Architectural Differences

The following items exist in `~/riley-raster` specifically for CPU execution and are **intentionally different** on the HIP GPU architecture (not feature bugs, though some have performance or memory implications worth tracking):

1. **CPU SIMD vs. GPU SIMT**
   - CPU has `-Dsimd={on,off}`, `-Dsimd-vector-width`, `vecsimd.zig`, `*_scalar.zig` / `*_simd.zig` dual kernel paths, and `TexSIMDPolicy`.
   - GPU executes in SIMT wavefronts via HIP kernels; CPU SIMD flags and dual scalar/SIMD codepaths do not apply.
2. **CPU Threading & Render-Group Scheduling vs. GPU Kernel Grids**
   - CPU has `ParallelConfig`, `AdvancedThreading`, `GeometrySchedulingMode` (`.spread`, `.pack`, `.auto`), `luca.rendergroups.RenderGroup`, `scalingpolicy.zig`, `getThreadedIo`, and `RenderMode` (`.in_order` vs. `.offline` multi-threaded frame dispatch).
   - GPU parallelises across pixels/nodes/elements in HIP thread blocks/grids on the device. (Host-side multi-stream or multi-GPU scheduling could eventually use `RenderMode` / `ParallelConfig`, but CPU thread-group policies do not directly apply.)
3. **`SubPixelCenterMap` (`full_in_mem` vs. `per_tile`)**
   - CPU caches undistorted subpixel coordinates either for the whole frame (`full_in_mem`) or per tile (`per_tile`) to amortise Newton distortion inversion across overlapping elements.
   - GPU computes `distort_inv_norm` on-the-fly once per subpixel inside `shade_subpixel` (before looping over elements in the tile), avoiding large subpixel coordinate tables in VRAM.
4. **Tile-Local Scratch Resolve vs. Direct Per-Pixel Accumulation**
   - For `psf == .none`, CPU rasterises into a tile-local subpixel scratch buffer (`scratchresolve_*.zig`) and then resolves down to pixels.
   - GPU accumulates subpixels directly in registers per pixel thread inside `raster_tiles_kernel`, requiring no intermediate subpixel buffer when PSF is inactive. (As noted in Section 5, however, the PSF path currently allocates a full-frame subpixel buffer and may need GPU-side striping or tile-local shared-memory halos for very large scenes.)
5. **Per-Frame Device Buffer Lifecycle (Performance Note)**
   - Currently `riley_hip.hip:run_raster_frame` allocates, uploads, and frees all static mesh buffers (`coords_ref`, `connect`, `uv_coords`, `tex_data`, `shader_pipe` LUTs) on **every frame** and **every camera**. CPU pre-builds `MeshStatic` once across all frames and cameras (`riley.zig:329`). While functionally equivalent, persisting static GPU buffers across frames/cameras is a major architectural optimisation opportunity.
