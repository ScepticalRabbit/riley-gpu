# Riley GPU — Feature Parity & Porting TODO

Tracks features completed and remaining to bring `riley-gpu` to full parity with CPU `riley-raster`.

---

## Completed

- [x] **Pinned `luca` + `lagomath` Dependency (Exact Riley Parity)**:
  - Pinned `luca-render` (`v2026.12.3`) in `build.zig.zon` and `build.zig` (inheriting `lagomath` through `luca`, identical to CPU `riley-raster`)
  - Removed duplicated Zig `luca`/`lagomath` subsets; `rasterGPU`, `rasterIntoGPU`, and `calcAllFramesImageDims` share the exact same `luca.CameraInput`, `luca.MeshInput`, and `luca.lagomath.NDArray(F)` signatures as CPU Riley
  - Core engine uses `luca.` and `lm.` aliases; demos use `const rgpu = @import("rileygpu");`
  - Input validation delegates to `luca.validatearrays.checkRenderArrs` and `luca.imageops.validateImageBatchArray`
  - Full Luca I/O (`imageio` BMP/TIFF/FIMG/PPM/CSV, `meshio`, `uvio`, `cameraio`, `normals`, `sceneops`, `cameraframeops`) wired directly
- [x] **HIP Build & Core Integration**:
  - `build.zig` compiles `riley_hip.hip` via `hipcc --offload-arch=<gpu-arch>`, translates `riley_hip.h` via `b.addTranslateC`, and links `libamdhip64`
  - Supports `-Dprecision=f64|f32`, `-Dgpu-arch=<arch>`, `-Drocm-path=<path>`, and `-Dfull-gold-dir=<path>` (defaults to `../riley-raster/gold`)
  - GPU device math/primitives isolated in `src/rileygpu/hip/lagomath_hip.hpp` and `src/rileygpu/hip/luca_hip.hpp`
- [x] **All 5 Element Topologies, Sub-Tessellation & Solvers**:
  - `tri3`, `tri3opt`, `tri6`, `quad4`, `quad8`, `quad9`
  - Sub-tessellation (`MeshInput.subtess_divs` via `luca.meshsubtess.preprocessMeshes`)
  - Analytic `tri3` barycentric solver + single-root & multi-root Newton-Raphson solvers
  - Exact Bernstein control points & element facing classification (`elemfacing_hip.hpp`)
  - Multi-seed multi-root fold solver (`multiroot_fast` & `multiroot_robust`) with deterministic `(mesh_idx, elem_idx)` depth tie-breaking
- [x] **Camera Distortion & Point Spread Functions (PSF) on GPU**:
  - All 5 distortion models (`BrownCon`, `BrownConExt` with Scheimpflug tilt, `PolyMap`, `BrownConPoly`, `BrownConExtPoly`)
  - Forward-distorted AABB edge sampling and per-subpixel GPU undistortion
  - All PSF modes (`pixel_box`, `gaussian` separable & non-separable, `anisotropic_gaussian`) with subpixel halo rasterisation and GPU separable/2D convolution + downsample (`rasterengine_hip.hpp`)
  - All 6 `featurezoo` cameras enabled (including cameras 2, 3, and 4 with Gaussian & anisotropic Gaussian PSF)
- [x] **All Shaders, Textures, UVs, Normals, Multi-Stage ShaderPipe & Procedural Speckles**:
  - Multi-channel output (`1..8` channels: `.mono`, `.ir`, `.rgb`, `.multifield`)
  - All 9 function builtins (`constant`, `linear`, `quadratic`, `sinusoidal`, `sinusoidal_approx`, `checker`, `checker_smooth`, `lambertian_normal_z`, `eggbox`) in both mono and RGB across `.para`, `.uv`, `.world_reference`, `.world_deformed`, plus `FuncMultiInput`
  - Nodal & per-element shaders (mono, RGB, multifield) with `ScaleStrategy` (`.none`, `.auto`, `.fixed`, `.frac`) and `ScaleOver` (`.within_frames`, `.over_frames`)
  - All 3 UV layouts (`UVInput.nodal`, `UVInput.elemental`, `UVInput.indexed`)
  - All 8 texture samplers (`nearest`, `linear`, `cubic_catmull_rom`, `cubic_mitchell_netravali`, `cubic_bspline`, `lanczos2`, `lanczos3`, `quintic_bspline`) in both `.direct` and `.lut_lerp` modes with tap-weight normalisation (`textureops_hip.hpp`)
  - Full GPU multi-stage `ShaderPipe` (`shaderpipe_hip.hpp`): 3×16 register file, all 7 stage types (`.shader`, `.grey_to_emissivity`, `.clamp`, `.affine_map`, `.lut_map`, `.blend`, `.normalise`), all 8 resolvers (`.identity`, `.sum`, `.modulate`, `.weighted_sum`, `.greybody_bolometric`, `.greybody_band`, `.greybody_band_apparent_c`, `.expression` stack VM), and LUT forward/inverse monotonic sampling
  - Full GPU procedural speckles (`speckleops_hip.hpp`): `Disk2DParams` (hard & soft), `Gaussian2DParams`, `Perlin2DParams` (hard & smooth) with bit-exact Wyhash + SplitMix64 occupancy matching Luca CPU `speckleops.Kernel`
- [x] **Verification, Basic & Full Parity Suites Passing (`f64` and `f32`)**:
  - [x] `zig build test-verif-basic` (`test_verif_visibility`, `test_verif_elements`, `test_verif_material`, `test_verif_fold_gate`, `test_verif_distortion_oracle`, `test_basic_oneelem` 30 cases, `test_basic_twoshapes` 65 cases, `test_basic_featurezoo` all 6 mono + 2 RGB cameras)
  - [x] `zig build test-full` against `../riley-raster/gold`:
    - [x] `test_full_dist_psf` (80 distortion × PSF × SSAA cases vs `full_dist_psf` gold)
    - [x] `test_full_shaderpipe` (all 5 element types vs `full_shaderpipe` gold + expression VM + IR greybody apparent-°C pipeline)
    - [x] `test_full_texture_shader` (all 8 samplers × direct/LUT lerp vs `full_texture` gold + all 9 builtins mono & RGB vs `full_shader` gold + `nodal`/`elemental`/`indexed` UVs)
    - [x] `test_full_speckles_extras` (GPU procedural speckles vs Luca CPU + tile-size invariance + `subtess_divs` + BMP/TIFF/FIMG disk output)

  - [x] `zig build test-demos` (all 16 migrated Riley demos, 251 output files verified against CPU Riley `../riley-raster/out/demo*`)

---

## Remaining Items (Optional / Polish / Performance Phase)

### 1. Exact Silhouette Parity (Adaptive Bézier Hull Subdivision)
- [ ] Port `MultirootPatchCertificate.bernstein_solzhu` and adaptive Bézier sub-patch subdivision for folded/grazing curved silhouettes (eliminates the single grazing silhouette subpixel diff on `featurezoo cam3` and `scene0_modulate_tri6 frame1`)

### 2. Minor Coverage & Convenience Extras
- [ ] Nearest-LUT texture mode (`.lut` without lerp) and `TexDataDyn` dynamic-channel textures
- [ ] Standalone verification drivers (`test_verif_solver`, `test_verif_atoc`, `test_verif_distortion_roundtrip`, `test_verif_multiroot`) and negative-path input validation suite (`test_full_input_verif`)

### 3. GPU Performance & Telemetry (Next Phase — see `log/todo_riley_perf.md`)
- [ ] Per-stage GPU timing capture (`report.zig` / `hipEvent_t`)
- [ ] Persistent VRAM workspace caching across frames/cameras (avoid per-frame `hipMalloc`/`hipFree` and static mesh re-uploads)
- [ ] GPU-side prefix sum (eliminate host roundtrip for tile counts/offsets) and async streams
