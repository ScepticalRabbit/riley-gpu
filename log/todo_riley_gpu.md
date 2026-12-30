# Riley GPU — Feature Parity & Porting TODO

Tracks features completed and remaining to bring `riley-gpu` to full parity with CPU `riley-raster`.

---

## Completed

- [x] **Pinned `luca` + `lagomath` Dependency (Exact Riley Parity)**:
  - Pinned `luca-render` (`v2026.12.3`) in `build.zig.zon` and `build.zig` (inheriting `lagomath` through `luca`, identical to CPU `riley-raster`)
  - Removed duplicated Zig `luca`/`lagomath` subsets; `rasterGPU`, `rasterIntoGPU`, and `calcAllFramesImageDims` share the exact same `luca.CameraInput`, `luca.MeshInput`, and `luca.lagomath.NDArray(F)` signatures as CPU Riley
  - Full Luca I/O (`imageio` BMP/TIFF/FIMG/PPM/CSV, `meshio`, `uvio`, `cameraio`, `normals`, `sceneops`, `cameraframeops`) wired directly
- [x] **HIP Build & Core Integration**:
  - `build.zig` compiles `riley_hip.hip` via `hipcc --offload-arch=<gpu-arch>`, translates `riley_hip.h` via `b.addTranslateC`, and links `libamdhip64`
  - Supports `-Dprecision=f64|f32`, `-Dgpu-arch=<arch>`, and `-Drocm-path=<path>`
  - GPU device math/primitives isolated in `src/rileygpu/hip/lagomath_hip.hpp` and `src/rileygpu/hip/luca_hip.hpp`
- [x] **All 5 Element Topologies & Solvers**:
  - `tri3`, `tri3opt`, `tri6`, `quad4`, `quad8`, `quad9`
  - Analytic `tri3` barycentric solver + single-root & multi-root Newton-Raphson solvers
  - Exact Bernstein control points & element facing classification (`elemfacing_hip.hpp`)
  - Multi-seed multi-root fold solver (`multiroot_fast` & `multiroot_robust`)
- [x] **Camera Distortion (Host & GPU)**:
  - All 5 distortion models (`BrownCon`, `BrownConExt` with Scheimpflug tilt, `PolyMap`, `BrownConPoly`, `BrownConExtPoly`)
  - Forward-distorted AABB edge sampling and per-subpixel GPU undistortion
- [x] **Multi-Channel, Normals, UVs & GPU Textures**:
  - Multi-channel output (`1..8` channels: `.mono`, `.rgb`, `.multifield`)
  - Function shaders: `constant`, `linear`, `checker` (mono & RGB), `eggbox`, `lambertian_normal_z` (`.exact` and `.avg` normals via `luca.normals`) across `.para`, `.uv`, `.world_reference`, `.world_deformed`
  - Nodal & per-element shaders (mono, RGB, multifield) with `ScaleStrategy` (`.none`, `.auto`, `.fixed`, `.frac`) and `ScaleOver` (`.within_frames`, `.over_frames`)
  - GPU texture shaders (`u8`, `u16`, `F`; mono & RGB) with `nearest`, `linear`, `cubic_catmull_rom` (`.direct` and `.lut_lerp` 1024-entry LUT)
- [x] **Verification & Basic Gold Suites Passing (`zig build test-verif-basic`)**:
  - [x] `test_verif_visibility` (all 5 element types + seam/winding)
  - [x] `test_verif_elements` & `test_verif_material` (perspective-tilted 3D analytic nodal reprojection)
  - [x] `test_verif_fold_gate` (1,196 analytic multi-root fold probes against `gold/verif/fold_*.csv`)
  - [x] `test_verif_distortion_oracle` (all oracle CSVs + GPU distorted `quad8` reprojection)
  - [x] `test_basic_oneelem` (all 30 deformed single-element cases vs `gold/basic/oneelem_*/*.fimg`)
  - [x] `test_basic_twoshapes` (all 65 cube+sphere shader/texture/normal cases vs `gold/basic/twoshapes_*/*.fimg`)
  - [x] `test_basic_featurezoo` (mixed 6-mesh mono `cam0/1/5` & RGB `cam0/1` with Brown-Conrady distortion vs `gold/basic/featurezoo_*/*.fimg`)

---

## Remaining for Complete Riley Feature Parity

### 1. Point Spread Functions (PSF)
- [ ] `GaussianPSF`, `AnisotropicGaussianPSF`, `SeparablePSF`, and tile/frame raster halo (`raster_halo_px`)
- [ ] Enable `featurezoo` cameras 2, 3, and 4 (which use Gaussian and anisotropic Gaussian PSF)

### 2. Multi-Stage Shader Pipe (`shaderpipe`, `shaderpipekernels`)
- [ ] GPU register file (`max_registers = 16`), stage evaluation (`.shader`, `.grey_to_emissivity`, `.clamp`, `.affine_map`, `.lut_map`, `.blend`, `.normalise`), and resolvers (`.identity`, `.sum`, `.weighted_sum`, `.program`, `.radiance_to_temp`)
- [ ] Port `test_basic_shaderpipe.zig` (`shaderpipe_sum_quad4`, `shaderpipe_ir_quad4`, and register/resolver checks)

### 3. Additional Shaders, Textures & Procedural Speckles
- [ ] Remaining function builtins (`quadratic`, `sinusoidal`, `sinusoidal_approx`, `checker_smooth`, `FuncMultiInput`)
- [ ] Additional texture samplers (`cubic_mitchell_netravali`, `cubic_bspline`, `lanczos2`, `lanczos3`, `quintic_bspline`), element-local UVs (`IndexTable`), and `TexDataDyn`
- [ ] Procedural speckle evaluators (`Disk2DParams`, `Gaussian2DParams`, `Perlin2DParams`, `sobol`)

### 4. Geometry Extras, Verification & Demos
- [ ] Sub-tessellation (`MeshInput.subtess_divs` via `luca.meshsubtess`), adaptive pre-Newton hulls (`SingleRootHullMode`), and `MultirootPatchCertificate.bernstein_solzhu`
- [ ] Remaining standalone verification drivers (`test_verif_solver`, `test_verif_atoc` silhouette/edge crossings, `test_verif_distortion_roundtrip`, `test_verif_multiroot`)
- [ ] Additional demos (`demo02a_rabbits_mono`, `demo03_dicuq`, `demo04_stereocal`, `demo05_cameramodels`)
- [ ] Per-stage GPU timing capture (`report.zig` / `hipEvent_t`) and persistent VRAM workspace caching
