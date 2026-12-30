# Riley GPU — Feature Parity & Porting TODO

Tracks features completed and remaining to bring `riley-gpu` to full parity with CPU `riley-raster`.

---

## Completed

- [x] HIP build integration in `build.zig` (`hipcc` -> `.o`, `b.addTranslateC` on `riley_hip.h`, `libamdhip64`, `-Dprecision=f64|f32`, `-Dgpu-arch`, `-Drocm-path`)
- [x] Isolated `lagomath` and `luca` Zig + HIP namespaces (`src/rileygpu/zig/lagomath/`, `src/rileygpu/zig/luca/`, `lagomath_hip.hpp`, `luca_hip.hpp`)
- [x] Public API facade & entry points in `src/rileygpu/zig/rileygpu.zig` (`rasterGPU`, `rasterIntoGPU`, `calcAllFramesImageDims`)
- [x] All 5 element topologies (`tri3`, `tri3opt`, `tri6`, `quad4`, `quad8`, `quad9`) — analytic `tri3` + single-root & multi-root Newton-Raphson solvers
- [x] Exact Bernstein control points & element facing classification (`elemfacing_hip.hpp`), multi-seed multi-root fold solver (`multiroot_fast` & `multiroot_robust`)
- [x] All 5 camera distortion models on both host & GPU (`BrownCon`, `BrownConExt` with Scheimpflug tilt, `PolyMap`, `BrownConPoly`, `BrownConExtPoly`) + distorted AABB edge sampling
- [x] Multi-channel output (`1..8` channels: `.mono`, `.rgb`, `.multifield`)
- [x] Function shaders: `constant`, `linear`, `checker` (mono & RGB), `eggbox`, `lambertian_normal_z` (`.exact` and `.avg` normals) across `.para`, `.uv`, `.world_reference`, `.world_deformed`
- [x] Nodal & per-element shaders (mono, RGB, multifield) with `ScaleStrategy` (`.none`, `.auto`, `.fixed`, `.frac`) and `ScaleOver` (`.within_frames`, `.over_frames`)
- [x] GPU texture shaders (`u8`, `u16`, `F`; mono & RGB) with `nearest`, `linear`, `cubic_catmull_rom` (`.direct` and `.lut_lerp` 1024-entry LUT) + pure-Zig BMP, 16-bit TIFF, UV CSV, and `.fimg` I/O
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

### 3. Additional Shaders, Geometry & Verification Cases
- [ ] Remaining function builtins (`quadratic`, `sinusoidal`, `sinusoidal_approx`, `checker_smooth`)
- [ ] Additional texture samplers (`cubic_mitchell_netravali`, `cubic_bspline`, `lanczos2`, `lanczos3`, `quintic_bspline`) and `TexDataDyn`
- [ ] Procedural speckle evaluators (`Disk2DParams`, `Gaussian2DParams`, `Perlin2DParams`, `sobol`)
- [ ] Sub-tessellation (`MeshInput.subtess_divs`), adaptive pre-Newton hulls (`SingleRootHullMode`), and `MultirootPatchCertificate.bernstein_solzhu`
- [ ] Remaining standalone verification drivers (`test_verif_solver`, `test_verif_atoc` silhouette/edge crossings, `test_verif_multiroot` unit invariants)
- [ ] Additional demos (`demo02a_rabbits_mono`, `demo03_dicuq`, `demo04_stereocal`, `demo05_cameramodels`)
