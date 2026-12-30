# Riley GPU — Feature Parity & Porting TODO

Tracks features remaining to bring `riley-gpu` to full functional and verification parity with CPU `riley-raster` (and its isolated `luca` / `lagomath` subsets).

---

## Completed (First Pass)

- [x] HIP build integration in `build.zig` (`hipcc` -> `.o`, `b.addTranslateC` on `riley_hip.h`, `libamdhip64`, `-Dprecision=f64|f32`, `-Dgpu-arch`, `-Drocm-path`)
- [x] Isolated `lagomath` and `luca` Zig + HIP namespaces (`src/rileygpu/zig/lagomath/`, `src/rileygpu/zig/luca/`, `lagomath_hip.hpp`, `luca_hip.hpp`)
- [x] Public API facade & entry points in `src/rileygpu/zig/rileygpu.zig` (`rasterGPU`, `rasterIntoGPU`, `calcAllFramesImageDims`)
- [x] All 5 element topologies (`tri3`, `tri3opt`, `tri6`, `quad4`, `quad8`, `quad9`) — single-root analytic `tri3` + Newton-Raphson solvers
- [x] Pinhole camera model, world-to-raster and world-to-clip-px transforms, behind-camera & backface culling, Bezier-conservative curved AABBs
- [x] GPU two-pass tile binning (`elemtilebinning_hip.hpp`) + tile-local register depth buffer + SSAA box resolve
- [x] Constant function shader, linear function shader, perspective-correct nodal shader, and per-element shader
- [x] Multi-frame displacement (`disp`), `ScaleStrategy` (`.none`, `.auto`, `.fixed`, `.frac`), and 8-bit BMP disk output
- [x] Initial verification (`test_verif_visibility` across all 5 element types, `test_verif_elements`, `test_verif_material`) and basic HIP tests passing in both `f64` and `f32`

---

## 1. Geometry, Solvers & Multi-Root Folding

- [ ] **Bernstein / Bezier Facing & Convex Hulls (`bernstein`, `elemfacing`, `hulladaptive`, `hulledge`)**
  - Port exact Bernstein control-point classification (`.front`, `.back`, `.uncertain` -> `.one_root` vs `.multi_root`) to GPU frontend
  - Implement adaptive hull pre-Newton rejection (`SingleRootHullMode`: `.off`, `.on_binning_only`, `.on_binning_and_pre_newton`)
- [ ] **Multi-Root Fold Solver (`hullmultiroot`, `patchcertificate`)**
  - Implement `.multiroot_fast` and `.multiroot_robust` solver modes with Bezier leaf subdivision and multi-seed Newton (`multiRootSeedCount` / `multiRootSeedCoords`)
  - Implement `MultirootPatchCertificate` (`.bernstein`, `.bernstein_solzhu`)
  - Implement robust Newton solver (`solveRobustScal` parity: relative determinant check, two-cycle detection, stagnation check, progress checkpoints)
- [ ] **Sub-Tessellation (`meshsubtess`)**
  - Support `MeshInput.subtess_divs` uniform edge subdivision into linear `.tri3` elements during static mesh prep
- [ ] **Surface Normals (`normals`)**
  - Support `NormalInput` (`.exact`, averaged/provided normals, `NormalConnect`) for normal-dependent shaders (e.g. `lambertian_normal_z`)
- [ ] **Verification Parity**:
  - [ ] Port `test_verif_solver.zig` (`verif_1_solver` across deformed bulge fixtures)
  - [ ] Port `test_verif_atoc.zig` (A1 element reprojection, B silhouette & edge crossings, C1 material recovery)
  - [ ] Port `test_verif_multiroot.zig` (F solver & hull invariants)
  - [ ] Port `test_verif_fold_gate.zig` (F production strip folds against `gold/verif/fold_gate_*.csv` and `fold_sweep_*.csv`)

---

## 2. Camera Models, Lens Distortion & Point Spread Functions (PSF)

- [ ] **Camera Distortion Models (`cameramodels`, `distortbounds`)**
  - Brown-Conrady (`BrownConParams`) forward and inverse (Newton) mapping on GPU
  - Extended Brown-Conrady with Scheimpflug tilt (`BrownConExtParams`)
  - Polynomial distortion maps (`PolyMap`, `PolyMode`, `BrownConPoly`, `BrownConExtPolyParams`)
  - Distorted element bounding-box edge sampling (`calcVisibleDistortBBox`, `idealSensorBounds`, `DistortionTuning.edge_spacing_px`)
  - Undistorted subpixel center map policies (`SubPixelCenterMap`: `.per_tile` vs `.full_in_mem` on device)
  - OpenCV <-> OpenGL camera pose conversion (`CameraCoordSys.opencv`, `cameraio`)
- [ ] **Point Spread Functions (`PointSpreadFunc`, `PreparedPSF`)**
  - `PixelBoxPSF` (custom support), `GaussianPSF`, `AnisotropicGaussianPSF`, `SeparablePSF`
  - Raster halo (`raster_halo_px`) expansion around tiles / frame and GPU PSF convolution resolve pass
- [ ] **Verification Parity**:
  - [ ] Port `test_verif_distortion_roundtrip.zig`
  - [ ] Port `test_verif_distortion_oracle.zig`
  - [ ] Port `test_verif_atoc.zig` lens & distorted material recovery (`A2`, `C2`)

---

## 3. Shaders, Textures, Procedural Speckles & Shader Pipe

- [ ] **Remaining Built-In Function Shaders (`shaderfunc`)**
  - `quadratic`, `sinusoidal`, `sinusoidal_approx`, `checker`, `checker_smooth`, `lambertian_normal_z`, `eggbox`
  - RGB and multifield (`FuncMultiInput`, `FuncChannel`) function shaders
  - `FuncCoordMode.uv` support (`UVInput`, `IndexTable`, `uvio`)
- [ ] **Texture Shaders (`texturetypes`, `textureops`)**
  - `TexDataFix` (`u8`, `u16`, `F`; mono and RGB) and `TexDataDyn` (multifield) upload to GPU memory (or HIP texture objects)
  - Samplers: nearest, bilinear, bicubic Catmull-Rom, cubic B-spline, Lanczos (`TexSamp`, `TexSampMode`: `.direct` vs `.lut`)
- [ ] **Procedural Speckle Shaders (`speckleops`, `speckleparams`, `sobol`)**
  - `Disk2DParams`, `Gaussian2DParams`, `Perlin2DParams` evaluators on GPU in reference-mesh UV units
- [ ] **Shader Pipe & Resolvers (`shaderpipe`, `shaderpipekernels`)**
  - Multi-stage register execution (`.shader`, `.grey_to_emissivity`, `.clamp`, `.affine_map`, `.lut_map`, `.blend`, `.normalise`)
  - Resolvers (`ResolverInput`, `ResolverProgramInput`, `ResolverOp`, `SpectralBandResponse`, `LookupTable`)
  - Multi-channel output formats (`RenderFormat`: `.mono`, `.rgb`, `.ir`, `.multifield`)

---

## 4. Basic Test Suite, Demos, I/O & Packaging

- [ ] **Basic Regression Suite (`test-basic` against `gold/basic/`)**
  - [ ] `test_basic_oneelem.zig` (single deformed element across all mesh types + `checker` shader)
  - [ ] `test_basic_twoshapes.zig` (overlapping shapes across shader families & texture types)
  - [ ] `test_basic_featurezoo.zig` (mixed scene, mono + RGB, cameras & frames)
  - [ ] `test_basic_shaderpipe.zig` (shader pipe stages & resolvers)
- [ ] **I/O & Output Formats**
  - [ ] 16-bit & float TIFF reading/writing (`libtiff` or isolated TIFF I/O), PNG/BMP texture loading
  - [ ] Camera CSV I/O (`cameraio`), UV CSV I/O (`uvio`), output filename templates (`output_name_format`)
  - [ ] Multi-channel RGB & multifield disk saving
- [ ] **Demos**
  - [ ] Port key Riley demos to GPU (`demo02a_rabbits_mono`, `demo02b_rabbits_rgb`, `demo03_dicuq`, `demo04_stereocal`, `demo05_cameramodels`, `demo07_shaderpipe_quickstart`, `demo10_sphere_lit`)
- [ ] **Optional / Future**
  - [ ] Split isolated `lagomath` and `luca` namespaces back into shared packages once GPU abstractions stabilize
  - [ ] C ABI (`c_rileygpu.zig`) and Python bindings if needed
