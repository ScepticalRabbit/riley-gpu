# Riley GPU

**A self-contained AMD ROCm/HIP GPU port of the [Riley](https://github.com/Computer-Aided-Validation-Laboratory/riley-raster) higher-order finite element rasteriser for digital image correlation uncertainty quantification (DIC UQ).**

Riley GPU mirrors Riley's Zig API, module layout, and naming conventions while executing vertex projection, backface culling, tile binning, higher-order element inversion (`tri3`, `tri3opt`, `tri6`, `quad4`, `quad8`, `quad9`), depth testing, and shading natively on AMD GPUs via HIP.

## Requirements

- **Zig**: `0.17.1`
- **ROCm / HIP**: `/opt/rocm` (override with `-Drocm-path=<path>`) providing `hipcc` and `libamdhip64`
- **Target GPU architecture**: defaults to `gfx1103` (override with `-Dgpu-arch=<arch>`, query yours via `rocminfo | grep -m 1 "Name:.*gfx"`)

## Quick Start: HIP Demos

Run the quickstart GPU demo from the repository root (renders are written to `out/`):

```shell
zig build demo00-quickstart-gpu
```

Run the higher-order rabbit demo (`tri6` nodal shader + `quad8` element shader with depth overlap):

```shell
zig build demo01-nodal-elem-gpu -Doptimize=ReleaseFast
```

Select precision or GPU target explicitly:

```shell
zig build demo01-nodal-elem-gpu -Dprecision=f32 -Dgpu-arch=gfx1103 -Drocm-path=/opt/rocm
```

## Verification and Basic Test Suites

All suites default to `f64` precision (matching native Riley) and can also be run in `f32`:

| Command | Purpose |
| --- | --- |
| `zig build test-verif-basic` | Combined analytic verification and basic GPU test suites (`f64`). |
| `zig build test-verif` | Analytic visibility, depth ordering, winding, all 5 element types, and tilted perspective nodal reprojection. |
| `zig build test-basic` | HIP smoke tests (`f64`/`f32`), `rasterIntoGPU`, `oneelem`, `twoshapes`, and all 6 `featurezoo` cameras (including PSF). |
| `zig build test-full` | Full GPU parity suite (PSF, distortion, ShaderPipe, all 8 texture samplers, all 9 builtins, procedural speckles, subtess, tiling, I/O) against CPU Riley gold (`-Dfull-gold-dir=../riley-raster/gold` by default). |
| `zig build test-demos` | Compare all 16 migrated GPU demos (`out/demo*`) against CPU Riley demo outputs (`-Dcpu-riley-dir=../riley-raster` by default). |
| `zig build run-all-demos -Doptimize=ReleaseFast` | Run all 16 migrated Riley demos on the HIP GPU. |
| `zig build test-verif-basic -Dprecision=f32` | Run the full verification + basic suites in `f32`. |

## Zig API

The public API and render entry points live in [src/rileygpu/zig/rileygpu.zig](./src/rileygpu/zig/rileygpu.zig) (imported as `const rgpu = @import("rileygpu");` in demos):

- `rgpu.rasterGPU(...)` — renders cameras and meshes on the HIP GPU and returns an `NDArray(F)` image batch shaped `[camera][frame][channel][row][column]` when `save_strategy` is `.memory` or `.both`.
- `rgpu.rasterIntoGPU(...)` — renders directly into a caller-owned `NDArray(F)`.
- `rgpu.calcAllFramesImageDims(...)` — computes the output batch dimensions.
- `rgpu.dataio`, `rgpu.maths`, `rgpu.ops` — I/O, numerical, and framing/scene helpers re-exported from pinned `luca` / `lagomath`, matching Riley's facade.

## Project Layout

- `src/rileygpu/zig/rileygpu.zig`: Public Zig API facade and `rasterGPU` / `rasterIntoGPU` entry points (using pinned `luca` and `lagomath` types directly)
- `src/rileygpu/zig/validateinput.zig`: Scene and array validation delegating to `luca.validatearrays` and `luca.imageops`
- `src/rileygpu/zig/hip_backend.zig`: Zig-to-C-ABI marshalling layer (`b.addTranslateC` on `riley_hip.h`)
- `src/rileygpu/hip/`: HIP C++17 GPU pipeline (`riley_hip.h`, `riley_hip.hip`, `lagomath_hip.hpp`, `luca_hip.hpp`, `cameramodels_hip.hpp`, `elemfacing_hip.hpp`, `rasterfrontend_hip.hpp`, `elemtilebinning_hip.hpp`, `geometrykernels_hip.hpp`, `textureops_hip.hpp`, `shaderkernels_hip.hpp`, `rasterengine_hip.hpp`)
- `src/tests/`: Verification and basic regression test modules
- `src/demo*.zig`: Runnable HIP GPU demos
- `data/`, `gold/`: Verification and basic regression fixtures from Riley
