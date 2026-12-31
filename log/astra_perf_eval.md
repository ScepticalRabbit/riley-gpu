# Riley GPU Performance Optimisation Evaluation Log

Paired interleaved AB/BA A/B evaluations (15 paired blocks, `f32`, `ReleaseFast`, 1600 × 1000, 1 spp, paper shader subset) using two-sided Wilcoxon signed-rank tests (`p < 0.05`) on `bench1_fullraster` and `bench2_geom`, working through the top ten optimisations from [astra_gpu_perf.md](astra_gpu_perf.md).

---

## Rank 1a — Full-Order Monomial Horner Polynomials (Item 23)

- **Status**: **Accepted** (new baseline for subsequent experiments). Works well across all realistic element counts (`geomsweep` `1e2`–`1e5`, zero regressions) and nodal/high-order `fullraster`; regressions are confined to unlikely minimal-element textured `quad4`/`tri6` cases.
- **What we tried**:
  - In `src/rileygpu/hip/geometrykernels_hip.hpp` (`solve_high_ord_newton_seeded`), converted nodal `term_x[N]`, `term_y[N]`, and `node_w[N]` on the fly into exact full-order monomial polynomial coefficients (`build_poly_coeffs<T, N>`) for `quad4`, `tri6`, `quad8`, and `quad9` before the Newton loop (no extra device memory traffic).
  - Replaced per-iteration `eval_shape_func<T, N>` + `7 × N` FMA dot products with shared Horner evaluation of `(P, P_xi, P_eta)` for `resid_x` and `resid_y` (`eval_poly_val_and_derivs<T, N>`) and value-only Horner evaluation for `interp_w` (`eval_poly_val<T, N>`).
  - Added values-only `eval_shape_vals<T, N>` in `src/rileygpu/hip/luca_hip.hpp` to compute `weights_out[N]` once upon convergence.
- **Verification**:
  - `zig fmt --check .` — passed.
  - `zig build test-verif-basic` (`f64`) — passed (0 gold/suite failures).
  - `zig build test-verif-basic -Dprecision=f32` — passed (0 gold/suite failures).
- **Benchmark**:
  - Baseline (`A`): `92c2f9c` (`out/ab_bins/base/bin`)
  - Candidate (`B`): 1a (`out/ab_bins/opt1a/bin`)
  - Runner: `scripts/run_ab_interleaved.py --pairs 15 --seed 42` + `scripts/ab_wilcoxon.py`

### `bench1_fullraster` — `E2E Time [ms]`

| Case | A med (ms) | B med (ms) | Delta (ms) | % Chg | A/B | p-val | Sig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tri3_nodal_grey` | 3.695 | 3.855 | +0.160 | +4.32% | 0.959x | 0.804 | ns |
| `tri3_tex8_grey_cubic_catmull_rom_direct` | 4.139 | 4.153 | +0.013 | +0.33% | 0.997x | 0.1876 | ns |
| `tri3_tex8_grey_cubic_catmull_rom_lut_lerp` | 3.835 | 3.815 | -0.020 | -0.53% | 1.005x | 0.1876 | ns |
| `tri6_nodal_grey` | 4.129 | 3.799 | -0.330 | -7.99% | 1.087x | 0.0008545 | *** |
| `tri6_tex8_grey_cubic_catmull_rom_direct` | 5.823 | 6.024 | +0.201 | +3.44% | 0.967x | 0.06372 | ns |
| `tri6_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.638 | 5.775 | +0.137 | +2.42% | 0.976x | 6.104e-05 | *** |
| `quad4_nodal_grey` | 2.585 | 2.340 | -0.245 | -9.49% | 1.105x | 0.006714 | ** |
| `quad4_tex8_grey_cubic_catmull_rom_direct` | 4.359 | 4.732 | +0.373 | +8.56% | 0.921x | 0.0001221 | *** |
| `quad4_tex8_grey_cubic_catmull_rom_lut_lerp` | 4.150 | 4.447 | +0.297 | +7.16% | 0.933x | 6.104e-05 | *** |
| `quad8_nodal_grey` | 4.275 | 3.312 | -0.963 | -22.53% | 1.291x | 6.104e-05 | *** |
| `quad8_tex8_grey_cubic_catmull_rom_direct` | 5.967 | 5.391 | -0.576 | -9.65% | 1.107x | 0.008362 | ** |
| `quad8_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.833 | 5.193 | -0.640 | -10.98% | 1.123x | 0.006714 | ** |
| `quad9_nodal_grey` | 3.717 | 3.514 | -0.203 | -5.46% | 1.058x | 0.0001221 | *** |
| `quad9_tex8_grey_cubic_catmull_rom_direct` | 5.796 | 5.416 | -0.380 | -6.56% | 1.070x | 0.0001831 | *** |
| `quad9_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.527 | 5.160 | -0.367 | -6.63% | 1.071x | 6.104e-05 | *** |

Summary (15 cases): gmean A/B = **1.041x**, sig faster (`p<0.05`) = **8**, sig slower (`p<0.05`) = **3**.

### `bench1_fullraster` — `Raster Time [ms]`

| Case | A med (ms) | B med (ms) | Delta (ms) | % Chg | A/B | p-val | Sig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tri3_nodal_grey` | 0.633 | 0.634 | +0.000 | +0.08% | 0.999x | 0.03534 | * |
| `tri3_tex8_grey_cubic_catmull_rom_direct` | 2.360 | 2.358 | -0.002 | -0.07% | 1.001x | 0.3028 | ns |
| `tri3_tex8_grey_cubic_catmull_rom_lut_lerp` | 2.067 | 2.067 | -0.000 | -0.01% | 1.000x | 0.7615 | ns |
| `tri6_nodal_grey` | 2.900 | 2.569 | -0.332 | -11.43% | 1.129x | 6.104e-05 | *** |
| `tri6_tex8_grey_cubic_catmull_rom_direct` | 4.063 | 4.257 | +0.194 | +4.77% | 0.955x | 0.006714 | ** |
| `tri6_tex8_grey_cubic_catmull_rom_lut_lerp` | 3.879 | 4.025 | +0.146 | +3.75% | 0.964x | 6.104e-05 | *** |
| `quad4_nodal_grey` | 1.373 | 1.127 | -0.247 | -17.95% | 1.219x | 6.104e-05 | *** |
| `quad4_tex8_grey_cubic_catmull_rom_direct` | 2.564 | 2.992 | +0.428 | +16.70% | 0.857x | 0.0008033 | *** |
| `quad4_tex8_grey_cubic_catmull_rom_lut_lerp` | 2.409 | 2.710 | +0.300 | +12.47% | 0.889x | 6.104e-05 | *** |
| `quad8_nodal_grey` | 3.047 | 2.102 | -0.945 | -31.00% | 1.449x | 6.104e-05 | *** |
| `quad8_tex8_grey_cubic_catmull_rom_direct` | 4.194 | 3.572 | -0.622 | -14.84% | 1.174x | 0.008362 | ** |
| `quad8_tex8_grey_cubic_catmull_rom_lut_lerp` | 4.050 | 3.390 | -0.660 | -16.29% | 1.195x | 0.005371 | ** |
| `quad9_nodal_grey` | 2.492 | 2.288 | -0.204 | -8.18% | 1.089x | 0.0001221 | *** |
| `quad9_tex8_grey_cubic_catmull_rom_direct` | 3.984 | 3.656 | -0.328 | -8.22% | 1.090x | 6.104e-05 | *** |
| `quad9_tex8_grey_cubic_catmull_rom_lut_lerp` | 3.772 | 3.412 | -0.360 | -9.55% | 1.106x | 6.104e-05 | *** |

Summary (15 cases): gmean A/B = **1.065x**, sig faster (`p<0.05`) = **8**, sig slower (`p<0.05`) = **5**.

### `bench2_geom` — `E2E Time [ms]`

| Case | A med (ms) | B med (ms) | Delta (ms) | % Chg | A/B | p-val | Sig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tri3_nodal_grey` | 7.995 | 7.981 | -0.015 | -0.18% | 1.002x | 0.1688 | ns |
| `tri6_nodal_grey` | 20.086 | 19.967 | -0.119 | -0.59% | 1.006x | 0.0946 | ns |
| `quad4_nodal_grey` | 10.168 | 9.640 | -0.528 | -5.20% | 1.055x | 6.104e-05 | *** |
| `quad8_nodal_grey` | 21.310 | 19.535 | -1.776 | -8.33% | 1.091x | 0.0001221 | *** |
| `quad9_nodal_grey` | 21.326 | 21.056 | -0.270 | -1.27% | 1.013x | 0.0006104 | *** |

Summary (5 cases): gmean A/B = **1.033x**, sig faster (`p<0.05`) = **3**, sig slower (`p<0.05`) = **0**.

### `bench2_geom` — `Raster Time [ms]`

| Case | A med (ms) | B med (ms) | Delta (ms) | % Chg | A/B | p-val | Sig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tri3_nodal_grey` | 2.924 | 2.922 | -0.002 | -0.07% | 1.001x | 0.3303 | ns |
| `tri6_nodal_grey` | 12.518 | 12.370 | -0.148 | -1.18% | 1.012x | 0.01025 | * |
| `quad4_nodal_grey` | 5.351 | 4.822 | -0.529 | -9.88% | 1.110x | 6.104e-05 | *** |
| `quad8_nodal_grey` | 13.295 | 11.547 | -1.749 | -13.15% | 1.151x | 6.104e-05 | *** |
| `quad9_nodal_grey` | 13.255 | 13.011 | -0.244 | -1.84% | 1.019x | 6.104e-05 | *** |

Summary (5 cases): gmean A/B = **1.057x**, sig faster (`p<0.05`) = **4**, sig slower (`p<0.05`) = **0**.

### `bench2_geom` — `geomsweep` (`1e2`, `1e3`, `1e4`, `1e5`)

#### `bench2_geom_1e2` — `E2E Time [ms]`

| Case | A med (ms) | B med (ms) | Delta (ms) | % Chg | A/B | p-val | Sig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tri3_nodal_grey` | 4.479 | 4.681 | +0.202 | +4.52% | 0.957x | 0.2524 | ns |
| `tri6_nodal_grey` | 4.447 | 4.405 | -0.042 | -0.94% | 1.010x | 0.1205 | ns |
| `quad4_nodal_grey` | 2.713 | 2.604 | -0.109 | -4.03% | 1.042x | 0.0006104 | *** |
| `quad8_nodal_grey` | 3.840 | 3.546 | -0.295 | -7.67% | 1.083x | 0.08325 | ns |
| `quad9_nodal_grey` | 3.850 | 3.765 | -0.085 | -2.21% | 1.023x | 0.005371 | ** |

Summary (5 cases): gmean A/B = **1.022x**, sig faster (`p<0.05`) = **2**, sig slower (`p<0.05`) = **0** (Raster gmean = **1.053x**, 4 sig faster, 0 sig slower).

#### `bench2_geom_1e3` — `E2E Time [ms]`

| Case | A med (ms) | B med (ms) | Delta (ms) | % Chg | A/B | p-val | Sig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tri3_nodal_grey` | 5.795 | 5.548 | -0.247 | -4.26% | 1.044x | 0.5995 | ns |
| `tri6_nodal_grey` | 8.159 | 8.087 | -0.072 | -0.88% | 1.009x | 0.4543 | ns |
| `quad4_nodal_grey` | 2.918 | 2.711 | -0.207 | -7.09% | 1.076x | 0.02155 | * |
| `quad8_nodal_grey` | 4.521 | 4.097 | -0.424 | -9.37% | 1.103x | 0.0003052 | *** |
| `quad9_nodal_grey` | 4.510 | 4.360 | -0.150 | -3.33% | 1.034x | 0.5995 | ns |

Summary (5 cases): gmean A/B = **1.053x**, sig faster (`p<0.05`) = **2**, sig slower (`p<0.05`) = **0** (Raster gmean = **1.059x**, 2 sig faster, 0 sig slower).

#### `bench2_geom_1e4` — `E2E Time [ms]`

| Case | A med (ms) | B med (ms) | Delta (ms) | % Chg | A/B | p-val | Sig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tri3_nodal_grey` | 5.330 | 5.353 | +0.023 | +0.44% | 0.996x | 0.978 | ns |
| `tri6_nodal_grey` | 12.436 | 12.462 | +0.026 | +0.21% | 0.998x | 0.6788 | ns |
| `quad4_nodal_grey` | 5.385 | 5.101 | -0.285 | -5.29% | 1.056x | 6.104e-05 | *** |
| `quad8_nodal_grey` | 11.238 | 10.287 | -0.951 | -8.47% | 1.092x | 6.104e-05 | *** |
| `quad9_nodal_grey` | 11.269 | 11.082 | -0.187 | -1.66% | 1.017x | 0.0001221 | *** |

Summary (5 cases): gmean A/B = **1.031x**, sig faster (`p<0.05`) = **3**, sig slower (`p<0.05`) = **0** (Raster gmean = **1.052x**, 3 sig faster, 0 sig slower).

#### `bench2_geom_1e5` — `E2E Time [ms]`

| Case | A med (ms) | B med (ms) | Delta (ms) | % Chg | A/B | p-val | Sig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tri3_nodal_grey` | 8.063 | 8.070 | +0.007 | +0.09% | 0.999x | 0.3894 | ns |
| `tri6_nodal_grey` | 19.971 | 19.896 | -0.075 | -0.38% | 1.004x | 0.2769 | ns |
| `quad4_nodal_grey` | 10.181 | 9.691 | -0.490 | -4.82% | 1.051x | 6.104e-05 | *** |
| `quad8_nodal_grey` | 21.234 | 19.390 | -1.844 | -8.68% | 1.095x | 6.104e-05 | *** |
| `quad9_nodal_grey` | 21.230 | 20.985 | -0.245 | -1.15% | 1.012x | 0.107 | ns |

Summary (5 cases): gmean A/B = **1.031x**, sig faster (`p<0.05`) = **2**, sig slower (`p<0.05`) = **0** (Raster gmean = **1.054x**, 4 sig faster, 0 sig slower).

### Observations
- Across the full `geomsweep` (`1e2`–`1e5`), **1a** achieves zero regressions and consistent statistically significant wins on `quad4` (-4.0% to -7.1% E2E, -8.0% to -10.7% Raster), `quad8` (-7.7% to -9.4% E2E, -12.0% to -12.9% Raster), and `quad9` (-1.2% to -3.3% E2E, -1.7% to -3.6% Raster), with `tri6` neutral to slightly faster (-0.3% to -0.6% Raster).
- On `bench1_fullraster`, strong wins on `quad8`, `quad9`, and nodal `quad4`/`tri6`, with regressions limited to textured `quad4` (+7.2% to +8.6% E2E) and textured `tri6` (+2.4% to +3.4% E2E).

---

## Rank 1b — Tensor-Product Basis Factoring for `quad4` and `quad9` (Item 24)

- **Status**: **Rejected and reverted** back to **1a** due to statistically significant performance regressions on both `quad4` (+2.2% E2E / +3.9%–5.5% Raster across `geomsweep`) and `quad9` (+5.8%–10.7% E2E on textured `fullraster`, +0.4%–0.8% Raster on `1e2`–`1e4`).
- **What we tried**:
  - In `src/rileygpu/hip/geometrykernels_hip.hpp` (`solve_high_ord_newton_seeded`), replaced the **1a** monomial Horner path for `quad4` and `quad9` with factored tensor-product evaluation (`eval_tensor_val_and_derivs`, `eval_tensor_val`), contracting along `ξ` then `η` directly from nodal `term_x`, `term_y`, `node_w` (eliminating `poly_x`/`poly_y`/`poly_w` and the pre-loop coefficient transform). Kept **1a** monomial Horner for `tri6` and `quad8`.
- **Verification**:
  - `zig fmt --check .` — passed.
  - `zig build test-verif-basic` (`f64`) — passed (0 gold/suite failures).
  - `zig build test-verif-basic -Dprecision=f32` — passed (0 gold/suite failures).
- **Benchmark**:
  - Baseline (`A`): `opt1a` (`out/ab_bins/opt1a/bin`)
  - Candidate (`B`): `opt1b` (`out/ab_bins/opt1b/bin`)
  - Runner: `scripts/run_ab_interleaved.py --pairs 15 --seed 42` + `scripts/ab_wilcoxon.py`

### `bench1_fullraster` — `E2E Time [ms]`

| Case | A med (ms) | B med (ms) | Delta (ms) | % Chg | A/B | p-val | Sig |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tri3_nodal_grey` | 4.363 | 4.231 | -0.133 | -3.04% | 1.031x | 0.7197 | ns |
| `tri3_tex8_grey_cubic_catmull_rom_direct` | 4.366 | 4.155 | -0.211 | -4.83% | 1.051x | 0.001526 | ** |
| `tri3_tex8_grey_cubic_catmull_rom_lut_lerp` | 4.022 | 3.888 | -0.134 | -3.33% | 1.034x | 0.2524 | ns |
| `tri6_nodal_grey` | 3.868 | 3.826 | -0.042 | -1.09% | 1.011x | 0.5995 | ns |
| `tri6_tex8_grey_cubic_catmull_rom_direct` | 6.125 | 6.263 | +0.138 | +2.25% | 0.978x | 0.2293 | ns |
| `tri6_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.885 | 5.905 | +0.020 | +0.34% | 0.997x | 0.5614 | ns |
| `quad4_nodal_grey` | 2.400 | 2.453 | +0.053 | +2.22% | 0.978x | 0.01508 | * |
| `quad4_tex8_grey_cubic_catmull_rom_direct` | 4.837 | 4.689 | -0.148 | -3.05% | 1.032x | 0.4543 | ns |
| `quad4_tex8_grey_cubic_catmull_rom_lut_lerp` | 4.610 | 4.443 | -0.168 | -3.64% | 1.038x | 0.0006104 | *** |
| `quad8_nodal_grey` | 3.357 | 3.337 | -0.020 | -0.60% | 1.006x | 0.8904 | ns |
| `quad8_tex8_grey_cubic_catmull_rom_direct` | 5.492 | 5.510 | +0.018 | +0.33% | 0.997x | 0.3894 | ns |
| `quad8_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.268 | 5.293 | +0.026 | +0.49% | 0.995x | 0.2524 | ns |
| `quad9_nodal_grey` | 3.562 | 3.669 | +0.107 | +3.00% | 0.971x | 0.3303 | ns |
| `quad9_tex8_grey_cubic_catmull_rom_direct` | 5.520 | 6.110 | +0.590 | +10.69% | 0.903x | 6.104e-05 | *** |
| `quad9_tex8_grey_cubic_catmull_rom_lut_lerp` | 5.252 | 5.553 | +0.302 | +5.75% | 0.946x | 6.104e-05 | *** |

Summary (15 cases): gmean A/B = **0.997x**, sig faster (`p<0.05`) = **2**, sig slower (`p<0.05`) = **3** (Raster gmean = **0.990x**, 2 sig faster, 5 sig slower).

### `bench2_geom` — `geomsweep` (`1e2`, `1e3`, `1e4`, `1e5`)

| Size | `quad4` E2E | `quad4` Raster | `quad9` E2E | `quad9` Raster | Suite E2E gmean | Suite Raster gmean |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: |
| **`1e2`** | +2.02% ns | **+3.87% \*\*\*** | +0.96% ns | **+0.36% \*\*\*** | 0.997x | 0.992x |
| **`1e3`** | **+2.28% \*\*\*** | **+4.19% \*\*\*** | **+0.99% \*\*** | **+0.68% \*\*\*** | 0.993x | 0.991x |
| **`1e4`** | **+2.24% \*\*** | **+4.26% \*\*\*** | -0.46% ns | **+0.76% \*** | 1.011x | 0.988x |
| **`1e5`** | **+2.26% \*\*** | **+5.50% \*\*\*** | -0.51% ns | +0.47% ns | 0.998x | 0.987x |

### Observations
- **Regressed vs 1a** across both `quad4` and `quad9`: `quad4` Raster slowed by +3.9% to +5.5% (`p = 6.1e-5`) and E2E by +2.2% (`p < 0.01`) across `1e3`–`1e5`; `quad9` textured fullraster slowed by +5.8% to +10.7% E2E (`p = 6.1e-5`) and `1e2`–`1e4` Raster slowed by +0.4% to +0.8%.
- Monomial Horner evaluation (**1a**) is clearly superior to factored tensor-product evaluation (**1b**) on RDNA 3.5 because the per-iteration FMA count is lower and the compiler already keeps the monomial loop compact.
