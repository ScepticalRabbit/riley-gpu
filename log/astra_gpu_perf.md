# Riley GPU performance review and experiment plan

**Goal.** Reach 3× the eight-thread CPU throughput in every fullraster and geom case, including initial uploads and output readback. The starting machine is a Ryzen 7 8845HS with Radeon 780M. The intended implementation spans consumer integrated and discrete AMD GPUs. The [ranked top ten](#top-ten-general-purpose-optimisations) at the end prioritise expected end-to-end impact and breadth regardless of implementation effort.

This extends the [Tier 0–3 log](perf_opt_riley.md). All current costs below come from saved runs. Proposed savings remain hypotheses. No GPU experiments were run for this review.

## Scope and baseline

The [benchmark generator](../data/bench/gen_bench_data.py#L126) constructs planar, regular meshes with midpoint nodes. These are useful throughput tests but weak tests of curved-element inversion. Exclude geometry reduction, flatness detection, regular-grid indexing, assumptions about UV alignment or single-layer visibility, and dedicated benchmark kernels. Retain every element's full geometric and interpolation order. General optimisations must handle perspective, deformations, arbitrary fields and UVs, overlapping elements and curved boundaries. Tune resource use on different devices without changing the mathematical problem.

The baseline uses `f32`, `ReleaseFast`, 1600 × 1000, one sample per pixel, a warmup and 15 timed runs. Suite 1 is `bench1_fullraster` with one or two large elements. Suite 2 is `bench2_geom` with about 100,000 elements. Direct and LUT both denote u8 greyscale Catmull–Rom. The saved CPU rows are `tri3`, and the paper-mode drivers [skip tri3opt](../src/bench_geom.zig#L163). Keep a separate CPU `tri3opt` comparison if that becomes the competitive target.

Median times in milliseconds from `out/perf_opt_t2_f32/gpu_bench*` and `../riley-raster/out/gpu_compare/bench*_f32_8t`. Target = CPU / 3. Required factor = current GPU / target. The logged geometric means are 1.75× for fullraster, 1.22× for geom and 1.60× overall. Removing all H2D in the log's accounting raises the combined figure to 1.76×. That subtraction is a diagnostic, not a measured steady-state render.

| Suite | Case | GPU | CPU 8T | Target | Required factor |
|---|---|---:|---:|---:|---:|
| 1 | tri3 nodal | 1.846 | 4.182 | 1.394 | 1.32× |
| 1 | tri3 direct | 4.069 | 5.819 | 1.940 | 2.10× |
| 1 | tri3 LUT | 3.854 | 6.523 | 2.174 | 1.77× |
| 1 | tri6 nodal | 4.104 | 5.516 | 1.839 | 2.23× |
| 1 | tri6 direct | 5.814 | 7.286 | 2.429 | 2.39× |
| 1 | tri6 LUT | 5.625 | 8.920 | 2.973 | 1.89× |
| 1 | quad4 nodal | 2.579 | 6.107 | 2.036 | 1.27× |
| 1 | quad4 direct | 4.317 | 7.950 | 2.650 | 1.63× |
| 1 | quad4 LUT | 4.131 | 9.544 | 3.181 | 1.30× |
| 1 | quad8 nodal | 4.255 | 7.713 | 2.571 | 1.66× |
| 1 | quad8 direct | 5.960 | 9.582 | 3.194 | 1.87× |
| 1 | quad8 LUT | 5.791 | 10.834 | 3.611 | 1.60× |
| 1 | quad9 nodal | 3.698 | 7.077 | 2.359 | 1.57× |
| 1 | quad9 direct | 5.738 | 9.085 | 3.028 | 1.89× |
| 1 | quad9 LUT | 5.505 | 10.480 | 3.493 | 1.58× |
| 2 | tri3 nodal | 7.861 | 10.597 | 3.532 | 2.23× |
| 2 | tri6 nodal | 20.082 | 23.707 | 7.902 | 2.54× |
| 2 | quad4 nodal | 9.592 | 14.405 | 4.802 | 2.00× |
| 2 | quad8 nodal | 21.292 | 22.594 | 7.531 | 2.83× |
| 2 | quad9 nodal | 21.604 | 23.202 | 7.734 | 2.79× |

### Where the time goes

| Suite | Case | Setup H2D | Frame upload | Geom | Bin | Raster | D2H | Other |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | tri3 nodal | 0.076 | 0.004 | 0.050 | 0.023 | 0.632 | 0.294 | 0.768 |
| 1 | tri3 direct | 0.072 | 0.489 | 0.051 | 0.023 | 2.355 | 0.287 | 0.792 |
| 1 | tri3 LUT | 0.072 | 0.507 | 0.051 | 0.023 | 2.065 | 0.288 | 0.848 |
| 1 | tri6 nodal | 0.073 | 0.004 | 0.065 | 0.023 | 2.899 | 0.292 | 0.749 |
| 1 | tri6 direct | 0.073 | 0.500 | 0.066 | 0.022 | 4.064 | 0.287 | 0.802 |
| 1 | tri6 LUT | 0.072 | 0.492 | 0.066 | 0.022 | 3.879 | 0.287 | 0.805 |
| 1 | quad4 nodal | 0.073 | 0.003 | 0.055 | 0.023 | 1.374 | 0.292 | 0.759 |
| 1 | quad4 direct | 0.073 | 0.493 | 0.056 | 0.023 | 2.564 | 0.287 | 0.820 |
| 1 | quad4 LUT | 0.073 | 0.484 | 0.056 | 0.023 | 2.408 | 0.287 | 0.801 |
| 1 | quad8 nodal | 0.073 | 0.003 | 0.070 | 0.023 | 3.047 | 0.290 | 0.750 |
| 1 | quad8 direct | 0.072 | 0.548 | 0.070 | 0.023 | 4.194 | 0.287 | 0.766 |
| 1 | quad8 LUT | 0.073 | 0.493 | 0.070 | 0.023 | 4.048 | 0.287 | 0.797 |
| 1 | quad9 nodal | 0.073 | 0.003 | 0.069 | 0.023 | 2.493 | 0.291 | 0.747 |
| 1 | quad9 direct | 0.073 | 0.498 | 0.069 | 0.023 | 3.984 | 0.287 | 0.805 |
| 1 | quad9 LUT | 0.074 | 0.484 | 0.069 | 0.023 | 3.773 | 0.287 | 0.795 |
| 2 | tri3 nodal | 0.255 | 0.022 | 0.451 | 0.192 | 2.916 | 1.827 | 2.198 |
| 2 | tri6 nodal | 2.031 | 0.564 | 1.861 | 0.187 | 12.463 | 0.295 | 2.681 |
| 2 | quad4 nodal | 0.286 | 0.425 | 0.855 | 0.187 | 5.352 | 0.294 | 2.192 |
| 2 | quad8 nodal | 2.298 | 0.670 | 1.877 | 0.183 | 13.241 | 0.293 | 2.730 |
| 2 | quad9 nodal | 2.269 | 0.669 | 1.881 | 0.183 | 13.332 | 0.293 | 2.976 |

Other is E2E minus independently calculated stage medians. It includes unassigned host work and timing gaps. It cannot be attributed to any single operation. The [HIP timing code](../src/rileygpu/hip/riley_hip.hip#L1141) measures frame upload as host preparation and submission time. Setup H2D times synchronous coordinate and connectivity copies. The geometry, binning, raster and download intervals use events on the benchmark path. Measure before interpreting these numbers as bandwidth.

**Raster alone cannot close the gap.** Holding other costs fixed, dense Quad9 would take 8.272 ms even with free rasterisation, above its 7.734 ms budget. Quad8 would take 8.051 ms against 7.531 ms, Tri3 4.945 ms against 3.532 ms. Dense Tri6 would have only 0.283 ms left for raster. For fullraster Tri3 nodal, just 0.632 ms of 1.846 ms is raster. Host costs matter in both suites.

**Investigate the dense Tri3 download.** Its 6.4 MB output takes 1.80–1.84 ms across all 15 Tier 2 runs. The other dense cases take about 0.29 ms. The discrepancy recurs from Tier 0 through both Tier 3 experiments. Recovering the difference would bring Tri3 to about 6.33 ms. There is no established cause yet.

**Separate kernel results from host variability.** During the LDS experiment dense Quad9 E2E fell from 21.604 to 19.713 ms, but setup H2D fell from 2.269 to 0.609 ms and raster only from 13.332 to 13.042 ms. Dense Tri3 raster fell from 2.916 to 2.541 ms, a stronger reason to investigate cooperative loading.

## What to retain and retest

| Prior change | Evidence and next decision |
|---|---|
| Native u8/u16 textures, contiguous UVs and direct output | Retain. Removed host conversion and redundant copies. Check for leftover allocations. |
| Specialised raster and bounds kernels | Retain the existing split. Tier 2 reports zero private scratch on ten fast kernels and 39–97 VGPRs in f32. Measure actual occupancy again after each major rewrite. |
| GPU scan and small-list binning bypass | Retain. Dense binning now costs around 0.18–0.19 ms. Further scan tuning has a small ceiling. |
| Tri3 edge precalculation | Prior A/B found 0.646 vs 0.768 ms raster on large triangles and 10.57 vs 9.84 ms E2E on dense meshes. Preserve the existing crossover while testing general data reuse. |
| 8 × 8 tiles | Best dense result in the earlier sweep. The recorded 16 × 16 configuration is remapped to 8 × 8 in [HIP](../src/rileygpu/hip/riley_hip.hip#L703). Report actual launch dimensions. |
| Blanket LDS staging of 32 elements | Leave reverted. Fullraster raster throughput fell to 0.848× and dense raster reached 1.047×. Test smaller cooperative units only with evidence of repeated loads. |
| Three projected-coordinate planes | Leave reverted. Raster ratios were 0.969× and 0.959×. Indexed gathers generally consume xyz together. |
| Mapped output | Earlier configuration failed. Ordinary D2H is already about 0.29 ms in most cases. Distinguish mapping from pinned DMA. |
| Launch bounds and compiler level | Recheck independently. The earlier generic raster kernel regressed from 40–42 to 62–68 ms under a higher register allowance. Current kernels are different. |
| Camera symbol, compact hull, LUT memory, hot/cold bounds | Reverse each independently on today's baseline. Smaller storage can increase arithmetic, address streams or submission overhead. |
| Async transfers, pinned flags, optimistic retries, persistent host arrays | Check allocation, waiting and retry counts. An async API call by itself does not establish overlap. |

## Experiments

### Measurement and attribution

1. **Count useful work.** In a diagnostic build count tile references, candidates per pixel, AABB and hull passes, Newton calls, iteration and failure histograms, accepted samples, winner changes and texture border frequency. Record active lanes at solver entry, each iteration and shading. Compare mean iterations with the wave maximum. Aggregate within waves or blocks and keep counters out of timing builds.

2. **Inspect generated AMD ISA.** Record VGPRs, SGPRs, scratch, LDS, occupancy limits, scalar and vector loads, execution-mask changes, divisions and instruction footprint per kernel. Check whether LLVM already hoists dtype dispatch, clamps or uniform gathers. Zero scratch is useful evidence but insufficient to establish throughput. See [AMD on occupancy](https://gpuopen.com/learn/occupancy-explained/) and [register pressure](https://gpuopen.com/learn/amd-lab-notes/amd-lab-notes-register-pressure-readme/).

3. **Use genuinely paired measurements.** Build A and B separately, warm both, then randomise AB or BA within 15 paired blocks. Match workload and power mode, record clocks and temperature where possible, and repeat promising changes in a second session. Report raw paired differences, median percentage change, uncertainty and Wilcoxon signed-rank results for E2E and the affected stage. Use Holm correction for simultaneous case claims. Pairing unrelated saved runs by file number cannot remove thermal drift.

4. **Complete timing coverage.** Log scene setup, allocations, preparation, submission, waits, event creation, scatter overflow, multiroot retry and output handling separately. Verify that the reported E2E boundary matches the CPU comparison and record an outer wall clock including teardown. [Scene creation](../src/rileygpu/zig/rileygpu.zig#L507) defers destruction beyond the internal render timestamp. Preserve the original metric alongside any extra timing.

### Host work and transfers

5. **Avoid unused frame scratch.** [The Zig renderer](../src/rileygpu/zig/rileygpu.zig#L561) requests a full frame when overlap is off, even if a contiguous output receives D2H directly. Allocate fallback storage only when needed. This saves a 6.4 MB request in these runs. Check committed pages and elapsed time before claiming a bandwidth saving.

6. **Consolidate device allocations.** [Scene creation](../src/rileygpu/hip/riley_hip.hip#L625) separately allocates reference and projected coordinates, connectivity and two bounds arrays. Plan checked, aligned offsets for immutable scene data and a separate reusable frame workspace for projected data, hulls, tile lists and output. Keep growth and exceptional allocations explicit. Measure allocation count, peak bytes, first render and repeated renders, including release costs.

7. **Isolate destination memory behaviour.** Rotate case order, alternate fresh and reused destinations, compare touched and untouched pages, measure a standalone copy and test the same destination across meshes. Count page faults where possible. Include any deliberate page preparation in production timings. Resolve the dense Tri3 anomaly before redesigning output storage.

8. **Compare pinned DMA and registration.** Test pinned input and output independently, then registration of suitable existing allocations and reusable staging. Account for registration, staging copies and unregistration. Compare cold and repeated calls on shared memory and discrete VRAM. Reject a change that only moves work outside the timer.

9. **Eliminate repeated host passes.** Time validation, descriptor preparation, connectivity and field packing, camera preparation, contiguous conversion and allocator calls. Pass already validated contiguous slices through with correct lifetimes. Fuse required conversions where possible. Preserve early boundary errors. Count bytes read and written per node before and after.

10. **Reduce transfer submissions.** Group compatible static uploads when the source is already contiguous, reuse immutable data for its valid lifetime and avoid restaging unchanged inputs. Prove invalidation for in-place updates, deformation, changed fields and textures. Include CPU packing costs. Never assume pointer identity proves immutable content.

11. **Shrink camera arguments.** Compare the current roughly 1.1 KB constant symbol against compact by-value arguments and a small read-only device record. Separate fields needed by geometry from raster fields. Measure symbol update time, scalar loads and concurrency correctness with multiple cameras.

### Raster scheduling and candidate work

12. **Separate logical tiles from execution groups.** Compare 4 × 4 tiles packed two per wave32, 8 × 4, 4 × 8, 8 × 8 and 16 × 4 with equal output ownership. The dense average is about 16 image pixels per element. Smaller tiles reduce false candidates but increase bin references. Record both effects and test partial image edges. Parameterise wave width.

13. **Reject disjoint tiles conservatively.** During binning bound signed edge values across the tile's complete sample domain. Reject only when the whole domain is provably outside. For curved or distorted projections use certified enclosing bounds or retain the reference. Count eliminated candidates against extra binning cost. See [Laine and Karras](https://research.nvidia.com/publication/2011-08_high-performance-software-rasterization-gpus) and [Kenzel et al.](https://www.tugraz.at/fileadmin/user_upload/Institute/ICG/Images/team_steinberger/Pipelines/SIGGRAPH-2018_cuRE-authorversion.opt.pdf).

14. **Encode conservative coverage masks.** One 64-bit mask can describe candidate pixels in an 8 × 8 tile. Reject a pixel only when no subsample can contribute. Use masks before connectivity gathers and retain exact sample evaluation for admitted candidates. Compare the added reference bytes and mask construction with saved hull tests and solves.

15. **Schedule work by element–tile intersection.** The [current pixel loop](../src/rileygpu/hip/rasterengine_hip.hpp#L480) makes each lane traverse a candidate list. Prototype assigning a subgroup to an intersection and distributing samples over its active footprint. Load geometry cooperatively. Keep the tile as the output owner and resolve candidates in the required order. Compare lane utilisation, scratch traffic and synchronisation. A floating-point atomic maximum cannot reproduce the depth tolerance and element-index tie rule.

16. **Test smaller cooperative batches.** Compare four and eight references at a time with the reverted 32-element approach. Stage bounds and indices separately from full geometry. Measure barrier stalls, LDS occupancy, inactive lanes and repeated gathers. Require evidence that large projected elements remain efficient.

17. **Exploit wave-uniform reads.** Check whether the compiler already scalarises element indices and connectivity. Compare explicitly uniform descriptors, cooperative lanes and shuffle broadcasts without block barriers. Handle partial waves and divergent membership correctly. Retain a portable variant if the generated code is equivalent.

18. **Pack geometry during bounds construction.** Replace the dependent element → connectivity → node chain with contiguous element-local records emitted while nodes are already live. Compare projected xyz records against polynomial coefficients and separately measure the cost of duplicating shared vertices. Retain the AoS baseline. Track total bytes, cache misses and geometry plus raster time.

19. **Shorten winner state.** Carry the winning element, depth and reference coordinates through the candidate loop. Recompute shape weights once for the winning shader. Quad9 currently has source-level arrays for nine candidate and nine winning weights. Inspect actual register allocation and compare the recomputation cost with occupancy gains.

### Higher-order inverse mapping

The [Newton solver](../src/rileygpu/hip/geometrykernels_hip.hpp#L139) already precomputes target-dependent nodal terms. Each iteration still evaluates weights, two derivative arrays, two residuals, homogeneous depth and four Jacobian components. Quad9 has 63 explicit FMA accumulations per iteration before basis arithmetic and step logic. Measure the number of waves paying this cost. [Mittal et al.](https://arxiv.org/abs/2501.12349) and [MFEM's point location documentation](https://mfem.org/howto/findpts/) provide related GPU high-order inverse mapping work. Riley also needs projective depth, exact coverage and visibility.

20. **Measure the existing hull seed.** [The default](../src/rileygpu/zig/rasterconfig.zig#L84) is the centroid. With identical hull checks compare centroid and hull-derived reference coordinates. Separately compare pre-Newton hull rejection against binning-only checks. Track failures, accepted roots, per-wave iterations and total time. Validate seed changes against strongly curved and near-boundary inputs. Preserve certified multiroot handling.

21. **Precompute the first centroid evaluation.** At the fixed reference centroid, compute homogeneous position and both partial derivatives once per element. For a target (u,v) in the solver's coordinate convention, form the residual and Jacobian from nine scalars.

    ```text
    F = (u W − X, v W − Y)
    J = [ u Wξ − Xξ    u Wη − Xη ]
        [ v Wξ − Yξ    v Wη − Yη ]
    ```

    This removes repeated basis and derivative dot products for the first evaluation even on fully curved geometry. Preserve initial residual acceptance, determinant guards, step limiting and iteration accounting. Check cancellation from changing the order of operations. Measure additional coefficient traffic, especially for small elements.

22. **Test a local inverse-Jacobian predictor.** Estimate reference coordinates from the projected centroid and its inverse differential, using reference centre plus inverse Jacobian times pixel displacement. Refine with the complete curved projective equations. Guard ill-conditioned estimates, retain the original route when unsafe and verify root identity. Compare against items 20 and 21 individually. Their benefits overlap.

23. **Evaluate full-order residual polynomials.** Transform the homogeneous X, Y and W geometry into coefficients during element preparation. Tri6 spans 1, ξ, η, ξ², ξη and η². Quad8 adds ξ²η and ξη² and Quad9 adds ξ²η². Preserve all terms. Combine coefficients into the two target-dependent residual polynomials and evaluate values and analytic partials with shared Horner intermediates.

    ```text
    P  = a + bξ + cη + dξ² + eξη + fη²
    Pξ = b + 2dξ + eη
    Pη = c + eξ + 2fη
    ```

    Keep interpolated W for convergence and depth. Evaluate original nodal weights for the winning shader. Compare element-local centring, coefficient storage and register counts. Test conditioning at large offsets and near singularities. This works on curved elements without assumptions about nodal positions.

24. **Factor tensor-product basis evaluation.** For tensor-product bases, contract along ξ, then η. Reuse row values and derivative terms across residual, depth and both derivatives. For Quad9 the expression is P = Σⱼ Lⱼ(η) Σᵢ Lᵢ(ξ) Pᵢⱼ. Preserve Riley node ordering. Compare with the full polynomial form. At degree two, fewer temporaries may matter more than arithmetic count.

25. **Evaluate residual before derivatives.** Compute weights, residual and W, then perform the existing strict convergence check. Where permitted, compute the Jacobian only for lanes requiring another step or relaxed acceptance. A final successful Quad9 evaluation could avoid 36 Jacobian FMAs plus basis derivatives. Preserve robust-mode finite derivative checks. If one remaining lane keeps every wave executing the derivative block, the saving may be small.

26. **Centre homogeneous arithmetic locally.** Evaluate X′ = X − cₓW and u′ = u − cₓ, with analogous y terms. The real residual is unchanged. Test whether smaller intermediate values improve coefficient conditioning without extra work per iteration. Check subtraction error, principal-point offsets and projective signs.

27. **Reduce hull fan divergence.** [The current hull test](../src/rileygpu/hip/hulladaptive_hip.hpp#L244) searches a fan and lanes may exit on different triangles. For certified convex hulls compare incremental rejection, unrolled edge extrema and branchless signed half-space tests. Where the fan is needed for a seed, measure the combined cost. Preserve invalid-hull behaviour, winding, tolerance scaling and conservative inclusion. Measure precomputed edge bandwidth against rebuilding from compact vertices.

28. **Compact unfinished Newton work.** If histograms show long divergent tails, compare a short initial pass followed by a continuation queue containing only unfinished samples. Preserve previous iterates, checkpoints, remaining iteration allowance and depth ownership. Include queue creation, launch and state traffic. Reject if the extra pass outweighs avoided idle lanes.

29. **Share spatial predictors.** A local reference anchor and inverse differential can predict initial coordinates for neighbouring samples on the same patch. Test an anchor per element–tile intersection with independent refinement and safe recovery. Count anchor work, failed predictions and divergent tails. [GPU NURBS ray casting](https://www.uni-weimar.de/fileadmin/user/fak/medien/professuren/Virtual_Reality/documents/publications/Ray_Casting_of_Trimmed_NURBS_Surfaces_on_the_GPU.pdf) provides related context for initialising iterative intersection. Never accept a predictor without solving to the original criterion.

### Higher-order texture reconstruction

[The convolution](../src/rileygpu/hip/textureops_hip.hpp#L316) is already separable. Fullraster Tri3 spends 0.632 ms rasterising nodal data, 2.355 ms with direct Catmull–Rom and 2.065 ms with LUT interpolation. The 1.723 and 1.433 ms increments include UV mapping and kernel resource differences. They are not isolated filter costs.

30. **Move invariant selection out of the stencil.** Resolve storage type and sampling configuration once per operation. Keep the same shared four- and six-tap algorithms for every mesh and shader. Check the ISA first. The [fast texture call](../src/rileygpu/hip/rasterengine_hip.hpp#L654) already supplies one channel as a literal. Avoid a separate kernel for every combination of mesh, format and filter.

31. **Construct all polynomial weights together.** For Catmull–Rom at fractional coordinate f in [0,1), share powers or Horner terms across the four weights.

    ```text
    w0 = −0.5f + f² − 0.5f³
    w1 = 1 − 2.5f² + 1.5f³
    w2 = 0.5f + 2f² − 1.5f³
    w3 = −0.5f² + 0.5f³
    ```

    Apply the same derivation to Mitchell–Netravali and B-splines using the existing parameters. Retain normalisation. Mathematical partition of unity does not guarantee a floating-point sum of one. Check direct and LUT methods independently.

32. **Construct row and column addresses once.** Clamp four or six row and column indices once per footprint, outside channels and convolution loops. Compare with one footprint bounds test followed by direct loads for fully interior samples. Preserve independent clamp semantics on borders and small textures. Test rotated UVs, arbitrary scale and samples exactly on edges.

33. **Pack adjacent exact texels.** Compare four packed row loads for a 4 × 4 u8 footprint with scalar loads. Test compiler vectorisation, safe unaligned access, aligned word extraction and u16 pairs. Avoid out-of-range reads even on the last row. Preserve conversion and accumulation order. Measure unpack instructions and transactions because coalescing can already eliminate some traffic.

34. **Narrow verified offsets.** Validate maximum byte offsets including stride, channels and element size. Use 32-bit arithmetic within proven bounds and wide arithmetic otherwise. Inspect generated addresses and register usage. Keep all host size calculations checked.

35. **Compare point-sampled HIP images.** Retain exact integer reads and perform higher-order filtering in software. Compare pitch-based and array-backed objects where supported. Verify channel type, texel centres, unnormalised addressing and edge clamp. Charge array preparation and object lifetime to the same E2E workload.

36. **Evaluate exact gathers.** Where supported, test four 2 × 2 gathers for a cubic footprint. Verify component order, integer precision, coordinate convention and borders against scalar reads. Measure instruction count and throughput against packed buffers. Keep a portable fallback.

37. **Store LUT entries as weight vectors.** The current symmetric table needs several independently addressed values per axis. Test adjacent vectors of complete weights with the existing interpolation convention. A 1024 × 4 float table occupies 16 KiB per filter before padding. Compare constant with read-only global storage under coherent and scattered UV access. Preserve existing sampling positions and endpoints.

38. **Compare arithmetic and LUT access after optimisation.** Repeat direct and LUT timings for the same filter families. Direct polynomial evaluation may become competitive after removing generic branches. Lanczos may still benefit strongly from lookup. Keep the caller's chosen numerical method intact.

39. **Test neighbourhood reuse.** Measure unique source texels per wave, then compare shuffle exchange or small shared patches with halo loads against cache-backed reads. Use arbitrary curved and rotated UVs, including minification and magnification. Count footprint discovery, synchronisation and conversion costs. Avoid assumptions about neighbouring pixel addresses.

40. **Contract the stencil as a polynomial.** Compare generating weights and taking dot products with evaluating sample-derived cubic coefficients using Horner's rule. Measure dependency depth, registers and rounding error. Preserve the original boundary and normalisation rules.

**Literature boundary.** [Sigg and Hadwiger](https://developer.nvidia.com/gpugems/gpugems2/part-iii-high-quality-rendering/chapter-20-fast-third-order-texture-filtering) combine adjacent same-sign terms using hardware linear interpolation. Cubic B-splines can use four bilinear reads in 2D. Catmull–Rom's negative outer lobes motivate [a nine-read construction](https://gist.github.com/TheRealMJP/c83b8c0f46b63f3a88a5986f4fa982b1). Hardware interpolation precision can bias subpixel results. Exclude these approximations from the implementation shortlist. Exact point reads and software reconstruction retain numerical control.

### Compiler and resource use

41. **Sweep launch bounds per kernel family.** Compare default bounds with 64, 128 and 256 where legal for every corresponding launch. Record actual block dimensions, VGPR allocation, occupancy and execution time. Recheck after changing basis evaluation or sampling. Never launch more threads than the compiled bound.

42. **Reverse-test compiler level.** Compare `-O2` with `-O3` on the same source and floating-point settings. Inspect inlining, unrolling, code size and scratch. Exclude relaxed arithmetic flags.

43. **Compare fused and separate visibility and shading.** If texture plus Newton substantially increases register pressure, emit winning IDs and reference coordinates, then shade separately. Include intermediate writes, reads and launch costs. Preserve sample-level visibility and integrate after reconstruction.

44. **Control inlining and unrolling.** Independently vary nodal loop unrolling, texture loop unrolling and outlining of uncommon fallback code. Compare code size and register lifetimes with actual throughput. Recheck the general distortion and multiroot routes.

## Portability and verification

Keep one mathematical implementation. Tune tile shape, workgroup size, cooperative batch size, launch bounds and memory access using measured device characteristics. Start with portable defaults. Add RDNA 3, 3.5 and 4 overrides only after equivalent measurements. Avoid hardcoded CU count, mandatory mapped memory, assumed cache sizes and fixed wave width. Report first-call and repeated-frame results separately on integrated and discrete GPUs.

For each change run `zig fmt --check . && zig build test-verif-basic` in default f64 during Stage 1. Benchmark the existing f32 workloads separately. Respect the Stage 2 boundary for full parity and precision studies. Do not relax stopping criteria, iteration limits, depth tolerances, root certification or the 1e−4 px DIC requirement. Maintain distortion at subsample positions before integration and preserve shape functions, node order, pixel centres, dtypes and output layout.

Add analytic and invariant checks for curved and deformed patches, large coordinate offsets, shared edges, near-singular mappings, perspective, multiple roots and depth ties. For textures use impulses, constant and ramp reproduction where applicable, fractional positions, tiny images, borders and nonlinear UV maps. Include overlapping surfaces, irregular element sizes and rotated camera views as generality checks. An improvement confined to the planar benchmark is insufficient.

## Illustrative engineering budgets

These are allocations of the target time, not forecasts. Each stage competes for the same total budget. The first column combines initial setup H2D and residual overhead.

| Stage, ms | Fullraster Tri6 direct current | Budget | Geom Quad9 current | Budget |
|---|---:|---:|---:|---:|
| Initial setup and other | 0.875 | 0.300 | 5.246 | 1.450 |
| Frame upload | 0.500 | 0.300 | 0.669 | 0.350 |
| Geometry and binning | 0.088 | 0.060 | 2.064 | 1.180 |
| Raster and shading | 4.064 | 1.470 | 13.332 | 4.400 |
| Download | 0.287 | 0.290 | 0.293 | 0.290 |
| **Total** | **5.814** | **2.420** | **21.604** | **7.670** |

## Top ten general-purpose optimisations

Ranked by expected E2E opportunity across workloads, without an effort penalty. Reach counts indicate eligible benchmark cases, not guaranteed wins. The 16 inverse-mapping cases comprise 12 fullraster and four geom rows. All ten textured cases are fullraster. Overlapping improvements cannot be multiplied together. Test the components of each entry separately.

1. **Evaluate full-order projective polynomials and their derivatives together** (23–24, 26). Replaces repeated basis and derivative accumulation inside every Newton iteration across 16 cases. The strongest opportunity on genuinely curved elements. Track time per iteration, coefficient traffic and residual accuracy.
   - *1a (Item 23 — Monomial Horner polynomials)*: **Accepted** (see [astra_perf_eval.md](astra_perf_eval.md)). E2E gmean 1.022×–1.053× across `geomsweep` `1e2`–`1e5` (0 regressions; up to -9.4% E2E on `quad8`, -7.1% on `quad4`, -3.3% on `quad9`) and 1.041× on `fullraster` (up to -22.5% E2E on `quad8`); regressions confined to unlikely minimal-element textured `quad4`/`tri6` cases.
   - *1b (Item 24 — Tensor-product factoring for `quad4`/`quad9`)*: **Rejected and reverted** (see [astra_perf_eval.md](astra_perf_eval.md)). Statistically significant regressions vs 1a on `quad4` (+2.2% E2E / +3.9%–5.5% Raster across `geomsweep`) and `quad9` (+5.8%–10.7% E2E on textured `fullraster`, +0.4%–0.8% Raster on `1e2`–`1e4`).
2. **Reduce Newton iterations with better starting coordinates** (20, 22, 29). Compare hull, local inverse and shared spatial predictors across the same 16 cases. Prioritise reducing the maximum iterations per wave. Reject any change in accepted roots or coverage.
3. **Keep more lanes active during candidate processing** (12, 15, 17). Distribute element–tile work across subgroups with tile-owned depth resolution. The largest opportunity is the five dense cases where raster costs 2.9–13.3 ms. Verify mixed sizes and overlapping curved patches.
4. **Consolidate scene and frame allocations and eliminate repeated host passes** (5, 6, 9). All 20 cases incur setup. Removing redundant allocation and packing can address part of the roughly 0.75–3 ms unassigned interval. Measure individual components first.
5. **Avoid derivative work on converged samples and share the initial centroid evaluation** (21, 25). Applies across 16 inverse-mapping cases. The final residual test remains useful with any predictor. Initial centroid work overlaps with rank 2 and must be tested separately.
6. **Reject impossible candidates before gathering geometry** (13, 14, 27). Use conservative tile bounds, coverage masks and efficient hull predicates. Count saved solves and total geometry plus raster time. Dense meshes stand to gain most.
7. **Reduce upload and readback overhead** (7, 8, 10). All 20 cases return images. Dense high-order uploads and the anomalous Tri3 readback offer the clearest opportunities. Include preparation and registration in the result.
8. **Reduce live raster state and tune register use** (19, 41, 44). Recompute the winner's weights once and tune bounds on the resulting kernels. Resource tuning reaches all cases and shorter winner state principally benefits the 16 inverse-mapping cases.
9. **Reduce exact texture fetch and address work** (30, 32–36). All ten textured cases use the same footprint machinery. Compare shared row addressing, packed reads and point or gather access. Preserve exact texels and software reconstruction.
10. **Generate complete filter weights efficiently** (31, 37–38, 40). Share polynomial terms for direct filtering and vectorise lookup for LUT filtering. Covers both sets of five texture cases and extends to other high-order filters. Compare each method against its own baseline.
