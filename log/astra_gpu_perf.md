# Riley GPU performance experiments after Tier 2

This review extends [the optimisation roadmap](perf_opt_riley.md). It covers the HIP rasteriser from laptop integrated GPUs such as the Radeon 780M through discrete consumer GPUs such as the Radeon 9070 XT. All proposed gains are hypotheses. No new timings or hardware counters were collected for this review.

**Start by measuring how many lanes actually solve each candidate.** For dense meshes, reduce unnecessary candidate traversal and partially occupied solver waves. For large elements, reduce the cost of each inverse mapping. In both cases, test whether recomputing the winning shape weights frees enough registers to improve throughput.

The [performance guide](../../styleguides/guides/performance_oriented_software_guide.md) in the sibling checkout informs the approach. Keep independent correctness checks, measure representative workloads, minimise data movement, resolve common dispatch choices early and retain only changes whose measured gains justify their complexity.

## 1. Evidence and open questions

The following figures come from section 4.1 of the roadmap. They are Tier 2 ReleaseFast f32 medians over 15 runs, including H2D, for bench2_geom at 1600 × 1000 with roughly 100,000 elements.

| Element | GPU end to end (ms) | Speedup over CPU 8T |
|---|---:|---:|
| tri3 | 7.861 | 1.35× |
| quad4 | 9.592 | 1.50× |
| tri6 | 20.082 | 1.18× |
| quad8 | 21.292 | 1.06× |
| quad9 | 21.604 | 1.07× |

The three higher-order timings cluster together. These totals alone cannot distinguish geometry construction, memory latency, solver arithmetic and divergence. Capture a current f64 baseline first. The roadmap's original f64 numbers predate the Tier 2 changes. Keep precision, device, compiler, workload and transfer accounting fixed within each comparison.

Tier 2 already split the fast kernels, removed observed f32 fast-path scratch spills, moved the scan onto the GPU, bypassed binning for small scenes and selected 8 × 8 tiles for the default no-PSF path. Binning alone took about 0.13 ms in the reported dense experiment. Further binning work should primarily reduce downstream raster time. The tri3 precomputation crossover is a useful precedent for testing separate strategies at low and high element reuse.

## 2. Measurement plan

Build optional diagnostics separately from the timed kernels. Compile them out of production. Accumulate wave or block summaries and reduce them after the launch. Avoid global atomics per sample. Check that the diagnostic path produces the same image.

| Measurement | How to interpret it |
|---|---|
| References per tile, mean, p95, maximum and empty fraction | Distinguish typical traversal cost from a few expensive tiles |
| Candidate visits per sample, AABB survivors, hull survivors and solver calls | Identify where rejection saves expensive work |
| Active lanes at solver entry and each iteration | Separate sparse initial coverage from divergence during convergence |
| Iterations per solve and maximum per participating wave | Identify whether better seeds or exceptional work queues could help |
| Successful hits per sample and depth replacements | Bound the opportunity for early depth rejection |
| Fraction of tiles touching uncertain elements | Estimate the cost of frame-wide fallback |
| VGPRs, SGPRs, scratch, LDS and achieved occupancy by kernel | Detect resource limits and compiler regressions |
| Cache hits, bytes transferred and memory throughput where available | Test whether staging or layout changes reduce actual traffic |

For wave utilisation, sum participating lane counts over dynamic solver steps and divide by the sum of wave widths over those steps. Also report total steps and total solved samples. Higher utilisation can coincide with more work. Record disabled hull tests separately from successful hull tests.

Retain all 15 bench1_fullraster and five bench2_geom cases. Add controlled sweeps as needed.

- Vary element count at fixed resolution, then vary resolution at fixed element count.
- Compare identical meshes in spatial and shuffled storage order with logical IDs preserved.
- Compare affine and curved mappings, single and overlapping layers, and sparse versus widespread uncertain elements.
- Sweep sub_sample through 1, 2 and 4. Separate cold setup, first frame and steady-state resident frames.
- Use identical inputs, launch settings except the parameter under test, precision and compiler flags. Alternate baseline and candidate runs to limit laptop thermal bias. Record warmups, repetitions, median and spread. Repeat small gains in independent runs.
- Report setup H2D, frame H2D, geometry, binning, raster, PSF, D2H and wall time. Record peak memory and output error. Use GPU events for stage timings and host elapsed time for end to end. Overlapped stage totals need not sum to wall time.

## 3. Dense meshes

### 3.1 Filter candidates below tile granularity

In [the fast candidate loop](../src/rileygpu/hip/rasterengine_hip.hpp#L480), each pixel walks its tile list. AABB and optional hull tests precede projected node gathers. With full coverage and no overlap, 1.6 million pixels over 100,000 elements imply a nominal 16 pixels per element. An 8 × 8 tile contains 64 pixels. Actual coverage depends on element shape, alignment and overlap.

Keep 8 × 8 binning initially. During scatter, compute four conservative overlap bits for the four 4 × 4 quadrants. Test a layout where each wave processes an 8 × 4 strip and another where lanes map to two 4 × 4 quadrants. Skip references whose mask misses the entire group. Compare against compact per-subtile lists if many references still reach the loop. Preserve reference order within each filtered list.

For single sampling, also compare a 64-bit per-reference pixel mask computed from the existing AABB predicate. This costs eight extra bytes per reference. For multiple samples, reject only when every sample is outside. Preserve inclusive endpoints, partial edge tiles and the existing sample coordinates. Avoid assuming a fixed native wave width.

A ballot after the existing predicate may duplicate compiler-generated control flow. Inspect generated instructions and measure dynamic candidate iterations, lane counts and total scatter plus raster time. Drop the mask if its construction and bandwidth outweigh saved traversal.

### 3.2 Compact single-mesh references

[TileElemRef](../src/rileygpu/hip/elemtilebinning_hip.hpp#L15) stores two 32-bit indices. The single-mesh fast path reads only elem_idx. Compare a four-byte index stream with the existing eight-byte records and an eight-byte index-plus-mask variant. Keep generic mixed-mesh references intact. Match allocation sizes, scatter writers, capacity checks, retry paths and raster readers. Exercise overflow retry and empty tiles. Halving record size does not imply halving measured memory traffic.

### 3.3 Improve locality and test staging

The gather chain runs from reference to connectivity to projected coordinates. Compare original order, Morton ordering by reference-space centroid and the same ordering with node renumbering. For static views, test projected-space ordering. Apply consistent permutations to coordinates, fields, UVs and connectivity. Retain original IDs for depth ties and preserve candidate order where tolerance comparisons depend on it. Charge sorting and remapping to setup and report break-even frame count.

Test separate layouts for geometry and raster. Adjacent geometry threads may benefit from SoA while raster lanes often read the same element. Compare existing interleaved coordinates, separate component arrays, small blocked arrays and contiguous per-element coordinates. The last duplicates shared nodes and adds geometry writes. Measure those costs.

Revisit the roadmap's LDS proposal using the current 64-thread default tile. The original estimate assumed 256 threads. Uniform reads can already benefit from caching. Compare direct reads, staging only bounds, staging coordinates only for surviving candidates and full cooperative batches. Sweep small batch sizes against actual list lengths. Ensure all threads reach block barriers, including lanes outside the image. Track barriers, LDS use, occupancy and bytes read.

## 4. Higher-order inverse mapping

### 4.1 Recompute winning weights

[The fast kernel](../src/rileygpu/hip/rasterengine_hip.hpp#L472) carries candidate and winning weights across candidate processing. Two nine-element double arrays represent 144 bytes of logical values per thread. Actual allocation depends on compiler optimisation.

Keep hit status, winning element, inverse depth and parametric coordinates. Evaluate weights once after traversal for shaders that need them. Skip reconstruction for direct parametric texture coordinates. Check that every accepted solver exit returns coordinates corresponding to the original weights, including stagnation exits. Preserve the original shape evaluation and shading accumulation order. Compare generated register counts, scratch, occupancy and time for nodal and texture kernels separately. Zero spills still leaves room to shorten register lifetimes.

### 4.2 Evaluate homogeneous mappings in polynomial form

[The Newton loop](../src/rileygpu/hip/geometrykernels_hip.hpp#L189) constructs target-dependent nodal terms, evaluates shape values and derivatives, then accumulates two residuals, four Jacobian entries and interpolated depth. For quad9 this is 63 source-level accumulated FMAs per iteration before shape evaluation and the Newton update.

Prototype tri6 first. Each homogeneous component X, Y or W has the quadratic form

    P = a0 + a1 ξ + a2 η + a3 ξ² + a4 ξη + a5 η²
    Pξ = a1 + 2 a3 ξ + a4 η
    Pη = a2 + a4 ξ + 2 a5 η

Derive coefficients from the exact nodal basis and ordering. With pixel targets measured relative to the existing camera offsets, preserve the residual signs

    Rx = target_x W − X
    Ry = target_y W − Y

Apply the same linear combinations to the derivatives. Compare factorised evaluation with the existing nodal formulation. Test coefficients constructed after gathering nodes and coefficients precomputed during geometry processing. Measure extra geometry writes, coefficient loads, per-iteration instructions, register use and iteration counts. Large elements amortise setup over many samples. Dense meshes may favour recomputation.

Extend to quad8 and quad9 only after tri6 shows a benefit. Preserve the distinct polynomial spaces of the two families. Validate values and derivatives against the nodal basis at nodes, edges and interior points. Floating-point reassociation can change residuals near convergence. Retain determinant, progress, step, domain, depth and root-selection checks. Compare accepted roots and coverage as well as image error.

### 4.3 Predict a better initial seed

Compare the existing centre and hull seeds with a first-order inverse around the reference centre q0. For projected screen mapping p and its screen-space Jacobian J, use

    q_seed = q0 + inverse(J(q0)) (pixel − p(q0))

Compute the centre and inverse once per element. Use the derivative of the perspective-divided mapping and consistent pixel offsets. Restrict the trial to certified single-root mappings. Retain the original seed for singular or unsuitable estimates and retry the original path on failure. Include coefficient traffic and retries in timing. Check iteration tails, edge pixels and strongly curved elements. A lower average iteration count alone is insufficient.

### 4.4 Analytic quad4 candidate

For a fixed pixel, each homogeneous residual is bilinear in ξ and η. Write them as A(ξ) + B(ξ)η and C(ξ) + D(ξ)η. Elimination gives A D − B C = 0, at most quadratic in ξ. Recover η using the better-conditioned denominator. Handle the affine limit and cancellation explicitly.

Validate candidates with the original residual, domain and depth tests. Fall back to the existing solver for degenerate elimination, ambiguous roots or poor conditioning. Start with certified single-root quad4. Test nearly affine, foreshortened, edge-on and curved projected cases. Compare divergence and time against both baseline and improved seeds.

## 5. Full-frame and texture paths

### 5.1 Specialise common launches selectively

The small-scene bypass removes binning but retains general winner selection. For exactly one active certified single-root element, pass its actual ID directly, test coverage, solve, shade and store. Eliminate traversal, competing depth state and repeated connectivity lookup. Keep background and invalid-depth handling. Test a two-candidate triangle variant separately with original tie rules.

Independently specialise sub_sample = 1 to remove runtime loops, accumulation and averaging. Preserve the half-pixel centre. Compare each change alone before combining them. Track build time and binary size. Limit instantiations to configurations with repeatable gains.

### 5.2 Split interior and boundary texture sampling

[The convolution loop](../src/rileygpu/hip/textureops_hip.hpp#L318) calls the clamped fetch helper for each tap. Check the complete footprint once. For interior samples compute row bases once and use contiguous direct loads. Keep the existing clamped path near boundaries and for textures smaller than the footprint. Inspect ISA first for clamp operations the compiler already hoists.

Test launch-time specialisation for native u8, single-channel, four-tap Catmull–Rom. Compare direct weights and LUT interpolation separately. Try packed row reads only where alignment and row bounds permit. Preserve coefficient normalisation, tap order, scaling and numeric conversion. Test corners, fractional UVs, odd row lengths and tiny textures. Compare hardware texture objects with point fetches before considering any hardware interpolation that changes arithmetic.

## 6. Exceptional work and depth

- **Tile-local fallback.** [Optimistic dispatch](../src/rileygpu/hip/riley_hip.hip#L818) remembers multiroot encounters. Flag tiles touching uncertain elements during binning. Give normal tiles to the fast kernel and exceptional tiles to the certified general kernel. Each exceptional tile must process all its candidates. Keep one writer per tile and compare classification overhead against the current frame-wide strategy. Account separately for any remaining geometry fallback.
- **Long Newton tails.** Only if iteration histograms justify it, run a short unchanged prefix and compact unresolved work for continuation. Preserve progress checkpoints, previous iterates, candidate position and winning state. Include queue storage, launch cost and any extra reads. Reject the approach if continuation traffic dominates.
- **Early depth rejection.** First count overlapping hits. Nodal extrema alone can be unsafe for higher-order mappings because basis weights may be negative. Investigate a conservative lower bound on positive W using Bernstein coefficients over the applicable domain, including accepted boundary tolerances and rounding margins. Only invert a proven positive lower bound. Disable rejection when the bound is inconclusive. Preserve the existing strict depth comparison and tie behaviour. Verify against unculled traversal on overlapping curved elements.

## 7. Multi-frame and optical workloads

Keep these experiments behind the current fullraster and geom focus.

1. Cache visibility for fixed geometry and camera when only fields or textures change. Store hit state, logical element ID and parametric coordinates per sample, plus mesh identity where needed. Invalidate on changes to geometry, camera, distortion, sample pattern, visibility or solver settings. Measure memory at full subsample resolution and break-even frame count. Deforming sequences generally require fresh visibility.
2. Reuse [PSF allocations](../src/rileygpu/hip/riley_hip.hip#L1587) with capacity-managed buffers and persistent coefficients. Test cooperative halo loads. Inspect existing combined convolution and integration kernels before extending fusion. Preserve subsample distortion, optical filtering and pixel integration order.
3. For long sequences, overlap independent transfers, computation and output with bounded reusable buffers and explicit events. Preserve frame order and prevent reuse before completion. Measure first-frame latency, steady-state throughput and peak memory separately. Include pageable versus pinned transfer costs where relevant.

## 8. Decision sequence and validation

| Pass | First experiments | Decision criterion |
|---|---|---|
| A | Baseline, counters, winning weights, compact references, texture interior, single sampling | Establish cost distribution and keep inexpensive measured wins |
| B | Subtile filtering, ordering, layout and LDS variants | Reduce total geometry plus binning plus raster time |
| C | Affine seeds, tri6 polynomials, remaining families, analytic quad4, single-element path | Improve solver throughput while preserving coverage and accepted roots |
| D | Exceptional tiles, PSF reuse, visibility cache and frame overlap | Demonstrate a gain on relevant complex scenes or sequences |

Avoid model-name branches. Use a small set of variants justified by workload properties such as element reuse, sample count and candidate density. Test on integrated and discrete hardware before claiming portability of a gain. Report unavailable devices explicitly. Repeat the winning combinations because independent improvements may compete for the same registers or bandwidth.

Stage 1 uses default f64 and the repository checks below.

    zig fmt --check . && zig build test-verif-basic

Use independent analytic cases for affine mappings, known polynomial fields and visibility ties. Exercise partial tiles, singular mappings, overlapping curved elements and texture edges. Check coverage, winning IDs, depth, parametric coordinates and final images. Retain existing tolerances and the 1e-4 px DIC UQ contract. Image agreement alone does not establish displacement accuracy.

Full CPU parity, demo comparisons and f32 verification belong to explicitly authorised Stage 2. Keep mixed precision deferred. Record exact commands, hardware, compiler, revision, inputs, timings, error metrics and untested paths for each experiment. Drop neutral or slower variants and retain the simplest implementation that meets the numerical and performance targets.
