# Molecular DFT Grid Construction (`Grids.build`) Performance Optimizations

The native molecular grid builder orders points by spatial proximity **before** evaluating the Becke partition. Each 64-point panel can then share a small set of nearby atoms. Most distant atom products terminate early. The builder packs the surviving points directly into the layout used by `nr_rks` and `nr_uks` and computes their shell screening labels once per geometry.

The [Python driver](../../pyscf_boost/dft/gen_grid.py) prepares quadrature rules and selects the supported path. The [C++ kernels](../../csrc/dft/grids.cpp) implement ordering, partitioning, compaction and shell screening with OpenMP and AVX2 or AVX-512. Unsupported partition schemes, overridden partition functions and unsorted grid builds use the PySCF build path.

## End-to-end grid setup

### Production defaults compared with unpatched PySCF

| System | Threads | PySCF (ms) | Native (ms) | Speedup |
|---|---:|---:|---:|---:|
| Penicillin V / def2-SVP | 1 | 5,536.2 | 305.7 | 18.11× |
| Penicillin V / def2-SVP | 4 | 4,189.9 | 81.8 | 51.25× |
| Water pentamer / cc-pVTZ | 1 | 1,366.1 | 53.1 | 25.74× |
| Water pentamer / cc-pVTZ | 4 | 1,251.7 | 16.0 | 78.47× |

These are median wall times for three fresh builds per implementation, alternating execution order. Both used `with_non0tab=True`, `(99, 590)`, NWChem pruning, Treutler radius adjustment and single-threaded BLAS. The AVX-512 native builder used the production denominator tolerances of `1e-15 / 1e-12`. PySCF prepares its conventional mask and padded point list. The native builder prepares only the active panels, shell labels and overlap data consumed by patched NumInt. These ratios apply to grid setup alone.

### Comparison with the previous plugin

The previous pyscf-boost implementation (`76c7a39`) evaluates every atom pair, sorts the resulting grid by 16-bit-per-axis Hilbert keys and prepares shell masks and packed panels separately. The optimized path uses 10 bits per axis, screened partitioning and direct panel construction. Both timings include the geometry preparation needed for the first integration call.

| System | Threads | Dense partition, sort afterward (ms) | Sort first, screen and pack (ms) | Speedup |
|---|---:|---:|---:|---:|
| Penicillin V / def2-SVP | 1 | 1,941.250 | 296.994 | 6.54× |
| Penicillin V / def2-SVP | 8 | 658.773 | 59.361 | 11.10× |
| Water47 / cc-pVDZ | 1 | 41,659.473 | 2,784.168 | 14.96× |
| Water47 / cc-pVDZ | 8 | 6,760.645 | 363.469 | 18.60× |
| Water pentamer / cc-pVTZ | 1 | 307.514 | 52.554 | 5.85× |
| Water pentamer / cc-pVTZ | 8 | 177.969 | 9.867 | 18.04× |

Across penicillin V and Water47 at one and eight threads, the geometric mean speedup was **11.92×**. The pentamer exercises the small dense kernel. These plugin benchmarks used looser screening than the [production measurements](#accuracy-at-production-tolerances).

The table reports medians of six paired AVX-512 runs with `(99, 590)` grids, NWChem pruning and Treutler radius adjustment. BLAS used one thread. Individual optimizations below were measured against their own baselines. Their percentage changes do not add up to the combined speedup.

---

## 1. Atomic Grids and Spatial Ordering

- **Share atomic grids by element.** Build radial coordinates, $4\pi r^2\,dr$ weights and angular point counts once per atomic symbol. Vectorize the Treutler–Ahlrichs radial rule with `numpy.float_power` to match PySCF's scalar rounding. Apply the requested radial pruning and generate each distinct Lebedev table once. Pass the element index of each atom directly to the native builder.
- **Expand each radial and angular product once.** In `build_native_grid`, expand the unique tables into separate $x$, $y$, $z$ and volume arrays. Translate local coordinates by the atomic center as needed. Combine translated element bounds to obtain the molecular bounding box. A lookup table with one entry per 256 input points locates the owner atom, with a short adjustment at atom boundaries. Native radial and angular expansion reduced setup time by 3.69% across the four primary cases.
- **Build 30-bit Hilbert keys.** Quantize each axis to 10 bits and vectorize the three-dimensional Hilbert transform. Only the ordering keys use quantized coordinates. The partition and AO kernels use the original double-precision coordinates. The standalone `hilbert_order` API preserves 16-bit resolution per axis with a stable sort of 48-bit keys.
- **Use a stable parallel radix sort.** Distribute the high 12 bits into 4,096 buckets. Schedule the largest buckets first and sort each nontrivial bucket in two local 9-bit passes. Equal keys preserve input order. The three histograms require 20 KiB of counters per worker, plus bucket offsets and records proportional to the point count. Reuse the output buffers for temporary keys and the permutation. In single-thread Water47 profiles, the whole ordering stage fell from 1.60 s with a stable NumPy sort of 48-bit keys to 0.12 s with the native 30-bit sort.
- **Optimize ordering for repeated integration.** Moving from 6 to 10 bits per axis cost 5.77% in fresh setup across the four primary cases. Water47 had 2.82% fewer nonzero panel–shell labels. Across the completed eight-thread PBE and r²SCAN cases, setup plus the first XC call took 5.11% less time and the next call took 6.51% less time.

---

## 2. Becke Partition and Screening Error

For a point owned by atom $A$ with signed quadrature volume $v$, the partitioned weight is

$$
w = \frac{vP_A}{\sum_i P_i}, \qquad
P_i = \prod_{j\ne i} s_{ij}, \qquad
0 \le s_{ij} \le 1,\quad s_{ji}=1-s_{ij}.
$$

For up to 16 atoms, `becke_panel_small_simd` evaluates every unordered pair. Compute each point-to-atom distance once per panel, then apply each switch to one product and its complement to the other. This halves the switch count compared with computing each row independently and avoids the cost of managing a short active list. For larger systems, `select_becke_atoms` and `becke_vec2_simd` use the following procedure.

1. **Choose six nearby atoms.** Estimate the panel center from its first, middle and last points. Reuse the previous selection while the center displacement stays within one quarter of the previous sixth-atom distance. Reset the selection at every 16-panel scheduling boundary so the result is independent of worker assignment. Sharing the selection across SIMD groups within a panel saved 4.35% in setup. Reuse across adjacent panels saved another 1.43% in a separate test.
2. **Complete six products against every atom.** [`becke_mutual_products`](../../csrc/dft/grids_common.h) forms partial partition products using only pairs within the selected set. `becke_near_products` completes those products against the remaining atoms. Both steps evaluate each pair once and update both products using complementary factors. For $N$ atoms, this takes $6(N-6)+15$ pairs per point. The sum $\sigma$ of the six finished products bounds the denominator from below. Each remaining partial product $q_i$ bounds $P_i$ from above.
3. **Screen the remaining products.** Maintain a separate allowance for each point. Omit a product only if its upper bound fits the remaining allowance, then subtract that bound. Protect the owner product wherever the point can survive the integration cutoff. The active list can shrink during evaluation.
4. **Complete surviving products.** Evaluate mutual pairs in the active list. For lists longer than 16, test for further exclusions during this step. Finish surviving products against initially discarded atoms, checking the allowance after batches of eight interactions. Dropping $P_j$ from the denominator still leaves $s_{ij}$ in every surviving $P_i$.
5. **Normalize once.** Add the completed surviving products to $\sigma$ and divide the volume-weighted owner product by this retained denominator.

On Water47, the first six products need 825 of the 9,870 possible atom pairs. The work saved depends on geometry and the tolerances. The worst case still visits every pair.

In the plugin comparison with looser screening, all stages together averaged 1,167 pair evaluations per point on Water47 and 300 of 861 on penicillin V. In single-thread Water47 profiles, ordering, screening and SIMD improvements together reduced partition time from 34.60 s to 2.43 s.

### Cumulative error bound and sign

Write $D\ge\sigma$ for the retained denominator and $E$ for the sum of the omitted products at their fully evaluated values. For $\sigma>0$, let $U=|v|q_A/\sigma$ bound the weight magnitude. The current absolute and relative tolerances are **$a=10^{-15}$ and $r=10^{-12}$**. Initialize each point's allowance to

$$
B = \frac{a\sigma}{\max(a/r,U)}.
$$

All omitted terms share this allowance, so $E\le B$ in exact arithmetic. With the owner product complete, $\hat w=vP_A/D$ and $w=vP_A/(D+E)$ give

$$
\hat w-w = w\,\frac{E}{D},\qquad
|\hat w-w|\le U\,\frac{B}{\sigma}\le a,\qquad
\frac{|\hat w-w|}{|w|}\le\frac{B}{\sigma}\le r \quad (w\ne0).
$$

The relative limit controls when $U\le10^{-3}$. Omitting a positive contribution increases the weight magnitude for either sign of volume. For positive volumes the errors therefore accumulate. These bounds cover denominator omission alone. Floating-point differences in distances, switches and product order also contribute to comparisons with PySCF. The resulting change in integrated density is $\sum_g\rho_g\,\Delta w_g$ for fixed densities and coordinates.

### Accuracy at production tolerances

With an absolute tolerance of `1e-15` and a relative tolerance of `1e-12`, the accumulated weight bias was positive on both systems. The signed sum isolates denominator screening by comparing weights before filtering against full denominator evaluation with the same distance kernel. The RMS error compares physical weights with unpatched PySCF at matching coordinates. Setup times are medians of four single-thread AVX-512 runs.

| System | RMS vs PySCF | Signed sum vs full denominator | Setup (ms) |
|---|---:|---:|---:|
| Penicillin V | 1.561e-15 | +2.098e-11 | 302.6 |
| Water47 | 6.374e-16 | +6.328e-11 | 2,970.8 |

One and four threads produced byte-identical packed coordinates, weights and shell labels on both systems within each ISA. The four-thread standalone partition matched every physical coordinate from PySCF exactly on AVX2 and AVX-512. Every weight difference was below `1e-12 + 1e-13 * abs(w_ref)`.

This comparison covers the default radial rule. The nondefault `radi.becke` rule is outside the supported scope. It can give very large volumes far from the nuclei. On water with `(12, 50)`, ten weights exceeded that comparison tolerance, including a difference of `3.94e-12` at a radius of about 38 bohr. This three-atom case evaluates all atom pairs, so denominator screening does not explain the difference.

---

## 3. SIMD Arithmetic and Parallel Work

- **Reuse atom-pair coefficients.** Compute the Treutler or Becke radius adjustment table once. Fold the inverse interatomic distance, radius adjustment and polynomial scaling into three coefficients per ordered pair. Evaluate the adjusted distance as a quadratic in the difference of the two point-to-atom distances. Precomputing this quadratic reduced setup time by 1.60%.
- **Shorten the switch calculation.** With the adjusted distance scaled by $1/\sqrt{2}$, apply $u\leftarrow u(1.5-u^2)$ three times. Use fused multiply-add instructions for the quadratic and cubic steps and a fused negative multiply-add for $P_j\leftarrow P_j-P_j s_{ij}$.
- **Keep nearby atoms in registers.** Process two SIMD vectors together, covering 16 points on AVX-512 or eight on AVX2. The six initial atoms fit two passes of three on AVX-512 and three passes of two on AVX2. Interleave independent distance and switch calculations. AVX-512 refines a masked reciprocal-square-root estimate with a cubic residual polynomial. AVX2 uses hardware square root. In a separate benchmark with looser screening, switching AVX-512 to hardware square root increased setup time by 10.8%.
- **Adapt to SIMD occupancy.** Vectorize the allowance and normalization when the whole group belongs to the first selected atom. During the final interactions, stop updating a vector when every lane fits its allowance and none needs the owner product.
- **Schedule by panel.** Assign chunks of 16 panels dynamically to balance unequal numbers of surviving products. Each OpenMP worker reuses private distance and product arrays, atom lists and coordinate buffers. This keeps intermediate products local to a panel and avoids a molecule-wide array of distances for every grid point. Shell screening uses a static schedule over the compacted panels.

---

## 4. Filtering, Packing and Shell Screening

- **Preserve the integration cutoff.** Keep points with $|w|>\min(10^{-20},\mathrm{grids.cutoff}/N_{\rm physical})$. Once a retained point is known in a chunk, an upper bound on the owner weight can retire small points early. If every point falls below the cutoff, retain the entire grid. This filter is separate from the denominator allowance.
- **Pack directly into 64-point panels.** Write survivors into separate coordinate rows in `(n_panels, 3, 64)` storage, compact the ranges in place and repeat the last coordinate in unused lanes. Parallel moves cover only the space already freed. The active weight count excludes padding.
- **Compute shell labels once.** Group consecutive shells by atomic center. Precompute shell bounds from exponents, contraction coefficients, normalization and angular momentum. Compute minimum squared distances to 16 centers at a time, reject distant centers and shells, and share a logarithm across surviving shells at a center. Generate the 64-point labels directly, eliminating the intermediate 56-point PySCF mask. The combined changes to mask preparation reduced single-thread Water47 time from 5.25 s to 0.21 s. Batching 16 centers alone reduced single-thread Water47 shell screening from 226 to 194 ms in a separate comparison.
- **Size the AO norm cache during screening.** As each worker writes a nonzero shell label, it adds the shell's AO count to the panel width. A panel needs one header and one record per group of up to three AOs. A prefix sum of these counts gives the offsets into `_ao_norms`. NumInt fills the records lazily. This removes a serial NumPy scan over the full panel-by-shell mask. Changing the NumPy block size alone saved less than 1% of grid setup time.
- **Reuse geometry across density updates.** Cache the packed grid, shell labels, overlap conditions and geometry-dependent pair masks. Native coordinates are read-only. Grid construction fixes the pair mask using the class default `NumInt.cutoff`. Rebuild the grid after changing the molecule.

With eight AVX-512 threads, counting AOs during screening reduced full grid setup from 421 to 388 ms on 47 waters/cc-pVDZ and from 323 to 277 ms on taxol/def2-TZVP. Each time averages two builds after one warmup on a (99, 590) grid with NWChem pruning. The packed coordinates, weights, shell labels and cache offsets matched the previous implementation exactly.

### Native grid contract

The native builder stores read-only coordinates in `_panels` with shape `(n_panels, 3, 64)`. Native NumInt uses these panels directly. `prune_by_density_()` returns the grid unchanged for every threshold. On first access, the `coords` property transposes and flattens the panels into a read-only `(size, 3)` array in weight order, excluding padding. It caches this array until coordinates change. Reading `coords` can therefore allocate a second copy. Assigning to `coords` raises `AttributeError` on native grids. Use `reset()` or `build()` to replace the grid.

The builder asserts that the native grid configuration is supported. It requires sorted grids, the original Becke scheme and a supported radius adjustment. Subclasses inherit the native builder. It does not call overrides of `gen_atomic_grids` or `get_partition`.

Native grids use 64-point shell labels even when built with `with_non0tab=True`. Calling `make_mask` on packed grids raises `NotImplementedError`. The fields `non0tab`, `screen_index`, `atm_idx` and `quadrature_weights` remain unset. The point list alone cannot supply the generating atom or its original quadrature volume for grid-response calculations.

### How panel layout affects integration

Compact panels let the integrator skip zero shells, group active AOs by screening bin and restrict density and matrix contractions to the surviving pairs. Contiguous point coordinates support SIMD Gaussian evaluation and reuse of primitive values across contractions and derivatives. Both UKS spin channels can share the same AO panel. Geometry-dependent masks persist across SCF steps. Density-dependent masks must be updated for each new density. See [numerical integration](numint.md) for contraction blocking, functional evaluation and parallel matrix accumulation.

### Earlier standalone `get_partition` experiment

The patch leaves PySCF’s standalone `get_partition` and `arg_group_grids` unchanged. The earlier optimized `get_partition` returned every physical point in atom order without the integration cutoff. For larger systems, it borrowed the output $x$ column for the permutation, scattered weights back to atom order and streamed the three coordinate columns afterward. The small dense path needed no spatial sort.

In a Water47 benchmark with looser screening, the standalone call was 12.10× faster at one thread and 13.41× faster at eight threads than the dense implementation with Python array assembly. These timings exclude atomic table generation. The native grid builder performs partitioning internally, so the standalone time is a separate measurement.

---

## 5. Rejected Approaches and Conditions for Retrying Them

Repeated comparisons of the same build differed by 0.49–0.79% overall. Treat smaller gains cautiously and check the complete grid build at both thread counts.

### Correctness failures to guard against

| Change tested | Evidence and decision |
|---|---|
| Apply an extra `1e-18` filter before packing | Restoring the original cutoff recovered 18,980 penicillin and 70,794 Water47 points. Test signed volumes, partial panels and the case where every weight falls below the cutoff. |
| Use the tail estimate at the radial peak to discard an entire high-angular-momentum shell | The molecular cases passed, but 84 synthetic cases failed. A single $g$ shell at 5 bohr and cutoff 0.1 received label 0 instead of 255. Retain the inner region where the larger contraction coefficient applies. The corrected version matched all 400 synthetic screens. |
| Change radial power rounding | Keep `float_power` for the Treutler rule. Compare the radial tables and derivatives directly. |

### Spatial ordering, packing and shell labels

| Change tested | Evidence and decision |
|---|---|
| Screen atoms in the original Lebedev order | Setup took 164% longer. A block could span opposite octants, and the compiler scalarized the switch. Check both spatial extent and emitted SIMD instructions before retrying. |
| Replace Hilbert keys with Morton keys | Water47 key generation fell from 22.4 to 14.7 ms at one thread, but candidate counts and nonzero shell labels increased. Overall setup rose 0.8%. Compare downstream partition and integration work. |
| Use AVX-512 bit tests and masked ternary logic for Hilbert exchanges | After 12 passes the gain was 0.38%, within timing noise. Recheck generated instructions and stable ordering of duplicate keys when changing compilers. |
| Use a full 18-bit histogram or remap the dense region | Parallel prefix work made the coarse histogram competitive for setup. Finer ordering paid off across repeated XC calls. Remapping reduced nonzero labels by 0.9–1.4% but increased ordering time. Reconsider coarse keys for workloads dominated by a single build. |
| Pack a 26-bit index and remaining key into one word, or reuse worker radix scratch | A larger first histogram raised prefix costs. Reused scratch reduced single-thread local sort time but cost 0.19% overall over twelve comparisons. Check large indices, reduced thread teams and memory use as well as scatter time. |
| Scatter into unused coordinate storage or pack owner and local index together | Extra radix work offset the first scatter gain. Packing the owner saved 0.28% overall but slowed eight-thread penicillin. Retest if peak memory becomes the limiting resource. |
| Parallelize every compaction step or skip the dense identity permutation | The early compaction variant saved only 0.35%. The retained method parallelizes safe ranges after enough space opens. Skipping the identity permutation slowed all one-thread standalone cases in four passes. |
| Group neighboring panels, change the distance reduction or precompute logarithm decisions | Panel grouping saved only 0.15%. Panel-relative squared norms cost 0.97% and per-center logarithm decisions cost 0.91%. Keep SIMD across centers and evaluate the logarithm lazily. |
| Add bounding-box rejection, four-center reductions and a special case for $s$ shells | The combination saved 0.27% overall. Revisit if shell screening accounts for a larger fraction of setup on a different basis. |

### Becke screening and arithmetic

| Change tested | Evidence and decision |
|---|---|
| Start with two or four atoms | Two atoms often gave a weak denominator bound. Four reduced initial work but raised Water47 candidates from 8.84 to 19.56 per group and cost 5.67% overall. Measure the surviving list as well as initial pair counts. |
| Start with eight or twelve atoms and geometric bounds | The eight-atom bound often required the fallback. The twelve-atom variant raised initial Water47 work from 825 to 1,614 pairs and cost 30.12%. A ten-atom selection improved RMS error at loose tolerances but required 1,355 initial pairs, already more than the six-atom kernel averaged in total. |
| Rank by atomic radius, sample three distances separately or specialize near a nucleus | Lower initial counts could leave more owners unfinished. The near-unit owner shortcut applied to only 54 of 286,636 Water47 groups. The extended owner test reached just 0.05–0.06% more groups and was skipped. |
| Remove distance sorting while retaining intermediate screening | Water47 mutual work rose from 2,036 to 2,384 ticks per group with little change in total time. Dropping intermediate tests as well reduced the cost for short lists. Reconsider ordering together with the point at which products can be excluded. |
| Fuse all six rows, generate the triplet loops or compute distances on first use | Combining the two triplets cost 0.97%. Generated loops added instructions. On-demand distances added 11 vector stack references and cost 1.88%. Recheck register pressure when changing compiler or SIMD width. |
| Gather partners for a single owner or split both vectors earlier | Gathers and horizontal products cost 1.83%. Earlier vector splitting had mixed results. Keep the shared loop until a vector can retire during the final interactions. |
| Vectorize both budgets unconditionally | The general version slowed both Water47 cases. Restricting the fast path to groups with a common first owner allows contiguous numerator loads and avoids per-lane owner bookkeeping. |
| Rearrange the cubic, replace two divisions with one or interleave distances and products | No repeatable full-build gain. One polynomial rearrangement moved 1,033 Water47 points across the filter. Check endpoint behavior and active membership even when all weights pass tolerance. |
| Add another square root refinement | A squared-residual correction increased the fraction of correctly rounded distances but cost 0.96% overall. Both versions stayed within one ulp on the sampled inputs. Check weight-cutoff crossings as well as distance accuracy. |
| Replace the AVX-512 square root approximation or evaluate all denominator terms | In a benchmark with looser screening, full denominator evaluation took 3.48× as long as screened setup. Combining full evaluation with hardware square root took 3.58× as long. Keep the full calculation as a numerical reference. |

### Corrections for accumulated bias

These tests deliberately relaxed the screening tolerances to amplify the error. The signed sums below use full denominator evaluation as the reference. Randomized results for a single seed can be misleading, so the sampling tests also measured the distribution over 128 seeds.

| Change tested | Evidence and decision |
|---|---|
| Add half the sum of discarded upper bounds to the denominator | Setup time barely changed, but the bias reversed to −1.787e-9 on penicillin and −1.907e-8 on Water47. The latter exceeds the original bias magnitude by 3.3×. A partial product can greatly exceed its final value. |
| Refine the midpoint with more switching factors | Four additional factors reduced the penicillin bias to −1.338e-10 but left −7.452e-9 on Water47 and added 23% and 35% to setup. Even eight factors left −5.968e-9 on Water47. A useful estimator must work across molecular sizes. |
| Randomly recompute the full weight and scale the correction by the inverse sampling probability | Sampling one point in 16 gave mean signed sums of −5.01e-13 and −2.69e-12 across 128 seeds. Individual sampled errors can grow 15×. For the timed seed, 204 penicillin and 485 Water47 points exceeded the PySCF comparison tolerance. Independent sampling triggered full work in about 64% of SIMD blocks. |
| Sample whole 16-point blocks | Sampling one block in 16 added 11% and 44% to setup and still amplified individual errors. Sampling half the blocks preserved pointwise error magnitudes before filtering but added 83% and 339%. Production screening stays deterministic to preserve pointwise accuracy and reproducibility. |
