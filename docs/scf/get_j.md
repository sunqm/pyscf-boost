# Direct Coulomb (`get_j`) Performance Optimizations

The full-Coulomb J engine uses the McMurchie–Davidson expansion to contract the density **before** evaluating interactions between primitive pairs. Each pair contributes a vector of Hermite density coefficients. The inner loop computes the Coulomb potential of these vectors, avoiding the construction of four-index AO integral blocks. The same algorithm runs on AVX2 ($W=4$ doubles) and AVX-512 ($W=8$).

---

## 1. AO and Hermite Transformations

For repeated builds, create `opt = VHFOpt(mol)` once and pass it to `get_j(mol, dm, vhfopt=opt)` or `get_jk(mol, dm, vhfopt=opt)`. The first J build caches the translated basis, Cartesian-to-spherical map and primitive-pair screening bounds. The first K build independently prepares exchange screening and integral tables. Neither cache stores the density or potential. Without an explicit optimizer, the cache lasts for one call. Rebuild the optimizer when the geometry or basis changes.

- **Exploit transpose symmetry.** Only $(D+D^T)/2$ contributes to J. Hold this symmetric density in the result array until the final potential is ready. Visit one triangle of shell pairs and restore symmetry after transforming the potential back to AOs. For spherical bases containing $d$ or higher shells, assemble a sparse Cartesian-to-spherical matrix $C$ from the nonzero entries of each shell type. Apply $CDC^T$ on input and $C^T J_{\rm cart} C$ on output. Skip both operations for Cartesian and pure $s/p$ bases.
- **Share work across contractions.** For each primitive pair, combine the contraction coefficients and AO density into one contiguous Cartesian block. Apply the Hermite expansion coefficients $E$ once to this block. On output, apply $E^T$ once and distribute the resulting Cartesian block to all contraction pairs. Skip products whose potential is zero.
- **Choose the representation by pair order.** Through $L=l_a+l_b=3$, unroll the $E$ recurrence for each shell shape. At higher orders store $3(l_a+1)(l_b+1)(L+1)$ one-dimensional coefficients. Contract the $y,z$ components for each pair of $x$ powers, then apply the $x$ factor. The reverse transform uses the same factors in reverse order. Taking absolute values gives the triangle bound without constructing a dense three-dimensional tensor.
- **Cache screening bounds.** Retain one double per primitive pair and the maximum bound. On later screened builds, combine these bounds with the Cartesian density $L_1$ norm to skip negligible products before forming $E$. Compute $E$ in per-thread scratch space and regenerate it on the reverse pass only for products with nonzero potential. Zero tolerance disables early pruning.

See [the Python wrapper](../../pyscf_boost/scf/vhf.py) and [md_pairdata.cpp](../../csrc/vhf/md_pairdata.cpp).

---

## 2. Bidirectional Screening and Product Merging

One interaction between products $i$ and $j$ updates both potentials. Let $B_i$ bound the response of an output AO pair and $d_i$ bound the density carried by product $i$. The two directions have different bounds, $B_i d_j$ and $B_j d_i$. A product with negligible density can still need a potential.

- **Tight Coulomb norms.** Through pair order three, evaluate the Hermite Coulomb norm using separate even and odd parity blocks. Completing the square keeps cancellation between the monopole and second derivatives numerically stable. At higher orders, sum absolute contributions for each Cartesian component before taking the maximum. Include contraction weights, spherical transformation norms and primitive counts in the output bound.
- **Prune before packing.** With $T=10\times$ `direct_scf_tol` and $N$ primitive pairs, discard $i$ only if $B_i\sum_j d_j < T$ and $d_i\max_j B_j < T/N$. Rescale each output bound by the surviving fraction of its shell pair so subsequent screening counts only live products.
- **Merge identical Gaussian products.** Translate the centers by a common origin. Interpolate each product from the same endpoint even when the two shells appear in reverse order. After screening, hash the exponent sum and center of each surviving product, then check exact equality. Shared exponents can yield the same product for several shell pairs. Combine their densities at the highest required Hermite order, sum their source bounds and retain the largest output bound. After contraction, distribute the common potential in reverse merge order.
- **Estimate the error from screening.** Bin $d_j$ by exponent and the top three fraction bits, giving eight bins per octave. For each possible cutoff, scale the largest omitted $d_j$ by $\max(40,\sqrt{N_\mathrm{cart}})$ and multiply by $B_i$. Keep the boundary bin. Use $0.8T$ for all angular orders, including rows computed entirely in FP64. This statistical model assumes some cancellation.
- **Choose precision in both directions.** For weak sources through order three, accumulate $(c_{l_j}d_j)^2$ by bin with $c=(16.54,19.31,22.54,26.38)$. The estimated arithmetic error is $2^{-24}B_i\sqrt{\sum_j(c_{l_j}d_j)^2}$. Require this estimate to be below $0.8T$ independently of integral screening. A monotone sweep tabulates the last strong block in each direction. Use FP32 only after both limits and only on complete pairs of SIMD blocks. A zero tolerance leaves all terms in FP64.
- **Contract weak sources.** For both product orders through three, subtract a common origin in FP64 and pack the relative coordinates, inverse exponents and Hermite densities in FP32. Each FP32 vector spans two FP64 blocks. Pad the last block with zero densities. Round the strong prefix up to a full FP32 vector and apply the same rolling pipeline to both precisions. Keep the transforms and thread reduction in FP64.

See [md_driver.cpp](../../csrc/vhf/md_driver.cpp) for pruning, merging and cutoff calibration.

### Independent thresholds for pruning, screening and FP32

Let $T=10\,\texttt{direct_scf_tol}$. The experiments below changed three tests independently. A primitive product could be removed only when both its output and source tests passed, using $pT$ and $pT/N$ respectively. The statistical integral screen compared the estimated omitted contribution to $sT$. The mixed row split compared the estimated roundoff to $rT$ in both directions. The resulting ratio in the bin sweep is $r/(s\,2^{-24})$. These factors need not sum to one. Each estimator covers a different operation and their errors can reinforce one another.

Single-thread tests used the pipeline described in section 4 as the baseline. Each comparison used the same pinned core for the control and candidate, one warmup and two samples per density at `direct_scf_tol=1e-13`. The table reports geometric mean reductions in warm build time on the three core systems. The two tighter uniform screens had their own baseline run. Sub-percent differences are inconclusive.

| Change | Pair $p$ | Screen $s$ | Rounding $r$ | AVX-512 | AVX2 |
|---|---:|---:|---:|---:|---:|
| Primitive pruning alone | 1 | 0.7 / 0.9 | 0.2 | 0.60% | 0.10% |
| Integral screening alone | 0.1 | 1 | 0.2 | 0.84% | 0.78% |
| FP32 threshold alone | 0.1 | 0.7 / 0.9 | 0.8 | 2.30% | 1.53% |
| Full screening thresholds | 1 | 1 | 0.8 | 3.08% | 2.57% |
| Uniform 0.8 screen | 1 | 0.8 | 0.8 | 2.14% | 1.48% |
| Uniform 0.7 screen | 1 | 0.7 | 0.8 | 1.73% | 1.02% |

The baseline used $p=0.1$, $r=0.2$ and $s=0.7$ through order three or $0.9$ above that. The paired entry in the table preserves that order dependence.

For each combined setting, we tested the six systems in the contraction study below plus water pentamer and vitamin C with cc-pVDZ and water decamer with def2-TZVP. Two ISAs, two densities and four values of `direct_scf_tol` (1e-13 through 1e-10 by decades) give 144 matrices. All errors below are maximum absolute element differences divided by $T$. The total compares with the zero-tolerance AVX-512 plugin. The rounding column compares with FP64 at identical screening. The last column checks the sum of errors from two calls, the first density and the increment, against the same single-call target as a diagnostic.

| $s$ with $p=1$, $r=0.8$ | Total | Above target | Rounding | Two-call sum |
|---|---:|---:|---:|---:|
| 1 | 1.079 | 3/144 | 0.734 | 1.213 |
| 0.8 | 0.839 | 0/144 | 0.477 | 1.012 |
| 0.7 | 0.737 | 0/144 | 0.726 | 0.831 |

At $s=1$, the same three violations remained in FP64. Unpatched PySCF confirmed the offending elements at $T=10^{-12}$ on the water decamer (both ISAs, error about 1.079e-12) and penicillin V (AVX2, 1.017e-12). Even with the original pair and rounding thresholds, changing only the integral screen to $T$ produced a 1.020e-12 error on the AVX2 water decamer. Most of the observed speedup came from allowing more FP32 work. The uniform 0.7 screen gave the most margin among the combined settings, including the two-call diagnostic. The implementation uses $p=1$ and $s=r=0.8$. This setting passed all individual builds. On the water decamer at `direct_scf_tol=1e-10`, the two-call sum exceeded the single-call target by 1.2% on AVX-512 and 0.7% on AVX2.

---

## 3. Pair Ordering and SIMD Traversal

- **Separate processing order from screening.** Use counting sort on products within each angular order. For nonzero sources, average the difference between output and density bin indices and add one octave (eight bins). Use this shift to align the density scale with the output scale, then take the larger of the output index and the shifted density index. This adapts to small density updates. Use two-octave bands on both ISAs. Within a band, group similar exponents and nearby centers on a $4\times4\times4$ grid so SIMD lanes tend to follow the same Boys path.
- **Precompute both row limits.** For each ket order, tabulate the last possible contributor in each direction using the true screening bins. Visit up to the farther endpoint, clipped to the current tile and the diagonal. For the two directional polynomials through pair order three, stop each update separately at a SIMD block boundary. Both directions still share the Boys values and include the full boundary block.
- **Stream one bra against $W$ kets.** Pack inverse exponents, center coordinates and Hermite density components into consecutive vectors. Apply the odd-derivative sign on ket packing and potential reduction. Accumulate both directions from the same Coulomb derivatives, with half weight on the diagonal because both updates reach the same product.

---

## 4. Boys Evaluation and Hermite Contraction

- **Share the Boys evaluator with [exchange](get_k.md).** Through total order 12, FP64 J and K use the same SIMD grid with spacing $1/32$ and degree-six Taylor interpolation. Adjacent orders reuse six grid values. AVX-512 splits even and odd powers into independent FMA chains, while AVX2 uses one Horner chain per order to limit register pressure. Higher J orders use a scalar Boys evaluator per lane.
- **Overlap grid lookup with argument refinement.** On AVX-512, use a 14-bit reciprocal estimate of the original denominator to select the grid row. Clamp that index independently so the table loads can start while the kernel refines the reciprocal of the clamped denominator. The Taylor offset and prefactor use refined values. Store $F_0$–$F_7$ and $F_8$–$F_{15}$ in separate arrays with one 64-byte cache line per row. Low orders can fetch the first row alone.
- **Fuse common rows.** For bra and ket pair orders $L\ge K$, specialize all $L\le3$ and also $(4,0)$, $(4,1)$ and $(4,2)$. Fuse scaled Boys evaluation, recurrence and both density contractions. The scaled form $F_m(x/d)/d^{m+1/2}$ becomes independent of $d$ in the asymptotic limit, so clamping the denominator lets near and far lanes share one interpolation.
- **Contract before expanding derivatives.** For $1\le K\le L\le3$, form the potential of each source as a polynomial in the center displacement and differentiate it for the destination. For example, the $(2,2)$ kernel uses a quadratic form, its trace and derivatives to avoid building a fourth-order tensor. For each output derivative, include its current value in the first multiply-add. This saves a separate addition at the end of the polynomial. For $(4,1)$, fold the first-order ket contraction into the last recurrence step.
- **Pack the general recurrence.** Store only derivatives with $t+u+v\le n$, requiring $\binom{n+3}{3}$ entries at total order $n$. Start with unrolled recurrences through order six and extend as needed. Build offsets from pairs of Hermite indices into this packed tensor only for active general rows and retain them across calls. Broadcast scalar bra coefficients at use to reduce register spills. Contract four ket components together and two bra terms at a time. Eight independent partial sums provide reuse on both ISAs. A tail of two components uses four sums per component, and a single component uses four sums.

### Overlap preparation and contraction

A fixed row uses the same bra for many ket blocks. Prepare the displacement, reciprocal square root and Boys argument for the next block before finishing the current contraction. The processor can overlap these independent instruction chains. A single contraction body handles short rows, odd block counts and the diagonal. The FP32 loop restarts lookahead at each reduction boundary, so the number and order of terms accumulated before widening stay unchanged. The FP64 loop uses the same schedule for every fixed order on both ISAs. General rows are unchanged.

One pinned thread ran the previous mixed implementation and then the candidate with the same compiler flags and affinity. Each system used one warmup and two timed samples each for the first RHF density after diagonalization and the next density increment, reusing the optimizer at `direct_scf_tol=1e-13`. Numbers are mean milliseconds per warm build. The geometric mean time reduction on the first three systems was **9.04% on AVX-512 and 10.07% on AVX2**. Together the two contraction objects lost 114,191 bytes of text.

| System and basis | AVX-512 before | After | AVX2 before | After |
|---|---:|---:|---:|---:|
| Water pentamer, def2-TZVP | 107.06 | 98.04 | 193.45 | 173.38 |
| Water pentamer, cc-pVTZ | 195.64 | 181.12 | 362.66 | 333.21 |
| Penicillin V, def2-SVP | 1097.30 | 974.02 | 1931.90 | 1706.17 |
| Water dimer, ANO-RCC-VDZP | 37.45 | 33.84 | 64.63 | 57.22 |
| Water pentamer, aug-cc-pVDZ | 147.17 | 131.44 | 256.09 | 223.95 |
| Water monomer, cc-pVQZ | 17.10 | 16.96 | 30.86 | 30.22 |

Checked both densities and ISAs at `direct_scf_tol` of 1e-13 and 1e-11. All 48 matrices matched the previous mixed implementation element for element. The largest absolute element error relative to a zero-tolerance plugin build used 69.9% of the native tolerance. Against FP64 with identical screening, arithmetic alone used at most 17.1%, within the 20% allocation used in that pipeline comparison. For the def2-TZVP pentamer on AVX-512, the maximum difference from unpatched PySCF at the tighter setting was 2.65e-13.

The following trials used the same density inputs. Short kernel comparisons used the two core water bases. Percentages describe separate experiments and do not add.

| Change | Observation and decision |
|---|---|
| Prepare two blocks together | Duplicating the FP32 contraction and extending paired FP64 preparation through order four saved about 2–4% on water. A two-way unroll pragma alone was neutral. Looking ahead one block gave better times and smaller code. |
| Change the reductions | Full-row FP32 bra sums and FP64 SIMD tree reductions separately changed water timings by less than 1%. Keep bounded FP32 sums and the existing FP64 reduction order. |
| Defer ket widening | A separate FP32 ket tile saved 1.5–3.0% on AVX-512 and at most 1% on AVX2. Its arithmetic error reached 84.6% of the native tolerance on penicillin V, exceeding the rounding allocation. This trial retained immediate FP64 updates. The bounded reduction below revisits this decision. |
| Replace the FP32 Boys expansion | Quadratic interpolation on the 1/32 grid with packed tables, early AVX-512 indexing and register transposes was 0.5–1.3% slower on water. Keep the small permutation tables. |
| Extend weak rows to (2,2), (3,2) and (3,3) | Added three kernels and packed higher-order ket columns. Beyond the retained pipeline, the core geometric mean fell only 1.1% on AVX-512 and 0.3% on AVX2. The packed layout below made the extra kernels more useful. |
| Combine a separate FP32 tile, full-row sums, wider mixed coverage and dense Boys tables | With the existing statistical selection, the combined trial saved about 9–17% on AVX-512 but used 77.3% of the native tolerance for arithmetic on penicillin V. The alternative cumulative cutoff calibrated by ISA and molecular span also missed the total target on the def2-TZVP pentamer (1.95e-12 against PySCF for a 1e-12 target). |

### Packed FP32 blocks and bounded accumulation

For a quartet $(ij|kl)$ the kernel orders are $L=l_i+l_j$ and $K=l_k+l_l$. Triangular traversal gives $K\le L$. The mixed path now covers all ten combinations with $L\le 3$, including $(2,2)$, $(3,2)$ and $(3,3)$. The last includes interactions between two $pd$ products. For total orders $N=L+K$ from three to six, interpolate the Boys functions on 16 equal intervals through $4(N+2)$ with degree $N+3$. This uses the existing FP64 samples and keeps the small permutation tables. Broadcast each bra coefficient once per row. Widen the partial sums before reducing across SIMD lanes. Both precisions now use the FP64 SIMD reduction tree, which changes the order of additions even at zero tolerance.

The two destinations accumulate in different directions.

- **Bra.** A lane sums contributions from successive ket blocks. Widen after 64 blocks for $L=0,1$ or 16 for $L=2,3$, where derivative terms can cancel more strongly.
- **Ket.** Each worker updates a packed FP32 buffer across at most 32 bra rows. For each ket order, track the first and last touched blocks. Add that span to the worker's FP64 tile, clear it and reuse the buffer for the next order. This amortizes conversion and bounds the number of updates independently of the tile size.

The prototype used dense quadratic Boys tables. With unrestricted FP32 ket accumulation the maximum error reached $6.04T$ on penicillin V even with the original seven kernels. On three core AVX-512 cases at $T=10^{-12}$, widening after 512, 128 and 32 rows gave maxima of $1.376T$, $0.751T$ and $0.701T$. The 32- and 128-row timings differed by less than 0.4%, while the arithmetic error at fixed screening rose from $0.332T$ to $0.668T$. At 512 rows, replacing $c_l$ by $\sqrt{c_l^2+511/2}$ still gave $1.28T$ total error. Scaling the coefficients by the measured excess over the arithmetic target gave $0.996T$ with no speed benefit. Retain 32 rows and the original statistical coefficients. On AVX2, shortening the ket block to eight rows with unbounded bra sums still gave $0.819T$ arithmetic error. Both limits matter.

The packed prototype also isolated the effect of the three extra kernels. With 32-row ket reductions and rolling preparation, extending the seven kernels through $(3,3)$ reduced AVX-512 time from 91.1 to 89.0 ms on def2-TZVP water, 171.4 to 164.8 ms on cc-pVTZ water and 861.8 to 820.4 ms on penicillin V. The final $(3,3)$ step alone saved at most 0.7%. It shares the same implementation as the other orders.

The final comparison used the same pinned single-thread protocol and densities as the pipeline study above. The baseline already had rolling preparation, seven mixed kernels and the same screening settings. Mean warm build times in milliseconds fell by **10.15% on AVX-512 and 8.26% on AVX2** across the three systems by geometric mean.

| System and basis | AVX-512 before | After | AVX2 before | After |
|---|---:|---:|---:|---:|
| Water pentamer, def2-TZVP | 96.73 | 88.27 | 171.29 | 160.24 |
| Water pentamer, cc-pVTZ | 179.79 | 164.06 | 330.13 | 307.87 |
| Penicillin V, def2-SVP | 948.17 | 825.90 | 1669.79 | 1478.04 |

All 144 individual matrices from the threshold study passed with a maximum error of $0.839T$ relative to the zero-tolerance plugin. Comparing the same 144 builds with FP64 at identical screening isolated a maximum arithmetic error of $0.493T$. The two-call diagnostic peaked at $1.012T$ on the water decamer. At four threads the maximum difference from unpatched PySCF on the def2-TZVP water pentamer was 3.18e-13 across both densities and ISAs at $T=10^{-12}$.

See [special_simd.h](../../csrc/vhf/special_simd.h), [md_contract_j.cpp](../../csrc/vhf/md_contract_j.cpp) and [md_tensors.cpp](../../csrc/vhf/md_tensors.cpp).

---

## 5. OpenMP Scheduling and Reduction

- **Balance triangular work.** Process longer shell rows first in both $E$ transformations, with private workspaces. During contraction, dynamically schedule blocks of 8–32 bra rows, aiming for 16 blocks per worker on the first tile. Start with high angular orders on multiple threads. Within a block, visit one ket order across all eligible bra rows to reuse data and kernel code.
- **Bound private ket storage.** Use one tile if the full FP64 ket output fits in 576 KiB per worker. Otherwise, pack consecutive ket blocks into 144 KiB tiles that can span angular orders. FP32 partial sums require another half tile. Within a tile each bra has one writer. Workers accumulate ket updates privately, then sum, apply parity and rescale the finished rows. Triangular traversal means no later tile needs to update them.
- **Reuse scratch space.** The calling thread retains work arrays at their largest requested capacities for each ISA. Each worker clears its potential rows while projecting the density. Release the temporary Cartesian density before transforming the potential back to AOs. This avoids repeated page faults at the cost of retaining memory between calls. The tile limit applies to private ket outputs. Pair records, densities, packed inputs and other arrays still depend on problem size.

---

## 6. Rejected approaches and conditions for retrying them

These experiments measured elapsed time against the best implementation at the time. Percentages refer to the indicated workload and cannot be added. Small differences that changed sign across inputs, thread counts or instruction sets were inconclusive. The [exchange guide](get_k.md#6-rejected-approaches-and-conditions-for-retrying-them) covers the corresponding K experiments.

Before repeating a trial, identify what changed in the algorithm, compiler, input distribution or accuracy requirement.

### Screening, ordering and transformations

| Approach tried | What happened and when to reconsider |
|---|---|
| Sort strictly by screening priority and remove spatial cells | J took **5.22% longer**. Even with one interpolation for mixed lanes, spatial grouping still helps entire vectors reach the distant-pair shortcut. Narrowing priority bands to one octave reduced candidate counts but increased time by 1.08%. Measure sorting and lane behavior alongside interaction counts. |
| Compute exact high-order source norms with SIMD Gram matrices | Extending the calculation through order 12 saved 2.08% on high-order tests, largely on isolated Ne atoms with cc-pV5Z and cc-pV6Z. Conventional warm eight-thread builds took 0.52% longer. Extra tables and another parallel pass may pay for workloads dominated by those orders. |
| Fold diagonal primitive pairs into a triangle before hashing | Most pairs are off-diagonal and exact product merging already removes the duplicates. The 0.21% apparent gain was within noise. Parallel filtering followed by hashing scattered survivors also failed to beat compacting the survivors first. |
| Keep dense $E$ tensors through pair order four | High-order calls took 3.14% longer and cold high-order calls took 5.02% longer. Start the factored transform at four. |
| Cache $E$ and product indices across calls | On one AVX-512 thread, retaining only bounds saved 18.6 MiB for penicillin V/def2-SVP and 28.7 MiB for tamoxifen/cc-pVDZ. In two-run comparisons of the final implementation, repeated full-density builds took 0.86% less time for penicillin V and 0.75% more for tamoxifen. These small differences show no clear timing advantage for caching coefficients. |
| Reduce the $E$ cache from 128 to 32 MiB without changing the fallback | Gly30 memory use fell from 430 to 347 MiB, but full builds took 1.94% longer and small updates 3.44% longer. The smaller cache used early pruning when the coefficients exceeded the limit. Applying that extra pass when coefficients were already cached gave no consistent benefit. Dropping cached bounds also cost 0.58%. |

### Boys evaluation and contraction

| Approach tried | What happened and when to reconsider |
|---|---|
| Gather only the Boys coefficients needed by each lane | The early implementation took **82.91% longer** across ten case/thread combinations. Contiguous table loads and a transpose won even though they read more values. Retest if the table layout or gather cost changes substantially. |
| Call the entire raw K evaluator in every fused J row | J took **33.27% longer**. Share the grid and interpolation while preserving the scaled interface in fixed rows. The opposite experiment, using the old J upward recurrence in K, passed matrix tests but missed the individual Boys accuracy target. |
| Apply the AVX-512 lookup and polynomial schedule on AVX2 | A guarded single-precision reciprocal to start lookup early cost 3.17% on AVX2 J. Splitting the polynomial into even and odd chains cost 1.03% there. Preserve separate schedules when changing the shared evaluator. |
| Extend one-direction skipping to packed high-order contractions | Splitting the loops reduced the number of independent accumulators. High-order J took 4.27% longer, reaching 22.7% on Ne/cc-pV6Z. Keep the two directional limits in the low-order polynomial kernels. |
| Fully specialize the $(4,3)$ contraction | One class added 132 KiB and cost 3.98% at eight threads and 4.36% at one on the four-case comparison. Fixing only the loop bounds still cost 0.55–0.77%. |
| Express cubic derivatives with runtime loops over Cartesian axes | The first version cost 3.31%. Unrolling the axes made offsets and multiplicities compile-time constants and saved 4.03% in the revised experiment. Check generated branches and spills before rejecting the algebra itself. |

### Scheduling and scratch storage

- **Bra block size.** Doubling to sixteen rows initially cost 1.10%. After changing the scheduling order, four rows increased time by 0.35% and sixteen saved 0.38% on the primary suite but cost 26% on a small eight-thread cc-pVQZ case. An adaptive switch based on the number of available tasks gave no reliable gain. These measurements predate the 32-row ket reduction.
- **Ket tile size and boundaries.** Reducing each angular order separately with 128 KiB tiles cost 12.43% on the full-density cc-pVQZ case. Packing across orders helped, but 96 KiB still split short jobs too often and 192 KiB cost 1.54% on large full builds. The 144 KiB choice balances both workloads.
- **Parallel clearing.** Parallel clearing alone saved an inconclusive 0.32%. A separate region above 1 MiB also gave inconsistent results. Instead each worker now clears its own slice inside the same parallel region as contraction and reduction. Sum only the slices initialized by the actual OpenMP team. With eight workers requested and two supplied, summing all eight produced errors as large as 2.35 on Vitamin C in a prototype.
- **SIMD reduction and histogram reuse.** On nine eight-thread AVX-512 cases, vector reduction added about 0.2–0.3% savings beyond fused clearing, at the cost of mapping vector blocks back to angular groups. The scalar reduction was retained for simplicity. Reusing a 128 KiB thread-local histogram and clearing only its occupied range increased time by 0.30% on full densities and 0.43% on small updates when tested alone.

### Other screening and projection trials

| Change tested | Evidence and decision |
|---|---|
| Change sort keys or spatial traversal | Grouping exponents within coarse bounds and using a geometric mean for the scale each saved only 0.06%. Ranking density per estimated contraction cost helped one thread but hurt eight. Reversing alternate spatial rows gave no reliable gain. Preserve separate keys for priority and screening. |
| Narrow the priority bands | One octave cost 1.45% in the first trial. Combining one octave with a smaller $2^3$ grid saved 0.34% on updates but cost 1.39% on full calls. |
| Tighten norms by parity or orthogonal rank | Combining parity classes in quadrature gave no clear gain. Eight high-order parity blocks cost 0.79%. Exact fourth-order norms passed 17,500 Gram checks but did not eliminate enough work to cover construction. |
| Cache output bounds alone or screen before forming $E$ on every call | Bounds alone saved an inconclusive 0.10%. The early Cartesian norm test saved 4–7% on Gly30 but cost 1–3% on the cc-pVQZ case. The benefit depends on how much projection work survives. |
| Drop bounds when caching $E$, or also prune cached rows | Dropping bounds cost 0.58%. Extra pruning saved 0.06% overall with conflicting ISA results. |
| Change Python-side transforms and allocation together | Sparse transforms with an identity bypass initially gave a noisy 0.43% saving. In-place scaling plus result reuse saved 0.09% but cost 0.13% on the two largest full calls. The current wrapper uses sparse transforms and result reuse. Measure cold setup and peak allocation separately before changing them again. |
| Rewrite $E$ shifts using relative coordinates, share geometry or specialize joint density/bound projection for $s,p$ | All three changed time by less than 0.1%. Relative coordinates improved translation stability. Preserve the translated-geometry check at 5,000 bohr even if timing is unchanged. |

### Boys table and tail variants

| Change tested | Evidence and decision |
|---|---|
| Nonuniform low-order tables or one wider table | Per-order tables took 1.69 MiB and slowed inosine by 4%. A shared nonuniform table still cost 2.5–3.7% there. Extending a single grid through $t=70$ and order 12 cost 3.16% overall. |
| Fit higher orders in one cache line | Reconstructing the exponential and recurring downward lost its small gain in reverse order. Deriving Taylor corrections from $F_6,F_7$ cost 1%. A Newton step and two difference recurrences through order three gave no reliable gain. |
| Reconstruct missing coefficients | The $F_8,F_9$ difference recurrence helped AVX-512 but cost 0.79% on AVX2. A four-term minimax replacement for $F_8$ still cost 0.46% there. Estimating the sixth-degree term of $F_2$ saved 0.14% on K but cost 0.54% on J. |
| Shorten prefactor dependencies | Squaring the reciprocal square root slowed all ten medians by 3.76% in aggregate. Independent even/odd powers and direct scaled-reciprocal refinement did not reliably improve both operators. The latter cost 0.29% on AVX2 K. |
| Delay upward recurrence or use extended precision above order 12 | The first change improved $F_{24}$ relative error from 3e-11 to 5e-15. Neither removed the 1.24e-11 $i$-shell J discrepancy at coincident product centers. The timing suite did not exercise those orders. Isolate the failing block before retuning the tail. |
| Share cutoffs or move diagonal scaling during clamping | A common cutoff through order six saved 0.91% on K but cost 0.60% on J. The first denominator clamp cost 0.74% on AVX2 J. The retained follow-up separated setup and applied the weight before lookup to preserve the useful clamp. |
| Apply unsigned indices everywhere or split the polynomial only through order three | Unsigned indices helped both AVX2 paths but cost 0.36% on AVX-512 K. Restricting the AVX-512 split cost 0.91% on J. Keep both decisions ISA-specific. |
| Use scaled Boys values for general tensors at orders 5–12 | The 0.05% increase gave no reason to extend the fixed-row interface. See the [K tail accuracy checks](get_k.md#kernel-selection-and-numerical-variants) before changing shared arithmetic. |

### Recurrence generation and loop structure

| Change tested | Evidence and decision |
|---|---|
| Expand the set of fused rows | Order three initially cost 14.49%. Removing out-of-line calls reversed the outcome and saved 3.03%. Specializing all remaining total orders five and six still cost 1.19% overall and over 2% on the higher-order subset. |
| Generate recurrences with compile-time multi-indices, force inlining, use index sequences or compute offsets along $z$ | The generators cost 0.32% and 0.50%, and forced inlining gave no repeatable win. Computing offsets directly cost 1.09% overall and 3.08% on the extended cases. Compare emitted code with the unrolled steps. |
| Remove the low-order switch from the general kernel | The smaller function cost 0.97%. A repeat with four-way accumulation also slowed down. Load variation inflated the second result, but the other eight-thread cases regressed too. |
| Move odd-order signs into final ket updates or packed indices | Updating each component once after contraction cost 1.38%. Encoding signs in indices cost 0.10%. The later solution handles parity during packing and reduction. |
| Add fixed-row accumulators, change horizontal sums or vector-load diagonal weights | Four sums and a branch hint gave no stable gain. The generic horizontal sum cost 0.20% and the vector diagonal load cost 0.38%. |
| Branch on one-sided ket updates or bundle all row limits | Only 4–13% of blocks qualified. The extra branch and code cost 0.93%. Packing four limits into one argument saved neither time nor size. Prefer the current block endpoints. |
| Fuse second derivatives, share linear/quadratic gradient code or extend directional polynomials to undifferentiated kets | Extra partial sums erased the first saving. The shared template cost 0.34% and the cubic extension to zero ket order cost 0.62%. |
| Reuse Hessian entries in quadratic gradients | The three-term gradient and diagonal accessor variants changed time by 0.05% and −0.03%. Neither justified another formulation. |
| Broadcast fixed-row bra values on demand | All fixed rows cost 0.60% more, reaching 1.93% on AVX2. Restricting scalar loads to order four still cost 0.81% on extended updates. The general kernel has different register pressure. |
| Pipeline two ket vectors through order two on both ISAs | AVX-512 was flat but AVX2 saved about 2%. Later AVX2-only extensions through order four succeeded. Test pipeline depth separately for each ISA. |
| Extend the earlier two-vector pipeline to higher orders | Total order three on AVX-512 saved 0.64% on eight threads but cost 0.10% on one. Order five on AVX2 added 36 KiB for an inconclusive 0.15% saving. |
| Combine four columns with four simultaneous bra terms | High-order tests improved 3.53% but ordinary full calls regressed 0.56%. Restricting to bra orders above six still hurt ordinary calls. Two terms per group retained eight independent sums and improved high-order J by 6.64%. |

### What the removal tests established

These tests measured the effect of temporarily removing existing optimizations. Each feature was restored after measurement.

| Change tested | Evidence and decision |
|---|---|
| General tensor unrolling, exact cubic norms, redistribution of screening budget and summed density norms | Removing each slowed eight-thread AVX-512 updates by 0.72%, 1.04%, 1.33% and 1.28%, respectively. Include updates even when full-density results look flat. |
| Reciprocal refinement, trailing four-column loads, order-dependent cutoffs and unsigned AVX2 indices | The first and third had modest or mixed effects. Removing the loads cost 0.57% on eight-thread AVX-512 J and signed indices cost 1.11% on eight-thread AVX2 J. |
| Diagonal weighting before evaluation, finer grid, separate cache lines and even/odd polynomial | Moving the weight helped AVX-512 but hurt AVX2. The coarser grid cost 1.33–1.97% on J. Removing the split table or polynomial cost about 1% on eight-thread AVX-512. |
| Fixed $fs,sf$ transforms, descending row length and adaptive block width | Cold transform effects reversed between ISAs. Row ordering was nearly neutral on larger inputs. Block-width gains changed sign with load order. Avoid adding a scheduling exception on these results alone. |
