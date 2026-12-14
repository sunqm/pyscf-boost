# Direct Coulomb (`get_j`) Performance Optimizations

The full-Coulomb J engine uses the McMurchie–Davidson expansion to contract the density **before** evaluating interactions between primitive pairs. Each pair contributes a vector of Hermite density coefficients. The inner loop computes the Coulomb potential of these vectors, avoiding the construction of four-index AO integral blocks. The same algorithm runs on AVX2 ($W=4$ doubles) and AVX-512 ($W=8$).

---

## 1. AO and Hermite Transformations

For repeated builds, create `opt = build_vhfopt(mol)` once and pass it to `get_jk(mol, dm, with_j=True, with_k=False, vhfopt=opt)` or to a combined J/K call. The first J build caches the translated geometry, Cartesian-to-spherical map and output bounds on a matching optimizer. A J-only call can also reuse a matching direct optimizer attached to a PySCF optimizer by an earlier K call. When neither is available, J skips exchange setup. A one-off combined call with one real density skips the J cache. The cache holds no density or potential.

- **Exploit transpose symmetry.** Only $(D+D^T)/2$ contributes to J. Hold this symmetric density in the result array until the final potential is ready. Visit one triangle of shell pairs and restore symmetry after transforming the potential back to AOs. For spherical bases containing $d$ or higher shells, assemble a sparse Cartesian-to-spherical matrix $C$ from the nonzero entries of each shell type. Apply $CDC^T$ on input and $C^T J_{\rm cart} C$ on output. Skip both operations for Cartesian and pure $s/p$ bases.
- **Share work across contractions.** For each primitive pair, combine the contraction coefficients and AO density into one contiguous Cartesian block. Apply the Hermite expansion coefficients $E$ once to this block. On output, apply $E^T$ once and distribute the resulting Cartesian block to all contraction pairs. Skip products whose potential is zero.
- **Choose the representation by pair order.** Through $L=l_a+l_b=3$, unroll the $E$ recurrence for each shell shape. At higher orders store $3(l_a+1)(l_b+1)(L+1)$ one-dimensional coefficients. Contract the $y,z$ components for each pair of $x$ powers, then apply the $x$ factor. The reverse transform uses the same factors in reverse order. Taking absolute values gives the triangle bound without constructing a dense three-dimensional tensor.
- **Limit cached coefficients.** Keep the $E$ factors or dense tensors when their total fits in 32 MiB per optimizer. Above that limit, use the stored output bounds and the Cartesian density $L_1$ norm to eliminate negligible pairs before forming $E$ on later screened builds. Skip these products in the compaction pass as well, so a pruned product needs no record in the work array. Zero tolerance disables this pruning.
- **Recover shared contractions.** Rejoin consecutive views of the same atom, shell order and primitive array when their coefficient blocks are contiguous. This restores one projection per primitive pair while preserving AO order.

See [the Python wrapper](../../pyscf_boost/scf/vhf.py) and [md_pairdata.cpp](../../csrc/vhf/md_pairdata.cpp).

---

## 2. Bidirectional Screening and Product Merging

One interaction between products $i$ and $j$ updates both potentials. Let $B_i$ bound the response of an output AO pair and $d_i$ bound the density carried by product $i$. The two directions have different bounds, $B_i d_j$ and $B_j d_i$. A product with negligible density can still need a potential.

- **Tight Coulomb norms.** Through pair order three, evaluate the Hermite Coulomb norm using separate even and odd parity blocks. Completing the square keeps cancellation between the monopole and second derivatives numerically stable. At higher orders, sum absolute contributions for each Cartesian component before taking the maximum. Include contraction weights, spherical transformation norms and primitive counts in the output bound.
- **Prune before packing.** With $\tau=$ `direct_scf_tol` and $N$ primitive pairs, discard $i$ only if $B_i\sum_j d_j < \tau$ and $d_i\max_j B_j < \tau/N$. Rescale each surviving output bound by the surviving fraction of its shell pair so only live products share the remaining budget.
- **Merge identical Gaussian products.** Translate the centers by a common origin. Interpolate each product from the same endpoint even when the two shells appear in reverse order. Hash the exponent sum and center, then check exact equality. When caching $E$, store a four-byte group index per product before density screening. Later builds use it to merge only the surviving members. Shared exponents can yield the same product for several shell pairs. Combine their densities at the highest required Hermite order, sum their source bounds and retain the largest output bound. After contraction, distribute the common potential in reverse merge order.
- **Bound the sum of omitted sources.** Bin positive density norms by exponent and the top three fraction bits, giving eight bins per octave. Sweep the prefix sums once in decreasing output-bin order. For each output, start from the cutoff for the upper edge of its bin and advance until the cumulative norm times $B_i$ reaches $9\tau$. Keep the entire boundary bin. The initial and cumulative stages together allocate $10\tau$ to screening. Floating-point accumulation also affects the final AO error.

See [md_driver.cpp](../../csrc/vhf/md_driver.cpp) for pruning, merging and cutoff calibration.

---

## 3. Pair Ordering and SIMD Traversal

- **Separate processing order from screening.** Use counting sort on products within each angular order. For nonzero sources, average the difference between output and density bin indices and add one octave (eight bins). Use this shift to align the density scale with the output scale, then take the larger of the output index and the shifted density index. This adapts to small density updates. Within two-octave bands, group similar exponents and nearby centers on a $4\times4\times4$ grid so SIMD lanes tend to follow the same Boys path.
- **Precompute both row limits.** For each ket order, tabulate the last possible contributor in each direction using the true screening bins. Visit up to the farther endpoint, clipped to the current tile and the diagonal. For the two directional polynomials through pair order three, stop each update separately at a SIMD block boundary. Both directions still share the Boys values and include the full boundary block.
- **Stream one bra against $W$ kets.** Pack inverse exponents, center coordinates and Hermite density components into consecutive vectors. Apply the odd-derivative sign on ket packing and potential reduction. Accumulate both directions from the same Coulomb derivatives, with half weight on the diagonal because both updates reach the same product.

---

## 4. Boys Evaluation and Hermite Contraction

- **Share the Boys evaluator with [exchange](get_k.md).** Through total order 12, J and K use the same SIMD grid with spacing $1/32$ and degree-six Taylor interpolation. Adjacent orders reuse six grid values. AVX-512 splits even and odd powers into independent FMA chains, while AVX2 uses one Horner chain per order to limit register pressure. Higher J orders use a scalar Boys evaluator per lane.
- **Overlap grid lookup with argument refinement.** On AVX-512, use a 14-bit reciprocal estimate of the original denominator to select the grid row. Clamp that index independently so the table loads can start while the kernel refines the reciprocal of the clamped denominator. The Taylor offset and prefactor use refined values. Store $F_0$–$F_7$ and $F_8$–$F_{15}$ in separate arrays with one 64-byte cache line per row. Low orders can fetch the first row alone.
- **Fuse common rows.** For bra and ket pair orders $L\ge K$, specialize all $L\le3$ and also $(4,0)$, $(4,1)$ and $(4,2)$. Fuse scaled Boys evaluation, recurrence and both density contractions. For total order through one on AVX-512 and through four on AVX2, prepare two consecutive ket vectors before evaluating either. This overlaps the independent reciprocal and inverse-square-root chains. The scaled form $F_m(x/d)/d^{m+1/2}$ becomes independent of $d$ in the asymptotic limit, so clamping the denominator lets near and far lanes share one interpolation.
- **Contract before expanding derivatives.** For $1\le K\le L\le3$, form the potential of each source as a polynomial in the center displacement and differentiate it for the destination. For example, the $(2,2)$ kernel uses a quadratic form, its trace and derivatives to avoid building a fourth-order tensor. For each output derivative, include its current value in the first multiply-add. This saves a separate addition at the end of the polynomial. For $(4,1)$, fold the first-order ket contraction into the last recurrence step.
- **Pack the general recurrence.** Store only derivatives with $t+u+v\le n$, requiring $\binom{n+3}{3}$ entries at total order $n$. Start with unrolled recurrences through order six and extend as needed. Build offsets from pairs of Hermite indices into this packed tensor only for active general rows and retain them across calls. Broadcast scalar bra coefficients at use to reduce register spills. Contract four ket components together and two bra terms at a time. Eight independent partial sums provide reuse on both ISAs. A tail of two components uses four sums per component, and a single component uses four sums.

See [special_simd.h](../../csrc/vhf/special_simd.h), [md_contract_j.cpp](../../csrc/vhf/md_contract_j.cpp) and [md_tensors.cpp](../../csrc/vhf/md_tensors.cpp).

---

## 5. OpenMP Scheduling and Reduction

- **Balance triangular work.** Process longer shell rows first in both $E$ transformations, with private workspaces. During contraction, dynamically schedule blocks of up to eight bra rows, starting with high angular orders on multiple threads. Within a block, visit one ket order across all eligible bra rows to reuse data and kernel code.
- **Bound private ket storage.** Pack consecutive ket blocks into tiles of at most 144 KiB per worker, allowing one tile to span angular orders. Within a tile each bra has one writer. Workers accumulate ket updates privately, then sum, apply parity and rescale the finished rows. Triangular traversal means no later tile needs to update them.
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
| Reduce the $E$ cache from 128 to 32 MiB without changing the fallback | Gly30 memory use fell from 430 to 347 MiB, but full builds took 1.94% longer and small updates 3.44% longer. The current 32 MiB limit works together with early pruning on the bounds-only path. Applying that extra pass when coefficients were already cached gave no consistent benefit. Dropping cached bounds also cost 0.58%. |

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

- **Bra block size.** Doubling to sixteen rows initially cost 1.10%. After changing the scheduling order, four rows increased time by 0.35% and sixteen saved 0.38% on the primary suite but cost 26% on a small eight-thread cc-pVQZ case. An adaptive switch based on the number of available tasks gave no reliable gain. Include short jobs when retesting the eight-row default.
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
| Drop bounds when caching $E$, or also prune cached rows | Dropping bounds cost 0.58%. Extra pruning saved 0.06% overall with conflicting ISA results. Keep the bounds and restrict this extra pruning to the expensive fallback. |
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
| Extend the two-vector pipeline beyond the retained limits | Total order three on AVX-512 saved 0.64% on eight threads but cost 0.10% on one. Order five on AVX2 added 36 KiB for an inconclusive 0.15% saving. |
| Combine four columns with four simultaneous bra terms | High-order tests improved 3.53% but ordinary full calls regressed 0.56%. Restricting to bra orders above six still hurt ordinary calls. Two terms per group retained eight independent sums and improved high-order J by 6.64%. |

### What the removal tests established

These tests measured the effect of temporarily removing existing optimizations. Each feature was restored after measurement.

| Change tested | Evidence and decision |
|---|---|
| General tensor unrolling, exact cubic norms, redistribution of screening budget and summed density norms | Removing each slowed eight-thread AVX-512 updates by 0.72%, 1.04%, 1.33% and 1.28%, respectively. Include updates even when full-density results look flat. |
| Reciprocal refinement, trailing four-column loads, order-dependent cutoffs and unsigned AVX2 indices | The first and third had modest or mixed effects. Removing the loads cost 0.57% on eight-thread AVX-512 J and signed indices cost 1.11% on eight-thread AVX2 J. |
| Diagonal weighting before evaluation, finer grid, separate cache lines and even/odd polynomial | Moving the weight helped AVX-512 but hurt AVX2. The coarser grid cost 1.33–1.97% on J. Removing the split table or polynomial cost about 1% on eight-thread AVX-512. |
| Fixed $fs,sf$ transforms, descending row length and adaptive block width | Cold transform effects reversed between ISAs. Row ordering was nearly neutral on larger inputs. Block-width gains changed sign with load order. Avoid adding a scheduling exception on these results alone. |
