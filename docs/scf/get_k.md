# Direct Hartree–Fock Exchange (`get_k`) Performance Optimizations

A summary of the algorithmic, data-layout, SIMD, and parallelization techniques effective for accelerating direct full-Coulomb Hartree–Fock exchange evaluation across spherical and Cartesian GTOs ($0 \le l \le 6$, segmented and general contractions) on AVX2 (`W = 4`) and AVX-512 (`W = 8`) CPUs.

---

## 1. Setup, Data Layout, and Quartet Traversal

- **Pre-absorbed normalization, exponent-family grouping, and Morton ordering**:
  Absorb $s/p$ shell normalization and $\sqrt{(2l+1)/(4\pi)}$ spherical factors once during setup. Reunite shared-exponent shell families (e.g., `cc-pVXZ`, `ANO`, `MOLOPT`) via union-find without padding disjoint diffuse primitives, reorder shells in 3D Morton Z-order for spatial locality, and fold identical on-atom same-family primitive pairs ($R_{AB} = 0$) from $K^2$ to $K(K+1)/2$.
- **Build screening data once per geometry.** Reuse the optimizer while the atom list, basis array and Cartesian flag match. PySCF replaces the atom list in `set_geom_` even when it updates coordinates in place. This lets the wrapper detect geometry changes without copying the molecular arrays. Rebuild the optimizer after editing private arrays in place. In Morton order, each radial family occupies a contiguous interval. Enumerate products of these intervals in the original angular, atom and family order. Each worker evaluates primitive bounds and refines contracted bounds for its own groups using a reusable diagonal integral workspace. Sort compact keys containing the class, bound and optional spatial indices, then pack the groups in that order. Sort the two shell screening lists in parallel.
- **Reuse shell indices for shared exponents.** Deduplicate each group's shell indices in place. Read the resulting shell-to-group lists for the $s$ and $p$ siblings. Only two rows are needed to find their common partners. Store the paired primitive information once on the head group. The screening index also supplies the maximum Schwarz bound for cutoff calibration.
- **Canonical $l_a \ge l_b$ orientation and cache-line-aligned primitive structs**:
  Orient every shell pair to $l_a \ge l_b$ at setup so $P - A$, $A - B$, and angular class indices require no runtime swaps. Pack per-primitive pair parameters $\{p, g/p, P_x, P_y, P_z, PA_x, PA_y, PA_z\}$ into 64-byte aligned structs so SIMD lane packing takes one cache-line load per lane followed by an in-register $4 \times 4$ (AVX2) or $8 \times 8$ (AVX-512) transpose. On AVX-512, broadcast a shared bra primitive directly when all lanes have the same index.
- **Angular pair-class outer blocking and L1d-resident primitive-count buckets**:
  Visit dense angular classes from high to low order to schedule expensive quartets first. Schedule tasks dynamically, with up to four bra groups per task, or up to 16 when there are at least 256 groups in total. Batch the surviving primitive products in 16 buckets ($m=1,\ldots,16$) and carry the shell indices through to contraction.
- **$O(1)$ no-trim fast path and contiguous ket streaming for $m > 16$**:
  Before entering the per-primitive trimming loop, check the smallest-bound primitive pair against the quartet budget to skip trimming entirely when no primitives can be pruned. For quartets with $m > 16$ surviving primitive pairs, stream contiguous `W`-wide ket primitive blocks with a broadcast bra primitive and precomputed $1/(2p)$ (bypassing lane-packing transposes and reciprocals), accumulate directly in SIMD registers, and perform a single horizontal reduction and post-VRR pass instead of repeated HRR/C2S/K chunks.
- **Dense symmetric shell-pair density norms with row-hoisted pointers**:
  Gather symmetric and antisymmetric densities in $32 \times 32$ blocks to reuse transposed rows. Parallelize the gather from 256 AOs and the row-wise norm calculation from 128 shells. For a general density use the larger norm of each block and its transpose. Share the resulting symmetric $N_{\text{sh}} \times N_{\text{sh}}$ table between cutoff calibration and quartet screening. Hoist bra row pointers outside the inner ket loop.
- **Reuse the output buffer.** Hold the permuted density in the K result array until the final reduction overwrites it. This saves one full matrix per density. The native kernel requires disjoint input and output buffers. The Python wrapper uses the supplied `out` buffer directly, so it must be disjoint from `dm`.
- **Persistent thread-local scratch arenas**:
  Retain thread-local scratch buffers, reduction buffers, and contraction-weight pools across calls to avoid repeated `mmap`/`munmap` and page-fault overhead.

---

## 2. Screening and Cutoff Calibration

- **Contracted Cauchy–Schwarz bounds, angular-class early breaks, and CSR LinK**:
  Use exact contracted self-ERI bounds $Q_{ab} = \max_{\mu,\nu}\sqrt{(\mu\nu|\mu\nu)}$ for quartet screening while retaining suffix primitive bounds for within-quartet primitive trimming. Precompute bra-local ket-class density maxima for $O(1)$ row skips and binary-search the monotone suffix bound for the end of each dense row. On large sparse segmented systems ($N_{\text{sh}} \ge 128$, $N_{\text{pairs}} \ge 4096$), switch to tile-buffered CSR LinK traversal over active density and Schwarz pair lists. Use dense traversal for a bra group when its shells have more than $N_{\text{sh}}/4$ active density partners in total.
- **Dynamic octave-bin certified cutoff calibration**:
  Bin active $D_{\nu\tau} Q_{\tau\omega}$ products into 84 IEEE-754 exponent bins. Use the maximum of their prefix sums to calibrate the quartet cutoff. Each maximum is nondecreasing, so once it covers the last prefix sum the remaining bins need no updates.
- **Sign-dependent screening**
  The standalone `get_k` defaults to statistical screening, with $M_{\text{eff}} = \max(4, 0.45\sqrt{M_{\text{cert}}})$. The default for `get_jk` and patched SCF calls is certified screening. It starts at $\max(4, 0.30\sqrt{M_{\text{cert}}})$ for mixed signs and increases geometrically toward the larger of that count and $M_{\text{cert}}$ as the off-diagonal sign coherence rises from 0.65 to 0.95. Both modes divide the native tolerance by the effective count. The floor of four caps a single quartet quota at 25% of the target. Screening tests found that smaller counts could exceed the empirical target of ten times `direct_scf_tol` even with FP64 arithmetic.

---

## 3. SIMD Integral Kernels ($l \le 3$ and $4 \le l \le 6$)

- **Vectorized `libm`-free Boys and Rys evaluators**:
  - J and K share the SIMD Boys grid through order 12. The degree-six Taylor polynomials for adjacent orders share six values at a grid point. The spacing is $1/32$. The [shared lookup](get_j.md#4-boys-evaluation-and-hermite-contraction) groups eight orders per cache line and starts AVX-512 table loads while refining the reciprocal.
  - *Even/odd $\Delta x^2$ Horner split for Rys polynomials*: evaluate degree-11 Rys polynomials ($N_r \le 13$). When 4-wide vectors share a 64-byte AVX-512 cache line, load consecutive even and odd degrees together and evaluate both polynomials in $\Delta x^2$ simultaneously before combining at $\Delta x$, halving load uops and cutting Horner dependency depth from 11 to 5.
  - The fixed-order J, HGP and fused $s/p$ kernels use the scaled combination $F_m(x/d)/d^{m+1/2}$. Above the asymptotic cutoff this is independent of $d$ to working precision. Clamping the denominator lets a SIMD batch with mixed distances use a single interpolation. The standalone Boys tail uses powers of $8/t$ with FMA residual corrections to avoid early underflow.
  - For mixed K, normalize LR Boys moments with the full kernel's clamped denominator and its existing reciprocal square root. For three through seven roots, accumulate four columns of the two-dimensional Rys table per SIMD register. The final load for odd root counts overlaps two columns, keeping all loads inside the row. These FP64 optimizations reduced mixed K time by 6.56% on AVX-512 and 3.37% on AVX2 in the exchange study. When the LR argument reaches the asymptotic cutoff in every lane, the full-range argument has also reached it. Both sets of scaled moments coincide, so multiply the full moments by the LR/SR ratio and skip the second evaluation.
  - Project each mixed Rys cell onto a 12 by 12 Chebyshev basis when first used. Two one-dimensional cosine transforms, each followed by a transpose, preserve the original axis order. Store the coefficients in place of the samples. Subsequent evaluations use the Chebyshev recurrence and the existing vectorized sums, avoiding barycentric divisions. The polynomial degree and persistent cell size are unchanged.
- **Per-ISA hybrid HGP/Rys code generation and divide/sqrt-free VRR ($l \le 3$)**:
  Emit only the empirically faster kernel (HGP or Rys) for each angular class, entry point, and ISA. Keep HGP OS-VRR intermediates in SSA registers (chunked to fit 16 YMM registers on AVX2), hoist negated $-R_P$ per primitive, vectorize remainder unpacks, precompute $e B_{00}$ and incremental $e B_{10}$ / $f B_{01}$ in 1D Rys VRR, and factor 3D Rys assembly $I_y I_z$ over sparse $(e_y, e_z)$ pairs. Route large angular classes ($n_{ab} n_{cd} \ge 900$) through $[e,0|f,0]$ + 3D HRR to avoid oversized stack frames, and replace hardware `vdivpd`/`vsqrtpd` with 2-step Newton–Raphson `v_rsqrt`/`v_rcp` plus precomputed $1/(2p)$.
- **Fused analytical Boys + OS-VRR `sp` sibling kernels**:
  Pair same-center shared-exponent $(s, X)$ and $(p, X)$ shell pairs into fused `W`-wide kernels that share prefactors, Boys values, and lower-order VRR intermediates. Precompute $1/(2p)$, stream directly into $s$/$p$ accumulators without intermediate stack arrays, fully unroll fixed-bound loops so index/multiplier tables constant-fold into registers (cutting stack loads on $(sp, pd)$ classes from `58–68` to `4`), and stream full `W`-wide ket blocks. Only ket classes below the higher sibling's pair class can fuse. This leaves three combinations of $(X, \mathrm{ket})$ — $(s, ss)$, $(p, ss)$ and $(p, ps)$. Removing the unused kernels and the unreachable spherical contraction table together reduced the shared library by 232 KiB.
- **Vectorized hybrid high-$l$ Rys engine ($4 \le l \le 6$)**:
  Run `W`-wide SIMD 1D Rys VRR (sliding-window register recurrences, peeled $f = 0$, `v_rsqrt`, precomputed $1/(2p)$) across 32-element bra strips (bounding $(ii|ii)$ scratch to `196 KiB`) with flat solid-harmonic tables and deferred C2S outside primitive loops. Dispatch dynamically between:
  - Sparse $(e_y, e_z)$-factored $[e,0|f,0]$ assembly + deferred 3D HRR/C2S when $(l_b \le 2 \lor A = B)$ and $(l_d \le 2 \lor C = D)$ (faster for >95% of high-$l$ quartets).
  - Full `W`-wide SIMD 1D-HRR + deferred C2S for two-center $l_b \ge 3$ or $l_d \ge 3$ to avoid $|AB|^l$ cancellation in 3D HRR.

---

## 4. General Contraction Path

- **Read only active weights.** A single-member group absorbs the contraction weight into $g/p$ and needs no weight list. For a general group each active entry holds the member index and weight. Read the list directly when contracting across bra primitives. Shell indices remain available in the shared group data.
- **Batch single survivors.** If screening leaves one ket primitive, fill a SIMD batch across bra primitives. With two or more survivors, sweep the contiguous ket primitives for that bra. Broadcast the bra center and its displacement from the same 64-byte record used for lane packing.
- **Lazy accumulator initialization**:
  Skip upfront zeroing of the contracted $[e,0|f,0]$ buffer by tracking first-touch rows via a bitmask and writing directly on the first non-zero contribution.
- **Two-stage factored contraction with L1d $K$-tiling and specialized fast paths**:
  - *Bra-only general contraction ($n_n = 1, n_m > 1$)*: accumulate ket primitives directly in SIMD registers, reduce once, and scatter to bra members without a staging buffer or unpack pass.
  - *Single active bra ($n_{\text{bra}} = 1, n_n > 1$)*: contract directly into the output buffer without staging or bra scatter.
  - *General ($n_{\text{bra}} \ge 2, n_n > 1$)*: contract ket primitives into an L1d staging buffer using 4-way unrolled independent FMA accumulators (breaking serial FMA dependency chains) with 128-double $K$-tiling when the contraction stride exceeds 128, then scatter onto bra members via vectorized scale/AXPY loops.

---

## 5. Post-VRR HRR/C2S, Exchange Contraction, and Parallel Reduction

- **Complex Hermitian and anti-Hermitian densities.** For spherical bases with
  f or higher shells, build K separately for the real and imaginary parts.
  A Hermitian density has symmetric real and antisymmetric imaginary parts.
  An anti-Hermitian density reverses these symmetries. Both calls can therefore
  use the vectorized spherical contraction. Other cases share one integral traversal.
  On water/cc-pVTZ with a random complex Hermitian density and a reused optimizer,
  the median of five single-thread builds fell from 49.5 to 25.3 ms on AVX2 and
  from 47.0 to 18.8 ms on AVX-512. Across both symmetries and ISAs the maximum
  absolute difference from a combined general build was below 2.4e-14.
  Separate calls cost more on water/6-31G (0.89 vs 0.67 ms on AVX-512, best of
  four) and gave mixed results on cc-pVDZ. The f-shell cutoff is a heuristic.
- **Entry symmetrization and unified diagonal weights**:
  Symmetrize $\frac{1}{2}(D + D^T)$ once during the $O(N_{\text{AO}}^2)$ setup pass for Hermitian densities (`hermi == 1`) so every quartet uses a uniform 4-block scatter followed by a single global $K = M + M^T$. Pre-fold exact $0.5$ diagonal symmetry factors ($i=j$, $k=l$, $ab=cd$) into quartet prefactors so diagonal, off-diagonal, and anti-Hermitian quartets all execute the same branchless `W`-wide SIMD finisher.
- **End-to-end `W`-wide spherical HRR/C2S and AoS batching**:
  When flushing a SIMD batch, load $A-B$ only if $l_b>0$ and $C-D$ only if $l_d>0$. A horizontal transfer to an $s$ shell needs no displacement. Generated spherical HRR/C2S kernels support strided input and output, so the bra transformation can read the ket result directly and write the final spherical integrals. General contractions and larger primitive batches reuse the same vector kernels.
- **Register-blocked K-contraction, transposed DM gather, and hoisted scatter**:
  - Use the quartet class ID to select a fixed-size contraction for 18 spherical classes ending in an $s$ shell, with up to 49 integrals per quartet. Read each SIMD lane directly and accumulate all four exchange blocks without staging density and output vectors. The smallest single-quartet cases reuse the same contraction with explicit symmetry weights.
  - For symmetric density matrices when $d_r > d_c$, load $d_c$ contiguous rows of length $d_r$ from $D^T$ and transpose in registers instead of issuing $d_r$ strided `vgatherdpd` instructions (reducing $f$/$d$/$p$ gathers from 56/40/24 cache lines to 8).
  - Hoist lane coalescing and row pointers outside the inner scatter loop and accumulate with AVX-512 masked load/add/store.
- **Select the reduction by memory per worker.** Use private exchange matrices when $8 N_{\mathrm{DM}} N_{\mathrm{AO}}^2$ bytes fit in 512 MiB per worker. There is no aggregate limit across workers. A single worker always writes directly to K. Above the limit, multiple workers accumulate into a shared output. Each worker uses one cache of 8192 tiles of $8\times8$ doubles (4 MiB of values plus 64 KiB of tags) across all densities. Eviction and the final flush add each tile to the shared matrix under one of 4096 locks. A shell block can span several tiles in either dimension. Smaller tiles reduce the cost of writing sparsely touched regions, especially for localized density updates. Both paths restore the original AO order in $16\times16$ blocks to reuse transposed rows during the final reduction.
  - Increasing the cache from 2048 to 8192 slots reduced sampled AVX-512 build time by 10.1% for 100 waters (eight threads, two densities) and 1.6% for a 60-residue glycine chain (four threads, one density). Both used def2-SVP and MINAO densities, with a 55/45 split for water. Timings averaged two runs after one warmup on evenly spaced tasks (one in 96 for water and one in 128 for glycine). Water tile misses fell from 6.72% to 1.67%, reducing locked updates. Doubling capacity again saved only another 2.6% on water.

---

## 6. Rejected approaches and conditions for retrying them

The timings below compare each experiment with the best implementation at that stage. They measure elapsed time on the stated workloads. A small speedup on one instruction set or density type often reversed elsewhere. See also the [J experiments](get_j.md#6-rejected-approaches-and-conditions-for-retrying-them) for shared Boys lookup and interpolation choices.

Before repeating a trial, identify what changed in the algorithm, compiler, input distribution or accuracy requirement.

### Mixed-precision exchange kernels

A separate set of 55 FP32 angular classes processed weak segmented quartets with up to 16 surviving primitive products. Holding the other optimizations fixed, omitting these kernels increased AVX-512 full/mixed time by 4.6%/6.6% on the def2-TZVP water pentamer, 5.6%/7.8% on def2-SVP penicillin V and 0.3%/0.4% on cc-pVDZ vitamin C. On AVX2 the water penalty was 14.0%/14.7%. Restricting the extra classes to s and p shells saved less than 1% on AVX-512 water. Extending them through d shells saved about 2% for full and 3% for mixed exchange. Even after removing unused entry points the full set increased the dual-ISA library by 1.38 MiB. Keep one set of FP64 kernels to limit generated code and maintenance.

The following comparison uses the FP64 implementation above and the Gemini mixed-precision build. Both ran with statistical screening, one pinned thread per process, one warmup and two timed samples per density. Entries are mean milliseconds across the first RHF density after diagonalization and its next increment. Each pair used identical inputs and affinity. Independent cases ran on separate cores. The caller tolerance was 1e-13 and mixed exchange used omega 0.33, LR factor 0.65 and SR factor 0.19. Positive differences mean longer runtime here relative to Gemini. Small differences are inconclusive.

| ISA | System | Full | Gemini full | Difference | Mixed | Gemini mixed | Difference |
|---|---|---:|---:|---:|---:|---:|---:|
| AVX-512 | Water pentamer, def2-TZVP | 703.3 | 667.0 | +5.4% | 811.0 | 759.9 | +6.7% |
| AVX-512 | Vitamin C, cc-pVDZ | 2012.7 | 2048.5 | -1.7% | 2347.2 | 2375.5 | -1.2% |
| AVX-512 | Penicillin V, def2-SVP | 8440.6 | 8207.4 | +2.8% | 9783.3 | 9363.5 | +4.5% |
| AVX2 | Water pentamer, def2-TZVP | 967.3 | 889.3 | +8.8% | 1117.3 | 1012.7 | +10.3% |
| AVX2 | Vitamin C, cc-pVDZ | 2533.0 | 2451.1 | +3.3% | 2924.1 | 2862.1 | +2.2% |

The builds also differ in screening calibration. For full exchange on cc-pVQZ water, the maximum absolute errors against unpatched PySCF on AVX-512 were 3.02e-13 and 2.28e-13 here, versus 1.16e-12 and 1.68e-12 for Gemini. The target was 1e-12. Across 24 mixed-range matrices on both ISAs, the largest change from the prior FP64 build was 1.67e-16. These checks covered cc-pVQZ water at caller tolerances 0, 1e-13 and 1e-11, plus cc-pVDZ and aug-cc-pVDZ pentamers and an ANO-RCC-VDZP water dimer at 1e-13.

### Correctness failures to guard against

| Prototype | Failure and required check |
|---|---|
| Assume a shell block intersects at most two tiles per axis | The first $8\times8$ tile implementation saved 12.43% on 47 waters but failed a forced tiled test with an error of **0.0995**. A misaligned $13\times13$ spherical $i$-shell block can touch three tiles per axis. Keep the smaller tiles and visit every intersection. Force tiled execution on high-order shells even when automatic selection would use private matrices. |
| Always reuse the output for the permuted density | A native call with two densities and identical input and output pointers corrupted unread elements during permutation, giving an error of **9.14**. Keep the native buffers separate and verify that the input density is unchanged. |
| Use a more aggressive mixed-sign screening coefficient | At `direct_scf_tol = 1e-13`, $c=0.025$ in $c\sqrt{M_{cert}}$ gave a maximum error of `9.00e-13` on 15 cases but `1.31e-12` on additional densities. The faster $0.04$ setting was superseded by $0.10$ for margin. Compare full, small-update and sign-coherent densities at the same API tolerance. |
| Use the old J upward recurrence for all shared Boys orders | Eight matrix tests passed, but $F_{12}$ at $t=57.3916015625$ missed a high-precision reference by 15.59 ULP, exceeding the four-ULP target. Check individual function values at grid and tail transitions as well as complete matrices. |

### Integral generation, contraction and scatter

| Approach tried | What happened and when to reconsider |
|---|---|
| Use HGP for all AVX-512 classes of total order six | The generated library grew by 84 KiB without a repeatable gain on the core or extended cases. Select HGP or Rys per class, entry point and ISA. Include code size when comparing generated variants. |
| Fuse the entire low-order path through exchange scatter | Fusing HGP, transfer and contraction for $(ps,ss)$ and $(pp,ss)$ cost 1.44%. The $(ss,ss)$, $(ps,ps)$ and $(ds,ss)$ trials showed no clear win. Moving the $pp$ transfer into scalar contraction cost 1.46%. Keep vector HRR even where the final K update is small. |
| Extend direct updates beyond the selected small classes | Extending to 75 integrals for $(dp,ds)$, $(dd,ps)$ and $(fp,ps)$ added 36 KiB and cost 0.77%. Swapping bra and ket to reuse the direct kernel for $(ds,pp)$ and $(fs,pp)$ cost 1.93%. Test both orientations before expanding the current 49-integral coverage. |
| Avoid partial SIMD flushes when fused $s/p$ families alternate | Scalar post-VRR for angular class `1110` and a second pending vector batch both lost on the extended eight-thread suite. Check complete calls when reducing flush counts. The extra state or scalar work can outweigh better lane occupancy. |
| Batch all ket rows shorter than half a vector across bras | Time rose 2.02% and both thread counts regressed. General contractions must reapply bra weights. The useful special case bypasses the ket loop for a single survivor. |
| Transpose ket weights for nine-component general contractions | Two weight vectors raised register demand and required extra horizontal sums. K took 0.86% longer. Hoisting broadcasts across all contraction branches also gave inconsistent results. |
| Gather precomputed half inverse exponents during packing | Replacing reciprocal refinement gave no clear AVX-512 gain and cost 0.94% on AVX2. Broadcasting shared bras on AVX2 also failed to reproduce the AVX-512 benefit. |

### Setup, screening and scheduling

- **Transpose access.** Computing the norms of a density block and its transpose together helped zero-density tests but slowed tiled AVX2 exchange on antisymmetric inputs by 8.86% and 8.16% in reversed runs. Share the symmetric norm table while keeping row-wise traversal.
- **Extra screening tests.** Trying the largest diagonal multiplier before computing the flags cost 1.21% on full densities and 0.98% on updates. Precomputing the pointwise maximum of two density rows traded a small AVX-512 gain for an AVX2 loss. Check the cost per candidate as well as surviving quartet counts.
- **Finer calibration and smaller tasks.** Adding a fraction bit to the exponent histogram, assigning calibration rows exclusively to workers and reducing the largest dense tasks from 16 to eight shell groups all failed to show a consistent overall gain. These shell-group tasks are independent of the $8\times8$ output tiles.
- **Compiler tuning.** Early AVX2-specific tuning improved AVX2 K but showed a small AVX-512 regression in the same library. A later comparison isolated a 3.28% AVX2 K gain from tuning alone, with a 0.85% AVX2 J penalty. This remains workload dependent. Compare both operators and ISAs with identical sources, reverse the run order and report ANO-RCC separately because it strongly affected the aggregate.

### Other setup, screening and packing trials

| Change tested | Evidence and decision |
|---|---|
| Defer the extended-precision square root or reserve all member and shell indices up front | Taking one root after the diagonal maximum cost 1.49% on Gly30 setup and saved 0.46% on 47 waters. Full reservation slowed every single-thread case, 1.13% overall. Time setup separately from warm calls. |
| Compute diagonal flags independently or cache pointwise maxima of density rows | Independent comparisons cost 0.47% in a partly noisy run. Row maxima saved about 0.28% on AVX-512 and cost as much on AVX2, with extra thread-local storage. |
| Scan the entire bra suffix for a single ket, bypass trimming with the smallest fused $s/p$ bound or compare a product before division | The suffix scan gained nothing on the extended suite and cost 0.32% on AVX2. The fused bypass was within noise. The extra product test cost 0.31% overall and 0.48% on AVX2. |
| Hoist the cross-bra batching decision or use a two-survivor threshold alone | Hoisting traded a 1.25% loss on one thread for a 1.32% gain on eight in the pentamer. The threshold alone saved 0.53% initially but only 0.14–0.24% on reversal and regressed on AVX2. The retained singleton shortcut also eliminates the inner loop. |
| Broadcast the packed bra before choosing a general-contraction branch | One thread saved 0.30% but eight lost 0.30%. Reversing the comparison confirmed the multithread loss. Keep the loads local to each branch. |

### Kernel selection and numerical variants

| Change tested | Evidence and decision |
|---|---|
| Replace batched AVX2 Rys class 1000 with HGP | Initially cost 0.46%. After scaled Boys evaluation and the degree-six grid landed, the same selection saved 0.81% and was retained. Revisit class choices when the underlying evaluator changes. |
| Drop consecutive-lane detection, interleave $x,y$ scatter or update $(ps,ps)$ directly from nine components | The first two changes cost 0.33% and 0.28%. Direct component updates saved 0.30% initially but the interval crossed zero and the nine-case repeat cost 0.28%. Include mixed full and partial SIMD batches. |
| Import J's single-line lookup, cutoff or denominator clamp wholesale | The low-order K lookup gave no reliable gain. A common cutoff saved 0.91% on K but cost 0.60% on J. The first clamp saved 1.80% on $s/p$ K but cost 0.74% on AVX2 J. The revised clamp preserved J diagonal weighting before interpolation. |
| Round scaled powers before multiplying by one asymptotic coefficient or refine the scaled reciprocal directly | The first scheme passed 655,360 samples at 3.108 ULP but reached **4.346 ULP** on a larger sweep. The second showed no reliable aggregate benefit and cost 0.29% on AVX2 K. Include extreme arguments and mixed lanes. |
| Estimate AVX2 grid indices early, use unsigned indices everywhere or estimate a Taylor coefficient from $F_6,F_7$ | The guarded reciprocal cost 0.57% on AVX2 K. Unsigned indices helped AVX2 but cost 0.36% on AVX-512 K. The coefficient estimate saved 0.14% on K but cost 0.54% on J. |
| Split even and odd polynomial chains on both ISAs or only through order three | The first scheme helped AVX-512 but cost 1.03% on AVX2 J. Restricting the split to low orders cost 0.91% on J and 0.14% on K. Retain the full AVX-512 split. |
| Tune all AVX2 objects including shared code, then only the K driver and kernels | AVX2 K saved 0.96% and 1.45% respectively. In the same builds AVX-512 K took 0.26% and 0.23% longer. Retest on the intended compiler and workload mix before choosing a default. |

### What the removal tests established

These tests measured the effect of temporarily removing existing optimizations. Each feature was restored after measurement.

| Change tested | Evidence and decision |
|---|---|
| Common bra broadcast and HGP selections for low orders, order five and AVX2 class 1000 | Removing the HGP selections cost 0.85%, 0.69% and 0.84% respectively at eight threads on the affected ISA. The broadcast effect was smaller. |
| Dense row binary search, high orders first, 16-group tasks, single-thread exception and calibration early exit | The first three helped ordinary multithread runs. The single-thread exception and early exit lacked reliable gains. Include small cc-pVQZ cases when changing task division. |
| Quartet dispatch, direct updates for 35–49 integrals, strided bra transforms and direct lane loads | Removing the direct updates cost 2.16% on eight-thread AVX2. Removing strided transforms cost 1.10–1.66% across the two eight-thread ISA tests. Preserve the supported classes when testing extensions. |
| Shared off-diagonal and diagonal $s/p$ updates, cached shell indices and combined removal of both updates | Shell-index caching had little timing effect. Removing both update shortcuts cost only 0.19–0.29% on ordinary cases but 2.60% on Gly30/STO-3G. |
| Shared Boys arithmetic, loads, cutoffs, AVX2 indices, grid, cache lines and polynomial | K alone gave mixed evidence for the finer grid and trailing loads. Check J too. Removing the AVX-512 polynomial split cost 0.32% at eight threads and 1.01% at one. |
