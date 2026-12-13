# Direct Hartree–Fock Exchange (`get_k`) Performance Optimizations

A summary of the algorithmic, data-layout, SIMD, and parallelization techniques effective for accelerating direct full-Coulomb Hartree–Fock exchange evaluation across spherical and Cartesian GTOs ($0 \le l \le 6$, segmented and general contractions) on AVX2 (`W = 4`) and AVX-512 (`W = 8`) CPUs.

---

## 1. Setup, Data Layout, and Quartet Traversal

- **Pre-absorbed normalization, exponent-family grouping, and Morton ordering**:
  Absorb $s/p$ shell normalization and $\sqrt{(2l+1)/(4\pi)}$ spherical factors once during setup. Reunite shared-exponent shell families (e.g., `cc-pVXZ`, `ANO`, `MOLOPT`) via union-find without padding disjoint diffuse primitives, reorder shells in 3D Morton Z-order for spatial locality, and fold identical on-atom same-family primitive pairs ($R_{AB} = 0$) from $K^2$ to $K(K+1)/2$.
- **Build screening data once per geometry.** In Morton order, each radial family occupies a contiguous interval. Enumerate products of these intervals in the original angular, atom and family order. Each worker evaluates primitive bounds and refines contracted bounds for its own groups using a reusable diagonal integral workspace. Sort compact keys containing the class, bound and optional spatial indices, then pack the groups in that order. Sort the two shell screening lists in parallel.
- **Reuse shell indices for shared exponents.** Deduplicate each group's shell indices in place. Read the resulting shell-to-group lists for the $s$ and $p$ siblings. Only two rows are needed to find their common partners. Store the paired primitive information once on the head group. The screening index also supplies the maximum Schwarz bound for inspection.
- **Canonical $l_a \ge l_b$ orientation and cache-line-aligned primitive structs**:
  Orient every shell pair to $l_a \ge l_b$ at setup so $P - A$, $A - B$, and angular class indices require no runtime swaps. Pack per-primitive pair parameters $\{p, g/p, P_x, P_y, P_z, PA_x, PA_y, PA_z\}$ into 64-byte aligned structs so SIMD lane packing takes one cache-line load per lane followed by an in-register $4 \times 4$ (AVX2) or $8 \times 8$ (AVX-512) transpose. On AVX-512, broadcast a shared bra primitive directly when all lanes have the same index.
- **Angular pair-class outer blocking and L1d-resident primitive-count buckets**:
  Visit dense angular classes from high to low order to schedule expensive quartets first. Each dense task covers up to four bra groups, or up to 16 when there are at least 256 groups in total. Batch the surviving primitive products in 16 buckets ($m=1,\ldots,16$) and carry the shell indices through to contraction.
- **$O(1)$ no-trim fast path and contiguous ket streaming for $m > 16$**:
  Before entering the per-primitive trimming loop, check the smallest-bound primitive pair against the quartet budget to skip trimming entirely when no primitives can be pruned. For quartets with $m > 16$ surviving primitive pairs, stream contiguous `W`-wide ket primitive blocks with a broadcast bra primitive and precomputed $1/(2p)$ (bypassing lane-packing transposes and reciprocals), accumulate directly in SIMD registers, and perform a single horizontal reduction and post-VRR pass instead of repeated HRR/C2S/K chunks.
- **Dense symmetric shell-pair density norms with row-hoisted pointers**:
  Gather symmetric and antisymmetric densities in $32 \times 32$ blocks to reuse transposed rows. Parallelize the gather from 256 AOs and the row-wise norm calculation from 128 shells. For a general density use the larger norm of each block and its transpose. Share the resulting symmetric $N_{\text{sh}} \times N_{\text{sh}}$ table between cutoff calibration and quartet screening. Hoist bra row pointers outside the inner ket loop.
- **Reuse the output buffer.** Hold the permuted density in the K result array until the final reduction overwrites it. This saves one full matrix per density. Native calls with overlapping inputs and outputs use separate space.
- **Persistent thread-local scratch arenas**:
  Retain thread-local scratch buffers, reduction buffers, and contraction-weight pools across calls to avoid repeated `mmap`/`munmap` and page-fault overhead.

---

## 2. Screening and Cutoff Calibration

- **Contracted Cauchy–Schwarz bounds, angular-class early breaks, and CSR LinK**:
  Use exact contracted self-ERI bounds $Q_{ab} = \max_{\mu,\nu}\sqrt{(\mu\nu|\mu\nu)}$ for quartet screening while retaining suffix primitive bounds for within-quartet primitive trimming. Precompute bra-local ket-class density maxima for $O(1)$ row skips and binary-search the monotone suffix bound for the end of each dense row. On large sparse segmented systems ($N_{\text{sh}} \ge 128$, $N_{\text{pairs}} \ge 4096$), switch to tile-buffered CSR LinK traversal over active density and Schwarz pair lists.
- **Dynamic octave-bin certified cutoff calibration**:
  Bin active $D_{\nu\tau} Q_{\tau\omega}$ products into 84 IEEE-754 exponent bins. Use the maximum of their prefix sums to calibrate the quartet cutoff. Each maximum is nondecreasing, so once it covers the last prefix sum the remaining bins need no updates.
- **Sign-dependent screening**
  Direct calls use $M_{\text{eff}} = \max(1, 0.10\sqrt{M_{\text{cert}}})$ for mixed-sign densities and divide the tolerance by this count to set the quartet cutoff. The empirical target for the largest absolute K error is ten times the input tolerance. As the off-diagonal sign coherence rises from 0.65 to 0.95, the count increases geometrically to $M_{\text{cert}}$. The separate statistical mode used by patched SCF calls retains its coefficient of 0.45.

---

## 3. SIMD Integral Kernels ($l \le 3$ and $4 \le l \le 6$)

- **Vectorized `libm`-free Boys and Rys evaluators**:
  - J and K share the SIMD Boys grid through order 12. The degree-six Taylor polynomials for adjacent orders share six values at a grid point. The spacing is $1/32$. The [shared lookup](get_j.md#4-boys-evaluation-and-hermite-contraction) groups eight orders per cache line and starts AVX-512 table loads while refining the reciprocal.
  - *Even/odd $\Delta x^2$ Horner split for Rys polynomials*: evaluate degree-11 Rys polynomials ($\le 2.0\text{ ULP}$, $N_r \le 13$). When 4-wide vectors share a 64-byte AVX-512 cache line, load consecutive even and odd degrees together and evaluate both polynomials in $\Delta x^2$ simultaneously before combining at $\Delta x$, halving load uops and cutting Horner dependency depth from 11 to 5.
  - The fixed-order J, HGP and fused $s/p$ kernels use the scaled combination $F_m(x/d)/d^{m+1/2}$. Above the asymptotic cutoff this is independent of $d$ to working precision. Clamping the denominator lets a SIMD batch with mixed distances use a single interpolation. The standalone Boys tail uses powers of $8/t$ with FMA residual corrections to avoid early underflow.
- **Per-ISA hybrid HGP/Rys code generation and divide/sqrt-free VRR ($l \le 3$)**:
  Emit only the empirically faster kernel (HGP or Rys) for each angular class, entry point, and ISA. Keep HGP OS-VRR intermediates in SSA registers (chunked to fit 16 YMM registers on AVX2), hoist negated $-R_P$ per primitive, vectorize remainder unpacks, precompute $e B_{00}$ and incremental $e B_{10}$ / $f B_{01}$ in 1D Rys VRR, and factor 3D Rys assembly $I_y I_z$ over sparse $(e_y, e_z)$ pairs. Route large angular classes ($n_{ab} n_{cd} \ge 900$) through $[e,0|f,0]$ + 3D HRR to avoid oversized stack frames, and replace hardware `vdivpd`/`vsqrtpd` with 2-step Newton–Raphson `v_rsqrt`/`v_rcp` plus precomputed $1/(2p)$.
- **Fused analytical Boys + OS-VRR `sp` sibling kernels**:
  Pair same-center shared-exponent $(s, X)$ and $(p, X)$ shell pairs into fused `W`-wide kernels that share prefactors, Boys values, and lower-order VRR intermediates. Precompute $1/(2p)$, stream directly into $s$/$p$ accumulators without intermediate stack arrays, fully unroll fixed-bound loops so index/multiplier tables constant-fold into registers (cutting stack loads on $(sp, pd)$ classes from `58–68` to `4`), and stream full `W`-wide ket blocks.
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

- **Entry symmetrization and unified diagonal weights**:
  Symmetrize $\frac{1}{2}(D + D^T)$ once during the $O(N_{\text{AO}}^2)$ setup pass for Hermitian densities (`hermi == 1`) so every quartet uses a uniform 4-block scatter followed by a single global $K = M + M^T$. Pre-fold exact $0.5$ diagonal symmetry factors ($i=j$, $k=l$, $ab=cd$) into quartet prefactors so diagonal, off-diagonal, and anti-Hermitian quartets all execute the same branchless `W`-wide SIMD finisher.
- **End-to-end `W`-wide spherical HRR/C2S and AoS batching**:
  When flushing a SIMD batch, load $A-B$ only if $l_b>0$ and $C-D$ only if $l_d>0$. A horizontal transfer to an $s$ shell needs no displacement. Generated spherical HRR/C2S kernels support strided input and output, so the bra transformation can read the ket result directly and write the final spherical integrals. General contractions and larger primitive batches reuse the same vector kernels.
- **Register-blocked K-contraction, transposed DM gather, and hoisted scatter**:
  - Use the quartet class ID to select a fixed-size contraction for 18 spherical classes ending in an $s$ shell, with up to 49 integrals per quartet. Read each SIMD lane directly and accumulate all four exchange blocks without staging density and output vectors. The smallest single-quartet cases reuse the same contraction with explicit symmetry weights.
  - For symmetric density matrices when $d_r > d_c$, load $d_c$ contiguous rows of length $d_r$ from $D^T$ and transpose in registers instead of issuing $d_r$ strided `vgatherdpd` instructions (reducing $f$/$d$/$p$ gathers from 56/40/24 cache lines to 8).
  - Hoist lane coalescing and row pointers outside the inner scatter loop and accumulate with AVX-512 masked load/add/store.
- **Select the reduction by memory use.** By default, use one private exchange matrix per thread for a single thread or when $N_{\mathrm{threads}} N_{\mathrm{DM}} N_{\mathrm{AO}}^2 \cdot 8$ fits in 512 MiB. Larger multi-thread jobs use a shared output. Each worker caches 2048 tiles of $8\times8$ doubles (1 MiB of values). Eviction and the final flush add each tile to the shared matrix under one of 4096 locks. A shell block can span several tiles in either dimension. Smaller tiles reduce the cost of writing sparsely touched regions, especially for localized density updates.
