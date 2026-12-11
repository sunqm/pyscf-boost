# Direct Hartree–Fock Exchange (`get_k`) Performance Optimizations

A summary of the algorithmic, data-layout, SIMD, and parallelization techniques effective for accelerating direct full-Coulomb Hartree–Fock exchange evaluation across spherical and Cartesian GTOs ($0 \le l \le 6$, segmented and general contractions) on AVX2 (`W = 4`) and AVX-512 (`W = 8`) CPUs.

---

## 1. Setup, Data Layout, and Quartet Traversal

- **Pre-absorbed normalization, exponent-family grouping, and Morton ordering**:
  Absorb $s/p$ shell normalization and $\sqrt{(2l+1)/(4\pi)}$ spherical factors once during setup. Reunite shared-exponent shell families (e.g., `cc-pVXZ`, `ANO`, `MOLOPT`) via union-find without padding disjoint diffuse primitives, reorder shells in 3D Morton Z-order for spatial locality, and fold identical on-atom same-family primitive pairs ($R_{AB} = 0$) from $K^2$ to $K(K+1)/2$.
- **Canonical $l_a \ge l_b$ orientation and cache-line-aligned primitive structs**:
  Orient every shell pair to $l_a \ge l_b$ at setup so $P - A$, $A - B$, and angular class indices require no runtime swaps. Pack per-primitive pair parameters $\{p, g/p, P_x, P_y, P_z, PA_x, PA_y, PA_z\}$ into 64-byte aligned structs so SIMD lane packing takes one cache-line load per lane followed by an in-register $4 \times 4$ (AVX2) or $8 \times 8$ (AVX-512) transpose.
- **Angular pair-class outer blocking and L1d-resident primitive-count buckets**:
  Block the outer traversal by canonical angular pair classes so only one quartet angular class and 16 surviving-primitive-count buckets ($m = 1\text{–}16$, `~18.6 KiB`, L1d-resident) are active at once, guaranteeing 100% SIMD lane utilization on every flush.
- **$O(1)$ no-trim fast path and contiguous ket streaming for $m > 16$**:
  Before entering the per-primitive trimming loop, check the smallest-bound primitive pair against the quartet budget to skip trimming entirely when no primitives can be pruned. For quartets with $m > 16$ surviving primitive pairs, stream contiguous `W`-wide ket primitive blocks with a broadcast bra primitive and precomputed $1/(2p)$ (bypassing lane-packing transposes and reciprocals), accumulate directly in SIMD registers, and perform a single horizontal reduction and post-VRR pass instead of repeated HRR/C2S/K chunks.
- **Dense symmetric shell-pair density norms with row-hoisted pointers**:
  Store shell-pair density norms in a dense symmetric $N_{\text{sh}} \times N_{\text{sh}}$ table and hoist bra row pointers outside the inner ket loop, eliminating triangular-index arithmetic and branching in the inner screening check.
- **Persistent thread-local scratch arenas**:
  Retain thread-local scratch buffers, reduction buffers, and contraction-weight pools across calls to avoid repeated `mmap`/`munmap` and page-fault overhead.

---

## 2. Screening and Cutoff Calibration

- **Contracted Cauchy–Schwarz bounds, angular-class early breaks, and CSR LinK**:
  Use exact contracted self-ERI bounds $Q_{ab} = \max_{\mu,\nu}\sqrt{(\mu\nu|\mu\nu)}$ for quartet screening while retaining suffix primitive bounds for within-quartet primitive trimming. Precompute bra-local ket-class density maxima for $O(1)$ row skips and suffix-bound early loop breaks. On large sparse segmented systems ($N_{\text{sh}} \ge 128$, $N_{\text{pairs}} \ge 4096$), switch to tile-buffered CSR LinK traversal over active density and Schwarz pair lists.
- **Dynamic octave-bin certified cutoff calibration**:
  Bin active $D_{\nu\tau} Q_{\tau\omega}$ products into 84 IEEE-754 exponent bins per call and binary-search the largest quartet cutoff $\tau_q$ whose truncated tail sum remains $\le 0.82\,\text{tol}$. This yields `9x–17x` tighter cutoffs than static worst-case division while strictly preserving $\max |K_{\text{tol}} - K_0| \le \text{tol}$, with an early row-scan break once the remaining row contribution exceeds the cutoff budget.
- **Statistical signed-boundary scaling**:
  When worst-case unsigned bounds are overly conservative, scale the effective contributing-quartet count via $M_{\text{stat}} = \max(1,\; 0.35\sqrt{M_{\text{cert}}})$ (with primitive quota set to $0.15\times$ the group quota) to exploit sign cancellation across accumulated quartets.

---

## 3. SIMD Integral Kernels ($l \le 3$ and $4 \le l \le 6$)

- **Vectorized `libm`-free Boys and Rys evaluators**:
  - *Shared-grid Boys Taylor evaluation*: adjacent orders $m$ and $m+1$ share 7 consecutive grid entries; load contiguous `W`-wide table blocks once, transpose in registers ($4 \times 4$ / $8 \times 8$), and reuse across $m = 0 \dots m_{\max}$ with a single FMA for $\delta$. This cuts loads up to `4x`, removes shuffle overhead, and maintains $\le 1.0\text{ ULP}$ ($m \le 12$).
  - *Even/odd $\Delta x^2$ Horner split for Rys polynomials*: evaluate degree-11 Rys polynomials ($\le 2.0\text{ ULP}$, $N_r \le 13$). When 4-wide vectors share a 64-byte AVX-512 cache line, load consecutive even and odd degrees together and evaluate both polynomials in $\Delta x^2$ simultaneously before combining at $\Delta x$, halving load uops and cutting Horner dependency depth from 11 to 5.
  - *Fast asymptotic paths*: replace the second hardware `vdivpd` in the Boys asymptotic path with a multiply-by-precomputed-reciprocal refinement ($\le 1.0\text{ ULP}$), short-circuit with a single all-lanes-asymptotic mask check, and compute Rys asymptotic $1/\sqrt{x}$ via `v_sqrt(v_rcp(x))` ($\le 2.0\text{ ULP}$).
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
  Keep $[e,0|f,0]$ in `W`-wide SIMD registers straight through HRR, C2S, and exchange contraction. Generated per-class HRR/C2S kernels read inputs and write outputs directly via SSA vector temporaries (eliminating intermediate buffer copies, cutting instruction count roughly in half and pointer stores by `~4x`), with zero-copy strided fast paths for $(p,p)$, $(d,s)$, and $(f,s)$ classes. Batch $m > 16$ and general-contraction quartets through contiguous AoS staging + $4 \times 4$ / $8 \times 8$ transposes so they reuse the same `W`-wide finisher.
- **Register-blocked K-contraction, transposed DM gather, and hoisted scatter**:
  - Register-block the inner 4-way exchange contraction with `__restrict__` pointers and eliminate upfront output-zeroing loops.
  - For symmetric density matrices when $d_r > d_c$, load $d_c$ contiguous rows of length $d_r$ from $D^T$ and transpose in registers instead of issuing $d_r$ strided `vgatherdpd` instructions (reducing $f$/$d$/$p$ gathers from 56/40/24 cache lines to 8).
  - Hoist lane coalescing and row pointers outside the inner scatter loop and accumulate with AVX-512 masked load/add/store.
- **Two-regime lock-free OpenMP reduction**:
  Use thread-private exchange buffers when $N_{\text{threads}} \cdot N_{\text{DM}} \cdot N_{\text{AO}}^2 \cdot 8 \le 512\text{ MiB}$, and switch above `512 MiB` to a 32-slot $64 \times 64$ L2 write-back tile cache feeding the shared output matrix. Combined with deterministic dynamic scheduling, this achieves `11.5x–12.5x` scaling on 14 cores and `12.8x–14.5x` on 28 hardware threads with exact surviving-quartet invariance across thread counts.
