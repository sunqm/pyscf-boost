# Molecular DFT Grid and Numerical Integration (`nr_rks`, `nr_uks`) Performance Optimizations

The accelerated path builds the electron count, semilocal XC energy and symmetric XC matrix for a real Hermitian RKS density or a pair of UKS densities. It supports spherical and Cartesian GTOs through $l=6$ (i shells), LDAs, GGAs and meta-GGAs that use kinetic energy density without a Laplacian. Exact exchange and nonlocal correlation such as VV10 are separate calculations.

The central optimization is to **process one spatially compact panel at a time**. A worker evaluates the active AOs once, contracts the density, evaluates the functional and builds the panel's contribution to the XC matrix before reusing its scratch space. Both spin channels share AO values and any required derivatives.

| Stage | Initial implementation in `3816e49` | Current implementation |
|---|---|---|
| Grid generation | Native Becke partition and Hilbert ordering | Retains both and reuses packed grid data across calls |
| Local sparsity | PySCF labels on 56-point blocks, compact active shells and screened shell pairs | Native 64-point panels, radial estimates, adaptive density and weighted matrix screening |
| AO evaluation | Vectorized primitive contraction with PySCF shell iterators | Native Cartesian and real spherical values and gradients over 64 points |
| Density and matrix | Packed submatrices, 24-row density bands, 48-row matrix bands and BLAS `dgemm` | Native AVX2 and AVX-512 kernels with density bands selected by functional and spin |
| Functional | Batched Python `eval_xc_eff` calls between contractions | Panel-local derivative conversion, specialized PBE, PBE0, B3LYP and r²SCAN kernels, and direct LibXC calls |
| Parallel accumulation | Shared XC matrix with row locks | Choice of private matrices with a final reduction or a shared matrix with row locks |

The [Python driver](../../pyscf_boost/dft/numint.py) selects the native path for standard molecular `NumInt` objects and native pyscf_boost grids with atom-ordered shells and double-precision densities. Unsupported calls, including complex densities, multiple density sets and overridden evaluation hooks, retain the PySCF implementation. The native path has no minimum AO count.

### Native LDA integration

The previous LDA path delegated integration to PySCF. The table compares that fallback with native integration on the same prebuilt level-1 water/cc-pVTZ grid (10,108 points). Each entry is the median of five single-thread calls after warmup, with XC history cleared before each call. The functional was LDA,VWN with a MINAO initial density and a 60/40 UKS split. The largest absolute difference across counts, energies and matrix entries was $7.15\times10^{-14}$.

| ISA | Spin | Fallback (ms) | Native (ms) | Speedup |
|---|---|---:|---:|---:|
| AVX2 | RKS | 12.06 | 5.91 | 2.04× |
| AVX2 | UKS | 20.59 | 13.23 | 1.56× |
| AVX-512 | RKS | 11.87 | 4.12 | 2.88× |
| AVX-512 | UKS | 20.64 | 10.24 | 2.02× |

### Measured effect on sparse integration

The baseline is the plugin at `164f5b0`. The primary benchmark uses the same prebuilt PySCF grids with (99, 590) and default pruning, penicillin V/def2-SVP, 47 waters/cc-pVDZ and five waters/cc-pVTZ. Each system runs PBE and r²SCAN with RKS or a 60/40 UKS split. Times are geometric means of two-sample warm medians after one setup call. The host supported both AVX-512 and AVX2. BLAS was single-threaded.

| Code path | Threads | Cases | Before, ms | After, ms | Time change |
|---|---:|---:|---:|---:|---:|
| AVX-512 | 1 | 12 | 2,431.81 | 2,098.11 | −13.72% |
| AVX-512 | 4 | 12 | 612.06 | 533.71 | −12.80% |
| AVX-512 | 1 and 4 | 24 | 1,220.01 | 1,058.20 | −13.26% |
| Forced AVX2 | 4 | 12 | 1,097.70 | 854.39 | −22.17% |
| AVX-512 with native panels, penicillin and pentamer | 4 | 8 | 290.59 | 276.11 | −4.98% |
| AVX-512 with a fresh matrix, penicillin and pentamer | 4 | 8 | 572.73 | 506.72 | −11.53% |

The default warm benchmark repeats a frozen density matrix. The incremental XC matrix therefore sees a zero difference after the first call. For a relative density matrix change of $10^{-7}$ followed by a return to the original input, the four pentamer cases took 12.31% less time. Reordering external points adds setup work. First-call geometric mean increased 3.88% at four threads and decreased 6.46% at one thread. Native panels already have spatial order.

Across the 24 primary cases, the maximum absolute XC matrix error versus unpatched PySCF was $3.48\times10^{-11}$ or less and the largest energy error was $8.02\times10^{-12}$ hartree. On both instruction sets all tested density components met $|\Delta\rho|\le 10^{-10}+10^{-11}|\rho_\mathrm{ref}|$, using at most 38.5% of the bound.

Individual gains below compare each change with its immediate baseline on representative samples. Their effects overlap.

---

## 1. Grid Partition, Spatial Ordering and Reuse

- **Order before partitioning.** The [native grid builder](grids.md) expands shared radial and angular tables, sorts points by 10-bit-per-axis Hilbert keys and partitions each spatial panel. Up to 16 atoms it evaluates all pairs. For larger systems it evaluates six nearby atoms first and bounds the remaining denominator contributions.
- **Remove negligible weights before evaluating AOs.** On the regular path, compact points with $|w_g|>\min(10^{-20},\epsilon_\mathrm{grid}/N_\mathrm{grid})$ when the selection is nonempty. Pack coordinates as three contiguous arrays per panel. Pad the final panel and count only physical points in the energy and population sums.
- **Reuse native panels.** Read the packed coordinates and 64-point shell labels directly. Cache overlap estimates and the static XC shell-pair mask. Grid construction fixes the pair mask at the class default `NumInt.cutoff`. The instance cutoff controls density screening.

---

## 2. Shell and Orbital-Pair Screening

- **Share distances across shells on an atom.** For each panel find the smallest squared distance $R_{\min}^2$ to that atom. Let $\alpha$ be the smallest primitive exponent of a shell with angular momentum $l$. Estimate its amplitude from the maximum of the radial envelope over $r\ge R_{\min}$,

  $$r_*^2=\max\left(R_{\min}^2,\frac{l}{2\alpha}\right),\qquad
  A=F_l C_\mathrm{eff}\,r_*^l e^{-\alpha r_*^2}.$$

  Start with the largest absolute contraction coefficient. For $\alpha R_{\min}^2\ge2$, tighten it using the relative decay of the other primitives. Use the usual $s,p$ normalization and the addition-theorem factor $F_l=\sqrt{(2l+1)/(4\pi)}$ for spherical $l\ge2$. Cartesian $l\ge2$ retains a unit factor. The estimate ignores angular nodes and is an empirical screen for values and derivatives.
- **Replace products by label sums.** With $N$ logarithmic bins and grid cutoff $\epsilon$, the continuous label is $N-N\log A/\log\epsilon$ for the usual small cutoffs. Drop nonpositive labels and store each surviving label as one plus its integer part, capped at 255, in a byte. Discard a shell if it cannot pair even with the strongest shell. Counting-sort active AOs by descending label while evaluating shells in atom order. For a given row $i$, all eligible partners satisfying $s_i+s_j\ge T$ form a contiguous prefix. This turns a sparse panel into a sequence of short dense contractions.
- **Distinguish density and potential screening.** Write $S_{IJ}=\exp(-\mathrm{get\_overlap\_cond}_{IJ})$ and $D^\max_{IJ}=\max_{\mu\in I,\nu\in J}|D_{\mu\nu}|$. For each spin, mask density blocks using $S_{IJ}D^\max_{IJ}$ once per call. Apply the geometry-only $S_{IJ}$ screen to the final XC matrix. A small density coefficient alone cannot rule out a potential matrix element.
- **Adapt to weak fragments.** Sum shell-pair density maxima by atom and take the minimum $a$ over atoms and spins. For a nominal cutoff $c$, start with $c_D=c\max(c,\min(1,a)^3)$. Lower the panel threshold to accommodate the largest density element. When trimming the ends of packed rows, use individual coefficients with a ten-bin safety margin.
- **Protect low-density regions.** If an atom's bound falls below 1% of the largest in its spin channel, keep the native panels, disable coefficient trimming and tighten the density cutoff to at most $c^2$. A negative spin density or kinetic energy density triggers a second contraction with all active panel pairs before functional evaluation.
- **Check for negative values with SIMD comparisons.** Compare each 64-point density field against zero and combine the lane masks. Include the kinetic energy density for meta-GGA. In a single-thread benchmark on nonnegative panels, the GGA and meta-GGA RKS and UKS checks took 6–21 ns on AVX2 and 4–14 ns on AVX-512, down from 61–168 ns with the previous minimum reduction. Full PBE and r²SCAN calls on water/cc-pVDZ with a (99, 590) grid took 0.2–1.8% less time across both ISAs (median of six calls after warmup). On penicillin V/def2-SVP with the same grid, AVX-512 PBE RKS and r²SCAN UKS timings differed by less than 1% in opposite directions (two calls each). All ten comparisons gave bitwise-identical counts, energies and XC matrices.

---

## 3. AO Evaluation and Panel Layout

- **Reuse primitive exponentials.** The [Gaussian kernels](../../csrc/dft/gaussian.cpp) compute $e^{-\alpha r^2}$ once per primitive and point and share it across contractions, angular components and first derivatives. Reduce the exponential argument with a split $\log 2$ and evaluate the residual polynomial with independent FMA chains. For a single primitive and contraction in the explicit harmonic kernels, evaluate the angular factors directly with the exponential. In the general contraction loop, skip a primitive when $\alpha R_{\min}^2>128$.
- **Reuse shell information.** The $s$ and $p$ normalization factors are shared constants in AO evaluation and shell screening. While counting labels, record the active shell indices in a worker-local array. Evaluating only that list avoids a second scan over all shells. This saved 0.33% overall and 0.59% on the water pentamer. The cost is one integer per basis shell per worker.
- **Write directly into panel order.** The native evaluator handles $s,p$ and spherical $d,f,g$ with explicit polynomials. Cartesian shells above $p$ reuse powers of each coordinate across monomials. For spherical $h,i$, a solid-harmonic recurrence produces values and derivatives without forming Cartesian shells. All paths write directly to the requested 64-point layout. This removes the two 32-point calls to PySCF per general shell, their coordinate copies and the subsequent layout conversion.
- **Match layout to the density contraction.** LDA requests only AO values with a zero field stride. Its panel and radial scratch omit derivatives. GGA stores separate value and gradient planes with contiguous grid points. Meta-GGA places the four 64-point fields of each AO together, with eight extra doubles between AO records to stagger L1 cache sets. The fifth density component, $\tau$, is computed from the three first derivatives.

The following single-thread check compares full RKS integration times against the previous callback implementation on water with a prebuilt level-1 grid. Each entry is the median of four calls after warmup, with XC history cleared before each call. The synthetic basis uses two contractions per shell on each atom to emphasize the cost of high angular momentum. Its gains are specific to that workload.

| Basis | AVX2 PBE | AVX2 r²SCAN | AVX-512 PBE | AVX-512 r²SCAN |
|---|---:|---:|---:|---:|
| Spherical cc-pVTZ | −0.3% | +0.6% | −1.3% | −0.2% |
| Cartesian cc-pVTZ | −0.5% | −1.4% | −4.0% | −3.9% |
| Synthetic spherical s, p, h, i | −23.9% | −20.3% | −31.8% | −27.4% |

---

## 4. Density Contraction and SIMD Blocking

For one spin channel let $\Phi_{\mu g}=\phi_\mu(\mathbf r_g)$ and $T=D\Phi$. Symmetry gives

$$\rho_g=\sum_\mu\Phi_{\mu g}T_{\mu g},\qquad
\nabla\rho_g=2\sum_\mu T_{\mu g}\nabla\Phi_{\mu g},\qquad
\tau_g=\frac12\sum_{k=x,y,z}(\partial_k\Phi_g)^T D(\partial_k\Phi_g).$$

- **Pack adjacent AO rows in descending label order.** Each surviving row has a prefix of eligible partners. Smaller labels can only shorten that prefix. Store the rows of a band with a common stride and fill missing entries with zeros. Skip bands with no surviving coefficients. For GGA, clear their direct output because a later reflected contribution can still update it. Stop the final reduction after the last contributing band. Skipping empty bands saved 0.66% and shortening the GGA reduction saved another 0.42% on their respective samples.
- **Pair scalar indexed loads with contiguous stores.** Forcing SIMD on the unscaled part of each row generated costly gathers on AVX2. Ordinary scalar loads saved 10.43% in the four-thread penicillin and pentamer sample. Unrolling those loads fourfold on AVX-512 saved 1.35% on that instruction set. Combining two loads into a 128-bit store then saved 0.84% on AVX-512 and 0.44% on AVX2. Adjacent GGA rows also share the orbital indices of their common prefix. Pack the remaining coefficients and zeros separately according to each row's own screening limit. Sharing indices saved about 1% for PBE on each instruction set. Let the compiler handle the short half-weight diagonal remainder in meta-GGA. Removing forced vectorization here saved 0.27% on the AVX-512 sample, close to measurement noise.
- **Carry the partner count across bands.** Start the next search at the previous row's upper bound. On AVX-512, find the first row's complete prefix before limiting it to the diagonal band and stop when the prefix is empty. On AVX2, limit the search to the diagonal first and keep a minimum stride of one. Both orders implement the same screen. Reusing the bound saved 0.60% on AVX-512. Changing the search order on AVX2 saved 1.06% on r²SCAN compared with the AVX-512 search order.
- **Contract only AO values for LDA.** Pack the lower off-diagonal blocks of the density matrix and half of each diagonal block into $L$. Since $D=L+L^T$, form $\rho=2\phi^T L\phi$ by doubling the accumulated density once per panel. A tile handles six RKS rows or three rows from each UKS spin channel.
- **Exploit symmetry in GGA.** Pack one off-diagonal block of $D$ and use it for both the direct and reflected products. Each 24-row band comprises four six-column tiles. For each tile, its strongest AO bounds the depth of the whole product. Apply the same rule in the reflected direction. This removes multiplications by padding and leaves the screening thresholds unchanged. Shortening the direct and reflected products saved 0.62% and 0.78%, respectively. On AVX2, load the previous reflected sums into the accumulators before the FMAs, saving 0.78% on PBE. AVX-512 adds the previous sums after the product. Keep the value and three gradient sums in registers across all contributing AOs, then double the gradients once. The register reduction saved 1.30% on AVX-512 and moving the scaling saved 0.32%.
- **Combine all four fields for meta-GGA.** Contract values and gradients with the same packed density. Halve the full diagonal band when packing and keep off-diagonal bands at full weight. Accumulate all five outputs in SIMD registers within a band. Double $\rho$ and $\nabla\rho$ once per panel. For $\tau$, the factor of two cancels the kinetic density's factor of one half. Moving the scaling out of the loop saved 1.39% on the AVX-512 r²SCAN sample. Register accumulation saved another 0.71%. Each product combines six RKS rows or three rows from each UKS spin channel.
- **Keep six output columns in registers.** The [native density contractions](../../csrc/dft/nr_numint.cpp) use $8\times6$ double-precision tiles on AVX2 and $32\times6$ on AVX-512. Zero-pad the final tile to the same width. The fixed width removed a variable column loop and saved 0.99% for meta-GGA. Bypassing padding calculations for full bands saved 0.39% overall. Both instruction sets share the inlined contraction. Inlining a single density tile saved 0.36% and unrolling its depth loop twice on AVX-512 saved another 0.70% across 12 samples.

---

## 5. Functional Evaluation, XC Matrix and Parallel Reduction

For each spin, absorb quadrature weights into the energy derivatives $u_g$, $\mathbf q_g$ and $t_g$ with respect to $\rho$, $\nabla\rho$ and $\tau$. The matrix contribution is

$$V_{ij}=\sum_g\left[u_g\phi_i\phi_j+
\mathbf q_g\cdot(\phi_i\nabla\phi_j+\phi_j\nabla\phi_i)
+\tfrac12 t_g\nabla\phi_i\cdot\nabla\phi_j\right]_g.$$

For LDA only the first term contributes. LibXC receives the density for each spin and the matrix kernel contracts $\phi_i$ with $u_g\phi_j$ over 64 points. The incremental cache stores one weighted derivative per point and spin. The last term vanishes for GGA. The two gradient terms explain why screening on sampled AO values alone can lose significant contributions.

- **Evaluate the functional while the panel is resident.** Form $\sigma$ from the gradient dot products, including the mixed-spin term for UKS. The short names `pbe`, `pbe0`, `b3lyp` and `r2scan` select native kernels case-insensitively. The [PBE kernel](../../csrc/dft/pbe.cpp) uses full PBE correlation and 100% or 75% PBE exchange for PBE or PBE0, respectively. The [B3LYP kernel](../../csrc/dft/b3lyp.cpp) combines 80% Slater exchange, 72% of the B88 gradient correction, 19% VWN-RPA and 81% LYP correlation. The SCF driver adds exact exchange for both hybrids. The [r²SCAN kernel](../../csrc/dft/r2scan.cpp) evaluates the kinetic term and its derivatives. Both instruction sets and both spin modes are built into `libdft_boost`.
- **Preserve LibXC behavior.** Use local kernels only for recognized, unmodified system functionals. Very low densities, near-total spin polarization and sensitive r²SCAN kinetic-energy limits return the panel to LibXC. Other supported functionals, including explicit comma-separated expressions, ωB97X-V and ωB97M-V, use LibXC. Convert the derivatives with respect to $\sigma$ into Cartesian gradient derivatives and apply the quadrature weights in the same worker.
- **Screen again after computing the weights.** Estimate the size of the weighted value, gradient and kinetic terms over the panel. Skip a zero contribution and tighten the pair threshold for small contributions. Partition the sorted AOs into a dense leading block and a tail that interacts only with prefixes of that block.
- **Combine symmetric contributions before scattering.** GGA combines weighted AO values and gradients into a two-field product. Meta-GGA packs four fields to include the kinetic contribution $\tfrac12 t_g\nabla\phi_i\cdot\nabla\phi_j$. Transpose the leading AOs once per required prefix. Process one padded ket tile at a time, using up to $8\times6$ matrix tiles on AVX2 or $24\times8$ on AVX-512. The first ket row bounds the tile. Check each row's own limit before scattering into the local lower triangle.
- **Size the weighted band from the tile width.** Two complete tiles per band saved 0.50% against 48 rows in full matrix builds. Moving to one tile and deleting the redundant column loop and bound calculation saved a further 0.62% across seven AVX-512 full builds and 3.93% on four AVX2 pentamer builds. Keep the band a multiple of the output width. A fixed 12-row trial could overrun its buffer when the AVX-512 kernel wrote two eight-column tiles. The test suite caught this before timing.
- **Choose the reduction by panel work.** Dynamically schedule groups of four panels. Use private matrices when panel work justifies the reduction. Otherwise protect shared output rows with locks. The local AO ordering differs between panels, so a global pair can receive contributions on either side of the diagonal. Sum thread copies, combine both orientations once, apply the shell mask and write a symmetric matrix.

### Incremental XC matrix

Each call recomputes the density, gradients, kinetic energy density when needed, and XC energy from the current density matrix. Let $W$ denote the quadrature-weighted derivatives above. For a fixed AO basis and grid, the matrix contraction $M$ is linear in $W$. The first call builds $V=M(W)$. Subsequent calls use

$$V_n=V_{n-1}+M(W_n-W_{n-1}).$$

The panel screening estimate uses the difference, so small changes can eliminate more AO pairs. Each `NumInt` instance holds one private matrix and one set of weighted derivatives. Replacing the grid screening mask or changing the functional, range parameter, or spin layout starts a fresh build. Tests that switch ISA use a fresh grid for each implementation. The driver assumes enough memory for both generations of history and accepts `max_memory` for Python API compatibility. A negative density or kinetic energy density triggers a retry of that panel's density contraction when either pair screening or coefficient trimming was active.

On the last pair of density matrices from a penicillin V/def2-SVP PBE trajectory, four-thread AVX-512 RKS integration took **413 vs 573 ms** for PBE and **654 vs 911 ms** for r²SCAN (incremental vs fresh). These are medians of four alternating pairs on the same prebuilt native (99, 590) grid with 1,258,867 points and single-threaded BLAS. The maximum matrix differences from fresh builds were $1.18\times10^{-11}$ or less.

A separate single-thread check replayed 36 densities on 28,672 sampled points with PBE and r²SCAN, using RKS and a 60/40 UKS split. Matrix differences from fresh native builds stayed below $1.02\times10^{-12}$. The early r²SCAN RKS step 3 differed from unpatched PySCF by $4.33\times10^{-10}$ even with a fresh matrix. Incremental updates changed that result by less than $3.5\times10^{-13}$.

---

## 6. Rejected approaches and conditions for retrying them

The [XC tests](../../pyscf_boost/dft/tests/test_xc.py) cover both instruction sets, spherical and Cartesian shells, RKS and UKS, functional fallbacks, weak spin densities and grid cache invalidation. A separate 20-case check used five systems with 205–1,128 AOs, pointwise Hilbert ordering, `atom_grid = (99, 590)`, PBE and r²SCAN, densities frozen after the first Fock build and a 60/40 spin split for UKS. The largest absolute XC matrix difference from the saved PySCF references was $3.47\times10^{-11}$. This is an observed error for those cases. The screening rules provide no universal error guarantee.

Each timing compares a variant with the implementation used as its baseline. Percentages refer to elapsed time for the semilocal integration call unless a component is specified. Results from different stages cannot be added. Some early comparisons used BLAS, 56-point panels or sampled grids. The later band and subgroup comparisons used 0.3-bohr boxes in Hilbert order and one timed call per case. Treat small differences as indicative.

### Correctness failures and required regression cases

| Prototype | Failure and required check |
|---|---|
| Trim density products by absolute magnitude or by a global spin maximum | Scaling $D$ by $10^{-7}$ gave a B3LYP matrix error of $2.40\times10^{-7}$. Global scaling passed that case but missed a weak fragment beside a populated one by $1.28\times10^{-8}$. The corrected screen scales the cutoff using the weakest atom. Test both distributions. |
| Reuse PySCF's 56-point labels for strongly imbalanced densities | This fixed large transient r²SCAN errors on sparse grids, but a 12-hydrogen chain gave $9.39\times10^{-10}$ against the dense reference. The corrected screen uses separate spin masks and a tighter density cutoff for dense grids. Check both reference paths. |
| Use a separate density cutoff for ωB97M-V | An earlier penicillin UKS build exceeded the matrix tolerance. On the current (99, 590) grids with the common cutoff, the largest absolute matrix errors against saved PySCF results were `3.72e-11` for PBE and ωB97X-V and `3.93e-11` for r²SCAN and ωB97M-V across penicillin V and 47 waters (AVX-512, eight threads, frozen RKS and 60/40 UKS densities). Both groups passed the `1e-10` tolerance. |
| Pad meta-GGA AO columns by one cache line | A fixed stride in the `libcgto` copy caused an electron-count error of 25.85 in the $h$-shell test. Padding worked once the fallback used the correct pitch. Test Cartesian and high spherical shells through the fallback. |
| Give each six-column density tile an independent cutoff or shorten the AVX2 bands | Full water-pentamer/cc-pVTZ r²SCAN RKS errors reached $1.58\times10^{-10}$ and $1.73\times10^{-10}$ after samples passed. Tightening the edge tolerance recovered accuracy but cost 1.27% for r²SCAN. Later screening changes enabled the current smaller bands. Repeat the full-grid check after any change to band edges. |
| Tighten the contracted Gaussian tail estimate | On vitamin C/cc-pVDZ a UKS spin density changed sign near $10^{-14}$ and LibXC returned NaN. Recomputing affected panels with all active pairs avoided this failure. Check the signs of both $\rho$ and $\tau$ before XC evaluation. |
| Replace radial labels with sampled AO maxima when reordering orbitals | With pair screening disabled, permutation alone changed the matrix by $2.22\times10^{-15}$. On one panel an oxygen $p_x$ orbital vanished at every point while its maximum derivative was 4.88. Screen derivatives as well as values and test a panel on a nodal plane. |

### Grid ordering, panel width and neighboring panels

| Approach tried | What happened and when to reconsider |
|---|---|
| Change the common panel width before and after fusing the integration stages | After fusion, widths 32, 48, 56, 80, 96 and 112 cost 12.0%, 1.9%, 1.2%, 0.35%, 0.60% and 3.35% more than 64. At 96, PBE gained 2.01% while r²SCAN lost 3.28%. Repeat the sweep if AO slicing or matrix scatter costs change. |
| Split along the longest axis, globally or within groups of four Hilbert panels | Global median splits cost 1.87% initially. Larger samples and local refinement gave inconsistent gains before counting extra setup. Compare whole-grid setup and integration, including locality across panel boundaries. |
| Fuse adjacent GGA cores, use 128 points everywhere, or merge only similar panels | Remapping two cores cost 2.60%. Uniform 128-point panels cost 5.61% on full grids, and adaptive GGA fusion cost 3.25%. Revisit if the two panels can share an AO order without copying or weakening their separate tail screens. |
| Align strong orbitals to share one XC scatter, including cached alignment | An apparent 0.86% sample gain with cached matching reversed on all six full-grid PBE cases. Include matching, packing and the cost of changing functional class. |
| Reuse packed density bands between neighboring panels | Even triangular storage and 95% overlap of strong AOs gave a 0.56% AVX2 gain and a 0.90% AVX-512 loss. Measure the extra products over the union of active orbitals on both instruction sets. |
| Use 0.3-bohr boxes in Hilbert order | The prototype recomputed the box key for each point. Pointwise Hilbert ordering avoids box boundaries and preserves finer spatial information. A distinct retry would compute one key per occupied box and include the point redistribution cost. |
| Split a panel into 8-, 16- or 32-point groups | Eight-bit masks saved 3.9% of r²SCAN density arithmetic but cost 5.0% overall. Independent eight-point panels more than doubled elapsed time and reached $4.92\times10^{-10}$ matrix error. Check how many groups can be skipped by an entire SIMD tile after combining the pair masks. |

### Screening, packing and persistent state

| Approach tried | What happened and when to reconsider |
|---|---|
| Branch on adjacent indices in paired rows | Using contiguous loads when the next index was consecutive cost 0.94% on PBE, including 1.86% on RKS. Keep the two independent indexed loads. |
| Restrict the per-panel counting sort to the occupied label range | Searching for the maximum label offset the shorter scan. PBE changed by +0.10% across seven samples. |
| Group six meta-GGA coefficients by contraction index | Contiguous broadcasts required strided stores when packing. All four AVX-512 r²SCAN cases slowed, by 1.42% overall. |
| Extend shared index loads to meta-GGA or widen stores further | Sharing the prefix across two meta-GGA rows gained 0.43% on r²SCAN but cost 0.22% on PBE. Overall samples disagreed in sign. Combining pairs into one 256-bit store changed AVX-512 time by less than 0.01%. |
| Align packed density rows or prefetch the next row | Alignment helped AVX-512 PBE in isolation but cost up to 1.22% on AVX2 r²SCAN. Padding only AVX-512 rows was inconsistent and cost 0.86% on the water cluster. Prefetch gains also disappeared on broader samples. |
| Gather the density matrix with explicit AVX-512 instructions or unroll the scalar loop eightfold | Gather cost 5.24%. Eight-way unrolling saved 0.52% in one pass and cost 0.07% in the next. Four-way scalar unrolling was more consistent. Applying it to AVX2 also cost 0.51%. |
| Pack exact density row intervals, precompute row ends, or remove bin-based pruning | Precomputing row ends and changing interval packing alone were within noise. Removing bin-based BLAS sizing cost 19.72%. Masking $D$ once per call allowed exact intervals to save 1.44%. Distinguish shortening a product from zeroing entries inside it. |
| Move the XC mask out of scatter or coalesce equal decisions during finalization | A separate masking pass cost 0.45%. Applying the mask during symmetrization removed the extra pass. Coalescing output mask runs gave no reliable gain, although run-based copying helped the input density. |
| Form the union of eligible density and XC shell pairs before AO evaluation | The union removed no additional AOs in a 1,024-panel sample and cost 2.31%. Count shells that lose **all** partners before adding another screening pass. |
| Retain peak scratch capacity or halve the native batch to 128 panels | Retaining capacity initially gave inconsistent gains. Smaller batches cost 0.72% overall despite helping one thread. Scratch reuse became practical once density and matrix work began alternating on the same worker. |
| Cache panel widths, label cutoffs and full contraction layouts | Width caching saved only 0.21% on full eight-thread grids. A later layout with adjustable cutoffs used about 151 MB for 47 waters and saved 1.3% across four calls. Include rebuilds as the density changes and measure memory over a complete trajectory. |
| Store one threshold byte per shell pair and spin | Shell maxima retained 0.77% more density arithmetic than individual coefficients. Reusing the existing mask storage changed time by less than 0.3%. Checking interior pairs during packing cost 5.95% on SCF updates. Revisit with kernels that can skip internal gaps. |
| Group rows by contraction length or full partner masks | After reducing meta-GGA band sizes, sorting saved 1.1% on AVX-512 and cost 0.2% on AVX2. Full mask clustering saved about 10% of density products but cost 3–5% overall. Include sorting and indirect loads when testing larger systems. |
| Accumulate density differences across SCF steps | An early sampled r²SCAN step showed a maximum matrix discrepancy of $3.54\times10^{-9}$ against PySCF when carrying density forward, versus $1.75\times10^{-10}$ when only the matrix was updated. Recompute the full density before evaluating the nonlinear functional. |

### AO evaluation and compiler behavior

| Approach tried | What happened and when to reconsider |
|---|---|
| Limit AO evaluation to 256-bit vectors on the AVX-512 path | Warm integration slowed by 10.79% overall, including 13.27% for PBE. Keep the wider vector preference on this processor. |
| Form Gaussian powers of two by adding a floating-point bias or use an explicit SIMD minimum for the radial screen | The bias produced the same scale for all 1,024 exponents but added 1.19% on AVX-512. The explicit minimum added 1.30% for PBE. |
| Increase the gap between meta-GGA AO records to two cache lines | After repeating a run affected by other CPU work the change was +0.04%. Keep one cache line. |
| Find the minimum squared distance during per-atom coordinate setup | This saved reductions across contracted shells but required a minimum even on atoms with only single primitives. AVX-512 samples disagreed and 47 waters cost 1.40% more. AVX2 was flat. |
| Accumulate three density columns in registers on 56 points, then iterate active shells directly | Repeated memory-source FMAs cost 11.97%. Forcing register loads only matched BLAS. Changing the shell loop spilled 21 sums to the stack and cost over 15% even with forced inlining. Sorted shell evaluation worked with a different contraction. Inspect generated code for the whole worker. |
| Specialize $s,p$ values and gradients or bypass general contraction for single primitives | The 56-point specializations slowed integration slightly. Fusing single-primitive $s,p$ shells succeeded on 64 points. Adding $d$ to that loop replaced vector exponentials with scalar calls and cost 13.13%. A separate $d$ loop preserved vectorization. Check vector math calls for each shell class. |
| Clamp every Gaussian argument or implement polynomial range reduction using `nearbyint` | Clamping cost 0.75% in the earlier exponential path. Scalar rounding cost 18.88% in the polynomial prototype. For nonnegative arguments, adding one half before truncation avoided scalar rounding. Verify vectorization and accuracy together when changing the polynomial. |
| Cache squared distances for single primitives or consume contracted radial factors after a 32-point callback | Extra loads and callback traffic outweighed the arithmetic saved. The revised implementation evaluated complete 64-point spherical panels through $g$. Benchmark the complete shell loop, including conversion and stores. |
| Eliminate the primitive buffer for singly contracted shells | Both conditional initialization and preclearing led to scalar code and cost 6.5–7%. Separating the loop and declaring disjoint outputs restored SIMD but gave no repeatable gain. Confirm a memory bottleneck before adding another specialization. |
| Force SIMD in the earlier negative-density reduction | The inlined check enlarged the worker and cost 0.58%. An out-of-line version was neutral on repeat. The current implementation combines comparison masks directly. |

### Contraction, fusion and symmetry

| Approach tried | What happened and when to reconsider |
|---|---|
| Store the new derivative history and subtract the previous one in one pass | The combined loop was neutral at four threads and 0.60% slower at one thread. Separate the copy from the subtraction. |
| Carry the preceding scatter bound into the next matrix tile | Savings of 0.19% on penicillin and the pentamer disappeared when 47 waters cost 1.10% more. The density loop benefits from the bound more consistently. |
| Tune density and matrix bands together or reduce matrix padding with shorter bands | Shortening only the density bands worked better. Matrix widths 24 and 32 increased dispatch overhead, and 64 gave no consistent gain over 48. Sixteen density rows hurt PBE. In later tests six rows cost PBE 2.9%, while one tile across spins saved 1.6% for r²SCAN RKS and 2.0% for UKS on AVX-512. Tune the two operations separately. |
| Reduce each density band immediately, fuse AO times $D$ with GGA reductions, or specialize a sparse meta-GGA tail | Immediate reduction and the hybrid tail were neutral on repeat. Direct GGA fusion helped PBE by 1.30% but slowed the water cluster overall. The current four-field meta-GGA reduction has a different layout. Check scratch traffic and register spills together. |
| Use triangular BLAS, two rectangular products per band, or pack only the lower half of diagonal bands | Diagonal duplication offset savings on small systems. `DSYR2K` and `DGEMMT` saved at most 0.22% in aggregate and regressed on some cases. Triangular density packing was also inconclusive. A single dense core product with separate tail handling worked better. |
| Pack three gradients together for the kinetic density or matrix product | Copying, weighting during packing and sharing an interleaved gradient layout raised r²SCAN time by 2.65%, 5.65% and 6.44%, respectively. Revisit only when AO evaluation writes the desired layout directly. |
| Fuse bra, XC weights and ket entirely in registers | Removing weighted AO storage cost PBE 4.21% because of horizontal reductions and asymmetric tiles. Restricting fusion to weak rows was neutral. Measure register pressure and reduction cost before removing the weighted buffer. |
| Stream weighted bands, branch inside the derivative loop or specialize the full worker by component count | The first streaming variant could form an out-of-bounds pointer. Bounding scratch indices fixed the pointer arithmetic. A branch inside the vector loop cost r²SCAN 9.04%. Moving it outside helped. Duplicating the entire worker gave no consistent gain. |
| Switch short rows to symmetric dot products or direct primitive-pair evaluation | Direct dots cost 6.77% at a broad cutoff and 0.76% at eight partners. Isolating all short rows cost 1.46%. Primitive $s$–$s$ products cost about 1.8% even for single primitives. Revisit if multiple pairs can share exponentials and avoid separate dispatch. |
| Combine both spins in one density product | Interleaving meta-GGA spins cost 0.94% and retained both intermediates. The revised kernel consumed each contiguous spin block immediately. Combining reflected GGA products gave no measurable benefit. Keep the two layouts distinct. |
| Stack four fields into one deep BLAS product, repack the bra or pad the weighted ket | Stacking reduced r²SCAN density time by 6% but raised matrix time by 18%. Padding or splitting the matrix product did not reliably recover the loss. Copying eight-point bra strips cost r²SCAN 3.12%. A transposed prefix worked better. Padding the density AO record helped later, but padding the ket did not. |
| Combine GGA terms in triangular tiles, preload reflected accumulators or span the core–tail boundary | The first AVX2 triangular trial was neutral. Loading the previous result before the reduction delayed short products in the earlier kernel. In the current tiled code it helped AVX2 alone. AVX-512 changed by only −0.07%. The shared native kernel made triangular GGA worthwhile. Weighting the whole tail to eliminate a partial tile still cost PBE 1.33%. |
| Transfer angular factors to one center by reverse horizontal recurrence | The displacement between centers is constant across panels. Transform $D$ once per pair and apply the transpose to accumulated XC moments. Algebra checks passed through $i$ shells. A two-center $g$–$g$ diagnostic took 57 µs per panel versus 25 µs for AO products. This excluded table construction and scatter. A compiled implementation sharing moments across pairs remains untested. |

### SIMD tile selection, scatter and parallel reduction

| Approach tried | What happened and when to reconsider |
|---|---|
| Change tile shapes or remove the AVX2 depth unroll | AVX-512 $24\times8$ tiles with a $16\times8$ remainder added 0.75%. AVX2 $8\times4$ tiles added 2.62%. Letting the compiler choose the depth unroll on AVX2 shrank the kernel but cost 0.96%. |
| Increase the GGA density band without accounting for the depth of each tile | With a shared depth, 24 rows lost 0.37% against 18. Once each tile used its own bound, 24 rows saved 0.59% against 18 and 36 rows lost 0.55% against 24. |
| Use the same traversal for full reflected bands on both instruction sets | Completing a column strip before moving on saved 1.09% on AVX2 but cost 0.96% on AVX-512. The single-tile design removed the extra traversal choice. |
| Replace or unroll scatter to private XC matrices | With matrix history disabled between calls, scalar stores added 9.89% to AVX-512 PBE. Two-way vector scatter unrolling cost 0.32%. Unrolling AVX2 scalar scatter was neutral. |
| Use guided OpenMP scheduling with a four-panel minimum | UKS slowed 14.95% across four cases. Neighboring panels have similar work, so long contiguous chunks can give workers unequal loads. |
| Assign four-panel chunks round-robin | Static assignment cost 0.47% overall and 1.08% on 47 waters. Dynamic assignment retained better balance. |
| Shorten the reduction strip or keep all six coefficient broadcasts live | Reducing 16 points at once for AVX-512 GGA added 0.35%. Consuming all four meta-GGA fields a strip at a time halved the active AVX-512 scratch space but was inconsistent and cost 3.34% on AVX2. Broadcasting six coefficients before loading AO vectors added 0.99% to AVX-512 r²SCAN. |
| Use a common transposed matrix layout or taller AVX2 tiles | Contiguous tiles saved 1.59% on AVX-512 but cost 14.19% with the plugin forced to AVX2. This favored selecting the layout by instruction set. AVX2 $16\times3$ tiles cost 6.00% from extra reads and padding. Compare each instruction set independently and control the BLAS instruction set in historical comparisons. |
| Transfer tile dimensions between density and XC products or halve the final ket tile | The $16\times12$ AVX-512 density tile exposed cache conflicts. Padding and $32\times6$ density tiles addressed the conflicts. Applying $32\times6$ to the matrix cost 1.41%, still 0.78% with short bra tiles. Half-width ket tiles were neutral on full grids. Count padded products at triangular edges. |
| Tune unrolling independently of the surrounding kernel | Two-way unrolling cost 0.27% on the earlier kernel. It helped both instruction sets once every density product consumed just one inlined tile. AVX-512 target tuning cost 0.56%. Unrolling the final GGA reduction over AOs gave mixed results and increased code size. |
| Inline the XC matrix tile dispatch | Inlining the choice of full or partial bra tiles cost 1.00% on fresh RKS calls. Keep that choice out of line. |
| Use AVX-512 gather/scatter everywhere or prefetch output rows | Scatter saved 2.77% on one thread but cost 2.72% on eight. Restricting scatter to private outputs avoided the shared writes. Density gathers lost on short rows, and write prefetch reversed sign on repeat. Separate private and locked scatter timings. |
| Pad each row lock or change the dynamic scheduling chunk | Padding was neutral. One panel per chunk helped the small case only, and eight slowed both primary systems. Recheck the four-panel choice when load imbalance or lock contention changes. |
| Always use private XC matrices or reduce directly into the return array | Private matrices helped full-grid PBE RKS by about 11% but cost 17.55% on the sampled workload. The revised selection uses a work estimate and a memory limit. Direct output reduction was neutral on full grids. Include short grids and the per-worker matrix footprint. |
