# Molecular DFT Grid and Numerical Integration (`nr_rks`, `nr_uks`) Performance Optimizations

The accelerated path builds the electron count, semilocal XC energy and symmetric XC matrix for a real Hermitian RKS density or a pair of UKS densities. It supports spherical and Cartesian GTOs, GGAs and meta-GGAs that use kinetic energy density without a Laplacian. Exact exchange and nonlocal correlation such as VV10 are separate calculations.

The central optimization is to **process one spatially compact panel at a time**. A worker evaluates the active AOs once, contracts the density, evaluates the functional and builds the panel's contribution to the XC matrix before reusing its scratch space. Both spin channels share the AO values and derivatives.

| Stage | Initial implementation in `3816e49` | Current implementation |
|---|---|---|
| Grid generation | Native Becke partition and Hilbert ordering | Retains both and reuses packed grid data across calls |
| Local sparsity | PySCF labels on 56-point blocks, compact active shells and screened shell pairs | Native 64-point panels, radial estimates, adaptive density and weighted matrix screening |
| AO evaluation | Vectorized primitive contraction with PySCF shell iterators | Direct common-shell kernels and a general `libcgto` path |
| Density and matrix | Packed submatrices, 24-row density bands, 48-row matrix bands and BLAS `dgemm` | Native AVX2 and AVX-512 kernels with density bands selected by functional and spin |
| Functional | Batched Python `eval_xc_eff` calls between contractions | Panel-local derivative conversion, specialized PBE, PBE0 and r²SCAN kernels, and direct LibXC calls |
| Parallel accumulation | Shared XC matrix with row locks | Choice of private matrices with a final reduction or a shared matrix with row locks |

The [Python driver](../../pyscf_boost/dft/numint.py) selects the native path for standard molecular `NumInt` and `Grids` objects with atom-ordered shells and double-precision densities. Unsupported calls, including complex densities, multiple density sets and overridden evaluation hooks, retain the PySCF implementation. The native path has no minimum AO count.

---

## 1. Grid Partition, Spatial Ordering and Reuse

- **Order before partitioning.** The [native grid builder](grids.md) expands shared radial and angular tables, sorts points by 10-bit-per-axis Hilbert keys and partitions each spatial panel. Up to 16 atoms it evaluates all pairs. For larger systems it evaluates six nearby atoms first and bounds the remaining denominator contributions.
- **Remove negligible weights before evaluating AOs.** On the regular path, compact points with $|w_g|>\min(10^{-20},\epsilon_\mathrm{grid}/N_\mathrm{grid})$ when the selection is nonempty. Pack coordinates as three contiguous arrays per panel. Pad the final panel and count only physical points in the energy and population sums.
- **Reuse native panels.** Read the packed coordinates and 64-point shell labels directly. Cache overlap estimates and the static XC shell-pair mask. Recheck molecular data and cutoffs before reuse. For externally supplied two-dimensional grids, gather current weights while checking coordinates and active membership.

---

## 2. Shell and Orbital-Pair Screening

- **Share distances across shells on an atom.** For each panel find the smallest squared distance $R_{\min}^2$ to that atom. Let $\alpha$ be the smallest primitive exponent of a shell with angular momentum $l$. Estimate its amplitude from the maximum of the radial envelope over $r\ge R_{\min}$,

  $$r_*^2=\max\left(R_{\min}^2,\frac{l}{2\alpha}\right),\qquad
  A=F_l C_\mathrm{eff}\,r_*^l e^{-\alpha r_*^2}.$$

  Start with the largest absolute contraction coefficient. For $\alpha R_{\min}^2\ge2$, tighten it using the relative decay of the other primitives. Use the usual $s,p$ normalization and the addition-theorem factor $F_l=\sqrt{(2l+1)/(4\pi)}$ for spherical $l\ge2$. Cartesian $l\ge2$ retains a unit factor. The estimate ignores angular nodes and is an empirical screen for values and derivatives.
- **Replace products by label sums.** With $N$ logarithmic bins and grid cutoff $\epsilon$, the continuous label is $N-N\log A/\log\epsilon$ for the usual small cutoffs. Drop nonpositive labels and store each surviving label as one plus its integer part, capped at 255, in a byte. Discard a shell if it cannot pair even with the strongest shell. Counting-sort active AOs by descending label while evaluating shells in atom order. For a given row $i$, all eligible partners satisfying $s_i+s_j\ge T$ form a contiguous prefix. This turns a sparse panel into a sequence of short dense contractions.
- **Distinguish density and potential screening.** Write $S_{IJ}=\exp(-\mathrm{get\_overlap\_cond}_{IJ})$ and $D^\max_{IJ}=\max_{\mu\in I,\nu\in J}|D_{\mu\nu}|$. For each spin, mask density blocks using $S_{IJ}D^\max_{IJ}$ once per call. Apply the geometry-only $S_{IJ}$ screen to the final XC matrix. A small density coefficient alone cannot rule out a potential matrix element.
- **Adapt to weak fragments.** Sum shell-pair density maxima by atom and take the minimum $a$ over atoms and spins. For a nominal cutoff $c$, start with $c_D=c\max(c,\min(1,a)^3)$. Tighten further for the kinetic term of ωB97M-V. Lower the panel threshold to accommodate the largest density element. When trimming the ends of packed rows, use individual coefficients with a ten-bin safety margin.
- **Protect low-density regions.** If an atom's bound falls below 1% of the largest in its spin channel, keep the native panels, disable coefficient trimming and tighten the density cutoff to at most $c^2$. For all panels, a negative spin density or kinetic energy density triggers a second contraction with all active panel pairs before functional evaluation.

---

## 3. AO Evaluation and Panel Layout

- **Reuse primitive exponentials.** The [Gaussian kernels](../../csrc/dft/gaussian.cpp) compute $e^{-\alpha r^2}$ once per primitive and point and share it across contractions, angular components and first derivatives. Reduce the exponential argument with a split $\log 2$ and evaluate the residual polynomial with independent FMA chains. For a single primitive and contraction, evaluate the angular factors directly with the exponential. In the general contraction loop, skip a primitive when $\alpha R_{\min}^2>128$.
- **Write directly into panel order.** Evaluate $s,p$ and spherical $d,f,g$ values and derivatives directly. For higher spherical shells and Cartesian shells above $p$, call `libcgto` on two 32-point slices, preserving its 56-point scratch stride. Transform Cartesian results to spherical components where needed.
- **Match layout to the density contraction.** GGA stores separate value and gradient planes with contiguous grid points. Meta-GGA places the four 64-point fields of each AO together, with eight extra doubles between AO records to stagger L1 cache sets. The fifth density component, $\tau$, is computed from the three first derivatives.

---

## 4. Density Contraction and SIMD Blocking

For one spin channel let $\Phi_{\mu g}=\phi_\mu(\mathbf r_g)$ and $T=D\Phi$. Symmetry gives

$$\rho_g=\sum_\mu\Phi_{\mu g}T_{\mu g},\qquad
\nabla\rho_g=2\sum_\mu T_{\mu g}\nabla\Phi_{\mu g},\qquad
\tau_g=\frac12\sum_{k=x,y,z}(\partial_k\Phi_g)^T D(\partial_k\Phi_g).$$

- **Pack a band of consecutive rows in local magnitude order.** Each row has its own surviving partner count. The band shares the largest count, and shorter rows are zero-filled at the boundary. A band is a group of AO rows, independent of the number of points in a panel.
- **Exploit symmetry in GGA.** Pack one off-diagonal block of $D$ and use it for both the direct and reflected products. This supplies both halves of $T$ while gathering each block once. Contract $T$ with the AO values and gradients in a single reduction.
- **Combine all four fields for meta-GGA.** Contract the values and three gradients with the same packed density. Count off-diagonal bands twice and diagonal bands once. Reduce the products directly into $\rho$, $\nabla\rho$ and $\tau$. Pack both UKS spin channels together to reuse the AO loads.
- **Keep six output columns in registers.** The [native contractions](../../csrc/dft/nr_numint.cpp) use $8\times6$ double-precision tiles on AVX2 and $32\times6$ on AVX-512. GGA uses 12 AO rows per band to amortize the reflected product. Meta-GGA fills one tile with six RKS rows or three rows from each UKS spin channel. Both instruction sets use native contractions throughout.

---

## 5. Functional Evaluation, XC Matrix and Parallel Reduction

For each spin, absorb quadrature weights into the energy derivatives $u_g$, $\mathbf q_g$ and $t_g$ with respect to $\rho$, $\nabla\rho$ and $\tau$. The matrix contribution is

$$V_{ij}=\sum_g\left[u_g\phi_i\phi_j+
\mathbf q_g\cdot(\phi_i\nabla\phi_j+\phi_j\nabla\phi_i)
+\tfrac12 t_g\nabla\phi_i\cdot\nabla\phi_j\right]_g.$$

The last term vanishes for GGA. The two gradient terms explain why screening on sampled AO values alone can lose significant contributions.

- **Evaluate the functional while the panel is resident.** Form $\sigma$ from the gradient dot products, including the mixed-spin term for UKS. The [PBE kernel](../../csrc/dft/pbe.cpp) also handles the semilocal part of PBE0 with 75% PBE exchange. The [r²SCAN kernel](../../csrc/dft/r2scan.cpp) evaluates the kinetic term and its derivatives. Both instruction sets and both spin modes are built into `libdft_boost`.
- **Preserve LibXC behavior.** Use local kernels only for recognized, unmodified system functionals. Very low densities, near-total spin polarization and sensitive r²SCAN kinetic-energy limits return the panel to LibXC. Other supported functionals, including B3LYP, ωB97X-V and ωB97M-V, use LibXC. Convert the derivatives with respect to $\sigma$ into Cartesian gradient derivatives and apply the quadrature weights in the same worker.
- **Screen again after computing the weights.** Estimate the size of the weighted value, gradient and kinetic terms over the panel. Skip a zero contribution and tighten the pair threshold for small contributions. Partition the sorted AOs into a dense leading block and a tail that interacts only with prefixes of that block.
- **Combine symmetric contributions before scattering.** GGA combines weighted AO values and gradients into a two-field product. Meta-GGA packs four fields to include the kinetic contribution $\tfrac12 t_g\nabla\phi_i\cdot\nabla\phi_j$. Transpose the leading AOs once per required prefix. Process 48-row bands with up to $8\times6$ matrix tiles on AVX2 or $24\times8$ on AVX-512. Recheck the cutoff at each column tile and scatter only eligible entries of the local lower triangle.
- **Choose the reduction by memory and work.** Dynamically schedule groups of four panels. Use private matrices when they fit within half the requested memory budget and panel work justifies the reduction. Otherwise protect shared output rows with locks. The local AO ordering differs between panels, so a global pair can receive contributions on either side of the diagonal. Sum thread copies, combine both orientations once, apply the shell mask and write a symmetric matrix.

### Incremental XC matrix

Each call recomputes the density, gradients, kinetic energy density when needed, and XC energy from the current density matrix. Let $W$ denote the quadrature-weighted derivatives above. For a fixed AO basis and grid, the matrix contraction $M$ is linear in $W$. The first call builds $V=M(W)$. Subsequent calls use

$$V_n=V_{n-1}+M(W_n-W_{n-1}).$$

The panel screening estimate uses the difference, so small changes can eliminate more AO pairs. The grid holds one private matrix and one set of weighted derivatives. Replacing the grid screening mask or changing the functional, range parameter, spin layout or ISA starts a fresh build. If two generations of history exceed `max_memory`, the driver skips caching and builds the full matrix. A negative density or kinetic energy density triggers a retry of that panel's density contraction when either pair screening or coefficient trimming was active.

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
| Screen ωB97M-V density contributions | A tighter density cutoff was needed for accuracy. Preserve the full-grid UKS test when changing the kinetic-energy screen. |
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
| Accumulate three density columns in registers on 56 points, then iterate active shells directly | Repeated memory-source FMAs cost 11.97%. Forcing register loads only matched BLAS. Changing the shell loop spilled 21 sums to the stack and cost over 15% even with forced inlining. Sorted shell evaluation worked with a different contraction. Inspect generated code for the whole worker. |
| Specialize $s,p$ values and gradients or bypass general contraction for single primitives | The 56-point specializations slowed integration slightly. Fusing single-primitive $s,p$ shells succeeded on 64 points. Adding $d$ to that loop replaced vector exponentials with scalar calls and cost 13.13%. A separate $d$ loop preserved vectorization. Check vector math calls for each shell class. |
| Clamp every Gaussian argument or implement polynomial range reduction using `nearbyint` | Clamping cost 0.75% in the earlier exponential path. Scalar rounding cost 18.88% in the polynomial prototype. For nonnegative arguments, adding one half before truncation avoided scalar rounding. Verify vectorization and accuracy together when changing the polynomial. |
| Cache squared distances for single primitives or consume contracted radial factors after a 32-point callback | Extra loads and callback traffic outweighed the arithmetic saved. The revised implementation evaluated complete 64-point spherical panels through $g$. Benchmark the complete shell loop, including conversion and stores. |
| Eliminate the primitive buffer for singly contracted shells | Both conditional initialization and preclearing led to scalar code and cost 6.5–7%. Separating the loop and declaring disjoint outputs restored SIMD but gave no repeatable gain. Confirm a memory bottleneck before adding another specialization. |
| Force SIMD for detection of negative spin density and kinetic density | The inlined check enlarged the worker and cost 0.58%. An out-of-line version was neutral on repeat. Preserve the retry on negative values even if the check itself is rewritten. |

### Contraction, fusion and symmetry

| Approach tried | What happened and when to reconsider |
|---|---|
| Tune density and matrix bands together or reduce matrix padding with shorter bands | Shortening only the density bands worked better. Matrix widths 24 and 32 increased dispatch overhead, and 64 gave no consistent gain over 48. Sixteen density rows hurt PBE. In later tests six rows cost PBE 2.9%, while one tile across spins saved 1.6% for r²SCAN RKS and 2.0% for UKS on AVX-512. Tune the two operations separately. |
| Reduce each density band immediately, fuse AO times $D$ with GGA reductions, or specialize a sparse meta-GGA tail | Immediate reduction and the hybrid tail were neutral on repeat. Direct GGA fusion helped PBE by 1.30% but slowed the water cluster overall. The current four-field meta-GGA reduction has a different layout. Check scratch traffic and register spills together. |
| Use triangular BLAS, two rectangular products per band, or pack only the lower half of diagonal bands | Diagonal duplication offset savings on small systems. `DSYR2K` and `DGEMMT` saved at most 0.22% in aggregate and regressed on some cases. Triangular density packing was also inconclusive. A single dense core product with separate tail handling worked better. |
| Pack three gradients together for the kinetic density or matrix product | Copying, weighting during packing and sharing an interleaved gradient layout raised r²SCAN time by 2.65%, 5.65% and 6.44%, respectively. Revisit only when AO evaluation writes the desired layout directly. |
| Fuse bra, XC weights and ket entirely in registers | Removing weighted AO storage cost PBE 4.21% because of horizontal reductions and asymmetric tiles. Restricting fusion to weak rows was neutral. Measure register pressure and reduction cost before removing the weighted buffer. |
| Stream weighted bands, branch inside the derivative loop or specialize the full worker by component count | The first streaming variant could form an out-of-bounds pointer. Bounding scratch indices fixed the pointer arithmetic. A branch inside the vector loop cost r²SCAN 9.04%. Moving it outside helped. Duplicating the entire worker gave no consistent gain. |
| Switch short rows to symmetric dot products or direct primitive-pair evaluation | Direct dots cost 6.77% at a broad cutoff and 0.76% at eight partners. Isolating all short rows cost 1.46%. Primitive $s$–$s$ products cost about 1.8% even for single primitives. Revisit if multiple pairs can share exponentials and avoid separate dispatch. |
| Combine both spins in one density product | Interleaving meta-GGA spins cost 0.94% and retained both intermediates. The revised kernel consumed each contiguous spin block immediately. Combining reflected GGA products gave no measurable benefit. Keep the two layouts distinct. |
| Stack four fields into one deep BLAS product, repack the bra or pad the weighted ket | Stacking reduced r²SCAN density time by 6% but raised matrix time by 18%. Padding or splitting the matrix product did not reliably recover the loss. Copying eight-point bra strips cost r²SCAN 3.12%. A transposed prefix worked better. Padding the density AO record helped later, but padding the ket did not. |
| Combine GGA terms in triangular tiles, preload reflected accumulators or span the core–tail boundary | The first AVX2 triangular trial was neutral. Loading the previous result before the reduction delayed short products. The shared native kernel made triangular GGA worthwhile. Weighting the whole tail to eliminate a partial tile still cost PBE 1.33%. |
| Transfer angular factors to one center by reverse horizontal recurrence | The displacement between centers is constant across panels. Transform $D$ once per pair and apply the transpose to accumulated XC moments. Algebra checks passed through $i$ shells. A two-center $g$–$g$ diagnostic took 57 µs per panel versus 25 µs for AO products. This excluded table construction and scatter. A compiled implementation sharing moments across pairs remains untested. |

### SIMD tile selection, scatter and parallel reduction

| Approach tried | What happened and when to reconsider |
|---|---|
| Use a common transposed matrix layout or taller AVX2 tiles | Contiguous tiles saved 1.59% on AVX-512 but cost 14.19% with the plugin forced to AVX2. This favored selecting the layout by instruction set. AVX2 $16\times3$ tiles cost 6.00% from extra reads and padding. Compare each instruction set independently and control the BLAS instruction set in historical comparisons. |
| Transfer tile dimensions between density and XC products or halve the final ket tile | The $16\times12$ AVX-512 density tile exposed cache conflicts. Padding and $32\times6$ density tiles addressed the conflicts. Applying $32\times6$ to the matrix cost 1.41%, still 0.78% with short bra tiles. Half-width ket tiles were neutral on full grids. Count padded products at triangular edges. |
| Unroll both SIMD widths by two or tune the AVX-512 compiler target | Shared unrolling cost 0.27% and target tuning cost 0.56%. The compiler unrolled only some products. Retain AVX2-specific unrolling and inspect both generated loops after compiler changes. |
| Use AVX-512 gather/scatter everywhere or prefetch output rows | Scatter saved 2.77% on one thread but cost 2.72% on eight. Restricting scatter to private outputs avoided the shared writes. Density gathers lost on short rows, and write prefetch reversed sign on repeat. Separate private and locked scatter timings. |
| Pad each row lock or change the dynamic scheduling chunk | Padding was neutral. One panel per chunk helped the small case only, and eight slowed both primary systems. Recheck the four-panel choice when load imbalance or lock contention changes. |
| Always use private XC matrices or reduce directly into the return array | Private matrices helped full-grid PBE RKS by about 11% but cost 17.55% on the sampled workload. The revised selection uses a work estimate and a memory limit. Direct output reduction was neutral on full grids. Include short grids and the per-worker matrix footprint. |
