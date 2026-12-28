# Molecular DFT Grid and Numerical Integration (`nr_rks`, `nr_uks`) Performance Optimizations

The accelerated path builds the electron count, semilocal XC energy and symmetric XC matrix for a real Hermitian RKS density or a pair of UKS densities. It supports spherical and Cartesian GTOs through $l=6$ (i shells), LDAs, GGAs and meta-GGAs that use kinetic energy density without a Laplacian. Exact exchange and nonlocal correlation such as VV10 are separate calculations.

The central optimization is to **process one spatially compact panel at a time**. A worker evaluates the active AOs once, contracts the density, evaluates the functional and builds the panel's contribution to the XC matrix before reusing its scratch space. Both spin channels share AO values and any required derivatives.

The native `integrate` driver also supports separate grid operations. The two
matrix pointers select the work. Grid fields use panel, spin, component and
point order, with 64 points per panel.

| Density matrix | Output matrix | Grid fields |
|---|---|---|
| Supplied | Supplied | Write weighted XC derivatives during fused integration |
| Supplied | Null | Write density and its requested derivatives without calling XC |
| Null | Supplied | Read weighted derivatives and contract them into the matrix |

For matrix-only calls, multiply each component by the quadrature weight
and zero the padded lanes. Gradient components are derivatives with respect
to the Cartesian density gradient. [VV10](vv10.md) uses the separate calls
with a nonlocal evaluation between them. Its density callback also saves AO
bounds while the panel is available.

| Stage | Initial implementation in `3816e49` | Current implementation |
|---|---|---|
| Grid generation | Native Becke partition and Hilbert ordering | Retains both and reuses packed grid data across calls |
| Local sparsity | PySCF labels on 56-point blocks, compact active shells and screened shell pairs | Native 64-point panels, radial estimates, adaptive density screening and pointwise Cauchy-Schwarz matrix screening |
| AO evaluation | Vectorized primitive contraction with PySCF shell iterators | Native Cartesian and real spherical values and gradients over 64 points |
| Density and matrix | Packed submatrices, 24-row density bands, 48-row matrix bands and BLAS `dgemm` | Native AVX2 and AVX-512 kernels with density bands selected by functional and spin |
| Functional | Batched Python `eval_xc_eff` calls between contractions | Panel-local derivative conversion, specialized PBE, PBE0, B3LYP and r²SCAN kernels, and direct LibXC calls |
| Parallel accumulation | Shared XC matrix with row locks | Rectangular spatial-pocket matrices over Hilbert chunks of up to 48 panels with shell-locked `vpairs` flush and sparse finalization |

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
### Atomic density imbalance

For each spin $s$, `screen_density` estimates the density matrix magnitude
on atom $A$ by summing the absolute maxima of its shell-pair blocks,

$$P_{A,s}=\sum_{I\in A}\sum_J D^{\max,s}_{IJ}.$$

The `imbalanced` flag is set if any spin satisfies
$\min_A P_{A,s}<0.01\max_A P_{A,s}$. The comparison is between atoms
within a spin channel. A uniform rescaling of either spin leaves its
relative atomic magnitudes unchanged.

For a nominal cutoff $c$ and $a=\min_{A,s}P_{A,s}$, the usual density
cutoff is $c_D=c\max(c,\min(1,a)^3)$. The panel threshold also accounts
for the largest density element. Trimming the ends of packed rows uses
individual coefficients with a ten-bin safety margin.

On a weak fragment, cancellation can make small coefficients important.
When `imbalanced` is set, the entire call uses $c_D=c^2$, keeps the packed
row tails, disables pointwise Cauchy–Schwarz matrix screening and uses
FP64 for both density and XC matrix contractions. Shell screening remains
active.

VV10 computes the flag from the spin-summed density matrix. Its separate
matrix pass receives the same flag because it has no density matrix from
which to recompute it. The VV10 pair kernel makes its own precision decisions.

---

## 3. AO Evaluation and Panel Layout

- **Reuse primitive exponentials.** The [Gaussian kernels](../../csrc/dft/gaussian.cpp) compute $e^{-\alpha r^2}$ once per primitive and point and share it across contractions, angular components and first derivatives. A single FMA rounds the exponent index and encodes its scale. With $x=\alpha r^2$, form $z=\operatorname{fma}(-x,1/\log 2,b)$ for $b=1.5\times2^{52}+1023$. The binary64 spacing near $b$ is one, so $k=b-z$ is an integer. The low bits of $z$ contain $1023-k$, which gives the exponent field of $2^{-k}$ after a left shift by 52. Cap $x$ at 709 to avoid a negative biased exponent. This saved 0.60% across fresh AVX-512 RKS PBE and r²SCAN samples on penicillin, inosine and bisphenol A. Reduce the exponential argument with a split $\log 2$ and evaluate the residual polynomial with independent FMA chains. For a single primitive and contraction in the explicit harmonic kernels, evaluate the angular factors directly with the exponential. In the general contraction loop, skip a primitive when $\alpha R_{\min}^2>128$.
- **Reuse shell information.** The $s$ and $p$ normalization factors are shared constants in AO evaluation and shell screening. While counting labels, record the active shell indices in a worker-local array. Evaluating only that list avoids a second scan over all shells. This saved 0.33% overall and 0.59% on the water pentamer. The cost is one integer per basis shell per worker.
- **Write directly into panel order.** The native evaluator handles $s,p$ and spherical $d,f,g$ with explicit polynomials. Cartesian shells above $p$ reuse powers of each coordinate across monomials. For spherical $h,i$, a solid-harmonic recurrence produces values and derivatives without forming Cartesian shells. All paths write directly to the requested 64-point layout. This removes the two 32-point calls to PySCF per general shell, their coordinate copies and the subsequent layout conversion.
- **Match layout to the density contraction.** LDA requests only AO values with a zero field stride. Its panel and radial scratch omit derivatives. GGA stores separate value and gradient planes with contiguous grid points. Meta-GGA places the four 64-point fields of each AO together, with eight extra doubles between AO records to stagger L1 cache sets. The fifth density component, $\tau$, is computed from the three first derivatives.

---

## 4. Density Contraction and SIMD Blocking

### 4.1 Density matrix packing and symmetry

For one spin channel let $\Phi_{\mu g}=\phi_\mu(\mathbf r_g)$ and $C=D\Phi$. Symmetry gives

$$\rho_g=\sum_\mu\Phi_{\mu g}C_{\mu g},\qquad
\nabla\rho_g=2\sum_\mu C_{\mu g}\nabla\Phi_{\mu g},\qquad
\tau_g=\frac12\sum_{k=x,y,z}(\partial_k\Phi_g)^T D(\partial_k\Phi_g).$$

A panel contains up to 64 grid points. Its width $n$ counts all AOs in surviving shells. A **band** is a group of output AO rows. Its **partners** are the input AOs summed over in the contraction. [`eval_panel`](../../csrc/dft/nr_numint.cpp) maps panel-local indices to global AO indices in `ao_index`. For each band, `pack_density_band` gathers just the required rows and partner columns of the screened $D$ into contiguous storage. This avoids materializing an entire $n\times n$ submatrix.

| Functional | RKS band width $b$ | UKS band width $b$ per spin | Fields multiplied by $D$ |
|---|---:|---:|---|
| LDA | 6 | 3, spins together | Value |
| GGA | 24 | 24, spins separately | Value |
| Meta-GGA | 6 | 3, spins together | Value and three gradients |

- **Pack adjacent AO rows in descending label order.** Each surviving row has a prefix of eligible partners. Smaller labels can only shorten that prefix. Store the rows of a band with a common stride and fill missing entries with zeros. Skip bands with no surviving coefficients. For GGA, clear their direct output because a later reflected contribution can still update it. Stop the final reduction after the last contributing band. Skipping empty bands saved 0.66% and shortening the GGA reduction saved another 0.42% on their respective samples.
- **Pair scalar indexed loads with contiguous stores.** Forcing SIMD on the unscaled part of each row generated costly gathers on AVX2. Ordinary scalar loads saved 10.43% in the four-thread penicillin and pentamer sample. Unrolling those loads fourfold on AVX-512 saved 1.35% on that instruction set. Combining two loads into a 128-bit store then saved 0.84% on AVX-512 and 0.44% on AVX2. Adjacent GGA rows also share the orbital indices of their common prefix. Pack the remaining coefficients and zeros separately according to each row's own screening limit. Sharing indices saved about 1% for PBE on each instruction set. Let the compiler handle the short half-weight diagonal remainder in meta-GGA. Removing forced vectorization here saved 0.27% on the AVX-512 sample, close to measurement noise.
- **Carry the partner count across bands.** Start the next search at the previous row's upper bound. On AVX-512, find the first row's complete prefix before limiting it to the diagonal band and stop when the prefix is empty. On AVX2, limit the search to the diagonal first and keep a minimum stride of one. Both orders implement the same screen. Reusing the bound saved 0.60% on AVX-512. Changing the search order on AVX2 saved 1.06% on r²SCAN compared with the AVX-512 search order.
- **Contract only AO values for LDA.** Pack the lower off-diagonal blocks of the density matrix and half of each diagonal block into $L$. Since $D=L+L^T$, form $\rho=2\phi^T L\phi$ by doubling the accumulated density once per panel. A tile handles six RKS rows or three rows from each UKS spin channel.
- **Exploit symmetry in GGA.** Pack one off-diagonal block of $D$ and use it for both the direct and reflected products. Each 24-row band comprises four six-column tiles. For each tile, its strongest AO bounds the depth of the whole product. Apply the same rule in the reflected direction. This removes multiplications by padding and leaves the screening thresholds unchanged. Shortening the direct and reflected products saved 0.62% and 0.78%, respectively. Both ISAs add reflected products to the previous FP64 sums after contraction, widening FP32 products first. Keep the value and three gradient sums in registers across all contributing AOs, then double the gradients once. The register reduction saved 1.30% on AVX-512 and moving the scaling saved 0.32%.
- **Combine all four fields for meta-GGA.** Contract values and gradients with the same packed density. Halve the full diagonal band when packing and keep off-diagonal bands at full weight. Accumulate all five outputs in SIMD registers within a band. Double $\rho$ and $\nabla\rho$ once per panel. For $\tau$, the factor of two cancels the kinetic density's factor of one half. Moving the scaling out of the loop saved 1.39% on the AVX-512 r²SCAN sample. Register accumulation saved another 0.71%. Each product combines six RKS rows or three rows from each UKS spin channel.
- **Keep six output columns in registers.** The [native density contractions](../../csrc/dft/nr_numint.cpp) use $8\times6$ double-precision tiles on AVX2 and $32\times6$ on AVX-512. Zero-pad the final tile to the same width. The fixed width removed a variable column loop and saved 0.99% for meta-GGA. Bypassing padding calculations for full bands saved 0.39% overall. Both instruction sets share the inlined contraction. Inlining a single density tile saved 0.36% and unrolling its depth loop twice on AVX-512 saved another 0.70% across 12 samples.

### 4.2 Mixed-precision density evaluation

[`eval_panel_density`](../../csrc/dft/nr_numint.cpp) selects precision for the product of the packed density matrix and the AO fields. It widens FP32 partial sums before combining them with FP64 results. The final reductions for $\rho$, $\nabla\rho$ and $\tau$, functional evaluation and quadrature sums all use FP64.

**Share the FP32 AO copy.** Convert shell results immediately after evaluation on panels wide enough for a mixed product. Store 64 values per AO for LDA and GGA. Meta-GGA stores 256 values and gradients plus 16 floats of padding to shift the next AO by an extra cache line. Both spins and the matrix step read this copy. The density band and transposed matrix bra reuse a separate scratch region, so neither overwrites the AO copy.

#### Cached AO norms

For each active AO, let $a_i$ be the maximum absolute value over the panel's 64 points and all required fields. LDA uses $\phi_i$ alone. GGA and meta-GGA include all three derivatives, even though GGA multiplies only the values by $D$.

[`Grids.build`](../../pyscf_boost/dft/gen_grid.py) reserves `_ao_norms`. On first use, `panel_norms` records two FP32 values per group of three consecutive AOs. The first stores $\sum a_i^2$ within the group and the second stores the sum from that group through the last active AO. Three divides every band width in section 4.1, so a band never shares a group with the next band. The cache costs eight bytes per group plus one eight-byte header per panel.

The header stores the active AO count and whether the estimate used one or four fields. Changing the field count invalidates the panel record. If only the active prefix changes, refresh newly exposed or partial groups and rebuild the suffix sums. Resetting the grid discards the cache. Each integration call recomputes the screened density matrix row norms since $D$ changes between iterations.

#### Statistical rounding-error model

For output band $I$ and a candidate FP32 suffix starting at partner $s$, define

$$A_I^2=\sum_{i\in I}a_i^2,\qquad
D_I^2=\max_{i\in I,\,\text{spin}}\sum_j |D_{ij}|^2,\qquad
S^2(s)=\sum_{j=s}^{n-1}a_j^2.$$

Here $n$ counts all active AOs in the panel. The cached suffix includes partners beyond the screened contraction length $k$ when $k<n$. This overestimates their contribution but avoids another scan. Cauchy–Schwarz bounds a row's suffix product by $D_I S(s)$. Including the outer AO factor, the model estimates the band's RMS rounding error as $\sigma_I=\epsilon_{32} A_I D_I S(s)$, with FP32 unit roundoff $\epsilon_{32}=2^{-24}$.

Let $m=\lceil n/b\rceil$ for band width $b$, $P$ be the total panel count and $W_p^2=\sum_{g\in p}w_g^2$ for quadrature weights $w_g$. Assuming independent zero-mean errors across bands and points, a common per-band variance limit $\sigma^2$ gives pointwise variance at most $m\sigma^2$ in this model. The panel contributes up to $m\sigma^2 W_p^2$ to electron-count variance. Require the first estimate to fit $T^2$ and the second to fit $T^2/P$, with the fixed absolute RMS target $T=10^{-10}$, independent of the screening cutoffs. Combining the tests gives

$$A_I^2 D_I^2 S^2(s) \le
\frac{(T/\epsilon_{32})^2}{m\max(1,P W_p^2)}.$$

The floor of one preserves the pointwise target when grid weights are small. The panel count enters only through the integrated electron-count constraint. These are statistical targets. Correlated errors and amplification by XC derivatives can produce larger deviations. Section 5.3 estimates matrix contraction error separately.

#### Choosing the FP64 prefix and FP32 suffix

`split_depth` first tests $s=0$. If the whole band qualifies, gather its coefficients directly into FP32. Otherwise GGA keeps the entire band in FP64 because direct and reflected products share the same packed block. LDA and meta-GGA binary-search the decreasing suffix sums for the earliest eligible split in steps of six partners, or two cached groups.

For example, a band with 120 surviving partners and a split at 72 uses two products.

```text
Partner index      0                    72                120
                   |---- FP64 prefix ----|-- FP32 suffix --|
Partial result        FP64 sum       +      widened FP32 sum
```

For a mixed band, `pack_density_band` gathers the coefficients in FP64. Only the suffix is copied into compact FP32 storage. After coefficient trimming, a suffix shorter than the minimum below reverts to FP64 to avoid a second kernel call. The minimum does not apply to a wholly FP32 band.

| Density precision selection | AVX2 | AVX-512 |
|---|---:|---:|
| Minimum active AOs for RKS or either GGA spin | 64 | 128 |
| Minimum active AOs for paired UKS LDA or meta-GGA | 32 | 64 |
| Minimum partner count in a mixed FP32 suffix | 16 | 32 |

#### Accuracy safeguards

- For meta-GGA, keep the band in FP64 if any partial $\rho$ or $\tau$ in either participating spin is below $10^{-5}$. This empirical check uses $\rho$ before doubling, so the first band always runs in FP64.
- The atomic imbalance check in section 2 disables mixed precision for both density and matrix contractions for the entire call.

---

## 5. Functional Evaluation, XC Matrix and Parallel Reduction

### 5.1 Functional evaluation

For each spin, absorb quadrature weights into the energy derivatives $u_g$, $\mathbf q_g$ and $t_g$ with respect to $\rho$, $\nabla\rho$ and $\tau$. The matrix contribution is

$$V_{ij}=\sum_g\left[u_g\phi_i\phi_j+
\mathbf q_g\cdot(\phi_i\nabla\phi_j+\phi_j\nabla\phi_i)
+\tfrac12 t_g\nabla\phi_i\cdot\nabla\phi_j\right]_g.$$

For LDA only the first term contributes. LibXC receives the density for each spin and the matrix kernel contracts $\phi_i$ with $u_g\phi_j$ over 64 points. The incremental cache stores one weighted derivative per point and spin. The last term vanishes for GGA. The two gradient terms explain why screening on sampled AO values alone can lose significant contributions.

- **Evaluate the functional while the panel is resident.** Form $\sigma$ from the gradient dot products, including the mixed-spin term for UKS. The short names `pbe`, `pbe0`, `b3lyp` and `r2scan` select native kernels case-insensitively. The [PBE kernel](../../csrc/dft/pbe.cpp) uses full PBE correlation and 100% or 75% PBE exchange for PBE or PBE0, respectively. The [B3LYP kernel](../../csrc/dft/b3lyp.cpp) combines 80% Slater exchange, 72% of the B88 gradient correction, 19% VWN-RPA and 81% LYP correlation. The SCF driver adds exact exchange for both hybrids. The [r²SCAN kernel](../../csrc/dft/r2scan.cpp) evaluates the kinetic term and its derivatives. Both instruction sets and both spin modes are built into `libdft_boost`.
- **Preserve LibXC behavior.** Use local kernels only for recognized, unmodified system functionals. Very low densities, near-total spin polarization and sensitive r²SCAN kinetic-energy limits return the panel to LibXC. Other supported functionals, including explicit comma-separated expressions, ωB97X-V and ωB97M-V, use LibXC. Convert the derivatives with respect to $\sigma$ into Cartesian gradient derivatives and apply the quadrature weights in the same worker.

### 5.2 Cauchy–Schwarz screening

Screening decides which AO pairs to skip. Precision selection in section 5.3 applies only to surviving products. Both use the current weighted derivatives, or their differences on an incremental call.

[`eval_panel_matrix` and `eval_panel_matrix_uks`](../../csrc/dft/nr_numint.cpp) first compute the magnitude

$$M=\sum_g\left(|u_g|+2\|\mathbf q_g\|_1+\tfrac32|t_g|\right),$$

with absent terms zero. An empty update needs no contraction. For $0<M<1$, tighten the radial pair threshold. Let $b$ count the remaining bra AOs whose radial label paired with itself meets that threshold. This width can be smaller than the panel's active AO count.

The pointwise Cauchy–Schwarz pass costs an additional norm calculation and sort. Run it when $b$ exceeds the floor and either $b$ exceeds the functional threshold or $M<10^{-2}$. Paired UKS uses the larger bra width and smaller magnitude across spins. The imbalance safeguard disables this pass. Without these scores, all surviving matrix tiles use FP64.

| ISA | Width floor | LDA and meta-GGA threshold | GGA threshold |
|---|---:|---:|---:|
| AVX2 | 16 | 48 | 80 |
| AVX-512 | 48 | 72 | 120 |

GGA has a higher threshold because it also writes the weighted field `h_all`. Radial labels estimate the unweighted AO envelope over the panel. The pointwise pass accounts for AO and derivative magnitudes that peak at different points. It estimates a separable bound $|V_{ij}^{(p)}|\le S_i S_j$ using the following scores.

$$S_r^2=\begin{cases}
\sum_g |u_g|\,\phi_{rg}^2, & \text{LDA},\\
\sum_g\bigl(w_{2,g}\phi_{rg}^2+h_{rg}^2/w_{2,g}\bigr), & \text{GGA},\\
\sum_g\bigl[(|u_g|+|\mathbf q_g|)\phi_{rg}^2+(\tfrac12|t_g|+|\mathbf q_g|)|\nabla\phi_{rg}|^2\bigr], & \text{meta-GGA},
\end{cases}$$

where $h_{rg}=\tfrac12 u_g\phi_{rg}+\mathbf q_g\cdot\nabla\phi_{rg}$ and $w_{2,g}=|\tfrac12 u_g|+|\mathbf q_g|$. When $w_{2,g}=0$, the corresponding quotient contributes zero. GGA fuses this norm pass with a single-pass `h_all` evaluation reused by bra transposition and ket packing. Meta-GGA avoids evaluating weighted ket fields during screening. Convert $4.5\,S_r^2$ to a byte label via IEEE-754 exponent extraction and the concave upper bound $\ln(1+m)\le m-(1-\ln 2)m^2$, clamp it to the magnitude-adjusted radial label so no previously screened orbital or bra column is restored, and counting-sort surviving orbitals in $O(n)$ time. The $4.5\times$ pair safety margin keeps coherent multi-panel tail error below $2\times10^{-11}$ on the tested 50,000-panel grids while skipping 13–39% of panel matrix products and scatters (saving 2.4% on AVX-512 and 4.7% on AVX2 across six-system samples).

**Use FP32 for meta-GGA screening on the shared AO copy.** Calculate the coefficients from FP64 weighted derivatives and accumulate the screening scores in FP32 when the sum of absolute weighted derivative magnitudes is at least $10^{-8}$ in each active spin. Retain FP64 for smaller updates. GGA computes the weighted field and its screening score in FP64. The statistical tile criterion remains the same in all cases.

### 5.3 Mixed-precision XC matrix construction

#### Statistical rounding-error model

The matrix kernel contracts over points and fields. Each entry is a dot product of length $d$ in each contributing panel.

| Functional | Bra fields | Weighted ket fields | $d$ |
|---|---|---|---:|
| LDA | $\phi_i$ | $u\phi_j$ | 64 |
| GGA | $(\phi_i,h_i)$ | $(h_j,\phi_j)$ | 128 |
| Meta-GGA | $(\phi_i,\nabla\phi_i)$ | $(u\phi_j+\mathbf q\cdot\nabla\phi_j,\ \mathbf q\phi_j+\tfrac12 t\nabla\phi_j)$ | 256 |

Model the rounding scale per term as $\epsilon_{32}S_i S_j$. Assuming independent errors over $d$ terms and $P$ panels gives an RMS estimate proportional to $\sqrt{Pd}$. Use FP32 only when the whole tile meets

$$\epsilon_{32}^2 P d\,S_i^2 S_j^2\le T^2,\qquad
\epsilon_{32}=2^{-24},\quad T=10^{-10}.$$

The weighted scores already include quadrature weights. The density criterion in section 4.2 uses unweighted AO maxima and therefore handles weights separately. The matrix test covers rounding in this contraction only. Across 48 PBE and r²SCAN calls on AVX2 and AVX-512, the largest matrix difference from native FP64 was $1.44\times10^{-11}$.

#### Precision boundary and packing

[`MatrixPrecision::plan`](../../csrc/dft/nr_numint.cpp) processes one strip of ket columns at a time. Radial capping can put different scores in the same bin. Store the largest squared score in each bin or any weaker bin, taking the larger score across spins for paired UKS. With AOs sorted by descending bin, the leading bra and ket bounds cover the whole tile.

For a strip with $k$ active bra rows, start with the previous split and move it left one logical tile at a time while the next tile qualifies. Later ket strips have no larger bound, so the boundary never needs to move right. Rows before the split use FP64 and the remaining active rows use FP32.

`pack_bra` transposes only the largest prefix needed in each precision. These prefixes can overlap because the same bra may use different precisions with different kets. On a mixed panel, skip the FP32 transpose if its rows would be used fewer than twice on average. A wholly FP32 panel requires only one transpose. Pack wholly weak ket strips directly in FP32 and convert mixed strips once from FP64. Widen FP32 products before scattering into the FP64 matrix.

#### SIMD tile fusion

The logical tile determines precision. [`matrix_product`](../../csrc/dft/nr_numint.cpp) fuses adjacent FP32 tiles along the bra dimension only after choosing the split. The dimensions below count bra rows by ket columns.

| ISA | Logical tile and FP64 kernel | Paired FP32 kernel |
|---|---:|---:|
| AVX2 | 8 × 6 | 16 × 6 |
| AVX-512 | 16 × 8 | 32 × 8 |

Two FP64 vectors cover one logical tile per column. In FP32, one vector covers the same rows. `contract_tile` loads one vector from each of two adjacent packed blocks and reuses each ket broadcast for both. No repacking is needed. A remaining unpaired tile uses one vector.

For example, an AVX-512 strip with 112 active rows and a split at 48 runs three 16 × 8 FP64 products followed by two 32 × 8 FP32 products. The split can still fall on a 16-row boundary. Fusion preserves each dot product's summation order.

On one pinned thread, AVX2 fusion saved 3.09% on PBE and 4.30% on r²SCAN with identical outputs. Switching AVX-512 from 24 × 8 with 48 × 8 fusion to 16 × 8 with 32 × 8 fusion saved 1.16% and 1.07% respectively. Finer precision selection changed results by at most 9.75e−12. The sample used fresh and incremental RKS and UKS calls on water pentamer with def2-TZVP and cc-pVTZ and penicillin V with def2-SVP.

- **Combine symmetric contributions and share spin-independent UKS bras.** GGA combines weighted AO values and gradients into a two-field product. Meta-GGA packs four fields to include the kinetic contribution $\tfrac12 t_g\nabla\phi_i\cdot\nabla\phi_j$. Transpose the leading AOs once per required prefix. Process one padded ket tile at a time. For UKS with spin-independent bras (LDA and meta-GGA), weight both spin channels in one AO pass and pack half a ket tile from each spin against the shared transposed bra, saving 2.07% on AVX-512 r²SCAN UKS (3.26% on taxol). The first ket row bounds the tile. Check each row's own limit before scattering into the local lower triangle.
- **Size the weighted band from the tile width.** Two complete tiles per band saved 0.50% against 48 rows in full matrix builds. Moving to one tile and deleting the redundant column loop and bound calculation saved a further 0.62% across seven AVX-512 full builds and 3.93% on four AVX2 pentamer builds. Keep the band a multiple of the output width. A fixed 12-row trial could overrun its buffer when the AVX-512 kernel wrote two eight-column tiles. The test suite caught this before timing.
- **Finish the GGA tile at the dense boundary.** When Cauchy-Schwarz permutation is inactive, round the cached ket prefix up to a whole tile, bounded by the number of active AOs. This avoids padding the same panel at both the dense boundary and the end of the active list. All partners in the leading square are eligible. Only shrink the column limit in the tail, starting from the previous row's limit.

### 5.4 Incremental XC matrix

Each call recomputes the density, gradients, kinetic energy density when needed, and XC energy from the current density matrix. Let $W$ denote the quadrature-weighted derivatives above. For a fixed AO basis and grid, the matrix contraction $M$ is linear in $W$. The first call builds $V=M(W)$. Subsequent calls use

$$V_n=V_{n-1}+M(W_n-W_{n-1}).$$

The panel screening estimate uses the difference, so small changes can eliminate more AO pairs. Each `NumInt` instance holds one private lower-triangle `vpairs` matrix cache (`cache_v`) and one set of weighted derivatives (`prev_wv`), both updated in place on subsequent calls to avoid per-step full-grid allocations and page faults. Replacing the grid screening mask or changing the functional, integration cutoff, or spin layout starts a fresh build. Tests that switch ISA use a fresh grid for each implementation. The driver accepts `max_memory` for Python API compatibility.

On the last pair of density matrices from a penicillin V/def2-SVP PBE trajectory, four-thread AVX-512 RKS integration took **413 vs 573 ms** for PBE and **654 vs 911 ms** for r²SCAN (incremental vs fresh). These are medians of four alternating pairs on the same prebuilt native (99, 590) grid with 1,258,867 points and single-threaded BLAS. The maximum matrix differences from fresh builds were $1.18\times10^{-11}$ or less.

A separate single-thread check replayed 36 densities on 28,672 sampled points with PBE and r²SCAN, using RKS and a 60/40 UKS split. Matrix differences from fresh native builds stayed below $1.02\times10^{-12}$. The early r²SCAN RKS step 3 differed from unpatched PySCF by $4.33\times10^{-10}$ even with a fresh matrix. Incremental updates changed that result by less than $3.5\times10^{-13}$.

### 5.5 Parallel accumulation

- **Share column indices across pocket rows.** Compute each row's eligible prefix and update the common part of four rows on AVX-512 or six on AVX2. Each scalar column index then serves all those rows. Finish the unequal tails separately. This reduced fresh RKS time by 3.75% and 5.71% respectively against single-row scatter on 640 panels per molecule of penicillin V and inosine, PBE and r²SCAN.
- **Accumulate into rectangular Hilbert-pocket matrices.** Each worker groups up to 48 consecutive panels in Hilbert order and accumulates each spin in a rectangular buffer `pocket_rows × pocket_cols` ordered by descending chunk shell max-bin `pbins`. Rows include shells with `pbins + max_pbin >= vbins`, while columns require `2 * pbins >= vbins`. Snap the active row and column span (`zeroed_rows`, `active_cols`) to exact shell boundaries so rows are zeroed lazily, in-place symmetrization touches only the active `[0, active_cols)²` core square, and only active `vpairs`-admissible lower-triangle shell blocks are flushed into the output under per-shell locks (skipping all tail×tail shell pairs). Replacing per-thread dense `nao × nao` buffers and random global AO scatter saved 10.7% on eight-thread AVX-512 samples (up to 29.7% on 47 waters and 17.6% on taxol), and lazy shell-aligned span tracking saved a further 10.3% on full-grid taxol incremental updates.
- **Balance setup cost against available parallelism.** OpenMP schedules one chunk at a time. Use `clamp(n_panels / (4 * threads), 1, 48)` to leave at least four chunks per worker when possible. Raising the cap from 16 to 48 reduces buffer setup and shell locking. On eight AVX-512 threads, it reduced integration time by 1.5% on average across 31 fresh and incremental PBE and r²SCAN calls on full (99, 590) grids. The largest XC matrix difference from the 16-panel version was $5.33\times10^{-15}$. Screening and precision decisions still use individual 64-point panels.
- **Update history and finalize `vpairs` blocks in place.** Clear only `vpairs`-eligible lower-triangle blocks before chunk integration, update `prev_wv` in place during incremental calls, and parallelize `cache_v` accumulation, upper-triangle mirroring and ineligible-block zeroing by shell row in `finish_v`. Avoiding full-grid `next_wv` page faults and single-threaded matrix copies saved 1.76% across eight-thread AVX-512 incremental updates (up to 5.53% on 47 waters).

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
| Apply pointwise Cauchy-Schwarz matrix screening without a multi-panel safety factor | Sampled 128- and 4,500-panel checks stayed below $2.1\times10^{-11}$, but summing discarded tail pairs across all 50,551 full-grid panels of taxol/def2-TZVP PBE reached $1.03\times10^{-10}$. Scaling $S_r^2$ by $4.5$ before log-binning (and capping at the magnitude-adjusted `ao_bins` limit) reduced the worst full-grid error across all 96 cases to $1.99\times10^{-11}$. Always verify screening changes on full grids of large molecules. |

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
| Gather a per-chunk spatial-pocket density submatrix `D_pocket` | Unlike writable thread-private XC buffers, read-only `dms` has a single shared copy that already fits in L3 on medium molecules. Copying both triangles of `D_pocket` every 16 panels evicted `V_pocket` and AO buffers from L2 and added 10.65% on AVX-512. Revisit only for systems whose masked density matrix far exceeds L3 capacity. |
| Retain `thread_local` OpenMP worker scratch vectors across calls | Dynamic `-fPIC` TLS lookups and keeping page-aligned buffers sized for large molecules caused L1d cache-set aliasing on 256-bit loads and stores, adding 4.60% on AVX2 (−0.45% on AVX-512). Keep worker scratch local to each integration call. |
| Scan only pocket-active shells in `eval_panel` or trim interior zeros in `pack_density_band` | Indirect `shell_bins[cshells[k]]` indexing was 0.36% slower than scanning `nbas` bytes sequentially. Screen-surviving density bands had `< 0.6%` interior zero columns, and specializing `pack_density_band` for dual-spin or exact-zero trimming inhibited GCC inlining into `eval_panel_density` (+0.38% on AVX-512, slowing PBE by +0.73% to +1.85%). Keep the sequential scan and compact inlined packer. |

### AO evaluation and compiler behavior

| Approach tried | What happened and when to reconsider |
|---|---|
| Limit AO evaluation to 256-bit vectors on the AVX-512 path | Warm integration slowed by 10.79% overall, including 13.27% for PBE. Keep the wider vector preference on this processor. |
| Add a floating-point bias after rounding the Gaussian exponent, or use an explicit SIMD minimum for the radial screen | Separate rounding and biasing produced the same scale for all 1,024 exponents but added 1.19% on AVX-512. Combining both in one FMA removed the extra conversion. The explicit minimum added 1.30% for PBE. |
| Increase the gap between meta-GGA AO records to two cache lines | After repeating a run affected by other CPU work the change was +0.04%. Keep one cache line. |
| Find the minimum squared distance during per-atom coordinate setup | This saved reductions across contracted shells but required a minimum even on atoms with only single primitives. AVX-512 samples disagreed and 47 waters cost 1.40% more. AVX2 was flat. |
| Accumulate three density columns in registers on 56 points, then iterate active shells directly | Repeated memory-source FMAs cost 11.97%. Forcing register loads only matched BLAS. Changing the shell loop spilled 21 sums to the stack and cost over 15% even with forced inlining. Sorted shell evaluation worked with a different contraction. Inspect generated code for the whole worker. |
| Specialize $s,p$ values and gradients or bypass general contraction for single primitives | The 56-point specializations slowed integration slightly. Fusing single-primitive $s,p$ shells succeeded on 64 points. Adding $d$ to that loop replaced vector exponentials with scalar calls and cost 13.13%. A separate $d$ loop preserved vectorization. Check vector math calls for each shell class. |
| Clamp every Gaussian argument or implement polynomial range reduction using `nearbyint` | Clamping cost 0.75% in the earlier exponential path. Scalar rounding cost 18.88% in the polynomial prototype. For nonnegative arguments, adding one half before truncation avoided scalar rounding. Verify vectorization and accuracy together when changing the polynomial. |
| Cache squared distances for single primitives or consume contracted radial factors after a 32-point callback | Extra loads and callback traffic outweighed the arithmetic saved. The revised implementation evaluated complete 64-point spherical panels through $g$. Benchmark the complete shell loop, including conversion and stores. |
| Eliminate the primitive buffer for singly contracted shells | Both conditional initialization and preclearing led to scalar code and cost 6.5–7%. Separating the loop and declaring disjoint outputs restored SIMD but gave no repeatable gain. Confirm a memory bottleneck before adding another specialization. |
| Force SIMD in the earlier negative-density reduction | The inlined check enlarged the worker and cost 0.58%. An out-of-line version was neutral on repeat. The density contraction now assumes nonnegative density and kinetic energy density and skips the check entirely. |

### Contraction, fusion and symmetry

| Approach tried | What happened and when to reconsider |
|---|---|
| Project active AOs onto occupied orbitals when the active AO count reaches three times the occupied count | This bypassed AO-pair screening and required a second density algorithm. On bisphenol A/def2-TZVP with eight AVX-512 threads it saved 0.18 s for a fresh PBE RKS build and 0.24 s for r²SCAN. No penicillin V/def2-SVP panels qualified. We kept a single screened density-matrix path. |
| Store the new derivative history and subtract the previous one in one pass | The combined loop was neutral at four threads and 0.60% slower at one thread. Separate the copy from the subtraction. |
| Carry the preceding scatter bound into the next matrix tile in isolation | Savings of 0.19% on penicillin and the pentamer disappeared when 47 waters cost 1.10% more. The current implementation also skips all searches inside the leading square and completes the boundary tile. |
| Tune density and matrix bands together or reduce matrix padding with shorter bands | Shortening only the density bands worked better. Matrix widths 24 and 32 increased dispatch overhead, and 64 gave no consistent gain over 48. Sixteen density rows hurt PBE. In later tests six rows cost PBE 2.9%, while one tile across spins saved 1.6% for r²SCAN RKS and 2.0% for UKS on AVX-512. Tune the two operations separately. |
| Reduce each density band immediately, fuse AO times $D$ with GGA reductions, or specialize a sparse meta-GGA tail | Immediate reduction and the hybrid tail were neutral on repeat. Direct GGA fusion helped PBE by 1.30% but slowed the water cluster overall. The current four-field meta-GGA reduction has a different layout. Check scratch traffic and register spills together. |
| Use triangular BLAS, two rectangular products per band, or pack only the lower half of diagonal bands | Diagonal duplication offset savings on small systems. `DSYR2K` and `DGEMMT` saved at most 0.22% in aggregate and regressed on some cases. Triangular density packing was also inconclusive. A single dense core product with separate tail handling worked better. |
| Pack three gradients together for the kinetic density or matrix product | Copying, weighting during packing and sharing an interleaved gradient layout raised r²SCAN time by 2.65%, 5.65% and 6.44%, respectively. Revisit only when AO evaluation writes the desired layout directly. |
| Fuse bra, XC weights and ket entirely in registers | Removing weighted AO storage cost PBE 4.21% because of horizontal reductions and asymmetric tiles. Restricting fusion to weak rows was neutral. Measure register pressure and reduction cost before removing the weighted buffer. |
| Stream weighted bands, branch inside the derivative loop or specialize the full worker by component count | The first streaming variant could form an out-of-bounds pointer. Bounding scratch indices fixed the pointer arithmetic. A branch inside the vector loop cost r²SCAN 9.04%. Moving it outside helped. Duplicating the entire worker gave no consistent gain. |
| Switch short rows to symmetric dot products or direct primitive-pair evaluation | Direct dots cost 6.77% at a broad cutoff and 0.76% at eight partners. Isolating all short rows cost 1.46%. Primitive $s$–$s$ products cost about 1.8% even for single primitives. Revisit if multiple pairs can share exponentials and avoid separate dispatch. |
| Combine both spins in one density product | Interleaving meta-GGA spins cost 0.94% and retained both intermediates. The revised kernel consumed each contiguous spin block immediately. Combining reflected GGA products gave no measurable benefit; fusing GGA UKS density contraction with 4-stream packing doubled scratch footprint and slowed PBE UKS by +2.05% to +5.93% (+0.55% overall on AVX-512). Keep the two layouts distinct. |
| Stack four fields into one deep BLAS product, repack the bra or pad the weighted ket | Stacking reduced r²SCAN density time by 6% but raised matrix time by 18%. Padding or splitting the matrix product did not reliably recover the loss. Copying eight-point bra strips cost r²SCAN 3.12%. A transposed prefix worked better. Padding the density AO record helped later, but padding the ket did not. |
| Combine GGA terms in triangular tiles, preload reflected accumulators or span the core–tail boundary | The first AVX2 triangular trial was neutral. Loading the previous result before the reduction delayed short products in the earlier kernel. With tiled PBE, preloading reduced runtime by 0.78% on AVX2 and 0.07% on AVX-512. These gains were too small to justify a separate AVX2 FP64 accumulation path. The shared native kernel made triangular GGA worthwhile. Weighting the whole tail to eliminate a partial tile still cost PBE 1.33%. |
| Transfer angular factors to one center by reverse horizontal recurrence | The displacement between centers is constant across panels. Transform $D$ once per pair and apply the transpose to accumulated XC moments. Algebra checks passed through $i$ shells. A two-center $g$–$g$ diagnostic took 57 µs per panel versus 25 µs for AO products. This excluded table construction and scatter. A compiled implementation sharing moments across pairs remains untested. |

### Reducing mixed-precision packing costs

These experiments used the mixed-precision kernels in `4ebdfd2` as the baseline. One pinned thread ran a warmup, the baseline and each candidate once on identical inputs. Each build used a fresh call after the first Fock diagonalization and an incremental update. The sample included the water pentamer with def2-TZVP and penicillin V with def2-SVP, RKS and 60/40 UKS, PBE and r²SCAN. Times are geometric mean changes in end-to-end integration time. Negative values are faster. Treat small differences as directional given the single timing pair.

The initial screen took 48 evenly spaced groups of 16 consecutive panels from each pruned (99, 590) grid. The panel count enters the precision estimate, so the full grids give a better measure of the benefit. Each row compares with the same baseline, including rows that combine changes.

| Prototype on 768 panels | AVX-512 | AVX2 |
|---|---:|---:|
| Limit the FP64 bra transpose to partners that can require it and transpose directly into FP32 as well | −0.89% | +1.66% |
| Prepare fully eligible weighted kets directly in FP32 | −1.90% | −1.78% |
| Keep FP64 weighting and narrow at the store into the ket buffer | −1.92% | −1.72% |
| Combine direct FP32 ket preparation with the shorter FP64 transpose | −2.90% | −2.37% |
| Eagerly convert AOs for reuse by density and direct FP32 ket preparation | +1.06% | −1.68% |
| Pack eligible density bands directly in FP32 and reduce meta-GGA fields in FP32 before adding to FP64 sums | +0.08% | −0.01% |
| Keep the weak GGA suffix in FP32 through reflected updates and final reduction (PBE) | +4.89% | +4.31% |
| Split GGA partner sums at six-AO boundaries with at least 32 weak partners (PBE) | +0.44% | −1.02% |
| Combine the GGA split with eager AO reuse and direct ket preparation (PBE) | −0.05% | −2.87% |
| Use cached AO maxima and the sum of absolute XC weights on panels without pointwise screening | −0.43% | −0.86% |
| Also scan AOs on those panels when cached maxima are unavailable | +0.49% | −0.73% |
| Keep fully weak matrix blocks in FP32 until scatter | +0.04% | +0.90% |

One AVX2 transpose sample ran 46% slower than its baseline. This dominates the standalone mean. The GGA split required separate direct and reflected updates, and the benefit depended on the ISA. Delaying matrix widening added about 19 KB of executable code with no consistent gain.

On full grids, a ket strip qualified for direct preparation when its strongest row paired with the strongest bra met the existing error estimate. This skips the FP64 temporary and its subsequent conversion. PBE packed the already computed weighted field and AO values directly. r²SCAN also evaluated the weighting products in FP32. XC functional evaluation stayed unchanged.

| Full grids, both molecules | PBE | r²SCAN | Fresh | Incremental | Overall |
|---|---:|---:|---:|---:|---:|
| AVX-512 | −1.62% | −2.50% | −1.33% | −2.79% | −2.06% |
| AVX2 | −1.13% | −2.30% | −1.41% | −2.03% | −1.72% |

PBE matched the mixed baseline exactly. The largest change in any r²SCAN output was $7.8\times10^{-13}$. Against native FP64, maximum absolute errors were $2.12\times10^{-11}$ in electron count, $1.45\times10^{-11}$ in XC energy and $1.34\times10^{-11}$ in matrix elements. The maximum across all three outputs against unpatched PySCF was $1.79\times10^{-11}$.

On the full pentamer grid, keeping FP64 weighting and converting at the store saved 1.80% on AVX-512 and 1.92% on AVX2 with identical outputs. Combining FP32 weighting and a shorter FP64 transpose saved 1.79% and 2.38%, respectively. The simpler store accounts for most of the observed benefit. See [section 5.3](#53-mixed-precision-xc-matrix-construction) for the retained packing and precision rules.

### SIMD tile selection, scatter and parallel reduction

| Approach tried | What happened and when to reconsider |
|---|---|
| Group two 16 × 6 products in a 32 × 6 logical block | On 768-panel samples of def2-TZVP water pentamer and def2-SVP penicillin V, AVX2 changed by −0.07% with eight-row precision decisions and +0.41% with 32-row decisions. On AVX-512 two 16 × 6 products cost 3.11% against the previous 24 × 8 baseline. Fusing the FP32 pair cut the penalty to 0.85%. |
| Use a 32 × 6 AVX-512 register tile with 64 × 6 FP32 fusion and shorter tails | Against 16 × 8 on full grids, PBE changed by +1.62% and r²SCAN by -0.65%. The gain on r²SCAN UKS alone did not justify separate kernels. |
| Stage two or four ket tiles, or split the dot product | On the same panel samples, larger blocks cost 1.36–1.89% on AVX-512 and 1.90–2.20% on AVX2. The prototype with 64- or 128-term depth blocks and FP64 partial-sum updates cost 9.62–17.38% and 2.56–4.54% respectively. |
| Change tile shapes or remove the AVX2 depth unroll | AVX-512 $24\times8$ tiles with a $16\times8$ remainder added 0.75%. AVX2 $8\times4$ tiles added 2.62%. Letting the compiler choose the depth unroll on AVX2 shrank the kernel but cost 0.96%. |
| Increase the GGA density band without accounting for the depth of each tile | With a shared depth, 24 rows lost 0.37% against 18. Once each tile used its own bound, 24 rows saved 0.59% against 18 and 36 rows lost 0.55% against 24. |
| Use the same traversal for full reflected bands on both instruction sets | Completing a column strip before moving on saved 1.09% on AVX2 but cost 0.96% on AVX-512. The single-tile design removed the extra traversal choice. |
| Replace or unroll scatter one private row at a time | With matrix history disabled between calls, scalar stores added 9.89% to AVX-512 PBE. Two-way vector scatter unrolling cost 0.32%. Unrolling AVX2 scalar scatter was neutral. |
| Use guided OpenMP scheduling with a four-panel minimum | UKS slowed 14.95% across four cases. Neighboring panels have similar work, so long contiguous chunks can give workers unequal loads. |
| Assign four-panel chunks round-robin | Static assignment cost 0.47% overall and 1.08% on 47 waters. Dynamic assignment retained better balance. |
| Shorten the reduction strip or keep all six coefficient broadcasts live | Reducing 16 points at once for AVX-512 GGA added 0.35%. Consuming all four meta-GGA fields a strip at a time halved the active AVX-512 scratch space but was inconsistent and cost 3.34% on AVX2. Broadcasting six coefficients before loading AO vectors added 0.99% to AVX-512 r²SCAN. |
| Use a common transposed matrix layout or taller AVX2 tiles | Contiguous tiles saved 1.59% on AVX-512 but cost 14.19% with the plugin forced to AVX2. This favored selecting the layout by instruction set. AVX2 $16\times3$ tiles cost 6.00% from extra reads and padding. Compare each instruction set independently and control the BLAS instruction set in historical comparisons. |
| Transfer tile dimensions between density and XC products or halve the final ket tile | The $16\times12$ AVX-512 density tile exposed cache conflicts. Padding and $32\times6$ density tiles addressed the conflicts. Applying $32\times6$ to the matrix cost 1.41%, still 0.78% with short bra tiles. Half-width ket tiles were neutral on full grids. Count padded products at triangular edges. |
| Tune unrolling independently of the surrounding kernel | Two-way unrolling cost 0.27% on the earlier kernel. It helped both instruction sets once every density product consumed just one inlined tile. AVX-512 target tuning cost 0.56%. Unrolling the final GGA reduction over AOs gave mixed results and increased code size. |
| Inline the XC matrix tile dispatch | Inlining the choice of full or partial bra tiles cost 1.00% on fresh RKS calls. Keep that choice out of line. |
| Use AVX-512 gather/scatter everywhere or prefetch output rows | Scatter saved 2.77% on one thread but cost 2.72% on eight. These trials updated one row at a time. The grouped scalar loop now shares indices across private rows. Density gathers lost on short rows, and write prefetch reversed sign on repeat. Separate private and locked scatter timings. |
| Pad each row lock or change the dynamic scheduling chunk | Padding was neutral. One panel per chunk helped the small case only, and eight slowed both primary systems. Recheck the four-panel choice when load imbalance or lock contention changes. |
| Always use private XC matrices or reduce directly into the return array | Private matrices helped full-grid PBE RKS by about 11% but cost 17.55% on the sampled workload. Rectangular Hilbert pockets superseded full private matrices on both sampled and full grids. |
| Use smaller or larger Hilbert chunks | In earlier eight-thread AVX-512 runs on 47 waters and taxol, changing from 16 panels to 8 added 3.10% and changing to 32 added 1.67%. On the current kernels, 64 and 96 panels sometimes helped large grids but slowed r²SCAN UKS on a water dimer with ANO-RCC-VDZP by 5% and 9–14% respectively. Larger chunks also increase the set of shells in each worker’s buffer. |
| Fuse dual-spin GGA UKS matrix tiles | Fusing GGA UKS matrix contraction saved 0.15% overall (−0.61% on PBE UKS, since GGA’s second bra field `h_i` remains spin-dependent) for +16 KB of shared-library text. |
