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
