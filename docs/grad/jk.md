# Per-atom Coulomb and exchange gradient optimizations

[`_jk_energy_per_atom`](../../pyscf_boost/grad/rhf.py) differentiates $j E_J-k E_K$ at fixed real symmetric AO density. It returns three components per atom in Hartree/Bohr. In the initial profiles, derivative integral calls accounted for 93–99.9% of the time spent on integrals and contraction. The largest savings came from changing **what gets differentiated** and **how often each integral is evaluated**.

The two terms have different density index pairings. For full-range exchange with Coulomb and exchange factors $j$ and $k$, write the energy as

$$
E = \frac12 \sum_{abcd} (ab|cd)
\left[j D_{ab} D_{cd} - k \sum_s D^s_{ac}D^s_{bd}\right],
\qquad D=\sum_s D^s.
$$

For J, contract $D_{ab}$ into the Gaussian product $ab$ before visiting any partner $cd$. For K, the density connects the two sides. Wait until both pairs are known, then share the quadrature across all Cartesian components, spins and center derivatives. Both paths accumulate the energy derivative directly into the same atomic gradient.

---

## 1. Primitive densities and derivative Schwarz bounds

### Moving the contraction out of the quartet loop

A primitive shared by several contracted shells can appear with a different density weight in every contraction. Reconstructing those weights inside every quartet was particularly expensive for generally contracted ANO bases. [`_build_grad_data`](../../pyscf_boost/grad/rhf.py) combines the Cartesian-to-spherical map with a sparse primitive transformation $C$ and forms $C D^s C^T$ once per spin. Within each shell, the split between $C$ and the integral prefactor depends on the contraction.

- **Segmented shell.** For a single contraction, put each signed primitive coefficient into its integral prefactor. Every primitive then uses the same Cartesian density block. Several consecutive primitive shells can have the same AO offset. This saves both storage and repeated density loads.
- **General contraction.** For primitive $p$ with coefficients $c_{ph}$ over contractions $h$, take $s_p=\max_h |c_{ph}|$. Put $s_p$ into the integral and use $c_{ph}/s_p$ in the transformation. Each primitive now has one density block incorporating all its contractions. The same scale enters the Schwarz bounds. For example, a primitive with coefficients $(0.6,-0.3)$ uses the density transformation $(1,-0.5)$ and integral scale $0.6$.

This split makes the cost of the four-index contraction independent of how many contractions share a primitive. Expanding all segmented shells as well would increase the size of both dimensions of the density matrix without changing their entries.

### Why the SCF bound alone is insufficient

For an unnormalized Cartesian Gaussian of exponent $\alpha$ and power $a_x$, the center derivative is

$$
\partial_{A_x}\phi_a = 2\alpha\,\phi_{a+e_x}-a_x\,\phi_{a-e_x}.
$$

The raised and lowered functions carry the original normalization. A small ordinary pair norm need not imply a small derivative, especially for a tight primitive. For each unordered primitive shell pair $i$, [`jk_grad_bounds`](../../csrc/vhf/md_pairdata.cpp) computes two maxima over its Cartesian products.

- $Q_i$ is the largest Coulomb norm $\sqrt{(ab|ab)}$.
- $G_i$ is the largest Coulomb norm of a product differentiated on either center along any axis. Both norms include the primitive scales.

At coincident product centers the Hermite self integral separates into three polynomials in the squared Boys integration variable. Form the derivative coefficients **before squaring** so the cross terms between raised and lowered powers retain their cancellation. Multiply the three polynomials and integrate each monomial using $F_m(0)=1/(2m+1)$. The resulting two numbers per pair serve both J and K.

A first derivative acts on just one side of a quartet. Cauchy–Schwarz therefore gives the bound $\max(G_i Q_j,Q_i G_j)$. Multiplying two derivative bounds would describe a different integral. This distinction also determines how far a sorted K loop can advance before stopping.

---

## 2. Coulomb gradient from one Hermite potential

[`build_grad_j`](../../csrc/vhf/md_driver.cpp) calls [`grad_projection`](../../csrc/vhf/md_pairdata.cpp) on either side of the [SCF Hermite Coulomb contraction](../scf/get_j.md). The key identity is $d(\rho^T V\rho/2)=(d\rho)^T V\rho$ for the symmetric Coulomb interaction in real space. All motion of the Gaussian products is included in $d\rho$. The same potential serves all atoms and all three axes.

### Forward projection and screening

For a primitive pair on $A,B$ of total angular momentum $L$, contract the Cartesian density block with the Hermite expansion coefficients to obtain $\rho_{tuv}$ through order $L$. Request the potential through **order $L+1$**. The extra order is needed on the return pass even though its source coefficients are zero.

Let $m_i$ be the sum of absolute entries in the Cartesian density block, and $w_i$ be one on the pair diagonal and two elsewhere. The two roles of a pair have different bounds.

$$
d_i=w_i\min(\|\rho_i\|_{\rm Coulomb,est},m_iQ_i),
\qquad B_i=w_i m_i G_i .
$$

The projected norm captures cancellation between density terms. At higher orders the norm estimate uses a triangle inequality, so the Cartesian bound can be tighter. The derivative bound $B_i$ describes how strongly the pair responds to a potential. A small projected source $d_i$ alone cannot justify dropping it.

1. **Prune whole pairs.** Let $N$ count triangular primitive pairs and let $T$ be `direct_scf_tol` divided by $\max(1,|j|)$. Discard $i$ only if both $d_i\max_h B_h$ and $B_i\sum_h d_h$ are at most $T/N$. The first test covers the potential supplied to other pairs. The second covers the pair's own gradient.
2. **Merge identical products.** Products with the same exponent sum and center can share one potential. Combine their scaled sources at the largest required order and redistribute the resulting potential to the original pair offsets. Pairs with different generating atoms still need separate derivatives.
3. **Screen interactions in both directions.** The shared `md_eval_jvec` engine estimates the omitted contribution using the largest dropped source times the output bound and $\max(40,\sqrt{N_{\rm kept}})$. The gradient passes the surviving pair count in place of the SCF AO count because many terms accumulate on one atom.
4. **Choose precision separately from screening.** The shared engine can use FP32 for weak interactions when both Hermite orders are at most three and both directions pass the rounding estimate. For gradients this means $L+1\le3$. The [SCF error model](../scf/get_j.md#2-bidirectional-screening-and-product-merging) combines weighted source norms in quadrature. Screening and rounding each use $0.8T$ as an empirical allowance. Projection and the final atomic contraction stay in FP64.

### Recovering both center derivatives

Translating $A$ and $B$ together moves the product center by the same displacement and leaves the relative geometry unchanged. A derivative of a Hermite Gaussian with respect to its center just raises its index. For the $x$ component, suppressing the common pair scaling,

$$
g_{A,x}+g_{B,x}=\sum_{tuv}\rho_{tuv} J_{t+1,u,v}.
$$

For two functions on the same atom this is the entire contribution. For different atoms, project the explicit raised-minus-lowered derivative on $A$ against the unshifted potential. Assign the remainder to $B$. This saves a second differentiated projection and avoids constructing a derivative potential for each atom.

Skip pairs with zero potential. For the others regenerate the original unscaled coefficients on the return pass. The forward pass scaled and merged the sources in place, so its surviving coefficients no longer identify each pair's contribution. Summing over one triangle on each side gives a factor of four, with diagonal halves already included in the pair scales.

---

## 3. Screening and packing exchange quartets

[`build_grad_k`](../../csrc/vhf/grad.cpp) orders each pair with the higher angular momentum first. Ket pairs of a given angular class are sorted by decreasing $M_i=\max(Q_i,G_i)$. Bra pairs of the same class and AO offsets form a row. Ordering the primitives within that row by $M_i$ lets the first entry represent the largest bound while all primitives share the density.

### Three levels of screening

Let $m_{ac}$ be the maximum over the Cartesian block $ac$ of the sum of absolute spin densities at each entry. Bound the average of the two exchange pairings by

$$
P_{ab,cd}=\tfrac12(m_{ac}m_{bd}+m_{ad}m_{bc}).
$$

Let $k_{\rm eff}$ include the exchange coefficient and the restricted spin factor where applicable. Reject a candidate if the bound on its weighted Cartesian terms falls below `direct_scf_tol`, adjusted for mixed exchange as described in section 5. Many such terms contribute to each atom, so validate the final sum separately.

- **Before building geometry**, use the global maximum pair and density bounds to remove a primitive pair that cannot meet the threshold with any partner.
- **Before scanning the rest of a ket class**, replace $P$ by the product of the two bra density row maxima. Let $M_I,Q_I$ be the maxima over the bra row. At ket position $j$, the remaining bound is $\max(M_I\max_{k\ge j}Q_k,Q_I M_j)$. Store the suffix maximum of $Q$ because sorting by $M$ leaves $Q$ unordered. For example, a tight primitive with a large derivative can precede a pair with a larger ordinary norm. Using $Q_j$ alone could stop too early.
- **For a surviving candidate**, use $\max(M_I Q_j,Q_I M_j)P_{ab,cd}$ with the exchange and symmetry factor $4|k_{\rm eff}|$. Skip quartets on a single atom since translating all four functions leaves the integral unchanged. A cheap separable density bound worked for stopping rows but admitted too many quartets when it replaced this last test.

### Symmetry and SIMD reuse

For one bra row, pack four or eight surviving ket pairs of the same angular class on AVX2 or AVX-512 respectively. Transpose the adjacent exponent, prefactor, center and displacement fields into vectors. Pack the four cross-density blocks $ac,ad,bc,bd$ once per spin. Their contribution to an AO quartet is

$$
-\frac{k_{\rm eff}}{2}\sum_s
(D^s_{ac}D^s_{bd}+D^s_{ad}D^s_{bc}).
$$

The average accounts for swapping functions within a pair. The same quadrature produces all the required permutations. For a single total density the wrapper halves the exchange factor since the two spin blocks are each $D/2$. For UHF, sum the two same-spin products before applying the integral. There are no cross-spin exchange terms.

The eight permutations of a general quartet and the energy factor of one half give an integral multiplier of four. Halve each diagonal primitive pair. Also halve contributions within the same bra and ket row, where the primitive loops visit both orders. Zero the prefactors of padded lanes. These factors let all live lanes follow the same contraction.

Cache the resulting density products for the small and factored kernels across bra primitives and exchange ranges. Large generic quartets form the products as needed from the four packed blocks to avoid a temporary growing as the product of four Cartesian shell sizes. Dynamic scheduling starts with higher angular classes. Reduce the two common bra atoms across lanes, scatter the ket contributions by lane and combine thread-local atomic gradients at the end.

---

## 4. Sharing quadrature across center derivatives

### One recurrence for all four centers

For total shell order $L=l_a+l_b+l_c+l_d$, a first derivative raises the polynomial degree by one. A Rys rule with $\lfloor(L+1)/2\rfloor+1$ roots suffices. [`build_grad_rys`](../../csrc/vhf/grad.cpp) uses the SCF vertical recurrence with one spare power on both $A$ and $C$. Horizontal transfer distributes powers to $B$ and $D$. Each root now provides three one-dimensional integrals $G_x,G_y,G_z$.

For an $x$ derivative, multiply the density weight by $G_y G_z$ once. Reuse it for the ordinary integral, the raised terms on $A,C$ and the lowered terms on $A,B,C$. Denote the resulting unshifted contraction by $U$, the raised contractions by $R$ and the signed lowering terms by $L^-$. [`contract_grad`](../../csrc/vhf/grad.cpp) assembles

$$
\begin{aligned}
g_{A,x}&=2\alpha_A R_{A,x}+L^-_{A,x},\\
g_{B,x}&=2\alpha_B [R_{A,x}+(A_x-B_x)U]+L^-_{B,x},\\
g_{C,x}&=2\alpha_C R_{C,x}+L^-_{C,x},\\
g_{D,x}&=-(g_{A,x}+g_{B,x}+g_{C,x}).
\end{aligned}
$$

The second line follows from $x-B_x=(x-A_x)+(A_x-B_x)$. It saves a separate raised integral for $B$. The last line uses translational invariance and removes the entire fourth derivative. Keeping $U$ is cheaper than generating all four raised blocks.

### Choosing the contraction by angular momentum

| Quartet class | Work saved |
|---|---|
| `ssss` and `psss` | The density-weighted integrand is constant or linear in the root variable. Integrate the polynomial and its first moment directly with the SCF Boys evaluator. |
| `ppss` and `psps` | Contract the $3\times3$ density weights with the two linear means and the diagonal covariance term. The resulting quadratic and its first moment need Boys moments through $F_3$. |
| `ppps` | Precompute the three diagonal sums of the $3\times3\times3$ density weights. At each of three roots use those sums for the covariance terms and contract the remaining mean products directly. |
| Selected $d$ classes on AVX-512 | Group Cartesian quartets by the four powers on the differentiated axis. Reuse the grouped weights for every shift on that axis. |
| Remaining classes | Use the common one-dimensional recurrence and apply shifts by indexing neighboring powers. This bounds scratch storage and code size for high angular momentum. |

For example, if the polynomial in the Boys integration variable $u^2$ is $c_0+c_1u^2$, its integral is $c_0F_0+c_1F_1$ and its first moment is $c_0F_1+c_1F_2$. The raised integral can therefore reuse the original coefficients with the moment index advanced by one. The simple classes bypass both root generation and the general Cartesian recurrence.

For `ddpp` the first pass of `contract_grad_factored` visits $6\cdot6\cdot3\cdot3=324$ Cartesian quartets per root. For each tuple of $x$ powers it collects

$$
W_x(a_x,b_x,c_x,d_x)=
\sum_{\text{quartets with these powers}} C_{abcd}\,G_yG_z ,
$$

where $C_{abcd}$ is the signed density weight from section 3. There are only $3\cdot3\cdot2\cdot2=36$ distinct tuples. The second pass applies the raised and lowered $G_x$ terms 36 times instead of 324. The first pass still reads every weight. This explains why the extra buffer helps only when enough functions share the same powers.

---

## 5. Range-separated exchange

Let $s$ and $l$ be the short- and long-range coefficients. With the same range parameter in both terms,

$$
sK_{\rm SR}+lK_{\rm LR}=sK_{\rm full}+(l-s)K_{\rm LR}.
$$

For example, $s=0.19$ and $l=0.65$ require a full-range contribution of $0.19$ and a long-range correction of $0.46$. The original joint J/K experiment could include the first term in the Coulomb pass. The current K traversal reuses the geometry, screening and density products across the two terms whenever the mixed rule supports their ratio.

- **Pure operators.** Equal coefficients reduce to full exchange. Use a single long-range rule for pure LR and direct short-range quadrature for pure SR. Forming pure SR by subtraction can lose significant digits where the full and LR integrals nearly coincide.
- **Mixed operators.** Factor out $s$ and set $r=l/s$. For $0.2\le r\le7$, tighten the screening tolerance by $\max(1,|r|)$ to account for the remaining factor. Outside the table range the wrapper issues separate full and LR calls using the identity above.
- **Within a mixed traversal.** The direct Boys classes combine the moments themselves. For other classes below order five, evaluate full and LR quadratures with the same packed densities. Starting at order five the derivative needs at least four roots. At that point a single [mixed Rys rule](../scf/get_k.md) amortized its two-dimensional interpolation in the AVX-512 tests.

---

## 6. Rejected approaches and conditions for retrying them

### When does combining J and K help?

The current wrapper calls MD J and screened Rys K separately whenever both are requested. The earlier studies compared different alternatives. Their results describe those experiments and do not establish an atom-count threshold for the current code.

| Comparison | What determined the outcome |
|---|---|
| Joint versus separate four-index traversals | On compact water clusters, vitamin C and ANO, splitting repeated most of the quadrature. Separate calls took roughly 1.5–1.9 times as long, even with stronger individual screens. |
| MD J versus four-index J alone | Projecting the density before visiting partner pairs made J alone about 4–8 times faster. This also helped when J and pure range-separated K needed different operators. |
| MD J plus K versus a joint traversal | For compact systems the joint traversal still saved about 5–7% in the second study. K already needed most of the J quartets. On penicillin V the separate calculation saved about 8%. Distant pairs could contribute to J after their cross densities had become negligible for K. |

A useful test for future fusion is to count how many additional quartets a combined screen admits in each angular class. Compare the cost of those quartets and of forming the J weights with the complete MD J pass, including projection. Counting atoms alone misses the difference between a compact basis with dense exchange and a molecule with spatially localized density.

### Screening, contraction and data movement

| Approach tried | What happened and when to reconsider |
|---|---|
| Remap the ordinary SCF Schwarz bounds after an SCF calculation | Scaling and indexing differed, and the derivative norms still had to be built. Setup savings changed sign between the water and ANO cases. Sharing the transform and norm routines was simpler. |
| Replace the four cross-block density lookups with a separable pair estimate | The looser estimate increased the number of surviving quartets. Use it to shorten sorted scans and retain the cross-block test for individual candidates. |
| Apply translation identities inside every recurrence step | The extra lowering terms could exceed the savings. Applying translation to the contracted derivative removes a complete center with little extra work. |
| Use one quadratic evaluator for all low orders, or extend direct moments to $d$ shells | The constant and linear cases paid for unnecessary terms. The $d$ extension also slowed the measured set. Specialize when the formula removes enough arithmetic to cover the extra code. |
| Factor every angular class or precompute derivative tables | Additional scratch traffic outweighed reuse in small classes. Broad $f$ specialization gained little on triple-zeta water. Check the ratio of Cartesian quartets to distinct power tuples and measure both ISAs. |
| Convert weak K batches or individual Boys evaluations to FP32 | Selection, conversion and splitting batches slowed the contraction. The FP32 Boys trial also exceeded the component tolerance on vitamin C. The shared MD J precision model applies to a different reduction. |
| Force vector gathers or add dedicated register-only loaders | Explicit gathers were particularly slow on AVX2. Dedicated loaders helped minimal-basis vitamin C but enlarged the instruction footprint and regressed ANO and mixed exchange. Revisit if the compiler or memory layout changes. |
| Accumulate bra vectors for a whole row or atom and use larger scheduling chunks | Longer-lived accumulators increased register pressure. Coarser tasks left workers idle on uneven rows. Per-batch reductions were inexpensive once integral work was balanced. |

### Validation

Compare fixed-density components against unpatched PySCF with a target of $10^{-9}$ Hartree/Bohr. Check J and K separately before combining them because their errors can cancel. For screening changes compare with screening disabled, then isolate any precision change at fixed screening. A vanishing sum of atomic gradients checks translation but cannot detect a missing symmetry factor.

The [gradient tests](../../pyscf_boost/grad/tests/test_rhf.py) cover finite differences, off-axis unrestricted OH and high-order J. Include spherical and Cartesian bases, pure and mixed ranges, generally contracted ANO, diffuse water and a large sparse molecule on both ISAs. Measure setup and repeated calls separately. The studies used frozen densities so changes in the SCF solution could not obscure changes in the integral gradient.
