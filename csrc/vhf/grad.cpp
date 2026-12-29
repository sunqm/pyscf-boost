#include "md_simd.h"

namespace MD_SIMD {

// A and B denote the first and second shell on either side of a quartet.
// contract_grad loads p, prefactor, center and pa as eight adjacent doubles.
struct GradPair {
    int shell_a, shell_b;
    int row_id;  // Pairs in a row share an angular class and a density block.
    double p, prefactor;  // p = alpha + beta
    double center[3], pa[3], ab[3];  // P, P-A, A-B
    double max_bound;      // Larger of the ordinary and derivative Schwarz bounds.
    double schwarz_bound;  // Ordinary Schwarz bound.
    double suffix_bound;   // Largest remaining schwarz_bound in the ket class.
    int ao_start_a, ao_start_b, atom_a, atom_b;
    double two_alpha_a;
};

struct GradShell {
    int atom, l, start;
    double alpha, coeff;
    const double* r;
};

template<class F>
static inline Vec simd_pack(F f) {
    Vec x;
    for (int t = 0; t < kSimdW; ++t) x[t] = f(t);
    return x;
}

// Fill rys_1d[axis][b][a][d][c][root] and return its strides in SIMD vectors.
// VRR builds (a0|c0) with one extra power on A and C for derivatives.
// HRR transfers powers to B and D in place, leaving (ab|cd) in the same
// buffer for both the generic and factored contractions.
static inline __attribute__((always_inline))
RysStrides build_grad_rys(int la, int lb, int lc, int ld, const GradPair& ij,
                          const GradPair** batch, Vec p, Vec q, const Vec* pa,
                          const Vec* qc, const Vec* pq, Vec eri_prefactor, Vec* rys_1d) {
    // A first derivative raises the total degree by one. An nr-point
    // rule integrates through degree 2*nr-1.
    const int nr = (la+lb+lc+ld+1)/2 + 1;
    const auto strides = rys_strides(la+1, lb, lc+1, ld, nr);
    compute_1d_rys_vrr_vec(la+lb+1, lc+ld+1, strides, p, q, v_set1(.5/ij.p),
                           v_mul(v_set1(.5), v_rcp(q)), pa, qc, pq, eri_prefactor, rys_1d);
    for (int x = 0; x < 3; ++x) {
        // Each lane can have a different C-D displacement.
        Vec cd = ld > 0 ? simd_pack([&](int t) { return batch[t]->ab[x]; }) : v_set1(0.);
        apply_1d_hrr(rys_1d + x*strides.axis, la+1, lb, lc+1, ld, strides, v_set1(ij.ab[x]), cd);
    }
    return strides;
}

// Density-weighted integrals per lane. ra and rc raise a and c by one
// power. da, db and dc include the signed lowering factors. Keeping the
// unshifted energy lets us recover the raised b term by horizontal transfer.
struct GradTerms {
    Vec energy, ra[3], rc[3], da[3], db[3], dc[3];
};

// Factor the gradient contraction by Cartesian power. At one Rys root,
// each Cartesian AO quartet (i,j,k,l) contributes Gx * Gy * Gz. Each G
// depends only on the four powers along its axis. build_grad_rys includes the
// primitive quartet scale eri_prefactor in the Rys weights. The separate
// dm_weights[i,j,k,l] contain the scaled exchange density products.
//
// Differentiate the Gaussian on A before quadrature. Its x derivative
// raises or lowers only the x power, so both terms share Gy * Gz. Group
// quartets with the same x powers (a,b,c,d) and sum these common factors.
//
//   axis_weights[x][b][a][d][c] = sum dm_weights[i,j,k,l] * Gy * Gz
//
// The contribution of that group to d/dAx is its weight times
//
//   2*alpha_A * Gx(a+1,b,c,d) - a * Gx(a-1,b,c,d).
//
// For ddpp the first pass visits 6*6*3*3 = 324 AO quartets. The second
// pass needs just 3*3*2*2 = 36 power combinations per axis. It accumulates
// the raised and lowered terms separately. contract_grad applies the
// exponents, obtains the raised B term by horizontal transfer and uses
// translational invariance to recover the D derivative.
template<int LA, int LB, int LC, int LD>
static GradTerms contract_grad_factored(
        Vec* rys_1d, const GradPair& ij, const GradPair** batch,
        Vec p, Vec q, const Vec* pa, const Vec* qc, const Vec* pq, Vec eri_prefactor,
        const Vec* dm_weights) {
    constexpr int nc = jk::ncart(LC), nd = jk::ncart(LD);
    const auto& cart = jk::get_cart_lists();
    const auto [nr, si, sj, sl, axis_stride] =
        build_grad_rys(LA, LB, LC, LD, ij, batch, p, q, pa, qc, pq, eri_prefactor, rys_1d);
    GradTerms out{};
    for (int r = 0; r < nr; ++r) {
        // Match the [b][a][d][c] order of the 1D Rys table.
        Vec axis_weights[3][LB+1][LA+1][LD+1][LC+1] = {};
        for (int i = 0; i < jk::ncart(LA); ++i)
        for (int j = 0; j < jk::ncart(LB); ++j) {
            auto ia = cart[LA].powers(i), ib = cart[LB].powers(j);
            const Vec* g_ab[3];
            for (int x = 0; x < 3; ++x)
                g_ab[x] = rys_1d + x*axis_stride + ia[x]*si + ib[x]*sj + r;
            constexpr int d[6][3] = {{2,0,0},{1,1,0},{1,0,1},{0,2,0},{0,1,1},{0,0,2}};
#pragma GCC unroll 6
            for (int k = 0; k < nc; ++k)
#pragma GCC unroll 3
            for (int l = 0; l < nd; ++l) {
                Vec v[3];
                for (int x = 0; x < 3; ++x) {
                    int c = LC == 2 ? d[k][x] : (LC == 1 && k == x);
                    v[x] = g_ab[x][c*nr + (LD == 1 && l == x)*sl];
                }
                Vec dm_weight = dm_weights[((i*jk::ncart(LB)+j)*nc+k)*nd+l];
                for (int x = 0; x < 3; ++x) {
                    int c = LC == 2 ? d[k][x] : (LC == 1 && k == x);
                    axis_weights[x][ib[x]][ia[x]][LD == 1 && l == x][c] +=
                        dm_weight*v[(x+1)%3]*v[(x+2)%3];
                }
            }
        }
        // Here i,j,k,l are powers along x, where x runs over all three axes.
        for (int x = 0; x < 3; ++x)
        for (int j = 0; j <= LB; ++j)
        for (int i = 0; i <= LA; ++i)
        for (int l = 0; l <= LD; ++l)
        for (int k = 0; k <= LC; ++k) {
            const Vec* g_root = rys_1d + x*axis_stride + i*si + j*sj + k*nr + l*sl + r;
            Vec axis_weight = axis_weights[x][j][i][l][k];
            // Each axis gives the same unshifted energy. Count it once.
            if (x == 0) out.energy += axis_weight*g_root[0];
            out.ra[x] += axis_weight*g_root[si];
            out.rc[x] += axis_weight*g_root[nr];
            if (i > 0) out.da[x] -= v_set1(i)*axis_weight*g_root[-si];
            if (j > 0) out.db[x] -= v_set1(j)*axis_weight*g_root[-sj];
            if (k > 0) out.dc[x] -= v_set1(k)*axis_weight*g_root[-nr];
        }
    }
    return out;
}

// One bra density block, up to kSimdW ket pairs with common angular momenta.
// The three independent center derivatives share a single Rys evaluation.
static void contract_grad(double* grad, const GradShell* shells, const GradPair* const* bra_pairs,
                          int nprim, const GradPair** batch, int count, const double* dm,
                          size_t nao, int nspin, double k_factor,
                          Vec* rys_1d, Vec* panel, jk::RangeSeparation op) {
    const auto& a = shells[bra_pairs[0]->shell_a];
    const auto& b = shells[bra_pairs[0]->shell_b];
    const int lc = shells[batch[0]->shell_a].l;
    const int ld = shells[batch[0]->shell_b].l;
    const int order = a.l+b.l+lc+ld;
    for (int t = count; t < kSimdW; ++t) batch[t] = batch[0];
    // Transpose the eight consecutive doubles p, prefactor, center and pa.
    Vec pairs[8];
#ifdef __AVX512F__
    for (int t = 0; t < kSimdW; ++t) pairs[t] = v_loadu(&batch[t]->p);
    v_transpose8x8(pairs[0], pairs[1], pairs[2], pairs[3],
                   pairs[4], pairs[5], pairs[6], pairs[7]);
#else
    for (int t = 0; t < kSimdW; ++t) {
        pairs[t] = v_loadu(&batch[t]->p);
        pairs[t+4] = v_loadu(&batch[t]->center[2]);
    }
    v_transpose4x4(pairs[0], pairs[1], pairs[2], pairs[3]);
    v_transpose4x4(pairs[4], pairs[5], pairs[6], pairs[7]);
#endif
    int ko[kSimdW], lo[kSimdW];
    for (int t = 0; t < kSimdW; ++t) {
        ko[t] = batch[t]->ao_start_a;
        lo[t] = batch[t]->ao_start_b;
    }
    const int na = jk::ncart(a.l), nb = jk::ncart(b.l);
    const int nc = jk::ncart(lc), nd = jk::ncart(ld);
    const int block = (na+nb)*(nc+nd);
    Vec* ik = panel;
    Vec* il = ik + na*nc;
    Vec* jk = il + na*nd;
    Vec* jl = jk + nb*nc;
    for (int s = 0; s < nspin; ++s) {
        auto gather = [&](Vec* buf, int row, int nrow, int* col, int ncol) {
            const double* d = dm + s*nao*nao;
            for (int i = 0; i < nrow; ++i)
            for (int j = 0; j < ncol; ++j)
                buf[s*block+i*ncol+j] = simd_pack([&](int t) { return d[(row+i)*nao+col[t]+j]; });
        };
        gather(ik, a.start, na, ko, nc);
        gather(il, a.start, na, lo, nd);
        gather(jk, b.start, nb, ko, nc);
        gather(jl, b.start, nb, lo, nd);
    }
    // Average the two exchange products from interchanging functions
    // within a pair. Python already accounts for spin pairing.
    auto coefficient = [&](int i, int j, int k, int l) {
        auto exchange = [&](int o) {
            return ik[o+i*nc+k]*jl[o+j*nd+l] + il[o+i*nd+l]*jk[o+j*nc+k];
        };
        Vec ex = exchange(0);
        if (nspin == 2) ex += exchange(block);
        return v_set1(-.5*k_factor)*ex;
    };

    // Each digit is one shell angular momentum in a,b,c,d order. On AVX512
    // these d-shell cases benefit from grouping powers in contract_grad_factored.
    // Extending the list to f shells gave little gain on the triple-zeta tests.
    decltype(&contract_grad_factored<2,0,1,0>) factored_kernel = nullptr;
    if (kSimdW == 8) {
        switch (a.l*1000+b.l*100+lc*10+ld) {
        case 2010: factored_kernel = contract_grad_factored<2,0,1,0>; break;
        case 2011: factored_kernel = contract_grad_factored<2,0,1,1>; break;
        case 2020: factored_kernel = contract_grad_factored<2,0,2,0>; break;
        case 2110: factored_kernel = contract_grad_factored<2,1,1,0>; break;
        case 2111: factored_kernel = contract_grad_factored<2,1,1,1>; break;
        case 2120: factored_kernel = contract_grad_factored<2,1,2,0>; break;
        case 2210: factored_kernel = contract_grad_factored<2,2,1,0>; break;
        case 2211: factored_kernel = contract_grad_factored<2,2,1,1>; break;
        }
    }
    // Reuse the same density products for all bra primitives and ranges.
    // ddpp (2211) sets the capacity of dm_weights. Larger generic quartets form
    // coefficients on demand to avoid a four-index temporary.
    Vec dm_weights[6*6*3*3], xy[3] = {}, xz[3] = {}, yz[3] = {};
    if (factored_kernel || a.l <= 1) {
        for (int i = 0; i < na; ++i)
        for (int j = 0; j < nb; ++j)
        for (int k = 0; k < nc; ++k)
        for (int l = 0; l < nd; ++l)
            dm_weights[((i*nb+j)*nc+k)*nd+l] = coefficient(i,j,k,l);
    }
    if (a.l == 1 && order == 3) {
        for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            xy[i] += dm_weights[9*j+3*j+i];
            xz[i] += dm_weights[9*j+3*i+j];
            yz[i] += dm_weights[9*i+3*j+j];
        }
    }

    // The row triangle removes bra/ket duplicates except within a row,
    // where the primitive loops visit both orderings. Halve the ket
    // prefactor there. Padded lanes carry valid inputs but zero weight.
    for (int t = 0; t < count; ++t)
        if (batch[t]->row_id == bra_pairs[0]->row_id) pairs[1][t] *= .5;
    for (int t = count; t < kSimdW; ++t) pairs[1][t] = 0.;
    Vec two_alpha_c = simd_pack([&](int t) { return batch[t]->two_alpha_a; });
    Vec ga[3] = {}, gb[3] = {}, gc_sum[3] = {};
    // For mixed exchange, two small Rys rules were cheaper than 2D table
    // interpolation on AVX512. The crossover was four roots (order 5).
    // The split uses SR + ratio*LR = full + (ratio-1)*LR and shares dm_weights.
    //
    // op.ratio   quartet                          evaluation
    // 0          any                              single operator
    // nonzero    boys (ssss, psss, ppss, psps)    combine Boys moments
    // nonzero    !boys and order < 5              full and LR rules
    // nonzero    order >= 5                       mixed Rys table
    const bool boys = order <= 1 || (order == 2 && a.l == 1);
    const bool split_range = op.ratio != 0 && !boys && order < 5;
    const int nterms = split_range ? 2 : 1;
    for (int term = 0; term < nterms; ++term) {
        Vec scale = pairs[1];
        if (!split_range) {
            jk::rsh = op;
        } else if (term == 0) {
            // Full Coulomb contribution.
            jk::rsh = {0., 0., nullptr};
        } else {
            // Long-range correction. Mixed operators store a negative omega.
            jk::rsh = {-op.omega, 0., nullptr};
            scale *= v_set1(op.ratio - 1.);
        }
        for (int ip = 0; ip < nprim; ++ip) {
            const auto& ij = *bra_pairs[ip];
            // Eight quartet permutations times the energy factor 1/2.
            // Pair and row diagonals already carry their own halves.
            Vec eri_prefactor = v_set1(4*ij.prefactor)*scale;
            Vec p = v_set1(ij.p);
            Vec q = pairs[0];
            Vec pa[3], qc[3], pq[3];
            for (int x = 0; x < 3; ++x) {
                pa[x] = v_set1(ij.pa[x]);
                qc[x] = pairs[5+x];
                pq[x] = v_set1(ij.center[x]) - pairs[2+x];
            }
            GradTerms terms{};
            auto& [energy, ra, rc, da, db, dc] = terms;
            if (order <= 1) {
                // For ssss and psss the weighted integrand is linear in the Rys root.
                // Integrate it and its first moment directly using the SCF Boys kernel.
                Vec f[3];
                auto scale = eval_k_boys<2>(p, q, pq[0]*pq[0]+pq[1]*pq[1]+pq[2]*pq[2], f);
                for (int m = 0; m < 3; ++m) f[m] *= eri_prefactor*scale.root;
                Vec c0 = v_zero(), c1 = v_zero();
                if (a.l == 0) {
                    c0 = dm_weights[0];
                } else {
                    for (int x = 0; x < 3; ++x) {
                        c0 += dm_weights[x]*pa[x];
                        c1 -= dm_weights[x]*pq[x];
                    }
                    c1 *= q*scale.inv;
                }
                energy = c0*f[0] + c1*f[1];
                Vec moment = scale.inv*(c0*f[1] + c1*f[2]);
                Vec b10 = v_set1(.5/ij.p)*(f[0] - q*scale.inv*f[1]);
                Vec b00 = v_set1(.5)*scale.inv*f[1];
                for (int x = 0; x < 3; ++x) {
                    Vec wx = a.l == 1 ? dm_weights[x] : v_zero();
                    ra[x] = pa[x]*energy - q*pq[x]*moment + wx*b10;
                    rc[x] = qc[x]*energy + p*pq[x]*moment + wx*b00;
                    da[x] = -wx*f[0];
                }
            } else if (a.l == 1 && order == 2) {
                // For ppss and psps the means are linear in the scaled root.
                // Integrate the quadratic energy and its first moment directly.
                Vec f[4];
                auto scale = eval_k_boys<3>(p, q, pq[0]*pq[0]+pq[1]*pq[1]+pq[2]*pq[2], f);
                Vec fac = eri_prefactor*scale.root;
                for (int m = 0; m < 4; ++m) {
                    f[m] *= fac;
                    fac *= scale.inv;
                }
                Vec hp = v_set1(.5/ij.p), hq = v_set1(.5)*v_rcp(q);
                const bool psps = lc == 1;
                Vec y[3], dx[3], dy[3];
                for (int i = 0; i < 3; ++i) {
                    y[i] = psps ? qc[i] : pa[i]+v_set1(ij.ab[i]);
                    dx[i] = -q*pq[i];
                    dy[i] = psps ? p*pq[i] : dx[i];
                }
                Vec trace = dm_weights[0]+dm_weights[4]+dm_weights[8];
                Vec e0 = psps ? v_zero() : hp*trace;
                Vec e1 = (psps ? v_set1(.5) : -q*hp)*trace, e2 = v_zero();
                for (int i = 0; i < 3; ++i) {
                    Vec u0 = v_zero(), u1 = v_zero(), v0 = v_zero(), v1 = v_zero();
                    for (int j = 0; j < 3; ++j) {
                        u0 += dm_weights[3*i+j]*y[j];
                        u1 += dm_weights[3*i+j]*dy[j];
                        v0 += dm_weights[3*j+i]*pa[j];
                        v1 += dm_weights[3*j+i]*dx[j];
                    }
                    e0 += pa[i]*u0;
                    e1 += dx[i]*u0+pa[i]*u1;
                    e2 += dx[i]*u1;
                    Vec u = u0*f[0]+u1*f[1], tu = u0*f[1]+u1*f[2];
                    Vec v = v0*f[0]+v1*f[1], tv = v0*f[1]+v1*f[2];
                    da[i] = -u;
                    (psps ? dc : db)[i] = -v;
                    ra[i] = hp*(u-q*tu)+(psps ? v_set1(.5)*tv : hp*(v-q*tv));
                    rc[i] = v_set1(.5)*tu+(psps ? hq*(v-p*tv) : v_set1(.5)*tv);
                }
                energy = e0*f[0]+e1*f[1]+e2*f[2];
                Vec moment = e0*f[1]+e1*f[2]+e2*f[3];
                for (int i = 0; i < 3; ++i) {
                    ra[i] += pa[i]*energy+dx[i]*moment;
                    rc[i] += qc[i]*energy+p*pq[i]*moment;
                }
            } else if (a.l == 1 && ld == 0) {
                // ppps. The diagonal contractions are the covariance corrections
                // for xy, xz and yz at a Rys root.
                Vec inv = v_rcp(p+q), rho = p*q*inv;
                Vec roots[3], weights[3];
                eval_rys<3>(rho*(pq[0]*pq[0]+pq[1]*pq[1]+pq[2]*pq[2]), rho,
                            eri_prefactor*v_rsqrt(p+q), roots, weights);
                for (int r = 0; r < 3; ++r) {
                    Vec t = inv*roots[r], h = v_set1(.5)*t;
                    Vec hp = v_set1(.5/ij.p)*(v_set1(1.)-q*t);
                    Vec hq = v_set1(.5)*v_rcp(q)*(v_set1(1.)-p*t);
                    Vec x[3], y[3], z[3], u[3], v[3], d[3];
                    Vec e = v_zero();
                    for (int i = 0; i < 3; ++i) {
                        x[i] = pa[i]-q*t*pq[i];
                        y[i] = x[i]+v_set1(ij.ab[i]);
                        z[i] = qc[i]+p*t*pq[i];
                        u[i] = h*yz[i];
                        v[i] = h*xz[i];
                        d[i] = hp*xy[i];
                        e += v[i]*y[i]+d[i]*z[i];
                    }
                    for (int i = 0; i < 3; ++i) {
                        for (int j = 0; j < 3; ++j) {
                            Vec axy = x[i]*y[j], f = v_zero();
                            for (int k = 0; k < 3; ++k) {
                                f += dm_weights[9*i+3*j+k]*z[k];
                                d[k] += dm_weights[9*i+3*j+k]*axy;
                            }
                            u[i] += f*y[j];
                            v[j] += f*x[i];
                        }
                        e += x[i]*u[i];
                    }
                    energy += weights[r]*e;
                    for (int i = 0; i < 3; ++i) {
                        da[i] -= weights[r]*u[i];
                        db[i] -= weights[r]*v[i];
                        dc[i] -= weights[r]*d[i];
                        ra[i] += weights[r]*(x[i]*e+hp*(u[i]+v[i])+h*d[i]);
                        rc[i] += weights[r]*(z[i]*e+h*(u[i]+v[i])+hq*d[i]);
                    }
                }
            } else if (factored_kernel) {
                terms = factored_kernel(rys_1d, ij, batch, p, q, pa, qc, pq,
                                        eri_prefactor, dm_weights);
            } else {
                const auto [nr, si, sj, sl, axis_stride] =
                    build_grad_rys(a.l, b.l, lc, ld, ij, batch, p, q, pa, qc, pq,
                                   eri_prefactor, rys_1d);
                const auto& cart = jk::get_cart_lists();
                for (int k = 0; k < jk::ncart(lc); ++k)
                for (int l = 0; l < jk::ncart(ld); ++l) {
                    auto ic = cart[lc].powers(k), id = cart[ld].powers(l);
                    const Vec* g_cd[3];
                    for (int x = 0; x < 3; ++x)
                        g_cd[x] = rys_1d + x*axis_stride + ic[x]*nr + id[x]*sl;
                    for (int i = 0; i < na; ++i)
                    for (int j = 0; j < nb; ++j) {
                        auto ia = cart[a.l].powers(i), ib = cart[b.l].powers(j);
                        Vec weight = a.l == 1 ? dm_weights[((i*nb+j)*nc+k)*nd+l]
                                              : coefficient(i,j,k,l);
                        const Vec* g_abcd[3];
                        for (int x = 0; x < 3; ++x)
                            g_abcd[x] = g_cd[x] + ia[x]*si + ib[x]*sj;
                        for (int r = 0; r < nr; ++r) {
                            Vec gx = g_abcd[0][r], gy = g_abcd[1][r], gz = g_abcd[2][r];
                            Vec axis_weights[] = {weight*gy*gz, weight*gx*gz, weight*gx*gy};
                            energy += axis_weights[0]*gx;
                            for (int x = 0; x < 3; ++x) {
                                // g_root[0] is the unshifted 1D integral. Adding or
                                // subtracting si, sj or nr raises or lowers the power
                                // on A, B or C while keeping the same axis and root.
                                const Vec* g_root = g_abcd[x] + r;
                                ra[x] += axis_weights[x]*g_root[si];
                                rc[x] += axis_weights[x]*g_root[nr];
                                if (ia[x] > 0) da[x] -= axis_weights[x]*v_set1(ia[x])*g_root[-si];
                                if (ib[x] > 0) db[x] -= axis_weights[x]*v_set1(ib[x])*g_root[-sj];
                                if (ic[x] > 0) dc[x] -= axis_weights[x]*v_set1(ic[x])*g_root[-nr];
                            }
                        }
                    }
                }
            }

            // d/dA = 2 alpha (a+1) - a (a-1). The raised b integral is
            // (a+1) + (A-B) * (a). Translation gives the fourth derivative.
            for (int x = 0; x < 3; ++x) {
                ga[x] += da[x] + v_set1(2*shells[ij.shell_a].alpha)*ra[x];
                gb[x] += db[x] + v_set1(2*shells[ij.shell_b].alpha)*(ra[x]+v_set1(ij.ab[x])*energy);
                gc_sum[x] += dc[x] + two_alpha_c*rc[x];
            }
        }
    }
    Vec dd[3];
    for (int x = 0; x < 3; ++x) {
        grad[3*a.atom+x] += v_hsum(ga[x]);
        grad[3*b.atom+x] += v_hsum(gb[x]);
        dd[x] = -(ga[x]+gb[x]+gc_sum[x]);
    }
    for (int t = 0; t < count; ++t) {
        double* gc = grad + 3*batch[t]->atom_a;
        double* gd = grad + 3*batch[t]->atom_b;
        for (int x = 0; x < 3; ++x) {
            gc[x] += gc_sum[x][t];
            gd[x] += dd[x][t];
        }
    }
}

void build_grad_k(double* grad, const double* dm, int nspin, double k_factor,
                  double omega, double ratio, const int* ao_loc, int natm,
                  const int* bas, int nbas, const double* env,
                  const double* pair_bounds, double tol) {
    const size_t nao = ao_loc[nbas];
    const size_t spin_stride = nao*nao;
    int lmax = 0;
    std::vector<GradShell> shells(nbas);
    for (int i = 0; i < nbas; ++i) {
        const int* shell_bas = bas+md::BAS_SLOTS*i;
        int l = shell_bas[md::ANG_OF];
        lmax = std::max(lmax, l);
        double angular_factor = l == 0 ? jk::kSpFac0 : l == 1 ? jk::kSpFac1 : 1.;
        shells[i] = {shell_bas[0], l, ao_loc[i], env[shell_bas[md::PTR_EXP]],
                     env[shell_bas[md::PTR_COEFF]]*angular_factor, env+shell_bas[md::PTR_BAS_COORD]};
    }
    jk_tables::prepare_rys(2*lmax+1);
    // As in the GPU gradient, screen individual Cartesian terms with
    // the largest absolute density in each primitive shell block.
    std::vector<double> dm_block_max(nbas*nbas);
    for (int i = 0; i < nbas; ++i)
    for (int j = 0; j < nbas; ++j)
    for (int ao_i = ao_loc[i]; ao_i < ao_loc[i]+jk::ncart(shells[i].l); ++ao_i)
    for (int ao_j = ao_loc[j]; ao_j < ao_loc[j]+jk::ncart(shells[j].l); ++ao_j) {
        double abs_dm = std::abs(dm[ao_i*nao+ao_j]);
        if (nspin == 2) abs_dm += std::abs(dm[spin_stride+ao_i*nao+ao_j]);
        dm_block_max[i*nbas+j] = std::max(dm_block_max[i*nbas+j], abs_dm);
    }

    std::vector<double> dm_row_max(nbas);
    for (int i = 0; i < nbas; ++i) {
        auto row = dm_block_max.begin() + i*nbas;
        dm_row_max[i] = *std::max_element(row, row+nbas);
    }
    double dm_max = *std::max_element(dm_row_max.begin(), dm_row_max.end());
    double max_pair_bound = pair_bounds[nbas*(nbas+1)];
    const double screen_factor = 4*std::abs(k_factor);
    double max_partner_weight = screen_factor*max_pair_bound*dm_max*dm_max;

    // Sort each angular class by its largest ordinary or derivative bound.
    std::vector<std::vector<GradPair>> pairs_by_class(jk::ncart(lmax));
    for (int i = 0; i < nbas; ++i)
    for (int j = 0; j <= i; ++j) {
        GradPair pair{};
        pair.schwarz_bound = pair_bounds[i*(i+1)+2*j];
        pair.max_bound = std::max(pair.schwarz_bound, pair_bounds[i*(i+1)+2*j+1]);
        if (pair.max_bound*max_partner_weight < tol) continue;
        int shell_a = i, shell_b = j;
        if (shells[shell_a].l < shells[shell_b].l) std::swap(shell_a, shell_b);
        const auto& a = shells[shell_a];
        const auto& b = shells[shell_b];
        pair.shell_a = shell_a;
        pair.shell_b = shell_b;
        pair.ao_start_a = a.start;
        pair.ao_start_b = b.start;
        pair.atom_a = a.atom;
        pair.atom_b = b.atom;
        pair.two_alpha_a = 2*a.alpha;
        pair.p = a.alpha + b.alpha;
        double inv_p = 1. / pair.p;
        double rab2 = 0;
        for (int x = 0; x < 3; ++x) {
            pair.ab[x] = a.r[x]-b.r[x];
            // Form P-A directly to retain small shifts for tight primitives.
            pair.pa[x] = -pair.ab[x]*b.alpha*inv_p;
            rab2 += pair.ab[x]*pair.ab[x];
        }
        double kab = jk::gaussian_product(pair.center, a.r, b.r, a.alpha, b.alpha, inv_p, rab2);
        pair.prefactor = jk::kSqrt2Pi52 * kab * inv_p * a.coeff*b.coeff * (i == j ? .5 : 1.);
        pairs_by_class[a.l*(a.l+1)/2+b.l].push_back(pair);
    }
    // Keep ket pairs contiguous in descending bound order. Group bra
    // primitives by their shared density block, strongest bound first.
    struct BraRow { int pair_class, first_pair, nprim; double schwarz_bound; };
    std::vector<BraRow> bra_rows;
    std::vector<GradPair*> bra_pairs;
    for (int pair_class = 0; pair_class < int(pairs_by_class.size()); ++pair_class) {
        auto& group = pairs_by_class[pair_class];
        std::sort(group.begin(), group.end(), [](const GradPair& a, const GradPair& b) {
            return a.max_bound > b.max_bound;
        });
        // A derivative can act on either pair. Sorting by max_bound
        // leaves the ordinary bounds unordered, so keep their suffix maxima.
        double suffix_max = 0.;
        for (auto it = group.rbegin(); it != group.rend(); ++it)
            it->suffix_bound = suffix_max = std::max(suffix_max, it->schwarz_bound);
        int class_start = bra_pairs.size();
        for (auto& pair : group) bra_pairs.push_back(&pair);
        std::sort(bra_pairs.begin()+class_start, bra_pairs.end(), [](const GradPair* a, const GradPair* b) {
            if (a->ao_start_a != b->ao_start_a) return a->ao_start_a < b->ao_start_a;
            if (a->ao_start_b != b->ao_start_b) return a->ao_start_b < b->ao_start_b;
            return a->max_bound > b->max_bound;
        });
        // The first primitive has the largest max_bound in its row.
        // Track the largest ordinary bound separately to screen the whole row.
        for (int row_start = class_start, row_end; row_start < int(bra_pairs.size()); row_start = row_end) {
            row_end = row_start;
            double row_bound = 0.;
            do {
                bra_pairs[row_end]->row_id = bra_rows.size();
                row_bound = std::max(row_bound, bra_pairs[row_end]->schwarz_bound);
                ++row_end;
            } while (row_end < int(bra_pairs.size())
                     && bra_pairs[row_end]->ao_start_a == bra_pairs[row_start]->ao_start_a
                     && bra_pairs[row_end]->ao_start_b == bra_pairs[row_start]->ao_start_b);
            bra_rows.push_back({pair_class,row_start,row_end-row_start,row_bound});
        }
    }
    auto mixed_table = ratio != 0 && lmax >= 2 ? jk::mixed_table(2*lmax+1, ratio) : nullptr;
    const jk::RangeSeparation op{omega, ratio, mixed_table.get()};
    #pragma omp parallel reduction(+:grad[:3*natm])
    {
        // Bound build_grad_rys storage by three axes, two raised pair dimensions,
        // at most 2*lmax+1 roots and the b,d powers after horizontal transfer.
        // The four density panels ik, il, jk, jl follow rys_1d for each spin.
        static thread_local md::Buffer<Vec> scratch;
        int rys_size = 3*rys_strides(lmax+1, lmax, lmax+1, lmax, 2*lmax+1).axis;
        Vec* rys_1d = scratch.get(rys_size + 4*nspin*jk::ncart(lmax)*jk::ncart(lmax));
        #pragma omp for schedule(dynamic)
        for (int task = 0; task < int(bra_rows.size()); ++task) {
            int row_id = bra_rows.size()-1-task;
            auto [bra_class, first_pair, nprim, row_bound] = bra_rows[row_id];
            const auto& ij = *bra_pairs[first_pair];
            int i = ij.shell_a, j = ij.shell_b;
            double row_dm_bound = screen_factor*(dm_row_max[i]*dm_row_max[j]);
            for (int ket_class = 0; ket_class <= bra_class; ++ket_class) {
                const GradPair* ket_batch[kSimdW];
                int ket_end = pairs_by_class[ket_class].size();
                for (int ket_idx = 0; ket_idx < ket_end;) {
                    int batch_size = 0;
                    for (; ket_idx < ket_end && batch_size < kSimdW; ++ket_idx) {
                        const auto& kl = pairs_by_class[ket_class][ket_idx];
                        if (std::max(ij.max_bound*kl.suffix_bound, row_bound*kl.max_bound)
                            * row_dm_bound < tol) {
                            ket_end = ket_idx;
                            break;
                        }
                        if (kl.row_id > row_id) continue;
                        int k = kl.shell_a, l = kl.shell_b;
                        // Moving all four functions together leaves the integral unchanged.
                        if (ij.atom_a == ij.atom_b && ij.atom_a == kl.atom_a
                            && ij.atom_a == kl.atom_b) continue;
                        double dm_product_bound = .5*(dm_block_max[i*nbas+k]*dm_block_max[j*nbas+l]
                                                    + dm_block_max[i*nbas+l]*dm_block_max[j*nbas+k]);
                        if (screen_factor*std::max(ij.max_bound*kl.schwarz_bound, row_bound*kl.max_bound)
                            * dm_product_bound < tol) continue;
                        ket_batch[batch_size++] = &kl;
                    }
                    if (batch_size > 0)
                        contract_grad(grad, shells.data(), bra_pairs.data()+first_pair, nprim,
                                      ket_batch, batch_size, dm, nao, nspin, k_factor,
                                      rys_1d, rys_1d+rys_size, op);
                }
            }
        }
    }
}

} // namespace MD_SIMD
