#include "md_simd.h"

namespace MD_SIMD {

bool md_grad_j(double *, const double *, double, const int *, int,
               const int *, int, const double *, const double *, double, int);

struct GradCart {
    int i, j, ia[3], ib[3], off[3];
};

// One primitive pair, used on either side of a quartet. The SIMD loads in
// contract_grad require p, pref, center and pa to be eight adjacent doubles.
//
// row       bra group sharing one density block within an angular class
// q0, q     ordinary Schwarz norm and max(ordinary, derivative) norm
// dq        maximum absolute density weight in this pair's AO block
// suffix    largest q0 from this pair through the end of the ket class
// k0, l0    Cartesian density offsets shared by all members of row
struct GradPair {
    int a, b, row;
    double p, pref, center[3], pa[3], ab[3];
    double q, q0, dq, suffix;
    int k0, l0, atom_c, atom_d;
    double gamma;
};

struct GradShell {
    int atom, l, start;
    double alpha, coeff;
    const double* r;
};

template<class F>
static inline Vec pack(F f) {
    Vec x;
    for (int t = 0; t < kSimdW; ++t) x[t] = f(t);
    return x;
}

struct RysStrides { int nr, si, sj, sl, axis; };

static inline __attribute__((always_inline))
RysStrides grad_rys(int la, int lb, int lc, int ld, const GradPair& ij, const GradPair** batch,
                    Vec p, Vec q, const Vec* pa, const Vec* qc, const Vec* pq, Vec pref, Vec* g) {
    // A first derivative raises the total degree by one. An nr-point
    // rule integrates through degree 2*nr-1. Each pair needs room for
    // power zero through its raised degree, even on the undifferentiated side.
    const int ni = la+lb+2, nk = lc+ld+2;
    const int nr = (la+lb+lc+ld+1)/2 + 1;
    const int sk = nr, si = nk*sk, sj = ni*si, sl = (lb+1)*sj, axis = (ld+1)*sl;
    compute_1d_rys_vrr_vec(ni-1, nk-1, nr, p, q, v_set1(.5/ij.p),
                           v_mul(v_set1(.5), v_rcp(q)), pa, qc, pq, pref, g, axis);
    // Transfer angular momentum to b and d, retaining one extra order on
    // a and c for the derivatives. Roots are contiguous at each index.
    for (int x = 0; x < 3; ++x) {
        Vec* h = g + x*axis;
        for (int j = 1; j <= lb; ++j) {
            for (int u = j*sj; u < j*sj+(ni-j)*si; ++u)
                h[u] = v_fmadd(v_set1(ij.ab[x]), h[u-sj], h[u-sj+si]);
        }
        if (!ld) continue;
        Vec cd = pack([&](int t) { return batch[t]->ab[x]; });
        for (int l = 1; l <= ld; ++l)
        for (int j = 0; j <= lb; ++j)
        for (int i = 0; i <= la+1; ++i) {
            Vec* row = h + l*sl + j*sj + i*si;
            for (int u = 0; u < (nk-l)*sk; ++u)
                row[u] = v_fmadd(cd, row[u-sl], row[u-sl+sk]);
        }
    }
    return {nr, si, sj, sl, axis};
}

// Density-weighted integrals per lane. ra and rc raise a and c by one
// power. da, db and dc include the signed lowering factors. Keeping the
// unshifted energy lets us recover the raised b term by horizontal transfer.
struct GradTerms {
    Vec energy, ra[3], rc[3], da[3], db[3], dc[3];
};

// Accumulate the two undifferentiated axes for each power on the
// remaining axis, then evaluate each derivative once per root.
template<int LA, int LB, int LC, int LD>
static GradTerms contract_factored(
        Vec* g, const GradCart* bra, const GradPair& ij, const GradPair** batch,
        Vec p, Vec q, const Vec* pa, const Vec* qc, const Vec* pq, Vec pref,
        const Vec* w) {
    constexpr int nc = jk::ncart(LC), nd = jk::ncart(LD);
    constexpr int nab = jk::ncart(LA)*jk::ncart(LB);
    const auto [nr, si, sj, sl, axis] =
        grad_rys(LA, LB, LC, LD, ij, batch, p, q, pa, qc, pq, pref, g);
    GradTerms out{};
    for (int r = 0; r < nr; ++r) {
        // Group weights by the powers on the differentiated axis.
        Vec m[3][LB+1][LA+1][LD+1][LC+1] = {};
        for (int n = 0; n < nab; ++n) {
            const Vec* h[3];
            for (int x = 0; x < 3; ++x)
                h[x] = g + x*axis + bra[n].off[x]*si + r;
            constexpr int d[6][3] = {{2,0,0},{1,1,0},{1,0,1},{0,2,0},{0,1,1},{0,0,2}};
#pragma GCC unroll 6
            for (int k = 0; k < nc; ++k)
#pragma GCC unroll 3
            for (int l = 0; l < nd; ++l) {
                Vec v[3];
                for (int x = 0; x < 3; ++x) {
                    int c = LC == 2 ? d[k][x] : (LC && k == x);
                    v[x] = h[x][c*nr + (LD && l == x)*sl];
                }
                Vec f = w[(n*nc+k)*nd+l];
                for (int x = 0; x < 3; ++x) {
                    int c = LC == 2 ? d[k][x] : (LC && k == x);
                    m[x][bra[n].ib[x]][bra[n].ia[x]][LD && l == x][c] +=
                        f*v[(x+1)%3]*v[(x+2)%3];
                }
            }
        }
        for (int x = 0; x < 3; ++x)
        for (int j = 0; j <= LB; ++j)
        for (int i = 0; i <= LA; ++i)
        for (int l = 0; l <= LD; ++l)
        for (int k = 0; k <= LC; ++k) {
            const Vec* e = g + x*axis + i*si + j*sj + k*nr + l*sl + r;
            Vec f = m[x][j][i][l][k];
            if (!x) out.energy += f*e[0];
            out.ra[x] += f*e[si];
            out.rc[x] += f*e[nr];
            if (i) out.da[x] -= v_set1(i)*f*e[-si];
            if (j) out.db[x] -= v_set1(j)*f*e[-sj];
            if (k) out.dc[x] -= v_set1(k)*f*e[-nr];
        }
    }
    return out;
}

// One bra density block, up to kSimdW ket pairs with common angular momenta.
// The three independent center derivatives share a single Rys evaluation.
static void contract_grad(double* grad, const GradShell* shells, const GradPair* const* bra_pairs,
                          int nprim, const GradPair** batch, int count, const double* dm,
                          const double* total, size_t nao, int nspin, double jf, double kf,
                          Vec* g, Vec* panel, const std::vector<GradCart>& bra,
                          jk::RangeSeparation op) {
    const auto& a = shells[bra_pairs[0]->a];
    const auto& b = shells[bra_pairs[0]->b];
    const int lc = shells[batch[0]->a].l;
    const int ld = shells[batch[0]->b].l;
    const int order = a.l+b.l+lc+ld;
    for (int t = count; t < kSimdW; ++t) batch[t] = batch[0];
    // Transpose the eight consecutive doubles p, pref, center and pa.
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
        ko[t] = batch[t]->k0;
        lo[t] = batch[t]->l0;
    }
    const int na = jk::ncart(a.l), nb = jk::ncart(b.l);
    const int nc = jk::ncart(lc), nd = jk::ncart(ld);
    const int block = (na+nb)*(nc+nd);
    Vec* ik = panel;
    Vec* il = ik + na*nc;
    Vec* jk = il + na*nd;
    Vec* jl = jk + nb*nc;
    if (kf) {
        for (int s = 0; s < nspin; ++s) {
            auto gather = [&](Vec* buf, int row, int nrow, int* col, int ncol) {
                const double* d = dm + s*nao*nao;
                for (int i = 0; i < nrow; ++i)
                for (int j = 0; j < ncol; ++j)
                    buf[s*block+i*ncol+j] = pack([&](int t) { return d[(row+i)*nao+col[t]+j]; });
            };
            gather(ik, a.start, na, ko, nc);
            gather(il, a.start, na, lo, nd);
            gather(jk, b.start, nb, ko, nc);
            gather(jl, b.start, nb, lo, nd);
        }
    }
    // Interchanging the functions within a pair gives two distinct
    // exchange products. Average them here so J and K can use the same
    // quartet multiplicity below. Python already accounts for spin pairing.
    auto coefficient = [&](int i, int j, int k, int l) {
        if (jf)
            return v_set1(jf*total[(a.start+i)*nao+b.start+j]) *
                   pack([&](int t) { return total[(ko[t]+k)*nao+lo[t]+l]; });
        auto exchange = [&](int o) {
            return ik[o+i*nc+k]*jl[o+j*nd+l] + il[o+i*nd+l]*jk[o+j*nc+k];
        };
        Vec ex = exchange(0);
        if (nspin == 2) ex += exchange(block);
        return v_set1(-.5*kf)*ex;
    };

    // Each digit is one shell angular momentum in a,b,c,d order. On AVX512
    // these d-shell cases benefit from grouping powers in contract_factored.
    // Extending the list to f shells gave little gain on the triple-zeta tests.
    decltype(&contract_factored<2,0,1,0>) fn = nullptr;
    if (kSimdW == 8) {
        switch (a.l*1000+b.l*100+lc*10+ld) {
        case 2010: fn = contract_factored<2,0,1,0>; break;
        case 2011: fn = contract_factored<2,0,1,1>; break;
        case 2020: fn = contract_factored<2,0,2,0>; break;
        case 2110: fn = contract_factored<2,1,1,0>; break;
        case 2111: fn = contract_factored<2,1,1,1>; break;
        case 2120: fn = contract_factored<2,1,2,0>; break;
        case 2210: fn = contract_factored<2,2,1,0>; break;
        case 2211: fn = contract_factored<2,2,1,1>; break;
        }
    }
    // Reuse the same density products for all bra primitives and ranges.
    // ddpp (2211) sets the capacity of w. Larger generic quartets form
    // coefficients on demand to avoid a four-index temporary.
    Vec w[6*6*3*3], xy[3] = {}, xz[3] = {}, yz[3] = {};
    if (fn || a.l <= 1) {
        for (int i = 0; i < na; ++i)
        for (int j = 0; j < nb; ++j)
        for (int k = 0; k < nc; ++k)
        for (int l = 0; l < nd; ++l)
            w[((i*nb+j)*nc+k)*nd+l] = coefficient(i,j,k,l);
    }
    if (a.l == 1 && order == 3) {
        for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            xy[i] += w[9*j+3*j+i];
            xz[i] += w[9*j+3*i+j];
            yz[i] += w[9*i+3*j+j];
        }
    }

    // The row triangle removes bra/ket duplicates except within a row,
    // where the primitive loops visit both orderings. Halve the ket
    // prefactor there. Padded lanes carry valid inputs but zero weight.
    for (int t = 0; t < count; ++t)
        if (batch[t]->row == bra_pairs[0]->row) pairs[1][t] *= .5;
    for (int t = count; t < kSimdW; ++t) pairs[1][t] = 0.;
    Vec gamma = pack([&](int t) { return batch[t]->gamma; });
    Vec ga[3] = {}, gb[3] = {}, gc_sum[3] = {};
    // For mixed exchange, two small Rys rules were cheaper than 2D table
    // interpolation on AVX512. The crossover was four roots (order 5).
    // The split uses SR + ratio*LR = full + (ratio-1)*LR and shares w.
    //
    // op.ratio   quartet                          evaluation
    // 0          any                              single operator
    // nonzero    boys (ssss, psss, ppss, psps)    combine Boys moments
    // nonzero    !boys and order < 5              full and LR rules
    // nonzero    order >= 5                       mixed Rys table
    const bool boys = order <= 1 || (order == 2 && a.l == 1);
    const bool split = op.ratio && !boys && order < 5;
    for (int part = 0; part <= split; ++part) {
        jk::rsh = split ? jk::RangeSeparation{part ? -op.omega : 0., 0., nullptr} : op;
        Vec scale = part ? v_set1(op.ratio-1.)*pairs[1] : pairs[1];
        for (int ip = 0; ip < nprim; ++ip) {
            const auto& ij = *bra_pairs[ip];
            // Eight quartet permutations times the energy factor 1/2.
            // Pair and row diagonals already carry their own halves.
            Vec pref = v_set1(4*ij.pref)*scale;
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
                for (int m = 0; m < 3; ++m) f[m] *= pref*scale.root;
                Vec c0 = v_zero(), c1 = v_zero();
                if (a.l == 0) {
                    c0 = w[0];
                } else {
                    for (int x = 0; x < 3; ++x) {
                        c0 += w[x]*pa[x];
                        c1 -= w[x]*pq[x];
                    }
                    c1 *= q*scale.inv;
                }
                energy = c0*f[0] + c1*f[1];
                Vec moment = scale.inv*(c0*f[1] + c1*f[2]);
                Vec b10 = v_set1(.5/ij.p)*(f[0] - q*scale.inv*f[1]);
                Vec b00 = v_set1(.5)*scale.inv*f[1];
                for (int x = 0; x < 3; ++x) {
                    Vec wx = a.l ? w[x] : v_zero();
                    ra[x] = pa[x]*energy - q*pq[x]*moment + wx*b10;
                    rc[x] = qc[x]*energy + p*pq[x]*moment + wx*b00;
                    da[x] = -wx*f[0];
                }
            } else if (a.l == 1 && order == 2) {
                // For ppss and psps the means are linear in the scaled root.
                // Integrate the quadratic energy and its first moment directly.
                Vec f[4];
                auto scale = eval_k_boys<3>(p, q, pq[0]*pq[0]+pq[1]*pq[1]+pq[2]*pq[2], f);
                Vec fac = pref*scale.root;
                for (int m = 0; m < 4; ++m) {
                    f[m] *= fac;
                    fac *= scale.inv;
                }
                Vec hp = v_set1(.5/ij.p), hq = v_set1(.5)*v_rcp(q);
                Vec y[3], dx[3], dy[3];
                for (int i = 0; i < 3; ++i) {
                    y[i] = lc ? qc[i] : pa[i]+v_set1(ij.ab[i]);
                    dx[i] = -q*pq[i];
                    dy[i] = lc ? p*pq[i] : dx[i];
                }
                Vec trace = w[0]+w[4]+w[8];
                Vec e0 = lc ? v_zero() : hp*trace;
                Vec e1 = (lc ? v_set1(.5) : -q*hp)*trace, e2 = v_zero();
                for (int i = 0; i < 3; ++i) {
                    Vec u0 = v_zero(), u1 = v_zero(), v0 = v_zero(), v1 = v_zero();
                    for (int j = 0; j < 3; ++j) {
                        u0 += w[3*i+j]*y[j];
                        u1 += w[3*i+j]*dy[j];
                        v0 += w[3*j+i]*pa[j];
                        v1 += w[3*j+i]*dx[j];
                    }
                    e0 += pa[i]*u0;
                    e1 += dx[i]*u0+pa[i]*u1;
                    e2 += dx[i]*u1;
                    Vec u = u0*f[0]+u1*f[1], tu = u0*f[1]+u1*f[2];
                    Vec v = v0*f[0]+v1*f[1], tv = v0*f[1]+v1*f[2];
                    da[i] = -u;
                    (lc ? dc : db)[i] = -v;
                    ra[i] = hp*(u-q*tu)+(lc ? v_set1(.5)*tv : hp*(v-q*tv));
                    rc[i] = v_set1(.5)*tu+(lc ? hq*(v-p*tv) : v_set1(.5)*tv);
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
                            pref*v_rsqrt(p+q), roots, weights);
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
                                f += w[9*i+3*j+k]*z[k];
                                d[k] += w[9*i+3*j+k]*axy;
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
            } else if (fn) {
                terms = fn(g, bra.data(), ij, batch, p, q, pa, qc, pq, pref, w);
            } else {
                const auto [nr, si, sj, sl, axis] =
                    grad_rys(a.l, b.l, lc, ld, ij, batch, p, q, pa, qc, pq, pref, g);
                const auto& cart = jk::get_cart_lists();
                for (int k = 0; k < jk::ncart(lc); ++k)
                for (int l = 0; l < jk::ncart(ld); ++l) {
                    const auto& ck = cart[lc];
                    const auto& dl = cart[ld];
                    int ic[] = {ck.lx[k], ck.ly[k], ck.lz[k]};
                    int id[] = {dl.lx[l], dl.ly[l], dl.lz[l]};
                    const Vec* h0[3];
                    for (int x = 0; x < 3; ++x)
                        h0[x] = g + x*axis + ic[x]*nr + id[x]*sl;
                    for (const auto& [i,j,ia,ib,off] : bra) {
                        Vec weight = a.l == 1 ? w[((i*nb+j)*nc+k)*nd+l] : coefficient(i,j,k,l);
                        const Vec* h[3];
                        for (int x = 0; x < 3; ++x)
                            h[x] = h0[x]+off[x]*si;
                        for (int r = 0; r < nr; ++r) {
                            Vec gx = h[0][r], gy = h[1][r], gz = h[2][r];
                            Vec f[] = {weight*gy*gz, weight*gx*gz, weight*gx*gy};
                            energy += f[0]*gx;
                            for (int x = 0; x < 3; ++x) {
                                const Vec* e = h[x]+r;
                                ra[x] += f[x]*e[si];
                                rc[x] += f[x]*e[nr];
                                if (ia[x]) da[x] -= f[x]*v_set1(ia[x])*e[-si];
                                if (ib[x]) db[x] -= f[x]*v_set1(ib[x])*e[-sj];
                                if (ic[x]) dc[x] -= f[x]*v_set1(ic[x])*e[-nr];
                            }
                        }
                    }
                }
            }

            // d/dA = 2 alpha (a+1) - a (a-1). The raised b integral is
            // (a+1) + (A-B) * (a). Translation gives the fourth derivative.
            for (int x = 0; x < 3; ++x) {
                ga[x] += da[x] + v_set1(2*shells[ij.a].alpha)*ra[x];
                gb[x] += db[x] + v_set1(2*shells[ij.b].alpha)*(ra[x]+v_set1(ij.ab[x])*energy);
                gc_sum[x] += dc[x] + gamma*rc[x];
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
        double* gc = grad + 3*batch[t]->atom_c;
        double* gd = grad + 3*batch[t]->atom_d;
        for (int x = 0; x < 3; ++x) {
            gc[x] += gc_sum[x][t];
            gd[x] += dd[x][t];
        }
    }
}

#ifdef __AVX512F__
#define GRAD_KERNEL jk_grad_avx512
#else
#define GRAD_KERNEL jk_grad_avx2
#endif

extern "C" void GRAD_KERNEL(double* grad, const double* dm, int nspin, double jf, double kf,
                             double omega, double ratio, const int* loc, int natm,
                             const int* bas, int nbas, const double* env, const double* q,
                             double tol) {
    const size_t nao = loc[nbas];
    const size_t stride = nao*nao;
    const double* total = dm;
    std::vector<double> sum;
    if (jf && nspin == 2) {
        sum.resize(stride);
        for (size_t p = 0; p < stride; ++p)
            sum[p] = dm[p] + dm[stride + p];
        total = sum.data();
    }

    int lmax = 0;
    for (int i = 0; i < nbas; ++i)
        lmax = std::max(lmax, bas[i*md::BAS_SLOTS+md::ANG_OF]);
    // Python requests exactly one of J and K per call. The MD derivative
    // needs order 2*lmax+1 and signed 32-bit offsets. Use the direct
    // quartet path for K and for J when either MD limit is exceeded.
    if (jf && lmax < jk::kMaxL) {
        jk_tables::prepare_boys();
        if (md_grad_j(grad, total, jf, loc, natm, bas, nbas, env, q, tol, lmax)) return;
    }

    std::vector<GradShell> shells(nbas);
    for (int i = 0; i < nbas; ++i) {
        const int* s = bas+md::BAS_SLOTS*i;
        int l = s[md::ANG_OF];
        double norm = l == 0 ? jk::kSpFac0 : l == 1 ? jk::kSpFac1 : 1.;
        shells[i] = {s[0], l, loc[i], env[s[md::PTR_EXP]], env[s[md::PTR_COEFF]]*norm,
                     env+s[md::PTR_BAS_COORD]};
    }
    jk_tables::prepare_rys(2*lmax+1);
    // As in the GPU gradient, screen individual Cartesian terms with
    // the largest absolute density in each primitive shell block.
    std::vector<double> norm(nbas*nbas);
    for (int i = 0; i < nbas; ++i)
    for (int j = 0; j < nbas; ++j)
    for (int u = loc[i]; u < loc[i]+jk::ncart(shells[i].l); ++u)
    for (int v = loc[j]; v < loc[j]+jk::ncart(shells[j].l); ++v) {
        double d = std::abs(dm[u*nao+v]);
        if (nspin == 2) d += std::abs(dm[stride+u*nao+v]);
        norm[i*nbas+j] = std::max(norm[i*nbas+j], d);
    }

    std::vector<double> rowmax(nbas);
    for (int i = 0; i < nbas; ++i) {
        auto row = norm.begin() + i*nbas;
        rowmax[i] = *std::max_element(row, row+nbas);
    }
    double maxdm = *std::max_element(rowmax.begin(), rowmax.end());
    double qmax = q[nbas*(nbas+1)];
    // Each call contracts either Coulomb or exchange.
    const double weight = 4*std::abs(jf ? jf : kf);
    double max_weight = weight*qmax*maxdm*maxdm;

    // Sort each angular class by its largest ordinary or derivative bound.
    std::vector<std::vector<GradPair>> groups(jk::ncart(lmax));
    for (int i = 0; i < nbas; ++i)
    for (int j = 0; j <= i; ++j) {
        GradPair pair{};
        pair.q0 = q[i*(i+1)+2*j];
        pair.q = std::max(pair.q0, q[i*(i+1)+2*j+1]);
        if (pair.q*max_weight < tol) continue;
        int u = i, v = j;
        if (shells[u].l < shells[v].l) std::swap(u, v);
        const auto& a = shells[u];
        const auto& b = shells[v];
        pair.a = u;
        pair.b = v;
        pair.k0 = a.start;
        pair.l0 = b.start;
        pair.atom_c = a.atom;
        pair.atom_d = b.atom;
        pair.gamma = 2*a.alpha;
        pair.p = a.alpha + b.alpha;
        double r2 = 0;
        for (int x = 0; x < 3; ++x) {
            pair.ab[x] = a.r[x]-b.r[x];
            pair.pa[x] = -pair.ab[x]*b.alpha/pair.p;
            pair.center[x] = a.r[x]+pair.pa[x];
            r2 += pair.ab[x]*pair.ab[x];
        }
        pair.pref = jk::kSqrt2Pi52 * a.coeff*b.coeff / pair.p
                  * std::exp(-a.alpha*b.alpha/pair.p*r2) * (i == j ? .5 : 1.);
        pair.dq = norm[i*nbas+j];
        groups[a.l*(a.l+1)/2+b.l].push_back(pair);
    }
    const auto& cart = jk::get_cart_lists();
    std::vector<std::vector<GradCart>> indices(groups.size());
    for (int la = 0; la <= lmax; ++la)
    for (int lb = 0; lb <= la; ++lb)
    for (int i = 0; i < jk::ncart(la); ++i)
    for (int j = 0; j < jk::ncart(lb); ++j) {
        auto& a = cart[la];
        auto& b = cart[lb];
        GradCart ij{i,j,{a.lx[i],a.ly[i],a.lz[i]}, {b.lx[j],b.ly[j],b.lz[j]}};
        for (int x = 0; x < 3; ++x)
            ij.off[x] = ij.ia[x]+ij.ib[x]*(la+lb+2);
        indices[la*(la+1)/2+lb].push_back(ij);
    }
    // Keep ket pairs contiguous in descending bound order. Group bra
    // primitives by their shared density block, strongest bound first.
    struct Row { int cls, first, count; double q0; };
    std::vector<Row> rows;
    std::vector<GradPair*> bras;
    for (int cls = 0; cls < int(groups.size()); ++cls) {
        auto& group = groups[cls];
        std::sort(group.begin(), group.end(), [](const GradPair& a, const GradPair& b) {
            return a.q > b.q;
        });
        // A derivative can act on either pair. Sorting by q makes the
        // derivative bound monotone, but q0 can still increase. The suffix
        // maximum bounds the ordinary partner for the whole remaining tail.
        double suffix = 0.;
        for (auto it = group.rbegin(); it != group.rend(); ++it)
            it->suffix = suffix = std::max(suffix, it->q0);
        int first = bras.size();
        for (auto& pair : group) bras.push_back(&pair);
        std::sort(bras.begin()+first, bras.end(), [](const GradPair* a, const GradPair* b) {
            if (a->k0 != b->k0) return a->k0 < b->k0;
            if (a->l0 != b->l0) return a->l0 < b->l0;
            return a->q > b->q;
        });
        // The first primitive has the largest q in its row. Track the
        // largest q0 separately so one screen covers every bra primitive.
        for (int i = first, end; i < int(bras.size()); i = end) {
            end = i;
            double q0 = 0.;
            do {
                bras[end]->row = rows.size();
                q0 = std::max(q0, bras[end]->q0);
                ++end;
            } while (end < int(bras.size()) && bras[end]->k0 == bras[i]->k0
                     && bras[end]->l0 == bras[i]->l0);
            rows.push_back({cls,i,end-i,q0});
        }
    }
    auto table = ratio && lmax >= 2 ? jk::mixed_table(2*lmax+1, ratio) : nullptr;
    const jk::RangeSeparation op{omega, ratio, table.get()};
    #pragma omp parallel reduction(+:grad[:3*natm])
    {
        // Bound grad_rys storage by three axes, two raised pair dimensions,
        // at most 2*lmax+1 roots and the b,d powers after horizontal transfer.
        // The four density panels ik, il, jk, jl follow g for each spin.
        int size = 3*(2*lmax+2)*(2*lmax+2)*(2*lmax+1);
        static thread_local md::Buffer<Vec> scratch;
        int ng = size*(lmax+1)*(lmax+1);
        Vec* g = scratch.get(ng + 4*nspin*jk::ncart(lmax)*jk::ncart(lmax));
        #pragma omp for schedule(dynamic)
        for (int row = 0; row < int(rows.size()); ++row) {
            int index = rows.size()-1-row;
            auto [cls, first, nprim, q0] = rows[index];
            const auto& ij = *bras[first];
            int i = ij.a, j = ij.b;
            double bound = weight*(jf ? ij.dq*maxdm : rowmax[i]*rowmax[j]);
            for (int ket = 0; ket <= cls; ++ket) {
                const GradPair* batch[kSimdW];
                int end = groups[ket].size();
                for (int h = 0; h < end;) {
                    int count = 0;
                    for (; h < end && count < kSimdW; ++h) {
                        const auto& kl = groups[ket][h];
                        if (std::max(ij.q*kl.suffix, q0*kl.q)*bound < tol) {
                            end = h;
                            break;
                        }
                        if (kl.row > index) continue;
                        int k = kl.a, l = kl.b;
                        // Moving all four functions together leaves the integral unchanged.
                        if (ij.atom_c == ij.atom_d && ij.atom_c == kl.atom_c
                            && ij.atom_c == kl.atom_d) continue;
                        double dd = jf ? ij.dq*kl.dq
                                       : .5*(norm[i*nbas+k]*norm[j*nbas+l]
                                           + norm[i*nbas+l]*norm[j*nbas+k]);
                        if (weight*std::max(ij.q*kl.q0, q0*kl.q)*dd < tol) continue;
                        batch[count++] = &kl;
                    }
                    if (count)
                        contract_grad(grad, shells.data(), bras.data()+first, nprim, batch,
                                      count, dm, total, nao, nspin, jf, kf, g, g+ng, indices[cls], op);
                }
            }
        }
    }
}

} // namespace MD_SIMD
