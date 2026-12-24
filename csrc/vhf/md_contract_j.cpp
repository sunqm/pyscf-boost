#include <utility>
#include "md_r.h"

namespace MD_SIMD {

struct Index { int x, y, z; };

constexpr Index xyz(int l, int i)
{
        int x = 0, y = 0;
        while (i >= (l-x+1)*(l-x+2)/2) {
                i -= (l-x+1)*(l-x+2)/2;
                ++x;
        }
        while (i >= l-x-y+1) {
                i -= l-x-y+1;
                ++y;
        }
        return {x, y, i};
}

template<int L, int K, int J, size_t... I>
static inline __attribute__((always_inline)) void contract(Vec *rt, Vec *r, Vec *s,
                                                          Vec *j, Vec *k, std::index_sequence<I...>)
{
        constexpr auto q = xyz(K,J);
        Vec odd_sum = v_zero();
        auto term = [&](auto idx) __attribute__((always_inline)) {
                constexpr int i = decltype(idx)::value;
                constexpr auto p = xyz(L,i);
                constexpr int t = md::hermite_offset(L+K,p.x+q.x,p.y+q.y,p.z+q.z);
                Vec v = rt[t];
                j[i] += v * s[J];
                if constexpr (L >= 2 && i%2) odd_sum += v * r[i];
                else k[J] += v * r[i];
        };
        (term(std::integral_constant<int,I>{}), ...);
        if constexpr (L >= 2) k[J] += odd_sum;
}

template<int L, int K, size_t... J>
static inline __attribute__((always_inline)) void contract_all(Vec *rt, Vec *r, Vec *s,
                                                             Vec *j, Vec *k, std::index_sequence<J...>)
{
        (contract<L,K,J>(rt, r, s, j, k, std::make_index_sequence<hermite_count(L)>{}), ...);
}

// Offsets of the symmetric derivative tensors in a packed Hermite row.
template<int L>
inline constexpr auto form_idx = [] {
        struct { int d[3], h[3][3], t[3][3][3]; } idx{};
        auto offset = [](int a, int b = -1, int c = -1) {
                return md::hermite_offset(L, (a==0)+(b==0)+(c==0),
                                             (a==1)+(b==1)+(c==1),
                                             (a==2)+(b==2)+(c==2));
        };
        for (int a = 0; a < 3; ++a) {
                idx.d[a] = offset(a);
                if constexpr (L >= 2)
                for (int b = 0; b < 3; ++b) {
                        idx.h[a][b] = offset(a,b);
                        if constexpr (L == 3)
                        for (int c = 0; c < 3; ++c) idx.t[a][b][c] = offset(a,b,c);
                }
        }
        return idx;
}();

// Contract the source first. For a quadratic source the potential is
// F0*r0 + F1*(P.r1 + trace(H)/2) + F2*(P.H.P)/2, with H its Hessian.
// The cubic adds its trace to the F2 coefficient and its value to F3.
// Differentiate using dFm/dP_i = P_i F(m+1) for the scaled Boys values.
template<int L, int K>
static inline __attribute__((always_inline))
void contract_form(Vec *boys, Vec *pq, Vec *r, Vec *v)
{
        constexpr auto src = form_idx<L>;
        constexpr auto dst = form_idx<K>;
        auto dot = [&](Vec *x) { return pq[0]*x[0] + pq[1]*x[1] + pq[2]*x[2]; };
        auto hess = [&](int a, int b) { return (a == b ? 2. : 1.) * r[src.h[a][b]]; };
        auto third = [&](int a, int b, int c) {
                double weight = a == b && a == c ? 6. : (a == b || b == c || a == c ? 2. : 1.);
                return weight*r[src.t[a][b][c]];
        };
        Vec linear = pq[0]*r[src.d[0]] + pq[1]*r[src.d[1]] + pq[2]*r[src.d[2]];
        Vec grad[3], quad, d3[3], h3[3][3], cubic;
        if constexpr (L >= 2) {
                linear += r[src.h[0][0]] + r[src.h[1][1]] + r[src.h[2][2]];
                #pragma GCC unroll 3
                for (int a = 0; a < 3; ++a) {
                        grad[a] = pq[a]*r[src.h[a][a]];
                        #pragma GCC unroll 3
                        for (int b = 0; b < 3; ++b) grad[a] += pq[b]*r[src.h[a][b]];
                }
                quad = .5*dot(grad);
        }
        if constexpr (L == 3) {
                #pragma GCC unroll 3
                for (int a = 0; a < 3; ++a)
                #pragma GCC unroll 3
                for (int b = 0; b <= a; ++b)
                        h3[a][b] = h3[b][a] = pq[0]*third(a,b,0) + pq[1]*third(a,b,1) + pq[2]*third(a,b,2);
                #pragma GCC unroll 3
                for (int a = 0; a < 3; ++a) {
                        d3[a] = .5*dot(h3[a]);
                        grad[a] += .5*(third(a,0,0)+third(a,1,1)+third(a,2,2));
                        quad += .5*h3[a][a];
                }
                cubic = (1./3.)*dot(d3);
        }
        Vec t[K+1], w[K][3];
        #pragma GCC unroll 4
        for (int m = 0; m <= K; ++m) {
                // Order zero feeds only the corresponding output, so include
                // its old value in the first multiply-add.
                t[m] = boys[m]*r[0];
                if (m == 0) t[m] += v[0];
                t[m] += boys[m+1]*linear;
                if constexpr (L >= 2) t[m] += boys[m+2]*quad;
                if constexpr (L == 3) t[m] += boys[m+3]*cubic;
        }
        #pragma GCC unroll 4
        for (int m = 0; m < K; ++m)
        #pragma GCC unroll 3
        for (int a = 0; a < 3; ++a) {
                w[m][a] = boys[m+1]*r[src.d[a]];
                if (m == 0) w[m][a] += v[dst.d[a]];
                if constexpr (L >= 2) w[m][a] += boys[m+2]*grad[a];
                if constexpr (L == 3) w[m][a] += boys[m+3]*d3[a];
        }
        v[0] = t[0];
        Vec u[3], e[3][3];
        #pragma GCC unroll 3
        for (int a = 0; a < 3; ++a) {
                v[dst.d[a]] = pq[a]*t[1] + w[0][a];
                if constexpr (K >= 2) {
                        u[a] = pq[a]*t[2] + w[1][a];
                        #pragma GCC unroll 3
                        for (int b = 0; b <= a; ++b) {
                                Vec z = v[dst.h[a][b]] + pq[b]*u[a] + pq[a]*w[1][b];
                                if constexpr (L >= 2) z += boys[2]*hess(a,b);
                                if constexpr (L == 3) z += boys[3]*h3[a][b];
                                v[dst.h[a][b]] = z;
                        }
                        v[dst.h[a][a]] += t[1];
                }
        }
        if constexpr (K == 3) {
                #pragma GCC unroll 3
                for (int a = 0; a < 3; ++a)
                #pragma GCC unroll 3
                for (int b = 0; b <= a; ++b) {
                        e[a][b] = v_zero();
                        if constexpr (L >= 2) e[a][b] = boys[3]*hess(a,b);
                        if constexpr (L == 3) e[a][b] += boys[4]*h3[a][b];
                        Vec z = pq[b]*(pq[a]*t[3] + w[2][a]) + pq[a]*w[2][b] + e[a][b];
                        #pragma GCC unroll 3
                        for (int c = 0; c <= b; ++c) {
                                Vec y = v[dst.t[a][b][c]] + pq[c]*z;
                                y += pq[a]*(pq[b]*w[2][c] + e[b][c]) + pq[b]*e[a][c];
                                if (a == b) y += u[c];
                                if (a == c) y += u[b];
                                if (b == c) y += u[a];
                                if constexpr (L == 3) y += boys[3]*third(a,b,c);
                                v[dst.t[a][b][c]] = y;
                        }
                }
        }
}

// Contract the last recurrence for a first-order ket directly. For each
// axis d, R(i+e_d) = pq[d] U(i) + i[d] U(i-e_d), where U starts at F1.
template<int L, size_t... I>
static inline __attribute__((always_inline))
void contract_first(Vec *boys, Vec *pq, Vec *r, Vec *s, Vec *j, Vec *k,
                    std::index_sequence<I...>)
{
        Vec dot = pq[0]*s[3] + pq[1]*s[2] + pq[2]*s[1];
        Vec rt[hermite_count(L)], u[hermite_count(L)];
        recurrence<L>(rt, boys, pq);
        recurrence<L>(u, boys+1, pq);
        Vec sum = v_zero();
        auto term = [&](auto idx) __attribute__((always_inline)) {
                constexpr int i = decltype(idx)::value;
                constexpr auto p = xyz(L,i);
                j[i] += rt[i] * s[0] + dot * u[i];
                k[0] += rt[i] * r[i];
                sum += u[i] * r[i];
                auto shift = [&](int q, Vec v) __attribute__((always_inline)) {
                        j[i] += v * s[q];
                        k[q] += v * r[i];
                };
                if constexpr (p.x != 0) shift(3, p.x * u[md::hermite_offset(L,p.x-1,p.y,p.z)]);
                if constexpr (p.y != 0) shift(2, p.y * u[md::hermite_offset(L,p.x,p.y-1,p.z)]);
                if constexpr (p.z != 0) shift(1, p.z * u[i-1]);
        };
        (term(std::integral_constant<int,I>{}), ...);
        for (int d = 0; d < 3; ++d) k[3-d] += pq[d] * sum;
}

template<int L, int K>
static __attribute__((noinline)) void fixed_row(MDPair *bra, int n, int last, int to_bra, int to_ket, Vec *__restrict__ ket, Vec *__restrict__ ket_j,
                      double *rho, double *jvec)
{
        constexpr int N = L+K;
        Vec r[hermite_count(L)], j[hermite_count(L)] = {};
        for (int k = 0; k < hermite_count(L); ++k) r[k] = v_set1(rho[bra->loc+k]);
        Vec a = v_set1(bra->a);
        constexpr int nk = hermite_count(K);
        auto prepare = [&](Vec *ket, Vec *pq) __attribute__((always_inline)) {
                for (int k = 0; k < 3; ++k) pq[k] = v_set1(bra->r[k]) - ket[k+1];
                Vec r2 = pq[0]*pq[0] + pq[1]*pq[1] + pq[2]*pq[2];
                return BoysScale<N>(r2, a + ket[0]);
        };
        auto accumulate = [&](int i, Vec *ket, Vec *ket_j, Vec *pq, const BoysScale<N> &scale, Vec fac)
                              __attribute__((always_inline)) {
                Vec boys[N+1], rt[hermite_count(N)];
                scale.eval(boys);
                for (int m = 0; m <= N; ++m) {
                        boys[m] *= fac;
                        fac *= -2.*scale.inv;
                }
                if constexpr (K > 0 && L <= 3) {
                        if (i < to_bra) contract_form<K,L>(boys, pq, ket+4, j);
                        if (i < to_ket) contract_form<L,K>(boys, pq, r, ket_j);
                } else if constexpr (K == 1) {
                        contract_first<L>(boys, pq, r, ket+4, j, ket_j,
                                          std::make_index_sequence<hermite_count(L)>{});
                } else {
                        recurrence<N>(rt, boys, pq);
                        // Keep ket sums live across bra components. For equal orders
                        // this pays off only with the larger AVX-512 register file.
                        if constexpr (K > 0 && (L > K || kSimdW == 8))
                                contract_all<K,L>(rt, ket+4, r, ket_j, j, std::make_index_sequence<hermite_count(L)>{});
                        else
                                contract_all<L,K>(rt, r, ket+4, j, ket_j, std::make_index_sequence<hermite_count(K)>{});
                }
        };
        int i = 0;
        if constexpr (N <= 1 || (N <= 4 && kSimdW == 4)) {
                for (; i+2*kSimdW <= std::min(n, last); i += 2*kSimdW, ket += 2*(nk+4), ket_j += 2*nk) {
                        Vec pq[3], pq2[3];
                        auto first = prepare(ket, pq);
                        auto second = prepare(ket+nk+4, pq2);
                        accumulate(i, ket, ket_j, pq, first, v_set1(jk::k2Pi52)*first.root);
                        accumulate(i+kSimdW, ket+nk+4, ket_j+nk, pq2, second, v_set1(jk::k2Pi52)*second.root);
                }
        }
        for (; i < n; i += kSimdW, ket += nk+4, ket_j += nk) {
                Vec pq[3];
                auto scale = prepare(ket, pq);
                Vec fac = v_set1(jk::k2Pi52)*scale.root;
                if (i+kSimdW > last) {
                        for (int lane = 0; lane < kSimdW; ++lane)
                                fac[lane] *= i+lane < last ? 1. : (i+lane == last ? .5 : 0.);
                }
                accumulate(i, ket, ket_j, pq, scale, fac);
        }
        for (int k = 0; k < hermite_count(L); ++k)
                for (int lane = 0; lane < kSimdW; ++lane)
                        jvec[bra->loc+k] += j[k][lane];
}

static void MD_fixed_row(MDPair *bra, int lket, int n, int last, int to_bra, int to_ket, Vec *ket, Vec *ket_j,
                             double *rho, double *jvec)
{
        switch (bra->l*5+lket) {
        case 0: return fixed_row<0,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 5: return fixed_row<1,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 6: return fixed_row<1,1>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 10: return fixed_row<2,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 11: return fixed_row<2,1>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 12: return fixed_row<2,2>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 15: return fixed_row<3,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 16: return fixed_row<3,1>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 17: return fixed_row<3,2>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 18: return fixed_row<3,3>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 20: return fixed_row<4,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 21: return fixed_row<4,1>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 22: return fixed_row<4,2>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        }
}

// Reuse each bra load across up to four ket components. Keep eight
// independent partial sums for the main loop on both ISAs.
template<int width>
static inline __attribute__((always_inline))
void contract(int nf, const Vec *__restrict__ rt, const uint16_t *__restrict__ idx,
              const double *__restrict__ r, const Vec *__restrict__ s,
              Vec *__restrict__ j, Vec *__restrict__ k)
{
        constexpr int step = width == 4 ? 2 : 4;
        Vec sums[width][step] = {0};
        int i = 0;
        for (; i+step <= nf; i += step) {
                for (int m = 0; m < step; ++m) {
                        Vec v = j[i+m];
                        for (int q = 0; q < width; ++q) {
                                Vec w = rt[idx[q*nf+i+m]];
                                sums[q][m] += w * r[i+m];
                                v += w * s[q];
                        }
                        j[i+m] = v;
                }
        }
        for (int q = 0; q < width; ++q) {
                Vec sum = sums[q][0] + sums[q][1];
                if constexpr (step == 4) sum += sums[q][2] + sums[q][3];
                for (int m = i; m < nf; ++m) {
                        Vec w = rt[idx[q*nf+m]];
                        sum += w * r[m];
                        j[m] += w * s[q];
                }
                k[q] += sum;
        }
}

// L = bra->l and K = lket are sums of two shell orders, L >= K.
// Limit specialization to small rows to contain generated code size.
//
// L, K                        Contraction
// L <= 4, K == 0              fixed recurrence
// L <= 3, 1 <= K <= L         contract_form per surviving direction
// L == 4, K == 1              contract_first
// L == 4, K == 2              fixed recurrence
// remaining rows              shared R tensor indexed by idx
//
// n covers the union of both directions. Only contract_form can stop
// them independently at SIMD block boundaries. last is the diagonal
// lane index relative to this tile and may lie beyond the row.
void MD_j_row(MDPair *bra, int lket, int n, int last, int to_bra, int to_ket, Vec *ket, Vec *ket_j,
              double *rho, double *jvec, Vec *buf, const uint16_t *idx)
{
        int l = bra->l;
        if (l <= 3 || (l == 4 && lket <= 2)) {
                MD_fixed_row(bra, lket, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
                return;
        }
        int nf = (l+1)*(l+2)*(l+3)/6;
        int nk = (lket+1)*(lket+2)*(lket+3)/6;
        Vec *rt = buf + hermite_count(l+lket);
        const double *r = rho + bra->loc;
        Vec *j = rt + hermite_count(l+lket);
        std::fill_n(j, nf, v_zero());
        Vec a = v_set1(bra->a);
        for (int i = 0; i < n; i += kSimdW, ket += nk+4, ket_j += nk) {
                Vec pq[3];
                for (int k = 0; k < 3; ++k) pq[k] = v_set1(bra->r[k]) - ket[k+1];
                Vec b = ket[0];
                Vec theta = v_rcp(a+b);
                Vec fac = v_set1(jk::k2Pi52) * v_rsqrt(a+b);
                // The diagonal contributes through both the bra and ket updates.
                if (i+kSimdW > last) {
                        for (int lane = 0; lane < kSimdW; ++lane)
                                fac[lane] *= i+lane < last ? 1. : (i+lane == last ? .5 : 0.);
                }
                get_R_tensor_simd(rt, l+lket, theta, fac, pq, buf);
                int k = 0;
                for (; k+3 < nk; k += 4)
                        contract<4>(nf, rt, idx+k*nf, r, ket+4+k, j, ket_j+k);
                for (; k+1 < nk; k += 2)
                        contract<2>(nf, rt, idx+k*nf, r, ket+4+k, j, ket_j+k);
                if (k < nk)
                        contract<1>(nf, rt, idx+k*nf, r, ket+4+k, j, ket_j+k);
        }
        for (int k = 0; k < nf; ++k)
                for (int lane = 0; lane < kSimdW; ++lane)
                        jvec[bra->loc+k] += j[k][lane];
}

} // namespace MD_SIMD
