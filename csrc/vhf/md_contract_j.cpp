#include <utility>
#include "md_r.h"

namespace MD_SIMD {

constexpr int md_cutoff[] = {45, 45, 45, 48, 51, 53, 56};
static_assert(md_cutoff[6]*16 < jk_tables::kBoysGridPts);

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

template<int L>
static inline __attribute__((always_inline)) void recurrence(Vec *rt, Vec *boys, Vec *pq)
{
        rt[0] = boys[0];
        if constexpr (L > 0) {
                Vec prev[hermite_count(L-1)];
                recurrence<L-1>(prev, boys+1, pq);
                if constexpr (L == 1) iter_Rt_1_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 2) iter_Rt_2_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 3) iter_Rt_3_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 4) iter_Rt_4_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 5) iter_Rt_5_simd(rt, prev, pq[0], pq[1], pq[2]);
                if constexpr (L == 6) iter_Rt_6_simd(rt, prev, pq[0], pq[1], pq[2]);
        }
}

template<int L, int K>
static __attribute__((noinline)) void fixed_row(MDPair *bra, int n, int last, Vec *__restrict__ ket, Vec *__restrict__ ket_j,
                      double *rho, double *jvec)
{
        constexpr int N = L+K;
        Vec r[hermite_count(L)], j[hermite_count(L)] = {};
        for (int k = 0; k < hermite_count(L); ++k) r[k] = v_set1(rho[bra->loc+k]);
        Vec a = v_set1(bra->a);
        for (int i = 0; i < n; i += kSimdW, ket += hermite_count(K)+4, ket_j += hermite_count(K)) {
                Vec pq[3];
                for (int k = 0; k < 3; ++k) pq[k] = v_set1(bra->r[k]) - ket[k+1];
                Vec y = a + ket[0];
                Vec r2 = pq[0]*pq[0] + pq[1]*pq[1] + pq[2]*pq[2];
                // Beyond the order-dependent cutoff, t^(m+1/2)*F_m(t)
                // is constant to double precision for each required m.
                constexpr int end = md_cutoff[N];
                Vec tail = r2 * (1./end);
                auto far = v_cmp_ge(tail, y);
                y = v_max(y, tail);
                Vec theta = v_rcp(y);
#if JK_SIMD_WIDTH == 8
                Vec fac = v_set1(jk::k2Pi52)*v_rsqrt(y);
#else
                Vec fac = v_set1(jk::k2Pi52)*v_sqrt(theta);
#endif
                if (i+kSimdW > last) {
                        for (int lane = 0; lane < kSimdW; ++lane)
                                fac[lane] *= i+lane < last ? 1. : (i+lane == last ? .5 : 0.);
                }
                Vec boys[N+1], rt[hermite_count(N)];
                if (v_all(far)) {
                        for (int m = 0; m <= N; ++m)
                                boys[m] = v_set1(jk_tables::kBoysGrid[16*end][m]);
                } else {
                        constexpr bool short_row = N == 1 || (N == 2 && kSimdW == 8);
                        eval_boys_grid<N, short_row>(theta*r2, boys);
                }
                for (int m = 0; m <= N; ++m) {
                        boys[m] *= fac;
                        fac *= -2.*theta;
                }
                recurrence<N>(rt, boys, pq);
                contract_all<L,K>(rt, r, ket+4, j, ket_j, std::make_index_sequence<hermite_count(K)>{});
        }
        for (int k = 0; k < hermite_count(L); ++k)
                for (int lane = 0; lane < kSimdW; ++lane)
                        jvec[bra->loc+k] += j[k][lane];
}

static void MD_fixed_row(MDPair *bra, int lket, int n, int last, Vec *ket, Vec *ket_j,
                             double *rho, double *jvec)
{
        switch (bra->l*5+lket) {
        case 0: return fixed_row<0,0>(bra, n, last, ket, ket_j, rho, jvec);
        case 5: return fixed_row<1,0>(bra, n, last, ket, ket_j, rho, jvec);
        case 6: return fixed_row<1,1>(bra, n, last, ket, ket_j, rho, jvec);
        case 10: return fixed_row<2,0>(bra, n, last, ket, ket_j, rho, jvec);
        case 11: return fixed_row<2,1>(bra, n, last, ket, ket_j, rho, jvec);
        case 12: return fixed_row<2,2>(bra, n, last, ket, ket_j, rho, jvec);
        case 15: return fixed_row<3,0>(bra, n, last, ket, ket_j, rho, jvec);
        case 16: return fixed_row<3,1>(bra, n, last, ket, ket_j, rho, jvec);
        case 17: return fixed_row<3,2>(bra, n, last, ket, ket_j, rho, jvec);
        case 18: return fixed_row<3,3>(bra, n, last, ket, ket_j, rho, jvec);
        case 20: return fixed_row<4,0>(bra, n, last, ket, ket_j, rho, jvec);
        case 21: return fixed_row<4,1>(bra, n, last, ket, ket_j, rho, jvec);
        case 22: return fixed_row<4,2>(bra, n, last, ket, ket_j, rho, jvec);
        }
}

// Process two ket components together to reuse the bra density and
// potential. The last component of an odd length uses the same loop.
static inline __attribute__((always_inline))
void contract(int width, int nf, const Vec *__restrict__ rt, const uint16_t *__restrict__ idx,
              const Vec *__restrict__ r, const Vec *__restrict__ s,
              Vec *__restrict__ j, Vec *__restrict__ k)
{
        Vec sums[2][4] = {0};
        int i = 0;
        for (; i+3 < nf; i += 4) {
                for (int m = 0; m < 4; ++m) {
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
                Vec sum = (sums[q][0]+sums[q][1]) + (sums[q][2]+sums[q][3]);
                for (int m = i; m < nf; ++m) {
                        Vec w = rt[idx[q*nf+m]];
                        sum += w * r[m];
                        j[m] += w * s[q];
                }
                k[q] += sum;
        }
}

void MD_j_row(MDPair *bra, int lket, int n, int last, Vec *ket, Vec *ket_j,
              double *rho, double *jvec, Vec *buf, const uint16_t *idx)
{
        int l = bra->l;
        if (l <= 3 || (l == 4 && lket <= 2)) {
                MD_fixed_row(bra, lket, n, last, ket, ket_j, rho, jvec);
                return;
        }
        int nf = (l+1)*(l+2)*(l+3)/6;
        int nk = (lket+1)*(lket+2)*(lket+3)/6;
        Vec *rt = buf + hermite_count(l+lket);
        Vec *r = rt + hermite_count(l+lket);
        Vec *j = r + nf;
        for (int k = 0; k < nf; ++k) {
                r[k] = v_set1(rho[bra->loc+k]);
                j[k] = v_zero();
        }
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
                for (; k+1 < nk; k += 2)
                        contract(2, nf, rt, idx+k*nf, r, ket+4+k, j, ket_j+k);
                if (k < nk)
                        contract(1, nf, rt, idx+k*nf, r, ket+4+k, j, ket_j+k);
        }
        for (int k = 0; k < nf; ++k)
                for (int lane = 0; lane < kSimdW; ++lane)
                        jvec[bra->loc+k] += j[k][lane];
}

} // namespace MD_SIMD
