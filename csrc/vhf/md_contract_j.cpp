#include <type_traits>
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
static inline __attribute__((always_inline))
void contract(Vec *rt, Vec *r, Vec *s, Vec *j, Vec *k, std::index_sequence<I...>)
{
        constexpr auto q = xyz(K,J);
        Vec odd_sum = v_zero();
        // integral_constant makes each Hermite index a compile-time value.
        // The compiler can resolve the tensor offset and split the longer
        // ket reduction into two independent FMA chains without a lane test.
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
static inline __attribute__((always_inline))
void contract_all(Vec *rt, Vec *r, Vec *s, Vec *j, Vec *k, std::index_sequence<J...>)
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
template<int L, int K, class V>
static inline __attribute__((always_inline))
void contract_form(V *boys, V *pq, const V *r, V *v)
{
        constexpr auto src = form_idx<L>;
        constexpr auto dst = form_idx<K>;
        // Match constants to the SIMD lane type. In particular, 1.f/3
        // would lose precision before the FP64 cubic contraction. Strip
        // the const reference from the indexed source lane.
        using Scalar = std::decay_t<decltype(r[0][0])>;
        auto dot = [&](V *x) { return pq[0]*x[0] + pq[1]*x[1] + pq[2]*x[2]; };
        auto hess = [&](int a, int b) { return Scalar(a == b ? 2. : 1.) * r[src.h[a][b]]; };
        auto third = [&](int a, int b, int c) {
                Scalar weight = a == b && a == c ? 6. : (a == b || b == c || a == c ? 2. : 1.);
                return weight*r[src.t[a][b][c]];
        };
        V linear = pq[0]*r[src.d[0]] + pq[1]*r[src.d[1]] + pq[2]*r[src.d[2]];
        V grad[3], quad, d3[3], h3[3][3], cubic;
        if constexpr (L >= 2) {
                linear += r[src.h[0][0]] + r[src.h[1][1]] + r[src.h[2][2]];
                #pragma GCC unroll 3
                for (int a = 0; a < 3; ++a) {
                        grad[a] = pq[a]*r[src.h[a][a]];
                        #pragma GCC unroll 3
                        for (int b = 0; b < 3; ++b) grad[a] += pq[b]*r[src.h[a][b]];
                }
                quad = Scalar(.5)*dot(grad);
        }
        if constexpr (L == 3) {
                #pragma GCC unroll 3
                for (int a = 0; a < 3; ++a)
                #pragma GCC unroll 3
                for (int b = 0; b <= a; ++b)
                        h3[a][b] = h3[b][a] = pq[0]*third(a,b,0) + pq[1]*third(a,b,1) + pq[2]*third(a,b,2);
                #pragma GCC unroll 3
                for (int a = 0; a < 3; ++a) {
                        d3[a] = Scalar(.5)*dot(h3[a]);
                        grad[a] += Scalar(.5)*(third(a,0,0)+third(a,1,1)+third(a,2,2));
                        quad += Scalar(.5)*h3[a][a];
                }
                cubic = Scalar(1./3.)*dot(d3);
        }
        V t[K+1], w[K][3];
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
        V u[3], e[3][3];
        #pragma GCC unroll 3
        for (int a = 0; a < 3; ++a) {
                v[dst.d[a]] = pq[a]*t[1] + w[0][a];
                if constexpr (K >= 2) {
                        u[a] = pq[a]*t[2] + w[1][a];
                        #pragma GCC unroll 3
                        for (int b = 0; b <= a; ++b) {
                                V z = v[dst.h[a][b]] + pq[b]*u[a] + pq[a]*w[1][b];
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
                        e[a][b] = V{};
                        if constexpr (L >= 2) e[a][b] = boys[3]*hess(a,b);
                        if constexpr (L == 3) e[a][b] += boys[4]*h3[a][b];
                        V z = pq[b]*(pq[a]*t[3] + w[2][a]) + pq[a]*w[2][b] + e[a][b];
                        #pragma GCC unroll 3
                        for (int c = 0; c <= b; ++c) {
                                V y = v[dst.t[a][b][c]] + pq[c]*z;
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

// Each row holds 16 interval midpoints in one AVX-512 or two AVX2 registers.
// Orders 0-2 use degree five on [0,16]. Folding the denominator at 16
// omits less than 6e-6 of F2. Orders 3-6 use degree N+3 on [0,4*(N+2)].
template<int N>
struct FloatBoysTable {
        static constexpr int end = N < 3 ? 16 : 4*(N+2);
        // The j-th Taylor term for F_m uses F_(m+j). Include order
        // N + degree for the highest moment, counting from F_0.
        static constexpr int terms = N < 3 ? N+6 : 2*N+4;
        alignas(64) float c[terms][16];

        FloatBoysTable() {
                for (int i = 0; i < 16; ++i) {
                        // Midpoint (i + 1/2)*end/16 on the FP64 grid of spacing 1/32.
                        const int q = (2*i+1)*end;
                        for (int m = 0; m < terms; ++m)
                                c[m][i] = m < 8 ? jk_tables::kBoysGrid[q][m] : jk_tables::kBoysGridMid[q][m-8];
                        // At |dx| = 1/2 the omitted F8*dx^6/6! term of F2
                        // equals (F8/120)*dx^4/4!. F1 uses this same F6
                        // coefficient at degree five. F0 never reads it.
                        if constexpr (N == 1 || N == 2)
                                c[6][i] += jk_tables::kBoysGridMid[q][0] / 120.;
                }
        }
};

// Combine two consecutive ket blocks. Both directions passed the
// precision test in md_driver.cpp. Subtract the same FP64 origin used
// for the packed kets before converting the bra coordinates to float.
template<int L, int K>
static void contract_j_row_fp32(MDPair *p, int n, int last,
                                const F32 *__restrict__ ket, const double *origin, F32 *__restrict__ out,
                                double *rho, double *jvec, int to_bra, int to_ket)
{
        constexpr int W = kFloatWidth;
        constexpr int N = L+K, nk = hermite_count(K);
        static const FloatBoysTable<N> table;
        constexpr int end = table.end, terms = table.terms;
        F32 partial[hermite_count(L)] = {};
        F32 src[hermite_count(L)];
        for (int a = 0; a < hermite_count(L); ++a)
                src[a] = F32{} + float(rho[p->loc+a]);
        float center[3];
        for (int a = 0; a < 3; ++a) center[a] = p->r[a]-origin[a];
        // Start the next block's reciprocal square root before contracting
        // this one. Keeping one contraction body avoids duplicating the
        // Hermite arithmetic for pairs of blocks and the final odd block.
        struct Block { F32 r[3], r2, root; bool far; };
        auto prepare = [&](const F32 *ket) __attribute__((always_inline)) {
                Block block;
                auto &r = block.r;
                for (int a = 0; a < 3; ++a) r[a] = center[a]-ket[a+1];
                F32 r2 = r[0]*r[0]+r[1]*r[1]+r[2]*r[2];
                F32 den = float(p->a)+ket[0];
#ifdef __AVX512F__
                den = _mm512_max_ps(den, r2*(1.f/end));
                F32 root = _mm512_rsqrt14_ps(den);
#else
                den = _mm256_max_ps(den, r2*(1.f/end));
                F32 root = _mm256_rsqrt_ps(den);
#endif
                root *= 1.5f - (.5f*den)*(root*root);
                block.root = root;
                block.r2 = r2;
#ifdef __AVX512F__
                block.far = _mm512_cmp_ps_mask(den, r2*(1.f/end), _CMP_EQ_OQ) == 0xffff;
#else
                block.far = _mm256_movemask_ps(_mm256_cmp_ps(den, r2*(1.f/end), _CMP_EQ_OQ)) == 0xff;
#endif
                return block;
        };
        auto contract = [&](int i, const F32 *ket, F32 *out, Block &block) __attribute__((always_inline)) {
                auto &r = block.r;
                F32 root = block.root;
                F32 inv = root*root;
                F32 y[N+1];
                if (block.far) {
                        // At the folded endpoint all lanes share the same Boys values.
                        for (int m = 0; m <= N; ++m)
                                y[m] = root * float(jk::k2Pi52*jk_tables::kBoysGrid[end*32][m]);
                } else {
                        F32 x = block.r2*inv;
                        F32 f[terms];
#ifdef __AVX512F__
                        __m512i q = _mm512_min_epi32(_mm512_cvttps_epi32(x*(16.f/end)), _mm512_set1_epi32(15));
                        F32 dx = (_mm512_cvtepi32_ps(q)+.5f)*(end/16.f)-x;
                        for (int m = 0; m < terms; ++m)
                                f[m] = _mm512_permutexvar_ps(q, _mm512_load_ps(table.c[m]));
#else
                        __m256i q = _mm256_min_epi32(_mm256_cvttps_epi32(x*(16.f/end)), _mm256_set1_epi32(15));
                        F32 dx = (_mm256_cvtepi32_ps(q)+.5f)*(end/16.f)-x;
                        F32 mask = _mm256_castsi256_ps(_mm256_cmpgt_epi32(q, _mm256_set1_epi32(7)));
                        for (int m = 0; m < terms; ++m) {
                                F32 a = _mm256_permutevar8x32_ps(_mm256_load_ps(table.c[m]), q);
                                F32 b = _mm256_permutevar8x32_ps(_mm256_load_ps(table.c[m]+8), q);
                                f[m] = _mm256_blendv_ps(a, b, mask);
                        }
#endif
                        // With dx = midpoint - x all Taylor coefficients
                        // are positive. Separate even and odd FMA chains.
                        // The two-step jumps use 4!/8! = 1/1680 and
                        // 5!/9! = 1/3024 to reuse dx^4.
                        F32 dx2 = dx*dx;
                        for (int m = 0; m <= N; ++m) {
                                F32 high = f[m+4];
                                if constexpr (N >= 5) high += f[m+8]*(dx2*dx2*(1.f/1680));
                                if constexpr (N >= 3) high += f[m+6]*(dx2*(1.f/30));
                                F32 even = f[m+2] + high*(dx2*(1.f/12));
                                F32 last_odd = f[m+5];
                                if constexpr (N == 6) last_odd += f[m+9]*(dx2*dx2*(1.f/3024));
                                if constexpr (N >= 4) last_odd += f[m+7]*(dx2*(1.f/42));
                                F32 odd = f[m+3] + last_odd*(dx2*(1.f/20));
                                even = f[m] + even*(dx2*.5f);
                                odd = f[m+1] + odd*(dx2*(1.f/6));
                                y[m] = (even + odd*dx)*root*float(jk::k2Pi52);
                        }
                }
                // Only equal pair orders can encounter the diagonal.
                // Both updates see it, so retain one half in each.
                if constexpr (L == K) {
                        if (i+W > last) {
#ifdef __AVX512F__
                                __mmask16 diag = 1u << (last-i);
                                for (int m = 0; m <= N; ++m) {
                                        F32 below = _mm512_maskz_mov_ps(diag-1, y[m]);
                                        y[m] = _mm512_mask_mul_ps(below, diag, y[m], _mm512_set1_ps(.5f));
                                }
#else
                                for (int m = 0; m <= N; ++m)
                                for (int lane = 0; lane < W; ++lane)
                                        y[m][lane] *= i+lane < last ? 1.f : (i+lane == last ? .5f : 0.f);
#endif
                        }
                }
                const F32 step = -2.f*inv;
                F32 scale = step;
                for (int m = 1; m <= N; ++m) {
                        y[m] *= scale;
                        scale *= step;
                }
                if constexpr (K > 0) {
                        if (i < to_bra) contract_form<K,L>(y, r, ket+4, partial);
                        if (i < to_ket) contract_form<L,K>(y, r, src, out);
                } else {
                        const F32 s = ket[4];
                        F32 rt[hermite_count(L)];
                        recurrence<L>(rt, y, r);
                        F32 t = {};
                        for (int a = 0; a < hermite_count(L); ++a) {
                                t += rt[a]*src[a];
                                partial[a] += rt[a]*s;
                        }
                        out[0] += t;
                }
        };
        // Bound FP32 accumulation to 64 terms per lane, or 16 for
        // second and higher derivatives because of cancellation.
        // Stop the lookahead at the chunk boundary before widening.
        constexpr int chunk = W*(L >= 2 ? 16 : 64);
        for (int start = 0; start < n; start += chunk) {
                const int stop = std::min(start+chunk, n);
                auto current = prepare(ket);
                for (int i = start; i < stop; i += W, ket += nk+4, out += nk) {
                        Block next;
                        if (i+W < stop) next = prepare(ket+nk+4);
                        contract(i, ket, out, current);
                        if (i+W < stop) current = next;
                }
                for (int a = 0; a < hermite_count(L); ++a) {
                        jvec[p->loc+a] += v_hsum(widen_lo(partial[a]) + widen_hi(partial[a]));
                        partial[a] = F32{};
                }
        }
}

// The driver visits K <= L <= 3, where L and K are sums of shell
// angular momenta. Four possible ket orders give the key 4*L + K.
// For example, two p-d products select (3,3), key 15, through F6.
void MD_j_row_fp32(MDPair *p, int lket, int n, int last, int to_bra, int to_ket,
                   const F32 *ket, const double *origin, F32 *out, double *rho, double *jvec)
{
        switch (4*p->l+lket) {
        case 0: return contract_j_row_fp32<0,0>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
        case 4: return contract_j_row_fp32<1,0>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
        case 5: return contract_j_row_fp32<1,1>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
        case 8: return contract_j_row_fp32<2,0>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
        case 9: return contract_j_row_fp32<2,1>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
        case 10: return contract_j_row_fp32<2,2>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
        case 12: return contract_j_row_fp32<3,0>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
        case 13: return contract_j_row_fp32<3,1>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
        case 14: return contract_j_row_fp32<3,2>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
        case 15: return contract_j_row_fp32<3,3>(p, n, last, ket, origin, out, rho, jvec, to_bra, to_ket);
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
static __attribute__((noinline))
void contract_j_row_fp64(MDPair *bra, int n, int last, int to_bra, int to_ket,
                         Vec *__restrict__ ket, Vec *__restrict__ ket_j, double *rho, double *jvec)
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
        // As in contract_j_row_fp32, overlap preparation of the next ket block
        // with the current contraction. Keep the diagonal weight on
        // the current block even when it is the only block in the row.
        Vec pq[3];
        auto scale = prepare(ket, pq);
        for (int i = 0; i < n; i += kSimdW, ket += nk+4, ket_j += nk) {
                Vec next[3];
                auto next_scale = scale;
                if (i+kSimdW < n) next_scale = prepare(ket+nk+4, next);
                Vec fac = v_set1(jk::k2Pi52)*scale.root;
                if (i+kSimdW > last) {
                        for (int lane = 0; lane < kSimdW; ++lane)
                                fac[lane] *= i+lane < last ? 1. : (i+lane == last ? .5 : 0.);
                }
                accumulate(i, ket, ket_j, pq, scale, fac);
                if (i+kSimdW < n) {
                        scale = next_scale;
                        for (int k = 0; k < 3; ++k) pq[k] = next[k];
                }
        }
        for (int k = 0; k < hermite_count(L); ++k)
                jvec[bra->loc+k] += v_hsum(j[k]);
}

static void dispatch_j_row_fp64(MDPair *bra, int lket, int n, int last, int to_bra, int to_ket,
                                Vec *ket, Vec *ket_j, double *rho, double *jvec)
{
        switch (bra->l*5+lket) {
        case 0: return contract_j_row_fp64<0,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 5: return contract_j_row_fp64<1,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 6: return contract_j_row_fp64<1,1>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 10: return contract_j_row_fp64<2,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 11: return contract_j_row_fp64<2,1>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 12: return contract_j_row_fp64<2,2>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 15: return contract_j_row_fp64<3,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 16: return contract_j_row_fp64<3,1>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 17: return contract_j_row_fp64<3,2>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 18: return contract_j_row_fp64<3,3>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 20: return contract_j_row_fp64<4,0>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 21: return contract_j_row_fp64<4,1>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
        case 22: return contract_j_row_fp64<4,2>(bra, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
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
void MD_j_row_fp64(MDPair *bra, int lket, int n, int last, int to_bra, int to_ket,
                   Vec *ket, Vec *ket_j, double *rho, double *jvec, Vec *buf, const uint16_t *idx)
{
        int l = bra->l;
        if (l <= 3 || (l == 4 && lket <= 2)) {
                dispatch_j_row_fp64(bra, lket, n, last, to_bra, to_ket, ket, ket_j, rho, jvec);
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
                jvec[bra->loc+k] += v_hsum(j[k]);
}

} // namespace MD_SIMD
