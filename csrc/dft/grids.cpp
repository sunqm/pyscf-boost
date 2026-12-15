#include "dispatch.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <omp.h>
#include <cstdint>
#include <vector>
#include <immintrin.h>

using std::vector;
constexpr int B = DFT_PANEL_SIZE;

#ifdef __AVX512F__
using BVec = __m512d;
constexpr int BLANES = 8;
static inline BVec bload(const double *p) { return _mm512_loadu_pd(p); }
static inline void bstore(double *p, BVec v) { _mm512_storeu_pd(p, v); }
static inline BVec bset1(double x) { return _mm512_set1_pd(x); }
static inline BVec bmax(BVec a, BVec b) { return _mm512_max_pd(a, b); }
static inline BVec bmin(BVec a, BVec b) { return _mm512_min_pd(a, b); }
static inline BVec bfma(BVec a, BVec b, BVec c) { return _mm512_fmadd_pd(a, b, c); }
static inline BVec bfms(BVec a, BVec b, BVec c) { return _mm512_fmsub_pd(a, b, c); }
static inline BVec bfnma(BVec a, BVec b, BVec c) { return _mm512_fnmadd_pd(a, b, c); }
__attribute__((always_inline)) static inline BVec bsqrt_fast(BVec d) {
    __mmask8 nz = _mm512_cmp_pd_mask(d, bset1(0.0), _CMP_GT_OQ);
    BVec y = _mm512_maskz_rsqrt14_pd(nz, d);
    BVec t = d * y;
    // sqrt(d) = t / sqrt(1-e). With the 14-bit seed, the omitted
    // fourth-order term is smaller than 7e-17 for positive distances.
    BVec e = bfnma(t, y, bset1(1.0));
    BVec c = bfma(e, bset1(5./16), bset1(3./8));
    return bfma(t * e, bfma(e, c, bset1(0.5)), t);
}
static inline double bhmax(BVec v) { return _mm512_reduce_max_pd(v); }
static inline double bhmin(BVec v) { return _mm512_reduce_min_pd(v); }
static inline bool bany_gt(const double *a, const double *b) {
    __mmask8 m = 0;
    for (int k = 0; k < B; k += 8)
        m |= _mm512_cmp_pd_mask(_mm512_loadu_pd(a + k), _mm512_loadu_pd(b + k), _CMP_GT_OQ);
    return m != 0;
}
static inline bool bvec_any_gt(BVec a, BVec b) {
    return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ) != 0;
}
static inline bool bvec2_any_gt(BVec a0, BVec a1, BVec t0, BVec t1) {
    return (_mm512_cmp_pd_mask(a0, t0, _CMP_GT_OQ) |
            _mm512_cmp_pd_mask(a1, t1, _CMP_GT_OQ)) != 0;
}
using IVec = __m512i;
constexpr int HILB_W = 16;
static inline IVec iv_set1_32(int x) { return _mm512_set1_epi32(x); }
static inline IVec iv_set1_64(uint64_t x) { return _mm512_set1_epi64(int64_t(x)); }
static inline IVec iv_and(IVec a, IVec b) { return _mm512_and_si512(a, b); }
static inline IVec iv_or(IVec a, IVec b) { return _mm512_or_si512(a, b); }
static inline IVec iv_xor(IVec a, IVec b) { return _mm512_xor_si512(a, b); }
static inline IVec iv_sub32(IVec a, IVec b) { return _mm512_sub_epi32(a, b); }
template <int Shift> static inline IVec iv_srli32(IVec a) { return _mm512_srli_epi32(a, Shift); }
template <int Shift> static inline IVec iv_slli32(IVec a) { return _mm512_slli_epi32(a, Shift); }
template <int Shift> static inline IVec iv_slli64(IVec a) { return _mm512_slli_epi64(a, Shift); }
static inline IVec pack_hilb_coord10(const double *u, BVec va, BVec vo, BVec vs) {
    const BVec vzero = bset1(0.0), vmax10 = bset1(1023.0);
    BVec d0 = bmin(vmax10, bmax(vzero, ((bload(u) + va) - vo) * vs));
    BVec d1 = bmin(vmax10, bmax(vzero, ((bload(u + 8) + va) - vo) * vs));
    __m256i i0 = _mm512_cvttpd_epi32(d0);
    __m256i i1 = _mm512_cvttpd_epi32(d1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(i0), i1, 1);
}
static inline void iv_storeu32(uint32_t *p, IVec v) {
    _mm512_storeu_si512(reinterpret_cast<void *>(p), v);
}
static inline IVec pack_hilb_coord(const double *u, BVec va, BVec vo, BVec vs) {
    const BVec vzero = bset1(0.0), vmax16 = bset1(65535.0);
    BVec d0 = bmin(vmax16, bmax(vzero, ((bload(u) + va) - vo) * vs));
    BVec d1 = bmin(vmax16, bmax(vzero, ((bload(u + 8) + va) - vo) * vs));
    __m256i i0 = _mm512_cvttpd_epi32(d0);
    __m256i i1 = _mm512_cvttpd_epi32(d1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(i0), i1, 1);
}
static inline void expand_u32_to_u64(IVec x, IVec &lo64, IVec &hi64) {
    lo64 = _mm512_cvtepu32_epi64(_mm512_castsi512_si256(x));
    hi64 = _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(x, 1));
}
static inline void iv_storeu64(uint64_t *p, IVec v) {
    _mm512_storeu_si512(reinterpret_cast<void *>(p), v);
}
#else
using BVec = __m256d;
constexpr int BLANES = 4;
static inline BVec bload(const double *p) { return _mm256_loadu_pd(p); }
static inline void bstore(double *p, BVec v) { _mm256_storeu_pd(p, v); }
static inline BVec bset1(double x) { return _mm256_set1_pd(x); }
static inline BVec bsqrt_fast(BVec x) { return _mm256_sqrt_pd(x); }
static inline BVec bmax(BVec a, BVec b) { return _mm256_max_pd(a, b); }
static inline BVec bmin(BVec a, BVec b) { return _mm256_min_pd(a, b); }
static inline BVec bfma(BVec a, BVec b, BVec c) { return _mm256_fmadd_pd(a, b, c); }
static inline BVec bfms(BVec a, BVec b, BVec c) { return _mm256_fmsub_pd(a, b, c); }
static inline BVec bfnma(BVec a, BVec b, BVec c) { return _mm256_fnmadd_pd(a, b, c); }
static inline double bhmax(BVec v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d m1 = _mm_max_pd(lo, hi);
    __m128d m2 = _mm_max_pd(m1, _mm_permute_pd(m1, 1));
    return _mm_cvtsd_f64(m2);
}
static inline double bhmin(BVec v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d m1 = _mm_min_pd(lo, hi);
    __m128d m2 = _mm_min_pd(m1, _mm_permute_pd(m1, 1));
    return _mm_cvtsd_f64(m2);
}
static inline bool bany_gt(const double *a, const double *b) {
    int m = 0;
    for (int k = 0; k < B; k += 4)
        m |= _mm256_movemask_pd(_mm256_cmp_pd(_mm256_loadu_pd(a + k), _mm256_loadu_pd(b + k), _CMP_GT_OQ));
    return m != 0;
}
static inline bool bvec_any_gt(BVec a, BVec b) {
    return _mm256_movemask_pd(_mm256_cmp_pd(a, b, _CMP_GT_OQ)) != 0;
}
static inline bool bvec2_any_gt(BVec a0, BVec a1, BVec t0, BVec t1) {
    return _mm256_movemask_pd(_mm256_or_pd(_mm256_cmp_pd(a0, t0, _CMP_GT_OQ),
                                           _mm256_cmp_pd(a1, t1, _CMP_GT_OQ))) != 0;
}
using IVec = __m256i;
constexpr int HILB_W = 8;
static inline IVec iv_set1_32(int x) { return _mm256_set1_epi32(x); }
static inline IVec iv_set1_64(uint64_t x) { return _mm256_set1_epi64x(int64_t(x)); }
static inline IVec iv_and(IVec a, IVec b) { return _mm256_and_si256(a, b); }
static inline IVec iv_or(IVec a, IVec b) { return _mm256_or_si256(a, b); }
static inline IVec iv_xor(IVec a, IVec b) { return _mm256_xor_si256(a, b); }
static inline IVec iv_sub32(IVec a, IVec b) { return _mm256_sub_epi32(a, b); }
template <int Shift> static inline IVec iv_srli32(IVec a) { return _mm256_srli_epi32(a, Shift); }
template <int Shift> static inline IVec iv_slli32(IVec a) { return _mm256_slli_epi32(a, Shift); }
template <int Shift> static inline IVec iv_slli64(IVec a) { return _mm256_slli_epi64(a, Shift); }
static inline IVec pack_hilb_coord10(const double *u, BVec va, BVec vo, BVec vs) {
    const BVec vzero = bset1(0.0), vmax10 = bset1(1023.0);
    BVec d0 = bmin(vmax10, bmax(vzero, ((bload(u) + va) - vo) * vs));
    BVec d1 = bmin(vmax10, bmax(vzero, ((bload(u + 4) + va) - vo) * vs));
    __m128i i0 = _mm256_cvttpd_epi32(d0);
    __m128i i1 = _mm256_cvttpd_epi32(d1);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(i0), i1, 1);
}
static inline void iv_storeu32(uint32_t *p, IVec v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), v);
}
static inline IVec pack_hilb_coord(const double *u, BVec va, BVec vo, BVec vs) {
    const BVec vzero = bset1(0.0), vmax16 = bset1(65535.0);
    BVec d0 = bmin(vmax16, bmax(vzero, ((bload(u) + va) - vo) * vs));
    BVec d1 = bmin(vmax16, bmax(vzero, ((bload(u + 4) + va) - vo) * vs));
    __m128i i0 = _mm256_cvttpd_epi32(d0);
    __m128i i1 = _mm256_cvttpd_epi32(d1);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(i0), i1, 1);
}
static inline void expand_u32_to_u64(IVec x, IVec &lo64, IVec &hi64) {
    lo64 = _mm256_cvtepu32_epi64(_mm256_castsi256_si128(x));
    hi64 = _mm256_cvtepu32_epi64(_mm256_extracti128_si256(x, 1));
}
static inline void iv_storeu64(uint64_t *p, IVec v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(p), v);
}
#endif
constexpr int BVECS = B / BLANES;

// The radius-adjusted distance is quadratic in the distance difference.
// Fold both scale factors into its coefficients once per atom pair.
struct PairParam { double linear, quadratic, constant; };
static constexpr double kSqrt0p5 = 0.70710678118654752440084436210484903928483593768847;

__attribute__((always_inline)) static inline BVec becke_switch(BVec u) {
    const BVec v1p5 = bset1(1.5);
    for (int t = 0; t < 3; ++t)
        u = u * bfnma(u, u, v1p5);
    return bmax(bset1(0.), bfnma(bset1(kSqrt0p5), u, bset1(0.5)));
}

__attribute__((always_inline)) static inline BVec becke_step_vec(
        BVec ri, BVec rj, const PairParam &p) {
    BVec d = ri - rj;
    return becke_switch(bfma(d, bfnma(d, bset1(p.quadratic), bset1(p.linear)),
                             bset1(p.constant)));
}

__attribute__((always_inline)) static inline BVec becke_step_vec_rev(
        BVec ri, BVec rj, const PairParam &p) {
    BVec d = ri - rj;
    return becke_switch(bfms(d, bfma(d, bset1(p.quadratic), bset1(p.linear)),
                             bset1(p.constant)));
}

static constexpr std::array<uint64_t, 256> make_spread3() {
    std::array<uint64_t, 256> tab{};
    for (int i = 0; i < 256; ++i) {
        uint64_t v = 0;
        for (int b = 0; b < 8; ++b)
            if (i & (1 << b)) v |= (uint64_t(1) << (3 * b));
        tab[i] = v;
    }
    return tab;
}
static constexpr auto kSpread3 = make_spread3();
static inline uint64_t spread16(int v) {
    return (kSpread3[(v >> 8) & 0xFF] << 24) | kSpread3[v & 0xFF];
}

static inline uint64_t hilbert_key_coords(double cx, double cy, double cz,
                                          const double *origin, double scale) {
    double d0 = (cx - origin[0]) * scale;
    double d1 = (cy - origin[1]) * scale;
    double d2 = (cz - origin[2]) * scale;
    int x0 = d0 <= 0.0 ? 0 : (d0 >= 65535.0 ? 65535 : int(d0));
    int x1 = d1 <= 0.0 ? 0 : (d1 >= 65535.0 ? 65535 : int(d1));
    int x2 = d2 <= 0.0 ? 0 : (d2 >= 65535.0 ? 65535 : int(d2));
    for (int b = 15; b >= 1; --b) {
        const int q = 1 << b;
        const int qm1 = q - 1;
        int t0 = x0 & q;
        x0 ^= t0 - (t0 >> b);
        int t1 = x1 & q, m1 = t1 - (t1 >> b);
        int sw1 = (x0 ^ x1) & (qm1 ^ m1);
        x0 ^= m1 ^ sw1;
        x1 ^= sw1;
        int t2 = x2 & q, m2 = t2 - (t2 >> b);
        int sw2 = (x0 ^ x2) & (qm1 ^ m2);
        x0 ^= m2 ^ sw2;
        x2 ^= sw2;
    }
    x1 ^= x0;
    x2 ^= x1;
    int u = x2 >> 1;
    u ^= u >> 1;
    u ^= u >> 2;
    u ^= u >> 4;
    u ^= u >> 8;
    return (spread16(x0 ^ u) << 2) | (spread16(x1 ^ u) << 1) | spread16(x2 ^ u);
}

template <int Bit>
__attribute__((always_inline)) static inline void skilling_bit_step(IVec &x0, IVec &x1, IVec &x2) {
    constexpr int q = 1 << Bit;
    const IVec vq = iv_set1_32(q);
    const IVec vqm1 = iv_set1_32(q - 1);
    IVec t0 = iv_and(x0, vq);
    x0 = iv_xor(x0, iv_sub32(t0, iv_srli32<Bit>(t0)));
    IVec t1 = iv_and(x1, vq);
    IVec m1 = iv_sub32(t1, iv_srli32<Bit>(t1));
    IVec sw1 = iv_and(iv_xor(x0, x1), iv_xor(vqm1, m1));
    x0 = iv_xor(x0, iv_xor(m1, sw1));
    x1 = iv_xor(x1, sw1);
    IVec t2 = iv_and(x2, vq);
    IVec m2 = iv_sub32(t2, iv_srli32<Bit>(t2));
    IVec sw2 = iv_and(iv_xor(x0, x2), iv_xor(vqm1, m2));
    x0 = iv_xor(x0, iv_xor(m2, sw2));
    x2 = iv_xor(x2, sw2);
    if constexpr (Bit > 1) {
        skilling_bit_step<Bit - 1>(x0, x1, x2);
    }
}

__attribute__((always_inline)) static inline IVec spread16_vec64(IVec v) {
    v = iv_and(iv_or(v, iv_slli64<16>(v)), iv_set1_64(0x00000000FF0000FFULL));
    v = iv_and(iv_or(v, iv_slli64<8>(v)),  iv_set1_64(0x000000F00F00F00FULL));
    v = iv_and(iv_or(v, iv_slli64<4>(v)),  iv_set1_64(0x00000C30C30C30C3ULL));
    v = iv_and(iv_or(v, iv_slli64<2>(v)),  iv_set1_64(0x0000249249249249ULL));
    return v;
}

__attribute__((always_inline)) static inline void hilbert_keys_simd(
        const double *ux, const double *uy, const double *uz,
        BVec vax, BVec vay, BVec vaz,
        BVec vox, BVec voy, BVec voz, BVec vscale,
        uint64_t *keys_out) {
    IVec x0 = pack_hilb_coord(ux, vax, vox, vscale);
    IVec x1 = pack_hilb_coord(uy, vay, voy, vscale);
    IVec x2 = pack_hilb_coord(uz, vaz, voz, vscale);
    skilling_bit_step<15>(x0, x1, x2);
    x1 = iv_xor(x1, x0);
    x2 = iv_xor(x2, x1);
    IVec u = iv_srli32<1>(x2);
    u = iv_xor(u, iv_srli32<1>(u));
    u = iv_xor(u, iv_srli32<2>(u));
    u = iv_xor(u, iv_srli32<4>(u));
    u = iv_xor(u, iv_srli32<8>(u));
    x0 = iv_xor(x0, u);
    x1 = iv_xor(x1, u);
    x2 = iv_xor(x2, u);
    IVec x0_lo, x0_hi, x1_lo, x1_hi, x2_lo, x2_hi;
    expand_u32_to_u64(x0, x0_lo, x0_hi);
    expand_u32_to_u64(x1, x1_lo, x1_hi);
    expand_u32_to_u64(x2, x2_lo, x2_hi);
    IVec k_lo = iv_or(iv_or(iv_slli64<2>(spread16_vec64(x0_lo)),
                            iv_slli64<1>(spread16_vec64(x1_lo))),
                      spread16_vec64(x2_lo));
    IVec k_hi = iv_or(iv_or(iv_slli64<2>(spread16_vec64(x0_hi)),
                            iv_slli64<1>(spread16_vec64(x1_hi))),
                      spread16_vec64(x2_hi));
    iv_storeu64(keys_out, k_lo);
    iv_storeu64(keys_out + (HILB_W / 2), k_hi);
}

static inline uint32_t hilbert_key_coords30(double cx, double cy, double cz,
                                            const double *origin, double scale) {
    double d0 = (cx - origin[0]) * scale;
    double d1 = (cy - origin[1]) * scale;
    double d2 = (cz - origin[2]) * scale;
    int x0 = d0 <= 0.0 ? 0 : (d0 >= 1023.0 ? 1023 : int(d0));
    int x1 = d1 <= 0.0 ? 0 : (d1 >= 1023.0 ? 1023 : int(d1));
    int x2 = d2 <= 0.0 ? 0 : (d2 >= 1023.0 ? 1023 : int(d2));
    for (int b = 9; b >= 1; --b) {
        const int q = 1 << b;
        const int qm1 = q - 1;
        int t0 = x0 & q;
        x0 ^= t0 - (t0 >> b);
        int t1 = x1 & q, m1 = t1 - (t1 >> b);
        int sw1 = (x0 ^ x1) & (qm1 ^ m1);
        x0 ^= m1 ^ sw1;
        x1 ^= sw1;
        int t2 = x2 & q, m2 = t2 - (t2 >> b);
        int sw2 = (x0 ^ x2) & (qm1 ^ m2);
        x0 ^= m2 ^ sw2;
        x2 ^= sw2;
    }
    x1 ^= x0;
    x2 ^= x1;
    int u = x2 >> 1;
    u ^= u >> 1;
    u ^= u >> 2;
    u ^= u >> 4;
    u ^= u >> 8;
    return (uint32_t(spread16(x0 ^ u)) << 2) |
           (uint32_t(spread16(x1 ^ u)) << 1) |
           uint32_t(spread16(x2 ^ u));
}

__attribute__((always_inline)) static inline IVec spread10_vec32(IVec v) {
    v = iv_and(iv_or(v, iv_slli32<16>(v)), iv_set1_32(0x030000FF));
    v = iv_and(iv_or(v, iv_slli32<8>(v)),  iv_set1_32(0x0300F00F));
    v = iv_and(iv_or(v, iv_slli32<4>(v)),  iv_set1_32(0x030C30C3));
    v = iv_and(iv_or(v, iv_slli32<2>(v)),  iv_set1_32(0x09249249));
    return v;
}

__attribute__((always_inline)) static inline void hilbert_keys30_simd(
        const double *ux, const double *uy, const double *uz,
        BVec vax, BVec vay, BVec vaz,
        BVec vox, BVec voy, BVec voz, BVec vscale,
        uint32_t *keys_out) {
    IVec x0 = pack_hilb_coord10(ux, vax, vox, vscale);
    IVec x1 = pack_hilb_coord10(uy, vay, voy, vscale);
    IVec x2 = pack_hilb_coord10(uz, vaz, voz, vscale);
    skilling_bit_step<9>(x0, x1, x2);
    x1 = iv_xor(x1, x0);
    x2 = iv_xor(x2, x1);
    IVec u = iv_srli32<1>(x2);
    u = iv_xor(u, iv_srli32<1>(u));
    u = iv_xor(u, iv_srli32<2>(u));
    u = iv_xor(u, iv_srli32<4>(u));
    u = iv_xor(u, iv_srli32<8>(u));
    x0 = iv_xor(x0, u);
    x1 = iv_xor(x1, u);
    x2 = iv_xor(x2, u);
    IVec k = iv_or(iv_or(iv_slli32<2>(spread10_vec32(x0)),
                         iv_slli32<1>(spread10_vec32(x1))),
                   spread10_vec32(x2));
    iv_storeu32(keys_out, k);
}

static inline uint64_t hilbert_key_point(const double *c, const double *origin, double scale) {
    return hilbert_key_coords(c[0], c[1], c[2], origin, scale);
}

struct KeyIdx { uint64_t key; int32_t idx; };

// Parallel 2-stage stable radix sort of 48-bit Hilbert keys:
// Stage 1 partitions by top 10 bits (1024 buckets); Stage 2 runs L2-resident
// 5-pass 8-bit LSD radix sort per bucket and invokes `emit_bucket(start, cnt, sorted_ptr)`.
template <typename EmitFn>
static void hilbert_sort_core(int ng, const double *coords, const double *origin,
                              double scale, EmitFn &&emit_bucket) {
    if (ng <= 0) return;
    if (ng == 1) {
        KeyIdx one{0, 0};
        emit_bucket(0, 1, &one);
        return;
    }
    constexpr int NBK = 1024;
    const int nth = omp_get_max_threads();
    vector<KeyIdx> src(ng), buf1(ng);
    vector<int> th_hist(size_t(nth) * NBK, 0);
    vector<int> bucket_off(NBK + 1, 0);

#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        const int i0 = int((int64_t(ng) * tid) / nt);
        const int i1 = int((int64_t(ng) * (tid + 1)) / nt);
        int *h = th_hist.data() + size_t(tid) * NBK;
        for (int i = i0; i < i1; ++i) {
            uint64_t k = hilbert_key_point(coords + 3 * size_t(i), origin, scale);
            src[i] = {k, i};
            h[int((k >> 38) & 1023)]++;
        }
#pragma omp barrier
#pragma omp single
        {
            int acc = 0;
            for (int b = 0; b < NBK; ++b) {
                bucket_off[b] = acc;
                for (int t = 0; t < nt; ++t) {
                    int c = th_hist[size_t(t) * NBK + b];
                    th_hist[size_t(t) * NBK + b] = acc;
                    acc += c;
                }
            }
            bucket_off[NBK] = acc;
        }
        for (int i = i0; i < i1; ++i) {
            int b = int((src[i].key >> 38) & 1023);
            buf1[th_hist[size_t(tid) * NBK + b]++] = src[i];
        }
#pragma omp barrier
        vector<KeyIdx> local_tmp;
#pragma omp for schedule(dynamic, 4)
        for (int b = 0; b < NBK; ++b) {
            const int start = bucket_off[b];
            const int cnt = bucket_off[b + 1] - start;
            if (cnt <= 0) continue;
            if (cnt == 1) {
                emit_bucket(start, 1, buf1.data() + start);
                continue;
            }
            if (int(local_tmp.size()) < cnt) local_tmp.resize(cnt);
            KeyIdx *in_p = buf1.data() + start;
            KeyIdx *out_p = local_tmp.data();
            for (int shift = 0; shift < 38; shift += 8) {
                const uint64_t mask = (shift == 32) ? 0x3FULL : 0xFFULL;
                const int radix = (shift == 32) ? 64 : 256;
                int hist[256] = {};
                for (int i = 0; i < cnt; ++i)
                    hist[int((in_p[i].key >> shift) & mask)]++;
                int first_byte = int((in_p[0].key >> shift) & mask);
                if (hist[first_byte] == cnt) continue;
                int sum = 0;
                for (int r = 0; r < radix; ++r) {
                    int c = hist[r];
                    hist[r] = sum;
                    sum += c;
                }
                for (int i = 0; i < cnt; ++i) {
                    int byte = int((in_p[i].key >> shift) & mask);
                    out_p[hist[byte]++] = in_p[i];
                }
                std::swap(in_p, out_p);
            }
            emit_bucket(start, cnt, in_p);
        }
    }
}

extern "C" void DFT_KERNEL(hilbert_sort)(int ng, const double *coords, const double *origin,
                                         double scale, int32_t *order_out) {
    hilbert_sort_core(ng, coords, origin, scale,
                      [&](int start, int cnt, const KeyIdx *sorted) {
                          for (int k = 0; k < cnt; ++k)
                              order_out[start + k] = sorted[k].idx;
                      });
}

// Evaluate explicit-SIMD Becke partition on a small molecule (n <= 16) 64-point panel.
static inline BVec complement_product(BVec p, BVec f) {
    return bfnma(p, f, p);  // p * (1 - f)
}

static void becke_panel_small_simd(int n, int m, const double *bx, const double *by, const double *bz,
                                   const int32_t *own, const double *vol, const double *atoms,
                                   const PairParam *pairs,
                                   double *r, double *p, double *weights_dst) {
    const BVec vone = bset1(1.0);
    for (int i = 0; i < n; ++i) {
        const BVec ax = bset1(atoms[3 * i]), ay = bset1(atoms[3 * i + 1]), az = bset1(atoms[3 * i + 2]);
        double *ri = r + size_t(i) * B, *pi = p + size_t(i) * B;
        for (int k = 0; k < B; k += BLANES) {
            BVec dx = bload(bx + k) - ax, dy = bload(by + k) - ay, dz = bload(bz + k) - az;
            bstore(ri + k, bsqrt_fast(bfma(dx, dx, bfma(dy, dy, dz * dz))));
            bstore(pi + k, vone);
        }
    }
    for (int v0 = 0; v0 < BVECS; v0 += 4) {
        const int off = v0 * BLANES;
        for (int i = 0; i < n; ++i) {
            const PairParam *pi_row = pairs + size_t(i) * n;
            const double *ri_p = r + size_t(i) * B + off;
            double *pi_p = p + size_t(i) * B + off;
            BVec ri0 = bload(ri_p), ri1 = bload(ri_p + BLANES);
            BVec ri2 = bload(ri_p + 2 * BLANES), ri3 = bload(ri_p + 3 * BLANES);
            BVec pi0 = bload(pi_p), pi1 = bload(pi_p + BLANES);
            BVec pi2 = bload(pi_p + 2 * BLANES), pi3 = bload(pi_p + 3 * BLANES);
            for (int j = 0; j < i; ++j) {
                const double *rj_p = r + size_t(j) * B + off;
                double *pj_p = p + size_t(j) * B + off;
                BVec f0 = becke_step_vec(ri0, bload(rj_p), pi_row[j]);
                BVec f1 = becke_step_vec(ri1, bload(rj_p + BLANES), pi_row[j]);
                BVec f2 = becke_step_vec(ri2, bload(rj_p + 2 * BLANES), pi_row[j]);
                BVec f3 = becke_step_vec(ri3, bload(rj_p + 3 * BLANES), pi_row[j]);
                pi0 *= f0; pi1 *= f1; pi2 *= f2; pi3 *= f3;
                bstore(pj_p, complement_product(bload(pj_p), f0));
                bstore(pj_p + BLANES, complement_product(bload(pj_p + BLANES), f1));
                bstore(pj_p + 2 * BLANES, complement_product(bload(pj_p + 2 * BLANES), f2));
                bstore(pj_p + 3 * BLANES, complement_product(bload(pj_p + 3 * BLANES), f3));
            }
            bstore(pi_p, pi0);
            bstore(pi_p + BLANES, pi1);
            bstore(pi_p + 2 * BLANES, pi2);
            bstore(pi_p + 3 * BLANES, pi3);
        }
    }
    alignas(64) double sigma[B] = {};
    for (int i = 0; i < n; ++i) {
        const double *pi = p + size_t(i) * B;
        for (int k = 0; k < B; k += BLANES)
            bstore(sigma + k, bload(sigma + k) + bload(pi + k));
    }
    for (int k = 0; k < m; ++k)
        weights_dst[k] = vol[k] * p[size_t(own[k]) * B + k] / sigma[k];
}

// Choose one set of nearby atoms for the whole spatial panel. Their
// products and the denominator bound are still evaluated per point.
// The loops below process six atoms in two passes of three on AVX-512
// or three passes of two on AVX2. Both loops assume this group size.
constexpr int becke_near = 6;
static void select_becke_atoms(int n, int n_pad, int m,
                               const double *bx, const double *by, const double *bz,
                               const double *atoms_x, const double *atoms_y, const double *atoms_z,
                               double *d2_vec, uint8_t *tag, int *S, int *rest,
                               double *prev_center, double &reuse, bool first) {
    constexpr int K = becke_near;
    const int kmid = m >> 1, klast = m - 1;
    const double third = 1.0 / 3.0;
    const double cx = (bx[0] + bx[kmid] + bx[klast]) * third;
    const double cy = (by[0] + by[kmid] + by[klast]) * third;
    const double cz = (bz[0] + bz[kmid] + bz[klast]) * third;

    // Nearby panels can share the six candidates. Restart at chunk
    // boundaries so the selection is independent of worker scheduling.
    double dx = cx - prev_center[0], dy = cy - prev_center[1], dz = cz - prev_center[2];
    if (!first && dx * dx + dy * dy + dz * dz <= reuse) return;
    prev_center[0] = cx;
    prev_center[1] = cy;
    prev_center[2] = cz;

    const BVec vcx = bset1(cx), vcy = bset1(cy), vcz = bset1(cz);
    for (int i = 0; i < n_pad; i += BLANES) {
        BVec dx = bload(atoms_x + i) - vcx;
        BVec dy = bload(atoms_y + i) - vcy;
        BVec dz = bload(atoms_z + i) - vcz;
        bstore(d2_vec + i, bfma(dx, dx, bfma(dy, dy, dz * dz)));
    }

    double S_dist[K];
    for (int t = 0; t < K; ++t) { S[t] = -1; S_dist[t] = 1e300; }
    for (int i = 0; i < n; ++i) {
        double dr2 = d2_vec[i];
        if (dr2 < S_dist[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && dr2 < S_dist[pos - 1]) {
                S_dist[pos] = S_dist[pos - 1];
                S[pos] = S[pos - 1];
                --pos;
            }
            S_dist[pos] = dr2;
            S[pos] = i;
        }
    }

    reuse = S_dist[K - 1] / 16;
    for (int t = 0; t < K; ++t) tag[S[t]] = 1;
    int n_rest = 0;
    for (int i = 0; i < n; ++i)
        if (!tag[i]) rest[n_rest++] = i;
    for (int t = 0; t < K; ++t) tag[S[t]] = 0;
}

// For each point with owner A, the Becke weight is vol * P_A / sum_i P_i,
// where P_i is the product of switches s_ij over j != i. Each switch is
// in [0, 1], so a partial product bounds the finished product from above.
// Finish the six products in S against every atom to get a lower bound
// sigma on the denominator. The same pairs give partial products for
// the remaining atoms. Skip further work on a product only when its
// omission fits the point's budget below. need_owner protects P_A for
// retained points even when its denominator contribution would fit.
//
// L1/L2-friendly 2-SIMD-vector (B2 = 2 * BLANES: 16 pts on AVX-512, 8 pts on AVX2) Becke partition:
// Exposes 4-chain independent FMA ILP (2 atoms x 2 vectors on AVX-512) matching Skylake-X's 48-cycle
// becke_step_vec latency while keeping S pinned in registers with zero inner-loop p[S] memory traffic.
static void becke_vec2_simd(int n, int ms,
                            const double *bx, const double *by, const double *bz,
                            const int32_t *own, const double *vol,
                            const double *atoms_x, const double *atoms_y, const double *atoms_z,
                            const PairParam *pairs,
                            double *r, double *p,
                            const int *S, uint8_t *need_owner,
                            int *rest, int *act, int *dead, double skip_cut, double *weights_dst) {
    constexpr int K = becke_near;
    const int n_rest = n - K;
    constexpr int B2 = 2 * BLANES;
    const BVec vone = bset1(1.0);

    // 2. Branchless 4-way pipelined Euclidean distances r[0..n-1, 0..B2-1].
    const BVec vx0 = bload(bx), vx1 = bload(bx + BLANES);
    const BVec vy0 = bload(by), vy1 = bload(by + BLANES);
    const BVec vz0 = bload(bz), vz1 = bload(bz + BLANES);
    int ir = 0;
    for (; ir + 2 <= n; ir += 2) {
        BVec ax0 = bset1(atoms_x[ir]),     ay0 = bset1(atoms_y[ir]),     az0 = bset1(atoms_z[ir]);
        BVec ax1 = bset1(atoms_x[ir + 1]), ay1 = bset1(atoms_y[ir + 1]), az1 = bset1(atoms_z[ir + 1]);
        BVec dx0a = vx0 - ax0, dy0a = vy0 - ay0, dz0a = vz0 - az0;
        BVec dx1a = vx1 - ax0, dy1a = vy1 - ay0, dz1a = vz1 - az0;
        BVec dx0b = vx0 - ax1, dy0b = vy0 - ay1, dz0b = vz0 - az1;
        BVec dx1b = vx1 - ax1, dy1b = vy1 - ay1, dz1b = vz1 - az1;
        BVec d0a = bfma(dx0a, dx0a, bfma(dy0a, dy0a, dz0a * dz0a));
        BVec d1a = bfma(dx1a, dx1a, bfma(dy1a, dy1a, dz1a * dz1a));
        BVec d0b = bfma(dx0b, dx0b, bfma(dy0b, dy0b, dz0b * dz0b));
        BVec d1b = bfma(dx1b, dx1b, bfma(dy1b, dy1b, dz1b * dz1b));
        bstore(r + size_t(ir) * B2,              bsqrt_fast(d0a));
        bstore(r + size_t(ir) * B2 + BLANES,     bsqrt_fast(d1a));
        bstore(r + size_t(ir + 1) * B2,          bsqrt_fast(d0b));
        bstore(r + size_t(ir + 1) * B2 + BLANES, bsqrt_fast(d1b));
    }
    for (; ir < n; ++ir) {
        BVec ax = bset1(atoms_x[ir]), ay = bset1(atoms_y[ir]), az = bset1(atoms_z[ir]);
        BVec dx0 = vx0 - ax, dy0 = vy0 - ay, dz0 = vz0 - az;
        BVec dx1 = vx1 - ax, dy1 = vy1 - ay, dz1 = vz1 - az;
        bstore(r + size_t(ir) * B2,          bsqrt_fast(bfma(dx0, dx0, bfma(dy0, dy0, dz0 * dz0))));
        bstore(r + size_t(ir) * B2 + BLANES, bsqrt_fast(bfma(dx1, dx1, bfma(dy1, dy1, dz1 * dz1))));
    }

    // 3. Mutual S x S pairs (15 pairs x 2 vectors).
    for (int t = 0; t < K; ++t) {
        double *pt = p + size_t(S[t]) * B2;
        bstore(pt, vone);
        bstore(pt + BLANES, vone);
    }
    for (int t = 0; t < K; ++t) {
        const int st = S[t];
        const PairParam *row_st = pairs + size_t(st) * n;
        const double *rt_p = r + size_t(st) * B2;
        double *pt_p = p + size_t(st) * B2;
        BVec rt0 = bload(rt_p), rt1 = bload(rt_p + BLANES);
        BVec pt0 = bload(pt_p), pt1 = bload(pt_p + BLANES);
        for (int u = 0; u < t; ++u) {
            const int su = S[u];
            const double *ru_p = r + size_t(su) * B2;
            double *pu_p = p + size_t(su) * B2;
            BVec f0 = becke_step_vec(rt0, bload(ru_p), row_st[su]);
            BVec f1 = becke_step_vec(rt1, bload(ru_p + BLANES), row_st[su]);
            pt0 *= f0;
            pt1 *= f1;
            bstore(pu_p,          complement_product(bload(pu_p), f0));
            bstore(pu_p + BLANES, complement_product(bload(pu_p + BLANES), f1));
        }
        bstore(pt_p, pt0);
        bstore(pt_p + BLANES, pt1);
    }

    const int s0 = S[0], s1 = S[1], s2 = S[2], s3 = S[3], s4 = S[4], s5 = S[5];
    BVec vsig0, vsig1;

    // 4. Register-pinned rest x S with 4-chain FMA ILP and L1-resident unit-stride row_s[ia] access.
#ifdef __AVX512F__
    // Pass A: S[0..2] pinned (12 ZMMs), 2 atoms x 2 vectors = 4 simultaneous chains.
    {
        const PairParam *row_s0 = pairs + size_t(s0) * n;
        const PairParam *row_s1 = pairs + size_t(s1) * n;
        const PairParam *row_s2 = pairs + size_t(s2) * n;
        BVec rs0_0 = bload(r + size_t(s0)*B2), rs0_1 = bload(r + size_t(s0)*B2 + BLANES);
        BVec rs1_0 = bload(r + size_t(s1)*B2), rs1_1 = bload(r + size_t(s1)*B2 + BLANES);
        BVec rs2_0 = bload(r + size_t(s2)*B2), rs2_1 = bload(r + size_t(s2)*B2 + BLANES);
        BVec ps0_0 = bload(p + size_t(s0)*B2), ps0_1 = bload(p + size_t(s0)*B2 + BLANES);
        BVec ps1_0 = bload(p + size_t(s1)*B2), ps1_1 = bload(p + size_t(s1)*B2 + BLANES);
        BVec ps2_0 = bload(p + size_t(s2)*B2), ps2_1 = bload(p + size_t(s2)*B2 + BLANES);

        int idx = 0;
        for (; idx + 2 <= n_rest; idx += 2) {
            const int ia = rest[idx], ib = rest[idx + 1];
            BVec ra0 = bload(r + size_t(ia)*B2), ra1 = bload(r + size_t(ia)*B2 + BLANES);
            BVec rb0 = bload(r + size_t(ib)*B2), rb1 = bload(r + size_t(ib)*B2 + BLANES);

            BVec f0a_0 = becke_step_vec_rev(ra0, rs0_0, row_s0[ia]);
            BVec f0a_1 = becke_step_vec_rev(ra1, rs0_1, row_s0[ia]);
            BVec f0b_0 = becke_step_vec_rev(rb0, rs0_0, row_s0[ib]);
            BVec f0b_1 = becke_step_vec_rev(rb1, rs0_1, row_s0[ib]);
            ps0_0 = complement_product(complement_product(ps0_0, f0a_0), f0b_0);
            ps0_1 = complement_product(complement_product(ps0_1, f0a_1), f0b_1);

            BVec f1a_0 = becke_step_vec_rev(ra0, rs1_0, row_s1[ia]);
            BVec f1a_1 = becke_step_vec_rev(ra1, rs1_1, row_s1[ia]);
            BVec f1b_0 = becke_step_vec_rev(rb0, rs1_0, row_s1[ib]);
            BVec f1b_1 = becke_step_vec_rev(rb1, rs1_1, row_s1[ib]);
            ps1_0 = complement_product(complement_product(ps1_0, f1a_0), f1b_0);
            ps1_1 = complement_product(complement_product(ps1_1, f1a_1), f1b_1);
            BVec pa0 = f0a_0 * f1a_0, pa1 = f0a_1 * f1a_1;
            BVec pb0 = f0b_0 * f1b_0, pb1 = f0b_1 * f1b_1;

            BVec f2a_0 = becke_step_vec_rev(ra0, rs2_0, row_s2[ia]);
            BVec f2a_1 = becke_step_vec_rev(ra1, rs2_1, row_s2[ia]);
            BVec f2b_0 = becke_step_vec_rev(rb0, rs2_0, row_s2[ib]);
            BVec f2b_1 = becke_step_vec_rev(rb1, rs2_1, row_s2[ib]);
            ps2_0 = complement_product(complement_product(ps2_0, f2a_0), f2b_0);
            ps2_1 = complement_product(complement_product(ps2_1, f2a_1), f2b_1);

            bstore(p + size_t(ia)*B2,          pa0 * f2a_0);
            bstore(p + size_t(ia)*B2 + BLANES, pa1 * f2a_1);
            bstore(p + size_t(ib)*B2,          pb0 * f2b_0);
            bstore(p + size_t(ib)*B2 + BLANES, pb1 * f2b_1);
        }
        for (; idx < n_rest; ++idx) {
            const int ia = rest[idx];
            BVec ra0 = bload(r + size_t(ia)*B2), ra1 = bload(r + size_t(ia)*B2 + BLANES);
            BVec f0_0 = becke_step_vec_rev(ra0, rs0_0, row_s0[ia]), f0_1 = becke_step_vec_rev(ra1, rs0_1, row_s0[ia]);
            ps0_0 = complement_product(ps0_0, f0_0); ps0_1 = complement_product(ps0_1, f0_1);
            BVec f1_0 = becke_step_vec_rev(ra0, rs1_0, row_s1[ia]), f1_1 = becke_step_vec_rev(ra1, rs1_1, row_s1[ia]);
            ps1_0 = complement_product(ps1_0, f1_0); ps1_1 = complement_product(ps1_1, f1_1);
            BVec f2_0 = becke_step_vec_rev(ra0, rs2_0, row_s2[ia]), f2_1 = becke_step_vec_rev(ra1, rs2_1, row_s2[ia]);
            ps2_0 = complement_product(ps2_0, f2_0); ps2_1 = complement_product(ps2_1, f2_1);
            bstore(p + size_t(ia)*B2,          (f0_0 * f1_0) * f2_0);
            bstore(p + size_t(ia)*B2 + BLANES, (f0_1 * f1_1) * f2_1);
        }
        bstore(p + size_t(s0)*B2, ps0_0); bstore(p + size_t(s0)*B2 + BLANES, ps0_1);
        bstore(p + size_t(s1)*B2, ps1_0); bstore(p + size_t(s1)*B2 + BLANES, ps1_1);
        bstore(p + size_t(s2)*B2, ps2_0); bstore(p + size_t(s2)*B2 + BLANES, ps2_1);
        vsig0 = (ps0_0 + ps1_0) + ps2_0;
        vsig1 = (ps0_1 + ps1_1) + ps2_1;
    }
    // Pass B: S[3..5] pinned (12 ZMMs), 2 atoms x 2 vectors = 4 simultaneous chains.
    {
        const PairParam *row_s3 = pairs + size_t(s3) * n;
        const PairParam *row_s4 = pairs + size_t(s4) * n;
        const PairParam *row_s5 = pairs + size_t(s5) * n;
        BVec rs3_0 = bload(r + size_t(s3)*B2), rs3_1 = bload(r + size_t(s3)*B2 + BLANES);
        BVec rs4_0 = bload(r + size_t(s4)*B2), rs4_1 = bload(r + size_t(s4)*B2 + BLANES);
        BVec rs5_0 = bload(r + size_t(s5)*B2), rs5_1 = bload(r + size_t(s5)*B2 + BLANES);
        BVec ps3_0 = bload(p + size_t(s3)*B2), ps3_1 = bload(p + size_t(s3)*B2 + BLANES);
        BVec ps4_0 = bload(p + size_t(s4)*B2), ps4_1 = bload(p + size_t(s4)*B2 + BLANES);
        BVec ps5_0 = bload(p + size_t(s5)*B2), ps5_1 = bload(p + size_t(s5)*B2 + BLANES);

        int idx = 0;
        for (; idx + 2 <= n_rest; idx += 2) {
            const int ia = rest[idx], ib = rest[idx + 1];
            BVec ra0 = bload(r + size_t(ia)*B2), ra1 = bload(r + size_t(ia)*B2 + BLANES);
            BVec rb0 = bload(r + size_t(ib)*B2), rb1 = bload(r + size_t(ib)*B2 + BLANES);

            BVec f3a_0 = becke_step_vec_rev(ra0, rs3_0, row_s3[ia]);
            BVec f3a_1 = becke_step_vec_rev(ra1, rs3_1, row_s3[ia]);
            BVec f3b_0 = becke_step_vec_rev(rb0, rs3_0, row_s3[ib]);
            BVec f3b_1 = becke_step_vec_rev(rb1, rs3_1, row_s3[ib]);
            ps3_0 = complement_product(complement_product(ps3_0, f3a_0), f3b_0);
            ps3_1 = complement_product(complement_product(ps3_1, f3a_1), f3b_1);

            BVec f4a_0 = becke_step_vec_rev(ra0, rs4_0, row_s4[ia]);
            BVec f4a_1 = becke_step_vec_rev(ra1, rs4_1, row_s4[ia]);
            BVec f4b_0 = becke_step_vec_rev(rb0, rs4_0, row_s4[ib]);
            BVec f4b_1 = becke_step_vec_rev(rb1, rs4_1, row_s4[ib]);
            ps4_0 = complement_product(complement_product(ps4_0, f4a_0), f4b_0);
            ps4_1 = complement_product(complement_product(ps4_1, f4a_1), f4b_1);
            BVec pa0 = bload(p + size_t(ia)*B2) * (f3a_0 * f4a_0);
            BVec pa1 = bload(p + size_t(ia)*B2 + BLANES) * (f3a_1 * f4a_1);
            BVec pb0 = bload(p + size_t(ib)*B2) * (f3b_0 * f4b_0);
            BVec pb1 = bload(p + size_t(ib)*B2 + BLANES) * (f3b_1 * f4b_1);

            BVec f5a_0 = becke_step_vec_rev(ra0, rs5_0, row_s5[ia]);
            BVec f5a_1 = becke_step_vec_rev(ra1, rs5_1, row_s5[ia]);
            BVec f5b_0 = becke_step_vec_rev(rb0, rs5_0, row_s5[ib]);
            BVec f5b_1 = becke_step_vec_rev(rb1, rs5_1, row_s5[ib]);
            ps5_0 = complement_product(complement_product(ps5_0, f5a_0), f5b_0);
            ps5_1 = complement_product(complement_product(ps5_1, f5a_1), f5b_1);

            bstore(p + size_t(ia)*B2,          pa0 * f5a_0);
            bstore(p + size_t(ia)*B2 + BLANES, pa1 * f5a_1);
            bstore(p + size_t(ib)*B2,          pb0 * f5b_0);
            bstore(p + size_t(ib)*B2 + BLANES, pb1 * f5b_1);
        }
        for (; idx < n_rest; ++idx) {
            const int ia = rest[idx];
            BVec ra0 = bload(r + size_t(ia)*B2), ra1 = bload(r + size_t(ia)*B2 + BLANES);
            BVec f3_0 = becke_step_vec_rev(ra0, rs3_0, row_s3[ia]), f3_1 = becke_step_vec_rev(ra1, rs3_1, row_s3[ia]);
            ps3_0 = complement_product(ps3_0, f3_0); ps3_1 = complement_product(ps3_1, f3_1);
            BVec f4_0 = becke_step_vec_rev(ra0, rs4_0, row_s4[ia]), f4_1 = becke_step_vec_rev(ra1, rs4_1, row_s4[ia]);
            ps4_0 = complement_product(ps4_0, f4_0); ps4_1 = complement_product(ps4_1, f4_1);
            BVec f5_0 = becke_step_vec_rev(ra0, rs5_0, row_s5[ia]), f5_1 = becke_step_vec_rev(ra1, rs5_1, row_s5[ia]);
            ps5_0 = complement_product(ps5_0, f5_0); ps5_1 = complement_product(ps5_1, f5_1);
            bstore(p + size_t(ia)*B2,          bload(p + size_t(ia)*B2) * ((f3_0 * f4_0) * f5_0));
            bstore(p + size_t(ia)*B2 + BLANES, bload(p + size_t(ia)*B2 + BLANES) * ((f3_1 * f4_1) * f5_1));
        }
        bstore(p + size_t(s3)*B2, ps3_0); bstore(p + size_t(s3)*B2 + BLANES, ps3_1);
        bstore(p + size_t(s4)*B2, ps4_0); bstore(p + size_t(s4)*B2 + BLANES, ps4_1);
        bstore(p + size_t(s5)*B2, ps5_0); bstore(p + size_t(s5)*B2 + BLANES, ps5_1);
        vsig0 += (ps3_0 + ps4_0) + ps5_0;
        vsig1 += (ps3_1 + ps4_1) + ps5_1;
    }
#else
    // AVX2 (16 YMM registers): 3 passes of 2 S atoms (8 YMMs pinned -> zero YMM spills).
    vsig0 = bset1(0.0);
    vsig1 = bset1(0.0);
    for (int pass = 0; pass < 3; ++pass) {
        const int sa = S[2 * pass], sb = S[2 * pass + 1];
        const PairParam *row_sa = pairs + size_t(sa) * n;
        const PairParam *row_sb = pairs + size_t(sb) * n;
        BVec rsa0 = bload(r + size_t(sa)*B2), rsa1 = bload(r + size_t(sa)*B2 + BLANES);
        BVec rsb0 = bload(r + size_t(sb)*B2), rsb1 = bload(r + size_t(sb)*B2 + BLANES);
        BVec psa0 = bload(p + size_t(sa)*B2), psa1 = bload(p + size_t(sa)*B2 + BLANES);
        BVec psb0 = bload(p + size_t(sb)*B2), psb1 = bload(p + size_t(sb)*B2 + BLANES);
        for (int idx = 0; idx < n_rest; ++idx) {
            const int ia = rest[idx];
            BVec ra0 = bload(r + size_t(ia)*B2), ra1 = bload(r + size_t(ia)*B2 + BLANES);
            BVec fa0 = becke_step_vec_rev(ra0, rsa0, row_sa[ia]), fa1 = becke_step_vec_rev(ra1, rsa1, row_sa[ia]);
            psa0 = complement_product(psa0, fa0); psa1 = complement_product(psa1, fa1);
            BVec fb0 = becke_step_vec_rev(ra0, rsb0, row_sb[ia]), fb1 = becke_step_vec_rev(ra1, rsb1, row_sb[ia]);
            psb0 = complement_product(psb0, fb0); psb1 = complement_product(psb1, fb1);
            double *pi_p = p + size_t(ia)*B2;
            if (pass == 0) {
                bstore(pi_p, fa0 * fb0);
                bstore(pi_p + BLANES, fa1 * fb1);
            } else {
                bstore(pi_p, bload(pi_p) * (fa0 * fb0));
                bstore(pi_p + BLANES, bload(pi_p + BLANES) * (fa1 * fb1));
            }
        }
        bstore(p + size_t(sa)*B2, psa0); bstore(p + size_t(sa)*B2 + BLANES, psa1);
        bstore(p + size_t(sb)*B2, psb0); bstore(p + size_t(sb)*B2 + BLANES, psb1);
        vsig0 += psa0 + psb0;
        vsig1 += psa1 + psb1;
    }
#endif

    alignas(64) double sigma[B2];
    uint8_t lane_dead[B2];
    BVec vthr0, vthr1;
    // Let D be the retained denominator, E the sum of omitted products
    // and w_ub = |vol| * partial_P_A / sigma. In exact arithmetic the
    // relative weight error is E/D <= E/sigma for nonzero weights, and
    // the absolute error is at most w_ub * E/sigma. Thus the initial
    // budget for E is sigma * min(1e-12, 1e-15 / w_ub). Use the floor
    // below to handle small w_ub. Each omission subtracts the current
    // partial product from vthr0/vthr1, so all omissions share one
    // budget per lane. The active weight cutoff (skip_cut) is separate.
    constexpr double abs_tol = 1e-15, floor = abs_tol / 1e-12;
    // For a complete block owned by the nearest atom, its two
    // numerator vectors are already final and contiguous.
#ifdef __AVX512F__
    const bool same = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(own), _mm512_set1_epi32(S[0])) == 0xffff;
#else
    const bool same = _mm256_movemask_epi8(_mm256_cmpeq_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(own)), _mm256_set1_epi32(S[0]))) == -1;
#endif
    const bool uniform = same && ms == B2 && bhmin(bmin(vsig0, vsig1)) > 0;
    const double *owner_p = p + size_t(S[0])*B2;
    if (uniform) {
        auto budget = [&](int off, BVec sig) {
            BVec w = bload(vol + off) * bload(owner_p + off);
            BVec ub = bmax(w, -w) / sig;
            return (bset1(abs_tol) * sig) / bmax(bset1(floor), ub);
        };
        vthr0 = budget(0, vsig0);
        vthr1 = budget(BLANES, vsig1);
    } else {
        bstore(sigma, vsig0);
        bstore(sigma + BLANES, vsig1);

        alignas(64) double thr[B2];
        bool any_alive = false;
        for (int k = 0; k < ms; ++k) {
            int ok = own[k];
            double avp = std::abs(vol[k]) * p[size_t(ok) * B2 + k];
            // avp only decreases and sigma only grows. A weight already
            // below the active cutoff cannot re-enter the grid.
            if (avp <= skip_cut * sigma[k]) {
                lane_dead[k] = 1;
                thr[k] = double(n);
            } else {
                lane_dead[k] = 0;
                any_alive = true;
                need_owner[ok] |= uint8_t(1u << (k / BLANES));
                double w_ub = avp / sigma[k];
                thr[k] = abs_tol * sigma[k] / std::max(floor, w_ub);
            }
        }
        for (int k = ms; k < B2; ++k) { lane_dead[k] = 1; thr[k] = double(n); }
        if (!any_alive) {
            std::fill_n(weights_dst, ms, 0.0);
            return;
        }

        vthr0 = bload(thr);
        vthr1 = bload(thr + BLANES);
    }
    int n_act_in = 0, n_dead = 0;
    for (int idx = 0; idx < n_rest; ++idx) {
        int i = rest[idx];
        const double *pi_p = p + size_t(i) * B2;
        BVec pi0 = bload(pi_p), pi1 = bload(pi_p + BLANES);
        if (need_owner[i] || bvec2_any_gt(pi0, pi1, vthr0, vthr1)) {
            act[n_act_in++] = i;
        } else {
            vthr0 -= pi0;
            vthr1 -= pi1;
            dead[n_dead++] = i;
        }
    }

    if (n_act_in > 0) {
        // On longer lists, keep the surviving atoms at the front.
        // Pairs of two already excluded atoms need no switch.
        int n_al = 1;
        for (int u = 1; u < n_act_in; ++u) {
            const int a = act[u];
            const PairParam *row_a = pairs + size_t(a) * n;
            BVec ra0 = bload(r + size_t(a)*B2), ra1 = bload(r + size_t(a)*B2 + BLANES);
            BVec pa0 = bload(p + size_t(a)*B2), pa1 = bload(p + size_t(a)*B2 + BLANES);

            for (int v = 0; v < n_al; ++v) {
                int b = act[v];
                BVec f0 = becke_step_vec(ra0, bload(r + size_t(b)*B2), row_a[b]);
                BVec f1 = becke_step_vec(ra1, bload(r + size_t(b)*B2 + BLANES), row_a[b]);
                pa0 *= f0;
                pa1 *= f1;
                double *pb_p = p + size_t(b) * B2;
                bstore(pb_p,          complement_product(bload(pb_p), f0));
                bstore(pb_p + BLANES, complement_product(bload(pb_p + BLANES), f1));
            }
            if (n_act_in > 16 && !need_owner[a] && !bvec2_any_gt(pa0, pa1, vthr0, vthr1)) {
                vthr0 -= pa0;
                vthr1 -= pa1;
                continue;
            }
            if (n_al < u) {
                for (int v = n_al; v < u; ++v) {
                    const int j = act[v];
                    pa0 *= becke_step_vec(ra0, bload(r + size_t(j)*B2), row_a[j]);
                    pa1 *= becke_step_vec(ra1, bload(r + size_t(j)*B2 + BLANES), row_a[j]);
                }
                act[u] = act[n_al];
                act[n_al] = a;
            }
            ++n_al;
            bstore(p + size_t(a)*B2, pa0);
            bstore(p + size_t(a)*B2 + BLANES, pa1);
        }

        for (int u = 0; u < n_al; ++u) {
            const int a = act[u];
            uint8_t mk = need_owner[a];
            BVec pa0 = bload(p + size_t(a)*B2), pa1 = bload(p + size_t(a)*B2 + BLANES);
            if (!bvec2_any_gt(pa0, pa1, vthr0, vthr1)) {
                // The mutual factors may now put every remaining point
                // of this owner below the existing active weight cutoff.
                if (mk && skip_cut) {
                    mk = 0;
                    for (int k = 0; k < ms; ++k) {
                        if (own[k] != a || lane_dead[k]) continue;
                        double avp = std::abs(vol[k]) * p[size_t(a) * B2 + k];
                        if (avp <= skip_cut * sigma[k]) lane_dead[k] = 1;
                        else mk |= uint8_t(1u << (k / BLANES));
                    }
                }
                if (!mk) {
                    vthr0 -= pa0;
                    vthr1 -= pa1;
                    continue;
                }
            }

            const BVec ra0 = bload(r + size_t(a)*B2), ra1 = bload(r + size_t(a)*B2 + BLANES);
            const PairParam *row_a = pairs + size_t(a) * n;
            // A distant atom often contributes to only one vector.
            // Retest both after each batch, always completing required lanes.
            auto apply_pair = [&](int j) {
                pa0 *= becke_step_vec(ra0, bload(r + size_t(j)*B2), row_a[j]);
                pa1 *= becke_step_vec(ra1, bload(r + size_t(j)*B2 + BLANES), row_a[j]);
            };
            int d = 0;
            bool use0, use1;
            for (;;) {
                use0 = (mk & 1) || bvec_any_gt(pa0, vthr0);
                use1 = (mk & 2) || bvec_any_gt(pa1, vthr1);
                if (!use0 || !use1 || d + 8 > n_dead) break;
#pragma GCC unroll 8
                for (int k = 0; k < 8; ++k) apply_pair(dead[d + k]);
                d += 8;
            }
            if (!use0 && !use1) {
                vthr0 -= pa0;
                vthr1 -= pa1;
                continue;
            }
            if (use0 != use1) {
                const int off = use1 ? BLANES : 0;
                BVec pa = use1 ? pa1 : pa0;
                const BVec ra = use1 ? ra1 : ra0;
                auto apply_one = [&](int j) {
                    pa *= becke_step_vec(ra, bload(r + size_t(j)*B2 + off), row_a[j]);
                };
                for (; d + 8 <= n_dead; d += 8) {
#pragma GCC unroll 8
                    for (int k = 0; k < 8; ++k) apply_one(dead[d + k]);
                    if (!mk && !bvec_any_gt(pa, use1 ? vthr1 : vthr0)) break;
                }
                if (d + 8 <= n_dead) {
                    vthr0 -= use0 ? pa : pa0;
                    vthr1 -= use1 ? pa : pa1;
                    continue;
                }
                for (; d < n_dead; ++d) apply_one(dead[d]);
                if (mk) bstore(p + size_t(a)*B2 + off, pa);
                if (use1) { vsig1 += pa; vthr0 -= pa0; }
                else      { vsig0 += pa; vthr1 -= pa1; }
                continue;
            }
            for (; d < n_dead; ++d) apply_pair(dead[d]);
            if (mk) {
                bstore(p + size_t(a)*B2, pa0);
                bstore(p + size_t(a)*B2 + BLANES, pa1);
            }
            vsig0 += pa0;
            vsig1 += pa1;
        }
    }

    if (uniform) {
        bstore(weights_dst, bload(vol) * bload(owner_p) / vsig0);
        bstore(weights_dst + BLANES, bload(vol + BLANES) * bload(owner_p + BLANES) / vsig1);
        return;
    }
    bstore(sigma, vsig0);
    bstore(sigma + BLANES, vsig1);
    for (int k = 0; k < ms; ++k) need_owner[own[k]] = 0;
    for (int k = 0; k < ms; ++k) {
        if (lane_dead[k]) {
            weights_dst[k] = 0.0;
        } else {
            weights_dst[k] = vol[k] * p[size_t(own[k]) * B2 + k] / sigma[k];
        }
    }
}

// Compute 64-point native shell screening labels directly from packed SoA (n_panels, 3, B) panels.
extern "C" void DFT_KERNEL(screen_panels)(Factor factor, int cart, int nbas, const int *atm,
                                          const int *bas, const double *env, int n_panels,
                                          const double *panels, int bins, double cutoff,
                                          uint8_t *mask) {
    if (n_panels <= 0 || nbas <= 0) return;
    struct Shell {
        double alpha, half_l, peak, log_c, tail, peak_hl_log, rr_zero;
    };
    constexpr int D = 16;
    struct Centers { double x[D], y[D], z[D]; };
    vector<Centers> centers;
    struct AtomRun {
        double rr_cut;
        int i0, i1;
    };
    vector<Shell> bounds(nbas);
    const double scale = -bins / std::log(std::min(cutoff, .1));

    auto eval_val = [&](const Shell &sh, double rr) {
        double r2 = std::max(rr, sh.peak);
        double log_ao = (sh.alpha * rr >= 2. ? sh.tail : sh.log_c) - sh.alpha * r2;
        if (sh.half_l) log_ao += sh.half_l * std::log(r2);
        return bins + log_ao * scale;
    };

    for (int i = 0; i < nbas; ++i) {
        const int *sh = bas + 8 * i;
        const double *alpha = env + sh[5], *coeff = env + sh[6];
        int l = sh[1], np = sh[2], nc = sh[3];
        double a = *std::min_element(alpha, alpha + np), c = 0.;
        for (int j = 0; j < np * nc; ++j) c = std::max(c, std::abs(coeff[j]));
        double tail = 0.;
        for (int p = 0; p < np; ++p) {
            double cp = 0.;
            for (int j = 0; j < nc; ++j)
                cp = std::max(cp, std::abs(coeff[j * np + p]));
            tail += cp * std::exp(-2 * (alpha[p] - a) / a);
        }
        double fac = (!cart && l >= 2) ? std::sqrt((2 * l + 1) / (4 * M_PI)) : factor(l);
        double hl = .5 * l;
        double pk = hl / a;
        double pk_hll = hl ? (hl * std::log(pk)) : 0.0;
        Shell sb{a, hl, pk, std::log(c * fac), std::log(std::min(c, tail) * fac), pk_hll, 1e300};
        if (eval_val(sb, pk) <= -1e-7) {
            // A small tail at the peak does not bound the larger
            // contraction coefficient used closer to the nucleus.
            sb.rr_zero = pk;
        } else if (eval_val(sb, 1e9) <= -1e-7) {
            double lo = pk, hi = std::max(pk + 1.0, (bins / scale + std::max(sb.log_c, 0.0) + 20.0) / std::max(a, 1e-12));
            if (hi > 1e9) hi = 1e9;
            while (hi < 1e9 && eval_val(sb, hi) > -1e-7) hi = std::min(1e9, hi * 2.0);
            for (int it = 0; it < 52; ++it) {
                double mid = 0.5 * (lo + hi);
                if (eval_val(sb, mid) <= -1e-7) hi = mid;
                else lo = mid;
            }
            sb.rr_zero = hi;
        }
        bounds[i] = sb;
    }

    vector<AtomRun> runs;
    runs.reserve(nbas);
    for (int i = 0; i < nbas;) {
        int atom = bas[i * 8];
        int j = i + 1;
        double rr_cut = bounds[i].rr_zero;
        while (j < nbas && bas[j * 8] == atom) {
            if (bounds[j].rr_zero > rr_cut) rr_cut = bounds[j].rr_zero;
            ++j;
        }
        const double *r = env + atm[atom * 6 + 1];
        int k = int(runs.size()) % D;
        if (k == 0) centers.emplace_back();
        auto &c = centers.back();
        c.x[k] = r[0];
        c.y[k] = r[1];
        c.z[k] = r[2];
        runs.push_back({rr_cut, i, j});
        i = j;
    }
    const int n_runs = int(runs.size());

#pragma omp parallel for schedule(static)
    for (int b = 0; b < n_panels; ++b) {
        const double *px = panels + size_t(b) * 3 * B;
        const double *py = px + B, *pz = px + 2 * B;
        uint8_t *mrow = mask + size_t(b) * nbas;
        std::fill_n(mrow, nbas, uint8_t(0));

        // SIMD over centers keeps one running minimum per lane.
        for (int base = 0; base < n_runs; base += D) {
            const auto &c = centers[base / D];
            double dist[D];
            std::fill_n(dist, D, 1e9);
            for (int g = 0; g < B; ++g) {
#pragma omp simd
                for (int k = 0; k < D; ++k) {
                    double x = px[g] - c.x[k], y = py[g] - c.y[k], z = pz[g] - c.z[k];
                    dist[k] = std::min(dist[k], std::fma(x, x, std::fma(y, y, z*z)));
                }
            }
            for (int k = 0; k < std::min(D, n_runs - base); ++k) {
                const auto &rn = runs[base + k];
                if (rn.rr_cut <= 0.) continue;
                const double rr = dist[k];
                if (rr > rn.rr_cut) continue;

                bool have_log_rr = false;
                double log_rr = 0.0;
                for (int i = rn.i0; i < rn.i1; ++i) {
                    const auto &sh = bounds[i];
                    if (rr > sh.rr_zero) continue;
                    double log_ao;
                    if (rr <= sh.peak) {
                        log_ao = (sh.alpha * rr >= 2. ? sh.tail : sh.log_c) - sh.alpha * sh.peak + sh.peak_hl_log;
                    } else {
                        log_ao = (sh.alpha * rr >= 2. ? sh.tail : sh.log_c) - sh.alpha * rr;
                        if (sh.half_l) {
                            if (!have_log_rr) {
                                log_rr = std::log(rr);
                                have_log_rr = true;
                            }
                            log_ao += sh.half_l * log_rr;
                        }
                    }
                    double val = bins + log_ao * scale;
                    if (val > 0.0)
                        mrow[i] = val > 254.0 ? uint8_t(255) : uint8_t(val + 1.0);
                }
            }
        }
    }
}

// Zero-copy native grid construction:
// 1. Element-table bounding box and stable 30-bit Hilbert radix sort.
// 2. Streamed L1-stack explicit-SIMD pruned Becke partition writing survivors directly into panels_out/weights_out.
// 3. Overwrite-free in-place panel compaction + 64-point native shell screening.
extern "C" int DFT_KERNEL(build_native_grid)(
        Factor factor, int cart, int nbas,
        const int *atm, const int *bas, const double *env,
        int bins, double grid_cutoff,
        int n, int ng,
        const double *u_xyz, const double *u_vol,
        int n_uelem, int n_uang,
        const double *rad_all, const double *rw_all, const int *ang_id_all,
        const int *uelem_rad_off, const int *uelem_u_off,
        const double *uang_xyzw, const int *uang_off,
        const int *atom_u_off, const int *atom_grid_off,
        const double *atoms, const double *adjust,
        double *panels_out, double *weights_out, uint8_t *screen_out,
        int capture_physical, double *phys_coords_out,
        double *prof_times) {
    const double t0 = prof_times ? omp_get_wtime() : 0.0;
    if (ng <= 0) return 0;

    // 1. Exact bounding box + SoA unique atomic grids (expanded directly from radial x Lebedev tables when n_uelem > 0).
    struct FreeDel { void operator()(void *p) const { std::free(p); } };
    int u_tot = (n_uelem > 0) ? uelem_u_off[n_uelem] : 0;
    if (n_uelem <= 0) {
        for (int o = 0; o < n; ++o) {
            int end_u = atom_u_off[o] + (atom_grid_off[o + 1] - atom_grid_off[o]);
            if (end_u > u_tot) u_tot = end_u;
        }
    }
    std::unique_ptr<double[], FreeDel> u_soa(
        static_cast<double *>(std::malloc(std::max<size_t>(1, size_t(3) * u_tot) * sizeof(double))));
    std::unique_ptr<double[], FreeDel> u_vol_buf;
    double *ux_all = u_soa.get();
    double *uy_all = ux_all + u_tot;
    double *uz_all = ux_all + 2 * size_t(u_tot);
    const double *uvol_all = u_vol;

    struct Box3 { int u0, len; double lo[3], hi[3]; };
    vector<Box3> u_boxes;
    vector<int> atom_box_id(n, 0);

    if (n_uelem > 0) {
        double *uvol_dst = static_cast<double *>(std::malloc(std::max<size_t>(1, size_t(u_tot)) * sizeof(double)));
        u_vol_buf.reset(uvol_dst);
        uvol_all = uvol_dst;
        u_boxes.resize(n_uelem);

#pragma omp parallel for schedule(dynamic, 1) if (n_uelem > 1)
        for (int ue = 0; ue < n_uelem; ++ue) {
            const int r0 = uelem_rad_off[ue], r1 = uelem_rad_off[ue + 1];
            const int n_rad = r1 - r0;
            const int u0 = uelem_u_off[ue];
            int out = u0;
            int idx_stack[256];
            vector<int> idx_heap;
            int *idx_buf = idx_stack;
            if (n_rad > 256) {
                idx_heap.resize(n_rad);
                idx_buf = idx_heap.data();
            }

            BVec vxmin = bset1(1e300), vxmax = bset1(-1e300);
            BVec vymin = bset1(1e300), vymax = bset1(-1e300);
            BVec vzmin = bset1(1e300), vzmax = bset1(-1e300);

            for (int aid = 0; aid < n_uang; ++aid) {
                int n_idx = 0;
                for (int r = r0; r < r1; ++r)
                    if (ang_id_all[r] == aid) idx_buf[n_idx++] = r;
                if (n_idx == 0) continue;

                const int a0 = uang_off[aid];
                const int n_a = uang_off[aid + 1] - a0;
                const double *ang = uang_xyzw + 4 * size_t(a0);

                for (int i0 = 0; i0 < n_idx; i0 += 12) {
                    const int cnt = std::min(12, n_idx - i0);
                    alignas(64) double rv_pad[16], rw_pad[16];
                    for (int m = 0; m < cnt; ++m) {
                        int ri = idx_buf[i0 + m];
                        rv_pad[m] = rad_all[ri];
                        rw_pad[m] = rw_all[ri];
                    }
                    for (int m = cnt; m < 16; ++m) {
                        rv_pad[m] = rv_pad[cnt - 1];
                        rw_pad[m] = rw_pad[cnt - 1];
                    }
#ifdef __AVX512F__
                    const BVec vrv0 = bload(rv_pad), vrw0 = bload(rw_pad);
                    if (cnt <= 8) {
                        for (int j = 0; j < n_a; ++j) {
                            BVec vgx = bset1(ang[4 * j]),     vgy = bset1(ang[4 * j + 1]);
                            BVec vgz = bset1(ang[4 * j + 2]), vgw = bset1(ang[4 * j + 3]);
                            BVec vx0 = vrv0 * vgx, vy0 = vrv0 * vgy, vz0 = vrv0 * vgz;
                            bstore(ux_all + out, vx0);
                            bstore(uy_all + out, vy0);
                            bstore(uz_all + out, vz0);
                            bstore(uvol_dst + out, vrw0 * vgw);
                            vxmin = bmin(vxmin, vx0); vxmax = bmax(vxmax, vx0);
                            vymin = bmin(vymin, vy0); vymax = bmax(vymax, vy0);
                            vzmin = bmin(vzmin, vz0); vzmax = bmax(vzmax, vz0);
                            out += cnt;
                        }
                    } else {
                        const BVec vrv1 = bload(rv_pad + 8), vrw1 = bload(rw_pad + 8);
                        for (int j = 0; j < n_a; ++j) {
                            BVec vgx = bset1(ang[4 * j]),     vgy = bset1(ang[4 * j + 1]);
                            BVec vgz = bset1(ang[4 * j + 2]), vgw = bset1(ang[4 * j + 3]);
                            BVec vx0 = vrv0 * vgx, vy0 = vrv0 * vgy, vz0 = vrv0 * vgz;
                            BVec vx1 = vrv1 * vgx, vy1 = vrv1 * vgy, vz1 = vrv1 * vgz;
                            bstore(ux_all + out, vx0);     bstore(ux_all + out + 8, vx1);
                            bstore(uy_all + out, vy0);     bstore(uy_all + out + 8, vy1);
                            bstore(uz_all + out, vz0);     bstore(uz_all + out + 8, vz1);
                            bstore(uvol_dst + out, vrw0 * vgw);
                            bstore(uvol_dst + out + 8, vrw1 * vgw);
                            vxmin = bmin(vxmin, bmin(vx0, vx1)); vxmax = bmax(vxmax, bmax(vx0, vx1));
                            vymin = bmin(vymin, bmin(vy0, vy1)); vymax = bmax(vymax, bmax(vy0, vy1));
                            vzmin = bmin(vzmin, bmin(vz0, vz1)); vzmax = bmax(vzmax, bmax(vz0, vz1));
                            out += cnt;
                        }
                    }
#else
                    const BVec vrv0 = bload(rv_pad),     vrw0 = bload(rw_pad);
                    const BVec vrv1 = bload(rv_pad + 4), vrw1 = bload(rw_pad + 4);
                    const BVec vrv2 = bload(rv_pad + 8), vrw2 = bload(rw_pad + 8);
                    for (int j = 0; j < n_a; ++j) {
                        BVec vgx = bset1(ang[4 * j]),     vgy = bset1(ang[4 * j + 1]);
                        BVec vgz = bset1(ang[4 * j + 2]), vgw = bset1(ang[4 * j + 3]);
                        BVec vx0 = vrv0 * vgx, vy0 = vrv0 * vgy, vz0 = vrv0 * vgz;
                        bstore(ux_all + out, vx0);
                        bstore(uy_all + out, vy0);
                        bstore(uz_all + out, vz0);
                        bstore(uvol_dst + out, vrw0 * vgw);
                        vxmin = bmin(vxmin, vx0); vxmax = bmax(vxmax, vx0);
                        vymin = bmin(vymin, vy0); vymax = bmax(vymax, vy0);
                        vzmin = bmin(vzmin, vz0); vzmax = bmax(vzmax, vz0);
                        if (cnt > 4) {
                            BVec vx1 = vrv1 * vgx, vy1 = vrv1 * vgy, vz1 = vrv1 * vgz;
                            bstore(ux_all + out + 4, vx1);
                            bstore(uy_all + out + 4, vy1);
                            bstore(uz_all + out + 4, vz1);
                            bstore(uvol_dst + out + 4, vrw1 * vgw);
                            vxmin = bmin(vxmin, vx1); vxmax = bmax(vxmax, vx1);
                            vymin = bmin(vymin, vy1); vymax = bmax(vymax, vy1);
                            vzmin = bmin(vzmin, vz1); vzmax = bmax(vzmax, vz1);
                        }
                        if (cnt > 8) {
                            BVec vx2 = vrv2 * vgx, vy2 = vrv2 * vgy, vz2 = vrv2 * vgz;
                            bstore(ux_all + out + 8, vx2);
                            bstore(uy_all + out + 8, vy2);
                            bstore(uz_all + out + 8, vz2);
                            bstore(uvol_dst + out + 8, vrw2 * vgw);
                            vxmin = bmin(vxmin, vx2); vxmax = bmax(vxmax, vx2);
                            vymin = bmin(vymin, vy2); vymax = bmax(vymax, vy2);
                            vzmin = bmin(vzmin, vz2); vzmax = bmax(vzmax, vz2);
                        }
                        out += cnt;
                    }
#endif
                }
            }
            if (out > u0) {
                u_boxes[ue] = {u0, out - u0,
                               {bhmin(vxmin), bhmin(vymin), bhmin(vzmin)},
                               {bhmax(vxmax), bhmax(vymax), bhmax(vzmax)}};
            } else {
                u_boxes[ue] = {u0, 0, {1e300, 1e300, 1e300}, {-1e300, -1e300, -1e300}};
            }
        }
        for (int o = 0; o < n; ++o) {
            int u0 = atom_u_off[o];
            for (int ue = 0; ue < n_uelem; ++ue) {
                if (u_boxes[ue].u0 == u0) { atom_box_id[o] = ue; break; }
            }
        }
    } else {
        for (int o = 0; o < n; ++o) {
            int u0 = atom_u_off[o], len = atom_grid_off[o + 1] - atom_grid_off[o];
            int bid = -1;
            for (int j = 0; j < int(u_boxes.size()); ++j) {
                if (u_boxes[j].u0 == u0 && u_boxes[j].len == len) { bid = j; break; }
            }
            if (bid < 0) {
                bid = int(u_boxes.size());
                Box3 bx{u0, len, {1e300, 1e300, 1e300}, {-1e300, -1e300, -1e300}};
                const double *p = u_xyz + 3 * size_t(u0);
                double *ux_dst = ux_all + u0, *uy_dst = uy_all + u0, *uz_dst = uz_all + u0;
                for (int k = 0; k < len; ++k) {
                    double x = p[3 * k], y = p[3 * k + 1], z = p[3 * k + 2];
                    ux_dst[k] = x;
                    uy_dst[k] = y;
                    uz_dst[k] = z;
                    if (x < bx.lo[0]) bx.lo[0] = x;
                    if (y < bx.lo[1]) bx.lo[1] = y;
                    if (z < bx.lo[2]) bx.lo[2] = z;
                    if (x > bx.hi[0]) bx.hi[0] = x;
                    if (y > bx.hi[1]) bx.hi[1] = y;
                    if (z > bx.hi[2]) bx.hi[2] = z;
                }
                u_boxes.push_back(bx);
            }
            atom_box_id[o] = bid;
        }
    }
    const double t_u = prof_times ? omp_get_wtime() : 0.0;
    double origin[3] = {1e300, 1e300, 1e300};
    double max_c[3] = {-1e300, -1e300, -1e300};
    for (int o = 0; o < n; ++o) {
        int len = atom_grid_off[o + 1] - atom_grid_off[o];
        if (len <= 0) continue;
        const auto &bx = u_boxes[atom_box_id[o]];
        for (int d = 0; d < 3; ++d) {
            double lo = bx.lo[d] + atoms[3 * o + d];
            double hi = bx.hi[d] + atoms[3 * o + d];
            if (lo < origin[d]) origin[d] = lo;
            if (hi > max_c[d]) max_c[d] = hi;
        }
    }
    const double span = std::max({max_c[0] - origin[0], max_c[1] - origin[1], max_c[2] - origin[2], 1e-30});
    const double scale10 = 1023.0 / span;

    // Coarse O(1) owner lookup table: 1 entry per 256 grid indices (L1-resident, ~35 KB on Water47).
    const int n_lut = (ng >> 8) + 2;
    vector<int32_t> owner_lut(n_lut, 0);
    for (int o = 0; o < n; ++o) {
        int b0 = atom_grid_off[o] >> 8;
        int b1 = (atom_grid_off[o + 1] - 1) >> 8;
        for (int b = b0; b <= b1; ++b) {
            if (atom_grid_off[o] <= (b << 8)) owner_lut[b] = o;
        }
    }

    // Standalone get_partition scatters weights back to atom order.
    // Borrow its x column for the permutation until the scatter finishes.
    double *order = capture_physical == 2 ? phys_coords_out : weights_out;
    // 2. Distribute the high 12 bits first, then two local 9-bit passes.
    if (capture_physical == 2 && n <= 16) {
        // Dense partitioning needs no spatial neighbors.
        for (int g = 0; g < ng; ++g)
            std::memcpy(order + g, &g, sizeof(g));
    } else {
        auto *keys = reinterpret_cast<unsigned char *>(capture_physical ? phys_coords_out + ng : panels_out);
        struct Record { int index; uint32_t key; };
        constexpr int NBK = 4096;
        const int nth = omp_get_max_threads();
        vector<int> th_hist(size_t(nth) * NBK, 0);
        vector<int> bucket_off(NBK + 1, 0);
        vector<int> active_bk;
        active_bk.reserve(NBK);

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nt = omp_get_num_threads();
            const int i0 = int((int64_t(ng) * tid) / nt);
            const int i1 = int((int64_t(ng) * (tid + 1)) / nt);
            int *h = th_hist.data() + size_t(tid) * NBK;
            const BVec vox = bset1(origin[0]), voy = bset1(origin[1]), voz = bset1(origin[2]);
            const BVec vscale = bset1(scale10);
            alignas(64) uint32_t kbatch[HILB_W];

            if (i0 < i1) {
                int o0 = int(std::upper_bound(atom_grid_off, atom_grid_off + n + 1, i0) - atom_grid_off) - 1;
                for (int o = o0; o < n && atom_grid_off[o] < i1; ++o) {
                    int g_start = std::max(i0, atom_grid_off[o]);
                    int g_end = std::min(i1, atom_grid_off[o + 1]);
                    int u_base = atom_u_off[o] - atom_grid_off[o];
                    double ax = atoms[3 * o], ay = atoms[3 * o + 1], az = atoms[3 * o + 2];
                    BVec vax = bset1(ax), vay = bset1(ay), vaz = bset1(az);
                    int g = g_start;
                    for (; g + HILB_W <= g_end; g += HILB_W) {
                        int u = u_base + g;
                        hilbert_keys30_simd(ux_all + u, uy_all + u, uz_all + u,
                                            vax, vay, vaz, vox, voy, voz, vscale, kbatch);
                        std::memcpy(keys + size_t(g) * sizeof(uint32_t), kbatch, sizeof(kbatch));
                        for (int l = 0; l < HILB_W; ++l)
                            h[int(kbatch[l] >> 18)]++;
                    }
                    for (; g < g_end; ++g) {
                        int u = u_base + g;
                        uint32_t key = hilbert_key_coords30(ux_all[u] + ax, uy_all[u] + ay, uz_all[u] + az, origin, scale10);
                        std::memcpy(keys + size_t(g) * sizeof(key), &key, sizeof(key));
                        h[int(key >> 18)]++;
                    }
                }
            }
#pragma omp barrier
#pragma omp single
            {
                int acc = 0;
                for (int b = 0; b < NBK; ++b) {
                    bucket_off[b] = acc;
                    for (int t = 0; t < nt; ++t) {
                        int c = th_hist[size_t(t) * NBK + b];
                        th_hist[size_t(t) * NBK + b] = acc;
                        acc += c;
                    }
                    if (acc - bucket_off[b] > 1)
                        active_bk.push_back(b);
                }
                bucket_off[NBK] = acc;
                std::sort(active_bk.begin(), active_bk.end(), [&](int a, int b) {
                    return (bucket_off[a + 1] - bucket_off[a]) > (bucket_off[b + 1] - bucket_off[b]);
                });
            }
            for (int g = i0; g < i1; ++g) {
                uint32_t key;
                std::memcpy(&key, keys + size_t(g) * sizeof(key), sizeof(key));
                int b = int(key >> 18);
                Record rec{g, key};
                std::memcpy(order + h[b]++, &rec, sizeof(rec));
            }
#pragma omp barrier
#pragma omp for schedule(dynamic)
            for (int ai = 0; ai < int(active_bk.size()); ++ai) {
                int b = active_bk[ai];
                int lo = bucket_off[b], hi = bucket_off[b+1];
                int h0[512] = {}, h1[512] = {};
                for (int g = lo; g < hi; ++g) {
                    Record rec;
                    std::memcpy(&rec, order + g, sizeof(rec));
                    ++h0[rec.key & 511];
                    ++h1[(rec.key >> 9) & 511];
                }
                int x = lo, y = lo;
                for (int k = 0; k < 512; ++k) {
                    int c0 = h0[k], c1 = h1[k];
                    h0[k] = x;
                    h1[k] = y;
                    x += c0;
                    y += c1;
                }
                for (int g = lo; g < hi; ++g) {
                    Record rec;
                    std::memcpy(&rec, order + g, sizeof(rec));
                    std::memcpy(keys + size_t(h0[rec.key & 511]++) * sizeof(rec), &rec, sizeof(rec));
                }
                for (int g = lo; g < hi; ++g) {
                    Record rec;
                    std::memcpy(&rec, keys + size_t(g) * sizeof(rec), sizeof(rec));
                    std::memcpy(order + h1[(rec.key >> 9) & 511]++, &rec.index, sizeof(int));
                }
            }
        }
    }

    const double t1 = prof_times ? omp_get_wtime() : 0.0;

    // 3. Streamed L1-stack Becke partition writing surviving points directly into panels_out / weights_out.
    const int n_panels_raw = (ng + B - 1) / B;
    vector<int> panel_cnt(n_panels_raw + 1, 0);
    const double wcut = std::min(1e-20, grid_cutoff / double(ng));

    vector<PairParam> pairs;
    if (n > 1) {
        pairs.resize(size_t(n) * n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                double dx = atoms[3 * i]     - atoms[3 * j];
                double dy = atoms[3 * i + 1] - atoms[3 * j + 1];
                double dz = atoms[3 * i + 2] - atoms[3 * j + 2];
                double vd = kSqrt0p5 / std::sqrt(dx * dx + dy * dy + dz * dz);
                double ai = kSqrt0p5 * adjust[size_t(i) * n + j];
                double aj = kSqrt0p5 * adjust[size_t(j) * n + i];
                pairs[size_t(i) * n + j] = {vd, 2 * ai * vd * vd, ai};
                pairs[size_t(j) * n + i] = {vd, 2 * aj * vd * vd, aj};
            }
        }
    }

    const int n_pad = ((n + BLANES - 1) / BLANES) * BLANES;
    const int n_soa_cap = std::max(n_pad, BLANES);
    vector<double> atoms_soa(size_t(3) * n_soa_cap, 0.0);
    double *atoms_x = atoms_soa.data();
    double *atoms_y = atoms_x + n_soa_cap;
    double *atoms_z = atoms_y + n_soa_cap;
    for (int i = 0; i < n; ++i) {
        atoms_x[i] = atoms[3 * i];
        atoms_y[i] = atoms[3 * i + 1];
        atoms_z[i] = atoms[3 * i + 2];
    }


#pragma omp parallel
    {
        constexpr int B2 = 2 * BLANES;
        const size_t stride = (n <= 16) ? size_t(B) : size_t(B2);
        vector<double> buf(n > 1 ? (size_t(2) * n * stride + 16) : 16);
        double *r = reinterpret_cast<double *>((uintptr_t(buf.data()) + 63) & ~uintptr_t(63));
        double *p = r + size_t(n) * stride;
        vector<double> d2_vec(n_soa_cap);
        vector<uint8_t> tag(n, 0), need_owner(n, 0);
        vector<int> rest(n), act(n), dead(n);

        alignas(64) double bx[B], by[B], bz[B], vol[B], w_panel[B];
        int32_t own[B];
        int S[becke_near];
        double prev_center[3] = {}, reuse = 0.;
        constexpr int chunk = 16;
        double skip_cut = 0.;

#pragma omp for schedule(dynamic, chunk)
        for (int pb = 0; pb < n_panels_raw; ++pb) {
            const int g = pb * B;
            const int m = std::min(B, ng - g);
            for (int k = 0; k < m; ++k) {
                int src_i;
                std::memcpy(&src_i, order + g + k, sizeof(src_i));
                int o = owner_lut[src_i >> 8];
                while (src_i >= atom_grid_off[o + 1]) ++o;
                int u_idx = atom_u_off[o] + (src_i - atom_grid_off[o]);
                bx[k] = ux_all[u_idx] + atoms_x[o];
                by[k] = uy_all[u_idx] + atoms_y[o];
                bz[k] = uz_all[u_idx] + atoms_z[o];
                vol[k] = uvol_all[u_idx];
                own[k] = o;
            }
            for (int k = m; k < B; ++k) {
                bx[k] = bx[m - 1];
                by[k] = by[m - 1];
                bz[k] = bz[m - 1];
                vol[k] = 0.0;
                own[k] = own[m - 1];
            }

            if (n <= 1) {
                std::copy_n(vol, m, w_panel);
            } else if (n <= 16) {
                becke_panel_small_simd(n, m, bx, by, bz, own, vol, atoms, pairs.data(),
                                       r, p, w_panel);
            } else {
                select_becke_atoms(n, n_pad, m, bx, by, bz, atoms_x, atoms_y, atoms_z,
                                   d2_vec.data(), tag.data(), S, rest.data(),
                                   prev_center, reuse, pb % chunk == 0);
                // Wait for a retained point before using the cutoff so
                // all-small grids keep their weights. Reset per chunk.
                if (pb % chunk == 0) skip_cut = 0.;
                for (int s_off = 0; s_off < m; s_off += B2) {
                    const int ms = std::min(B2, m - s_off);
                    becke_vec2_simd(n, ms, bx + s_off, by + s_off, bz + s_off,
                                    own + s_off, vol + s_off,
                                    atoms_x, atoms_y, atoms_z, pairs.data(),
                                    r, p, S, need_owner.data(),
                                    rest.data(), act.data(), dead.data(), skip_cut, w_panel + s_off);
                    if (!skip_cut && std::abs(w_panel[s_off]) > wcut) skip_cut = wcut;
                }
            }

            if (capture_physical == 2) {
                for (int k = 0; k < m; ++k) {
                    int dst;
                    std::memcpy(&dst, order + g + k, sizeof(dst));
                    weights_out[dst] = w_panel[k];
                }
                continue;
            }
            if (capture_physical) {
                for (int k = 0; k < m; ++k) {
                    phys_coords_out[3 * size_t(g + k)]     = bx[k];
                    phys_coords_out[3 * size_t(g + k) + 1] = by[k];
                    phys_coords_out[3 * size_t(g + k) + 2] = bz[k];
                    weights_out[g + k] = w_panel[k];
                }
                continue;
            }

            double *opan = panels_out + size_t(pb) * 3 * B;
            double *ow = weights_out + size_t(pb) * B;
            int c = 0;
            for (int k = 0; k < m; ++k) {
                double w = w_panel[k];
                if (std::abs(w) > wcut) {
                    opan[c]         = bx[k];
                    opan[B + c]     = by[k];
                    opan[2 * B + c] = bz[k];
                    ow[c]           = w;
                    ++c;
                }
            }
            panel_cnt[pb] = c;
            // Like _weight_mask, retain the original grid if no panel
            // has an above-cutoff weight. Otherwise skip empty panels.
            if (c == 0) {
                std::copy_n(bx, m, opan);
                std::copy_n(by, m, opan + B);
                std::copy_n(bz, m, opan + 2 * B);
                std::copy_n(w_panel, m, ow);
            }
        }
        if (capture_physical == 2) {
            // The permutation is no longer needed. Stream each atom's
            // coordinates directly into the three contiguous output columns.
#pragma omp for schedule(static)
            for (int a = 0; a < n; ++a) {
                int g = atom_grid_off[a], u = atom_u_off[a];
                for (; g < atom_grid_off[a + 1]; ++g, ++u) {
                    phys_coords_out[g] = ux_all[u] + atoms_x[a];
                    phys_coords_out[size_t(ng) + g] = uy_all[u] + atoms_y[a];
                    phys_coords_out[2 * size_t(ng) + g] = uz_all[u] + atoms_z[a];
                }
            }
        }
    }


    const double t2 = prof_times ? omp_get_wtime() : 0.0;
    if (capture_physical) return ng;

    // 4. Overwrite-free in-place panel compaction across panels_out / weights_out.
    int ng_act = 0;
    for (int pb = 0; pb < n_panels_raw; ++pb) {
        const int count = panel_cnt[pb];
        panel_cnt[pb] = ng_act;
        ng_act += count;
    }
    panel_cnt[n_panels_raw] = ng_act;

    if (ng_act == 0) {
        ng_act = ng;
    } else if (ng_act < ng) {
#pragma omp parallel
        {
            const int nt = omp_get_num_threads();
            for (int lo = 0; lo < n_panels_raw;) {
                // Move at most the number of whole panels already freed,
                // so no worker writes over another worker's source. If the
                // gap is smaller, a single static chunk moves in order.
                const int gap = lo - (panel_cnt[lo] + B - 1) / B;
                const int hi = nt == 1 ? n_panels_raw :
                    std::min(n_panels_raw, lo + std::max(32, gap));
#pragma omp for schedule(static, 32)
                for (int pb = lo; pb < hi; ++pb) {
                    const int dst = panel_cnt[pb];
                    const int c = panel_cnt[pb + 1] - dst;
                    if (!c || dst == pb * B) continue;
                    const double *src_pan = panels_out + size_t(pb) * 3 * B;
                    const double *src_w = weights_out + size_t(pb) * B;
                    const int lane = dst % B;
                    const int first = std::min(c, B - lane);
                    double *out = panels_out + size_t(dst / B) * 3 * B;
                    for (int axis = 0; axis < 3; ++axis) {
                        const double *src = src_pan + axis * B;
                        std::memmove(out + axis * B + lane, src, first * sizeof(double));
                        if (c > first)
                            std::memmove(out + (3 + axis) * B, src + first, (c - first) * sizeof(double));
                    }
                    std::memmove(weights_out + dst, src_w, c * sizeof(double));
                }
                lo = hi;
            }
        }
    }

    // Pad trailing lanes of final active panel for full-vector screen_panels and AO evaluation.
    {
        const int last_ob = (ng_act - 1) / B;
        const int m_act = ng_act - last_ob * B;
        double *opan = panels_out + size_t(last_ob) * 3 * B;
        for (int k = m_act; k < B; ++k) {
            opan[k]         = opan[m_act - 1];
            opan[B + k]     = opan[B + m_act - 1];
            opan[2 * B + k] = opan[2 * B + m_act - 1];
        }
    }

    const double t3 = prof_times ? omp_get_wtime() : 0.0;

    const int n_panels_act = (ng_act + B - 1) / B;
    DFT_KERNEL(screen_panels)(factor, cart, nbas, atm, bas, env,
                              n_panels_act, panels_out, bins, grid_cutoff, screen_out);

    if (prof_times) {
        prof_times[0] = t1 - t_u;
        prof_times[1] = t2 - t1;
        prof_times[2] = t3 - t2;
        prof_times[3] = omp_get_wtime() - t3;
        prof_times[4] = t_u - t0;
    }
    return ng_act;
}

// Validate the compact panels while gathering the latest weights. Coordinates
// and weights on a PySCF grid can both change without replacing the array.
extern "C" int DFT_KERNEL(gather_weights)(int n, double cutoff, const double *xyz,
                       const double *weights, const int *index, const double *panels,
                       double *out) {
    int changed=0;
#pragma omp parallel for schedule(static) reduction(|:changed)
    for (int i=0; i<n; ++i) {
        int j=index[i];
        changed |= (j>=0)!=(std::abs(weights[i])>cutoff);
        if (j<0) continue;
        const double *p=panels+3*(j/B)*B+j%B;
        changed |= (xyz[3*i]!=p[0]) | (xyz[3*i+1]!=p[B]) | (xyz[3*i+2]!=p[2*B]);
        out[j]=weights[i];
    }
    return changed;
}

// Share the minimum distance to each atom across its shells. Use the
// radial maximum for l > 0 and include the same s/p factors as panels().
extern "C" void DFT_KERNEL(screen)(Factor factor, int cart, int nbas, const int *atm,
                                    const int *bas, const double *env, int ng,
                                    const double *xyz, int bins, double cutoff,
                                    uint8_t *mask) {
    struct Shell { double alpha, half_l, peak, log_c, tail; };
    vector<Shell> bounds(nbas);
    double scale=-bins/std::log(std::min(cutoff,.1));
    for (int i=0; i<nbas; ++i) {
        const int *sh=bas+8*i;
        const double *alpha=env+sh[5], *coeff=env+sh[6];
        int l=sh[1], np=sh[2], nc=sh[3];
        double a=*std::min_element(alpha,alpha+np), c=0.;
        for (int j=0; j<np*nc; ++j) c=std::max(c,std::abs(coeff[j]));
        // At r^2 >= 2/a the tight primitives decay at least this much
        // faster than the most diffuse one. Bound every contraction by
        // the sum of the absolute primitive contributions in this tail.
        double tail=0.;
        for (int p=0; p<np; ++p) {
            double cp=0.;
            for (int j=0; j<nc; ++j)
                cp=std::max(cp,std::abs(coeff[j*np+p]));
            tail+=cp*std::exp(-2*(alpha[p]-a)/a);
        }
        // The addition theorem bounds every normalized real spherical harmonic.
        double fac=(!cart && l>=2) ? std::sqrt((2*l+1)/(4*M_PI)) : factor(l);
        bounds[i]={a,.5*l,.5*l/a,std::log(c*fac),std::log(std::min(c,tail)*fac)};
    }
#pragma omp parallel for schedule(static)
    for (int b=0; b<(ng+B-1)/B; ++b) {
        int atom=-1, stop=std::min((b+1)*B,ng);
        double rr=0.;
        for (int i=0; i<nbas; ++i) {
            if (atom!=bas[i*8]) {
                atom=bas[i*8];
                const double *r=env+atm[atom*6+1];
                rr=1e9;
#pragma omp simd reduction(min:rr)
                for (int g=b*B; g<stop; ++g) {
                    double x=xyz[g]-r[0], y=xyz[ng+g]-r[1], z=xyz[2*ng+g]-r[2];
                    rr=std::min(rr,x*x+y*y+z*z);
                }
            }
            const auto &sh=bounds[i];
            double r2=std::max(rr,sh.peak);
            double log_ao=(sh.alpha*rr>=2. ? sh.tail : sh.log_c)-sh.alpha*r2;
            if (sh.half_l) log_ao+=sh.half_l*std::log(r2);
            double val=bins+log_ao*scale;
            mask[size_t(b)*nbas+i]=val<=0 ? 0 : val>254 ? 255 : uint8_t(val+1);
        }
    }
}

// Skilling's Hilbert transform on a 16-bit grid.
extern "C" void DFT_KERNEL(hilbert)(int n, double *coords, double *origin, double scale, int64_t *keys) {
#pragma omp parallel for
    for (int i=0; i<n; ++i) {
        int x[3];
        for (int j=0; j<3; ++j) x[j] = int((coords[3*i+j]-origin[j])*scale);
        for (int q=32768; q>1; q>>=1) {
            for (int &v : x) {
                if (v&q) x[0] ^= q-1;
                else {
                    int swap = (x[0]^v)&(q-1);
                    x[0] ^= swap;
                    v ^= swap;
                }
            }
        }
        x[1] ^= x[0];
        x[2] ^= x[1];
        int flip = 0;
        for (int q=32768; q>1; q>>=1)
            if (x[2]&q) flip ^= q-1;
        int64_t key = 0;
        for (int bit=15; bit>=0; --bit)
            for (int v : x) key = (key<<1) | (((v^flip)>>bit)&1);
        keys[i] = key;
    }
}
