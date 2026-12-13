// Complete ISA-specific SMP direct-K driver (included inside jk_avx2 or jk_avx512).
#pragma once

#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "jk_data.h"
#include "kernels_isa.h"
#include "rys_high_l.h"
#include "special_simd.h"

#if JK_SIMD_WIDTH == 4
namespace jk_avx2 {
#else
namespace jk_avx512 {
#endif

// Regime 2: 32-slot 64x64 L2 write-back tile cache (1 MiB/thread)
struct KTileCache {
    static constexpr int kSlots = 32;
    static constexpr int kTile = 64;
    static constexpr int kTileElems = kTile * kTile;

    int nao = 0, n_dm = 0, n_tiles = 0;
    double* K_global = nullptr;
    jk::PaddedLock* locks = nullptr;

    int64_t tags[kSlots];
    alignas(64) double data[kSlots][kTileElems];

    void init(int nao_, int n_dm_, double* Kg, jk::PaddedLock* lks) {
        nao = nao_;
        n_dm = n_dm_;
        n_tiles = (nao + kTile - 1) / kTile;
        K_global = Kg;
        locks = lks;
        for (int s = 0; s < kSlots; ++s) tags[s] = -1;
    }

    void evict_slot(int s) {
        int64_t tid = tags[s];
        if (tid < 0) return;
        int h = int(tid % n_dm);
        int64_t t_ij = tid / n_dm;
        int ti = int(t_ij / n_tiles);
        int tj = int(t_ij % n_tiles);
        int r0 = ti * kTile, r1 = std::min(nao, r0 + kTile);
        int c0 = tj * kTile, c1 = std::min(nao, c0 + kTile);
        double* Kh = K_global + size_t(h) * size_t(nao) * size_t(nao);

        locks[tid & 4095].lock();
        for (int r = r0; r < r1; ++r) {
            double* dst = Kh + size_t(r) * nao + c0;
            const double* src = data[s] + (r - r0) * kTile;
            for (int c = 0; c < c1 - c0; ++c) dst[c] += src[c];
        }
        locks[tid & 4095].unlock();
        tags[s] = -1;
    }

    inline double* get_tile(int h, int ti, int tj) {
        int64_t tid = (int64_t(ti) * n_tiles + tj) * n_dm + h;
        int s = int((tid ^ (tid >> 5)) & (kSlots - 1));
        if (tags[s] != tid) {
            evict_slot(s);
            std::memset(data[s], 0, kTileElems * sizeof(double));
            tags[s] = tid;
        }
        return data[s];
    }

    inline void add_val(int h, int r, int c, double v) {
        int ti = r >> 6, tj = c >> 6;
        double* tile = get_tile(h, ti, tj);
        tile[((r & 63) << 6) + (c & 63)] += v;
    }

    void flush_all() {
        for (int s = 0; s < kSlots; ++s) evict_slot(s);
    }
};

#include "post_vrr_isa.h"

static constexpr int kSegMaxM = 16;

static inline int skewed_stride(int len) {
    return ((len + 7) & ~7) + 8;
}

static inline int trim_ket_prims_simd(const double* __restrict__ sk_suf, int nb_p,
                                      double ab_b, double rcap) {
    const Vec v_ab = v_set1(ab_b);
    const Vec v_rc = v_set1(rcap);
    if (__builtin_expect(nb_p <= kSimdW, 1)) {
#if JK_SIMD_WIDTH == 8
        const unsigned m = static_cast<unsigned>(_mm512_cmp_pd_mask(v_mul(v_ab, v_loadu(sk_suf)), v_rc, _CMP_GT_OQ));
#else
        const unsigned m = static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(v_mul(v_ab, v_loadu(sk_suf)), v_rc, _CMP_GT_OQ)));
#endif
        return __builtin_popcount(m & ((1u << nb_p) - 1u));
    }
    int end = nb_p;
    while (end >= kSimdW) {
        const int base = end - kSimdW;
#if JK_SIMD_WIDTH == 8
        const unsigned m = static_cast<unsigned>(_mm512_cmp_pd_mask(v_mul(v_ab, v_loadu(sk_suf + base)), v_rc, _CMP_GT_OQ));
#else
        const unsigned m = static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(v_mul(v_ab, v_loadu(sk_suf + base)), v_rc, _CMP_GT_OQ)));
#endif
        if (m != 0u) return base + __builtin_popcount(m);
        end = base;
    }
    if (end > 0) {
#if JK_SIMD_WIDTH == 8
        const unsigned m = static_cast<unsigned>(_mm512_cmp_pd_mask(v_mul(v_ab, v_loadu(sk_suf)), v_rc, _CMP_GT_OQ));
#else
        const unsigned m = static_cast<unsigned>(_mm256_movemask_pd(_mm256_cmp_pd(v_mul(v_ab, v_loadu(sk_suf)), v_rc, _CMP_GT_OQ)));
#endif
        return __builtin_popcount(m & ((1u << end) - 1u));
    }
    return 0;
}

static inline void vec_scale_pd(double* __restrict__ dst, const double* __restrict__ src,
                                double w, int n) {
    int i = 0;
#if JK_SIMD_WIDTH == 8
    if (n >= 8) {
        const __m512d zw = _mm512_set1_pd(w);
        for (; i + 8 <= n; i += 8) {
            _mm512_storeu_pd(dst + i, _mm512_mul_pd(zw, _mm512_loadu_pd(src + i)));
        }
    }
#endif
    if (i + 4 <= n) {
        const __m256d vw = _mm256_set1_pd(w);
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(dst + i, _mm256_mul_pd(vw, _mm256_loadu_pd(src + i)));
        }
    }
    for (; i < n; ++i) dst[i] = w * src[i];
}

static inline void vec_axpy_pd(double* __restrict__ dst, const double* __restrict__ src,
                               double w, int n) {
    int i = 0;
#if JK_SIMD_WIDTH == 8
    if (n >= 8) {
        const __m512d zw = _mm512_set1_pd(w);
        for (; i + 8 <= n; i += 8) {
            _mm512_storeu_pd(dst + i, _mm512_fmadd_pd(zw, _mm512_loadu_pd(src + i), _mm512_loadu_pd(dst + i)));
        }
    }
#endif
    if (i + 4 <= n) {
        const __m256d vw = _mm256_set1_pd(w);
        for (; i + 4 <= n; i += 4) {
            _mm256_storeu_pd(dst + i, _mm256_fmadd_pd(vw, _mm256_loadu_pd(src + i), _mm256_loadu_pd(dst + i)));
        }
    }
    for (; i < n; ++i) dst[i] = std::fma(w, src[i], dst[i]);
}

template <bool ZeroInit>
static inline void vec_fma4_pd(double* __restrict__ dst,
                               const double* __restrict__ l0,
                               const double* __restrict__ l1,
                               const double* __restrict__ l2,
                               const double* __restrict__ l3,
                               double w0, double w1, double w2, double w3, int n) {
    const __m256d vw0 = _mm256_set1_pd(w0);
    const __m256d vw1 = _mm256_set1_pd(w1);
    const __m256d vw2 = _mm256_set1_pd(w2);
    const __m256d vw3 = _mm256_set1_pd(w3);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d acc0 = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(l1 + i),
                                       _mm256_mul_pd(vw0, _mm256_loadu_pd(l0 + i)));
        __m256d acc1 = _mm256_fmadd_pd(vw3, _mm256_loadu_pd(l3 + i),
                                       _mm256_mul_pd(vw2, _mm256_loadu_pd(l2 + i)));
        __m256d acc = _mm256_add_pd(acc0, acc1);
        if (!ZeroInit) acc = _mm256_add_pd(acc, _mm256_loadu_pd(dst + i));
        _mm256_storeu_pd(dst + i, acc);
    }
    for (; i < n; ++i) {
        double acc = ZeroInit ? (w0 * l0[i]) : std::fma(w0, l0[i], dst[i]);
        acc = std::fma(w1, l1[i], acc);
        acc = std::fma(w2, l2[i], acc);
        acc = std::fma(w3, l3[i], acc);
        dst[i] = acc;
    }
}

#if JK_SIMD_WIDTH == 8
template <bool ZeroInit>
static inline void vec_fma8_pd(double* __restrict__ dst,
                               const double* __restrict__ l0, const double* __restrict__ l1,
                               const double* __restrict__ l2, const double* __restrict__ l3,
                               const double* __restrict__ l4, const double* __restrict__ l5,
                               const double* __restrict__ l6, const double* __restrict__ l7,
                               double w0, double w1, double w2, double w3,
                               double w4, double w5, double w6, double w7, int n) {
    int i = 0;
    if (n >= 8) {
        const __m512d zw0 = _mm512_set1_pd(w0), zw1 = _mm512_set1_pd(w1);
        const __m512d zw2 = _mm512_set1_pd(w2), zw3 = _mm512_set1_pd(w3);
        const __m512d zw4 = _mm512_set1_pd(w4), zw5 = _mm512_set1_pd(w5);
        const __m512d zw6 = _mm512_set1_pd(w6), zw7 = _mm512_set1_pd(w7);
        for (; i + 8 <= n; i += 8) {
            __m512d a0 = _mm512_fmadd_pd(zw1, _mm512_loadu_pd(l1 + i),
                                         _mm512_mul_pd(zw0, _mm512_loadu_pd(l0 + i)));
            __m512d a1 = _mm512_fmadd_pd(zw3, _mm512_loadu_pd(l3 + i),
                                         _mm512_mul_pd(zw2, _mm512_loadu_pd(l2 + i)));
            __m512d a2 = _mm512_fmadd_pd(zw5, _mm512_loadu_pd(l5 + i),
                                         _mm512_mul_pd(zw4, _mm512_loadu_pd(l4 + i)));
            __m512d a3 = _mm512_fmadd_pd(zw7, _mm512_loadu_pd(l7 + i),
                                         _mm512_mul_pd(zw6, _mm512_loadu_pd(l6 + i)));
            __m512d acc = _mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3));
            if (!ZeroInit) acc = _mm512_add_pd(acc, _mm512_loadu_pd(dst + i));
            _mm512_storeu_pd(dst + i, acc);
        }
    }
    if (i + 4 <= n) {
        const __m256d vw0 = _mm256_set1_pd(w0), vw1 = _mm256_set1_pd(w1);
        const __m256d vw2 = _mm256_set1_pd(w2), vw3 = _mm256_set1_pd(w3);
        const __m256d vw4 = _mm256_set1_pd(w4), vw5 = _mm256_set1_pd(w5);
        const __m256d vw6 = _mm256_set1_pd(w6), vw7 = _mm256_set1_pd(w7);
        __m256d a0 = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(l1 + i),
                                     _mm256_mul_pd(vw0, _mm256_loadu_pd(l0 + i)));
        __m256d a1 = _mm256_fmadd_pd(vw3, _mm256_loadu_pd(l3 + i),
                                     _mm256_mul_pd(vw2, _mm256_loadu_pd(l2 + i)));
        __m256d a2 = _mm256_fmadd_pd(vw5, _mm256_loadu_pd(l5 + i),
                                     _mm256_mul_pd(vw4, _mm256_loadu_pd(l4 + i)));
        __m256d a3 = _mm256_fmadd_pd(vw7, _mm256_loadu_pd(l7 + i),
                                     _mm256_mul_pd(vw6, _mm256_loadu_pd(l6 + i)));
        __m256d acc = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3));
        if (!ZeroInit) acc = _mm256_add_pd(acc, _mm256_loadu_pd(dst + i));
        _mm256_storeu_pd(dst + i, acc);
    }
}
#endif

// Regime 2 tile-cached K contraction (handles any (ni,nj,nk,nl), hermi, diag)
static void contract_k_tile_cached(const double* __restrict__ eri,
                                   const double* __restrict__ D_int,
                                   KTileCache& cache,
                                   int nao, int n_dm, int hermi,
                                   int oi, int oj, int ok, int ol,
                                   int ni, int nj, int nk, int nl,
                                   bool diag_ab, bool diag_cd, bool diag_abcd) {
    const size_t mat_sz = size_t(nao) * size_t(nao);
    const double wK = (hermi != 0 && diag_abcd) ? 0.5 : 1.0;

    if (hermi != 0 && ni <= 13 && nj <= 13 && nk <= 13 && nl <= 13) {
        double blk_ik[169], blk_il[169], blk_jk[169], blk_jl[169];
        for (int h = 0; h < n_dm; ++h) {
            const double* Dh = D_int + size_t(h) * mat_sz;
            std::memset(blk_ik, 0, size_t(ni * nk) * sizeof(double));
            if (!diag_cd) std::memset(blk_il, 0, size_t(ni * nl) * sizeof(double));
            if (!diag_ab) {
                std::memset(blk_jk, 0, size_t(nj * nk) * sizeof(double));
                if (!diag_cd) std::memset(blk_jl, 0, size_t(nj * nl) * sizeof(double));
            }
            for (int a = 0; a < ni; ++a) {
                const int ia = oi + a;
                const double* D_ia_ol = Dh + size_t(ia) * nao + ol;
                const double* D_ia_ok = Dh + size_t(ia) * nao + ok;
                double* row_ik = blk_ik + a * nk;
                double* row_il = blk_il + a * nl;
                for (int b = 0; b < nj; ++b) {
                    const int jb = oj + b;
                    const double* e_ab = eri + size_t(a * nj + b) * size_t(nk * nl);
                    const double* D_jb_ol = Dh + size_t(jb) * nao + ol;
                    const double* D_jb_ok = Dh + size_t(jb) * nao + ok;
                    double* row_jk = blk_jk + b * nk;
                    double* row_jl = blk_jl + b * nl;
                    for (int c = 0; c < nk; ++c) {
                        const double* e_abc = e_ab + size_t(c) * nl;
                        const double d_jb_c = wK * D_jb_ok[c];
                        const double d_ia_c = wK * D_ia_ok[c];
                        double s_jl = 0.0, s_il = 0.0;
                        for (int d = 0; d < nl; ++d) {
                            const double v = e_abc[d];
                            s_jl += v * D_jb_ol[d];
                            if (!diag_ab) s_il += v * D_ia_ol[d];
                            if (!diag_cd) {
                                row_il[d] += v * d_jb_c;
                                if (!diag_ab) row_jl[d] += v * d_ia_c;
                            }
                        }
                        row_ik[c] += wK * s_jl;
                        if (!diag_ab) row_jk[c] += wK * s_il;
                    }
                }
            }
            scatter_block_tiled(cache, h, oi, ok, ni, nk, blk_ik);
            if (!diag_cd) scatter_block_tiled(cache, h, oi, ol, ni, nl, blk_il);
            if (!diag_ab) {
                scatter_block_tiled(cache, h, oj, ok, nj, nk, blk_jk);
                if (!diag_cd) scatter_block_tiled(cache, h, oj, ol, nj, nl, blk_jl);
            }
        }
        return;
    }

    for (int h = 0; h < n_dm; ++h) {
        const double* Dh = D_int + size_t(h) * mat_sz;
        for (int a = 0; a < ni; ++a) {
            const int ia = oi + a;
            for (int b = 0; b < nj; ++b) {
                const int jb = oj + b;
                const double* e_ab = eri + size_t(a * nj + b) * size_t(nk * nl);
                const double* D_jb_ol = Dh + size_t(jb) * nao + ol;
                const double* D_jb_ok = Dh + size_t(jb) * nao + ok;
                const double* D_ia_ol = Dh + size_t(ia) * nao + ol;
                const double* D_ia_ok = Dh + size_t(ia) * nao + ok;

                for (int c = 0; c < nk; ++c) {
                    const double* e_abc = e_ab + size_t(c) * nl;
                    double s_jl = 0.0, s_il = 0.0;
                    for (int d = 0; d < nl; ++d) {
                        const double v = e_abc[d];
                        s_jl += v * D_jb_ol[d];
                        if (!diag_ab) s_il += v * D_ia_ol[d];
                        if (!diag_cd) {
                            cache.add_val(h, ia, ol + d, wK * v * D_jb_ok[c]);
                            if (!diag_ab) cache.add_val(h, jb, ol + d, wK * v * D_ia_ok[c]);
                        }
                    }
                    cache.add_val(h, ia, ok + c, wK * s_jl);
                    if (!diag_ab) cache.add_val(h, jb, ok + c, wK * s_il);
                }
                if (hermi == 0 && !diag_abcd) {
                    for (int c = 0; c < nk; ++c) {
                        const int kc = ok + c;
                        const double* e_abc = e_ab + size_t(c) * nl;
                        const double D_kc_jb = Dh[size_t(kc) * nao + jb];
                        const double D_kc_ia = Dh[size_t(kc) * nao + ia];
                        double s_lj = 0.0, s_li = 0.0;
                        for (int d = 0; d < nl; ++d) {
                            const int ld = ol + d;
                            const double v = e_abc[d];
                            s_lj += v * Dh[size_t(ld) * nao + jb];
                            if (!diag_ab) s_li += v * Dh[size_t(ld) * nao + ia];
                            if (!diag_cd) {
                                cache.add_val(h, ld, ia, v * D_kc_jb);
                                if (!diag_ab) cache.add_val(h, ld, jb, v * D_kc_ia);
                            }
                        }
                        cache.add_val(h, kc, ia, s_lj);
                        if (!diag_ab) cache.add_val(h, kc, jb, s_li);
                    }
                }
            }
        }
    }
}

static void contract_k_strip_cart_tile_cached(const double* __restrict__ strip_eri,
                                              const double* __restrict__ D_int,
                                              KTileCache& cache,
                                              int nao, int n_dm, int hermi,
                                              int oi, int oj, int ok, int ol,
                                              int ni, int nj, int nk, int nl,
                                              int ab0, int n_ab, int ncd_pad,
                                              bool diag_ab, bool diag_cd, bool diag_abcd) {
    const size_t mat_sz = size_t(nao) * size_t(nao);
    const double wK = (hermi != 0 && diag_abcd) ? 0.5 : 1.0;

    for (int h = 0; h < n_dm; ++h) {
        const double* Dh = D_int + size_t(h) * mat_sz;
        for (int row = 0; row < n_ab; ++row) {
            const int ab = ab0 + row;
            const int a = ab / nj, b = ab % nj;
            const int ia = oi + a, jb = oj + b;
            const double* e_ab = strip_eri + size_t(row) * ncd_pad;
            const double* D_jb_ol = Dh + size_t(jb) * nao + ol;
            const double* D_jb_ok = Dh + size_t(jb) * nao + ok;
            const double* D_ia_ol = Dh + size_t(ia) * nao + ol;
            const double* D_ia_ok = Dh + size_t(ia) * nao + ok;

            for (int c = 0; c < nk; ++c) {
                const double* e_abc = e_ab + size_t(c) * nl;
                double s_jl = 0.0, s_il = 0.0;
                for (int d = 0; d < nl; ++d) {
                    const double v = e_abc[d];
                    s_jl += v * D_jb_ol[d];
                    if (!diag_ab) s_il += v * D_ia_ol[d];
                    if (!diag_cd) {
                        cache.add_val(h, ia, ol + d, wK * v * D_jb_ok[c]);
                        if (!diag_ab) cache.add_val(h, jb, ol + d, wK * v * D_ia_ok[c]);
                    }
                }
                cache.add_val(h, ia, ok + c, wK * s_jl);
                if (!diag_ab) cache.add_val(h, jb, ok + c, wK * s_il);
            }
            if (hermi == 0 && !diag_abcd) {
                for (int c = 0; c < nk; ++c) {
                    const int kc = ok + c;
                    const double* e_abc = e_ab + size_t(c) * nl;
                    const double D_kc_jb = Dh[size_t(kc) * nao + jb];
                    const double D_kc_ia = Dh[size_t(kc) * nao + ia];
                    double s_lj = 0.0, s_li = 0.0;
                    for (int d = 0; d < nl; ++d) {
                        const int ld = ol + d;
                        const double v = e_abc[d];
                        s_lj += v * Dh[size_t(ld) * nao + jb];
                        if (!diag_ab) s_li += v * Dh[size_t(ld) * nao + ia];
                        if (!diag_cd) {
                            cache.add_val(h, ld, ia, v * D_kc_jb);
                            if (!diag_ab) cache.add_val(h, ld, jb, v * D_kc_ia);
                        }
                    }
                    cache.add_val(h, kc, ia, s_lj);
                    if (!diag_ab) cache.add_val(h, kc, jb, s_li);
                }
            }
        }
    }
}

static inline void pack_prim_lanes(const jk::DirectJKOpt& opt,
                                   bool need_h2p, bool need_h2q,
                                   const uint32_t idx_p[kSimdW],
                                   const uint32_t idx_q[kSimdW],
                                   const double w_scale[kSimdW],
                                   PrimLaneBatch& out) {
    const jk::PrimVec64* __restrict__ pv = opt.prim_vec64.data();
#if JK_SIMD_WIDTH == 8
    __m512d p0 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_p[0]]));
    __m512d p1 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_p[1]]));
    __m512d p2 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_p[2]]));
    __m512d p3 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_p[3]]));
    __m512d p4 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_p[4]]));
    __m512d p5 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_p[5]]));
    __m512d p6 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_p[6]]));
    __m512d p7 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_p[7]]));
    v_transpose8x8(p0, p1, p2, p3, p4, p5, p6, p7);

    __m512d q0 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_q[0]]));
    __m512d q1 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_q[1]]));
    __m512d q2 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_q[2]]));
    __m512d q3 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_q[3]]));
    __m512d q4 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_q[4]]));
    __m512d q5 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_q[5]]));
    __m512d q6 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_q[6]]));
    __m512d q7 = _mm512_load_pd(reinterpret_cast<const double*>(&pv[idx_q[7]]));
    v_transpose8x8(q0, q1, q2, q3, q4, q5, q6, q7);
#else
    const double* lp0 = reinterpret_cast<const double*>(&pv[idx_p[0]]);
    const double* lp1 = reinterpret_cast<const double*>(&pv[idx_p[1]]);
    const double* lp2 = reinterpret_cast<const double*>(&pv[idx_p[2]]);
    const double* lp3 = reinterpret_cast<const double*>(&pv[idx_p[3]]);
    __m256d p0 = _mm256_load_pd(lp0 + 0), p1 = _mm256_load_pd(lp1 + 0);
    __m256d p2 = _mm256_load_pd(lp2 + 0), p3 = _mm256_load_pd(lp3 + 0);
    __m256d p4 = _mm256_load_pd(lp0 + 4), p5 = _mm256_load_pd(lp1 + 4);
    __m256d p6 = _mm256_load_pd(lp2 + 4), p7 = _mm256_load_pd(lp3 + 4);
    v_transpose4x4_256(p0, p1, p2, p3);
    v_transpose4x4_256(p4, p5, p6, p7);

    const double* lq0 = reinterpret_cast<const double*>(&pv[idx_q[0]]);
    const double* lq1 = reinterpret_cast<const double*>(&pv[idx_q[1]]);
    const double* lq2 = reinterpret_cast<const double*>(&pv[idx_q[2]]);
    const double* lq3 = reinterpret_cast<const double*>(&pv[idx_q[3]]);
    __m256d q0 = _mm256_load_pd(lq0 + 0), q1 = _mm256_load_pd(lq1 + 0);
    __m256d q2 = _mm256_load_pd(lq2 + 0), q3 = _mm256_load_pd(lq3 + 0);
    __m256d q4 = _mm256_load_pd(lq0 + 4), q5 = _mm256_load_pd(lq1 + 4);
    __m256d q6 = _mm256_load_pd(lq2 + 4), q7 = _mm256_load_pd(lq3 + 4);
    v_transpose4x4_256(q0, q1, q2, q3);
    v_transpose4x4_256(q4, q5, q6, q7);
#endif
    const Vec half = v_set1(0.5);
    const Vec inv_sqrt = v_rsqrt(v_add(p0, q0));
    out.p = p0;
    out.q = q0;
    out.inv_pq = v_mul(inv_sqrt, inv_sqrt);
    out.h2p = need_h2p ? v_mul(half, v_rcp(p0)) : half;
    out.h2q = need_h2q ? v_mul(half, v_rcp(q0)) : half;
    out.pa_x = p5; out.pa_y = p6; out.pa_z = p7;
    out.qc_x = q5; out.qc_y = q6; out.qc_z = q7;
    out.pq_x = v_sub(p2, q2);
    out.pq_y = v_sub(p3, q3);
    out.pq_z = v_sub(p4, q4);
    out.pref = v_mul(v_mul(p1, q1), v_mul(v_loadu(w_scale), inv_sqrt));
}

// Exact surviving-primitive-count bucket (m_exact = 1..16) backed by 64B PrimVec64
struct SegBucketM {
    int count = 0;
    int32_t g_bra[kSimdW];
    int32_t g_ket[kSimdW];
    double w_q[kSimdW];
    uint8_t diag_abcd[kSimdW];
    uint32_t p_prim[kSegMaxM][kSimdW];
    uint32_t q_prim[kSegMaxM][kSimdW];
};

struct Sp1Item {
    double p, q, h2p, h2q;
    double pa[3], qc[3], pq[3], ab[3], cd[3];
    double raw_ps, raw_pp;
    int32_t a_s, b_s, a_p, b_p, c_k, d_k;
};

struct Sp1Bucket {
    int count = 0;
    Sp1Item items[kSimdW];
};

struct PostVrrBatch {
    int cid = -1;
    int count = 0;
    int32_t si[kSimdW], sj[kSimdW], sk[kSimdW], sl[kSimdW];
    alignas(64) double ab[3][kSimdW];
    alignas(64) double cd[3][kSimdW];
};

struct ThreadScratch {
    // Active (cls_p, cls_q) L1d-resident m_exact buckets (16 * ~1.16 KiB = ~18.6 KiB)
    SegBucketM sbs[kSegMaxM];
    // Secondary bucket set for rare s_ok && !p_ok singletons in sp HEAD rows (cid_s in {0,1,2})
    SegBucketM sbs_aux[kSegMaxM];
    Sp1Bucket sp1[6];
    std::unique_ptr<PostVrrWork> pvw;
    PostVrrBatch pvb;
    static constexpr int kPvbStride = 5488; // skewed multiple of 8 >= 5476
    std::vector<Vec> pvb_e0f0;          // 5488 Vecs (SoA across kSimdW quartets)
    std::vector<double> pvb_aos;        // kSimdW * kPvbStride doubles (contiguous AoS staging)
    std::vector<double> zero_e0f0;      // kPvbStride zeros for padded lanes

    // Skewed SIMD lane arena & HRR/contraction scratch
    std::vector<double> lane_arena;
    std::vector<double> lane_arena_p;
    std::vector<double> hrr_scratch;  // 16384 doubles
    std::vector<double> eri_out;      // 10000 doubles
    std::vector<double> cart_tmp;     // 10000 doubles
    std::vector<Vec> acc_e0f0;        // 5476 Vecs
    std::vector<double> scalar_e0f0;  // 5476 doubles
    std::vector<int> pb_ends;         // per-pa trimmed ket counts for process_nm1_pair

    // Arena-cached general contraction ket weights (unpacked at most once per g_ket)
    std::vector<uint8_t> rw_group_ready;
    std::vector<uint32_t> rw_group_off;
    std::vector<double> rw_pool;
    std::vector<uint8_t> rwt_group_ready;
    std::vector<uint32_t> rwt_group_off;
    std::vector<double> rwt_pool;
    std::vector<double> stage_buf;
    std::vector<double> ctr_e0f0;

    // Certified tile-buffered LinK scratch (allocated lazily only when use_link is active)
    struct LinkCand { int32_t ig, jg; };
    std::vector<uint32_t> seen_jg;
    uint32_t seen_stamp = 1;
    std::vector<LinkCand> link_cands[10];
    std::vector<int32_t> dense_igs;

    // High-l scratch (lazily allocated only if opt.has_high_l)
    HighLScratch hl;

    // Regime 1 persistent TLS K buffer (for tid > 0) & Regime 2 tile cache
    std::vector<double> K_tls;
    KTileCache* tile_cache = nullptr;
    bool allocated = false;
    uint64_t cached_opt_id = 0;

    // Stats
    uint64_t surviving_quartets = 0;
    uint64_t q1_flushes = 0;
    uint64_t seg_flushes = 0;
    uint64_t tail_flushes = 0;
    uint64_t sp_flushes = 0;
    uint64_t high_l_calls = 0;
    uint64_t gen_ctr_calls = 0;

    void prepare(uint64_t opt_id, int n_groups, bool has_gen_ctr, bool use_regime2,
                 int nao, int n_dm, double* K_global, jk::PaddedLock* locks) {
        if (!allocated) {
            lane_arena.assign(size_t(kSimdW) * skewed_stride(10000), 0.0);
            lane_arena_p.assign(size_t(kSimdW) * skewed_stride(81), 0.0);
            hrr_scratch.resize(16384);
            eri_out.resize(10000);
            cart_tmp.resize(10000);
            acc_e0f0.resize(5488);
            scalar_e0f0.resize(5488);
            pvw.reset(new PostVrrWork());
            pvb_e0f0.resize(kPvbStride);
            pvb_aos.assign(size_t(kSimdW) * kPvbStride, 0.0);
            zero_e0f0.assign(kPvbStride, 0.0);
            allocated = true;
        }

        for (int m = 0; m < kSegMaxM; ++m) {
            sbs[m].count = 0;
            sbs_aux[m].count = 0;
        }
        for (int k = 0; k < 6; ++k) sp1[k].count = 0;
        pvb.cid = -1; pvb.count = 0;

        if (has_gen_ctr) {
            if (cached_opt_id != opt_id || (int)rw_group_ready.size() != n_groups) {
                rw_group_ready.assign(n_groups, 0);
                rw_group_off.assign(n_groups, 0);
                rw_pool.clear();
                rw_pool.reserve(4096);
                rwt_group_ready.assign(n_groups, 0);
                rwt_group_off.assign(n_groups, 0);
                rwt_pool.clear();
                rwt_pool.reserve(4096);
                cached_opt_id = opt_id;
            }
            if (stage_buf.capacity() < 32 * 84) stage_buf.reserve(32 * 84);
            if (ctr_e0f0.capacity() < 32 * 32 * 84) ctr_e0f0.reserve(32 * 32 * 84);
        }

        if (use_regime2) {
            if (!tile_cache) tile_cache = new KTileCache();
            tile_cache->init(nao, n_dm, K_global, locks);
        }

        surviving_quartets = 0;
        q1_flushes = 0;
        seg_flushes = 0;
        tail_flushes = 0;
        sp_flushes = 0;
        high_l_calls = 0;
        gen_ctr_calls = 0;
    }

    ~ThreadScratch() {
        delete tile_cache;
    }
};

// Main backend driver
static int run_build_k_impl(const jk::DirectJKOpt& opt, const double* dm, double* vk,
                            int n_dm, int nao, int hermi, double tol, int screening_mode,
                            int nthreads_req, int regime_override, jk::JKStats* stats) {
    const int n_groups = opt.n_groups;
    const int ns = opt.nshells;
    if (nao == 0 || n_groups == 0) {
        std::memset(vk, 0, size_t(n_dm) * size_t(nao) * size_t(nao) * sizeof(double));
        if (stats) std::memset(stats, 0, sizeof(*stats));
        return 0;
    }

    std::vector<double> D_int, d_frob;
    double W_max = 0.0;
    double rho_pos = 0.0;
    jk::gather_dm_and_norms(opt, dm, n_dm, hermi, D_int, d_frob, W_max, rho_pos);

    int nthreads = (nthreads_req > 0) ? nthreads_req : omp_get_max_threads();
    if (n_groups < 24) {
        nthreads = 1;
    } else {
        nthreads = std::min(nthreads, std::max(1, n_groups / 8));
    }

    // Calibrate thread-count-invariant quartet & primitive quotas
    // (mode 0 = calibrated root-N with sign-coherence fallback, mode 1 = pure statistical)
    double group_quota = 0.0;
    double prim_quota = 0.0;
    jk::calibrate_screening_quotas(opt, d_frob, hermi, tol, screening_mode, rho_pos, nthreads,
                                   group_quota, prim_quota);
    const size_t mat_elems = size_t(n_dm) * size_t(nao) * size_t(nao);
    const size_t replicated_bytes = size_t(nthreads) * mat_elems * sizeof(double);
    const bool use_regime2 = (regime_override == 2) ||
                             (regime_override != 1 && nthreads > 1 && replicated_bytes > (512ull << 20));

    // Reuse main-thread K buffer across calls to avoid mmap/munmap churn
    static thread_local std::vector<double> tls_K_main;
    if (tls_K_main.size() < mat_elems) tls_K_main.resize(mat_elems);
    double* K_main_ptr = tls_K_main.data();
    std::memset(K_main_ptr, 0, mat_elems * sizeof(double));

    std::unique_ptr<jk::PaddedLock[]> locks;
    std::vector<double*> K_tls_ptrs(nthreads, nullptr);
    if (use_regime2) {
        locks.reset(new jk::PaddedLock[4096]);
    } else {
        K_tls_ptrs[0] = K_main_ptr;
    }

    // Precompute dense symmetric d_frob_sym[u * ns + v] for branchless L1-hot pair_d_factor,
    // and bra-local class-specific density bounds dm_max_by_l[u * 8 + l]
    std::vector<double> d_frob_sym(size_t(ns) * size_t(ns));
    if (hermi == 1) {
        for (int u = 0; u < ns; ++u) {
            const double* tri_u = d_frob.data() + opt.tri_row[u];
            double* row_u = d_frob_sym.data() + size_t(u) * ns;
            for (int v = 0; v <= u; ++v) {
                const double dv = tri_u[v];
                row_u[v] = dv;
                d_frob_sym[size_t(v) * ns + u] = dv;
            }
        }
    } else {
        for (int u = 0; u < ns; ++u) {
            double* row_u = d_frob_sym.data() + size_t(u) * ns;
            for (int v = 0; v <= u; ++v) {
                const double dv = std::max(d_frob[size_t(u) * ns + v], d_frob[size_t(v) * ns + u]);
                row_u[v] = dv;
                d_frob_sym[size_t(v) * ns + u] = dv;
            }
        }
    }
    const double* __restrict__ d_frob_sym_ptr = d_frob_sym.data();

    std::vector<double> dm_max_by_l(size_t(ns) * 8, 0.0);
    auto get_d_frob = [&](int u, int v) -> double {
        return d_frob_sym_ptr[size_t(u) * ns + v];
    };
    const double d_scale_fac = 2.0 * (1.0 + 1e-11);
    for (int u = 0; u < ns; ++u) {
        double* row = dm_max_by_l.data() + size_t(u) * 8;
        const double* drow = d_frob_sym_ptr + size_t(u) * ns;
        double mx_all = 0.0;
        for (int v = 0; v < ns; ++v) {
            const double ds = d_scale_fac * drow[v];
            const int lv = opt.shells[v].l;
            if (ds > row[lv]) row[lv] = ds;
            if (ds > mx_all) mx_all = ds;
        }
        row[7] = mx_all;
    }

    auto group_d_bra_cls = [&](int g, int cls_q) -> double {
        const auto& gh = opt.groups_hot[g];
        if (cls_q <= 9) {
            const int lc = kPairLA[cls_q], ld = kPairLB[cls_q];
            if (gh.nm == 1) {
                const double* ri = dm_max_by_l.data() + size_t(gh.si) * 8;
                const double* rj = dm_max_by_l.data() + size_t(gh.sj) * 8;
                return std::max(std::max(ri[lc], ri[ld]), std::max(rj[lc], rj[ld]));
            }
            double mx = 0.0;
            const uint32_t s0 = opt.group_sh_off[g], s1 = opt.group_sh_off[g + 1];
            for (uint32_t a = s0; a < s1; ++a) {
                const double* ru = dm_max_by_l.data() + size_t(opt.group_sh_ids[a]) * 8;
                mx = std::max(mx, std::max(ru[lc], ru[ld]));
            }
            return mx;
        }
        double mx = 0.0;
        const uint32_t s0 = opt.group_sh_off[g], s1 = opt.group_sh_off[g + 1];
        for (uint32_t a = s0; a < s1; ++a) {
            mx = std::max(mx, dm_max_by_l[size_t(opt.group_sh_ids[a]) * 8 + 7]);
        }
        return mx;
    };

    // Certified dynamic CSR DPartner index for LinK sparse traversal (large sparse segmented systems)
    struct DPartner {
        int32_t sh_k;
        double d_scaled;
        double dq_val;
    };
    std::vector<uint32_t> dp_off;
    std::vector<DPartner> dp_list;
    bool use_link = false;
    if (tol > 0.0 && ns >= 128 && n_groups >= 4096) {
        dp_off.assign(ns + 1, 0);
        dp_list.reserve(size_t(ns) * 32);
        std::vector<DPartner> row_dp;
        row_dp.reserve(ns);
        for (int u = 0; u < ns; ++u) {
            const double q_u = opt.q_shell_max[u];
            row_dp.clear();
            if (q_u > 0.0) {
                for (int v = 0; v < ns; ++v) {
                    const double q_v = opt.q_shell_max[v];
                    if (q_v <= 0.0) continue;
                    double dv = get_d_frob(u, v);
                    if (hermi != 1) dv = std::max(dv, get_d_frob(v, u));
                    const double ds = d_scale_fac * dv;
                    const double dqv = ds * q_v;
                    if (q_u * dqv > group_quota) {
                        row_dp.push_back({v, ds, dqv});
                    }
                }
                std::sort(row_dp.begin(), row_dp.end(), [](const DPartner& a, const DPartner& b) {
                    return a.dq_val > b.dq_val;
                });
            }
            dp_off[u] = uint32_t(dp_list.size());
            for (const auto& dp : row_dp) dp_list.push_back(dp);
        }
        dp_off[ns] = uint32_t(dp_list.size());
        use_link = (dp_list.size() < (size_t(ns) * size_t(ns) * 3) / 5);
    }

    // Build OpenMP task tiles: (cls_p, cls_q, p_beg..p_end) for dense, or (cls_p, -1, p_beg..p_end) for LinK
    struct ClassTile {
        int16_t cls_p, cls_q;
        int32_t p_beg, p_end;
    };
    const int B_P = (n_groups >= 2048) ? 64 : ((n_groups >= 256) ? 16 : 4);
    const int max_cls = opt.has_high_l ? 10 : 9;
    std::vector<ClassTile> tiles;
    tiles.reserve(256);
    if (use_link) {
        const int B_P_LINK = 32;
        for (int cls_p = 0; cls_p <= 9; ++cls_p) {
            const int pb0 = opt.cls_off[cls_p], pb1 = opt.cls_off[cls_p + 1];
            if (pb0 >= pb1) continue;
            for (int p0 = pb0; p0 < pb1; p0 += B_P_LINK) {
                tiles.push_back({int16_t(cls_p), int16_t(-1), p0, std::min(pb1, p0 + B_P_LINK)});
            }
        }
        if (opt.has_high_l) {
            const int pb0 = opt.cls_off[10], pb1 = opt.cls_off[11];
            if (pb0 < pb1) {
                for (int cls_q = 0; cls_q <= 10; ++cls_q) {
                    if (opt.cls_off[cls_q] >= opt.cls_off[cls_q + 1]) continue;
                    for (int p0 = pb0; p0 < pb1; p0 += B_P) {
                        tiles.push_back({int16_t(10), int16_t(cls_q), p0, std::min(pb1, p0 + B_P)});
                    }
                }
            }
        }
    } else {
        for (int cls_p = 0; cls_p <= max_cls; ++cls_p) {
            const int pb0 = opt.cls_off[cls_p], pb1 = opt.cls_off[cls_p + 1];
            if (pb0 >= pb1) continue;
            for (int cls_q = 0; cls_q <= cls_p; ++cls_q) {
                if (opt.cls_off[cls_q] >= opt.cls_off[cls_q + 1]) continue;
                for (int p0 = pb0; p0 < pb1; p0 += B_P) {
                    tiles.push_back({int16_t(cls_p), int16_t(cls_q), p0, std::min(pb1, p0 + B_P)});
                }
            }
        }
    }
    const int n_tiles = (int)tiles.size();

    auto pair_d_factor = [&](int si, int sj, int sk, int sl, bool diag_abcd) -> double {
        const double* ri = d_frob_sym_ptr + size_t(si) * ns;
        const double* rj = d_frob_sym_ptr + size_t(sj) * ns;
        const double mx = std::max(std::max(rj[sl], ri[sl]), std::max(rj[sk], ri[sk]));
        const bool any_diag = (si == sk || sj == sk || si == sl || sj == sl);
        return (any_diag && !diag_abcd ? 2.0 : 1.0) * mx * (1.0 + 1e-11);
    };

    auto group_d_factor = [&](int ig, int jg, int nm, int nn) -> double {
        if (nm == 1 && nn == 1) {
            const auto& gi = opt.groups_hot[ig];
            const auto& gj = opt.groups_hot[jg];
            return pair_d_factor(gi.si, gi.sj, gj.si, gj.sj, ig == jg);
        }
        if (ig != jg) {
            const uint32_t s0 = opt.group_sh_off[ig], s1 = opt.group_sh_off[ig + 1];
            const uint32_t t0 = opt.group_sh_off[jg], t1 = opt.group_sh_off[jg + 1];
            bool overlap = false;
            double mx = 0.0;
            for (uint32_t a = s0; a < s1; ++a) {
                const int u = opt.group_sh_ids[a];
                for (uint32_t b = t0; b < t1; ++b) {
                    const int v = opt.group_sh_ids[b];
                    if (u == v) overlap = true;
                    mx = std::max(mx, get_d_frob(u, v));
                    if (hermi != 1) mx = std::max(mx, get_d_frob(v, u));
                }
            }
            return (overlap ? 2.0 : 1.0) * mx * (1.0 + 1e-11);
        }
        double df = 0.0;
        const uint32_t m0 = opt.group_mem_off[ig];
        for (int im = 0; im < nm; ++im) {
            const int si = opt.group_mem_si[m0 + im], sj = opt.group_mem_sj[m0 + im];
            for (int jm = 0; jm <= im; ++jm) {
                const int sk = opt.group_mem_si[m0 + jm], sl = opt.group_mem_sj[m0 + jm];
                df = std::max(df, pair_d_factor(si, sj, sk, sl, im == jm));
            }
        }
        return df;
    };

    // Per-thread stats; ThreadScratch & K_tls are persistent thread_local arenas (zero warm mmap/munmap!)
    std::vector<jk::JKStats> t_stats(nthreads);
    for (auto& st : t_stats) std::memset(&st, 0, sizeof(st));

    #pragma omp parallel if(nthreads > 1) num_threads(nthreads)
    {
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
        static thread_local std::unique_ptr<ThreadScratch> tls_sc_ptr;
        if (!tls_sc_ptr) tls_sc_ptr.reset(new ThreadScratch());
        ThreadScratch& sc = *tls_sc_ptr;
        sc.prepare(opt.opt_id, n_groups, opt.has_gen_ctr, use_regime2,
                   nao, n_dm, use_regime2 ? K_main_ptr : nullptr,
                   use_regime2 ? locks.get() : nullptr);

        if (!use_regime2 && tid > 0) {
            if (sc.K_tls.size() < mat_elems) sc.K_tls.resize(mat_elems);
            std::memset(sc.K_tls.data(), 0, mat_elems * sizeof(double));
            K_tls_ptrs[tid] = sc.K_tls.data();
        }
        double* K_local = use_regime2 ? nullptr : K_tls_ptrs[tid];

        auto get_right_rw = [&](int g_ket, int nb_p, int nn, int nn_pad4) -> const double* {
            if (!sc.rw_group_ready[g_ket]) {
                const uint32_t off = uint32_t(sc.rw_pool.size());
                const size_t need = size_t(nb_p) * nn_pad4;
                sc.rw_pool.resize(off + need, 0.0);
                double* dst = sc.rw_pool.data() + off;
                const auto& gk = opt.groups_hot[g_ket];
                for (int pb = 0; pb < nb_p; ++pb) {
                    if (nn == 1) {
                        dst[size_t(pb) * nn_pad4] = 1.0; // weight already in flat_g_over_p
                    } else {
                        const uint32_t p_idx = gk.prim_off + pb;
                        for (uint32_t mwi = opt.member_offsets[p_idx]; mwi < opt.member_offsets[p_idx + 1]; ++mwi) {
                            const auto& mw = opt.member_weights[mwi];
                            dst[size_t(pb) * nn_pad4 + mw.im] = mw.w;
                        }
                    }
                }
                sc.rw_group_off[g_ket] = off;
                sc.rw_group_ready[g_ket] = 1;
            }
            return sc.rw_pool.data() + sc.rw_group_off[g_ket];
        };

        auto get_right_rw_T = [&](int g_ket, int nb_p, int nn) -> const double* {
            if (!sc.rwt_group_ready[g_ket]) {
                const int nb_p_padW = (nb_p + kSimdW - 1) & ~(kSimdW - 1);
                const uint32_t off = uint32_t(sc.rwt_pool.size());
                const size_t need = size_t(nn) * nb_p_padW;
                sc.rwt_pool.resize(off + need, 0.0);
                double* dst = sc.rwt_pool.data() + off;
                const auto& gk = opt.groups_hot[g_ket];
                for (int pb = 0; pb < nb_p; ++pb) {
                    const uint32_t p_idx = gk.prim_off + pb;
                    for (uint32_t mwi = opt.member_offsets[p_idx]; mwi < opt.member_offsets[p_idx + 1]; ++mwi) {
                        const auto& mw = opt.member_weights[mwi];
                        dst[size_t(mw.im) * nb_p_padW + pb] = mw.w;
                    }
                }
                sc.rwt_group_off[g_ket] = off;
                sc.rwt_group_ready[g_ket] = 1;
            }
            return sc.rwt_pool.data() + sc.rwt_group_off[g_ket];
        };

        auto contract_k_dispatch = [&](int cid, const double* eri,
                                       int si, int sj, int sk, int sl,
                                       int ni, int nj, int nk, int nl,
                                       bool diag_ab, bool diag_cd, bool diag_abcd) {
            const int oi = opt.shell_ao_off[si];
            const int oj = opt.shell_ao_off[sj];
            const int ok = opt.shell_ao_off[sk];
            const int ol = opt.shell_ao_off[sl];
            if (use_regime2) {
                contract_k_tile_cached(eri, D_int.data(), *sc.tile_cache,
                                       nao, n_dm, hermi, oi, oj, ok, ol,
                                       ni, nj, nk, nl, diag_ab, diag_cd, diag_abcd);
            } else if (!opt.cart && cid >= 0) {
                jk::kContractKSphTable[cid](eri, D_int.data(), K_local,
                                            nao, n_dm, hermi, oi, oj, ok, ol,
                                            diag_ab, diag_cd, diag_abcd);
            } else {
                jk::contract_k_general(eri, D_int.data(), K_local,
                                       nao, n_dm, hermi, oi, oj, ok, ol,
                                       ni, nj, nk, nl, diag_ab, diag_cd, diag_abcd);
            }
        };

        const bool use_vec_k4 = (!opt.cart && (hermi == 1 || hermi == 2));

        auto run_vec_hrr_k4 = [&](int cid, int cnt,
                                  const Vec* e0f0_vec, const Vec AB_vec[3], const Vec CD_vec[3],
                                  const int32_t si_arr[kSimdW], const int32_t sj_arr[kSimdW],
                                  const int32_t sk_arr[kSimdW], const int32_t sl_arr[kSimdW]) {
            const int la = jk::kClassL[cid][0], lb = jk::kClassL[cid][1];
            const int lc = jk::kClassL[cid][2], ld = jk::kClassL[cid][3];
            const int cls_p = la * (la + 1) / 2 + lb;
            const int cls_q = lc * (lc + 1) / 2 + ld;
            const int da = jk::nsph(la), db = jk::nsph(lb), dc = jk::nsph(lc), dd = jk::nsph(ld);
            int ao_a[kSimdW], ao_b[kSimdW], ao_c[kSimdW], ao_d[kSimdW];
            for (int l = 0; l < kSimdW; ++l) {
                const int src = (l < cnt) ? l : 0;
                ao_a[l] = opt.shell_ao_off[si_arr[src]];
                ao_b[l] = opt.shell_ao_off[sj_arr[src]];
                ao_c[l] = opt.shell_ao_off[sk_arr[src]];
                ao_d[l] = opt.shell_ao_off[sl_arr[src]];
            }
            const Vec* eri_sph = quartet_hrr_c2s_vec(cls_p, cls_q, e0f0_vec, AB_vec, CD_vec, *sc.pvw);
            const size_t mat_sz = size_t(nao) * size_t(nao);
            const bool dm_sym = (hermi == 1);
            if (__builtin_expect(use_regime2, 0)) {
                for (int h = 0; h < n_dm; ++h) {
                    contract_k4_vec_tiled(da, db, dc, dd, cnt, ao_a, ao_b, ao_c, ao_d, eri_sph,
                                          D_int.data() + size_t(h) * mat_sz,
                                          *sc.tile_cache, h, nao, *sc.pvw, dm_sym);
                }
            } else {
                for (int h = 0; h < n_dm; ++h) {
                    contract_k4_vec(da, db, dc, dd, cnt, ao_a, ao_b, ao_c, ao_d, eri_sph,
                                    D_int.data() + size_t(h) * mat_sz,
                                    K_local + size_t(h) * mat_sz, nao, *sc.pvw, dm_sym);
                }
            }
        };

        auto flush_pvb = [&]() {
            const int cnt = sc.pvb.count;
            if (cnt == 0) return;
            const int cid = sc.pvb.cid;
            const int ne_nf = jk::kClassNeNf[cid];
            const double* src[kSimdW];
            for (int l = 0; l < kSimdW; ++l) {
                src[l] = (l < cnt) ? (sc.pvb_aos.data() + size_t(l) * ThreadScratch::kPvbStride)
                                   : sc.zero_e0f0.data();
            }
            if (cnt < kSimdW) {
                for (int d = 0; d < 3; ++d) {
                    for (int l = cnt; l < kSimdW; ++l) {
                        sc.pvb.ab[d][l] = sc.pvb.ab[d][0];
                        sc.pvb.cd[d][l] = sc.pvb.cd[d][0];
                    }
                }
            }
            Vec* dst = sc.pvb_e0f0.data();
#if JK_SIMD_WIDTH == 8
            for (int i = 0; i < ne_nf; i += 8) {
                __m512d r0 = _mm512_loadu_pd(src[0] + i);
                __m512d r1 = _mm512_loadu_pd(src[1] + i);
                __m512d r2 = _mm512_loadu_pd(src[2] + i);
                __m512d r3 = _mm512_loadu_pd(src[3] + i);
                __m512d r4 = _mm512_loadu_pd(src[4] + i);
                __m512d r5 = _mm512_loadu_pd(src[5] + i);
                __m512d r6 = _mm512_loadu_pd(src[6] + i);
                __m512d r7 = _mm512_loadu_pd(src[7] + i);
                v_transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7);
                dst[i + 0] = r0; dst[i + 1] = r1; dst[i + 2] = r2; dst[i + 3] = r3;
                dst[i + 4] = r4; dst[i + 5] = r5; dst[i + 6] = r6; dst[i + 7] = r7;
            }
#else
            for (int i = 0; i < ne_nf; i += 4) {
                __m256d r0 = _mm256_loadu_pd(src[0] + i);
                __m256d r1 = _mm256_loadu_pd(src[1] + i);
                __m256d r2 = _mm256_loadu_pd(src[2] + i);
                __m256d r3 = _mm256_loadu_pd(src[3] + i);
                v_transpose4x4(r0, r1, r2, r3);
                dst[i + 0] = r0; dst[i + 1] = r1; dst[i + 2] = r2; dst[i + 3] = r3;
            }
#endif
            const Vec AB_vec[3] = {v_loadu(sc.pvb.ab[0]), v_loadu(sc.pvb.ab[1]), v_loadu(sc.pvb.ab[2])};
            const Vec CD_vec[3] = {v_loadu(sc.pvb.cd[0]), v_loadu(sc.pvb.cd[1]), v_loadu(sc.pvb.cd[2])};
            run_vec_hrr_k4(cid, cnt, sc.pvb_e0f0.data(), AB_vec, CD_vec,
                           sc.pvb.si, sc.pvb.sj, sc.pvb.sk, sc.pvb.sl);
            sc.pvb.count = 0;
        };

        auto push_pvb = [&](int cid, const double* e0f0, const double* AB, const double* CD,
                            int si, int sj, int sk, int sl, bool diag_abcd) {
            if (sc.pvb.count > 0 && sc.pvb.cid != cid) flush_pvb();
            sc.pvb.cid = cid;
            const int l = sc.pvb.count++;
            sc.pvb.si[l] = si; sc.pvb.sj[l] = sj; sc.pvb.sk[l] = sk; sc.pvb.sl[l] = sl;
            for (int d = 0; d < 3; ++d) { sc.pvb.ab[d][l] = AB[d]; sc.pvb.cd[d][l] = CD[d]; }
            const double sym_w = (si == sj ? 0.5 : 1.0) * (sk == sl ? 0.5 : 1.0) * (diag_abcd ? 0.5 : 1.0);
            const int ne_nf = jk::kClassNeNf[cid];
            double* dst = sc.pvb_aos.data() + size_t(l) * ThreadScratch::kPvbStride;
            if (sym_w == 1.0) {
                std::memcpy(dst, e0f0, size_t(ne_nf) * sizeof(double));
            } else {
                vec_scale_pd(dst, e0f0, sym_w, ne_nf);
            }
            if (sc.pvb.count == kSimdW) flush_pvb();
        };

        auto finish_e0f0_quartet = [&](int cid, const double* e0f0,
                                       const double* AB, const double* CD,
                                       int si, int sj, int sk, int sl, bool diag_abcd) {
            if (use_vec_k4 && cid >= 3) {
                push_pvb(cid, e0f0, AB, CD, si, sj, sk, sl, diag_abcd);
                return;
            }
            const int la = jk::kClassL[cid][0], lb = jk::kClassL[cid][1];
            const int lc = jk::kClassL[cid][2], ld = jk::kClassL[cid][3];
            const bool diag_ab = (si == sj), diag_cd = (sk == sl);
            if (!opt.cart) {
                const int nsa = jk::nsph(la), nsb = jk::nsph(lb), nsc = jk::nsph(lc), nsd = jk::nsph(ld);
                if (cid <= 2) {
                    // Noop HRR pass-through on 0000, 1000, 1010 (§9.3)
                    contract_k_dispatch(cid, e0f0, si, sj, sk, sl,
                                        nsa, nsb, nsc, nsd, diag_ab, diag_cd, diag_abcd);
                } else {
                    jk::kHrrSphTable[cid](e0f0, AB, CD, sc.eri_out.data(), sc.hrr_scratch.data());
                    contract_k_dispatch(cid, sc.eri_out.data(), si, sj, sk, sl,
                                        nsa, nsb, nsc, nsd, diag_ab, diag_cd, diag_abcd);
                }
            } else {
                const int na = jk::ncart(la), nb = jk::ncart(lb), nc = jk::ncart(lc), nd = jk::ncart(ld);
                const int nf = jk::kClassNf[cid];
                jk::pair_hrr_general(la, lb, nf, AB, e0f0, sc.cart_tmp.data());
                const int nab = na * nb, ncd = nc * nd;
                if (ld == 0) {
                    contract_k_dispatch(-1, sc.cart_tmp.data(), si, sj, sk, sl,
                                        na, nb, nc, nd, diag_ab, diag_cd, diag_abcd);
                } else {
                    for (int r = 0; r < nab; ++r) {
                        jk::pair_hrr_general(lc, ld, 1, CD,
                                             sc.cart_tmp.data() + size_t(r) * nf,
                                             sc.eri_out.data() + size_t(r) * ncd);
                    }
                    contract_k_dispatch(-1, sc.eri_out.data(), si, sj, sk, sl,
                                        na, nb, nc, nd, diag_ab, diag_cd, diag_abcd);
                }
            }
        };

        auto emit_sp_results = [&](int sp_cls,
                                   const double* __restrict__ es_src,
                                   const double* __restrict__ ep_src,
                                   const double* AB, const double* CD,
                                   int a_s, int b_s, int a_p, int b_p,
                                   int c_k, int d_k) {
            static constexpr int kCidS[6] = {0, 1, 3, 1, 2, 4};
            static constexpr int kCidP[6] = {1, 2, 4, 3, 4, 5};
            static constexpr bool kSwapS[6] = {false, true, true, false, false, true};
            static constexpr bool kSwapP[6] = {false, false, true, false, false, false};
            double tbuf[27];

            // 1. Emit s-sibling quartet
            {
                const int cid_s = kCidS[sp_cls];
                const double* src = es_src;
                if (sp_cls == 5) {
                    for (int e = 0; e < 3; ++e)
                        for (int f = 0; f < 9; ++f)
                            tbuf[f * 3 + e] = es_src[e * 9 + f];
                    src = tbuf;
                }
                if (kSwapS[sp_cls]) {
                    finish_e0f0_quartet(cid_s, src, CD, AB, c_k, d_k, a_s, b_s, false);
                } else {
                    finish_e0f0_quartet(cid_s, src, AB, CD, a_s, b_s, c_k, d_k, false);
                }
            }
            // 2. Emit p-sibling quartet
            {
                const int cid_p = kCidP[sp_cls];
                const double* src = ep_src;
                if (sp_cls == 2) {
                    for (int e = 0; e < 3; ++e)
                        for (int f = 0; f < 9; ++f)
                            tbuf[f * 3 + e] = ep_src[e * 9 + f];
                    src = tbuf;
                }
                if (kSwapP[sp_cls]) {
                    finish_e0f0_quartet(cid_p, src, CD, AB, c_k, d_k, a_p, b_p, false);
                } else {
                    finish_e0f0_quartet(cid_p, src, AB, CD, a_p, b_p, c_k, d_k, false);
                }
            }
        };

        auto flush_seg_m = [&](int cid, int m, SegBucketM* sbs_arr) {
            auto& sb = sbs_arr[m - 1];
            if (sb.count == 0) return;
            const int cnt = sb.count;
            const int la = jk::kClassL[cid][0], lb = jk::kClassL[cid][1];
            const int lc = jk::kClassL[cid][2], ld = jk::kClassL[cid][3];
            const bool need_h2p = (la + lb) >= 2, need_h2q = (lc + ld) >= 2;

            if (use_vec_k4) {
                if (m == 1) sc.q1_flushes++;
                else sc.seg_flushes++;

                alignas(64) double w_sc[kSimdW];
                for (int l = 0; l < kSimdW; ++l) w_sc[l] = (l < cnt) ? sb.w_q[l] : 0.0;
                if (cnt < kSimdW) {
                    for (int t = 0; t < m; ++t) {
                        const uint32_t p0 = sb.p_prim[t][0], q0 = sb.q_prim[t][0];
                        for (int l = cnt; l < kSimdW; ++l) {
                            sb.p_prim[t][l] = p0;
                            sb.q_prim[t][l] = q0;
                        }
                    }
                }
                {
                    PrimLaneBatch in;
                    pack_prim_lanes(opt, need_h2p, need_h2q, sb.p_prim[0], sb.q_prim[0], w_sc, in);
                    kKernels[cid].init_fn(in, sc.acc_e0f0.data());
                }
                if (m > 1) {
                    const auto acc_fn = kKernels[cid].acc_fn;
                    for (int t = 1; t < m; ++t) {
                        PrimLaneBatch in;
                        pack_prim_lanes(opt, need_h2p, need_h2q, sb.p_prim[t], sb.q_prim[t], w_sc, in);
                        acc_fn(in, sc.acc_e0f0.data());
                    }
                }
                alignas(64) double abx[kSimdW], aby[kSimdW], abz[kSimdW];
                alignas(64) double cdx[kSimdW], cdy[kSimdW], cdz[kSimdW];
                int32_t si_arr[kSimdW], sj_arr[kSimdW], sk_arr[kSimdW], sl_arr[kSimdW];
                for (int l = 0; l < kSimdW; ++l) {
                    const int src = (l < cnt) ? l : 0;
                    const int g_b = sb.g_bra[src], g_k = sb.g_ket[src];
                    const auto& gb = opt.groups_hot[g_b];
                    const auto& gk = opt.groups_hot[g_k];
                    si_arr[l] = gb.si; sj_arr[l] = gb.sj;
                    sk_arr[l] = gk.si; sl_arr[l] = gk.sj;
                    const double* ab = &opt.group_ab[size_t(g_b) * 3];
                    const double* cd = &opt.group_ab[size_t(g_k) * 3];
                    abx[l] = ab[0]; aby[l] = ab[1]; abz[l] = ab[2];
                    cdx[l] = cd[0]; cdy[l] = cd[1]; cdz[l] = cd[2];
                }
                const Vec AB_vec[3] = {v_loadu(abx), v_loadu(aby), v_loadu(abz)};
                const Vec CD_vec[3] = {v_loadu(cdx), v_loadu(cdy), v_loadu(cdz)};
                run_vec_hrr_k4(cid, cnt, sc.acc_e0f0.data(), AB_vec, CD_vec,
                               si_arr, sj_arr, sk_arr, sl_arr);
                sb.count = 0;
                return;
            }

            if (m == 1) {
                sc.q1_flushes++;
                uint32_t idx_p[kSimdW], idx_q[kSimdW];
                alignas(64) double w_sc[kSimdW];
                alignas(64) double abx[kSimdW], aby[kSimdW], abz[kSimdW];
                alignas(64) double cdx[kSimdW], cdy[kSimdW], cdz[kSimdW];
                for (int l = 0; l < kSimdW; ++l) {
                    const int src = (l < cnt) ? l : 0;
                    idx_p[l] = sb.p_prim[0][src];
                    idx_q[l] = sb.q_prim[0][src];
                    w_sc[l] = (l < cnt) ? sb.w_q[l] : 0.0;
                    const double* ab = &opt.group_ab[size_t(sb.g_bra[src]) * 3];
                    const double* cd = &opt.group_ab[size_t(sb.g_ket[src]) * 3];
                    abx[l] = ab[0]; aby[l] = ab[1]; abz[l] = ab[2];
                    cdx[l] = cd[0]; cdy[l] = cd[1]; cdz[l] = cd[2];
                }
                PrimLaneBatchQ1 inq;
                pack_prim_lanes(opt, need_h2p, need_h2q, idx_p, idx_q, w_sc, inq.base);
                inq.ab_x = v_loadu(abx); inq.ab_y = v_loadu(aby); inq.ab_z = v_loadu(abz);
                inq.cd_x = v_loadu(cdx); inq.cd_y = v_loadu(cdy); inq.cd_z = v_loadu(cdz);

                const auto& kern = kKernels[cid];
                const int elem_len = kern.q1_out_abcd ? jk::kClassNabcd[cid] : jk::kClassNeNf[cid];
                const int lstr = skewed_stride(elem_len);
                kern.q1_fn(inq, sc.lane_arena.data(), lstr);

                for (int l = 0; l < cnt; ++l) {
                    const auto& gb = opt.groups_hot[sb.g_bra[l]];
                    const auto& gk = opt.groups_hot[sb.g_ket[l]];
                    const double* lane = sc.lane_arena.data() + size_t(l) * lstr;
                    if (kern.q1_out_abcd) {
                        const bool diag_ab = (gb.si == gb.sj), diag_cd = (gk.si == gk.sj);
                        if (!opt.cart) {
                            const int nsa = jk::nsph(la), nsb = jk::nsph(lb), nsc = jk::nsph(lc), nsd = jk::nsph(ld);
                            if (la <= 1 && lb <= 1 && lc <= 1 && ld <= 1) {
                                contract_k_dispatch(cid, lane, gb.si, gb.sj, gk.si, gk.sj,
                                                    nsa, nsb, nsc, nsd, diag_ab, diag_cd, sb.diag_abcd[l] != 0);
                            } else {
                                jk::kAbcdToSphTable[cid](lane, sc.eri_out.data(), sc.hrr_scratch.data());
                                contract_k_dispatch(cid, sc.eri_out.data(), gb.si, gb.sj, gk.si, gk.sj,
                                                    nsa, nsb, nsc, nsd, diag_ab, diag_cd, sb.diag_abcd[l] != 0);
                            }
                        } else {
                            contract_k_dispatch(-1, lane, gb.si, gb.sj, gk.si, gk.sj,
                                                jk::ncart(la), jk::ncart(lb), jk::ncart(lc), jk::ncart(ld),
                                                diag_ab, diag_cd, sb.diag_abcd[l] != 0);
                        }
                    } else {
                        finish_e0f0_quartet(cid, lane,
                                            &opt.group_ab[size_t(sb.g_bra[l]) * 3],
                                            &opt.group_ab[size_t(sb.g_ket[l]) * 3],
                                            gb.si, gb.sj, gk.si, gk.sj, sb.diag_abcd[l] != 0);
                    }
                }
                sb.count = 0;
                return;
            }

            sc.seg_flushes++;
            const int ne_nf = jk::kClassNeNf[cid];

            alignas(64) double w_sc[kSimdW];
            for (int l = 0; l < kSimdW; ++l) w_sc[l] = (l < cnt) ? sb.w_q[l] : 0.0;
            if (cnt < kSimdW) {
                for (int t = 0; t < m; ++t) {
                    const uint32_t p0 = sb.p_prim[t][0], q0 = sb.q_prim[t][0];
                    for (int l = cnt; l < kSimdW; ++l) {
                        sb.p_prim[t][l] = p0;
                        sb.q_prim[t][l] = q0;
                    }
                }
            }
            {
                PrimLaneBatch in;
                pack_prim_lanes(opt, need_h2p, need_h2q, sb.p_prim[0], sb.q_prim[0], w_sc, in);
                kKernels[cid].init_fn(in, sc.acc_e0f0.data());
            }
            const auto acc_fn = kKernels[cid].acc_fn;
            for (int t = 1; t < m; ++t) {
                PrimLaneBatch in;
                pack_prim_lanes(opt, need_h2p, need_h2q, sb.p_prim[t], sb.q_prim[t], w_sc, in);
                acc_fn(in, sc.acc_e0f0.data());
            }
            const int lstr = skewed_stride(ne_nf);
            v_unpack_lanes(sc.acc_e0f0.data(), sc.lane_arena.data(), lstr, ne_nf);
            for (int l = 0; l < cnt; ++l) {
                const auto& gb = opt.groups_hot[sb.g_bra[l]];
                const auto& gk = opt.groups_hot[sb.g_ket[l]];
                finish_e0f0_quartet(cid, sc.lane_arena.data() + size_t(l) * lstr,
                                    &opt.group_ab[size_t(sb.g_bra[l]) * 3],
                                    &opt.group_ab[size_t(sb.g_ket[l]) * 3],
                                    gb.si, gb.sj, gk.si, gk.sj, sb.diag_abcd[l] != 0);
            }
            sb.count = 0;
        };

        auto drain_class_buckets = [&](int cid, SegBucketM* sbs_arr) {
            if (cid < 0) return;
            for (int m = 1; m <= kSegMaxM; ++m) {
                if (sbs_arr[m - 1].count > 0) flush_seg_m(cid, m, sbs_arr);
            }
            flush_pvb();
        };

        auto flush_sp1 = [&](int sp_cls) {
            auto& b = sc.sp1[sp_cls];
            if (b.count == 0) return;
            sc.sp_flushes++;
            const int cnt = b.count;
            static constexpr int kNs[6] = {1, 3, 9, 3, 9, 27};
            static constexpr int kNp[6] = {3, 9, 27, 9, 27, 81};
            const int ns_c = kNs[sp_cls], np_c = kNp[sp_cls];

            alignas(64) double p[kSimdW], q[kSimdW], h2p[kSimdW], h2q[kSimdW], ps[kSimdW], pp[kSimdW];
            alignas(64) double pax[kSimdW], pay[kSimdW], paz[kSimdW];
            alignas(64) double qcx[kSimdW], qcy[kSimdW], qcz[kSimdW];
            alignas(64) double pqx[kSimdW], pqy[kSimdW], pqz[kSimdW];
            for (int l = 0; l < kSimdW; ++l) {
                const auto& it = b.items[l < cnt ? l : 0];
                p[l] = it.p; q[l] = it.q;
                h2p[l] = it.h2p; h2q[l] = it.h2q;
                pax[l] = it.pa[0]; pay[l] = it.pa[1]; paz[l] = it.pa[2];
                qcx[l] = it.qc[0]; qcy[l] = it.qc[1]; qcz[l] = it.qc[2];
                pqx[l] = it.pq[0]; pqy[l] = it.pq[1]; pqz[l] = it.pq[2];
                ps[l] = (l < cnt) ? it.raw_ps : 0.0;
                pp[l] = (l < cnt) ? it.raw_pp : 0.0;
            }
            PrimLaneBatch in;
            in.p = v_loadu(p); in.q = v_loadu(q);
            in.h2p = v_loadu(h2p); in.h2q = v_loadu(h2q);
            in.pa_x = v_loadu(pax); in.pa_y = v_loadu(pay); in.pa_z = v_loadu(paz);
            in.qc_x = v_loadu(qcx); in.qc_y = v_loadu(qcy); in.qc_z = v_loadu(qcz);
            in.pq_x = v_loadu(pqx); in.pq_y = v_loadu(pqy); in.pq_z = v_loadu(pqz);
            in.pref = v_loadu(ps);

            alignas(64) Vec acc_s[27], acc_p[81];
            for (int i = 0; i < ns_c; ++i) acc_s[i] = v_zero();
            for (int i = 0; i < np_c; ++i) acc_p[i] = v_zero();
            kSpAccumKernels[sp_cls](in, v_loadu(pp), acc_s, acc_p);

            const int str_s = skewed_stride(ns_c), str_p = skewed_stride(np_c);
            v_unpack_lanes(acc_s, sc.lane_arena.data(), str_s, ns_c);
            v_unpack_lanes(acc_p, sc.lane_arena_p.data(), str_p, np_c);
            for (int l = 0; l < cnt; ++l) {
                const auto& it = b.items[l];
                emit_sp_results(sp_cls,
                                sc.lane_arena.data() + size_t(l) * str_s,
                                sc.lane_arena_p.data() + size_t(l) * str_p,
                                it.ab, it.cd,
                                it.a_s, it.b_s, it.a_p, it.b_p, it.c_k, it.d_k);
            }
            b.count = 0;
        };

        auto process_nm1_pair = [&](int cid, int g_bra, int g_ket, double d_factor,
                                    SegBucketM* sbs_arr) {
            const auto& gb = opt.groups_hot[g_bra];
            const auto& gk = opt.groups_hot[g_ket];
            const int si = gb.si, sj = gb.sj;
            const int sk = gk.si, sl = gk.sj;
            const bool diag_abcd = (g_bra == g_ket);
            const double sym_w = use_vec_k4
                ? ((si == sj ? 0.5 : 1.0) * (sk == sl ? 0.5 : 1.0) * (diag_abcd ? 0.5 : 1.0))
                : 1.0;

            // Fast path 1x1 — push directly to m_exact == 1 bucket (sbs_arr[0])
            if ((gb.flags & gk.flags & 1u) != 0) {
                auto& sb = sbs_arr[0];
                const int l = sb.count++;
                sb.g_bra[l] = g_bra;
                sb.g_ket[l] = g_ket;
                sb.w_q[l] = sym_w;
                sb.diag_abcd[l] = diag_abcd ? 1 : 0;
                sb.p_prim[0][l] = gb.prim_off;
                sb.q_prim[0][l] = gk.prim_off;
                if (sb.count == kSimdW) flush_seg_m(cid, 1, sbs_arr);
                return;
            }

            const int na_p = (int)gb.nprim, nb_p = (int)gk.nprim;
            const double m_budget = (tol > 0.0 && d_factor > 0.0) ? ((prim_quota / d_factor) * (1.0 - 1e-7)) : -1.0;
            const double* sb_suf = opt.flat_suf_bounds.data() + gb.suf_off;
            const double* sk_suf = opt.flat_suf_bounds.data() + gk.suf_off;
            const double* sb_bnd = opt.flat_bound.data() + gb.prim_off;
            if (m_budget >= 0.0 && sb_suf[0] * sk_suf[0] <= m_budget) return;

            const bool no_trim = (m_budget < 0.0) || (sb_bnd[na_p - 1] * sk_suf[nb_p - 1] > m_budget);
            int total_m = 0;
            int active_pa = na_p;
            int pb_ends_stack[64];
            int* pb_ends_ptr = pb_ends_stack;
            if (no_trim) {
                total_m = na_p * nb_p;
            } else {
                if (na_p > 64) {
                    if ((int)sc.pb_ends.size() < na_p) sc.pb_ends.resize(na_p);
                    pb_ends_ptr = sc.pb_ends.data();
                }
                double skipped_M = 0.0;
                active_pa = 0;
                for (int pa = 0; pa < na_p; ++pa) {
                    int pb_end = nb_p;
                    const double rem = (m_budget - skipped_M) * (1.0 - 1e-11);
                    if (rem >= 0.0 && sb_suf[pa] * sk_suf[0] <= rem) break;
                    if (rem >= 0.0) {
                        const double ab_b = sb_bnd[pa];
                        const double rcap = rem * opt.inv_int_inward[na_p - pa];
                        pb_end = trim_ket_prims_simd(sk_suf, nb_p, ab_b, rcap);
                        if (pb_end < nb_p) skipped_M += ab_b * sk_suf[pb_end];
                    }
                    pb_ends_ptr[pa] = pb_end;
                    total_m += pb_end;
                    active_pa = pa + 1;
                }
            }
            if (total_m == 0) return;

            if (total_m <= kSegMaxM) {
                auto& sb = sbs_arr[total_m - 1];
                const int l = sb.count++;
                sb.g_bra[l] = g_bra;
                sb.g_ket[l] = g_ket;
                sb.w_q[l] = sym_w;
                sb.diag_abcd[l] = diag_abcd ? 1 : 0;
                int t = 0;
                const uint32_t bp0 = gb.prim_off, kp0 = gk.prim_off;
                if (no_trim) {
                    for (int pa = 0; pa < na_p; ++pa) {
                        const uint32_t pi = bp0 + uint32_t(pa);
                        for (int pb = 0; pb < nb_p; ++pb, ++t) {
                            sb.p_prim[t][l] = pi;
                            sb.q_prim[t][l] = kp0 + uint32_t(pb);
                        }
                    }
                } else {
                    for (int pa = 0; pa < active_pa; ++pa) {
                        const int pb_end = pb_ends_ptr[pa];
                        const uint32_t pi = bp0 + uint32_t(pa);
                        for (int pb = 0; pb < pb_end; ++pb, ++t) {
                            sb.p_prim[t][l] = pi;
                            sb.q_prim[t][l] = kp0 + uint32_t(pb);
                        }
                    }
                }
                if (sb.count == kSimdW) flush_seg_m(cid, total_m, sbs_arr);
                return;
            }

            // total_m > 16: self-SIMD accumulation into acc_e0f0 (contiguous pb streaming for
            // full kSimdW blocks to bypass pack_prim_lanes transposes + v_rcp), single v_hsum,
            // then single HRR/C2S/K contraction via finish_e0f0_quartet (pvb).
            sc.tail_flushes++;
            const int ne_nf = jk::kClassNeNf[cid];
            const bool need_h2p = (jk::kClassL[cid][0] + jk::kClassL[cid][1]) >= 2;
            const bool need_h2q = (jk::kClassL[cid][2] + jk::kClassL[cid][3]) >= 2;
            const InitFn init_fn = kKernels[cid].init_fn;
            const AccumFn acc_fn = kKernels[cid].acc_fn;
            bool acc_inited = false;

            const double* cA = &opt.group_coord_a[size_t(g_bra) * 3];
            const double* cC = &opt.group_coord_a[size_t(g_ket) * 3];
            const Vec vCx = v_set1(cC[0]), vCy = v_set1(cC[1]), vCz = v_set1(cC[2]);
            const double* kp_base = opt.flat_p.data() + gk.prim_off;
            const double* kpx_base = opt.flat_px.data() + gk.prim_off;
            const double* kpy_base = opt.flat_py.data() + gk.prim_off;
            const double* kpz_base = opt.flat_pz.data() + gk.prim_off;
            const double* kg_base = opt.flat_g_over_p.data() + gk.prim_off;
            const double* kh2p_base = opt.flat_h2p.data() + gk.prim_off;

            uint32_t ov_p[kSimdW], ov_q[kSimdW];
            int ov_cnt = 0;
            alignas(64) double ones_w[kSimdW];
            for (int l = 0; l < kSimdW; ++l) ones_w[l] = 1.0;

            for (int pa = 0; pa < active_pa; ++pa) {
                const int pb_end = no_trim ? nb_p : pb_ends_ptr[pa];
                if (pb_end == 0) continue;
                const uint32_t pi = gb.prim_off + uint32_t(pa);
                int pb = 0;
                if (pb_end >= kSimdW) {
                    const Vec vp = v_set1(opt.flat_p[pi]);
                    const Vec vh2p = v_set1(opt.flat_h2p[pi]);
                    const Vec vpx = v_set1(opt.flat_px[pi]);
                    const Vec vpy = v_set1(opt.flat_py[pi]);
                    const Vec vpz = v_set1(opt.flat_pz[pi]);
                    const Vec vgp = v_set1(opt.flat_g_over_p[pi]);
                    const Vec vpax = v_set1(opt.flat_px[pi] - cA[0]);
                    const Vec vpay = v_set1(opt.flat_py[pi] - cA[1]);
                    const Vec vpaz = v_set1(opt.flat_pz[pi] - cA[2]);
                    for (; pb + kSimdW <= pb_end; pb += kSimdW) {
                        const Vec vq = v_loadu(kp_base + pb);
                        const Vec vqx = v_loadu(kpx_base + pb);
                        const Vec vqy = v_loadu(kpy_base + pb);
                        const Vec vqz = v_loadu(kpz_base + pb);
                        const Vec inv_sqrt = v_rsqrt(v_add(vp, vq));
                        PrimLaneBatch in;
                        in.p = vp; in.q = vq;
                        in.inv_pq = v_mul(inv_sqrt, inv_sqrt);
                        if (ne_nf > 1) {
                            in.h2p = vh2p;
                            if (need_h2q) in.h2q = v_loadu(kh2p_base + pb);
                            in.pa_x = vpax; in.pa_y = vpay; in.pa_z = vpaz;
                            in.qc_x = v_sub(vqx, vCx); in.qc_y = v_sub(vqy, vCy); in.qc_z = v_sub(vqz, vCz);
                        }
                        in.pq_x = v_sub(vpx, vqx); in.pq_y = v_sub(vpy, vqy); in.pq_z = v_sub(vpz, vqz);
                        in.pref = v_mul(v_mul(vgp, v_loadu(kg_base + pb)), inv_sqrt);
                        if (!acc_inited) { init_fn(in, sc.acc_e0f0.data()); acc_inited = true; }
                        else { acc_fn(in, sc.acc_e0f0.data()); }
                    }
                }
                for (; pb < pb_end; ++pb) {
                    ov_p[ov_cnt] = pi;
                    ov_q[ov_cnt] = gk.prim_off + uint32_t(pb);
                    if (++ov_cnt == kSimdW) {
                        PrimLaneBatch in;
                        pack_prim_lanes(opt, need_h2p, need_h2q, ov_p, ov_q, ones_w, in);
                        if (!acc_inited) { init_fn(in, sc.acc_e0f0.data()); acc_inited = true; }
                        else { acc_fn(in, sc.acc_e0f0.data()); }
                        ov_cnt = 0;
                    }
                }
            }
            if (ov_cnt > 0) {
                alignas(64) double rem_w[kSimdW];
                for (int l = 0; l < kSimdW; ++l) rem_w[l] = (l < ov_cnt) ? 1.0 : 0.0;
                for (int l = ov_cnt; l < kSimdW; ++l) {
                    ov_p[l] = ov_p[0];
                    ov_q[l] = ov_q[0];
                }
                PrimLaneBatch in;
                pack_prim_lanes(opt, need_h2p, need_h2q, ov_p, ov_q, rem_w, in);
                if (!acc_inited) { init_fn(in, sc.acc_e0f0.data()); acc_inited = true; }
                else { acc_fn(in, sc.acc_e0f0.data()); }
            }
            for (int k = 0; k < ne_nf; ++k) sc.scalar_e0f0[k] = v_hsum(sc.acc_e0f0[k]);
            finish_e0f0_quartet(cid, sc.scalar_e0f0.data(),
                                &opt.group_ab[size_t(g_bra) * 3],
                                &opt.group_ab[size_t(g_ket) * 3],
                                si, sj, sk, sl, diag_abcd);
        };

        // General contraction pair (nm > 1 || nn > 1, l <= 3, !cart)
        // Groups are canonical (la >= lb, lc >= ld, cls_p >= cls_q), so cid, g_bra, g_ket are canonical.
        auto load_masked_g = [](const double* ptr, Vec vgp, int cnt) -> Vec {
#if JK_SIMD_WIDTH == 8
            if (cnt == 8) return v_mul(vgp, _mm512_loadu_pd(ptr));
            const __mmask8 m = __mmask8((1u << cnt) - 1u);
            return v_mul(vgp, _mm512_maskz_loadu_pd(m, ptr));
#else
            if (cnt == 4) return v_mul(vgp, _mm256_loadu_pd(ptr));
            static constexpr int64_t kMask4[4][4] = {
                {0, 0, 0, 0},
                {-1, 0, 0, 0},
                {-1, -1, 0, 0},
                {-1, -1, -1, 0},
            };
            const __m256d mask = _mm256_castsi256_pd(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(kMask4[cnt])));
            return v_mul(vgp, _mm256_and_pd(_mm256_loadu_pd(ptr), mask));
#endif
        };

        auto process_gen_ctr_pair = [&](int cid, int g_bra, int g_ket, double d_factor) {
            sc.gen_ctr_calls++;
            const auto& gb = opt.groups_hot[g_bra];
            const auto& gk = opt.groups_hot[g_ket];
            const int nm = gb.nm, nn = gk.nm;
            const int na_p = (int)gb.nprim, nb_p = (int)gk.nprim;
            const bool same_grp = (g_bra == g_ket);

            const double m_budget = (tol > 0.0 && d_factor > 0.0) ? ((prim_quota / d_factor) * (1.0 - 1e-7)) : -1.0;
            const double* sb_suf = opt.flat_suf_bounds.data() + gb.suf_off;
            const double* sk_suf = opt.flat_suf_bounds.data() + gk.suf_off;
            const double* sb_bnd = opt.flat_bound.data() + gb.prim_off;
            if (m_budget >= 0.0 && sb_suf[0] * sk_suf[0] <= m_budget) return;

            const int la = jk::kClassL[cid][0], lb = jk::kClassL[cid][1];
            const int lc = jk::kClassL[cid][2], ld = jk::kClassL[cid][3];
            const double* cA = &opt.group_coord_a[size_t(g_bra) * 3];
            const double* cC = &opt.group_coord_a[size_t(g_ket) * 3];
            const double* AB = &opt.group_ab[size_t(g_bra) * 3];
            const double* CD = &opt.group_ab[size_t(g_ket) * 3];

            const int nn_pad4 = (nn + 3) & ~3;
            const int ne_nf = jk::kClassNeNf[cid];
            const int ctr_stride = (ne_nf == 1) ? 1 : ((ne_nf + 3) & ~3);
            const int lstr = skewed_stride(ne_nf);
            const size_t need_stage = size_t(nn_pad4) * ctr_stride;
            const size_t need_ctr = size_t(nm) * nn * ctr_stride;
            uint32_t row_nz_mask[32];
            for (int im = 0; im < nm; ++im) row_nz_mask[im] = 0;
            bool any_eval = false;
            const double* right_rw = nullptr;
            const double* right_rw_T = nullptr;
            const int nb_p_padW = (nb_p + kSimdW - 1) & ~(kSimdW - 1);
            const auto ev_fn = kKernels[cid].ev_fn;
            const auto init_fn = kKernels[cid].init_fn;
            const auto acc_fn = kKernels[cid].acc_fn;

            const double* kp_base = opt.flat_p.data() + gk.prim_off;
            const double* kpx_base = opt.flat_px.data() + gk.prim_off;
            const double* kpy_base = opt.flat_py.data() + gk.prim_off;
            const double* kpz_base = opt.flat_pz.data() + gk.prim_off;
            const double* kg_base = opt.flat_g_over_p.data() + gk.prim_off;
            const double* kh2p_base = opt.flat_h2p.data() + gk.prim_off;
            const bool need_h2p = (la + lb) >= 2, need_h2q = (lc + ld) >= 2;
            const Vec vCx = v_set1(cC[0]), vCy = v_set1(cC[1]), vCz = v_set1(cC[2]);

            auto accum_direct_pa_pb = [&](int pa_i, int pb_i, const double* prim_e0f0) {
                uint16_t bim[32]; double bw[32]; int nb_act = 0;
                if (nm == 1) { bim[0] = 0; bw[0] = 1.0; nb_act = 1; }
                else {
                    const uint32_t pi = gb.prim_off + pa_i;
                    for (uint32_t mwi = opt.member_offsets[pi]; mwi < opt.member_offsets[pi + 1]; ++mwi) {
                        bim[nb_act] = opt.member_weights[mwi].im;
                        bw[nb_act] = opt.member_weights[mwi].w;
                        ++nb_act;
                    }
                }
                uint16_t kim[32]; double kw[32]; int nk_act = 0;
                if (nn == 1) { kim[0] = 0; kw[0] = 1.0; nk_act = 1; }
                else {
                    const uint32_t pj = gk.prim_off + pb_i;
                    for (uint32_t mwi = opt.member_offsets[pj]; mwi < opt.member_offsets[pj + 1]; ++mwi) {
                        kim[nk_act] = opt.member_weights[mwi].im;
                        kw[nk_act] = opt.member_weights[mwi].w;
                        ++nk_act;
                    }
                }
                for (int a = 0; a < nb_act; ++a) {
                    const int im = bim[a];
                    const double wi = bw[a];
                    for (int b = 0; b < nk_act; ++b) {
                        const int jm = kim[b];
                        if (same_grp && jm > im) continue;
                        const uint32_t bit = (1u << jm);
                        double* dst = sc.ctr_e0f0.data() + size_t(im * nn + jm) * ctr_stride;
                        const double w = wi * kw[b];
                        if ((row_nz_mask[im] & bit) == 0) {
                            row_nz_mask[im] |= bit;
                            if (ne_nf == 1) dst[0] = w * prim_e0f0[0];
                            else vec_scale_pd(dst, prim_e0f0, w, ctr_stride);
                        } else {
                            if (ne_nf == 1) dst[0] = std::fma(w, prim_e0f0[0], dst[0]);
                            else vec_axpy_pd(dst, prim_e0f0, w, ctr_stride);
                        }
                    }
                }
            };

            struct GenQItem { uint16_t pa, pb; };
            GenQItem qW_buf[kSimdW];
            int qW_cnt = 0;
            auto flush_gen_qW = [&]() {
                if (qW_cnt == 0) return;
                uint32_t idx_p[kSimdW], idx_q[kSimdW];
                alignas(64) double w_sc[kSimdW];
                for (int l = 0; l < kSimdW; ++l) {
                    const auto& qi = qW_buf[l < qW_cnt ? l : 0];
                    idx_p[l] = gb.prim_off + qi.pa;
                    idx_q[l] = gk.prim_off + qi.pb;
                    w_sc[l] = (l < qW_cnt) ? 1.0 : 0.0;
                }
                PrimLaneBatch in;
                pack_prim_lanes(opt, need_h2p, need_h2q, idx_p, idx_q, w_sc, in);
                ev_fn(in, sc.lane_arena.data(), lstr);
                for (int l = 0; l < qW_cnt; ++l) {
                    accum_direct_pa_pb(qW_buf[l].pa, qW_buf[l].pb, sc.lane_arena.data() + size_t(l) * lstr);
                }
                qW_cnt = 0;
            };

            const bool no_trim_gc = (m_budget < 0.0) || (sb_bnd[na_p - 1] * sk_suf[nb_p - 1] > m_budget);
            double skipped_M = 0.0;
            for (int pa = 0; pa < na_p; ++pa) {
                int pb_end = nb_p;
                if (!no_trim_gc) {
                    const double rem = (m_budget - skipped_M) * (1.0 - 1e-11);
                    if (rem >= 0.0 && sb_suf[pa] * sk_suf[0] <= rem) break;
                    if (rem >= 0.0) {
                        const double ab_b = sb_bnd[pa];
                        const double rcap = rem * opt.inv_int_inward[na_p - pa];
                        pb_end = trim_ket_prims_simd(sk_suf, nb_p, ab_b, rcap);
                        if (pb_end < nb_p) skipped_M += ab_b * sk_suf[pb_end];
                    }
                }
                if (pb_end == 0) continue;

                const uint32_t pi = gb.prim_off + pa;
                uint16_t bra_im[32];
                double bra_w[32];
                int n_bra_act = 0;
                if (nm == 1) {
                    bra_im[0] = 0; bra_w[0] = 1.0; n_bra_act = 1;
                } else {
                    for (uint32_t mwi = opt.member_offsets[pi]; mwi < opt.member_offsets[pi + 1]; ++mwi) {
                        bra_im[n_bra_act] = opt.member_weights[mwi].im;
                        bra_w[n_bra_act] = opt.member_weights[mwi].w;
                        ++n_bra_act;
                    }
                }
                if (n_bra_act == 0) continue;

                if (!any_eval) {
                    any_eval = true;
                    if (sc.ctr_e0f0.size() < need_ctr) sc.ctr_e0f0.resize(need_ctr);
                }

                // Fast path A: nn == 1 (nm > 1, same_grp == false).
                // Direct self-SIMD acc_fn accumulation over pb -> single v_hsum -> scatter onto bra_im.
                if (nn == 1) {
                    const bool use_vec_pb = (pb_end >= (kSimdW / 2)) || (pb_end >= 2 && (n_bra_act >= 2 || na_p == 1));
                    if (!use_vec_pb) {
                        for (int pb = 0; pb < pb_end; ++pb) {
                            qW_buf[qW_cnt++] = {uint16_t(pa), uint16_t(pb)};
                            if (qW_cnt == kSimdW) flush_gen_qW();
                        }
                        continue;
                    }
                    const Vec vp = v_set1(opt.flat_p[pi]);
                    const Vec vh2p = v_set1(opt.flat_h2p[pi]);
                    const Vec vpx = v_set1(opt.flat_px[pi]);
                    const Vec vpy = v_set1(opt.flat_py[pi]);
                    const Vec vpz = v_set1(opt.flat_pz[pi]);
                    const Vec vgp = v_set1(opt.flat_g_over_p[pi]);
                    const Vec vpax = v_set1(opt.flat_px[pi] - cA[0]);
                    const Vec vpay = v_set1(opt.flat_py[pi] - cA[1]);
                    const Vec vpaz = v_set1(opt.flat_pz[pi] - cA[2]);

                    for (int pb0 = 0; pb0 < pb_end; pb0 += kSimdW) {
                        const int cnt = std::min(kSimdW, pb_end - pb0);
                        const Vec vq = v_loadu(kp_base + pb0);
                        const Vec vqx = v_loadu(kpx_base + pb0);
                        const Vec vqy = v_loadu(kpy_base + pb0);
                        const Vec vqz = v_loadu(kpz_base + pb0);
                        const Vec raw_g = load_masked_g(kg_base + pb0, vgp, cnt);
                        const Vec inv_sqrt = v_rsqrt(v_add(vp, vq));
                        PrimLaneBatch in;
                        in.p = vp; in.q = vq;
                        in.inv_pq = v_mul(inv_sqrt, inv_sqrt);
                        if (ne_nf > 1) {
                            in.h2p = vh2p;
                            if (need_h2q) in.h2q = v_loadu(kh2p_base + pb0);
                            in.pa_x = vpax; in.pa_y = vpay; in.pa_z = vpaz;
                            in.qc_x = v_sub(vqx, vCx); in.qc_y = v_sub(vqy, vCy); in.qc_z = v_sub(vqz, vCz);
                        }
                        in.pq_x = v_sub(vpx, vqx); in.pq_y = v_sub(vpy, vqy); in.pq_z = v_sub(vpz, vqz);
                        in.pref = v_mul(raw_g, inv_sqrt);
                        if (pb0 == 0) init_fn(in, sc.acc_e0f0.data());
                        else acc_fn(in, sc.acc_e0f0.data());
                    }
                    if (ne_nf == 1) {
                        const double val = v_hsum(sc.acc_e0f0[0]);
                        if (val != 0.0) {
                            for (int bi = 0; bi < n_bra_act; ++bi) {
                                const int im = bra_im[bi];
                                if (row_nz_mask[im] == 0) {
                                    row_nz_mask[im] = 1u;
                                    sc.ctr_e0f0[im] = bra_w[bi] * val;
                                } else {
                                    sc.ctr_e0f0[im] = std::fma(bra_w[bi], val, sc.ctr_e0f0[im]);
                                }
                            }
                        }
                    } else {
                        for (int k = 0; k < ne_nf; ++k) sc.scalar_e0f0[k] = v_hsum(sc.acc_e0f0[k]);
                        for (int k = ne_nf; k < ctr_stride; ++k) sc.scalar_e0f0[k] = 0.0;
                        for (int bi = 0; bi < n_bra_act; ++bi) {
                            const int im = bra_im[bi];
                            double* dst = sc.ctr_e0f0.data() + size_t(im) * ctr_stride;
                            if (row_nz_mask[im] == 0) {
                                row_nz_mask[im] = 1u;
                                vec_scale_pd(dst, sc.scalar_e0f0.data(), bra_w[bi], ctr_stride);
                            } else {
                                vec_axpy_pd(dst, sc.scalar_e0f0.data(), bra_w[bi], ctr_stride);
                            }
                        }
                    }
                    continue;
                }

                // nn > 1: decide between vectorized pb sweep vs cross-pa qW batching
                const bool use_vec_pb = (n_bra_act >= 2)
                                        ? (pb_end >= 2)
                                        : (pb_end >= (kSimdW / 2) || (pb_end >= 2 && na_p == 1));
                if (!use_vec_pb) {
                    for (int pb = 0; pb < pb_end; ++pb) {
                        qW_buf[qW_cnt++] = {uint16_t(pa), uint16_t(pb)};
                        if (qW_cnt == kSimdW) flush_gen_qW();
                    }
                    continue;
                }

                // Dedicated (ss|ss) (ne_nf == 1): transposed ket weights for small nn <= 8 keep
                // primitives in SIMD lanes across the entire ket sweep (single v_hsum at end).
                if (ne_nf == 1 && nn <= 8) {
                    if (!right_rw_T) right_rw_T = get_right_rw_T(g_ket, nb_p, nn);
                    const Vec vp = v_set1(opt.flat_p[pi]);
                    const Vec vpx = v_set1(opt.flat_px[pi]);
                    const Vec vpy = v_set1(opt.flat_py[pi]);
                    const Vec vpz = v_set1(opt.flat_pz[pi]);
                    const Vec vgp = v_set1(opt.flat_g_over_p[pi]);

                    Vec acc_jm[8];
                    for (int jm = 0; jm < nn; ++jm) acc_jm[jm] = v_zero();
                    for (int pb0 = 0; pb0 < pb_end; pb0 += kSimdW) {
                        const int cnt = std::min(kSimdW, pb_end - pb0);
                        const Vec vq = v_loadu(kp_base + pb0);
                        const Vec vqx = v_loadu(kpx_base + pb0);
                        const Vec vqy = v_loadu(kpy_base + pb0);
                        const Vec vqz = v_loadu(kpz_base + pb0);
                        const Vec raw_g = load_masked_g(kg_base + pb0, vgp, cnt);
                        const Vec inv_sqrt = v_rsqrt(v_add(vp, vq));
                        PrimLaneBatch in;
                        in.p = vp; in.q = vq;
                        in.inv_pq = v_mul(inv_sqrt, inv_sqrt);
                        in.pq_x = v_sub(vpx, vqx); in.pq_y = v_sub(vpy, vqy); in.pq_z = v_sub(vpz, vqz);
                        in.pref = v_mul(raw_g, inv_sqrt);
                        Vec eri_v;
                        init_fn(in, &eri_v);
                        for (int jm = 0; jm < nn; ++jm) {
                            acc_jm[jm] = v_fmadd(eri_v, v_loadu(right_rw_T + size_t(jm) * nb_p_padW + pb0), acc_jm[jm]);
                        }
                    }
                    alignas(64) double stage1[8];
                    uint32_t s_mask = 0;
                    for (int jm = 0; jm < nn; ++jm) {
                        stage1[jm] = v_hsum(acc_jm[jm]);
                        if (stage1[jm] != 0.0) s_mask |= (1u << jm);
                    }
                    if (s_mask != 0) {
                        for (int bi = 0; bi < n_bra_act; ++bi) {
                            const int im = bra_im[bi];
                            const int jbound = same_grp ? (im + 1) : nn;
                            const uint32_t jb_mask = (1u << jbound) - 1u;
                            uint32_t m_ket = s_mask & jb_mask;
                            if (!m_ket) continue;
                            const uint32_t prev = row_nz_mask[im];
                            row_nz_mask[im] = prev | m_ket;
                            double* dst_row = sc.ctr_e0f0.data() + size_t(im * nn);
                            const double wi = bra_w[bi];
                            while (m_ket) {
                                const int jm = __builtin_ctz(m_ket);
                                const uint32_t bit = m_ket & -m_ket;
                                m_ket ^= bit;
                                if ((prev & bit) == 0) dst_row[jm] = wi * stage1[jm];
                                else dst_row[jm] = std::fma(wi, stage1[jm], dst_row[jm]);
                            }
                        }
                    }
                    continue;
                }

                const Vec vp = v_set1(opt.flat_p[pi]);
                const Vec vh2p = v_set1(opt.flat_h2p[pi]);
                const Vec vpx = v_set1(opt.flat_px[pi]);
                const Vec vpy = v_set1(opt.flat_py[pi]);
                const Vec vpz = v_set1(opt.flat_pz[pi]);
                const Vec vgp = v_set1(opt.flat_g_over_p[pi]);
                const Vec vpax = v_set1(opt.flat_px[pi] - cA[0]);
                const Vec vpay = v_set1(opt.flat_py[pi] - cA[1]);
                const Vec vpaz = v_set1(opt.flat_pz[pi] - cA[2]);

                // Dedicated (ss|ss) (ne_nf == 1, nn > 8) W-wide broadcast register FMA fast path
                if (ne_nf == 1) {
                    if (!right_rw) right_rw = get_right_rw(g_ket, nb_p, nn, nn_pad4);
                    alignas(64) double stage1[32] = {0.0};
                    for (int pb0 = 0; pb0 < pb_end; pb0 += kSimdW) {
                        const int cnt = std::min(kSimdW, pb_end - pb0);
                        const Vec vq = v_loadu(kp_base + pb0);
                        const Vec vqx = v_loadu(kpx_base + pb0);
                        const Vec vqy = v_loadu(kpy_base + pb0);
                        const Vec vqz = v_loadu(kpz_base + pb0);
                        const Vec raw_g = load_masked_g(kg_base + pb0, vgp, cnt);
                        const Vec inv_sqrt = v_rsqrt(v_add(vp, vq));
                        PrimLaneBatch in;
                        in.p = vp; in.q = vq;
                        in.inv_pq = v_mul(inv_sqrt, inv_sqrt);
                        in.pq_x = v_sub(vpx, vqx); in.pq_y = v_sub(vpy, vqy); in.pq_z = v_sub(vpz, vqz);
                        in.pref = v_mul(raw_g, inv_sqrt);
                        ev_fn(in, sc.lane_arena.data(), lstr);

                        if (cnt == kSimdW) {
#if JK_SIMD_WIDTH == 8
                            const __m256d vv0 = _mm256_set1_pd(sc.lane_arena[0 * lstr]);
                            const __m256d vv1 = _mm256_set1_pd(sc.lane_arena[1 * lstr]);
                            const __m256d vv2 = _mm256_set1_pd(sc.lane_arena[2 * lstr]);
                            const __m256d vv3 = _mm256_set1_pd(sc.lane_arena[3 * lstr]);
                            const __m256d vv4 = _mm256_set1_pd(sc.lane_arena[4 * lstr]);
                            const __m256d vv5 = _mm256_set1_pd(sc.lane_arena[5 * lstr]);
                            const __m256d vv6 = _mm256_set1_pd(sc.lane_arena[6 * lstr]);
                            const __m256d vv7 = _mm256_set1_pd(sc.lane_arena[7 * lstr]);
                            const double* rw0 = right_rw + size_t(pb0 + 0) * nn_pad4;
                            const double* rw1 = right_rw + size_t(pb0 + 1) * nn_pad4;
                            const double* rw2 = right_rw + size_t(pb0 + 2) * nn_pad4;
                            const double* rw3 = right_rw + size_t(pb0 + 3) * nn_pad4;
                            const double* rw4 = right_rw + size_t(pb0 + 4) * nn_pad4;
                            const double* rw5 = right_rw + size_t(pb0 + 5) * nn_pad4;
                            const double* rw6 = right_rw + size_t(pb0 + 6) * nn_pad4;
                            const double* rw7 = right_rw + size_t(pb0 + 7) * nn_pad4;
                            for (int jm = 0; jm < nn_pad4; jm += 4) {
                                __m256d acc = _mm256_load_pd(stage1 + jm);
                                acc = _mm256_fmadd_pd(vv0, _mm256_loadu_pd(rw0 + jm), acc);
                                acc = _mm256_fmadd_pd(vv1, _mm256_loadu_pd(rw1 + jm), acc);
                                acc = _mm256_fmadd_pd(vv2, _mm256_loadu_pd(rw2 + jm), acc);
                                acc = _mm256_fmadd_pd(vv3, _mm256_loadu_pd(rw3 + jm), acc);
                                acc = _mm256_fmadd_pd(vv4, _mm256_loadu_pd(rw4 + jm), acc);
                                acc = _mm256_fmadd_pd(vv5, _mm256_loadu_pd(rw5 + jm), acc);
                                acc = _mm256_fmadd_pd(vv6, _mm256_loadu_pd(rw6 + jm), acc);
                                acc = _mm256_fmadd_pd(vv7, _mm256_loadu_pd(rw7 + jm), acc);
                                _mm256_store_pd(stage1 + jm, acc);
                            }
#else
                            const __m256d vv0 = _mm256_set1_pd(sc.lane_arena[0 * lstr]);
                            const __m256d vv1 = _mm256_set1_pd(sc.lane_arena[1 * lstr]);
                            const __m256d vv2 = _mm256_set1_pd(sc.lane_arena[2 * lstr]);
                            const __m256d vv3 = _mm256_set1_pd(sc.lane_arena[3 * lstr]);
                            const double* rw0 = right_rw + size_t(pb0 + 0) * nn_pad4;
                            const double* rw1 = right_rw + size_t(pb0 + 1) * nn_pad4;
                            const double* rw2 = right_rw + size_t(pb0 + 2) * nn_pad4;
                            const double* rw3 = right_rw + size_t(pb0 + 3) * nn_pad4;
                            for (int jm = 0; jm < nn_pad4; jm += 4) {
                                __m256d acc = _mm256_load_pd(stage1 + jm);
                                acc = _mm256_fmadd_pd(vv0, _mm256_loadu_pd(rw0 + jm), acc);
                                acc = _mm256_fmadd_pd(vv1, _mm256_loadu_pd(rw1 + jm), acc);
                                acc = _mm256_fmadd_pd(vv2, _mm256_loadu_pd(rw2 + jm), acc);
                                acc = _mm256_fmadd_pd(vv3, _mm256_loadu_pd(rw3 + jm), acc);
                                _mm256_store_pd(stage1 + jm, acc);
                            }
#endif
                        } else {
                            for (int l = 0; l < cnt; ++l) {
                                const double v = sc.lane_arena[size_t(l) * lstr];
                                const double* rw = right_rw + size_t(pb0 + l) * nn_pad4;
                                for (int jm = 0; jm < nn; ++jm) stage1[jm] += rw[jm] * v;
                            }
                        }
                    }
                    uint32_t s_mask = 0;
                    for (int jm = 0; jm < nn; ++jm) {
                        if (stage1[jm] != 0.0) s_mask |= (1u << jm);
                    }
                    if (s_mask != 0) {
                        for (int bi = 0; bi < n_bra_act; ++bi) {
                            const int im = bra_im[bi];
                            const int jbound = same_grp ? (im + 1) : nn;
                            const uint32_t jb_mask = (jbound >= 32) ? ~0u : ((1u << jbound) - 1u);
                            uint32_t m_ket = s_mask & jb_mask;
                            if (!m_ket) continue;
                            const uint32_t prev = row_nz_mask[im];
                            row_nz_mask[im] = prev | m_ket;
                            double* dst_row = sc.ctr_e0f0.data() + size_t(im * nn);
                            const double wi = bra_w[bi];
                            while (m_ket) {
                                const int jm = __builtin_ctz(m_ket);
                                const uint32_t bit = m_ket & -m_ket;
                                m_ket ^= bit;
                                if ((prev & bit) == 0) dst_row[jm] = wi * stage1[jm];
                                else dst_row[jm] = std::fma(wi, stage1[jm], dst_row[jm]);
                            }
                        }
                    }
                    continue;
                }

                // ne_nf > 1, nn > 1:
                //   n_bra_act == 1 -> contract directly into ctr_e0f0[im, jm] (skip stage_buf + scatter)
                //   n_bra_act >= 2 -> contract into L1d stage_buf, then scatter jm-outer to ctr_e0f0
                const bool direct_ctr = (n_bra_act == 1);
                uint32_t stage_mask = 0;
                double* base_dst;
                uint32_t* mask_ptr;
                int jbound;
                double w_scale;
                if (direct_ctr) {
                    const int im0 = bra_im[0];
                    base_dst = sc.ctr_e0f0.data() + size_t(im0 * nn) * ctr_stride;
                    mask_ptr = &row_nz_mask[im0];
                    jbound = same_grp ? (im0 + 1) : nn;
                    w_scale = bra_w[0];
                } else {
                    if (sc.stage_buf.size() < need_stage) sc.stage_buf.resize(need_stage);
                    base_dst = sc.stage_buf.data();
                    mask_ptr = &stage_mask;
                    if (same_grp) {
                        int max_im = 0;
                        for (int bi = 0; bi < n_bra_act; ++bi) {
                            if (bra_im[bi] > max_im) max_im = bra_im[bi];
                        }
                        jbound = max_im + 1;
                    } else {
                        jbound = nn;
                    }
                    w_scale = 1.0;
                }

                if (ne_nf == 3 && jbound <= (kSimdW == 8 ? 4 : 3)) {
                    if (!right_rw_T) right_rw_T = get_right_rw_T(g_ket, nb_p, nn);
                    Vec acc_jm[4][3];
                    for (int jm = 0; jm < jbound; ++jm) {
                        acc_jm[jm][0] = v_zero();
                        acc_jm[jm][1] = v_zero();
                        acc_jm[jm][2] = v_zero();
                    }
                    for (int pb0 = 0; pb0 < pb_end; pb0 += kSimdW) {
                        const int cnt = std::min(kSimdW, pb_end - pb0);
                        const Vec vq = v_loadu(kp_base + pb0);
                        const Vec vqx = v_loadu(kpx_base + pb0);
                        const Vec vqy = v_loadu(kpy_base + pb0);
                        const Vec vqz = v_loadu(kpz_base + pb0);
                        const Vec raw_g = load_masked_g(kg_base + pb0, vgp, cnt);
                        const Vec inv_sqrt = v_rsqrt(v_add(vp, vq));
                        PrimLaneBatch in;
                        in.p = vp; in.q = vq;
                        in.inv_pq = v_mul(inv_sqrt, inv_sqrt);
                        in.h2p = vh2p;
                        if (need_h2q) in.h2q = v_loadu(kh2p_base + pb0);
                        in.pa_x = vpax; in.pa_y = vpay; in.pa_z = vpaz;
                        in.qc_x = v_sub(vqx, vCx); in.qc_y = v_sub(vqy, vCy); in.qc_z = v_sub(vqz, vCz);
                        in.pq_x = v_sub(vpx, vqx); in.pq_y = v_sub(vpy, vqy); in.pq_z = v_sub(vpz, vqz);
                        in.pref = v_mul(raw_g, inv_sqrt);
                        Vec eri_v[3];
                        init_fn(in, eri_v);
                        for (int jm = 0; jm < jbound; ++jm) {
                            const Vec wv = v_loadu(right_rw_T + size_t(jm) * nb_p_padW + pb0);
                            acc_jm[jm][0] = v_fmadd(eri_v[0], wv, acc_jm[jm][0]);
                            acc_jm[jm][1] = v_fmadd(eri_v[1], wv, acc_jm[jm][1]);
                            acc_jm[jm][2] = v_fmadd(eri_v[2], wv, acc_jm[jm][2]);
                        }
                    }
                    for (int jm = 0; jm < jbound; ++jm) {
                        const double s0 = v_hsum(acc_jm[jm][0]);
                        const double s1 = v_hsum(acc_jm[jm][1]);
                        const double s2 = v_hsum(acc_jm[jm][2]);
                        if (s0 == 0.0 && s1 == 0.0 && s2 == 0.0) continue;
                        double* st = base_dst + size_t(jm) * ctr_stride;
                        const uint32_t bit = (1u << jm);
                        if ((*mask_ptr & bit) == 0) {
                            *mask_ptr |= bit;
                            st[0] = w_scale * s0;
                            st[1] = w_scale * s1;
                            st[2] = w_scale * s2;
                            st[3] = 0.0;
                        } else {
                            st[0] = std::fma(w_scale, s0, st[0]);
                            st[1] = std::fma(w_scale, s1, st[1]);
                            st[2] = std::fma(w_scale, s2, st[2]);
                        }
                    }
                } else {
                    if (!right_rw) right_rw = get_right_rw(g_ket, nb_p, nn, nn_pad4);
                    for (int pb0 = 0; pb0 < pb_end; pb0 += kSimdW) {
                    const int cnt = std::min(kSimdW, pb_end - pb0);
                    const Vec vq = v_loadu(kp_base + pb0);
                    const Vec vqx = v_loadu(kpx_base + pb0);
                    const Vec vqy = v_loadu(kpy_base + pb0);
                    const Vec vqz = v_loadu(kpz_base + pb0);
                    const Vec raw_g = load_masked_g(kg_base + pb0, vgp, cnt);
                    const Vec inv_sqrt = v_rsqrt(v_add(vp, vq));
                    PrimLaneBatch in;
                    in.p = vp; in.q = vq;
                    in.inv_pq = v_mul(inv_sqrt, inv_sqrt);
                    in.h2p = vh2p;
                    if (need_h2q) in.h2q = v_loadu(kh2p_base + pb0);
                    in.pa_x = vpax; in.pa_y = vpay; in.pa_z = vpaz;
                    in.qc_x = v_sub(vqx, vCx); in.qc_y = v_sub(vqy, vCy); in.qc_z = v_sub(vqz, vCz);
                    in.pq_x = v_sub(vpx, vqx); in.pq_y = v_sub(vpy, vqy); in.pq_z = v_sub(vpz, vqz);
                    in.pref = v_mul(raw_g, inv_sqrt);
                    ev_fn(in, sc.lane_arena.data(), lstr);

                    int l = 0;
#if JK_SIMD_WIDTH == 8
                    if (cnt == 8) {
                        const double* rw0 = right_rw + size_t(pb0 + 0) * nn_pad4;
                        const double* rw1 = right_rw + size_t(pb0 + 1) * nn_pad4;
                        const double* rw2 = right_rw + size_t(pb0 + 2) * nn_pad4;
                        const double* rw3 = right_rw + size_t(pb0 + 3) * nn_pad4;
                        const double* rw4 = right_rw + size_t(pb0 + 4) * nn_pad4;
                        const double* rw5 = right_rw + size_t(pb0 + 5) * nn_pad4;
                        const double* rw6 = right_rw + size_t(pb0 + 6) * nn_pad4;
                        const double* rw7 = right_rw + size_t(pb0 + 7) * nn_pad4;
                        const double* l0 = sc.lane_arena.data() + 0 * lstr;
                        const double* l1 = sc.lane_arena.data() + 1 * lstr;
                        const double* l2 = sc.lane_arena.data() + 2 * lstr;
                        const double* l3 = sc.lane_arena.data() + 3 * lstr;
                        const double* l4 = sc.lane_arena.data() + 4 * lstr;
                        const double* l5 = sc.lane_arena.data() + 5 * lstr;
                        const double* l6 = sc.lane_arena.data() + 6 * lstr;
                        const double* l7 = sc.lane_arena.data() + 7 * lstr;
                        if (ctr_stride > 128 && jbound >= 2) {
                            int act_jm[32];
                            double aw[32][8];
                            int n_act = 0;
                            const uint32_t old_mask = *mask_ptr;
                            uint32_t new_bits = 0;
                            for (int jm = 0; jm < jbound; ++jm) {
                                const double w0 = rw0[jm], w1 = rw1[jm], w2 = rw2[jm], w3 = rw3[jm];
                                const double w4 = rw4[jm], w5 = rw5[jm], w6 = rw6[jm], w7 = rw7[jm];
                                if (w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 &&
                                    w4 == 0.0 && w5 == 0.0 && w6 == 0.0 && w7 == 0.0) continue;
                                act_jm[n_act] = jm;
                                aw[n_act][0] = w0 * w_scale; aw[n_act][1] = w1 * w_scale;
                                aw[n_act][2] = w2 * w_scale; aw[n_act][3] = w3 * w_scale;
                                aw[n_act][4] = w4 * w_scale; aw[n_act][5] = w5 * w_scale;
                                aw[n_act][6] = w6 * w_scale; aw[n_act][7] = w7 * w_scale;
                                new_bits |= (1u << jm);
                                ++n_act;
                            }
                            *mask_ptr = old_mask | new_bits;
                            for (int k0 = 0; k0 < ctr_stride; k0 += 128) {
                                const int klen = std::min(128, ctr_stride - k0);
                                for (int a = 0; a < n_act; ++a) {
                                    const int jm = act_jm[a];
                                    double* st = base_dst + size_t(jm) * ctr_stride + k0;
                                    if ((old_mask & (1u << jm)) == 0) {
                                        vec_fma8_pd<true>(st, l0 + k0, l1 + k0, l2 + k0, l3 + k0,
                                                          l4 + k0, l5 + k0, l6 + k0, l7 + k0,
                                                          aw[a][0], aw[a][1], aw[a][2], aw[a][3],
                                                          aw[a][4], aw[a][5], aw[a][6], aw[a][7], klen);
                                    } else {
                                        vec_fma8_pd<false>(st, l0 + k0, l1 + k0, l2 + k0, l3 + k0,
                                                           l4 + k0, l5 + k0, l6 + k0, l7 + k0,
                                                           aw[a][0], aw[a][1], aw[a][2], aw[a][3],
                                                           aw[a][4], aw[a][5], aw[a][6], aw[a][7], klen);
                                    }
                                }
                            }
                        } else {
                            for (int jm = 0; jm < jbound; ++jm) {
                                const double w0 = rw0[jm], w1 = rw1[jm], w2 = rw2[jm], w3 = rw3[jm];
                                const double w4 = rw4[jm], w5 = rw5[jm], w6 = rw6[jm], w7 = rw7[jm];
                                if (w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 &&
                                    w4 == 0.0 && w5 == 0.0 && w6 == 0.0 && w7 == 0.0) continue;
                                double* st = base_dst + size_t(jm) * ctr_stride;
                                const uint32_t bit = (1u << jm);
                                if ((*mask_ptr & bit) == 0) {
                                    *mask_ptr |= bit;
                                    vec_fma8_pd<true>(st, l0, l1, l2, l3, l4, l5, l6, l7,
                                                      w0 * w_scale, w1 * w_scale, w2 * w_scale, w3 * w_scale,
                                                      w4 * w_scale, w5 * w_scale, w6 * w_scale, w7 * w_scale, ctr_stride);
                                } else {
                                    vec_fma8_pd<false>(st, l0, l1, l2, l3, l4, l5, l6, l7,
                                                       w0 * w_scale, w1 * w_scale, w2 * w_scale, w3 * w_scale,
                                                       w4 * w_scale, w5 * w_scale, w6 * w_scale, w7 * w_scale, ctr_stride);
                                }
                            }
                        }
                        l = 8;
                    }
#endif
                    for (; l + 4 <= cnt; l += 4) {
                        const double* rw0 = right_rw + size_t(pb0 + l + 0) * nn_pad4;
                        const double* rw1 = right_rw + size_t(pb0 + l + 1) * nn_pad4;
                        const double* rw2 = right_rw + size_t(pb0 + l + 2) * nn_pad4;
                        const double* rw3 = right_rw + size_t(pb0 + l + 3) * nn_pad4;
                        const double* l0 = sc.lane_arena.data() + size_t(l + 0) * lstr;
                        const double* l1 = sc.lane_arena.data() + size_t(l + 1) * lstr;
                        const double* l2 = sc.lane_arena.data() + size_t(l + 2) * lstr;
                        const double* l3 = sc.lane_arena.data() + size_t(l + 3) * lstr;
                        if (ctr_stride > 128 && jbound >= 2) {
                            int act_jm[32];
                            double aw[32][4];
                            int n_act = 0;
                            const uint32_t old_mask = *mask_ptr;
                            uint32_t new_bits = 0;
                            for (int jm = 0; jm < jbound; ++jm) {
                                const double w0 = rw0[jm], w1 = rw1[jm], w2 = rw2[jm], w3 = rw3[jm];
                                if (w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0) continue;
                                act_jm[n_act] = jm;
                                aw[n_act][0] = w0 * w_scale; aw[n_act][1] = w1 * w_scale;
                                aw[n_act][2] = w2 * w_scale; aw[n_act][3] = w3 * w_scale;
                                new_bits |= (1u << jm);
                                ++n_act;
                            }
                            *mask_ptr = old_mask | new_bits;
                            for (int k0 = 0; k0 < ctr_stride; k0 += 128) {
                                const int klen = std::min(128, ctr_stride - k0);
                                for (int a = 0; a < n_act; ++a) {
                                    const int jm = act_jm[a];
                                    double* st = base_dst + size_t(jm) * ctr_stride + k0;
                                    if ((old_mask & (1u << jm)) == 0) {
                                        vec_fma4_pd<true>(st, l0 + k0, l1 + k0, l2 + k0, l3 + k0,
                                                          aw[a][0], aw[a][1], aw[a][2], aw[a][3], klen);
                                    } else {
                                        vec_fma4_pd<false>(st, l0 + k0, l1 + k0, l2 + k0, l3 + k0,
                                                           aw[a][0], aw[a][1], aw[a][2], aw[a][3], klen);
                                    }
                                }
                            }
                        } else {
                            for (int jm = 0; jm < jbound; ++jm) {
                                const double w0 = rw0[jm], w1 = rw1[jm], w2 = rw2[jm], w3 = rw3[jm];
                                if (w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0) continue;
                                double* st = base_dst + size_t(jm) * ctr_stride;
                                const uint32_t bit = (1u << jm);
                                if ((*mask_ptr & bit) == 0) {
                                    *mask_ptr |= bit;
                                    vec_fma4_pd<true>(st, l0, l1, l2, l3,
                                                      w0 * w_scale, w1 * w_scale, w2 * w_scale, w3 * w_scale, ctr_stride);
                                } else {
                                    vec_fma4_pd<false>(st, l0, l1, l2, l3,
                                                       w0 * w_scale, w1 * w_scale, w2 * w_scale, w3 * w_scale, ctr_stride);
                                }
                            }
                        }
                    }
                    for (; l < cnt; ++l) {
                        const double* rw = right_rw + size_t(pb0 + l) * nn_pad4;
                        const double* prim = sc.lane_arena.data() + size_t(l) * lstr;
                        for (int jm = 0; jm < jbound; ++jm) {
                            const double wj = rw[jm];
                            if (wj == 0.0) continue;
                            double* st = base_dst + size_t(jm) * ctr_stride;
                            const uint32_t bit = (1u << jm);
                            if ((*mask_ptr & bit) == 0) {
                                *mask_ptr |= bit;
                                vec_scale_pd(st, prim, wj * w_scale, ctr_stride);
                            } else {
                                vec_axpy_pd(st, prim, wj * w_scale, ctr_stride);
                            }
                        }
                    }
                }
                }

                if (!direct_ctr && stage_mask != 0) {
                    uint32_t m_ket = stage_mask;
                    while (m_ket) {
                        const int jm = __builtin_ctz(m_ket);
                        const uint32_t bit = m_ket & -m_ket;
                        m_ket ^= bit;
                        const double* src = sc.stage_buf.data() + size_t(jm) * ctr_stride;
                        for (int bi = 0; bi < n_bra_act; ++bi) {
                            const int im = bra_im[bi];
                            if (same_grp && jm > im) continue;
                            double* dst = sc.ctr_e0f0.data() + size_t(im * nn + jm) * ctr_stride;
                            if ((row_nz_mask[im] & bit) == 0) {
                                row_nz_mask[im] |= bit;
                                vec_scale_pd(dst, src, bra_w[bi], ctr_stride);
                            } else {
                                vec_axpy_pd(dst, src, bra_w[bi], ctr_stride);
                            }
                        }
                    }
                }
            }

            if (qW_cnt > 0) flush_gen_qW();
            if (!any_eval) return;

            // Contract nonzero (im, jm) blocks (§9.3)
            const uint32_t moff_b = opt.group_mem_off[g_bra];
            const uint32_t moff_k = opt.group_mem_off[g_ket];
            for (int im = 0; im < nm; ++im) {
                uint32_t nz = row_nz_mask[im];
                if (nz == 0) continue;
                const int si = opt.group_mem_si[moff_b + im];
                const int sj = opt.group_mem_sj[moff_b + im];
                while (nz) {
                    const int jm = __builtin_ctz(nz);
                    nz &= (nz - 1);
                    const int sk = opt.group_mem_si[moff_k + jm];
                    const int sl = opt.group_mem_sj[moff_k + jm];
                    const bool diag_abcd = (same_grp && im == jm);
                    finish_e0f0_quartet(cid, sc.ctr_e0f0.data() + size_t(im * nn + jm) * ctr_stride,
                                        AB, CD, si, sj, sk, sl, diag_abcd);
                }
            }
        };

        auto eval_sp_pair = [&](const jk::SpSibling& sib, int jg, double df_s, double df_p) {
            const auto& ghj = opt.groups_hot[jg];
            const int na_p = (int)sib.sp_nprim, nb_p = (int)ghj.nprim;
            if (na_p == 0 || nb_p == 0) return;

            const int lk = (ghj.flags >> 12) & 0xF, ll = (ghj.flags >> 8) & 0xF;
            const bool sw_cd = (lk < ll);
            const int lc = sw_cd ? ll : lk, ld = sw_cd ? lk : ll;
            const int c_k = sw_cd ? ghj.sj : ghj.si;
            const int d_k = sw_cd ? ghj.si : ghj.sj;
            const double* cC = sw_cd ? &opt.group_coord_b[jg * 3] : &opt.group_coord_a[jg * 3];
            const double* cD = sw_cd ? &opt.group_coord_a[jg * 3] : &opt.group_coord_b[jg * 3];

            const int lx = sib.sp_type;
            const int ket_type = (lc == 0 && ld == 0) ? 0 : ((ld == 0) ? 1 : 2);
            const int sp_cls = lx * 3 + ket_type;

            const int a_s = (lx == 0) ? sib.sh_s : sib.sh_x;
            const int b_s = (lx == 0) ? sib.sh_x : sib.sh_s;
            const int a_p = (lx == 0) ? sib.sh_p : sib.sh_x;
            const int b_p = (lx == 0) ? sib.sh_x : sib.sh_p;
            const double* cA = opt.shells[a_s].coord;
            const double* cB = opt.shells[b_s].coord;
            const double AB[3] = {cA[0] - cB[0], cA[1] - cB[1], cA[2] - cB[2]};
            const double CD[3] = {cC[0] - cD[0], cC[1] - cD[1], cC[2] - cD[2]};

            const double* lp = opt.sp_p.data() + sib.sp_prim_off;
            const double* lh2p = opt.sp_h2p.data() + sib.sp_prim_off;
            const double* lpx = opt.sp_px.data() + sib.sp_prim_off;
            const double* lpy = opt.sp_py.data() + sib.sp_prim_off;
            const double* lpz = opt.sp_pz.data() + sib.sp_prim_off;
            const double* lgs = opt.sp_gs.data() + sib.sp_prim_off;
            const double* lgp = opt.sp_gp.data() + sib.sp_prim_off;
            const double* lbs = opt.sp_bs.data() + sib.sp_prim_off;
            const double* lbp = opt.sp_bp.data() + sib.sp_prim_off;
            const double* lsufs = opt.sp_sufs.data() + sib.sp_suf_off;
            const double* lsufp = opt.sp_sufp.data() + sib.sp_suf_off;

            const double* rp = opt.flat_p.data() + ghj.prim_off;
            const double* rh2p = opt.flat_h2p.data() + ghj.prim_off;
            const double* rpx = opt.flat_px.data() + ghj.prim_off;
            const double* rpy = opt.flat_py.data() + ghj.prim_off;
            const double* rpz = opt.flat_pz.data() + ghj.prim_off;
            const double* rg = opt.flat_g_over_p.data() + ghj.prim_off;
            const double* rsuf = opt.flat_suf_bounds.data() + ghj.suf_off;

            if (na_p == 1 && nb_p == 1) {
                auto& b = sc.sp1[sp_cls];
                auto& it = b.items[b.count++];
                it.p = lp[0]; it.q = rp[0];
                it.h2p = lh2p[0]; it.h2q = rh2p[0];
                it.pa[0] = lpx[0] - cA[0]; it.pa[1] = lpy[0] - cA[1]; it.pa[2] = lpz[0] - cA[2];
                it.qc[0] = rpx[0] - cC[0]; it.qc[1] = rpy[0] - cC[1]; it.qc[2] = rpz[0] - cC[2];
                it.pq[0] = lpx[0] - rpx[0]; it.pq[1] = lpy[0] - rpy[0]; it.pq[2] = lpz[0] - rpz[0];
                it.ab[0] = AB[0]; it.ab[1] = AB[1]; it.ab[2] = AB[2];
                it.cd[0] = CD[0]; it.cd[1] = CD[1]; it.cd[2] = CD[2];
                it.raw_ps = lgs[0] * rg[0];
                it.raw_pp = lgp[0] * rg[0];
                it.a_s = a_s; it.b_s = b_s; it.a_p = a_p; it.b_p = b_p; it.c_k = c_k; it.d_k = d_k;
                if (b.count == kSimdW) flush_sp1(sp_cls);
                return;
            }

            static constexpr int kNs[6] = {1, 3, 9, 3, 9, 27};
            static constexpr int kNp[6] = {3, 9, 27, 9, 27, 81};
            const int ns_c = kNs[sp_cls], np_c = kNp[sp_cls];
            alignas(64) Vec acc_s[27], acc_p[81];
            bool acc_on = false;

            alignas(64) double p_a[kSimdW], q_a[kSimdW], h2p_a[kSimdW], h2q_a[kSimdW], ps_a[kSimdW], pp_a[kSimdW];
            alignas(64) double px_a[kSimdW], py_a[kSimdW], pz_a[kSimdW];
            alignas(64) double qx_a[kSimdW], qy_a[kSimdW], qz_a[kSimdW];
            int cnt = 0;
            const bool sp_need_h2 = (sp_cls >= 2);

            const double mb_s = (tol > 0.0 && df_s > 0.0) ? ((prim_quota / df_s) * (1.0 - 1e-7)) : -1.0;
            const double mb_p = (tol > 0.0 && df_p > 0.0) ? ((prim_quota / df_p) * (1.0 - 1e-7)) : -1.0;
            double skip_ms = 0.0, skip_mp = 0.0;
            bool done_s = false, done_p = false;
            int n_eval = 0;
            const Vec vAx = v_set1(cA[0]), vAy = v_set1(cA[1]), vAz = v_set1(cA[2]);
            const Vec vCx = v_set1(cC[0]), vCy = v_set1(cC[1]), vCz = v_set1(cC[2]);

            for (int pa = 0; pa < na_p; ++pa) {
                int pb_s = done_s ? 0 : nb_p;
                int pb_p = done_p ? 0 : nb_p;
                if (!done_s && mb_s >= 0.0) {
                    const double rem = (mb_s - skip_ms) * (1.0 - 1e-11);
                    if (rem >= 0.0 && lsufs[pa] * rsuf[0] <= rem) {
                        skip_ms += lsufs[pa] * rsuf[0];
                        done_s = true; pb_s = 0;
                    } else if (rem >= 0.0) {
                        const double ab_b = lbs[pa];
                        const double rcap = rem * opt.inv_int_inward[na_p - pa];
                        pb_s = trim_ket_prims_simd(rsuf, nb_p, ab_b, rcap);
                        if (pb_s < nb_p) skip_ms += ab_b * rsuf[pb_s];
                    }
                }
                if (!done_p && mb_p >= 0.0) {
                    const double rem = (mb_p - skip_mp) * (1.0 - 1e-11);
                    if (rem >= 0.0 && lsufp[pa] * rsuf[0] <= rem) {
                        skip_mp += lsufp[pa] * rsuf[0];
                        done_p = true; pb_p = 0;
                    } else if (rem >= 0.0) {
                        const double ab_b = lbp[pa];
                        const double rcap = rem * opt.inv_int_inward[na_p - pa];
                        pb_p = trim_ket_prims_simd(rsuf, nb_p, ab_b, rcap);
                        if (pb_p < nb_p) skip_mp += ab_b * rsuf[pb_p];
                    }
                }
                if (done_s && done_p) break;
                const int pb_max = std::max(pb_s, pb_p);
                n_eval += pb_max;
                if (pb_max == 0) continue;
                const double lp_v = lp[pa], lh2p_v = lh2p[pa];
                const double lpx_v = lpx[pa], lpy_v = lpy[pa], lpz_v = lpz[pa];
                const double lgs_v = lgs[pa], lgp_v = lgp[pa];
                int pb = 0;
                if (pb_max >= kSimdW) {
                    if (!acc_on) {
                        for (int i = 0; i < ns_c; ++i) acc_s[i] = v_zero();
                        for (int i = 0; i < np_c; ++i) acc_p[i] = v_zero();
                        acc_on = true;
                    }
                    const Vec vp = v_set1(lp_v);
                    const Vec vh2p = v_set1(lh2p_v);
                    const Vec vpx = v_set1(lpx_v);
                    const Vec vpy = v_set1(lpy_v);
                    const Vec vpz = v_set1(lpz_v);
                    const Vec vpax = v_set1(lpx_v - cA[0]);
                    const Vec vpay = v_set1(lpy_v - cA[1]);
                    const Vec vpaz = v_set1(lpz_v - cA[2]);
                    const Vec vgs = v_set1(lgs_v);
                    const Vec vgp = v_set1(lgp_v);
                    for (; pb + kSimdW <= pb_max; pb += kSimdW) {
                        const Vec vq = v_loadu(rp + pb);
                        const Vec vqx = v_loadu(rpx + pb);
                        const Vec vqy = v_loadu(rpy + pb);
                        const Vec vqz = v_loadu(rpz + pb);
                        const Vec vrg = v_loadu(rg + pb);
                        const int cs = std::min(kSimdW, std::max(0, pb_s - pb));
                        const int cp = std::min(kSimdW, std::max(0, pb_p - pb));
                        PrimLaneBatch in;
                        in.p = vp; in.q = vq;
                        if (sp_need_h2) { in.h2p = vh2p; in.h2q = v_loadu(rh2p + pb); }
                        in.pa_x = vpax; in.pa_y = vpay; in.pa_z = vpaz;
                        in.qc_x = v_sub(vqx, vCx); in.qc_y = v_sub(vqy, vCy); in.qc_z = v_sub(vqz, vCz);
                        in.pq_x = v_sub(vpx, vqx); in.pq_y = v_sub(vpy, vqy); in.pq_z = v_sub(vpz, vqz);
                        in.pref = (cs == kSimdW) ? v_mul(vgs, vrg)
                                                 : ((cs == 0) ? v_zero() : load_masked_g(rg + pb, vgs, cs));
                        const Vec pref_p = (cp == kSimdW) ? v_mul(vgp, vrg)
                                                          : ((cp == 0) ? v_zero() : load_masked_g(rg + pb, vgp, cp));
                        kSpAccumKernels[sp_cls](in, pref_p, acc_s, acc_p);
                        sc.sp_flushes++;
                    }
                }
                for (; pb < pb_max; ++pb) {
                    p_a[cnt] = lp_v; q_a[cnt] = rp[pb];
                    if (sp_need_h2) { h2p_a[cnt] = lh2p_v; h2q_a[cnt] = rh2p[pb]; }
                    px_a[cnt] = lpx_v; py_a[cnt] = lpy_v; pz_a[cnt] = lpz_v;
                    qx_a[cnt] = rpx[pb]; qy_a[cnt] = rpy[pb]; qz_a[cnt] = rpz[pb];
                    const double rg_v = rg[pb];
                    ps_a[cnt] = (pb < pb_s) ? (lgs_v * rg_v) : 0.0;
                    pp_a[cnt] = (pb < pb_p) ? (lgp_v * rg_v) : 0.0;
                    if (++cnt == kSimdW) {
                        if (!acc_on) {
                            for (int i = 0; i < ns_c; ++i) acc_s[i] = v_zero();
                            for (int i = 0; i < np_c; ++i) acc_p[i] = v_zero();
                            acc_on = true;
                        }
                        const Vec vpx = v_loadu(px_a), vpy = v_loadu(py_a), vpz = v_loadu(pz_a);
                        const Vec vqx = v_loadu(qx_a), vqy = v_loadu(qy_a), vqz = v_loadu(qz_a);
                        PrimLaneBatch in;
                        in.p = v_loadu(p_a); in.q = v_loadu(q_a);
                        if (sp_need_h2) { in.h2p = v_loadu(h2p_a); in.h2q = v_loadu(h2q_a); }
                        in.pa_x = v_sub(vpx, vAx); in.pa_y = v_sub(vpy, vAy); in.pa_z = v_sub(vpz, vAz);
                        in.qc_x = v_sub(vqx, vCx); in.qc_y = v_sub(vqy, vCy); in.qc_z = v_sub(vqz, vCz);
                        in.pq_x = v_sub(vpx, vqx); in.pq_y = v_sub(vpy, vqy); in.pq_z = v_sub(vpz, vqz);
                        in.pref = v_loadu(ps_a);
                        kSpAccumKernels[sp_cls](in, v_loadu(pp_a), acc_s, acc_p);
                        sc.sp_flushes++;
                        cnt = 0;
                    }
                }
            }
            if (n_eval == 0) return;
            if (!acc_on && cnt == 1) {
                auto& b = sc.sp1[sp_cls];
                auto& it = b.items[b.count++];
                it.p = p_a[0]; it.q = q_a[0];
                it.h2p = sp_need_h2 ? h2p_a[0] : 0.5;
                it.h2q = sp_need_h2 ? h2q_a[0] : 0.5;
                it.pa[0] = px_a[0] - cA[0]; it.pa[1] = py_a[0] - cA[1]; it.pa[2] = pz_a[0] - cA[2];
                it.qc[0] = qx_a[0] - cC[0]; it.qc[1] = qy_a[0] - cC[1]; it.qc[2] = qz_a[0] - cC[2];
                it.pq[0] = px_a[0] - qx_a[0]; it.pq[1] = py_a[0] - qy_a[0]; it.pq[2] = pz_a[0] - qz_a[0];
                it.ab[0] = AB[0]; it.ab[1] = AB[1]; it.ab[2] = AB[2];
                it.cd[0] = CD[0]; it.cd[1] = CD[1]; it.cd[2] = CD[2];
                it.raw_ps = ps_a[0]; it.raw_pp = pp_a[0];
                it.a_s = a_s; it.b_s = b_s; it.a_p = a_p; it.b_p = b_p; it.c_k = c_k; it.d_k = d_k;
                if (b.count == kSimdW) flush_sp1(sp_cls);
                return;
            }
            if (cnt > 0) {
                if (!acc_on) {
                    for (int i = 0; i < ns_c; ++i) acc_s[i] = v_zero();
                    for (int i = 0; i < np_c; ++i) acc_p[i] = v_zero();
                }
                for (int l = cnt; l < kSimdW; ++l) {
                    p_a[l] = p_a[0]; q_a[l] = q_a[0];
                    if (sp_need_h2) { h2p_a[l] = h2p_a[0]; h2q_a[l] = h2q_a[0]; }
                    px_a[l] = px_a[0]; py_a[l] = py_a[0]; pz_a[l] = pz_a[0];
                    qx_a[l] = qx_a[0]; qy_a[l] = qy_a[0]; qz_a[l] = qz_a[0];
                    ps_a[l] = 0.0; pp_a[l] = 0.0;
                }
                const Vec vpx = v_loadu(px_a), vpy = v_loadu(py_a), vpz = v_loadu(pz_a);
                const Vec vqx = v_loadu(qx_a), vqy = v_loadu(qy_a), vqz = v_loadu(qz_a);
                PrimLaneBatch in;
                in.p = v_loadu(p_a); in.q = v_loadu(q_a);
                if (sp_need_h2) { in.h2p = v_loadu(h2p_a); in.h2q = v_loadu(h2q_a); }
                in.pa_x = v_sub(vpx, vAx); in.pa_y = v_sub(vpy, vAy); in.pa_z = v_sub(vpz, vAz);
                in.qc_x = v_sub(vqx, vCx); in.qc_y = v_sub(vqy, vCy); in.qc_z = v_sub(vqz, vCz);
                in.pq_x = v_sub(vpx, vqx); in.pq_y = v_sub(vpy, vqy); in.pq_z = v_sub(vpz, vqz);
                in.pref = v_loadu(ps_a);
                kSpAccumKernels[sp_cls](in, v_loadu(pp_a), acc_s, acc_p);
                sc.sp_flushes++;
            }
            double es_sum[27], ep_sum[81];
            for (int i = 0; i < ns_c; ++i) es_sum[i] = v_hsum(acc_s[i]);
            for (int i = 0; i < np_c; ++i) ep_sum[i] = v_hsum(acc_p[i]);
            emit_sp_results(sp_cls, es_sum, ep_sum, AB, CD, a_s, b_s, a_p, b_p, c_k, d_k);
        };

        auto eval_single_pair = [&](int cid, int ig_eval, int jg_eval, double df_eval,
                                    SegBucketM* sbs_arr) {
            const auto& ge_i = opt.groups_hot[ig_eval];
            const auto& ge_j = opt.groups_hot[jg_eval];
            sc.surviving_quartets++;
            if (((ge_i.flags | ge_j.flags) & 2u) != 0) {
                sc.high_l_calls++;
                const double rem_m = (tol > 0.0 && df_eval > 0.0) ? ((prim_quota / df_eval) * (1.0 - 1e-7)) : 0.0;
                rys_eval_high_l(
                    opt, ig_eval, jg_eval, rem_m, sc.hl,
                    [&](const double* eri, int si, int sj, int sk, int sl,
                        int ni, int nj, int nk, int nl, bool dab, bool dcd, bool dabcd) {
                        contract_k_dispatch(-1, eri, si, sj, sk, sl, ni, nj, nk, nl, dab, dcd, dabcd);
                    },
                    [&](const double* strip_eri, int si, int sj, int sk, int sl,
                        int ni, int nj, int nk, int nl, int ab0, int n_ab, int ncd_pad,
                        bool dab, bool dcd, bool dabcd) {
                        const int oi = opt.shell_ao_off[si], oj = opt.shell_ao_off[sj];
                        const int ok = opt.shell_ao_off[sk], ol = opt.shell_ao_off[sl];
                        if (use_regime2) {
                            contract_k_strip_cart_tile_cached(
                                strip_eri, D_int.data(), *sc.tile_cache,
                                nao, n_dm, hermi, oi, oj, ok, ol,
                                ni, nj, nk, nl, ab0, n_ab, ncd_pad, dab, dcd, dabcd);
                        } else {
                            jk::contract_k_strip_cart(
                                strip_eri, D_int.data(), K_local,
                                nao, n_dm, hermi, oi, oj, ok, ol,
                                ni, nj, nk, nl, ab0, n_ab, ncd_pad, dab, dcd, dabcd);
                        }
                    });
            } else if (ge_i.nm == 1 && ge_j.nm == 1) {
                process_nm1_pair(cid, ig_eval, jg_eval, df_eval, sbs_arr);
            } else {
                process_gen_ctr_pair(cid, ig_eval, jg_eval, df_eval);
            }
        };

        // Main (cls_p, cls_q, p_tile) OpenMP loop with L1d-resident active-class m_exact buckets
        int cur_cid = -1;
        int cur_aux_cid = -1;
        auto switch_active_cls = [&](int cls_p, int cls_q) {
            const int cid = (cls_p <= 9) ? (cls_p * (cls_p + 1) / 2 + cls_q) : -1;
            const int aux_cid = (cls_p >= 1 && cls_p <= 2 && cls_q <= cls_p - 1)
                                ? ((cls_p - 1) * cls_p / 2 + cls_q) : -1;
            if (cid != cur_cid) {
                drain_class_buckets(cur_cid, sc.sbs);
                cur_cid = cid;
            }
            if (aux_cid != cur_aux_cid) {
                drain_class_buckets(cur_aux_cid, sc.sbs_aux);
                cur_aux_cid = aux_cid;
            }
        };

        auto run_dense_row = [&](int cls_p, int cls_q, int ig) {
            const int cid = cur_cid;
            const int aux_cid = cur_aux_cid;
            const int q_beg = opt.cls_off[cls_q];
            const int q_end_cls = opt.cls_off[cls_q + 1];
            const auto& sib = opt.sp_sib[ig];
            const auto& ghi = opt.groups_hot[ig];
            const double B_ig = ghi.shell_bound;
            const int nm = ghi.nm;

            if (opt.sp_fusion_enabled && sib.role == 1) {
                if (cls_q == cls_p) {
                    const double df = group_d_factor(ig, ig, nm, nm);
                    if (tol == 0.0 || B_ig * B_ig * df > group_quota) {
                        eval_single_pair(cid, ig, ig, df, sc.sbs);
                    }
                }
                return;
            }

            const int q_end = (cls_q == cls_p) ? (ig + 1) : q_end_cls;
            const bool is_sp_head = (opt.sp_fusion_enabled && sib.role == 2 && cls_q <= cls_p - 1);
            const int gs_sib = is_sp_head ? sib.g1 : -1;
            const double B_max_row = is_sp_head
                                     ? std::max(B_ig, opt.groups_hot[gs_sib].shell_bound)
                                     : B_ig;
            const double d_bra_ig = group_d_bra_cls(ig, cls_q);
            const double d_bra_row = is_sp_head
                                     ? std::max(d_bra_ig, group_d_bra_cls(gs_sib, cls_q))
                                     : d_bra_ig;

            if (tol > 0.0 && B_max_row * opt.cls_suf_max_b[q_beg] * d_bra_row <= group_quota) return;

            const int si_ig = ghi.si, sj_ig = ghi.sj;
            const double* d_row_i = (nm == 1) ? (d_frob_sym_ptr + size_t(si_ig) * ns) : nullptr;
            const double* d_row_j = (nm == 1) ? (d_frob_sym_ptr + size_t(sj_ig) * ns) : nullptr;
            const int si_gs = is_sp_head ? opt.groups_hot[gs_sib].si : 0;
            const int sj_gs = is_sp_head ? opt.groups_hot[gs_sib].sj : 0;
            const double* d_row_s0 = is_sp_head ? (d_frob_sym_ptr + size_t(si_gs) * ns) : nullptr;
            const double* d_row_s1 = is_sp_head ? (d_frob_sym_ptr + size_t(sj_gs) * ns) : nullptr;
            const double B_gs = is_sp_head ? opt.groups_hot[gs_sib].shell_bound : 0.0;

            for (int jg = q_beg; jg < q_end; ++jg) {
                if (is_sp_head && jg < gs_sib) {
                    if (tol > 0.0 && B_max_row * opt.cls_suf_max_b[jg] * d_bra_row <= group_quota) break;
                    const auto& ghj = opt.groups_hot[jg];
                    const int nn = ghj.nm;
                    if (nn == 1) {
                        const int sk = ghj.si, sl = ghj.sj;
                        const double mx_s = std::max(std::max(d_row_s1[sl], d_row_s0[sl]),
                                                     std::max(d_row_s1[sk], d_row_s0[sk]));
                        const bool diag_s = (si_gs == sk || sj_gs == sk || si_gs == sl || sj_gs == sl);
                        const double df_s = (diag_s ? 2.0 : 1.0) * mx_s * (1.0 + 1e-11);
                        const double mx_p = std::max(std::max(d_row_j[sl], d_row_i[sl]),
                                                     std::max(d_row_j[sk], d_row_i[sk]));
                        const bool diag_p = (si_ig == sk || sj_ig == sk || si_ig == sl || sj_ig == sl);
                        const double df_p = (diag_p ? 2.0 : 1.0) * mx_p * (1.0 + 1e-11);
                        const bool s_ok = (tol == 0.0) || (B_gs * ghj.shell_bound * df_s > group_quota);
                        const bool p_ok = (tol == 0.0) || (B_ig * ghj.shell_bound * df_p > group_quota);
                        if (s_ok && p_ok) {
                            sc.surviving_quartets += 2;
                            eval_sp_pair(sib, jg, df_s, df_p);
                        } else if (s_ok) {
                            eval_single_pair(aux_cid, gs_sib, jg, df_s, sc.sbs_aux);
                        } else if (p_ok) {
                            eval_single_pair(cid, ig, jg, df_p, sc.sbs);
                        }
                        continue;
                    }
                    const double df1 = group_d_factor(gs_sib, jg, 1, nn);
                    if (tol == 0.0 || B_gs * ghj.shell_bound * df1 > group_quota) {
                        eval_single_pair(aux_cid, gs_sib, jg, df1, sc.sbs_aux);
                    }
                    const double df2 = group_d_factor(ig, jg, nm, nn);
                    if (tol == 0.0 || B_ig * ghj.shell_bound * df2 > group_quota) {
                        eval_single_pair(cid, ig, jg, df2, sc.sbs);
                    }
                    continue;
                }

                if (tol > 0.0 && B_ig * opt.cls_suf_max_b[jg] * d_bra_ig <= group_quota) break;
                const auto& ghj = opt.groups_hot[jg];
                double d_factor;
                if (nm == 1 && ghj.nm == 1) {
                    const int sk = ghj.si, sl = ghj.sj;
                    const double mx = std::max(std::max(d_row_j[sl], d_row_i[sl]),
                                               std::max(d_row_j[sk], d_row_i[sk]));
                    const bool any_diag = (si_ig == sk || sj_ig == sk || si_ig == sl || sj_ig == sl);
                    d_factor = (any_diag && ig != jg ? 2.0 : 1.0) * mx * (1.0 + 1e-11);
                } else {
                    d_factor = group_d_factor(ig, jg, nm, ghj.nm);
                }
                if (tol > 0.0 && B_ig * ghj.shell_bound * d_factor <= group_quota) continue;
                eval_single_pair(cid, ig, jg, d_factor, sc.sbs);
            }
        };

        auto run_tile = [&](int t_idx) {
            const auto& tile = tiles[t_idx];
            const int cls_p = tile.cls_p;
            if (tile.cls_q >= 0) {
                switch_active_cls(cls_p, tile.cls_q);
                for (int ig = tile.p_beg; ig < tile.p_end; ++ig) {
                    run_dense_row(cls_p, tile.cls_q, ig);
                }
                return;
            }

            // Certified tile-buffered LinK: traverse dp_list x qp_list once per sparse bra ig,
            // bucket candidates by cls_q <= cls_p, then consume one cls_q at a time in L1d sbs[16].
            if ((int)sc.seen_jg.size() < n_groups) {
                sc.seen_jg.assign(n_groups, 0);
                sc.seen_stamp = 1;
            }
            for (int c = 0; c <= cls_p; ++c) sc.link_cands[c].clear();
            sc.dense_igs.clear();
            const int dp_dense_cut = ns / 2;

            for (int ig = tile.p_beg; ig < tile.p_end; ++ig) {
                const auto& sib = opt.sp_sib[ig];
                if (opt.sp_fusion_enabled && sib.role == 1) {
                    sc.dense_igs.push_back(ig); // handles diagonal (ig, ig) when cls_q == cls_p
                    continue;
                }
                const auto& ghi = opt.groups_hot[ig];
                const bool has_sp = (opt.sp_fusion_enabled && sib.role == 2);
                const double B_row = has_sp
                                     ? std::max(ghi.shell_bound, opt.groups_hot[sib.g1].shell_bound)
                                     : ghi.shell_bound;
                int32_t shells_u_buf[3];
                const int32_t* shells_u = shells_u_buf;
                int nu = 0;
                if (ghi.nm == 1) {
                    shells_u_buf[nu++] = ghi.si;
                    if (ghi.sj != ghi.si) shells_u_buf[nu++] = ghi.sj;
                    if (has_sp && sib.sh_s != ghi.si && sib.sh_s != ghi.sj) shells_u_buf[nu++] = sib.sh_s;
                } else {
                    const uint32_t s0 = opt.group_sh_off[ig], s1 = opt.group_sh_off[ig + 1];
                    shells_u = opt.group_sh_ids.data() + s0;
                    nu = int(s1 - s0);
                }

                int act_dp = 0;
                for (int iu = 0; iu < nu; ++iu) {
                    const int u = shells_u[iu];
                    const uint32_t d0 = dp_off[u], d1 = dp_off[u + 1];
                    for (uint32_t di = d0; di < d1; ++di) {
                        if (B_row * dp_list[di].dq_val <= group_quota) break;
                        ++act_dp;
                    }
                }
                if (act_dp > dp_dense_cut) {
                    sc.dense_igs.push_back(ig);
                    continue;
                }
                if (act_dp == 0) continue;

                if (++sc.seen_stamp == 0) {
                    std::fill(sc.seen_jg.begin(), sc.seen_jg.end(), 0);
                    sc.seen_stamp = 1;
                }
                const uint32_t st = sc.seen_stamp;
                for (int iu = 0; iu < nu; ++iu) {
                    const int u = shells_u[iu];
                    const uint32_t d0 = dp_off[u], d1 = dp_off[u + 1];
                    for (uint32_t di = d0; di < d1; ++di) {
                        const auto& dp = dp_list[di];
                        if (B_row * dp.dq_val <= group_quota) break;
                        const double b_ds = B_row * dp.d_scaled;
                        const uint32_t q0 = opt.qp_off[dp.sh_k], q1 = opt.qp_off[dp.sh_k + 1];
                        for (uint32_t qi = q0; qi < q1; ++qi) {
                            const auto& qp = opt.qp_list[qi];
                            if (b_ds * qp.Q <= group_quota) break;
                            const int cls_q = qp.cls;
                            const int jg = qp.group_id;
                            if (cls_q > cls_p || (cls_q == cls_p && jg > ig)) continue;
                            if (sc.seen_jg[jg] == st) continue;
                            sc.seen_jg[jg] = st;
                            sc.link_cands[cls_q].push_back({ig, jg});
                        }
                    }
                }
            }

            for (int cls_q = 0; cls_q <= cls_p; ++cls_q) {
                if (sc.link_cands[cls_q].empty() && sc.dense_igs.empty()) continue;
                switch_active_cls(cls_p, cls_q);
                const int cid = cur_cid;
                const int aux_cid = cur_aux_cid;
                for (const auto& cand : sc.link_cands[cls_q]) {
                    const int ig = cand.ig, jg = cand.jg;
                    const auto& ghi = opt.groups_hot[ig];
                    const auto& ghj = opt.groups_hot[jg];
                    const auto& sib = opt.sp_sib[ig];
                    const bool is_sp_head = (opt.sp_fusion_enabled && sib.role == 2 && cls_q <= cls_p - 1);
                    if (is_sp_head && jg < sib.g1) {
                        const int gs_sib = sib.g1;
                        const auto& ghs = opt.groups_hot[gs_sib];
                        if (ghj.nm == 1) {
                            const double df_s = pair_d_factor(ghs.si, ghs.sj, ghj.si, ghj.sj, false);
                            const double df_p = pair_d_factor(ghi.si, ghi.sj, ghj.si, ghj.sj, false);
                            const bool s_ok = (ghs.shell_bound * ghj.shell_bound * df_s > group_quota);
                            const bool p_ok = (ghi.shell_bound * ghj.shell_bound * df_p > group_quota);
                            if (s_ok && p_ok) {
                                sc.surviving_quartets += 2;
                                eval_sp_pair(sib, jg, df_s, df_p);
                            } else if (s_ok) {
                                eval_single_pair(aux_cid, gs_sib, jg, df_s, sc.sbs_aux);
                            } else if (p_ok) {
                                eval_single_pair(cid, ig, jg, df_p, sc.sbs);
                            }
                        } else {
                            const double df1 = group_d_factor(gs_sib, jg, 1, ghj.nm);
                            if (ghs.shell_bound * ghj.shell_bound * df1 > group_quota) {
                                eval_single_pair(aux_cid, gs_sib, jg, df1, sc.sbs_aux);
                            }
                            const double df2 = group_d_factor(ig, jg, 1, ghj.nm);
                            if (ghi.shell_bound * ghj.shell_bound * df2 > group_quota) {
                                eval_single_pair(cid, ig, jg, df2, sc.sbs);
                            }
                        }
                        continue;
                    }
                    const double df = (ghi.nm == 1 && ghj.nm == 1)
                                      ? pair_d_factor(ghi.si, ghi.sj, ghj.si, ghj.sj, ig == jg)
                                      : group_d_factor(ig, jg, ghi.nm, ghj.nm);
                    if (ghi.shell_bound * ghj.shell_bound * df <= group_quota) continue;
                    eval_single_pair(cid, ig, jg, df, sc.sbs);
                }
                for (int ig : sc.dense_igs) {
                    run_dense_row(cls_p, cls_q, ig);
                }
            }
        };

        if (n_tiles < 128) {
            #pragma omp for schedule(static, 1) nowait
            for (int t = 0; t < n_tiles; ++t) run_tile(t);
        } else {
            #pragma omp for schedule(dynamic, 1) nowait
            for (int t = 0; t < n_tiles; ++t) run_tile(t);
        }

        // Drain active class buckets, sp1, and batched m==1 high-L quartets before barrier
        drain_class_buckets(cur_cid, sc.sbs);
        drain_class_buckets(cur_aux_cid, sc.sbs_aux);
        for (int k = 0; k < 6; ++k) flush_sp1(k);
        if (opt.has_high_l && !sc.hl.q1_nonempty.empty()) {
            hl_drain_q1_buckets(
                opt.cart, sc.hl,
                [&](const double* eri, int si, int sj, int sk, int sl,
                    int ni, int nj, int nk, int nl, bool dab, bool dcd, bool dabcd) {
                    contract_k_dispatch(-1, eri, si, sj, sk, sl, ni, nj, nk, nl, dab, dcd, dabcd);
                },
                [&](const double* strip_eri, int si, int sj, int sk, int sl,
                    int ni, int nj, int nk, int nl, int ab0, int n_ab, int ncd_pad,
                    bool dab, bool dcd, bool dabcd) {
                    const int oi = opt.shell_ao_off[si], oj = opt.shell_ao_off[sj];
                    const int ok = opt.shell_ao_off[sk], ol = opt.shell_ao_off[sl];
                    if (use_regime2) {
                        contract_k_strip_cart_tile_cached(
                            strip_eri, D_int.data(), *sc.tile_cache,
                            nao, n_dm, hermi, oi, oj, ok, ol,
                            ni, nj, nk, nl, ab0, n_ab, ncd_pad, dab, dcd, dabcd);
                    } else {
                        jk::contract_k_strip_cart(
                            strip_eri, D_int.data(), K_local,
                            nao, n_dm, hermi, oi, oj, ok, ol,
                            ni, nj, nk, nl, ab0, n_ab, ncd_pad, dab, dcd, dabcd);
                    }
                });
        }
        flush_pvb();
        if (use_regime2) sc.tile_cache->flush_all();

        t_stats[tid].surviving_quartets = sc.surviving_quartets;
        t_stats[tid].q1_flushes = sc.q1_flushes;
        t_stats[tid].seg_flushes = sc.seg_flushes;
        t_stats[tid].tail_flushes = sc.tail_flushes;
        t_stats[tid].sp_flushes = sc.sp_flushes;
        t_stats[tid].high_l_calls = sc.high_l_calls;
        t_stats[tid].gen_ctr_calls = sc.gen_ctr_calls;
    } // end omp parallel

    if (use_regime2) {
        jk::finalize_k_regime2(opt, n_dm, hermi, nthreads, K_main_ptr, vk);
    } else {
        jk::finalize_k_regime1(opt, n_dm, hermi, nthreads, K_tls_ptrs, vk);
    }

    if (stats) {
        std::memset(stats, 0, sizeof(*stats));
        for (int t = 0; t < nthreads; ++t) {
            stats->surviving_quartets += t_stats[t].surviving_quartets;
            stats->q1_flushes += t_stats[t].q1_flushes;
            stats->seg_flushes += t_stats[t].seg_flushes;
            stats->tail_flushes += t_stats[t].tail_flushes;
            stats->sp_flushes += t_stats[t].sp_flushes;
            stats->high_l_calls += t_stats[t].high_l_calls;
            stats->gen_ctr_calls += t_stats[t].gen_ctr_calls;
        }
        stats->regime_used = use_regime2 ? 2 : 1;
        stats->isa_used = (kSimdW == 8) ? 2 : 1;
    }
    return 0;
}

#if JK_SIMD_WIDTH == 4
} // namespace jk_avx2
#else
} // namespace jk_avx512
#endif
