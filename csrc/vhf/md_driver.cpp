#include <algorithm>
#include <cstring>
#include <omp.h>
#include "md_simd.h"

namespace MD_SIMD {

using namespace md;

static uint64_t bits(double x)
{
        uint64_t u;
        std::memcpy(&u, &x, sizeof(u));
        return u;
}

// The exponent sum and product center identify the Gaussian factor.
// Exclude angular order so pairs with shared s and p exponents can match.
static uint64_t product_hash(const MDPair *p)
{
        uint64_t h = bits(p->a);
        for (int k = 0; k < 3; ++k) {
                h = h * UINT64_C(0x9e3779b97f4a7c15) + bits(p->r[k] + 0.);
        }
        h ^= h >> 32;
        h *= UINT64_C(0xbf58476d1ce4e5b9);
        return h ^ (h >> 32);
}

// Find the retained pair with exactly the same Gaussian factor, or an empty slot.
static size_t product_slot(const MDPair *p, const MDPair *pairs, const int *table, size_t mask)
{
        size_t slot = product_hash(p) & mask;
        while (table[slot]) {
                const MDPair *q = pairs + table[slot]-1;
                if (p->a == q->a && p->r[0] == q->r[0] &&
                    p->r[1] == q->r[1] && p->r[2] == q->r[2]) break;
                slot = (slot+1) & mask;
        }
        return slot;
}

// Records a primitive pair merged into a parent with the same Gaussian
// product. The parent has all Hermite components needed by the pair, so
// both can share one Coulomb contraction.
struct MergedPair {
        size_t loc, parent;  // Pair and parent offsets in rho and jvec
        int l, order;        // Pair and parent Hermite orders (l <= order)
        double scale;        // Pair output scale divided by the parent's
};

// With gather set, add the pair's already scaled rho to the parent.
// Otherwise, rescale the parent's jvec by the output scale ratio and copy it back.
// For each (t,u), the pair's v range is a contiguous prefix of the parent's.
static void transfer_pair(MergedPair m, double *data, int gather)
{
        double *small = data + m.loc;
        double *large = data + m.parent;
        int i = 0, j = 0;
        for (int t = 0; t <= m.l; ++t) {
                for (int u = 0; u <= m.l-t; ++u) {
                        for (int v = 0; v <= m.l-t-u; ++v, ++i, ++j) {
                                if (gather) large[j] += small[i];
                                else small[i] = large[j] * m.scale;
                        }
                        j += m.order - m.l;
                }
                int d = m.order - m.l;
                j += d*(d+1)/2;
        }
}

struct PairGroup {
        int start, count, nf, blocks;
        size_t offset;
        Vec *data;
        F32 *data32;
        int8_t sign[hermite_count(max_pair_order)];
        uint16_t *index[max_pair_order+1];
};

// Map pairs of Hermite indices directly into the packed R tensor.
static void make_index(uint16_t *idx, int a, int b)
{
        int l = a+b;
        for (int e = 0; e <= b; ++e)
        for (int f = 0; f <= b-e; ++f)
        for (int g = 0; g <= b-e-f; ++g)
        for (int t = 0; t <= a; ++t)
        for (int u = 0; u <= a-t; ++u)
        for (int v = 0; v <= a-t-u; ++v) {
                *idx++ = hermite_offset(l, e+t, f+u, g+v);
        }
}

static void md_eval_jvec(MDPair *pairs, int npair, double *rho, double *jvec,
                         int lmax, int nao, double tol, int nthreads);

#ifdef __AVX512F__
#define md_build_j md_build_j_avx512
#else
#define md_build_j md_build_j_avx2
#endif
// McMurchie-Davidson J uses the same primitive product list twice.
// Et_dot_dm projects Cartesian D into Hermite sources (rho). Contracting
// the R tensor gives Hermite potentials (jvec) for jengine_dot_Et to
// project back to Cartesian J. Sorting changes the traversal order only.
// Both transforms rely on loc continuing to address the original rows.
extern "C"
int md_build_j(double *vj, double *dm, int *ao_loc,
               double *c2s_norm, double tol, int *bas, int nbas, double *env, md::JCache *cache) try
{
        int nthreads = omp_get_max_threads();
        // Both E transformations traverse each shell row contiguously.
        // Prefix counts by order suffice to locate all row starts.
        std::vector<MDRow> rows(nbas);
        size_t size = 0, n = 0, prim[jk::kMaxL+1] = {0};
        int npair = 0, lmax = 0;
        for (int i = 0; i < nbas; ++i) {
                rows[i].pair = npair;
                rows[i].loc = size;
                int li = bas[i*BAS_SLOTS+ANG_OF];
                int ni = bas[i*BAS_SLOTS+NPRIM_OF];
                prim[li] += ni;
                for (int l = 0; l <= jk::kMaxL; ++l)
                        size += ni * prim[l] * hermite_count(li+l);
                // Hermite offsets are size_t. Only primitive pair indices use int.
                n += ni;
                if (npair + n * ni > INT32_MAX) {
                        return -2;
                }
                npair += n * ni;
                lmax = std::max(lmax, 2*li);
        }

        static thread_local Buffer<double> potentials;
        static thread_local Buffer<MDPair> records;
        double *jvec = potentials.get(2*size);
        double *rho = jvec + size;
        MDPair *pairs = records.get(npair);
        auto cached = std::atomic_load(cache);
        // Python passes tol = 10 * direct_scf_tol. The three thresholds
        // control different approximations and do not partition tol.
        //
        // Decision                Estimate compared with the threshold
        // Remove product i        B_i * sum(d) < tol AND d_i * max(B) < tol/npair
        // Skip weak sources       B_i * scale * max(d_skipped) < screening * tol
        // Allow FP32 sources      B_i * 2^-24 * RMS_scale < rounding * tol
        //
        // B is the output bound, d the density-weighted source norm.
        // RMS_scale = sqrt(sum((coeff[l] * d)^2)) over the candidate bins.
        // Only pruning uses absolute sums. The two statistical estimates
        // each leave a 20% margin for underestimation (docs/scf/get_j.md).
        const double cutoff = tol / npair;
        double pre_cutoff = 0.;
        if (cached && tol > 0.) {
                // For any product, the density norm is bounded by twice the
                // Cartesian density L1 norm times its untransformed AO bound.
                // Apply the same per-source cutoff to both directions.
                const size_t nao = ao_loc[nbas];
                double d = 0.;
                for (size_t i = 0; i < nao*nao; ++i) d += std::abs(dm[i]);
                if (d == 0.) return 0;
                double c = *std::min_element(c2s_norm, c2s_norm + lmax/2 + 1);
                pre_cutoff = cutoff * c*c / (2*d * cached->max_bound);
        }
        Et_dot_dm(pairs, c2s_norm, rho, jvec, dm, rows.data(), ao_loc, bas, nbas, env, nthreads,
                  cached.get(), pre_cutoff);
        if (!cached) {
                // Publish only complete data. Concurrent builds can share
                // the cache even when they first see it simultaneously.
                auto geo = std::make_shared<PairBounds>();
                geo->bounds.resize(npair);
                for (int i = 0; i < npair; ++i) geo->bounds[i] = pairs[i].bound;
                geo->max_bound = *std::max_element(geo->bounds.begin(), geo->bounds.end());
                cached = geo;
                std::atomic_store(cache, cached);
        }

        // Charge a removed output against the sum of all source norms.
        // For a retained output, allow tol/npair per removed source.
        // Each bound already contains the output shell's primitive count.
        double max_b = 0., sum_d = 0.;
        for (const MDRow &row : rows) {
                max_b = std::max(max_b, row.max_b);
                sum_d += row.sum_d;
        }
        int keep = 0;
        for (int ish = 0; ish < nbas; ++ish) {
                int i = rows[ish].pair;
                const int ni = bas[ish*BAS_SLOTS+NPRIM_OF];
                for (int jsh = 0; jsh <= ish; ++jsh) {
                        const int count = ni * bas[jsh*BAS_SLOTS+NPRIM_OF];
                        const int last = i + count, first = keep;
                        for (; i < last; ++i) {
                                // Products pruned before the E transform have no pair record.
                                if (pre_cutoff > 0. && cached->bounds[i] < pre_cutoff) continue;
                                if (pairs[i].bound * sum_d >= tol || pairs[i].density * max_b >= cutoff) {
                                        pairs[keep++] = pairs[i];
                                }
                        }
                        // The output bound includes the primitive count. Only
                        // surviving products enter subsequent screening.
                        const int live = keep - first;
                        if (live && live < count) {
                                const double ratio = double(live) / count;
                                for (int j = first; j < keep; ++j) pairs[j].bound *= ratio;
                        }
                }
        }
        md_eval_jvec(pairs, keep, rho, jvec, lmax, ao_loc[nbas], tol, nthreads);
        jengine_dot_Et(vj, jvec, rows.data(), ao_loc, bas, nbas, env, nthreads);
        return 0;
} catch (const std::bad_alloc&) {
        return -1;
}

// SCF J and gradient J share this Hermite Coulomb contraction. Primitive
// pairs with identical Gaussian products share the same Coulomb derivatives.
// Combine their densities at the highest Hermite order, contract once per
// distinct product, then restore jvec at each original pair's offset.
static void md_eval_jvec(MDPair *pairs, int npair, double *rho, double *jvec,
                         int lmax, int nao, double tol, int nthreads)
{
        static thread_local Buffer<int> integers;
        static thread_local Buffer<MDPair> ordered;
        static thread_local Buffer<MergedPair> merges;
        MergedPair *merged = merges.get(npair);
        // Leave a 20% margin in both statistical error estimates.
        constexpr double screening = .8, rounding = .8;
        const double screen = screening * tol;
        size_t capacity = 1;
        while (capacity < 2*(size_t)npair) capacity *= 2;
        int *table = integers.get(capacity);
        std::fill_n(table, capacity, 0);
        int nmerged = 0, unique = 0;
        for (int i = 0; i < npair; ++i) {
                MDPair *p = pairs+i;
                size_t slot = product_slot(p, pairs, table, capacity-1);
                if (table[slot]) {
                        MDPair *q = pairs + table[slot]-1;
                        if (p->l > q->l) {
                                std::swap(*p, *q);
                        }
                        q->density += p->density;
                        q->bound = std::max(q->bound, p->bound);
                        MergedPair m = {p->loc, q->loc, p->l, q->l, p->scale/q->scale};
                        transfer_pair(m, rho, 1);
                        merged[nmerged++] = m;
                } else {
                        pairs[unique++] = *p;
                        table[slot] = unique;
                }
        }
        npair = unique;

        // For each output primitive find the smallest source density that
        // cannot be dropped by the statistical integral screen.
        // Positive doubles sort by their bit pattern. Take the exponent and
        // top three fraction bits, retaining a whole bin at the boundary.
        constexpr int NBINS = 1 << 14, SHIFT = 49;
        auto bins = std::make_unique<double[]>(NBINS);
        auto squares = std::make_unique<double[]>(NBINS);
        int64_t gap = 0;
        int sources = 0;
        int low = NBINS, high = 0, min_bound = NBINS, max_bound = 0;
        double lower[3] = {INFINITY, INFINITY, INFINITY};
        double upper[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (int i = 0; i < npair; ++i) {
                int bin = bits(pairs[i].density) >> SHIFT;
                const double d = pairs[i].density;
                bins[bin] = std::max(bins[bin], d);
                if (pairs[i].l <= 3) {
                        // GPU statistical factors by source order in units
                        // of float roundoff, tested with CPU Coulomb norms.
                        constexpr double coeff[] = {16.54, 19.31, 22.54, 26.38};
                        const double e = coeff[pairs[i].l] * d;
                        squares[bin] += e*e;
                }
                int b = bits(pairs[i].bound) >> SHIFT;
                if (bin > 0) {
                        gap += b - bin;
                        ++sources;
                }
                min_bound = std::min(min_bound, b);
                max_bound = std::max(max_bound, b);
                for (int k = 0; k < 3; ++k) {
                        lower[k] = std::min(lower[k], pairs[i].r[k]);
                        upper[k] = std::max(upper[k], pairs[i].r[k]);
                }
                low = std::min(low, bin);
                high = std::max(high, bin);
        }
        // The output bound includes angular and primitive contraction
        // factors. For screening, scale the largest omitted source by
        // sqrt(nao) with the GPU floor of 40 for coherent same-atom sums.
        // Combine FP32 errors in quadrature within and across SIMD blocks.
        // These are statistical estimates, so validate both the total AO
        // error and the change at fixed screening (docs/scf/get_j.md).
        const double scale = std::max(40., std::sqrt(double(nao)));
        double peak_source = 0., sum_sq = 0.;
        for (int k = low; k <= high; ++k) {
                peak_source = std::max(peak_source, bins[k]);
                bins[k] = scale * peak_source;
                sum_sq += squares[k];
                squares[k] = std::sqrt(sum_sq);
        }
        // These are build-wide eligibility checks, before the row split.
        // The span in bohr limits loss of precision after recentering.
        // Here a is still the exponent sum in bohr^-2. Restrict it before
        // inversion to keep scaled Boys factors through order six in range.
        bool mixed = tol > 0.;
        for (int k = 0; k < 3; ++k) mixed &= upper[k]-lower[k] < 0x1p10;
        for (int i = 0; mixed && i < npair; ++i)
                mixed &= pairs[i].a > 0x1p-10 && pairs[i].a < 0x1p20;

        // As the output bound decreases, the first source bin we have
        // to include only moves forward. Start from the upper edge of
        // each output bin, then refine using the actual bound below.
        uint16_t start[NBINS];
        for (int b = max_bound, k = low; b >= min_bound; --b) {
                uint64_t edge = uint64_t(b+1) << SHIFT;
                double upper_b;
                std::memcpy(&upper_b, &edge, sizeof(edge));
                while (k <= high && upper_b * bins[k] < screen) ++k;
                start[b] = k;
        }
        double grid[3];
        for (int k = 0; k < 3; ++k)
                grid[k] = upper[k] > lower[k] ? 4. / (upper[k]-lower[k]) : 0.;
        // Balance source and output priorities in log space. The density
        // scale can change by many octaves between successive SCF steps.
        // Eight bins per factor of two give sources one extra octave.
        // Each two-octave band contains four exponent classes and 4^3 spatial cells.
        int shift = sources ? int(gap / sources) + 8 : 0;
        int first = high+1, key_lo = INT32_MAX, key_hi = 0;
        for (int i = 0; i < npair; ++i) {
                int dbin = bits(pairs[i].density) >> SHIFT;
                int bbin = bits(pairs[i].bound) >> SHIFT;
                int lo = start[bbin];
                while (lo <= high && pairs[i].bound * bins[lo] < screen) ++lo;
                int priority = std::max(bbin, dbin + shift);
                // Within a coarse priority band, order product centers
                // spatially so lanes are more likely to use the same Boys path.
                double a = pairs[i].a;
                int cell = (a >= .25) + (a >= 1.) + (a >= 4.);
                for (int k = 0; k < 3; ++k) {
                        int q = (int)((pairs[i].r[k]-lower[k])*grid[k]);
                        cell = 4*cell + std::min(q, 3);
                }
                priority = (priority >> 4)*256 + cell;
                key_lo = std::min(key_lo, priority);
                key_hi = std::max(key_hi, priority);
                pairs[i].dbin = dbin;
                pairs[i].priority = priority;
                pairs[i].a = 1. / pairs[i].a;
                pairs[i].bin = lo;
                first = std::min(first, lo);
        }
        int nactive = 0;
        for (int i = 0; i < npair; ++i)
                if (pairs[i].bin <= high || pairs[i].dbin >= first)
                        pairs[nactive++] = pairs[i];
        if (!nactive) return;
        // Bound conversion and product magnitudes by the largest entry
        // of each Hermite row. Very small components matter only relative
        // to the norm of the entire row.
        for (int i = 0; mixed && i < nactive; ++i) {
                MDPair *p = pairs+i;
                if (p->l > 3) continue;
                double peak = 0.;
                for (int k = 0; k < hermite_count(p->l); ++k)
                        peak = std::max(peak, std::abs(rho[p->loc+k]));
                mixed &= peak == 0. || (peak > 0x1p-86 && peak < 0x1p32);
        }
        // Counting sort by angular order and decreasing priority.
        int width = high + 2 - first;
        int stride = key_hi + 1 - key_lo;
        int nkeys = (lmax+1)*stride;
        int ncounts = nkeys + 2*(lmax+1)*width;
        // Two precision limits for each ket order from zero through three.
        if (mixed) ncounts += 8*width;
        int *counts = integers.get(ncounts);
        std::fill_n(counts, ncounts, 0);
        MDPair *sorted = ordered.get(nactive);
        for (int i = 0; i < nactive; ++i) {
                counts[pairs[i].l*stride + key_hi-pairs[i].priority]++;
        }
        for (int i = 1; i < nkeys; ++i) counts[i] += counts[i-1];
        for (int i = nactive-1; i >= 0; --i) {
                sorted[--counts[pairs[i].l*stride + key_hi-pairs[i].priority]] = pairs[i];
        }
        int *ends = counts + nkeys;
        int *stops = ends + 2*(lmax+1)*width;
        pairs = sorted;
        PairGroup groups[max_pair_order+1] = {};
        size_t nvec = 0, nblock = 0, nfloat = 0;
        for (int l = 0, end = 0; l <= lmax; ++l) {
                PairGroup *g = groups + l;
                g->start = end;
                while (end < nactive && pairs[end].l == l) ++end;
                g->count = end - g->start;
                g->nf = hermite_count(l);
                g->offset = nvec;
                int blocks = (size_t(g->count) + kSimdW-1) / kSimdW;
                // One packed FP32 vector covers two consecutive FP64 blocks.
                // Pad only groups that can use the mixed kernels.
                if (mixed && l <= 3) {
                        blocks += blocks & 1;
                        nfloat += size_t(blocks/2)*(g->nf+4);
                }
                g->blocks = blocks;
                nblock += blocks;
                nvec += (size_t)blocks * g->nf;
                // Exclusive stops relative to g->start for a bra pair p.
                // end_at[p.bin-first] covers ket sources with dbin >= p.bin.
                // target[p.dbin-first] covers ket targets with bin <= p.dbin.
                // Prefix and suffix maxima are needed because priority
                // sorting does not make either test monotone.
                int *end_at = ends + 2*l*width;
                int *target = end_at + width;
                for (int i = g->start; i < end; ++i) {
                        int k = pairs[i].dbin - first;
                        if (k >= 0) end_at[k] = i+1 - g->start;
                        target[pairs[i].bin - first] = i+1 - g->start;
                }
                for (int k = width-2; k >= 0; --k)
                        end_at[k] = std::max(end_at[k], end_at[k+1]);
                for (int k = 1; k < width; ++k)
                        target[k] = std::max(target[k], target[k-1]);
                if (mixed && l <= 3) {
                        int *strong = stops+2*l*width;
                        // x is the screening estimate per unit output bound
                        // just below cutoff k. Since B_i*x < screening*tol,
                        // squares[first+r] < x*ratio suffices for the FP32
                        // test above without a division by B_i for each row.
                        // The two halves of strong mirror end_at and target.
                        // They store exclusive FP64 stops in ket products,
                        // not bin numbers. A zero x leaves no extra FP32 bins.
                        constexpr double ratio = rounding/(screening*0x1p-24);
                        int r = 0;
                        for (int k = 0; k < width; ++k) {
                                double x = first+k > low ? bins[first+k-1] : 0.;
                                r = std::max(k, r);
                                while (r < width-1 && squares[first+r] < x*ratio) {
                                        strong[width+r++] = k ? target[k-1] : 0;
                                }
                                strong[k] = end_at[r];
                                strong[width+r] = target[k];
                        }
                }
        }
        // A packed derivative offset depends only on the two angular
        // orders. Fixed rows use compile-time offsets and need no table.
        static thread_local std::vector<uint16_t> indices[max_pair_order+1][max_pair_order+1];
        for (int a = 4; a <= lmax; ++a)
        for (int b = a == 4 ? 3 : 0; b <= a; ++b)
                if (groups[a].count && groups[b].count) {
                        auto &index = indices[a][b];
                        if (index.empty()) {
                                index.resize(groups[a].nf*groups[b].nf);
                                make_index(index.data(), a, b);
                        }
                        groups[a].index[b] = index.data();
                }
        nthreads = std::min(nthreads, std::max(1, nactive/16));
        size_t scratch = 2*hermite_count(2*lmax) + groups[lmax].nf;
        // C++17 new honors the vector type's alignment. Only the thread-local
        // ket accumulators must be zeroed before entering the row kernels.
        static thread_local Buffer<Vec> packed, ket_work, row_work;
        // Keep up to 576 KiB of FP64 ket output in one pass to avoid
        // revisiting the bra rows. For larger outputs, use 144 KiB tiles
        // per worker. FP32 partial sums need another half tile.
        constexpr size_t tile_capacity = 144 * 1024 / sizeof(Vec);
        const size_t tile = nvec <= 4*tile_capacity ? nvec : tile_capacity;
        Vec *ket_j = ket_work.get(tile*nthreads);
        Vec *buf = row_work.get(scratch*nthreads);
        static thread_local Buffer<F32> packed32, ket_work32;
        F32 *ptr32 = mixed ? packed32.get(nfloat) : nullptr;
        size_t stride32 = tile/2;
        F32 *ket_j32 = mixed ? ket_work32.get(stride32*nthreads) : nullptr;
        double origin[3];
        for (int a = 0; a < 3; ++a) origin[a] = (lower[a]+upper[a])*.5;

        // Each block is a structure of arrays with one ket product per lane.
        // Vector index    data (FP64)           data32 (FP32, twice the lanes)
        // 0               inverse exponent      same
        // 1..3            product center        center minus origin
        // 4..nf+3         signed Hermite rho    same
        // Padding repeats a valid geometry so reciprocals stay finite.
        // Its zero density contributes nothing and its outputs are ignored.
        Vec *ptr = packed.get(nvec + 4*nblock);
        for (int l = 0; l <= lmax; ++l) {
                PairGroup *g = groups + l;
                g->data = ptr;
                // Ket derivatives change sign with odd total degree.
                // Apply parity once on packing and once on reduction.
                int n = 0;
                for (int t = 0; t <= l; ++t)
                for (int u = 0; u <= l-t; ++u)
                for (int v = 0; v <= l-t-u; ++v)
                        g->sign[n++] = (t+u+v)%2 ? -1 : 1;
                for (int block = 0; block < g->blocks; ++block) {
                        int i = block*kSimdW;
                        for (int lane = 0; lane < kSimdW; ++lane) {
                                MDPair *p = pairs + g->start + std::min(i+lane, g->count-1);
                                ptr[0][lane] = p->a;
                                for (int k = 0; k < 3; ++k) ptr[k+1][lane] = p->r[k];
                                for (int k = 0; k < g->nf; ++k)
                                        ptr[k+4][lane] = i+lane < g->count ? g->sign[k]*rho[p->loc+k] : 0.;
                        }
                        ptr += g->nf+4;
                }
                if (mixed && l <= 3) {
                        // Translate both centers in FP64 before packing. Store the
                        // same fields in both layouts, with twice as many lanes.
                        g->data32 = ptr32;
                        for (Vec *src = g->data; src < ptr; src += 2*(g->nf+4)) {
                                for (int k = 0; k < g->nf+4; ++k) {
                                        Vec lo = src[k], hi = src[g->nf+4+k];
                                        if (k >= 1 && k <= 3) {
                                                lo -= v_set1(origin[k-1]);
                                                hi -= v_set1(origin[k-1]);
                                        }
                                        ptr32[k] = pack_f32(lo, hi);
                                }
                                ptr32 += g->nf+4;
                        }
                }
        }

        // Aim for 16 tasks per worker on the first tile to balance uneven
        // row costs. Widen FP32 ket sums after at most 32 bra rows.
        // On three AVX-512 cases 128 vs 32 bra rows changed time by <0.4%
        // but doubled the peak arithmetic error at fixed screening.
        const int block_size = std::clamp(nactive / (16 * nthreads), 8, 32);
        size_t offset = 0;
        for (int begin = 0; begin < nactive;) {
                int l0 = pairs[begin].l;
                int stop = nactive;
                size_t next = nvec;
                // Combine angular groups and split large ones at SIMD boundaries.
                if (nvec-offset > tile) {
                        int l = l0;
                        while (l < lmax && groups[l+1].offset <= offset+tile) ++l;
                        PairGroup *g = groups + l;
                        int n = (offset+tile-g->offset) / g->nf;
                        if (mixed && l <= 3) n &= ~1;
                        stop = g->start + n*kSimdW;
                        next = g->offset + size_t(n)*g->nf;
                }
                int l1 = pairs[stop-1].l;
                size_t stride = next - offset;
                int blocks = (nactive-begin-1)/block_size + 1;
#pragma omp parallel num_threads(nthreads)
                {
                        int tid = omp_get_thread_num();
                        // Only actual team members initialize a slice.
                        const int team = omp_get_num_threads();
                        std::fill_n(ket_j + tid*stride, stride, v_zero());
                        F32 *out32 = mixed ? ket_j32 + tid*stride32 : nullptr;
                        if (mixed) std::fill_n(out32, stride32, F32{});
#pragma omp for schedule(dynamic)
                        for (int block = 0; block < blocks; ++block) {
                                int start = begin + (team > 1 ? blocks-1-block : block) * block_size;
                                int end = start + std::min(block_size, nactive-start);
                                for (int l = l0; l <= std::min(l1, int(pairs[end-1].l)); ++l) {
                                        PairGroup *g = groups + l;
                                        int base = std::max(begin - g->start, 0);
                                        int limit = stop - g->start;
                                        size_t first_block = base/kSimdW;
                                        Vec *ket = g->data + first_block*(g->nf+4);
                                        Vec *out = ket_j + tid*stride + (g->offset + first_block*g->nf - offset);
                                        int first32 = limit, end32 = 0;
                                        const int *targets = ends + 2*l*width;
                                        for (int i = std::max(start, g->start); i < end; ++i) {
                                                MDPair *p = pairs + i;
                                                int last = i - g->start;
                                                int to_ket = p->dbin < first ? 0 : targets[width + p->dbin-first];
                                                int to_bra = targets[p->bin-first];
                                                int lo = std::min(std::min(last+1, limit), std::max(to_ket, to_bra));
                                                if (lo <= base) continue;
                                                int mid = lo;
                                                // Stops are relative to g->start. The triangle
                                                // guarantees l <= p->l, so checking the bra order
                                                // suffices for both sides of the FP32 kernel.
                                                //
                                                // [base, mid)  MD_j_row_fp64 if either direction needs it
                                                // [mid, lo)    MD_j_row_fp32 for weak interactions
                                                // [lo, limit)  outside the triangle or both screens
                                                if (mixed && p->l <= 3) {
                                                        int *strong = stops+2*l*width;
                                                        int full = strong[p->bin-first];
                                                        if (p->dbin >= first) full = std::max(full, strong[width+p->dbin-first]);
                                                        // Round the strong prefix up to a packed vector.
                                                        size_t rounded = (size_t(full)+kFloatWidth-1)/kFloatWidth*kFloatWidth;
                                                        mid = std::min<size_t>(lo, rounded);
                                                        mid = std::max(mid, base);
                                                }
                                                if (mid > base)
                                                        MD_j_row_fp64(p, l, mid-base, last-base, to_bra-base, to_ket-base,
                                                                      ket, out, rho, jvec,
                                                                      buf+tid*scratch, groups[p->l].index[l]);
                                                if (mid < lo) {
                                                        int b = (mid-base)/kFloatWidth;
                                                        first32 = std::min(first32, b);
                                                        end32 = std::max(end32, (lo-base+kFloatWidth-1)/kFloatWidth);
                                                        MD_j_row_fp32(p, l, lo-mid, last-mid, to_bra-mid, to_ket-mid,
                                                                      g->data32 + size_t(mid/kFloatWidth)*(g->nf+4), origin,
                                                                      out32+b*g->nf, rho, jvec);
                                                }
                                        }
                                        // Reuse the same scratch for each angular group. Only
                                        // the span touched by this block needs to be cleared.
                                        for (int b = first32; b < end32; ++b) {
                                                for (int k = 0; k < g->nf; ++k) {
                                                        F32 &v = out32[b*g->nf+k];
                                                        out[2*b*g->nf+k] += widen_lo(v);
                                                        out[(2*b+1)*g->nf+k] += widen_hi(v);
                                                        v = F32{};
                                                }
                                        }
                                }
                        }

                        // Triangular order guarantees no later tile updates these rows.
#pragma omp for schedule(static)
                        for (int i = begin; i < stop; ++i) {
                                MDPair *p = pairs + i;
                                PairGroup *g = groups + p->l;
                                size_t j = i - g->start;
                                Vec *src = ket_j + (g->offset + j/kSimdW*g->nf - offset);
                                for (int k = 0; k < g->nf; ++k) {
                                        double sum = 0.;
                                        for (int t = 0; t < team; ++t) sum += src[k+t*stride][j%kSimdW];
                                        jvec[p->loc+k] = (jvec[p->loc+k] + g->sign[k]*sum) * p->scale;
                                }
                        }
                }
                begin = stop;
                offset = next;
        }
        // Undo merges in reverse order because a parent can itself be merged
        // into a higher-order pair and must recover its potential first.
        for (int i = nmerged-1; i >= 0; --i) transfer_pair(merged[i], jvec, 0);
}

// Build the ordinary Coulomb potential through one extra Hermite order
// so either center can be differentiated against it.
void build_grad_j(double *grad, const double *total_dm, double j_factor, const int *ao_loc,
                  int natm, const int *bas, int nbas, const double *env,
                  const double *pair_bounds, double tol)
{
        int lmax = 0;
        std::vector<MDRow> rows(nbas);
        int count[jk::kMaxL+1] = {};
        size_t size = 0;
        for (int i = 0; i < nbas; ++i) {
                rows[i].loc = size;
                int li = bas[i*BAS_SLOTS+ANG_OF];
                lmax = std::max(lmax, li);
                ++count[li];
                for (int l = 0; l <= lmax; ++l)
                        size += count[l] * hermite_count(li+l+1);
        }
        int npair = nbas*(nbas+1)/2;
        std::vector<MDPair> pairs(npair);
        std::vector<double> rho(size), jvec(size);
        grad_projection(pairs.data(), rho.data(), nullptr, total_dm, rows.data(), ao_loc,
                        bas, nbas, env, pair_bounds, grad, natm, j_factor);
        tol /= std::max(1., std::abs(j_factor));
        // A pair can supply density to other pairs or receive a potential
        // for its own derivative. Drop it only when both roles are small.
        // This absolute cutoff precedes the statistical screen in md_eval_jvec.
        double max_b = 0., sum_d = 0.;
        for (const auto &pair : pairs) {
                max_b = std::max(max_b, pair.bound);
                sum_d += pair.density;
        }
        const double cutoff = tol / npair;
        int keep = 0;
        for (const auto &pair : pairs)
                if (pair.density * max_b > cutoff || pair.bound * sum_d > cutoff)
                        pairs[keep++] = pair;
        if (!keep) return;
        // The gradient sums pair contributions per atom. Use the pair count
        // for the coherent-sum error estimate in place of the AO count.
        md_eval_jvec(pairs.data(), keep, rho.data(), jvec.data(), 2*lmax+1, keep,
                     tol, omp_get_max_threads());
        grad_projection(nullptr, rho.data(), jvec.data(), total_dm, rows.data(), ao_loc,
                        bas, nbas, env, pair_bounds, grad, natm, j_factor);
}

} // namespace MD_SIMD
