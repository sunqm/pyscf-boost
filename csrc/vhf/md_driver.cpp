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

// Hermite derivatives only depend on the Gaussian product. Combine the
// densities of identical products (e.g. shared sp exponents) at maximum l.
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

struct MergedPair {
        int loc, l, parent, order;
        double scale;
};

// The v indices in each (t,u) row form a contiguous prefix of the parent.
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
        int start, count, nf;
        size_t offset;
        Vec *data;
        int8_t sign[hermite_count(2*jk::kMaxL)];
        uint16_t *index[2*jk::kMaxL+1];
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

#ifdef __AVX512F__
#define md_build_j md_build_j_avx512
#else
#define md_build_j md_build_j_avx2
#endif
extern "C"
int md_build_j(double *vj, double *dm, int *ao_loc,
               double *c2s_norm, double tol, int *bas, int nbas, double *env, int nthreads, jk::DirectJKOpt *opt) try
{
        // Both E transformations traverse each shell row contiguously.
        // Prefix counts by order suffice to locate all row starts.
        std::vector<MDRow> rows(nbas);
        size_t size = 0, ne = 0, n = 0, prim[jk::kMaxL+1] = {0};
        int npair = 0, lmax = 0;
        for (int i = 0; i < nbas; ++i) {
                rows[i].pair = npair;
                rows[i].loc = size;
                rows[i].coeff = ne;
                int li = bas[i*BAS_SLOTS+ANG_OF];
                int ni = bas[i*BAS_SLOTS+NPRIM_OF];
                prim[li] += ni;
                for (int l = 0; l <= jk::kMaxL; ++l) {
                        size_t len = ni * prim[l] * hermite_count(li+l);
                        size += len;
                        ne += ni * prim[l] * e_size(li,l);
                }
                if (size > INT32_MAX) {
                        return -2;
                }
                n += ni;
                npair += n * ni;
                lmax = std::max(lmax, 2*li);
        }

        static thread_local Buffer<int> integers;
        static thread_local Buffer<double> potentials;
        static thread_local Buffer<MDPair> records, ordered;
        static thread_local Buffer<MergedPair> merges;
        double *jvec = potentials.get(2*size);
        double *rho = jvec + size;
        MDPair *pairs = records.get(npair);
        MergedPair *merged = merges.get(npair);
        auto cached = opt ? std::atomic_load(&opt->j_geometry) : nullptr;
        std::unique_ptr<double[]> new_coeff;
        if (opt && !cached && ne <= (32u << 20) / sizeof(double))
                new_coeff.reset(new double[ne]);
        double cutoff = tol / npair;
        double pre_cutoff = 0.;
        if (cached && !cached->coefficients && tol > 0.) {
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
        cache_Et_dot_dm(pairs, c2s_norm, rho, jvec, dm, rows.data(), ao_loc, bas, nbas, env, nthreads,
                        cached.get(), new_coeff.get(), pre_cutoff);
        if (opt && !cached) {
                // Publish only complete data. Concurrent builds can share
                // the optimizer even when they first see it simultaneously.
                auto geo = std::make_shared<Geometry>();
                geo->coefficients = std::move(new_coeff);
                geo->bounds.resize(npair);
                for (int i = 0; i < npair; ++i) geo->bounds[i] = pairs[i].bound;
                geo->max_bound = *std::max_element(geo->bounds.begin(), geo->bounds.end());
                if (geo->coefficients) {
                        // Identify identical products before any density-dependent
                        // screening. The representative may itself be pruned later.
                        size_t cap = 1;
                        while (cap < 2*size_t(npair)) cap *= 2;
                        int *table = integers.get(cap);
                        std::fill_n(table, cap, 0);
                        geo->product.resize(npair);
                        for (int i = 0; i < npair; ++i) {
                                size_t slot = product_slot(pairs+i, pairs, table, cap-1);
                                if (!table[slot]) table[slot] = i+1;
                                geo->product[i] = table[slot]-1;
                        }
                }
                cached = geo;
                std::atomic_store(&opt->j_geometry, cached);
        }

        // Charge a removed output against the sum of all source norms.
        // For a retained output, allow tol/npair per removed source.
        // Each bound already contains the output shell's primitive count.
        double max_b = 0., sum_d = 0.;
        for (const MDRow &row : rows) {
                max_b = std::max(max_b, row.max_b);
                sum_d += row.sum_d;
        }
        int *ids = cached && !cached->product.empty() ? integers.get(2*size_t(npair)) + npair : nullptr;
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
                                        if (ids) ids[keep] = cached->product[i];
                                        pairs[keep++] = pairs[i];
                                }
                        }
                        // Pruned products have already been charged to the
                        // initial cutoff. Divide this shell pair's remaining
                        // budget only among surviving primitive products.
                        const int live = keep - first;
                        if (live && live < count) {
                                const double ratio = double(live) / count;
                                for (int j = first; j < keep; ++j) pairs[j].bound *= ratio;
                        }
                }
        }
        npair = keep;
        size_t capacity = 1;
        if (ids) capacity = cached->product.size();
        else while (capacity < 2*(size_t)npair) capacity *= 2;
        int *table = integers.get(capacity);
        std::fill_n(table, capacity, 0);
        int nmerged = 0, unique = 0;
        for (int i = 0; i < npair; ++i) {
                MDPair *p = pairs+i;
                size_t slot = ids ? ids[i] : product_slot(p, pairs, table, capacity-1);
                if (table[slot]) {
                        MDPair *q = pairs + table[slot]-1;
                        if (p->l > q->l) {
                                std::swap(*p, *q);
                        }
                        q->density += p->density;
                        q->bound = std::max(q->bound, p->bound);
                        MergedPair m = {p->loc, p->l, q->loc, q->l, p->scale/q->scale};
                        transfer_pair(m, rho, 1);
                        merged[nmerged++] = m;
                } else {
                        pairs[unique++] = *p;
                        table[slot] = unique;
                }
        }
        npair = unique;

        // Initial pair pruning uses one tol of the 10 * tol screening budget.
        const double budget = 9 * tol;
        // For each output primitive find the smallest source density that
        // cannot be dropped within its share of the AO error budget.
        // Positive doubles sort by their bit pattern. Take the exponent and
        // top three fraction bits, retaining a whole bin at the boundary.
        constexpr int NBINS = 1 << 14, SHIFT = 49;
        auto bins = std::make_unique<double[]>(NBINS);
        int64_t gap = 0;
        int sources = 0;
        int low = NBINS, high = 0, min_bound = NBINS, max_bound = 0;
        double lower[3] = {INFINITY, INFINITY, INFINITY};
        double upper[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (int i = 0; i < npair; ++i) {
                int bin = bits(pairs[i].density) >> SHIFT;
                bins[bin] += pairs[i].density;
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
        for (int k = low+1; k <= high; ++k) bins[k] += bins[k-1];
        // As the output bound decreases, the first source bin we have
        // to include only moves forward. Start from the upper edge of
        // each output bin, then refine using the actual bound below.
        uint16_t start[NBINS];
        for (int b = max_bound, k = low; b >= min_bound; --b) {
                uint64_t edge = uint64_t(b+1) << SHIFT;
                double upper_b;
                std::memcpy(&upper_b, &edge, sizeof(edge));
                while (k <= high && upper_b * bins[k] < budget) ++k;
                start[b] = k;
        }
        double grid[3];
        for (int k = 0; k < 3; ++k)
                grid[k] = upper[k] > lower[k] ? 4. / (upper[k]-lower[k]) : 0.;
        // Balance source and output priorities in log space. The density
        // scale can change by many octaves between successive SCF steps.
        int shift = sources ? int(gap / sources) + 8 : 0;
        int first = high+1, key_lo = INT32_MAX, key_hi = 0;
        for (int i = 0; i < npair; ++i) {
                int dbin = bits(pairs[i].density) >> SHIFT;
                int bbin = bits(pairs[i].bound) >> SHIFT;
                int lo = start[bbin];
                while (lo <= high && pairs[i].bound * bins[lo] < budget) ++lo;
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
        if (!nactive) return 0;
        // Counting sort by angular order and decreasing priority.
        int width = high + 2 - first;
        int stride = key_hi + 1 - key_lo;
        int nkeys = (lmax+1)*stride;
        int ncounts = nkeys + 2*(lmax+1)*width;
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
        pairs = sorted;
        PairGroup groups[2*jk::kMaxL+1] = {};
        size_t nvec = 0, nblock = 0;
        for (int l = 0, end = 0; l <= lmax; ++l) {
                PairGroup *g = groups + l;
                g->start = end;
                while (end < nactive && pairs[end].l == l) ++end;
                g->count = end - g->start;
                g->nf = hermite_count(l);
                g->offset = nvec;
                int blocks = (g->count + kSimdW-1) / kSimdW;
                nblock += blocks;
                nvec += (size_t)blocks * g->nf;
                // Record the final admissible pair in each direction. These
                // two limits depend only on the true bins, never the priority.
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
        }
        // A packed derivative offset depends only on the two angular
        // orders. Fixed rows use compile-time offsets and need no table.
        static thread_local std::vector<uint16_t> indices[2*jk::kMaxL+1][2*jk::kMaxL+1];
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
        constexpr size_t tile = 144 * 1024 / sizeof(Vec);
        Vec *ket_j = ket_work.get(std::min(nvec, tile)*nthreads);
        Vec *buf = row_work.get(scratch*nthreads);

        // Consecutive SIMD blocks hold inverse exponent, center and Hermite density.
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
                for (int i = 0; i < g->count; i += kSimdW) {
                        for (int lane = 0; lane < kSimdW; ++lane) {
                                MDPair *p = pairs + g->start + std::min(i+lane, g->count-1);
                                ptr[0][lane] = p->a;
                                for (int k = 0; k < 3; ++k) ptr[k+1][lane] = p->r[k];
                                for (int k = 0; k < g->nf; ++k)
                                        ptr[k+4][lane] = i+lane < g->count ? g->sign[k]*rho[p->loc+k] : 0.;
                        }
                        ptr += g->nf+4;
                }
        }

        // Bound the private output and keep it in cache. Combine small
        // angular groups into one tile and split large ones at SIMD boundaries.
        constexpr int block_size = 8;
        size_t offset = 0;
        for (int begin = 0; begin < nactive;) {
                int l0 = pairs[begin].l;
                int stop = nactive;
                size_t next = nvec;
                if (nvec-offset > tile) {
                        int l = l0;
                        while (l < lmax && groups[l+1].offset <= offset+tile) ++l;
                        PairGroup *g = groups + l;
                        int n = (offset+tile-g->offset) / g->nf;
                        stop = g->start + n*kSimdW;
                        next = g->offset + n*g->nf;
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
#pragma omp for schedule(dynamic)
                        for (int block = 0; block < blocks; ++block) {
                                int start = begin + (team > 1 ? blocks-1-block : block) * block_size;
                                int end = std::min(start + block_size, nactive);
                                for (int l = l0; l <= std::min(l1, int(pairs[end-1].l)); ++l) {
                                        PairGroup *g = groups + l;
                                        int base = std::max(begin - g->start, 0);
                                        int limit = stop - g->start;
                                        Vec *ket = g->data + base/kSimdW*(g->nf+4);
                                        Vec *out = ket_j + tid*stride + (g->offset + base/kSimdW*g->nf - offset);
                                        const int *targets = ends + 2*l*width;
                                        for (int i = std::max(start, g->start); i < end; ++i) {
                                                MDPair *p = pairs + i;
                                                int last = i - g->start;
                                                int to_ket = p->dbin < first ? 0 : targets[width + p->dbin-first];
                                                int to_bra = targets[p->bin-first];
                                                int lo = std::min(std::min(last+1, limit), std::max(to_ket, to_bra));
                                                if (lo > base)
                                                        MD_j_row(p, l, lo-base, last-base, to_bra-base, to_ket-base,
                                                                 ket, out, rho, jvec,
                                                                 buf+tid*scratch, groups[p->l].index[l]);
                                        }
                                }
                        }

                        // Triangular order guarantees no later tile updates these rows.
#pragma omp for schedule(static)
                        for (int i = begin; i < stop; ++i) {
                                MDPair *p = pairs + i;
                                PairGroup *g = groups + p->l;
                                int j = i - g->start;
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
        // A higher-order product can become the new parent of an earlier group.
        for (int i = nmerged-1; i >= 0; --i) transfer_pair(merged[i], jvec, 0);
        jengine_dot_Et(vj, jvec, rows.data(), ao_loc, bas, nbas, env, nthreads, cached ? cached->coefficients.get() : nullptr);
        return 0;
} catch (const std::bad_alloc&) {
        return -1;
}

} // namespace MD_SIMD
