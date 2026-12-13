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
#endif
extern "C" __attribute__((visibility("default")))
int md_build_j(double *vj, double *dm, int *ao_loc,
               double *c2s_norm, double tol, int *bas, int nbas, double *env, int nthreads) try
{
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
                for (int l = 0; l <= jk::kMaxL; ++l) size += ni * prim[l] * hermite_count(li+l);
                if (size > INT32_MAX) {
                        return -2;
                }
                n += ni;
                npair += n * ni;
                lmax = std::max(lmax, 2*li);
        }

        auto jvec = std::make_unique<double[]>(2*size);
        double *rho = jvec.get() + size;
        std::unique_ptr<MDPair[]> pairs(new MDPair[npair]);
        std::unique_ptr<MergedPair[]> merged(new MergedPair[npair]);
        cache_Et_dot_dm(pairs.get(), c2s_norm, rho, dm, rows.data(), ao_loc, bas, nbas, env, nthreads);

        // Prune products that cannot contribute in either direction before
        // sorting. Even if every primitive were discarded this costs <= tol.
        double max_b = 0., max_d = 0.;
        for (int i = 0; i < npair; ++i) {
                max_b = std::max(max_b, pairs[i].bound);
                max_d = std::max(max_d, pairs[i].density);
        }
        double cutoff = tol / npair;
        int keep = 0;
        for (int i = 0; i < npair; ++i)
                if (pairs[i].bound * max_d >= cutoff || pairs[i].density * max_b >= cutoff)
                        pairs[keep++] = pairs[i];
        npair = keep;
        size_t capacity = 1;
        while (capacity < 2*(size_t)npair) capacity *= 2;
        auto table = std::make_unique<int[]>(capacity);
        int nmerged = 0, unique = 0;
        for (int i = 0; i < npair; ++i) {
                MDPair *p = pairs.get()+i;
                size_t slot = product_hash(p) & (capacity-1);
                while (table[slot]) {
                        MDPair *q = pairs.get() + table[slot]-1;
                        if (p->a == q->a && p->r[0] == q->r[0] &&
                            p->r[1] == q->r[1] && p->r[2] == q->r[2]) {
                                if (p->l > q->l) {
                                        std::swap(*p, *q);
                                }
                                q->density += p->density;
                                q->bound = std::max(q->bound, p->bound);
                                MergedPair m = {p->loc, p->l, q->loc, q->l, p->scale/q->scale};
                                transfer_pair(m, rho, 1);
                                merged[nmerged++] = m;
                                break;
                        }
                        slot = (slot+1) & (capacity-1);
                }
                if (!table[slot]) {
                        pairs[unique++] = *p;
                        table[slot] = unique;
                }
        }
        table.reset();
        npair = unique;

        // Allocate 20 of the allowed 30 tolerance units to screening,
        // leaving the rest for floating-point accumulation.
        double budget = 19 * tol;
        // For each output primitive find the smallest source density that
        // cannot be dropped within its share of the AO error budget.
        // Positive doubles sort by their bit pattern. Take the exponent and
        // top three fraction bits, retaining a whole bin at the boundary.
        constexpr int NBINS = 1 << 14, SHIFT = 49;
        auto bins = std::make_unique<double[]>(NBINS);
        int low = NBINS, high = 0;
        double lower[3] = {INFINITY, INFINITY, INFINITY};
        double upper[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (int i = 0; i < npair; ++i) {
                int bin = bits(pairs[i].density) >> SHIFT;
                bins[bin] += pairs[i].density;
                for (int k = 0; k < 3; ++k) {
                        lower[k] = std::min(lower[k], pairs[i].r[k]);
                        upper[k] = std::max(upper[k], pairs[i].r[k]);
                }
                low = std::min(low, bin);
                high = std::max(high, bin);
        }
        for (int k = low+1; k <= high; ++k) bins[k] += bins[k-1];
        double grid[3];
        for (int k = 0; k < 3; ++k)
                grid[k] = upper[k] > lower[k] ? 4. / (upper[k]-lower[k]) : 0.;
        int first = high+1, key_lo = INT32_MAX, key_hi = 0;
        for (int i = 0; i < npair; ++i) {
                int lo = low, hi = high+1;
                while (lo < hi) {
                        int mid = (lo + hi) / 2;
                        if (pairs[i].bound * bins[mid] < budget)
                                lo = mid+1;
                        else
                                hi = mid;
                }
                int dbin = bits(pairs[i].density) >> SHIFT;
                int bbin = bits(pairs[i].bound) >> SHIFT;
                // Typical density norms are about 2^-10 times the AO bound.
                // Promote strong sources as well as sensitive output pairs.
                int priority = std::max(bbin, dbin + 10*8);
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
        auto counts = std::make_unique<int[]>(nkeys + 2*(lmax+1)*width);
        std::unique_ptr<MDPair[]> sorted(new MDPair[nactive]);
        for (int i = 0; i < nactive; ++i) {
                counts[pairs[i].l*stride + key_hi-pairs[i].priority]++;
        }
        for (int i = 1; i < nkeys; ++i) counts[i] += counts[i-1];
        for (int i = nactive-1; i >= 0; --i) {
                sorted[--counts[pairs[i].l*stride + key_hi-pairs[i].priority]] = pairs[i];
        }
        int *ends = counts.get() + nkeys;
        pairs = std::move(sorted);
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
        int nidx = 0;
        for (int a = 4; a <= lmax; ++a)
        for (int b = 0; b <= a; ++b)
                if (groups[a].count && groups[b].count)
                        nidx += groups[a].nf*groups[b].nf;
        std::unique_ptr<uint16_t[]> index;
        if (nidx) {
                index.reset(new uint16_t[nidx]);
                uint16_t *ptr = index.get();
                for (int a = 4; a <= lmax; ++a)
                for (int b = 0; b <= a; ++b)
                        if (groups[a].count && groups[b].count) {
                                groups[a].index[b] = ptr;
                                make_index(ptr, a, b);
                                ptr += groups[a].nf*groups[b].nf;
                        }
        }
        nthreads = std::min(nthreads, std::max(1, nactive/16));
        size_t scratch = 2*(hermite_count(2*lmax) + groups[lmax].nf);
        // C++17 new honors the vector type's alignment. Only the thread-local
        // ket accumulators must be zeroed before entering the row kernels.
        std::unique_ptr<Vec[]> packed(new Vec[nvec + 4*nblock]);
        auto ket_j = std::make_unique<Vec[]>(nvec*nthreads);
        std::unique_ptr<Vec[]> buf(new Vec[scratch*nthreads]);

        // Consecutive SIMD blocks hold inverse exponent, center and Hermite density.
        Vec *ptr = packed.get();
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
                                MDPair *p = pairs.get() + g->start + std::min(i+lane, g->count-1);
                                ptr[0][lane] = p->a;
                                for (int k = 0; k < 3; ++k) ptr[k+1][lane] = p->r[k];
                                for (int k = 0; k < g->nf; ++k)
                                        ptr[k+4][lane] = i+lane < g->count ? g->sign[k]*rho[p->loc+k] : 0.;
                        }
                        ptr += g->nf+4;
                }
        }

        // Every bra has one owner. Ket updates use a private buffer per thread.
        // Consecutive rows share the same ket group and contraction code.
        enum { ROW_BLOCK = 8 };
#pragma omp parallel for num_threads(nthreads) schedule(dynamic)
        for (int start = 0; start < nactive; start += ROW_BLOCK) {
                int tid = omp_get_thread_num();
                int end = std::min(start + ROW_BLOCK, nactive);
                for (int l = 0; l <= pairs[end-1].l; ++l) {
                        PairGroup *g = groups + l;
                        for (int i = std::max(start, g->start); i < end; ++i) {
                                MDPair *p = pairs.get() + i;
                                int last = i - g->start;
                                int offset = 2*l*width;
                                int to_ket = p->dbin < first ? 0 : ends[offset + width + p->dbin-first];
                                int to_bra = ends[offset + p->bin-first];
                                int lo = std::min(last+1, std::max(to_ket, to_bra));
                                if (lo)
                                        MD_j_row(p, l, lo, last, g->data, ket_j.get()+tid*nvec+g->offset,
                                                 rho, jvec.get(), buf.get()+tid*scratch, groups[p->l].index[l]);
                        }
                }
        }

#pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int i = 0; i < nactive; ++i) {
                MDPair *p = pairs.get() + i;
                PairGroup *g = groups + p->l;
                int j = i - g->start;
                Vec *src = ket_j.get() + g->offset + j/kSimdW*g->nf;
                for (int k = 0; k < g->nf; ++k) {
                        double sum = 0.;
                        for (int t = 0; t < nthreads; ++t) sum += src[k+t*nvec][j%kSimdW];
                        jvec[p->loc+k] = (jvec[p->loc+k] + g->sign[k]*sum) * p->scale;
                }
        }
        // A higher-order product can become the new parent of an earlier group.
        for (int i = nmerged-1; i >= 0; --i) transfer_pair(merged[i], jvec.get(), 0);
        jengine_dot_Et(vj, jvec.get(), rows.data(), ao_loc, bas, nbas, env, nthreads);
        return 0;
} catch (const std::bad_alloc&) {
        return -1;
}

} // namespace MD_SIMD
