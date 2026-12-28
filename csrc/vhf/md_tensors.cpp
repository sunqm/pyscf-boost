#include <array>
#include <cfloat>
#include "md_r.h"

namespace md {

// Order k stores hermite_count(k)-1 offsets because the constant term
// comes directly from Boys. Summing these lengths for 1 <= k < l gives
// binomial(l+3,4)-l. Only the second recurrence term needs a lookup.
// The first term has consecutive offsets along each of z, y and x.
constexpr int index_start(int l) { return l*(l+1)*(l+2)*(l+3)/24 - l; }

inline constexpr auto prev_index = [] {
        std::array<uint16_t, index_start(md::max_r_order+1)> indices{};
        int i = 0;
        for (int l = 1; l <= md::max_r_order; ++l)
        for (int x = 0; x <= l; ++x)
        for (int y = 0; y <= l-x; ++y)
        for (int z = 0; z <= l-x-y; ++z) {
                if (x+y+z == 0) continue;
                if (x > 1) indices[i] = md::hermite_offset(l-1,x-2,y,z);
                else if (!x && y > 1) indices[i] = md::hermite_offset(l-1,0,y-2,z);
                else if (!x && !y && z > 1) indices[i] = z-2;
                ++i;
        }
        return indices;
}();

} // namespace md

namespace MD_SIMD {

// Extra precision keeps the highest derivatives accurate. Recur down
// from the positive series below the order and up from F0 above it.
static void high_boys(double *out, long double t, int l)
{
        long double e = .5L * std::exp(-t);
        if (t < l + .5L) {
                long double term = e / (l + .5L);
                long double f = term;
                for (int k = 1; term > f * LDBL_EPSILON; ++k) {
                        term *= t / (l + k + .5L);
                        f += term;
                }
                out[l] = f;
                for (int m = l; m > 0; --m) {
                        f = (e + t*f) / (m - .5L);
                        out[m-1] = f;
                }
        } else {
                long double x = std::sqrt(t);
                long double f = .88622692545275801365L * std::erf(x) / x;
                out[0] = f;
                for (int m = 1; m <= l; ++m) {
                        f = ((m - .5L)*f - e) / t;
                        out[m] = f;
                }
        }
}

static void eval_boys_simd(Vec *boys, int l, Vec a, Vec fac, Vec *rpq)
{
        Vec t = a * (rpq[0]*rpq[0] + rpq[1]*rpq[1] + rpq[2]*rpq[2]);
        switch (l) {
        case 5: eval_boys<5>(t, boys); break;
        case 6: eval_boys<6>(t, boys); break;
        case 7: eval_boys<7>(t, boys); break;
        case 8: eval_boys<8>(t, boys); break;
        case 9: eval_boys<9>(t, boys); break;
        case 10: eval_boys<10>(t, boys); break;
        case 11: eval_boys<11>(t, boys); break;
        case 12: eval_boys<12>(t, boys); break;
        default:
                // Total orders above 12 exceed the shared SIMD table.
                for (int lane = 0; lane < kSimdW; ++lane) {
                        double tmp[md::max_r_order+1];
                        high_boys(tmp, t[lane], l);
                        for (int i = 0; i <= l; ++i) boys[i][lane] = tmp[i];
                }
        }
        boys[0] *= fac;
        for (int i = 1; i <= l; ++i) {
                fac *= -2. * a;
                boys[i] *= fac;
        }
}

static void iter_Rt_n_simd(Vec *out, Vec *Rt, Vec rx, Vec ry, Vec rz, int l)
{
        out++;
        const auto *p1 = md::prev_index.data() + md::index_start(l);
        int t, u, v, i, k;
        k = 0;
        i = 0;
#pragma GCC ivdep
        for (v = 0; v < l; v++) {
                out[k] = rz * Rt[i] + v * Rt[p1[k]];
                k++; i++;
        }
        i = 0;
        for (u = 0; u < l; u++) {
#pragma GCC ivdep
        for (v = 0; v < l-u; v++) {
                out[k] = ry * Rt[i] + u * Rt[p1[k]];
                k++; i++;
        } }
        i = 0;
        for (t = 0; t < l; t++) {
                // corresponding to the nested loops
                // for (u = 0; u < l-t; u++) for (v = 0; v < l-t-u; v++)
                int uv;
#pragma GCC ivdep
                for (uv = 0; uv < (l-t) * (l-t+1) / 2; uv++) {
                        out[k] = rx * Rt[i] + t * Rt[p1[k]];
                        k++; i++;
                }
        }
}

void get_R_tensor_simd(Vec *Rt, int l, Vec a, Vec fac, Vec *rpq, Vec *buf)
{
        // The fixed kernels handle orders 0 through 4.
        Vec boys[md::max_r_order+1];
        eval_boys_simd(boys, l, a, fac, rpq);
        if (l == 5) return recurrence<5>(Rt, boys, rpq);

        // Start with the same unrolled steps as the fixed kernels.
        // Each additional order swaps buffers, ending in the caller's Rt.
        if (l % 2) std::swap(buf, Rt);
        recurrence<6>(Rt, boys+l-6, rpq);
        for (int n = 7; n <= l; ++n) {
                std::swap(buf, Rt);
                Rt[0] = boys[l-n];
                iter_Rt_n_simd(Rt, buf, rpq[0], rpq[1], rpq[2], n);
        }
}

} // namespace MD_SIMD
