#include <array>
#include <cfloat>
#include "md_r.h"

namespace md {

// Offsets for the second term of the R recurrence at each order.
// The first term has consecutive offsets along each of z, y and x.
constexpr int index_start(int l) { return l*(l+1)*(l+2)*(l+3)/24 - l; }

inline constexpr auto prev_index = [] {
        std::array<uint16_t, index_start(4*jk::kMaxL+1)> indices{};
        int i = 0;
        for (int l = 1; l <= 4*jk::kMaxL; ++l)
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
                // Only total orders 13–24 exceed the shared SIMD table.
                for (int lane = 0; lane < kSimdW; ++lane) {
                        double tmp[4*jk::kMaxL+1];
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
        Vec boys[4*jk::kMaxL+1];
        eval_boys_simd(boys, l, a, fac, rpq);
        if (l % 2 == 0) std::swap(buf, Rt);
        buf[0] = boys[l];

        for (int n = 1; n <= l; n++) {
                Rt[0] = boys[l-n];
                switch (n) {
                case 1: iter_Rt_1_simd(Rt, buf, rpq[0], rpq[1], rpq[2]); break;
                case 2: iter_Rt_2_simd(Rt, buf, rpq[0], rpq[1], rpq[2]); break;
                case 3: iter_Rt_3_simd(Rt, buf, rpq[0], rpq[1], rpq[2]); break;
                case 4: iter_Rt_4_simd(Rt, buf, rpq[0], rpq[1], rpq[2]); break;
                case 5: iter_Rt_5_simd(Rt, buf, rpq[0], rpq[1], rpq[2]); break;
                case 6: iter_Rt_6_simd(Rt, buf, rpq[0], rpq[1], rpq[2]); break;
                default: iter_Rt_n_simd(Rt, buf, rpq[0], rpq[1], rpq[2], n);
                }
                std::swap(buf, Rt);
        }
}

} // namespace MD_SIMD
