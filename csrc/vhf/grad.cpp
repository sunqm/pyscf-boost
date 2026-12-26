#include <algorithm>
#include <cstddef>
#include <vector>

using Intor = int(double*, int*, int*, int*, int, int*, int, double*, void*, double*);

// Contract libcint int2e_ip1 blocks directly into the gradient of the atom
// carrying shell i. The input density matrices are real and symmetric.
extern "C" __attribute__((visibility("default")))
void jk_energy_per_atom(double* grad, const double* dm, int nspin,
                        double j_factor, double k_factor, const int* loc,
                        int* atm, int natm, int* bas, int nbas, double* env,
                        Intor* intor, void* opt) {
    const size_t nao = loc[nbas];
    const size_t stride = nao * nao;
    const double* total = dm;
    std::vector<double> sum;
    if (nspin == 2 && j_factor != 0) {
        sum.resize(stride);
        for (size_t p = 0; p < stride; ++p)
            sum[p] = dm[p] + dm[stride + p];
        total = sum.data();
    }

    int cache_size = 0;
    size_t dim = 0;
    for (int s = 0; s < nbas; ++s) {
        int shls[] = {s, s, s, s};
        dim = std::max(dim, size_t(loc[s+1] - loc[s]));
        cache_size = std::max(cache_size, intor(nullptr, nullptr, shls, atm, natm,
                                               bas, nbas, env, nullptr, nullptr));
    }

    #pragma omp parallel reduction(+:grad[:3*natm])
    {
        std::vector<double> cache(cache_size);
        std::vector<double> eri(3 * dim * dim * dim * dim);
        #pragma omp for collapse(2) schedule(dynamic)
        for (int a = 0; a < nbas; ++a)
        for (int b = 0; b < nbas; ++b) {
            double* g = grad + 3 * bas[8*a];
            for (int c = 0; c < nbas; ++c)
            for (int d = 0; d <= c; ++d) {
                int shls[] = {a, b, c, d};
                if (!intor(eri.data(), nullptr, shls, atm, natm, bas, nbas,
                           env, opt, cache.data())) continue;

                // libcint stores i fastest, followed by j, k, l and xyz.
                const size_t n = size_t(loc[a+1]-loc[a]) * (loc[b+1]-loc[b])
                               * (loc[c+1]-loc[c]) * (loc[d+1]-loc[d]);
                size_t p = 0;
                for (int l = loc[d]; l < loc[d+1]; ++l)
                for (int k = loc[c]; k < loc[c+1]; ++k)
                for (int j = loc[b]; j < loc[b+1]; ++j)
                for (int i = loc[a]; i < loc[a+1]; ++i, ++p) {
                    // Include the swapped ket for distinct shells.
                    double w = j_factor * total[j*nao+i] * total[l*nao+k];
                    if (c != d) w *= 2;
                    for (int s = 0; s < nspin; ++s) {
                        const double* D = dm + s*stride;
                        double x = D[k*nao+j] * D[l*nao+i];
                        if (c != d) x += D[l*nao+j] * D[k*nao+i];
                        w -= k_factor * x;
                    }
                    // Nuclear derivative is -ip1. Four equivalent centers
                    // and the energy prefactor of 1/2 give a factor of two.
                    for (int xyz = 0; xyz < 3; ++xyz)
                        g[xyz] -= 2 * w * eri[xyz*n+p];
                }
            }
        }
    }
}
