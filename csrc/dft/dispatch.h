#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __AVX512F__
#define DFT_SIMD dft_avx512
#else
#define DFT_SIMD dft_avx2
#endif

constexpr int DFT_PANEL_SIZE = 64;

// PySCF normalizes the Cartesian s and p functions like their spherical
// counterparts. Higher Cartesian monomials have no angular prefactor.
constexpr double cart_normalization(int l) {
    // sqrt(1/(4*pi)), sqrt(3/(4*pi))
    return l == 0 ? 0.28209479177387814 : l == 1 ? 0.4886025119029199 : 1.;
}

using LDA = void (*)(const void*,size_t,const double*,double*,double*);
using GGA = void (*)(const void*,size_t,const double*,const double*,double*,double*,double*);
using MGGA = void (*)(const void*,size_t,const double*,const double*,const double*,
                       const double*,double*,double*,double*,double*,double*);

using BuildNativeGrid = int(
        int cart, int nbas, const int *atm, const int *bas, const double *env,
        const int *shell_sizes, int bins, double grid_cutoff, int n, int ng,
        int n_elements, int n_angular_grids,
        const double *radial_coords, const double *radial_weights, const int *angular_grid_ids,
        const int *element_radial_offsets, const int *element_grid_offsets,
        const double *angular_coords_weights, const int *angular_offsets,
        const int *atom_element_ids, const int *atom_grid_offsets,
        const double *atoms, const double *adjust,
        double *panels_out, double *weights_out, int32_t *atm_idx_out,
        uint8_t *screen_out, int64_t *norm_offsets);

// Matches _LOCAL_XC in numint.py.
enum class LocalXC : int { LibXC = 0, PBE, PBE0, B3LYP, R2SCAN, WB97MV, WB97X, WB97XD, WB97XV, CAMB3LYP };

// A density consumer can save additional fields while panel AOs are live.
using StorePanel = void(int panel, int matrix_nao, int active_nao,
                        const double *ao, const double *den, double *out);
constexpr int vv10_fields = 6;
using VV10 = void(int size, const double *coords, const double *weights, int n_nlc_terms,
                  const double *params, const double *rho, double *wv, double *totals,
                  bool group_points);

using Integrate = void(
        int ns, int nc, int cart, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm, double *vs,
        int size, const double *coords, const double *weights, const uint8_t *mask,
        const double *overlap, const uint8_t *vpairs, int bins, double grid_cutoff,
        double cutoff, const int *ranks, const double *factors, LocalXC local_xc,
        LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc, const int *nvar,
        const double *fac, const int64_t *offsets, float *stats,
        double *totals, double *cache_v, const double *prev_wv, double *fields,
        StorePanel *store_panel, bool &imbalanced);

struct VV10GradParams {
    double b, c;
    bool interpolate;
};

using GradXC = void(
        int ns, int nc, int cart, int natm, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm,
        const int *ranks, const double *factors,
        int size, const double *coords, const double *weights, const int32_t *atm_idx,
        const uint8_t *mask, const double *overlap, int bins, double grid_cutoff,
        double cutoff, const double *atoms, const double *adjust, LocalXC local_xc,
        LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc, const int *nvar,
        const double *fac, const int64_t *offsets, float *stats, double *grad_out,
        const VV10GradParams *nlc);

struct AONorm { float band, tail; };

namespace dft_avx2 {
BuildNativeGrid build_native_grid;
Integrate integrate;
StorePanel vv10_panel;
VV10 eval_vv10;
GradXC grad_xc;
}

namespace dft_avx512 {
BuildNativeGrid build_native_grid;
Integrate integrate;
StorePanel vv10_panel;
VV10 eval_vv10;
GradXC grad_xc;
}

namespace DFT_SIMD {
void pbe(int, double, const double *, const double *, double *, int);
void b3lyp(int, LocalXC, const double *, const double *, double *, int);
void wb97x(LocalXC, const double *, const double *, double *, int);
void wb97mv(const double *, const double *, const double *, double *, int ns);
void r2scan(int, const double *, const double *, const double *, double *, int);
void vv10_grad_weights(int natm, int size, const double *atoms, const double *coords,
                       const double *weights, const int32_t *atm_idx, const VV10GradParams *nlc,
                       double *rho_wv, double *dweight, double *thread_grads);
void eval_weights(LocalXC local_xc, LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc,
                  const int *nvar, const double *fac, int ns, int nc, int size,
                  const double *rho, const double *weights, double *exc, double *wv);
const AONorm *panel_norms(AONorm *record, int n, const double *ao, int nc);
}
