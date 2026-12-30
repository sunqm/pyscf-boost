#include "../common/cpu_isa.h"
#include "dispatch.h"
#include <cstdint>
#include <vector>

// Python sizes the panel buffers before dispatch. Both builds must agree
// on the panel size even though they process different SIMD widths.
extern "C" int dft_panel_size() {
    return DFT_PANEL_SIZE;
}

// Only these entry points use C linkage. Each selects the implementation
// once, before any panel work or OpenMP regions.

extern "C" int dft_build_native_grid(
        int cart, int nbas, const int *atm, const int *bas, const double *env,
        const int *shell_sizes, int bins, double grid_cutoff, int n, int ng,
        int n_elements, int n_angular_grids,
        const double *radial_coords, const double *radial_weights, const int *angular_grid_ids,
        const int *element_radial_offsets, const int *element_grid_offsets,
        const double *angular_coords_weights, const int *angular_offsets,
        const int *atom_element_ids, const int *atom_grid_offsets,
        const double *atoms, const double *adjust,
        double *panels_out, double *weights_out, int32_t *atm_idx_out,
        uint8_t *screen_out, int64_t *norm_offsets) {
    auto fn = boost_get_isa() == 2 ? dft_avx512::build_native_grid : dft_avx2::build_native_grid;
    return fn(cart, nbas, atm, bas, env, shell_sizes, bins, grid_cutoff, n, ng,
              n_elements, n_angular_grids, radial_coords, radial_weights, angular_grid_ids,
              element_radial_offsets, element_grid_offsets, angular_coords_weights, angular_offsets,
              atom_element_ids, atom_grid_offsets, atoms, adjust,
              panels_out, weights_out, atm_idx_out, screen_out, norm_offsets);
}

extern "C" void dft_integrate(
        int ns, int nc, int cart, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm, double *vs,
        int size, const double *coords, const double *weights, const uint8_t *mask,
        const double *overlap, const uint8_t *vpairs, int bins, double grid_cutoff,
        double cutoff, const int *ranks, const double *factors, LocalXC local_xc,
        LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc, const int *nvar,
        const double *fac, const int64_t *offsets, float *stats,
        double *totals, double *cache_v, const double *prev_wv, double *grid_fields) {
    auto integrate = boost_get_isa() == 2 ? dft_avx512::integrate : dft_avx2::integrate;
    bool imbalanced = false;
    integrate(ns, nc, cart, nbas, atm, bas, env, ao_loc, dm, vs,
              size, coords, weights, mask, overlap, vpairs, bins, grid_cutoff, cutoff,
              ranks, factors, local_xc, lda, gga, mgga, nfn, xc, nvar, fac, offsets, stats,
              totals, cache_v, prev_wv, grid_fields, nullptr, imbalanced);
}

extern "C" void dft_vv10(
        int cart, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm, double *vs,
        int size, const double *coords, const double *weights, const uint8_t *mask,
        const double *overlap, const uint8_t *vpairs, int bins, double grid_cutoff,
        double cutoff, const int64_t *offsets, float *stats, int n_nlc_terms, const double *params,
        int coarse_graining, double *totals, double *wv) {
    const bool avx512 = boost_get_isa() == 2;
    auto integrate = avx512 ? dft_avx512::integrate : dft_avx2::integrate;
    auto eval_vv10 = avx512 ? dft_avx512::eval_vv10 : dft_avx2::eval_vv10;
    auto store = avx512 ? dft_avx512::vv10_panel : dft_avx2::vv10_panel;

    // Both passes use spin-summed GGA fields and the same density screening
    // decision. Neither evaluates a semilocal functional or keeps matrix history.
    bool imbalanced = false;
    auto run = [&](const double *density_matrix, double *matrix, double *fields,
                   StorePanel *store_panel) {
        integrate(1, 4, cart, nbas, atm, bas, env, ao_loc, density_matrix, matrix,
                  size, coords, weights, mask, overlap, vpairs, bins, grid_cutoff, cutoff,
                  nullptr, nullptr, LocalXC::LibXC, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr,
                  offsets, stats, totals, vs, nullptr, fields, store_panel, imbalanced);
    };
    const int nb = (size + DFT_PANEL_SIZE - 1) / DFT_PANEL_SIZE;
    std::vector<double> rho(size_t(nb) * vv10_fields * DFT_PANEL_SIZE);
    run(dm, nullptr, rho.data(), store);
    eval_vv10(size, coords, weights, n_nlc_terms, params, rho.data(), wv, totals, coarse_graining);
    run(nullptr, vs, wv, nullptr);
}

extern "C" void dft_grad_xc(
        int ns, int nc, int cart, int natm, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm,
        const int *ranks, const double *factors,
        int size, const double *coords, const double *weights, const int32_t *atm_idx,
        const uint8_t *mask, const double *overlap, int bins, double grid_cutoff,
        double cutoff, const double *atoms, const double *adjust, LocalXC local_xc,
        LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc, const int *nvar,
        const double *fac, const int64_t *offsets, float *stats, double *grad_out) {
    auto fn = boost_get_isa() == 2 ? dft_avx512::grad_xc : dft_avx2::grad_xc;
    fn(ns, nc, cart, natm, nbas, atm, bas, env, ao_loc, dm, ranks, factors, size, coords, weights, atm_idx,
       mask, overlap, bins, grid_cutoff, cutoff, atoms, adjust, local_xc,
       lda, gga, mgga, nfn, xc, nvar, fac, offsets, stats, grad_out, nullptr);
}

extern "C" void dft_grad_vv10(
        int cart, int natm, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm,
        const int *ranks, const double *factors,
        int size, const double *coords, const double *weights, const int32_t *atm_idx,
        const uint8_t *mask, const double *overlap, int bins, double grid_cutoff,
        double cutoff, const double *atoms, const double *adjust, const double *nlc,
        int interpolate, const int64_t *offsets, float *stats, double *grad_out) {
    const VV10GradParams params{nlc[0], nlc[1], bool(interpolate)};
    auto fn = boost_get_isa() == 2 ? dft_avx512::grad_xc : dft_avx2::grad_xc;
    fn(1, 4, cart, natm, nbas, atm, bas, env, ao_loc, dm, ranks, factors, size, coords, weights, atm_idx,
       mask, overlap, bins, grid_cutoff, cutoff, atoms, adjust, LocalXC::LibXC,
       nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, offsets, stats, grad_out, &params);
}
