#include "../common/cpu_isa.h"
#include "dispatch.h"
#include <cstdint>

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
        double *panels_out, double *weights_out, uint8_t *screen_out, int64_t *norm_offsets) {
    auto fn = boost_get_isa() == 2 ? dft_avx512::build_native_grid : dft_avx2::build_native_grid;
    return fn(cart, nbas, atm, bas, env, shell_sizes, bins, grid_cutoff, n, ng,
              n_elements, n_angular_grids, radial_coords, radial_weights, angular_grid_ids,
              element_radial_offsets, element_grid_offsets, angular_coords_weights, angular_offsets,
              atom_element_ids, atom_grid_offsets, atoms, adjust,
              panels_out, weights_out, screen_out, norm_offsets);
}

extern "C" void dft_integrate(
        int ns, int nc, int cart, int nbas, const int *atm, const int *bas,
        const double *env, const int *ao_loc, const double *dm, double *vs,
        int size, const double *coords, const double *weights, const uint8_t *mask,
        const double *overlap, const uint8_t *vpairs, int bins, double grid_cutoff,
        double cutoff, LocalXC local_xc,
        LDA lda, GGA gga, MGGA mgga, int nfn, void *const *xc, const int *nvar,
        const double *fac, const int64_t *offsets, float *stats,
        double *totals, double *cache_v, const double *prev_wv, double *next_wv) {
    auto fn = boost_get_isa() == 2 ? dft_avx512::integrate : dft_avx2::integrate;
    fn(ns, nc, cart, nbas, atm, bas, env, ao_loc, dm, vs, size, coords, weights,
       mask, overlap, vpairs, bins, grid_cutoff, cutoff,
       local_xc, lda, gga, MGGA(mgga), nfn, xc, nvar, fac, offsets, stats,
       totals, cache_v, prev_wv, next_wv);
}
