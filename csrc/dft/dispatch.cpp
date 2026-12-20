#include "../common/cpu_isa.h"
#include "dispatch.h"
#include <cstdint>

extern "C" int dft_panel_size() {
    return DFT_PANEL_SIZE;
}

// Only these baseline entry points are exported. Keep the two kernel
// declarations and their public wrapper on the same C ABI.
#define DFT_DISPATCH(result, name, params, args) \
    extern "C" result dft_avx2_##name params; \
    extern "C" result dft_avx512_##name params; \
    extern "C" result dft_##name params { \
        if (boost_get_isa() == 2) return dft_avx512_##name args; \
        return dft_avx2_##name args; \
    }

DFT_DISPATCH(void, hilbert_sort,
    (int ng, const double *coords, const double *origin, double scale, int32_t *order_out),
    (ng, coords, origin, scale, order_out))

DFT_DISPATCH(void, screen_panels,
    (Factor factor, int cart, int nbas, const int *atm, const int *bas, const double *env,
     int n_panels, const double *panels, int bins, double cutoff, uint8_t *mask),
    (factor, cart, nbas, atm, bas, env, n_panels, panels, bins, cutoff, mask))

DFT_DISPATCH(int, build_native_grid,
    (Factor factor, int cart, int nbas, const int *atm, const int *bas, const double *env,
     int bins, double grid_cutoff, int n, int ng, const double *u_xyz, const double *u_vol,
     int n_uelem, int n_uang, const double *rad_all, const double *rw_all,
     const int *ang_id_all, const int *uelem_rad_off, const int *uelem_u_off,
     const double *uang_xyzw, const int *uang_off, const int *atom_u_off,
     const int *atom_grid_off, const double *atoms, const double *adjust, double *panels_out,
     double *weights_out, uint8_t *screen_out, double *coords_out),
    (factor, cart, nbas, atm, bas, env, bins, grid_cutoff, n, ng, u_xyz, u_vol, n_uelem,
     n_uang, rad_all, rw_all, ang_id_all, uelem_rad_off, uelem_u_off, uang_xyzw, uang_off,
     atom_u_off, atom_grid_off, atoms, adjust, panels_out, weights_out, screen_out, coords_out))

DFT_DISPATCH(int, gather_weights,
    (int n, double cutoff, const double *xyz, const double *weights, const int *index,
     const double *panels, double *out),
    (n, cutoff, xyz, weights, index, panels, out))

DFT_DISPATCH(void, widths,
    (int nb, int nbas, int bins, const int *loc, const uint8_t *mask, int *lowest, int *width),
    (nb, nbas, bins, loc, mask, lowest, width))

DFT_DISPATCH(void, bounds,
    (int nbas, const int *loc, const double *dm, double *out),
    (nbas, loc, dm, out))

DFT_DISPATCH(void, mask_dm,
    (int nbas, const int *loc, const uint8_t *pairs, const double *dm, double *out),
    (nbas, loc, pairs, dm, out))

DFT_DISPATCH(void, finish_v,
    (int nbas, int copies, const int *loc, const uint8_t *pairs, double *v),
    (nbas, copies, loc, pairs, v))

DFT_DISPATCH(void, integrate,
    (int nc, int nb, int nao, int copies, const int *widths, int local_id, int ns, int dbins,
     int vbins, double scale, int max_width, double *dms, double *vs,
     Spherical c2s, Factor factor, Eval eval, int nbas, int *atm, int *bas, double *env,
     int *loc, double *coords, uint8_t *mask, int *lowest, LDA lda, GGA gga, MGGA mgga,
     int nfn, void *const *xc, const int *nvar, const double *fac, double *weights, int size,
     double *totals, const double *prev_wv, double *next_wv),
    (nc, nb, nao, copies, widths, local_id, ns, dbins, vbins, scale, max_width, dms, vs,
     c2s, factor, eval, nbas, atm, bas, env, loc, coords, mask, lowest, lda, gga, mgga, nfn,
     xc, nvar, fac, weights, size, totals, prev_wv, next_wv))
