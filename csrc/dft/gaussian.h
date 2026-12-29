#pragma once
#include "dispatch.h"
#include <vector>

namespace DFT_SIMD {

// One full panel. xyz holds x, y, z and squared distance from the shell
// center. The two output strides are in doubles. Scratch belongs to the worker.
// A zero field stride requests just the values for LDA. When rad is supplied,
// retain radial factors for the gradient's Hessian contraction.
void eval_ao(
        double *out, int ao_stride, int field_stride, bool cart, int l,
        const double *xyz, const double *alpha, const double *coeff,
        int nprim, int nctr, std::vector<double> &scratch, double *rad = nullptr);

// eval_ao saves one block per contraction for contract_shell_deriv1.
// With a single primitive the explicit s through g kernels can recover
// both derivatives by multiplying by -2*alpha0 twice. The Cartesian
// kernels for l >= 2 and the h/i recurrence always read all three rows.
//
// Shell                                      Saved rows of B doubles
// !use_cartesian, l <= 4, nprim = nctr = 1   R
// otherwise                                  R, 2*dR/d(r^2), 4*d^2R/d(r^2)^2
static inline int shell_radial_size(bool cart, int l, int nprim, int nctr) {
    const bool use_cartesian = cart && l >= 2;
    if (!use_cartesian && l <= 4 && nprim == 1 && nctr == 1)
        return DFT_PANEL_SIZE;
    return 3 * nctr * DFT_PANEL_SIZE;
}

// For one shell, accumulate the point derivative per grid lane in grid_f*
// and its sum in atom_f*. The caller subtracts that sum at the AO center.
// All three angular kernels contract the Hessian with a vector directly,
// avoiding six stored second derivatives per AO and point.
void contract_shell_deriv1(
        bool is_mgga, bool cart, int l, const double *xyz,
        const double *rad, double alpha0, int nprim, int nctr,
        const double *T, const double *H, const double *wv,
        double &atom_fx, double &atom_fy, double &atom_fz,
        double *grid_fx, double *grid_fy, double *grid_fz,
        std::vector<double> &scratch);

} // namespace DFT_SIMD
