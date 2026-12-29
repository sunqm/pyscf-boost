"""Restricted Kohn-Sham XC energy derivatives."""

import ctypes

import numpy as np
from scipy.linalg.lapack import dpstrf
from pyscf.dft import numint as _ni

from pyscf_boost.dft.gen_grid import _make_radii_adjust_table, libdft
from pyscf_boost.dft.numint import _XC_FIELDS, _cached_functional, _check_inputs


def get_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                          max_memory=2000, verbose=None):
    """Return (dExc/dR, 0) for a single symmetric C-contiguous FP64 RKS density.

    The (natm, 3) derivative includes grid weights, grid motion and both
    AO factors at fixed density matrix, matching GPU4PySCF's convention.
    """
    assert dms.ndim == 2
    _check_inputs(ni, mol, grids, xc_code, dms, hermi)
    if grids.weights is None:
        grids.build()

    functional, xc_args = _cached_functional(xc_code, 1)
    nc = _XC_FIELDS[functional.xc_type]
    # A symmetric density need not be positive semidefinite. Use a
    # low-rank factor only if it reproduces the full matrix in FP64.
    chol, piv, rank, _ = dpstrf(dms, lower=True, tol=1e-14)
    factor = None
    if 0 < 3 * rank < dms.shape[0]:
        coeff = np.tril(chol[:, :rank])[np.argsort(piv)]
        if np.max(np.abs(dms - coeff @ coeff.T)) <= 1e-14:
            factor = np.ascontiguousarray(coeff.T).ctypes
    ao_loc = mol.ao_loc_nr()
    atoms = mol.atom_coords()
    adjust = _make_radii_adjust_table(mol, mol.natm, grids.radii_adjust, grids.atomic_radii)
    grad = np.empty((mol.natm, 3), dtype=np.float64)

    pos, table = grids._ao_norms
    libdft.dft_grad_rks(
        nc, int(mol.cart), mol.natm, mol.nbas,
        mol._atm.ctypes, mol._bas.ctypes, mol._env.ctypes,
        ao_loc.ctypes, dms.ctypes, rank, factor,
        grids.size, grids._panels.ctypes, grids.weights.ctypes, grids._atm_idx.ctypes,
        grids._screen.ctypes, grids._overlap.ctypes,
        _ni.NBINS, ctypes.c_double(grids.cutoff), ctypes.c_double(ni.cutoff),
        atoms.ctypes, adjust.ctypes, *xc_args, pos.ctypes, table.ctypes, grad.ctypes,
    )
    return grad, 0
