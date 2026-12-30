"""Kohn-Sham XC energy derivatives."""

import ctypes

import numpy as np
from pyscf.dft import numint as _ni

from pyscf_boost.dft.gen_grid import _make_radii_adjust_table, libdft
from pyscf_boost.dft.numint import _XC_FIELDS, _cached_functional, _check_inputs, _dm_factors


def get_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                          max_memory=2000, verbose=None):
    """Return (dExc/dR, 0) for a single symmetric C-contiguous FP64 RKS density.

    The (natm, 3) derivative includes grid weights, grid motion and both
    AO factors at fixed density matrix, matching GPU4PySCF's convention.
    """
    assert dms.ndim == 2
    return _exc_full_response(ni, mol, grids, xc_code, dms, hermi, nspin=1)


def _exc_full_response(ni, mol, grids, xc_code, dms, hermi, nspin):
    _check_inputs(ni, mol, grids, xc_code, dms, hermi)
    functional, xc_args = _cached_functional(xc_code, nspin)
    nc = _XC_FIELDS[functional.xc_type]
    ranks, factors_ptr = _dm_factors(dms, nspin)
    args = _grad_args(ni, mol, grids, dms, ranks, factors_ptr)
    grad = np.empty((mol.natm, 3))
    pos, table = grids._ao_norms
    libdft.dft_grad_xc(nspin, nc, *args, *xc_args, pos.ctypes, table.ctypes, grad.ctypes)
    return grad, 0


def _grad_args(ni, mol, grids, dm, ranks, factors_ptr):
    if grids.weights is None:
        grids.build()
    atoms = mol.atom_coords()
    adjust = _make_radii_adjust_table(mol, mol.natm, grids.radii_adjust, grids.atomic_radii)
    return (
        int(mol.cart), mol.natm, mol.nbas,
        mol._atm.ctypes, mol._bas.ctypes, mol._env.ctypes,
        mol.ao_loc_nr().ctypes, dm.ctypes, ranks, factors_ptr,
        grids.size, grids._panels.ctypes, grids.weights.ctypes, grids._atm_idx.ctypes,
        grids._screen.ctypes, grids._overlap.ctypes,
        _ni.NBINS, ctypes.c_double(grids.cutoff), ctypes.c_double(ni.cutoff),
        atoms.ctypes, adjust.ctypes,
    )


def get_nlc_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                              max_memory=2000, verbose=None):
    """Return (dE_VV10/dR, 0) including grid motion and weight response.
    """
    _check_inputs(ni, mol, grids, xc_code, dms, hermi)

    nlc_coefs = ni.nlc_coeff(xc_code)
    (bvv, cvv), fac = nlc_coefs[0]
    nlc = (ctypes.c_double * 2)(bvv, cvv)

    nspin = 1 if dms.ndim == 2 else 2
    dm = dms if nspin == 1 else dms[0] + dms[1]
    ranks, factors_ptr = _dm_factors(dms, nspin, spin_sum=True)
    args = _grad_args(ni, mol, grids, dm, ranks, factors_ptr)
    grad = np.empty((mol.natm, 3))
    pos, table = grids._ao_norms
    libdft.dft_grad_vv10(*args, nlc, int(ni.vv10_interpolation),
                         pos.ctypes, table.ctypes, grad.ctypes)
    return grad * fac, 0
