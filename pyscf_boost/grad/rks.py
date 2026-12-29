"""Kohn-Sham XC energy derivatives."""

import ctypes

import numpy as np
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
    return _exc_full_response(ni, mol, grids, xc_code, dms, hermi, nspin=1)


def _dm_factor(mo_coeff, mo_occ, out=None):
    nao = mo_coeff.shape[0]
    idx = np.flatnonzero(mo_occ > 0)
    out = np.ndarray((len(idx), nao), dtype=np.float64, buffer=out)
    # Write L.T directly into this spin's rows, with D = L L.T.
    np.take(np.asarray(mo_coeff.T, dtype=np.float64), idx, axis=0, out=out, mode='clip')
    out *= np.sqrt(mo_occ[idx, None])
    return out


def _exc_full_response(ni, mol, grids, xc_code, dms, hermi, nspin):
    _check_inputs(ni, mol, grids, xc_code, dms, hermi)
    if grids.weights is None:
        grids.build()

    functional, xc_args = _cached_functional(xc_code, nspin)
    nc = _XC_FIELDS[functional.xc_type]
    # PySCF attaches the orbitals to the original array, not its spin slices.
    coeff = getattr(dms, 'mo_coeff', None)
    occ = getattr(dms, 'mo_occ', None)
    ranks = (ctypes.c_int * 2)()
    if coeff is None or occ is None:
        factors = None
    elif nspin == 1:
        factors = _dm_factor(coeff, occ)
        ranks[0] = len(factors)
    else:
        factors = np.empty((occ[0].size + occ[1].size, dms.shape[-1]))
        ranks[0] = len(_dm_factor(coeff[0], occ[0], out=factors))
        ranks[1] = len(_dm_factor(coeff[1], occ[1], out=factors[ranks[0]:]))
    factors_ptr = factors.ctypes if sum(ranks) > 0 else None

    ao_loc = mol.ao_loc_nr()
    atoms = mol.atom_coords()
    adjust = _make_radii_adjust_table(mol, mol.natm, grids.radii_adjust, grids.atomic_radii)
    grad = np.empty((mol.natm, 3), dtype=np.float64)

    pos, table = grids._ao_norms
    libdft.dft_grad_xc(
        nspin, nc, int(mol.cart), mol.natm, mol.nbas,
        mol._atm.ctypes, mol._bas.ctypes, mol._env.ctypes,
        ao_loc.ctypes, dms.ctypes, ranks, factors_ptr,
        grids.size, grids._panels.ctypes, grids.weights.ctypes, grids._atm_idx.ctypes,
        grids._screen.ctypes, grids._overlap.ctypes,
        _ni.NBINS, ctypes.c_double(grids.cutoff), ctypes.c_double(ni.cutoff),
        atoms.ctypes, adjust.ctypes, *xc_args, pos.ctypes, table.ctypes, grad.ctypes,
    )
    return grad, 0
