"""Kohn-Sham XC energy derivatives."""

import ctypes

import numpy as np
from pyscf.dft import numint as _ni
from pyscf.grad import rks

from pyscf_boost.dft._patch import _OriginalNumInt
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
    if grids.weights is None:
        grids.build()

    functional, xc_args = _cached_functional(xc_code, nspin)
    nc = _XC_FIELDS[functional.xc_type]
    ranks, factors_ptr = _dm_factors(dms, nspin)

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


def get_nlc_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                              max_memory=2000, verbose=None):
    """Return (dE_VV10/dR, 0) including grid motion and weight response.

    The (natm, 3) derivative is at fixed real symmetric AO density. For
    unrestricted inputs, VV10 depends on the sum of both spin densities.
    """
    dm = np.asarray(dms).reshape(-1, mol.nao, mol.nao)
    assert len(dm) in (1, 2) and hermi == 1
    dm = dm[0] if len(dm) == 1 else dm[0] + dm[1]

    # Boosted NumInt lacks the AO and density evaluators used by PySCF.
    ref = _OriginalNumInt()
    ref.cutoff = ni.cutoff
    grad, vmat = rks.get_nlc_vxc_full_response(
        ref, mol, grids, xc_code, dm, relativity, hermi, max_memory, verbose)
    # PySCF differentiates one AO factor and leaves the NLC coefficient out.
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        grad[ia] += 2 * np.einsum('xij,ji->x', vmat[:, p0:p1], dm[:, p0:p1])
    return grad * ni.nlc_coeff(xc_code)[0][1], 0
