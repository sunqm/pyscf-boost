"""Kohn-Sham XC energy derivatives."""

import ctypes

import numpy as np
from pyscf import lib
from pyscf.dft import numint as _ni
from pyscf.grad import rks
from pyscf.gto import ANG_OF

from pyscf_boost.dft._patch import _OriginalNumInt
from pyscf_boost.dft.gen_grid import Grids, _make_radii_adjust_table, libdft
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


def _nlc_factors(dms, dm):
    """Pack tagged orbitals as one factor of the total density."""
    coeff = getattr(dms, 'mo_coeff', None)
    occ = getattr(dms, 'mo_occ', None)
    if coeff is None or occ is None or np.iscomplexobj(coeff):
        return _dm_factors(dm, 1)

    occ = np.asarray(occ)
    nspin = 1 if coeff[0].ndim == 1 else 2
    if nspin == 1 and occ.ndim == 2:  # Shared ROHF orbitals
        occ = occ.sum(axis=0)
    if 2 * np.count_nonzero(occ > 0) >= dm.shape[0]:
        return _dm_factors(dm, 1)

    tagged = lib.tag_array(dm, mo_coeff=np.asarray(coeff, dtype=np.float64), mo_occ=occ)
    ranks, factors = _dm_factors(tagged, nspin)
    # Beta rows immediately follow alpha in the packed buffer.
    ranks[0] += ranks[1]
    return ranks, factors


def get_nlc_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                              max_memory=2000, verbose=None):
    """Return (dE_VV10/dR, 0) including grid motion and weight response.

    The (natm, 3) derivative is at fixed real symmetric AO density. For
    unrestricted inputs, VV10 depends on the sum of both spin densities.
    Native grids use a mixed-precision fit of the VV10 pair kernel.
    """
    dm = np.asarray(dms).reshape(-1, mol.nao, mol.nao)
    assert len(dm) in (1, 2) and hermi == 1
    dm = dm[0] if len(dm) == 1 else dm[0] + dm[1]

    nlc_coefs = ni.nlc_coeff(xc_code)
    if len(nlc_coefs) != 1:
        raise NotImplementedError('Additive NLC')
    (bvv, cvv), fac = nlc_coefs[0]

    if isinstance(grids, Grids) and mol._bas[:, ANG_OF].max(initial=0) <= 6:
        dm = np.ascontiguousarray(dm, dtype=np.float64)
        ranks, factors_ptr = _nlc_factors(dms, dm)
        args = _grad_args(ni, mol, grids, dm, ranks, factors_ptr)
        grad = np.empty((mol.natm, 3))
        pos, table = grids._ao_norms
        nlc = (ctypes.c_double * 2)(bvv, cvv)
        libdft.dft_grad_vv10(*args, nlc, pos.ctypes, table.ctypes, grad.ctypes)
        return grad * fac, 0

    # PySCF grids and shells outside the native AO evaluator's range.
    ref = _OriginalNumInt()
    ref.cutoff = ni.cutoff
    grad, vmat = rks.get_nlc_vxc_full_response(
        ref, mol, grids, xc_code, dm, relativity, hermi, max_memory, verbose)
    # PySCF differentiates one AO factor and leaves the NLC coefficient out.
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        grad[ia] += 2 * np.einsum('xij,ji->x', vmat[:, p0:p1], dm[:, p0:p1])
    return grad * fac, 0
