"""Kohn-Sham XC energy derivatives."""

import ctypes

import numpy as np
from pyscf.dft import numint as _ni
from pyscf.grad import rks

from pyscf_boost.dft.gen_grid import _make_radii_adjust_table, libdft
from pyscf_boost.dft.numint import _XC_FIELDS, _cached_functional, _check_inputs, _dm_factors
from . import rhf


def _exc_response(ni, mol, grids, xc_code, dms, hermi, grid_response):
    """Return the per-atom semilocal XC gradient for an RKS or UKS density."""
    _check_inputs(ni, mol, grids, xc_code, dms, hermi)
    nspin = 1 if dms.ndim == 2 else 2
    functional, xc_args = _cached_functional(xc_code, nspin)
    nc = _XC_FIELDS[functional.xc_type]
    ranks, factors_ptr = _dm_factors(dms, nspin)
    args = _grad_args(ni, mol, grids, dms, ranks, factors_ptr, grid_response)
    grad = np.empty((mol.natm, 3))
    pos, table = grids._ao_norms
    libdft.dft_grad_xc(nspin, nc, *args, *xc_args, pos.ctypes, table.ctypes, grad.ctypes)
    return grad


def _grad_args(ni, mol, grids, dm, ranks, factors_ptr, grid_response):
    if grids.weights is None:
        grids.build()
    atoms = mol.atom_coords()
    adjust = _make_radii_adjust_table(mol, mol.natm, grids.radii_adjust, grids.atomic_radii)
    return (
        int(mol.cart), mol.natm, mol.nbas,
        mol._atm.ctypes, mol._bas.ctypes, mol._env.ctypes,
        mol.ao_loc_nr().ctypes, dm.ctypes, ranks, factors_ptr,
        grids.size, grids._panels.ctypes, grids.weights.ctypes,
        grids._atm_idx.ctypes if grid_response else None,
        grids._screen.ctypes, grids._overlap.ctypes,
        _ni.NBINS, ctypes.c_double(grids.cutoff), ctypes.c_double(ni.cutoff),
        atoms.ctypes, adjust.ctypes,
    )


def _nlc_response(ni, mol, grids, xc_code, dms, hermi, grid_response):
    """Return the per-atom VV10 gradient for an RKS or UKS density."""
    _check_inputs(ni, mol, grids, xc_code, dms, hermi)

    ((bvv, cvv), fac), = ni.nlc_coeff(xc_code)
    nlc = (ctypes.c_double * 2)(bvv, cvv)

    nspin = 1 if dms.ndim == 2 else 2
    dm = dms if nspin == 1 else dms[0] + dms[1]
    ranks, factors_ptr = _dm_factors(dms, nspin, spin_sum=True)
    args = _grad_args(ni, mol, grids, dm, ranks, factors_ptr, grid_response)
    grad = np.empty((mol.natm, 3))
    pos, table = grids._ao_norms
    libdft.dft_grad_vv10(*args, nlc, int(ni.vv10_interpolation),
                         pos.ctypes, table.ctypes, grad.ctypes)
    return grad * fac


class Gradients(rks.Gradients):
    """Restricted Kohn-Sham nuclear gradients."""

    get_veff = NotImplemented
    grad_elec = rhf.Gradients.grad_elec

    def energy_ee(self, mol, dm):
        mf = self.base
        ni = mf._numint
        grids = self.grids if self.grids is not None else mf.grids
        de = _exc_response(ni, mol, grids, mf.xc, dm, hermi=1,
                           grid_response=self.grid_response)
        if mf.do_nlc():
            xc = mf.xc if ni.is_nlc(mf.xc) else mf.nlc
            nlcgrids = self.nlcgrids if self.nlcgrids is not None else mf.nlcgrids
            de += _nlc_response(ni, mol, nlcgrids, xc, dm, hermi=1,
                                grid_response=self.grid_response)
        omega, lr, sr = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        de += rhf.Gradients.energy_ee(self, mol, dm, omega=omega,
                                      lr_factor=lr if omega else sr, sr_factor=sr)
        return de
