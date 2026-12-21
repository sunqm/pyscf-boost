"""Restricted and unrestricted molecular numerical integration."""

import ctypes
from functools import lru_cache

import numpy as np
from pyscf.dft import libxc, numint as ni
from pyscf.gto import ANG_OF

from pyscf_boost.misc import load_library
from .gen_grid import PANEL_SIZE, Grids, libdft

_cached_functional = lru_cache(100)(libxc.XCFunctionalCache)
_XC_FIELDS = {'LDA': 1, 'GGA': 4, 'MGGA': 5}
_LOCAL_XC = {
    'PBE': (libxc.XC_CODES['GGA_X_PBE'], libxc.XC_CODES['GGA_C_PBE']),
    'PBE0': (libxc.XC_CODES['HYB_GGA_XC_PBEH'],),
    'R2SCAN': (libxc.XC_CODES['MGGA_X_R2SCAN'], libxc.XC_CODES['MGGA_C_R2SCAN']),
}


def _integrate_vxc(self, mol, grids, xc_code, dm, hermi, is_rks):
    assert mol._bas[:, ANG_OF].max() <= 6
    assert isinstance(grids, Grids), 'NumInt requires a native pyscf_boost grid'
    if grids.weights is None:
        grids.build()
    assert grids._panels is not None
    assert self.omega is None
    assert isinstance(xc_code, str)
    assert self.libxc is libxc
    assert hermi == 1

    ao_loc = mol.ao_loc_nr()
    cutoff = self.cutoff

    if is_rks:
        spin = 1
    else:
        spin = 2
    functional = _cached_functional(xc_code, spin-1)
    assert functional.xc_type in _XC_FIELDS
    nc = _XC_FIELDS[functional.xc_type]
    n = functional.nfunc
    variables = [_XC_FIELDS[libxc.xc_type(fid)] for fid in functional.fn_ids]

    local_id = 0
    ids = _LOCAL_XC.get(xc_code.upper())
    if ids is not None:
        local_id = int(ids[0])

    screen = grids._screen

    # A new geometry or grid layout replaces the AO screening table.
    # Keep separate input and output buffers so a failed call cannot publish
    # partially updated derivatives.
    history = vars(self).pop('_xc_matrix_cache', None)
    key = (xc_code, spin, nc, cutoff)
    prev_wv = prev_v = None
    if history is not None and history[0] is screen and history[1] == key:
        prev_wv = history[2].ctypes
        prev_v = history[3]
    del history
    next_wv = np.empty((len(screen), spin, nc, PANEL_SIZE))
    v = np.zeros_like(dm)
    # Electron counts in slots 0..spin-1 and total XC energy in slot 2.
    totals = np.zeros(3)
    libdft.dft_integrate(
        spin, nc, int(mol.cart), mol.nbas, mol._atm.ctypes, mol._bas.ctypes, mol._env.ctypes,
        ao_loc.ctypes, dm.ctypes, v.ctypes, grids.size, grids._panels.ctypes,
        grids.weights.ctypes, screen.ctypes, grids._overlap.ctypes, grids._vpairs.ctypes,
        ni.NBINS, ctypes.c_double(grids.cutoff),
        ctypes.c_double(cutoff), local_id,
        libxc._itrf.xc_lda_exc_vxc, libxc._itrf.xc_gga_exc_vxc, libxc._itrf.xc_mgga_exc_vxc,
        n, (ctypes.c_void_p*n)(*functional.xc_objs),
        (ctypes.c_int*n)(*variables), (ctypes.c_double*n)(*functional.facs),
        totals.ctypes, prev_wv, next_wv.ctypes)
    if prev_v is not None:
        v += prev_v
    # PySCF may modify the returned matrix in place when adding J/K.
    self._xc_matrix_cache = (screen, key, next_wv, v.copy())
    if is_rks:
        return totals[0], totals[2], v
    return totals[:spin], totals[2], v


def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None):
    assert dms.dtype == np.float64
    assert dms.ndim == 2
    return _integrate_vxc(self, mol, grids, xc_code, dms, hermi, is_rks=True)


def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None):
    assert dms.dtype == np.float64
    assert dms.ndim == 3 and dms.shape[0] == 2
    return _integrate_vxc(self, mol, grids, xc_code, dms, hermi, is_rks=False)


class NumInt(ni.NumInt):
    """Molecular RKS and UKS integration with PySCF's LibXC metadata queries."""

    nr_rks = nr_rks
    nr_uks = nr_uks

    nr_vxc = get_vxc = nr_fxc = get_fxc = NotImplemented
    nr_rks_fxc = nr_uks_fxc = nr_rks_fxc_st = NotImplemented
    nr_nlc_vxc = nr_sap = nr_sap_vxc = NotImplemented
    cache_xc_kernel = cache_xc_kernel1 = NotImplemented
    eval_xc = eval_xc1 = eval_xc_eff = NotImplemented
    make_mask = eval_ao = block_loop = NotImplemented
    eval_rho = eval_rho1 = eval_rho2 = _gen_rho_evaluator = NotImplemented
    get_rho = get_rho_with_derivatives = to_gpu = NotImplemented
