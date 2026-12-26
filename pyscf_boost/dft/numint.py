"""Restricted and unrestricted molecular numerical integration."""

import ctypes
from functools import lru_cache

import numpy as np
from pyscf.dft import libxc, numint as ni
from pyscf.gto import ANG_OF

from .gen_grid import PANEL_SIZE, Grids, libdft

_XC_FIELDS = {'LDA': 1, 'GGA': 4, 'MGGA': 5}
# LocalXC in dispatch.h reserves zero for LibXC.
_LOCAL_XC = {'pbe': 1, 'pbe0': 2, 'b3lyp': 3, 'r2scan': 4}


@lru_cache(100)
def _cached_functional(xc_code, spin):
    functional = libxc.XCFunctionalCache(xc_code, spin-1)
    assert functional.xc_type in _XC_FIELDS
    n = functional.nfunc
    variables = [_XC_FIELDS[libxc.xc_type(fid)] for fid in functional.fn_ids]
    args = (_LOCAL_XC.get(xc_code.lower(), 0),
            libxc._itrf.xc_lda_exc_vxc, libxc._itrf.xc_gga_exc_vxc, libxc._itrf.xc_mgga_exc_vxc,
            n, (ctypes.c_void_p*n)(*functional.xc_objs),
            (ctypes.c_int*n)(*variables), (ctypes.c_double*n)(*functional.facs))
    # The functional owns the LibXC objects referenced by the pointers in args.
    return functional, args


def _integrate_vxc(self, mol, grids, xc_code, dm, hermi, is_rks):
    assert mol._bas[:, ANG_OF].max(initial=0) <= 6
    assert isinstance(grids, Grids), 'NumInt requires a native pyscf_boost grid'
    if grids.weights is None:
        grids.build()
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
    functional, xc_args = _cached_functional(xc_code, spin)
    nc = _XC_FIELDS[functional.xc_type]
    screen = grids._screen
    key = (xc_code, spin, cutoff)
    prev_screen, prev_key, prev_wv, prev_v = getattr(self, '_xc_matrix_cache', (None,)*4)
    if prev_screen is not screen or prev_key != key:
        # Fresh build: allocate a new weighted-derivative history buffer and reuse
        # cache_v storage if its shape matches. C++ zero_lower_v/finish_v initializes
        # every entry of v and populates vpairs-eligible lower-triangle entries of cache_v.
        prev_wv_arg = None
        next_wv = np.empty((len(screen), spin, nc, PANEL_SIZE))
        cache_v = prev_v if (prev_v is not None and prev_v.shape == dm.shape) else np.empty(dm.shape, dtype=np.float64)
    else:
        # Incremental update: alias prev_wv and next_wv to update panel derivatives
        # in place without allocating a second full-grid buffer (75-335 MB on large
        # grids). cache_v stays separate from the returned v because PySCF may
        # modify v in place when adding J/K.
        prev_wv_arg = prev_wv.ctypes
        next_wv = prev_wv
        cache_v = prev_v
    v = np.empty(dm.shape, dtype=np.float64)
    # Electron counts in slots 0..spin-1 and total XC energy in slot 2.
    totals = np.zeros(3)
    pos, table = grids._ao_norms
    libdft.dft_integrate(
        spin, nc, int(mol.cart), mol.nbas, mol._atm.ctypes, mol._bas.ctypes, mol._env.ctypes,
        ao_loc.ctypes, dm.ctypes, v.ctypes, grids.size, grids._panels.ctypes,
        grids.weights.ctypes, screen.ctypes, grids._overlap.ctypes, grids._vpairs.ctypes,
        ni.NBINS, ctypes.c_double(grids.cutoff),
        ctypes.c_double(cutoff), *xc_args, pos.ctypes, table.ctypes,
        totals.ctypes, cache_v.ctypes, prev_wv_arg, next_wv.ctypes)
    # PySCF may modify the returned matrix in place when adding J/K.
    self._xc_matrix_cache = (screen, key, next_wv, cache_v)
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
