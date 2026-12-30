"""Restricted and unrestricted molecular numerical integration."""

import ctypes
from functools import lru_cache

import numpy as np
from pyscf.dft import libxc, numint as ni
from pyscf.gto import ANG_OF

from .gen_grid import PANEL_SIZE, Grids, libdft

_XC_FIELDS = {'LDA': 1, 'GGA': 4, 'MGGA': 5}
# LocalXC in dispatch.h reserves zero for LibXC.
_LOCAL_XC = {'pbe': 1, 'pbe0': 2, 'b3lyp': 3, 'r2scan': 4,
             'wb97m-v': 5, 'wb97mv': 5, 'wb97m_v': 5,
             'wb97x': 6, 'wb97x-d': 7, 'wb97xd': 7, 'wb97x_d': 7,
             'wb97x-v': 8, 'wb97xv': 8, 'wb97x_v': 8,
             'cam-b3lyp': 9, 'camb3lyp': 9, 'cam_b3lyp': 9}


@lru_cache(100)
def _cached_functional(xc_code, spin):
    local_xc = _LOCAL_XC.get(xc_code.lower(), 0)
    # Use the LibXC 7.2.2 density threshold on fallback panels too.
    functional = libxc.XCFunctionalCache(xc_code, spin-1,
                                         density_threshold=1e-15 if local_xc else None)
    assert functional.xc_type in _XC_FIELDS
    n = functional.nfunc
    variables = [_XC_FIELDS[libxc.xc_type(fid)] for fid in functional.fn_ids]
    args = (local_xc,
            libxc._itrf.xc_lda_exc_vxc, libxc._itrf.xc_gga_exc_vxc, libxc._itrf.xc_mgga_exc_vxc,
            n, (ctypes.c_void_p*n)(*functional.xc_objs),
            (ctypes.c_int*n)(*variables), (ctypes.c_double*n)(*functional.facs))
    # The functional owns the LibXC objects referenced by the pointers in args.
    return functional, args


def _check_inputs(self, mol, grids, xc_code, dm, hermi):
    assert dm.dtype == np.float64
    assert dm.flags.c_contiguous
    assert mol._bas[:, ANG_OF].max(initial=0) <= 6
    assert isinstance(grids, Grids), 'NumInt requires a native pyscf_boost grid'
    assert hermi == 1
    assert self.omega is None
    assert isinstance(xc_code, str)
    assert self.libxc is libxc


def _grid_args(self, mol, grids, dm, v):
    if grids.weights is None:
        grids.build()
    return (int(mol.cart), mol.nbas, mol._atm.ctypes, mol._bas.ctypes, mol._env.ctypes,
            mol.ao_loc_nr().ctypes, dm.ctypes, v.ctypes, grids.size, grids._panels.ctypes,
            grids.weights.ctypes, grids._screen.ctypes, grids._overlap.ctypes, grids._vpairs.ctypes,
            ni.NBINS, ctypes.c_double(grids.cutoff), ctypes.c_double(self.cutoff))


def _dm_factors(dm, nspin, *, spin_sum=False):
    """Pack occupied orbital rows by spin, or as one factor of the total density."""
    coeff = getattr(dm, 'mo_coeff', None)
    occ = getattr(dm, 'mo_occ', None)
    ranks = (ctypes.c_int * 2)()
    if coeff is None or occ is None:
        return ranks, None

    if spin_sum and coeff.ndim != nspin + 1: # ROKS
        return ranks, None

    if nspin == 1:
        idx = occ > 0
        factors = coeff.T[idx]
        factors *= np.sqrt(occ[idx, None])
        ranks[0] = len(factors)
        return ranks, factors.ctypes

    # Stacking beta rows after alpha also factors D_alpha + D_beta.
    idx_a = np.flatnonzero(occ[0] > 0)
    idx_b = np.flatnonzero(occ[1] > 0)
    nocc_a, nocc_b = len(idx_a), len(idx_b)
    if spin_sum:
        ranks[0] = nocc_a + nocc_b
    else:
        ranks[0], ranks[1] = nocc_a, nocc_b
    factors = np.empty((nocc_a + nocc_b, dm.shape[-1]))
    np.take(coeff[0].T, idx_a, axis=0, out=factors[:nocc_a], mode='clip')
    np.take(coeff[1].T, idx_b, axis=0, out=factors[nocc_a:], mode='clip')
    factors[:nocc_a] *= np.sqrt(occ[0][idx_a, None])
    factors[nocc_a:] *= np.sqrt(occ[1][idx_b, None])
    return ranks, factors.ctypes


def _integrate_vxc(self, mol, grids, xc_code, dm, hermi, is_rks, incremental_xc):
    _check_inputs(self, mol, grids, xc_code, dm, hermi)
    v = np.empty(dm.shape, dtype=np.float64)
    grid_args = _grid_args(self, mol, grids, dm, v)
    spin = 1 if is_rks else 2
    functional, xc_args = _cached_functional(xc_code, spin)
    nc = _XC_FIELDS[functional.xc_type]
    screen = grids._screen
    key = (xc_code, spin, self.cutoff)
    prev_screen, prev_key, prev_wv, prev_v = getattr(self, '_xc_matrix_cache', (None,)*4)
    if prev_screen is not screen or prev_key != key:
        # Fresh build: allocate a new weighted-derivative history buffer and reuse
        # cache_v storage if its shape matches. C++ zero_lower_v/finish_v initializes
        # every entry of v and populates vpairs-eligible lower-triangle entries of cache_v.
        prev_wv_arg = None
        next_wv = np.empty((len(screen), spin, nc, PANEL_SIZE))
        cache_v = prev_v if (prev_v is not None and prev_v.shape == dm.shape) else np.empty(dm.shape, dtype=np.float64)
    else:
        # A null history pointer forces a full contraction. Both modes overwrite
        # the cached derivatives and matrix in place for the next call.
        prev_wv_arg = prev_wv.ctypes if incremental_xc else None
        next_wv = prev_wv
        cache_v = prev_v
    # Electron counts in slots 0..spin-1 and total XC energy in slot 2.
    totals = np.zeros(3)
    pos, table = grids._ao_norms
    ranks, factors_ptr = _dm_factors(dm, spin)
    libdft.dft_integrate(spin, nc, *grid_args, ranks, factors_ptr, *xc_args, pos.ctypes, table.ctypes,
                         totals.ctypes, cache_v.ctypes, prev_wv_arg, next_wv.ctypes)
    self._xc_matrix_cache = (screen, key, next_wv, cache_v)
    if is_rks:
        return totals[0], totals[2], v
    return totals[:spin], totals[2], v


def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None, *, incremental_xc=False):
    assert dms.ndim == 2
    return _integrate_vxc(self, mol, grids, xc_code, dms, hermi, is_rks=True,
                          incremental_xc=incremental_xc)


def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None, *, incremental_xc=False):
    assert dms.ndim == 3 and dms.shape[0] == 2
    return _integrate_vxc(self, mol, grids, xc_code, dms, hermi, is_rks=False,
                          incremental_xc=incremental_xc)


def nr_nlc_vxc(self, mol, grids, xc_code, dm, relativity=0, hermi=1,
               max_memory=2000, verbose=None):
    # UKS supplies the spin-summed density matrix.
    assert dm.ndim == 2
    _check_inputs(self, mol, grids, xc_code, dm, hermi)
    v = np.empty_like(dm)
    grid_args = _grid_args(self, mol, grids, dm, v)
    # Each row holds the VV10 damping parameter, gradient coefficient and scale.
    params = np.array([(b, c, f) for (b, c), f in self.nlc_coeff(xc_code)], dtype=np.float64)
    pos, table = grids._ao_norms
    totals = np.zeros(3)
    wv = np.empty((len(grids._screen), 4, PANEL_SIZE))
    libdft.dft_vv10(*grid_args, pos.ctypes, table.ctypes, len(params), params.ctypes,
                    int(self.vv10_coarse_graining), totals.ctypes, wv.ctypes)
    return totals[0], totals[2], v


class NumInt(ni.NumInt):
    """Molecular RKS and UKS integration with PySCF's LibXC metadata queries.

    Attributes
    ----------
    vv10_coarse_graining : bool
        Experimental coarse-graining of weak VV10 interactions. Each group
        of four grid points shares one representative, replacing 16 pair
        evaluations by one. Accuracy depends on grid ordering and the
        statistical error estimate gives no strict matrix error bound.
        Set to False to evaluate retained pairs individually. Screening
        and mixed precision remain active.
    vv10_interpolation : bool
        Experimental VV10 potential interpolation. This approximation selects a
        subset of points by pivoted Cholesky and interpolates the response
        fields. Set to False to evaluate the grid directly.
    """

    vv10_coarse_graining = False
    vv10_interpolation = False

    nr_rks = nr_rks
    nr_uks = nr_uks

    nr_vxc = get_vxc = nr_fxc = get_fxc = NotImplemented
    nr_rks_fxc = nr_uks_fxc = nr_rks_fxc_st = NotImplemented
    nr_nlc_vxc = nr_nlc_vxc
    nr_sap = nr_sap_vxc = NotImplemented
    cache_xc_kernel = cache_xc_kernel1 = NotImplemented
    eval_xc = eval_xc1 = eval_xc_eff = NotImplemented
    make_mask = eval_ao = block_loop = NotImplemented
    eval_rho = eval_rho1 = eval_rho2 = _gen_rho_evaluator = NotImplemented
    get_rho = get_rho_with_derivatives = to_gpu = NotImplemented
