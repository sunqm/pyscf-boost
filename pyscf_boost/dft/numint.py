"""Restricted and unrestricted molecular numerical integration."""

import ctypes
from functools import wraps

import numpy as np
from pyscf import lib
from pyscf.dft import gen_grid as gg, numint as ni
from pyscf.gto import NCTR_OF
from pyscf.gto.moleintor import libcgto as _cgto

from pyscf_boost.misc import get_isa, load_library
from .gen_grid import PANEL_SIZE, _NativeGrids, _prepare_grid_cache

dll = load_library('libdft_boost')
dll.dft_widths.restype = None
dll.dft_bounds.restype = None
dll.dft_mask_dm.restype = None
dll.dft_integrate.restype = None
dll.dft_finish_v.restype = None

_rks = ni.NumInt.nr_rks
_uks = ni.NumInt.nr_uks


def _xc_args(functional):
    libxc = ni.libxc
    kinds = {'LDA': 1, 'GGA': 4, 'MGGA': 5}
    n = functional.nfunc
    variables = [kinds[libxc._xc_type(1, x)] for x in functional.xc_objs]
    return (libxc._itrf.xc_lda_exc_vxc, libxc._itrf.xc_gga_exc_vxc,
            libxc._itrf.xc_mgga_exc_vxc, n,
            (ctypes.c_void_p*n)(*functional.xc_objs),
            (ctypes.c_int*n)(*variables), (ctypes.c_double*n)(*functional.facs))


def _integrate(obj, mol, grids, xc, dm, kind, memory):
    c2s = None if mol.cart else _cgto.CINTc2s_ket_sph1
    loc = mol.ao_loc_nr()
    nao = mol.nao
    nc = 5 if kind == 'MGGA' else 4
    ns = len(dm)
    functional = ni.libxc._get_xc(xc, ns-1, obj.omega)
    xc_args = _xc_args(functional)
    local_id = 0
    if (isinstance(xc, str) and xc.upper() in ('PBE', 'PBE0', 'R2SCAN')
            and obj.omega is None and hasattr(ni.libxc, '_get_system_xc')
            and functional is ni.libxc._get_system_xc(xc, ns-1, obj.omega)):
        ids = functional.fn_ids
        if ids in ((101, 130), (406,), (497, 498)) and all(f == 1 for f in functional.facs):
            local_id = int(ids[0])

    atm, bas, env, vpairs, overlap, ng, panels, screen, point_weights = _prepare_grid_cache(
        obj, mol, grids
    )

    bounds = np.empty((ns, mol.nbas, mol.nbas))
    for d, c in zip(dm, bounds):
        dll.dft_bounds(mol.nbas, loc.ctypes, d.ctypes, c.ctypes)
    atoms = [np.bincount(mol._bas[:, 0], weights=c.sum(axis=1)) for c in bounds]
    atom_bound = min(a.min() for a in atoms)
    dcut = obj.cutoff * max(obj.cutoff, min(1., atom_bound)**3)
    if kind == 'MGGA' and 531 in functional.fn_ids:
        dcut = min(dcut, grids.cutoff)
    imbalanced = any(a.min() < .01 * a.max() for a in atoms)
    if imbalanced:
        dcut = min(dcut, obj.cutoff**2)
    dpairs = [np.ascontiguousarray(overlap * c > dcut) for c in bounds]
    screened = np.empty_like(dm)
    for i in range(ns):
        dll.dft_mask_dm(mol.nbas, loc.ctypes, dpairs[i].ctypes, dm[i].ctypes, screened[i].ctypes)
    dbins, vbins = [2*ni.NBINS - int(ni.NBINS*np.log(c)/np.log(grids.cutoff))
                    for c in (dcut, grids.cutoff*100)]
    bin_scale = -ni.NBINS / np.log(min(grids.cutoff, .1))
    dbins -= int(np.ceil(bin_scale * np.log(max(1., bounds.max()))))
    scale = ctypes.c_double(0. if imbalanced else bin_scale)

    totals = np.zeros(3)
    widths = np.empty(len(screen), dtype=np.int32)
    lowest = np.empty_like(widths)
    dll.dft_widths(len(widths), mol.nbas, min(dbins, vbins),
                   loc.ctypes, screen.ctypes, lowest.ctypes, widths.ctypes)
    max_width = int(widths.max())
    copies = lib.num_threads()
    if copies > 1 and (copies*dm.nbytes > memory*5e5 or
                       np.sum(np.square(widths, dtype=np.int64)) < 16*copies*nao**2):
        copies = 1
    # A new geometry, grid layout or cutoff replaces the shell-pair mask.
    # Keep separate input and output buffers so a failed call cannot publish
    # partially updated derivatives. Reserve space for both generations.
    history = vars(grids).pop('_boost_xc', None)
    prev_wv = prev_v = next_wv = None
    shape = (len(screen), ns, nc, PANEL_SIZE)
    if np.prod(shape) * dm.itemsize + dm.nbytes <= memory * 5e5:
        key = (xc, obj.omega, ns, nc, get_isa())
        if history is not None and history[0] is vpairs and history[1] == key:
            prev_wv, prev_v = history[2:]
        next_wv = np.empty(shape)
    del history
    v = np.zeros((ns, copies, nao, nao))
    # All panels are already contiguous. Each worker needs scratch for only
    # one panel, so keep the same team and scratch across the entire grid.
    panel = (c2s, _cgto.CINTcommon_fac_sp, _cgto.GTOshell_eval_grid_cart_deriv1,
             mol.nbas, atm.ctypes, bas.ctypes, env.ctypes, loc.ctypes,
             panels.ctypes, screen.ctypes, lowest.ctypes)
    dll.dft_integrate(nc, len(screen), nao, copies, widths.ctypes, local_id,
                      ns, dbins, vbins, scale, max_width, screened.ctypes, v.ctypes, *panel,
                      *xc_args, point_weights.ctypes, ng, totals.ctypes,
                      None if prev_wv is None else prev_wv.ctypes,
                      None if next_wv is None else next_wv.ctypes)
    for mat in v:
        dll.dft_finish_v(mol.nbas, copies, loc.ctypes, vpairs.ctypes, mat.ctypes)
    v = v[:, 0] if copies == 1 else v[:, 0].copy()
    if prev_v is not None:
        v += prev_v
    if next_wv is not None:
        # PySCF may modify the returned matrix in place when adding J/K.
        grids._boost_xc = (vpairs, key, next_wv, v.copy())
    return (totals[0], totals[2], v[0]) if ns == 1 else (totals[:ns], totals[2], v)


def _wrap(original, unrestricted):
    @wraps(original)
    def integrate(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
                  max_memory=2000, verbose=None):
        # Both the native AO kernel and libcgto reserve 40 contractions per shell.
        if np.any(mol._bas[:, NCTR_OF] > 40):
            raise NotImplementedError('NumInt supports at most 40 contractions per shell')
        if (type(self) is ni.NumInt and
                type(grids) in (gg.Grids, _NativeGrids) and
                hermi == 1 and not relativity and grids.mol is mol and
                mol.nbas and np.all(np.diff(mol._bas[:, 0]) >= 0) and
                'eval_xc' not in vars(self) and self.libxc is ni.libxc and
                'eval_xc1' not in vars(self) and 'eval_xc_eff' not in vars(self) and
                hasattr(ni.libxc, '_get_xc') and
                'eval_ao' not in vars(self) and 'block_loop' not in vars(self)):
            dm = np.asarray(ni._format_uks_dm(dms) if unrestricted else [dms])
            kind = self._xc_type(xc_code)
            if (kind in ('GGA', 'MGGA') and dm.dtype == np.float64 and
                    dm.shape == (1+unrestricted, mol.nao, mol.nao) and
                    (kind == 'GGA' or not self.libxc.needs_laplacian(xc_code))):
                if getattr(grids, '_panels', None) is None and grids.coords is None:
                    grids.build()
                if grids.size:
                    return _integrate(self, mol, grids, xc_code, np.ascontiguousarray(dm),
                                      kind, max_memory)
        return original(self, mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
    return integrate


nr_rks = _wrap(_rks, False)
nr_uks = _wrap(_uks, True)
