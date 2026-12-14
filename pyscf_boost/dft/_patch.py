import ctypes
from functools import lru_cache, wraps
from types import SimpleNamespace

import numpy as np
from pyscf import gto, lib
from pyscf.dft import gen_grid as gg, numint as ni, radi

from pyscf_boost import misc

_cgto = lib.load_library('libcgto')
_partition = gg.get_partition
_order = gg.arg_group_grids
_rks = ni.NumInt.nr_rks
_uks = ni.NumInt.nr_uks
B = 56


@lru_cache(None)
def _library(isa):
    dll = misc.load_library('libdft_boost')
    requested = misc._ISA_NAME_TO_CODE[isa.lower() if isinstance(isa, str) else isa]
    code = dll.dft_resolve_isa(requested)
    if not code:
        return None
    prefix = 'dft_' + misc._ISA_CODE_TO_NAME[code] + '_'
    funcs = SimpleNamespace()
    for name in ('panels', 'contract', 'mask_dm', 'finish_v', 'partition', 'hilbert', 'gaussian'):
        fn = getattr(dll, prefix + name)
        fn.restype = ctypes.c_int if name == 'gaussian' else None
        setattr(funcs, name, fn)
    return funcs


def _ptr(*arrays):
    return [ctypes.c_void_p(a.ctypes.data) for a in arrays]


def get_partition(mol, atom_grids_tab, radii_adjust=None, atomic_radii=radi.BRAGG_RADII,
                  becke_scheme=gg.original_becke, concat=True):
    if (not concat or becke_scheme is not gg.original_becke or
            radii_adjust not in (None, radi.treutler_atomic_radii_adjust,
                                 radi.becke_atomic_radii_adjust)):
        return _partition(mol, atom_grids_tab, radii_adjust, atomic_radii, becke_scheme, concat)
    atoms = np.ascontiguousarray(mol.atom_coords())
    n = len(atoms)
    dist = gto.inter_distance(mol)
    np.fill_diagonal(dist, 1.)
    inv = np.ascontiguousarray(1./dist)
    adjust = np.zeros((n, n))
    if radii_adjust is not None and atomic_radii is not None:
        f = radii_adjust(mol, atomic_radii)
        adjust[:] = [[f(i, j, 0) for j in range(n)] for i in range(n)]
    grids = [atom_grids_tab[mol.atom_symbol(i)] for i in range(n)]
    xyz = np.asfortranarray(np.vstack([r+a for (r, _), a in zip(grids, atoms)]))
    owner = np.repeat(np.arange(n, dtype=np.int32), [len(w) for _, w in grids])
    vol = np.ascontiguousarray(np.hstack([w for _, w in grids]), dtype=float)
    weights = np.empty_like(vol)
    _library(misc.ISA).partition(n, len(vol), *_ptr(xyz, atoms, inv, adjust,
                                                            owner, vol, weights))
    return xyz, weights


def hilbert_order(mol, coords, box_size=gg.GROUP_BOX_SIZE):
    if box_size != gg.GROUP_BOX_SIZE or not len(coords):
        return _order(mol, coords, box_size)
    xyz = np.ascontiguousarray(coords, dtype=float)
    origin = xyz.min(axis=0)
    scale = 65535 / max((xyz.max(axis=0) - origin).max(), 1e-30)
    keys = np.empty(len(xyz), dtype=np.int64)
    _library(misc.ISA).hilbert(len(xyz), *_ptr(xyz, origin),
                                        ctypes.c_double(scale), *_ptr(keys))
    return keys.argsort(kind='stable')


def _integrate(obj, mol, grids, xc, dm, kind, memory):
    dll = _library(misc.ISA)
    it = _cgto.GTOeval_cart_iter if mol.cart else _cgto.GTOeval_sph_iter
    loc = mol.ao_loc_nr()
    nao = mol.nao
    nc = 5 if kind == 'MGGA' else 4
    ns = len(dm)
    overlap = mol.get_overlap_cond()
    vpairs = np.ascontiguousarray(overlap < -np.log(obj.cutoff))
    dpairs = [np.ascontiguousarray(np.exp(-overlap)*mol.condense_to_shell(d, 'absmax')
                                   > obj.cutoff) for d in dm]
    screened = np.empty_like(dm)
    for i in range(ns):
        dll.mask_dm(mol.nbas, *_ptr(loc, dpairs[i], dm[i], screened[i]))
    dbins, vbins = [2*ni.NBINS - int(ni.NBINS*np.log(c)/np.log(grids.cutoff))
                    for c in (obj.cutoff, grids.cutoff*100)]
    v = np.zeros_like(dm)
    ne = np.zeros(ns)
    energy = 0.
    batch = max(1, min(256, int(memory*1e6/(B*nao*32))))
    atm = np.ascontiguousarray(mol._atm, dtype=np.int32)
    bas = np.ascontiguousarray(mol._bas, dtype=np.int32)
    env = np.ascontiguousarray(mol._env, dtype=float)
    widths = (grids.non0tab > 0) @ np.diff(loc)
    for start in range(0, grids.size, batch*B):
        end = min(grids.size, start+batch*B)
        size = end-start
        nb = (size+B-1)//B
        mask = np.ascontiguousarray(grids.non0tab[start//B:start//B+nb])
        offsets = np.empty(nb+1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(widths[start//B:start//B+nb], out=offsets[1:])
        idx = np.empty(offsets[-1], dtype=np.int32)
        shell = np.empty_like(idx)
        ao = np.empty((len(idx), 4, B))
        coords = np.zeros((nb*B, 3))
        coords[:size] = grids.coords[start:end]
        coords = np.ascontiguousarray(coords.reshape(nb, B, 3).transpose(0, 2, 1))
        dll.panels(it, _cgto.GTOshell_eval_grid_cart_deriv1, dll.gaussian,
                   mol.natm, mol.nbas, *_ptr(atm, bas, env, loc),
                   size, *_ptr(coords, mask, offsets, idx, shell, ao))
        rho = np.zeros((ns, nc, nb*B))
        args = (nc, nb, nao, mol.nbas, *_ptr(offsets, idx, shell, mask))
        for i in range(ns):
            dll.contract(_cgto.dgemm_, 0, *args, dbins,
                         *_ptr(ao, screened[i], rho[i], v[i]))
        density = rho[:, :, :size]
        exc, deriv = obj.eval_xc_eff(xc, density[0] if ns == 1 else density,
                                     deriv=1, xctype=kind, spin=ns-1)[:2]
        weights = grids.weights[start:end]
        den = density[:, 0]*weights
        ne += den.sum(axis=1)
        energy += (den*exc).sum()
        rho[:, :, :size] = deriv*weights
        rho[:, :, size:] = 0
        for i in range(ns):
            dll.contract(_cgto.dgemm_, 1, *args, vbins,
                         *_ptr(ao, screened[i], rho[i], v[i]))
    for mat in v:
        dll.finish_v(mol.nbas, *_ptr(loc, vpairs, mat))
    return (ne[0], energy, v[0]) if ns == 1 else (ne, energy, v)


def _wrap(original, unrestricted):
    @wraps(original)
    def integrate(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
                  max_memory=2000, verbose=None):
        if (type(self) is ni.NumInt and type(grids) is gg.Grids and
                hermi == 1 and not relativity and grids.mol is mol and
                grids.non0tab is not None and grids.non0tab.dtype == np.uint8 and
                grids.size and ni.BLKSIZE == B and hasattr(_cgto, 'dgemm_') and
                mol.nbas and np.all(np.diff(mol._bas[:, 0]) >= 0) and
                'eval_xc' not in vars(self) and self.libxc is ni.libxc and
                'eval_ao' not in vars(self) and 'block_loop' not in vars(self)):
            dm = np.asarray(ni._format_uks_dm(dms) if unrestricted else [dms])
            kind = self._xc_type(xc_code)
            if (kind in ('GGA', 'MGGA') and dm.dtype == np.float64 and
                    dm.shape == (1+unrestricted, mol.nao, mol.nao) and
                    (kind == 'GGA' or not self.libxc.needs_laplacian(xc_code))):
                return _integrate(self, mol, grids, xc_code, np.ascontiguousarray(dm),
                                  kind, max_memory)
        return original(self, mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
    return integrate


nr_rks = _wrap(_rks, False)
nr_uks = _wrap(_uks, True)


def enable():
    if _library(misc.ISA) is not None:
        ni.NumInt.nr_rks = nr_rks
        ni.NumInt.nr_uks = nr_uks
        gg.get_partition = get_partition
        gg.arg_group_grids = hilbert_order


def disable():
    ni.NumInt.nr_rks = _rks
    ni.NumInt.nr_uks = _uks
    gg.get_partition = _partition
    gg.arg_group_grids = _order
