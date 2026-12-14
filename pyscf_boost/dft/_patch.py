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
_grid_setattr = gg.Grids.__setattr__
_rks = ni.NumInt.nr_rks
_uks = ni.NumInt.nr_uks
B = 64


@lru_cache(None)
def _library(isa):
    dll = misc.load_library('libdft_boost')
    requested = misc._ISA_NAME_TO_CODE[isa.lower() if isinstance(isa, str) else isa]
    code = dll.dft_resolve_isa(requested)
    if not code:
        return None
    prefix = 'dft_' + misc._ISA_CODE_TO_NAME[code] + '_'
    funcs = SimpleNamespace()
    for name in ('screen', 'widths', 'integrate', 'bounds', 'mask_dm', 'finish_v', 'partition', 'hilbert',
                 'gaussian', 'gather_weights'):
        fn = getattr(dll, prefix + name)
        fn.restype = ctypes.c_int if name in ('gaussian', 'gather_weights') else None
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
    """Order individual points. Accept box_size for PySCF call compatibility."""
    assert len(coords) > 0
    xyz = np.ascontiguousarray(coords, dtype=float)
    origin = xyz.min(axis=0)
    scale = 65535 / max((xyz.max(axis=0) - origin).max(), 1e-30)
    keys = np.empty(len(xyz), dtype=np.int64)
    _library(misc.ISA).hilbert(len(xyz), *_ptr(xyz, origin),
                                        ctypes.c_double(scale), *_ptr(keys))
    return keys.argsort(kind='stable')


def _xc_args(functional):
    libxc = ni.libxc
    kinds = {'LDA': 1, 'GGA': 4, 'MGGA': 5}
    n = functional.nfunc
    variables = [kinds[libxc._xc_type(1, x)] for x in functional.xc_objs]
    return (libxc._itrf.xc_lda_exc_vxc, libxc._itrf.xc_gga_exc_vxc,
            libxc._itrf.xc_mgga_exc_vxc, n,
            (ctypes.c_void_p*n)(*functional.xc_objs),
            (ctypes.c_int*n)(*variables), (ctypes.c_double*n)(*functional.facs))


@wraps(_grid_setattr)
def _set_grid_attr(self, key, value):
    # Reset, rebuild and pruning all replace the coordinates.
    if key in ('coords', 'non0tab', 'mol', 'cutoff'):
        vars(self).pop('_boost_screen', None)
    _grid_setattr(self, key, value)


def _weight_cutoff(grids):
    # Bound the total discarded absolute weight even on large grids.
    # The per-point limit leaves room for large core values and gradients.
    return min(1e-20, grids.cutoff / grids.size)


def _weight_mask(grids):
    keep = np.abs(grids.weights) > _weight_cutoff(grids)
    if keep.all() or not keep.any():
        return None
    return keep


def _integrate(obj, mol, grids, xc, dm, kind, memory):
    dll = _library(misc.ISA)
    c2s = None if mol.cart else _cgto.CINTc2s_ket_sph1
    loc = mol.ao_loc_nr()
    nao = mol.nao
    nc = 5 if kind == 'MGGA' else 4
    ns = len(dm)
    functional = ni.libxc._get_xc(xc, ns-1, obj.omega)
    xc_args = _xc_args(functional)
    # Customized functionals may have identical LibXC IDs and different
    # coefficients, density thresholds or external parameters.
    local_id = 0
    if (isinstance(xc, str) and xc.upper() in ('PBE', 'PBE0', 'R2SCAN')
            and obj.omega is None and hasattr(ni.libxc, '_get_system_xc')
            and functional is ni.libxc._get_system_xc(xc, ns-1, obj.omega)):
        ids = functional.fn_ids
        if ids in ((101, 130), (406,), (497, 498)) and all(f == 1 for f in functional.facs):
            local_id = int(ids[0])
    # Shell overlap bounds depend on the same geometry as the AO screen.
    # Reuse both across the density updates on a fixed grid.
    cached = getattr(grids, '_boost_screen', None)
    # The native overlap and shell screens read these mutable molecular arrays.
    key = (grids.cutoff, B, obj.cutoff, mol.cart, mol._atm.tobytes(),
           mol._bas.tobytes(), mol._env.tobytes())
    if (cached is not None and cached[0] is grids.coords and cached[1] is grids.non0tab
            and cached[2] == key):
        vpairs, overlap, index, ng, panels, screen = cached[3:]
    else:
        vars(grids).pop('_boost_screen', None)
        overlap = mol.get_overlap_cond()
        vpairs = np.ascontiguousarray(overlap < -np.log(obj.cutoff))
        overlap = np.exp(-overlap)
        screen = None
    # Small absolute density errors can move the XC derivative substantially
    # on a weak fragment. Scale the cutoff by the smallest atom contribution
    # estimated from the sum of its shell-pair bounds, including both spins.
    bounds = np.empty((ns, mol.nbas, mol.nbas))
    for d, c in zip(dm, bounds):
        dll.bounds(mol.nbas, *_ptr(loc, d, c))
    atoms = [np.bincount(mol._bas[:, 0], weights=c.sum(axis=1)) for c in bounds]
    atom_bound = min(a.min() for a in atoms)
    # Near a depleted atom, errors in tau can be amplified in the
    # meta-GGA potential. Tighten the screen faster than the density falls.
    dcut = obj.cutoff * max(obj.cutoff, min(1., atom_bound)**3)
    # The kinetic term in wB97M-V amplifies errors from density
    # screening. Retain products down to the AO cutoff for LibXC 531.
    if kind == 'MGGA' and 531 in functional.fn_ids:
        dcut = min(dcut, grids.cutoff)
    # For sparse grids with large imbalances in D, reuse PySCF's shell
    # labels on the original 56-point blocks.
    imbalanced = any(a.min() < .01*a.max() for a in atoms)
    match = imbalanced and ni._sparse_enough(grids.non0tab)
    block = ni.BLKSIZE if match else B
    if match:
        screen = np.ascontiguousarray(grids.non0tab)
        dcut = obj.cutoff
    elif imbalanced:
        # The dense reference keeps all D pairs, even across weak atoms.
        dcut = obj.cutoff**2
    dpairs = [np.ascontiguousarray(overlap*c > dcut) for c in bounds]
    screened = np.empty_like(dm)
    for i in range(ns):
        dll.mask_dm(mol.nbas, *_ptr(loc, dpairs[i], dm[i], screened[i]))
    dbins, vbins = [2*ni.NBINS - int(ni.NBINS*np.log(c)/np.log(grids.cutoff))
                    for c in (dcut, grids.cutoff*100)]
    # Allow for the largest |D_ij| across spins before filtering AO pairs.
    # A small coefficient must never tighten this first screen.
    bin_scale = -ni.NBINS/np.log(min(grids.cutoff, .1))
    dbins -= int(np.ceil(bin_scale * np.log(max(1., bounds.max()))))
    scale = ctypes.c_double(0. if match else bin_scale)
    # Spin populations and total XC energy.
    totals = np.zeros(3)
    batch = max(1, min(1024, int(memory*1e6/(B*nao*32))))
    atm = np.ascontiguousarray(mol._atm, dtype=np.int32)
    bas = np.ascontiguousarray(mol._bas, dtype=np.int32)
    env = np.ascontiguousarray(mol._env, dtype=float)
    coords = np.ascontiguousarray(grids.coords, dtype=float)
    weights = np.ascontiguousarray(grids.weights, dtype=float)
    if match:
        point_weights = weights
        ng = len(weights)
    elif screen is not None:
        point_weights = np.empty(ng)
        if dll.gather_weights(len(weights), ctypes.c_double(_weight_cutoff(grids)),
                              *_ptr(coords, weights, index, panels, point_weights)):
            screen = None
    if screen is None:
        keep = _weight_mask(grids)
        points = coords if keep is None else coords[keep]
        point_weights = weights if keep is None else weights[keep]
        ng = len(points)
        index = np.arange(ng, dtype=np.int32)
        if keep is not None:
            selected = np.full(len(weights), -1, dtype=np.int32)
            selected[keep] = index
            index = selected
        screen = np.empty(((ng+B-1)//B, mol.nbas), dtype=np.uint8)
        xyz = np.asfortranarray(points, dtype=float)
        dll.screen(_cgto.CINTcommon_fac_sp, int(mol.cart), mol.nbas, *_ptr(atm, bas, env), ng,
                   *_ptr(xyz), ni.NBINS, ctypes.c_double(grids.cutoff), *_ptr(screen))
        del xyz
        if ng % B:
            points = np.pad(points, ((0, B-ng%B), (0, 0)))
        panels = np.ascontiguousarray(points.reshape(-1, B, 3).transpose(0, 2, 1), dtype=float)
        grids._boost_screen = (grids.coords, grids.non0tab, key, vpairs, overlap,
                               index, ng, panels, screen)
    widths = np.empty(len(screen), dtype=np.int32)
    lowest = np.empty_like(widths)
    dll.widths(len(widths), mol.nbas, min(dbins, vbins), *_ptr(loc, screen, lowest, widths))
    max_width = int(widths.max())
    # Compare the reduction size with panel work. Roughly a quarter
    # of each width squared reaches the triangular XC scatter.
    copies = lib.num_threads()
    if copies > 1 and (copies*dm.nbytes > memory*5e5 or
                       np.sum(np.square(widths, dtype=np.int64)) < 16*copies*nao**2):
        copies = 1
    v = np.zeros((ns,copies,nao,nao))
    for start in range(0, ng, batch*block):
        end = min(ng, start+batch*block)
        size = end-start
        nb = (size+block-1)//block
        rows = slice(start//block, start//block+nb)
        weights = np.ascontiguousarray(point_weights[start:end], dtype=float)
        if match:
            # Pad to the same SIMD width without changing the quadrature.
            coords = grids.coords[start:end]
            if size < nb*block:
                coords = np.pad(coords, ((0, nb*block-size), (0, 0)))
            coords = np.pad(coords.reshape(nb, block, 3),
                            ((0, 0), (0, B-block), (0, 0)), mode='edge')
            coords = np.ascontiguousarray(coords.transpose(0, 2, 1), dtype=float)
            w = np.zeros((nb, B))
            w[:, :block] = np.pad(weights, (0, nb*block-size)).reshape(nb, block)
            weights = w.ravel()
            size = nb*B
        else:
            coords = panels[rows]
        panel = (c2s, _cgto.CINTcommon_fac_sp, _cgto.GTOshell_eval_grid_cart_deriv1,
                 dll.gaussian, mol.nbas, *_ptr(atm, bas, env, loc, coords,
                                             screen[rows], lowest[rows]))
        dll.integrate(nc, nb, nao, copies, *_ptr(widths[rows]), local_id,
                      ns, dbins, vbins, scale, max_width, *_ptr(screened), None, *_ptr(v), *panel,
                      *xc_args, *_ptr(weights), size, *_ptr(totals))
    for mat in v:
        dll.finish_v(mol.nbas, copies, *_ptr(loc, vpairs, mat))
    v = v[:, 0] if copies == 1 else v[:, 0].copy()
    return (totals[0], totals[2], v[0]) if ns == 1 else (totals[:ns], totals[2], v)


def _wrap(original, unrestricted):
    @wraps(original)
    def integrate(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
                  max_memory=2000, verbose=None):
        if (type(self) is ni.NumInt and type(grids) is gg.Grids and
                hermi == 1 and not relativity and grids.mol is mol and
                grids.non0tab is not None and grids.non0tab.dtype == np.uint8 and
                grids.size and ni.BLKSIZE == 56 and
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
        gg.Grids.__setattr__ = _set_grid_attr


def disable():
    ni.NumInt.nr_rks = _rks
    ni.NumInt.nr_uks = _uks
    gg.get_partition = _partition
    gg.arg_group_grids = _order
    gg.Grids.__setattr__ = _grid_setattr
