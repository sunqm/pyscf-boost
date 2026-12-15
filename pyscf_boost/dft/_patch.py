import ctypes
from functools import lru_cache, wraps
from types import SimpleNamespace

import numpy as np
from pyscf import lib
from pyscf.dft import gen_grid as gg, numint as ni, radi

from pyscf_boost import misc

_cgto = lib.load_library('libcgto')
_partition = gg.get_partition
_order = gg.arg_group_grids
_grid_setattr = gg.Grids.__setattr__
_grid_build = gg.Grids.build
_grid_prune = gg.Grids.prune_by_density_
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
    for name in ('screen', 'screen_panels', 'widths', 'integrate', 'bounds', 'mask_dm',
                 'finish_v', 'hilbert_sort', 'build_native_grid',
                 'gaussian', 'gather_weights'):
        fn = getattr(dll, prefix + name)
        fn.restype = ctypes.c_int if name in ('gaussian', 'gather_weights', 'build_native_grid') else None
        setattr(funcs, name, fn)
    return funcs


def _ptr(*arrays):
    return [ctypes.c_void_p(a.ctypes.data) for a in arrays]


def _make_radii_adjust_table(mol, n, radii_adjust, atomic_radii):
    if radii_adjust is None or atomic_radii is None:
        return np.zeros((n, n), dtype=np.float64)
    charges = radi._atomic_radii_charges(mol)
    ar = np.asarray(atomic_radii, dtype=np.float64)[charges]
    if radii_adjust is radi.treutler_atomic_radii_adjust:
        rad = np.sqrt(ar) + 1e-200
    else:
        rad = ar + 1e-200
    rr = rad.reshape(-1, 1) * (1.0 / rad)
    return np.ascontiguousarray(np.clip(0.25 * (rr.T - rr), -0.5, 0.5), dtype=np.float64)


def _prepare_radial_angular_tables(grids, mol, n, **kwargs):
    """Build compact unique-element radial arrays and unique Lebedev angular tables for C++ SoA expansion."""
    atom_grid = grids.atom_grid
    if isinstance(atom_grid, (list, tuple)):
        default_cfg = tuple(atom_grid)
        ag_map = None
    else:
        ag_map = atom_grid if atom_grid else {}
        default_cfg = ag_map.get('default', None)

    radi_method = grids.radi_method
    level = grids.level
    prune = grids.prune

    symb_to_ue = {}
    atom_ue = [0] * n
    rad_list = []
    rw_list = []
    angs_list = []
    uelem_rad_off = [0]

    for ia in range(n):
        symb = mol.atom_symbol(ia)
        ue = symb_to_ue.get(symb)
        if ue is None:
            ue = len(rad_list)
            symb_to_ue[symb] = ue
            chg = gg.elements_proton(gg._std_symbol_without_ghost(symb))
            atom_config = default_cfg if ag_map is None else ag_map.get(symb, default_cfg)
            if atom_config is not None:
                n_rad, n_ang = atom_config
                if n_ang not in gg.LEBEDEV_NGRID:
                    if n_ang in gg.LEBEDEV_ORDER:
                        lib.logger.warn(mol, 'n_ang %d for atom %d %s is not '
                                        'the supported Lebedev angular grids. '
                                        'Set n_ang to %d', n_ang, ia, symb,
                                        gg.LEBEDEV_ORDER[n_ang])
                        n_ang = gg.LEBEDEV_ORDER[n_ang]
                    else:
                        raise ValueError('Unsupported angular grids %d' % n_ang)
            else:
                n_rad = gg._default_rad(chg, level)
                n_ang = gg._default_ang(chg, level)

            if radi_method is radi.treutler_ahlrichs:
                xi = radi._treutler_ahlrichs_xi[chg] if radi.ATOM_SPECIFIC_TREUTLER_GRIDS else 1.0
                step = np.pi / (n_rad + 1)
                ln2 = xi / np.log(2.0)
                t = np.arange(n_rad, 0, -1, dtype=np.float64) * step
                x = np.cos(t)
                xp1 = 1.0 + x
                xm1 = 1.0 - x
                # Match the scalar power rounding in PySCF's radial rule.
                p6 = np.float_power(xp1, 0.6)
                lg = np.log(0.5 * xm1)
                rad_c = (-ln2 * p6) * lg
                dr = step * np.sin(t) * ln2 * p6 * (-0.6 / xp1 * lg + 1.0 / xm1)
                rad = rad_c
            else:
                rad, dr = radi_method(n_rad, chg, ia, **kwargs)
                rad_c = np.ascontiguousarray(rad, dtype=np.float64)
            rw_c = np.ascontiguousarray(4 * np.pi * rad**2 * dr, dtype=np.float64)
            if callable(prune):
                angs_c = np.ascontiguousarray(prune(chg, rad, n_ang), dtype=np.int32)
            else:
                angs_c = np.full(n_rad, n_ang, dtype=np.int32)
            rad_list.append(rad_c)
            rw_list.append(rw_c)
            angs_list.append(angs_c)
            uelem_rad_off.append(uelem_rad_off[-1] + len(rad_c))
        atom_ue[ia] = ue

    n_uelem = len(rad_list)
    if n_uelem == 0 or uelem_rad_off[-1] == 0:
        return 0, None, np.zeros(n, dtype=np.int32), np.zeros(n + 1, dtype=np.int32)

    distinct_angs = sorted({x for a in angs_list for x in set(a.tolist())})
    if not distinct_angs:
        return 0, None, np.zeros(n, dtype=np.int32), np.zeros(n + 1, dtype=np.int32)

    max_ang = distinct_angs[-1]
    ang_lut = np.empty(max_ang + 1, dtype=np.int32)
    ang_npts_lut = np.empty(max_ang + 1, dtype=np.int32)
    uang_tables = []
    uang_off = np.empty(len(distinct_angs) + 1, dtype=np.int32)
    uang_off[0] = 0
    for aid, n_a in enumerate(distinct_angs):
        ang_lut[n_a] = aid
        g_tab = np.ascontiguousarray(gg.MakeAngularGrid(n_a).reshape(-1, 4), dtype=np.float64)
        uang_tables.append(g_tab)
        npts = len(g_tab)
        ang_npts_lut[n_a] = npts
        uang_off[aid + 1] = uang_off[aid] + npts

    uang_xyzw = (uang_tables[0] if len(uang_tables) == 1
                 else np.ascontiguousarray(np.vstack(uang_tables), dtype=np.float64))
    rad_all = rad_list[0] if n_uelem == 1 else np.ascontiguousarray(np.hstack(rad_list), dtype=np.float64)
    rw_all = rw_list[0] if n_uelem == 1 else np.ascontiguousarray(np.hstack(rw_list), dtype=np.float64)
    angs_cat = angs_list[0] if n_uelem == 1 else np.hstack(angs_list)
    ang_id_all = np.ascontiguousarray(ang_lut[angs_cat], dtype=np.int32)
    uelem_rad_off_arr = np.asarray(uelem_rad_off, dtype=np.int32)

    ue_lens = [int(ang_npts_lut[a].sum()) for a in angs_list]
    uelem_u_off = np.empty(n_uelem + 1, dtype=np.int32)
    uelem_u_off[0] = 0
    for ue, ul in enumerate(ue_lens):
        uelem_u_off[ue + 1] = uelem_u_off[ue] + ul + 16

    atom_u_off = np.empty(n, dtype=np.int32)
    atom_grid_off = np.empty(n + 1, dtype=np.int32)
    atom_grid_off[0] = 0
    for ia in range(n):
        ue = atom_ue[ia]
        atom_u_off[ia] = uelem_u_off[ue]
        atom_grid_off[ia + 1] = atom_grid_off[ia] + ue_lens[ue]

    ng = int(atom_grid_off[n])
    if ng == 0:
        return 0, None, atom_u_off, atom_grid_off

    rad_args = (n_uelem, len(distinct_angs), rad_all, rw_all, ang_id_all,
                uelem_rad_off_arr, uelem_u_off, uang_xyzw, uang_off)
    return ng, rad_args, atom_u_off, atom_grid_off


def _prepare_grid_inputs(grids, mol, n, **kwargs):
    if type(grids).gen_atomic_grids is gg.Grids.gen_atomic_grids and 'gen_atomic_grids' not in vars(grids):
        ng, rad_args, atom_u_off, atom_grid_off = _prepare_radial_angular_tables(grids, mol, n, **kwargs)
        return ng, None, None, rad_args, atom_u_off, atom_grid_off
    tab = grids.gen_atomic_grids(mol, grids.atom_grid, grids.radi_method, grids.level, grids.prune, **kwargs)
    ng, u_xyz, u_vol, atom_u_off, atom_grid_off = _pack_unique_atom_grids(mol, n, tab)
    return ng, u_xyz, u_vol, None, atom_u_off, atom_grid_off


def _native_source_ctypes(u_xyz, u_vol, rad_args):
    if rad_args is not None:
        n_uelem, n_uang, *arrs = rad_args
        return (ctypes.c_void_p(0), ctypes.c_void_p(0), n_uelem, n_uang, *_ptr(*arrs))
    return (*_ptr(u_xyz, u_vol), 0, 0, *(ctypes.c_void_p(0),) * 7)


def _pack_unique_atom_grids(mol, n, atom_grids_tab):
    unique_map = {}
    u_r_list = []
    u_w_list = []
    u_off_cur = 0
    atom_u_off = np.empty(n, dtype=np.int32)
    atom_grid_off = np.empty(n + 1, dtype=np.int32)
    atom_grid_off[0] = 0
    for i in range(n):
        r, w = atom_grids_tab[mol.atom_symbol(i)]
        uid = (id(r), id(w))
        if uid not in unique_map:
            rc = np.ascontiguousarray(r, dtype=np.float64)
            wc = np.ascontiguousarray(w, dtype=np.float64)
            unique_map[uid] = u_off_cur
            u_r_list.append(rc)
            u_w_list.append(wc)
            u_off_cur += len(wc)
        atom_u_off[i] = unique_map[uid]
        atom_grid_off[i + 1] = atom_grid_off[i] + len(w)
    ng = int(atom_grid_off[n])
    if ng == 0:
        return 0, None, None, atom_u_off, atom_grid_off
    u_xyz = u_r_list[0] if len(u_r_list) == 1 else np.ascontiguousarray(np.vstack(u_r_list), dtype=np.float64)
    u_vol = u_w_list[0] if len(u_w_list) == 1 else np.ascontiguousarray(np.hstack(u_w_list), dtype=np.float64)
    return ng, u_xyz, u_vol, atom_u_off, atom_grid_off


def _mol_screen_key(mol, grids):
    return (grids.cutoff, B, mol.cart, mol._atm.tobytes(),
            mol._bas.tobytes(), mol._env.tobytes())


def _overlap_data(mol, ni_cutoff):
    overlap_raw = mol.get_overlap_cond()
    vpairs = np.ascontiguousarray(overlap_raw < -np.log(ni_cutoff))
    overlap = np.exp(-overlap_raw)
    return overlap_raw, vpairs, overlap


def get_partition(mol, atom_grids_tab, radii_adjust=None, atomic_radii=radi.BRAGG_RADII,
                  becke_scheme=gg.original_becke, concat=True):
    if (not concat or becke_scheme is not gg.original_becke or
            radii_adjust not in (None, radi.treutler_atomic_radii_adjust,
                                 radi.becke_atomic_radii_adjust)):
        return _partition(mol, atom_grids_tab, radii_adjust, atomic_radii, becke_scheme, concat)
    atoms = np.ascontiguousarray(mol.atom_coords(), dtype=np.float64)
    n = len(atoms)
    adjust = _make_radii_adjust_table(mol, n, radii_adjust, atomic_radii)
    ng, u_xyz, u_vol, atom_u_off, atom_grid_off = _pack_unique_atom_grids(mol, n, atom_grids_tab)
    xyz = np.empty((ng, 3), dtype=np.float64, order='F')
    weights = np.empty(ng, dtype=np.float64)
    if ng:
        # Return all points in atom order, with no integration cutoff.
        _library(misc.ISA).build_native_grid(
            None, 0, 0, None, None, None, 0, ctypes.c_double(0.),
            n, ng, *_native_source_ctypes(u_xyz, u_vol, None),
            *_ptr(atom_u_off, atom_grid_off, atoms, adjust), None, *_ptr(weights),
            None, 2, *_ptr(xyz), None)
    return xyz, weights


def hilbert_order(mol, coords, box_size=gg.GROUP_BOX_SIZE):
    """Order individual points. Accept box_size for PySCF call compatibility."""
    assert len(coords) > 0
    xyz = np.ascontiguousarray(coords, dtype=float)
    origin = np.ascontiguousarray(xyz.min(axis=0), dtype=np.float64)
    scale = 65535.0 / max(float((xyz.max(axis=0) - origin).max()), 1e-30)
    order = np.empty(len(xyz), dtype=np.int32)
    _library(misc.ISA).hilbert_sort(len(xyz), *_ptr(xyz, origin),
                                    ctypes.c_double(scale), *_ptr(order))
    return order


def _materialize_pyscf_grid(grids, pad=True):
    """Convert native 3D panel storage to standard 2D PySCF arrays on fallback or density pruning."""
    if grids is None:
        return
    coords = getattr(grids, 'coords', None)
    if not isinstance(coords, np.ndarray) or coords.ndim != 3:
        return
    panels = coords
    weights = np.ascontiguousarray(grids.weights, dtype=np.float64)
    ng_act = len(weights)
    pts = np.ascontiguousarray(panels.transpose(0, 2, 1).reshape(-1, 3)[:ng_act], dtype=np.float64)
    atm_idx = np.zeros(ng_act, dtype=np.int32)
    qweights = weights.copy()
    if pad and grids.alignment and grids.alignment > 1:
        align = int(grids.alignment)
        p = ((ng_act + align - 1) // align) * align - ng_act
        if p > 0:
            pts = np.vstack([pts, np.repeat([[1e-4, 1e-4, 1e-4]], p, axis=0)])
            weights = np.hstack([weights, np.zeros(p, dtype=np.float64)])
            atm_idx = np.hstack([atm_idx, np.full(p, -1, dtype=np.int32)])
            qweights = np.hstack([qweights, np.zeros(p, dtype=np.float64)])
    grids.coords = pts
    grids.weights = weights
    grids.atm_idx = atm_idx
    grids.quadrature_weights = qweights
    if pad and grids.mol is not None:
        grids.non0tab = grids.make_mask(grids.mol, grids.coords)
        grids.screen_index = grids.non0tab


@wraps(_grid_prune)
def grids_prune_by_density_(self, rho, threshold=0):
    if threshold == 0:
        return self
    _materialize_pyscf_grid(self, pad=False)
    return _grid_prune(self, rho, threshold=threshold)


@wraps(_grid_build)
def grids_build(self, mol=None, with_non0tab=False, sort_grids=True, **kwargs):
    if mol is None:
        mol = self.mol
    if (not sort_grids or self.becke_scheme is not gg.original_becke or
            self.radii_adjust not in (None, radi.treutler_atomic_radii_adjust,
                                      radi.becke_atomic_radii_adjust) or
            'get_partition' in vars(self) or type(self).get_partition is not gg.Grids.get_partition or
            not mol.nbas):
        return _grid_build(self, mol=mol, with_non0tab=with_non0tab,
                           sort_grids=sort_grids, **kwargs)
    if self.verbose >= lib.logger.WARN:
        self.check_sanity()
    atoms = np.ascontiguousarray(mol.atom_coords(), dtype=np.float64)
    n = len(atoms)
    ng, u_xyz, u_vol, rad_args, atom_u_off, atom_grid_off = _prepare_grid_inputs(self, mol, n, **kwargs)
    if ng == 0:
        return _grid_build(self, mol=mol, with_non0tab=with_non0tab,
                           sort_grids=sort_grids, **kwargs)

    adjust = _make_radii_adjust_table(mol, n, self.radii_adjust, self.atomic_radii)
    atm = np.ascontiguousarray(mol._atm, dtype=np.int32)
    bas = np.ascontiguousarray(mol._bas, dtype=np.int32)
    env = np.ascontiguousarray(mol._env, dtype=np.float64)

    n_panels_cap = (ng + B - 1) // B
    panels_buf = np.empty((n_panels_cap, 3, B), dtype=np.float64)
    weights_buf = np.empty(ng, dtype=np.float64)
    screen_buf = np.empty((n_panels_cap, mol.nbas), dtype=np.uint8)

    dll = _library(misc.ISA)
    ng_act = dll.build_native_grid(
        _cgto.CINTcommon_fac_sp, int(mol.cart), mol.nbas,
        *_ptr(atm, bas, env), ni.NBINS, ctypes.c_double(self.cutoff),
        n, ng,
        *_native_source_ctypes(u_xyz, u_vol, rad_args),
        *_ptr(atom_u_off, atom_grid_off, atoms, adjust,
              panels_buf, weights_buf, screen_buf),
        0, ctypes.c_void_p(0), ctypes.c_void_p(0),
    )
    n_panels_act = (ng_act + B - 1) // B
    # The cache shares the grid's coordinate buffer. Replace coords to
    # move points so that the corresponding screen is invalidated.
    panels_buf.flags.writeable = False
    panels = panels_buf[:n_panels_act]
    weights = weights_buf[:ng_act]
    screen = screen_buf[:n_panels_act]

    ni_cut = ni.NumInt.cutoff
    overlap_raw, vpairs, overlap = _overlap_data(mol, ni_cut)

    self.coords = panels
    self.weights = weights
    self.non0tab = None
    self.screen_index = None
    self.atm_idx = None
    self.quadrature_weights = None
    object.__setattr__(
        self, '_boost_screen',
        ('native', panels, weights, _mol_screen_key(mol, self),
         ni_cut, overlap_raw, vpairs, overlap, ng_act, panels, screen),
    )
    lib.logger.info(self, 'tot grids = %d', ng_act)
    return self


def debug_physical_grid(mol, atom_grid=None, level=None):
    """Untimed verification helper: return all physical (coords, weights) before padding & weight filter."""
    g = gg.Grids(mol)
    if atom_grid is not None:
        g.atom_grid = atom_grid
    if level is not None:
        g.level = level
    atoms = np.ascontiguousarray(mol.atom_coords(), dtype=np.float64)
    n = len(atoms)
    ng, u_xyz, u_vol, rad_args, atom_u_off, atom_grid_off = _prepare_grid_inputs(g, mol, n)
    adjust = _make_radii_adjust_table(mol, n, g.radii_adjust, g.atomic_radii)
    atm = np.ascontiguousarray(mol._atm, dtype=np.int32)
    bas = np.ascontiguousarray(mol._bas, dtype=np.int32)
    env = np.ascontiguousarray(mol._env, dtype=np.float64)
    phys_coords = np.empty((ng, 3), dtype=np.float64)
    phys_weights = np.empty(ng, dtype=np.float64)
    dummy_panels = np.empty((1, 3, B), dtype=np.float64)
    dummy_screen = np.empty((1, max(1, mol.nbas)), dtype=np.uint8)
    _library(misc.ISA).build_native_grid(
        _cgto.CINTcommon_fac_sp, int(mol.cart), mol.nbas,
        *_ptr(atm, bas, env), ni.NBINS, ctypes.c_double(g.cutoff),
        n, ng,
        *_native_source_ctypes(u_xyz, u_vol, rad_args),
        *_ptr(atom_u_off, atom_grid_off, atoms, adjust,
              dummy_panels, phys_weights, dummy_screen),
        1, *_ptr(phys_coords), ctypes.c_void_p(0),
    )
    return phys_coords, phys_weights


def debug_verify_production_grid(grids, coords_phys, weights_phys):
    """Verify production native packed panels equal the non-negligible subset of physical quadrature."""
    cached = getattr(grids, '_boost_screen', None)
    assert cached is not None and cached[0] == 'native'
    ng_act = cached[8]
    panels = cached[9]
    wcut = min(1e-20, grids.cutoff / len(weights_phys))
    keep = np.abs(weights_phys) > wcut
    if keep.all() or not keep.any():
        exp_c, exp_w = coords_phys, weights_phys
    else:
        exp_c, exp_w = coords_phys[keep], weights_phys[keep]
    unpacked = panels.transpose(0, 2, 1).reshape(-1, 3)[:ng_act]
    assert unpacked.shape == exp_c.shape
    np.testing.assert_array_equal(unpacked, exp_c)
    np.testing.assert_array_equal(grids.weights, exp_w)


def ensure_usable_grid(grids, mol, ni_obj):
    """Ensure all geometry-only preparation needed by native NumInt is completed."""
    _prepare_grid_cache(ni_obj, mol, grids)


def profile_grid_build(mol, atom_grid, ni_obj):
    from time import perf_counter
    g = gg.Grids(mol)
    g.atom_grid = atom_grid
    t0 = perf_counter()
    atoms = np.ascontiguousarray(mol.atom_coords(), dtype=np.float64)
    n = len(atoms)
    ng, u_xyz, u_vol, rad_args, atom_u_off, atom_grid_off = _prepare_grid_inputs(g, mol, n)
    t1 = perf_counter()
    adjust = _make_radii_adjust_table(mol, n, g.radii_adjust, g.atomic_radii)
    atm = np.ascontiguousarray(mol._atm, dtype=np.int32)
    bas = np.ascontiguousarray(mol._bas, dtype=np.int32)
    env = np.ascontiguousarray(mol._env, dtype=np.float64)
    n_panels_cap = (ng + B - 1) // B
    panels_buf = np.empty((n_panels_cap, 3, B), dtype=np.float64)
    weights_buf = np.empty(ng, dtype=np.float64)
    screen_buf = np.empty((n_panels_cap, mol.nbas), dtype=np.uint8)
    prof = np.zeros(5, dtype=np.float64)
    t2 = perf_counter()
    ng_act = _library(misc.ISA).build_native_grid(
        _cgto.CINTcommon_fac_sp, int(mol.cart), mol.nbas,
        *_ptr(atm, bas, env), ni.NBINS, ctypes.c_double(g.cutoff),
        n, ng,
        *_native_source_ctypes(u_xyz, u_vol, rad_args),
        *_ptr(atom_u_off, atom_grid_off, atoms, adjust,
              panels_buf, weights_buf, screen_buf),
        0, ctypes.c_void_p(0), *_ptr(prof),
    )
    t3 = perf_counter()
    overlap_raw, vpairs, overlap = _overlap_data(mol, ni_obj.cutoff)
    n_panels_act = (ng_act + B - 1) // B
    panels = panels_buf[:n_panels_act]
    weights = weights_buf[:ng_act]
    screen = screen_buf[:n_panels_act]
    g.coords = panels
    g.weights = weights
    object.__setattr__(
        g, '_boost_screen',
        ('native', panels, weights, _mol_screen_key(mol, g),
         ni_obj.cutoff, overlap_raw, vpairs, overlap, ng_act, panels, screen),
    )
    t4 = perf_counter()
    return {
        'atomic_grids': (t1 - t0) + float(prof[4]),
        'ordering_total': float(prof[0]),
        'partition': float(prof[1]),
        'pack_compact': float(prof[2]),
        'mask_pyscf_56': 0.0,
        'mask_native_64': float(prof[3]),
        'overlap_cond': t4 - t3,
        'mask_total': float(prof[3]) + (t4 - t3),
        'remaining_setup': (t2 - t1) + float(prof[2]),
        'total_profiled': t4 - t0,
    }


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
    return min(1e-20, grids.cutoff / grids.size)


def _weight_mask(grids):
    keep = np.abs(grids.weights) > _weight_cutoff(grids)
    if keep.all() or not keep.any():
        return None
    return keep


def _prepare_grid_cache(obj, mol, grids):
    dll = _library(misc.ISA)
    mol_key = _mol_screen_key(mol, grids)
    cached = getattr(grids, '_boost_screen', None)
    atm = np.ascontiguousarray(mol._atm, dtype=np.int32)
    bas = np.ascontiguousarray(mol._bas, dtype=np.int32)
    env = np.ascontiguousarray(mol._env, dtype=np.float64)

    # Fast path 1: native 3D panel grid built by grids_build.
    if isinstance(grids.coords, np.ndarray) and grids.coords.ndim == 3:
        panels = np.ascontiguousarray(grids.coords, dtype=np.float64)
        point_weights = np.ascontiguousarray(grids.weights, dtype=np.float64)
        ng = len(point_weights)
        if (cached is not None and cached[0] == 'native' and not grids.coords.flags.writeable and
                cached[1] is grids.coords and cached[2] is grids.weights and
                cached[3] == mol_key):
            _, _, _, _, c_ni_cut, overlap_raw, vpairs, overlap, _, panels, screen = cached
            if c_ni_cut != obj.cutoff:
                vpairs = np.ascontiguousarray(overlap_raw < -np.log(obj.cutoff))
                object.__setattr__(
                    grids, '_boost_screen',
                    ('native', grids.coords, grids.weights, mol_key,
                     obj.cutoff, overlap_raw, vpairs, overlap, ng, panels, screen),
                )
            return atm, bas, env, vpairs, overlap, ng, panels, screen, point_weights

        overlap_raw, vpairs, overlap = _overlap_data(mol, obj.cutoff)
        n_panels = len(panels)
        screen = np.empty((n_panels, mol.nbas), dtype=np.uint8)
        dll.screen_panels(_cgto.CINTcommon_fac_sp, int(mol.cart), mol.nbas,
                          *_ptr(atm, bas, env), n_panels, *_ptr(panels),
                          ni.NBINS, ctypes.c_double(grids.cutoff), *_ptr(screen))
        object.__setattr__(
            grids, '_boost_screen',
            ('native', grids.coords, grids.weights, mol_key,
             obj.cutoff, overlap_raw, vpairs, overlap, ng, panels, screen),
        )
        return atm, bas, env, vpairs, overlap, ng, panels, screen, point_weights

    # Path 2: external / pre-built 2D PySCF grid (with in-place coords/weights mutation check).
    coords = np.ascontiguousarray(grids.coords, dtype=np.float64)
    weights = np.ascontiguousarray(grids.weights, dtype=np.float64)
    py_key = (mol_key, obj.cutoff)
    if (cached is not None and cached[0] == 'pyscf' and
            cached[1] is grids.coords and cached[2] == py_key):
        vpairs, overlap, index, ng, panels, screen = cached[3:]
        point_weights = np.empty(ng, dtype=np.float64)
        if not dll.gather_weights(len(weights), ctypes.c_double(_weight_cutoff(grids)),
                                  *_ptr(coords, weights, index, panels, point_weights)):
            return atm, bas, env, vpairs, overlap, ng, panels, screen, point_weights

    _, vpairs, overlap = _overlap_data(mol, obj.cutoff)
    keep = _weight_mask(grids)
    points = coords if keep is None else coords[keep]
    point_weights = np.ascontiguousarray(weights if keep is None else weights[keep], dtype=np.float64)
    ng = len(points)
    index = np.arange(ng, dtype=np.int32)
    if keep is not None:
        selected = np.full(len(weights), -1, dtype=np.int32)
        selected[keep] = index
        index = selected
    if ng % B:
        points = np.pad(points, ((0, B - ng % B), (0, 0)), mode='edge')
    panels = np.ascontiguousarray(points.reshape(-1, B, 3).transpose(0, 2, 1), dtype=np.float64)
    screen = np.empty((len(panels), mol.nbas), dtype=np.uint8)
    dll.screen_panels(_cgto.CINTcommon_fac_sp, int(mol.cart), mol.nbas,
                      *_ptr(atm, bas, env), len(panels), *_ptr(panels),
                      ni.NBINS, ctypes.c_double(grids.cutoff), *_ptr(screen))
    object.__setattr__(
        grids, '_boost_screen',
        ('pyscf', grids.coords, py_key, vpairs, overlap, index, ng, panels, screen),
    )
    return atm, bas, env, vpairs, overlap, ng, panels, screen, point_weights


def _integrate(obj, mol, grids, xc, dm, kind, memory):
    dll = _library(misc.ISA)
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
        dll.bounds(mol.nbas, *_ptr(loc, d, c))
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
        dll.mask_dm(mol.nbas, *_ptr(loc, dpairs[i], dm[i], screened[i]))
    dbins, vbins = [2*ni.NBINS - int(ni.NBINS*np.log(c)/np.log(grids.cutoff))
                    for c in (dcut, grids.cutoff*100)]
    bin_scale = -ni.NBINS / np.log(min(grids.cutoff, .1))
    dbins -= int(np.ceil(bin_scale * np.log(max(1., bounds.max()))))
    scale = ctypes.c_double(0. if imbalanced else bin_scale)

    totals = np.zeros(3)
    widths = np.empty(len(screen), dtype=np.int32)
    lowest = np.empty_like(widths)
    dll.widths(len(widths), mol.nbas, min(dbins, vbins), *_ptr(loc, screen, lowest, widths))
    max_width = int(widths.max())
    copies = lib.num_threads()
    if copies > 1 and (copies*dm.nbytes > memory*5e5 or
                       np.sum(np.square(widths, dtype=np.int64)) < 16*copies*nao**2):
        copies = 1
    v = np.zeros((ns, copies, nao, nao))
    # All panels are already contiguous. Each worker needs scratch for only
    # one panel, so keep the same team and scratch across the entire grid.
    panel = (c2s, _cgto.CINTcommon_fac_sp, _cgto.GTOshell_eval_grid_cart_deriv1,
             dll.gaussian, mol.nbas, *_ptr(atm, bas, env, loc, panels, screen, lowest))
    dll.integrate(nc, len(screen), nao, copies, *_ptr(widths), local_id,
                  ns, dbins, vbins, scale, max_width, *_ptr(screened), None, *_ptr(v), *panel,
                  *xc_args, *_ptr(point_weights), ng, *_ptr(totals))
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
                if grids.coords is None:
                    grids.build()
                if grids.size:
                    return _integrate(self, mol, grids, xc_code, np.ascontiguousarray(dm),
                                      kind, max_memory)
        _materialize_pyscf_grid(grids)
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
        gg.Grids.build = grids_build
        gg.Grids.prune_by_density_ = grids_prune_by_density_
        gg.Grids.__setattr__ = _set_grid_attr


def disable():
    ni.NumInt.nr_rks = _rks
    ni.NumInt.nr_uks = _uks
    gg.get_partition = _partition
    gg.arg_group_grids = _order
    gg.Grids.build = _grid_build
    gg.Grids.prune_by_density_ = _grid_prune
    gg.Grids.__setattr__ = _grid_setattr
