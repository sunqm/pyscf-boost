"""Molecular grid construction, panel packing and shell screening."""

import ctypes
from functools import wraps

import numpy as np
from pyscf import lib
from pyscf.dft import gen_grid as gg, numint as ni, radi
from pyscf.gto.moleintor import libcgto as _cgto

from pyscf_boost.misc import load_library

dll = load_library('libdft_boost')
dll.dft_build_native_grid.restype = ctypes.c_int
dll.dft_gather_weights.restype = ctypes.c_int
dll.dft_hilbert_sort.restype = None
dll.dft_screen_panels.restype = None

# Number of grid points per panel in the native (n_panels, 3, PANEL_SIZE) layout.
PANEL_SIZE = dll.dft_panel_size() # = 64
_partition = gg.get_partition
_order = gg.arg_group_grids
_grid_setattr = gg.Grids.__setattr__
_grid_build = gg.Grids.build
_grid_prune = gg.Grids.prune_by_density_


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
        return (ctypes.c_void_p(0), ctypes.c_void_p(0), n_uelem, n_uang,
                *(a.ctypes for a in arrs))
    return (u_xyz.ctypes, u_vol.ctypes, 0, 0, *(ctypes.c_void_p(0),) * 7)


def _pack_unique_atom_grids(mol, n, atom_grids_tab):
    unique_map = {}
    u_r_list = []
    u_w_list = []
    u_off_cur = 0
    atom_u_off = np.empty(n, dtype=np.int32)
    atom_grid_off = np.empty(n + 1, dtype=np.int32)
    atom_grid_off[0] = 0
    for i in range(n):
        uid = mol.atom_symbol(i)
        if uid not in unique_map:
            r, w = atom_grids_tab[uid]
            rc = np.ascontiguousarray(r, dtype=np.float64)
            wc = np.ascontiguousarray(w, dtype=np.float64)
            unique_map[uid] = u_off_cur, len(wc)
            u_r_list.append(rc)
            u_w_list.append(wc)
            u_off_cur += len(wc)
        atom_u_off[i], count = unique_map[uid]
        atom_grid_off[i + 1] = atom_grid_off[i] + count
    ng = int(atom_grid_off[n])
    if ng == 0:
        return 0, None, None, atom_u_off, atom_grid_off
    u_xyz = u_r_list[0] if len(u_r_list) == 1 else np.ascontiguousarray(np.vstack(u_r_list), dtype=np.float64)
    u_vol = u_w_list[0] if len(u_w_list) == 1 else np.ascontiguousarray(np.hstack(u_w_list), dtype=np.float64)
    return ng, u_xyz, u_vol, atom_u_off, atom_grid_off


def _mol_screen_key(mol, grids):
    return (grids.cutoff, PANEL_SIZE, mol.cart, mol._atm.tobytes(),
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
        dll.dft_build_native_grid(
            None, 0, 0, None, None, None, 0, ctypes.c_double(0.),
            n, ng, *_native_source_ctypes(u_xyz, u_vol, None),
            atom_u_off.ctypes, atom_grid_off.ctypes, atoms.ctypes, adjust.ctypes,
            None, weights.ctypes, None, xyz.ctypes)
    return xyz, weights


def hilbert_order(mol, coords, box_size=gg.GROUP_BOX_SIZE):
    """Order individual points. Accept box_size for PySCF call compatibility."""
    if not len(coords):
        return np.empty(0, dtype=np.int32)
    xyz = np.ascontiguousarray(coords, dtype=float)
    origin = np.ascontiguousarray(xyz.min(axis=0), dtype=np.float64)
    scale = 65535.0 / max(float((xyz.max(axis=0) - origin).max()), 1e-30)
    order = np.empty(len(xyz), dtype=np.int32)
    dll.dft_hilbert_sort(len(xyz), xyz.ctypes, origin.ctypes,
                         ctypes.c_double(scale), order.ctypes)
    return order


class _NativeGrids(gg.Grids):
    """Keep packed panels for NumInt and unpack only for point-list consumers."""

    _panels = None
    _coords = None

    @property
    def coords(self):
        if self._coords is None and self._panels is not None:
            points = self._panels.transpose(0, 2, 1).reshape(-1, 3)[:self.size]
            points.flags.writeable = False
            self._coords = points
        return self._coords

    def reset(self, mol=None):
        # PySCF resets coords by assignment. Restore its writable grid
        # only after releasing the native panels and their cached data.
        self._panels = self._coords = None
        vars(self).pop('_boost_screen', None)
        vars(self).pop('_boost_xc', None)
        self.__class__ = gg.Grids
        return gg.Grids.reset(self, mol)

    @wraps(_grid_build)
    def build(self, *args, **kwargs):
        # The patch may have been disabled since the previous build.
        self.reset()
        return gg.Grids.build(self, *args, **kwargs)

    def _set_panels(self, panels):
        self._coords = None
        vars(self).pop('_boost_screen', None)
        vars(self).pop('_boost_xc', None)
        panels.flags.writeable = False
        self._panels = panels

    def make_mask(self, *args, **kwargs):
        if self._panels is not None:
            raise NotImplementedError('Native grids use 64-point shell screening')
        return super().make_mask(*args, **kwargs)


@wraps(_grid_prune)
def grids_prune_by_density_(self, rho, threshold=0):
    if threshold == 0:
        return self
    if getattr(self, '_panels', None) is None:
        return _grid_prune(self, rho, threshold=threshold)
    n = np.dot(rho, self.weights)
    if abs(n - self.mol.nelectron) < gg.NELEC_ERROR_TOL * n:
        keep = np.abs(rho * self.weights) > threshold / self.size
        if not keep.all():
            idx = np.flatnonzero(keep)
            points = self._panels[idx // PANEL_SIZE, :, idx % PANEL_SIZE]
            self._set_panels(_pack_panels(points))
            self.weights = self.weights[keep]
    return self


@wraps(_grid_build)
def grids_build(self, mol=None, with_non0tab=False, sort_grids=True, **kwargs):
    if mol is None:
        mol = self.mol
    if type(self) is _NativeGrids:
        self.reset()
    if (type(self) is not gg.Grids or not sort_grids or
            self.becke_scheme is not gg.original_becke or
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

    n_panels_cap = (ng + PANEL_SIZE - 1) // PANEL_SIZE
    panels_buf = np.empty((n_panels_cap, 3, PANEL_SIZE), dtype=np.float64)
    weights_buf = np.empty(ng, dtype=np.float64)
    screen_buf = np.empty((n_panels_cap, mol.nbas), dtype=np.uint8)

    ng_act = dll.dft_build_native_grid(
        _cgto.CINTcommon_fac_sp, int(mol.cart), mol.nbas,
        atm.ctypes, bas.ctypes, env.ctypes, ni.NBINS, ctypes.c_double(self.cutoff),
        n, ng,
        *_native_source_ctypes(u_xyz, u_vol, rad_args),
        atom_u_off.ctypes, atom_grid_off.ctypes, atoms.ctypes, adjust.ctypes,
        panels_buf.ctypes, weights_buf.ctypes, screen_buf.ctypes, None,
    )
    n_panels_act = (ng_act + PANEL_SIZE - 1) // PANEL_SIZE
    panels_buf.flags.writeable = False
    panels = panels_buf[:n_panels_act]
    weights = weights_buf[:ng_act]
    screen = screen_buf[:n_panels_act]

    ni_cut = ni.NumInt.cutoff
    overlap_raw, vpairs, overlap = _overlap_data(mol, ni_cut)

    # build() updates the caller's existing grid in place. Restrict the
    # property to native grids, including those built before patch activation.
    vars(self).pop('coords', None)
    self.__class__ = _NativeGrids
    self._set_panels(panels)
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


@wraps(_grid_setattr)
def _set_grid_attr(self, key, value):
    # Reset, rebuild and pruning all replace the coordinates.
    _grid_setattr(self, key, value)
    if key in ('coords', 'non0tab', 'mol', 'cutoff'):
        vars(self).pop('_boost_screen', None)
        vars(self).pop('_boost_xc', None)


def _weight_cutoff(grids):
    return min(1e-20, grids.cutoff / grids.size)


def _weight_mask(grids):
    keep = np.abs(grids.weights) > _weight_cutoff(grids)
    if keep.all() or not keep.any():
        return None
    return keep


def _pack_panels(points):
    if len(points) % PANEL_SIZE:
        points = np.pad(points, ((0, PANEL_SIZE - len(points) % PANEL_SIZE), (0, 0)), mode='edge')
    return np.ascontiguousarray(points.reshape(-1, PANEL_SIZE, 3).transpose(0, 2, 1),
                                dtype=np.float64)


def _prepare_grid_cache(obj, mol, grids):
    mol_key = _mol_screen_key(mol, grids)
    cached = getattr(grids, '_boost_screen', None)
    atm = np.ascontiguousarray(mol._atm, dtype=np.int32)
    bas = np.ascontiguousarray(mol._bas, dtype=np.int32)
    env = np.ascontiguousarray(mol._env, dtype=np.float64)

    panels = getattr(grids, '_panels', None)
    if panels is not None:
        point_weights = np.ascontiguousarray(grids.weights, dtype=np.float64)
        ng = len(point_weights)
        if panels.shape != ((ng + PANEL_SIZE - 1) // PANEL_SIZE, 3, PANEL_SIZE) or point_weights.ndim != 1:
            raise ValueError('Grid panels and weights have inconsistent shapes')
        if (cached is not None and cached[0] == 'native' and not panels.flags.writeable and
                cached[1] is panels and cached[2] is grids.weights and
                cached[3] == mol_key):
            _, _, _, _, c_ni_cut, overlap_raw, vpairs, overlap, _, panels, screen = cached
            if c_ni_cut != obj.cutoff:
                vpairs = np.ascontiguousarray(overlap_raw < -np.log(obj.cutoff))
                object.__setattr__(
                    grids, '_boost_screen',
                    ('native', panels, grids.weights, mol_key,
                     obj.cutoff, overlap_raw, vpairs, overlap, ng, panels, screen),
                )
            return atm, bas, env, vpairs, overlap, ng, panels, screen, point_weights

        overlap_raw, vpairs, overlap = _overlap_data(mol, obj.cutoff)
        n_panels = len(panels)
        screen = np.empty((n_panels, mol.nbas), dtype=np.uint8)
        dll.dft_screen_panels(_cgto.CINTcommon_fac_sp, int(mol.cart), mol.nbas,
                              atm.ctypes, bas.ctypes, env.ctypes, n_panels, panels.ctypes,
                              ni.NBINS, ctypes.c_double(grids.cutoff), screen.ctypes)
        object.__setattr__(
            grids, '_boost_screen',
            ('native', panels, grids.weights, mol_key,
             obj.cutoff, overlap_raw, vpairs, overlap, ng, panels, screen),
        )
        return atm, bas, env, vpairs, overlap, ng, panels, screen, point_weights

    # External or modified PySCF grids may change in place.
    coords = np.ascontiguousarray(grids.coords, dtype=np.float64)
    weights = np.ascontiguousarray(grids.weights, dtype=np.float64)
    if weights.shape != (len(coords),):
        raise ValueError('Grid weights and coordinates must have the same length')
    py_key = (mol_key, obj.cutoff)
    if (cached is not None and cached[0] == 'pyscf' and
            cached[1] is grids.coords and cached[2] == py_key and len(weights) == len(cached[5])):
        vpairs, overlap, index, ng, panels, screen = cached[3:]
        point_weights = np.empty(ng, dtype=np.float64)
        if not dll.dft_gather_weights(len(weights), ctypes.c_double(_weight_cutoff(grids)),
                                      coords.ctypes, weights.ctypes, index.ctypes,
                                      panels.ctypes, point_weights.ctypes):
            return atm, bas, env, vpairs, overlap, ng, panels, screen, point_weights

    _, vpairs, overlap = _overlap_data(mol, obj.cutoff)
    keep = _weight_mask(grids)
    points = coords if keep is None else coords[keep]
    ng = len(points)
    # Keep external arrays in caller order. Compact spatial panels reduce
    # the number of active AO pairs. The inverse map lets gather_weights
    # check coordinate changes and refresh weights in panel order.
    order = hilbert_order(mol, points)
    index = np.full(len(weights), -1, dtype=np.int32)
    active = order if keep is None else np.flatnonzero(keep)[order]
    index[active] = np.arange(ng, dtype=np.int32)
    point_weights = weights[active]
    panels = _pack_panels(points[order])
    screen = np.empty((len(panels), mol.nbas), dtype=np.uint8)
    dll.dft_screen_panels(_cgto.CINTcommon_fac_sp, int(mol.cart), mol.nbas,
                          atm.ctypes, bas.ctypes, env.ctypes, len(panels), panels.ctypes,
                          ni.NBINS, ctypes.c_double(grids.cutoff), screen.ctypes)
    object.__setattr__(
        grids, '_boost_screen',
        ('pyscf', grids.coords, py_key, vpairs, overlap, index, ng, panels, screen),
    )
    return atm, bas, env, vpairs, overlap, ng, panels, screen, point_weights
