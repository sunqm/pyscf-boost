"""Molecular grid construction, panel packing and shell screening."""

import ctypes

import numpy as np
from pyscf import lib
from pyscf.dft import gen_grid as gg, numint as ni, radi

from pyscf_boost.misc import load_library

libdft = load_library('libdft_boost')
libdft.dft_build_native_grid.restype = ctypes.c_int

# Number of grid points per panel in the native (n_panels, 3, PANEL_SIZE) layout.
PANEL_SIZE = libdft.dft_panel_size() # = 64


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


def _treutler_ahlrichs(n_rad, chg):
    """Vectorized Treutler–Ahlrichs radial coordinates and derivatives."""
    if radi.ATOM_SPECIFIC_TREUTLER_GRIDS:
        xi = radi._treutler_ahlrichs_xi[chg]
    else:
        xi = 1.0
    step = np.pi / (n_rad + 1)
    ln2 = xi / np.log(2.0)
    t = np.arange(n_rad, 0, -1, dtype=np.float64) * step
    x = np.cos(t)
    xp1 = 1.0 + x
    xm1 = 1.0 - x
    # Match the scalar power rounding in PySCF's radial rule.
    p6 = np.float_power(xp1, 0.6)
    lg = np.log(0.5 * xm1)
    rad = (-ln2 * p6) * lg
    dr = step * np.sin(t) * ln2 * p6 * (-0.6 / xp1 * lg + 1.0 / xm1)
    return rad, dr


def _prepare_radial_angular_tables(grids, mol, n, **kwargs):
    """Prepare radial and angular tables for expansion in C++.

    Atoms with the same symbol share one radial grid. Each radial shell
    indexes a Lebedev grid shared by all shells with the same point count.
    """
    atom_grid = grids.atom_grid
    if isinstance(atom_grid, (list, tuple)):
        default_cfg = tuple(atom_grid)
        ag_map = {}
    else:
        ag_map = atom_grid or {}
        default_cfg = ag_map.get('default', None)

    radi_method = grids.radi_method
    level = grids.level
    prune = grids.prune

    symbol_to_element_id = {}
    atom_element_ids = [0] * n
    rad_list = []
    rw_list = []
    angs_list = []
    element_radial_offsets = [0]

    for ia in range(n):
        symb = mol.atom_symbol(ia)
        element_id = symbol_to_element_id.get(symb)
        if element_id is None:
            element_id = len(rad_list)
            symbol_to_element_id[symb] = element_id
            chg = gg.elements_proton(gg._std_symbol_without_ghost(symb))
            atom_config = ag_map.get(symb, default_cfg)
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
                rad, dr = _treutler_ahlrichs(n_rad, chg)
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
            element_radial_offsets.append(element_radial_offsets[-1] + len(rad_c))
        atom_element_ids[ia] = element_id

    n_elements = len(rad_list)
    if n_elements == 0 or element_radial_offsets[-1] == 0:
        return 0, None, np.zeros(n, dtype=np.int32), np.zeros(n + 1, dtype=np.int32)

    distinct_angs = sorted({x for a in angs_list for x in set(a.tolist())})
    if not distinct_angs:
        return 0, None, np.zeros(n, dtype=np.int32), np.zeros(n + 1, dtype=np.int32)

    max_ang = distinct_angs[-1]
    ang_lut = np.empty(max_ang + 1, dtype=np.int32)
    ang_npts_lut = np.empty(max_ang + 1, dtype=np.int32)
    angular_grids = []
    angular_offsets = np.empty(len(distinct_angs) + 1, dtype=np.int32)
    angular_offsets[0] = 0
    for aid, n_a in enumerate(distinct_angs):
        ang_lut[n_a] = aid
        g_tab = np.ascontiguousarray(gg.MakeAngularGrid(n_a).reshape(-1, 4), dtype=np.float64)
        angular_grids.append(g_tab)
        npts = len(g_tab)
        ang_npts_lut[n_a] = npts
        angular_offsets[aid + 1] = angular_offsets[aid] + npts

    if len(angular_grids) == 1:
        angular_coords_weights = angular_grids[0]
    else:
        angular_coords_weights = np.ascontiguousarray(np.vstack(angular_grids), dtype=np.float64)

    if n_elements == 1:
        radial_coords = rad_list[0]
        radial_weights = rw_list[0]
        angs_cat = angs_list[0]
    else:
        radial_coords = np.ascontiguousarray(np.hstack(rad_list), dtype=np.float64)
        radial_weights = np.ascontiguousarray(np.hstack(rw_list), dtype=np.float64)
        angs_cat = np.hstack(angs_list)
    angular_grid_ids = np.ascontiguousarray(ang_lut[angs_cat], dtype=np.int32)
    element_radial_offsets = np.asarray(element_radial_offsets, dtype=np.int32)

    element_grid_sizes = [int(ang_npts_lut[a].sum()) for a in angs_list]
    element_grid_offsets = np.empty(n_elements + 1, dtype=np.int32)
    element_grid_offsets[0] = 0
    for element_id, grid_size in enumerate(element_grid_sizes):
        element_grid_offsets[element_id + 1] = (
            element_grid_offsets[element_id] + grid_size + 16
        )

    atom_template_offsets = np.empty(n, dtype=np.int32)
    atom_grid_offsets = np.empty(n + 1, dtype=np.int32)
    atom_grid_offsets[0] = 0
    for ia in range(n):
        element_id = atom_element_ids[ia]
        atom_template_offsets[ia] = element_grid_offsets[element_id]
        atom_grid_offsets[ia + 1] = atom_grid_offsets[ia] + element_grid_sizes[element_id]

    ng = int(atom_grid_offsets[n])
    if ng == 0:
        return 0, None, atom_template_offsets, atom_grid_offsets

    rad_args = (n_elements, len(distinct_angs), radial_coords, radial_weights, angular_grid_ids,
                element_radial_offsets, element_grid_offsets,
                angular_coords_weights, angular_offsets)
    return ng, rad_args, atom_template_offsets, atom_grid_offsets


def _prepare_grid_inputs(grids, mol, n, **kwargs):
    if type(grids).gen_atomic_grids is Grids.gen_atomic_grids and 'gen_atomic_grids' not in vars(grids):
        ng, rad_args, atom_template_offsets, atom_grid_offsets = _prepare_radial_angular_tables(
            grids, mol, n, **kwargs)
        return ng, None, None, rad_args, atom_template_offsets, atom_grid_offsets
    tab = grids.gen_atomic_grids(mol, grids.atom_grid, grids.radi_method, grids.level, grids.prune, **kwargs)
    ng, u_xyz, u_vol, atom_template_offsets, atom_grid_offsets = _pack_unique_atom_grids(mol, n, tab)
    return ng, u_xyz, u_vol, None, atom_template_offsets, atom_grid_offsets


def _native_source_ctypes(u_xyz, u_vol, rad_args):
    if rad_args is not None:
        n_elements, n_angular_grids, *arrs = rad_args
        return (ctypes.c_void_p(0), ctypes.c_void_p(0), n_elements, n_angular_grids,
                *(a.ctypes for a in arrs))
    return (u_xyz.ctypes, u_vol.ctypes, 0, 0, *(ctypes.c_void_p(0),) * 7)


def _pack_unique_atom_grids(mol, n, atom_grids_tab):
    unique_map = {}
    u_r_list = []
    u_w_list = []
    u_off_cur = 0
    atom_template_offsets = np.empty(n, dtype=np.int32)
    atom_grid_offsets = np.empty(n + 1, dtype=np.int32)
    atom_grid_offsets[0] = 0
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
        atom_template_offsets[i], count = unique_map[uid]
        atom_grid_offsets[i + 1] = atom_grid_offsets[i] + count
    ng = int(atom_grid_offsets[n])
    if ng == 0:
        return 0, None, None, atom_template_offsets, atom_grid_offsets
    if len(u_r_list) == 1:
        u_xyz = u_r_list[0]
        u_vol = u_w_list[0]
    else:
        u_xyz = np.ascontiguousarray(np.vstack(u_r_list), dtype=np.float64)
        u_vol = np.ascontiguousarray(np.hstack(u_w_list), dtype=np.float64)
    return ng, u_xyz, u_vol, atom_template_offsets, atom_grid_offsets


class Grids(gg.Grids):
    """Keep packed panels for NumInt and unpack only for point-list consumers."""

    def __init__(self, mol):
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        self.symmetry = mol.symmetry
        self.atom_grid = {}  # Triggers reset() in PySCF's __setattr__.

    @property
    def coords(self):
        if self._coords is None and self._panels is not None:
            points = self._panels.transpose(0, 2, 1).reshape(-1, 3)[:self.size]
            points.flags.writeable = False
            self._coords = points
        return self._coords

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self._panels = self._coords = self.weights = None
        self._screen = self._overlap = self._vpairs = None
        self.non0tab = self.screen_index = None
        self.atm_idx = self.quadrature_weights = None
        return self

    def make_mask(self, *args, **kwargs):
        raise NotImplementedError('Native grids use 64-point shell screening')

    def prune_by_density_(self, rho, threshold=0):
        return self

    def build(self, mol=None, with_non0tab=False, sort_grids=True, **kwargs):
        if mol is None:
            mol = self.mol
        assert sort_grids
        assert self.becke_scheme is gg.original_becke
        assert self.radii_adjust in (None, radi.treutler_atomic_radii_adjust,
                                     radi.becke_atomic_radii_adjust)
        assert mol.nbas > 0
        self.reset(mol)
        if self.verbose >= lib.logger.WARN:
            self.check_sanity()
        atoms = np.ascontiguousarray(mol.atom_coords(), dtype=np.float64)
        n = len(atoms)
        ng, u_xyz, u_vol, rad_args, atom_template_offsets, atom_grid_offsets = _prepare_grid_inputs(
            self, mol, n, **kwargs)
        assert ng > 0

        adjust = _make_radii_adjust_table(mol, n, self.radii_adjust, self.atomic_radii)

        n_panels_cap = (ng + PANEL_SIZE - 1) // PANEL_SIZE
        panels_buf = np.empty((n_panels_cap, 3, PANEL_SIZE), dtype=np.float64)
        weights_buf = np.empty(ng, dtype=np.float64)
        screen_buf = np.empty((n_panels_cap, mol.nbas), dtype=np.uint8)

        ng_act = libdft.dft_build_native_grid(
            int(mol.cart), mol.nbas,
            mol._atm.ctypes, mol._bas.ctypes, mol._env.ctypes,
            ni.NBINS, ctypes.c_double(self.cutoff),
            n, ng,
            *_native_source_ctypes(u_xyz, u_vol, rad_args),
            atom_template_offsets.ctypes, atom_grid_offsets.ctypes, atoms.ctypes, adjust.ctypes,
            panels_buf.ctypes, weights_buf.ctypes, screen_buf.ctypes,
        )
        n_panels_act = (ng_act + PANEL_SIZE - 1) // PANEL_SIZE
        panels_buf.flags.writeable = False
        self._panels = panels_buf[:n_panels_act]
        self._screen = screen_buf[:n_panels_act]
        self.weights = weights_buf[:ng_act]
        overlap_raw = mol.get_overlap_cond()
        self._vpairs = np.ascontiguousarray(overlap_raw < -np.log(ni.NumInt.cutoff))
        self._overlap = np.ascontiguousarray(np.exp(-overlap_raw))
        lib.logger.info(self, 'tot grids = %d', ng_act)
        return self
