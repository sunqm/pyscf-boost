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
    atom_element_ids = np.empty(n, dtype=np.int32)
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
            rad_list.append(rad)
            rw_list.append(4 * np.pi * rad**2 * dr)
            if callable(prune):
                angs_list.append(prune(chg, rad, n_ang))
            else:
                angs_list.append(np.full(n_rad, n_ang, dtype=np.int32))
            element_radial_offsets.append(element_radial_offsets[-1] + len(rad))
        atom_element_ids[ia] = element_id

    radial_coords = np.concatenate(rad_list, dtype=np.float64)
    radial_weights = np.concatenate(rw_list, dtype=np.float64)
    element_radial_offsets = np.asarray(element_radial_offsets, dtype=np.int32)
    distinct_angs, angular_grid_ids = np.unique(np.concatenate(angs_list), return_inverse=True)
    angular_grid_ids = angular_grid_ids.astype(np.int32)
    angular_grids = [gg.MakeAngularGrid(int(n_ang)).reshape(-1, 4) for n_ang in distinct_angs]
    angular_coords_weights = np.vstack(angular_grids)
    angular_sizes = np.array([len(grid) for grid in angular_grids], dtype=np.int32)
    angular_offsets = np.cumsum([0, *angular_sizes], dtype=np.int32)

    # SIMD expansion can write up to 16 lanes at the end of each template.
    element_sizes = np.add.reduceat(angular_sizes[angular_grid_ids], element_radial_offsets[:-1])
    element_grid_offsets = np.cumsum([0, *(element_sizes + 16)], dtype=np.int32)
    atom_grid_offsets = np.cumsum([0, *element_sizes[atom_element_ids]], dtype=np.int32)
    tables = (radial_coords, radial_weights, angular_grid_ids, element_radial_offsets,
              element_grid_offsets, angular_coords_weights, angular_offsets,
              atom_element_ids, atom_grid_offsets)
    return int(atom_grid_offsets[-1]), len(rad_list), len(angular_grids), tables


class Grids(gg.Grids):
    """Keep packed panels for NumInt and unpack only for point-list consumers."""

    def __init__(self, mol):
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        self.symmetry = mol.symmetry
        object.__setattr__(self, 'atom_grid', {})
        self.reset()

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
        self._atm_idx = None
        self._screen = self._overlap = self._vpairs = None
        # Cached per-panel norms of AO values and gradients. NumInt uses them
        # to estimate roundoff and decide which density products can use FP32.
        self._ao_norms = None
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
        atoms = mol.atom_coords()
        n = len(atoms)
        ng, n_elements, n_angular_grids, tables = _prepare_radial_angular_tables(
            self, mol, n, **kwargs)
        assert ng > 0

        adjust = _make_radii_adjust_table(mol, n, self.radii_adjust, self.atomic_radii)

        n_panels_cap = (ng + PANEL_SIZE - 1) // PANEL_SIZE
        panels_buf = np.empty((n_panels_cap, 3, PANEL_SIZE), dtype=np.float64)
        weights_buf = np.empty(ng, dtype=np.float64)
        atm_idx_buf = np.empty(ng, dtype=np.int32)
        screen_buf = np.empty((n_panels_cap, mol.nbas), dtype=np.uint8)
        shell_sizes = np.diff(mol.ao_loc_nr())
        norm_offsets = np.empty(n_panels_cap + 1, dtype=np.int64)

        ng_act = libdft.dft_build_native_grid(
            int(mol.cart), mol.nbas,
            mol._atm.ctypes, mol._bas.ctypes, mol._env.ctypes,
            shell_sizes.ctypes, ni.NBINS, ctypes.c_double(self.cutoff),
            n, ng, n_elements, n_angular_grids, *(table.ctypes for table in tables),
            atoms.ctypes, adjust.ctypes,
            panels_buf.ctypes, weights_buf.ctypes, atm_idx_buf.ctypes,
            screen_buf.ctypes, norm_offsets.ctypes,
        )
        n_panels_act = (ng_act + PANEL_SIZE - 1) // PANEL_SIZE
        panels_buf.flags.writeable = False
        self._panels = panels_buf[:n_panels_act]
        self._screen = screen_buf[:n_panels_act]
        self.weights = weights_buf[:ng_act]
        self._atm_idx = atm_idx_buf[:ng_act]

        # Shell screening sizes the cache. NumInt fills the AO norms lazily.
        offsets = norm_offsets[:n_panels_act + 1]
        self._ao_norms = offsets, np.zeros((offsets[-1], 2), dtype=np.float32)

        overlap_raw = mol.get_overlap_cond()
        self._vpairs = overlap_raw < -np.log(ni.NumInt.cutoff)
        self._overlap = np.exp(-overlap_raw)
        lib.logger.info(self, 'tot grids = %d', ng_act)
        return self
