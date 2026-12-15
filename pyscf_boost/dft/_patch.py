"""Install and restore the molecular DFT patches."""

from pyscf.dft import gen_grid as gg, numint as ni

from .gen_grid import (
    _grid_build, _grid_prune, _grid_setattr, _order, _partition, _set_grid_attr,
    get_partition, grids_build, grids_prune_by_density_, hilbert_order,
)
from .numint import _rks, _uks, nr_rks, nr_uks


def enable():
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
