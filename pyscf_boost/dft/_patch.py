"""Install and restore the molecular DFT patches."""

from pyscf import dft
from pyscf.dft import gen_grid as gg, numint as ni

from .gen_grid import Grids
from .numint import NumInt

_OriginalGrids = gg.Grids
_OriginalNumInt = ni.NumInt


def enable():
    ni.NumInt = NumInt
    dft.Grids = gg.Grids = Grids


def disable():
    ni.NumInt = _OriginalNumInt
    dft.Grids = gg.Grids = _OriginalGrids
