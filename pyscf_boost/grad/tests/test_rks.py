import numpy as np
import pytest
from pyscf import dft, gto, scf

from pyscf_boost.dft.gen_grid import Grids
from pyscf_boost.dft.numint import NumInt
from pyscf_boost.grad.rks import get_exc_full_response


@pytest.mark.parametrize('xc', ['LDA,VWN', 'PBE', 'R2SCAN'])
def test_exc_full_response(xc):
    mol = gto.M(atom='H 0 0 0; F 0 0 1.8', unit='Bohr', basis='cc-pvdz', verbose=0)
    dm = scf.hf.init_guess_by_minao(mol)
    ni = NumInt()
    grids = Grids(mol)
    grids.level = 0
    grad, _ = get_exc_full_response(ni, mol, grids, xc, dm)

    def energy(dz):
        coords = mol.atom_coords()
        coords[1, 2] += dz
        displaced = mol.set_geom_(coords, unit='Bohr', inplace=False)
        grid = dft.gen_grid.Grids(displaced)
        grid.level = grids.level
        return dft.numint.NumInt().nr_rks(displaced, grid, xc, dm)[1]

    step = 1e-4
    dz = (energy(step) - energy(-step)) / (2 * step)
    np.testing.assert_allclose(grad, [[0, 0, -dz], [0, 0, dz]], atol=1e-6)
