import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.grad import uks

from pyscf_boost.dft.gen_grid import Grids
from pyscf_boost.dft.numint import NumInt
from pyscf_boost.grad.rks import _exc_response
from pyscf_boost.tests.test_isa import isa


@pytest.mark.usefixtures('isa')
@pytest.mark.parametrize('xc,basis', [
    ('LDA,VWN', 'sto-3g'),
    ('PBE', {'O': 'cc-pvdz', 'H': 'sto-3g'}),
    ('B3LYP', 'cc-pvdz'),
    ('R2SCAN', 'sto-3g'),
    ('WB97M-V', 'cc-pvtz'),
])
def test_exc_full_response(xc, basis):
    # OH has ranks 5 and 4. With 15 AOs only beta qualifies for projection.
    mol = gto.M(atom='O 0 0 0; H .3 .4 .83', basis=basis, spin=1, verbose=0)
    dm = scf.UHF(mol).run().make_rdm1()
    grids = Grids(mol)
    ref_grid = dft.gen_grid.Grids(mol)
    grids.level = ref_grid.level = 0
    ni = NumInt()
    ni.nr_uks(mol, grids, xc, dm)
    grad = _exc_response(ni, mol, grids, xc, dm, hermi=1, grid_response=True)

    ref, vmat = uks.get_vxc_full_response(dft.numint.NumInt(), mol, ref_grid, xc, dm)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        ref[ia] += 2 * np.einsum('sxij,sji->x', vmat[:, :, p0:p1], dm[:, :, p0:p1])
    np.testing.assert_allclose(grad, ref, atol=1e-9, rtol=0)


def test_equal_spin_response():
    # Equal spin densities must recover the restricted gradient, including
    # the mixed-spin GGA term and a single partition-weight response.
    mol = gto.M(atom='O 0 0 0; H .1 -.76 .59; H .35 .73 .6', basis='cc-pvdz', verbose=0)
    dm = scf.hf.init_guess_by_minao(mol)
    grids = Grids(mol)
    grids.level = 0
    ni = NumInt()
    ref = _exc_response(ni, mol, grids, 'PBE', dm, hermi=1, grid_response=True)
    spins = np.stack([dm, dm]) * .5
    grad = _exc_response(ni, mol, grids, 'PBE', spins, hermi=1, grid_response=True)
    np.testing.assert_allclose(grad, ref, atol=1e-9, rtol=0)
