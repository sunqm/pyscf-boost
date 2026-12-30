import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.grad import rks

from pyscf_boost.dft._patch import _OriginalGrids, _OriginalNumInt
from pyscf_boost.dft.gen_grid import Grids
from pyscf_boost.dft.numint import NumInt
from pyscf_boost.grad.rks import _exc_response, _nlc_response
from pyscf_boost.tests.test_isa import isa


@pytest.mark.parametrize('xc', ['LDA,VWN', 'PBE', 'R2SCAN'])
def test_exc_full_response(xc):
    mol = gto.M(atom='H 0 0 0; F 0 0 1.8', unit='Bohr', basis='cc-pvdz', verbose=0)
    dm = scf.hf.init_guess_by_minao(mol)
    ni = NumInt()
    grids = Grids(mol)
    grids.level = 0
    grad = _exc_response(ni, mol, grids, xc, dm, hermi=1, grid_response=True)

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


@pytest.mark.usefixtures('isa')
@pytest.mark.parametrize('xc', ['B3LYP', 'WB97M-V', 'CAM-B3LYP', 'WB97X'])
def test_low_rank_response(xc):
    # A nonsymmetric geometry exercises all three components and f-shell Hessians.
    mol = gto.M(atom='O 0 0 0; H .1 -.76 .59; H .35 .73 .6', basis='cc-pvtz', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    grids = Grids(mol)
    ref_grid = dft.gen_grid.Grids(mol)
    grids.level = ref_grid.level = 0
    # Reuse the grid and AO norms populated by the SCF integration.
    ni = NumInt()
    ni.nr_rks(mol, grids, xc, dm)
    grad = _exc_response(ni, mol, grids, xc, dm, hermi=1, grid_response=True)
    ref, vmat = rks.get_vxc_full_response(dft.numint.NumInt(), mol, ref_grid, xc, dm)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        ref[ia] += 2 * np.einsum('xij,ji->x', vmat[:, p0:p1], dm[:, p0:p1])
    np.testing.assert_allclose(grad, ref, atol=1e-9, rtol=0)


def test_fractional_occupations():
    # Stretch H2 and partially occupy the antibonding orbital. Dropping the
    # orbital tags selects the direct product for the same density.
    mol = gto.M(atom='H 0 0 0; H 0 0 2', basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run()
    occ = mf.mo_occ.copy()
    occ[:2] = 1.5, .5
    dm = mf.make_rdm1(mo_occ=occ)
    ni = NumInt()
    grids = Grids(mol)
    grids.level = 0
    projected = _exc_response(ni, mol, grids, 'R2SCAN', dm, hermi=1, grid_response=True)
    direct = _exc_response(ni, mol, grids, 'R2SCAN', np.asarray(dm), hermi=1, grid_response=True)
    np.testing.assert_allclose(projected, direct, atol=1e-9, rtol=0)


# cc-pV5Z exercises the solid harmonic recurrence for h shells.
@pytest.mark.parametrize('basis', ['sto-3g', 'cc-pv5z'])
def test_vv10_full_response(basis):
    mol = gto.M(atom='H 0 0 0; F 0 0 1', basis=basis, verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    grids = Grids(mol)
    grids.level = 0
    xc = '0.5*VV10'
    ni = NumInt()
    assert not ni.vv10_interpolation

    def energy(dz):
        coords = mol.atom_coords()
        coords[1, 2] += dz
        displaced = mol.set_geom_(coords, unit='Bohr', inplace=False)
        grid = _OriginalGrids(displaced)
        grid.level = 0
        return _OriginalNumInt().nr_nlc_vxc(displaced, grid.build(), xc, dm)[1]

    h = 1e-4
    dz = (energy(h) - energy(-h)) / (2*h)
    for interpolate in (False, True):
        ni.vv10_interpolation = interpolate
        grad = _nlc_response(ni, mol, grids, xc, dm, hermi=1, grid_response=True)
        np.testing.assert_allclose(grad.sum(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(grad[1, 2], dz, atol=1e-8)


@pytest.mark.usefixtures('isa')
@pytest.mark.parametrize('method', [scf.UHF, scf.ROHF])
def test_vv10_open_shell_orbitals(method):
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='cc-pvtz', spin=1, verbose=0)
    dm = method(mol).run().make_rdm1()
    grids = Grids(mol)
    grids.level = 0
    ni = NumInt()
    grad = _nlc_response(ni, mol, grids, 'WB97M-V', dm, hermi=1, grid_response=True)
    ref = _nlc_response(ni, mol, grids, 'WB97M-V', np.asarray(dm), hermi=1, grid_response=True)
    np.testing.assert_allclose(grad, ref, atol=1e-9, rtol=0)
