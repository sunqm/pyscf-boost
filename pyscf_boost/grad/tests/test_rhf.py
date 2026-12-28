import numpy as np
from pyscf import gto, scf
from pyscf.grad import rhf

from pyscf_boost.grad.rhf import _jk_energy_per_atom
from pyscf_boost.scf.vhf import VHFOpt
from pyscf_boost.tests.test_isa import isa


def test_jk_energy_per_atom():
    mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11',
                basis='sto-3g', unit='B')
    opt = VHFOpt(mol)
    dm = mol.RHF().get_init_guess()
    spins = np.array([.6 * dm, .4 * dm])

    def energies(coords):
        m = mol.set_geom_(coords, unit='B', inplace=False)
        vj, vk = scf.hf.get_jk(m, dm)
        j = .5 * np.einsum('ij,ij', vj, dm)
        k = .25 * np.einsum('ij,ij', vk, dm)
        with m.with_range_coulomb(.3):
            vk_lr = scf.hf.get_jk(m, spins, with_j=False)[1]
        with m.with_range_coulomb(-.3):
            vk_sr = scf.hf.get_jk(m, spins, with_j=False)[1]
        k_spin = .5 * np.einsum('sij,sij', .7 * vk_lr + .2 * vk_sr, spins)
        return np.array([j - k, j - k_spin])

    coords = mol.atom_coords()
    ref = np.empty((2, mol.natm, 3))
    for atom, axis in np.ndindex(coords.shape):
        step = np.zeros_like(coords)
        step[atom, axis] = 1e-5
        ref[:, atom, axis] = (energies(coords + step) - energies(coords - step)) / 2e-5
    grad = _jk_energy_per_atom(opt, dm)
    grad_spin = _jk_energy_per_atom(opt, spins, omega=.3, lr_factor=.7, sr_factor=.2)
    np.testing.assert_allclose([grad, grad_spin], ref, atol=1e-8, rtol=0)


def test_jk_energy_per_atom_uhf(isa):
    mol = gto.M(atom='O 0 0 0; H .3 .4 .83', basis='cc-pvdz', spin=1, verbose=0)
    dm = mol.UHF().run().make_rdm1()
    vj, vk = rhf.get_jk(mol, dm)
    rows = np.einsum('xij,ij->xi', vj.sum(axis=0), dm.sum(axis=0))
    opt = VHFOpt(mol)
    ref_j = [2 * rows[:, i:j].sum(axis=1) for i, j in mol.aoslice_by_atom()[:, 2:]]
    grad_j = _jk_energy_per_atom(opt, dm, k_factor=0.)
    np.testing.assert_allclose(grad_j, ref_j, atol=1e-9, rtol=0)
    with mol.with_range_coulomb(.3):
        vk_lr = rhf.get_k(mol, dm)
    # Cover both the mixed Rys table and separate full and long-range builds.
    for k, kwargs in [
        (vk, {}),
        (.15 * vk + .85 * vk_lr, dict(omega=.3, lr_factor=1., sr_factor=.15)),
        (.1 * vk + .9 * vk_lr, dict(omega=.3, lr_factor=1., sr_factor=.1)),
    ]:
        jk = rows - np.einsum('sxij,sij->xi', k, dm)
        ref = [2 * jk[:, i:j].sum(axis=1) for i, j in mol.aoslice_by_atom()[:, 2:]]
        grad = _jk_energy_per_atom(opt, dm, **kwargs)
        np.testing.assert_allclose(grad, ref, atol=1e-9, rtol=0)


def test_grad_j_i_shell(isa):
    # Two i shells require Hermite order 13 per pair and an order-26 R tensor.
    mol = gto.M(atom='He 0 0 0; He 1.13 1 2', unit='B',
                basis={'He': [[0, [.7, 1.]], [6, [.7, 1.]]]}, verbose=0)
    dm = np.random.default_rng(6865).normal(size=(mol.nao, mol.nao))
    dm = (dm + dm.T) * .5
    rows = np.einsum('xij,ij->xi', rhf.get_j(mol, dm), dm)
    ref = [2 * rows[:, i:j].sum(axis=1) for i, j in mol.aoslice_by_atom()[:, 2:]]
    grad = _jk_energy_per_atom(VHFOpt(mol, direct_scf_tol=0.), dm, k_factor=0.)
    np.testing.assert_allclose(grad, ref, atol=1e-9, rtol=0)
