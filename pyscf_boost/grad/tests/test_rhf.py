import numpy as np
from pyscf import gto, scf

from pyscf_boost.grad.rhf import _jk_energy_per_atom
from pyscf_boost.scf.vhf import VHFOpt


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
