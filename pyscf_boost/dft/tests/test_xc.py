import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf_boost import misc
from pyscf_boost.dft import _patch as p


@pytest.fixture
def mol():
    return gto.M(atom='O 0 0 0; H 0 -.76 .59; H 0 .76 .59', basis='cc-pvdz', verbose=0)


def grids(mol):
    g = dft.gen_grid.Grids(mol)
    g.level = 0
    return g.build(with_non0tab=True)


def test_grid(mol):
    g = grids(mol)
    try:
        p.enable()
        h = grids(mol)
        for a in (g, h):
            a._select_grids(np.lexsort((a.atm_idx, *a.coords.T)))
        for name in ('coords', 'weights', 'quadrature_weights', 'atm_idx'):
            np.testing.assert_allclose(getattr(h, name), getattr(g, name), atol=1e-12, rtol=1e-13)
    finally:
        p.disable()


@pytest.mark.parametrize('isa', ['avx2', 'avx512'])
@pytest.mark.parametrize('cart', [False, True])
def test_numint(mol, cart, isa, monkeypatch):
    monkeypatch.setattr(misc, 'ISA', isa)
    if not misc.has_supported_isa():
        pytest.skip(isa)
    mol.cart = cart
    dm = scf.hf.init_guess_by_minao(mol)
    ni = dft.numint.NumInt()
    g = grids(mol)
    for xc in ('PBE', 'B3LYP', 'WB97X', 'R2SCAN', 'WB97M_V'):
        for fn, ref, d in [(p.nr_rks, p._rks, dm),
                           (p.nr_uks, p._uks, (dm*.6, dm*.4))]:
            expected = ref(ni, mol, g, xc, d)
            result = fn(ni, mol, g, xc, d, max_memory=1)
            for a, b in zip(expected, result):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)


def test_scf(mol):
    def energy():
        mf = dft.RKS(mol, xc='PBE')
        mf.grids.level = 0
        e = mf.kernel()
        assert mf.converged
        return e

    ref = energy()
    try:
        p.enable()
        assert abs(energy()-ref) < 1e-9
    finally:
        p.disable()
    assert dft.numint.NumInt.nr_rks is p._rks


def test_fallbacks(mol):
    g = grids(mol)
    dm = scf.hf.init_guess_by_minao(mol)
    ni = dft.numint.NumInt()
    for xc, d, hermi in [('LDA,VWN', dm, 1), ('PBE', dm.astype(complex), 1),
                         ('PBE', [dm, dm], 1), ('PBE', dm, 0)]:
        expected = p._rks(ni, mol, g, xc, d, hermi=hermi)
        result = p.nr_rks(ni, mol, g, xc, d, hermi=hermi)
        for a, b in zip(expected, result):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)
