import numpy as np
import pytest
from pyscf import grad, gto

from pyscf_boost.grad import rhf, rks, uhf, uks


@pytest.mark.parametrize('basis, pseudo', [('cc-pvdz', None), ('gth-dzv', 'gth-pbe')])
@pytest.mark.parametrize('method, module, xc', [
    ('RHF', rhf, None),
    ('UHF', uhf, None),
    ('RKS', rks, 'B3LYP'),
    ('UKS', uks, 'CAM-B3LYP'),
])
def test_gradients(method, module, xc, basis, pseudo):
    spin = int(method.startswith('U'))
    mol = gto.M(atom='O 0 0 0; H .3 .4 .83; H .2 -.81 .56',
                charge=spin, spin=spin, basis=basis, pseudo=pseudo, verbose=0)

    def run():
        mf = getattr(mol, method)()
        if xc:
            mf.xc = xc
            mf.grids.level = 0
            mf.small_rho_cutoff = 0
        return mf.run(conv_tol=1e-12)

    original = getattr(grad, method)
    ref = run().Gradients()
    fixed = ref.kernel()
    if xc:
        ref.grid_response = True
        full = ref.kernel()

    from pyscf_boost import patch_pyscf
    patch_pyscf.enable()
    try:
        mf = run()
        g = mf.nuc_grad_method()
        assert type(g) is type(mf.Gradients()) is module.Gradients
        assert getattr(grad, method) is module.Gradients
        np.testing.assert_allclose(g.kernel(), fixed, atol=1e-8, rtol=0)
        if xc:
            g.grid_response = True
            np.testing.assert_allclose(g.kernel(atmlst=[1, 0]), full[[1, 0]], atol=1e-8, rtol=0)
    finally:
        patch_pyscf.disable()
    assert getattr(grad, method) is original


@pytest.mark.parametrize('method, xc, nlc', [('RKS', 'WB97M-V', ''), ('UKS', 'PBE', 'VV10')])
def test_nlc_gradients(method, xc, nlc):
    spin = int(method == 'UKS')
    mol = gto.M(atom='O 0 0 0; H .3 .4 .83; H .2 -.81 .56',
                charge=spin, spin=spin, basis='cc-pvdz', verbose=0)

    def build():
        mf = getattr(mol, method)(xc=xc)
        mf.nlc = nlc
        mf.grids.level = mf.nlcgrids.level = 0
        mf.small_rho_cutoff = 0
        return mf

    # Compare derivatives at identical orbitals on both grids.
    mf = build().run()
    ref = mf.Gradients()
    fixed = ref.kernel()
    ref.grid_response = True
    full = ref.kernel()

    from pyscf_boost import patch_pyscf
    patch_pyscf.enable()
    try:
        g = build().Gradients()
        mo = mf.mo_energy, mf.mo_coeff, mf.mo_occ
        np.testing.assert_allclose(g.kernel(*mo), fixed, atol=1e-8, rtol=0)
        g.grid_response = True
        np.testing.assert_allclose(g.kernel(*mo), full, atol=1e-8, rtol=0)
    finally:
        patch_pyscf.disable()
