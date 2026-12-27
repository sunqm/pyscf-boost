import sys

import numpy as np
from pyscf import gto, lib, scf

_original_init_direct_scf = scf.hf.SCF.init_direct_scf
_original_jk = {cls: cls.get_jk for cls in (scf.hf.SCF, scf.hf.RHF, scf.uhf.UHF)}

from pyscf_boost import misc
from pyscf_boost.scf.vhf import VHFOpt, get_j, get_jk, get_k
from pyscf_boost.tests.test_isa import isa


def _ref_k(mol, dm, hermi=1):
    _, vk = scf.hf.get_jk(mol, dm, hermi=hermi, vhfopt=None, with_j=False, with_k=True)
    return vk


def test_md_j():
    rng = np.random.default_rng(5)
    for basis, cart in [('sto-3g', False), ('cc-pvdz', False), ('cc-pvdz', True)]:
        mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11',
                    basis=basis, cart=cart, unit='B')
        shape = (2, mol.nao, mol.nao)
        dm = rng.standard_normal(shape)
        ref_j, ref_k = scf.hf.get_jk(mol, dm, hermi=0)
        vj, vk = get_jk(mol, dm, hermi=0, with_j=True, direct_scf_tol=0)
        assert np.max(np.abs(vj - ref_j)) < 1e-12
        assert np.max(np.abs(vk - ref_k)) < 1e-12

        d = dm[0]
        vj, vk = get_jk(mol, (d + d.T) * .5, with_j=True, with_k=False)
        assert vk is None
        assert np.max(np.abs(vj - ref_j[0])) < 1e-12

        z = d + 1j * rng.standard_normal(d.shape)
        hermitian = (z + z.conj().T) * .5
        out = np.empty_like(hermitian)
        vj, vk = get_jk(mol, hermitian, hermi=1, with_j=True, with_k=False, out=out)
        assert vk is None
        np.testing.assert_allclose(out, ref_j[0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(vj, ref_j[0], atol=1e-12, rtol=0)


def test_md_j_zero_density():
    mol = gto.M(atom='He 0 0 0', basis='cc-pvdz')
    dm = np.zeros((mol.nao, mol.nao))
    j, _ = get_jk(mol, dm, with_j=True, with_k=False, direct_scf_tol=0.)
    np.testing.assert_array_equal(j, dm)


def test_md_j_tiled_bounds_cache(isa):
    # Distant centers let the second build prune interatomic products
    # before the E transform. The one-center products alone exceed the
    # 576 KiB single-tile limit on both ISAs.
    basis = [[l, *[[a, 1.] for a in np.geomspace(l, 5*l, 4)]] for l in (1, 2)]
    mol = gto.M(atom=[('He', (0, 0, i*12)) for i in range(100)], basis=basis, unit='B')
    dm = np.random.default_rng(12).normal(size=(mol.nao, mol.nao))
    # Limit the reference build to density blocks involving the first atom.
    dm[8:, 8:] = 0.
    dm = (dm + dm.T) * .5
    ref = scf.hf.SCF(mol).get_j(dm=dm)
    opt = VHFOpt(mol)
    for scale in (1., -.5):
        j, _ = get_jk(mol, dm*scale, vhfopt=opt, with_j=True, with_k=False)
        np.testing.assert_allclose(j, ref*scale, atol=1e-12, rtol=0)


def test_md_j_screening_and_threads(isa):
    # Shared s/p exponents, general contractions and high-order R tensors.
    mol = gto.M(atom='He1 0 0 0; He 1 2 0; He 8 0 0; He 14 2 1', unit='B',
                basis={'He1': [[0, [2., .3, .5], [.5, .2, .7]],
                               [1, [2., .4], [.5, .8]], [4, [.8, 1.]]],
                       'He': 'cc-pvdz'})
    dm = np.random.default_rng(29).standard_normal((mol.nao, mol.nao))
    ref = scf.hf.get_jk(mol, dm, hermi=0, with_k=False)[0]
    # J is translation invariant even far from the coordinate origin.
    mol.set_geom_(mol.atom_coords() + 5000., unit='B')
    for threads in (1, 4):
        with lib.with_omp_threads(threads):
            for tol in (0., 1e-13, 1e-11):
                j, _ = get_jk(mol, dm, hermi=0, with_j=True, with_k=False,
                              direct_scf_tol=tol)
                assert np.max(np.abs(j-ref)) < max(1e-12, 30*tol)


def test_md_j_mixed_precision(isa):
    # The water trimer has weak interatomic products through pair order three.
    atoms = [(s, (x, y, z)) for x in (0, 2.9, 5.8)
             for s, y, z in [('O', 0, 0), ('H', .757, .587), ('H', -.757, .587)]]
    mol = gto.M(atom=atoms, basis='def2-svp', verbose=0)
    dm = scf.RHF(mol).get_init_guess(key='minao')
    ref = scf.hf.get_jk(mol, dm, with_k=False)[0]
    opt = VHFOpt(mol)
    for tol in (1e-13, 1e-11, 0.):
        j = get_j(mol, dm, vhfopt=opt, direct_scf_tol=tol)
        np.testing.assert_allclose(j, ref, atol=10*tol if tol else 1e-12, rtol=0)


def test_independent_jk_caches():
    mol = gto.M(atom='O 0 0 0; H 0 1 1; H 0 -1 1', basis='cc-pvdz')
    dm = np.eye(mol.nao)
    ref_j, ref_k = scf.hf.get_jk(mol, dm)
    opt = VHFOpt(mol)
    j = get_j(mol, dm, vhfopt=opt)
    np.testing.assert_allclose(j, ref_j, atol=1e-12, rtol=0)
    assert opt._j_cache is not None and opt._k_cache is None
    j_cache = opt._j_cache
    k = get_k(mol, dm, vhfopt=opt)
    np.testing.assert_allclose(k, ref_k, atol=1e-12, rtol=0)
    assert opt._j_cache is j_cache and opt._k_cache is not None

    opt = VHFOpt(mol)
    get_k(mol, dm, vhfopt=opt)
    assert opt._k_cache is not None and opt._j_cache is None
    k_cache = opt._k_cache
    j, k = get_jk(mol, dm, vhfopt=opt, with_j=True, with_k=True)
    assert opt._k_cache is k_cache and opt._j_cache is not None
    np.testing.assert_allclose(j, ref_j, atol=1e-12, rtol=0)
    np.testing.assert_allclose(k, ref_k, atol=1e-12, rtol=0)


def test_md_j_reuse():
    mol = gto.M(atom='O 0 0 0; H 0 1 1; H 0 -1 1', basis='cc-pvdz')
    opt = VHFOpt(mol)
    dm = np.random.default_rng(319).normal(size=(2, mol.nao, mol.nao))
    # Compare J-only reuse with an optimizer already initialized for K.
    exchange_opt = VHFOpt(mol)
    get_k(mol, dm[0], hermi=0, vhfopt=exchange_opt)
    for scale in (1., 1e-7, 0., -1.):
        d = dm * scale
        ref = get_jk(mol, d, hermi=0, with_j=True, with_k=False, direct_scf_tol=0)[0]
        for handle in (opt, exchange_opt):
            j, _ = get_jk(mol, d, hermi=0, vhfopt=handle, with_j=True, with_k=False)
            assert np.max(np.abs(j - ref)) < 3e-12
    assert opt._k_cache is None
    assert exchange_opt._j_cache is not None


def test_k_zero_density():
    mol = gto.M(atom='He 0 0 0', basis='sto-3g')
    out = np.ones((mol.nao, mol.nao))
    vk = get_k(mol, np.zeros_like(out), out=out)
    assert not vk.any() and not out.any()


def test_range_separated_k(isa):
    mol = gto.M(atom='O 0 0 0; H 0 0 1; H 1 0 0', basis='6-31g*')
    dm = np.random.default_rng(27).normal(size=(2, mol.nao, mol.nao))
    opt = VHFOpt(mol)
    j, full = scf.hf.get_jk(mol, dm, hermi=0)
    lr = scf.hf.get_jk(mol, dm, hermi=0, omega=.3, with_j=False)[1]
    sr = scf.hf.get_jk(mol, dm, hermi=0, omega=-.3, with_j=False)[1]

    with mol.with_range_coulomb(-.3):
        # Roundoff in libcint 6.2.0's five-root quadrature makes PySCF's
        # short-range K differ from full - lr by up to 4.2e-12 here.
        np.testing.assert_allclose(get_k(mol, dm, 0, opt), sr, atol=5e-12, rtol=0)
    np.testing.assert_allclose(get_k(mol, dm, 0, opt, .3), lr, atol=1e-12, rtol=0)
    vj, vk = get_jk(mol, dm, 0, opt, omega=.3, lr_factor=.65, sr_factor=.19)
    np.testing.assert_allclose(vj, j, atol=1e-12, rtol=0)
    np.testing.assert_allclose(vk, .65 * lr + .19 * sr, atol=1e-12, rtol=0)

    out = np.empty_like(dm)
    for ratio in (.1, .2, 7., 8.):
        get_k(mol, dm, 0, opt, .3, lr_factor=ratio/8, sr_factor=.125, out=out)
        np.testing.assert_allclose(out, (ratio * lr + sr)/8, atol=1e-12, rtol=0)
    np.testing.assert_allclose(get_k(mol, dm, 0, opt), full, atol=1e-12, rtol=0)


def test_mixed_k_high_l(isa):
    # Extend the same mixed table across the 9-root grid boundary.
    for l in (4, 6):
        mol = gto.M(atom='H1 0 0 0; H2 .8 .5 -.4', unit='B',
                    basis={'H1': [[l, [.7, 1.]]], 'H2': [[l-1, [.5, 1.]]]})
        dm = np.random.default_rng(17).normal(size=(mol.nao, mol.nao))
        lr = scf.hf.get_jk(mol, dm, hermi=0, omega=.4, with_j=False)[1]
        vk = get_k(mol, dm, 0, omega=.4, lr_factor=1., sr_factor=.25)
        np.testing.assert_allclose(vk, .25 * _ref_k(mol, dm, 0) + .75 * lr, atol=1e-12, rtol=0)


def test_k_sp_batch(isa):
    # The core s shell has six primitives, so its self-pair exceeds 16 products.
    mol = gto.M(atom='O 0 0 0; O 0 0 1.3; H 0 1 0; H 0 1 1.3', basis='6-31g')
    a = np.random.default_rng(72).normal(size=(3, mol.nao, mol.nao))
    at = a.transpose(0, 2, 1)
    for hermi, dm in ((0, a), (1, a + at), (2, a - at)):
        ref = _ref_k(mol, dm, hermi)
        for threads in (1, 4):
            with lib.with_omp_threads(threads):
                vk = get_k(mol, dm, hermi=hermi, direct_scf_tol=0.)
            assert np.max(np.abs(vk - ref)) < 1e-12


def test_k_two_center_gf(isa):
    for cart in (False, True):
        mol = gto.M(atom='H1 0 0 0; H2 .8 .5 -.4', cart=cart, unit='B',
                    basis={'H1': [[4, [.7, 1.]]], 'H2': [[3, [.5, 1.]]]})
        a = np.random.default_rng(17).normal(size=(mol.nao, mol.nao))
        for hermi, dm in ((0, a), (1, a + a.T), (2, a - a.T)):
            vk = get_k(mol, dm, hermi=hermi, direct_scf_tol=0.)
            assert np.max(np.abs(vk - _ref_k(mol, dm, hermi))) < 1e-12


def test_get_k_sph_and_cart(isa):
    mol = gto.M(
        atom='''
        C  0.1, 0.5, 0.8
        H2 0.3, 0.0, 1.0
        H3 0.2, 1.9, 0.0
        H4 0.5, 0.0, 0.5''',
        basis={
            'C': 'ccpvdz',
            'H2': [[3, [.75, 1]]],
            'H3': [[1, [.32, 1]]],
            'H4': [[2, [.51, 1]]],
        },
        charge=1,
        unit='B',
    )
    rng = np.random.default_rng(3)
    for cart in (False, True):
        mol.cart = cart
        mol.build()
        nao = mol.nao
        dm = rng.standard_normal((nao, nao))
        dm_sym = 0.5 * (dm + dm.T)
        dm_anti = 0.5 * (dm - dm.T)

        for hermi, d in ((1, dm_sym), (0, dm), (2, dm_anti)):
            vk = get_k(mol, d, hermi=hermi, direct_scf_tol=0.0)
            ref = _ref_k(mol, d, hermi=hermi)
            assert np.max(np.abs(vk - ref)) < 1e-12

        # Complex density
        dm_c = dm + 1j * rng.standard_normal((nao, nao))
        adj = dm_c.conj().T
        for hermi, d in ((0, dm_c), (1, dm_c + adj), (2, dm_c - adj)):
            vk = get_k(mol, d, hermi=hermi, direct_scf_tol=0.)
            assert np.max(np.abs(vk - _ref_k(mol, d, hermi))) < 1e-12


def test_high_l_ghi():
    for cart in (False, True):
        mol = gto.M(
            atom='H1 0 0 0; H2 0.8 0.5 -0.4',
            basis={
                'H1': [[0, [1.3, 0.7], [0.4, 0.5]], [4, [0.7, 1.0]], [5, [0.6, 1.0]]],
                'H2': [[2, [0.8, 1.0]], [6, [0.5, 1.0]]],
            },
            cart=cart,
            unit='B',
        )
        rng = np.random.default_rng(11)
        dm = rng.standard_normal((mol.nao, mol.nao))
        dm = 0.5 * (dm + dm.T)
        ref_j, ref_k = scf.hf.get_jk(mol, dm, hermi=1)
        vj, vk = get_jk(mol, dm, hermi=1, with_j=True, direct_scf_tol=0.0)
        assert np.max(np.abs(vj - ref_j)) < 1e-12
        assert np.max(np.abs(vk - ref_k)) < 1e-12


def test_jk_output():
    mol = gto.M(atom='O 0 0 0; H 0 1 1; H 0 -1 1', basis='cc-pvdz')
    dm = np.random.default_rng(19).normal(size=(mol.nao, mol.nao))
    ref_j, ref_k = scf.hf.get_jk(mol, dm, hermi=0)
    for fn, ref in ((get_j, ref_j), (get_k, ref_k)):
        out = np.empty_like(dm)
        result = fn(mol, dm, hermi=0, out=out)
        np.testing.assert_allclose(result, ref, atol=1e-12, rtol=0)
        np.testing.assert_allclose(out, ref, atol=1e-12, rtol=0)
    out = np.empty_like(dm)
    vj, vk = get_jk(mol, dm, hermi=0, out=out)
    np.testing.assert_allclose(out, ref_k, atol=1e-12, rtol=0)
    np.testing.assert_allclose(vj, ref_j, atol=1e-12, rtol=0)
    np.testing.assert_allclose(vk, ref_k, atol=1e-12, rtol=0)


def test_k_preserves_input():
    mol = gto.M(atom='O 0 0 0; H 0 1 1; H 0 -1 1', basis='cc-pvdz')
    dm = np.random.default_rng(19).normal(size=(mol.nao, mol.nao))
    original = dm.copy()
    vk = get_k(mol, dm, hermi=0)
    assert not np.shares_memory(dm, vk)
    np.testing.assert_array_equal(dm, original)
    np.testing.assert_allclose(vk, _ref_k(mol, original, hermi=0), atol=1e-12, rtol=0)


def test_k_i_shell(isa):
    mol = gto.M(atom='He 0 0 0; He 1.13 1 2', unit='B',
                basis={'He': [[0, [.7, 1.]], [6, [.7, 1.]]]})
    dm = np.random.default_rng(6865).normal(size=(mol.nao, mol.nao))
    dm = (dm + dm.T) * .5
    vk = get_k(mol, dm, direct_scf_tol=0.)
    # This two-centre i-shell case differs from libcint by about 2e-12.
    assert np.max(np.abs(vk - _ref_k(mol, dm))) < 3e-12


def test_high_l_gen_ctr(isa):
    """Verify generally contracted g-type (l=4, nctr=2) shells for sph/cart, hermi=0/1, screened/unscreened."""
    basis = {
        'H1': [
            [0, [3.2, 0.6, -0.2], [0.9, 0.5, 0.8], [0.25, 0.1, 0.6]],
            [4, [2.1, 0.7, -0.3], [0.85, 0.4, 0.6], [0.35, 0.15, 0.7]],
        ],
        'H2': [
            [1, [1.8, 0.5, 0.2], [0.6, 0.6, -0.5]],
            [4, [1.6, 0.6, 0.3], [0.55, 0.5, -0.6]],
        ],
    }
    for cart in (False, True):
        mol = gto.M(atom='H1 0 0 0; H2 1.1 -0.6 0.5', basis=basis, cart=cart, unit='B')
        opt = VHFOpt(mol, direct_scf_tol=1e-13)
        rng = np.random.default_rng(23)
        dm_raw = rng.standard_normal((mol.nao, mol.nao))
        dm_sym = 0.5 * (dm_raw + dm_raw.T)

        for hermi, dm in ((1, dm_sym), (0, dm_raw)):
            ref = _ref_k(mol, dm, hermi=hermi)
            vk0 = get_k(mol, dm, hermi=hermi, vhfopt=opt, direct_scf_tol=0.0)
            assert np.max(np.abs(vk0 - ref)) < 1e-12
            vkt = get_k(mol, dm, hermi=hermi, vhfopt=opt, direct_scf_tol=1e-13)
            assert np.max(np.abs(vkt - ref)) < 1e-12


def test_monkey_patch_and_fallbacks():
    mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11', basis='cc-pvdz', unit='B')
    rng = np.random.default_rng(7)
    dm = rng.standard_normal((mol.nao, mol.nao))
    dm = 0.5 * (dm + dm.T)
    ref_j, ref = scf.hf.get_jk(mol, dm, hermi=1)

    ab = 1j * rng.standard_normal(dm.shape)
    spin_dm = np.block([[dm, ab], [ab.conj().T, dm]])
    spin_j, spin_k = scf.GHF(mol).get_jk(dm=spin_dm, hermi=1)

    already_imported = 'pyscf_boost.patch_pyscf' in sys.modules
    import pyscf_boost.patch_pyscf as patch_pyscf
    if not already_imported:
        assert scf.hf.SCF.get_jk is not _original_jk[scf.hf.SCF]
    patch_pyscf.enable()
    try:
        # Separate and combined calls share the same optimizer.
        mf = scf.hf.SCF(mol)
        mf.direct_scf_tol = 1e-13
        opt = mf.init_direct_scf()
        assert isinstance(opt, VHFOpt)
        assert opt._k_cache is None
        mf.opt = opt
        vk = mf.get_k(mol, dm)
        assert opt._k_cache is not None
        assert np.max(np.abs(vk - ref)) < 1e-12
        np.testing.assert_allclose(mf.get_j(dm=dm), ref_j, atol=1e-12, rtol=0)
        assert opt._j_cache is not None
        vj, vk = mf.get_jk(dm=dm)
        np.testing.assert_allclose(vj, ref_j, atol=1e-12, rtol=0)
        np.testing.assert_allclose(vk, ref, atol=1e-12, rtol=0)
        assert mf.opt is opt

        moved = mol.copy()
        coords = moved.atom_coords()
        coords[1, 0] += .3
        moved.set_geom_(coords, unit='Bohr')
        mf.reset(moved)
        vk = mf.get_k(dm=dm)
        assert mf.opt is not opt
        np.testing.assert_allclose(vk, _ref_k(moved, dm), atol=1e-12, rtol=0)

        # 2. Reuse existing integrals, but never build them just for K.
        mf_inc = scf.RHF(mol)
        mf_inc._eri = mol.intor('int2e', aosym='s8')
        np.testing.assert_allclose(mf_inc.get_j(dm=dm), ref_j, atol=1e-12, rtol=0)
        vk_inc = mf_inc.get_k(mol, dm)
        assert mf_inc.opt is None
        assert np.max(np.abs(vk_inc - ref)) < 1e-12

        # 3. Even with ample memory, direct K leaves the ERI cache empty.
        mf_dir = scf.RHF(mol)
        mf_dir.max_memory = 10000
        np.testing.assert_allclose(mf_dir.get_j(dm=dm), ref_j, atol=1e-12, rtol=0)
        assert mf_dir._eri is None
        assert mf_dir.opt._k_cache is None
        vj_dir, vk_dir = mf_dir.get_jk(mol, dm)
        np.testing.assert_allclose(vj_dir, ref_j, atol=1e-12, rtol=0)
        assert mf_dir._eri is None
        assert mf_dir.opt._k_cache is not None
        assert np.max(np.abs(vk_dir - ref)) < 1e-12

        with lib.temporary_env(mf_dir, direct_scf=False):
            assert np.max(np.abs(mf_dir.get_k(mol, dm) - ref)) < 1e-12

        uhf = scf.UHF(mol)
        batch = np.stack((dm, dm * .5))
        vj_u, vk_u = uhf.get_jk(dm=batch)
        np.testing.assert_allclose(vj_u, [ref_j, ref_j * .5], atol=1e-12, rtol=0)
        np.testing.assert_allclose(vk_u, [ref, ref * .5], atol=1e-12, rtol=0)
        assert uhf.opt._j_cache is not None

        # 4. Range separation applies only to exchange.
        vk_lr = mf_dir.get_k(mol, dm, omega=0.3)
        _, vk_lr_ref = scf.hf.get_jk(mol, dm, hermi=1, omega=0.3, with_j=False)
        with np.testing.assert_raises(AssertionError):
            mf_dir.get_j(dm=dm, omega=0.3)
        assert np.max(np.abs(vk_lr - vk_lr_ref)) < 1e-12

        for rhf in (mf_dir, mf_inc):
            vj, vk = rhf.get_jk(dm=dm, omega=.3)
            np.testing.assert_allclose(vj, ref_j, atol=1e-12, rtol=0)
            np.testing.assert_allclose(vk, vk_lr_ref, atol=1e-12, rtol=0)
            vj, vk = rhf.get_jk(dm=dm, omega=.3, lr_factor=.65, sr_factor=.19)
            np.testing.assert_allclose(vj, ref_j, atol=1e-12, rtol=0)
            np.testing.assert_allclose(vk, .19 * ref + .46 * vk_lr_ref, atol=1e-12, rtol=0)

        # 5. Density fitting falls back cleanly
        mf_df = scf.RHF(mol).density_fit()
        mf_df.max_memory = 0
        vk_df = mf_df.get_k(mol, dm)
        assert mf_df.opt is None
        assert vk_df.shape == dm.shape

        mf_dfj = scf.RHF(mol).density_fit(only_dfj=True)
        mf_dfj.max_memory = 0
        np.testing.assert_allclose(mf_dfj.get_k(dm=dm), ref, atol=1e-12, rtol=0)
        df_j = mf_dfj.get_jk(dm=dm, with_k=False)[0]
        fitted_j, exact_k = mf_dfj.get_jk(dm=dm)
        np.testing.assert_allclose(fitted_j, df_j, atol=1e-12, rtol=0)
        np.testing.assert_allclose(exact_k, ref, atol=1e-12, rtol=0)
        assert mf_dfj.opt._j_cache is None

        # GHF includes off-diagonal spin blocks without Hermitian symmetry.
        ghf = scf.GHF(mol)
        ghf.max_memory = 0
        vj_spin, vk_spin = ghf.get_jk(dm=spin_dm, hermi=1)
        np.testing.assert_allclose(vj_spin, spin_j, atol=1e-12, rtol=0)
        np.testing.assert_allclose(vk_spin, spin_k, atol=1e-12, rtol=0)
        assert ghf.opt._j_cache is not None
    finally:
        patch_pyscf.disable()
    assert scf.hf.SCF.init_direct_scf is _original_init_direct_scf
    for cls, original in _original_jk.items():
        assert cls.get_jk is original


def test_smp_screening(isa):
    mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11', basis='cc-pvtz', unit='B')
    rng = np.random.default_rng(19)
    dm = rng.standard_normal((mol.nao, mol.nao))
    dm = 0.5 * (dm + dm.T)

    opt = VHFOpt(mol, direct_scf_tol=1e-11)
    for density in (dm, np.abs(dm)):
        ref = get_k(mol, density, vhfopt=opt, direct_scf_tol=0.)
        for tol in (1e-9, 1e-11):
            # The native error target is 10 * direct_scf_tol.
            direct_scf_tol = tol / 10
            for mode in ('certified', 'statistical'):
                with lib.with_omp_threads(1):
                    k1 = get_k(mol, density, vhfopt=opt, direct_scf_tol=direct_scf_tol, screening=mode)
                with lib.with_omp_threads(4):
                    k4 = get_k(mol, density, vhfopt=opt, direct_scf_tol=direct_scf_tol, screening=mode)
                assert np.max(np.abs(k1 - ref)) < tol
                assert np.max(np.abs(k4 - k1)) < 1e-13

    if isa == 'avx512':
        k_avx512 = get_k(mol, dm, vhfopt=opt)
        misc.set_isa('avx2')
        k_avx2 = get_k(mol, dm, vhfopt=opt)
        assert np.max(np.abs(k_avx2 - k_avx512)) < 1e-13


def test_k_screening_water():
    # Few effective contributions leave little cancellation of screened terms.
    mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11', basis='def2-tzvp', unit='B')
    dm = scf.hf.init_guess_by_minao(mol)
    ref = _ref_k(mol, dm)
    opt = VHFOpt(mol, direct_scf_tol=1e-11)
    for mode in ('statistical', 'certified'):
        k = get_k(mol, dm, vhfopt=opt, screening=mode)
        assert np.max(np.abs(k - ref)) < 1e-10


def test_k_screening_signed_density():
    # Spaced centers give many quartets near the screening threshold.
    mol = gto.M(atom=[('He', (4.7*i, 0, 0)) for i in range(8)], basis='cc-pvdz', unit='B')
    dm = np.random.default_rng(19).standard_normal((mol.nao, mol.nao))
    dm = 0.5 * (dm + dm.T)
    opt = VHFOpt(mol, direct_scf_tol=1e-13)
    ref = get_k(mol, dm, vhfopt=opt, direct_scf_tol=0.)
    for mode in ('certified', 'statistical'):
        k = get_k(mol, dm, vhfopt=opt, screening=mode)
        assert np.max(np.abs(k - ref)) < 1e-12


def test_mixed_basis_link():
    # Spaced chain with ns >= 128, n_groups >= 4096, general contractions, and l=4 g shell
    # so sparse LinK traversal runs on low-L segmented/gen-ctr pairs and dense handles cls==10.
    atoms = ["C0 0.0 0.0 0.0", "C1 0.0 0.0 1.09"]
    for i in range(1, 66):
        z = i * 2.5
        atoms.append(f"H 0.0 0.0 {z:.3f}")
        atoms.append(f"H 0.0 0.0 {z + 0.74:.3f}")
    c0_bas = list(gto.basis.load("cc-pvdz", "C")) + [[4, [0.9, 1.0]]]
    mol = gto.M(
        atom="; ".join(atoms),
        basis={"C0": c0_bas, "C1": "sto-3g", "H": "sto-3g"},
        verbose=0,
    )
    opt = VHFOpt(mol)
    # Sparse localized RHF-like density (dense on C0-C1 + dimer blocks) so dp_list < 0.6 * ns^2
    dm = np.zeros((mol.nao, mol.nao))
    slices = mol.aoslice_by_atom()
    n0 = slices[1, 3]
    c = np.random.default_rng(19).normal(size=(n0, 6))
    dm[:n0, :n0] = c @ c.T / n0
    for i in range(2, mol.natm, 2):
        a0, a1 = slices[i, 2], slices[i + 1, 3]
        dm[a0:a1, a0:a1] = [[0.5, 0.3], [0.3, 0.5]]

    _, k_ref = scf.hf.get_jk(mol, dm, hermi=1, with_j=False)
    k_link = get_k(mol, dm, hermi=1, vhfopt=opt, direct_scf_tol=1e-13)
    assert np.max(np.abs(k_link - k_ref)) < 1e-11
