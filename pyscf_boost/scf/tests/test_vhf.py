import sys

import numpy as np
from pyscf import gto, lib, scf

_original_scf_get_k = scf.hf.SCF.get_k

from pyscf_boost import misc
from pyscf_boost.scf.vhf import build_vhfopt, get_jk, get_k


def _ref_k(mol, dm, hermi=1):
    _, vk = scf.hf.get_jk(mol, dm, hermi=hermi, vhfopt=None, with_j=False, with_k=True)
    return vk


def test_md_j():
    rng = np.random.default_rng(5)
    for basis, cart in [('sto-3g', False), ('cc-pvdz', False), ('cc-pvdz', True)]:
        mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11',
                    basis=basis, cart=cart, unit='B')
        shape = (2, mol.nao, mol.nao)
        dm = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        ref_j, ref_k = scf.hf.get_jk(mol, dm, hermi=0)
        vj, vk = get_jk(mol, dm, hermi=0, with_j=True, direct_scf_tol=0)
        assert np.max(np.abs(vj - ref_j)) < 1e-12
        assert np.max(np.abs(vk - ref_k)) < 1e-12

        d = dm[0].real
        vj, vk = get_jk(mol, (d + d.T) * .5, with_j=True, with_k=False)
        assert vk is None
        assert np.max(np.abs(vj - ref_j[0].real)) < 1e-12


def test_md_j_screening_and_threads():
    # Shared s/p exponents, general contractions and high-order R tensors.
    mol = gto.M(atom='He1 0 0 0; He 1 2 0; He 8 0 0; He 14 2 1', unit='B',
                basis={'He1': [[0, [2., .3, .5], [.5, .2, .7]],
                               [1, [2., .4], [.5, .8]], [4, [.8, 1.]]],
                       'He': 'cc-pvdz'})
    dm = np.random.default_rng(29).standard_normal((mol.nao, mol.nao))
    ref = scf.hf.get_jk(mol, dm, hermi=0, with_k=False)[0]
    # J is translation invariant even far from the coordinate origin.
    mol.set_geom_(mol.atom_coords() + 5000., unit='B')
    orig_isa = misc.get_isa()
    try:
        for isa in ('avx2', 'avx512'):
            if isa == 'avx512' and misc.host_isa() != 'avx512':
                continue
            misc.set_isa(isa)
            for threads in (1, 4):
                with lib.with_omp_threads(threads):
                    for tol in (0., 1e-13, 1e-11):
                        j, _ = get_jk(mol, dm, hermi=0, with_j=True, with_k=False,
                                      direct_scf_tol=tol)
                        assert np.max(np.abs(j-ref)) < max(1e-12, 30*tol)
    finally:
        misc.set_isa(orig_isa)


def test_md_j_reuse():
    mol = gto.M(atom='O 0 0 0; H 0 1 1; H 0 -1 1', basis='cc-pvdz')
    opt = build_vhfopt(mol)
    dm = np.random.default_rng(319).normal(size=(2, mol.nao, mol.nao))
    # A PySCF optimizer can already hold the direct optimizer from K.
    outer = scf.hf.SCF(mol).init_direct_scf()
    get_k(mol, dm[0], hermi=0, vhfopt=outer)
    for scale in (1., 1e-7, 0., -1.):
        d = dm * scale
        ref = get_jk(mol, d, hermi=0, with_j=True, with_k=False, direct_scf_tol=0)[0]
        for handle in (opt, outer):
            j, _ = get_jk(mol, d, hermi=0, vhfopt=handle, with_j=True, with_k=False)
            assert np.max(np.abs(j - ref)) < 3e-12
    assert outer._direct_k_opt._j_geometry is not None

    mol.set_geom_('O 0 0 0; H 0 1 1; H 0 -1 2')
    j, k = get_jk(mol, dm[0], hermi=0, with_j=True, vhfopt=opt)
    ref_j, ref_k = get_jk(mol, dm[0], hermi=0, with_j=True, direct_scf_tol=0)
    assert np.max(np.abs(j - ref_j)) < 3e-12
    assert np.max(np.abs(k - ref_k)) < 3e-12


def test_md_j_segmented_shell_order():
    mol = gto.M(atom='C 0 0 0; O 0 0 1.2; O 0 0 -1.2',
                basis={'C': 'cc-pvdz', 'O': '6-31g*'})
    dm = np.random.default_rng(34).normal(size=(mol.nao, mol.nao))
    ref = get_jk(mol, dm, hermi=0, with_j=True, with_k=False, direct_scf_tol=0.)[0]
    # Split contractions into consecutive views, then group shells by l.
    rows = []
    for shell in mol._bas:
        for i in range(shell[gto.NCTR_OF]):
            row = shell.copy()
            row[gto.NCTR_OF] = 1
            row[gto.PTR_COEFF] += i * shell[gto.NPRIM_OF]
            rows.append(row)
    mol._bas = np.array(rows)
    loc = mol.ao_loc_nr()
    order = np.argsort(mol._bas[:, gto.ANG_OF], kind='stable')
    ao = np.concatenate([np.arange(loc[i], loc[i+1]) for i in order])
    mol._bas = mol._bas[order]
    opt = build_vhfopt(mol)
    for scale in (1., 1e-7):
        j, _ = get_jk(mol, dm[np.ix_(ao, ao)] * scale, hermi=0, vhfopt=opt,
                      with_j=True, with_k=False)
        assert np.max(np.abs(j - ref[np.ix_(ao, ao)] * scale)) < 3e-12


def test_get_k_sph_and_cart():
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
        vk_c = get_k(mol, dm_c, hermi=0, direct_scf_tol=0.0)
        assert np.max(np.abs(vk_c - _ref_k(mol, dm_c, hermi=0))) < 1e-12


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
        vk = get_k(mol, dm, hermi=1, direct_scf_tol=0.0)
        assert np.max(np.abs(vk - _ref_k(mol, dm, hermi=1))) < 1e-12


def test_native_k_overlapping_arrays():
    from pyscf_boost.scf import vhf

    mol = gto.M(atom='O 0 0 0; H 0 1 1; H 0 -1 1', basis='cc-pvdz')
    opt = build_vhfopt(mol)
    dm = np.random.default_rng(19).normal(size=(mol.nao, mol.nao))
    ref = get_k(mol, dm, hermi=0, vhfopt=opt)
    for offset in (0, 1):
        buf = np.empty(dm.size + offset)
        buf[:dm.size] = dm.ravel()
        out = buf[offset:].reshape(dm.shape)
        rc = vhf._lib.jk_build_k(opt._ptr, buf.ctypes.data, out.ctypes.data, 1, mol.nao,
                                 0, 1e-13, 0, 1, 0, None)
        assert rc == 0
        assert np.max(np.abs(out - ref)) < 1e-12


def test_k_tiled_high_l():
    # The second spherical i shell spans three 8-AO tiles.
    mol = gto.M(atom='He 0 0 0; He 1.13 1 2', unit='B',
                basis={'He': [[0, [.7, 1.]], [6, [.7, 1.]]]})
    dm = np.random.default_rng(6865).normal(size=(mol.nao, mol.nao))
    dm = (dm + dm.T) * .5
    ref = get_k(mol, dm, direct_scf_tol=0., regime_override=1)
    tiled = get_k(mol, dm, direct_scf_tol=0., regime_override=2)
    assert np.max(np.abs(tiled - ref)) < 1e-12


def test_high_l_gen_ctr():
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
        opt = build_vhfopt(mol, direct_scf_tol=1e-13)
        info = opt.inspect()
        assert info['has_high_l']
        if not cart:
            assert info['has_gen_ctr']

        rng = np.random.default_rng(23)
        dm_raw = rng.standard_normal((mol.nao, mol.nao))
        dm_sym = 0.5 * (dm_raw + dm_raw.T)

        for hermi, dm in ((1, dm_sym), (0, dm_raw)):
            ref = _ref_k(mol, dm, hermi=hermi)
            vk0, st0 = get_k(mol, dm, hermi=hermi, vhfopt=opt, direct_scf_tol=0.0, return_stats=True)
            assert st0.high_l_calls > 0
            assert np.max(np.abs(vk0 - ref)) < 1e-12
            vkt = get_k(mol, dm, hermi=hermi, vhfopt=opt, direct_scf_tol=1e-13)
            assert np.max(np.abs(vkt - ref)) < 1e-12


def test_monkey_patch_and_fallbacks():
    mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11', basis='cc-pvdz', unit='B')
    rng = np.random.default_rng(7)
    dm = rng.standard_normal((mol.nao, mol.nao))
    dm = 0.5 * (dm + dm.T)
    ref = _ref_k(mol, dm, hermi=1)

    assert scf.hf.SCF.get_k is _original_scf_get_k
    already_imported = 'pyscf_boost.patch_pyscf' in sys.modules
    import pyscf_boost.patch_pyscf as patch_pyscf
    if not already_imported:
        assert scf.hf.SCF.get_k is not _original_scf_get_k
    patch_pyscf.enable()
    try:
        assert scf.hf.SCF.get_k is not _original_scf_get_k

        # 1. Direct SCF.get_k forwards to pyscf_boost
        mf = scf.hf.SCF(mol)
        mf.direct_scf_tol = 1e-13
        vk = mf.get_k(mol, dm)
        assert hasattr(mf, '_direct_k_opt')
        assert np.max(np.abs(vk - ref)) < 1e-12

        # 2. RHF with large max_memory respects _is_mem_enough() (incore)
        mf_inc = scf.RHF(mol)
        mf_inc.max_memory = 10000
        vk_inc = mf_inc.get_k(mol, dm)
        assert not hasattr(mf_inc, '_direct_k_opt')
        assert mf_inc._eri is not None
        assert np.max(np.abs(vk_inc - ref)) < 1e-12

        # 3. Direct RHF (max_memory=0) forwards to pyscf_boost
        mf_dir = scf.RHF(mol)
        mf_dir.max_memory = 0
        vk_dir = mf_dir.get_k(mol, dm)
        assert hasattr(mf_dir, '_direct_k_opt')
        assert np.max(np.abs(vk_dir - ref)) < 1e-12

        # 4. Unsupported omega falls back cleanly
        vk_lr = mf_dir.get_k(mol, dm, omega=0.3)
        _, vk_lr_ref = scf.hf.get_jk(mol, dm, hermi=1, with_j=False, with_k=True, omega=0.3)
        assert np.max(np.abs(vk_lr - vk_lr_ref)) < 1e-12

        # 5. Density fitting falls back cleanly
        mf_df = scf.RHF(mol).density_fit()
        mf_df.max_memory = 0
        vk_df = mf_df.get_k(mol, dm)
        assert not hasattr(mf_df, '_direct_k_opt')
        assert vk_df.shape == dm.shape
    finally:
        patch_pyscf.disable()
        patch_pyscf.disable()
    assert scf.hf.SCF.get_k is _original_scf_get_k


def test_smp_regimes_and_screening():
    mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11', basis='cc-pvtz', unit='B')
    rng = np.random.default_rng(19)
    dm = rng.standard_normal((mol.nao, mol.nao))
    dm = 0.5 * (dm + dm.T)

    orig_isa = misc.get_isa()
    try:
        misc.set_isa('avx2')
        k_avx2, stats = get_k(mol, dm, hermi=1, direct_scf_tol=1e-11, return_stats=True)
        assert stats.isa_used == misc.active_isa_code()
        if misc.host_isa() == 'avx512':
            misc.set_isa('avx512')
            k_avx512, stats = get_k(mol, dm, hermi=1, direct_scf_tol=1e-11, return_stats=True)
            assert stats.isa_used == misc.active_isa_code()
            assert np.max(np.abs(k_avx2 - k_avx512)) < 1e-13
    finally:
        misc.set_isa(orig_isa)

    opt = build_vhfopt(mol, direct_scf_tol=1e-11)
    lib.num_threads(1)
    k1, st1 = get_k(mol, dm, hermi=1, vhfopt=opt, direct_scf_tol=1e-11, regime_override=1, return_stats=True)
    lib.num_threads(4)
    k4_r1, st4_r1 = get_k(mol, dm, hermi=1, vhfopt=opt, direct_scf_tol=1e-11, regime_override=1, return_stats=True)
    k4_r2, st4_r2 = get_k(mol, dm, hermi=1, vhfopt=opt, direct_scf_tol=1e-11, regime_override=2, return_stats=True)
    assert st1.surviving_quartets == st4_r1.surviving_quartets == st4_r2.surviving_quartets
    assert np.max(np.abs(k4_r1 - k1)) < 1e-13
    assert np.max(np.abs(k4_r2 - k1)) < 1e-13

    # Verify both 'certified' and 'statistical' screening estimators and SMP invariance
    k0 = get_k(mol, dm, hermi=1, vhfopt=opt, direct_scf_tol=0.0)
    for tol in (1e-9, 1e-11):
        kc, st_c1 = get_k(mol, dm, hermi=1, vhfopt=opt, direct_scf_tol=tol,
                          screening='certified', return_stats=True)
        ks, st_s4 = get_k(mol, dm, hermi=1, vhfopt=opt, direct_scf_tol=tol,
                          screening='statistical', return_stats=True)
        lib.num_threads(1)
        _, st_s1 = get_k(mol, dm, hermi=1, vhfopt=opt, direct_scf_tol=tol,
                         screening='statistical', return_stats=True)
        lib.num_threads(4)
        assert np.max(np.abs(kc - k0)) <= tol
        assert np.max(np.abs(ks - k0)) <= tol
        assert st_s1.surviving_quartets == st_s4.surviving_quartets
        assert st_s4.surviving_quartets <= st_c1.surviving_quartets

    # Verify rho_pos sign-coherence safeguard on adversarial all-positive |DM|
    dm_pos = np.abs(dm)
    k0_pos = get_k(mol, dm_pos, hermi=1, vhfopt=opt, direct_scf_tol=0.0)
    for tol in (1e-9, 1e-11):
        kc_pos, st_pos = get_k(mol, dm_pos, hermi=1, vhfopt=opt, direct_scf_tol=tol,
                               screening='certified', return_stats=True)
        _, st_sgn = get_k(mol, dm, hermi=1, vhfopt=opt, direct_scf_tol=tol,
                          screening='certified', return_stats=True)
        assert np.max(np.abs(kc_pos - k0_pos)) < tol
        assert st_pos.surviving_quartets >= st_sgn.surviving_quartets


def test_k_screening_signed_density():
    # Spaced centers give many quartets near the screening threshold.
    mol = gto.M(atom=[('He', (4.7*i, 0, 0)) for i in range(8)], basis='cc-pvdz', unit='B')
    dm = np.random.default_rng(19).standard_normal((mol.nao, mol.nao))
    dm = 0.5 * (dm + dm.T)
    opt = build_vhfopt(mol, direct_scf_tol=1e-13)
    ref = get_k(mol, dm, vhfopt=opt, direct_scf_tol=0.)
    k, signed = get_k(mol, dm, vhfopt=opt, return_stats=True)
    _, stat = get_k(mol, dm, vhfopt=opt, screening='statistical', return_stats=True)
    _, positive = get_k(mol, np.abs(dm), vhfopt=opt, return_stats=True)
    assert np.max(np.abs(k - ref)) < 1e-12
    assert signed.surviving_quartets < stat.surviving_quartets < positive.surviving_quartets


def test_mixed_basis_link():
    # Spaced chain with ns >= 128, n_groups >= 4096, general contractions, and l=4 g shell
    # so sparse LinK traversal runs on low-L segmented/gen-ctr pairs and dense handles cls==10.
    atoms = ["C0 0.0 0.0 0.0", "H0 0.0 0.0 1.09"]
    for i in range(1, 66):
        z = i * 6.0
        atoms.append(f"H 0.0 0.0 {z:.3f}")
        atoms.append(f"H 0.0 0.0 {z + 0.74:.3f}")
    c0_bas = list(gto.basis.load("cc-pvdz", "C")) + [[4, [0.9, 1.0]]]
    mol = gto.M(
        atom="; ".join(atoms),
        basis={"C0": c0_bas, "H0": "cc-pvdz", "H": "sto-3g"},
        spin=1,
        verbose=0,
    )
    assert mol.nbas >= 128
    # Sparse localized RHF-like density (dense on C0-H0 + dimer blocks) so dp_list < 0.6 * ns^2
    s = mol.intor("int1e_ovlp")
    h = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    # Block-diagonalize first 40 AOs + diagonal blocks to keep DM localized and physical
    dm = np.zeros((mol.nao, mol.nao), dtype=np.float64)
    n0 = mol.aoslice_by_atom()[2, 3]
    _, c0 = np.linalg.eigh(h[:n0, :n0])
    dm[:n0, :n0] = 0.2 * (c0[:, :6] @ c0[:, :6].T)
    for i in range(2, mol.natm, 2):
        a0 = mol.aoslice_by_atom()[i, 2]
        a1 = mol.aoslice_by_atom()[i + 1, 3]
        dm[a0:a1, a0:a1] = np.array([[0.5, 0.3], [0.3, 0.5]])
    dm = np.ascontiguousarray(0.5 * (dm + dm.T))

    _, k_ref = scf.hf.get_jk(mol, dm, hermi=1, with_j=False)
    k_link, st = get_k(mol, dm, hermi=1, direct_scf_tol=1e-13, return_stats=True)
    assert st.high_l_calls > 0
    assert st.gen_ctr_calls > 0
    assert np.max(np.abs(k_link - k_ref)) < 1e-11
