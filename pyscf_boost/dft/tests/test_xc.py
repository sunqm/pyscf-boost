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
    dm = scf.hf.init_guess_by_minao(mol)
    ni = dft.numint.NumInt()
    ref_rks = p._rks(ni, mol, g, 'PBE', dm)
    ref_uks = p._uks(ni, mol, g, 'R2SCAN', (dm * .6, dm * .4))
    phys = g.atm_idx >= 0
    g_c, g_w = g.coords[phys], g.weights[phys]
    g_ord = np.lexsort((g_c[:, 2], g_c[:, 1], g_c[:, 0]))
    try:
        p.enable()
        h = grids(mol)
        assert h.non0tab is None
        c_phys, w_phys = p.debug_physical_grid(mol, level=0)
        p.debug_verify_production_grid(h, c_phys, w_phys)
        h_ord = np.lexsort((c_phys[:, 2], c_phys[:, 1], c_phys[:, 0]))
        np.testing.assert_allclose(c_phys[h_ord], g_c[g_ord], atol=1e-12, rtol=1e-13)
        np.testing.assert_allclose(w_phys[h_ord], g_w[g_ord], atol=1e-12, rtol=1e-13)
        for a, b in zip(ref_rks, ni.nr_rks(mol, h, 'PBE', dm)):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
        for a, b in zip(ref_uks, ni.nr_uks(mol, h, 'R2SCAN', (dm * .6, dm * .4))):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    finally:
        p.disable()


@pytest.mark.parametrize('n', [1, 16, 17])
def test_partition_atom_order(n):
    # Include mixed owners in a partial panel, and tiny weights that
    # should survive a direct partition call in their input positions.
    mol = gto.M(atom=[('He', (0, 0, 2*i)) for i in range(n)], basis='sto3g', verbose=0)
    tab = {'He': (np.array([[0., 0., 0.], [0., 0., 3.], [1., 2., 0.]]),
                  np.array([-1e-24, .25, 1.]))}
    xyz, weights = p.get_partition(mol, tab)
    ref, w = p._partition(mol, tab)
    np.testing.assert_array_equal(xyz, ref)
    np.testing.assert_allclose(weights, w, atol=1e-12, rtol=1e-13)
    np.testing.assert_allclose(weights[::3], -1e-24, atol=0, rtol=1e-13)


def test_custom_partition(mol):
    def partition(*args, **kwargs):
        xyz, weights = p._partition(*args, **kwargs)
        return xyz, np.full_like(weights, 2.)

    g = dft.gen_grid.Grids(mol)
    g.level = 0
    g.get_partition = partition
    p.grids_build(g)
    np.testing.assert_array_equal(g.weights[g.atm_idx >= 0], 2.)


def test_native_screen_inside_peak():
    # For a g shell the tail starts at the peak. Nearer points use the
    # full contraction bound even when the tail is below the cutoff.
    basis = [[4, [8., .1], [.25, .8], [.01, .2]]]
    mol = gto.M(atom='He 0 0 0', basis=basis, verbose=0)
    g = dft.gen_grid.Grids(mol)
    g.cutoff = .1
    g.gen_atomic_grids = lambda *args: {'He': (np.array([[5., 0., 0.]]), np.ones(1))}
    p.grids_build(g)
    assert g._boost_screen[-1][0, 0] == 255


def test_native_weight_cutoff():
    # At each nucleus the owner's partition is one. Only the original
    # per-grid weight filter should remove points, even for tiny volumes.
    mol = gto.M(atom=[('He', (0, 0, 2*i)) for i in range(17)], basis='sto3g', verbose=0)
    g = dft.gen_grid.Grids(mol)
    g.gen_atomic_grids = lambda *args, **kwargs: {
        'He': (np.zeros((2, 3)), np.array([5e-19, 5e-22]))}
    p.grids_build(g)
    assert g.size == mol.natm
    np.testing.assert_allclose(g.weights, 5e-19, atol=0, rtol=1e-13)

    # With no survivor, even the screened path must keep every weight.
    g.gen_atomic_grids = lambda *args, **kwargs: {
        'He': (np.zeros((1, 3)), np.array([-5e-22]))}
    p.grids_build(g)
    assert g.size == mol.natm
    np.testing.assert_allclose(g.weights, -5e-22, atol=0, rtol=1e-13)


def test_native_all_weights_below_cutoff():
    mol = gto.M(atom='He 0 0 0', basis='sto3g', verbose=0)
    g = dft.gen_grid.Grids(mol)
    # A full panel and a partial one must both survive when _weight_mask
    # would keep the entire grid.
    xyz = np.arange(3 * (p.B + 7), dtype=float).reshape(-1, 3) * .01
    weights = np.linspace(-5e-22, 5e-22, len(xyz))
    g.gen_atomic_grids = lambda *args: {'He': (xyz, weights)}
    p.grids_build(g)
    coords = g.coords.transpose(0, 2, 1).reshape(-1, 3)[:g.size]
    order = np.argsort(coords[:, 0])
    np.testing.assert_array_equal(coords[order], xyz)
    np.testing.assert_array_equal(g.weights[order], weights)


def test_grid_cache_lifetime(mol):
    g = grids(mol)
    ni = dft.numint.NumInt()
    dm = scf.hf.init_guess_by_minao(mol)
    original = type(g).__setattr__
    p.enable()
    try:
        ni.nr_rks(mol, g, 'PBE', dm)
        cached = g._boost_screen
        ni.nr_rks(mol, g, 'R2SCAN', dm * .99)
        assert g._boost_screen is cached
        rho = np.full(g.size, mol.nelectron / g.weights.sum())
        g.prune_by_density_(rho, threshold=1e-6)
        assert not hasattr(g, '_boost_screen')
        ni.nr_rks(mol, g, 'PBE', dm)
        prev = g._boost_screen
        g.build(with_non0tab=True)
        assert g._boost_screen is not prev
        eager = g._boost_screen
        ni.nr_rks(mol, g, 'PBE', dm)
        assert g._boost_screen is eager
        assert not g.coords.flags.writeable
        g.coords = g.coords.copy()
        assert not hasattr(g, '_boost_screen')
        p.ensure_usable_grid(g, mol, ni)
        old_screen = g._boost_screen[-1]
        g.coords[-1] *= .1
        p.ensure_usable_grid(g, mol, ni)
        assert not np.array_equal(g._boost_screen[-1], old_screen)
        g.reset()
        assert not hasattr(g, '_boost_screen')
    finally:
        p.disable()
    assert type(g).__setattr__ is original


@pytest.mark.parametrize('change', ['geometry', 'exponent', 'shell', 'atom'])
def test_molecular_screen_invalidation(mol, change):
    g = grids(mol)
    ni = dft.numint.NumInt()
    dm = scf.hf.init_guess_by_minao(mol)
    p.nr_rks(ni, mol, g, 'PBE', dm)
    cached = g._boost_screen
    if change == 'geometry':
        mol._env[mol._atm[0, gto.PTR_COORD]] += .25
    elif change == 'exponent':
        mol._env[mol._bas[-1, gto.PTR_EXP]] *= .8
    elif change == 'shell':
        first = mol.aoslice_by_atom()[2, 0]
        mol._bas[first, gto.ATOM_OF] = 1
    else:
        mol._atm[[1, 2], gto.PTR_COORD] = mol._atm[[2, 1], gto.PTR_COORD]
    g.non0tab[:] = g.make_mask(mol, g.coords)
    actual = p.nr_rks(ni, mol, g, 'PBE', dm)
    assert g._boost_screen is not cached
    del g._boost_screen
    expected = p.nr_rks(ni, mol, g, 'PBE', dm)
    for x, y in zip(expected, actual):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


def test_moved_points(mol):
    g = grids(mol)
    ni = dft.numint.NumInt()
    dm = scf.hf.init_guess_by_minao(mol)
    p.nr_rks(ni, mol, g, 'PBE', dm)
    g.coords[:, 0] += 1e-5
    g.non0tab[:] = g.make_mask(mol, g.coords)
    expected = p._rks(ni, mol, g, 'PBE', dm)
    actual = p.nr_rks(ni, mol, g, 'PBE', dm)
    for x, y in zip(expected, actual):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


def test_weight_screen(mol):
    g = grids(mol)
    ni = dft.numint.NumInt()
    dm = scf.hf.init_guess_by_minao(mol)
    original = g.weights.copy()
    for small in (True, False):
        # Change the active set in place on a grid reused between calls.
        g.weights[:] = original
        if small:
            g.weights[::3] = 1e-25
            g.weights[1::3] = -1e-25
        weights = g.weights.copy()
        expected = p._rks(ni, mol, g, 'R2SCAN', dm)
        actual = p.nr_rks(ni, mol, g, 'R2SCAN', dm)
        np.testing.assert_array_equal(g.weights, weights)
        for x, y in zip(expected, actual):
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


@pytest.mark.parametrize('isa', ['avx2', 'avx512'])
@pytest.mark.parametrize('cart', [False, True])
def test_numint(mol, cart, isa, monkeypatch):
    monkeypatch.setattr(misc, 'ISA', isa)
    if not misc.has_supported_isa():
        pytest.skip(isa)

    cgto = p._cgto

    class WithoutGemm:
        def __getattr__(self, name):
            assert name != 'dgemm_'
            return getattr(cgto, name)

    monkeypatch.setattr(p, '_cgto', WithoutGemm())
    mol.cart = cart
    dm = scf.hf.init_guess_by_minao(mol)
    ni = dft.numint.NumInt()
    g = grids(mol)
    for xc in ('PBE', 'PBE0', 'B3LYP', 'WB97X', 'R2SCAN', 'WB97M_V'):
        for fn, ref, d in [(p.nr_rks, p._rks, dm),
                           (p.nr_uks, p._uks, (dm*.6, dm*.4))]:
            expected = ref(ni, mol, g, xc, d)
            result = fn(ni, mol, g, xc, d, max_memory=1)
            assert hasattr(g, '_boost_screen')
            for a, b in zip(expected, result):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)


@pytest.mark.parametrize('isa', ['avx2', 'avx512'])
def test_angular_shells(isa, monkeypatch):
    monkeypatch.setattr(misc, 'ISA', isa)
    if not misc.has_supported_isa():
        pytest.skip(isa)
    # Mix direct spherical contractions with a libcgto h shell in one panel.
    basis = [[l, [1.8, .3, .4], [.5, .7, -.2]] for l in range(6)]
    mol = gto.M(atom='He 0 0 0; He 0 0 2', basis=basis, verbose=0)
    g = grids(mol)
    ni = dft.numint.NumInt()
    c = np.random.default_rng(197).normal(size=(2, mol.nao, 3)) * .08
    c[1, :mol.nao//3] = 0
    dm = c @ c.transpose(0, 2, 1)
    for xc in ('PBE', 'R2SCAN'):
        expected = p._uks(ni, mol, g, xc, dm)
        actual = p.nr_uks(ni, mol, g, xc, dm)
        for x, y in zip(expected, actual):
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


@pytest.mark.parametrize('radius, coefficient', [(3.6, .01), (3.9, 100.)])
def test_density_pair_screen(radius, coefficient):
    # The tight shell keeps the atom bound above one. The outer shell
    # tests small-coefficient trimming and the initial AO pair cutoff.
    mol = gto.M(atom='He 0 0 0', basis=[[0, [5., 1.]], [0, [1., 1.]]], verbose=0)
    dm = np.diag([1., coefficient])
    g = dft.gen_grid.Grids(mol)
    g.coords = np.array([[radius, 0., 0.]])
    g.weights = np.ones(1)
    g.non0tab = g.screen_index = g.make_mask(mol, g.coords)
    ao = mol.eval_gto('GTOval_sph', g.coords)
    expected = (ao @ dm @ ao.T)[0, 0]
    ni = dft.numint.NumInt()
    for xc in ('PBE', 'R2SCAN'):
        ne, _, _ = p.nr_rks(ni, mol, g, xc, dm)
        np.testing.assert_allclose(ne, expected, atol=0, rtol=1e-11)


def test_spin_tail():
    # In the diffuse 2s subspace, occupy both alpha orbitals and the
    # antibonding beta orbital. Dropping one diagonal term makes beta
    # negative at this point despite a positive semidefinite density.
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='cc-pvdz', charge=-1, spin=1, verbose=0)
    pair = np.ix_([1, 6], [1, 6])
    s = mol.intor('int1e_ovlp')[pair]
    c = np.array([1., -1.])
    dm = np.zeros((2, mol.nao, mol.nao))
    dm[0][pair] = np.linalg.inv(s)
    dm[1][pair] = np.outer(c, c) / (c @ s @ c)
    g = dft.gen_grid.Grids(mol)
    g.coords = np.array([[10.2, 0., -1.2]])
    g.weights = np.ones(1)
    g.non0tab = g.screen_index = g.make_mask(mol, g.coords)
    ni = dft.numint.NumInt()
    expected = p._uks(ni, mol, g, 'R2SCAN', dm)
    actual = p.nr_uks(ni, mol, g, 'R2SCAN', dm)
    np.testing.assert_allclose(actual[0], expected[0], atol=0, rtol=1e-11)
    assert np.isfinite(actual[1]) and np.isfinite(actual[2]).all()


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


@pytest.mark.parametrize('distance', [3., 5.])
def test_imbalanced_density(distance):
    # Dense and sparse reference grids, both with a partial final block.
    mol = gto.M(atom=[('H', (0., 0., distance*i)) for i in range(12)],
                basis='cc-pvdz', verbose=0)
    g = grids(mol)
    c = np.random.default_rng(870).normal(size=(mol.nao, 4))
    c[:mol.nao//12] *= 4
    c[mol.nao//2:] *= .002
    dm = c @ c.T
    ni = dft.numint.NumInt()
    for fn, ref, d in [(p.nr_rks, p._rks, dm), (p.nr_uks, p._uks, (dm*.6, dm*.4))]:
        expected = ref(ni, mol, g, 'R2SCAN', d)
        result = fn(ni, mol, g, 'R2SCAN', d, max_memory=1)
        for a, b in zip(expected, result):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    try:
        p.enable()
        h = grids(mol)
        assert h.non0tab is None
        for fn, ref, d in [(ni.nr_rks, p._rks, dm), (ni.nr_uks, p._uks, (dm*.6, dm*.4))]:
            expected = ref(ni, mol, g, 'R2SCAN', d)
            result = fn(mol, h, 'R2SCAN', d, max_memory=1)
            for a, b in zip(expected, result):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
        # Also verify fallback (LDA) materializes coordinates seamlessly from native grid.
        exp_lda = p._rks(ni, mol, g, 'LDA,VWN', dm)
        res_lda = ni.nr_rks(mol, h, 'LDA,VWN', dm)
        for a, b in zip(exp_lda, res_lda):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    finally:
        p.disable()
