from unittest.mock import patch

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf_boost import misc
from pyscf_boost.dft import _patch, gen_grid, numint


@pytest.fixture
def mol():
    return gto.M(atom='O 0 0 0; H 0 -.76 .59; H 0 .76 .59', basis='cc-pvdz', verbose=0)


def grids(mol):
    g = dft.gen_grid.Grids(mol)
    g.level = 0
    return g.build(with_non0tab=True)


def native_grids(mol):
    g = gen_grid.Grids(mol)
    g.level = 0
    return g.build()


@pytest.fixture(params=['avx2', 'avx512'])
def isa(request):
    if request.param == 'avx512' and misc.host_isa() != 'avx512':
        pytest.skip(request.param)
    previous = misc.get_isa()
    misc.set_isa(request.param)
    try:
        yield request.param
    finally:
        misc.set_isa(previous)


def build_test_grid(g, tab):
    # A unit radial shell lets the angular table specify exact points and weights.
    g.radi_method = lambda n, z, ia: (np.ones(1), np.array([1 / (4 * np.pi)]))
    g.prune = None
    tables = {}
    g.atom_grid = {}
    for tag, (symbol, (xyz, weights)) in zip(dft.gen_grid.LEBEDEV_NGRID, tab.items()):
        g.atom_grid[symbol] = (1, tag)
        tables[tag] = np.column_stack((xyz, weights))
    with patch.object(dft.gen_grid, 'MakeAngularGrid', tables.__getitem__):
        return g.build()


def single_point_grid(mol, point):
    tab = {mol.atom_symbol(i): (np.array([point - center]), np.ones(1))
           for i, center in enumerate(mol.atom_coords())}
    g = build_test_grid(gen_grid.Grids(mol), tab)
    np.testing.assert_allclose(g.coords, np.broadcast_to(point, g.coords.shape))
    np.testing.assert_allclose(g.weights.sum(), 1.)
    return g


def test_grid(mol, isa):
    g = grids(mol)
    dm = scf.hf.init_guess_by_minao(mol)
    ni = dft.numint.NumInt()
    ref_rks = dft.numint.nr_rks(ni, mol, g, 'PBE', dm)
    dm_uks = np.array([dm * .6, dm * .4])
    ref_uks = dft.numint.nr_uks(ni, mol, g, 'R2SCAN', dm_uks)
    phys = np.abs(g.weights) > min(1e-20, g.cutoff / np.count_nonzero(g.atm_idx >= 0))
    g_c, g_w = g.coords[phys], g.weights[phys]
    g_ord = np.lexsort((g_c[:, 2], g_c[:, 1], g_c[:, 0]))
    try:
        _patch.enable()
        patched = dft.numint.NumInt()
        h = grids(mol)
        assert h.non0tab is None
        c_phys, w_phys = h.coords, h.weights
        h_ord = np.lexsort((c_phys[:, 2], c_phys[:, 1], c_phys[:, 0]))
        np.testing.assert_allclose(c_phys[h_ord], g_c[g_ord], atol=1e-12, rtol=1e-13)
        np.testing.assert_allclose(w_phys[h_ord], g_w[g_ord], atol=1e-12, rtol=1e-13)
        for a, b in zip(ref_rks, patched.nr_rks(mol, h, 'PBE', dm)):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
        for a, b in zip(ref_uks, patched.nr_uks(mol, h, 'R2SCAN', dm_uks)):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=0)
    finally:
        _patch.disable()


@pytest.mark.parametrize('adjust', [dft.radi.becke_atomic_radii_adjust,
                                    dft.radi.treutler_atomic_radii_adjust])
def test_screened_partition(isa, adjust):
    # A ring of equal-distance centers leaves more than 16 candidates at
    # its center. Include points on distant nuclei in the same panel.
    angles = np.arange(24) * np.pi / 12
    atoms = [(f'He{i}', (np.cos(a), np.sin(a), 0.)) for i, a in enumerate(angles)]
    mol = gto.M(atom=atoms + [('O', (0., 0., 10.))], basis='sto3g', verbose=0)
    # Every atom contributes a point at its nucleus and one at the
    # ring center. For the remote nucleus the six initial products vanish.
    tab = {mol.atom_symbol(i): (np.array([np.zeros(3), -r]), np.array([1., .25]))
           for i, r in enumerate(mol.atom_coords())}
    g = gen_grid.Grids(mol)
    g.radii_adjust = adjust
    build_test_grid(g, tab)
    ref, expected = dft.gen_grid.get_partition(mol, tab, adjust)
    keep = np.abs(expected) > min(1e-20, g.cutoff / len(expected))
    # Sort ties by weight because multiple owners contribute at the center.
    order = np.lexsort((g.weights, *g.coords.T))
    target = np.lexsort((expected[keep], *ref[keep].T))
    np.testing.assert_array_equal(g.coords[order], ref[keep][target])
    np.testing.assert_allclose(g.weights[order], expected[keep][target], atol=1e-12, rtol=1e-13)


def test_large_grid(isa):
    mol = gto.M(atom=[('He' if i % 2 else 'Be', (0., 0., 2*i)) for i in range(18)],
                basis='sto3g', verbose=0)
    ref = grids(mol)
    g = gen_grid.Grids(mol)
    g.level = 0
    g.build()
    assert g._panels.ndim == 3 and g._coords is None
    ni = dft.numint.NumInt()
    dm = np.eye(mol.nao)
    for fn, original, d in [(numint.nr_rks, dft.numint.nr_rks, dm), (numint.nr_uks, dft.numint.nr_uks, np.array([.6*dm, .4*dm]))]:
        expected = original(ni, mol, ref, 'PBE', d)
        actual = fn(ni, mol, g, 'PBE', d)
        for x, y in zip(expected, actual):
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)
    assert g._coords is None


def test_panel_compaction(isa):
    # More than 32 panels of holes before the final wave of parallel moves.
    mol = gto.M(atom='He 0 0 0', basis='sto3g', verbose=0)
    g = gen_grid.Grids(mol)
    xyz = np.random.default_rng(42).random((160*gen_grid.PANEL_SIZE + 7, 3))
    weights = np.arange(len(xyz), dtype=float)
    weights[::2] = 0.
    build_test_grid(g, {'He': (xyz, weights)})
    order = g.weights.argsort()
    np.testing.assert_array_equal(g.weights[order], weights[1::2])
    np.testing.assert_array_equal(g.coords[order], xyz[1::2])


@pytest.mark.parametrize('rule', [dft.radi.mura_knowles, dft.radi.delley,
                                  lambda n, z, ia: dft.radi.delley(n, z, ia)])
def test_radial_rules(rule):
    # Isolate radial quadrature from rounding in the Becke partition.
    mol = gto.M(atom='He 0 0 0', basis='sto3g', verbose=0)
    g = gen_grid.Grids(mol)
    g.atom_grid = (12, 50)
    g.radi_method = rule
    g.build()
    xyz, w = g.gen_atomic_grids(mol, g.atom_grid, rule, g.level, g.prune)['He']
    points = g.coords
    order = np.lexsort(points.T)
    ref = np.lexsort(xyz.T)
    np.testing.assert_allclose(points[order], xyz[ref], atol=1e-13, rtol=0)
    np.testing.assert_allclose(g.weights[order], w[ref], atol=1e-12, rtol=1e-13)


def test_atom_grid_dict(mol):
    g = gen_grid.Grids(mol)
    g.prune = None
    g.atom_grid = {'O': (12, 110), 'H': (5, 50)}
    _, _, _, tables = gen_grid._prepare_radial_angular_tables(g, mol, mol.natm)
    np.testing.assert_array_equal(np.diff(tables[-1]), [12*110, 5*50, 5*50])


def test_native_coords(mol):
    g = gen_grid.Grids(mol)
    g.level = 0
    g.build()
    assert g._coords is None
    points = g.coords
    assert points.shape == (g.size, 3)
    assert points is g.coords and not points.flags.writeable
    np.testing.assert_array_equal(points, g._panels.transpose(0, 2, 1).reshape(-1, 3)[:g.size])
    with pytest.raises(NotImplementedError):
        g.make_mask(mol, points)
    g.reset()
    with pytest.raises(AttributeError):
        g.coords = points
    assert g.coords is None and getattr(g, '_panels', None) is None
    g.build()
    with pytest.raises(AssertionError):
        g.build(sort_grids=False, with_non0tab=True)
    g.build()
    assert type(g) is gen_grid.Grids and g._panels is not None


def test_grid_subclass(mol):
    class CustomGrids(gen_grid.Grids):
        pass

    g = CustomGrids(mol).build()
    assert g._panels is not None


def test_density_pruning_is_noop(mol):
    g = gen_grid.Grids(mol)
    g.level = 0
    g.build()
    rho = np.ones(g.size)
    rho[::2] = 0
    rho *= mol.nelectron / np.dot(rho, g.weights)
    points, weights = g.coords.copy(), g.weights.copy()
    panels, screen = g._panels, g._screen
    assert g.prune_by_density_(rho, 1e-6) is g
    assert g._panels is panels and g._screen is screen
    np.testing.assert_array_equal(g.coords, points)
    np.testing.assert_array_equal(g.weights, weights)
    assert g.non0tab is None and g.atm_idx is None


def test_grid_pair_screen(mol):
    g = native_grids(mol)
    raw = mol.get_overlap_cond()
    np.testing.assert_array_equal(g._vpairs, raw < -np.log(dft.numint.NumInt.cutoff))
    np.testing.assert_array_equal(g._overlap, np.exp(-raw))


def test_native_builder_ignores_overrides(mol):
    g = gen_grid.Grids(mol)
    def unused(*args):
        pytest.fail('Native grid construction should use the built-in partition')

    g.get_partition = unused
    g.gen_atomic_grids = unused
    g.build()


def test_native_screen_inside_peak():
    # For a g shell the tail starts at the peak. Nearer points use the
    # full contraction bound even when the tail is below the cutoff.
    basis = [[4, [8., .1], [.25, .8], [.01, .2]]]
    mol = gto.M(atom='He 0 0 0', basis=basis, verbose=0)
    g = gen_grid.Grids(mol)
    g.cutoff = .1
    build_test_grid(g, {'He': (np.array([[5., 0., 0.]]), np.ones(1))})
    assert g._screen[0, 0] == 255


def test_native_weight_cutoff():
    # At each nucleus the owner's partition is one. Only the original
    # per-grid weight filter should remove points, even for tiny volumes.
    mol = gto.M(atom=[('He', (0, 0, 2*i)) for i in range(17)], basis='sto3g', verbose=0)
    g = gen_grid.Grids(mol)
    build_test_grid(g, {
        'He': (np.zeros((2, 3)), np.array([5e-19, 5e-22]))})
    assert g.size == mol.natm
    np.testing.assert_allclose(g.weights, 5e-19, atol=0, rtol=1e-13)

    # With no survivor, even the screened path must keep every weight.
    build_test_grid(g, {
        'He': (np.zeros((1, 3)), np.array([-5e-22]))})
    assert g.size == mol.natm
    np.testing.assert_allclose(g.weights, -5e-22, atol=0, rtol=1e-13)


def test_native_all_weights_below_cutoff():
    mol = gto.M(atom='He 0 0 0', basis='sto3g', verbose=0)
    g = gen_grid.Grids(mol)
    # If all weights are tiny, keep both full and partial panels.
    xyz = np.arange(3 * (gen_grid.PANEL_SIZE + 7), dtype=float).reshape(-1, 3) * .01
    weights = np.linspace(-5e-22, 5e-22, len(xyz))
    build_test_grid(g, {'He': (xyz, weights)})
    coords = g.coords
    order = np.argsort(coords[:, 0])
    np.testing.assert_array_equal(coords[order], xyz)
    np.testing.assert_array_equal(g.weights[order], weights)


def test_grid_cache_lifetime(mol):
    g = native_grids(mol)
    dm = scf.hf.init_guess_by_minao(mol)
    _patch.enable()
    try:
        ni = dft.numint.NumInt()
        ni.nr_rks(mol, g, 'PBE', dm)
        cached = g._screen
        ni.nr_rks(mol, g, 'R2SCAN', dm * .99)
        assert g._screen is cached
        g.build(with_non0tab=True)
        assert g._screen is not cached
        eager = g._screen
        ni.nr_rks(mol, g, 'PBE', dm)
        assert g._screen is eager
        assert not g.coords.flags.writeable
        points = g.coords
        with pytest.raises(AttributeError):
            g.coords = points.copy()
        with pytest.raises(AttributeError):
            g.coords = None
        assert g.coords is points and g._screen is eager
        g.build()
        assert g._screen is not eager and g._coords is None
        g.reset()
        assert g._screen is g._overlap is g._vpairs is None
    finally:
        _patch.disable()


@pytest.mark.parametrize('change', ['geometry', 'exponent', 'shell', 'atom'])
def test_molecular_screen_rebuild(mol, change):
    g = native_grids(mol)
    ni = dft.numint.NumInt()
    dm = scf.hf.init_guess_by_minao(mol)
    numint.nr_rks(ni, mol, g, 'PBE', dm)
    cached = g._screen
    if change == 'geometry':
        mol._env[mol._atm[0, gto.PTR_COORD]] += .25
    elif change == 'exponent':
        mol._env[mol._bas[-1, gto.PTR_EXP]] *= .8
    elif change == 'shell':
        first = mol.aoslice_by_atom()[2, 0]
        mol._bas[first, gto.ATOM_OF] = 1
    else:
        mol._atm[[1, 2], gto.PTR_COORD] = mol._atm[[2, 1], gto.PTR_COORD]
    g.build()
    assert g._screen is not cached
    actual = numint.nr_rks(ni, mol, g, 'PBE', dm)
    expected = numint.nr_rks(ni, mol, native_grids(mol), 'PBE', dm)
    for x, y in zip(expected, actual):
        np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


def test_numint_requires_native_grids(mol):
    g = grids(mol)
    ni = dft.numint.NumInt()
    dm = np.eye(mol.nao)
    for fn, d in [(numint.nr_rks, dm), (numint.nr_uks, np.array([dm, dm]))]:
        with pytest.raises(AssertionError, match='native'):
            fn(ni, mol, g, 'PBE', d)


def test_weight_screen(mol):
    g = native_grids(mol)
    ni = dft.numint.NumInt()
    dm = scf.hf.init_guess_by_minao(mol)
    original = g.weights.copy()
    for mode in ('trim', 'reweight', 'restore'):
        g.weights[:] = original
        if mode != 'restore':
            g.weights[::3] = 1e-25
            g.weights[1::3] = -1e-25
        if mode == 'reweight':
            # Change weights without changing the active points or their order.
            cached = g._screen
            g.weights[g.weights > 1e-8] *= .9
        weights = g.weights.copy()
        expected = dft.numint.nr_rks(ni, mol, g, 'R2SCAN', dm)
        actual = numint.nr_rks(ni, mol, g, 'R2SCAN', dm)
        if mode == 'reweight':
            assert g._screen is cached
        np.testing.assert_array_equal(g.weights, weights)
        for x, y in zip(expected, actual):
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


def test_incremental_xc_matrix(mol, isa, monkeypatch):
    g = native_grids(mol)
    ni = dft.numint.NumInt()
    dm = scf.hf.init_guess_by_minao(mol)
    integrate = numint.libdft.dft_integrate
    updates = []

    def record(*args):
        updates.append(args[-2] is not None)
        return integrate(*args)

    monkeypatch.setattr(numint.libdft, 'dft_integrate', record)
    for xc in ('LDA,VWN', 'PBE', 'R2SCAN'):
        for fn, ref, d in [(numint.nr_rks, dft.numint.nr_rks, dm),
                           (numint.nr_uks, dft.numint.nr_uks, np.array([dm*.6, dm*.4]))]:
            updates.clear()
            for scale in (1., .9, .999999, .999999):
                result = fn(ni, mol, g, xc, d*scale)
                expected = ref(ni, mol, g, xc, d*scale)
                for a, b in zip(result, expected):
                    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
                result[2].fill(0.)  # A caller can overwrite the returned matrix.
            result = fn(ni, mol, g, xc, d, max_memory=0)
            assert updates == [False, True, True, True, True]
            np.testing.assert_allclose(result[2], ref(ni, mol, g, xc, d)[2], rtol=0, atol=1e-10)
            assert hasattr(ni, '_xc_matrix_cache')
            assert not hasattr(g, '_xc_matrix_cache')
    fn(dft.numint.NumInt(), mol, g, xc, d)
    assert not updates[-1]
    fn(ni, mol, native_grids(mol), xc, d)
    assert not updates[-1]


@pytest.mark.parametrize('cart', [False, True])
def test_numint(mol, cart, isa):
    mol.cart = cart
    dm = scf.hf.init_guess_by_minao(mol)
    ni = dft.numint.NumInt()
    g = native_grids(mol)
    for xc in ('LDA', 'LDA,VWN', 'pbe,pbe', 'PBE0', 'B3LYP', 'WB97X', 'r2scan,r2scan', 'WB97M_V'):
        for fn, ref, d in [(numint.nr_rks, dft.numint.nr_rks, dm),
                           (numint.nr_uks, dft.numint.nr_uks, np.array([dm*.6, dm*.4]))]:
            expected = ref(ni, mol, g, xc, d)
            result = fn(ni, mol, g, xc, d, max_memory=1)
            assert g._screen is not None
            for a, b in zip(expected, result):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)


@pytest.mark.parametrize('cart', [False, True])
def test_angular_shells(isa, cart):
    # Two contractions per shell exercise the output strides and both
    # higher spherical orders exercise the recurrence beyond g.
    basis = [[l, [1.8, .3, .4], [.5, .7, -.2]] for l in range(7)]
    mol = gto.M(atom='He 0 0 0; He 0 0 2', basis=basis, cart=cart, verbose=0)
    g = native_grids(mol)
    ni = dft.numint.NumInt()
    c = np.random.default_rng(197).normal(size=(2, mol.nao, 3)) * .08
    c[1, :mol.nao//3] = 0
    dm = c @ c.transpose(0, 2, 1)
    for xc in ('LDA,VWN', 'PBE', 'pbe0', 'b3lyp', 'R2SCAN'):
        expected = dft.numint.nr_uks(ni, mol, g, xc, dm)
        actual = numint.nr_uks(ni, mol, g, xc, dm)
        for x, y in zip(expected, actual):
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=0)


def test_angular_limit():
    mol = gto.M(atom='He 0 0 0', basis=[[7, [1., 1.]]], verbose=0)
    with pytest.raises(AssertionError):
        numint.nr_rks(dft.numint.NumInt(), mol, gen_grid.Grids(mol), 'PBE', np.eye(mol.nao))


@pytest.mark.parametrize('radius, coefficient', [(3.6, .01), (3.9, 100.)])
def test_density_pair_screen(radius, coefficient):
    # The tight shell keeps the atom bound above one. The outer shell
    # tests small-coefficient trimming and the initial AO pair cutoff.
    mol = gto.M(atom='He 0 0 0', basis=[[0, [5., 1.]], [0, [1., 1.]]], verbose=0)
    dm = np.diag([1., coefficient])
    g = single_point_grid(mol, (radius, 0., 0.))
    ao = mol.eval_gto('GTOval_sph', g.coords)
    expected = (ao @ dm @ ao.T)[0, 0]
    ni = dft.numint.NumInt()
    for xc in ('PBE', 'R2SCAN'):
        ne, _, _ = numint.nr_rks(ni, mol, g, xc, dm)
        np.testing.assert_allclose(ne, expected, atol=0, rtol=1e-11)


def test_spin_tail():
    # In the diffuse 2s subspace, occupy both alpha orbitals and the
    # antibonding beta orbital. Dropping one diagonal term makes beta
    # negative at this point despite a positive semidefinite density.
    mol = gto.M(atom='H1 0 0 0; H2 0 0 .74', basis='cc-pvdz', charge=-1, spin=1, verbose=0)
    pair = np.ix_([1, 6], [1, 6])
    s = mol.intor('int1e_ovlp')[pair]
    c = np.array([1., -1.])
    dm = np.zeros((2, mol.nao, mol.nao))
    dm[0][pair] = np.linalg.inv(s)
    dm[1][pair] = np.outer(c, c) / (c @ s @ c)
    g = single_point_grid(mol, (10.2, 0., -1.2))
    ni = dft.numint.NumInt()
    expected = dft.numint.nr_uks(ni, mol, g, 'R2SCAN', dm)
    actual = numint.nr_uks(ni, mol, g, 'R2SCAN', dm)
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
        _patch.enable()
        assert abs(energy()-ref) < 1e-9
    finally:
        _patch.disable()
    assert dft.numint.NumInt.nr_rks is dft.numint.nr_rks


def test_native_lda_unbuilt_grid(mol):
    dm = scf.hf.init_guess_by_minao(mol)
    ni = dft.numint.NumInt()
    ref = dft.numint.nr_rks(ni, mol, grids(mol), 'LDA,VWN', dm)
    try:
        _patch.enable()
        assert dft.Grids is dft.gen_grid.Grids is gen_grid.Grids
        assert dft.numint.NumInt is numint.NumInt
        ni = dft.numint.NumInt()
        assert ni.block_loop is NotImplemented
        g = dft.Grids(mol)
        g.level = 0
        result = ni.nr_rks(mol, g, 'LDA,VWN', dm)
        assert g._coords is None and g.non0tab is None
        assert ni._xc_matrix_cache[2].shape == (len(g._panels), 1, 1, gen_grid.PANEL_SIZE)
        for x, y in zip(ref, result):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)
    finally:
        _patch.disable()


def test_unsupported_inputs(mol):
    g = native_grids(mol)
    dm = scf.hf.init_guess_by_minao(mol)
    patched = numint.NumInt()
    for fn, d in [(patched.nr_rks, dm), (patched.nr_uks, np.array([dm*.6, dm*.4]))]:
        with pytest.raises(AssertionError):
            fn(mol, g, 'PBE', d, hermi=0)
        with pytest.raises(AssertionError):
            fn(mol, g, 'PBE', d.astype(complex))
        batch = np.stack([d, d*.9], axis=-3)
        with pytest.raises(AssertionError):
            fn(mol, g, 'PBE', batch)


@pytest.mark.parametrize('distance', [3., 5.])
def test_imbalanced_density(distance):
    # Dense and sparse reference grids, both with a partial final block.
    mol = gto.M(atom=[('H', (0., 0., distance*i)) for i in range(12)],
                basis='cc-pvdz', verbose=0)
    g = grids(mol)
    native = native_grids(mol)
    c = np.random.default_rng(870).normal(size=(mol.nao, 4))
    c[:mol.nao//12] *= 4
    c[mol.nao//2:] *= .002
    dm = c @ c.T
    ni = dft.numint.NumInt()
    for fn, ref, d in [(numint.nr_rks, dft.numint.nr_rks, dm), (numint.nr_uks, dft.numint.nr_uks, np.array([dm*.6, dm*.4]))]:
        expected = ref(ni, mol, g, 'R2SCAN', d)
        result = fn(ni, mol, native, 'R2SCAN', d, max_memory=1)
        for a, b in zip(expected, result):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    try:
        _patch.enable()
        patched = dft.numint.NumInt()
        h = grids(mol)
        assert h.non0tab is None
        for fn, ref, d in [(patched.nr_rks, dft.numint.nr_rks, dm), (patched.nr_uks, dft.numint.nr_uks, np.array([dm*.6, dm*.4]))]:
            expected = ref(ni, mol, g, 'R2SCAN', d)
            result = fn(mol, h, 'R2SCAN', d, max_memory=1)
            for a, b in zip(expected, result):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
        panels = h._panels
        exp_lda = dft.numint.nr_rks(ni, mol, g, 'LDA,VWN', dm)
        res_lda = patched.nr_rks(mol, h, 'LDA,VWN', dm)
        assert h._panels is panels
        for a, b in zip(exp_lda, res_lda):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
    finally:
        _patch.disable()
