import ctypes
import numpy as np
from scipy.sparse import csr_matrix
from pyscf import lib
from pyscf.gto import ANG_OF, ATOM_OF, NCTR_OF, NPRIM_OF, PTR_COEFF, PTR_COORD, PTR_EXP, cart2sph

from pyscf_boost.misc import active_isa, active_isa_code, has_supported_isa, load_library

__all__ = [
    'get_jk',
    'get_k',
]

_lib = load_library('libvhf_boost')


class JKStats(ctypes.Structure):
    _fields_ = [
        ('surviving_quartets', ctypes.c_uint64),
        ('q1_flushes', ctypes.c_uint64),
        ('seg_flushes', ctypes.c_uint64),
        ('tail_flushes', ctypes.c_uint64),
        ('sp_flushes', ctypes.c_uint64),
        ('high_l_calls', ctypes.c_uint64),
        ('gen_ctr_calls', ctypes.c_uint64),
        ('regime_used', ctypes.c_int32),
        ('isa_used', ctypes.c_int32),
    ]


_lib.jk_create_vhfopt.argtypes = [
    ctypes.c_int, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
]
_lib.jk_create_vhfopt.restype = ctypes.c_void_p

_lib.jk_destroy_vhfopt.argtypes = [ctypes.c_void_p]
_lib.jk_destroy_vhfopt.restype = None

_lib.jk_inspect_vhfopt.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
_lib.jk_inspect_vhfopt.restype = None

_lib.jk_build_k.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(JKStats),
]
_lib.jk_build_k.restype = ctypes.c_int

# Tier-3 refinement defaults (calibrated in Stage F: both §9.1 sp fusion and §9.2 L2 sort retained)
DEFAULT_ENABLE_SP_FUSION = True
DEFAULT_ENABLE_SPATIAL_SORT = True


def _mol_fingerprint(mol):
    atm = np.asarray(mol._atm, dtype=np.int32, order='C')
    bas = np.asarray(mol._bas, dtype=np.int32, order='C')
    env = np.asarray(mol._env, dtype=np.float64, order='C')
    return (bool(mol.cart), atm.shape, bas.shape, env.shape,
            atm.tobytes(), bas.tobytes(), env.tobytes())


class DirectJKOpt:
    """Reusable geometry data for direct full-Coulomb J and K evaluation."""

    def __init__(self, mol, direct_scf_tol=1e-13, *,
                 l2_bytes_override=0,
                 enable_sp_fusion=None,
                 enable_spatial_sort=None):
        if not has_supported_isa():
            raise RuntimeError('CPU does not support AVX2+FMA3+BMI2')
        if mol.nbas > 0 and np.any(mol._bas[:, ANG_OF] > 6):
            raise NotImplementedError('DirectJKOpt only supports 0 <= l <= 6')

        self.direct_scf_tol = float(direct_scf_tol)
        self._fingerprint = _mol_fingerprint(mol)
        self._j_geometry = None
        if enable_sp_fusion is None:
            enable_sp_fusion = DEFAULT_ENABLE_SP_FUSION
        if enable_spatial_sort is None:
            enable_spatial_sort = DEFAULT_ENABLE_SPATIAL_SORT

        atm = np.asarray(mol._atm, dtype=np.int32, order='C')
        bas = np.asarray(mol._bas, dtype=np.int32, order='C')
        env = np.asarray(mol._env, dtype=np.float64, order='C')
        self._ptr = _lib.jk_create_vhfopt(
            int(atm.shape[0]), atm.ctypes.data,
            int(bas.shape[0]), bas.ctypes.data,
            int(env.size), env.ctypes.data,
            1 if mol.cart else 0,
            int(l2_bytes_override),
            1 if enable_sp_fusion else 0,
            1 if enable_spatial_sort else 0,
            int(active_isa_code()),
        )
        if not self._ptr:
            raise RuntimeError('Failed to create DirectJKOpt')

    def matches(self, mol):
        return self._fingerprint == _mol_fingerprint(mol)

    def inspect(self):
        ns = ctypes.c_int()
        ng = ctypes.c_int()
        nao = ctypes.c_int()
        hgc = ctypes.c_int()
        hhl = ctypes.c_int()
        mc = ctypes.c_double()
        mb = ctypes.c_double()
        _lib.jk_inspect_vhfopt(
            self._ptr, ctypes.byref(ns), ctypes.byref(ng), ctypes.byref(nao),
            ctypes.byref(hgc), ctypes.byref(hhl), ctypes.byref(mc), ctypes.byref(mb))
        return {
            'nshells': ns.value,
            'ngroups': ng.value,
            'nao': nao.value,
            'has_gen_ctr': bool(hgc.value),
            'has_high_l': bool(hhl.value),
            'M_contrib': mc.value,
            'max_bound': mb.value,
        }

    def __del__(self):
        ptr = getattr(self, '_ptr', None)
        if ptr and _lib is not None:
            _lib.jk_destroy_vhfopt(ptr)
            self._ptr = None


def build_vhfopt(mol, direct_scf_tol=1e-13, **kwargs):
    return DirectJKOpt(mol, direct_scf_tol=direct_scf_tol, **kwargs)


def _resolve_opt(mol, vhfopt, default_tol):
    if isinstance(vhfopt, DirectJKOpt):
        if vhfopt.matches(mol):
            return vhfopt
        return build_vhfopt(mol, direct_scf_tol=vhfopt.direct_scf_tol)
    if vhfopt is not None:
        cached = getattr(vhfopt, '_direct_k_opt', None)
        if isinstance(cached, DirectJKOpt) and cached.matches(mol):
            return cached
        opt = build_vhfopt(mol, direct_scf_tol=getattr(vhfopt, 'direct_scf_tol', default_tol))
        try:
            vhfopt._direct_k_opt = opt
        except AttributeError:
            pass
        return opt
    return build_vhfopt(mol, direct_scf_tol=default_tol)


_SCREENING_MODES = {
    'certified': 0,
    'statistical': 1,
    0: 0,
    1: 1,
}


_lib.md_build_j.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_double, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p,
]
_lib.md_build_j_avx512.argtypes = _lib.md_build_j.argtypes


def _prepare_j(mol):
    bas = mol._bas.copy()
    bas[:, 7] = mol._atm[bas[:, ATOM_OF], PTR_COORD]
    # Subtract a common origin before forming Gaussian product centers.
    # Otherwise large absolute coordinates lose accuracy in the E shifts.
    env = mol._env.copy()
    xyz = mol._atm[:, PTR_COORD, None] + np.arange(3)
    env[xyz] -= env[xyz[0]]
    ls = mol._bas[:, ANG_OF]
    cart_loc = mol.ao_loc_nr(cart=True)
    c2s_norm = np.ones(ls.max()+1)
    c2s = None
    if not mol.cart and ls.max() >= 2:
        # Assemble only the nonzero entries of equal-order shell blocks.
        orders = np.repeat(ls, bas[:, NCTR_OF])
        nc = (orders+1)*(orders+2)//2
        ns = 2*orders+1
        cart0 = nc.cumsum() - nc
        sph0 = ns.cumsum() - ns
        rows, cols, values = [], [], []
        for l in np.unique(orders):
            c = cart2sph(l, normalized='sp')
            c2s_norm[l] = np.abs(c).sum(axis=0).max()
            i, j = np.nonzero(c)
            mask = orders == l
            ix = cart0[mask, None] + i
            rows.append(ix.ravel())
            cols.append((sph0[mask, None] + j).ravel())
            values.append(np.broadcast_to(c[i, j], ix.shape).ravel())
        c2s = csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(cart_loc[-1], mol.nao))
    # Segmented contractions can be consecutive views of the same
    # primitive block. Restore their original contraction dimension
    # without changing AO order or copying contraction coefficients.
    join = ((bas[1:, ATOM_OF] == bas[:-1, ATOM_OF]) &
            (bas[1:, ANG_OF] == bas[:-1, ANG_OF]) &
            (bas[1:, PTR_EXP] == bas[:-1, PTR_EXP]) &
            (bas[1:, NPRIM_OF] == bas[:-1, NPRIM_OF]) &
            (bas[1:, PTR_COEFF] == bas[:-1, PTR_COEFF] +
             bas[:-1, NPRIM_OF] * bas[:-1, NCTR_OF]))
    if join.any():
        start = np.flatnonzero(np.r_[True, ~join])
        count = np.add.reduceat(bas[:, NCTR_OF], start)
        bas = bas[start]
        bas[:, NCTR_OF] = count
        cart_loc = cart_loc[np.r_[start, len(cart_loc)-1]]
    return bas, env, cart_loc, c2s_norm, c2s


def _get_j(mol, dms, tol, opt):
    build_j = _lib.md_build_j_avx512 if active_isa_code() == 2 else _lib.md_build_j
    geometry = opt._j_geometry if opt is not None else None
    if geometry is None:
        geometry = _prepare_j(mol)
        if opt is not None:
            opt._j_geometry = geometry
    bas, env, cart_loc, c2s_norm, c2s = geometry
    vj = np.empty_like(dms)
    for dm, result in zip(dms, vj):
        # Use the result buffer for the symmetric density until J is ready.
        np.add(dm, dm.T, out=result)
        result *= .5
        dm = result if c2s is None else c2s @ result @ c2s.T
        j = np.zeros_like(dm)
        rc = build_j(
            j.ctypes.data, dm.ctypes.data,
            cart_loc.ctypes.data, c2s_norm.ctypes.data, tol,
            bas.ctypes.data, len(bas), env.ctypes.data, lib.num_threads(),
            opt._ptr if opt is not None else None)
        del dm  # Release the Cartesian density before transforming the potential.
        if rc == -2:
            raise OverflowError('MD J pair offsets exceed the SIMD index range')
        if rc:
            raise MemoryError('MD J workspace allocation failed')
        if c2s is not None:
            j = c2s.T @ j @ c2s
        np.add(j, j.T, out=result)
        result *= 2.
    return vj


def get_jk(mol, dm, hermi=1, vhfopt=None, with_j=False, with_k=True, omega=None, *,
           direct_scf_tol=None, screening='certified', out=None,
           regime_override=0, return_stats=False):
    '''Compute direct full-Coulomb J and/or K matrices.

    J uses the McMurchie-Davidson engine with a screening budget of
    10 * direct_scf_tol. Screening modes and statistics apply to K.
    The output buffer holds K when requested, otherwise J.

    screening : {'certified', 'statistical'}
        Direct get_jk and get_k calls default to 'certified'. For mixed-sign
        densities this mode uses max(1, 0.10*sqrt(M_cert)). The empirical
        target for the maximum absolute K error is 10 * direct_scf_tol.
        As sign coherence rises from 0.65 to 0.95, the effective count
        increases smoothly to M_cert.

        Patched SCF.get_k calls use 'statistical' with 10 * direct_scf_tol
        and max(1, 0.45*sqrt(M_cert)) regardless of sign coherence. Both
        modes use Frobenius norms of shell blocks of the density matrix.
    '''
    if screening not in _SCREENING_MODES:
        raise ValueError(f"Unsupported screening={screening!r}; expected 'certified' or 'statistical'")
    screening_mode = _SCREENING_MODES[screening]
    if not (with_j or with_k):
        return (None, None, None) if return_stats else (None, None)
    if (mol.omega if omega is None else omega) != 0:
        raise NotImplementedError('pyscf_boost.get_jk only supports full-Coulomb (omega=None or 0)')
    if mol.nbas > 0 and np.any(mol._bas[:, ANG_OF] > 6):
        raise NotImplementedError('pyscf_boost.get_jk only supports 0 <= l <= 6')
    if not has_supported_isa():
        raise NotImplementedError('CPU lacks AVX2+FMA3+BMI2 support')

    dms = np.asarray(dm, order='C')
    dm_shape = dms.shape
    dm_dtype = dms.dtype
    nao = mol.nao
    if dm_shape[-2:] != (nao, nao):
        raise ValueError(f"Expected density matrix shape (..., {nao}, {nao}), got {dm_shape}")

    if nao == 0 or mol.nbas == 0:
        vj = np.zeros_like(dms) if with_j else None
        vk = np.zeros_like(dms) if with_k else None
        if out is not None:
            out[...] = 0
            if with_k:
                vk = out
            else:
                vj = out
        return (vj, vk, JKStats()) if return_stats else (vj, vk)

    tol = float(
        direct_scf_tol if direct_scf_tol is not None
        else getattr(vhfopt, 'direct_scf_tol', getattr(mol, 'direct_scf_tol', 1e-13))
    )

    is_complex = np.iscomplexobj(dms)
    if is_complex:
        dm_work = np.ascontiguousarray(
            np.vstack((dms.real.reshape(-1, nao, nao), dms.imag.reshape(-1, nao, nao))),
            dtype=np.float64,
        )
        hermi_eff = 0
    else:
        dm_work = np.ascontiguousarray(dms.reshape(-1, nao, nao), dtype=np.float64)
        hermi_eff = int(hermi)

    n_dm = int(dm_work.shape[0])

    def restore_shape(work):
        if is_complex:
            half = n_dm // 2
            work = (work[:half] + 1j * work[half:]).astype(dm_dtype, copy=False)
        return work.reshape(dm_shape)

    stats = JKStats()
    # A standalone J call need not build exchange screening data.
    if with_k:
        opt = _resolve_opt(mol, vhfopt, tol)
    else:
        opt = getattr(vhfopt, '_direct_k_opt', vhfopt)
        if not isinstance(opt, DirectJKOpt) or not opt.matches(mol):
            opt = None
    # A one-off combined call cannot reuse the optimizer's J cache.
    j_opt = opt if vhfopt is not None or n_dm > 1 else None
    vj = restore_shape(_get_j(mol, dm_work, tol, j_opt)) if with_j else None
    if not with_k:
        if out is not None:
            out[...] = vj
            vj = out
        return (vj, None, stats) if return_stats else (vj, None)

    vk_work = np.empty_like(dm_work)
    nthreads = int(lib.num_threads())

    rc = _lib.jk_build_k(
        opt._ptr,
        dm_work.ctypes.data,
        vk_work.ctypes.data,
        n_dm, nao, hermi_eff, tol, screening_mode,
        nthreads, int(regime_override), int(active_isa_code()),
        ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f'jk_build_k failed with code {rc}')

    vk = restore_shape(vk_work)
    if out is not None:
        out[...] = vk
        vk = out

    return (vj, vk, stats) if return_stats else (vj, vk)


def get_k(mol, dm, hermi=1, vhfopt=None, omega=None, *,
          direct_scf_tol=None, out=None, **kwargs):
    '''Compute direct full-Coulomb exchange matrix K.'''
    res = get_jk(mol, dm, hermi=hermi, vhfopt=vhfopt, with_j=False, with_k=True,
                 omega=omega, direct_scf_tol=direct_scf_tol, out=out, **kwargs)
    return (res[1], res[2]) if kwargs.get('return_stats', False) else res[1]
