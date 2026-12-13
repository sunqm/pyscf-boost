import ctypes
import numpy as np
from pyscf import lib
from pyscf.gto import ANG_OF, ATOM_OF, NCTR_OF, NPRIM_OF, PTR_COORD
from pyscf.scf import _vhf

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
    """C++-backed reusable precomputation for direct full-Coulomb K evaluation."""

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
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
]


def _get_j(mol, dms, tol):
    # SIMD lanes share angular momenta and primitive counts.
    patterns = mol._bas[:, [ANG_OF, NPRIM_OF, NCTR_OF]]
    _, inverse, counts = np.unique(patterns, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.ravel(), kind='stable')
    groups = np.append(0, counts.cumsum()).astype(np.int32)
    shells = np.split(np.arange(mol.nao), mol.ao_loc[1:-1])
    ao_idx = np.hstack([shells[i] for i in order])
    mol = mol.copy()
    mol._bas = mol._bas[order]
    mol._bas[:, 7] = mol._atm[mol._bas[:, ATOM_OF], PTR_COORD]

    ls = mol._bas[:, ANG_OF]
    nprim = mol._bas[:, NPRIM_OF]
    lij = ls[:, None] + ls
    nf = (lij+1)*(lij+2)*(lij+3)//6
    pair_loc = np.append(0, (nf*nprim[:, None]*nprim).cumsum())
    if pair_loc[-1] > np.iinfo(np.int32).max:
        raise OverflowError('MD J pair offsets exceed the SIMD index range')
    pair_loc = pair_loc.astype(np.int32)
    coeff = []
    for i, l in enumerate(ls):
        c = mol._libcint_ctr_coeff(i)
        if l < 2:
            c = c * np.sqrt((2*l+1)/(4*np.pi))
        coeff.append(c.ravel())
    coeff = np.hstack(coeff)

    ao_loc = mol.ao_loc
    cart_loc = mol.ao_loc_nr(cart=True)
    if not mol.cart:
        c2s = mol.cart2sph_coeff()
    q_cond = _vhf._VHFOpt(mol, 'int2e', qcondname='CVHFnr_int2e_q_cond').q_cond
    q_cond = np.log(q_cond + 1e-300)
    cutoff = np.log(tol) if tol > 0 else -np.inf
    vj = np.empty_like(dms)
    for n, dm in enumerate(dms):
        # Only the transpose-symmetric part contributes to J.
        dm = (dm + dm.T) * .5
        dm = dm[ao_idx[:, None], ao_idx]
        dm_cond = np.log(lib.condense('absmax', dm, ao_loc) + 1e-300)
        if not mol.cart:
            dm = c2s @ dm @ c2s.T
        j = np.zeros_like(dm)
        rc = _lib.md_build_j(
            j.ctypes.data, dm.ctypes.data, groups.ctypes.data, len(counts),
            cart_loc.ctypes.data, pair_loc.ctypes.data, coeff.ctypes.data,
            q_cond.ctypes.data, dm_cond.ctypes.data, cutoff,
            mol._bas.ctypes.data, mol.nbas, mol._env.ctypes.data)
        if rc:
            raise MemoryError('MD J workspace allocation failed')
        if not mol.cart:
            j = c2s.T @ j @ c2s
        vj[n, ao_idx[:, None], ao_idx] = 2 * (j + j.T)
    return vj


def get_jk(mol, dm, hermi=1, vhfopt=None, with_j=False, with_k=True, omega=None, *,
           direct_scf_tol=None, screening='certified', out=None,
           regime_override=0, return_stats=False):
    '''Compute direct full-Coulomb J and/or K matrices.

    J uses the McMurchie-Davidson engine. Screening modes and statistics
    apply to K. The output buffer holds K when requested, otherwise J.

    screening : {'certified', 'statistical'}
        'certified' (default for direct get_jk/get_k): calibrated root-N
        statistical scaling (0.55*sqrt(M_cert)) using Frobenius shell-block DM
        norms, with an automatic sign-coherence safeguard (rho_pos > 0.65) that
        smoothly falls back toward M_cert on sign-coherent / all-positive
        density matrices rather than using an unconditional worst-case bound.
        'statistical' (used by monkey-patched SCF.get_k with 10 * direct_scf_tol):
        pure root-N statistical scaling (0.45*sqrt(M_cert)) with Frobenius DM
        norms.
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
    vj = restore_shape(_get_j(mol, dm_work, tol)) if with_j else None
    if not with_k:
        if out is not None:
            out[...] = vj
            vj = out
        return (vj, None, stats) if return_stats else (vj, None)

    opt = _resolve_opt(mol, vhfopt, tol)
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
