import ctypes
import os
import numpy as np
from pyscf import lib
from pyscf.gto import ANG_OF
from pyscf.lib import logger
from pyscf import scf

__all__ = [
    'DirectJKOpt',
    'JKStats',
    'build_vhfopt',
    'get_jk',
    'get_k',
    'has_supported_isa',
    'active_isa',
    'patch_pyscf',
    'unpatch_pyscf',
]

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LIB_PATH = os.path.join(_REPO_ROOT, 'pyscf', 'lib', 'libvhf_boost.so')
_lib = ctypes.CDLL(_LIB_PATH)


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


_lib.jk_has_supported_isa.argtypes = []
_lib.jk_has_supported_isa.restype = ctypes.c_int

_lib.jk_active_isa.argtypes = []
_lib.jk_active_isa.restype = ctypes.c_int

_lib.jk_create_vhfopt.argtypes = [
    ctypes.c_int, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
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
    ctypes.c_int, ctypes.c_int, ctypes.POINTER(JKStats),
]
_lib.jk_build_k.restype = ctypes.c_int

# Tier-3 refinement defaults (calibrated in Stage F: both §9.1 sp fusion and §9.2 L2 sort retained)
DEFAULT_ENABLE_SP_FUSION = True
DEFAULT_ENABLE_SPATIAL_SORT = True


def has_supported_isa():
    return bool(_lib.jk_has_supported_isa())


def active_isa():
    code = _lib.jk_active_isa()
    return {0: 'none', 1: 'avx2', 2: 'avx512'}.get(code, 'unknown')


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


def get_jk(mol, dm, hermi=1, vhfopt=None, with_j=False, with_k=True, omega=None, *,
           direct_scf_tol=None, screening='certified', out=None,
           regime_override=0, return_stats=False):
    '''Compute direct full-Coulomb exchange matrix K (with_j=False, with_k=True).

    screening : {'certified', 'statistical'}
        'certified' (default for direct get_jk/get_k): guarantees worst-case
        max |K_tol - K_0| <= direct_scf_tol using calibrated unsigned tail sums.
        'statistical' (used by monkey-patched SCF.get_k with 10 * direct_scf_tol):
        uses 0.35*sqrt(M_cert) signed-boundary accumulation scaling.
    '''
    if screening not in _SCREENING_MODES:
        raise ValueError(f"Unsupported screening={screening!r}; expected 'certified' or 'statistical'")
    screening_mode = _SCREENING_MODES[screening]
    if with_j:
        raise NotImplementedError('pyscf_boost.get_jk only supports K-only (with_j=False)')
    if not with_k:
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
        vk = np.zeros(dm_shape, dtype=dm_dtype)
        if out is not None:
            out[...] = vk
            vk = out
        return (None, vk, JKStats()) if return_stats else (None, vk)

    tol = float(
        direct_scf_tol if direct_scf_tol is not None
        else getattr(vhfopt, 'direct_scf_tol', getattr(mol, 'direct_scf_tol', 1e-13))
    )
    opt = _resolve_opt(mol, vhfopt, tol)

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
    vk_work = np.empty_like(dm_work)
    stats = JKStats()
    nthreads = int(lib.num_threads())

    rc = _lib.jk_build_k(
        opt._ptr,
        dm_work.ctypes.data,
        vk_work.ctypes.data,
        n_dm, nao, hermi_eff, tol, screening_mode,
        nthreads, int(regime_override),
        ctypes.byref(stats),
    )
    if rc != 0:
        raise RuntimeError(f'jk_build_k failed with code {rc}')

    if is_complex:
        half = n_dm // 2
        vk = (vk_work[:half] + 1j * vk_work[half:]).reshape(dm_shape)
        if dm_dtype != np.complex128:
            vk = vk.astype(dm_dtype, copy=False)
    else:
        vk = vk_work.reshape(dm_shape)

    if out is not None:
        out[...] = vk
        vk = out

    return (None, vk, stats) if return_stats else (None, vk)


def get_k(mol, dm, hermi=1, vhfopt=None, omega=None, *,
          direct_scf_tol=None, out=None, **kwargs):
    '''Compute direct full-Coulomb exchange matrix K.'''
    res = get_jk(mol, dm, hermi=hermi, vhfopt=vhfopt, with_j=False, with_k=True,
                 omega=omega, direct_scf_tol=direct_scf_tol, out=out, **kwargs)
    return (res[1], res[2]) if kwargs.get('return_stats', False) else res[1]


# ---------------------------------------------------------------------------
# Monkey-patching pyscf.scf.hf.SCF.get_k only (no modifications to PySCF)
# ---------------------------------------------------------------------------
_orig_scf_get_k = None


def _can_use_direct_k(mf, mol, omega):
    if (mol.omega if omega is None else omega) != 0:
        return False
    if 'get_jk' in mf.__dict__:
        return False
    if not has_supported_isa():
        return False
    if mol.nbas == 0 or mol.nao == 0:
        return False
    if np.any(mol._bas[:, ANG_OF] > 6):
        return False

    # Check density fitting: fall back unless DF is disabled or only_dfj=True
    with_df = getattr(mf, 'with_df', None)
    if with_df is not None and not getattr(mf, 'only_dfj', False):
        return False

    # Allow only standard non-relativistic AO SCF get_jk implementations
    cls_get_jk = type(mf).get_jk
    allowed = (scf.hf.SCF.get_jk, scf.hf.RHF.get_jk, scf.uhf.UHF.get_jk, scf.ghf.GHF.get_jk)
    if cls_get_jk not in allowed:
        try:
            from pyscf.df import df_jk
            if cls_get_jk is df_jk._DFHF.get_jk and (not with_df or getattr(mf, 'only_dfj', False)):
                pass
            else:
                return False
        except Exception:
            return False

    # Respect RHF / UHF / GHF incore _eri and _is_mem_enough() behavior
    if isinstance(mf, (scf.hf.RHF, scf.uhf.UHF, scf.ghf.GHF)):
        if mf._eri is not None or mol.incore_anyway or mf._is_mem_enough():
            return False

    return True


def _get_or_cache_scf_opt(mf, mol, tol):
    vhfopt = mf._opt.get(None)
    if vhfopt is not None:
        return _resolve_opt(mol, vhfopt, tol)
    cached = getattr(mf, '_direct_k_opt', None)
    if isinstance(cached, DirectJKOpt) and cached.matches(mol):
        return cached
    opt = build_vhfopt(mol, direct_scf_tol=tol)
    mf._direct_k_opt = opt
    return opt


def _patched_scf_get_k(self, mol=None, dm=None, hermi=1, omega=None):
    mol_eff = self.mol if mol is None else mol
    if not _can_use_direct_k(self, mol_eff, omega):
        return _orig_scf_get_k(self, mol, dm, hermi, omega=omega)

    if dm is None:
        dm = self.make_rdm1()

    cpu0 = (logger.process_clock(), logger.perf_counter())
    # Apply a 10x cushion to PySCF's per-quartet direct_scf_tol (default 1e-13 -> 1e-12)
    # paired with the statistical 3*sqrt(M_unsigned) accumulation estimator.
    tol = (10.0 * float(self.direct_scf_tol)) if self.direct_scf else 0.0
    opt = _get_or_cache_scf_opt(self, mol_eff, tol)

    if isinstance(self, scf.ghf.GHF):
        def _jkbuild(m, d, h, wj, wk, om=None):
            return get_jk(m, d, hermi=h, vhfopt=opt, with_j=False, with_k=True,
                          omega=om, direct_scf_tol=tol, screening='statistical')
        vk = scf.ghf.get_jk(mol_eff, dm, hermi=hermi, with_j=False, with_k=True,
                            jkbuild=_jkbuild, omega=omega)[1]
    else:
        vk = get_jk(mol_eff, dm, hermi=hermi, vhfopt=opt, with_j=False, with_k=True,
                    omega=omega, direct_scf_tol=tol, screening='statistical')[1]

    logger.timer(self, 'vj and vk', *cpu0)
    return vk


def patch_pyscf():
    global _orig_scf_get_k
    if _orig_scf_get_k is None:
        _orig_scf_get_k = scf.hf.SCF.get_k
        scf.hf.SCF.get_k = _patched_scf_get_k


def unpatch_pyscf():
    global _orig_scf_get_k
    if _orig_scf_get_k is not None:
        scf.hf.SCF.get_k = _orig_scf_get_k
        _orig_scf_get_k = None
