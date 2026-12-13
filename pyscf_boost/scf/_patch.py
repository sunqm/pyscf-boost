import numpy as np
from pyscf import scf
from pyscf.gto import ANG_OF
from pyscf.lib import logger

from .vhf import DirectJKOpt, _resolve_opt, build_vhfopt, get_jk, has_supported_isa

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
    # paired with statistical root-N accumulation scaling (0.45*sqrt(M_cert)) and Frobenius DM norms.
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


def enable():
    """Patch pyscf.scf.hf.SCF.get_k to use direct exchange acceleration."""
    global _orig_scf_get_k
    if _orig_scf_get_k is None:
        _orig_scf_get_k = scf.hf.SCF.get_k
        scf.hf.SCF.get_k = _patched_scf_get_k


def disable():
    """Restore pyscf.scf.hf.SCF.get_k saved by enable()."""
    global _orig_scf_get_k
    if _orig_scf_get_k is not None:
        scf.hf.SCF.get_k = _orig_scf_get_k
        _orig_scf_get_k = None
