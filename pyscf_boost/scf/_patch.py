from functools import wraps

from pyscf import scf
from pyscf.lib import logger

from . import vhf

_original_init_direct_scf = scf.hf.SCF.init_direct_scf
_original_get_k = scf.hf.SCF.get_k


def _init_direct_scf(self, mol=None):
    if mol is None:
        mol = self.mol
    assert mol.omega == 0, 'Implicit range separation via mol.omega is unsupported'
    return vhf.VHFOpt(mol, self.direct_scf_tol)


def _patch_get_jk(original):
    @wraps(original)
    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None, *,
               lr_factor=None, sr_factor=None):
        if mol is None:
            mol = self.mol
        if omega is None:
            assert mol.omega == 0, 'Pass omega explicitly for range-separated exchange'
        if not with_k:
            assert not omega, 'Range-separated J is unsupported'

        # Cached full-range ERIs can serve unweighted full-range calls.
        if self._eri is not None and not omega and lr_factor is None and sr_factor is None:
            return original(self, mol, dm, hermi, with_j, with_k, omega)
        if dm is None:
            dm = self.make_rdm1()

        cpu0 = (logger.process_clock(), logger.perf_counter())
        if self.opt is None:
            self.opt = vhf.VHFOpt(mol, self.direct_scf_tol)
        result = vhf.get_jk(mol, dm, hermi, self.opt, with_j, with_k, omega,
                            lr_factor=lr_factor, sr_factor=sr_factor)
        logger.timer(self, 'vj and vk', *cpu0)
        return result
    return get_jk


def _get_k(self, mol=None, dm=None, hermi=1, omega=None, *, lr_factor=None, sr_factor=None):
    """Build exchange with optional long- and short-range weights."""
    if lr_factor is None and sr_factor is None:
        return _original_get_k(self, mol, dm, hermi, omega)
    return self.get_jk(mol, dm, hermi, with_j=False, omega=omega,
                       lr_factor=lr_factor, sr_factor=sr_factor)[1]


# SCF.get_j and get_k delegate to self.get_jk. GHF sends its spin blocks
# to RHF.get_jk and density fitting delegates only the unfitted terms.
_originals = {cls: cls.get_jk for cls in (scf.hf.SCF, scf.hf.RHF, scf.uhf.UHF)}
_direct_jk = {cls: _patch_get_jk(original) for cls, original in _originals.items()}


def enable():
    """Accelerate direct J, K and combined J/K builds."""
    scf.hf.SCF.init_direct_scf = _init_direct_scf
    scf.hf.SCF.get_k = _get_k
    for cls, get_jk in _direct_jk.items():
        cls.get_jk = get_jk


def disable():
    """Restore the original PySCF methods."""
    scf.hf.SCF.init_direct_scf = _original_init_direct_scf
    scf.hf.SCF.get_k = _original_get_k
    for cls, original in _originals.items():
        cls.get_jk = original
