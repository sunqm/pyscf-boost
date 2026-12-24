from functools import wraps

from pyscf import scf
from pyscf.lib import logger

from . import vhf

_original_init_direct_scf = scf.hf.SCF.init_direct_scf


def _init_direct_scf(self, mol=None):
    if mol is None:
        mol = self.mol
    if mol.omega:
        return _original_init_direct_scf(self, mol)
    return vhf.VHFOpt(mol, self.direct_scf_tol)


def _patch_get_jk(original):
    @wraps(original)
    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
        if mol is None:
            mol = self.mol
        if omega is None and mol.omega:
            omega = mol.omega
        if self._eri is not None or omega:
            return original(self, mol, dm, hermi, with_j, with_k, omega)
        if dm is None:
            dm = self.make_rdm1()

        cpu0 = (logger.process_clock(), logger.perf_counter())
        if omega not in self.opt:
            with mol.with_range_coulomb(omega):
                self.opt[omega] = self.init_direct_scf(mol)
        result = vhf.get_jk(mol, dm, hermi, self.opt, with_j, with_k, omega)
        logger.timer(self, 'vj and vk', *cpu0)
        return result
    return get_jk


# SCF.get_j and get_k delegate to self.get_jk. GHF sends its spin blocks
# to RHF.get_jk and density fitting delegates only the unfitted terms.
_originals = {cls: cls.get_jk for cls in (scf.hf.SCF, scf.hf.RHF, scf.uhf.UHF)}


def enable():
    """Accelerate direct J, K and combined J/K builds."""
    scf.hf.SCF.init_direct_scf = _init_direct_scf
    for cls, original in _originals.items():
        cls.get_jk = _patch_get_jk(original)


def disable():
    """Restore the original PySCF methods."""
    scf.hf.SCF.init_direct_scf = _original_init_direct_scf
    for cls, original in _originals.items():
        cls.get_jk = original
