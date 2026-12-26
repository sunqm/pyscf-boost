import ctypes

import numpy as np
from pyscf.gto import moleintor

from pyscf_boost.scf.vhf import _check_rsh_factors, _lib

_contract = _lib.jk_energy_per_atom
_contract.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
]
_contract.restype = None


def _jk_energy_per_atom(vhfopt, dm, j_factor=1., k_factor=1.,
                        omega=None, lr_factor=None, sr_factor=None,
                        verbose=None):
    """Return the (natm, 3) gradient of j_factor * E_J - k_factor * E_K.

    Supply a real symmetric total density or an alpha/beta pair. Range
    separation applies to exchange as in pyscf_boost.scf.vhf.get_jk.
    """
    mol = vhfopt.mol
    dms = np.ascontiguousarray(dm, dtype=np.float64).reshape(-1, mol.nao, mol.nao)
    assert len(dms) in (1, 2)
    if len(dms) == 1:
        k_factor *= .5
    omega, lr, sr = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

    grad = np.zeros((mol.natm, 3))
    loc = mol.ao_loc_nr()
    intor = mol._add_suffix('int2e_ip1')
    fn = getattr(moleintor.libcgto, intor)

    def accumulate(w, jf, kf):
        if jf == 0 and kf == 0:
            return
        with mol.with_range_coulomb(w):
            opt = moleintor.make_cintopt(mol._atm, mol._bas, mol._env, intor)
            _contract(grad.ctypes.data, dms.ctypes.data, len(dms), jf, kf,
                      loc.ctypes.data, mol._atm.ctypes.data, mol.natm,
                      mol._bas.ctypes.data, mol.nbas, mol._env.ctypes.data, fn, opt)

    if omega == 0:
        accumulate(0, j_factor, k_factor * lr)
    else:
        accumulate(0, j_factor, 0)
        accumulate(abs(omega), 0, k_factor * lr)
        accumulate(-abs(omega), 0, k_factor * sr)
    return grad
