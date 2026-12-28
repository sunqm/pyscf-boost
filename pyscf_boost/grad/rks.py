"""Restricted Kohn-Sham XC energy derivatives."""

import numpy as np
from pyscf.grad import rks

from pyscf_boost.dft._patch import _OriginalNumInt


def get_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                          max_memory=2000, verbose=None):
    """Return (dExc/dR, 0) for a single real symmetric RKS density matrix.

    The (natm, 3) derivative includes grid weights, grid motion and both
    AO factors at fixed density matrix, matching GPU4PySCF's convention.
    """
    assert dms.ndim == 2 and hermi == 1
    # The boosted NumInt does not implement PySCF's AO and density evaluators.
    ref = _OriginalNumInt()
    ref.omega = ni.omega
    ref.cutoff = ni.cutoff
    if ref._xc_type(xc_code) not in ('LDA', 'GGA', 'MGGA'):
        raise NotImplementedError(f'Unsupported XC functional {xc_code}')
    grad, vmat = rks.get_vxc_full_response(
        ref, mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        grad[ia] += 2 * np.einsum('xij,ji->x', vmat[:, p0:p1], dms[:, p0:p1])
    return grad, 0
