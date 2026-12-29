"""Unrestricted Kohn-Sham XC energy derivatives."""

from .rks import _exc_full_response


def get_exc_full_response(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
                          max_memory=2000, verbose=None):
    """Return (dExc/dR, 0) for a C-contiguous FP64 alpha/beta density pair.

    The (natm, 3) derivative includes both spin channels, grid motion
    and the response of the partition weights at fixed density matrices.
    """
    assert dms.ndim == 3 and dms.shape[0] == 2
    return _exc_full_response(ni, mol, grids, xc_code, dms, hermi, nspin=2)
