import ctypes
import numpy as np
from scipy.sparse import csr_matrix
from pyscf import lib
from pyscf.gto import ANG_OF, ATOM_OF, NCTR_OF, PTR_COORD, cart2sph

from pyscf_boost.misc import load_library

__all__ = [
    'get_jk',
    'get_j',
    'get_k',
]

_lib = load_library('libvhf_boost')


_lib.jk_create_j_cache.argtypes = []
_lib.jk_create_j_cache.restype = ctypes.c_void_p
_lib.jk_destroy_j_cache.argtypes = [ctypes.c_void_p]
_lib.jk_destroy_j_cache.restype = None

_lib.jk_create_k_cache.argtypes = [
    ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int,
]
_lib.jk_create_k_cache.restype = ctypes.c_void_p
_lib.jk_destroy_k_cache.argtypes = [ctypes.c_void_p]
_lib.jk_destroy_k_cache.restype = None

_lib.jk_build_k.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int,
    ctypes.c_double, ctypes.c_double,
]
_lib.jk_build_k.restype = None

_lib.jk_build_j.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_double, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ctypes.c_void_p,
]
_lib.jk_build_j.restype = ctypes.c_int


class VHFOpt:
    """Cache J/K precomputations for one geometry and AO representation.

    J and K initialize independently on first use. J owns the basis
    transforms and screening bounds. K owns exchange screening and integral
    tables. Rebuild after geometry or basis changes.
    """

    def __init__(self, mol, direct_scf_tol=1e-13):
        assert mol._bas[:, ANG_OF].max(initial=0) <= 6
        self.direct_scf_tol = float(direct_scf_tol)
        self.mol = mol
        self._j_cache = None
        self._k_cache = None

    def __del__(self):
        if _lib is None:
            return
        if self._j_cache is not None:
            _lib.jk_destroy_j_cache(self._j_cache[-1])
        if self._k_cache is not None:
            _lib.jk_destroy_k_cache(self._k_cache)


def _build_j_cache(mol):
    bas = np.array(mol._bas, dtype=np.int32, order='C', copy=True)
    # The native J loop indexes coordinates directly from each shell.
    # Repurpose the spare basis slot only in this private copy.
    bas[:, 7] = mol._atm[bas[:, ATOM_OF], PTR_COORD]
    # Subtract a common origin before forming Gaussian product centers.
    # Otherwise large absolute coordinates lose accuracy in the E shifts.
    env = np.array(mol._env, dtype=np.float64, order='C', copy=True)
    xyz = mol._atm[:, PTR_COORD, None] + np.arange(3)
    env[xyz] -= env[xyz[0]]

    ls = mol._bas[:, ANG_OF]
    lmax = ls.max(initial=0)
    cart_loc = mol.ao_loc_nr(cart=True)
    c2s_norm = np.ones(lmax+1)
    c2s = None
    if not mol.cart and lmax >= 2:
        # Assemble only the nonzero entries of equal-order shell blocks.
        orders = np.repeat(ls, bas[:, NCTR_OF])
        nc = (orders+1)*(orders+2)//2
        ns = 2*orders+1
        cart0 = nc.cumsum() - nc
        sph0 = ns.cumsum() - ns
        rows, cols, values = [], [], []
        for l in range(lmax + 1):
            c = cart2sph(l, normalized='sp')
            # Each spherical AO is one column of C. Its absolute column
            # sum bounds amplification of a Cartesian component error.
            c2s_norm[l] = np.abs(c).sum(axis=0).max()
            i, j = np.nonzero(c)
            mask = orders == l
            ix = cart0[mask, None] + i
            rows.append(ix.ravel())
            cols.append((sph0[mask, None] + j).ravel())
            values.append(np.broadcast_to(c[i, j], ix.shape).ravel())
        c2s = csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(cart_loc[-1], mol.nao))
    # The first native J build populates the screening bounds.
    pair_bounds = _lib.jk_create_j_cache()
    return bas, env, cart_loc, c2s_norm, c2s, pair_bounds


def _build_k_cache(mol):
    return _lib.jk_create_k_cache(
        mol.natm, mol._atm.ctypes, mol.nbas, mol._bas.ctypes,
        mol._env.ctypes, mol.cart)


def _restore_dm_shape(values, dm, out):
    if not np.iscomplexobj(dm):
        return values.reshape(dm.shape)

    half = len(values) // 2
    out = np.ndarray(dm.shape, dtype=np.complex128, buffer=out)
    out.real = values[:half].reshape(dm.shape)
    out.imag = values[half:].reshape(dm.shape)
    return out


def get_j(mol, dm, hermi=1, vhfopt=None, omega=None, *, direct_scf_tol=None, out=None):
    """Return the Coulomb matrix with the density and tolerance conventions of get_jk."""
    dm = np.asarray(dm, order='C')
    if dm.size == 0 or hermi == 2:
        out = np.ndarray(dm.shape, dtype=dm.dtype, buffer=out)
        out.fill(0)
        return out

    if vhfopt is None:
        vhfopt = VHFOpt(mol)
    if direct_scf_tol is None:
        direct_scf_tol = vhfopt.direct_scf_tol
    tol = 10.0 * direct_scf_tol

    nao = dm.shape[-1]
    dms = dm.reshape(-1, nao, nao)
    is_complex = np.iscomplexobj(dm)
    if is_complex:
        # For Hermitian densities the antisymmetric imaginary part cancels.
        if hermi == 1:
            dms = np.asarray(dms.real, order='C', dtype=np.float64)
        else:
            dms = np.vstack((dms.real, dms.imag), dtype=np.float64)
        vj = np.empty_like(dms)
    else:
        dms = np.asarray(dms, dtype=np.float64)
        vj = np.ndarray(dms.shape, dtype=dms.dtype, buffer=out)

    if vhfopt._j_cache is None:
        vhfopt._j_cache = _build_j_cache(mol)
    bas, env, cart_loc, c2s_norm, c2s, pair_bounds = vhfopt._j_cache

    for density, result in zip(dms, vj):
        # Swapping the density indices leaves (ij|kl) unchanged. Project
        # with an ordinary transpose, including for the imaginary batch.
        lib.transpose_sum(density, out=result)
        result *= .5
        # Symmetry lets both sparse products act from the left, keeping
        # the Cartesian density C-contiguous without a separate copy.
        cart_dm = result if c2s is None else c2s @ (c2s @ result).T
        j = np.zeros_like(cart_dm)
        rc = _lib.jk_build_j(
            j.ctypes, cart_dm.ctypes,
            cart_loc.ctypes, c2s_norm.ctypes, tol,
            bas.ctypes, len(bas), env.ctypes, pair_bounds)
        del cart_dm  # Release the Cartesian density before transforming the potential.
        if rc == -2:
            raise OverflowError('MD J primitive pair count exceeds the 32-bit index range')
        if rc:
            raise MemoryError('MD J workspace allocation failed')
        if c2s is not None:
            j = c2s.T @ j @ c2s
        # Native J visits one triangle of shell pairs on each side and
        # halves diagonal shell blocks. Transposition restores the output
        # triangle and the factor of two restores the density triangle.
        lib.transpose_sum(j, out=result)
        result *= 2.

    if is_complex and hermi == 1:
        if out is None:
            out = np.empty(dm.shape, dtype=np.complex128)
        out[:] = vj.reshape(dm.shape)
        return out
    return _restore_dm_shape(vj, dm, out)


def _check_rsh_factors(mol, omega, lr_factor, sr_factor):
    """Normalize omega to zero for full exchange, positive for LR, negative for SR or mixed."""
    if omega is None:
        omega = mol.omega
    if lr_factor is None and sr_factor is None:
        lr_factor = float(omega >= 0)
        sr_factor = float(omega <= 0)
    elif lr_factor is None:
        lr_factor = sr_factor if omega == 0 else 0.
    elif sr_factor is None:
        sr_factor = lr_factor if omega == 0 else 0.
    elif omega == 0 and lr_factor != sr_factor:
        raise ValueError('Unequal exchange factors require nonzero omega')

    if lr_factor == sr_factor:
        omega = 0.
    elif sr_factor != 0:
        omega = -abs(omega)
    else:
        omega = abs(omega)
    return omega, lr_factor, sr_factor


def get_k(mol, dm, hermi=1, vhfopt=None, omega=None, lr_factor=None, sr_factor=None, *,
          direct_scf_tol=None, out=None, screening='statistical'):
    """Return K with the operator, density and screening conventions of get_jk."""
    assert screening in ('certified', 'statistical')
    assert hermi in (0, 1, 2)
    dm = np.asarray(dm, order='C')
    if dm.size == 0:
        return np.empty_like(dm) if out is None else out

    if vhfopt is None:
        vhfopt = VHFOpt(mol)
    if direct_scf_tol is None:
        direct_scf_tol = vhfopt.direct_scf_tol
    tol = 10.0 * direct_scf_tol

    nao = dm.shape[-1]
    dms = dm.reshape(-1, nao, nao)
    is_complex = np.iscomplexobj(dm)
    if is_complex:
        dms = np.vstack((dms.real, dms.imag), dtype=np.float64)
        vk = np.empty_like(dms)
    else:
        dms = np.asarray(dms, dtype=np.float64)
        vk = np.ndarray(dms.shape, dtype=dms.dtype, buffer=out)

    if vhfopt._k_cache is None:
        vhfopt._k_cache = _build_k_cache(mol)

    statistical_screening = screening == 'statistical'
    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)
    factor = lr_factor if omega >= 0 else sr_factor
    ratio = lr_factor / sr_factor if omega < 0 else 0.
    fallback = ratio != 0 and not 0.2 <= ratio <= 7
    if fallback:
        # K = sr_factor * K_full + (lr_factor - sr_factor) * K_LR
        lr_omega = -omega
        omega = ratio = 0.
        scale = abs(sr_factor) + abs(lr_factor - sr_factor)
    else:
        scale = max(abs(lr_factor), abs(sr_factor))
    tol /= max(1., scale)

    def build(dm, result, symmetry):
        _lib.jk_build_k(vhfopt._k_cache, dm.ctypes, result.ctypes, len(dm), symmetry,
                        tol, statistical_screening, omega, ratio)
        if factor != 1:
            result *= factor
        if fallback:
            lr = np.empty_like(result)
            _lib.jk_build_k(vhfopt._k_cache, dm.ctypes, lr.ctypes, len(dm), symmetry,
                            tol, statistical_screening, lr_omega, 0.)
            lr *= lr_factor - sr_factor
            result += lr

    if is_complex:
        # For spherical f and higher shells, vectorized contraction pays for
        # a second traversal. Real and imaginary parts have opposite symmetry.
        half = len(dms) // 2
        if hermi == 0 or mol.cart or mol._bas[:, ANG_OF].max(initial=0) < 3:
            build(dms, vk, 0)
        elif hermi == 1:
            build(dms[:half], vk[:half], 1)
            build(dms[half:], vk[half:], 2)
        else:
            build(dms[:half], vk[:half], 2)
            build(dms[half:], vk[half:], 1)
    else:
        build(dms, vk, hermi)
    return _restore_dm_shape(vk, dm, out)


def get_jk(mol, dm, hermi=1, vhfopt=None, with_j=True, with_k=True,
           omega=None, lr_factor=None, sr_factor=None, *,
           direct_scf_tol=None, screening='certified', out=None):
    '''Compute direct full-range J and/or range-separated K matrices. Return (vj, vk) with the
    same shape as dm.

    dm : array_like, shape (..., nao, nao)
        Real or complex densities in the molecule's AO order.
    hermi : {0, 1, 2}
        General, Hermitian or anti-Hermitian density, respectively.
    vhfopt : VHFOpt, optional
        Reuse geometry data across calls.
    omega, lr_factor, sr_factor : float, optional
        K uses [lr_factor * erf(|omega| r) + sr_factor * erfc(|omega| r)] / r.
        Omega defaults to mol.omega. Without factors, positive omega selects
        LR, negative selects SR and zero selects full Coulomb. A single
        factor scales its component, or the full operator at zero omega.
    direct_scf_tol : float, optional
        Follows PySCF vhfopt.direct_scf_tol. The target maximum absolute error
        per matrix element is set to 10 * direct_scf_tol.
        Setting to zero disables screening.
    screening : {'certified', 'statistical'}
        'certified' for exchange densities whose off-diagonal elements have
        mostly the same sign. Neither mode guarantees a strict error bound.
    out : ndarray, optional
        Store K when requested, otherwise J. Use a C-contiguous float64
        or complex128 array matching the result and disjoint from dm.
    '''
    vj = vk = None
    if with_j:
        vj = get_j(mol, dm, hermi, vhfopt, direct_scf_tol=direct_scf_tol,
                   out=None if with_k else out)
    if with_k:
        vk = get_k(mol, dm, hermi, vhfopt, omega, lr_factor, sr_factor,
                   direct_scf_tol=direct_scf_tol, out=out, screening=screening)
    return vj, vk
