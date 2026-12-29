import ctypes
import numpy as np
from scipy.sparse import csr_matrix
from pyscf.gto import ANG_OF, NCTR_OF, NPRIM_OF, PTR_EXP, PTR_COEFF

from pyscf_boost.scf.vhf import _build_j_cache, _check_rsh_factors, _lib

_lib.jk_grad_bounds.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_void_p]
_lib.jk_grad_bounds.restype = None

_lib.jk_build_grad_j.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
]
_lib.jk_build_grad_j.restype = None

_lib.jk_build_grad_k.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_double,
    ctypes.c_double, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double,
]
_lib.jk_build_grad_k.restype = None


def _build_grad_data(vhfopt):
    """Prepare primitive shells, a Cartesian density transform and Schwarz bounds.

    The native kernels read the density as C @ dm @ C.T, with C returned
    as `c`. Each primitive starts at `loc[ip]` and spans the Cartesian
    functions of its shell. Starts can repeat for segmented contractions,
    so only `loc[-1]` gives the full matrix dimension.
    """
    mol = vhfopt.mol
    if vhfopt._j_cache is None:
        vhfopt._j_cache = _build_j_cache(mol)
    bas, env, cart_loc, _, c2s, _ = vhfopt._j_cache
    counts = bas[:, NPRIM_OF]
    pb = np.repeat(bas, counts, axis=0)
    n = len(pb)
    pb[:, PTR_EXP] += np.arange(n) - np.repeat(counts.cumsum() - counts, counts)
    pb[:, PTR_COEFF] = len(env) + np.arange(n)
    pb[:, NCTR_OF] = pb[:, NPRIM_OF] = 1

    scale = np.empty(n)
    loc = np.empty(n+1, dtype=np.int32)
    rows, cols, values = [], [], []
    prim = row = 0
    # Converting once to Python integers avoids repeated NumPy scalar
    # indexing and arithmetic in the per-shell loop.
    for shell, col in zip(bas.tolist(), cart_loc.tolist()):
        nprim, nctr = shell[NPRIM_OF], shell[NCTR_OF]
        l = shell[ANG_OF]
        nf = (l+1)*(l+2)//2
        start = shell[PTR_COEFF]
        coeff = env[start:start+nprim*nctr].reshape(nctr, nprim)
        if nctr == 1:
            # Put the signed coefficient in the integral so all primitives
            # in this shell can use the same density block.
            scale[prim:prim+nprim] = coeff[0]
            loc[prim:prim+nprim] = row
            rows.extend(range(row, row+nf))
            cols.extend(range(col, col+nf))
            values.extend([1.] * nf)
            row += nf
        else:
            # A primitive shared by several contractions needs its own density
            # block. Move the largest coefficient magnitude into the integral
            # so the same scale also enters the primitive Schwarz bounds.
            factors = np.abs(coeff).max(axis=0)
            scale[prim:prim+nprim] = factors
            for ip, weights in enumerate((coeff / factors).T):
                loc[prim+ip] = row
                for ic, weight in enumerate(weights):
                    rows.extend(range(row, row+nf))
                    cols.extend(range(col+ic*nf, col+(ic+1)*nf))
                    values.extend([weight] * nf)
                row += nf
        prim += nprim
    loc[n] = row
    env = np.r_[env, scale]
    c = csr_matrix((values, (rows, cols)), shape=(row, cart_loc[-1]))
    if c2s is not None:
        c = c @ c2s
    q = np.empty(n*(n+1) + 1)
    _lib.jk_grad_bounds(q.ctypes, pb.ctypes, n, env.ctypes)
    return pb, env, loc, c, q


def _jk_energy_per_atom(vhfopt, dm, j_factor=1., k_factor=1.,
                        omega=None, lr_factor=None, sr_factor=None,
                        verbose=None):
    """Differentiate j_factor * E_J - k_factor * E_K at fixed AO density.

    Supply a real symmetric total density or an alpha/beta pair in the
    molecule's AO order. A single density implies equal spin populations.
    J uses the total density and the full Coulomb operator. The range and
    exchange factors follow pyscf_boost.scf.vhf.get_jk and scale K only.

    Return the two-electron integral contribution in Hartree/Bohr, with
    one (x, y, z) row per atom in molecule order.
    """
    mol = vhfopt.mol
    dms = np.ascontiguousarray(dm, dtype=np.float64)
    assert dms.ndim in (2, 3)

    dms = dms.reshape(-1, mol.nao, mol.nao)
    assert len(dms) in (1, 2)
    unrestricted = len(dms) == 2
    if not unrestricted:
        # Two equal spin blocks contribute 2 * (D/2) * (D/2) to exchange.
        k_factor *= .5
    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

    tol = vhfopt.direct_scf_tol
    bas, env, loc, coeff, q = _build_grad_data(vhfopt)
    dms = np.stack([coeff @ (coeff @ d).T for d in dms])
    grad = np.zeros((mol.natm, 3))

    if j_factor != 0:
        dm_sf = dms[0]
        if unrestricted:
            dm_sf = dms[0] + dms[1]
        _lib.jk_build_grad_j(grad.ctypes, dm_sf.ctypes, j_factor, loc.ctypes, mol.natm,
                             bas.ctypes, len(bas), env.ctypes, q.ctypes, tol)
        del dm_sf

    def build_k(omega, factor, ratio=0.):
        exchange_factor = k_factor * factor
        if exchange_factor == 0:
            return
        # Mixed exchange factors out the short-range coefficient. Allow
        # for a larger long-range coefficient in the screening threshold.
        _lib.jk_build_grad_k(grad.ctypes, dms.ctypes, len(dms), exchange_factor, omega, ratio,
                             loc.ctypes, mol.natm, bas.ctypes, len(bas), env.ctypes, q.ctypes,
                             tol / max(1., abs(ratio)))

    factor = lr_factor if omega >= 0 else sr_factor
    ratio = lr_factor / sr_factor if omega < 0 else 0.
    if ratio != 0 and not 0.2 <= ratio <= 7:
        # Outside the mixed Rys table, combine full and long-range exchange.
        build_k(0., sr_factor)
        build_k(-omega, lr_factor - sr_factor)
    else:
        build_k(omega, factor, ratio)
    return grad
