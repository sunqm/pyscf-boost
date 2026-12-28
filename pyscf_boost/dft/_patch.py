"""Install and restore the molecular DFT patches."""

from functools import wraps

import numpy as np
from pyscf import dft, lib
from pyscf.dft import gen_grid as gg, numint as ni, rks, rks_symm, uks, uks_symm
from pyscf.lib import logger

from ..scf._patch import _direct_jk
from .gen_grid import Grids
from .numint import NumInt

_OriginalGrids = gg.Grids
_OriginalNumInt = ni.NumInt


def _patch_get_veff(original, unrestricted):
    @wraps(original)
    def get_veff(ks, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        # Density fitting and other J/K backends own their exchange decomposition.
        if (type(ks).get_jk not in _direct_jk.values()):
            return original(ks, mol, dm, dm_last, vhf_last, hermi)

        t0 = logger.process_clock(), logger.perf_counter()
        assert hermi == 1
        if mol is None:
            mol = ks.mol
        if dm is None:
            dm = ks.make_rdm1()
        dm = np.asarray(dm, order='C')
        if unrestricted:
            assert dm.ndim == 3

        # Checking coords would unpack the native panels on every new grid.
        if ks.grids.weights is None:
            ks.initialize_grids(mol, dm)

        incremental = (ks.direct_scf and dm_last is not None and
                       getattr(vhf_last, 'vj', None) is not None)
        ni = ks._numint
        get_vxc = ni.nr_rks
        dm_sf = dm
        if unrestricted:
            get_vxc = ni.nr_uks
            dm_sf = dm[0] + dm[1]
        n, exc, vxc = get_vxc(mol, ks.grids, ks.xc, dm, incremental_xc=incremental)
        logger.debug(ks, 'nelec by numeric integration = %s', n)

        if ks.do_nlc():
            xc = ks.xc if ni.is_nlc(ks.xc) else ks.nlc
            n, enlc, vnlc = ni.nr_nlc_vxc(mol, ks.nlcgrids, xc, dm_sf)
            exc += enlc
            vxc += vnlc
            logger.debug(ks, 'nelec with nlc grids = %s', n)
        logger.timer(ks, 'vxc', *t0)

        # J always uses the full Coulomb operator and the spin sum.
        if incremental:
            delta = dm - dm_last
            delta_dm_sf = delta[0] + delta[1] if unrestricted else delta
            vj = ks.get_j(mol, delta_dm_sf, hermi)
            vj += vhf_last.vj
        else:
            delta = dm
            vj = ks.get_j(mol, dm_sf, hermi)
        vxc += vj
        ecoul = .5 * np.einsum('ij,ji', dm_sf, vj).real

        vk = None
        if ni.is_hybrid_xc(ks.xc):
            omega, lr, sr = ni.rsh_and_hybrid_coeff(ks.xc, spin=mol.spin)
            vk = ks.get_k(mol, delta, hermi, omega=omega,
                          lr_factor=lr if omega else sr, sr_factor=sr)
            if incremental:
                vk += vhf_last.vk
            factor = 1. if unrestricted else .5
            vxc -= factor * vk
            if unrestricted:
                exc -= .5 * factor * np.einsum('sij,sji', dm, vk).real
            else:
                exc -= .5 * factor * np.einsum('ij,ji', dm, vk).real
        return lib.tag_array(vxc, ecoul=ecoul, exc=exc, vj=vj, vk=vk)

    return get_veff


_rks = {obj: obj.get_veff for obj in (rks, rks.RKS, rks_symm.SymAdaptedRKS)}
_uks = {obj: obj.get_veff for obj in (uks, uks.UKS, uks_symm.SymAdaptedUKS,
                                      rks_symm.SymAdaptedROKS)}


def enable():
    ni.NumInt = NumInt
    dft.Grids = gg.Grids = Grids
    for obj, original in _rks.items():
        obj.get_veff = _patch_get_veff(original, False)
    for obj, original in _uks.items():
        obj.get_veff = _patch_get_veff(original, True)


def disable():
    ni.NumInt = _OriginalNumInt
    dft.Grids = gg.Grids = _OriginalGrids
    for obj, original in _rks.items():
        obj.get_veff = original
    for obj, original in _uks.items():
        obj.get_veff = original
