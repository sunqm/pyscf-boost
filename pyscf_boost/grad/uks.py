"""Unrestricted Kohn-Sham XC energy derivatives."""

from pyscf.grad import uks

from . import rks


class Gradients(uks.Gradients):
    """Unrestricted Kohn-Sham nuclear gradients."""

    get_veff = NotImplemented
    energy_ee = rks.Gradients.energy_ee
    grad_elec = rks.Gradients.grad_elec
