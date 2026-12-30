from pyscf.grad import uhf

from . import rhf


class Gradients(uhf.Gradients):
    """Unrestricted Hartree-Fock nuclear gradients."""

    energy_ee = rhf.Gradients.energy_ee
    grad_elec = rhf.Gradients.grad_elec
