"""Install and restore molecular SCF gradient classes."""

from pyscf import dft, grad, lib, scf

from . import rhf, rks, uhf, uks

_classes = (
    (grad.rhf, rhf.Gradients, (scf.hf.RHF,)),
    (grad.uhf, uhf.Gradients, (scf.uhf.UHF,)),
    (grad.rks, rks.Gradients, (dft.rks.RKS, dft.rks_symm.RKS)),
    (grad.uks, uks.Gradients, (dft.uks.UKS, dft.uks_symm.UKS)),
)
_originals = {mod: mod.Gradients for mod, _, _ in _classes}
_methods = {cls: cls.Gradients for _, _, classes in _classes for cls in classes}


def enable():
    for mod, replacement, classes in _classes:
        mod.Gradients = mod.Grad = replacement
        setattr(grad, classes[0].__name__, replacement)
        for cls in classes:
            cls.Gradients = lib.class_as_method(replacement)


def disable():
    for mod, _, classes in _classes:
        mod.Gradients = mod.Grad = _originals[mod]
        setattr(grad, classes[0].__name__, _originals[mod])
        for cls in classes:
            cls.Gradients = _methods[cls]
