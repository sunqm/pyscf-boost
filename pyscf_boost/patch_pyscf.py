"""Global PySCF monkey-patch entry point.

Importing this module automatically enables all supported pyscf_boost
optimizations in the current process. Call ``disable()`` to revert them.
"""

from .scf import _patch as _scf_patch
from .dft import _patch as _dft_patch
from .grad import _patch as _grad_patch

_PATCHES = (
    _scf_patch,
    _dft_patch,
    _grad_patch,
)


def enable():
    """Enable all PySCF optimizations provided by pyscf_boost."""
    for mod in _PATCHES:
        mod.enable()


def disable():
    """Revert all PySCF monkey-patches applied by pyscf_boost."""
    for mod in reversed(_PATCHES):
        mod.disable()


enable()
