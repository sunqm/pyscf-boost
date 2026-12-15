"""Performance plugin for PySCF.

Usage
-----
Enable all supported PySCF accelerations automatically::

    import pyscf_boost.patch_pyscf
"""

from .misc import get_isa, set_isa

__version__ = '0.1.0'
