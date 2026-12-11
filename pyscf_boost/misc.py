"""Shared runtime helpers (library loading and global ISA selection)."""

import ctypes
import os
import sys

_LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_lib')
_LIB_EXT = '.dylib' if sys.platform == 'darwin' else '.so'

# Global ISA override: None / 'auto' (default, CPUID auto-detect), 'avx2', or 'avx512'.
ISA = None

_ISA_NAME_TO_CODE = {
    None: 0,
    'auto': 0,
    'avx2': 1,
    'avx512': 2,
}
_ISA_CODE_TO_NAME = {
    0: 'none',
    1: 'avx2',
    2: 'avx512',
}

_HOST_ISA_CODE = None


def load_library(name):
    """Load a shared library from pyscf_boost/_lib/."""
    if not name.endswith(('.so', '.dylib')):
        name = name + _LIB_EXT
    path = os.path.join(_LIB_DIR, name)
    return ctypes.CDLL(path)


def host_isa_code():
    """Return host ISA capability code: 0 (none), 1 (avx2), or 2 (avx512)."""
    global _HOST_ISA_CODE
    if _HOST_ISA_CODE is None:
        lib = load_library('libvhf_boost')
        lib.jk_active_isa.argtypes = []
        lib.jk_active_isa.restype = ctypes.c_int
        _HOST_ISA_CODE = int(lib.jk_active_isa())
    return _HOST_ISA_CODE


def host_isa():
    """Return host ISA name ('avx512', 'avx2', or 'none')."""
    return _ISA_CODE_TO_NAME.get(host_isa_code(), 'unknown')


def active_isa_code():
    """Resolve effective ISA code from ``misc.ISA`` and host capability."""
    key = ISA.lower() if isinstance(ISA, str) else ISA
    if key not in _ISA_NAME_TO_CODE:
        raise ValueError(f"Unsupported ISA={ISA!r}; expected None, 'auto', 'avx2', or 'avx512'")
    req = _ISA_NAME_TO_CODE[key]
    host = host_isa_code()
    if req == 0:
        return host
    return req if host >= req else 0


def active_isa():
    """Return effective ISA name ('avx512', 'avx2', or 'none')."""
    return _ISA_CODE_TO_NAME.get(active_isa_code(), 'unknown')


def has_supported_isa():
    """Return True if the effective ISA is supported on this host."""
    return active_isa_code() > 0
