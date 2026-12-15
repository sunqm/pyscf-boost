"""Shared library loading and process-wide ISA selection."""

import ctypes
from functools import cache
import os
import sys

_LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_lib')
_LIB_EXT = '.dylib' if sys.platform == 'darwin' else '.so'
_ISA_NAMES = ('auto', 'avx2', 'avx512')


@cache
def load_library(name):
    """Load a shared library from pyscf_boost/_lib/."""
    if not name.endswith(('.so', '.dylib')):
        name = name + _LIB_EXT
    return ctypes.CDLL(os.path.join(_LIB_DIR, name))


_common = load_library('libcommon_boost')
_common.boost_host_isa.argtypes = []
_common.boost_get_isa.argtypes = []
_common.boost_set_isa.argtypes = [ctypes.c_int]


def host_isa_code():
    """Return the best ISA supported by the CPU, independent of overrides."""
    return _common.boost_host_isa()


def host_isa():
    """Return 'avx512' or 'avx2' for this CPU."""
    return _ISA_NAMES[host_isa_code()]


def active_isa_code():
    """Return the selected native ISA code (1 AVX2, 2 AVX-512)."""
    return _common.boost_get_isa()


def get_isa():
    """Return the concrete ISA currently selected for J/K and DFT."""
    return _ISA_NAMES[active_isa_code()]


active_isa = get_isa


def set_isa(isa):
    """Select 'avx2', 'avx512' or 'auto' between calculations.

    'auto' immediately selects the best ISA supported by the host.
    Unsupported requests leave the previous selection unchanged.
    """
    key = isa.lower() if isinstance(isa, str) else isa
    if key not in _ISA_NAMES:
        raise ValueError(f"Unknown ISA {isa!r}. Expected 'auto', 'avx2' or 'avx512'.")
    selected = _common.boost_set_isa(_ISA_NAMES.index(key))
    if selected == 0:
        raise RuntimeError('pyscf_boost requires a CPU with AVX2, FMA3, BMI and BMI2')
    if selected < 0:
        raise ValueError(f'ISA {isa!r} is unsupported on this CPU')


set_isa('auto')
