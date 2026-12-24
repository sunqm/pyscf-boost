import subprocess
import sys

import pytest

from pyscf_boost import get_isa, misc, set_isa


@pytest.fixture(params=['avx2', 'avx512'])
def isa(request):
    if request.param == 'avx512' and misc.host_isa() != 'avx512':
        pytest.skip(request.param)
    previous = get_isa()
    set_isa(request.param)
    try:
        yield request.param
    finally:
        set_isa(previous)


def test_isa_at_import():
    # Query the native libraries before importing the SCF or DFT wrappers.
    subprocess.run([sys.executable, '-c', """
from pyscf_boost import get_isa, misc
assert get_isa() == misc.host_isa() in ('avx2', 'avx512')
lib = misc.load_library('libcommon_boost')
assert lib.boost_get_isa() == lib.boost_host_isa()
"""], check=True)


def test_unsupported_cpu_at_import():
    result = subprocess.run([sys.executable, '-c', """
from unittest.mock import patch
with patch('ctypes.CDLL') as library:
    library.return_value.boost_set_isa.return_value = 0
    import pyscf_boost
"""], capture_output=True, text=True)
    assert result.returncode != 0
    assert 'RuntimeError: pyscf_boost requires' in result.stderr


def test_isa_selection():
    previous = get_isa()
    vhf = misc.load_library('libvhf_boost')
    dft = misc.load_library('libdft_boost')
    try:
        for name, code in [('avx2', 1), ('avx512', 2), ('auto', misc.host_isa_code())]:
            if code > misc.host_isa_code():
                before = get_isa()
                with pytest.raises(ValueError):
                    set_isa(name)
                assert get_isa() == before
                continue
            set_isa(name)
            assert get_isa() == (misc.host_isa() if name == 'auto' else name)
            assert vhf.boost_get_isa() == dft.boost_get_isa() == code
        with pytest.raises(ValueError):
            set_isa('invalid')
        assert get_isa() == misc.host_isa()
    finally:
        set_isa(previous)
