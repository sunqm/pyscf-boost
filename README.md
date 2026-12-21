# pyscf-boost

A performance plugin for [PySCF](https://pyscf.org/) that accelerates computationally intensive routines.

## Requirements

- Python >= 3.9
- `numpy`, `pyscf`
- x86-64 CPU with `AVX2` and `FMA3`. AVX-512 is selected automatically when available.
- Building from source requires a C++17 compiler with OpenMP support and CMake >= 3.15

## Installation

```bash
pip install pyscf-boost
```

To build from source:

```bash
pip install .
```

## Usage

### Automatic PySCF patching

Import `pyscf_boost.patch_pyscf` to automatically enable all supported PySCF accelerations across your script:

```python
import pyscf_boost.patch_pyscf
from pyscf import gto, scf

mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11', basis='cc-pvtz', unit='B')
mf = scf.RHF(mol)
mf.max_memory = 0  # direct SCF
mf.kernel()
```

You can revert patches at any time via `pyscf_boost.patch_pyscf.disable()`.

### Direct API

```python
from pyscf_boost.scf.vhf import get_k

vk = get_k(mol, dm, hermi=1)
```
