# pyscf-boost

A performance plugin for [PySCF](https://pyscf.org/) that accelerates computationally intensive routines.

## Requirements

- Python >= 3.9
- `numpy`, `pyscf`
- x86-64 CPU with `AVX2`, `FMA3`, and `BMI2`, `AVX-512`(used automatically when available)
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

Importing `pyscf_boost` by itself has no side effects. You can revert patches at any time via `pyscf_boost.patch_pyscf.disable()`.

### Direct API

```python
from pyscf_boost.scf.vhf import get_k

vk = get_k(mol, dm, hermi=1)
```

### Molecular DFT

The automatic patch accelerates original Becke partitioning, orders the default
grid along a Hilbert curve, and integrates real Hermitian ground-state RKS and
UKS densities for GGA and kinetic-energy-density meta-GGA functionals. It uses
PySCF's functional evaluator. Grid order changes, so compare grid values by
coordinate. Use single-threaded BLAS with OpenMP for the compact contractions.
See the [XC plan and measurements](docs/dft/xc_optimization_plan.md).
