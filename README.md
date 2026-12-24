# pyscf-boost

A performance plugin for [PySCF](https://pyscf.org/) that accelerates direct Coulomb and exchange builds, molecular DFT grid generation, and RKS and UKS numerical integration on CPUs.

## Requirements

- Python >= 3.9
- `numpy`, `pyscf`
- x86-64 CPU with AVX2, FMA3, BMI and BMI2. AVX-512 is selected automatically when AVX-512F, DQ, VL, BW and CD are available.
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

Import `pyscf_boost.patch_pyscf` at startup, before creating calculation objects.

```python
import pyscf_boost.patch_pyscf
from pyscf import gto, scf

mol = gto.M(atom='O 0 0 0; H 0 -1.43 1.11; H 0 1.43 1.11', basis='cc-pvtz', unit='B')
mf = scf.RHF(mol)
mf.max_memory = 0  # direct SCF
mf.kernel()
```

The patch also enables native molecular DFT grids and numerical integration for
RKS and UKS with real, Hermitian float64 densities. The native integrator
supports LDA, GGA and meta-GGA energy and potential calculations. It does
not implement response kernels or nonlocal correlation.

Call `pyscf_boost.patch_pyscf.disable()` between calculations to restore PySCF.

### Direct API

```python
from pyscf_boost.scf.vhf import get_jk

dm = mf.make_rdm1()
vj, vk = get_jk(mol, dm)
```

Use `get_j(mol, dm)` or `get_k(mol, dm)` when only one matrix is needed.
See the [changelog](CHANGELOG.md) for direct API changes in 0.2.0.
