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

### CPU instruction set

Importing `pyscf_boost` selects the best supported ISA in `libcommon_boost`.
J/K and DFT share this setting. Import raises `RuntimeError` on an unsupported CPU.
PySCF patching remains opt-in. Use the process-wide setter
between calculations, before starting worker threads.

```python
from pyscf_boost import get_isa, set_isa

print(get_isa())       # 'avx512' or 'avx2'
set_isa('avx2')        # Force AVX2 on a supported CPU
set_isa('auto')        # Immediately restore the best supported ISA
```

`set_isa('avx512')` requires AVX-512F, DQ, VL and BW. An unavailable or invalid
selection raises `ValueError` and leaves the current ISA unchanged.
`pyscf_boost.misc.host_isa()` reports the host capability regardless of overrides.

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
