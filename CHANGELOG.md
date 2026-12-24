# Changelog

All notable changes to this project will be documented in this file.

## [0.2.0]

### Added
- Direct Coulomb builds with `get_j` and combined Coulomb and exchange builds with `get_jk`. PySCF patching now accelerates `SCF.get_j` and `SCF.get_jk` alongside `SCF.get_k`.
- Native molecular DFT grids and numerical integration for RKS and UKS, with optimized PBE, PBE0, B3LYP and r²SCAN kernels.
- Incremental updates to the exchange-correlation matrix across SCF iterations while recomputing the full density.

### Changed
- J/K and DFT share one process-wide ISA setting. Importing `pyscf_boost` selects the best supported ISA automatically.
- Improved screening and parallel execution for direct J/K builds.

### Direct API changes
- `pyscf_boost.scf.vhf.get_jk` now computes both J and K by default. For exchange alone, use `get_k` or pass `with_j=False`.
- `get_k` now defaults to statistical screening. Pass `screening='certified'` to retain the previous default.
- Use `VHFOpt(mol)` in place of `DirectJKOpt` or `build_vhfopt`. Recreate it after geometry or basis changes. The `regime_override` and `return_stats` arguments have been removed.

## [0.1.0]

### Added
- Direct full-Coulomb Hartree–Fock exchange (`pyscf_boost.scf.vhf.get_k` / `get_jk`) supporting spherical and Cartesian GTOs ($0 \le l \le 6$), segmented and general contractions, multi-DM batches, and complex densities.
- Portable dual-ISA (`AVX2+FMA3` and `AVX-512`) C++17 kernels with runtime CPUID dispatch and process-wide ISA selection (`pyscf_boost.set_isa` and `pyscf_boost.get_isa`).
- Opt-in global PySCF patching via `import pyscf_boost.patch_pyscf` (with `enable()` / `disable()`), accelerating supported `SCF.get_k` calls with automatic fallback.
- `scikit-build-core` packaging (`pyproject.toml`) and GitHub Actions CI and wheel release workflows.
