# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0]

### Added
- Direct full-Coulomb Hartree–Fock exchange (`pyscf_boost.scf.vhf.get_k` / `get_jk`) supporting spherical and Cartesian GTOs ($0 \le l \le 6$), segmented and general contractions, multi-DM batches, and complex densities.
- Portable dual-ISA (`AVX2+FMA3` and `AVX-512`) C++17 kernels with runtime CPUID dispatch and process-wide ISA selection (`pyscf_boost.set_isa` and `pyscf_boost.get_isa`).
- Opt-in global PySCF patching via `import pyscf_boost.patch_pyscf` (with `enable()` / `disable()`), accelerating supported `SCF.get_k` calls with automatic fallback.
- `scikit-build-core` packaging (`pyproject.toml`) and GitHub Actions CI and wheel release workflows.
