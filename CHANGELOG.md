# Changelog

All notable changes to this project will be documented in this file.

## [0.3.0]

### Added
- Short-, long- and mixed-range exchange in `get_k` and `get_jk`. Direct RKS and UKS calculations combine both exchange contributions in one build.
- Native VV10 nonlocal correlation for RKS and UKS. Experimental coarse-graining of weak interactions is enabled by default. Set `mf._numint.vv10_coarse_graining = False` to disable it.
- Optimized kernels for CAM-B3LYP, ωB97X, ωB97X-D and the semilocal parts of ωB97X-V and ωB97M-V.

### Changed
- Direct Coulomb and exchange builds, density evaluation and XC matrix integration now select single or double precision according to estimated rounding error.
- Boys and Rys tables are generated on demand and cached for reuse.
- Incremental XC matrix updates follow the direct SCF update in `get_veff`. Standalone `nr_rks` and `nr_uks` calls rebuild the matrix unless passed `incremental_xc=True`.

## [0.2.0]

### Added
- Direct Coulomb builds with `get_j` and combined Coulomb and exchange builds with `get_jk`. PySCF patching now accelerates `SCF.get_j` and `SCF.get_jk` alongside `SCF.get_k`.
- Native molecular DFT grids and numerical integration for RKS and UKS, with optimized PBE, PBE0, B3LYP and r²SCAN kernels.
- Incremental updates to the exchange-correlation matrix across SCF iterations while recomputing the full density.

## [0.1.0]

### Added
- Direct full-Coulomb Hartree–Fock exchange (`pyscf_boost.scf.vhf.get_k` / `get_jk`) supporting spherical and Cartesian GTOs ($0 \le l \le 6$), segmented and general contractions, multi-DM batches, and complex densities.
- Portable dual-ISA (`AVX2+FMA3` and `AVX-512`) C++17 kernels with runtime CPUID dispatch and process-wide ISA selection (`pyscf_boost.set_isa` and `pyscf_boost.get_isa`).
- Opt-in global PySCF patching via `import pyscf_boost.patch_pyscf` (with `enable()` / `disable()`), accelerating supported `SCF.get_k` calls with automatic fallback.
- `scikit-build-core` packaging (`pyproject.toml`) and GitHub Actions CI and wheel release workflows.
