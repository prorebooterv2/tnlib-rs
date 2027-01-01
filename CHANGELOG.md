# Changelog

All notable changes to this project are documented here, following
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow
[SemVer](https://semver.org/) once releases begin.

## [Unreleased]

### Changed
- The license is Apache-2.0 only. It was "MIT OR Apache-2.0", but parts are ported from
  tenax, which is under Apache-2.0. `NOTICE` names them.
- **CTMRG results change with the default projectors.** `ProjectorMethod::Svd`
  now takes them from the network of 2 × 2 sites around the bond, as tenax's
  default recipe does, so the environment's bonds grow up to `CtmConfig::chi`.
  Before, they never grew beyond the dimension of the site's legs, D² for an
  iPEPS, however large `chi` was. The 2D Heisenberg model with `chi` = 16 now has
  −0.659334299586 per site at D = 2 (−0.659334290994 before) and −0.663196322848
  at D = 3 (−0.663195778807 before). The error of the Ising magnetization at
  β = 0.5 falls from 2e-4 to rounding. Sites without the lattice's symmetry
  converge far more often. Large `chi` now costs time and memory.
  To get the old results, set `projector: ProjectorMethod::SvdCorners`. The Python
  bindings don't offer it yet.
- `CtmEnv::converge` doesn't stop while a bond still grows, and compares each
  corner's singular values with its own.
- `eigh` returns an error for a NaN or an infinity in the triangle that it
  reads. Before, it gave NaNs or an error, depending on the size.
- `LabeledTensor::relabel` renames all pairs at once, so `[("i", "j"), ("j", "i")]`
  exchanges two labels, where it changed nothing before. A chain such as
  `[("i", "k"), ("k", "l")]` names a label that the tensor doesn't have, and is now
  an error. Write `[("i", "l")]` instead.

### Fixed
- `eigh` above 128 by 128 lost digits when the entries were far from 1, with a
  relative error of up to 0.27. `svd` gave wrong singular values for entries
  near 1e-210 and below (1e-22 in single precision) and failed to converge for
  entries near 1e160 and above (1e19), `eig` gave NaNs or didn't return near the limits of single
  precision, and `qr` lost digits near 1e-38 in single precision. All four now
  scale such a matrix by a power of two first. Other matrices give the same bits
  as before. A result that is too large for the type is an error.
- Sizes that overflow no longer wrap around. `matmul`, `tensordot` and `einsum`
  return an error if the result is too large, where the product of shapes such
  as [2^32, 0] and [0, 2^32] crashed. `from_vec` and `reshape` no longer take a
  shape such as [2^32, 2^32] for empty, and `TensorIndex::new` refuses
  multiplicities whose sum overflows. `zeros`, `ones`, `full` and the random
  tensors panic. Empty tensors may still have large dimensions.
- `gmres` no longer ends with a residual of NaN when `restart` is above the
  dimension of the space that the operator can reach. This happened mostly in
  single precision, where it also stopped iDMRG with small bonds and an
  exponentially decaying interaction.
- `tensordot_sym` returns the error `InvalidAxes` for an axis that is out of range
  or repeated, as `tensordot` does. It used to leave such a pair out.
- `SymmetricTensor::from_dense` returns an error for a NaN outside the allowed
  sectors, which it used to drop.
- Block-sparse tensors refuse more input that has no right result: legs of
  different symmetries on one tensor, also from an outer product; a block for a
  charge that a leg doesn't have, or with charges at rank 0; `svd_sym` and
  `qr_sym` at rank 0, which panicked; and `transpose` with axes that aren't a
  permutation, if the tensor has no blocks. `todense` no longer panics for a
  sector with multiplicity 0.
- CTMRG: the move down no longer transposes the corner C4. For sites without
  the lattice's symmetry, runs often didn't converge or gave a wrong energy.
  The 2D Heisenberg model at D = 3 now has the same energy per site on both
  sublattices, instead of −0.66260 and −0.66329.
- CTMRG for complex sites: neither kind of projector conjugates the wrong
  corner any more. Results for real sites don't change.
- HOTRG for complex sites: the isometry for the down or right legs is now
  conjugated where it has to be. Results for real sites don't change.
- `energy_ctm` and `IpepsSu::ctm_energy` take the operator with the legs
  (o1, o2, i1, i2), as from `two_site_gate`. They used its transpose, which
  gave the wrong sign for operators like Sy. If you passed a transposed
  operator to get the right value, pass the operator itself now.
- `SymDmrg` accepts product states with any charge, and finds the lowest
  energy with that charge. It returned an error unless the charge was 0.
- `Idmrg::run` returns for a bulk tensor with one state per site. It ran
  forever.
- `Dmrg::refine_one_site` with an operator and a state of different lengths,
  and `detect_channels`, `two_site_gate`, `solve_left_env`, `solve_right_env`
  and `Idmrg::run` with a tensor of too low a rank, return an error instead of
  panicking.
- `double_layer` gives each leg its own dimension squared. It could wire legs
  of different dimensions wrongly without an error. `CtmEnv::converge` refuses
  such sites.

## [0.2.0] - 2026-09-11

The algorithm arc: every CPU tensor-network algorithm on the committed
roadmap through M19, each verified against an exact solution, a
cross-framework oracle, or both — now also exposed through the Python
bindings.

### Added
- Symmetric U(1) DMRG arm: charge-derived symmetric MPOs
  (`symmetrize_mpo`), sector-pinned `SymMps`, block-sparse 2-site driver —
  reproduces the tenax L=32 oracle energy to all digits, 2.3× faster than
  the dense arm and 5.5× faster than tenax (M13b).
- Time evolution: finite TEBD (sequential Trotter sweeps), iTEBD
  (Vidal form; critical TFIM e₀ = −4/π to 2×10⁻⁴), and 1-site TDVP
  (real/imaginary time via Krylov expm; quench ≡ exact dense evolution to
  ~10⁻¹⁵) (M14).
- iDMRG with GMRES fixed-point environments (triangular MPO channel
  solve): infinite Heisenberg e₀ vs 1/4 − ln 2 to 1.0×10⁻⁵ at χ=32 — 34×
  closer than the tenax reference at an equal sweep budget (M15).
- TRG and HOTRG for 2D classical models: free energy vs Onsager ≤ 1e-6 at
  three temperatures (best 3×10⁻¹⁰); the Levin–Nave plaquette wiring was
  re-derived from the lattice geometry after the reference implementation
  proved percent-level wrong, and HOTRG uses proper HOSVD projectors (M16).
- Directional CTMRG (forward): Fishman SVD cross-projectors + isometric
  eigh option, rdm2x1/rdm1x2 observables — observables match tenax to
  ~10⁻¹¹ on identical inputs; Yang's exact Ising magnetization to 7×10⁻¹⁰
  (M17).
- iPEPS simple update (checkerboard Vidal form, four independent bond
  spectra, Vidal-basis truncation) + CTM energy: 2D Heisenberg D=2 lands
  on the variPEPS reference −0.6593 (e = −0.659334), 4.5×10⁻⁴ below the
  tenax engine at identical (D, χ) (M18).
- Python bindings v1 for the whole algorithm layer (float64): AutoMpo/
  Mps/dmrg, idmrg, TRG/HOTRG, itebd_ground, ctm_expect/ipeps_energy,
  ipeps_su; 3 Rust + 3 Python end-to-end examples with a runner script;
  book Python doctests for the algorithm surface (M19).

### Fixed
- Lanczos max-iteration exit no longer panics when the Krylov basis
  exceeds the tridiagonal (M13b).

### Notes
- TEBD/TDVP Python bindings are deferred until the complex-MPS surface
  lands.
- GPU (M20+), fermionic tensors (M21), and the ecosystem comparison (M22)
  remain on the roadmap.

## [0.1.0] - 2026-09-10

First release: the complete dense tensor-network stack plus the abelian
block-sparse (symmetric) tensor layer, culminating in oracle-verified DMRG.
Initial development arc (roadmap milestones M0–M13 dense):

### Added
- Dense `Tensor<T>` over the closed scalar set (f32/f64/c64/c128) with
  copy-on-write storage, strided views, seeded RNG (M0–M1).
- GEMM-backed `matmul`/`tensordot` (matrixmultiply) with numpy differential
  fixtures and criterion baselines (M2).
- faer-backed `svd`/`qr`/`eigh`/`eig` and tenax-exact `svd_truncated`
  (truncation policy ported verbatim, quirks included) (M3).
- `einsum` with batch-aware pairwise execution, DP-optimal contraction paths
  (≤14 operands, greedy above), and a process-wide path cache; differential
  fixtures vs opt_einsum greedy paths (M4).
- Python bindings (`tnlib` module, PyO3, one abi3 wheel for Python ≥ 3.11):
  numpy I/O, einsum/tensordot/matmul, decompositions; tenax oracle venv (M5).
- Executable mdBook user guide — every Rust block and Python doctest runs in
  the verification gate (M5b).
- `tn-net`: `LabeledTensor` + tenax-style `contract`, Cytnx-convention
  `ncon`, `.net` parser + `NetworkBlueprint`; cross-framework oracle parity
  vs tenax NetworkBlueprint (M6).
- Repository maturity essentials: licenses, README, contribution docs,
  CI hardening, dependency audit (M6b).
- Abelian symmetries (U1/Zn/FermionParity/FermionicU1/Product with tenax
  bit-packing) and `TensorIndex` with the #734/#834 invariants, verified by
  tenax-generated fixtures (M7).
- Block-sparse `SymmetricTensor`: conserving-block enumeration, dense
  round-trips, ops, lossless leg fusion/splitting (M8).
- Charge-paired symmetric contraction with always-on structural #834
  validation; densify-parity property tests + tenax contract() parity (M9).
- Sector-resolved truncated SVD with global democratic truncation and
  block QR, parity-tested against `tenax.linalg` (M10).
- Native Krylov solvers over dense AND block-sparse vectors: Lanczos
  (ground/expm), Arnoldi, restarted GMRES — no ARPACK (M11).
- Dense MPS/MPO with QR canonicalization and AutoMPO-lite (interval-colored
  FSM; Heisenberg compiles to bond dimension 5), ED-verified (M12).
- Two-site DMRG + one-site refinement: matches exact diagonalization at
  L≤6 and reproduces tenax's L=32 ground energy to every printed digit,
  2.4× faster (M13 dense arm).
- Cytnx and tenax included as pinned HTTPS submodules.
