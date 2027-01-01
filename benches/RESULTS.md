# Benchmark log

Append-only. One section per milestone that records numbers.

## M2 (2026-09-09) — contract baselines

CPU: 13th Gen Intel(R) Core(TM) i9-13900K (single-threaded; matrixmultiply w/o threading feature)

| bench | median |
|---|---|
| dgemm_256 | 471.5 µs |
| dgemm_512 | 3.729 ms |
| dgemm_1024 | 29.45 ms (~73 GFLOP/s) |
| zgemm_256 | 3.667 ms |
| permute_contiguous_1024 (8 MB) | 4.365 ms (~1.9 GB/s) |

Notes: transpose materialization uses the scalar odometer walk — the flagged
HPTT-gap. A cache-blocked 2-D kernel is the first optimization candidate if
M13 DMRG benches show permute-bound sweeps. GEMM is single-threaded here;
faer/rayon or matrixmultiply "threading" are the levers at M3+.

## M3 (2026-09-09) — SVD checkpoint: faer vs numpy/OpenBLAS

Same machine (32 cores). faer 0.24.4 with its default rayon parallelism;
numpy 1.23.5 bundled OpenBLAS, threads unset (default = all cores).

| n (f64 n×n thin SVD) | faer | numpy |
|---|---|---|
| 512 | 62.9 ms | 1783 ms (!) |
| 1024 | 199 ms | 294 ms |
| 2048 | 927 ms | 1101 ms |

faer wins at every size. The numpy n=512 outlier is OpenBLAS thread
oversubscription on many-core machines (known pathology), but even the sane
numpy numbers trail faer. **Decision: pure-Rust faer stays the default; the
opt-in `lapack` feature is deferred until a real workload shows a gap**
(revisit if MKL becomes available or χ≥4096 CTM workloads appear).

## M13 (2026-09-10) — DMRG head-to-head vs tenax (oracle AC)

Heisenberg L=32, chi=64, f64, 12 sweeps, same seed-class random start.

| engine | final energy | wall time |
|---|---|---|
| tenax (jax CPU, jit) | −13.997315618007 | 92.1 s |
| tnlib (release) | matches ≤1e-8 | 38.0 s |

2.4× faster than the oracle with correctness-first paths still in place
(dense-route fuse, elementwise block copies). Scale-up found and fixed a
real bug: lanczos_ground indexed past the tridiagonal when hitting
max_iter (masked at L≤6 by early convergence).

## M13b (2026-09-10) — symmetric DMRG arm

Same problem (Heisenberg L=32, chi=64, f64, 12 sweeps):

| engine | final energy | wall time |
|---|---|---|
| tenax (jax CPU) | −13.997315618007 | 92.1 s |
| tnlib dense arm | identical | 38.0 s |
| tnlib SYMMETRIC arm (U(1), Néel start) | identical | **16.7 s** |

Sector-restricted theta spaces + per-sector SVDs: 2.3× over our dense arm,
5.5× over the oracle — with the dense-route fuse and per-element block
copies still unoptimized.

## M15 (2026-09-10) — iDMRG

Infinite Heisenberg chain, chi=32, f64, vs Bethe ansatz e₀ = 1/4 − ln 2:

| engine | e/site | error | wall time |
|---|---|---|---|
| tenax (jax CPU, 200 iters, NOT converged) | −0.442801246303 | 3.5e-4 | 40.1 s |
| tnlib (converged, 120 sweeps) | −0.443136968670 | **1.0e-5** | 35.4 s |

Same accumulated-environment scheme (the two agree to 7 decimals at equal
sweep counts), but tnlib seeds phase 3 with GMRES fixed-point environments
and converges on the pair mean of the period-2 bond-alternation cycle —
34× closer to the exact value in comparable wall time.

## M16 (2026-09-10) — TRG/HOTRG, 2D Ising vs Onsager

|f − f_Onsager| (roadmap AC ≤ 1e-6 at 3 temperatures; release, 40 steps):

| β | TRG χ=40 | HOTRG χ=24 |
|---|---|---|
| 1/3 (T = 3) | 4.6e-9 | 3.0e-10 |
| 0.5 (T = 2) | 3.1e-8 | 1.4e-9 |
| β_c = ln(1+√2)/2 | 5.4e-7 | 2.2e-7 |

Note: tenax's TRG plaquette wiring (up↔up/down↔down) plateaus at ~1e-2
absolute — its tests only assert percent-level accuracy. The re-derived
wiring + HOSVD projectors (vs tenax's ring-traced-SVD isometries) are
what reach the 1e-6 regime.

## M18 (2026-09-11) — iPEPS simple update + CTM, 2D Heisenberg

D = 2, χ = 16, dt = 0.05, sublattice-rotated gate, e/site:

| engine | e/site | vs variPEPS ref −0.6593 |
|---|---|---|
| tenax (BP-gauge SU engine, documented) | −0.658880204036 | 4.2e-4 above |
| tnlib (Vidal-basis SU, this repo) | **−0.659334290995** | ~3e-5 |

Sublattice uniformity e(A) = e(B) to 12 digits; SU converges in 155
cycles, CTM in ~19 sweeps (5e-11). Our Vidal-basis fixed point
(λ₂ = 0.1620 vs tenax's 0.1384) is variationally LOWER at the same
(D, χ) and lands on the independent variPEPS reference. D=3
(informational): e(B) = −0.66329 vs ref −0.6632.

## Correction to M18 (2026-12-24) — D = 3, and the bond behind "χ = 16"

The move down of CTMRG transposed the corner C4, which gives a wrong
environment for sites without the lattice's symmetry. The D = 3 value above is
wrong for that reason. The same simple update (dt = 0.05, seed 11, 153 cycles)
with χ = 16 and `Svd` projectors:

| D = 3, e/site | A | B | CTM converged |
|---|---|---|---|
| before | −0.6626032904 | −0.6632934009 | no |
| corrected | **−0.6631957788** | **−0.6631957788** | yes, 140 sweeps |

The variPEPS reference is −0.6632. The D = 2 sites have the symmetry, so their
energy stays at −0.65933429099, to 11 digits. CTM now takes 8 and 9 sweeps there,
instead of 15 and 19.

The error of the Ising magnetization at β = 0.5 against Yang's exact value, with
`Eigh` and χ = 16, falls from 7.4e-10 (M17) to below 1e-14. There, the truncation
cuts through equal eigenvalues, so the corners aren't quite symmetric.

With `Svd`, the default, the environment's bonds never grow beyond the dimension
of the site's legs, D². So the "χ = 16" results at D = 2 have an environment with
a bond of 4, and the D = 3 results one with a bond of 9. The same sites with
`Eigh` projectors, whose bonds do grow to χ (max_iter = 400, conv_tol = 1e-10):

| e/site | bond D² | bond 16 | bond 32 |
|---|---|---|---|
| D = 2, `Svd` | −0.659334290994 | (stays 4) | (stays 4) |
| D = 2, `Eigh` | −0.659331916007 | −0.659334299587 | −0.659334299587 |
| D = 3, `Svd` | −0.663195778807 | (stays 9) | (stays 9) |
| D = 3, `Eigh` | −0.663195270185 | −0.663196127579 | −0.663196443692 |

The `Eigh` runs at D = 3, and the one at D = 2 with a bond of 16, stopped on the
plateau of the corner spectrum, with last changes of 4e-8 to 7e-6.

## CTMRG: χ controls the bond (2026-12-24)

`Svd`, the default, now takes the projectors from the network of 2 × 2 sites
around the bond, as tenax's default recipe does. The old projectors are called
`SvdCorners`. Same sites as above (simple update, dt = 0.05, sublattice A, seeds 7
and 11), max_iter = 400, conv_tol = 1e-10. Times are single runs of
`CtmEnv::converge` in a release build on the i9-13900K with 8 threads, at a load
average of 1.4 to 4.

| D, χ | old: bond | e/site | sweeps | time | new: bond | e/site | sweeps | time |
|---|---|---|---|---|---|---|---|---|
| 2, 4 | 4 | −0.659334290994 | 8 | <0.01 s | 4 | −0.659334290994 | 8 | <0.01 s |
| 2, 8 | 4 | −0.659334290994 | 8 | <0.01 s | 8 | −0.659334299572 | 9 | 0.02 s |
| 2, 16 | 4 | −0.659334290994 | 8 | <0.01 s | 16 | −0.659334299586 | 9 | 0.04 s |
| 2, 32 | 4 | −0.659334290994 | 8 | <0.01 s | 25 | −0.659334299586 | 9 | 0.12 s |
| 3, 4 | 4 | −0.662850762287 | 34 | 0.02 s | 4 | −0.662849576697 | 11 | 0.04 s |
| 3, 9 | 9 | −0.663195778807 | 140 | 0.23 s | 9 | −0.663195784489 | 11 | 0.13 s |
| 3, 16 | 9 | −0.663195778807 | 140 | 0.23 s | 16 | −0.663196322848 | 11 | 0.52 s |
| 3, 24 | 9 | −0.663195778807 | 140 | 0.23 s | 24 | −0.663196437669 | 11 | 0.70 s |
| 3, 32 | 9 | −0.663195778807 | 140 | 0.23 s | 32 | −0.663196437968 | 11 | 1.51 s |
| 3, 48 | 9 | −0.663195778807 | 140 | 0.23 s | 48 | −0.663196437971 | 11 | 3.37 s |

All of these runs converged. At D = 2 and χ = 32, the bond stops at 25, where
the spectrum falls below `sv_floor`. `Eigh` with χ = 48 gives −0.659334299586 at
D = 2 and −0.663196438675 at D = 3; the latter stopped on a plateau.

tenax (pinned commit) on the same two sites, with its default `recipe="2x2"`,
gives −0.659334299587 and −0.663196437968 with χ = 32, equal to ours to 1e-12.
With `recipe="1x1"`, its corners collapse to rank 1: −0.650412830483 and
−0.652033591268 at any χ from 4 to 32, without convergence.

Candidates for the new projectors, D = 3, sublattice A, e/site + 0.6631 in units
of 1e-9, and sweeps:

| χ | two quadrants | four, product of the halves | four, U√S of each half (chosen) |
|---|---|---|---|
| 8 | −95796, 11 | −95778, 11 | −95778, 11 |
| 12 | −96085, 18 | −96146, 11 | −96147, 12 |
| 16 | −96317, 11 | −96321, 11 | −96323, 11 |
| 24 | −96438, 18 | −96434, 13 (bond 20) | −96438, 11 |
| 32 | −96438, 11 | −96434, 13 (bond 20) | −96438, 11 |

- Two quadrants cost about half as much. For some χ they converge slowly,
  though: 179 sweeps at χ = 14, where four need 13. With four quadrants, none
  of the values of χ that we tried, 1 to 25 and some up to 48, needed more.
- Without U√S, the singular values of the product fall twice as fast and reach
  `sv_floor` early, so the bond stops at 20 here, and at 6 for D = 2.

Sites without symmetry (product state plus noise of 0.15, 0.3 or 0.6, D = 2 and
3, six seeds each, χ = 8, 16 and 24, max_iter = 600): 105 of 108 runs converge
with the new projectors, 39 with `SvdCorners` and none with `Eigh`. The other
three end in a cycle of two sweeps, which more patience doesn't change. They
report `converged: false`.

Error of the Ising magnetization at β = 0.5 with χ = 16, conv_tol = 1e-12: below
1e-15 with `Svd` (76 sweeps), 2.0e-4 with `SvdCorners` (53 sweeps, bond 2).
