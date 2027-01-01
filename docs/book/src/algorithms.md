# Algorithms

Crate `tn-alg` is where the physics lives. It starts with finite
matrix product states, matrix product operators, and an AutoMPO-style
Hamiltonian builder, which the algorithms further down run on.

Conventions: MPS site tensors carry legs `(left, phys, right)`; MPO sites
`(wl, phys_out, phys_in, wr)`; site 0 is the most significant factor in
dense (kron) ordering.

## States

```rust
# extern crate tn_alg;
use tn_alg::Mps;

// |↑↓↑⟩ as an MPS, and a random χ-capped state:
let up_down_up = Mps::<f64>::product_state(2, &[0, 1, 0]).unwrap();
assert_eq!(up_down_up.to_dense().unwrap().get(&[2]), Some(1.0));

let mut psi = Mps::<f64>::random(6, 2, 4, 7).unwrap();
assert_eq!(psi.bond_dims(), vec![2, 4, 4, 4, 2, 1]); // exact boundary caps

// Canonical forms are QR sweeps; the state itself is untouched:
let before = psi.to_dense().unwrap();
psi.canonicalize_left().unwrap();
psi.normalize().unwrap();
assert!((psi.norm().unwrap() - 1.0).abs() < 1e-12);
let after = psi.to_dense().unwrap();
// … same ray: dense vectors are parallel (norms differ by the normalize)
let overlap: f64 = before.iter_logical().zip(after.iter_logical()).map(|(a, b)| a * b).sum();
assert!((overlap.abs() / before.norm() - 1.0).abs() < 1e-10);
```

## Hamiltonians

`AutoMpo` accepts 1- and 2-site terms (long-range pairs welcome) and
builds an MPO via a finite-state machine. Channels are assigned by greedy
interval coloring, so a nearest-neighbour Heisenberg chain compiles to the
textbook bond dimension 5 no matter the length:

```rust
# extern crate tn_alg;
# extern crate tn_core;
use tn_alg::{AutoMpo, Mps};
use tn_alg::ops::{sm, sp, sz};

let l = 6;
let mut h = AutoMpo::<f64>::new(l, 2);
for i in 0..l - 1 {
    h.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
    h.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
    h.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
}
let mpo = h.build().unwrap();
assert_eq!(mpo.site(1).shape()[0], 5);

// Energies via the bra–MPO–ket sandwich:
let psi = Mps::<f64>::random(l, 2, 8, 1).unwrap();
let e = mpo.expectation(&psi).unwrap();
assert!(e.is_finite());
```

Everything here is verified against exact diagonalization: the MPO
densified equals the kron-built Hamiltonian to 1e-12 for L ≤ 8
(Heisenberg, transverse-field Ising with a field, and long-range
exchange), and `expectation` equals the dense quadratic form.

## DMRG

Ground-state search: two-site sweeps with truncated-SVD gauge moves,
effective-Hamiltonian ground solves via Lanczos, plus an optional one-site
refinement pass. Verified against exact diagonalization (L ≤ 6, ≤1e-8)
and differentially against tenax's DMRG at L = 32.

```rust
# extern crate tn_alg;
use tn_alg::ops::{sm, sp, sz};
use tn_alg::{AutoMpo, Dmrg, DmrgConfig, Mps};

// S = 1/2 Heisenberg chain, L = 8
let l = 8;
let mut h = AutoMpo::<f64>::new(l, 2);
for i in 0..l - 1 {
    h.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
    h.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
    h.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
}
let mpo = h.build().unwrap();

let psi0 = Mps::<f64>::random(l, 2, 16, 1).unwrap();
let cfg = DmrgConfig { max_bond_dim: 16, num_sweeps: 10, ..Default::default() };
let r = Dmrg::run(&mpo, &psi0, &cfg).unwrap();

// L=8 open Heisenberg ground energy ≈ −3.374932598688
assert!((r.energy - (-3.374932598688)).abs() < 1e-6);
assert!(r.mps.bond_dims().iter().all(|&b| b <= 16));
// each sweep only ever lowers the energy
for w in r.energies_per_sweep.windows(2) {
    assert!(w[1] <= w[0] + 1e-9);
}
```

The symmetric (U(1) block-sparse) DMRG arm builds on the same driver and
is the next milestone after v0.1.0.

### Symmetric (U(1)) DMRG

The same driver runs block-sparse: `symmetrize_mpo` derives MPO bond
charges automatically from any conserving `AutoMpo` output (and loudly
rejects non-conserving Hamiltonians), a product-state start pins the
charge sector, and every contraction goes through the #834-validated
symmetric path — so only conserving blocks are ever touched:

```rust
# extern crate tn_alg;
use tn_alg::ops::{sm, sp, sz};
use tn_alg::{AutoMpo, DmrgConfig, SymDmrg, SymMps, symmetrize_mpo};

let l = 8;
let mut h = AutoMpo::<f64>::new(l, 2);
for i in 0..l - 1 {
    h.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
    h.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
    h.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
}
let sym_mpo = symmetrize_mpo(&h.build().unwrap(), &[1, -1], 1e-12).unwrap();

// Néel start fixes the Sz = 0 sector; 2-site sweeps grow the bonds.
let neel: Vec<usize> = (0..l).map(|i| i % 2).collect();
let psi0 = SymMps::<f64>::product_state(&[1, -1], &neel).unwrap();
let cfg = DmrgConfig { max_bond_dim: 16, num_sweeps: 12, ..Default::default() };
let (e, psi) = SymDmrg::run(&sym_mpo, &psi0, &cfg).unwrap();

assert!((e - (-3.374932598688)).abs() < 1e-6); // same ground energy as dense
assert_eq!(psi.total_charge(), 0);             // sector conserved exactly
```

At L = 32, χ = 64 the symmetric arm reproduces the tenax oracle energy to
every printed digit in 16.7 s — 2.3× faster than the dense arm and 5.5×
faster than the oracle (see `benches/RESULTS.md`).

## Time evolution

M14 adds three integrators, all sharing the M11 Krylov layer and the M3
truncation policy.

**Finite TEBD** applies exp(τ·hₖ) bond gates in a sequential left→right
sweep — a first-order splitting that keeps the canonical wavefront at the
active bond, so every truncation is locally optimal. Real negative τ
projects onto the ground state (energy bias O(dt²)); τ = −i·dt over
complex scalars gives real-time evolution:

```rust
# extern crate tn_alg;
# extern crate tn_linalg;
use tn_alg::ops::{kron, sm, sp, sz};
use tn_alg::{AutoMpo, Mps, Tebd, TebdConfig};

let l = 4;
let mut auto = AutoMpo::<f64>::new(l, 2);
for i in 0..l - 1 {
    auto.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
    auto.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
    auto.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
}
let mpo = auto.build().unwrap();

// one Heisenberg bond as a (d², d²) matrix; one gate per bond
let mut hb = kron(&sz(), &sz()).unwrap();
hb = &hb + &kron(&sp(), &sm()).unwrap().scale(0.5);
hb = &hb + &kron(&sm(), &sp()).unwrap().scale(0.5);
let bond_h: Vec<_> = (0..l - 1).map(|_| hb.clone()).collect();

let mut psi = Mps::<f64>::product_state(2, &[0, 1, 0, 1]).unwrap();
let cfg = TebdConfig { max_bond_dim: 8, svd_trunc_err: None };
for (dt, steps) in [(0.1, 80), (0.02, 100)] {
    psi = Tebd::evolve(&psi, &bond_h, -dt, steps, &cfg).unwrap();
}

// compare against exact diagonalization of the dense Hamiltonian
let e0 = tn_linalg::eigh(&mpo.to_dense().unwrap())
    .unwrap()
    .values
    .get(&[0])
    .unwrap();
let e = mpo.expectation(&psi).unwrap();
assert!((e - e0).abs() < 1e-3);
```

**iTEBD** works directly in the thermodynamic limit with a two-site
Vidal Γ–λ cell (`ITebdState` / `ITebd::evolve` with a decreasing-dt
schedule). The in-repo AC evolves the critical transverse-field Ising
chain (Pauli convention, g = 1) at χ = 16 and reproduces the exact
ground energy per site, −4/π, to 2×10⁻⁴.

**TDVP (1-site)** integrates the time-dependent variational principle
with the symmetric sweep scheme: each site evolves forward by τ/2 under
its effective Hamiltonian via `lanczos_expm`, each zero-site center
backward by τ/2 (`Tdvp::evolve`; τ = −i·dt over `Complex64` for real
time). Bond dimensions are fixed by the 1-site scheme, so start from a
state whose manifold carries the dynamics — grow bonds with a few TEBD
steps first, or start full-rank. The in-repo quench test (L = 6
Heisenberg, t = 0.2, full-rank start, verified against exact dense
evolution — a stricter reference than the roadmap's tenax-quench
comparison) matches to a fidelity deficit of ~10⁻¹⁵ with energy drift
~10⁻¹³.

## Infinite DMRG

M15 adds 2-site iDMRG working directly in the thermodynamic limit from a
single bulk MPO tensor W (Dw, d, d, Dw). The start/done channels of the
MPO finite-state machine are auto-detected from W's structure, warmup
sweeps grow χ from 1, and the environments are then seeded with the true
fixed points of the half-infinite chains — solved channel by channel
over W's triangular structure, with GMRES handling self-loop channels
such as the λ·I channel of an exponentially decaying interaction. The
energy per site is read off consecutive-sweep energy differences,
averaged over the period-2 bond-alternation cycle of the 2-site cell:

```rust
# extern crate tn_alg;
use tn_alg::{Idmrg, IdmrgConfig, bulk_w_heisenberg};

let w = bulk_w_heisenberg(1.0, 1.0, 0.0);
let cfg = IdmrgConfig { max_bond_dim: 8, max_sweeps: 300, ..Default::default() };
let res = Idmrg::run(&w, &cfg).unwrap();

// Bethe ansatz: e₀ = 1/4 − ln 2 ≈ −0.4431471806
let exact = 0.25 - std::f64::consts::LN_2;
assert!(res.converged);
assert!((res.energy_per_site - exact).abs() < 1e-3); // χ = 8 floor
assert_eq!(res.s_center.len(), 8);
```

At χ = 32 the driver converges to 1.0×10⁻⁵ of the Bethe-ansatz value in
120 sweeps (~35 s release) — 34× closer than the tenax reference at an
equal sweep budget (see `benches/RESULTS.md`). `solve_left_env` /
`solve_right_env` are exported separately: given any left/right-isometric
bulk tensor they return environments satisfying the fixed-point equations
to 10⁻¹⁰, which is also how they are tested.

## 2D classical lattices: TRG and HOTRG

M16 adds real-space renormalization for 2D classical partition
functions. `ising_tensor(beta, j)` builds the Boltzmann site tensor
(matrix square root of the bond weight, so bond contractions reproduce
the Boltzmann factor exactly), and `ising_free_energy_exact` evaluates
Onsager's solution to ~1e-10 for reference:

```rust
# extern crate tn_alg;
use tn_alg::{Hotrg, Trg, TrgConfig, ising_free_energy_exact, ising_tensor};

let beta = 0.4406867935; // critical point ln(1 + √2)/2
let t = ising_tensor(beta, 1.0).unwrap();
let exact = ising_free_energy_exact(beta, 1.0);

let cfg = TrgConfig { max_bond_dim: 8, num_steps: 30, svd_trunc_err: None };
let f_trg = Trg::free_energy(&t, beta, &cfg).unwrap();
let f_hotrg = Hotrg::free_energy(&t, beta, &cfg).unwrap();

assert!((f_trg - exact).abs() < 5e-4); // χ = 8, at criticality
assert!((f_hotrg - exact).abs() < 1e-3);
```

`Trg` is Levin–Nave coarse-graining (two diagonal SVD splits per step,
plaquette recontraction on the 45°-rotated lattice); `Hotrg` merges
neighbors along alternating axes and truncates the paired legs with
HOSVD projectors, choosing the better-conditioned side (Xie et al.) —
its contraction chain is χ⁵-bounded, never materializing the χ⁶ merged
tensor. Both track ln Z per site through max-norm accumulation plus the
final self-trace. At release settings (TRG χ = 40, HOTRG χ = 24, 40
steps) both match Onsager to ≤ 1e-6 at T = 2, T_c, and T = 3 — HOTRG to
2.2e-7 at criticality (see `benches/RESULTS.md`).

A porting note recorded in the bench file: the reference tenax
implementation's plaquette wiring plateaus at percent-level accuracy
(its tests assert no better); the wiring here was re-derived from the
lattice geometry and is what reaches the 1e-6 regime.

## CTMRG environments

M17 adds forward directional CTMRG for infinite 2D networks tiled by one
4-leg bulk tensor — a classical Boltzmann weight or an iPEPS double
layer (`double_layer` builds the latter from a 5-leg site tensor
(u, d, l, r, phys)). Four directional moves per sweep truncate the grown
environment bonds with either oblique SVD projectors (`Svd`, the
default, the same as tenax's) or isometric `Eigh` projectors; convergence is
measured on corner singular values with plateau detection, since χ
cutting through a degenerate corner multiplet oscillates the tail
forever while observables are long converged:

```rust
# extern crate tn_alg;
use tn_alg::ctmrg::{CtmConfig, CtmEnv};
use tn_alg::ising_tensor;

// classical 2D Ising below T_c: spontaneous magnetization
let beta = 0.5;
let a = ising_tensor(beta, 1.0).unwrap();
let cfg = CtmConfig { chi: 8, ..Default::default() };
let (env, info) = CtmEnv::converge(&a, &cfg).unwrap();
assert!(info.converged);
// (the in-repo test checks ⟨σ⟩ against Yang's exact
//  (1 − sinh(2β)⁻⁴)^(1/8) at χ = 16; the error is below 1e-12)
```

Reduced density matrices and observables mirror tenax's contraction
chains: `rdm2x1`/`rdm1x2` (horizontal/vertical two-site RDMs,
trace-normalized then hermitized in that order), `rdm1`, and
`energy_ctm`, which takes a two-site operator with the legs (o1, o2, i1, i2),
as `two_site_gate` returns them, for both bond orientations. Four kinds of tests
check this. A rank-1 asymmetric bulk contracts exactly, which catches wrong
legs of the site. An iPEPS tensor without symmetry has the same energy after
the lattice is turned by 90°, which also catches a transposed corner. Yang's
exact magnetization at β = 0.5 is reproduced to better than 10⁻¹². And on an
identical seeded iPEPS input tensor, energy and one-site observables agree
with tenax's CTM to ~10⁻¹¹ (generated differential in
`tests/tenax_ctm_fixture.rs`).

**χ sets the environment's bond dimension.** The bonds start at the dimension
of the bulk tensor's legs, 2 for the Ising tensor above and D² for an iPEPS, and
grow up to `chi`. The `Svd` projectors for a bond come from the network of 2 × 2
sites around it ([Corboz, Rice and Troyer](https://arxiv.org/abs/1402.2859)).
The bond cuts that network into two halves. Each is reduced by an SVD to U√S,
which keeps the small singular values accurate
([Fishman et al.](https://arxiv.org/abs/1711.05881), appendix A), and an SVD of
the product of the two gives the projectors. Singular values below `sv_floor`
are dropped, so a bond stops growing early if its spectrum ends before `chi`.

`SvdCorners` uses only the two corners next to the bond. That is cheaper, but
the rank of their product is at most the present bond dimension, so the bonds
never grow, whatever `chi` is. Up to version 0.2.0, this was the default. Use it
only to reproduce old results: without the lattice's symmetry, it often doesn't
converge.

```rust
# extern crate tn_alg;
use tn_alg::ctmrg::{CtmConfig, CtmEnv, ProjectorMethod};
use tn_alg::ising_tensor;

let a = ising_tensor(0.5, 1.0).unwrap(); // legs of dimension 2
for (projector, bond) in [
    (ProjectorMethod::Svd, 8),
    (ProjectorMethod::Eigh, 8),
    (ProjectorMethod::SvdCorners, 2),
] {
    let cfg = CtmConfig { chi: 8, projector, ..Default::default() };
    let (env, _) = CtmEnv::converge(&a, &cfg).unwrap();
    assert_eq!(env.c1.shape(), &[bond, bond]);
}
```

For the Ising magnetization at β = 0.5, `Svd` and `Eigh` with χ = 16 both agree
with the exact value to rounding. `SvdCorners` is off by 2e-4, because of its
bond of 2. For an iPEPS, prefer `Svd`: `Eigh` often stops on a plateau there, with
a less accurate energy at the same χ (see `benches/RESULTS.md`).

## iPEPS: simple update + CTM energy

M18 adds ground-state search for infinite 2D quantum systems: a
checkerboard (A, B) iPEPS in Vidal form with four independent bond
spectra, evolved by imaginary-time simple update — the truncation is
taken in the Vidal basis (passive bond weights absorbed into θ before
the SVD, pseudo-inverted out after), which is what makes the fixed
point variationally sound. For the Heisenberg antiferromagnet the
sublattice-rotated gate −SzSz − ½(S⁺S⁺ + S⁻S⁻) makes the Néel state
uniform, so A ≡ B at convergence and the M17 single-site CTM reads the
energy per site:

```rust
# extern crate tn_alg;
use tn_alg::ctmrg::CtmConfig;
use tn_alg::tebd::two_site_gate;
use tn_alg::{IpepsSu, heisenberg_rotated_bond};

let h = heisenberg_rotated_bond(); // (d², d²), real
let gate = two_site_gate(&h, -0.05).unwrap();
let mut su = IpepsSu::<f64>::low_entanglement(2, 2, 0, 0.1, 7).unwrap();
let (_cycles, converged) = su.evolve(&gate, 2, 600, 1e-11).unwrap();
assert!(converged);

let e_gate = h.reshape(&[2, 2, 2, 2]).unwrap();
let cfg = CtmConfig { chi: 16, ..Default::default() };
let (e, info) = su.ctm_energy(true, &e_gate, &cfg).unwrap();
assert!(info.converged);
assert!((e - (-0.6593)).abs() < 1e-3); // variPEPS D=2 reference
```

At D = 2, χ = 16 the fixed point gives e = −0.659334 with e(A) = e(B)
to eleven digits — on the variPEPS reference −0.6593 and 4.5×10⁻⁴
*below* the tenax engine's documented value at identical (D, χ) (see
`benches/RESULTS.md`). At D = 3, both sublattices have e = −0.663196323 with
χ = 16, and −0.663196438 with χ = 32, where the energy has converged.
Start from a low-entanglement state (product +
small noise): simple update is imaginary-time evolution and a maximally
random start sits in the product state's basin.

## Python: the algorithm surface

Every algorithm above has a float64 Python binding; the `>>>` examples
below are executed by pytest against the built module.

Finite DMRG mirrors the Rust API — build an MPO with `AutoMpo`, start
from a random MPS, sweep:

>>> import tnlib
>>> h = tnlib.AutoMpo(6, 2)
>>> sz, sp, sm = tnlib.spin_z(), tnlib.spin_p(), tnlib.spin_m()
>>> for i in range(5):
...     h.add_term(1.0, [(i, sz), (i + 1, sz)])
...     h.add_term(0.5, [(i, sp), (i + 1, sm)])
...     h.add_term(0.5, [(i, sm), (i + 1, sp)])
>>> e, sweeps, psi = tnlib.dmrg(h.build(), tnlib.Mps.random(6, 2, 8, seed=3),
...                             max_bond_dim=16, num_sweeps=12)
>>> round(e, 8)
-2.49357713

The thermodynamic limit, three ways — iDMRG on a bulk MPO tensor,
imaginary-time iTEBD on a bond Hamiltonian, and (for 2D classical
models) TRG against Onsager:

>>> e_inf, converged = tnlib.idmrg(tnlib.bulk_w_heisenberg(), max_bond_dim=8)
>>> converged and abs(e_inf - (0.25 - __import__("math").log(2))) < 1e-3
True
>>> t = tnlib.ising_tensor(1 / 3)
>>> f = -tnlib.trg_log_z(t, max_bond_dim=8) / (1 / 3)
>>> abs(f - tnlib.ising_free_energy_exact(1 / 3)) < 1e-4
True

2D quantum ground states: iPEPS simple update with the sublattice-rotated
Heisenberg gate, energy read through the CTM environment (the variPEPS
D = 2 reference is −0.6593):

>>> h_rot = tnlib.heisenberg_rotated_bond()
>>> e2d, su_ok = tnlib.ipeps_su(h_rot, d_bond=2, chi=16)
>>> su_ok and abs(e2d - (-0.6593)) < 1e-3
True

