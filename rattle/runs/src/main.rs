//! Prints what the algorithms in `tn-alg` give for the same starting states. Cargo builds this with the Rust crates and
//! Bazel with the Rattle ones, and `compare.sh` compares what they print.
//!
//! The signs of singular vectors differ between the two, and so do the vectors of equal singular values. So this prints only
//! what doesn't depend on them.
//!
//! A line that starts with `same` has to be the same in both. In a line `near WHAT BOUND VALUES..`, each value may differ
//! by the bound, times the value's size if that is over 1. There are three kinds of bound:
//!
//! - **`FEW`**: The value comes from a few contractions and decompositions, with rounding errors of some 1e-14.
//! - **`MANY`**: It comes from many steps. In DMRG, Lanczos stops at a residual of 1e-12, and the error of its vector is
//!   that over the gap to the next energy, which is over 0.01 here. The other runs add up rounding errors of 1e-16 for each
//!   of up to 1,000 decompositions, which grow by the inverse gaps between the singular values.
//! - **`10.0 * tolerance`**: The run stops once a change is below the tolerance. The changes fall by a constant factor from
//!   step to step, so those that are left out add up to a few times that.
//!
//! With the argument `general`, it adds the environments of many iPEPS tensors that have no symmetry, with each way to find
//! the projectors. That takes a few times as long.

use num_complex::Complex64;
use tn_alg::ctmrg::{CtmInfo, ProjectorMethod};
use tn_alg::idmrg::detect_channels;
use tn_alg::ops::{id2, kron, sm, sp, sx, sz};
use tn_alg::trg::ising_beta_critical;
use tn_alg::{AutoMpo, CtmConfig, CtmEnv, Dmrg, DmrgConfig, DmrgEvent, Hotrg, ITebd, ITebdState, Idmrg, IdmrgConfig};
use tn_alg::{IpepsSu, Mpo, Mps, SymDmrg, SymMps, Tdvp, TdvpConfig, Tebd, TebdConfig, Trg, TrgConfig};
use tn_alg::{bulk_w_heisenberg, double_layer, energy_ctm, heisenberg_rotated_bond, ising_free_energy_exact};
use tn_alg::{ising_tensor, rdm1, rdm1x2, rdm2x1, solve_left_env, solve_right_env, symmetrize_mpo, two_site_gate};
use tn_core::{Tensor, matmul, tensordot};

const FEW: f64 = 1e-12;
const MANY: f64 = 1e-10;

fn near(what: &str, bound: f64, values: &[f64]) {
    let list: Vec<String> = values.iter().map(|x| format!("{x:.15e}")).collect();
    println!("near {what} {bound:.0e} {}", list.join(" "));
}

/// Numbers in [-1, 1) from the generator SplitMix64.
fn numbers(shape: &[usize], seed: u64) -> Tensor<f64> {
    let mut state = seed;
    let mut data = Vec::new();
    for _ in 0..shape.iter().product::<usize>() {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        data.push(((z ^ (z >> 31)) >> 11) as f64 / 4503599627370496.0 - 1.0);
    }
    Tensor::from_vec(data, shape).unwrap()
}

fn complex(re: &Tensor<f64>, im: Option<&Tensor<f64>>) -> Tensor<Complex64> {
    let data = match im {
        Some(im) => re.iter_logical().zip(im.iter_logical()).map(|(x, y)| Complex64::new(x, y)).collect(),
        None => re.iter_logical().map(|x| Complex64::new(x, 0.0)).collect(),
    };
    Tensor::from_vec(data, re.shape()).unwrap()
}

// ---- Finite chains

fn sites(l: usize, chi: usize, seed: u64) -> Vec<Tensor<f64>> {
    let bond = |k: usize| chi.min(1 << k.min(l - k).min(20));
    (0..l).map(|k| numbers(&[bond(k), 2, bond(k + 1)], seed + k as u64)).collect()
}

fn random_state(l: usize, chi: usize, seed: u64) -> Mps<f64> {
    Mps::from_sites(sites(l, chi, seed)).unwrap()
}

fn complex_state(l: usize, chi: usize, seed: u64) -> Mps<Complex64> {
    let (re, im) = (sites(l, chi, seed), sites(l, chi, seed + 1000));
    Mps::from_sites(re.iter().zip(im.iter()).map(|(x, y)| complex(x, Some(y))).collect()).unwrap()
}

/// A chain with a different field on each site, so that no two states or singular values are equal. `tilt` is the part of
/// the field along x, which breaks the U(1) symmetry.
fn chain(l: usize, tilt: f64) -> Mpo<f64> {
    let mut sum = AutoMpo::<f64>::new(l, 2);
    let field = numbers(&[l], 99);
    for i in 0..l {
        let h = field.get(&[i]).unwrap();
        sum.add_term(0.6 * h, &[(i, &sz())]).unwrap();
        if tilt != 0.0 {
            sum.add_term(tilt * (1.0 + 0.3 * h), &[(i, &sx())]).unwrap();
        }
        if i + 1 < l {
            sum.add_term(1.3, &[(i, &sz()), (i + 1, &sz())]).unwrap();
            sum.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
            sum.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
        }
        if i + 3 < l {
            sum.add_term(0.2, &[(i + 3, &sz()), (i, &sz())]).unwrap();
        }
    }
    sum.build().unwrap()
}

/// The matrix of one site for each state, without the parts that depend on signs: the norms of its rows and columns.
fn show_states() {
    for (l, chi) in [(1usize, 1usize), (2, 2), (5, 3), (9, 12)] {
        let (a, b) = (complex_state(l, chi, 1), complex_state(l, chi, 50));
        let overlap = a.overlap(&b).unwrap();
        let mut left = a.clone();
        left.canonicalize_left().unwrap();
        let mut right = a.clone();
        right.canonicalize_right().unwrap();
        println!("same bonds {l} {chi} {:?} {:?} {:?}", a.bond_dims(), left.bond_dims(), right.bond_dims());
        near("overlaps", FEW, &[overlap.re, overlap.im, a.norm().unwrap()]);
        let other = [left.overlap(&b).unwrap(), right.overlap(&b).unwrap()];
        near("overlaps", FEW, &[other[0].re, other[0].im, other[1].re, other[1].im]);

        let h = chain(l, 0.4);
        let bits: Vec<String> = (0..l).map(|k| format!("{:?}:{:x}", h.site(k).shape(), hash(h.site(k)))).collect();
        println!("same operator {l} {}", bits.join(" "));
        let psi = random_state(l, chi, 7);
        near("expectation-values", FEW, &[h.expectation(&psi).unwrap()]);
    }
}

/// FNV-1a of the bits, where both zeros count as one.
fn hash(t: &Tensor<f64>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for x in t.iter_logical() {
        hash = (hash ^ (x + 0.0).to_bits()).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A line for each step of a run, and one with the bonds' dimensions.
fn show_events(what: &str, bound: f64, events: &[DmrgEvent]) {
    let mut dims = Vec::new();
    for event in events {
        match event {
            DmrgEvent::Bond(b) => {
                dims.push(format!("{}:{}:{}:{}:{:?}", b.sweep, b.bond, b.moving_right, b.bond_dim, b.sectors));
                near(&format!("{what}-energies"), bound, &[b.energy]);
                near(&format!("{what}-spectra"), bound, &b.spectrum);
                near(&format!("{what}-truncation-errors"), bound, &[b.truncation_err]);
                if let Some((x, y)) = b.site_sz {
                    near(&format!("{what}-Sz"), bound, &[x, y]);
                }
                if let Some((x, y)) = b.site_sx {
                    near(&format!("{what}-Sx"), bound, &[x, y]);
                }
            }
            DmrgEvent::SweepDone { sweep, energy } => {
                dims.push(format!("sweep{sweep}"));
                near(&format!("{what}-energies"), bound, &[*energy]);
            }
            DmrgEvent::Done { energy } => near(&format!("{what}-energies"), bound, &[*energy]),
        }
    }
    println!("same {what} steps {}", dims.join(" "));
}

fn show_dmrg() {
    for (l, chi) in [(2usize, 2usize), (6, 8), (12, 10), (16, 24)] {
        let h = chain(l, 0.4);
        let psi = random_state(l, chi, 3);
        let cfg = DmrgConfig { max_bond_dim: chi, num_sweeps: 6, convergence_tol: 0.0, ..Default::default() };
        let mut events = Vec::new();
        let found = Dmrg::run_observed(&h, &psi, &cfg, &mut |e| {
            events.push(e);
            true
        })
        .unwrap();
        show_events("dmrg", MANY, &events);
        near("dmrg-energies", MANY, &[found.energy, h.expectation(&found.mps).unwrap()]);
        near("dmrg-sweeps", MANY, &found.energies_per_sweep);
        let refined = Dmrg::refine_one_site(&h, &found.mps, 2, 60, 1e-12).unwrap();
        near("dmrg-one-site", MANY, &refined.energies_per_sweep);

        // A limit for the error, which lets the bonds' dimensions change.
        let cfg = DmrgConfig { svd_trunc_err: Some(1e-4), ..cfg };
        let found = Dmrg::run(&h, &psi, &cfg).unwrap();
        println!("same dmrg bonds {l} {chi} {:?}", found.mps.bond_dims());
        near("dmrg-energies", MANY, &[found.energy]);

        // How many sweeps it takes. The energy converges so fast that rounding errors don't decide.
        let cfg = DmrgConfig { max_bond_dim: chi, num_sweeps: 30, convergence_tol: 1e-7, ..Default::default() };
        let found = Dmrg::run(&h, &psi, &cfg).unwrap();
        println!("same dmrg sweeps {l} {chi} {}", found.energies_per_sweep.len());
        near("dmrg-until-converged", 10.0 * cfg.convergence_tol, &[found.energy]);
    }
    let h = chain(8, 0.4);
    let h = Mpo::from_sites((0..8).map(|k| complex(h.site(k), None)).collect()).unwrap();
    let cfg = DmrgConfig { max_bond_dim: 9, num_sweeps: 4, convergence_tol: 0.0, ..Default::default() };
    let mut events = Vec::new();
    Dmrg::run_observed(&h, &complex_state(8, 9, 5), &cfg, &mut |e| {
        events.push(e);
        true
    })
    .unwrap();
    show_events("dmrg-complex", MANY, &events);
}

fn show_symmetric_dmrg() {
    for (l, chi) in [(4usize, 4usize), (10, 12), (16, 24)] {
        let h = symmetrize_mpo(&chain(l, 0.0), &[1, -1], 1e-12).unwrap();
        for (k, site) in h.iter().enumerate() {
            let charges: Vec<Vec<i64>> = site.indices().iter().map(|leg| leg.charges()).collect();
            println!("same symmetric operator {l} {k} {charges:?} {:?}", site.block_keys());
        }
        let basis: Vec<usize> = (0..l).map(|i| i % 2).collect();
        let psi = SymMps::<f64>::product_state(&[1, -1], &basis).unwrap();
        let cfg = DmrgConfig { max_bond_dim: chi, num_sweeps: 6, convergence_tol: 0.0, ..Default::default() };
        let mut events = Vec::new();
        let (energy, state) = SymDmrg::run_observed(&h, &psi, &cfg, &mut |e| {
            events.push(e);
            true
        })
        .unwrap();
        show_events("symmetric-dmrg", MANY, &events);
        println!("same symmetric charge {}", state.total_charge());
        near("symmetric-dmrg-energies", MANY, &[energy]);
    }
    // The lowest energy for each number of spins that point down, which are spread out at first.
    let l = 8;
    let h = symmetrize_mpo(&chain(l, 0.0), &[1, -1], 1e-12).unwrap();
    for n_down in 0..l + 1 {
        let basis: Vec<usize> = (0..l).map(|i| (i + 1) * n_down / l - i * n_down / l).collect();
        let psi = SymMps::<f64>::product_state(&[1, -1], &basis).unwrap();
        let cfg = DmrgConfig { max_bond_dim: 10, num_sweeps: 6, convergence_tol: 0.0, ..Default::default() };
        let (energy, state) = SymDmrg::run(&h, &psi, &cfg).unwrap();
        println!("same symmetric charge {}", state.total_charge());
        near("symmetric-dmrg-charges", MANY, &[energy]);
    }
    println!("same refuses {}", symmetrize_mpo(&chain(4, 0.4), &[1, -1], 1e-12).is_err());
}

// ---- Time evolution

/// The operator on two sites whose field and couplings depend on the bond.
fn bond_operator(k: usize) -> Tensor<f64> {
    let field = numbers(&[4], 200 + k as u64);
    let c = |i: usize| field.get(&[i]).unwrap();
    let mut h = kron(&sz(), &sz()).unwrap().scale(1.0 + 0.2 * c(0));
    h = &h + &kron(&sx(), &sx()).unwrap().scale(0.8);
    h = &h + &kron(&sz(), &id2()).unwrap().scale(0.5 * c(1));
    h = &h + &kron(&id2(), &sx()).unwrap().scale(0.5 * c(2));
    &h + &kron(&sx(), &id2()).unwrap().scale(0.3)
}

fn show_time_evolution() {
    let gate = two_site_gate(&bond_operator(0), -0.3).unwrap();
    near("gates", FEW, &gate.iter_logical().collect::<Vec<f64>>());
    let gate = two_site_gate(&complex(&bond_operator(1), None), Complex64::new(-0.1, 0.7)).unwrap();
    near("gates", FEW, &gate.iter_logical().flat_map(|z| [z.re, z.im]).collect::<Vec<f64>>());

    for (l, chi) in [(5usize, 4usize), (10, 8), (12, 20)] {
        let h = chain(l, 0.4);
        let bonds: Vec<Tensor<f64>> = (0..l - 1).map(bond_operator).collect();
        let cfg = TebdConfig { max_bond_dim: chi, svd_trunc_err: None };
        let psi = Tebd::evolve(&random_state(l, chi, 11), &bonds, -0.1, 20, &cfg).unwrap();
        println!("same tebd bonds {:?}", psi.bond_dims());
        near("tebd", MANY, &[h.expectation(&psi).unwrap(), psi.norm().unwrap()]);

        let bonds: Vec<Tensor<Complex64>> = bonds.iter().map(|b| complex(b, None)).collect();
        let hc = Mpo::from_sites((0..l).map(|k| complex(h.site(k), None)).collect()).unwrap();
        let mut start = complex_state(l, chi, 13);
        start.normalize().unwrap();
        let tau = Complex64::new(0.0, -0.05);
        let psi = Tebd::evolve(&start, &bonds, tau, 10, &cfg).unwrap();
        let overlap = start.overlap(&psi).unwrap();
        near("tebd-real-time", MANY, &[hc.expectation(&psi).unwrap().re, overlap.re, overlap.im]);

        for tau in [tau, Complex64::new(-0.05, 0.0)] {
            let psi = Tdvp::evolve(&hc, &start, tau, 3, &TdvpConfig::default()).unwrap();
            println!("same tdvp bonds {:?}", psi.bond_dims());
            let overlap = start.overlap(&psi).unwrap();
            near("tdvp", MANY, &[hc.expectation(&psi).unwrap().re, overlap.re, overlap.im]);
        }
    }

    for (chi, steps) in [(4usize, 50usize), (12, 100)] {
        let h = bond_operator(3);
        let state = ITebdState::<f64>::product(2, [0, 1]).unwrap();
        let state = ITebd::evolve(&state, &h, &[(0.1, steps), (0.02, steps)], chi).unwrap();
        println!("same itebd bonds {} {}", state.lambdas[0].len(), state.lambdas[1].len());
        near("itebd-spectra", MANY, &state.lambdas[0]);
        near("itebd-spectra", MANY, &state.lambdas[1]);
        near("itebd-energies", MANY, &[state.bond_energy(&h, 0).unwrap(), state.bond_energy(&h, 1).unwrap()]);
    }
}

// ---- Infinite chains

/// −Σ 4 SxSx − 2g Σ Sz. For g over 1, it has one ground state, and a gap.
fn ising_chain(g: f64) -> Tensor<f64> {
    let mut w = Tensor::<f64>::zeros(&[3, 2, 2, 3]);
    let blocks = [
        (0, 0, id2()),
        (1, 0, sx().scale(2.0)),
        (2, 0, sz().scale(-2.0 * g)),
        (2, 1, sx().scale(-2.0)),
        (2, 2, id2()),
    ];
    for (a, b, op) in &blocks {
        for i in 0..2 {
            for j in 0..2 {
                w.set(&[*a, i, j, *b], op.get(&[i, j]).unwrap()).unwrap();
            }
        }
    }
    w
}

/// The Ising chain with terms λ^r at a distance of r + 1.
fn long_range(lam: f64) -> Tensor<f64> {
    let mut w = ising_chain(1.5);
    for i in 0..2 {
        w.set(&[1, i, i, 1], lam).unwrap();
    }
    w
}

/// A (χ, 2, χ) tensor with orthonormal columns, by Gram and Schmidt, so that its signs are the same in both versions.
fn isometry(chi: usize, seed: u64) -> Tensor<f64> {
    let random = numbers(&[chi, 2 * chi], seed);
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for i in 0..chi {
        let mut row: Vec<f64> = (0..2 * chi).map(|j| random.get(&[i, j]).unwrap()).collect();
        for _ in 0..2 {
            for other in &rows {
                let dot: f64 = row.iter().zip(other.iter()).map(|(x, y)| x * y).sum();
                for (x, y) in row.iter_mut().zip(other.iter()) {
                    *x -= dot * y;
                }
            }
        }
        let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
        rows.push(row.iter().map(|x| x / norm).collect());
    }
    let columns = Tensor::from_vec(rows.concat(), &[chi, 2 * chi]).unwrap();
    columns.t().contiguous().reshape(&[chi, 2, chi]).unwrap()
}

fn single(t: &Tensor<f64>) -> Tensor<f32> {
    Tensor::from_vec(t.iter_logical().map(|x| x as f32).collect(), t.shape()).unwrap()
}

fn show_infinite_dmrg() {
    let operators = [
        ("heisenberg", bulk_w_heisenberg(1.0, 0.7, 0.3)),
        ("ising", ising_chain(1.5)),
        ("long-range-0.3", long_range(0.3)),
        ("long-range-0.6", long_range(-0.6)),
    ];
    for (name, w) in &operators {
        println!("same channels {name} {:?} {:x}", detect_channels(w).unwrap(), hash(w));
        for chi in [1usize, 2, 3, 6, 10] {
            // GMRES stops at 1e-12, relative to its right side.
            let a = isometry(chi, chi as u64);
            let left = solve_left_env(&a, w, 1e-12).unwrap();
            near("environments", 1e-10, &left.iter_logical().collect::<Vec<f64>>());
            let a = a.permute(&[2, 1, 0]).unwrap().contiguous();
            let right = solve_right_env(&a, w, 1e-12).unwrap();
            near("environments", 1e-10, &right.iter_logical().collect::<Vec<f64>>());

            // In single precision, GMRES has more steps than its space has dimensions.
            let (w, a) = (single(w), single(&a));
            let right = solve_right_env(&a, &w, 1e-5).unwrap();
            near("environments-single", 1e-4, &right.iter_logical().map(|x| x as f64).collect::<Vec<f64>>());
        }
    }
    // One state per site, so the bonds can't grow. The energy per site is 0.3 + 0.25.
    let w = Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.3, 0.25, 1.0], &[3, 1, 1, 3]).unwrap();
    let found = Idmrg::run(&w, &IdmrgConfig::default()).unwrap();
    println!("same idmrg one state converged {} {}", found.converged, found.s_center.len());
    near("idmrg-one-state", FEW, &[found.energy_per_site]);
    // The two draw other random numbers, so only runs with one ground state can agree.
    for (name, w) in &operators[1..3] {
        for chi in [4usize, 8, 12] {
            let cfg = IdmrgConfig { max_bond_dim: chi, convergence_tol: 1e-10, ..Default::default() };
            let found = Idmrg::run(w, &cfg).unwrap();
            println!("same idmrg {name} {chi} converged {} {}", found.converged, found.s_center.len());
            near("idmrg-energies", 10.0 * cfg.convergence_tol, &[found.energy_per_site]);
        }
    }
    let cfg = IdmrgConfig { max_bond_dim: 16, max_sweeps: 400, ..Default::default() };
    let found = Idmrg::run(&bulk_w_heisenberg(1.0, 1.0, 0.0), &cfg).unwrap();
    println!("same idmrg heisenberg converged {}", found.converged);
    near("idmrg-energies-heisenberg", 10.0 * cfg.convergence_tol, &[found.energy_per_site]);
}

// ---- The square lattice

/// The site of the Ising model with a factor σ.
fn magnetization_tensor(beta: f64) -> Tensor<f64> {
    let (a, b) = ((2.0 * beta.cosh()).sqrt(), (2.0 * beta.sinh()).sqrt());
    let root = [[(a + b) / 2.0, (a - b) / 2.0], [(a - b) / 2.0, (a + b) / 2.0]];
    let mut data = Vec::new();
    for i in 0..16usize {
        let part = |s: usize| root[i >> 3 & 1][s] * root[i >> 2 & 1][s] * root[i >> 1 & 1][s] * root[i & 1][s];
        data.push(part(0) - part(1));
    }
    Tensor::from_vec(data, &[2, 2, 2, 2]).unwrap()
}

/// A site (u, d, l, r) with unitary matrices on its bonds, which cancel between two sites. They change no observable, but the
/// site becomes complex.
fn in_other_bases(site: &Tensor<f64>) -> Tensor<Complex64> {
    let unitary = |c: f64, s: Complex64| {
        Tensor::from_vec(vec![Complex64::new(c, 0.0), s, -s.conj(), Complex64::new(c, 0.0)], &[2, 2]).unwrap()
    };
    let vertical = unitary(0.6, Complex64::new(0.48, 0.64));
    // With 0.36 for -0.36 here, both favour the same spins at the boundary. Otherwise a run starts between the ordered states.
    let horizontal = unitary(0.8, Complex64::new(0.36, 0.48));
    let mut t = complex(site, None);
    // Each product takes the first leg away, and puts the new one at the end.
    for u in [&vertical, &vertical.conj(), &horizontal, &horizontal.conj()] {
        t = tensordot(&t, u, &[0], &[1]).unwrap();
    }
    t.contiguous()
}

fn show_partition_functions() {
    for beta in [0.2, 1.0 / 3.0, ising_beta_critical(), 0.5, 0.8] {
        let site = ising_tensor(beta, 1.0).unwrap();
        for chi in [2usize, 8, 11] {
            let cfg = TrgConfig { max_bond_dim: chi, num_steps: 20, svd_trunc_err: None };
            let turned = in_other_bases(&site);
            near("trg-complex", MANY, &[Trg::free_energy(&turned, beta, &cfg).unwrap()]);
            near("hotrg-complex", MANY, &[Hotrg::free_energy(&turned, beta, &cfg).unwrap()]);
        }
        near("ising-sites", FEW, &site.iter_logical().collect::<Vec<f64>>());
        near("onsager", FEW, &[ising_free_energy_exact(beta, 1.0), ising_free_energy_exact(beta, 0.7)]);
        for chi in [2usize, 4, 8, 11, 16] {
            for steps in [1usize, 5, 20] {
                let cfg = TrgConfig { max_bond_dim: chi, num_steps: steps, svd_trunc_err: None };
                let found = [Trg::free_energy(&site, beta, &cfg).unwrap(), Hotrg::free_energy(&site, beta, &cfg).unwrap()];
                near(&format!("trg-{steps}-steps"), MANY, &found[..1]);
                near(&format!("hotrg-{steps}-steps"), MANY, &found[1..]);
            }
        }
        let cfg = TrgConfig { max_bond_dim: 16, num_steps: 12, svd_trunc_err: Some(1e-5) };
        near("trg-error-limit", MANY, &[Trg::free_energy(&site, beta, &cfg).unwrap()]);
    }
}

/// An iPEPS tensor with all spins up and some noise.
fn near_product(d: usize, noise: f64, seed: u64) -> Tensor<f64> {
    let shape = [d, d, d, d, 2];
    let mut product = Tensor::<f64>::zeros(&shape);
    product.set(&[0; 5], 1.0).unwrap();
    &product + &numbers(&shape, seed).scale(noise)
}

/// How a run ended. The number of steps can differ by a few, since the last changes are close to the tolerance.
fn is_settled(info: &CtmInfo) -> bool {
    info.converged || info.sv_diff < 1e-8
}

const PROJECTORS: [ProjectorMethod; 3] = [ProjectorMethod::Svd, ProjectorMethod::SvdCorners, ProjectorMethod::Eigh];

fn show_corner_matrices() {
    for beta in [0.3, 0.5, 0.7] {
        let (site, with_spin) = (ising_tensor(beta, 1.0).unwrap(), magnetization_tensor(beta));
        let (turned, turned_spin) = (in_other_bases(&site), in_other_bases(&with_spin));
        for projector in PROJECTORS {
            for chi in [2usize, 6, 16] {
                let cfg = CtmConfig { chi, max_iter: 300, conv_tol: 1e-12, projector, ..Default::default() };
                let (env, _) = CtmEnv::converge(&site, &cfg).unwrap();
                println!("same corners {beta} {projector:?} {chi} {:?} {:?}", env.c1.shape(), env.t1.shape());
                // At 0.3, the magnetization falls to 0, and the corners change by its square. So once they change by the
                // tolerance, it is about the root of that.
                let (what, bound) = match projector {
                    _ if beta < 0.4 => ("ctm-no-magnetization", 1e-6),
                    ProjectorMethod::Svd => ("ctm-magnetization-svd", MANY),
                    ProjectorMethod::SvdCorners => ("ctm-magnetization-svd-corners", MANY),
                    ProjectorMethod::Eigh => ("ctm-magnetization-eigh", MANY),
                };
                near(what, bound, &[env.expect_bulk(&site, &with_spin).unwrap().abs()]);
                let (env, _) = CtmEnv::converge(&turned, &cfg).unwrap();
                println!("same corners complex {beta} {projector:?} {chi} {:?} {:?}", env.c1.shape(), env.t1.shape());
                near(&format!("{what}-complex"), bound, &[env.expect_bulk(&turned, &turned_spin).unwrap().norm()]);
            }
        }
    }

    for (d, noise) in [(1usize, 0.4), (2, 0.05), (2, 0.1), (3, 0.03)] {
        for seed in 0..12 {
            let a = near_product(d, noise, 300 + seed);
            near("double-layers", FEW, &double_layer(&a).unwrap().iter_logical().step_by(7).collect::<Vec<f64>>());
            show_environment("symmetric-ctm", &symmetrized(&a), ProjectorMethod::Svd);
        }
    }
    let uneven = double_layer(&numbers(&[2, 1, 4, 2, 2], 5)).unwrap();
    println!("same double layer {:?}", uneven.shape());
    near("double-layers", FEW, &uneven.iter_logical().collect::<Vec<f64>>());
    println!("same refuses {}", CtmEnv::converge(&uneven, &CtmConfig::default()).is_err());

    // A complex state, and an operator that isn't its own transpose.
    let sy = Tensor::from_vec([(0.0, 0.0), (0.0, -0.5), (0.0, 0.5), (0.0, 0.0)].map(|(x, y)| Complex64::new(x, y)).to_vec(), &[2, 2]);
    let one = complex(&id2(), None);
    let operator = tensordot(&sy.unwrap(), &one, &[], &[]).unwrap().permute(&[0, 2, 1, 3]).unwrap().contiguous();
    for seed in 0..6 {
        let shape = [2, 2, 2, 2, 2];
        let a = complex(&near_product(2, 0.1, 400 + seed), Some(&numbers(&shape, 500 + seed).scale(0.1)));
        let cfg = CtmConfig { max_iter: 400, ..Default::default() };
        let (env, info) = CtmEnv::converge(&double_layer(&a).unwrap(), &cfg).unwrap();
        println!("same complex-ctm settled {}", is_settled(&info));
        near("complex-ctm-energies", 1e-7, &[energy_ctm(&a, &env, &operator).unwrap()]);
    }
}

/// The mean of the tensor over all rotations and reflections of the lattice.
fn symmetrized(a: &Tensor<f64>) -> Tensor<f64> {
    // The places of (up, down, left, right).
    let all = [
        [0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 0, 1], [2, 3, 1, 0], [3, 2, 1, 0],
    ];
    let mut sum = Tensor::<f64>::zeros(a.shape());
    for p in all {
        sum = &sum + &a.permute(&[p[0], p[1], p[2], p[3], 4]).unwrap();
    }
    sum.scale(0.125)
}

/// What the environment of an iPEPS gives, if it settles.
fn show_environment(what: &str, a: &Tensor<f64>, projector: ProjectorMethod) {
    let h = heisenberg_rotated_bond().reshape(&[2, 2, 2, 2]).unwrap();
    let cfg = CtmConfig { max_iter: 400, projector, ..Default::default() };
    let (env, info) = CtmEnv::converge(&double_layer(a).unwrap(), &cfg).unwrap();
    println!("same {what} {:?} settled {} {:?}", a.shape(), is_settled(&info), env.c1.shape());
    if is_settled(&info) {
        // The corners' singular values change by up to 1e-8 in the last step.
        let bound = 1e-7;
        near(what, bound, &rdm1(a, &env).unwrap().iter_logical().collect::<Vec<f64>>());
        near(what, bound, &rdm2x1(a, &env).unwrap().iter_logical().collect::<Vec<f64>>());
        near(what, bound, &rdm1x2(a, &env).unwrap().iter_logical().collect::<Vec<f64>>());
        near(what, bound, &[energy_ctm(a, &env, &h).unwrap()]);
    }
}

/// Environments of tensors with no symmetry, and of what the simple update gives for more states.
fn show_general_environments() {
    let gate = two_site_gate(&heisenberg_rotated_bond(), -0.05).unwrap();
    let mut states = Vec::new();
    for d in [3usize, 4] {
        let mut state = start(d);
        state.evolve(&gate, d, 600, 1e-10).unwrap();
        states.push(state);
    }
    for projector in PROJECTORS {
        let what = format!("general-ctm-{projector:?}");
        for (d, noise) in [(2usize, 0.05), (2, 0.1), (3, 0.03)] {
            for seed in 0..12 {
                show_environment(&what, &near_product(d, noise, 300 + seed), projector);
            }
        }
        for state in &states {
            show_environment(&what, &state.physical(true).unwrap(), projector);
            show_environment(&what, &state.physical(false).unwrap(), projector);
        }
    }
}

/// A state with bonds of dimension `d`, whose sites are near a product state.
fn start(d: usize) -> IpepsSu<f64> {
    let ones = vec![1.0; d];
    IpepsSu {
        gamma_a: near_product(d, 0.1, 40),
        gamma_b: near_product(d, 0.1, 41),
        h_ab: ones.clone(),
        h_ba: ones.clone(),
        v_ab: ones.clone(),
        v_ba: ones,
    }
}

fn show_simple_update() {
    let h = heisenberg_rotated_bond();
    let gate = two_site_gate(&h, -0.05).unwrap();
    for (d, cycles) in [(1usize, 3usize), (2, 20), (3, 20), (4, 10)] {
        let mut state = start(d);
        let done = state.evolve(&gate, d, cycles, 0.0).unwrap();
        println!("same simple update {d} {done:?} {} {}", state.h_ab.len(), state.v_ba.len());
        for list in [&state.h_ab, &state.h_ba, &state.v_ab, &state.v_ba] {
            near("simple-update-spectra", MANY, list);
        }
        // Until the values are stable.
        let tol = 1e-10;
        let (_, converged) = state.evolve(&gate, d, 600, tol).unwrap();
        println!("same simple update {d} converged {converged}");
        near("simple-update-converged", 10.0 * tol, &state.h_ab);
        let a = state.physical(false).unwrap();
        let square = tensordot(&a, &a, &[0, 1, 2, 3], &[0, 1, 2, 3]).unwrap();
        near("simple-update-converged", 10.0 * tol, &[square.norm(), matmul(&square, &sz()).unwrap().norm()]);
        for is_a in [true, false] {
            let cfg = CtmConfig { max_iter: 400, ..Default::default() };
            let (energy, info) = state.ctm_energy(is_a, &h.reshape(&[2, 2, 2, 2]).unwrap(), &cfg).unwrap();
            println!("same simple update {d} settled {}", is_settled(&info));
            near("simple-update-energies", 1e-7, &[energy]);
        }
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("general") {
        show_general_environments();
    }
    show_states();
    show_dmrg();
    show_symmetric_dmrg();
    show_time_evolution();
    show_infinite_dmrg();
    show_partition_functions();
    show_corner_matrices();
    show_simple_update();
}
