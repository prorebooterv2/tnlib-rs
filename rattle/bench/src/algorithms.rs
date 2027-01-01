//! Whole runs of the algorithms in `tn-alg`. Both versions start from the same numbers and do a fixed number of sweeps or
//! steps, so they do the same work. Only iDMRG starts from other random numbers.
//!
//! In DMRG, Lanczos may still stop a step earlier or later where rounding errors decide. For iDMRG it takes 20 steps each
//! time.

use num_complex::Complex64;
use std::time::Instant;
use tn_alg::ctmrg::ProjectorMethod;
use tn_alg::ops::{kron, sm, sp, sz};
use tn_alg::trg::ising_beta_critical;
use tn_alg::{AutoMpo, CtmConfig, CtmEnv, Dmrg, DmrgConfig, Hotrg, Idmrg, IdmrgConfig, IpepsSu, Mpo, Mps, SymDmrg};
use tn_alg::{SymMps, Tdvp, TdvpConfig, Tebd, TebdConfig, Trg, TrgConfig, bulk_w_heisenberg, double_layer};
use tn_alg::{heisenberg_rotated_bond, ising_tensor, symmetrize_mpo, two_site_gate};
use tn_core::Tensor;

/// A `_small` in the name is for bonds so small that calls and allocations count.
pub fn run(words: &[String]) {
    let chains = [(8usize, "_small"), (64, "")];
    for (chi, size) in chains {
        let (h, psi) = (heisenberg(32), random_state(32, chi));
        let cfg = DmrgConfig { max_bond_dim: chi, num_sweeps: 2, convergence_tol: 0.0, ..Default::default() };
        time_runs(words, &format!("alg_dmrg{size}"), || Dmrg::run(&h, &psi, &cfg).unwrap().energy);

        // From a product state, the bonds take some sweeps to grow.
        let h = symmetrize_mpo(&h, &[1, -1], 1e-12).unwrap();
        let neel: Vec<usize> = (0..32).map(|i| i % 2).collect();
        let psi = SymMps::<f64>::product_state(&[1, -1], &neel).unwrap();
        let cfg = DmrgConfig { num_sweeps: 4, ..cfg };
        time_runs(words, &format!("alg_sym_dmrg{size}"), || SymDmrg::run(&h, &psi, &cfg).unwrap().0);
    }
    for (chi, size) in [(8usize, "_small"), (32, "")] {
        let w = bulk_w_heisenberg(1.0, 1.0, 0.0);
        let cfg = IdmrgConfig {
            max_bond_dim: chi,
            max_sweeps: 20,
            convergence_tol: 0.0,
            lanczos_max_iter: 20,
            lanczos_tol: 0.0,
            ..Default::default()
        };
        time_runs(words, &format!("alg_idmrg{size}"), || Idmrg::run(&w, &cfg).unwrap().energy_per_site);

        let (l, psi) = (16, random_state(16, chi));
        let mut bond = &kron(&sz(), &sz()).unwrap() + &kron(&sp(), &sm()).unwrap().scale(0.5);
        bond = &bond + &kron(&sm(), &sp()).unwrap().scale(0.5);
        let bonds = vec![bond; l - 1];
        let cfg = TebdConfig { max_bond_dim: chi, svd_trunc_err: None };
        let h = heisenberg(l);
        time_runs(words, &format!("alg_tebd{size}"), || {
            h.expectation(&Tebd::evolve(&psi, &bonds, -0.05, 10, &cfg).unwrap()).unwrap()
        });

        let h = Mpo::from_sites((0..l).map(|k| complex(h.site(k))).collect()).unwrap();
        let psi = Mps::from_sites((0..l).map(|k| complex(psi.site(k))).collect()).unwrap();
        let tau = Complex64::new(0.0, -0.05);
        time_runs(words, &format!("alg_tdvp{size}"), || {
            h.expectation(&Tdvp::evolve(&h, &psi, tau, 1, &TdvpConfig::default()).unwrap()).unwrap().re
        });
    }

    let beta = ising_beta_critical();
    let site = ising_tensor(beta, 1.0).unwrap();
    for (chi, chi_2, size) in [(8usize, 8usize, "_small"), (40, 24, "")] {
        let cfg = TrgConfig { max_bond_dim: chi, num_steps: 10, svd_trunc_err: None };
        time_runs(words, &format!("alg_trg{size}"), || Trg::free_energy(&site, beta, &cfg).unwrap());
        let cfg = TrgConfig { max_bond_dim: chi_2, num_steps: 10, svd_trunc_err: None };
        time_runs(words, &format!("alg_hotrg{size}"), || Hotrg::free_energy(&site, beta, &cfg).unwrap());
    }

    // The bonds of the environment have dimension χ with `Svd` and `Eigh`, and D² with `SvdCorners`.
    for (d, chi, size) in [(2usize, 8usize, "_small"), (4, 32, "")] {
        let ipeps = near_product(d, 1);
        let layers = double_layer(&ipeps).unwrap();
        let methods =
            [(ProjectorMethod::Svd, "svd"), (ProjectorMethod::SvdCorners, "corners"), (ProjectorMethod::Eigh, "eigh")];
        for (projector, name) in methods {
            let cfg = CtmConfig {
                chi,
                max_iter: 10,
                min_iter: 10,
                conv_tol: 0.0,
                plateau_patience: 100,
                projector,
                ..Default::default()
            };
            time_runs(words, &format!("alg_ctm_{name}{size}"), || CtmEnv::converge(&layers, &cfg).unwrap().1.sv_diff);
        }

        let gate = two_site_gate(&heisenberg_rotated_bond(), -0.05).unwrap();
        let ones = vec![1.0; d];
        let start = IpepsSu {
            gamma_a: ipeps,
            gamma_b: near_product(d, 2),
            h_ab: ones.clone(),
            h_ba: ones.clone(),
            v_ab: ones.clone(),
            v_ba: ones,
        };
        time_runs(words, &format!("alg_simple_update{size}"), || {
            let mut state = start.clone();
            state.evolve(&gate, d, 10, 0.0).unwrap();
            state.h_ab[1]
        });
    }
}

/// Numbers in [-1, 1) that are the same in both versions, from the generator SplitMix64.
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

fn complex(t: &Tensor<f64>) -> Tensor<Complex64> {
    Tensor::from_vec(t.iter_logical().map(|x| Complex64::new(x, 0.0)).collect(), t.shape()).unwrap()
}

/// A chain of spins 1/2, with bonds of `chi`, or fewer near the ends.
fn random_state(l: usize, chi: usize) -> Mps<f64> {
    let bond = |k: usize| chi.min(1 << k.min(l - k).min(20));
    Mps::from_sites((0..l).map(|k| numbers(&[bond(k), 2, bond(k + 1)], k as u64)).collect()).unwrap()
}

/// An iPEPS tensor with all spins up and some noise.
fn near_product(d: usize, seed: u64) -> Tensor<f64> {
    let shape = [d, d, d, d, 2];
    let mut product = Tensor::<f64>::zeros(&shape);
    product.set(&[0; 5], 1.0).unwrap();
    &product + &numbers(&shape, seed).scale(0.1)
}

fn heisenberg(l: usize) -> Mpo<f64> {
    let mut sum = AutoMpo::<f64>::new(l, 2);
    for i in 0..l - 1 {
        sum.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
        sum.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
        sum.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
    }
    sum.build().unwrap()
}

/// Prints the least, the median and the greatest time in milliseconds, and what the run gives. After one run that isn't
/// timed, it takes from 3 to 200 samples, for about 5 seconds.
fn time_runs(words: &[String], name: &str, run: impl Fn() -> f64) {
    if !words.is_empty() && !words.iter().any(|word| name.contains(word.as_str())) {
        return;
    }
    let start = Instant::now();
    let mut result = run();
    let count = ((5.0 / start.elapsed().as_secs_f64()) as usize).clamp(3, 200);
    let mut samples: Vec<f64> = Vec::new();
    for _ in 0..count {
        let start = Instant::now();
        result = run();
        samples.push(start.elapsed().as_nanos() as f64 / 1e6);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let median = (samples[(count - 1) / 2] + samples[count / 2]) / 2.0;
    println!("{name}: median {median:.3} ms, range {:.3} to {:.3}, result {result:.10}", samples[0], samples[count - 1]);
}
