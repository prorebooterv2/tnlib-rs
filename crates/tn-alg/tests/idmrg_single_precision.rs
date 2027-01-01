//! iDMRG in single precision with small bonds. An exponentially decaying
//! interaction has a state of the MPO that leads to itself, so its environment
//! is a linear system for GMRES. For χ = 2 that has 4 unknowns, far fewer than
//! the 30 steps between GMRES's restarts.

use tn_alg::{Idmrg, IdmrgConfig, solve_left_env, solve_right_env};
use tn_core::{Tensor, tensordot};
use tn_linalg::qr;

/// `Σ_{i<j} λ^(j-i-1) Sz_i Sz_j`, for sites (wl, po, pi, wr).
fn exp_zz(lambda: f32) -> Tensor<f32> {
    let mut w = Tensor::<f32>::zeros(&[3, 2, 2, 3]);
    for (i, sz) in [0.5, -0.5].into_iter().enumerate() {
        for (from, to, x) in [
            (0, 0, 1.0),
            (1, 0, sz),
            (1, 1, lambda),
            (2, 1, sz),
            (2, 2, 1.0),
        ] {
            w.set(&[from, i, i, to], x).unwrap();
        }
    }
    w
}

#[test]
fn exponentially_decaying_zz() {
    for lambda in [0.1, 0.3, 0.5] {
        let config = IdmrgConfig {
            max_bond_dim: 2,
            convergence_tol: 1e-5,
            gmres_tol: 1e-5,
            ..Default::default()
        };
        let result = Idmrg::run(&exp_zz(lambda), &config).unwrap();
        // The ground state is the Néel state.
        let exact = -1.0 / (4.0 * (1.0 + lambda as f64));
        let error = (result.energy_per_site - exact).abs();
        assert!(error < 1e-5, "λ = {lambda}: off by {error:.1e}");
    }
}

#[test]
fn environments_of_random_sites() {
    let w = exp_zz(0.5);
    for chi in 1..=6 {
        for seed in 0..20 {
            // The columns of q are orthonormal, so this site is left-canonical.
            let g = Tensor::<f32>::rand_normal(&[2 * chi, chi], seed);
            let q = qr(&g).unwrap().q;
            let left_site = q.reshape(&[chi, 2, chi]).unwrap();
            let right_site = left_site.permute(&[2, 1, 0]).unwrap().contiguous();

            let l = solve_left_env(&left_site, &w, 1e-5).unwrap();
            let r = solve_right_env(&right_site, &w, 1e-5).unwrap();
            // The equation of the state 1 is x = Σ_s A_sᵀ (λ x + Sz_s) A_s.
            for (env, site, bond) in [(&l, &left_site, 0), (&r, &right_site, 2)] {
                let x = channel(env, 1);
                let mut want = Tensor::<f32>::zeros(&[chi, chi]);
                for (s, sz) in [0.5, -0.5].into_iter().enumerate() {
                    let a = matrix(site, s, bond);
                    let mut inner = x.scale(0.5);
                    for i in 0..chi {
                        let d = inner.get(&[i, i]).unwrap();
                        inner.set(&[i, i], d + sz).unwrap();
                    }
                    let half = tensordot(&a, &inner, &[0], &[0]).unwrap();
                    want = &want + &tensordot(&half, &a, &[1], &[0]).unwrap();
                }
                let off = (&x - &want).norm();
                assert!(off < 1e-4, "χ = {chi}, seed {seed}: off by {off:.1e}");
            }
        }
    }
}

/// The matrix (b, k) of an environment (b, w, k) for one `w`.
fn channel(env: &Tensor<f32>, at: usize) -> Tensor<f32> {
    let chi = env.shape()[0];
    let numbers = (0..chi * chi).map(|i| env.get(&[i / chi, at, i % chi]).unwrap());
    Tensor::from_vec(numbers.collect(), &[chi, chi]).unwrap()
}

/// The matrix of a site (l, s, r) for one `s`, with the axis `first` first.
fn matrix(site: &Tensor<f32>, s: usize, first: usize) -> Tensor<f32> {
    let chi = site.shape()[0];
    let numbers = (0..chi * chi).map(|i| {
        let (a, b) = (i / chi, i % chi);
        let at = if first == 0 { [a, s, b] } else { [b, s, a] };
        site.get(&at).unwrap()
    });
    Tensor::from_vec(numbers.collect(), &[chi, chi]).unwrap()
}
