//! Tensor renormalization group for 2D classical partition functions
//! (M16): Levin–Nave TRG and HOTRG on the square lattice, after tenax
//! `algorithms/trg.py` / `hotrg.py`.
//!
//! Site tensors carry legs (up, down, left, right). Both algorithms
//! coarse-grain the infinite lattice, tracking log Z per site as
//! Σₖ ln‖Tₖ‖∞ / 2^(k+1); we additionally close the final tensor with its
//! self-trace, ln(tr T)/2^steps, which tightens the finite-step tail
//! (deviation from tenax, which drops the boundary term).

use tn_core::scalar::{RealScalar, Scalar};
use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::{LinalgScalar, TruncationSpec, svd_truncated};

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// Local Boltzmann tensor T(u, d, l, r) of the 2D Ising model:
/// T = Σ_s √Q(u,s)·√Q(d,s)·√Q(l,s)·√Q(r,s) with Q(a,b) = exp(βJ·σ_a·σ_b)
/// and √Q the MATRIX square root, so bond contractions reproduce Q.
pub fn ising_tensor(beta: f64, j: f64) -> Result<Tensor<f64>, TnError> {
    let spins = [1.0f64, -1.0];
    let mut q = Tensor::<f64>::zeros(&[2, 2]);
    for a in 0..2 {
        for b in 0..2 {
            q.set(&[a, b], (beta * j * spins[a] * spins[b]).exp())?;
        }
    }
    let f = tn_linalg::eigh(&q)?;
    let mut sq = Tensor::<f64>::zeros(&[2, 2]);
    for a in 0..2 {
        for s in 0..2 {
            let mut acc = 0.0;
            for k in 0..2 {
                let lam = f.values.get(&[k]).unwrap().max(0.0).sqrt();
                acc += f.vectors.get(&[a, k]).unwrap() * lam * f.vectors.get(&[s, k]).unwrap();
            }
            sq.set(&[a, s], acc)?;
        }
    }
    let mut t = Tensor::<f64>::zeros(&[2, 2, 2, 2]);
    for u in 0..2 {
        for d in 0..2 {
            for l in 0..2 {
                for r in 0..2 {
                    let mut acc = 0.0;
                    for s in 0..2 {
                        acc += sq.get(&[u, s]).unwrap()
                            * sq.get(&[d, s]).unwrap()
                            * sq.get(&[l, s]).unwrap()
                            * sq.get(&[r, s]).unwrap();
                    }
                    t.set(&[u, d, l, r], acc)?;
                }
            }
        }
    }
    Ok(t)
}

/// Onsager's exact free energy per site of the square-lattice Ising model:
/// f = −(ln 2)/β − I/(2β) with I = (1/π)∫₀^π ln((A + √(A²−s²))/2) dt,
/// A = cosh²(2K) − sinh(2K)·cos t, K = βJ (inner integral analytic;
/// midpoint grid dodges the log singularity at criticality).
pub fn ising_free_energy_exact(beta: f64, j: f64) -> f64 {
    let k = beta * j;
    let c2 = (2.0 * k).cosh();
    let s2 = (2.0 * k).sinh();
    let n = 200_000usize;
    let dt = std::f64::consts::PI / n as f64;
    let mut integral = 0.0;
    for i in 0..n {
        let t = (i as f64 + 0.5) * dt;
        let a = c2 * c2 - s2 * t.cos();
        let disc = (a * a - s2 * s2).max(0.0);
        integral += ((a + disc.sqrt()) / 2.0).ln() * dt;
    }
    integral /= std::f64::consts::PI;
    -(2.0f64.ln()) / beta - integral / (2.0 * beta)
}

/// ∞-norm normalization: returns (T/‖T‖∞, ln ‖T‖∞).
fn max_abs_normalize<T: LinalgScalar>(t: &Tensor<T>) -> Result<(Tensor<T>, f64), TnError> {
    let mut mx = 0.0f64;
    for v in t.iter_logical() {
        mx = mx.max(RealScalar::to_f64(Scalar::abs_sq(v)));
    }
    let mx = mx.sqrt();
    if mx == 0.0 {
        return Err(err("cannot normalize an all-zero tensor"));
    }
    Ok((
        t.scale(T::from_real(<T as Scalar>::Real::from_f64(1.0 / mx))),
        mx.ln(),
    ))
}

/// Self-trace of a 4-leg site tensor over (u↔d, l↔r): Σ_{u,l} T(u,u,l,l).
fn self_trace<T: LinalgScalar>(t: &Tensor<T>) -> f64 {
    let (du, dl) = (t.shape()[0], t.shape()[2]);
    let mut acc = T::zero();
    for u in 0..du.min(t.shape()[1]) {
        for l in 0..dl.min(t.shape()[3]) {
            acc += t.get(&[u, u, l, l]).unwrap();
        }
    }
    RealScalar::to_f64(T::real(acc))
}

#[derive(Debug, Clone)]
pub struct TrgConfig {
    /// Maximum bond dimension χ.
    pub max_bond_dim: usize,
    /// Coarse-graining iterations (site count halves each step).
    pub num_steps: usize,
    /// Optional per-SVD relative truncation-error cap.
    pub svd_trunc_err: Option<f64>,
}

impl Default for TrgConfig {
    fn default() -> Self {
        TrgConfig {
            max_bond_dim: 16,
            num_steps: 30,
            svd_trunc_err: None,
        }
    }
}

/// Split (with √s absorbed both ways) along a leg grouping given by
/// `perm` (which pair of legs goes left). Returns (F_left, F_right):
/// F_left (x, y, k), F_right (k, z, w).
#[allow(clippy::type_complexity)]
fn split_sqrt<T: LinalgScalar>(
    t: &Tensor<T>,
    perm: &[usize; 4],
    spec: &TruncationSpec,
) -> Result<(Tensor<T>, Tensor<T>), TnError> {
    let p = t.permute(perm)?.contiguous();
    let (a, b, c, d) = (p.shape()[0], p.shape()[1], p.shape()[2], p.shape()[3]);
    let f = svd_truncated(&p.reshape(&[a * b, c * d])?, spec)?;
    let chi = f.s.len();
    let mut sqrt_s = Tensor::<T>::zeros(&[chi, chi]);
    for i in 0..chi {
        let v = RealScalar::to_f64(f.s.get(&[i]).unwrap()).max(0.0).sqrt();
        sqrt_s.set(&[i, i], T::from_real(<T as Scalar>::Real::from_f64(v)))?;
    }
    let fl = tn_core::matmul(&f.u, &sqrt_s)?.reshape(&[a, b, chi])?;
    let fr = tn_core::matmul(&sqrt_s, &f.vh)?.reshape(&[chi, c, d])?;
    Ok((fl, fr))
}

pub struct Trg;

impl Trg {
    /// Levin–Nave TRG: returns ln Z per site for the infinite lattice
    /// tiled with `t0` (u, d, l, r).
    pub fn log_z_per_site<T: LinalgScalar>(
        t0: &Tensor<T>,
        cfg: &TrgConfig,
    ) -> Result<f64, TnError> {
        if t0.shape().len() != 4 {
            return Err(err("TRG needs a 4-leg site tensor (u, d, l, r)"));
        }
        let spec = TruncationSpec {
            max_singular_values: Some(cfg.max_bond_dim),
            max_truncation_err: cfg.svd_trunc_err,
            normalize: false,
        };
        let (mut t, ln0) = max_abs_normalize(t0)?;
        let mut log_z = ln0;
        for step in 0..cfg.num_steps {
            // A-split (u,l | d,r) → FA1(u,l,k)·FA2(k,d,r);
            // B-split (u,r | d,l) → FB1(u,r,m)·FB2(m,d,l).
            // Plaquette (derived; sites B, A, A, B on its four corners):
            //   FB1.r↔FA1.l   FA1.u↔FB2.d   FB2.l↔FA2.r   FA2.d↔FB1.u
            // Coarse legs: up = m′ (FB2), down = m (FB1), left = k′ (FA2),
            // right = k (FA1).
            let (fa1, fa2) = split_sqrt(&t, &[0, 2, 1, 3], &spec)?;
            let (fb1, fb2) = split_sqrt(&t, &[0, 3, 1, 2], &spec)?;
            let t1 = tensordot(&fb1, &fa1, &[1], &[1])?; // (u, m, U, k)
            let t2 = tensordot(&fa2, &fb2, &[2], &[2])?; // (k', d, m', D)
            // contract FA1.u(U)↔FB2.d(D) and FB1.u(u)↔FA2.d(d)
            let tn = tensordot(&t1, &t2, &[0, 2], &[1, 3])?; // (m, k, k', m')
            let tn = tn.permute(&[3, 0, 2, 1])?.contiguous(); // (u, d, l, r)
            let (tt, ln) = max_abs_normalize(&tn)?;
            t = tt;
            log_z += ln / 2.0f64.powi(step as i32 + 1);
        }
        let tr = self_trace(&t);
        if tr > 0.0 {
            log_z += tr.ln() / 2.0f64.powi(cfg.num_steps as i32);
        }
        Ok(log_z)
    }

    /// Free energy per site: f = −(ln Z / N) / β.
    pub fn free_energy<T: LinalgScalar>(
        t0: &Tensor<T>,
        beta: f64,
        cfg: &TrgConfig,
    ) -> Result<f64, TnError> {
        Ok(-Self::log_z_per_site(t0, cfg)? / beta)
    }
}

/// Projector for a paired leg from its HOSVD environment
/// ρ(x1 x2, x1′ x2′) = Σ_kk′ B1(x1,k,x1′,k′)·B2(x2,k,x2′,k′):
/// top-χ eigenvectors of ρ, plus the discarded spectral weight.
fn hosvd_projector<T: LinalgScalar>(
    b1: &Tensor<T>,
    b2: &Tensor<T>,
    chi_max: usize,
) -> Result<(Tensor<T>, f64), TnError> {
    let rho = tensordot(b1, b2, &[1, 3], &[1, 3])?; // (x1, x1', x2, x2')
    let rho = rho.permute(&[0, 2, 1, 3])?.contiguous(); // (x1, x2, x1', x2')
    let (c1, c2) = (rho.shape()[0], rho.shape()[1]);
    let n = c1 * c2;
    let f = tn_linalg::eigh(&rho.reshape(&[n, n])?)?; // ascending
    let chi = chi_max.min(n);
    let mut p = Tensor::<T>::zeros(&[n, chi]);
    for a in 0..chi {
        for i in 0..n {
            p.set(&[i, a], f.vectors.get(&[i, n - 1 - a]).unwrap())?;
        }
    }
    let mut discarded = 0.0;
    for i in 0..n - chi {
        discarded += RealScalar::to_f64(f.values.get(&[i]).unwrap()).max(0.0);
    }
    Ok((p.reshape(&[c1, c2, chi])?, discarded))
}

pub struct Hotrg;

impl Hotrg {
    /// One horizontal step: merge left–right neighbors over their shared
    /// bond and truncate the paired (u, U) and (d, D) legs with the
    /// better-conditioned of the up/down HOSVD projectors (Xie et al.).
    /// The contraction chain is χ⁵-bounded — the merged χ⁶ tensor is
    /// never materialized.
    fn step_horizontal<T: LinalgScalar>(
        t: &Tensor<T>,
        chi_max: usize,
    ) -> Result<Tensor<T>, TnError> {
        // up-pair environment: B1 = Σ_{d,l} T(u1,d,l,k)·T*(u1',d,l,k'),
        //                       B2 = Σ_{d,r} T(u2,d,k,r)·T*(u2',d,k',r)
        let b1u = tensordot(t, &t.conj(), &[1, 2], &[1, 2])?; // (u1, k, u1', k')
        let b2u = tensordot(t, &t.conj(), &[1, 3], &[1, 3])?; // (u2, k, u2', k')
        let (pu, eu) = hosvd_projector(&b1u, &b2u, chi_max)?;
        // down-pair environment
        let b1d = tensordot(t, &t.conj(), &[0, 2], &[0, 2])?; // (d1, k, d1', k')
        let b2d = tensordot(t, &t.conj(), &[0, 3], &[0, 3])?; // (d2, k, d2', k')
        let (pd, ed) = hosvd_projector(&b1d, &b2d, chi_max)?;
        // P·P† on the bond keeps the legs that P was made for if P̄ goes
        // there and P to the other end. Below, P̄ goes to the up legs, so
        // the projector of the down legs has to be conjugated.
        let p = if eu <= ed { pu } else { pd.conj() };

        // χ⁵ chain over merged T(u1,d1,l,k)·T(u2,d2,k,r)
        let x = tensordot(&p.conj(), t, &[0], &[0])?; // (u2, a, d1, l, k)
        let y = tensordot(&x, t, &[0, 4], &[0, 2])?; // (a, d1, l, d2, r)
        let z = tensordot(&y, &p, &[1, 3], &[0, 1])?; // (a, l, r, b)
        Ok(z.permute(&[0, 3, 1, 2])?.contiguous()) // (a, b, l, r) = (u, d, l, r)
    }

    /// One vertical step: merge up–down neighbors, truncate (l, L)/(r, R).
    fn step_vertical<T: LinalgScalar>(t: &Tensor<T>, chi_max: usize) -> Result<Tensor<T>, TnError> {
        // left-pair environment over the merged pair T(u,k,l1,r1)·T(k,d,l2,r2)
        let b1l = tensordot(t, &t.conj(), &[0, 3], &[0, 3])?; // (k, l1, k', l1')
        let b1l = b1l.permute(&[1, 0, 3, 2])?.contiguous(); // (l1, k, l1', k')
        let b2l = tensordot(t, &t.conj(), &[1, 3], &[1, 3])?; // (k, l2, k', l2')
        let b2l = b2l.permute(&[1, 0, 3, 2])?.contiguous();
        let (pl, el) = hosvd_projector(&b1l, &b2l, chi_max)?;
        // right-pair environment
        let b1r = tensordot(t, &t.conj(), &[0, 2], &[0, 2])?; // (k, r1, k', r1')
        let b1r = b1r.permute(&[1, 0, 3, 2])?.contiguous();
        let b2r = tensordot(t, &t.conj(), &[1, 2], &[1, 2])?; // (k, r2, k', r2')
        let b2r = b2r.permute(&[1, 0, 3, 2])?.contiguous();
        let (pr, er) = hosvd_projector(&b1r, &b2r, chi_max)?;
        // as in `step_horizontal`: P̄ goes to the left legs below
        let p = if el <= er { pl } else { pr.conj() };

        // χ⁵ chain over merged T(u,k,l1,r1)·T(k,d,l2,r2)
        let x = tensordot(&p.conj(), t, &[0], &[2])?; // (l2, a, u, k, r1)
        let y = tensordot(&x, t, &[0, 3], &[2, 0])?; // (a, u, r1, d, r2)
        let z = tensordot(&y, &p, &[2, 4], &[0, 1])?; // (a, u, d, b)
        Ok(z.permute(&[1, 2, 0, 3])?.contiguous()) // (u, d, a, b) = (u, d, l, r)
    }

    /// Alternating-direction HOTRG: ln Z per site.
    pub fn log_z_per_site<T: LinalgScalar>(
        t0: &Tensor<T>,
        cfg: &TrgConfig,
    ) -> Result<f64, TnError> {
        if t0.shape().len() != 4 {
            return Err(err("HOTRG needs a 4-leg site tensor (u, d, l, r)"));
        }
        let (mut t, ln0) = max_abs_normalize(t0)?;
        let mut log_z = ln0;
        for step in 0..cfg.num_steps {
            let tn = if step % 2 == 0 {
                Self::step_horizontal(&t, cfg.max_bond_dim)?
            } else {
                Self::step_vertical(&t, cfg.max_bond_dim)?
            };
            let (tt, ln) = max_abs_normalize(&tn)?;
            t = tt;
            log_z += ln / 2.0f64.powi(step as i32 + 1);
        }
        let tr = self_trace(&t);
        if tr > 0.0 {
            log_z += tr.ln() / 2.0f64.powi(cfg.num_steps as i32);
        }
        Ok(log_z)
    }

    /// Free energy per site: f = −(ln Z / N) / β.
    pub fn free_energy<T: LinalgScalar>(
        t0: &Tensor<T>,
        beta: f64,
        cfg: &TrgConfig,
    ) -> Result<f64, TnError> {
        Ok(-Self::log_z_per_site(t0, cfg)? / beta)
    }
}

pub fn ising_beta_critical() -> f64 {
    (1.0 + 2.0f64.sqrt()).ln() / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::in_complex_bases;

    #[test]
    fn ising_tensor_reproduces_2x2_torus_partition_function() {
        let beta = 0.4;
        let t = ising_tensor(beta, 1.0).unwrap();
        // TN on the 2×2 torus: 4 site tensors; every horizontal and
        // vertical pair is doubly connected by periodic wrap-around.
        // Contract with einsum-style tensordots:
        // sites s00(u0,d0,l0,r0) s01(u1,d1,r0,l0)... build directly:
        let mut z_tn = 0.0;
        for u0 in 0..2 {
            for d0 in 0..2 {
                for l0 in 0..2 {
                    for r0 in 0..2 {
                        for u1 in 0..2 {
                            for d1 in 0..2 {
                                // s00 legs (u0,d0,l0,r0); s01 legs (u1,d1,r0,l0)
                                // s10 legs (d0,u0,l1=?,r1=?) — sum internal l1,r1
                                for l1 in 0..2 {
                                    for r1 in 0..2 {
                                        z_tn += t.get(&[u0, d0, l0, r0]).unwrap()
                                            * t.get(&[u1, d1, r0, l0]).unwrap()
                                            * t.get(&[d0, u0, l1, r1]).unwrap()
                                            * t.get(&[d1, u1, r1, l1]).unwrap();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // brute force over 4 spins on the 2×2 torus (8 bonds, doubled edges)
        let s = [1.0f64, -1.0];
        let mut z_bf = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                for c in 0..2 {
                    for d in 0..2 {
                        let (sa, sb, sc, sd) = (s[a], s[b], s[c], s[d]);
                        // horizontal: (a-b) ×2, (c-d) ×2; vertical: (a-c) ×2, (b-d) ×2
                        let e = 2.0 * (sa * sb + sc * sd + sa * sc + sb * sd);
                        z_bf += (beta * e).exp();
                    }
                }
            }
        }
        assert!(
            (z_tn - z_bf).abs() < 1e-10 * z_bf,
            "TN Z = {z_tn}, brute force = {z_bf}"
        );
    }

    #[test]
    fn onsager_reference_matches_catalan_constant_at_criticality() {
        let bc = ising_beta_critical();
        // ln Z/N at criticality = ln 2 / 2 + 2G/π (G = Catalan's constant)
        let catalan = 0.915_965_594_177_219_f64;
        let expected = 2.0f64.ln() / 2.0 + 2.0 * catalan / std::f64::consts::PI;
        let f = ising_free_energy_exact(bc, 1.0);
        let log_z = -bc * f;
        assert!(
            (log_z - expected).abs() < 1e-9,
            "log Z/N = {log_z}, exact = {expected}"
        );
    }

    #[test]
    fn trg_matches_onsager_chi8() {
        let cfg = TrgConfig {
            max_bond_dim: 8,
            num_steps: 30,
            svd_trunc_err: None,
        };
        for (beta, tol) in [
            (1.0 / 3.0, 1e-4),
            (0.5, 2e-5), // chi=8 floors; the ignore-gated AC runs chi=40
            (ising_beta_critical(), 5e-4),
        ] {
            let t = ising_tensor(beta, 1.0).unwrap();
            let f = Trg::free_energy(&t, beta, &cfg).unwrap();
            let exact = ising_free_energy_exact(beta, 1.0);
            let errv = (f - exact).abs();
            println!(
                "TRG chi=8 beta={beta:.6}: f = {f:.10}, exact = {exact:.10}, err = {errv:.2e}"
            );
            assert!(
                errv < tol,
                "beta = {beta}: err {errv:.2e} exceeds {tol:.0e}"
            );
        }
    }

    #[test]
    fn hotrg_matches_onsager_chi8() {
        let cfg = TrgConfig {
            max_bond_dim: 8,
            num_steps: 30,
            svd_trunc_err: None,
        };
        for (beta, tol) in [
            (1.0 / 3.0, 2e-6),
            (0.5, 1e-5), // ordered-phase floor at chi=8
            (ising_beta_critical(), 1e-3),
        ] {
            let t = ising_tensor(beta, 1.0).unwrap();
            let f = Hotrg::free_energy(&t, beta, &cfg).unwrap();
            let exact = ising_free_energy_exact(beta, 1.0);
            let errv = (f - exact).abs();
            println!(
                "HOTRG chi=8 beta={beta:.6}: f = {f:.10}, exact = {exact:.10}, err = {errv:.2e}"
            );
            assert!(
                errv < tol,
                "beta = {beta}: err {errv:.2e} exceeds {tol:.0e}"
            );
        }
    }

    /// A change of basis on the bonds keeps the free energy, but makes the
    /// site complex, which tests where the isometries are conjugated.
    #[test]
    fn complex_bond_bases_keep_the_free_energy() {
        let cfg = TrgConfig {
            max_bond_dim: 8,
            num_steps: 20,
            svd_trunc_err: None,
        };
        for beta in [0.3, 0.44, 0.5] {
            let t = ising_tensor(beta, 1.0).unwrap();
            let trg = Trg::free_energy(&t, beta, &cfg).unwrap();
            let hotrg = Hotrg::free_energy(&t, beta, &cfg).unwrap();
            for seed in 0..4 {
                let c = in_complex_bases(&t, seed);
                let trg_c = Trg::free_energy(&c, beta, &cfg).unwrap();
                let hotrg_c = Hotrg::free_energy(&c, beta, &cfg).unwrap();
                println!(
                    "beta={beta} seed={seed}: TRG {trg:.10} {trg_c:.10}, HOTRG {hotrg:.10} {hotrg_c:.10}"
                );
                assert!((trg_c - trg).abs() < 1e-10, "TRG: {trg_c} vs {trg}");
                assert!(
                    (hotrg_c - hotrg).abs() < 1e-10,
                    "HOTRG: {hotrg_c} vs {hotrg}"
                );
            }
        }
    }

    /// Roadmap AC: free energy vs Onsager ≤ 1e-6 at three temperatures,
    /// for BOTH algorithms (TRG χ=32, HOTRG χ=24).
    #[test]
    #[ignore = "heavy: run with --release -- --ignored"]
    fn trg_hotrg_roadmap_ac_three_temperatures() {
        let temps = [1.0 / 3.0, 0.5, ising_beta_critical()];
        let trg_cfg = TrgConfig {
            max_bond_dim: 40, // TRG needs more than HOTRG at criticality
            num_steps: 40,
            svd_trunc_err: None,
        };
        let hotrg_cfg = TrgConfig {
            max_bond_dim: 24,
            num_steps: 40,
            svd_trunc_err: None,
        };
        for &beta in &temps {
            let t = ising_tensor(beta, 1.0).unwrap();
            let exact = ising_free_energy_exact(beta, 1.0);
            let f_trg = Trg::free_energy(&t, beta, &trg_cfg).unwrap();
            let f_hotrg = Hotrg::free_energy(&t, beta, &hotrg_cfg).unwrap();
            let (e1, e2) = ((f_trg - exact).abs(), (f_hotrg - exact).abs());
            println!(
                "beta={beta:.6}: TRG err = {e1:.2e}, HOTRG err = {e2:.2e} (exact f = {exact:.10})"
            );
            assert!(e1 < 1e-6, "TRG beta = {beta}: err {e1:.2e} exceeds 1e-6");
            assert!(e2 < 1e-6, "HOTRG beta = {beta}: err {e2:.2e} exceeds 1e-6");
        }
    }
}
