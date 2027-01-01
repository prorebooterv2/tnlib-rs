//! One-site TDVP (M14): symmetric left→right→left sweep integrator
//! (Haegeman et al. 2016). Each site tensor evolves forward by τ/2 under
//! its one-site effective Hamiltonian; each zero-site center evolves
//! backward by τ/2 — the Lie–Trotter splitting of the tangent-space
//! projector. Bond dimensions are FIXED by the 1-site scheme: start from
//! a state whose manifold can carry the dynamics (e.g. grow bonds with a
//! few TEBD steps first, or start full-rank).
//!
//! τ is generic: real time is τ = −i·dt (complex scalars), imaginary
//! time τ = −dt (any scalar; the state is renormalized every step).

use tn_core::scalar::{RealScalar, Scalar};
use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::{LinalgScalar, LinearOp, lanczos_expm};

use crate::dmrg::{EffH1, absorb_left, absorb_right};
use crate::mpo::Mpo;
use crate::mps::Mps;

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// Zero-site effective Hamiltonian over bond center matrices C(kl, kr).
struct EffH0<'a, T: LinalgScalar> {
    l: &'a Tensor<T>,
    r: &'a Tensor<T>,
}

impl<'a, T: LinalgScalar> LinearOp<T> for EffH0<'a, T> {
    type V = Tensor<T>;
    fn matvec(&self, c: &Tensor<T>) -> Tensor<T> {
        let x = tensordot(self.l, c, &[2], &[0]).unwrap(); // (b,w,kr)
        tensordot(&x, self.r, &[1, 2], &[1, 2]).unwrap() // (b,br)
    }
}

#[derive(Debug, Clone)]
pub struct TdvpConfig {
    pub lanczos_max_iter: usize,
    pub lanczos_tol: f64,
}

impl Default for TdvpConfig {
    fn default() -> Self {
        TdvpConfig {
            lanczos_max_iter: 30,
            lanczos_tol: 1e-12,
        }
    }
}

pub struct Tdvp;

impl Tdvp {
    /// Evolve by `n_steps` symmetric 1-site TDVP steps of exp(τ·H) each.
    /// Global integrator error is O(τ²) per unit time.
    pub fn evolve<T: LinalgScalar>(
        mpo: &Mpo<T>,
        psi0: &Mps<T>,
        tau: T,
        n_steps: usize,
        cfg: &TdvpConfig,
    ) -> Result<Mps<T>, TnError> {
        let l = psi0.n_sites();
        if mpo.n_sites() != l {
            return Err(err("MPO/MPS site count mismatch"));
        }
        if l < 2 {
            return Err(err("1-site TDVP needs at least two sites"));
        }
        let half = tau * T::from_real(<T as Scalar>::Real::from_f64(0.5));
        let back = T::zero() - half;

        let mut psi = psi0.clone();
        psi.canonicalize_right()?;
        psi.normalize()?;

        let triv = Tensor::<T>::ones(&[1, 1, 1]);
        let mut renv: Vec<Tensor<T>> = vec![triv.clone(); l + 1];
        for k in (1..l).rev() {
            renv[k] = absorb_right(&renv[k + 1], psi.site(k), mpo.site(k))?;
        }
        let mut lenv: Vec<Tensor<T>> = vec![triv.clone(); l + 1];

        for _ in 0..n_steps {
            // left → right half step
            for k in 0..l {
                let op = EffH1 {
                    l: &lenv[k],
                    w: mpo.site(k),
                    r: &renv[k + 1],
                };
                let a = lanczos_expm(
                    &op,
                    psi.site(k),
                    half,
                    cfg.lanczos_max_iter,
                    cfg.lanczos_tol,
                )?;
                if k + 1 < l {
                    let (dl, d, dr) = (a.shape()[0], a.shape()[1], a.shape()[2]);
                    let f = tn_linalg::qr(&a.reshape(&[dl * d, dr])?)?;
                    let chi = f.q.shape()[1];
                    *psi.site_mut_internal(k) = f.q.reshape(&[dl, d, chi])?;
                    lenv[k + 1] = absorb_left(&lenv[k], psi.site(k), mpo.site(k))?;
                    let op0 = EffH0 {
                        l: &lenv[k + 1],
                        r: &renv[k + 1],
                    };
                    let c = lanczos_expm(&op0, &f.r, back, cfg.lanczos_max_iter, cfg.lanczos_tol)?;
                    *psi.site_mut_internal(k + 1) = tensordot(&c, psi.site(k + 1), &[1], &[0])?;
                } else {
                    *psi.site_mut_internal(k) = a;
                }
            }
            // right → left half step
            for k in (0..l).rev() {
                let op = EffH1 {
                    l: &lenv[k],
                    w: mpo.site(k),
                    r: &renv[k + 1],
                };
                let a = lanczos_expm(
                    &op,
                    psi.site(k),
                    half,
                    cfg.lanczos_max_iter,
                    cfg.lanczos_tol,
                )?;
                if k > 0 {
                    // split A = C·B with B a right isometry (as in
                    // canonicalize_right): qr(Aᴴ) = Q·L ⇒ B = Qᴴ, C = Lᴴ.
                    let (dl, d, dr) = (a.shape()[0], a.shape()[1], a.shape()[2]);
                    let m = a.reshape(&[dl, d * dr])?;
                    let f = tn_linalg::qr(&m.conj().t().contiguous())?;
                    let chi = f.q.shape()[1];
                    *psi.site_mut_internal(k) =
                        f.q.conj().t().contiguous().reshape(&[chi, d, dr])?;
                    renv[k] = absorb_right(&renv[k + 1], psi.site(k), mpo.site(k))?;
                    let c = f.r.conj().t().contiguous(); // (dl, chi)
                    let op0 = EffH0 {
                        l: &lenv[k],
                        r: &renv[k],
                    };
                    let c = lanczos_expm(&op0, &c, back, cfg.lanczos_max_iter, cfg.lanczos_tol)?;
                    *psi.site_mut_internal(k - 1) = tensordot(psi.site(k - 1), &c, &[2], &[0])?;
                } else {
                    *psi.site_mut_internal(k) = a;
                }
            }
            psi.normalize()?;
        }
        Ok(psi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpo::AutoMpo;
    use crate::ops::{sm, sp, sz};
    use num_complex::Complex64;

    fn cplx(t: &Tensor<f64>) -> Tensor<Complex64> {
        let data: Vec<Complex64> = t.iter_logical().map(|v| Complex64::new(v, 0.0)).collect();
        Tensor::from_vec(data, t.shape()).unwrap()
    }

    fn heisenberg_mpo_c(l: usize) -> Mpo<Complex64> {
        let (z, p, m) = (cplx(&sz()), cplx(&sp()), cplx(&sm()));
        let one = Complex64::new(1.0, 0.0);
        let half = Complex64::new(0.5, 0.0);
        let mut auto = AutoMpo::<Complex64>::new(l, 2);
        for i in 0..l - 1 {
            auto.add_term(one, &[(i, &z), (i + 1, &z)]).unwrap();
            auto.add_term(half, &[(i, &p), (i + 1, &m)]).unwrap();
            auto.add_term(half, &[(i, &m), (i + 1, &p)]).unwrap();
        }
        auto.build().unwrap()
    }

    /// Full-rank start ⇒ the tangent projector is the identity and any
    /// deviation from exact evolution is pure integrator error, O(dt²).
    #[test]
    fn tdvp_quench_matches_exact_evolution() {
        let l = 6;
        let (dt, n_steps) = (0.01, 20); // t = 0.2
        let mpo = heisenberg_mpo_c(l);
        let mut psi0 = Mps::<Complex64>::random(l, 2, 8, 42).unwrap();
        psi0.normalize().unwrap();

        // exact: ψ(t) = V·exp(−i·w·t)·Vᴴ·ψ(0)
        let h = mpo.to_dense().unwrap();
        let f = tn_linalg::eigh(&h).unwrap();
        let v0 = psi0.to_dense().unwrap();
        let n = v0.shape()[0];
        let t = dt * n_steps as f64;
        let mut coeff = vec![Complex64::new(0.0, 0.0); n];
        for (j, cj) in coeff.iter_mut().enumerate() {
            let mut acc = Complex64::new(0.0, 0.0);
            for i in 0..n {
                acc += f.vectors.get(&[i, j]).unwrap().conj() * v0.get(&[i]).unwrap();
            }
            let w = RealScalar::to_f64(f.values.get(&[j]).unwrap());
            *cj = acc * Complex64::new(0.0, -w * t).exp();
        }
        let mut exact = vec![Complex64::new(0.0, 0.0); n];
        for (i, e) in exact.iter_mut().enumerate() {
            for (j, c) in coeff.iter().enumerate() {
                *e += f.vectors.get(&[i, j]).unwrap() * c;
            }
        }

        let e_start = mpo.expectation(&psi0).unwrap().re;
        let tau = Complex64::new(0.0, -dt);
        let psi = Tdvp::evolve(&mpo, &psi0, tau, n_steps, &TdvpConfig::default()).unwrap();
        let e_end = mpo.expectation(&psi).unwrap().re;

        let dv = psi.to_dense().unwrap();
        let mut ip = Complex64::new(0.0, 0.0);
        for (i, e) in exact.iter().enumerate() {
            ip += e.conj() * dv.get(&[i]).unwrap();
        }
        let fid = ip.norm();
        println!(
            "TDVP L={l} t={t}: fidelity deficit = {:.2e}, energy drift = {:.2e}",
            1.0 - fid,
            (e_end - e_start).abs()
        );
        assert!(fid > 1.0 - 1e-8, "fidelity {fid} too low");
        assert!(
            (e_end - e_start).abs() < 1e-9,
            "TDVP must conserve energy for time-independent H"
        );
    }
}
