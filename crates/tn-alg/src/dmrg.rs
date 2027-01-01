//! Finite-size DMRG (dense arm): 2-site sweeps with truncated-SVD gauge
//! moves and an optional 1-site refinement pass. Effective-Hamiltonian
//! matvecs are chained tensordots; ground solves use Lanczos (M11).

use tn_core::scalar::{RealScalar, Scalar};
use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::{LinalgScalar, LinearOp, TruncationSpec, lanczos_ground, svd_truncated};

use crate::mpo::Mpo;
use crate::mps::Mps;
use crate::observe::{BondUpdate, DmrgEvent};

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// (energy, spectrum, truncation error, ⟨Sz⟩ pair, ⟨Sx⟩ pair).
type ObsBond = (f64, Vec<f64>, f64, Option<(f64, f64)>, Option<(f64, f64)>);

#[derive(Debug, Clone)]
pub struct DmrgConfig {
    /// Maximum bond dimension χ.
    pub max_bond_dim: usize,
    /// Full left–right sweep cycles.
    pub num_sweeps: usize,
    /// Stop early when the per-sweep energy change drops below this.
    pub convergence_tol: f64,
    pub lanczos_max_iter: usize,
    pub lanczos_tol: f64,
    /// Optional per-SVD relative truncation-error cap (tenax semantics).
    pub svd_trunc_err: Option<f64>,
}

impl Default for DmrgConfig {
    fn default() -> Self {
        DmrgConfig {
            max_bond_dim: 32,
            num_sweeps: 10,
            convergence_tol: 1e-10,
            lanczos_max_iter: 60,
            lanczos_tol: 1e-12,
            svd_trunc_err: None,
        }
    }
}

#[derive(Debug)]
pub struct DmrgResult<T: Scalar> {
    pub energy: f64,
    pub energies_per_sweep: Vec<f64>,
    pub mps: Mps<T>,
}

/// ⟨O⟩ on both sites of a normalized 2-site theta (kl, p1, p2, kr),
/// for a real (d, d) operator matrix; returns (⟨O₁⟩, ⟨O₂⟩).
pub(crate) fn theta_site_obs<T: LinalgScalar>(
    theta: &Tensor<T>,
    op: &Tensor<f64>,
) -> Result<(f64, f64), TnError> {
    let d = theta.shape()[1];
    let mut o = Tensor::<T>::zeros(&[d, d]);
    for i in 0..d {
        for j in 0..d {
            o.set(
                &[i, j],
                T::from_real(<T as Scalar>::Real::from_f64(op.get(&[i, j]).unwrap())),
            )?;
        }
    }
    let bra = theta.conj();
    // site 1: contract p1 with O
    let x = tensordot(theta, &o, &[1], &[1])?; // (kl, p2, kr, p1')
    let v1 = tensordot(&bra, &x, &[0, 1, 2, 3], &[0, 3, 1, 2])?;
    // site 2
    let y = tensordot(theta, &o, &[2], &[1])?; // (kl, p1, kr, p2')
    let v2 = tensordot(&bra, &y, &[0, 1, 2, 3], &[0, 1, 3, 2])?;
    Ok((
        RealScalar::to_f64(T::real(v1.get(&[]).unwrap())),
        RealScalar::to_f64(T::real(v2.get(&[]).unwrap())),
    ))
}

/// Absorb one site into a left environment E(b, w, k) → E'(b', w', k').
pub(crate) fn absorb_left<T: LinalgScalar>(
    e: &Tensor<T>,
    a: &Tensor<T>,
    w: &Tensor<T>,
) -> Result<Tensor<T>, TnError> {
    let t1 = tensordot(e, &a.conj(), &[0], &[0])?; // (w,k,pb,b')
    let t2 = tensordot(&t1, w, &[0, 2], &[0, 1])?; // (k,b',pi,w')
    tensordot(&t2, a, &[0, 2], &[0, 1]) // (b',w',k')
}

/// Absorb one site into a right environment E(b, w, k) → E'(b', w', k')
/// (legs face LEFT: bra/mpo/ket bonds on the left of the absorbed site).
pub(crate) fn absorb_right<T: LinalgScalar>(
    e: &Tensor<T>,
    a: &Tensor<T>,
    w: &Tensor<T>,
) -> Result<Tensor<T>, TnError> {
    let t1 = tensordot(&a.conj(), e, &[2], &[0])?; // (b,pb,w,k)
    let t2 = tensordot(&t1, w, &[1, 2], &[1, 3])?; // (b,k,w',pi) [w': left mpo bond]
    let t3 = tensordot(&t2, a, &[1, 3], &[2, 1])?; // (b,w',k')
    Ok(t3)
}

/// Two-site effective Hamiltonian as a LinearOp over rank-4 theta tensors.
pub(crate) struct EffH2<'a, T: LinalgScalar> {
    pub(crate) l: &'a Tensor<T>,
    pub(crate) w1: &'a Tensor<T>,
    pub(crate) w2: &'a Tensor<T>,
    pub(crate) r: &'a Tensor<T>,
}

impl<'a, T: LinalgScalar> LinearOp<T> for EffH2<'a, T> {
    type V = Tensor<T>;
    fn matvec(&self, theta: &Tensor<T>) -> Tensor<T> {
        // theta (kl, p1, p2, kr)
        let x = tensordot(self.l, theta, &[2], &[0]).unwrap(); // (b,w,p1,p2,kr)
        let x = tensordot(&x, self.w1, &[1, 2], &[0, 2]).unwrap(); // (b,p2,kr,po1,w')
        let x = tensordot(&x, self.w2, &[4, 1], &[0, 2]).unwrap(); // (b,kr,po1,po2,w'')
        tensordot(&x, self.r, &[1, 4], &[2, 1]).unwrap() // (b,po1,po2,br)
    }
}

/// One-site effective Hamiltonian over rank-3 site tensors.
pub(crate) struct EffH1<'a, T: LinalgScalar> {
    pub(crate) l: &'a Tensor<T>,
    pub(crate) w: &'a Tensor<T>,
    pub(crate) r: &'a Tensor<T>,
}

impl<'a, T: LinalgScalar> LinearOp<T> for EffH1<'a, T> {
    type V = Tensor<T>;
    fn matvec(&self, a: &Tensor<T>) -> Tensor<T> {
        let x = tensordot(self.l, a, &[2], &[0]).unwrap(); // (b,w,p,kr)
        let x = tensordot(&x, self.w, &[1, 2], &[0, 2]).unwrap(); // (b,kr,po,w')
        tensordot(&x, self.r, &[1, 3], &[2, 1]).unwrap() // (b,po,br)
    }
}

pub struct Dmrg;

impl Dmrg {
    /// Two-site ground-state DMRG. The MPS is right-canonicalized first;
    /// sweeps optimize bonds left→right→left with truncated-SVD moves.
    pub fn run<T: LinalgScalar + tn_core::tensor::RandomScalar>(
        mpo: &Mpo<T>,
        psi0: &Mps<T>,
        cfg: &DmrgConfig,
    ) -> Result<DmrgResult<T>, TnError> {
        Self::run_observed(mpo, psi0, cfg, &mut |_| true)
    }

    /// Like [`Dmrg::run`], but emits a [`DmrgEvent`] per elementary update.
    /// The observer may BLOCK (animation pacing) and returns `false` to
    /// abort the run cleanly (the state optimized so far is returned).
    pub fn run_observed<T: LinalgScalar + tn_core::tensor::RandomScalar>(
        mpo: &Mpo<T>,
        psi0: &Mps<T>,
        cfg: &DmrgConfig,
        obs: &mut dyn FnMut(DmrgEvent) -> bool,
    ) -> Result<DmrgResult<T>, TnError> {
        let l = psi0.n_sites();
        if mpo.n_sites() != l {
            return Err(err("MPO/MPS site count mismatch"));
        }
        if l < 2 {
            return Err(err("2-site DMRG needs at least two sites"));
        }
        let mut psi = psi0.clone();
        psi.canonicalize_right()?;
        psi.normalize()?;

        // Right environments R[k] for k = 0..l (R[l] trivial): built once,
        // updated incrementally during sweeps.
        let triv = Tensor::<T>::ones(&[1, 1, 1]);
        let mut renv: Vec<Tensor<T>> = vec![triv.clone(); l + 1];
        for k in (1..l).rev() {
            renv[k] = absorb_right(&renv[k + 1], psi.site(k), mpo.site(k))?;
        }
        let mut lenv: Vec<Tensor<T>> = vec![triv.clone(); l + 1];

        let spec = TruncationSpec {
            max_singular_values: Some(cfg.max_bond_dim),
            max_truncation_err: cfg.svd_trunc_err,
            normalize: false,
        };

        let mut energies = Vec::new();
        let mut last_e = f64::INFINITY;
        let mut aborted = false;
        'sweeps: for sweep in 0..cfg.num_sweeps {
            let mut e_now = last_e;
            // left → right
            for k in 0..l - 1 {
                let (e, spectrum, terr, site_sz, site_sx) =
                    Self::optimize_bond(&mut psi, mpo, &lenv, &renv, k, cfg, &spec, true)?;
                e_now = e;
                lenv[k + 1] = absorb_left(&lenv[k], psi.site(k), mpo.site(k))?;
                let chi = spectrum.len();
                if !obs(DmrgEvent::Bond(BondUpdate {
                    sweep,
                    bond: k,
                    moving_right: true,
                    energy: e,
                    spectrum,
                    truncation_err: terr,
                    bond_dim: chi,
                    sectors: None,
                    site_sz,
                    site_sx,
                })) {
                    last_e = e_now;
                    aborted = true;
                    break 'sweeps;
                }
            }
            // right → left
            for k in (0..l - 1).rev() {
                let (e, spectrum, terr, site_sz, site_sx) =
                    Self::optimize_bond(&mut psi, mpo, &lenv, &renv, k, cfg, &spec, false)?;
                e_now = e;
                renv[k + 1] = absorb_right(&renv[k + 2], psi.site(k + 1), mpo.site(k + 1))?;
                let chi = spectrum.len();
                if !obs(DmrgEvent::Bond(BondUpdate {
                    sweep,
                    bond: k,
                    moving_right: false,
                    energy: e,
                    spectrum,
                    truncation_err: terr,
                    bond_dim: chi,
                    sectors: None,
                    site_sz,
                    site_sx,
                })) {
                    last_e = e_now;
                    aborted = true;
                    break 'sweeps;
                }
            }
            energies.push(e_now);
            let stop = (last_e - e_now).abs() < cfg.convergence_tol;
            last_e = e_now;
            if !obs(DmrgEvent::SweepDone {
                sweep,
                energy: e_now,
            }) {
                aborted = true;
                break;
            }
            if stop {
                break;
            }
        }
        if !aborted {
            obs(DmrgEvent::Done { energy: last_e });
        }

        Ok(DmrgResult {
            energy: last_e,
            energies_per_sweep: energies,
            mps: psi,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn optimize_bond<T: LinalgScalar + tn_core::tensor::RandomScalar>(
        psi: &mut Mps<T>,
        mpo: &Mpo<T>,
        lenv: &[Tensor<T>],
        renv: &[Tensor<T>],
        k: usize,
        cfg: &DmrgConfig,
        spec: &TruncationSpec,
        moving_right: bool,
    ) -> Result<ObsBond, TnError> {
        // theta from sites k, k+1
        let theta0 = tensordot(psi.site(k), psi.site(k + 1), &[2], &[0])?; // (kl,p1,p2,kr)
        let op = EffH2 {
            l: &lenv[k],
            w1: mpo.site(k),
            w2: mpo.site(k + 1),
            r: &renv[k + 2],
        };
        let ground = lanczos_ground(&op, &theta0, cfg.lanczos_max_iter, cfg.lanczos_tol)?;
        let theta = ground.eigenvector;
        let (dl, d1, d2, dr) = (
            theta.shape()[0],
            theta.shape()[1],
            theta.shape()[2],
            theta.shape()[3],
        );
        let (site_sz, site_sx) = if d1 == 2 && d2 == 2 {
            let z = theta_site_obs(&theta, &crate::ops::sz())?;
            let x = theta_site_obs(&theta, &crate::ops::sx())?;
            (Some(z), Some(x))
        } else {
            (None, None)
        };
        let m = theta.reshape(&[dl * d1, d2 * dr])?;
        let f = svd_truncated(&m, spec)?;
        let chi = f.s.len();
        // renormalize kept spectrum to preserve unit norm
        let s_norm: f64 = {
            let mut acc = 0.0;
            for i in 0..chi {
                let v = RealScalar::to_f64(f.s.get(&[i]).unwrap());
                acc += v * v;
            }
            acc.sqrt().max(1e-300)
        };
        let spectrum: Vec<f64> = (0..chi)
            .map(|i| RealScalar::to_f64(f.s.get(&[i]).unwrap()) / s_norm)
            .collect();
        let mut smat = Tensor::<T>::zeros(&[chi, chi]);
        for (i, &v) in spectrum.iter().enumerate() {
            smat.set(&[i, i], T::from_real(<T as Scalar>::Real::from_f64(v)))
                .unwrap();
        }
        if moving_right {
            // A_k = U; next = S·Vh
            *psi_site_mut(psi, k) = f.u.reshape(&[dl, d1, chi])?;
            let sv = tn_core::matmul(&smat, &f.vh)?;
            *psi_site_mut(psi, k + 1) = sv.reshape(&[chi, d2, dr])?;
        } else {
            // B_{k+1} = Vh; prev = U·S
            *psi_site_mut(psi, k + 1) = f.vh.reshape(&[chi, d2, dr])?;
            let us = tn_core::matmul(&f.u, &smat)?;
            *psi_site_mut(psi, k) = us.reshape(&[dl, d1, chi])?;
        }
        Ok((
            ground.eigenvalue,
            spectrum,
            f.truncation_err,
            site_sz,
            site_sx,
        ))
    }

    /// One-site refinement sweeps (bond dims fixed; no truncation).
    pub fn refine_one_site<T: LinalgScalar + tn_core::tensor::RandomScalar>(
        mpo: &Mpo<T>,
        psi0: &Mps<T>,
        num_sweeps: usize,
        lanczos_max_iter: usize,
        lanczos_tol: f64,
    ) -> Result<DmrgResult<T>, TnError> {
        let l = psi0.n_sites();
        if mpo.n_sites() != l {
            return Err(err("MPO/MPS site count mismatch"));
        }
        let mut psi = psi0.clone();
        psi.canonicalize_right()?;
        psi.normalize()?;
        let triv = Tensor::<T>::ones(&[1, 1, 1]);
        let mut renv: Vec<Tensor<T>> = vec![triv.clone(); l + 1];
        for k in (1..l).rev() {
            renv[k] = absorb_right(&renv[k + 1], psi.site(k), mpo.site(k))?;
        }
        let mut lenv: Vec<Tensor<T>> = vec![triv.clone(); l + 1];
        let mut energy = f64::INFINITY;
        let mut energies = Vec::new();
        for _ in 0..num_sweeps {
            for k in 0..l {
                let op = EffH1 {
                    l: &lenv[k],
                    w: mpo.site(k),
                    r: &renv[k + 1],
                };
                let g = lanczos_ground(&op, psi.site(k), lanczos_max_iter, lanczos_tol)?;
                energy = g.eigenvalue;
                let a = g.eigenvector;
                if k + 1 < l {
                    // shift gauge right via QR
                    let (dl, d, dr) = (a.shape()[0], a.shape()[1], a.shape()[2]);
                    let f = tn_linalg::qr(&a.reshape(&[dl * d, dr])?)?;
                    let kk = f.q.shape()[1];
                    *psi_site_mut(&mut psi, k) = f.q.reshape(&[dl, d, kk])?;
                    let nxt = tensordot(&f.r, psi.site(k + 1), &[1], &[0])?;
                    *psi_site_mut(&mut psi, k + 1) = nxt;
                    lenv[k + 1] = absorb_left(&lenv[k], psi.site(k), mpo.site(k))?;
                } else {
                    *psi_site_mut(&mut psi, k) = a;
                }
            }
            // re-canonicalize right for the next pass
            psi.canonicalize_right()?;
            psi.normalize()?;
            for k in (1..l).rev() {
                renv[k] = absorb_right(&renv[k + 1], psi.site(k), mpo.site(k))?;
            }
            lenv.iter_mut().for_each(|e| *e = triv.clone());
            energies.push(energy);
        }
        Ok(DmrgResult {
            energy,
            energies_per_sweep: energies,
            mps: psi,
        })
    }
}

/// Crate-internal mutable site access for gauge moves.
fn psi_site_mut<T: LinalgScalar>(psi: &mut Mps<T>, k: usize) -> &mut Tensor<T> {
    psi.site_mut_internal(k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpo::AutoMpo;
    use crate::ops::{id2, kron, sm, sp, sz};

    fn heisenberg_mpo(l: usize) -> Mpo<f64> {
        let mut am = AutoMpo::<f64>::new(l, 2);
        for i in 0..l - 1 {
            am.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
            am.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
            am.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
        }
        am.build().unwrap()
    }

    fn ed_ground(l: usize) -> f64 {
        let mut h = Tensor::<f64>::zeros(&[1 << l, 1 << l]);
        type Terms = Vec<(f64, Vec<(usize, Tensor<f64>)>)>;
        let terms: Terms = {
            let mut t = Vec::new();
            for i in 0..l - 1 {
                t.push((1.0, vec![(i, sz()), (i + 1, sz())]));
                t.push((0.5, vec![(i, sp()), (i + 1, sm())]));
                t.push((0.5, vec![(i, sm()), (i + 1, sp())]));
            }
            t
        };
        for (c, ops) in &terms {
            let mut m = Tensor::from_vec(vec![*c], &[1, 1]).unwrap();
            for site in 0..l {
                let op = ops
                    .iter()
                    .find(|(s, _)| *s == site)
                    .map(|(_, o)| o.clone())
                    .unwrap_or_else(id2);
                m = kron(&m, &op).unwrap();
            }
            h = h.zip_map(&m, |x, y| x + y).unwrap();
        }
        tn_linalg::eigh(&h).unwrap().values.get(&[0]).unwrap()
    }

    #[test]
    fn dmrg_l4_matches_ed() {
        let l = 4;
        let mpo = heisenberg_mpo(l);
        let psi0 = Mps::<f64>::random(l, 2, 4, 7).unwrap();
        let cfg = DmrgConfig {
            max_bond_dim: 4,
            num_sweeps: 12,
            ..Default::default()
        };
        let r = Dmrg::run(&mpo, &psi0, &cfg).unwrap();
        let exact = ed_ground(l);
        assert!(
            (r.energy - exact).abs() < 1e-8,
            "dev {} (dmrg {}, ed {})",
            (r.energy - exact).abs(),
            r.energy,
            exact
        );
        // energy from the final state agrees with the Lanczos value
        let e2 = mpo.expectation(&r.mps).unwrap();
        assert!((e2 - r.energy).abs() < 1e-8);
        // bond dims within chi
        assert!(r.mps.bond_dims().iter().all(|&b| b <= 4));
    }

    #[test]
    fn dmrg_l6_matches_ed_and_converges_monotonically_enough() {
        let l = 6;
        let mpo = heisenberg_mpo(l);
        let psi0 = Mps::<f64>::random(l, 2, 8, 3).unwrap();
        let cfg = DmrgConfig {
            max_bond_dim: 8,
            num_sweeps: 14,
            ..Default::default()
        };
        let r = Dmrg::run(&mpo, &psi0, &cfg).unwrap();
        let exact = ed_ground(l);
        assert!(
            (r.energy - exact).abs() < 1e-8,
            "dev {}",
            (r.energy - exact).abs()
        );
        // no sweep may RAISE the energy noticeably
        for w in r.energies_per_sweep.windows(2) {
            assert!(w[1] <= w[0] + 1e-9);
        }
    }

    #[test]
    fn different_lengths_are_an_error() {
        let psi = Mps::<f64>::random(5, 2, 4, 5).unwrap();
        for l in [4, 6] {
            let mpo = heisenberg_mpo(l);
            assert!(Dmrg::run(&mpo, &psi, &DmrgConfig::default()).is_err());
            assert!(Dmrg::refine_one_site(&mpo, &psi, 1, 60, 1e-12).is_err());
        }
    }

    #[test]
    fn one_site_refine_holds_ed_energy() {
        let l = 6;
        let mpo = heisenberg_mpo(l);
        let psi0 = Mps::<f64>::random(l, 2, 8, 5).unwrap();
        let cfg = DmrgConfig {
            max_bond_dim: 8,
            num_sweeps: 10,
            ..Default::default()
        };
        let warm = Dmrg::run(&mpo, &psi0, &cfg).unwrap();
        let refined = Dmrg::refine_one_site(&mpo, &warm.mps, 2, 60, 1e-12).unwrap();
        let exact = ed_ground(l);
        assert!(
            (refined.energy - exact).abs() < 1e-7,
            "dev {}",
            (refined.energy - exact).abs()
        );
    }
}
