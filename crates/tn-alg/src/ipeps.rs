//! iPEPS simple update + CTM energy evaluation (M18).
//!
//! Checkerboard (A, B) unit cell with FOUR independent bond spectra
//! (h_AB: A.r↔B.l, h_BA: B.r↔A.l, v_AB: A.d↔B.u, v_BA: B.d↔A.u — a
//! shared h/v pair makes results depend on `steps % 4`, tenax #851).
//! Updates are classic Vidal simple update with the truncation taken in
//! the VIDAL basis: all passive bond weights are absorbed into θ before
//! the SVD and divided out after (tenax #882 — truncating the absorbed
//! tensor's SVD, whose environment is not the identity, converges to
//! wrong fixed points).
//!
//! For the 2D Heisenberg antiferromagnet, use the sublattice-ROTATED
//! gate −SzSz − ½(S⁺S⁺ + S⁻S⁻) (Corboz PRB 94, 035133): the Néel state
//! becomes uniform, A ≡ B at the fixed point, and M17's single-site CTM
//! reads the energy per site directly.

use tn_core::scalar::{RealScalar, Scalar};
use tn_core::tensor::RandomScalar;
use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::{LinalgScalar, TruncationSpec, svd_truncated};

use crate::ctmrg::{CtmConfig, CtmEnv, CtmInfo, double_layer, energy_ctm};
use crate::tebd::{pinv, scale_leg};

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

fn f<T: LinalgScalar>(v: f64) -> T {
    T::from_real(<T as Scalar>::Real::from_f64(v))
}

/// The four inequivalent nearest-neighbour bonds of the checkerboard cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bond {
    HAb,
    VAb,
    HBa,
    VBa,
}

/// tenax's measured-optimal phase order (h_AB, v_AB, h_BA, v_BA).
pub const SU_CYCLE: [Bond; 4] = [Bond::HAb, Bond::VAb, Bond::HBa, Bond::VBa];

/// Checkerboard iPEPS in Vidal form: Γ_A, Γ_B with legs (u, d, l, r, p)
/// and the four bond Schmidt spectra (each normalized to max = 1).
#[derive(Debug, Clone)]
pub struct IpepsSu<T: Scalar> {
    pub gamma_a: Tensor<T>,
    pub gamma_b: Tensor<T>,
    pub h_ab: Vec<f64>,
    pub h_ba: Vec<f64>,
    pub v_ab: Vec<f64>,
    pub v_ba: Vec<f64>,
}

/// λ carried by each leg of each site.
/// A: u→v_BA, d→v_AB, l→h_BA, r→h_AB;  B: u→v_AB, d→v_BA, l→h_AB, r→h_BA.
fn leg_bond(site_a: bool, leg: usize) -> Bond {
    match (site_a, leg) {
        (true, 0) => Bond::VBa,
        (true, 1) => Bond::VAb,
        (true, 2) => Bond::HBa,
        (true, 3) => Bond::HAb,
        (false, 0) => Bond::VAb,
        (false, 1) => Bond::VBa,
        (false, 2) => Bond::HAb,
        (false, 3) => Bond::HBa,
        _ => unreachable!(),
    }
}

impl<T: LinalgScalar + RandomScalar> IpepsSu<T> {
    /// Low-entanglement start: |basis⟩ product tensor plus seeded noise
    /// (a maximally random start sits in the product state's basin for
    /// simple update — tenax #882).
    pub fn low_entanglement(
        d_bond: usize,
        d_phys: usize,
        basis: usize,
        eps: f64,
        seed: u64,
    ) -> Result<Self, TnError> {
        let mk = |s: u64| -> Result<Tensor<T>, TnError> {
            let mut t = Tensor::<T>::zeros(&[d_bond, d_bond, d_bond, d_bond, d_phys]);
            t.set(&[0, 0, 0, 0, basis], T::one())?;
            let noise = Tensor::<T>::rand_normal(&[d_bond, d_bond, d_bond, d_bond, d_phys], s);
            let t = &t + &noise.scale(f::<T>(eps));
            let n = RealScalar::to_f64(t.norm()).max(1e-300);
            Ok(t.scale(f::<T>(1.0 / n)))
        };
        Ok(IpepsSu {
            gamma_a: mk(seed)?,
            gamma_b: mk(seed + 1)?,
            h_ab: vec![1.0; d_bond],
            h_ba: vec![1.0; d_bond],
            v_ab: vec![1.0; d_bond],
            v_ba: vec![1.0; d_bond],
        })
    }

    fn lam(&self, b: Bond) -> &Vec<f64> {
        match b {
            Bond::HAb => &self.h_ab,
            Bond::HBa => &self.h_ba,
            Bond::VAb => &self.v_ab,
            Bond::VBa => &self.v_ba,
        }
    }

    fn set_lam(&mut self, b: Bond, v: Vec<f64>) {
        match b {
            Bond::HAb => self.h_ab = v,
            Bond::HBa => self.h_ba = v,
            Bond::VAb => self.v_ab = v,
            Bond::VBa => self.v_ba = v,
        }
    }

    /// One simple-update step on `bond` with the Trotter `gate`
    /// ((d, d, d, d) = (o1, o2, i1, i2)); bonds truncated to `max_d`.
    pub fn su_step(&mut self, bond: Bond, gate: &Tensor<T>, max_d: usize) -> Result<(), TnError> {
        // (left/top site is "first": its active leg, the partner's, and
        // whether the first site is A)
        let (first_is_a, a_l, a_r) = match bond {
            Bond::HAb => (true, 3usize, 2usize),
            Bond::HBa => (false, 3, 2),
            Bond::VAb => (true, 1, 0),
            Bond::VBa => (false, 1, 0),
        };
        let (gl, gr) = if first_is_a {
            (self.gamma_a.clone(), self.gamma_b.clone())
        } else {
            (self.gamma_b.clone(), self.gamma_a.clone())
        };

        // absorb passive λ (and the active λ once, on the left tensor)
        let mut lt = gl;
        for leg in 0..4 {
            let b = leg_bond(first_is_a, leg);
            lt = scale_leg(&lt, leg, self.lam(b))?;
        }
        let mut rt = gr;
        for leg in 0..4 {
            if leg == a_r {
                continue;
            }
            let b = leg_bond(!first_is_a, leg);
            rt = scale_leg(&rt, leg, self.lam(b))?;
        }

        // θ = L·R over the active bond, gate on (p1, p2)
        let th = tensordot(&lt, &rt, &[a_l], &[a_r])?; // (L\aL, p1, R\aR, p2)
        let th = tensordot(&th, gate, &[3, 7], &[2, 3])?; // (L3, R3, o1, o2)
        let th = th.permute(&[0, 1, 2, 6, 3, 4, 5, 7])?.contiguous();
        let n = RealScalar::to_f64(th.norm()).max(1e-300);
        let th = th.scale(f::<T>(1.0 / n));
        let sh = th.shape().to_vec();
        let (m, nn) = (sh[0] * sh[1] * sh[2] * sh[3], sh[4] * sh[5] * sh[6] * sh[7]);
        let spec = TruncationSpec {
            max_singular_values: Some(max_d),
            max_truncation_err: None,
            normalize: false,
        };
        let fsv = svd_truncated(&th.reshape(&[m, nn])?, &spec)?;
        let k_all = fsv.s.len();
        let s0 = RealScalar::to_f64(fsv.s.get(&[0]).unwrap()).max(1e-300);
        let mut k = k_all;
        for i in 0..k_all {
            if RealScalar::to_f64(fsv.s.get(&[i]).unwrap()) < 1e-12 * s0 {
                k = i;
                break;
            }
        }
        let k = k.max(1);
        let mut s: Vec<f64> = (0..k)
            .map(|i| RealScalar::to_f64(fsv.s.get(&[i]).unwrap()) / s0)
            .collect();
        // λ normalized to max = 1 exactly (tenax `_normalise_lambda`)
        let smax = s[0].max(1e-300);
        for v in &mut s {
            *v /= smax;
        }

        // slice U (m, k), Vh (k, nn)
        let mut u = Tensor::<T>::zeros(&[m, k]);
        for i in 0..m {
            for j in 0..k {
                u.set(&[i, j], fsv.u.get(&[i, j]).unwrap())?;
            }
        }
        let mut vh = Tensor::<T>::zeros(&[k, nn]);
        for i in 0..k {
            for j in 0..nn {
                vh.set(&[i, j], fsv.vh.get(&[i, j]).unwrap())?;
            }
        }

        // rebuild left: (l0, l1, l2, p, k) → divide passives → leg order
        let mut lnew = u.reshape(&[sh[0], sh[1], sh[2], sh[3], k])?;
        {
            let mut pi = 0usize;
            for leg in 0..4 {
                if leg == a_l {
                    continue;
                }
                let b = leg_bond(first_is_a, leg);
                lnew = scale_leg(&lnew, pi, &pinv(self.lam(b)))?;
                pi += 1;
            }
        }
        let lnew = match a_l {
            3 => lnew.permute(&[0, 1, 2, 4, 3])?, // (u,d,l,k,p)
            1 => lnew.permute(&[0, 4, 1, 2, 3])?, // (u,k,l,r,p)
            _ => return Err(err("unsupported active left leg")),
        }
        .contiguous();

        // rebuild right: (k, r0, r1, r2, p) → divide passives → leg order
        let mut rnew = vh.reshape(&[k, sh[4], sh[5], sh[6], sh[7]])?;
        {
            let mut pi = 1usize;
            for leg in 0..4 {
                if leg == a_r {
                    continue;
                }
                let b = leg_bond(!first_is_a, leg);
                rnew = scale_leg(&rnew, pi, &pinv(self.lam(b)))?;
                pi += 1;
            }
        }
        let rnew = match a_r {
            2 => rnew.permute(&[1, 2, 0, 3, 4])?, // (u,d,k,r,p)
            0 => rnew,                            // (k,d,l,r,p) already
            _ => return Err(err("unsupported active right leg")),
        }
        .contiguous();

        let norm_fix = |t: Tensor<T>| -> Result<Tensor<T>, TnError> {
            let n = RealScalar::to_f64(t.norm()).max(1e-300);
            Ok(t.scale(f::<T>(1.0 / n)))
        };
        if first_is_a {
            self.gamma_a = norm_fix(lnew)?;
            self.gamma_b = norm_fix(rnew)?;
        } else {
            self.gamma_b = norm_fix(lnew)?;
            self.gamma_a = norm_fix(rnew)?;
        }
        self.set_lam(bond, s);
        Ok(())
    }

    /// Cycle the four bond phases until every λ spectrum is stationary
    /// (max elementwise change < tol) or `max_cycles` is reached.
    /// Returns (cycles run, converged).
    pub fn evolve(
        &mut self,
        gate: &Tensor<T>,
        max_d: usize,
        max_cycles: usize,
        tol: f64,
    ) -> Result<(usize, bool), TnError> {
        let snapshot = |s: &Self| -> Vec<Vec<f64>> {
            vec![
                s.h_ab.clone(),
                s.h_ba.clone(),
                s.v_ab.clone(),
                s.v_ba.clone(),
            ]
        };
        let mut prev = snapshot(self);
        for cyc in 0..max_cycles {
            for b in SU_CYCLE {
                self.su_step(b, gate, max_d)?;
            }
            let now = snapshot(self);
            let mut diff = 0.0f64;
            for (a, b) in prev.iter().zip(now.iter()) {
                let n = a.len().max(b.len());
                for i in 0..n {
                    let x = a.get(i).cloned().unwrap_or(0.0);
                    let y = b.get(i).cloned().unwrap_or(0.0);
                    diff = diff.max((x - y).abs());
                }
            }
            if diff < tol {
                return Ok((cyc + 1, true));
            }
            prev = now;
        }
        Ok((max_cycles, false))
    }

    /// Physical tensor of a site: Γ with √λ absorbed on all four legs.
    pub fn physical(&self, site_a: bool) -> Result<Tensor<T>, TnError> {
        let mut t = if site_a {
            self.gamma_a.clone()
        } else {
            self.gamma_b.clone()
        };
        for leg in 0..4 {
            let lam = self.lam(leg_bond(site_a, leg));
            let sq: Vec<f64> = lam.iter().map(|v| v.max(0.0).sqrt()).collect();
            t = scale_leg(&t, leg, &sq)?;
        }
        let n = RealScalar::to_f64(t.norm()).max(1e-300);
        Ok(t.scale(f::<T>(1.0 / n)))
    }

    /// Energy per site of one sublattice's physical tensor through the
    /// single-site CTM (valid when A ≡ B, e.g. with the rotated gate).
    /// `gate` is the bond energy with the legs (o1, o2, i1, i2), as in
    /// [`energy_ctm`].
    pub fn ctm_energy(
        &self,
        site_a: bool,
        gate: &Tensor<T>,
        cfg: &CtmConfig,
    ) -> Result<(f64, CtmInfo), TnError> {
        let a = self.physical(site_a)?;
        let dl = double_layer(&a)?;
        let (env, info) = CtmEnv::converge(&dl, cfg)?;
        Ok((energy_ctm(&a, &env, gate)?, info))
    }
}

/// Sublattice-rotated Heisenberg bond Hamiltonian as a (d², d²) matrix:
/// S·S → −SzSz − ½(S⁺S⁺ + S⁻S⁻) (real; Corboz PRB 94, 035133).
pub fn heisenberg_rotated_bond() -> Tensor<f64> {
    use crate::ops::{kron, sm, sp, sz};
    let mut h = kron(&sz(), &sz()).unwrap().scale(-1.0);
    h = &h + &kron(&sp(), &sp()).unwrap().scale(-0.5);
    &h + &kron(&sm(), &sm()).unwrap().scale(-0.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctmrg::ProjectorMethod;
    use crate::tebd::two_site_gate;
    use crate::testing::in_complex_bases;

    fn gate4(h: &Tensor<f64>) -> Tensor<f64> {
        // (o1, o2, i1, i2) energy gate from the (d², d²) bond matrix
        h.reshape(&[2, 2, 2, 2]).unwrap()
    }

    #[test]
    fn product_state_rotated_energy_is_classical_neel() {
        // |↑⟩ uniform (rotated frame): e = −0.25 per bond, 2 bonds/site
        let su = IpepsSu::<f64>::low_entanglement(1, 2, 0, 0.0, 1).unwrap();
        let h = heisenberg_rotated_bond();
        let cfg = CtmConfig {
            chi: 2,
            ..Default::default()
        };
        let (e, _) = su.ctm_energy(true, &gate4(&h), &cfg).unwrap();
        assert!((e - (-0.5)).abs() < 1e-10, "e = {e}");
    }

    /// θ on a bond (passive + active λ absorbed, normalized) — the
    /// gauge-invariant content the update must preserve under exp(0)=I.
    fn bond_theta(su: &IpepsSu<f64>) -> Tensor<f64> {
        let mut lt = su.gamma_a.clone();
        for leg in 0..4 {
            lt = scale_leg(&lt, leg, su.lam(leg_bond(true, leg))).unwrap();
        }
        let mut rt = su.gamma_b.clone();
        for leg in 0..4 {
            if leg == 2 {
                continue;
            }
            rt = scale_leg(&rt, leg, su.lam(leg_bond(false, leg))).unwrap();
        }
        let th = tensordot(&lt, &rt, &[3], &[2]).unwrap();
        let n = RealScalar::to_f64(th.norm()).max(1e-300);
        th.scale(1.0 / n)
    }

    #[test]
    fn identity_gate_su_step_preserves_bond_theta() {
        let mut su = IpepsSu::<f64>::low_entanglement(2, 2, 0, 0.12, 3).unwrap();
        let h = heisenberg_rotated_bond();
        let id_gate = two_site_gate(&h, 0.0).unwrap(); // exp(0) = identity
        let th0 = bond_theta(&su);
        su.su_step(Bond::HAb, &id_gate, 4).unwrap();
        let th1 = bond_theta(&su);
        // sign gauge: compare up to overall ±
        let d_plus = (&th0 - &th1).norm();
        let d_minus = (&th0 + &th1).norm();
        let d = d_plus.min(d_minus);
        assert!(d < 1e-10, "identity gate changed θ by {d}");
    }

    /// At D = 3 the sites aren't symmetric under rotations of the lattice,
    /// so this also checks the wiring of the environment's corners.
    #[test]
    fn heisenberg_d3_sublattices_agree_near_reference() {
        let h = heisenberg_rotated_bond();
        let su = heisenberg_d3();
        let cfg = CtmConfig {
            chi: 9,
            max_iter: 400,
            conv_tol: 1e-10,
            ..Default::default()
        };
        let (ea, ia) = su.ctm_energy(true, &gate4(&h), &cfg).unwrap();
        let (eb, ib) = su.ctm_energy(false, &gate4(&h), &cfg).unwrap();
        println!("D=3: e(A) = {ea:.10} ({ia:?})");
        println!("D=3: e(B) = {eb:.10} ({ib:?})");
        assert!(ia.converged && ib.converged, "A: {ia:?}, B: {ib:?}");
        assert!(
            (ea - eb).abs() < 1e-8,
            "sublattice energies differ: {ea} vs {eb}"
        );
        // variPEPS reference; tenax documents −0.662839
        assert!((ea - (-0.6632)).abs() < 1e-4, "e(A) = {ea} vs ref -0.6632");
        // the energy that the ignored test below gets with Eigh
        let reference = -0.663196443692;
        assert_energy_converges_with_chi(&su, reference, &[(4, 1e-3), (6, 1e-6)]);
        assert!((ea - reference).abs() < 7e-7, "e(A) = {ea} vs {reference}");
    }

    #[test]
    #[ignore = "heavy: run with --release -- --ignored"]
    fn heisenberg_d3_energy_converges_to_that_with_eigh() {
        let su = heisenberg_d3();
        let reference = eigh_energy(&su);
        println!("Eigh: {reference:.12}");
        assert!((reference - (-0.663196443692)).abs() < 1e-9);
        let chis = [(4, 1e-3), (9, 1e-6), (16, 3e-7), (24, 1e-8), (32, 1e-8)];
        assert_energy_converges_with_chi(&su, reference, &chis);
    }

    /// The simple update's fixed point at D = 3.
    fn heisenberg_d3() -> IpepsSu<f64> {
        let mut su = IpepsSu::<f64>::low_entanglement(3, 2, 0, 0.1, 11).unwrap();
        let gate = two_site_gate(&heisenberg_rotated_bond(), -0.05).unwrap();
        let (cycles, converged) = su.evolve(&gate, 3, 1000, 1e-11).unwrap();
        println!(
            "D=3 SU: {cycles} cycles, conv = {converged}, λ = {:?}",
            su.h_ab
        );
        assert!(converged, "simple update did not converge");
        su
    }

    /// The energy with `Eigh` projectors and χ = 32, independent of `Svd`.
    fn eigh_energy(su: &IpepsSu<f64>) -> f64 {
        let cfg = CtmConfig {
            chi: 32,
            max_iter: 400,
            projector: ProjectorMethod::Eigh,
            ..Default::default()
        };
        let h = gate4(&heisenberg_rotated_bond());
        su.ctm_energy(true, &h, &cfg).unwrap().0
    }

    /// The energies with `Svd` projectors come closer to `reference` as χ
    /// grows, and are within each given distance of it.
    fn assert_energy_converges_with_chi(su: &IpepsSu<f64>, reference: f64, chis: &[(usize, f64)]) {
        let h = gate4(&heisenberg_rotated_bond());
        let mut cfg = CtmConfig {
            max_iter: 400,
            ..Default::default()
        };
        let mut last = f64::INFINITY;
        for &(chi, tol) in chis {
            cfg.chi = chi;
            let (e, info) = su.ctm_energy(true, &h, &cfg).unwrap();
            let diff = (e - reference).abs();
            println!("chi = {chi}: e = {e:.12}, off by {diff:.1e} ({info:?})");
            assert!(info.converged, "chi = {chi}: {info:?}");
            assert!(diff < tol && diff < last, "chi = {chi}: {diff:.1e}");
            last = diff;
        }
    }

    #[test]
    fn heisenberg_d2_matches_tenax_fixed_point() {
        // tenax (dt = 0.05, CTM χ = 16, seed/step-count independent):
        //   e = −0.658880204036, λ = [1, 0.1384]
        let mut su = IpepsSu::<f64>::low_entanglement(2, 2, 0, 0.1, 7).unwrap();
        let h = heisenberg_rotated_bond();
        let gate = two_site_gate(&h, -0.05).unwrap();
        let (cycles, converged) = su.evolve(&gate, 2, 600, 1e-11).unwrap();
        println!("SU: {cycles} cycles, converged = {converged}");
        println!(
            "λ h_AB = {:?}, h_BA = {:?}, v_AB = {:?}, v_BA = {:?}",
            su.h_ab, su.h_ba, su.v_ab, su.v_ba
        );
        assert!(converged, "simple update did not converge");

        let cfg = CtmConfig {
            chi: 16,
            max_iter: 400,
            conv_tol: 1e-10,
            projector: ProjectorMethod::Svd,
            ..Default::default()
        };
        let (ea, ia) = su.ctm_energy(true, &gate4(&h), &cfg).unwrap();
        let (eb, ib) = su.ctm_energy(false, &gate4(&h), &cfg).unwrap();
        println!("e(A) = {ea:.12} ({ia:?})");
        println!("e(B) = {eb:.12} ({ib:?})");
        // tenax's own D=2 fixed point and the variPEPS reference it cites
        // (tenax's table: "D=2  -0.658880  ref -0.6593"). Our Vidal-basis
        // update lands ON the variPEPS reference (−0.659334), 4.5e-4
        // BELOW tenax's value — variationally better within the same
        // (D, χ) class, so parity is asserted at tenax's own accuracy.
        let tenax = -0.658880204036;
        let varipeps_ref = -0.6593;
        assert!(
            (ea - eb).abs() < 1e-6,
            "sublattice energies differ: {ea} vs {eb}"
        );
        assert!(
            (ea - tenax).abs() < 5e-4,
            "e(A) = {ea} vs tenax {tenax} (Δ = {:.2e})",
            (ea - tenax).abs()
        );
        assert!(
            (ea - varipeps_ref).abs() < 1e-4,
            "e(A) = {ea} vs variPEPS ref {varipeps_ref}"
        );
        let chis = [(2, 1e-2), (4, 1e-8), (8, 1e-10), (16, 5e-12)];
        assert_energy_converges_with_chi(&su, eigh_energy(&su), &chis);

        // The fifth and sixth singular values are equal, so χ = 5 cuts
        // through a pair. In a random basis, nothing singles out one of them.
        let dl = double_layer(&su.physical(true).unwrap()).unwrap();
        let cfg = CtmConfig {
            chi: 5,
            ..Default::default()
        };
        for seed in 0..3 {
            let (env, info) = CtmEnv::converge(&in_complex_bases(&dl, seed), &cfg).unwrap();
            assert!(info.converged, "seed {seed}: {info:?}");
            assert_eq!(env.c1.shape(), &[5, 5]);
        }
    }
}
