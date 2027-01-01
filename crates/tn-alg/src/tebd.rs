//! Time-evolving block decimation (M14): Trotter bond gates, finite-chain
//! sequential TEBD sweeps, and infinite iTEBD in Vidal Γ–λ form.
//!
//! Finite sweeps apply the bond gates sequentially left→right — a valid
//! first-order splitting of exp(τ·Σₖ hₖ) that keeps the canonical wavefront
//! at the active bond, so every truncation is locally optimal. The state is
//! re-canonicalized right between steps. For imaginary time the fixed-point
//! energy bias is O(dt²) (the state error is O(dt) and energy is variational).

use tn_core::scalar::{RealScalar, Scalar};
use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::{LinalgScalar, TruncationSpec, svd_truncated};

use crate::mps::Mps;

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// exp(τ·h) for a self-adjoint two-site bond operator `h` given as a
/// (d², d²) matrix (kron row ordering), returned as a rank-4 gate
/// (o1, o2, i1, i2). τ may be real (imaginary time) or complex (−i·dt).
pub fn two_site_gate<T: LinalgScalar>(h: &Tensor<T>, tau: T) -> Result<Tensor<T>, TnError> {
    let n = h.shape().first().copied().unwrap_or(0);
    let d = (n as f64).sqrt().round() as usize;
    if h.shape().len() != 2 || h.shape()[1] != n || d * d != n {
        return Err(err("two_site_gate: h must be a (d², d²) matrix"));
    }
    let f = tn_linalg::eigh(h)?;
    // U = V · exp(τΛ) · Vᴴ
    let mut ve = Tensor::<T>::zeros(&[n, n]);
    for j in 0..n {
        let lam = T::from_real(f.values.get(&[j]).expect("in bounds"));
        let e = (tau * lam).exp();
        for i in 0..n {
            let v = f.vectors.get(&[i, j]).expect("in bounds");
            ve.set(&[i, j], v * e)?;
        }
    }
    let u = tn_core::matmul(&ve, &f.vectors.conj().t().contiguous())?;
    u.reshape(&[d, d, d, d])
}

/// One sequential gate sweep left→right over all bonds. `psi` should be
/// right-canonical on entry; leaves it left-canonical with every bond
/// truncated to `spec` and the kept spectrum renormalized to unit norm.
pub fn tebd_sweep<T: LinalgScalar>(
    psi: &mut Mps<T>,
    gates: &[Tensor<T>],
    spec: &TruncationSpec,
) -> Result<(), TnError> {
    let l = psi.n_sites();
    if gates.len() != l - 1 {
        return Err(err("tebd_sweep: need one gate per bond (L−1)"));
    }
    for (k, gate) in gates.iter().enumerate() {
        let theta = tensordot(psi.site(k), psi.site(k + 1), &[2], &[0])?; // (l,p1,p2,r)
        let x = tensordot(&theta, gate, &[1, 2], &[2, 3])?; // (l,r,o1,o2)
        let x = x.permute(&[0, 2, 3, 1])?; // (l,o1,o2,r)
        let (dl, d1, d2, dr) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let f = svd_truncated(&x.contiguous().reshape(&[dl * d1, d2 * dr])?, spec)?;
        let chi = f.s.len();
        let s_norm: f64 = {
            let mut acc = 0.0;
            for i in 0..chi {
                let v = RealScalar::to_f64(f.s.get(&[i]).unwrap());
                acc += v * v;
            }
            acc.sqrt().max(1e-300)
        };
        let mut smat = Tensor::<T>::zeros(&[chi, chi]);
        for i in 0..chi {
            let v = RealScalar::to_f64(f.s.get(&[i]).unwrap()) / s_norm;
            smat.set(&[i, i], T::from_real(<T as Scalar>::Real::from_f64(v)))?;
        }
        *psi.site_mut_internal(k) = f.u.reshape(&[dl, d1, chi])?;
        let sv = tn_core::matmul(&smat, &f.vh)?;
        *psi.site_mut_internal(k + 1) = sv.reshape(&[chi, d2, dr])?;
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct TebdConfig {
    /// Maximum bond dimension χ.
    pub max_bond_dim: usize,
    /// Optional per-SVD relative truncation-error cap.
    pub svd_trunc_err: Option<f64>,
}

impl Default for TebdConfig {
    fn default() -> Self {
        TebdConfig {
            max_bond_dim: 32,
            svd_trunc_err: None,
        }
    }
}

pub struct Tebd;

impl Tebd {
    /// Evolve `psi0` by `n_steps` sequential sweeps of exp(τ·hₖ) bond
    /// gates. Real negative τ = imaginary-time (ground-state) projection;
    /// complex τ = −i·dt gives real-time evolution. The returned state is
    /// normalized (physical for imaginary time; harmless for real time,
    /// where the evolution is unitary up to truncation).
    pub fn evolve<T: LinalgScalar>(
        psi0: &Mps<T>,
        bond_h: &[Tensor<T>],
        tau: T,
        n_steps: usize,
        cfg: &TebdConfig,
    ) -> Result<Mps<T>, TnError> {
        let l = psi0.n_sites();
        if bond_h.len() != l - 1 {
            return Err(err("Tebd::evolve: need one bond operator per bond (L−1)"));
        }
        let gates: Vec<Tensor<T>> = bond_h
            .iter()
            .map(|h| two_site_gate(h, tau))
            .collect::<Result<_, _>>()?;
        let spec = TruncationSpec {
            max_singular_values: Some(cfg.max_bond_dim),
            max_truncation_err: cfg.svd_trunc_err,
            normalize: false,
        };
        let mut psi = psi0.clone();
        for _ in 0..n_steps {
            psi.canonicalize_right()?;
            psi.normalize()?;
            tebd_sweep(&mut psi, &gates, &spec)?;
        }
        psi.normalize()?;
        Ok(psi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpo::AutoMpo;
    use crate::ops::{kron, sm, sp, sz};

    fn heisenberg_bond() -> Tensor<f64> {
        let mut h = kron(&sz(), &sz()).unwrap();
        h = &h + &kron(&sp(), &sm()).unwrap().scale(0.5);
        &h + &kron(&sm(), &sp()).unwrap().scale(0.5)
    }

    #[test]
    fn two_site_gate_matches_power_series() {
        let h = heisenberg_bond();
        let tau = -0.07;
        let g = two_site_gate(&h, tau).unwrap().reshape(&[4, 4]).unwrap();
        // exp(τh) by scaled power series
        let mut series = Tensor::<f64>::zeros(&[4, 4]);
        for i in 0..4 {
            series.set(&[i, i], 1.0).unwrap();
        }
        let mut term = series.clone();
        for n in 1..20 {
            term = tn_core::matmul(&term, &h.scale(tau / n as f64)).unwrap();
            series = &series + &term;
        }
        assert!((&g - &series).norm() < 1e-13);
    }

    #[test]
    fn two_site_gate_refuses_other_shapes() {
        for shape in [&[][..], &[4], &[4, 3], &[3, 3], &[2, 2, 2, 2]] {
            let h = Tensor::<f64>::ones(shape);
            assert!(two_site_gate(&h, -0.1).is_err(), "{shape:?}");
        }
    }

    #[test]
    fn imaginary_time_tebd_reaches_heisenberg_ground() {
        let l = 8;
        let mut auto = AutoMpo::<f64>::new(l, 2);
        for i in 0..l - 1 {
            auto.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
            auto.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
            auto.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
        }
        let mpo = auto.build().unwrap();
        // ED reference from the dense MPO
        let hd = mpo.to_dense().unwrap();
        let e0 = tn_linalg::eigh(&hd).unwrap().values.get(&[0]).unwrap();

        let bond_h: Vec<Tensor<f64>> = (0..l - 1).map(|_| heisenberg_bond()).collect();
        let neel: Vec<usize> = (0..l).map(|i| i % 2).collect();
        let mut psi = Mps::<f64>::product_state(2, &neel).unwrap();
        let cfg = TebdConfig {
            max_bond_dim: 16,
            svd_trunc_err: None,
        };
        for (dt, steps) in [(0.1, 100), (0.05, 100), (0.02, 150), (0.01, 200)] {
            psi = Tebd::evolve(&psi, &bond_h, -dt, steps, &cfg).unwrap();
        }
        let e = mpo.expectation(&psi).unwrap();
        let bias = (e - e0).abs();
        println!("TEBD L=8: e = {e:.10}, ED = {e0:.10}, bias = {bias:.2e}");
        assert!(bias < 1e-3, "Trotter bias {bias:.2e} exceeds 1e-3");
        assert!(e >= e0 - 1e-12, "TEBD energy must stay variational");
    }
}

/// Infinite TEBD state: two-site unit cell in Vidal Γ–λ form.
/// Γ tensors carry (left, phys, right); λ are the bond Schmidt spectra
/// (λ\[0\] sits on the A–B bond, λ\[1\] on the B–A bond).
#[derive(Debug, Clone)]
pub struct ITebdState<T: Scalar> {
    pub gammas: [Tensor<T>; 2],
    pub lambdas: [Vec<f64>; 2],
}

pub(crate) fn scale_leg<T: LinalgScalar>(
    t: &Tensor<T>,
    axis: usize,
    w: &[f64],
) -> Result<Tensor<T>, TnError> {
    let mut out = t.contiguous();
    let shape = out.shape().to_vec();
    let mut idx = vec![0usize; shape.len()];
    loop {
        let v = out.get(&idx).unwrap();
        let s = T::from_real(<T as Scalar>::Real::from_f64(w[idx[axis]]));
        out.set(&idx, v * s)?;
        // odometer
        let mut ax = shape.len();
        loop {
            if ax == 0 {
                return Ok(out);
            }
            ax -= 1;
            idx[ax] += 1;
            if idx[ax] < shape[ax] {
                break;
            }
            idx[ax] = 0;
        }
    }
}

/// Clipped pseudo-inverse of a Schmidt spectrum.
pub(crate) fn pinv(lam: &[f64]) -> Vec<f64> {
    let mx = lam.iter().cloned().fold(0.0f64, f64::max);
    lam.iter()
        .map(|&v| if v > 1e-10 * mx { 1.0 / v } else { 0.0 })
        .collect()
}

impl<T: LinalgScalar> ITebdState<T> {
    /// Uniform product state |b, b, b, …⟩ (χ = 1 on both bonds).
    pub fn product(d: usize, basis: [usize; 2]) -> Result<Self, TnError> {
        let mk = |b: usize| -> Result<Tensor<T>, TnError> {
            let mut g = Tensor::<T>::zeros(&[1, d, 1]);
            g.set(&[0, b, 0], T::one())?;
            Ok(g)
        };
        Ok(ITebdState {
            gammas: [mk(basis[0])?, mk(basis[1])?],
            lambdas: [vec![1.0], vec![1.0]],
        })
    }

    /// θ for the bond with λ\[c\] at its center (unit cell position `c`):
    /// λ_prev·Γ_c·λ_c·Γ_{c̄}·λ_prev, legs (l, p1, p2, r).
    fn theta(&self, c: usize) -> Result<Tensor<T>, TnError> {
        let o = 1 - c;
        let ga = scale_leg(&self.gammas[c], 0, &self.lambdas[o])?;
        let ga = scale_leg(&ga, 2, &self.lambdas[c])?;
        let gb = scale_leg(&self.gammas[o], 2, &self.lambdas[o])?;
        tensordot(&ga, &gb, &[2], &[0])
    }

    /// ⟨θ|h|θ⟩/⟨θ|θ⟩ on the bond centered at λ\[c\]; `h` is (d², d²).
    pub fn bond_energy(&self, h: &Tensor<T>, c: usize) -> Result<f64, TnError> {
        let th = self.theta(c)?;
        let (dl, d1, d2, dr) = (th.shape()[0], th.shape()[1], th.shape()[2], th.shape()[3]);
        let m = th.contiguous().reshape(&[dl, d1 * d2, dr])?;
        let hm = tensordot(&m, h, &[1], &[1])?.permute(&[0, 2, 1])?; // (l, p', r)
        let num = tensordot(&m.conj(), &hm, &[0, 1, 2], &[0, 1, 2])?;
        let den = tensordot(&m.conj(), &m, &[0, 1, 2], &[0, 1, 2])?;
        Ok(RealScalar::to_f64(T::real(num.get(&[]).unwrap()))
            / RealScalar::to_f64(T::real(den.get(&[]).unwrap())))
    }

    /// Mean energy per site for a uniform bond Hamiltonian (two bonds per
    /// two-site cell → mean of the two bond energies).
    pub fn energy_per_site(&self, h: &Tensor<T>) -> Result<f64, TnError> {
        Ok(0.5 * (self.bond_energy(h, 0)? + self.bond_energy(h, 1)?))
    }
}

pub struct ITebd;

impl ITebd {
    /// One imaginary-time step: apply the gate on the A–B bond, then the
    /// B–A bond (Vidal update with clipped λ⁻¹ reabsorption).
    pub fn step<T: LinalgScalar>(
        st: &mut ITebdState<T>,
        gate: &Tensor<T>,
        spec: &TruncationSpec,
    ) -> Result<(), TnError> {
        for c in 0..2 {
            let o = 1 - c;
            let th = st.theta(c)?;
            let x = tensordot(&th, gate, &[1, 2], &[2, 3])?.permute(&[0, 2, 3, 1])?;
            let (dl, d1, d2, dr) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
            let f = svd_truncated(&x.contiguous().reshape(&[dl * d1, d2 * dr])?, spec)?;
            let chi = f.s.len();
            let mut s: Vec<f64> = (0..chi)
                .map(|i| RealScalar::to_f64(f.s.get(&[i]).unwrap()))
                .collect();
            let n2: f64 = s.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
            for v in &mut s {
                *v /= n2;
            }
            let inv_prev = pinv(&st.lambdas[o]);
            let u = f.u.reshape(&[dl, d1, chi])?;
            let vh = f.vh.reshape(&[chi, d2, dr])?;
            st.gammas[c] = scale_leg(&u, 0, &inv_prev)?;
            st.gammas[o] = scale_leg(&vh, 2, &inv_prev)?;
            st.lambdas[c] = s;
        }
        Ok(())
    }

    /// Run a (dt, n_steps) schedule of first-order Vidal updates for a
    /// uniform bond Hamiltonian `h` (d², d²). Imaginary time: gates are
    /// exp(−dt·h). Returns the converged state.
    pub fn evolve<T: LinalgScalar>(
        st0: &ITebdState<T>,
        h: &Tensor<T>,
        schedule: &[(f64, usize)],
        max_bond_dim: usize,
    ) -> Result<ITebdState<T>, TnError> {
        let spec = TruncationSpec {
            max_singular_values: Some(max_bond_dim),
            max_truncation_err: None,
            normalize: false,
        };
        let mut st = st0.clone();
        for &(dt, n) in schedule {
            let gate = two_site_gate(h, T::from_real(<T as Scalar>::Real::from_f64(-dt)))?;
            for _ in 0..n {
                Self::step(&mut st, &gate, &spec)?;
            }
        }
        Ok(st)
    }
}

#[cfg(test)]
mod itebd_tests {
    use super::*;
    use crate::ops::kron;

    fn pauli_x() -> Tensor<f64> {
        Tensor::from_vec(vec![0.0, 1.0, 1.0, 0.0], &[2, 2]).unwrap()
    }
    fn pauli_z() -> Tensor<f64> {
        Tensor::from_vec(vec![1.0, 0.0, 0.0, -1.0], &[2, 2]).unwrap()
    }
    fn id2p() -> Tensor<f64> {
        Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap()
    }

    /// Critical TFIM (Pauli convention): H = −Σ σˣσˣ − g Σ σᶻ at g = 1;
    /// exact ground energy per site is −4/π.
    fn tfim_bond(g: f64) -> Tensor<f64> {
        let xx = kron(&pauli_x(), &pauli_x()).unwrap().scale(-1.0);
        let zi = kron(&pauli_z(), &id2p()).unwrap().scale(-g / 2.0);
        let iz = kron(&id2p(), &pauli_z()).unwrap().scale(-g / 2.0);
        &(&xx + &zi) + &iz
    }

    #[test]
    fn itebd_critical_tfim_energy_matches_minus_4_over_pi() {
        let h = tfim_bond(1.0);
        let st0 = ITebdState::<f64>::product(2, [0, 0]).unwrap();
        let schedule = [
            (0.1, 500),
            (0.05, 200),
            (0.02, 250),
            (0.01, 300),
            (0.005, 400),
        ];
        let st = ITebd::evolve(&st0, &h, &schedule, 16).unwrap();
        let e = st.energy_per_site(&h).unwrap();
        let exact = -4.0 / std::f64::consts::PI;
        let errv = (e - exact).abs();
        println!("iTEBD TFIM g=1: e/site = {e:.8}, exact = {exact:.8}, err = {errv:.2e}");
        assert!(errv < 5e-4, "iTEBD error {errv:.2e} exceeds 5e-4");
        // criticality: the bond spectrum must be genuinely multi-valued
        assert!(st.lambdas[0].len() >= 8);
    }
}
