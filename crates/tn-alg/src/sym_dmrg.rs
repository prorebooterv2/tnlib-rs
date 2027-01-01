//! Symmetric (U(1) block-sparse) DMRG arm: charge-derived symmetric MPOs,
//! sector-pinned product-state starts, and 2-site sweeps mirroring the
//! dense driver via `tensordot_sym`.
//!
//! Flow conventions: ket site (b_l IN, p IN, b_r OUT); MPO site
//! (wl IN, po IN, pi OUT, wr OUT); bra = ket.bar(). Left env (bra IN,
//! w OUT, ket OUT); right env (bra OUT, w IN, ket IN)-mirrored so every
//! pairing satisfies the opposite-flow + equal-charge rule.

use tn_core::TnError;
use tn_core::scalar::{RealScalar, Scalar};
use tn_linalg::{LinalgScalar, LinearOp, TruncationSpec, lanczos_ground};
use tn_sym::{Flow, SymQr, SymmetricTensor, Symmetry, TensorIndex, svd_sym, tensordot_sym};

use crate::dmrg::DmrgConfig;
use crate::mpo::Mpo;
use crate::observe::{BondUpdate, DmrgEvent};

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// Convert a dense MPO into a symmetric one by DERIVING bond charges:
/// sweep left→right, propagating `q(wr) = q(wl) + q(po) − q(pi)` from the
/// nonzero elements; inconsistencies mean the Hamiltonian doesn't conserve
/// the symmetry and are a hard error. Works for any AutoMPO output.
pub fn symmetrize_mpo<T>(
    mpo: &Mpo<T>,
    phys_charges: &[i64],
    tol: f64,
) -> Result<Vec<SymmetricTensor<T>>, TnError>
where
    T: LinalgScalar,
{
    let l = mpo.n_sites();
    let d = phys_charges.len();
    let mut out = Vec::with_capacity(l);
    let mut wl_charges: Vec<i64> = vec![0]; // trivial left boundary
    for k in 0..l {
        let w = mpo.site(k);
        let (rl, rr) = (w.shape()[0], w.shape()[3]);
        if w.shape()[1] != d || w.shape()[2] != d {
            return Err(err("phys_charges length must match the MPO physical dim"));
        }
        if wl_charges.len() != rl {
            return Err(err("internal: wl charge count mismatch"));
        }
        // derive wr charges from nonzeros
        let mut wr_charges: Vec<Option<i64>> = vec![None; rr];
        for (a, &qa) in wl_charges.iter().enumerate().take(rl) {
            for po in 0..d {
                for pi in 0..d {
                    #[allow(clippy::needless_range_loop)]
                    for b in 0..rr {
                        let v = w.get(&[a, po, pi, b]).expect("in bounds");
                        if RealScalar::to_f64(v.abs()) <= tol {
                            continue;
                        }
                        let q = qa + phys_charges[po] - phys_charges[pi];
                        match wr_charges[b] {
                            None => wr_charges[b] = Some(q),
                            Some(prev) if prev != q => {
                                return Err(err(format!(
                                    "MPO does not conserve the symmetry: site {k} bond \
                                     state {b} requires charges {prev} and {q}"
                                )));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        let wr: Vec<i64> = wr_charges
            .into_iter()
            .map(|c| c.unwrap_or(0)) // dead bond states: charge is arbitrary
            .collect();
        let indices = vec![
            TensorIndex::from_charges(Symmetry::U1, &wl_charges, Flow::In, "wl")?,
            TensorIndex::from_charges(Symmetry::U1, phys_charges, Flow::In, "po")?,
            TensorIndex::from_charges(Symmetry::U1, phys_charges, Flow::Out, "pi")?,
            TensorIndex::from_charges(Symmetry::U1, &wr, Flow::Out, "wr")?,
        ];
        out.push(SymmetricTensor::from_dense(w, indices, tol)?);
        wl_charges = wr;
    }
    Ok(out)
}

/// Symmetric finite MPS (label-free storage; legs are relabeled on use).
#[derive(Debug, Clone)]
pub struct SymMps<T: Scalar> {
    pub sites: Vec<SymmetricTensor<T>>,
}

impl<T: LinalgScalar> SymMps<T> {
    /// Product state |b_0 b_1 …⟩ in the U(1) sector fixed by the basis.
    pub fn product_state(phys_charges: &[i64], basis: &[usize]) -> Result<Self, TnError> {
        let mut sites = Vec::with_capacity(basis.len());
        let mut ql = 0i64;
        for &b in basis {
            let qp = *phys_charges
                .get(b)
                .ok_or_else(|| err("basis index out of range"))?;
            let qr = ql + qp;
            let indices = vec![
                TensorIndex::from_charges(Symmetry::U1, &[ql], Flow::In, "l")?,
                TensorIndex::from_charges(Symmetry::U1, phys_charges, Flow::In, "p")?,
                TensorIndex::from_charges(Symmetry::U1, &[qr], Flow::Out, "r")?,
            ];
            let mut dense = tn_core::Tensor::<T>::zeros(&[1, phys_charges.len(), 1]);
            dense.set(&[0, b, 0], T::one())?;
            sites.push(SymmetricTensor::from_dense(&dense, indices, 1e-14)?);
            ql = qr;
        }
        Ok(SymMps { sites })
    }

    /// Total U(1) charge of the state (right boundary bond charge).
    pub fn total_charge(&self) -> i64 {
        self.sites
            .last()
            .map(|s| s.indices()[2].sectors().first().copied().unwrap_or(0))
            .unwrap_or(0)
    }
}

/// θ-space effective Hamiltonian over SymmetricTensor rank-4 vectors.
struct SymEffH2<'a, T: LinalgScalar> {
    l: &'a SymmetricTensor<T>,
    w1: &'a SymmetricTensor<T>,
    w2: &'a SymmetricTensor<T>,
    r: &'a SymmetricTensor<T>,
}

impl<'a, T: LinalgScalar> LinearOp<T> for SymEffH2<'a, T> {
    type V = SymmetricTensor<T>;
    fn matvec(&self, theta: &SymmetricTensor<T>) -> SymmetricTensor<T> {
        // L(b,w,k) θ(k,p1,p2,kr) → (b,w,p1,p2,kr)
        let x = tensordot_sym(self.l, theta, &[2], &[0]).unwrap();
        // × W1(wl,po,pi,wr) over (w~wl, p1~pi) → (b,p2,kr,po1,w')
        let x = tensordot_sym(&x, self.w1, &[1, 2], &[0, 2]).unwrap();
        // × W2 over (w'~wl, p2~pi) → (b,kr,po1,po2,w'')
        let x = tensordot_sym(&x, self.w2, &[4, 1], &[0, 2]).unwrap();
        // × R(b_r,w_r,k_r) over (kr~k_r, w''~w_r) → (b,po1,po2,br)
        tensordot_sym(&x, self.r, &[1, 4], &[2, 1]).unwrap()
    }
}

pub struct SymDmrg;

impl SymDmrg {
    /// Two-site symmetric DMRG from a product-state start, whose charge
    /// (any, not only 0) the ground state search keeps. Mirrors the
    /// dense driver; every contraction goes through the #834-validated
    /// block-sparse path, so only conserving sectors are ever touched.
    pub fn run<T>(
        mpo: &[SymmetricTensor<T>],
        psi0: &SymMps<T>,
        cfg: &DmrgConfig,
    ) -> Result<(f64, SymMps<T>), TnError>
    where
        T: LinalgScalar + tn_core::tensor::RandomScalar,
    {
        Self::run_observed(mpo, psi0, cfg, &mut |_| true)
    }

    /// Like [`SymDmrg::run`], but emits a [`DmrgEvent`] per elementary
    /// update, with per-bond (charge, dimension) sector tables. The
    /// observer may BLOCK (animation pacing) and returns `false` to abort.
    pub fn run_observed<T>(
        mpo: &[SymmetricTensor<T>],
        psi0: &SymMps<T>,
        cfg: &DmrgConfig,
        obs: &mut dyn FnMut(DmrgEvent) -> bool,
    ) -> Result<(f64, SymMps<T>), TnError>
    where
        T: LinalgScalar + tn_core::tensor::RandomScalar,
    {
        let l = psi0.sites.len();
        if mpo.len() != l || l < 2 {
            return Err(err("MPO/MPS mismatch or chain too short"));
        }
        let mut psi = psi0.clone();

        // Trivial boundary environments. All charges are 0, except that the
        // state's right end carries its total charge, on ket and bra.
        let triv_l = {
            let mk = |f, lab: &str| TensorIndex::from_charges(Symmetry::U1, &[0], f, lab);
            let indices = vec![mk(Flow::In, "b")?, mk(Flow::Out, "w")?, mk(Flow::Out, "k")?];
            SymmetricTensor::from_dense(&tn_core::Tensor::<T>::ones(&[1, 1, 1]), indices, 1e-14)?
        };
        let triv_r = {
            let mk = |q, f, lab: &str| TensorIndex::from_charges(Symmetry::U1, &[q], f, lab);
            let q = psi.total_charge();
            // right env contracts sites' right legs: bra_r OUT→env IN? bra
            // right leg after bar is IN ⇒ env leg OUT is wrong; mirror of
            // left: (bra OUT, w IN, ket IN)
            let indices = vec![
                mk(q, Flow::Out, "b")?,
                mk(0, Flow::In, "w")?,
                mk(q, Flow::In, "k")?,
            ];
            SymmetricTensor::from_dense(&tn_core::Tensor::<T>::ones(&[1, 1, 1]), indices, 1e-14)?
        };

        let absorb_left = |e: &SymmetricTensor<T>,
                           a: &SymmetricTensor<T>,
                           w: &SymmetricTensor<T>|
         -> Result<SymmetricTensor<T>, TnError> {
            let bra = a.bar();
            let t1 = tensordot_sym(e, &bra, &[0], &[0])?; // (w,k,pb,b')
            let t2 = tensordot_sym(&t1, w, &[0, 2], &[0, 1])?; // (k,b',pi,w')
            tensordot_sym(&t2, a, &[0, 2], &[0, 1]) // (b',w',k')
        };
        let absorb_right = |e: &SymmetricTensor<T>,
                            a: &SymmetricTensor<T>,
                            w: &SymmetricTensor<T>|
         -> Result<SymmetricTensor<T>, TnError> {
            let bra = a.bar();
            let t1 = tensordot_sym(&bra, e, &[2], &[0])?; // (b,pb,w,k)
            let t2 = tensordot_sym(&t1, w, &[1, 2], &[1, 3])?; // (b,k,wl,pi)
            tensordot_sym(&t2, a, &[1, 3], &[2, 1]) // (b,wl,k')
        };

        let mut renv: Vec<SymmetricTensor<T>> = vec![triv_r.clone(); l + 1];
        for k in (1..l).rev() {
            renv[k] = absorb_right(&renv[k + 1], &psi.sites[k], &mpo[k])?;
        }
        let mut lenv: Vec<SymmetricTensor<T>> = vec![triv_l.clone(); l + 1];

        let spec = TruncationSpec {
            max_singular_values: Some(cfg.max_bond_dim),
            max_truncation_err: cfg.svd_trunc_err,
            normalize: false,
        };

        let mut last_e = f64::INFINITY;
        let mut aborted = false;
        'sweeps: for sweep in 0..cfg.num_sweeps {
            let mut e_now = last_e;
            for k in 0..l - 1 {
                let (e, upd) =
                    Self::optimize_bond(&mut psi, mpo, &lenv, &renv, k, cfg, &spec, true)?;
                e_now = e;
                lenv[k + 1] = absorb_left(&lenv[k], &psi.sites[k], &mpo[k])?;
                if !obs(DmrgEvent::Bond(BondUpdate {
                    sweep,
                    bond: k,
                    moving_right: true,
                    energy: e,
                    ..upd
                })) {
                    last_e = e_now;
                    aborted = true;
                    break 'sweeps;
                }
            }
            for k in (0..l - 1).rev() {
                let (e, upd) =
                    Self::optimize_bond(&mut psi, mpo, &lenv, &renv, k, cfg, &spec, false)?;
                e_now = e;
                renv[k + 1] = absorb_right(&renv[k + 2], &psi.sites[k + 1], &mpo[k + 1])?;
                if !obs(DmrgEvent::Bond(BondUpdate {
                    sweep,
                    bond: k,
                    moving_right: false,
                    energy: e,
                    ..upd
                })) {
                    last_e = e_now;
                    aborted = true;
                    break 'sweeps;
                }
            }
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
        Ok((last_e, psi))
    }

    #[allow(clippy::too_many_arguments)]
    fn optimize_bond<T>(
        psi: &mut SymMps<T>,
        mpo: &[SymmetricTensor<T>],
        lenv: &[SymmetricTensor<T>],
        renv: &[SymmetricTensor<T>],
        k: usize,
        cfg: &DmrgConfig,
        spec: &TruncationSpec,
        moving_right: bool,
    ) -> Result<(f64, BondUpdate), TnError>
    where
        T: LinalgScalar + tn_core::tensor::RandomScalar,
    {
        let theta0 = tensordot_sym(&psi.sites[k], &psi.sites[k + 1], &[2], &[0])?;
        let op = SymEffH2 {
            l: &lenv[k],
            w1: &mpo[k],
            w2: &mpo[k + 1],
            r: &renv[k + 2],
        };
        let ground = lanczos_ground(&op, &theta0, cfg.lanczos_max_iter, cfg.lanczos_tol)?;
        let theta = ground.eigenvector.relabeled(&["l", "p1", "p2", "r"])?;
        let site_sz = {
            let td = theta.todense();
            if td.shape()[1] == 2 && td.shape()[2] == 2 {
                crate::dmrg::theta_site_obs(&td, &crate::ops::sz()).ok()
            } else {
                None
            }
        };
        let f = svd_sym(&theta, &["l", "p1"], &["p2", "r"], "bond", spec)?;
        // renormalize the kept spectrum to unit 2-norm
        let s2: f64 = f.s.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
        let spectrum: Vec<f64> = {
            let mut s: Vec<f64> = f.s.iter().map(|v| v / s2).collect();
            s.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());
            s
        };
        let bond_idx = f.vh.indices()[0].clone();
        let sectors: Vec<(i64, usize)> = bond_idx
            .sectors()
            .iter()
            .zip(bond_idx.multiplicities().iter())
            .map(|(&q, &m)| (q, m as usize))
            .collect();
        let upd = BondUpdate {
            sweep: 0,
            bond: 0,
            moving_right,
            energy: 0.0,
            bond_dim: bond_idx.dim(),
            spectrum,
            truncation_err: f.truncation_err,
            sectors: Some(sectors),
            site_sz,
            site_sx: None,
        };
        // build diag(s/s2) as a symmetric matrix on the bond
        let bond_in = f.vh.indices()[0].clone();
        let bond_out = f.u.indices().last().unwrap().clone();
        let sdiag = {
            let dim = bond_in.dim();
            let mut dense = tn_core::Tensor::<T>::zeros(&[dim, dim]);
            for (i, &v) in f.s.iter().enumerate() {
                dense.set(&[i, i], T::from_real(<T as Scalar>::Real::from_f64(v / s2)))?;
            }
            // S sits BETWEEN U (bond OUT) and Vh (bond IN): its own legs
            // must be the flipped counterparts (IN, OUT) with equal charges.
            SymmetricTensor::from_dense(
                &dense,
                vec![
                    bond_out.flip_flow().relabel("sl"),
                    bond_in.flip_flow().relabel("sr"),
                ],
                1e-14,
            )?
        };
        if moving_right {
            psi.sites[k] = f.u;
            psi.sites[k + 1] = tensordot_sym(&sdiag, &f.vh, &[1], &[0])?;
        } else {
            psi.sites[k + 1] = f.vh;
            psi.sites[k] = tensordot_sym(&f.u, &sdiag, &[2], &[0])?;
        }
        Ok((ground.eigenvalue, upd))
    }
}

/// Left-canonicalize helper is not needed for the driver above (product
/// start is already right-canonical: all bonds are dimension 1).
#[allow(dead_code)]
fn _unused<T: LinalgScalar>(_q: SymQr<T>) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mpo::AutoMpo;
    use crate::mps::Mps;
    use crate::ops::{sm, sp, sz};

    fn heisenberg(l: usize) -> Mpo<f64> {
        let mut am = AutoMpo::<f64>::new(l, 2);
        for i in 0..l - 1 {
            am.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
            am.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
            am.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
        }
        am.build().unwrap()
    }

    #[test]
    fn symmetrize_mpo_roundtrips_and_rejects_nonconserving() {
        let l = 4;
        let mpo = heisenberg(l);
        let sym = symmetrize_mpo(&mpo, &[1, -1], 1e-12).unwrap();
        for (k, s) in sym.iter().enumerate() {
            assert!((&s.todense() - mpo.site(k)).norm() < 1e-12, "site {k}");
        }
        // Sx breaks U(1): symmetrization must fail
        let mut bad = AutoMpo::<f64>::new(3, 2);
        bad.add_term(1.0, &[(0, &crate::ops::sx())]).unwrap();
        let bad_mpo = bad.build().unwrap();
        assert!(symmetrize_mpo(&bad_mpo, &[1, -1], 1e-12).is_err());
    }

    #[test]
    fn neel_product_state_is_sz_zero() {
        let basis: Vec<usize> = (0..6).map(|i| i % 2).collect();
        let psi = SymMps::<f64>::product_state(&[1, -1], &basis).unwrap();
        assert_eq!(psi.total_charge(), 0);
    }

    #[test]
    fn symmetric_dmrg_l8_matches_dense_dmrg_and_conserves() {
        let l = 8;
        let mpo = heisenberg(l);
        let sym_mpo = symmetrize_mpo(&mpo, &[1, -1], 1e-12).unwrap();
        let basis: Vec<usize> = (0..l).map(|i| i % 2).collect();
        let psi0 = SymMps::<f64>::product_state(&[1, -1], &basis).unwrap();
        let cfg = DmrgConfig {
            max_bond_dim: 16,
            num_sweeps: 14,
            ..Default::default()
        };
        let (e_sym, psi) = SymDmrg::run(&sym_mpo, &psi0, &cfg).unwrap();

        // dense reference on the same problem
        let dense_psi0 = Mps::<f64>::random(l, 2, 16, 7).unwrap();
        let dense = crate::dmrg::Dmrg::run(&mpo, &dense_psi0, &cfg).unwrap();
        assert!(
            (e_sym - dense.energy).abs() < 1e-8,
            "sym {e_sym} vs dense {}",
            dense.energy
        );
        // sector conserved and bonds genuinely block-sparse
        assert_eq!(psi.total_charge(), 0);
        let mid = &psi.sites[l / 2];
        assert!(
            mid.indices()[0].n_sectors() > 1,
            "expected multi-sector bond, got {:?}",
            mid.indices()[0].sectors()
        );
    }

    /// A product state with any charge leads to the lowest energy among the
    /// states with that charge, by exact diagonalization of its block.
    #[test]
    fn finds_the_lowest_energy_of_every_charge() {
        let l = 6;
        let mpo = heisenberg(l);
        let sym_mpo = symmetrize_mpo(&mpo, &[1, -1], 1e-12).unwrap();
        let h = mpo.to_dense().unwrap();
        for n_down in 0..=l {
            let states: Vec<usize> = (0..1usize << l)
                .filter(|s| s.count_ones() as usize == n_down)
                .collect();
            let mut block = tn_core::Tensor::<f64>::zeros(&[states.len(), states.len()]);
            for (i, &a) in states.iter().enumerate() {
                for (j, &b) in states.iter().enumerate() {
                    block.set(&[i, j], h.get(&[a, b]).unwrap()).unwrap();
                }
            }
            let eigh = tn_linalg::eigh(&block).unwrap();
            let exact = eigh.values.get(&[0]).unwrap();

            // the down spins, spread over the chain
            let basis: Vec<usize> = (0..l)
                .map(|i| (i + 1) * n_down / l - i * n_down / l)
                .collect();
            let charge = l as i64 - 2 * n_down as i64;
            let psi0 = SymMps::<f64>::product_state(&[1, -1], &basis).unwrap();
            assert_eq!(psi0.total_charge(), charge);
            let cfg = DmrgConfig {
                max_bond_dim: 8,
                num_sweeps: 14,
                ..Default::default()
            };
            let (e, psi) = SymDmrg::run(&sym_mpo, &psi0, &cfg)
                .unwrap_or_else(|err| panic!("charge {charge}: {err}"));
            println!("charge {charge}: {e:.12}, exact {exact:.12}");
            assert!((e - exact).abs() < 1e-8, "charge {charge}: {e} vs {exact}");
            assert_eq!(psi.total_charge(), charge);
        }
    }
}
