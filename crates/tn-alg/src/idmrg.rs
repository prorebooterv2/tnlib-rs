//! Infinite DMRG (M15): 2-site unit cell, after tenax `algorithms/idmrg.py`.
//!
//! Three phases: (1) warmup growth χ = 1 → χmax with incrementally
//! accumulated environments; (2) replace the environments with the true
//! FIXED-POINT environments of the half-infinite chains, solved channel by
//! channel over the MPO's triangular structure — channels with self-loops
//! (e.g. the λ·I channel of an exponentially decaying interaction) solve
//! (1 − T)x = b with GMRES; (3) self-consistent 2-site sweeps where the
//! energy per site is the energy DIFFERENCE between consecutive sweeps
//! divided by the two sites added, with periodic unit-cell
//! re-orthogonalization.
//!
//! The bulk MPO tensor W carries legs (wl, po, pi, wr) like finite MPO
//! sites. The "start" channel (left boundary state) and "done" channel
//! (accumulated-interaction state) are auto-detected from W's structure,
//! so both tenax's layout (start = Dw−1, done = 0) and the transposed
//! convention work.

use tn_core::scalar::{RealScalar, Scalar};
use tn_core::tensor::RandomScalar;
use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::{LinalgScalar, LinearOp, TruncationSpec, gmres, lanczos_ground, svd_truncated};

use crate::dmrg::{EffH2, absorb_left, absorb_right};

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// Bulk Heisenberg/XXZ W-matrix (5, 2, 2, 5), tenax channel layout
/// (start = 4, done = 0): H = Σ Jz·SzSz + (Jxy/2)(S⁺S⁻ + S⁻S⁺) + hz·Sz.
pub fn bulk_w_heisenberg(jz: f64, jxy: f64, hz: f64) -> Tensor<f64> {
    use crate::ops::{id2, sm, sp, sz};
    let (i2, p, m, z) = (id2(), sp(), sm(), sz());
    let mut w = Tensor::<f64>::zeros(&[5, 2, 2, 5]);
    let mut put = |a: usize, b: usize, o: &Tensor<f64>, c: f64| {
        for i in 0..2 {
            for j in 0..2 {
                w.set(&[a, i, j, b], c * o.get(&[i, j]).unwrap()).unwrap();
            }
        }
    };
    put(0, 0, &i2, 1.0);
    put(1, 0, &p, 1.0);
    put(2, 0, &m, 1.0);
    put(3, 0, &z, 1.0);
    put(4, 0, &z, hz);
    put(4, 1, &m, jxy / 2.0);
    put(4, 2, &p, jxy / 2.0);
    put(4, 3, &z, jz);
    put(4, 4, &i2, 1.0);
    w
}

/// (d, d) operator block W\[row, :, :, col\].
fn w_block<T: LinalgScalar>(w: &Tensor<T>, row: usize, col: usize) -> Tensor<T> {
    let d = w.shape()[1];
    let mut out = Tensor::<T>::zeros(&[d, d]);
    for i in 0..d {
        for j in 0..d {
            out.set(&[i, j], w.get(&[row, i, j, col]).unwrap()).unwrap();
        }
    }
    out
}

fn block_is_zero<T: LinalgScalar>(b: &Tensor<T>) -> bool {
    RealScalar::to_f64(b.norm()) < 1e-14
}

fn block_is_identity<T: LinalgScalar>(b: &Tensor<T>) -> bool {
    let d = b.shape()[0];
    let mut acc = 0.0;
    for i in 0..d {
        for j in 0..d {
            let v = b.get(&[i, j]).unwrap();
            let t = if i == j { T::one() } else { T::zero() };
            acc += RealScalar::to_f64(Scalar::abs_sq(v - t));
        }
    }
    acc.sqrt() < 1e-12
}

/// Detect the (start, done) channels of a bulk W: start is the unique
/// channel whose COLUMN holds only the diagonal identity (nothing feeds
/// it), done the unique channel whose ROW holds only the diagonal
/// identity (it feeds nothing but itself).
pub fn detect_channels<T: LinalgScalar>(w: &Tensor<T>) -> Result<(usize, usize), TnError> {
    let sh = w.shape();
    if sh.len() != 4 || sh[3] != sh[0] || sh[1] != sh[2] {
        return Err(err("bulk W must have shape (Dw, d, d, Dw)"));
    }
    let dw = sh[0];
    if dw < 2 {
        return Err(err("bulk W needs at least 2 channels"));
    }
    let mut start = None;
    let mut done = None;
    for k in 0..dw {
        if !block_is_identity(&w_block(w, k, k)) {
            continue;
        }
        let col_clean = (0..dw)
            .filter(|&j| j != k)
            .all(|j| block_is_zero(&w_block(w, j, k)));
        let row_clean = (0..dw)
            .filter(|&j| j != k)
            .all(|j| block_is_zero(&w_block(w, k, j)));
        if col_clean && !row_clean && start.replace(k).is_some() {
            return Err(err("ambiguous start channel in bulk W"));
        }
        if row_clean && !col_clean && done.replace(k).is_some() {
            return Err(err("ambiguous done channel in bulk W"));
        }
    }
    match (start, done) {
        (Some(s), Some(f)) => Ok((s, f)),
        _ => Err(err(
            "bulk W lacks identifiable start/done channels (not a triangular FSM MPO)",
        )),
    }
}

/// Left transfer with operator block: T(x)(b', k') =
/// Σ conj(A)(b, po, b')·O(po, pi)·A(k, pi, k')·x(b, k).
fn transfer_l<T: LinalgScalar>(
    a: &Tensor<T>,
    o: &Tensor<T>,
    x: &Tensor<T>,
) -> Result<Tensor<T>, TnError> {
    let t1 = tensordot(x, &a.conj(), &[0], &[0])?; // (k, po, b')
    let t2 = tensordot(&t1, o, &[1], &[0])?; // (k, b', pi)
    let t3 = tensordot(&t2, a, &[0, 2], &[0, 1])?; // (b', k')
    Ok(t3)
}

/// Right transfer with operator block: T(x)(b, k) =
/// Σ conj(A)(b, po, b'')·O(po, pi)·A(k, pi, k'')·x(b'', k'').
fn transfer_r<T: LinalgScalar>(
    a: &Tensor<T>,
    o: &Tensor<T>,
    x: &Tensor<T>,
) -> Result<Tensor<T>, TnError> {
    let t1 = tensordot(&a.conj(), x, &[2], &[0])?; // (b, po, k'')
    let t2 = tensordot(&t1, o, &[1], &[0])?; // (b, k'', pi)
    let t3 = tensordot(&t2, a, &[1, 2], &[2, 1])?; // (b, k)
    Ok(t3)
}

/// (1 − T_O) for GMRES on self-loop channels.
struct ShiftedTransfer<'a, T: LinalgScalar> {
    a: &'a Tensor<T>,
    o: &'a Tensor<T>,
    left: bool,
}

impl<'a, T: LinalgScalar> LinearOp<T> for ShiftedTransfer<'a, T> {
    type V = Tensor<T>;
    fn matvec(&self, x: &Tensor<T>) -> Tensor<T> {
        let t = if self.left {
            transfer_l(self.a, self.o, x)
        } else {
            transfer_r(self.a, self.o, x)
        }
        .expect("transfer contraction");
        x - &t
    }
}

fn eye<T: LinalgScalar>(n: usize) -> Tensor<T> {
    let mut m = Tensor::<T>::zeros(&[n, n]);
    for i in 0..n {
        m.set(&[i, i], T::one()).unwrap();
    }
    m
}

/// Solve one side's fixed-point channel system. `left`: vacuum channel =
/// start (identity), zeroed channel = done; feeders of channel k are rows
/// j with W(j,·,·,k) ≠ 0. `right`: mirrored (vacuum = done, zeroed =
/// start, feeders of channel k are columns j with W(k,·,·,j) ≠ 0).
fn solve_env_channels<T: LinalgScalar>(
    a: &Tensor<T>,
    w: &Tensor<T>,
    left: bool,
    tol: f64,
) -> Result<(Tensor<T>, Tensor<T>), TnError> {
    let (start, done) = detect_channels(w)?; // also checks the shape of w
    let dw = w.shape()[0];
    let chi = if left { a.shape()[2] } else { a.shape()[0] };
    let (vacuum, zeroed) = if left { (start, done) } else { (done, start) };

    let mut ch: Vec<Option<Tensor<T>>> = vec![None; dw];
    ch[vacuum] = Some(eye(chi));
    ch[zeroed] = Some(Tensor::<T>::zeros(&[chi, chi]));
    let mut done_source = Tensor::<T>::zeros(&[chi, chi]);

    let feed = |j: usize, k: usize| {
        if left {
            w_block(w, j, k)
        } else {
            w_block(w, k, j)
        }
    };
    loop {
        let unsolved: Vec<usize> = (0..dw).filter(|&k| ch[k].is_none()).collect();
        if unsolved.is_empty() {
            break;
        }
        let mut progressed = false;
        'chan: for &k in &unsolved {
            let mut source = Tensor::<T>::zeros(&[chi, chi]);
            for (j, cj) in ch.iter().enumerate() {
                if j == k {
                    continue;
                }
                let o = feed(j, k);
                if block_is_zero(&o) {
                    continue;
                }
                match cj {
                    None => continue 'chan, // dependency unsolved yet
                    Some(x) => {
                        let t = if left {
                            transfer_l(a, &o, x)?
                        } else {
                            transfer_r(a, &o, x)?
                        };
                        source = &source + &t;
                    }
                }
            }
            let self_loop = w_block(w, k, k);
            let x = if block_is_zero(&self_loop) {
                source
            } else {
                let op = ShiftedTransfer {
                    a,
                    o: &self_loop,
                    left,
                };
                gmres(&op, &source, None, 30, 40, tol)?
            };
            ch[k] = Some(x);
            progressed = true;
        }
        if !progressed {
            return Err(err(
                "MPO channel graph is not triangularly solvable (cyclic dependencies)",
            ));
        }
    }

    // Source feeding the zeroed (energy-accumulating) channel: its trace
    // against the density matrix is the energy per site.
    for (j, cj) in ch.iter().enumerate() {
        if j == zeroed {
            continue;
        }
        let o = feed(j, zeroed);
        if block_is_zero(&o) {
            continue;
        }
        let x = cj.as_ref().unwrap();
        let t = if left {
            transfer_l(a, &o, x)?
        } else {
            transfer_r(a, &o, x)?
        };
        done_source = &done_source + &t;
    }

    // assemble E(b, w, k)
    let mut env = Tensor::<T>::zeros(&[chi, dw, chi]);
    for (k, x) in ch.iter().enumerate() {
        let x = x.as_ref().unwrap();
        for b in 0..chi {
            for kk in 0..chi {
                env.set(&[b, k, kk], x.get(&[b, kk]).unwrap()).unwrap();
            }
        }
    }
    Ok((env, done_source))
}

/// Fixed-point left environment L(b, w, k) of the half-infinite chain
/// built from a LEFT-isometric bulk tensor `a_l` (χ, d, χ). The done
/// channel is set to zero (it holds only the extensive energy shift).
pub fn solve_left_env<T: LinalgScalar>(
    a_l: &Tensor<T>,
    w: &Tensor<T>,
    tol: f64,
) -> Result<Tensor<T>, TnError> {
    Ok(solve_env_channels(a_l, w, true, tol)?.0)
}

/// Fixed-point right environment R(b, w, k) from a RIGHT-isometric bulk
/// tensor `a_r` (χ, d, χ); the start channel is zeroed.
pub fn solve_right_env<T: LinalgScalar>(
    a_r: &Tensor<T>,
    w: &Tensor<T>,
    tol: f64,
) -> Result<Tensor<T>, TnError> {
    Ok(solve_env_channels(a_r, w, false, tol)?.0)
}

#[derive(Debug, Clone)]
pub struct IdmrgConfig {
    /// Maximum bond dimension χ.
    pub max_bond_dim: usize,
    /// Maximum phase-3 self-consistency sweeps.
    pub max_sweeps: usize,
    /// Stop when the per-site energy difference drops below this.
    pub convergence_tol: f64,
    pub lanczos_max_iter: usize,
    pub lanczos_tol: f64,
    /// GMRES tolerance for the environment fixed-point solves.
    pub gmres_tol: f64,
}

impl Default for IdmrgConfig {
    fn default() -> Self {
        IdmrgConfig {
            max_bond_dim: 32,
            max_sweeps: 200,
            convergence_tol: 1e-8,
            lanczos_max_iter: 60,
            lanczos_tol: 1e-12,
            gmres_tol: 1e-12,
        }
    }
}

#[derive(Debug)]
pub struct IdmrgResult<T: Scalar> {
    /// Converged ground-state energy per site.
    pub energy_per_site: f64,
    pub energies_per_step: Vec<f64>,
    pub converged: bool,
    /// Left-canonical unit-cell tensor (χ, d, χ).
    pub a_l: Tensor<T>,
    /// Right-canonical unit-cell tensor (χ, d, χ).
    pub a_r: Tensor<T>,
    /// Center-bond Schmidt spectrum, unit 2-norm.
    pub s_center: Vec<f64>,
}

fn f<T: LinalgScalar>(v: f64) -> T {
    T::from_real(<T as Scalar>::Real::from_f64(v))
}

/// Optimize theta with Lanczos, split by truncated SVD.
/// Returns (E_total, A_L, A_R, s_normalized).
#[allow(clippy::type_complexity)]
fn optimize_cell<T: LinalgScalar>(
    theta0: &Tensor<T>,
    l_env: &Tensor<T>,
    w: &Tensor<T>,
    r_env: &Tensor<T>,
    cfg: &IdmrgConfig,
) -> Result<(f64, Tensor<T>, Tensor<T>, Vec<f64>), TnError> {
    let op = EffH2 {
        l: l_env,
        w1: w,
        w2: w,
        r: r_env,
    };
    let ground = lanczos_ground(&op, theta0, cfg.lanczos_max_iter, cfg.lanczos_tol)?;
    let th = ground.eigenvector;
    let (cl, d1, d2, cr) = (th.shape()[0], th.shape()[1], th.shape()[2], th.shape()[3]);
    let spec = TruncationSpec {
        max_singular_values: Some(cfg.max_bond_dim),
        max_truncation_err: None,
        normalize: false,
    };
    let fsv = svd_truncated(&th.reshape(&[cl * d1, d2 * cr])?, &spec)?;
    let chi = fsv.s.len();
    let mut s: Vec<f64> = (0..chi)
        .map(|i| RealScalar::to_f64(fsv.s.get(&[i]).unwrap()))
        .collect();
    let n2: f64 = s.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
    for v in &mut s {
        *v /= n2;
    }
    let a_l = fsv.u.reshape(&[cl, d1, chi])?;
    let a_r = fsv.vh.reshape(&[chi, d2, cr])?;
    Ok((ground.eigenvalue, a_l, a_r, s))
}

/// theta = A_L · diag(s) · A_R, unit-normalized.
fn cell_theta<T: LinalgScalar>(
    a_l: &Tensor<T>,
    s: &[f64],
    a_r: &Tensor<T>,
) -> Result<Tensor<T>, TnError> {
    let chi = s.len();
    let mut smat = Tensor::<T>::zeros(&[chi, chi]);
    for (i, &v) in s.iter().enumerate() {
        smat.set(&[i, i], f::<T>(v))?;
    }
    let th = tensordot(&tensordot(a_l, &smat, &[2], &[0])?, a_r, &[2], &[0])?;
    let n = RealScalar::to_f64(th.norm()).max(1e-300);
    Ok(th.scale(f::<T>(1.0 / n)))
}

/// Trivial χ = 1 boundary environments selecting the start/done channel.
fn trivial_envs<T: LinalgScalar>(w: &Tensor<T>) -> Result<(Tensor<T>, Tensor<T>), TnError> {
    let (start, done) = detect_channels(w)?; // also checks the shape of w
    let dw = w.shape()[0];
    let mut l = Tensor::<T>::zeros(&[1, dw, 1]);
    l.set(&[0, start, 0], T::one())?;
    let mut r = Tensor::<T>::zeros(&[1, dw, 1]);
    r.set(&[0, done, 0], T::one())?;
    Ok((l, r))
}

/// Embed `prev` into a (χ, d, d, χ) tensor plus seeded noise, normalized.
fn warm_theta<T: LinalgScalar + RandomScalar>(
    prev: Option<&Tensor<T>>,
    chi: usize,
    d: usize,
    seed: u64,
) -> Result<Tensor<T>, TnError> {
    let mut th = match prev {
        Some(p) if p.shape() == [chi, d, d, chi] => p.clone(),
        Some(p) => {
            let mut t = Tensor::<T>::zeros(&[chi, d, d, chi]);
            let (oc, ocr) = (p.shape()[0], p.shape()[3]);
            for a in 0..oc.min(chi) {
                for i in 0..d {
                    for j in 0..d {
                        for b in 0..ocr.min(chi) {
                            t.set(&[a, i, j, b], p.get(&[a, i, j, b]).unwrap())?;
                        }
                    }
                }
            }
            let noise = Tensor::<T>::rand_normal(&[chi, d, d, chi], seed);
            &t + &noise.scale(f::<T>(1e-3))
        }
        None => Tensor::<T>::rand_normal(&[chi, d, d, chi], seed),
    };
    let n = RealScalar::to_f64(th.norm()).max(1e-300);
    th = th.scale(f::<T>(1.0 / n));
    Ok(th)
}

pub struct Idmrg;

impl Idmrg {
    /// Ground-state energy per site of the infinite chain defined by the
    /// bulk MPO tensor `w` (Dw, d, d, Dw).
    pub fn run<T: LinalgScalar + RandomScalar>(
        w: &Tensor<T>,
        cfg: &IdmrgConfig,
    ) -> Result<IdmrgResult<T>, TnError> {
        // ---- phase 1: warmup growth ----
        let (mut l_env, mut r_env) = trivial_envs(w)?;
        let d = w.shape()[1];
        let mut chi = 1usize;
        let mut theta_prev: Option<Tensor<T>> = None;
        let mut seed = 1u64;
        loop {
            let th0 = warm_theta(theta_prev.as_ref(), chi, d, seed)?;
            seed += 1;
            let (_e, al, ar, s) = optimize_cell(&th0, &l_env, w, &r_env, cfg)?;
            l_env = absorb_left(&l_env, &al, w)?;
            r_env = absorb_right(&r_env, &ar, w)?;
            theta_prev = Some(cell_theta(&al, &s, &ar)?);
            let grown = s.len() > chi;
            chi = s.len();
            // with one state per site, bonds stay at 1, whatever χmax is
            if chi >= cfg.max_bond_dim || !grown {
                break;
            }
        }

        // ---- phase 2: one square optimization so A_L/A_R are (χ, d, χ) ----
        let th0 = warm_theta(theta_prev.as_ref(), chi, d, seed)?;
        let (_e, al, ar, s) = optimize_cell(&th0, &l_env, w, &r_env, cfg)?;
        let (mut a_l, mut a_r, mut s_center) = (al, ar, s);

        // seed the loop with fixed-point environments (the accumulated
        // warmup environments teleported to the infinite-chain limit)
        l_env = solve_left_env(&a_l, w, cfg.gmres_tol)?;
        r_env = solve_right_env(&a_r, w, cfg.gmres_tol)?;

        // ---- phase 3: self-consistent sweeps. The environments seeded by
        // the fixed-point solve accumulate one unit cell per sweep; the
        // energy per site is the total-energy difference between
        // consecutive sweeps over the two added sites (McCulloch). The
        // e-difference sequence decays geometrically with the subleading
        // transfer eigenvalue onto a period-2 limit cycle — the two
        // inequivalent bonds of the 2-site cell carry slightly different
        // energies at finite χ. The physical energy per site is the PAIR
        // MEAN, and convergence is measured on consecutive pair means. ----
        let mut energies = Vec::new();
        let mut e_prev_total: Option<f64> = None;
        let mut converged = false;
        for _sweep in 0..cfg.max_sweeps {
            let th0 = cell_theta(&a_l, &s_center, &a_r)?;
            let (e_total, al, ar, s) = optimize_cell(&th0, &l_env, w, &r_env, cfg)?;
            a_l = al;
            a_r = ar;
            s_center = s;
            l_env = absorb_left(&l_env, &a_l, w)?;
            r_env = absorb_right(&r_env, &a_r, w)?;
            if let Some(p) = e_prev_total {
                energies.push((e_total - p) / 2.0);
            }
            e_prev_total = Some(e_total);
            let n = energies.len();
            if n >= 3 {
                let mean_now = 0.5 * (energies[n - 1] + energies[n - 2]);
                let mean_prev = 0.5 * (energies[n - 2] + energies[n - 3]);
                if (mean_now - mean_prev).abs() < cfg.convergence_tol {
                    converged = true;
                    break;
                }
            }
        }

        let n = energies.len();
        let e_site = match n {
            0 => 0.0,
            1 => energies[0],
            _ => 0.5 * (energies[n - 1] + energies[n - 2]),
        };
        Ok(IdmrgResult {
            energy_per_site: e_site,
            energies_per_step: energies,
            converged,
            a_l,
            a_r,
            s_center,
        })
    }
}

#[cfg(test)]
mod driver_tests {
    use super::*;

    #[test]
    fn idmrg_heisenberg_energy_per_site_matches_bethe_ansatz() {
        let w = bulk_w_heisenberg(1.0, 1.0, 0.0);
        let cfg = IdmrgConfig {
            max_bond_dim: 8,
            max_sweeps: 300,
            ..Default::default()
        };
        let res = Idmrg::run(&w, &cfg).unwrap();
        let exact = 0.25 - std::f64::consts::LN_2;
        let errv = (res.energy_per_site - exact).abs();
        println!(
            "iDMRG Heisenberg chi=8: e/site = {:.10}, exact = {:.10}, err = {errv:.2e}, sweeps = {}, converged = {}",
            res.energy_per_site,
            exact,
            res.energies_per_step.len(),
            res.converged
        );
        let n = res.energies_per_step.len();
        let lo = n.saturating_sub(12);
        for (i, e) in res.energies_per_step[lo..].iter().enumerate() {
            println!("  step {}: e = {e:.12}", lo + i);
        }
        assert!(res.converged, "iDMRG did not converge");
        // χ=8 floor: the 2-site cell's bond alternation dominates
        assert!(errv < 1e-3, "e/site error {errv:.2e} exceeds 1e-3");
    }

    #[test]
    #[ignore = "heavy: run with --release -- --ignored"]
    fn idmrg_heisenberg_chi32_meets_roadmap_ac() {
        let w = bulk_w_heisenberg(1.0, 1.0, 0.0);
        let cfg = IdmrgConfig {
            max_bond_dim: 32,
            max_sweeps: 800,
            ..Default::default()
        };
        let res = Idmrg::run(&w, &cfg).unwrap();
        let exact = 0.25 - std::f64::consts::LN_2;
        let errv = (res.energy_per_site - exact).abs();
        println!(
            "iDMRG Heisenberg chi=32: e/site = {:.10}, err = {errv:.2e}, sweeps = {}",
            res.energy_per_site,
            res.energies_per_step.len()
        );
        assert!(res.converged);
        assert!(errv < 5e-5, "chi=32 e/site error {errv:.2e} exceeds 5e-5");
    }

    /// With one state per site, no bond can grow, so the warmup can't wait
    /// until they reach χ. The energy is the sum of the terms, here a field
    /// h on each site and a coupling j between neighbours.
    #[test]
    fn idmrg_with_one_state_per_site_returns() {
        let (h, j) = (0.3, 0.25);
        let data = vec![
            1.0, 0.0, 0.0, // done
            1.0, 0.0, 0.0, // one more site for the coupling
            h, j, 1.0, // start
        ];
        let w = Tensor::from_vec(data, &[3, 1, 1, 3]).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(Idmrg::run(&w, &IdmrgConfig::default()));
        });
        let res = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("the run doesn't end")
            .unwrap();
        assert!(res.converged);
        assert_eq!(res.s_center.len(), 1);
        let e = res.energy_per_site;
        assert!((e - (h + j)).abs() < 1e-12, "e = {e}");
    }

    #[test]
    fn bulk_tensors_of_other_ranks_are_an_error() {
        for shape in [&[][..], &[3], &[3, 2], &[3, 2, 2], &[3, 2, 2, 3, 1]] {
            let w = Tensor::<f64>::ones(shape);
            assert!(detect_channels(&w).is_err(), "{shape:?}");
            assert!(
                Idmrg::run(&w, &IdmrgConfig::default()).is_err(),
                "{shape:?}"
            );
            let a = Tensor::<f64>::ones(&[1, 2, 1]);
            assert!(solve_left_env(&a, &w, 1e-12).is_err(), "{shape:?}");
            assert!(solve_right_env(&a, &w, 1e-12).is_err(), "{shape:?}");
        }
    }

    #[test]
    fn idmrg_exp_decay_zz_is_exact_and_exercises_gmres() {
        // classical model: ground state is a (Neel) product state, energy
        // per site is the geometric series −J/(4(1+λ)).
        let (j, lam) = (1.0, 0.5);
        let w = super::env_tests::bulk_w_exp_zz(j, lam);
        let cfg = IdmrgConfig {
            max_bond_dim: 4,
            ..Default::default()
        };
        let res = Idmrg::run(&w, &cfg).unwrap();
        let exact = -j / (4.0 * (1.0 + lam));
        let errv = (res.energy_per_site - exact).abs();
        println!(
            "iDMRG exp-ZZ: e/site = {:.12}, exact = {exact:.12}, err = {errv:.2e}",
            res.energy_per_site
        );
        assert!(errv < 1e-8, "exp-ZZ error {errv:.2e} exceeds 1e-8");
    }
}

#[cfg(test)]
mod env_tests {
    use super::*;
    use crate::mpo::{AutoMpo, Mpo};
    use crate::ops::{sm, sp, sz};

    /// Exponentially decaying Ising: H = Σ_{i<j} J·λ^{j−i−1}·Sz_i·Sz_j.
    /// Channel 1 carries a λ·I self-loop → exercises the GMRES path.
    pub(super) fn bulk_w_exp_zz(j: f64, lam: f64) -> Tensor<f64> {
        let z = sz();
        let mut w = Tensor::<f64>::zeros(&[3, 2, 2, 3]);
        for i in 0..2 {
            for k in 0..2 {
                let zv = z.get(&[i, k]).unwrap();
                let iv = if i == k { 1.0 } else { 0.0 };
                w.set(&[0, i, k, 0], iv).unwrap();
                w.set(&[1, i, k, 0], zv).unwrap();
                w.set(&[1, i, k, 1], lam * iv).unwrap();
                w.set(&[2, i, k, 1], j * zv).unwrap();
                w.set(&[2, i, k, 2], iv).unwrap();
            }
        }
        w
    }

    #[test]
    fn heisenberg_bulk_w_matches_finite_autompo() {
        let w = bulk_w_heisenberg(1.0, 1.0, 0.0);
        let (start, done) = detect_channels(&w).unwrap();
        assert_eq!((start, done), (4, 0));

        // finite L=4 chain assembled from the bulk tensor
        let d = 2;
        let dw = 5;
        let mut first = Tensor::<f64>::zeros(&[1, d, d, dw]);
        let mut last = Tensor::<f64>::zeros(&[dw, d, d, 1]);
        for a in 0..dw {
            for i in 0..d {
                for k in 0..d {
                    first
                        .set(&[0, i, k, a], w.get(&[start, i, k, a]).unwrap())
                        .unwrap();
                    last.set(&[a, i, k, 0], w.get(&[a, i, k, done]).unwrap())
                        .unwrap();
                }
            }
        }
        let bulk_mpo = Mpo::from_sites(vec![first, w.clone(), w.clone(), last]).unwrap();

        let mut auto = AutoMpo::<f64>::new(4, 2);
        for i in 0..3 {
            auto.add_term(1.0, &[(i, &sz()), (i + 1, &sz())]).unwrap();
            auto.add_term(0.5, &[(i, &sp()), (i + 1, &sm())]).unwrap();
            auto.add_term(0.5, &[(i, &sm()), (i + 1, &sp())]).unwrap();
        }
        let reference = auto.build().unwrap();
        let diff = &bulk_mpo.to_dense().unwrap() - &reference.to_dense().unwrap();
        assert!(diff.norm() < 1e-13);
    }

    #[test]
    fn exp_zz_bulk_has_self_loop_and_detects_channels() {
        let w = bulk_w_exp_zz(1.0, 0.5);
        assert_eq!(detect_channels(&w).unwrap(), (2, 0));
        assert!(!block_is_zero(&w_block(&w, 1, 1)), "λ·I self-loop expected");
    }

    fn random_left_isometry(chi: usize, d: usize, seed: u64) -> Tensor<f64> {
        let m = Tensor::<f64>::rand_normal(&[chi * d, chi], seed);
        let f = tn_linalg::qr(&m).unwrap();
        f.q.reshape(&[chi, d, chi]).unwrap()
    }

    fn random_right_isometry(chi: usize, d: usize, seed: u64) -> Tensor<f64> {
        let m = Tensor::<f64>::rand_normal(&[chi, d * chi], seed);
        let f = tn_linalg::qr(&m.t().contiguous()).unwrap();
        f.q.t().contiguous().reshape(&[chi, d, chi]).unwrap()
    }

    /// The defining property: absorbing one more site into the fixed-point
    /// environment reproduces it exactly on every channel except the
    /// energy-accumulating one.
    fn assert_fixed_point(w: &Tensor<f64>, chi: usize, seed: u64) {
        let (start, done) = detect_channels(w).unwrap();
        let a_l = random_left_isometry(chi, w.shape()[1], seed);
        let l = solve_left_env(&a_l, w, 1e-12).unwrap();
        let l2 = absorb_left(&l, &a_l, w).unwrap();
        let a_r = random_right_isometry(chi, w.shape()[1], seed + 1);
        let r = solve_right_env(&a_r, w, 1e-12).unwrap();
        let r2 = absorb_right(&r, &a_r, w).unwrap();
        let dw = w.shape()[0];
        for k in 0..dw {
            let (mut dl, mut dr) = (0.0f64, 0.0f64);
            for b in 0..chi {
                for kk in 0..chi {
                    dl += (l2.get(&[b, k, kk]).unwrap() - l.get(&[b, k, kk]).unwrap()).powi(2);
                    dr += (r2.get(&[b, k, kk]).unwrap() - r.get(&[b, k, kk]).unwrap()).powi(2);
                }
            }
            if k != done {
                assert!(dl.sqrt() < 1e-10, "left channel {k} residual {}", dl.sqrt());
            }
            if k != start {
                assert!(
                    dr.sqrt() < 1e-10,
                    "right channel {k} residual {}",
                    dr.sqrt()
                );
            }
        }
    }

    #[test]
    fn heisenberg_envs_satisfy_fixed_point_equations() {
        assert_fixed_point(&bulk_w_heisenberg(1.0, 1.0, 0.0), 6, 11);
    }

    #[test]
    fn exp_zz_envs_satisfy_fixed_point_equations_via_gmres() {
        assert_fixed_point(&bulk_w_exp_zz(1.0, 0.5), 5, 13);
    }
}
