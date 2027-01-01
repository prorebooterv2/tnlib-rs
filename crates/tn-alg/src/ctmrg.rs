//! Directional CTMRG (M17, forward only): corner-transfer-matrix
//! environments for an infinite square lattice tiled by one 4-leg bulk
//! tensor — a classical Boltzmann tensor or an iPEPS double layer.
//!
//! Environment conventions follow tenax (`ipeps_rdm.py` / CTMEnvironment):
//! corners C1..C4 are (χ, χ), edges T1..T4 are (χ, D², χ) with
//!   C1(down, right)   T1(left, bulk↓, right)   C2(left, down)
//!   T4(top, bulk→, bottom)                     T2(top, bulk←, bottom)
//!   C4(up, right)     T3(left, bulk↑, right)   C3(up, left)
//!
//! Each sweep runs four directional moves. A move grows the two adjacent
//! corners with their edges (e.g. left: C1·T1 and C4·T3) plus the edge
//! with the bulk (T4·a), and truncates the enlarged (χ·D²) bond with a pair
//! of projectors. For [`ProjectorMethod::Svd`] they come from the network of
//! 2 × 2 sites with its environment (Corboz, Rice, Troyer, arXiv:1402.2859):
//!
//! 1. The bond cuts the network into two halves, X and Y, each a matrix
//!    (cut bond, opposite bond) made of two quadrants C·T·T·a.
//! 2. Each half becomes X = U S V† → F = U·√S, which spans the same space with
//!    better conditioning (Fishman et al., arXiv:1711.05881, appendix A).
//! 3. M = Fxᵀ · Fy = U S V†,  P₁ = Fy·V·S^(−1/2),  P₂ = Fx·Ū·S^(−1/2)
//!    (arXiv:2502.10298 Eq. 10), cut to the χ largest singular values.
//!
//! They are bi-orthogonal (P₂ᵀP₁ = I); the bond identity is replaced by P₁·P₂ᵀ,
//! the first-corner side absorbing P₁ and the second-corner side P₂.
//! The bond between the halves conjugates neither of them, so M has a
//! transpose, and not an adjoint, which matters for complex tensors.
//!
//! M is as large as the enlarged bond, so the bonds can grow. The product
//! C1gᵀ · C4g of [`ProjectorMethod::SvdCorners`] is only (χ, χ), and they can't.

use tn_core::scalar::{RealScalar, Scalar};
use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::{LinalgScalar, TruncationSpec, svd_truncated};

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

fn f<T: LinalgScalar>(v: f64) -> T {
    T::from_real(<T as Scalar>::Real::from_f64(v))
}

/// Divide by the element of largest magnitude (phase/sign gauge fix +
/// normalization, as in tenax `_phase_fix_normalize_tensor`).
fn phase_fix_normalize<T: LinalgScalar>(t: &Tensor<T>) -> Result<Tensor<T>, TnError> {
    let mut best = T::zero();
    let mut best_a = 0.0f64;
    for v in t.iter_logical() {
        let a = RealScalar::to_f64(Scalar::abs_sq(v));
        if a > best_a {
            best_a = a;
            best = v;
        }
    }
    if best_a == 0.0 {
        return Err(err("CTM tensor collapsed to zero"));
    }
    Ok(t.scale(T::one() / best))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectorMethod {
    /// Oblique, bi-orthogonal projectors from the two halves of the 2 × 2
    /// network around the bond, as in tenax's default recipe ("2x2"). The
    /// bonds grow up to [`CtmConfig::chi`].
    Svd,
    /// The same kind of projectors, but from the two grown corners alone.
    /// This is what `Svd` was up to version 0.2.0, and tenax's old recipe
    /// ("1x1"). It is the cheapest, but the projectors' rank is at most the
    /// present bond dimension. So the bonds never grow beyond the dimension
    /// of the bulk tensor's legs, D² for an iPEPS, however large χ is, and
    /// sites without the lattice's symmetry often don't converge. Use it to
    /// reproduce old results.
    SvdCorners,
    /// Isometric projectors from eigh of C1g·C1g† + C4g·C4g†. The bonds grow
    /// up to χ. Exact for symmetric classical models, but runs for an iPEPS
    /// often end on a plateau, with a less accurate environment than `Svd`.
    Eigh,
}

#[derive(Debug, Clone)]
pub struct CtmConfig {
    /// Largest environment bond dimension χ.
    ///
    /// The bonds start at the dimension of the bulk tensor's legs, D² for an
    /// iPEPS, and grow up to χ, or are cut to it in the first sweep. With
    /// [`ProjectorMethod::Svd`], the default, they stay smaller than χ if the
    /// singular values fall below [`sv_floor`](Self::sv_floor) first. With
    /// [`ProjectorMethod::SvdCorners`], they never grow.
    pub chi: usize,
    pub max_iter: usize,
    pub min_iter: usize,
    /// Convergence tolerance on the corner singular-value metric.
    pub conv_tol: f64,
    /// Projector singular values at or below this, relative to the largest,
    /// are dropped, since the projectors contain S^(−1/2). `Svd` uses at least
    /// ten times the relative precision of the elements, which is more than
    /// the default in single precision.
    pub sv_floor: f64,
    /// Corner SVs below this (relative to the leading one) are excluded
    /// from the convergence metric — near-degenerate tail states swap
    /// order between sweeps and churn the tail while observables are
    /// long converged.
    pub sv_metric_floor: f64,
    /// Stop when the SV metric has not improved for this many sweeps, and
    /// no bond has grown. With [`ProjectorMethod::Eigh`], corner multiplets
    /// cut by χ can oscillate forever while observables are long converged.
    /// With the others, a run can end in a cycle of two environments if χ is
    /// small for the site; try another χ then.
    pub plateau_patience: usize,
    pub projector: ProjectorMethod,
}

impl Default for CtmConfig {
    fn default() -> Self {
        CtmConfig {
            chi: 16,
            max_iter: 200,
            min_iter: 4,
            conv_tol: 1e-10,
            sv_floor: 1e-12,
            sv_metric_floor: 1e-4,
            plateau_patience: 30,
            projector: ProjectorMethod::Svd,
        }
    }
}

/// Convergence report from [`CtmEnv::converge`].
#[derive(Debug, Clone, Copy)]
pub struct CtmInfo {
    /// SV metric dropped below `conv_tol`, with no bond still growing.
    pub converged: bool,
    pub iterations: usize,
    /// Final SV metric (the plateau floor when not converged).
    pub sv_diff: f64,
}

/// CTM environment of a single-site unit cell.
#[derive(Debug, Clone)]
pub struct CtmEnv<T: Scalar> {
    pub c1: Tensor<T>,
    pub c2: Tensor<T>,
    pub c3: Tensor<T>,
    pub c4: Tensor<T>,
    pub t1: Tensor<T>,
    pub t2: Tensor<T>,
    pub t3: Tensor<T>,
    pub t4: Tensor<T>,
}

/// Isometric projector pair for the enlarged bond between two grown corners
/// `c1g`, `c4g`, with the meaning as in [`cross_projectors`].
fn eigh_projectors<T: LinalgScalar>(
    c1g: &Tensor<T>,
    c4g: &Tensor<T>,
    cfg: &CtmConfig,
) -> Result<(Tensor<T>, Tensor<T>), TnError> {
    // ρ = C1g·C1g† + conj(C4g·C4g†) (f × f), isometric P = top-χ
    // eigvecs. P̄·Pᵀ keeps C1gᵀ·P̄·Pᵀ = C1gᵀ if P spans C1g's columns,
    // and P̄·Pᵀ·C4g = C4g if P̄ spans C4g's, hence the conjugate.
    let r1 = tensordot(c1g, &c1g.conj(), &[1], &[1])?;
    let r2 = tensordot(&c4g.conj(), c4g, &[1], &[1])?;
    let rho = &r1 + &r2;
    let n = rho.shape()[0];
    let fe = tn_linalg::eigh(&rho)?;
    let k = cfg.chi.min(n);
    let mut p = Tensor::<T>::zeros(&[n, k]);
    for a in 0..k {
        // gauge: rotate each eigenvector so its largest-|·| entry is
        // real positive (kills iteration-to-iteration sign flips)
        let col = n - 1 - a;
        let mut piv = T::zero();
        let mut piv_a = -1.0f64;
        for i in 0..n {
            let v = fe.vectors.get(&[i, col]).unwrap();
            let m = RealScalar::to_f64(Scalar::abs_sq(v));
            if m > piv_a {
                piv_a = m;
                piv = v;
            }
        }
        let phase = if piv_a > 0.0 {
            piv * f::<T>(1.0 / piv_a.sqrt())
        } else {
            T::one()
        };
        for i in 0..n {
            p.set(&[i, a], fe.vectors.get(&[i, col]).unwrap() / phase)?;
        }
    }
    Ok((p.conj(), p))
}

/// Relative precision of the elements: the distance from 1 to the next number.
fn epsilon<T: LinalgScalar>() -> f64 {
    let mut eps = 1.0f64;
    let above_one = |v: f64| RealScalar::to_f64(<T as Scalar>::Real::from_f64(1.0 + v)) > 1.0;
    while above_one(eps / 2.0) {
        eps /= 2.0;
    }
    eps
}

/// U·√S of a (cut bond, opposite bond) half of the network, without the
/// singular values at or below `floor` relative to the largest.
fn half_basis<T: LinalgScalar>(half: &Tensor<T>, floor: f64) -> Result<Tensor<T>, TnError> {
    let fsv = tn_linalg::svd(half)?;
    let s: Vec<f64> = fsv.s.iter_logical().map(RealScalar::to_f64).collect();
    let k = s.iter().filter(|&&v| v > floor * s[0]).count().max(1);
    let rows = half.shape()[0];
    let mut basis = Tensor::<T>::zeros(&[rows, k]);
    for (j, v) in s.iter().take(k).enumerate() {
        let w = f::<T>((v / s[0]).sqrt());
        for i in 0..rows {
            basis.set(&[i, j], fsv.u.get(&[i, j]).unwrap() * w)?;
        }
    }
    Ok(basis)
}

/// Projector pair (P₁, P₂) for the bond between `c1g` and `c4g`, two
/// matrices (fused, col) that share the enlarged bond: P₁·P₂ᵀ stands for
/// the bond's identity in c1gᵀ·c4g, so the side of c1g absorbs P₁ and the
/// side of c4g absorbs P₂, as they are.
fn cross_projectors<T: LinalgScalar>(
    c1g: &Tensor<T>,
    c4g: &Tensor<T>,
    cfg: &CtmConfig,
) -> Result<(Tensor<T>, Tensor<T>), TnError> {
    let m = tensordot(c1g, c4g, &[0], &[0])?; // (col1, col2)
    let spec = TruncationSpec {
        max_singular_values: Some(cfg.chi),
        max_truncation_err: None,
        normalize: false,
    };
    let fsv = svd_truncated(&m, &spec)?;
    let k_all = fsv.s.len();
    let s0 = RealScalar::to_f64(fsv.s.get(&[0]).unwrap()).max(1e-300);
    let mut k = k_all;
    for i in 0..k_all {
        if RealScalar::to_f64(fsv.s.get(&[i]).unwrap()) <= cfg.sv_floor * s0 {
            k = i;
            break;
        }
    }
    let k = k.max(1);
    let mut si = Tensor::<T>::zeros(&[k, k]);
    for i in 0..k {
        let v = RealScalar::to_f64(fsv.s.get(&[i]).unwrap());
        si.set(&[i, i], f::<T>(1.0 / v.sqrt()))?;
    }
    // Ū (col1, k), V = Vh† (col2, k)
    let u = {
        let full = fsv.u.conj();
        let rows = full.shape()[0];
        let mut m = Tensor::<T>::zeros(&[rows, k]);
        for i in 0..rows {
            for j in 0..k {
                m.set(&[i, j], full.get(&[i, j]).unwrap())?;
            }
        }
        m
    };
    let v = {
        let vh = fsv.vh.conj();
        let cols = vh.shape()[1];
        let mut m = Tensor::<T>::zeros(&[cols, k]);
        for i in 0..cols {
            for j in 0..k {
                m.set(&[i, j], vh.get(&[j, i]).unwrap())?;
            }
        }
        m
    };
    let p1 = tensordot(c4g, &tn_core::matmul(&v, &si)?, &[1], &[0])?; // (fused, k)
    let p2 = tensordot(c1g, &tn_core::matmul(&u, &si)?, &[1], &[0])?; // (fused, k)
    Ok((p1, p2))
}

/// Sandwich an edge tensor: Σ P₂[f,kt]·Tg[f, mid, f']·P₁[f',kb].
fn sandwich<T: LinalgScalar>(
    p1: &Tensor<T>,
    p2: &Tensor<T>,
    tg: &Tensor<T>,
) -> Result<Tensor<T>, TnError> {
    let x = tensordot(p2, tg, &[0], &[0])?; // (kt, mid, f')
    tensordot(&x, p1, &[2], &[0]) // (kt, mid, kb)
}

/// The bond that a move truncates, by the side of the site it is on.
#[derive(Debug, Clone, Copy)]
enum Cut {
    Left,
    Right,
    Up,
    Down,
}

impl<T: LinalgScalar> CtmEnv<T> {
    /// The four enlarged quadrants C·T·T·a in the order of C1..C4, as
    /// matrices (vertical bond, horizontal bond). Each bond has the
    /// environment's leg first, then the bulk's, like the grown corners.
    fn quadrants(&self, a: &Tensor<T>) -> Result<[Tensor<T>; 4], TnError> {
        let fuse = |t: Tensor<T>, axes: [usize; 4]| -> Result<Tensor<T>, TnError> {
            let t = t.permute(&axes)?.contiguous();
            let s = t.shape().to_vec();
            phase_fix_normalize(&t.reshape(&[s[0] * s[1], s[2] * s[3]])?)
        };
        let x = tensordot(&self.c1, &self.t1, &[1], &[0])?; // (a, u, c)
        let x = tensordot(&self.t4, &x, &[0], &[0])?; // (l, g, u, c)
        let x = tensordot(&x, a, &[0, 2], &[2, 0])?; // (g, c, d, r)
        let q1 = fuse(x, [0, 2, 1, 3])?;
        let x = tensordot(&self.t1, &self.c2, &[2], &[0])?; // (b, u, e)
        let x = tensordot(&x, &self.t2, &[2], &[0])?; // (b, u, r, m)
        let x = tensordot(&x, a, &[1, 2], &[0, 3])?; // (b, m, d, l)
        let q2 = fuse(x, [1, 2, 0, 3])?;
        let x = tensordot(&self.t3, &self.c3, &[2], &[1])?; // (i, d, m)
        let x = tensordot(&x, &self.t2, &[2], &[2])?; // (i, d, e, r)
        let x = tensordot(&x, a, &[1, 3], &[1, 3])?; // (i, e, u, l)
        let q3 = fuse(x, [1, 2, 0, 3])?;
        let x = tensordot(&self.c4, &self.t3, &[1], &[0])?; // (g, d, j)
        let x = tensordot(&self.t4, &x, &[2], &[0])?; // (a, l, d, j)
        let x = tensordot(&x, a, &[1, 2], &[2, 1])?; // (a, j, u, r)
        let q4 = fuse(x, [0, 2, 1, 3])?;
        Ok([q1, q2, q3, q4])
    }

    /// Projector pair for the bond `cut` between the grown corners `first`
    /// and `second`; see [`cross_projectors`].
    fn projectors(
        &self,
        a: &Tensor<T>,
        cut: Cut,
        first: &Tensor<T>,
        second: &Tensor<T>,
        cfg: &CtmConfig,
    ) -> Result<(Tensor<T>, Tensor<T>), TnError> {
        match cfg.projector {
            ProjectorMethod::Eigh => return eigh_projectors(first, second, cfg),
            ProjectorMethod::SvdCorners => return cross_projectors(first, second, cfg),
            ProjectorMethod::Svd => {}
        }
        let [q1, q2, q3, q4] = self.quadrants(a)?;
        // two quadrants, joined at their horizontal or vertical bond
        let row = |p: &Tensor<T>, q: &Tensor<T>| tensordot(p, q, &[1], &[1]);
        let col = |p: &Tensor<T>, q: &Tensor<T>| tensordot(p, q, &[0], &[0]);
        let (x, y) = match cut {
            Cut::Left => (row(&q1, &q2)?, row(&q4, &q3)?),
            Cut::Right => (row(&q2, &q1)?, row(&q3, &q4)?),
            Cut::Up => (col(&q1, &q4)?, col(&q2, &q3)?),
            Cut::Down => (col(&q4, &q1)?, col(&q3, &q2)?),
        };
        let cfg = &CtmConfig {
            sv_floor: cfg.sv_floor.max(10.0 * epsilon::<T>()),
            ..cfg.clone()
        };
        let x = half_basis(&x, cfg.sv_floor)?;
        let y = half_basis(&y, cfg.sv_floor)?;
        cross_projectors(&x, &y, cfg)
    }

    /// Biased initial environment from boundary-contracting the bulk
    /// tensor with a generic (symmetry-breaking) weight vector.
    pub fn init(a: &Tensor<T>) -> Result<Self, TnError> {
        if a.shape().len() != 4 {
            return Err(err("CTM bulk tensor must have 4 legs (u, d, l, r)"));
        }
        let dims = a.shape().to_vec();
        let w = |n: usize| -> Tensor<T> {
            let mut v = Tensor::<T>::zeros(&[n]);
            for i in 0..n {
                v.set(&[i], f::<T>(1.0 / (1.0 + 0.3 * i as f64))).unwrap();
            }
            v
        };
        let close = |axes: &[usize]| -> Result<Tensor<T>, TnError> {
            let mut t = a.clone();
            // contract highest axis first so indices stay valid
            let mut ax: Vec<usize> = axes.to_vec();
            ax.sort_unstable_by(|x, y| y.cmp(x));
            for &axis in &ax {
                t = tensordot(&t, &w(dims[axis]), &[axis], &[0])?;
            }
            Ok(t)
        };
        // a legs (u, d, l, r)
        let c1 = close(&[0, 2])?; // (d, r) = (down, right)
        let t1 = close(&[0])?.permute(&[1, 0, 2])?.contiguous(); // (l, d, r)
        let c2 = close(&[0, 3])?.permute(&[1, 0])?.contiguous(); // (l, d)
        let t2 = close(&[3])?.permute(&[0, 2, 1])?.contiguous(); // (u, l, d)
        let c3 = close(&[1, 3])?; // (u, l)
        let t3 = close(&[1])?.permute(&[1, 0, 2])?.contiguous(); // (l, u, r)
        let c4 = close(&[1, 2])?; // (u, r)
        let t4 = close(&[2])?.permute(&[0, 2, 1])?.contiguous(); // (u, r, d)
        Ok(CtmEnv {
            c1: phase_fix_normalize(&c1)?,
            c2: phase_fix_normalize(&c2)?,
            c3: phase_fix_normalize(&c3)?,
            c4: phase_fix_normalize(&c4)?,
            t1: phase_fix_normalize(&t1)?,
            t2: phase_fix_normalize(&t2)?,
            t3: phase_fix_normalize(&t3)?,
            t4: phase_fix_normalize(&t4)?,
        })
    }

    fn left_move(&mut self, a: &Tensor<T>, cfg: &CtmConfig) -> Result<(), TnError> {
        let d2 = a.shape()[0];
        let (chi_a, chi_g) = (self.c1.shape()[0], self.c4.shape()[0]);
        let c1g = tensordot(&self.c1, &self.t1, &[1], &[0])? // (a, u, c)
            .reshape(&[chi_a * d2, self.t1.shape()[2]])?;
        let c4g = tensordot(&self.c4, &self.t3, &[1], &[0])? // (g, d, j)
            .reshape(&[chi_g * d2, self.t3.shape()[2]])?;
        let t4g = tensordot(&self.t4, a, &[1], &[2])? // (a, g, u, d, r)
            .permute(&[0, 2, 4, 1, 3])?
            .contiguous() // (a, u, r, g, d)
            .reshape(&[chi_a * d2, d2, chi_g * d2])?;
        let (p1, p2) = self.projectors(a, Cut::Left, &c1g, &c4g, cfg)?;
        let c1n = tensordot(&c1g, &p1, &[0], &[0])?.t().contiguous(); // (k, c)
        let c4n = tensordot(&p2, &c4g, &[0], &[0])?; // (k, j)
        let t4n = sandwich(&p1, &p2, &t4g)?; // (kt, r, kb) = (top, bulk, bottom)
        self.c1 = phase_fix_normalize(&c1n)?;
        self.c4 = phase_fix_normalize(&c4n)?;
        self.t4 = phase_fix_normalize(&t4n)?;
        Ok(())
    }

    fn right_move(&mut self, a: &Tensor<T>, cfg: &CtmConfig) -> Result<(), TnError> {
        let d2 = a.shape()[0];
        let c2g = tensordot(&self.t1, &self.c2, &[2], &[0])? // (b, u, e)
            .permute(&[2, 1, 0])?
            .contiguous() // (e, u, b)
            .reshape(&[self.c2.shape()[1] * d2, self.t1.shape()[0]])?;
        let c3g = tensordot(&self.t3, &self.c3, &[2], &[1])? // (i, d, m)
            .permute(&[2, 1, 0])?
            .contiguous() // (m, d, i)
            .reshape(&[self.c3.shape()[0] * d2, self.t3.shape()[0]])?;
        let t2g = tensordot(a, &self.t2, &[3], &[1])? // (u, d, l, e, m)
            .permute(&[3, 0, 2, 4, 1])?
            .contiguous() // (e, u, l, m, d)
            .reshape(&[self.t2.shape()[0] * d2, d2, self.t2.shape()[2] * d2])?;
        let (p1, p2) = self.projectors(a, Cut::Right, &c2g, &c3g, cfg)?;
        let c2n = tensordot(&c2g, &p1, &[0], &[0])?; // (b, k) = (left, down)
        let c3n = tensordot(&p2, &c3g, &[0], &[0])?; // (k, i) = (up, left)
        let t2n = sandwich(&p1, &p2, &t2g)?; // (top, bulk, bottom)
        self.c2 = phase_fix_normalize(&c2n)?;
        self.c3 = phase_fix_normalize(&c3n)?;
        self.t2 = phase_fix_normalize(&t2n)?;
        Ok(())
    }

    fn up_move(&mut self, a: &Tensor<T>, cfg: &CtmConfig) -> Result<(), TnError> {
        let d2 = a.shape()[0];
        let c1g = tensordot(&self.c1, &self.t4, &[0], &[0])? // (b, l, g)
            .reshape(&[self.c1.shape()[1] * d2, self.t4.shape()[2]])?;
        let c2g = tensordot(&self.c2, &self.t2, &[1], &[0])? // (c, r, m)
            .reshape(&[self.c2.shape()[0] * d2, self.t2.shape()[2]])?;
        let t1g = tensordot(&self.t1, a, &[1], &[0])? // (b, c, d, l, r)
            .permute(&[0, 3, 2, 1, 4])?
            .contiguous() // (b, l, d, c, r)
            .reshape(&[self.t1.shape()[0] * d2, d2, self.t1.shape()[2] * d2])?;
        let (p1, p2) = self.projectors(a, Cut::Up, &c1g, &c2g, cfg)?;
        let c1n = tensordot(&c1g, &p1, &[0], &[0])?; // (g, k) = (down, right)
        let c2n = tensordot(&p2, &c2g, &[0], &[0])?; // (k, m) = (left, down)
        let t1n = sandwich(&p1, &p2, &t1g)?; // (left, bulk, right)
        self.c1 = phase_fix_normalize(&c1n)?;
        self.c2 = phase_fix_normalize(&c2n)?;
        self.t1 = phase_fix_normalize(&t1n)?;
        Ok(())
    }

    fn down_move(&mut self, a: &Tensor<T>, cfg: &CtmConfig) -> Result<(), TnError> {
        let d2 = a.shape()[0];
        let c4g = tensordot(&self.c4, &self.t4, &[0], &[2])? // (i, a, l)
            .permute(&[0, 2, 1])?
            .contiguous() // (i, l, a)
            .reshape(&[self.c4.shape()[1] * d2, self.t4.shape()[0]])?;
        let c3g = tensordot(&self.c3, &self.t2, &[0], &[2])? // (k, e, r)
            .permute(&[0, 2, 1])?
            .contiguous() // (k, r, e)
            .reshape(&[self.c3.shape()[1] * d2, self.t2.shape()[0]])?;
        let t3g = tensordot(&self.t3, a, &[1], &[1])? // (i, j, u, l, r)
            .permute(&[0, 3, 2, 1, 4])?
            .contiguous() // (i, l, u, j, r)
            .reshape(&[self.t3.shape()[0] * d2, d2, self.t3.shape()[2] * d2])?;
        let (p1, p2) = self.projectors(a, Cut::Down, &c4g, &c3g, cfg)?;
        let c4n = tensordot(&c4g, &p1, &[0], &[0])?; // (a, k) = (up, right)
        let c3n = tensordot(&p2, &c3g, &[0], &[0])?.t().contiguous(); // (e, k) = (up, left)
        let t3n = sandwich(&p1, &p2, &t3g)?; // (left, bulk, right)
        self.c4 = phase_fix_normalize(&c4n)?;
        self.c3 = phase_fix_normalize(&c3n)?;
        self.t3 = phase_fix_normalize(&t3n)?;
        Ok(())
    }

    /// Singular values of each corner, relative to its largest.
    fn corner_svs(&self) -> Result<Vec<Vec<f64>>, TnError> {
        let mut all = Vec::new();
        for c in [&self.c1, &self.c2, &self.c3, &self.c4] {
            let fsv = tn_linalg::svd(c)?;
            let n = fsv.s.shape()[0];
            let mut svs: Vec<f64> = (0..n)
                .map(|i| RealScalar::to_f64(fsv.s.get(&[i]).unwrap()))
                .collect();
            let mx = svs.first().cloned().unwrap_or(1.0).max(1e-300);
            for v in &mut svs {
                *v /= mx;
            }
            all.push(svs);
        }
        Ok(all)
    }

    /// Converge the environment for bulk tensor `a` ((D², D², D², D²)).
    /// All four legs must have the same dimension.
    pub fn converge(a: &Tensor<T>, cfg: &CtmConfig) -> Result<(Self, CtmInfo), TnError> {
        let mut env = Self::init(a)?;
        if a.shape().iter().any(|&d| d != a.shape()[0]) {
            return Err(err(format!(
                "the legs of a CTM bulk tensor must have the same dimension, got {:?}",
                a.shape()
            )));
        }
        let mut prev: Option<Vec<Vec<f64>>> = None;
        // Largest dimension that each of the four bonds has had. A run can't
        // stop while one still grows, as the spectra say little until then.
        let mut widest = [0usize; 4];
        let mut best = f64::INFINITY;
        let mut since_best = 0usize;
        let mut last_diff = f64::INFINITY;
        for it in 0..cfg.max_iter {
            env.left_move(a, cfg)?;
            env.right_move(a, cfg)?;
            env.up_move(a, cfg)?;
            env.down_move(a, cfg)?;
            let svs = env.corner_svs()?;
            let mut grew = false;
            for (w, t) in widest.iter_mut().zip([&env.t1, &env.t2, &env.t3, &env.t4]) {
                grew |= t.shape()[0] > *w;
                *w = t.shape()[0].max(*w);
            }
            if let Some(p) = &prev {
                let mut diff = 0.0f64;
                for (now, before) in svs.iter().zip(p) {
                    for i in 0..now.len().max(before.len()) {
                        let x = now.get(i).cloned().unwrap_or(0.0);
                        let y = before.get(i).cloned().unwrap_or(0.0);
                        if x.max(y) > cfg.sv_metric_floor {
                            diff = diff.max((x - y).abs());
                        }
                    }
                }
                last_diff = diff;
                if it + 1 >= cfg.min_iter && !grew && diff < cfg.conv_tol {
                    return Ok((
                        env,
                        CtmInfo {
                            converged: true,
                            iterations: it + 1,
                            sv_diff: diff,
                        },
                    ));
                }
                if grew || diff < best * 0.98 {
                    best = diff;
                    since_best = 0;
                } else {
                    since_best += 1;
                    if since_best >= cfg.plateau_patience {
                        return Ok((
                            env,
                            CtmInfo {
                                converged: false,
                                iterations: it + 1,
                                sv_diff: diff,
                            },
                        ));
                    }
                }
            }
            prev = Some(svs);
        }
        Ok((
            env,
            CtmInfo {
                converged: false,
                iterations: cfg.max_iter,
                sv_diff: last_diff,
            },
        ))
    }

    /// ⟨X⟩/⟨a⟩ for a 4-leg impurity tensor `x` replacing the bulk `a` at
    /// one site (classical one-site observable).
    pub fn expect_bulk(&self, a: &Tensor<T>, x: &Tensor<T>) -> Result<T, TnError> {
        let ring = |center: &Tensor<T>| -> Result<T, TnError> {
            let l = tensordot(&self.c1, &self.t1, &[1], &[0])?; // (a, u, c)
            let l2 = tensordot(&self.t4, &l, &[0], &[0])?; // (l, g, u, c)
            let mid = tensordot(&l2, center, &[0, 2], &[2, 0])?; // (g, c, d, r)
            let r = tensordot(&self.c2, &self.t2, &[1], &[0])?; // (c, r, m)
            let m2 = tensordot(&mid, &r, &[1, 3], &[0, 1])?; // (g, d, m)
            let b = tensordot(&self.c4, &self.t3, &[1], &[0])?; // (g, d, j)
            let m3 = tensordot(&m2, &b, &[0, 1], &[0, 1])?; // (m, j)
            let s = tensordot(&m3, &self.c3, &[0, 1], &[0, 1])?;
            Ok(s.get(&[]).unwrap())
        };
        let num = ring(x)?;
        let den = ring(a)?;
        Ok(num / den)
    }
}

/// Double-layer tensor of an iPEPS site A(u, d, l, r, s): the physical
/// leg traced, virtual ket/bra legs fused → (D², D², D², D²). If the legs
/// have different dimensions, each becomes the square of its own.
pub fn double_layer<T: LinalgScalar>(a: &Tensor<T>) -> Result<Tensor<T>, TnError> {
    if a.shape().len() != 5 {
        return Err(err("iPEPS site tensor must have 5 legs (u, d, l, r, s)"));
    }
    let dims: Vec<usize> = a.shape()[..4].iter().map(|&d| d * d).collect();
    let x = tensordot(a, &a.conj(), &[4], &[4])?; // (u,d,l,r,U,D,L,R)
    let x = x.permute(&[0, 4, 1, 5, 2, 6, 3, 7])?.contiguous();
    x.reshape(&dims)
}

/// Open double layer (D², D², D², D², d, d) with (ket, bra) phys legs.
fn double_layer_open<T: LinalgScalar>(a: &Tensor<T>) -> Result<Tensor<T>, TnError> {
    let mut dims: Vec<usize> = a.shape()[..4].iter().map(|&d| d * d).collect();
    let d = a.shape()[4];
    dims.extend([d, d]);
    let x = tensordot(a, &a.conj(), &[], &[])?; // (u,d,l,r,s, U,D,L,R,t)
    let x = x.permute(&[0, 5, 1, 6, 2, 7, 3, 8, 4, 9])?.contiguous();
    x.reshape(&dims)
}

/// Trace-normalize then hermitize a (d·d, d·d) RDM matrix (tenax
/// `_normalise_rdm` — the order matters for gauge independence).
fn normalize_rdm<T: LinalgScalar>(m: &Tensor<T>) -> Result<Tensor<T>, TnError> {
    let n = m.shape()[0];
    let mut tr = T::zero();
    for i in 0..n {
        tr += m.get(&[i, i]).unwrap();
    }
    if RealScalar::to_f64(Scalar::abs_sq(tr)) == 0.0 {
        return Err(err("RDM contracted to zero"));
    }
    let m = m.scale(T::one() / tr);
    let mh = m.conj().t().contiguous();
    Ok((&m + &mh).scale(f::<T>(0.5)))
}

/// Horizontal two-site RDM (d, d, d, d) = (s1, s2, s1′, s2′), ported
/// from tenax `_rdm2x1`. The first two legs are the ket's, and the primed
/// ones the bra's.
pub fn rdm2x1<T: LinalgScalar>(a: &Tensor<T>, env: &CtmEnv<T>) -> Result<Tensor<T>, TnError> {
    let d = a.shape()[4];
    let ao = double_layer_open(a)?;
    let ul = tensordot(&env.c1, &env.t1, &[1], &[0])?; // (a, u, c)
    let ur = tensordot(&env.t1, &env.c2, &[2], &[0])?; // (c, u, g)
    let ll = tensordot(&env.c4, &env.t3, &[1], &[0])?; // (g, d, j)
    let lr = tensordot(&env.t3, &env.c3, &[2], &[1])?; // (j, d, m)
    // Lenv (u, c, x, d, j)
    let x1 = tensordot(&ul, &env.t4, &[0], &[0])?; // (u, c, x, g)
    let lenv = tensordot(&x1, &ll, &[3], &[0])?; // (u, c, x, d, j)
    // Renv (c, u, r, j, d)
    let y1 = tensordot(&ur, &env.t2, &[2], &[0])?; // (c, u, r, m)
    let renv = tensordot(&y1, &lr, &[3], &[2])?; // (c, u, r, j, d)
    // Lenv·ao1 → (c, r, j, s, t)
    let la = tensordot(&lenv, &ao, &[0, 3, 2], &[0, 1, 2])?; // (c, j, r, s, t)
    let la = la.permute(&[0, 2, 1, 3, 4])?; // (c, r, j, s, t)
    // Renv·ao2 → (c, j, l, t, v)
    let ra = tensordot(&renv, &ao, &[1, 4, 2], &[0, 1, 3])?; // (c, j, l, t, v)
    let rdm = tensordot(&la, &ra, &[0, 2, 1], &[0, 1, 2])?; // (s, t, u, v)
    let rdm = rdm.permute(&[0, 2, 1, 3])?.contiguous(); // (s1, s2, s1', s2')
    let m = normalize_rdm(&rdm.reshape(&[d * d, d * d])?)?;
    m.reshape(&[d, d, d, d])
}

/// Vertical two-site RDM, ported from tenax `_rdm1x2`.
pub fn rdm1x2<T: LinalgScalar>(a: &Tensor<T>, env: &CtmEnv<T>) -> Result<Tensor<T>, TnError> {
    let d = a.shape()[4];
    let ao = double_layer_open(a)?;
    // top_row (a, u, e)
    let x = tensordot(&env.c1, &env.t1, &[1], &[0])?;
    let top_row = tensordot(&x, &env.c2, &[2], &[0])?;
    // env_row1 (u, l, f, r, g)
    let x = tensordot(&top_row, &env.t4, &[0], &[0])?; // (u, e, l, f)
    let env_row1 = tensordot(&x, &env.t2, &[1], &[0])?; // (u, l, f, r, g)
    // site1 (d, f, g, s, t)
    let s1 = tensordot(&env_row1, &ao, &[0, 1, 3], &[0, 2, 3])?; // (f, g, d, s, t)
    let site1 = s1.permute(&[2, 0, 1, 3, 4])?; // (d, f, g, s, t)
    // T4_ao2 (f, h, p, q, n, w, x)
    let t4ao = tensordot(&env.t4, &ao, &[1], &[2])?;
    // site12 (c, h, q, n, s, t, w, x)
    let s12 = tensordot(&site1, &t4ao, &[0, 1], &[2, 0])?; // (c, s, t, h, q, n, w, x)
    let site12 = s12.permute(&[0, 3, 4, 5, 1, 2, 6, 7])?;
    // site12_r (h, q, i, s, t, w, x)
    let s12r = tensordot(&site12, &env.t2, &[0, 3], &[0, 1])?; // (h, q, s, t, w, x, i)
    let site12_r = s12r.permute(&[0, 1, 6, 2, 3, 4, 5])?;
    // bot_row (h, q, i)
    let x = tensordot(&env.c4, &env.t3, &[1], &[0])?;
    let bot_row = tensordot(&x, &env.c3, &[2], &[1])?;
    let rdm = tensordot(&site12_r.contiguous(), &bot_row, &[0, 1, 2], &[0, 1, 2])?; // (s, t, w, x)
    let rdm = rdm.permute(&[0, 2, 1, 3])?.contiguous(); // (s1, s2, s1', s2')
    let m = normalize_rdm(&rdm.reshape(&[d * d, d * d])?)?;
    m.reshape(&[d, d, d, d])
}

/// One-site RDM (d, d) by tracing site 2 out of the horizontal RDM.
pub fn rdm1<T: LinalgScalar>(a: &Tensor<T>, env: &CtmEnv<T>) -> Result<Tensor<T>, TnError> {
    let r = rdm2x1(a, env)?;
    let d = r.shape()[0];
    let mut m = Tensor::<T>::zeros(&[d, d]);
    for s in 0..d {
        for sp in 0..d {
            let mut acc = T::zero();
            for t in 0..d {
                acc += r.get(&[s, t, sp, t]).unwrap();
            }
            m.set(&[s, sp], acc)?;
        }
    }
    normalize_rdm(&m)
}

/// Energy per site: ⟨gate⟩ on the horizontal plus vertical bond RDMs.
///
/// `gate` is an operator with the legs (o1, o2, i1, i2), as from
/// [`two_site_gate`](crate::tebd::two_site_gate): its element is
/// ⟨o1 o2|gate|i1 i2⟩. The first site is the left one, or the upper one.
pub fn energy_ctm<T: LinalgScalar>(
    a: &Tensor<T>,
    env: &CtmEnv<T>,
    gate: &Tensor<T>,
) -> Result<f64, TnError> {
    let rh = rdm2x1(a, env)?;
    let rv = rdm1x2(a, env)?;
    // tr(ρ·gate): the RDM's first two legs are the ket's, the gate's input
    let eh = tensordot(&rh, gate, &[0, 1, 2, 3], &[2, 3, 0, 1])?;
    let ev = tensordot(&rv, gate, &[0, 1, 2, 3], &[2, 3, 0, 1])?;
    Ok(RealScalar::to_f64(T::real(eh.get(&[]).unwrap()))
        + RealScalar::to_f64(T::real(ev.get(&[]).unwrap())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::in_complex_bases;
    use crate::trg::{ising_beta_critical, ising_tensor};
    use num_complex::Complex64;

    /// Ising impurity tensor with a σ = ±1 insertion at the site.
    fn ising_magnetization_tensor(beta: f64) -> Tensor<f64> {
        let spins = [1.0f64, -1.0];
        let mut q = Tensor::<f64>::zeros(&[2, 2]);
        for a in 0..2 {
            for b in 0..2 {
                q.set(&[a, b], (beta * spins[a] * spins[b]).exp()).unwrap();
            }
        }
        let f = tn_linalg::eigh(&q).unwrap();
        let mut sq = Tensor::<f64>::zeros(&[2, 2]);
        for a in 0..2 {
            for s in 0..2 {
                let mut acc = 0.0;
                for k in 0..2 {
                    acc += f.vectors.get(&[a, k]).unwrap()
                        * f.values.get(&[k]).unwrap().max(0.0).sqrt()
                        * f.vectors.get(&[s, k]).unwrap();
                }
                sq.set(&[a, s], acc).unwrap();
            }
        }
        let mut t = Tensor::<f64>::zeros(&[2, 2, 2, 2]);
        for u in 0..2 {
            for d in 0..2 {
                for l in 0..2 {
                    for r in 0..2 {
                        let mut acc = 0.0;
                        for (s, &sv) in spins.iter().enumerate() {
                            acc += sv
                                * sq.get(&[u, s]).unwrap()
                                * sq.get(&[d, s]).unwrap()
                                * sq.get(&[l, s]).unwrap()
                                * sq.get(&[r, s]).unwrap();
                        }
                        t.set(&[u, d, l, r], acc).unwrap();
                    }
                }
            }
        }
        t
    }

    #[test]
    fn rank1_asymmetric_bulk_is_exact() {
        // rank-1 bulk a(u,d,l,r) = x[u]y[d]z[l]w[r]: exactly solvable for
        // ANY leg wiring. ⟨X⟩ = Σ X(u,d,l,r)·y[u]x[d]w[l]z[r] / (same for a).
        let (x, y, z, w) = (
            vec![1.0, 0.4, -0.2],
            vec![0.9, 0.7, 0.1],
            vec![1.1, -0.3, 0.5],
            vec![0.8, 0.6, -0.4],
        );
        let n = 3;
        let mut a = Tensor::<f64>::zeros(&[n, n, n, n]);
        #[allow(clippy::needless_range_loop)]
        for u in 0..n {
            for d in 0..n {
                for l in 0..n {
                    for r in 0..n {
                        a.set(&[u, d, l, r], x[u] * y[d] * z[l] * w[r]).unwrap();
                    }
                }
            }
        }
        let imp = Tensor::<f64>::rand_normal(&[n, n, n, n], 3);
        let mut num = 0.0;
        let mut den = 0.0;
        #[allow(clippy::needless_range_loop)]
        for u in 0..n {
            for d in 0..n {
                for l in 0..n {
                    for r in 0..n {
                        let wgt = y[u] * x[d] * w[l] * z[r];
                        num += imp.get(&[u, d, l, r]).unwrap() * wgt;
                        den += a.get(&[u, d, l, r]).unwrap() * wgt;
                    }
                }
            }
        }
        let exact = num / den;
        let cfg = CtmConfig {
            chi: 6,
            max_iter: 100,
            conv_tol: 1e-13,
            ..Default::default()
        };
        let (env, info) = CtmEnv::converge(&a, &cfg).unwrap();
        assert!(info.converged);
        let got = env.expect_bulk(&a, &imp).unwrap();
        // rank-1 bulk factorizes exactly — catches wrong legs of the bulk
        // (the fully symmetric Ising tensor cannot), but not a transposed
        // corner, since all environment bonds end up one-dimensional
        assert!(
            (got - exact).abs() < 1e-10,
            "rank-1 observable {got} != exact {exact}"
        );
    }

    #[test]
    fn ising_ctm_magnetization_matches_yang_exact() {
        // ordered phase: |m| = (1 − sinh(2β)⁻⁴)^(1/8)   (Yang 1952)
        let beta = 0.5;
        let a = ising_tensor(beta, 1.0).unwrap();
        let imp = ising_magnetization_tensor(beta);
        let exact = (1.0 - (2.0f64 * beta).sinh().powi(-4)).powf(0.125);
        // disordered phase: m = 0
        let beta2 = 0.3;
        assert!(beta2 < ising_beta_critical());
        let a2 = ising_tensor(beta2, 1.0).unwrap();
        let imp2 = ising_magnetization_tensor(beta2);
        for projector in [ProjectorMethod::Svd, ProjectorMethod::Eigh] {
            let cfg = CtmConfig {
                chi: 16,
                max_iter: 300,
                conv_tol: 1e-12,
                projector,
                ..Default::default()
            };
            let (env, info) = CtmEnv::converge(&a, &cfg).unwrap();
            assert!(
                info.converged || info.sv_diff < 1e-4,
                "CTM neither converged nor plateaued sanely: {info:?}"
            );
            let m = env.expect_bulk(&a, &imp).unwrap().abs();
            let errv = (m - exact).abs();
            println!(
                "{projector:?} beta={beta}: |m| = {m:.10}, Yang = {exact:.10}, err = {errv:.2e} ({info:?})"
            );
            assert!(errv < 1e-6, "magnetization err {errv:.2e} exceeds 1e-6");
            if projector == ProjectorMethod::Svd {
                assert!(info.converged && errv < 1e-12, "{info:?}, err {errv:.2e}");
            }

            let (env2, info2) = CtmEnv::converge(&a2, &cfg).unwrap();
            assert!(info2.converged || info2.sv_diff < 1e-4, "{info2:?}");
            let m2 = env2.expect_bulk(&a2, &imp2).unwrap().abs();
            println!("{projector:?} beta={beta2}: |m| = {m2:.2e}");
            assert!(m2 < 1e-6, "disordered-phase m {m2:.2e} not ~0");
        }

        // The corners alone keep the bond at the bulk's dimension, 2, which
        // is a truncation: the error is 2e-4 at any χ.
        let cfg = CtmConfig {
            conv_tol: 1e-12,
            projector: ProjectorMethod::SvdCorners,
            ..Default::default()
        };
        let (env, info) = CtmEnv::converge(&a, &cfg).unwrap();
        assert!(info.converged, "{info:?}");
        let errv = (env.expect_bulk(&a, &imp).unwrap().abs() - exact).abs();
        assert!((1e-4..3e-4).contains(&errv), "err {errv:.2e}");
    }

    /// In single precision, `sv_floor` is below the rounding errors.
    #[test]
    fn single_precision_drops_the_rounding_errors() {
        let beta = 0.5;
        let single = |t: Tensor<f64>| {
            let data: Vec<f32> = t.iter_logical().map(|v| v as f32).collect();
            Tensor::from_vec(data, t.shape()).unwrap()
        };
        let a = single(ising_tensor(beta, 1.0).unwrap());
        let imp = single(ising_magnetization_tensor(beta));
        let exact = (1.0 - (2.0f64 * beta).sinh().powi(-4)).powf(0.125);
        let cfg = CtmConfig {
            conv_tol: 1e-5,
            ..Default::default()
        };
        let (env, info) = CtmEnv::converge(&a, &cfg).unwrap();
        let m = env.expect_bulk(&a, &imp).unwrap().abs() as f64;
        println!("{m} vs {exact}, bond {:?}, {info:?}", bonds(&env));
        assert!(info.converged, "{info:?}");
        assert!((m - exact).abs() < 1e-5, "{m} vs {exact}");
        assert_eq!(epsilon::<f64>(), f64::EPSILON);
        assert_eq!(epsilon::<num_complex::Complex32>(), f32::EPSILON as f64);
    }

    /// Dimensions of the left, top, right and bottom bonds.
    fn bonds<T: LinalgScalar>(env: &CtmEnv<T>) -> [usize; 4] {
        // both ends of each bond have the same dimension
        assert_eq!(env.t4.shape()[0], env.c1.shape()[0]);
        assert_eq!(env.t4.shape()[2], env.c4.shape()[0]);
        assert_eq!(env.t1.shape()[2], env.c2.shape()[0]);
        assert_eq!(env.t2.shape()[2], env.c3.shape()[0]);
        assert_eq!(env.t3.shape()[2], env.c3.shape()[1]);
        [&env.t4, &env.t1, &env.t2, &env.t3].map(|t| {
            assert_eq!(t.shape()[0], t.shape()[2]);
            t.shape()[0]
        })
    }

    #[test]
    fn bonds_reach_chi_unless_the_spectrum_ends_first() {
        let ising = ising_tensor(0.5, 1.0).unwrap(); // legs of dimension 2
        let mut base = Tensor::<f64>::zeros(&[2, 2, 2, 2, 2]);
        base.set(&[0, 0, 0, 0, 0], 1.0).unwrap();
        let noise = Tensor::<f64>::rand_normal(&[2, 2, 2, 2, 2], 2).scale(0.15);
        let ipeps = double_layer(&(&base + &noise)).unwrap(); // dimension 4
        for bulk in [&ising, &ipeps] {
            for chi in [1, 3, 10] {
                let cfg = CtmConfig {
                    chi,
                    ..Default::default()
                };
                let (env, info) = CtmEnv::converge(bulk, &cfg).unwrap();
                assert_eq!(bonds(&env), [chi; 4], "{info:?}");
            }
        }
        // The spectrum of the Ising model ends at `sv_floor` near 25 values.
        let cfg = CtmConfig {
            chi: 40,
            ..Default::default()
        };
        let (env, info) = CtmEnv::converge(&ising, &cfg).unwrap();
        assert!(info.converged, "{info:?}");
        assert!(bonds(&env).iter().all(|b| (16..40).contains(b)), "{env:?}");
        // a rank-1 bulk needs no bonds
        let ones = Tensor::<f64>::ones(&[2, 2, 2, 2]);
        let (env, _) = CtmEnv::converge(&ones, &cfg).unwrap();
        assert_eq!(bonds(&env), [1; 4]);
        // the corners alone can't let them grow
        let cfg = CtmConfig {
            projector: ProjectorMethod::SvdCorners,
            ..cfg
        };
        let (env, _) = CtmEnv::converge(&ising, &cfg).unwrap();
        assert_eq!(bonds(&env), [2; 4]);
        let (env, _) = CtmEnv::converge(&ipeps, &cfg).unwrap();
        assert_eq!(bonds(&env), [4; 4]);
    }

    /// With a metric that sees only the largest value of each corner, every
    /// sweep looks converged, so only the growing bonds keep the run going.
    #[test]
    fn a_run_does_not_stop_while_the_bonds_grow() {
        let a = ising_tensor(0.5, 1.0).unwrap();
        let cfg = CtmConfig {
            chi: 16,
            min_iter: 1,
            sv_metric_floor: 1.0,
            ..Default::default()
        };
        for projector in [ProjectorMethod::Svd, ProjectorMethod::Eigh] {
            // min_iter = 1 would allow it to stop after the second sweep,
            // and a patience of 0 after any
            for plateau_patience in [0, 30] {
                let cfg = CtmConfig {
                    projector,
                    plateau_patience,
                    ..cfg.clone()
                };
                let (env, info) = CtmEnv::converge(&a, &cfg).unwrap();
                assert_eq!(bonds(&env), [16; 4], "{projector:?}: {info:?}");
            }
        }
    }

    /// A change of basis on the bonds changes no observable, but makes the
    /// site complex, which tests where the projectors are conjugated.
    #[test]
    fn complex_bond_bases_keep_the_magnetization() {
        let beta = 0.5;
        let a = ising_tensor(beta, 1.0).unwrap();
        let imp = ising_magnetization_tensor(beta);
        for projector in [
            ProjectorMethod::Svd,
            ProjectorMethod::SvdCorners,
            ProjectorMethod::Eigh,
        ] {
            for chi in [2, 8] {
                let cfg = CtmConfig {
                    chi,
                    // some bases start between the two ordered states, and
                    // then don't get closer for a while, or lose the other
                    // state by only 2% a sweep
                    max_iter: 1500,
                    conv_tol: 1e-12,
                    plateau_patience: 300,
                    projector,
                    ..Default::default()
                };
                let (env, _) = CtmEnv::converge(&a, &cfg).unwrap();
                let real = env.expect_bulk(&a, &imp).unwrap().abs();
                for seed in 0..3 {
                    let ac = in_complex_bases(&a, seed);
                    let impc = in_complex_bases(&imp, seed);
                    let (env, info) = CtmEnv::converge(&ac, &cfg).unwrap();
                    assert!(
                        info.converged || info.sv_diff < 1e-10,
                        "{projector:?}, chi {chi}, seed {seed}: {info:?}"
                    );
                    let complex = env.expect_bulk(&ac, &impc).unwrap().norm();
                    println!("{projector:?} chi={chi} seed={seed}: {real:.10} {complex:.10}");
                    // χ can cut through equal eigenvalues in different ways,
                    // so the two agree only as well as either is exact
                    assert!(
                        (complex - real).abs() < 1e-6,
                        "{projector:?}, chi {chi}, seed {seed}: {complex} vs {real}"
                    );
                }
            }
        }
    }

    #[test]
    fn product_ipeps_observables_are_exact() {
        // |↑⟩ product iPEPS: D = 1, rdm machinery must give exact values.
        let mut a = Tensor::<f64>::zeros(&[1, 1, 1, 1, 2]);
        a.set(&[0, 0, 0, 0, 0], 1.0).unwrap();
        let dl = double_layer(&a).unwrap();
        let cfg = CtmConfig {
            chi: 2,
            ..Default::default()
        };
        let (env, _) = CtmEnv::converge(&dl, &cfg).unwrap();
        let r1 = rdm1(&a, &env).unwrap();
        let sz = r1.get(&[0, 0]).unwrap() * 0.5 + r1.get(&[1, 1]).unwrap() * (-0.5);
        assert!((sz - 0.5).abs() < 1e-12, "⟨sz⟩ = {sz}");
        // Heisenberg gate on |↑↑⟩: SzSz term only → 1/4 per bond, e = 1/2
        let e = energy_ctm(&a, &env, &heisenberg_gate()).unwrap();
        assert!((e - 0.5).abs() < 1e-12, "e = {e}");
    }

    /// Sy is antisymmetric, so its transpose would give the wrong sign.
    #[test]
    fn energy_of_a_complex_operator_is_not_transposed() {
        // all spins along +y: (|↑⟩ + i|↓⟩)/√2
        let c = Complex64::new;
        let r = 0.5f64.sqrt();
        let a = Tensor::from_vec(vec![c(r, 0.0), c(0.0, r)], &[1, 1, 1, 1, 2]).unwrap();
        let cfg = CtmConfig {
            chi: 2,
            ..Default::default()
        };
        let (env, _) = CtmEnv::converge(&double_layer(&a).unwrap(), &cfg).unwrap();
        // Sy ⊗ 1 with the legs (o1, o2, i1, i2): ⟨↑|Sy|↓⟩ = −i/2
        let mut gate = Tensor::<Complex64>::zeros(&[2, 2, 2, 2]);
        for t in 0..2 {
            gate.set(&[0, t, 1, t], c(0.0, -0.5)).unwrap();
            gate.set(&[1, t, 0, t], c(0.0, 0.5)).unwrap();
        }
        // ⟨Sy⟩ = 1/2 on each of the two bonds per site
        let e = energy_ctm(&a, &env, &gate).unwrap();
        assert!((e - 1.0).abs() < 1e-12, "e = {e}");
    }

    /// S·S on two sites, with the legs (o1, o2, i1, i2).
    fn heisenberg_gate() -> Tensor<f64> {
        use crate::ops::{kron, sm, sp, sz};
        let mut h = kron(&sz(), &sz()).unwrap();
        h = &h + &kron(&sp(), &sm()).unwrap().scale(0.5);
        h = &h + &kron(&sm(), &sp()).unwrap().scale(0.5);
        h.reshape(&[2, 2, 2, 2]).unwrap()
    }

    #[test]
    fn random_ipeps_rdm_consistency() {
        // horizontal and vertical RDMs must agree on the 1-site marginal.
        // Physical-ish input: polarized product state + random perturbation
        // (a fully random tensor is a pathological state for CTM — tenax's
        // own convergence tests document metric floors there).
        let mut base = Tensor::<f64>::zeros(&[2, 2, 2, 2, 2]);
        base.set(&[0, 0, 0, 0, 0], 1.0).unwrap();
        let noise = Tensor::<f64>::rand_normal(&[2, 2, 2, 2, 2], 5);
        let raw = &base + &noise.scale(0.15);
        let a = raw.scale(1.0 / RealScalar::to_f64(raw.norm()));
        let dl = double_layer(&a).unwrap();
        let cfg = CtmConfig {
            chi: 12,
            max_iter: 600,
            conv_tol: 1e-10,
            ..Default::default()
        };
        let (env, info) = CtmEnv::converge(&dl, &cfg).unwrap();
        assert!(
            info.converged || info.sv_diff < 1e-8,
            "CTM did not settle: {info:?}"
        );
        let rh = rdm2x1(&a, &env).unwrap();
        let rv = rdm1x2(&a, &env).unwrap();
        // marginals of site 1 from both
        for s in 0..2 {
            for sp in 0..2 {
                let mut mh = 0.0;
                let mut mv = 0.0;
                for t in 0..2 {
                    mh += rh.get(&[s, t, sp, t]).unwrap();
                    mv += rv.get(&[s, t, sp, t]).unwrap();
                }
                assert!(
                    (mh - mv).abs() < 1e-6,
                    "marginals differ at ({s},{sp}): {mh} vs {mv}"
                );
            }
        }
        // trace and hermiticity (normalize_rdm enforces; sanity)
        let mut tr = 0.0;
        for s1 in 0..2 {
            for s2 in 0..2 {
                tr += rh.get(&[s1, s2, s1, s2]).unwrap();
            }
        }
        assert!((tr - 1.0).abs() < 1e-12);
    }

    /// Legs of different dimensions keep their places in the double layer,
    /// also where a single dimension happens to give the same total size.
    #[test]
    fn double_layer_fuses_each_leg_with_its_own_dimension() {
        let shape = [2, 1, 4, 2, 2];
        let a = Tensor::<f64>::rand_normal(&shape, 1);
        let dl = double_layer(&a).unwrap();
        assert_eq!(dl.shape(), &[4, 1, 16, 4]);
        // ket (1, 0, 3, 0) and bra (0, 0, 2, 1)
        let want: f64 = (0..2)
            .map(|s| a.get(&[1, 0, 3, 0, s]).unwrap() * a.get(&[0, 0, 2, 1, s]).unwrap())
            .sum();
        let got = dl.get(&[2, 0, 3 * 4 + 2, 1]).unwrap();
        assert!((got - want).abs() < 1e-14, "{got} vs {want}");

        // one site can't tile the lattice then, so `converge` refuses it
        let cfg = CtmConfig::default();
        assert!(CtmEnv::converge(&dl, &cfg).is_err());
        assert!(CtmEnv::converge(&Tensor::<f64>::ones(&[2, 2, 4, 1]), &cfg).is_err());
        assert!(CtmEnv::converge(&Tensor::<f64>::ones(&[2, 2, 3, 3]), &cfg).is_err());
    }

    /// Turning the lattice by 90° permutes the corners and edges, so the
    /// energy stays the same only if all four corners are wired alike.
    /// The sites have no symmetry that could hide a transposed corner.
    #[test]
    fn rotated_asymmetric_site_has_the_same_energy() {
        rotated_energies_agree(ProjectorMethod::Svd, 0..2);
        rotated_energies_agree(ProjectorMethod::SvdCorners, 0..5);
    }

    #[test]
    #[ignore = "heavy: run with --release -- --ignored"]
    fn more_rotated_asymmetric_sites_have_the_same_energy() {
        rotated_energies_agree(ProjectorMethod::Svd, 2..5);
    }

    fn rotated_energies_agree(projector: ProjectorMethod, seeds: std::ops::Range<u64>) {
        let cfg = CtmConfig {
            // a turned lattice has the moves in another order, which changes
            // the energy by the order of the truncation error if χ is small
            chi: 10,
            max_iter: 600,
            projector,
            ..Default::default()
        };
        let mut base = Tensor::<f64>::zeros(&[2, 2, 2, 2, 2]);
        base.set(&[0, 0, 0, 0, 0], 1.0).unwrap();
        for seed in seeds {
            let noise = Tensor::<f64>::rand_normal(&[2, 2, 2, 2, 2], seed);
            // with less noise, a wrong corner hardly changes the energy
            let a = &base + &noise.scale(0.15);
            let mut energies = Vec::new();
            for axes in [
                [0, 1, 2, 3, 4],
                [2, 3, 1, 0, 4],
                [1, 0, 3, 2, 4],
                [3, 2, 0, 1, 4],
            ] {
                let turned = a.permute(&axes).unwrap().contiguous();
                let dl = double_layer(&turned).unwrap();
                let (env, info) = CtmEnv::converge(&dl, &cfg).unwrap();
                assert!(
                    info.converged || info.sv_diff < 1e-8,
                    "seed {seed}, {axes:?}: {info:?}"
                );
                energies.push(energy_ctm(&turned, &env, &heisenberg_gate()).unwrap());
            }
            for e in &energies {
                assert!(
                    (e - energies[0]).abs() < 1e-10,
                    "{projector:?}, seed {seed}: rotated energies differ: {energies:?}"
                );
            }
        }
    }
}
