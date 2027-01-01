//! Krylov-space iterative solvers over an abstract vector space:
//! Lanczos (ground state, full reorthogonalization), Lanczos-expm,
//! Arnoldi, and restarted GMRES. Native implementations — no ARPACK.

use num_complex::Complex;
use tn_core::scalar::{RealScalar, Scalar};
use tn_core::{Tensor, TnError};

use crate::facade::{LinalgScalar, eigh};

/// Vector-space operations Krylov solvers need. Implemented for dense
/// `Tensor<T>` (any rank, flattened semantics) here and for
/// `SymmetricTensor<T>` in `tn-sym`.
pub trait KrylovVector<T: Scalar>: Clone {
    /// Conjugated inner product ⟨self|other⟩.
    fn dot(&self, other: &Self) -> T;
    fn norm(&self) -> f64;
    fn scale(&self, s: T) -> Self;
    /// self + alpha · other.
    fn axpy(&self, alpha: T, other: &Self) -> Self;
}

impl<T: LinalgScalar> KrylovVector<T> for Tensor<T> {
    fn dot(&self, other: &Self) -> T {
        self.iter_logical()
            .zip(other.iter_logical())
            .map(|(a, b)| a.conj() * b)
            .fold(T::zero(), |acc, x| acc + x)
    }
    fn norm(&self) -> f64 {
        RealScalar::to_f64(Tensor::norm(self))
    }
    fn scale(&self, s: T) -> Self {
        Tensor::scale(self, s)
    }
    fn axpy(&self, alpha: T, other: &Self) -> Self {
        self.zip_map(other, |a, b| a + alpha * b)
            .expect("Krylov vectors share one space")
    }
}

/// A linear operator over an abstract Krylov vector space.
pub trait LinearOp<T: LinalgScalar> {
    type V: KrylovVector<T>;
    fn matvec(&self, v: &Self::V) -> Self::V;
}

pub struct GroundResult<V> {
    /// Ground (lowest) eigenvalue — real, the operator is assumed Hermitian.
    pub eigenvalue: f64,
    /// Normalized eigenvector.
    pub eigenvector: V,
}

pub struct EigResultIter<T, V> {
    pub eigenvalue: T,
    pub eigenvector: V,
}

/// An error if the operator gave a NaN or an infinity.
fn tridiag_eigh(alphas: &[f64], betas: &[f64]) -> Result<(Vec<f64>, Tensor<f64>), TnError> {
    let k = alphas.len();
    let mut t = Tensor::<f64>::zeros(&[k, k]);
    for (i, &a) in alphas.iter().enumerate() {
        t.set(&[i, i], a).unwrap();
        if i + 1 < k {
            t.set(&[i, i + 1], betas[i]).unwrap();
            t.set(&[i + 1, i], betas[i]).unwrap();
        }
    }
    let e = eigh(&t)?;
    Ok((e.values.iter_logical().collect(), e.vectors))
}

/// For GMRES: whether what is left of the operator's product with the last
/// vector is within rounding of that product. `parts` are the product's
/// numbers along the basis, which were taken away.
///
/// The basis then spans all that the operator can reach. A next vector would
/// consist of rounding errors, and not be orthogonal to the others.
fn is_rounding<T: LinalgScalar>(rest: f64, parts: &[T]) -> bool {
    let taken: f64 = parts
        .iter()
        .map(|&c| RealScalar::to_f64(Scalar::abs_sq(c)))
        .sum();
    let unit = if size_of::<<T as Scalar>::Real>() == 4 {
        f32::EPSILON as f64
    } else {
        f64::EPSILON
    };
    rest <= 10.0 * unit * (taken + rest * rest).sqrt()
}

/// Lanczos with FULL reorthogonalization; builds (basis, alphas, betas)
/// until `max_iter`, breakdown, or `stop` returns true.
type LanczosFactors<V> = (Vec<V>, Vec<f64>, Vec<f64>);

fn lanczos_factorize<T: LinalgScalar, O: LinearOp<T>>(
    op: &O,
    v0: &O::V,
    max_iter: usize,
    mut stop: impl FnMut(&[f64], &[f64]) -> Result<bool, TnError>,
) -> Result<LanczosFactors<O::V>, TnError> {
    let n0 = v0.norm();
    if n0 == 0.0 {
        return Err(TnError::Backend("Lanczos: zero start vector".into()));
    }
    let mut basis: Vec<O::V> =
        vec![v0.scale(T::from_real(<T as Scalar>::Real::from_f64(1.0 / n0)))];
    let mut alphas: Vec<f64> = Vec::new();
    let mut betas: Vec<f64> = Vec::new();
    for j in 0..max_iter {
        let mut w = op.matvec(&basis[j]);
        let alpha = RealScalar::to_f64(T::real(basis[j].dot(&w)));
        alphas.push(alpha);
        // Full reorthogonalization against the whole basis (two passes).
        for _ in 0..2 {
            for u in &basis {
                let c = u.dot(&w);
                w = w.axpy(-c, u);
            }
        }
        let beta = w.norm();
        if beta < 1e-14 || stop(&alphas, &betas)? {
            return Ok((basis, alphas, betas));
        }
        betas.push(beta);
        basis.push(w.scale(T::from_real(<T as Scalar>::Real::from_f64(1.0 / beta))));
    }
    Ok((basis, alphas, betas))
}

/// Ground eigenpair of a Hermitian operator (Lanczos, full reorth).
pub fn lanczos_ground<T: LinalgScalar, O: LinearOp<T>>(
    op: &O,
    v0: &O::V,
    max_iter: usize,
    tol: f64,
) -> Result<GroundResult<O::V>, TnError> {
    let mut last_est = f64::INFINITY;
    let (basis, alphas, _betas) = lanczos_factorize(op, v0, max_iter, |al, be| {
        // Converged when the tridiagonal ground value stabilizes and the
        // residual estimate β_k·|y_last| is small.
        if al.len() < 2 || al.len() != be.len() + 1 {
            return Ok(false);
        }
        let (vals, vecs) = tridiag_eigh(al, be)?;
        let k = al.len();
        let resid = be[k - 2].abs() * vecs.get(&[k - 1, 0]).unwrap().abs();
        let stable = (vals[0] - last_est).abs() < tol;
        last_est = vals[0];
        Ok(stable && resid < tol.max(1e-13) * (1.0 + vals[0].abs()))
    })?;
    let (vals, vecs) = tridiag_eigh(&alphas, &betas_of(&alphas, &_betas))?;
    // basis may hold one more vector than the tridiagonal has columns when
    // the iteration exits at max_iter — reconstruct over alphas.len() only.
    let mut ev = basis[0].scale(T::from_real(<T as Scalar>::Real::from_f64(
        vecs.get(&[0, 0]).unwrap(),
    )));
    for (i, u) in basis.iter().enumerate().take(alphas.len()).skip(1) {
        let y = vecs.get(&[i, 0]).unwrap();
        ev = ev.axpy(T::from_real(<T as Scalar>::Real::from_f64(y)), u);
    }
    let n = ev.norm();
    let ev = ev.scale(T::from_real(<T as Scalar>::Real::from_f64(1.0 / n)));
    Ok(GroundResult {
        eigenvalue: vals[0],
        eigenvector: ev,
    })
}

/// Betas trimmed to match the alphas actually used (basis length).
fn betas_of(alphas: &[f64], betas: &[f64]) -> Vec<f64> {
    betas[..alphas.len().saturating_sub(1).min(betas.len())].to_vec()
}

/// exp(tau·A)·v for Hermitian A via the Lanczos tridiagonal. `tau` may be
/// real (imaginary-time evolution) or complex (real-time, `-i·dt`).
pub fn lanczos_expm<T: LinalgScalar, O: LinearOp<T>>(
    op: &O,
    v0: &O::V,
    tau: T,
    max_iter: usize,
    _tol: f64,
) -> Result<O::V, TnError> {
    let beta0 = v0.norm();
    if beta0 == 0.0 {
        return Ok(v0.clone());
    }
    let (basis, alphas, betas) = lanczos_factorize(op, v0, max_iter, |_, _| Ok(false))?;
    let (vals, vecs) = tridiag_eigh(&alphas, &betas_of(&alphas, &betas))?;
    let k = alphas.len();
    // y = U exp(tau Λ) Uᵀ e1, scaled by ‖v0‖.
    let mut out = basis[0].scale(T::zero());
    for (i, u) in basis.iter().enumerate().take(k) {
        let mut coeff = T::zero();
        for (j, &lam) in vals.iter().enumerate() {
            let phase = Scalar::exp(tau * T::from_real(<T as Scalar>::Real::from_f64(lam)));
            coeff += T::from_real(<T as Scalar>::Real::from_f64(vecs.get(&[i, j]).unwrap()))
                * phase
                * T::from_real(<T as Scalar>::Real::from_f64(vecs.get(&[0, j]).unwrap()));
        }
        out = out.axpy(
            coeff * T::from_real(<T as Scalar>::Real::from_f64(beta0)),
            u,
        );
    }
    Ok(out)
}

/// Dominant eigenpair of a general (complex) operator via Arnoldi.
pub fn arnoldi_dominant<R, O>(
    op: &O,
    v0: &O::V,
    max_iter: usize,
    _tol: f64,
) -> Result<EigResultIter<Complex<R>, O::V>, TnError>
where
    R: crate::facade::LinalgReal + Scalar<Real = R>,
    Complex<R>: LinalgScalar + Scalar<Real = R>,
    O: LinearOp<Complex<R>>,
{
    type C<R> = Complex<R>;
    let n0 = v0.norm();
    if n0 == 0.0 {
        return Err(TnError::Backend("Arnoldi: zero start vector".into()));
    }
    let mut basis: Vec<O::V> = vec![v0.scale(C::<R>::from_real(R::from_f64(1.0 / n0)))];
    let mut h: Vec<Vec<C<R>>> = Vec::new(); // h[j][i] = H(i, j), column-major
    for j in 0..max_iter {
        let mut w = op.matvec(&basis[j]);
        let mut col: Vec<C<R>> = Vec::with_capacity(j + 2);
        for u in basis.iter() {
            let c = u.dot(&w);
            w = w.axpy(-c, u);
            col.push(c);
        }
        let beta = w.norm();
        col.push(C::<R>::from_real(R::from_f64(beta)));
        h.push(col);
        if beta < 1e-13 || j + 1 == max_iter {
            break;
        }
        basis.push(w.scale(C::<R>::from_real(R::from_f64(1.0 / beta))));
    }
    let k = h.len();
    let mut hm = Tensor::<C<R>>::zeros(&[k, k]);
    for (j, col) in h.iter().enumerate() {
        for (i, &v) in col.iter().enumerate().take(k) {
            hm.set(&[i, j], v).unwrap();
        }
    }
    let e = crate::facade::eig(&hm)?;
    let mut best = 0;
    for i in 0..k {
        if Scalar::abs(e.values.get(&[i]).unwrap()) > Scalar::abs(e.values.get(&[best]).unwrap()) {
            best = i;
        }
    }
    let mut ev = basis[0].scale(e.vectors.get(&[0, best]).unwrap());
    for (i, u) in basis.iter().enumerate().take(k).skip(1) {
        ev = ev.axpy(e.vectors.get(&[i, best]).unwrap(), u);
    }
    let n = ev.norm();
    let ev = ev.scale(C::<R>::from_real(R::from_f64(1.0 / n)));
    Ok(EigResultIter {
        eigenvalue: e.values.get(&[best]).unwrap(),
        eigenvector: ev,
    })
}

/// Restarted GMRES for `A x = b`. Returns the best iterate found.
pub fn gmres<T: LinalgScalar, O: LinearOp<T>>(
    op: &O,
    b: &O::V,
    x0: Option<&O::V>,
    restart: usize,
    max_restarts: usize,
    tol: f64,
) -> Result<O::V, TnError> {
    let bnorm = b.norm().max(1e-300);
    let mut x = match x0 {
        Some(v) => v.clone(),
        None => b.scale(T::zero()),
    };
    for _ in 0..max_restarts {
        let r = b.axpy(-T::one(), &op.matvec(&x));
        let beta = r.norm();
        if beta == 0.0 || beta / bnorm < tol {
            return Ok(x);
        }
        let mut basis: Vec<O::V> =
            vec![r.scale(T::from_real(<T as Scalar>::Real::from_f64(1.0 / beta)))];
        let mut hcols: Vec<Vec<T>> = Vec::new();
        let mut k = 0;
        for j in 0..restart {
            let mut w = op.matvec(&basis[j]);
            let mut col: Vec<T> = Vec::with_capacity(j + 2);
            for u in basis.iter() {
                let c = u.dot(&w);
                w = w.axpy(-c, u);
                col.push(c);
            }
            let hb = w.norm();
            let exhausted = hb < 1e-14 || is_rounding(hb, &col);
            col.push(T::from_real(<T as Scalar>::Real::from_f64(hb)));
            hcols.push(col);
            k = j + 1;
            if exhausted {
                break;
            }
            basis.push(w.scale(T::from_real(<T as Scalar>::Real::from_f64(1.0 / hb))));
        }
        // Least squares: min ‖β e1 − H̄ y‖ with H̄ (k+1)×k via thin QR.
        let mut hbar = Tensor::<T>::zeros(&[k + 1, k]);
        for (j, col) in hcols.iter().enumerate() {
            for (i, &v) in col.iter().enumerate() {
                hbar.set(&[i, j], v).unwrap();
            }
        }
        let f = crate::facade::qr(&hbar)?;
        // rhs = Qᴴ · (β e1)  → first column of Qᴴ scaled by β
        let mut y = vec![T::zero(); k];
        let mut rhs = vec![T::zero(); k];
        for (i, r) in rhs.iter_mut().enumerate().take(k) {
            *r = f.q.get(&[0, i]).unwrap().conj()
                * T::from_real(<T as Scalar>::Real::from_f64(beta));
        }
        for i in (0..k).rev() {
            let mut acc = rhs[i];
            for (j, &yj) in y.iter().enumerate().take(k).skip(i + 1) {
                acc -= f.r.get(&[i, j]).unwrap() * yj;
            }
            let d = f.r.get(&[i, i]).unwrap();
            // A singular operator can give a column that depends on the
            // others. It adds nothing to the solution, so its y stays 0.
            if d != T::zero() {
                y[i] = acc * (T::one() / d);
            }
        }
        for (j, &yj) in y.iter().enumerate() {
            x = x.axpy(yj, &basis[j]);
        }
    }
    let r = b.axpy(-T::one(), &op.matvec(&x));
    if r.norm() / bnorm < tol {
        Ok(x)
    } else {
        Err(TnError::Backend(format!(
            "GMRES did not converge: relative residual {:.3e}",
            r.norm() / bnorm
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::facade::eigh;
    use num_complex::Complex64;
    use tn_core::{Tensor, matmul};

    /// Dense matrix as a LinearOp on rank-1 tensors.
    struct MatOp<T: LinalgScalar>(Tensor<T>);
    impl<T: LinalgScalar> LinearOp<T> for MatOp<T> {
        type V = Tensor<T>;
        fn matvec(&self, v: &Tensor<T>) -> Tensor<T> {
            let n = v.len();
            let col = v.reshape(&[n, 1]).unwrap();
            matmul(&self.0, &col).unwrap().reshape(&[n]).unwrap()
        }
    }

    fn sym_matrix(n: usize, seed: u64) -> Tensor<f64> {
        let g = Tensor::<f64>::rand_normal(&[n, n], seed);
        (&g + &g.t().contiguous()).scale(0.5)
    }

    #[test]
    fn lanczos_ground_matches_dense_eigh() {
        let n = 40;
        let a = sym_matrix(n, 7);
        let e = eigh(&a).unwrap();
        let want = e.values.get(&[0]).unwrap(); // ascending → ground first
        let v0 = Tensor::<f64>::rand_normal(&[n], 1);
        let r = lanczos_ground(&MatOp(a.clone()), &v0, 200, 1e-12).unwrap();
        assert!(
            (r.eigenvalue - want).abs() < 1e-10,
            "dev {}",
            (r.eigenvalue - want).abs()
        );
        // residual ‖A v − λ v‖ small, and v normalized
        let av = MatOp(a).matvec(&r.eigenvector);
        let res = (&av - &r.eigenvector.scale(r.eigenvalue)).norm();
        assert!(res < 1e-8, "residual {res}");
        assert!((r.eigenvector.norm() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn lanczos_ground_complex_hermitian() {
        let n = 24;
        let g = Tensor::<Complex64>::rand_normal(&[n, n], 9);
        let a = (&g + &g.conj().t().contiguous()).scale(Complex64::new(0.5, 0.0));
        let e = eigh(&a).unwrap();
        let want = e.values.get(&[0]).unwrap();
        let v0 = Tensor::<Complex64>::rand_normal(&[n], 2);
        let r = lanczos_ground(&MatOp(a), &v0, 150, 1e-12).unwrap();
        assert!((r.eigenvalue - want).abs() < 1e-10);
    }

    #[test]
    fn lanczos_expm_imaginary_time_matches_dense() {
        let n = 30;
        let a = sym_matrix(n, 21);
        let v0 = Tensor::<f64>::rand_normal(&[n], 3);
        let tau = -0.7f64;
        let got = lanczos_expm(&MatOp(a.clone()), &v0, tau, 60, 1e-13).unwrap();
        // dense reference: U exp(tau Λ) Uᵀ v0
        let e = eigh(&a).unwrap();
        let ut_v = matmul(&e.vectors.t().contiguous(), &v0.reshape(&[n, 1]).unwrap()).unwrap();
        let mut scaled = Tensor::<f64>::zeros(&[n, 1]);
        for i in 0..n {
            let w = e.values.get(&[i]).unwrap();
            scaled
                .set(&[i, 0], (tau * w).exp() * ut_v.get(&[i, 0]).unwrap())
                .unwrap();
        }
        let want = matmul(&e.vectors, &scaled).unwrap().reshape(&[n]).unwrap();
        assert!((&got - &want).norm() < 1e-9 * (1.0 + want.norm()));
    }

    #[test]
    fn lanczos_expm_real_time_complex_matches_dense() {
        let n = 20;
        let g = Tensor::<Complex64>::rand_normal(&[n, n], 31);
        let a = (&g + &g.conj().t().contiguous()).scale(Complex64::new(0.5, 0.0));
        let v0 = Tensor::<Complex64>::rand_normal(&[n], 4);
        let tau = Complex64::new(0.0, -0.5); // exp(-i H t)
        let got = lanczos_expm(&MatOp(a.clone()), &v0, tau, 60, 1e-13).unwrap();
        let e = eigh(&a).unwrap();
        let uh_v = matmul(
            &e.vectors.conj().t().contiguous(),
            &v0.reshape(&[n, 1]).unwrap(),
        )
        .unwrap();
        let mut scaled = Tensor::<Complex64>::zeros(&[n, 1]);
        for i in 0..n {
            let w = e.values.get(&[i]).unwrap();
            let phase = (tau * Complex64::new(w, 0.0)).exp();
            scaled
                .set(&[i, 0], phase * uh_v.get(&[i, 0]).unwrap())
                .unwrap();
        }
        let want = matmul(&e.vectors, &scaled).unwrap().reshape(&[n]).unwrap();
        assert!((&got - &want).norm() < 1e-9 * (1.0 + want.norm()));
        // unitarity: norm preserved under real-time evolution
        assert!((got.norm() - v0.norm()).abs() < 1e-9);
    }

    #[test]
    fn arnoldi_dominant_matches_dense_eig() {
        let n = 25;
        // well-separated dominant eigenvalue: random + strong diagonal shift
        let mut a = Tensor::<Complex64>::rand_normal(&[n, n], 41).scale(Complex64::new(0.3, 0.0));
        a.set(&[0, 0], Complex64::new(5.0, 0.0)).unwrap();
        let de = crate::facade::eig(&a).unwrap();
        let mut want = Complex64::new(0.0, 0.0);
        for i in 0..n {
            let l = de.values.get(&[i]).unwrap();
            if l.norm() > want.norm() {
                want = l;
            }
        }
        let v0 = Tensor::<Complex64>::rand_normal(&[n], 5);
        let r = arnoldi_dominant(&MatOp(a.clone()), &v0, 60, 1e-10).unwrap();
        assert!(
            (r.eigenvalue - want).norm() < 1e-8,
            "dev {}",
            (r.eigenvalue - want).norm()
        );
        let av = MatOp(a).matvec(&r.eigenvector);
        assert!((&av - &r.eigenvector.scale(r.eigenvalue)).norm() < 1e-7);
    }

    #[test]
    fn lanczos_of_an_operator_with_nan_is_an_error() {
        for n in [1, 2, 5] {
            let a = Tensor::<f64>::full(&[n, n], f64::NAN);
            let v0 = Tensor::<f64>::ones(&[n]);
            assert!(lanczos_ground(&MatOp(a.clone()), &v0, 30, 1e-12).is_err());
            assert!(lanczos_expm(&MatOp(a), &v0, -0.5, 30, 1e-12).is_err());
        }
    }

    #[test]
    fn gmres_solves_well_conditioned_system() {
        let n = 40;
        let mut a = Tensor::<f64>::rand_normal(&[n, n], 51).scale(0.1);
        for i in 0..n {
            let d = a.get(&[i, i]).unwrap();
            a.set(&[i, i], d + 1.0).unwrap(); // A = I + 0.1 R
        }
        let b = Tensor::<f64>::rand_normal(&[n], 6);
        let x = gmres(&MatOp(a.clone()), &b, None, 30, 10, 1e-10).unwrap();
        let r = (&MatOp(a).matvec(&x) - &b).norm() / b.norm();
        assert!(r < 1e-8, "relative residual {r}");
    }
}
