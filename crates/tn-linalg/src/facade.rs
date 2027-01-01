//! The single module that talks to faer. All decomposition entry points and
//! any faer API churn are confined here (roadmap: churn-absorber facade).

use num_complex::Complex;
use tn_core::scalar::Scalar;
use tn_core::{Tensor, TnError};

use crate::scale::{eigh_shift, shift, times_power_of_two, undo_shift};

/// Real scalars with all bounds decomposition code needs (faer RealField +
/// f64 bridging). Sealed by construction: implemented for f32/f64 only.
pub trait LinalgReal: faer::traits::RealField + tn_core::scalar::RealScalar + PartialOrd {}
impl LinalgReal for f32 {}
impl LinalgReal for f64 {}

/// Scalars usable with the decomposition facade: our closed set, which faer
/// covers directly. The `Scalar<Real: LinalgReal>` supertrait bound makes
/// `T: LinalgScalar` sufficient on its own for every downstream signature —
/// no `where` clauses leak to callers.
pub trait LinalgScalar:
    tn_core::GemmScalar
    + faer::traits::ComplexField<Real = <Self as Scalar>::Real>
    + Scalar<Real: LinalgReal>
{
}
impl LinalgScalar for f32 {}
impl LinalgScalar for f64 {}
impl LinalgScalar for num_complex::Complex32 {}
impl LinalgScalar for num_complex::Complex64 {}

fn to_mat<T: LinalgScalar>(t: &Tensor<T>) -> Result<faer::Mat<T>, TnError> {
    if t.ndim() != 2 {
        return Err(TnError::ShapeMismatch {
            expected: vec![0, 0],
            got: t.shape().to_vec(),
        });
    }
    Ok(faer::Mat::from_fn(t.shape()[0], t.shape()[1], |i, j| {
        t.get(&[i, j]).expect("in-bounds by construction")
    }))
}

fn from_mat<T: LinalgScalar>(m: faer::MatRef<'_, T>) -> Tensor<T> {
    let (r, c) = (m.nrows(), m.ncols());
    let data: Vec<T> = (0..r)
        .flat_map(|i| (0..c).map(move |j| m[(i, j)]))
        .collect();
    Tensor::from_vec(data, &[r, c]).expect("dims match data length")
}

fn multiply_all<T: LinalgScalar>(m: &mut faer::Mat<T>, shift: i32) {
    if shift != 0 {
        for j in 0..m.ncols() {
            for i in 0..m.nrows() {
                m[(i, j)] = times_power_of_two(m[(i, j)], shift);
            }
        }
    }
}

/// Brings a matrix into the range where faer's `svd`, `qr` and `eig` work, and
/// returns the shift. See `scale.rs`.
fn bring_into_range<T: LinalgScalar>(m: &mut faer::Mat<T>) -> i32 {
    let all = (0..m.ncols()).flat_map(|j| (0..m.nrows()).map(move |i| (i, j)));
    let shift = shift(all.map(|at| m[at]));
    multiply_all(m, shift);
    shift
}

pub struct SvdResult<T: LinalgScalar> {
    /// (m, r) with orthonormal columns, r = min(m, n).
    pub u: Tensor<T>,
    /// (r,) singular values, nonnegative, descending.
    pub s: Tensor<<T as Scalar>::Real>,
    /// (r, n); A = U · diag(S) · Vh.
    pub vh: Tensor<T>,
}

/// Thin SVD via faer.
pub fn svd<T: LinalgScalar>(a: &Tensor<T>) -> Result<SvdResult<T>, TnError> {
    let mut m = to_mat(a)?;
    let shift = bring_into_range(&mut m);
    let f = m
        .thin_svd()
        .map_err(|e| TnError::Backend(format!("svd: {e:?}")))?;
    let u = from_mat(f.U());
    let vh = from_mat(f.V()).conj().t().contiguous();
    let diag = f.S().column_vector();
    let mut sv: Vec<<T as Scalar>::Real> =
        (0..diag.nrows()).map(|i| Scalar::real(diag[i])).collect();
    undo_shift(&mut sv, shift, "svd")?;
    let n = sv.len();
    Ok(SvdResult {
        u,
        s: Tensor::from_vec(sv, &[n]).expect("length matches"),
        vh,
    })
}

pub struct QrResult<T: LinalgScalar> {
    /// (m, k) with orthonormal columns, k = min(m, n).
    pub q: Tensor<T>,
    /// (k, n) upper trapezoidal; A = Q · R.
    pub r: Tensor<T>,
}

/// Thin QR via faer (Householder).
pub fn qr<T: LinalgScalar>(a: &Tensor<T>) -> Result<QrResult<T>, TnError> {
    let mut m = to_mat(a)?;
    let shift = bring_into_range(&mut m);
    let (rows, cols) = (a.shape()[0], a.shape()[1]);
    let k = usize::min(rows, cols);
    let f = m.qr();
    let qm = f.compute_Q();
    let q_data: Vec<T> = (0..rows)
        .flat_map(|i| {
            let qm = &qm;
            (0..k).map(move |j| qm[(i, j)])
        })
        .collect();
    let q = Tensor::from_vec(q_data, &[rows, k]).expect("length matches");
    let mut r = from_mat(f.thin_R());
    if shift != 0 {
        let mut data: Vec<T> = r.iter_logical().collect();
        undo_shift(&mut data, shift, "qr")?;
        r = Tensor::from_vec(data, &[k, cols]).expect("length matches");
    }
    Ok(QrResult { q, r })
}

pub struct EighResult<T: LinalgScalar> {
    /// (n,) real eigenvalues, ascending.
    pub values: Tensor<<T as Scalar>::Real>,
    /// (n, n); eigenvector k is column k; A = V · diag(w) · Vᴴ.
    pub vectors: Tensor<T>,
}

/// Eigendecomposition of a self-adjoint matrix (lower triangle is read).
/// A NaN or an infinity in the lower triangle is an error.
pub fn eigh<T: LinalgScalar>(a: &Tensor<T>) -> Result<EighResult<T>, TnError> {
    let mut m = to_mat(a)?;
    if a.shape()[0] != a.shape()[1] {
        return Err(TnError::ShapeMismatch {
            expected: vec![a.shape()[0], a.shape()[0]],
            got: a.shape().to_vec(),
        });
    }
    let shift = eigh_shift(m.nrows(), |i, j| m[(i, j)])?;
    multiply_all(&mut m, shift);
    let f = m
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|e| TnError::Backend(format!("eigh: {e:?}")))?;
    let vectors = from_mat(f.U());
    let diag = f.S().column_vector();
    let mut w: Vec<<T as Scalar>::Real> =
        (0..diag.nrows()).map(|i| Scalar::real(diag[i])).collect();
    undo_shift(&mut w, shift, "eigh")?;
    let n = w.len();
    Ok(EighResult {
        values: Tensor::from_vec(w, &[n]).expect("length matches"),
        vectors,
    })
}

pub struct EigResult<T: LinalgScalar> {
    /// (n,) eigenvalues (arbitrary order).
    pub values: Tensor<T>,
    /// (n, n); eigenvector k is column k; A · v_k = λ_k · v_k.
    pub vectors: Tensor<T>,
}

/// General (non-hermitian) eigendecomposition. Complex scalars only —
/// real-input support is deferred until an algorithm needs it.
pub fn eig<R>(a: &Tensor<Complex<R>>) -> Result<EigResult<Complex<R>>, TnError>
where
    R: faer::traits::RealField + Scalar<Real = R>,
    Complex<R>: LinalgScalar + Scalar<Real = R>,
{
    let mut m = to_mat(a)?;
    if a.shape()[0] != a.shape()[1] {
        return Err(TnError::ShapeMismatch {
            expected: vec![a.shape()[0], a.shape()[0]],
            got: a.shape().to_vec(),
        });
    }
    let shift = bring_into_range(&mut m);
    let f = m
        .eigen()
        .map_err(|e| TnError::Backend(format!("eig: {e:?}")))?;
    let vectors = from_mat(f.U());
    let diag = f.S().column_vector();
    let mut vals: Vec<Complex<R>> = (0..diag.nrows()).map(|i| diag[i]).collect();
    undo_shift(&mut vals, shift, "eig")?;
    let n = vals.len();
    Ok(EigResult {
        values: Tensor::from_vec(vals, &[n]).expect("length matches"),
        vectors,
    })
}

pub struct TruncatedSvd<T: LinalgScalar> {
    /// (m, n_keep).
    pub u: Tensor<T>,
    /// (n_keep,) kept singular values (normalized if requested).
    pub s: Tensor<<T as Scalar>::Real>,
    /// (n_keep, n).
    pub vh: Tensor<T>,
    /// ALL singular values descending, unnormalized (tenax `s_full`).
    pub s_full: Tensor<<T as Scalar>::Real>,
    /// Relative 2-norm truncation error actually incurred.
    pub truncation_err: f64,
}

/// Thin SVD followed by tenax-exact spectrum truncation.
pub fn svd_truncated<T: LinalgScalar>(
    a: &Tensor<T>,
    spec: &crate::truncate::TruncationSpec,
) -> Result<TruncatedSvd<T>, TnError> {
    use tn_core::scalar::RealScalar;
    let full = svd(a)?;
    let s64: Vec<f64> = full.s.iter_logical().map(RealScalar::to_f64).collect();
    let t = crate::truncate::truncate_spectrum(&s64, spec);
    let k = t.n_keep;
    let (m_rows, n_cols) = (full.u.shape()[0], full.vh.shape()[1]);
    let (u_ref, vh_ref) = (&full.u, &full.vh);
    let u_data: Vec<T> = (0..m_rows)
        .flat_map(|i| (0..k).map(move |j| u_ref.get(&[i, j]).expect("in bounds")))
        .collect();
    let vh_data: Vec<T> = (0..k)
        .flat_map(|i| (0..n_cols).map(move |j| vh_ref.get(&[i, j]).expect("in bounds")))
        .collect();
    let mut s_kept = s64[..k].to_vec();
    if spec.normalize {
        let sum: f64 = s_kept.iter().sum();
        if sum > 0.0 {
            for v in &mut s_kept {
                *v /= sum;
            }
        }
    }
    Ok(TruncatedSvd {
        u: Tensor::from_vec(u_data, &[m_rows, k]).expect("length matches"),
        s: Tensor::from_vec(
            s_kept
                .into_iter()
                .map(<T as Scalar>::Real::from_f64)
                .collect(),
            &[k],
        )
        .expect("length matches"),
        vh: Tensor::from_vec(vh_data, &[k, n_cols]).expect("length matches"),
        s_full: full.s,
        truncation_err: t.truncation_err,
    })
}

#[cfg(test)]
mod svd_tests {
    use super::*;
    use num_complex::Complex64;
    use tn_core::{Tensor, matmul};

    fn recon_err<T: LinalgScalar>(a: &Tensor<T>, r: &SvdResult<T>) -> f64
    where
        f64: From<<T as tn_core::scalar::Scalar>::Real>,
        <T as tn_core::scalar::Scalar>::Real: faer::traits::RealField,
    {
        // U · diag(S) · Vh
        let rk = r.s.len();
        let mut sd = Tensor::<T>::zeros(&[rk, rk]);
        for i in 0..rk {
            sd.set(&[i, i], T::from_real(r.s.get(&[i]).unwrap()))
                .unwrap();
        }
        let us = matmul(&r.u, &sd).unwrap();
        let recon = matmul(&us, &r.vh).unwrap();
        f64::from((&recon - a).norm()) / (1.0 + f64::from(a.norm()))
    }

    #[test]
    fn svd_reconstructs_tall_wide_and_complex() {
        let a = Tensor::<f64>::rand_normal(&[6, 4], 11);
        let r = svd(&a).unwrap();
        assert_eq!(r.u.shape(), &[6, 4]);
        assert_eq!(r.s.shape(), &[4]);
        assert_eq!(r.vh.shape(), &[4, 4]);
        assert!(recon_err(&a, &r) < 1e-12);

        let w = Tensor::<f64>::rand_normal(&[4, 6], 12);
        let rw = svd(&w).unwrap();
        assert_eq!(rw.u.shape(), &[4, 4]);
        assert_eq!(rw.vh.shape(), &[4, 6]);
        assert!(recon_err(&w, &rw) < 1e-12);

        let z = Tensor::<Complex64>::rand_normal(&[5, 5], 13);
        let rz = svd(&z).unwrap();
        assert!(recon_err(&z, &rz) < 1e-12);
    }

    #[test]
    fn svd_u_orthonormal_s_descending() {
        let a = Tensor::<f64>::rand_normal(&[8, 5], 21);
        let r = svd(&a).unwrap();
        let uhu = matmul(&r.u.conj().t(), &r.u).unwrap();
        let mut dev: f64 = 0.0;
        for i in 0..5 {
            for j in 0..5 {
                let want = if i == j { 1.0 } else { 0.0 };
                dev = dev.max((uhu.get(&[i, j]).unwrap() - want).abs());
            }
        }
        assert!(dev < 1e-12);
        let s: Vec<f64> = r.s.iter_logical().collect();
        assert!(s.windows(2).all(|w| w[0] >= w[1]));
        assert!(s.iter().all(|&x| x >= 0.0));
    }

    #[test]
    fn svd_rejects_non_matrix() {
        assert!(svd(&Tensor::<f64>::zeros(&[4])).is_err());
        assert!(svd(&Tensor::<f64>::zeros(&[2, 2, 2])).is_err());
    }
}

#[cfg(test)]
mod qr_eig_tests {
    use super::*;
    use num_complex::Complex64;
    use tn_core::{Tensor, matmul};

    fn max_abs_dev(a: &Tensor<f64>, b: &Tensor<f64>) -> f64 {
        a.zip_map(b, |x, y| (x - y).abs())
            .unwrap()
            .iter_logical()
            .fold(0.0, f64::max)
    }

    #[test]
    fn qr_reconstructs_and_q_orthonormal() {
        let a = Tensor::<f64>::rand_normal(&[6, 4], 31);
        let r = qr(&a).unwrap();
        assert_eq!(r.q.shape(), &[6, 4]);
        assert_eq!(r.r.shape(), &[4, 4]);
        let recon = matmul(&r.q, &r.r).unwrap();
        assert!((&recon - &a).norm() < 1e-12);
        let qhq = matmul(&r.q.conj().t(), &r.q).unwrap();
        let eye = {
            let mut t = Tensor::<f64>::zeros(&[4, 4]);
            for i in 0..4 {
                t.set(&[i, i], 1.0).unwrap();
            }
            t
        };
        assert!(max_abs_dev(&qhq, &eye) < 1e-12);
        // R upper-triangular
        for i in 1..4 {
            for j in 0..i {
                assert!(r.r.get(&[i, j]).unwrap().abs() < 1e-12);
            }
        }
        // complex path
        let z = Tensor::<Complex64>::rand_normal(&[4, 4], 32);
        let rz = qr(&z).unwrap();
        let reconz = matmul(&rz.q, &rz.r).unwrap();
        assert!((&reconz - &z).norm() < 1e-12);
    }

    #[test]
    fn eigh_reconstructs_ascending_unitary() {
        let g = Tensor::<f64>::rand_normal(&[5, 5], 41);
        let a = (&g + &g.t().contiguous()).scale(0.5); // symmetrize
        let e = eigh(&a).unwrap();
        let w: Vec<f64> = e.values.iter_logical().collect();
        assert!(w.windows(2).all(|p| p[0] <= p[1]));
        // A ≈ V diag(w) Vᴴ
        let mut d = Tensor::<f64>::zeros(&[5, 5]);
        for (i, &wi) in w.iter().enumerate() {
            d.set(&[i, i], wi).unwrap();
        }
        let vd = matmul(&e.vectors, &d).unwrap();
        let recon = matmul(&vd, &e.vectors.conj().t()).unwrap();
        assert!((&recon - &a).norm() < 1e-12);
        // hermitian complex path
        let gz = Tensor::<Complex64>::rand_normal(&[4, 4], 42);
        let az = (&gz + &gz.conj().t().contiguous()).scale(Complex64::new(0.5, 0.0));
        let ez = eigh(&az).unwrap();
        let wz: Vec<f64> = ez.values.iter_logical().collect();
        let mut dz = Tensor::<Complex64>::zeros(&[4, 4]);
        for (i, &wi) in wz.iter().enumerate() {
            dz.set(&[i, i], Complex64::new(wi, 0.0)).unwrap();
        }
        let vdz = matmul(&ez.vectors, &dz).unwrap();
        let reconz = matmul(&vdz, &ez.vectors.conj().t()).unwrap();
        assert!((&reconz - &az).norm() < 1e-12);
    }

    #[test]
    fn eig_pauli_x_and_random_eigenpairs() {
        let x = Tensor::from_vec(
            vec![
                Complex64::new(0.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(0.0, 0.0),
            ],
            &[2, 2],
        )
        .unwrap();
        let e = eig(&x).unwrap();
        let mut vals: Vec<f64> = e.values.iter_logical().map(|z| z.re).collect();
        vals.sort_by(f64::total_cmp);
        assert!((vals[0] + 1.0).abs() < 1e-12 && (vals[1] - 1.0).abs() < 1e-12);
        // A v_k ≈ λ_k v_k on a random complex matrix
        let a = Tensor::<Complex64>::rand_normal(&[4, 4], 51);
        let ea = eig(&a).unwrap();
        let av = matmul(&a, &ea.vectors).unwrap();
        for k in 0..4 {
            let lam = ea.values.get(&[k]).unwrap();
            for i in 0..4 {
                let dev = av.get(&[i, k]).unwrap() - lam * ea.vectors.get(&[i, k]).unwrap();
                assert!(dev.norm() < 1e-10);
            }
        }
    }
}
