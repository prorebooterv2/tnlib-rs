//! Pairwise contraction: GEMM bridge and TTGT tensordot.

use crate::error::TnError;
use crate::scalar::Scalar;
use crate::tensor::{Dims, Tensor, count, new_len};

/// Scalars with a GEMM kernel. Closed like [`Scalar`]; backed by
/// `matrixmultiply` (s/d/c/z gemm).
pub trait GemmScalar: Scalar {
    /// C := alpha·A·B + beta·C, raw strides in elements.
    ///
    /// # Safety
    /// Pointers must be valid for the given dimensions and strides.
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_raw(
        m: usize,
        k: usize,
        n: usize,
        alpha: Self,
        a: *const Self,
        rsa: isize,
        csa: isize,
        b: *const Self,
        rsb: isize,
        csb: isize,
        beta: Self,
        c: *mut Self,
        rsc: isize,
        csc: isize,
    );
}

macro_rules! impl_gemm_real {
    ($t:ty, $f:path) => {
        impl GemmScalar for $t {
            unsafe fn gemm_raw(
                m: usize,
                k: usize,
                n: usize,
                alpha: Self,
                a: *const Self,
                rsa: isize,
                csa: isize,
                b: *const Self,
                rsb: isize,
                csb: isize,
                beta: Self,
                c: *mut Self,
                rsc: isize,
                csc: isize,
            ) {
                unsafe { $f(m, k, n, alpha, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc) }
            }
        }
    };
}
impl_gemm_real!(f32, matrixmultiply::sgemm);
impl_gemm_real!(f64, matrixmultiply::dgemm);

macro_rules! impl_gemm_complex {
    ($t:ty, $real:ty, $f:path) => {
        impl GemmScalar for $t {
            unsafe fn gemm_raw(
                m: usize,
                k: usize,
                n: usize,
                alpha: Self,
                a: *const Self,
                rsa: isize,
                csa: isize,
                b: *const Self,
                rsb: isize,
                csb: isize,
                beta: Self,
                c: *mut Self,
                rsc: isize,
                csc: isize,
            ) {
                // num_complex::Complex is repr(C): layout-identical to [re, im].
                unsafe {
                    $f(
                        matrixmultiply::CGemmOption::Standard,
                        matrixmultiply::CGemmOption::Standard,
                        m,
                        k,
                        n,
                        [alpha.re, alpha.im],
                        a as *const [$real; 2],
                        rsa,
                        csa,
                        b as *const [$real; 2],
                        rsb,
                        csb,
                        [beta.re, beta.im],
                        c as *mut [$real; 2],
                        rsc,
                        csc,
                    )
                }
            }
        }
    };
}
impl_gemm_complex!(num_complex::Complex32, f32, matrixmultiply::cgemm);
impl_gemm_complex!(num_complex::Complex64, f64, matrixmultiply::zgemm);

/// Matrix product of two rank-2 tensors: (m,k)·(k,n) → (m,n).
pub fn matmul<T: GemmScalar>(a: &Tensor<T>, b: &Tensor<T>) -> Result<Tensor<T>, TnError> {
    if a.ndim() != 2 || b.ndim() != 2 || a.shape()[1] != b.shape()[0] {
        return Err(TnError::ShapeMismatch {
            expected: a.shape().to_vec(),
            got: b.shape().to_vec(),
        });
    }
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.shape()[1];
    let ac = a.contiguous();
    let bc = b.contiguous();
    let av = ac.contiguous_slice().expect("contiguous() is canonical");
    let bv = bc.contiguous_slice().expect("contiguous() is canonical");
    let mut out = vec![T::zero(); new_len::<T>(&[m, n])?];
    if out.is_empty() {
        // `matrixmultiply` would still loop over `k`, which can be huge.
        return Tensor::from_vec(out, &[m, n]);
    }
    // SAFETY: slices are contiguous row-major with the exact m·k / k·n / m·n
    // lengths; strides derived from those shapes.
    unsafe {
        T::gemm_raw(
            m,
            k,
            n,
            T::one(),
            av.as_ptr(),
            k as isize,
            1,
            bv.as_ptr(),
            n as isize,
            1,
            T::zero(),
            out.as_mut_ptr(),
            n as isize,
            1,
        );
    }
    Tensor::from_vec(out, &[m, n])
}

/// Contract `axes_a[i]` of `a` with `axes_b[i]` of `b`. The result carries
/// the free axes of `a` (in order) followed by the free axes of `b`.
pub fn tensordot<T: GemmScalar>(
    a: &Tensor<T>,
    b: &Tensor<T>,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<Tensor<T>, TnError> {
    let check = |axes: &[usize], ndim: usize| -> Result<(), TnError> {
        let mut seen = vec![false; ndim];
        for &ax in axes {
            if ax >= ndim || seen[ax] {
                return Err(TnError::InvalidAxes {
                    axes: axes.to_vec(),
                    ndim,
                });
            }
            seen[ax] = true;
        }
        Ok(())
    };
    if axes_a.len() != axes_b.len() {
        return Err(TnError::InvalidAxes {
            axes: axes_a.to_vec(),
            ndim: axes_b.len(),
        });
    }
    check(axes_a, a.ndim())?;
    check(axes_b, b.ndim())?;
    for (&ia, &ib) in axes_a.iter().zip(axes_b) {
        if a.shape()[ia] != b.shape()[ib] {
            return Err(TnError::ShapeMismatch {
                expected: a.shape().to_vec(),
                got: b.shape().to_vec(),
            });
        }
    }

    let free_a: Vec<usize> = (0..a.ndim()).filter(|i| !axes_a.contains(i)).collect();
    let free_b: Vec<usize> = (0..b.ndim()).filter(|i| !axes_b.contains(i)).collect();
    // One of these can stop at `usize::MAX` if the tensor is empty. The product
    // is then empty too, or an error.
    let size = |t: &Tensor<T>, axes: &[usize]| {
        count(&axes.iter().map(|&i| t.shape()[i]).collect::<Dims>())
    };
    let (m, n, k) = (size(a, &free_a), size(b, &free_b), size(a, axes_a));

    // TTGT: permute to [free.., contracted..] / [contracted.., free..],
    // flatten to matrices, GEMM, unflatten.
    let perm_a: Vec<usize> = free_a.iter().chain(axes_a).copied().collect();
    let perm_b: Vec<usize> = axes_b.iter().chain(&free_b).copied().collect();
    let am = a.permute(&perm_a)?.reshape(&[m, k])?;
    let bm = b.permute(&perm_b)?.reshape(&[k, n])?;
    let cm = matmul(&am, &bm)?;

    let out_shape: Vec<usize> = free_a
        .iter()
        .map(|&i| a.shape()[i])
        .chain(free_b.iter().map(|&i| b.shape()[i]))
        .collect();
    cm.reshape(&out_shape)
}

#[cfg(test)]
mod matmul_tests {
    use super::*;
    use crate::tensor::Tensor;
    use num_complex::Complex64;

    #[test]
    fn matmul_small_f64_exact() {
        // [[1,2],[3,4],[5,6]] · [[1,10],[100,1000]]
        let a = Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]).unwrap();
        let b = Tensor::from_vec(vec![1.0f64, 10.0, 100.0, 1000.0], &[2, 2]).unwrap();
        let c = matmul(&a, &b).unwrap();
        assert_eq!(c.shape(), &[3, 2]);
        assert_eq!(
            c.iter_logical().collect::<Vec<_>>(),
            vec![201.0, 2010.0, 403.0, 4030.0, 605.0, 6050.0]
        );
    }

    #[test]
    fn matmul_complex_i_squared() {
        let i = Complex64::new(0.0, 1.0);
        let a = Tensor::from_vec(vec![i, i], &[1, 2]).unwrap();
        let b = Tensor::from_vec(vec![i, i], &[2, 1]).unwrap();
        let c = matmul(&a, &b).unwrap();
        assert_eq!(c.get(&[0, 0]), Some(Complex64::new(-2.0, 0.0)));
    }

    #[test]
    fn matmul_of_permuted_view() {
        let a = Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let at = a.permute(&[1, 0]).unwrap(); // 3x2 view
        let b = Tensor::from_vec(vec![1.0f64, 0.0, 0.0, 1.0], &[2, 2]).unwrap();
        let c = matmul(&at, &b).unwrap(); // identity on the right
        assert_eq!(
            c.iter_logical().collect::<Vec<_>>(),
            at.iter_logical().collect::<Vec<_>>()
        );
    }

    #[test]
    fn matmul_rejects_bad_shapes() {
        let a = Tensor::<f64>::zeros(&[3, 2]);
        let b = Tensor::<f64>::zeros(&[3, 2]);
        assert!(matmul(&a, &b).is_err()); // inner dim 2 != 3
        let v = Tensor::<f64>::zeros(&[2]);
        assert!(matmul(&a, &v).is_err()); // rank 1
    }
}

#[cfg(test)]
mod tensordot_tests {
    use super::*;
    use crate::tensor::Tensor;
    use proptest::prelude::*;

    /// Reference contraction: nested odometer walk, no GEMM.
    fn naive_tensordot(
        a: &Tensor<f64>,
        b: &Tensor<f64>,
        axes_a: &[usize],
        axes_b: &[usize],
    ) -> Tensor<f64> {
        let free_a: Vec<usize> = (0..a.ndim()).filter(|i| !axes_a.contains(i)).collect();
        let free_b: Vec<usize> = (0..b.ndim()).filter(|i| !axes_b.contains(i)).collect();
        let out_shape: Vec<usize> = free_a
            .iter()
            .map(|&i| a.shape()[i])
            .chain(free_b.iter().map(|&i| b.shape()[i]))
            .collect();
        let kdims: Vec<usize> = axes_a.iter().map(|&i| a.shape()[i]).collect();
        let mut out = Tensor::<f64>::zeros(&out_shape);
        let n_out: usize = out_shape.iter().product();
        let n_k: usize = kdims.iter().product();
        for flat_o in 0..n_out {
            let mut rem = flat_o;
            let mut oidx = vec![0usize; out_shape.len()];
            for i in (0..out_shape.len()).rev() {
                oidx[i] = rem % out_shape[i];
                rem /= out_shape[i];
            }
            let mut acc = 0.0;
            for flat_k in 0..n_k {
                let mut rem = flat_k;
                let mut kidx = vec![0usize; kdims.len()];
                for i in (0..kdims.len()).rev() {
                    kidx[i] = rem % kdims[i];
                    rem /= kdims[i];
                }
                let mut ai = vec![0usize; a.ndim()];
                for (p, &ax) in free_a.iter().enumerate() {
                    ai[ax] = oidx[p];
                }
                for (p, &ax) in axes_a.iter().enumerate() {
                    ai[ax] = kidx[p];
                }
                let mut bi = vec![0usize; b.ndim()];
                for (p, &ax) in free_b.iter().enumerate() {
                    bi[ax] = oidx[free_a.len() + p];
                }
                for (p, &ax) in axes_b.iter().enumerate() {
                    bi[ax] = kidx[p];
                }
                acc += a.get(&ai).unwrap() * b.get(&bi).unwrap();
            }
            let mut oi = vec![0usize; out_shape.len()];
            let mut rem = flat_o;
            for i in (0..out_shape.len()).rev() {
                oi[i] = rem % out_shape[i];
                rem /= out_shape[i];
            }
            out.set(&oi, acc).unwrap();
        }
        out
    }

    #[test]
    fn tensordot_matches_matmul_for_matrices() {
        let a = Tensor::<f64>::rand_normal(&[3, 4], 1);
        let b = Tensor::<f64>::rand_normal(&[4, 5], 2);
        let td = tensordot(&a, &b, &[1], &[0]).unwrap();
        let mm = matmul(&a, &b).unwrap();
        assert!((&td - &mm).norm() < 1e-12);
    }

    #[test]
    fn tensordot_matrix_vector() {
        let a = Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let v = Tensor::from_vec(vec![1.0f64, 10.0], &[2]).unwrap();
        let r = tensordot(&a, &v, &[1], &[0]).unwrap();
        assert_eq!(r.shape(), &[2]);
        assert_eq!(r.iter_logical().collect::<Vec<_>>(), vec![21.0, 43.0]);
    }

    #[test]
    fn tensordot_double_contraction_full_reduces_to_scalar() {
        let a = Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let r = tensordot(&a, &a, &[0, 1], &[0, 1]).unwrap();
        assert_eq!(r.ndim(), 0);
        assert_eq!(r.get(&[]), Some(30.0)); // 1+4+9+16
    }

    #[test]
    fn tensordot_validation_errors() {
        let a = Tensor::<f64>::zeros(&[2, 3]);
        let b = Tensor::<f64>::zeros(&[3, 2]);
        assert!(tensordot(&a, &b, &[1], &[0, 1]).is_err()); // len mismatch
        assert!(tensordot(&a, &b, &[1, 1], &[0, 1]).is_err()); // dup axis
        assert!(tensordot(&a, &b, &[0], &[0]).is_err()); // dim mismatch 2 vs 3
        assert!(tensordot(&a, &b, &[7], &[0]).is_err()); // out of range
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn tensordot_matches_naive(
            seed in 0u64..1000,
            ra in 1usize..4,
            rb in 1usize..4,
        ) {
            let mut rng_dims = seed;
            let mut next_dim = || { rng_dims = rng_dims.wrapping_mul(6364136223846793005).wrapping_add(1); (rng_dims >> 33) as usize % 3 + 1 };
            let sa: Vec<usize> = (0..ra).map(|_| next_dim()).collect();
            let mut sb: Vec<usize> = (0..rb).map(|_| next_dim()).collect();
            // contract one axis pair: last of a with first of b, forced equal
            sb[0] = sa[ra - 1];
            let a = Tensor::<f64>::rand_normal(&sa, seed);
            let b = Tensor::<f64>::rand_normal(&sb, seed + 1);
            let fast = tensordot(&a, &b, &[ra - 1], &[0]).unwrap();
            let slow = naive_tensordot(&a, &b, &[ra - 1], &[0]);
            prop_assert!((&fast - &slow).norm() < 1e-12 * (1.0 + slow.norm()));
        }
    }
}
