//! GMRES with more steps between restarts than the space that the operator can
//! reach has dimensions.

use num_complex::{Complex32, Complex64};
use tn_core::scalar::RealScalar;
use tn_core::tensor::RandomScalar;
use tn_core::{Scalar, Tensor, matmul};
use tn_linalg::{KrylovVector, LinalgScalar, LinearOp, gmres, qr};

struct MatOp<T: LinalgScalar>(Tensor<T>);

impl<T: LinalgScalar> LinearOp<T> for MatOp<T> {
    type V = Tensor<T>;
    fn matvec(&self, v: &Tensor<T>) -> Tensor<T> {
        let n = v.len();
        let column = v.reshape(&[n, 1]).unwrap();
        matmul(&self.0, &column).unwrap().reshape(&[n]).unwrap()
    }
}

/// The norm of `A x - b`, relative to `b`.
fn residual<T: LinalgScalar>(a: &Tensor<T>, x: &Tensor<T>, b: &Tensor<T>) -> f64 {
    let rest = &MatOp(a.clone()).matvec(x) - b;
    KrylovVector::<T>::norm(&rest) / KrylovVector::<T>::norm(b)
}

fn scalar<T: LinalgScalar>(x: f64) -> T {
    T::from_real(<T as Scalar>::Real::from_f64(x))
}

fn add_one<T: LinalgScalar>(mut a: Tensor<T>) -> Tensor<T> {
    for i in 0..a.shape()[0] {
        a.set(&[i, i], a.get(&[i, i]).unwrap() + T::one()).unwrap();
    }
    a
}

/// Of 1 plus a random matrix.
fn check_restart_above_the_dimension<T: LinalgScalar + RandomScalar>(tol: f64) {
    for (n, restart, noise, seeds) in [
        (1, 5, 0.1, 20),
        (2, 30, 0.1, 100),
        (10, 30, 0.1, 100),
        (40, 60, 0.1, 100),
        (150, 200, 0.05, 2),
    ] {
        for seed in 0..seeds {
            let a = add_one(Tensor::<T>::rand_normal(&[n, n], seed).scale(scalar(noise)));
            let b = Tensor::<T>::rand_normal(&[n], seed + 1000);
            let x = gmres(&MatOp(a.clone()), &b, None, restart, 10, tol)
                .unwrap_or_else(|e| panic!("{} {n}, seed {seed}: {e}", T::NAME));
            assert!(residual(&a, &x, &b) < tol);
        }
    }
}

#[test]
fn restart_above_the_dimension_in_single_precision() {
    check_restart_above_the_dimension::<f32>(1e-5);
    check_restart_above_the_dimension::<Complex32>(1e-5);
}

#[test]
fn restart_above_the_dimension_in_double_precision() {
    check_restart_above_the_dimension::<f64>(1e-12);
    check_restart_above_the_dimension::<Complex64>(1e-12);
}

#[test]
fn small_part_of_a_large_space() {
    for (n, rank) in [(50, 1), (100, 3), (200, 6)] {
        for seed in 0..10 {
            // 1 plus a matrix with the eigenvalues 1..=rank and 0. A Krylov
            // space has at most rank + 1 dimensions.
            let q = qr(&Tensor::<f32>::rand_normal(&[n, rank], seed)).unwrap().q;
            let numbers = q.iter_logical().enumerate();
            let scaled = numbers.map(|(i, x)| x * (i % rank + 1) as f32);
            let scaled = Tensor::from_vec(scaled.collect(), &[n, rank]).unwrap();
            let a = add_one(matmul(&scaled, &q.t()).unwrap());

            let b = Tensor::<f32>::rand_normal(&[n], seed + 1000);
            let x = gmres(&MatOp(a.clone()), &b, None, 40, 10, 1e-5).unwrap();
            assert!(residual(&a, &x, &b) < 1e-5);
        }
    }
}

#[test]
fn singular_operators() {
    // A maps e1 to 0 and e2 to e1. From b = e1, the first product is 0.
    let a = Tensor::from_vec(vec![0.0, 1.0, 0.0, 0.0], &[2, 2]).unwrap();
    let b = Tensor::from_vec(vec![1.0f64, 0.0], &[2]).unwrap();
    let error = gmres(&MatOp(a), &b, None, 5, 3, 1e-10).unwrap_err();
    assert!(error.to_string().contains("1.000e0"), "{error}");

    // For b in the range of a projector, the solution is b itself. It is
    // exact, so it is below a tolerance of 0 too.
    let a = Tensor::from_vec(vec![1.0, 0.0, 0.0, 0.0], &[2, 2]).unwrap();
    for tol in [1e-10, 0.0] {
        let x = gmres(&MatOp(a.clone()), &b, None, 5, 3, tol).unwrap();
        assert!((&x - &b).norm() < 1e-14);
    }
}
