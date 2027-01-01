//! The decompositions are as accurate for very small and very large numbers as
//! they are near 1.

use num_complex::{Complex32, Complex64};
use tn_core::tensor::RandomScalar;
use tn_core::{Scalar, Tensor, TnError, matmul};
use tn_linalg::{EigResult, LinalgScalar, eig, eigh, qr, svd};

/// Powers of two from about 1e-300 to 1e300, and from 1e-38 to 1e38.
const DOUBLE: [i32; 11] = [-996, -700, -530, -53, -27, 0, 27, 53, 530, 700, 996];
const SINGLE: [i32; 11] = [-126, -100, -75, -27, -13, 0, 13, 27, 64, 100, 122];

trait Number: LinalgScalar + RandomScalar {
    const UNIT: f64;
    const EXPONENTS: [i32; 11];
    fn times(self, power: i32) -> Self;
    fn wide(self) -> Complex64;
    fn wide_real(x: <Self as Scalar>::Real) -> f64;
}

macro_rules! number {
    ($t:ty, $real:ty, $unit:expr, $exponents:expr, $x:ident, $f:ident, $times:expr, $wide:expr) => {
        impl Number for $t {
            const UNIT: f64 = $unit as f64;
            const EXPONENTS: [i32; 11] = $exponents;
            fn times(self, power: i32) -> Self {
                let ($x, $f) = (self, 2f64.powi(power));
                $times
            }
            fn wide(self) -> Complex64 {
                let $x = self;
                $wide
            }
            #[allow(clippy::unnecessary_cast)]
            fn wide_real(x: $real) -> f64 {
                x as f64
            }
        }
    };
}
number!(
    f32,
    f32,
    f32::EPSILON,
    SINGLE,
    x,
    f,
    (x as f64 * f) as f32,
    Complex64::new(x as f64, 0.0)
);
number!(
    f64,
    f64,
    f64::EPSILON,
    DOUBLE,
    x,
    f,
    x * f,
    Complex64::new(x, 0.0)
);
number!(
    Complex32,
    f32,
    f32::EPSILON,
    SINGLE,
    x,
    f,
    Complex32::new((x.re as f64 * f) as f32, (x.im as f64 * f) as f32),
    Complex64::new(x.re as f64, x.im as f64)
);
number!(Complex64, f64, f64::EPSILON, DOUBLE, x, f, x * f, x);

/// In double precision, times `2^-power`.
fn wide<T: Number>(t: &Tensor<T>, power: i32) -> Tensor<Complex64> {
    let data = t.iter_logical().map(|x| x.wide().times(-power)).collect();
    Tensor::from_vec(data, t.shape()).unwrap()
}

fn wide_reals<T: Number>(t: &Tensor<<T as Scalar>::Real>, power: i32) -> Vec<Complex64> {
    t.iter_logical()
        .map(|x| Complex64::new(T::wide_real(x), 0.0).times(-power))
        .collect()
}

fn scale_columns(t: &Tensor<Complex64>, by: &[Complex64]) -> Tensor<Complex64> {
    let data = t.iter_logical().enumerate();
    let data = data.map(|(i, x)| x * by[i % by.len()]).collect();
    Tensor::from_vec(data, t.shape()).unwrap()
}

/// The errors of these methods add up about like a random walk.
fn assert_close<T: Number>(
    got: &Tensor<Complex64>,
    want: &Tensor<Complex64>,
    what: &str,
    power: i32,
) {
    let error = (got - want).norm() / want.norm() / T::UNIT;
    let n = want.shape()[0];
    let limit = 32.0 * (n as f64).sqrt();
    assert!(
        error <= limit,
        "{what} of {n} by {n} {} near 2^{power}: {error:.3e} units, over {limit:.0}",
        T::NAME
    );
}

fn hermitian<T: Number>(n: usize, seed: u64) -> Tensor<T> {
    let g = Tensor::<T>::rand_normal(&[n, n], seed);
    (&g + &g.conj().t().contiguous()).map(|x| x.times(-1))
}

fn check_eigh<T: Number>() {
    // faer uses another method above 128.
    for n in [16, 129] {
        let near_one = hermitian::<T>(n, 7);
        for power in T::EXPONENTS {
            let a = near_one.map(|x| x.times(power));
            let e = eigh(&a).unwrap();
            let v = wide(&e.vectors, 0);
            let vd = scale_columns(&v, &wide_reals::<T>(&e.values, power));
            let back = matmul(&vd, &v.conj().t()).unwrap();
            assert_close::<T>(&back, &wide(&a, power), "eigh", power);
        }
    }
}

#[test]
fn eigh_is_accurate_at_every_scale() {
    check_eigh::<f32>();
    check_eigh::<f64>();
    check_eigh::<Complex32>();
    check_eigh::<Complex64>();
}

fn check_svd_and_qr<T: Number>() {
    for n in [16, 40] {
        let near_one = Tensor::<T>::rand_normal(&[n, n], 8);
        for power in T::EXPONENTS {
            let a = near_one.map(|x| x.times(power));
            let want = wide(&a, power);
            let s = svd(&a).unwrap();
            let us = scale_columns(&wide(&s.u, 0), &wide_reals::<T>(&s.s, power));
            let back = matmul(&us, &wide(&s.vh, 0)).unwrap();
            assert_close::<T>(&back, &want, "svd", power);
            let f = qr(&a).unwrap();
            let back = matmul(&wide(&f.q, 0), &wide(&f.r, power)).unwrap();
            assert_close::<T>(&back, &want, "qr", power);
        }
    }
}

#[test]
fn svd_and_qr_are_accurate_at_every_scale() {
    check_svd_and_qr::<f32>();
    check_svd_and_qr::<f64>();
    check_svd_and_qr::<Complex32>();
    check_svd_and_qr::<Complex64>();
}

fn check_eig<T: Number>(eig: impl Fn(&Tensor<T>) -> Result<EigResult<T>, TnError>) {
    for n in [16, 40] {
        let near_one = Tensor::<T>::rand_normal(&[n, n], 9);
        for power in T::EXPONENTS {
            let a = near_one.map(|x| x.times(power));
            let e = eig(&a).unwrap();
            let v = wide(&e.vectors, 0);
            let values: Vec<Complex64> = wide(&e.values, power).iter_logical().collect();
            let av = matmul(&wide(&a, power), &v).unwrap();
            assert_close::<T>(&scale_columns(&v, &values), &av, "eig", power);
        }
    }
}

#[test]
fn eig_is_accurate_at_every_scale() {
    check_eig::<Complex32>(eig);
    check_eig::<Complex64>(eig);
}

#[test]
fn numbers_near_one_give_the_bits_of_faer() {
    for n in [16, 129] {
        let a = hermitian::<f64>(n, 3);
        let e = eigh(&a).unwrap();
        let m = faer::Mat::from_fn(n, n, |i, j| a.get(&[i, j]).unwrap());
        let f = m.self_adjoint_eigen(faer::Side::Lower).unwrap();
        for i in 0..n {
            assert_eq!(e.values.get(&[i]).unwrap(), f.S().column_vector()[i]);
            for j in 0..n {
                assert_eq!(e.vectors.get(&[i, j]).unwrap(), f.U()[(i, j)]);
            }
        }
    }
}

#[test]
fn eigh_of_zero_and_of_subnormal_numbers() {
    for n in [3, 129] {
        let e = eigh(&Tensor::<f64>::zeros(&[n, n])).unwrap();
        assert!(e.values.iter_logical().all(|w| w == 0.0));
        // The matrix of ones has the values 0 and n.
        let tiny = f64::from_bits(1 << 40);
        let e = eigh(&Tensor::full(&[n, n], tiny)).unwrap();
        let largest = e.values.get(&[n - 1]).unwrap() / tiny;
        assert!((largest - n as f64).abs() < 1e-9 * n as f64, "{largest}");
        assert!(e.values.get(&[0]).unwrap().abs() < 1e-9 * tiny);
    }
}

#[test]
fn eigh_refuses_nan_and_infinity_in_the_triangle_that_it_reads() {
    for n in [1, 2, 3, 40, 129] {
        for bad in [f64::NAN, f64::INFINITY] {
            for at in [[0, 0], [n - 1, 0]] {
                let mut a = hermitian::<f64>(n, 5);
                a.set(&at, bad).unwrap();
                assert!(eigh(&a).is_err(), "{bad} at {at:?} of {n}");
            }
            if n > 1 {
                let a = hermitian::<f64>(n, 5);
                let mut b = a.clone();
                b.set(&[0, n - 1], bad).unwrap();
                let (ea, eb) = (eigh(&a).unwrap(), eigh(&b).unwrap());
                assert!(ea.values.iter_logical().eq(eb.values.iter_logical()));
            }
        }
    }
}

#[test]
fn svd_and_eig_refuse_nan_and_infinity_and_qr_passes_them_on() {
    for n in [1, 2, 3, 16, 40] {
        for bad in [f64::NAN, f64::INFINITY] {
            let mut a = Tensor::<f64>::rand_normal(&[n, n], 5);
            a.set(&[n - 1, 0], bad).unwrap();
            assert!(svd(&a).is_err(), "svd, {bad} in {n}");
            let r = qr(&a).unwrap().r;
            assert!(!r.iter_logical().all(f64::is_finite), "qr, {bad} in {n}");
            let mut z = Tensor::<Complex64>::rand_normal(&[n, n], 5);
            z.set(&[n - 1, 0], Complex64::new(0.0, bad)).unwrap();
            assert!(eig(&z).is_err(), "eig, {bad} in {n}");
        }
    }
}

#[test]
fn results_too_large_for_the_type_are_errors() {
    // The only value that isn't 0 is 3e308.
    let a = Tensor::<f64>::full(&[3, 3], 1e308);
    assert!(eigh(&a).is_err());
    assert!(svd(&a).is_err());
    let z = Tensor::<Complex64>::full(&[3, 3], Complex64::new(1e308, 0.0));
    assert!(eig(&z).is_err());
    // R has the columns' norm, 2e308.
    assert!(qr(&Tensor::<f64>::full(&[4, 4], 1e308)).is_err());
}
