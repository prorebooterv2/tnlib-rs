//! Prints the errors of the decompositions of many matrices, and their singular values and eigenvalues. Cargo builds
//! this with the Rust crates and Bazel with the Rattle ones, and `compare.sh` compares what they print.
//!
//! For each one there is a line `errors WHAT TYPE NAME M N FIRST SECOND THIRD`, relative to the type's unit of rounding,
//! 2^-52 or 2^-23, and maybe a line `values WHAT TYPE NAME M N ..`, or else a line `fails WHAT TYPE NAME M N WHY`. The
//! errors are those of the product, and of the one or two unitary factors. A line that starts with `same` has to be the
//! same in both.
//!
//! A number on the command line is a size `n`. Then only `n` by `n` matrices of `f64` are decomposed.

use num_complex::{Complex32, Complex64};
use std::cell::Cell;
use tn_core::{Scalar, Tensor, TnError, matmul};
use tn_linalg::{LinalgScalar, LinearOp, TruncationSpec, eig, eigh, qr, svd, truncate_spectrum};
use tn_linalg::{gmres, lanczos_expm, lanczos_ground};

/// The generator SplitMix64.
struct Numbers {
    state: u64,
}

impl Numbers {
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// In [-1, 1), with 53 random bits.
    fn next_f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 4503599627370496.0 - 1.0
    }

    fn list(&mut self, count: usize) -> Vec<Complex64> {
        let mut list = Vec::new();
        for _ in 0..count {
            let re = self.next_f64();
            list.push(Complex64::new(re, self.next_f64()));
        }
        list
    }
}

trait Element: LinalgScalar {
    const UNIT: f64;
    /// Without the imaginary part, for a real type.
    fn from_complex(z: Complex64) -> Self;
    fn to_complex(self) -> Complex64;
    fn real_to_f64(x: <Self as Scalar>::Real) -> f64;
    /// The values and the vectors of `eig`, or nothing for a real type, which it doesn't take.
    fn general_eigen(a: &Tensor<Self>) -> Option<Result<(Tensor<Self>, Tensor<Self>), TnError>>;
}

macro_rules! impl_element {
    ($($T:ty, $Real:ty, |$z:ident| $from:expr, |$x:ident| $to:expr, |$a:ident| $eigen:expr;)*) => {$(
        impl Element for $T {
            const UNIT: f64 = <$Real>::EPSILON as f64;
            fn from_complex($z: Complex64) -> $T {
                $from
            }
            fn to_complex(self) -> Complex64 {
                let $x = self;
                $to
            }
            fn real_to_f64(x: $Real) -> f64 {
                x as f64
            }
            fn general_eigen($a: &Tensor<$T>) -> Option<Result<(Tensor<$T>, Tensor<$T>), TnError>> {
                $eigen
            }
        }
    )*};
}

impl_element! {
    f32, f32, |z| z.re as f32, |x| Complex64::new(x as f64, 0.0), |_a| None;
    f64, f64, |z| z.re, |x| Complex64::new(x, 0.0), |_a| None;
    Complex32, f32, |z| Complex32::new(z.re as f32, z.im as f32), |x| Complex64::new(x.re as f64, x.im as f64),
        |a| Some(eig(a).map(|found| (found.values, found.vectors)));
    Complex64, f64, |z| z, |x| x, |a| Some(eig(a).map(|found| (found.values, found.vectors)));
}

/// A matrix, row by row.
struct Matrix {
    m: usize,
    n: usize,
    data: Vec<Complex64>,
}

fn matrix(m: usize, n: usize, f: impl Fn(usize, usize) -> Complex64) -> Matrix {
    let mut data = Vec::new();
    for i in 0..m {
        for j in 0..n {
            data.push(f(i, j));
        }
    }
    Matrix { m, n, data }
}

fn real(x: f64) -> Complex64 {
    Complex64::new(x, 0.0)
}

/// Multiplies `a` by a reflection on the left, in the direction `u`.
fn reflect(a: &mut Matrix, u: &[Complex64]) {
    let square: f64 = u.iter().map(|x| x.norm_sqr()).sum();
    for j in 0..a.n {
        let mut dot = real(0.0);
        for i in 0..a.m {
            dot += u[i].conj() * a.data[i * a.n + j];
        }
        for i in 0..a.m {
            a.data[i * a.n + j] -= real(2.0 / square) * dot * u[i];
        }
    }
}

fn adjoint(a: &Matrix) -> Matrix {
    matrix(a.n, a.m, |i, j| a.data[j * a.n + i].conj())
}

/// Random directions. They are real for a real type, so that the reflections stay unitary.
fn direction<T: Element>(count: usize, numbers: &mut Numbers) -> Vec<Complex64> {
    numbers.list(count).iter().map(|&z| T::from_complex(z).to_complex()).collect()
}

/// A matrix with these singular values: a diagonal one between reflections.
fn with_values<T: Element>(m: usize, n: usize, value: impl Fn(usize) -> f64, numbers: &mut Numbers) -> Matrix {
    let mut a = matrix(m, n, |i, j| if i == j { real(value(i)) } else { real(0.0) });
    for _ in 0..3 {
        reflect(&mut a, &direction::<T>(m, numbers));
        a = adjoint(&a);
        reflect(&mut a, &direction::<T>(n, numbers));
        a = adjoint(&a);
    }
    a
}

/// The same with these eigenvalues.
fn with_eigenvalues<T: Element>(n: usize, value: impl Fn(usize) -> f64, numbers: &mut Numbers) -> Matrix {
    let mut a = matrix(n, n, |i, j| if i == j { real(value(i)) } else { real(0.0) });
    for _ in 0..3 {
        let u = direction::<T>(n, numbers);
        reflect(&mut a, &u);
        a = adjoint(&a);
        reflect(&mut a, &u);
    }
    a
}

fn to_tensor<T: Element>(a: &Matrix) -> Tensor<T> {
    let data = a.data.iter().map(|&z| T::from_complex(z)).collect();
    Tensor::from_vec(data, &[a.m, a.n]).unwrap()
}

/// All errors are computed in double precision.
fn to_double<T: Element>(a: &Tensor<T>) -> Tensor<Complex64> {
    let data = a.iter_logical().map(|x| x.to_complex()).collect();
    Tensor::from_vec(data, a.shape()).unwrap()
}

/// The largest number in `rows rowsᴴ - 1`.
fn deviation(rows: &Tensor<Complex64>) -> f64 {
    let gram = matmul(rows, &rows.conj().t()).unwrap();
    let r = gram.shape()[0];
    let mut worst = 0.0f64;
    let mut at = 0;
    for value in gram.iter_logical() {
        let want = if at % (r + 1) == 0 { 1.0 } else { 0.0 };
        worst = worst.max((value - real(want)).norm());
        at += 1;
    }
    worst
}

/// The relative error of `u · diag(s) · vh`, or of `u · vh` with no values.
fn error(a: &Tensor<Complex64>, u: &Tensor<Complex64>, s: &[f64], vh: &Tensor<Complex64>) -> f64 {
    let mut us: Vec<Complex64> = u.iter_logical().collect();
    if !s.is_empty() {
        for i in 0..us.len() {
            us[i] = us[i] * real(s[i % s.len()]);
        }
    }
    let us = Tensor::from_vec(us, u.shape()).unwrap();
    let (rest, size) = ((&matmul(&us, vh).unwrap() - a).norm(), a.norm());
    if size > 0.0 { rest / size } else { rest }
}

fn show_values(what: &str, s: &[f64]) {
    let list: Vec<String> = s.iter().map(|x| format!("{x:e}")).collect();
    println!("values {what} {}", list.join(" "));
}

fn show_svd<T: Element>(name: &str, a: &Matrix) {
    let what = format!("svd {} {name} {} {}", T::NAME, a.m, a.n);
    let a = to_tensor::<T>(a);
    match svd(&a) {
        Ok(found) => {
            let (u, vh) = (to_double(&found.u), to_double(&found.vh));
            let s: Vec<f64> = found.s.iter_logical().map(|x| T::real_to_f64(x)).collect();
            let rest = error(&to_double(&a), &u, &s, &vh);
            let (u_error, v_error) = (deviation(&u.conj().t()), deviation(&vh));
            println!("errors {what} {:.2} {:.2} {:.2}", rest / T::UNIT, u_error / T::UNIT, v_error / T::UNIT);
            show_values(&what, &s);
        }
        Err(why) => println!("fails {what} {why}"),
    }
}

fn show_qr<T: Element>(name: &str, a: &Matrix) {
    let what = format!("qr {} {name} {} {}", T::NAME, a.m, a.n);
    let a = to_tensor::<T>(a);
    match qr(&a) {
        Ok(found) => {
            let (q, r) = (to_double(&found.q), to_double(&found.r));
            let rest = error(&to_double(&a), &q, &[], &r);
            println!("errors {what} {:.2} {:.2} 0", rest / T::UNIT, deviation(&q.conj().t()) / T::UNIT);
        }
        Err(why) => println!("fails {what} {why}"),
    }
}

/// Decomposes the Hermitian matrix with the lower triangle of `a`.
fn show_eigh<T: Element>(name: &str, a: &Matrix) {
    let n = a.n;
    let what = format!("eigh {} {name} {n} {n}", T::NAME);
    let a = to_tensor::<T>(&matrix(n, n, |i, j| {
        let x = a.data[i.max(j) * n + i.min(j)];
        if i == j { real(x.re) } else if i > j { x } else { x.conj() }
    }));
    match eigh(&a) {
        Ok(found) => {
            let v = to_double(&found.vectors);
            let vh = v.conj().t().contiguous();
            let values: Vec<f64> = found.values.iter_logical().map(|x| T::real_to_f64(x)).collect();
            let rest = error(&to_double(&a), &v, &values, &vh);
            println!("errors {what} {:.2} {:.2} 0", rest / T::UNIT, deviation(&vh) / T::UNIT);
            show_values(&what, &values);
        }
        Err(why) => println!("fails {what} {why}"),
    }
}

/// The error is that of `A V - V diag(values)`, relative to A, once V's columns have norm 1. The values are pairs of real
/// and imaginary parts.
fn show_eig<T: Element>(name: &str, a: &Matrix) {
    let n = a.n;
    let what = format!("eig {} {name} {n} {n}", T::NAME);
    let a = to_tensor::<T>(a);
    match T::general_eigen(&a) {
        None => {}
        Some(Ok((values, vectors))) => {
            let values: Vec<Complex64> = values.iter_logical().map(|x| x.to_complex()).collect();
            let mut v: Vec<Complex64> = to_double(&vectors).iter_logical().collect();
            for j in 0..n {
                let square: f64 = (0..n).map(|i| v[i * n + j].norm_sqr()).sum();
                for i in 0..n {
                    v[i * n + j] = v[i * n + j] * real(1.0 / square.sqrt());
                }
            }
            let mut image = v.clone();
            for i in 0..image.len() {
                image[i] = image[i] * values[i % n];
            }
            let a = to_double(&a);
            let (v, image) = (Tensor::from_vec(v, &[n, n]).unwrap(), Tensor::from_vec(image, &[n, n]).unwrap());
            let (rest, size) = ((&matmul(&a, &v).unwrap() - &image).norm(), a.norm());
            println!("errors {what} {:.2} 0 0", if size > 0.0 { rest / size } else { rest } / T::UNIT);
            let list: Vec<String> = values.iter().map(|x| format!("{:e} {:e}", x.re, x.im)).collect();
            println!("values {what} {}", list.join(" "));
        }
        Some(Err(why)) => println!("fails {what} {why}"),
    }
}

fn show<T: Element>(name: &str, a: &Matrix) {
    show_svd::<T>(name, a);
    show_qr::<T>(name, a);
    if a.m == a.n {
        show_eigh::<T>(name, a);
        show_eig::<T>(name, a);
    }
}

/// Matrices for `eig` alone. The eigenvalues of the normal ones are as well conditioned as can be. The Jordan blocks have a
/// single eigenvector each.
fn show_general<T: Element>(n: usize, numbers: &mut Numbers) {
    let list = numbers.list(n * n);
    let directions: Vec<Vec<Complex64>> = (0..3).map(|_| direction::<T>(n, numbers)).collect();
    // The same in other coordinates.
    let turned = |a: Matrix| -> Matrix {
        let mut a = a;
        for u in &directions {
            reflect(&mut a, u);
            a = adjoint(&a);
            reflect(&mut a, u);
            a = adjoint(&a);
        }
        a
    };
    let zero = real(0.0);
    show_eig::<T>("normal", &turned(matrix(n, n, |i, j| if i == j { list[i] } else { zero })));
    show_eig::<T>("normal-clusters", &turned(matrix(n, n, |i, j| if i == j { list[i % 4] } else { zero })));
    show_eig::<T>("normal-cyclic", &matrix(n, n, |i, j| if (i + 1) % n == j { real(1.0) } else { zero }));
    show_eig::<T>("triangular", &matrix(n, n, |i, j| if i <= j { list[i * n + j] } else { zero }));
    for (name, near) in [("defective", 0.0), ("nearly-defective", 1e-10)] {
        for size in [2usize, 5, n] {
            let jordan = matrix(n, n, |i, j| {
                if i == j {
                    list[i / size] + real(near * i as f64)
                } else {
                    real(if i + 1 == j && j % size != 0 { 1.0 } else { 0.0 })
                }
            });
            show_eig::<T>(&format!("{name}-{size}"), &jordan);
            show_eig::<T>(&format!("{name}-turned-{size}"), &turned(jordan));
        }
    }
}

fn show_all<T: Element>(m: usize, n: usize) {
    let mut numbers = Numbers { state: (1000 * m + n) as u64 };
    let r = m.min(n);
    let position = |i: usize| i as f64 / r as f64;
    let list = numbers.list(m * n);
    let is_single = T::UNIT > 1e-10;
    let far = if is_single { 1e15 } else { 1e150 };

    show::<T>("random", &matrix(m, n, |i, j| list[i * n + j]));
    let graded = |i: usize| 10f64.powf(-20.0 * position(i));
    show::<T>("graded", &with_values::<T>(m, n, graded, &mut numbers));
    show::<T>("graded-rows", &matrix(m, n, |i, j| list[i * n + j] * real(10f64.powf(-30.0 * i as f64 / m as f64))));
    show::<T>("graded-up", &matrix(m, n, |i, j| {
        list[i * n + j] * real(10f64.powf(30.0 * ((i + j) as f64 / (m + n) as f64 - 0.5)))
    }));
    let half = |i: usize| if 2 * i < r { 1.0 + position(i) } else { 0.0 };
    show::<T>("half-rank", &with_values::<T>(m, n, half, &mut numbers));
    show::<T>("rank-one", &matrix(m, n, |i, j| list[i] * list[j]));
    show::<T>("all-equal", &with_values::<T>(m, n, |_| 2.0, &mut numbers));
    let clusters = |i: usize| (1 + i % 4) as f64;
    show::<T>("four-clusters", &with_values::<T>(m, n, clusters, &mut numbers));
    show::<T>("zero", &matrix(m, n, |_, _| real(0.0)));
    show::<T>("ones", &matrix(m, n, |_, _| real(1.0)));
    show::<T>("identity", &matrix(m, n, |i, j| real(if i == j { 1.0 } else { 0.0 })));
    show::<T>("large", &matrix(m, n, |i, j| list[i * n + j] * real(far)));
    show::<T>("small", &matrix(m, n, |i, j| list[i * n + j] * real(1.0 / far)));
    if m == n {
        show_eigh::<T>("graded-eigenvalues", &with_eigenvalues::<T>(n, |i| graded(i) - 0.25 * graded(n - 1 - i), &mut numbers));
        show_eigh::<T>("half-rank-eigenvalues", &with_eigenvalues::<T>(n, half, &mut numbers));
        let signs = |i: usize| clusters(i) - 2.5;
        show_eigh::<T>("clustered-eigenvalues", &with_eigenvalues::<T>(n, signs, &mut numbers));
        show_general::<T>(n, &mut numbers);
        for (name, size) in [("near-1e-8", 1e-8), ("near-1e8", 1e8)] {
            show_eigh::<T>(name, &matrix(n, n, |i, j| list[i * n + j] * real(size)));
        }
    }
    // `qr` has no error for these, and gives NaNs.
    for (name, bad) in [("NaN", f64::NAN), ("infinity", f64::INFINITY)] {
        let a = matrix(m, n, |i, j| if i == m - 1 && j == n / 2 { real(bad) } else { list[i * n + j] });
        show_svd::<T>(name, &a);
        if m == n {
            show_eigh::<T>(name, &a);
            show_eig::<T>(name, &a);
        }
    }
    // The elements are finite, but the norm of the matrix is not, and neither is the largest value.
    if r > 1 {
        let largest = if is_single { f32::MAX as f64 } else { f64::MAX };
        show::<T>("too-large", &matrix(m, n, |_, _| real(largest)));
    }
}

fn show_shapes<T: Element>() {
    let shapes =
        [(1, 1), (1, 9), (9, 1), (2, 2), (7, 3), (3, 7), (30, 30), (129, 129), (300, 50), (90, 400), (300, 299), (512, 512)];
    for (m, n) in shapes {
        show_all::<T>(m, n);
    }
    for (m, n) in [(0, 0), (0, 3), (3, 0)] {
        show::<T>("empty", &matrix(m, n, |_, _| real(0.0)));
    }
}

/// Both versions have to print the same bits here, since `truncate_spectrum` only adds, multiplies and divides.
fn show_truncations() {
    let mut numbers = Numbers { state: 5 };
    for i in 0..200 {
        let count = i % 23;
        // Every third spectrum has equal values.
        let ratio = if i % 3 == 0 { 1.0 } else { numbers.next_f64().abs() };
        let mut s: Vec<f64> = Vec::new();
        let mut value = 0.7;
        for _ in 0..count {
            s.push(value);
            value *= ratio;
        }
        for most in [None, Some(0), Some(1), Some(7), Some(100)] {
            for error in [None, Some(0.0), Some(1e-3), Some(0.3), Some(2.0)] {
                let spec =
                    TruncationSpec { max_singular_values: most, max_truncation_err: error, ..Default::default() };
                let found = truncate_spectrum(&s, &spec);
                println!("same truncate f64 {most:?}/{error:?} {i} {count} {} {:x}", found.n_keep, found.truncation_err.to_bits());
            }
        }
    }
}

/// A dense matrix as an operator, which counts its products.
struct Counted<T: Element> {
    matrix: Tensor<T>,
    count: Cell<usize>,
}

impl<T: Element> LinearOp<T> for Counted<T> {
    type V = Tensor<T>;
    fn matvec(&self, v: &Tensor<T>) -> Tensor<T> {
        self.count.set(self.count.get() + 1);
        let n = v.len();
        matmul(&self.matrix, &v.reshape(&[n, 1]).unwrap()).unwrap().reshape(&[n]).unwrap()
    }
}

/// The norm of `x - s y`.
fn distance(x: &Tensor<Complex64>, s: Complex64, y: &Tensor<Complex64>) -> f64 {
    (x - &y.map(|v| v * s)).norm()
}

/// Lines `solver WHAT TYPE NAME N N COUNT VALUE RESIDUAL TOLERANCE`, with the number of products, some number that the
/// solver finds, and how far off the solution is. The tolerance is for the last two.
fn show_solvers<T: Element>(tolerance: f64) {
    let mut numbers = Numbers { state: 11 };
    for n in [10usize, 60, 200] {
        let list = numbers.list(n * n);
        let random = matrix(n, n, |i, j| {
            let x = list[i.max(j) * n + i.min(j)];
            if i == j { real(x.re) } else if i > j { x } else { x.conj() }
        });
        // The Hamiltonian of a particle on a chain, in a weak random field.
        let chain = matrix(n, n, |i, j| match i.abs_diff(j) {
            0 => real(0.1 * list[i].re),
            1 => real(-1.0),
            _ => real(0.0),
        });
        let start = to_tensor::<T>(&Matrix { m: n, n: 1, data: numbers.list(n) }).reshape(&[n]).unwrap();
        for (name, a) in [("random", &random), ("chain", &chain)] {
            let op = Counted { matrix: to_tensor::<T>(a), count: Cell::new(0) };
            let show = |what: &str, value: f64, rest: f64| {
                let count = op.count.replace(0);
                println!("solver {what} {} {name} {n} {n} {count} {value:e} {rest:.2e} {tolerance:e}", T::NAME);
            };
            let found = lanczos_ground(&op, &start, 200, tolerance).unwrap();
            let count = op.count.get();
            let image = to_double(&op.matvec(&found.eigenvector));
            op.count.set(count);
            show("lanczos_ground", found.eigenvalue, distance(&image, real(found.eigenvalue), &to_double(&found.eigenvector)));

            // Forward and back again. For a real type, the time is imaginary.
            let time = Complex64::new(if T::IS_COMPLEX { 0.0 } else { -0.1 }, -0.1);
            let there = lanczos_expm(&op, &start, T::from_complex(time), 40, tolerance).unwrap();
            let back = lanczos_expm(&op, &there, T::from_complex(-time), 40, tolerance).unwrap();
            show("lanczos_expm", to_double(&there).norm(), distance(&to_double(&back), real(1.0), &to_double(&start)));
        }
        let shifted = matrix(n, n, |i, j| {
            real(if i == j { 1.0 } else { 0.0 }) + list[i * n + j] * real(0.8 / (n as f64).sqrt())
        });
        let op = Counted { matrix: to_tensor::<T>(&shifted), count: Cell::new(0) };
        // For the smallest, 30 is more steps than the space has dimensions.
        for restart in [5usize, 30] {
            let x = gmres(&op, &start, None, restart, 100, tolerance).unwrap();
            let count = op.count.replace(0);
            let rest = distance(&to_double(&op.matvec(&x)), real(1.0), &to_double(&start)) / to_double(&start).norm();
            op.count.set(0);
            let size = to_double(&x).norm();
            println!("solver gmres {} restart-{restart} {n} {n} {count} {size:e} {rest:.2e} {tolerance:e}", T::NAME);
        }
    }
}

fn main() {
    if let Some(size) = std::env::args().nth(1) {
        let n: usize = size.parse().unwrap();
        show_all::<f64>(n, n);
        return;
    }
    show_truncations();
    show_solvers::<f32>(1e-4);
    show_solvers::<f64>(1e-10);
    show_solvers::<Complex32>(1e-4);
    show_solvers::<Complex64>(1e-10);
    show_shapes::<f32>();
    show_shapes::<f64>();
    show_shapes::<Complex32>();
    show_shapes::<Complex64>();
    show_all::<f64>(1024, 1024);
}
