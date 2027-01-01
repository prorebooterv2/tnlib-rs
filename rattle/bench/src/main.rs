//! The same five benches as `crates/tn-core/benches/contract.rs`, with the allocation of each result, and small sizes.
//!
//! Bazel builds this with the Rattle crates. Cargo builds it with the Rust ones, to check that this way of timing
//! agrees with Criterion's. Words on the command line choose the benches whose names contain one of them.

use num_complex::{Complex32, Complex64};
use std::hint::black_box;
use std::time::{Duration, Instant};
use tn_core::{Tensor, einsum, matmul, tensordot};
use tn_linalg::{LinearOp, TruncationSpec, gmres, lanczos_expm, lanczos_ground};
use tn_linalg::{eig, eigh, qr, svd, svd_truncated};
use tn_net::ncon;
use tn_sym::{Flow, SymmetricTensor, Symmetry, TensorIndex, contract, fuse_indices, qr_sym, split_index, svd_sym};

mod algorithms;

const SAMPLES: usize = 100;
const WARM_UP: Duration = Duration::from_secs(1);
const MEASURE: Duration = Duration::from_secs(3);

fn main() {
    let words: Vec<String> = std::env::args().skip(1).collect();
    for n in [256usize, 512, 1024] {
        let a = Tensor::<f64>::rand_normal(&[n, n], 1);
        let b = Tensor::<f64>::rand_normal(&[n, n], 2);
        time(&words, &format!("dgemm_{n}"), || matmul(black_box(&a), black_box(&b)).unwrap());
    }
    let a = Tensor::<Complex64>::rand_normal(&[256, 256], 1);
    let b = Tensor::<Complex64>::rand_normal(&[256, 256], 2);
    time(&words, "zgemm_256", || matmul(black_box(&a), black_box(&b)).unwrap());
    let t = Tensor::<f64>::rand_normal(&[1024, 1024], 3);
    time(&words, "permute_contiguous_1024", || black_box(&t).permute(&[1, 0]).unwrap().contiguous());

    small(&words);
    svds(&words);
    solvers(&words);
    eigs(&words);
    decompositions!(&words, "s", f32, 0.5);
    decompositions!(&words, "d", f64, 0.5);
    decompositions!(&words, "c", Complex32, Complex32::new(0.5, 0.0));
    decompositions!(&words, "z", Complex64, Complex64::new(0.5, 0.0));
    symmetric!(&words, "d", f64);
    symmetric!(&words, "z", Complex64);

    algorithms::run(&words);

    #[cfg(feature = "raw")]
    raw(&words);
}

/// A dense matrix as an operator on vectors.
struct Dense(Tensor<f64>);

impl LinearOp<f64> for Dense {
    type V = Tensor<f64>;
    fn matvec(&self, v: &Tensor<f64>) -> Tensor<f64> {
        let n = v.len();
        matmul(&self.0, &v.reshape(&[n, 1]).unwrap()).unwrap().reshape(&[n]).unwrap()
    }
}

/// The number of steps is fixed, so that the time doesn't depend on the random numbers.
fn solvers(words: &[String]) {
    for n in [64usize, 512] {
        let a = Tensor::<f64>::rand_normal(&[n, n], 1);
        let b = Tensor::<f64>::rand_normal(&[n], 2);
        let symmetric = Dense((&a + &a.t().contiguous()).scale(0.5));
        time_samples(words, &format!("dlanczos_ground_{n}"), 20, || {
            lanczos_ground(black_box(&symmetric), &b, 30, 0.0).unwrap()
        });
        time_samples(words, &format!("dlanczos_expm_{n}"), 20, || {
            lanczos_expm(black_box(&symmetric), &b, -0.1, 30, 0.0).unwrap()
        });
        // Too few steps to converge, which is an error.
        let general = Dense(a);
        time_samples(words, &format!("dgmres_{n}"), 20, || gmres(black_box(&general), &b, None, 30, 1, 0.0).is_err());
        let spec = TruncationSpec { max_singular_values: Some(n / 4), ..Default::default() };
        time_samples(words, &format!("dsvd_truncated_{n}"), 20, || svd_truncated(black_box(&general.0), &spec).unwrap());
    }
}

fn eigs(words: &[String]) {
    for n in [8usize, 16, 32, 64, 128, 256, 512, 1024] {
        let a = Tensor::<Complex32>::rand_normal(&[n, n], 7);
        time_samples(words, &format!("ceig_{n}"), if n < 512 { 20 } else { 10 }, || eig(black_box(&a)).unwrap());
        let a = Tensor::<Complex64>::rand_normal(&[n, n], 7);
        time_samples(words, &format!("zeig_{n}"), if n < 512 { 20 } else { 10 }, || eig(black_box(&a)).unwrap());
    }
}

/// Benches of every decomposition for a type. `svds` has more sizes for `f64`.
macro_rules! decompositions {
    ($words:expr, $letter:literal, $T:ty, $half:expr) => {
        for n in [16usize, 64, 256, 512, 1024] {
            let a = Tensor::<$T>::rand_normal(&[n, n], 7);
            let h = (&a + &a.conj().t().contiguous()).scale($half);
            if $letter != "d" {
                time_samples($words, &format!("{}svd_{n}", $letter), 20, || svd(black_box(&a)).unwrap());
            }
            time_samples($words, &format!("{}qr_{n}", $letter), 20, || qr(black_box(&a)).unwrap());
            time_samples($words, &format!("{}eigh_{n}", $letter), 20, || eigh(black_box(&h)).unwrap());
        }
        for (m, n) in [(1024usize, 128usize), (128, 1024)] {
            let a = Tensor::<$T>::rand_normal(&[m, n], 7);
            time_samples($words, &format!("{}qr_{m}x{n}", $letter), 20, || qr(black_box(&a)).unwrap());
        }
    };
}
use decompositions;

/// A U(1) leg like the bonds of a spin chain. Its charges are the numbers of ones in 6 random bits, so the 7 sectors have
/// about 1, 6, 15, 20, 15, 6 and 1 of 64 states. They are in no order, as after a truncation.
fn bond(states: usize, flow: Flow, label: &str) -> TensorIndex {
    let mut charges = Vec::new();
    for i in 0..states as u64 {
        // The finalizer of SplitMix64.
        let mut z = (i + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        charges.push(((z ^ (z >> 31)) & 63).count_ones() as i64);
    }
    TensorIndex::from_charges(Symmetry::U1, &charges, flow, label).unwrap()
}

/// A leg of a spin, with charges 0 and 1.
fn spin(label: &str) -> TensorIndex {
    TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::In, label).unwrap()
}

/// Benches of symmetric tensors, and of a network. `n` is the dimension of the bonds of a matrix product state.
macro_rules! symmetric {
    ($words:expr, $letter:literal, $T:ty) => {
        for n in [16usize, 256] {
            let run = |name: &str| format!("{}sym_{name}_{n}", $letter);
            // Two sites, and both as one tensor.
            let legs = vec![bond(n, Flow::In, "l"), spin("s"), bond(n, Flow::Out, "m")];
            let a = SymmetricTensor::<$T>::rand_normal(legs, 1).unwrap();
            let legs = vec![bond(n, Flow::In, "m"), spin("t"), bond(n, Flow::Out, "r")];
            let b = SymmetricTensor::<$T>::rand_normal(legs, 2).unwrap();
            let theta = contract(&a, &b, None).unwrap();
            let bra = a.bar().relabeled(&["l", "s", "n"]).unwrap();
            time_samples($words, &run("contract"), 20, || contract(black_box(&a), black_box(&b), None).unwrap());
            // Over two legs that aren't next to the matrix product, with sums of several products for each block.
            time_samples($words, &run("contract_two"), 20, || contract(black_box(&a), black_box(&bra), None).unwrap());

            let fused = fuse_indices(&theta, 0, 1, "ls", Flow::In).unwrap();
            time_samples($words, &run("fuse"), 20, || fuse_indices(black_box(&theta), 0, 1, "ls", Flow::In).unwrap());
            time_samples($words, &run("split"), 20, || split_index(black_box(&fused), 0).unwrap());

            let spec = TruncationSpec { max_singular_values: Some(n), ..Default::default() };
            time_samples($words, &run("svd"), 20, || {
                svd_sym(black_box(&theta), &["l", "s"], &["t", "r"], "m", &spec).unwrap()
            });
            time_samples($words, &run("qr"), 20, || qr_sym(black_box(&a), &["l", "s"], &["m"], "k").unwrap());

            // The left environment of a matrix product operator with bonds of 5 takes in one more site.
            let environment = Tensor::<$T>::rand_normal(&[n, 5, n], 3);
            let site = Tensor::<$T>::rand_normal(&[n, 2, n], 4);
            let operator = Tensor::<$T>::rand_normal(&[5, 2, 2, 5], 5);
            let conjugate = site.conj();
            time_samples($words, &format!("{}ncon_{n}", $letter), 20, || {
                let tensors = [black_box(&environment), &conjugate, &operator, &site];
                ncon(&tensors, &[&[1, 2, 3], &[1, 4, -1], &[2, 4, 5, -2], &[3, 5, -3]]).unwrap()
            });
        }
    };
}
use symmetric;

/// `crates/tn-linalg/benches/decomp.rs` has the last three. With the Rust crates, `RAYON_NUM_THREADS` limits the threads.
fn svds(words: &[String]) {
    for n in [16usize, 64, 128, 256, 512, 1024, 2048] {
        let a = Tensor::<f64>::rand_normal(&[n, n], 7);
        let samples = if n < 512 { SAMPLES } else { 20 };
        time_samples(words, &format!("dsvd_{n}"), samples, || svd(black_box(&a)).unwrap());
    }
    for (m, n) in [(512usize, 256usize), (1024, 128), (128, 1024)] {
        let a = Tensor::<f64>::rand_normal(&[m, n], 7);
        time_samples(words, &format!("dsvd_{m}x{n}"), SAMPLES, || svd(black_box(&a)).unwrap());
    }
}

/// Sizes at which the calls and allocations count. `crates/tn-core/benches/contract.rs` has none of these.
fn small(words: &[String]) {
    for n in [2usize, 4, 8, 16, 32, 64] {
        let a = Tensor::<f64>::rand_normal(&[n, n], 1);
        let b = Tensor::<f64>::rand_normal(&[n, n], 2);
        time(words, &format!("small_dgemm_{n}"), || matmul(black_box(&a), black_box(&b)).unwrap());
    }
    for n in [2usize, 4, 8, 16, 32, 64] {
        let a = Tensor::<Complex64>::rand_normal(&[n, n], 1);
        let b = Tensor::<Complex64>::rand_normal(&[n, n], 2);
        time(words, &format!("small_zgemm_{n}"), || matmul(black_box(&a), black_box(&b)).unwrap());
    }
    // Two sites of a matrix product state, with a physical dimension of 2 and bonds of 8.
    let a = Tensor::<f64>::rand_normal(&[8, 2, 8], 1);
    let b = Tensor::<f64>::rand_normal(&[8, 2, 8], 2);
    time(words, "small_tensordot", || tensordot(black_box(&a), black_box(&b), &[2], &[0]).unwrap());
    time(words, "small_tensordot_permuted", || tensordot(black_box(&a), black_box(&b), &[0, 1], &[0, 1]).unwrap());
    time(words, "small_einsum", || einsum("abc,cde->abde", &[black_box(&a), black_box(&b)]).unwrap());
}

/// The product of slices, with no tensor around them. Only the Rattle crate has it.
#[cfg(feature = "raw")]
fn raw(words: &[String]) {
    for n in [256usize, 512, 1024] {
        let a: Vec<f64> = Tensor::<f64>::rand_normal(&[n, n], 1).iter_logical().collect();
        let b: Vec<f64> = Tensor::<f64>::rand_normal(&[n, n], 2).iter_logical().collect();
        time(words, &format!("raw_dgemm_{n}"), || {
            let mut c = vec![0.0; n * n];
            tn_core::gemm::dgemm(n, n, n, black_box(&a), black_box(&b), &mut c);
            c
        });
    }
}

fn time<R>(words: &[String], name: &str, run: impl Fn() -> R) {
    time_samples(words, name, SAMPLES, run);
}

/// Prints the least, the median and the greatest of the samples, in microseconds.
fn time_samples<R>(words: &[String], name: &str, count: usize, run: impl Fn() -> R) {
    if !words.is_empty() && !words.iter().any(|word| name.contains(word.as_str())) {
        return;
    }
    let (start, mut runs) = (Instant::now(), 0u32);
    while start.elapsed() < WARM_UP {
        black_box(run());
        runs += 1;
    }
    let each = start.elapsed().as_secs_f64() / runs as f64;
    let per_sample = ((MEASURE.as_secs_f64() / count as f64 / each) as usize).max(1);

    let mut samples: Vec<f64> = Vec::new();
    for _ in 0..count {
        let start = Instant::now();
        for _ in 0..per_sample {
            black_box(run());
        }
        samples.push(start.elapsed().as_nanos() as f64 / 1000.0 / per_sample as f64);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let median = (samples[count / 2 - 1] + samples[count / 2]) / 2.0;
    let digits = if median < 100.0 { 4 } else { 1 };
    println!("{name}: median {median:.digits$} us, range {:.digits$} to {:.digits$}", samples[0], samples[count - 1]);
}
