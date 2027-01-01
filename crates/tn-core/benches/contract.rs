//! Criterion baselines for GEMM, tensordot, and the transpose (HPTT-gap) probe.

use criterion::{Criterion, criterion_group, criterion_main};
use num_complex::Complex64;
use std::hint::black_box;
use tn_core::{Tensor, matmul};

fn bench_gemm(c: &mut Criterion) {
    for n in [256usize, 512, 1024] {
        let a = Tensor::<f64>::rand_normal(&[n, n], 1);
        let b = Tensor::<f64>::rand_normal(&[n, n], 2);
        c.bench_function(&format!("dgemm_{n}"), |bch| {
            bch.iter(|| matmul(black_box(&a), black_box(&b)).unwrap())
        });
    }
    let a = Tensor::<Complex64>::rand_normal(&[256, 256], 1);
    let b = Tensor::<Complex64>::rand_normal(&[256, 256], 2);
    c.bench_function("zgemm_256", |bch| {
        bch.iter(|| matmul(black_box(&a), black_box(&b)).unwrap())
    });
}

fn bench_transpose(c: &mut Criterion) {
    let t = Tensor::<f64>::rand_normal(&[1024, 1024], 3);
    c.bench_function("permute_contiguous_1024", |bch| {
        bch.iter(|| black_box(&t).permute(&[1, 0]).unwrap().contiguous())
    });
}

criterion_group!(benches, bench_gemm, bench_transpose);
criterion_main!(benches);
