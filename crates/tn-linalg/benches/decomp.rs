//! SVD benchmark checkpoint: faer (this crate) vs numpy/LAPACK (see
//! tools/bench_numpy_svd.py and benches/RESULTS.md).

use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
use tn_core::Tensor;
use tn_linalg::svd;

fn bench_svd(c: &mut Criterion) {
    let mut g = c.benchmark_group("svd");
    g.sample_size(10);
    for n in [512usize, 1024, 2048] {
        let a = Tensor::<f64>::rand_normal(&[n, n], 7);
        g.bench_function(format!("dsvd_{n}"), |b| {
            b.iter(|| svd(black_box(&a)).unwrap())
        });
    }
    g.finish();
}

criterion_group!(benches, bench_svd);
criterion_main!(benches);
