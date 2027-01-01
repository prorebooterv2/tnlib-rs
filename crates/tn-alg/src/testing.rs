//! Helpers that the unit tests of several modules share.

use num_complex::Complex64;
use tn_core::{Tensor, tensordot};

/// A lattice site (u, d, l, r) with random unitary matrices on its bonds:
/// U on `u` and U* on `d`, and the same with another one on `l` and `r`.
/// They cancel between neighbours, so every observable stays the same, but
/// the elements of the site become complex.
pub(crate) fn in_complex_bases(site: &Tensor<f64>, seed: u64) -> Tensor<Complex64> {
    let unitary = |n: usize, seed: u64| {
        let m = Tensor::<Complex64>::rand_normal(&[n, n], seed);
        tn_linalg::qr(&m).unwrap().q
    };
    let vertical = unitary(site.shape()[0], seed);
    let horizontal = unitary(site.shape()[2], seed + 100);
    let data: Vec<Complex64> = site
        .iter_logical()
        .map(|v| Complex64::new(v, 0.0))
        .collect();
    let mut t = Tensor::from_vec(data, site.shape()).unwrap();
    // each product consumes the first leg and appends the new one
    for u in [&vertical, &vertical.conj(), &horizontal, &horizontal.conj()] {
        t = tensordot(&t, u, &[0], &[1]).unwrap();
    }
    t.contiguous()
}
