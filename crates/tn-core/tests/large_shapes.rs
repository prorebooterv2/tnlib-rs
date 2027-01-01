//! Shapes whose number of elements is over `usize::MAX`. Without a check, the
//! product wraps around to 0 in a release build, so they pass for empty ones.

use tn_core::{Tensor, einsum, matmul, tensordot};

const D: usize = 1 << 32;

#[test]
fn shapes_that_overflow_are_not_empty() {
    let shapes: [&[usize]; 3] = [&[D, D], &[1 << 63, 2], &[D, 2, 1 << 31]];
    for shape in shapes {
        assert!(Tensor::<f64>::from_vec(vec![], shape).is_err());
        assert!(Tensor::<f64>::zeros(&[0]).reshape(shape).is_err());
        assert!(std::panic::catch_unwind(|| Tensor::<f64>::zeros(shape)).is_err());
        assert!(std::panic::catch_unwind(|| Tensor::<f64>::rand_normal(shape, 1)).is_err());
    }
}

#[test]
fn empty_tensors_may_have_large_dimensions() {
    let shape = [D, D, 0];
    let t = Tensor::<f64>::zeros(&shape);
    assert_eq!(t.len(), 0);
    assert_eq!(t.get(&[D / 2, D / 2, 0]), None);
    assert_eq!(t.contiguous().shape(), &shape);
    let back = t.reshape(&[0, 3]).unwrap().reshape(&shape).unwrap();
    assert_eq!(back.t().shape(), &[0, D, D]);
    assert!(Tensor::<f64>::from_vec(vec![], &shape).is_ok());
}

#[test]
fn products_too_large_for_a_buffer_are_errors() {
    // 2^31 · 2^31 numbers have more bytes than an address can count.
    for d in [D, D / 2] {
        let a = Tensor::<f64>::zeros(&[d, 0]);
        let b = Tensor::<f64>::zeros(&[0, d]);
        assert!(matmul(&a, &b).is_err());
        assert!(tensordot(&a, &b, &[1], &[0]).is_err());
        assert!(tensordot(&a, &b, &[0], &[1]).unwrap().is_empty());
    }
    let a = Tensor::<f64>::zeros(&[D, D, 0]);
    let b = Tensor::<f64>::zeros(&[0, 2]);
    assert!(tensordot(&a, &b, &[2], &[0]).is_err());
    let b = Tensor::<f64>::zeros(&[0, 0]);
    let c = tensordot(&a, &b, &[2], &[0]).unwrap();
    assert_eq!(c.shape(), &[D, D, 0]);
    let c = tensordot(&a, &a, &[0, 1], &[0, 1]).unwrap();
    assert_eq!(c.shape(), &[0, 0]);
}

#[test]
fn product_over_an_empty_axis_is_zero() {
    let a = Tensor::<f64>::zeros(&[2, 0]);
    let b = Tensor::<f64>::zeros(&[0, 3]);
    let c = matmul(&a, &b).unwrap();
    assert_eq!(c.shape(), &[2, 3]);
    assert!(c.iter_logical().all(|x| x == 0.0));
}

#[test]
fn einsum_results_too_large_for_a_buffer_are_errors() {
    let a = Tensor::<f64>::zeros(&[2, D, 0]);
    let b = Tensor::<f64>::zeros(&[2, 0, D]);
    assert!(einsum("bik,bkj->bij", &[&a, &b]).is_err());
    assert!(einsum("bik,ckj->bcij", &[&a, &b]).is_err());
}

#[test]
fn einsum_of_empty_tensors_with_large_dimensions() {
    let a = Tensor::<f64>::zeros(&[0, D, D]);
    assert_eq!(einsum("abc->a", &[&a]).unwrap().shape(), &[0]);
    assert_eq!(einsum("abc->", &[&a]).unwrap().get(&[]), Some(0.0));
    assert!(einsum("abc->bc", &[&a]).is_err());
    // An empty batch, whose matrices would be too large
    let c = einsum("abc,abd->acd", &[&a, &a]).unwrap();
    assert_eq!(c.shape(), &[0, D, D]);
}
