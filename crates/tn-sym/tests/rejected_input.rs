//! Input that has no right result is an error, and not a wrong tensor.

use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::TruncationSpec;
use tn_sym::{
    Flow, SymmetricTensor, Symmetry, TensorIndex, contract, qr_sym, svd_sym, tensordot_sym,
};

fn u1(charges: &[i64], flow: Flow, label: &str) -> TensorIndex {
    TensorIndex::from_charges(Symmetry::U1, charges, flow, label).unwrap()
}

#[test]
fn a_multiplicity_that_overflows_is_an_error() {
    let new = |m: Vec<u32>| TensorIndex::new(Symmetry::Zn(2), vec![-1, 1], m, Flow::In, "a");
    assert_eq!(new(vec![1 << 31, 5]).unwrap().dim(), (1 << 31) + 5);
    assert!(new(vec![1 << 31, 1 << 31]).is_err());
}

#[test]
fn tensordot_sym_checks_axes_as_tensordot_does() {
    let legs = |flow: Flow| vec![u1(&[0, 1], flow, "x"), u1(&[0, 1], flow.flip(), "y")];
    let a = SymmetricTensor::<f64>::rand_normal(legs(Flow::In), 1).unwrap();
    let b = SymmetricTensor::<f64>::rand_normal(legs(Flow::Out), 2).unwrap();
    let (da, db) = (a.todense(), b.todense());
    let bad: [(&[usize], &[usize]); 6] = [
        (&[7], &[0]),
        (&[0], &[2]),
        (&[1, 1], &[0, 1]),
        (&[0, 1], &[0, 0]),
        (&[0, 0], &[0, 0]),
        (&[0, 2], &[0, 1]),
    ];
    for (axes_a, axes_b) in bad {
        let error = tensordot_sym(&a, &b, axes_a, axes_b).unwrap_err();
        assert!(matches!(error, TnError::InvalidAxes { .. }), "{error}");
        assert_eq!(error, tensordot(&da, &db, axes_a, axes_b).unwrap_err());
    }
    assert!(tensordot_sym(&a, &b, &[1, 0], &[1, 0]).is_ok());
}

fn one_block(
    key: &[i64],
    shape: &[usize],
    legs: Vec<TensorIndex>,
) -> Result<SymmetricTensor<f64>, TnError> {
    SymmetricTensor::new([(key.to_vec(), Tensor::ones(shape))].into(), legs)
}

#[test]
fn legs_of_different_symmetries_are_refused() {
    let z2 = |label| TensorIndex::from_charges(Symmetry::Zn(2), &[0, 1], Flow::Out, label).unwrap();
    let z3 = TensorIndex::from_charges(Symmetry::Zn(3), &[0, 1], Flow::In, "c").unwrap();
    let mixed = || vec![u1(&[0, 1], Flow::In, "a"), z2("b")];
    assert!(SymmetricTensor::<f64>::zeros(mixed()).is_err());
    assert!(SymmetricTensor::<f64>::rand_normal(mixed(), 1).is_err());
    assert!(SymmetricTensor::from_dense(&Tensor::<f64>::zeros(&[2, 2]), mixed(), 0.0).is_err());
    assert!(SymmetricTensor::<f64>::new(Default::default(), mixed()).is_err());
    assert!(SymmetricTensor::<f64>::zeros(vec![z2("b"), z3]).is_err());

    // The outer product of two tensors
    let a = SymmetricTensor::<f64>::zeros(vec![u1(&[0], Flow::In, "a")]).unwrap();
    let b = SymmetricTensor::<f64>::zeros(vec![z2("b")]).unwrap();
    assert!(contract(&a, &b, None).is_err());
}

#[test]
fn a_block_needs_a_charge_of_each_leg() {
    let legs = || vec![u1(&[0, 1], Flow::In, "x"), u1(&[0], Flow::Out, "y")];
    // Charge 5 conserves, and both legs have it 0 times.
    assert!(one_block(&[5, 5], &[0, 0], legs()).is_err());
    assert!(one_block(&[1, 1], &[1, 0], legs()).is_err());
    assert!(one_block(&[0, 0], &[1, 1], legs()).is_ok());

    // A sector may have multiplicity 0. Its blocks are empty.
    let leg = |flow, label| TensorIndex::new(Symmetry::U1, vec![0, 1], vec![2, 0], flow, label);
    let legs = vec![leg(Flow::In, "x").unwrap(), leg(Flow::Out, "y").unwrap()];
    let t = one_block(&[1, 1], &[0, 0], legs).unwrap();
    assert_eq!(t.todense().norm(), 0.0);
}

#[test]
fn a_tensor_of_rank_0_has_only_the_empty_key() {
    assert!(one_block(&[5], &[], vec![]).is_err());
    assert!(one_block(&[], &[2], vec![]).is_err());
    assert_eq!(one_block(&[], &[], vec![]).unwrap().norm(), 1.0);
}

#[test]
fn decompositions_refuse_rank_0() {
    let t = one_block(&[], &[], vec![]).unwrap();
    assert!(svd_sym(&t, &[], &[], "bond", &TruncationSpec::default()).is_err());
    assert!(qr_sym(&t, &[], &[], "bond").is_err());
}

#[test]
fn transpose_checks_axes_without_blocks_too() {
    let legs = vec![u1(&[0], Flow::In, "x"), u1(&[1], Flow::Out, "y")];
    let empty = SymmetricTensor::<f64>::zeros(legs).unwrap();
    assert_eq!(empty.n_blocks(), 0);
    let legs = vec![u1(&[0], Flow::In, "x"), u1(&[0], Flow::Out, "y")];
    let full = SymmetricTensor::<f64>::zeros(legs).unwrap();
    for t in [empty, full] {
        for axes in [&[0, 0][..], &[1], &[], &[0, 2], &[0, 1, 1]] {
            let want = TnError::InvalidAxes {
                axes: axes.to_vec(),
                ndim: 2,
            };
            assert_eq!(t.transpose(axes).unwrap_err(), want);
        }
        assert_eq!(t.transpose(&[1, 0]).unwrap().indices()[0].label(), "y");
    }
}

#[test]
fn from_dense_refuses_nan_outside_the_sectors() {
    let legs = || vec![u1(&[0, 1], Flow::In, "x"), u1(&[0, 1], Flow::Out, "y")];
    let dense = |forbidden: f64| Tensor::from_vec(vec![1.0, 0.0, forbidden, 2.0], &[2, 2]).unwrap();
    for tol in [0.0, 1e-12, 1e3] {
        assert!(SymmetricTensor::from_dense(&dense(0.0), legs(), tol).is_ok());
        assert!(SymmetricTensor::from_dense(&dense(f64::NAN), legs(), tol).is_err());
    }
    // An infinite tolerance drops everything outside the sectors.
    assert!(SymmetricTensor::from_dense(&dense(f64::NAN), legs(), f64::INFINITY).is_ok());
    // Inside, a NaN is kept.
    let inside = Tensor::from_vec(vec![f64::NAN, 0.0, 0.0, 2.0], &[2, 2]).unwrap();
    let t = SymmetricTensor::from_dense(&inside, legs(), 1e-12).unwrap();
    assert!(t.block(&[0, 0]).unwrap().get(&[0, 0]).unwrap().is_nan());
}
