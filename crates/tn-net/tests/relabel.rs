//! `LabeledTensor::relabel` renames all its pairs at once.

use tn_core::Tensor;
use tn_net::LabeledTensor;

fn labels_after(map: &[(&str, &str)]) -> Option<Vec<String>> {
    let t = LabeledTensor::new(Tensor::<f64>::zeros(&[2, 3, 4]), &["i", "j", "k"]).unwrap();
    let renamed = t.relabel(map).ok()?;
    assert_eq!(renamed.tensor().shape(), &[2, 3, 4]);
    Some(renamed.labels().to_vec())
}

#[test]
fn labels_can_be_exchanged() {
    assert_eq!(
        labels_after(&[("i", "j"), ("j", "i")]).unwrap(),
        ["j", "i", "k"]
    );
    assert_eq!(
        labels_after(&[("i", "j"), ("j", "k"), ("k", "i")]).unwrap(),
        ["j", "k", "i"]
    );
    // A shift, whose first pair gives a label that the second one frees
    assert_eq!(
        labels_after(&[("i", "j"), ("j", "l")]).unwrap(),
        ["j", "l", "k"]
    );
}

#[test]
fn chains_and_repeated_labels_are_errors() {
    assert!(labels_after(&[("i", "l"), ("l", "m")]).is_none());
    assert!(labels_after(&[("i", "l"), ("i", "m")]).is_none());
    // Two legs would have the label "j".
    assert!(labels_after(&[("i", "j")]).is_none());
}
