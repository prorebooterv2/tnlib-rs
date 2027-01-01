//! Label-driven contraction of SymmetricTensors with charge-signature block
//! pairing (tenax semantics — docs/refs/m09-contract.md).

use std::collections::BTreeMap;

use tn_core::{GemmScalar, TnError, tensordot};

use crate::index::TensorIndex;
use crate::tensor::{BlockKey, SymmetricTensor};

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

fn check_unique_labels(indices: &[TensorIndex], who: &str) -> Result<(), TnError> {
    for (i, idx) in indices.iter().enumerate() {
        if indices[..i].iter().any(|x| x.label() == idx.label()) {
            return Err(err(format!(
                "{who} has duplicate leg label {:?}",
                idx.label()
            )));
        }
    }
    Ok(())
}

/// Contract two SymmetricTensors over their shared labels.
///
/// Pairing is validated STRUCTURALLY and ALWAYS (our deviation from tenax's
/// opt-in, block-aware strict mode): each shared-label pair must have
/// opposite flows and elementwise-equal dense charges — exactly what
/// `bar()`/`flip_flow()` produce. Anything else is refused because the
/// dense (positional) and block-sparse (by-value) pairings would disagree
/// (tenax #834: 22/64 measured configurations silently differ).
///
/// Result legs: free legs of `a` then free legs of `b`; reorder with
/// `output_labels`. No shared labels = outer product.
pub fn contract<T: GemmScalar>(
    a: &SymmetricTensor<T>,
    b: &SymmetricTensor<T>,
    output_labels: Option<&[&str]>,
) -> Result<SymmetricTensor<T>, TnError> {
    for t in [a, b] {
        if let Some(first) = t.indices().first()
            && first.symmetry().is_fermionic()
        {
            return Err(TnError::Backend(
                "contraction of fermionic SymmetricTensors requires Koszul signs (M21)".into(),
            ));
        }
    }
    check_unique_labels(a.indices(), "left operand")?;
    check_unique_labels(b.indices(), "right operand")?;

    // Shared labels, in a's leg order.
    let mut axes_a: Vec<usize> = Vec::new();
    let mut axes_b: Vec<usize> = Vec::new();
    for (ai, ia) in a.indices().iter().enumerate() {
        if let Some(bi) = b.indices().iter().position(|ib| ib.label() == ia.label()) {
            axes_a.push(ai);
            axes_b.push(bi);
        }
    }

    // Structural #834 validation per pair.
    for (&ai, &bi) in axes_a.iter().zip(&axes_b) {
        let (ia, ib) = (&a.indices()[ai], &b.indices()[bi]);
        if ia.symmetry() != ib.symmetry() {
            return Err(err(format!(
                "leg {:?}: symmetry mismatch between operands",
                ia.label()
            )));
        }
        if ia.flow() == ib.flow() {
            return Err(err(format!(
                "leg {:?}: contracted legs must have OPPOSITE flows (got {:?} on both); \
                 use flip_flow()/bar() on one operand",
                ia.label(),
                ia.flow()
            )));
        }
        if ia.charges() != ib.charges() {
            return Err(err(format!(
                "leg {:?}: contracted legs must carry elementwise-EQUAL dense charges \
                 (the flip_flow/bar convention); positional and block pairing would \
                 otherwise disagree silently (#834). Note: dual()/dagger() NEGATE \
                 charges and are not the contraction convention.",
                ia.label()
            )));
        }
    }

    let free_a: Vec<usize> = (0..a.ndim()).filter(|i| !axes_a.contains(i)).collect();
    let free_b: Vec<usize> = (0..b.ndim()).filter(|i| !axes_b.contains(i)).collect();

    // Index b's blocks by contracted-charge signature (pair order).
    let mut b_by_sig: BTreeMap<Vec<i64>, Vec<&BlockKey>> = BTreeMap::new();
    for (kb, _) in b.blocks() {
        let sig: Vec<i64> = axes_b.iter().map(|&i| kb[i]).collect();
        b_by_sig.entry(sig).or_default().push(kb);
    }

    let mut out: BTreeMap<BlockKey, tn_core::Tensor<T>> = BTreeMap::new();
    for (ka, block_a) in a.blocks() {
        let sig: Vec<i64> = axes_a.iter().map(|&i| ka[i]).collect();
        let Some(matches) = b_by_sig.get(&sig) else {
            continue;
        };
        for kb in matches {
            let block_b = b.block(kb).expect("key from iteration");
            let prod = tensordot(block_a, block_b, &axes_a, &axes_b)?;
            let mut key: BlockKey = free_a.iter().map(|&i| ka[i]).collect();
            key.extend(free_b.iter().map(|&i| kb[i]));
            match out.entry(key) {
                std::collections::btree_map::Entry::Occupied(mut e) => {
                    let sum = e.get().zip_map(&prod, |x, y| x + y)?;
                    e.insert(sum);
                }
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(prod);
                }
            }
        }
    }

    let out_indices: Vec<TensorIndex> = free_a
        .iter()
        .map(|&i| a.indices()[i].clone())
        .chain(free_b.iter().map(|&i| b.indices()[i].clone()))
        .collect();
    let result = SymmetricTensor::new(out, out_indices)?;

    match output_labels {
        None => Ok(result),
        Some(req) => {
            if req.len() != result.ndim() {
                return Err(err(format!(
                    "output_labels has {} entries for a rank-{} result",
                    req.len(),
                    result.ndim()
                )));
            }
            let perm: Vec<usize> = req
                .iter()
                .map(|l| {
                    result
                        .indices()
                        .iter()
                        .position(|i| i.label() == *l)
                        .ok_or_else(|| err(format!("output label {l:?} not in result")))
                })
                .collect::<Result<_, _>>()?;
            result.transpose(&perm)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Flow, SymmetricTensor, Symmetry, TensorIndex};
    use tn_core::tensordot;

    fn u1(charges: &[i64], flow: Flow, label: &str) -> TensorIndex {
        TensorIndex::from_charges(Symmetry::U1, charges, flow, label).unwrap()
    }

    /// A pair (A, B) contractible over A's last leg / B's first leg via the
    /// sanctioned flip_flow convention.
    fn contractible_pair() -> (SymmetricTensor<f64>, SymmetricTensor<f64>) {
        let a = SymmetricTensor::<f64>::rand_normal(
            vec![u1(&[0, 1, 1], Flow::In, "i"), u1(&[0, 1], Flow::Out, "k")],
            21,
        )
        .unwrap();
        let shared = a.indices()[1].flip_flow(); // IN, charges equal
        let b =
            SymmetricTensor::<f64>::rand_normal(vec![shared, u1(&[-1, 0, 1], Flow::Out, "j")], 22)
                .unwrap();
        (a, b)
    }

    #[test]
    fn contract_matches_dense_tensordot() {
        let (a, b) = contractible_pair();
        let c = contract(&a, &b, None).unwrap();
        assert_eq!(c.indices()[0].label(), "i");
        assert_eq!(c.indices()[1].label(), "j");
        let dense = tensordot(&a.todense(), &b.todense(), &[1], &[0]).unwrap();
        assert!((&c.todense() - &dense).norm() < 1e-12);
    }

    #[test]
    fn full_contraction_accumulates_to_scalar() {
        let a = SymmetricTensor::<f64>::rand_normal(
            vec![u1(&[0, 1, 1], Flow::In, "x"), u1(&[0, 1], Flow::Out, "y")],
            31,
        )
        .unwrap();
        let b = SymmetricTensor::new(
            a.blocks().map(|(k, v)| (k.clone(), v.clone())).collect(),
            a.indices().iter().map(|i| i.flip_flow()).collect(),
        )
        .unwrap();
        let s = contract(&a, &b, None).unwrap();
        assert_eq!(s.ndim(), 0);
        // Σ over ALL blocks of a ⊙ a = ||a||²  (accumulation across sectors)
        let want: f64 = a.norm() * a.norm();
        let got = s.todense().get(&[]).unwrap();
        assert!((got - want).abs() < 1e-10 * (1.0 + want));
    }

    #[test]
    fn outer_product_when_no_shared_labels() {
        let a = SymmetricTensor::<f64>::rand_normal(
            vec![u1(&[0, 1], Flow::In, "p"), u1(&[0, 1], Flow::Out, "q")],
            41,
        )
        .unwrap();
        let b = SymmetricTensor::<f64>::rand_normal(
            vec![u1(&[0], Flow::In, "r"), u1(&[0], Flow::Out, "s")],
            42,
        )
        .unwrap();
        let o = contract(&a, &b, None).unwrap();
        assert_eq!(o.ndim(), 4);
        let dense = tensordot(&a.todense(), &b.todense(), &[], &[]).unwrap();
        assert!((&o.todense() - &dense).norm() < 1e-12);
    }

    #[test]
    fn output_labels_reorder_result() {
        let (a, b) = contractible_pair();
        let c = contract(&a, &b, Some(&["j", "i"])).unwrap();
        assert_eq!(c.indices()[0].label(), "j");
        assert_eq!(c.indices()[1].label(), "i");
        let base = contract(&a, &b, None).unwrap();
        assert!((&c.todense() - &base.transpose(&[1, 0]).unwrap().todense()).norm() < 1e-12);
    }

    #[test]
    fn strict_validation_refuses_unsanctioned_pairings() {
        let (a, _) = contractible_pair();
        // same flow on the shared label → refuse
        let same_flow = SymmetricTensor::<f64>::rand_normal(
            vec![a.indices()[1].clone(), u1(&[0], Flow::Out, "j")],
            51,
        )
        .unwrap();
        assert!(contract(&a, &same_flow, None).is_err());

        // opposite flow but NEGATED charges (is_dual_of convention) → refuse:
        // charge sets differ elementwise ({0,1} vs {0,-1}); the #834 class.
        let dualed = SymmetricTensor::<f64>::rand_normal(
            vec![a.indices()[1].dual(), u1(&[0], Flow::Out, "j")],
            52,
        )
        .unwrap();
        assert!(contract(&a, &dualed, None).is_err());

        // equal SECTORS but different dense order → refuse (positional vs
        // by-value pairing would disagree)
        let reordered = SymmetricTensor::<f64>::rand_normal(
            vec![
                TensorIndex::from_charges(Symmetry::U1, &[1, 0], Flow::In, "k").unwrap(),
                u1(&[-1, 0, 1], Flow::Out, "j"),
            ],
            53,
        )
        .unwrap();
        assert!(contract(&a, &reordered, None).is_err());
    }

    #[test]
    fn fermionic_contraction_is_gated() {
        let a = SymmetricTensor::<f64>::zeros(vec![
            TensorIndex::from_charges(Symmetry::FermionParity, &[0, 1], Flow::In, "i").unwrap(),
            TensorIndex::from_charges(Symmetry::FermionParity, &[0, 1], Flow::Out, "k").unwrap(),
        ])
        .unwrap();
        let b = SymmetricTensor::new(
            a.blocks().map(|(k, v)| (k.clone(), v.clone())).collect(),
            vec![
                a.indices()[1].flip_flow(),
                a.indices()[0].flip_flow().relabel("j"),
            ],
        );
        // b construction may itself fail shape-wise; use zeros directly
        let b = match b {
            Ok(x) => x,
            Err(_) => SymmetricTensor::<f64>::zeros(vec![
                a.indices()[1].flip_flow(),
                TensorIndex::from_charges(Symmetry::FermionParity, &[0, 1], Flow::In, "j").unwrap(),
            ])
            .unwrap(),
        };
        assert!(contract(&a, &b, None).is_err());
    }
}

/// Relabel all legs in order (convenience for algorithm code).
impl<T: tn_core::scalar::Scalar> SymmetricTensor<T> {
    pub fn relabeled(&self, labels: &[&str]) -> Result<SymmetricTensor<T>, TnError> {
        if labels.len() != self.ndim() {
            return Err(err(format!(
                "{} labels for a rank-{} tensor",
                labels.len(),
                self.ndim()
            )));
        }
        let indices: Vec<TensorIndex> = self
            .indices()
            .iter()
            .zip(labels)
            .map(|(i, l)| i.relabel(l))
            .collect();
        Ok(SymmetricTensor::from_blocks_unchecked(
            self.blocks().map(|(k, b)| (k.clone(), b.clone())).collect(),
            indices,
        ))
    }
}

/// Axis-pair contraction for SymmetricTensors (tensordot semantics): pairs
/// `axes_a[i]` of `a` with `axes_b[i]` of `b`. Internally assigns fresh
/// labels (shared on pairs) and defers to [`contract`], so the structural
/// #834 validation applies unchanged. Result legs: free of `a` then free
/// of `b`, labeled `z0, z1, …`. An axis that is out of range or repeated is an
/// error, as in [`tn_core::tensordot`].
pub fn tensordot_sym<T: GemmScalar>(
    a: &SymmetricTensor<T>,
    b: &SymmetricTensor<T>,
    axes_a: &[usize],
    axes_b: &[usize],
) -> Result<SymmetricTensor<T>, TnError> {
    if axes_a.len() != axes_b.len() {
        return Err(err("axis lists must have equal length"));
    }
    for (axes, ndim) in [(axes_a, a.ndim()), (axes_b, b.ndim())] {
        let is_repeated = |(i, ax)| axes[..i].contains(ax);
        if axes.iter().any(|&ax| ax >= ndim) || axes.iter().enumerate().any(is_repeated) {
            return Err(TnError::InvalidAxes {
                axes: axes.to_vec(),
                ndim,
            });
        }
    }
    let la: Vec<String> = (0..a.ndim())
        .map(|i| match axes_a.iter().position(|&x| x == i) {
            Some(p) => format!("c{p}"),
            None => format!("a{i}"),
        })
        .collect();
    let lb: Vec<String> = (0..b.ndim())
        .map(|i| match axes_b.iter().position(|&x| x == i) {
            Some(p) => format!("c{p}"),
            None => format!("b{i}"),
        })
        .collect();
    let ra = a.relabeled(&la.iter().map(|s| s.as_str()).collect::<Vec<_>>())?;
    let rb = b.relabeled(&lb.iter().map(|s| s.as_str()).collect::<Vec<_>>())?;
    let out = contract(&ra, &rb, None)?;
    let fresh: Vec<String> = (0..out.ndim()).map(|i| format!("z{i}")).collect();
    out.relabeled(&fresh.iter().map(|s| s.as_str()).collect::<Vec<_>>())
}

#[cfg(test)]
mod tensordot_sym_tests {
    use super::*;
    use crate::{Flow, Symmetry, TensorIndex};
    use tn_core::tensordot;

    #[test]
    fn matches_dense_tensordot_and_validates() {
        let a = SymmetricTensor::<f64>::rand_normal(
            vec![
                TensorIndex::from_charges(Symmetry::U1, &[0, 1, 1], Flow::In, "x").unwrap(),
                TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::Out, "y").unwrap(),
            ],
            61,
        )
        .unwrap();
        let b = SymmetricTensor::<f64>::rand_normal(
            vec![
                a.indices()[1].flip_flow().relabel("q"),
                TensorIndex::from_charges(Symmetry::U1, &[-1, 0], Flow::Out, "r").unwrap(),
            ],
            62,
        )
        .unwrap();
        let c = tensordot_sym(&a, &b, &[1], &[0]).unwrap();
        let dense = tensordot(&a.todense(), &b.todense(), &[1], &[0]).unwrap();
        assert!((&c.todense() - &dense).norm() < 1e-12);
        // same-flow pairing still refused
        let bad = SymmetricTensor::<f64>::rand_normal(
            vec![
                a.indices()[1].relabel("q"),
                TensorIndex::from_charges(Symmetry::U1, &[0], Flow::Out, "r").unwrap(),
            ],
            63,
        )
        .unwrap();
        assert!(tensordot_sym(&a, &bad, &[1], &[0]).is_err());
    }
}
