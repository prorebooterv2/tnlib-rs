//! ncon: Cytnx/standard-convention network contraction by integer bond ids.

use tn_core::{GemmScalar, Tensor, TnError};

use crate::labeled::{LabeledTensor, contract};

/// Contract a network in the standard ncon convention:
/// positive ids are contracted bonds (each appears exactly twice, matching
/// dims), negative ids are open legs ordered `-1, -2, …, -k` in the output.
/// Partial traces (a positive id repeated on ONE tensor) are unsupported.
pub fn ncon<T: GemmScalar>(
    tensors: &[&Tensor<T>],
    connects: &[&[i64]],
) -> Result<Tensor<T>, TnError> {
    if tensors.len() != connects.len() {
        return Err(TnError::Parse(format!(
            "{} tensors but {} connect lists",
            tensors.len(),
            connects.len()
        )));
    }
    let mut pos_count: std::collections::HashMap<i64, usize> = std::collections::HashMap::new();
    let mut neg_seen: Vec<i64> = Vec::new();
    for (t, ids) in tensors.iter().zip(connects) {
        if ids.len() != t.ndim() {
            return Err(TnError::Parse(format!(
                "connect list of length {} for rank-{} tensor",
                ids.len(),
                t.ndim()
            )));
        }
        let mut local: Vec<i64> = Vec::new();
        for &id in *ids {
            if id == 0 {
                return Err(TnError::Parse("ncon ids must be nonzero".into()));
            }
            if id > 0 {
                if local.contains(&id) {
                    return Err(TnError::Parse(format!(
                        "bond {id} repeated on one tensor (partial traces unsupported)"
                    )));
                }
                local.push(id);
                *pos_count.entry(id).or_insert(0) += 1;
            } else {
                if neg_seen.contains(&id) {
                    return Err(TnError::Parse(format!("open leg {id} repeated")));
                }
                neg_seen.push(id);
            }
        }
    }
    for (&id, &c) in &pos_count {
        if c != 2 {
            return Err(TnError::Parse(format!(
                "bond {id} appears {c} times (must be exactly 2)"
            )));
        }
    }
    let k = neg_seen.len() as i64;
    for want in 1..=k {
        if !neg_seen.contains(&-want) {
            return Err(TnError::Parse(format!(
                "open legs must be exactly -1..-{k}; missing -{want}"
            )));
        }
    }

    // Map ids to string labels and reuse label-based contraction.
    let labeled: Vec<LabeledTensor<T>> = tensors
        .iter()
        .zip(connects)
        .map(|(t, ids)| {
            let labels: Vec<String> = ids.iter().map(|id| format!("n{id}")).collect();
            let refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
            LabeledTensor::new((*t).clone(), &refs)
        })
        .collect::<Result<_, _>>()?;
    let refs: Vec<&LabeledTensor<T>> = labeled.iter().collect();
    let out_labels: Vec<String> = (1..=k).map(|i| format!("n-{i}")).collect();
    let out_refs: Vec<&str> = out_labels.iter().map(|s| s.as_str()).collect();
    Ok(contract(&refs, Some(&out_refs))?.tensor().clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tn_core::{Tensor, einsum, matmul};

    #[test]
    fn ncon_matmul() {
        let a = Tensor::<f64>::rand_normal(&[3, 4], 1);
        let b = Tensor::<f64>::rand_normal(&[4, 5], 2);
        let c = ncon(&[&a, &b], &[&[-1, 1], &[1, -2]]).unwrap();
        assert!((&c - &matmul(&a, &b).unwrap()).norm() < 1e-12);
    }

    #[test]
    fn ncon_chain_and_output_order() {
        let a = Tensor::<f64>::rand_normal(&[2, 3], 3);
        let b = Tensor::<f64>::rand_normal(&[3, 4], 4);
        let c = Tensor::<f64>::rand_normal(&[4, 2], 5);
        // output order -1,-2 even though -2 appears first in the lists
        let r = ncon(&[&a, &b, &c], &[&[-2, 1], &[1, 2], &[2, -1]]).unwrap();
        let e = einsum("ij,jk,kl->li", &[&a, &b, &c]).unwrap();
        assert!((&r - &e).norm() < 1e-12);
    }

    #[test]
    fn ncon_full_contraction_scalar() {
        let a = Tensor::from_vec(vec![1.0f64, 2.0], &[2]).unwrap();
        let b = Tensor::from_vec(vec![10.0f64, 20.0], &[2]).unwrap();
        let r = ncon(&[&a, &b], &[&[1], &[1]]).unwrap();
        assert_eq!(r.ndim(), 0);
        assert_eq!(r.get(&[]), Some(50.0));
    }

    #[test]
    fn ncon_validation_errors() {
        let a = Tensor::<f64>::zeros(&[2, 2]);
        let b = Tensor::<f64>::zeros(&[2, 2]);
        assert!(ncon(&[&a, &b], &[&[1, -1], &[2, -2]]).is_err()); // 1 and 2 appear once
        assert!(ncon(&[&a], &[&[1, 1]]).is_err()); // partial trace
        assert!(ncon(&[&a, &b], &[&[1, -1], &[1, -3]]).is_err()); // gap in negatives
        assert!(ncon(&[&a, &b], &[&[1, 0], &[1, -1]]).is_err()); // zero id
        let c = Tensor::<f64>::zeros(&[3, 2]);
        assert!(ncon(&[&a, &c], &[&[1, -1], &[1, -2]]).is_err()); // dim mismatch on bond 1
    }
}
