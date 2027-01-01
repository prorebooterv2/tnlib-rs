//! Leg fusion and splitting (tenax semantics, dense-route implementation).
//!
//! Correctness-first: fuse/split go through todense → reshape → from_dense,
//! which is mathematically identical to block-level regrouping (same fused
//! index, same dense layout ⇒ same blocks). The block-level fast path is
//! deferred until DMRG profiling demands it.

use std::sync::Arc;

use tn_core::TnError;
use tn_core::tensor::RandomScalar;

use crate::index::{FuseInfo, TensorIndex};
use crate::symmetry::Flow;
use crate::tensor::SymmetricTensor;

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// The single charge-arithmetic site of fusion (tenax `_fused_charge_array`):
/// the fused leg must contribute exactly what its parents did, i.e.
/// `flow_charge(fused_flow, q_f) == fuse(flow_charge(fa, qa), flow_charge(fb, qb))`.
fn fused_charge(
    sym: &crate::Symmetry,
    qa: i64,
    fa: Flow,
    qb: i64,
    fb: Flow,
    fused_flow: Flow,
) -> i64 {
    let effective = sym.fuse(sym.flow_charge(fa, qa), sym.flow_charge(fb, qb));
    sym.canonicalize(sym.flow_charge(fused_flow, effective))
}

/// Charges of the fused leg, paired in `i * dim_b + j` (row-major) order
/// over the parents' DENSE charges.
fn fused_charge_array(a: &TensorIndex, b: &TensorIndex, fused_flow: Flow) -> Vec<i64> {
    let sym = a.symmetry();
    let ca = a.charges();
    let cb = b.charges();
    let mut out = Vec::with_capacity(ca.len() * cb.len());
    for &qa in &ca {
        for &qb in &cb {
            out.push(fused_charge(sym, qa, a.flow(), qb, b.flow(), fused_flow));
        }
    }
    out
}

/// Fuse legs `axis_a` and `axis_b` into one leg at position
/// `min(axis_a, axis_b)` with the given label and flow.
pub fn fuse_indices<T: RandomScalar>(
    t: &SymmetricTensor<T>,
    axis_a: usize,
    axis_b: usize,
    fused_label: &str,
    fused_flow: Flow,
) -> Result<SymmetricTensor<T>, TnError>
where
    <T as tn_core::scalar::Scalar>::Real: tn_core::scalar::RealScalar,
{
    let nd = t.ndim();
    if axis_a == axis_b || axis_a >= nd || axis_b >= nd {
        return Err(TnError::InvalidAxes {
            axes: vec![axis_a, axis_b],
            ndim: nd,
        });
    }
    if let Some(first) = t.indices().first()
        && first.symmetry().is_fermionic()
    {
        return Err(TnError::Backend(
            "fuse_indices on fermionic symmetries requires Koszul signs (M21)".into(),
        ));
    }
    let (a, b) = (axis_a.min(axis_b), axis_a.max(axis_b));
    let others: Vec<usize> = (0..nd).filter(|&i| i != a && i != b).collect();
    let perm: Vec<usize> = others[..a]
        .iter()
        .chain(&[a, b])
        .chain(&others[a..])
        .copied()
        .collect();

    let idx_a = &t.indices()[a];
    let idx_b = &t.indices()[b];
    let fused_charges = fused_charge_array(idx_a, idx_b, fused_flow);
    let info = Arc::new(FuseInfo {
        parents: vec![idx_a.clone(), idx_b.clone()],
        fused_flow: Some(fused_flow),
    });
    let fused_idx = TensorIndex::from_charges_with_fuse(
        idx_a.symmetry().clone(),
        &fused_charges,
        fused_flow,
        fused_label,
        info,
    )?;

    let dense = t.todense().permute(&perm)?.contiguous();
    let mut new_shape: Vec<usize> = dense.shape().to_vec();
    let merged = new_shape[a] * new_shape[a + 1];
    new_shape.splice(a..a + 2, [merged]);
    let dense = dense.reshape(&new_shape)?;

    let permuted: Vec<TensorIndex> = perm.iter().map(|&i| t.indices()[i].clone()).collect();
    let mut new_indices: Vec<TensorIndex> = permuted[..a].to_vec();
    new_indices.push(fused_idx);
    new_indices.extend_from_slice(&permuted[a + 2..]);

    let tol = 1e-12 * (1.0 + t.max_abs());
    SymmetricTensor::from_dense(&dense, new_indices, tol)
}

/// Split the fused leg at `axis` back into its parents (inverse of
/// [`fuse_indices`]). The leg must carry `fuse_info`.
pub fn split_index<T: RandomScalar>(
    t: &SymmetricTensor<T>,
    axis: usize,
) -> Result<SymmetricTensor<T>, TnError>
where
    <T as tn_core::scalar::Scalar>::Real: tn_core::scalar::RealScalar,
{
    let nd = t.ndim();
    if axis >= nd {
        return Err(TnError::InvalidAxes {
            axes: vec![axis],
            ndim: nd,
        });
    }
    if let Some(first) = t.indices().first()
        && first.symmetry().is_fermionic()
    {
        return Err(TnError::Backend(
            "split_index on fermionic symmetries requires Koszul signs (M21)".into(),
        ));
    }
    let fused = &t.indices()[axis];
    let info = fused
        .fuse_info()
        .ok_or_else(|| {
            err(format!(
                "leg at axis {axis} was not created by fuse_indices"
            ))
        })?
        .clone();
    let [parent_a, parent_b] = &info.parents[..] else {
        return Err(err("fuse_info must record exactly two parents"));
    };
    let split_flow = info.fused_flow.unwrap_or(fused.flow());
    let expected = fused_charge_array(parent_a, parent_b, split_flow);
    if fused.charges() != expected {
        return Err(err(
            "fused leg's dense charges do not match its parents; cannot split \
         (was the leg reordered after fusion?)",
        ));
    }

    let dense = t.todense();
    let mut new_shape: Vec<usize> = dense.shape().to_vec();
    new_shape.splice(axis..axis + 1, [parent_a.dim(), parent_b.dim()]);
    let dense = dense.reshape(&new_shape)?;

    let mut new_indices: Vec<TensorIndex> = t.indices()[..axis].to_vec();
    new_indices.push(parent_a.clone());
    new_indices.push(parent_b.clone());
    new_indices.extend_from_slice(&t.indices()[axis + 1..]);

    let tol = 1e-12 * (1.0 + t.max_abs());
    SymmetricTensor::from_dense(&dense, new_indices, tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Flow, Symmetry, TensorIndex};

    fn u1(charges: &[i64], flow: Flow, label: &str) -> TensorIndex {
        TensorIndex::from_charges(Symmetry::U1, charges, flow, label).unwrap()
    }

    #[test]
    fn fuse_two_in_legs_sector_table() {
        // IN [0,1] ⊗ IN [0,1], fused IN: charges [0,1,1,2] in i*db+j order.
        let t = SymmetricTensor::<f64>::rand_normal(
            vec![
                u1(&[0, 1], Flow::In, "a"),
                u1(&[0, 1], Flow::In, "b"),
                u1(&[0, 1, 2], Flow::Out, "c"),
            ],
            3,
        )
        .unwrap();
        let f = fuse_indices(&t, 0, 1, "ab", Flow::In).unwrap();
        assert_eq!(f.ndim(), 2);
        let fi = &f.indices()[0];
        assert_eq!(fi.label(), "ab");
        assert_eq!(fi.charges(), vec![0, 1, 1, 2]);
        assert_eq!(fi.sectors(), &[0, 1, 2]);
        assert_eq!(fi.multiplicities(), &[1, 2, 1]);
        assert!(fi.fuse_info().is_some());
        // dense data preserved (fuse = reshape of the permuted dense)
        let d0 = t.todense();
        let d1 = f.todense();
        assert!((&d0.reshape(&[4, 3]).unwrap() - &d1).norm() < 1e-12);
    }

    #[test]
    fn fuse_split_roundtrip_including_out_fused_flow() {
        let t = SymmetricTensor::<f64>::rand_normal(
            vec![
                u1(&[0, 1, 1], Flow::In, "a"),
                u1(&[-1, 0], Flow::Out, "b"),
                u1(&[0, 1], Flow::In, "c"),
            ],
            7,
        )
        .unwrap();
        for fused_flow in [Flow::In, Flow::Out] {
            let f = fuse_indices(&t, 0, 1, "ab", fused_flow).unwrap();
            let s = split_index(&f, 0).unwrap();
            assert_eq!(s.indices()[0].label(), "a");
            assert_eq!(s.indices()[1].label(), "b");
            assert_eq!(s.indices()[0].charges(), t.indices()[0].charges());
            assert!((&s.todense() - &t.todense()).norm() < 1e-12);
            assert_eq!(s.block_keys(), t.block_keys());
        }
    }

    #[test]
    fn fuse_nonadjacent_axes_merges_at_min_position() {
        let t = SymmetricTensor::<f64>::rand_normal(
            vec![
                u1(&[0, 1], Flow::In, "a"),
                u1(&[0, 1], Flow::Out, "b"),
                u1(&[0, 1], Flow::Out, "c"),
            ],
            5,
        )
        .unwrap();
        let f = fuse_indices(&t, 0, 2, "ac", Flow::In).unwrap();
        assert_eq!(f.ndim(), 2);
        assert_eq!(f.indices()[0].label(), "ac");
        assert_eq!(f.indices()[1].label(), "b");
        let s = split_index(&f, 0).unwrap();
        // split restores (a, c, b) — the post-permutation order
        assert_eq!(s.indices()[0].label(), "a");
        assert_eq!(s.indices()[1].label(), "c");
        assert_eq!(s.indices()[2].label(), "b");
    }

    #[test]
    fn split_requires_fuse_info() {
        let t = SymmetricTensor::<f64>::zeros(vec![
            u1(&[0, 1], Flow::In, "a"),
            u1(&[0, 1], Flow::Out, "b"),
        ])
        .unwrap();
        assert!(split_index(&t, 0).is_err());
    }
}
