//! Block-sparse decompositions: sector-resolved SVD with GLOBAL (democratic)
//! truncation, and sector-resolved thin QR (tenax semantics —
//! docs/refs/m10-block-decomp.md).

use std::collections::BTreeMap;

use tn_core::scalar::{RealScalar, Scalar};
use tn_core::{Tensor, TnError};
use tn_linalg::{LinalgScalar, TruncationSpec, truncate_spectrum};

use crate::index::TensorIndex;
use crate::symmetry::Flow;
use crate::tensor::{BlockKey, SymmetricTensor};

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// Resolve a label partition into (left axes, right axes); must cover all
/// legs exactly once. A tensor of rank 0 is an error, since the new bond would
/// have no symmetry.
fn partition_axes(
    t_indices: &[TensorIndex],
    left: &[&str],
    right: &[&str],
) -> Result<(Vec<usize>, Vec<usize>), TnError> {
    if t_indices.is_empty() {
        return Err(err("a tensor of rank 0 has no legs to split"));
    }
    let find = |l: &str| {
        t_indices
            .iter()
            .position(|i| i.label() == l)
            .ok_or_else(|| err(format!("no leg labeled {l:?}")))
    };
    let la: Vec<usize> = left.iter().map(|l| find(l)).collect::<Result<_, _>>()?;
    let ra: Vec<usize> = right.iter().map(|l| find(l)).collect::<Result<_, _>>()?;
    let mut seen = vec![false; t_indices.len()];
    for &i in la.iter().chain(&ra) {
        if seen[i] {
            return Err(err(format!(
                "label {:?} used twice in the partition",
                t_indices[i].label()
            )));
        }
        seen[i] = true;
    }
    if !seen.iter().all(|&s| s) {
        return Err(err(
            "left_labels + right_labels must cover every leg exactly once",
        ));
    }
    Ok((la, ra))
}

struct SectorMatrix<T: Scalar> {
    matrix: Tensor<T>,
    left_subkeys: Vec<BlockKey>,
    right_subkeys: Vec<BlockKey>,
    left_row_sizes: Vec<usize>,
    right_col_sizes: Vec<usize>,
}

/// Group blocks by bond charge (net flow-weighted charge of the LEFT legs)
/// and assemble one dense matrix per sector.
fn assemble_sectors<T: Scalar>(
    t: &SymmetricTensor<T>,
    left_axes: &[usize],
    right_axes: &[usize],
) -> Result<BTreeMap<i64, SectorMatrix<T>>, TnError> {
    let sym = t.indices()[0].symmetry().clone();
    let decomp_perm: Vec<usize> = left_axes.iter().chain(right_axes).copied().collect();

    // q → (left_subkey, right_subkey, permuted+reshaped block)
    let mut grouped: BTreeMap<i64, Vec<(BlockKey, BlockKey, Tensor<T>)>> = BTreeMap::new();
    for (key, block) in t.blocks() {
        let lk: BlockKey = left_axes.iter().map(|&i| key[i]).collect();
        let rk: BlockKey = right_axes.iter().map(|&i| key[i]).collect();
        let legs: Vec<(i64, Flow)> = left_axes
            .iter()
            .map(|&i| (key[i], t.indices()[i].flow()))
            .collect();
        let q = sym.net_charge(&legs);
        let rows: usize = lk
            .iter()
            .zip(left_axes)
            .map(|(&c, &ax)| t.indices()[ax].multiplicity(c) as usize)
            .product();
        let cols: usize = rk
            .iter()
            .zip(right_axes)
            .map(|(&c, &ax)| t.indices()[ax].multiplicity(c) as usize)
            .product();
        let flat = block
            .permute(&decomp_perm)?
            .contiguous()
            .reshape(&[rows, cols])?;
        grouped.entry(q).or_default().push((lk, rk, flat));
    }

    let mut out = BTreeMap::new();
    for (q, entries) in grouped {
        let mut left_subkeys: Vec<BlockKey> = Vec::new();
        let mut right_subkeys: Vec<BlockKey> = Vec::new();
        for (lk, rk, _) in &entries {
            if !left_subkeys.contains(lk) {
                left_subkeys.push(lk.clone());
            }
            if !right_subkeys.contains(rk) {
                right_subkeys.push(rk.clone());
            }
        }
        let size_of = |sk: &BlockKey, axes: &[usize]| -> usize {
            sk.iter()
                .zip(axes)
                .map(|(&c, &ax)| t.indices()[ax].multiplicity(c) as usize)
                .product()
        };
        let left_row_sizes: Vec<usize> =
            left_subkeys.iter().map(|k| size_of(k, left_axes)).collect();
        let right_col_sizes: Vec<usize> = right_subkeys
            .iter()
            .map(|k| size_of(k, right_axes))
            .collect();
        let total_rows: usize = left_row_sizes.iter().sum();
        let total_cols: usize = right_col_sizes.iter().sum();
        if total_rows == 0 || total_cols == 0 {
            continue;
        }
        let mut matrix = Tensor::<T>::zeros(&[total_rows, total_cols]);
        for (lk, rk, flat) in &entries {
            let li = left_subkeys.iter().position(|k| k == lk).expect("seen");
            let ri = right_subkeys.iter().position(|k| k == rk).expect("seen");
            let r0: usize = left_row_sizes[..li].iter().sum();
            let c0: usize = right_col_sizes[..ri].iter().sum();
            for r in 0..flat.shape()[0] {
                for c in 0..flat.shape()[1] {
                    matrix
                        .set(&[r0 + r, c0 + c], flat.get(&[r, c]).expect("in bounds"))
                        .expect("in bounds");
                }
            }
        }
        out.insert(
            q,
            SectorMatrix {
                matrix,
                left_subkeys,
                right_subkeys,
                left_row_sizes,
                right_col_sizes,
            },
        );
    }
    Ok(out)
}

fn gate_fermionic(t_indices: &[TensorIndex], what: &str) -> Result<(), TnError> {
    if let Some(first) = t_indices.first()
        && first.symmetry().is_fermionic()
    {
        return Err(TnError::Backend(format!(
            "{what} on fermionic symmetries requires Koszul signs (M21)"
        )));
    }
    Ok(())
}

pub struct SymSvd<T: Scalar> {
    /// (left legs..., bond OUT).
    pub u: SymmetricTensor<T>,
    /// Kept singular values, global descending order (normalized if asked).
    pub s: Vec<f64>,
    /// (bond IN, right legs...).
    pub vh: SymmetricTensor<T>,
    /// All singular values, descending, unnormalized.
    pub s_full: Vec<f64>,
    /// Relative 2-norm truncation error actually incurred.
    pub truncation_err: f64,
}

/// Sector-resolved SVD with GLOBAL (democratic) truncation — the tenax
/// `truncated_svd` semantics: per-sector decomposition, singular values
/// merged and truncated across sectors by the M3 policy.
pub fn svd_sym<T>(
    t: &SymmetricTensor<T>,
    left_labels: &[&str],
    right_labels: &[&str],
    new_bond_label: &str,
    spec: &TruncationSpec,
) -> Result<SymSvd<T>, TnError>
where
    T: LinalgScalar,
{
    gate_fermionic(t.indices(), "svd_sym")?;
    let (left_axes, right_axes) = partition_axes(t.indices(), left_labels, right_labels)?;
    let sym = t.indices()[0].symmetry().clone();
    let sectors = assemble_sectors(t, &left_axes, &right_axes)?;

    // Per-sector dense SVDs.
    let mut svds: BTreeMap<i64, tn_linalg::SvdResult<T>> = BTreeMap::new();
    for (q, sm) in &sectors {
        svds.insert(*q, tn_linalg::svd(&sm.matrix)?);
    }

    // Global merge, descending (stable sort: ties keep ascending-q order,
    // matching tenax's sorted block iteration).
    let mut pairs: Vec<(f64, i64, usize)> = Vec::new();
    for (q, r) in &svds {
        for (i, v) in r.s.iter_logical().enumerate() {
            pairs.push((RealScalar::to_f64(v), *q, i));
        }
    }
    pairs.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("finite singular values"));
    let s_full: Vec<f64> = pairs.iter().map(|p| p.0).collect();

    let tr = truncate_spectrum(&s_full, spec);
    let kept = &pairs[..tr.n_keep.min(pairs.len())];

    let bond_charges: Vec<i64> = kept.iter().map(|p| p.1).collect();
    let mut s_final: Vec<f64> = kept.iter().map(|p| p.0).collect();
    if spec.normalize {
        let sum: f64 = s_final.iter().sum();
        if sum > 0.0 {
            for v in &mut s_final {
                *v /= sum;
            }
        }
    }

    // Per sector: kept columns in global order.
    let mut sector_cols: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
    for p in kept {
        sector_cols.entry(p.1).or_default().push(p.2);
    }

    let bond_out =
        TensorIndex::from_charges(sym.clone(), &bond_charges, Flow::Out, new_bond_label)?;
    let bond_in = TensorIndex::from_charges(sym, &bond_charges, Flow::In, new_bond_label)?;

    let left_indices: Vec<TensorIndex> =
        left_axes.iter().map(|&i| t.indices()[i].clone()).collect();
    let right_indices: Vec<TensorIndex> =
        right_axes.iter().map(|&i| t.indices()[i].clone()).collect();

    let mut u_blocks: BTreeMap<BlockKey, Tensor<T>> = BTreeMap::new();
    let mut vh_blocks: BTreeMap<BlockKey, Tensor<T>> = BTreeMap::new();
    for (q, cols) in &sector_cols {
        let sm = &sectors[q];
        let r = &svds[q];
        let n_q = cols.len();
        // U rows split per left_subkey
        let mut row0 = 0usize;
        for (li, lk) in sm.left_subkeys.iter().enumerate() {
            let n_rows = sm.left_row_sizes[li];
            let shape: Vec<usize> = lk
                .iter()
                .zip(&left_axes)
                .map(|(&c, &ax)| t.indices()[ax].multiplicity(c) as usize)
                .chain([n_q])
                .collect();
            let mut ub = Tensor::<T>::zeros(&[n_rows, n_q]);
            for rr in 0..n_rows {
                for (cc, &col) in cols.iter().enumerate() {
                    ub.set(&[rr, cc], r.u.get(&[row0 + rr, col]).expect("in bounds"))
                        .expect("in bounds");
                }
            }
            let mut key = lk.clone();
            key.push(*q);
            u_blocks.insert(key, ub.reshape(&shape)?);
            row0 += n_rows;
        }
        // Vh cols split per right_subkey
        let mut col0 = 0usize;
        for (ri, rk) in sm.right_subkeys.iter().enumerate() {
            let n_cols = sm.right_col_sizes[ri];
            let shape: Vec<usize> = [n_q]
                .into_iter()
                .chain(
                    rk.iter()
                        .zip(&right_axes)
                        .map(|(&c, &ax)| t.indices()[ax].multiplicity(c) as usize),
                )
                .collect();
            let mut vb = Tensor::<T>::zeros(&[n_q, n_cols]);
            for (rr, &col) in cols.iter().enumerate() {
                for cc in 0..n_cols {
                    vb.set(&[rr, cc], r.vh.get(&[col, col0 + cc]).expect("in bounds"))
                        .expect("in bounds");
                }
            }
            let mut key = vec![*q];
            key.extend(rk.iter());
            vh_blocks.insert(key, vb.reshape(&shape)?);
            col0 += n_cols;
        }
    }

    let mut u_indices = left_indices;
    u_indices.push(bond_out);
    let mut vh_indices = vec![bond_in];
    vh_indices.extend(right_indices);

    Ok(SymSvd {
        u: SymmetricTensor::new(u_blocks, u_indices)?,
        s: s_final,
        vh: SymmetricTensor::new(vh_blocks, vh_indices)?,
        s_full,
        truncation_err: tr.truncation_err,
    })
}

pub struct SymQr<T: Scalar> {
    /// (left legs..., bond OUT) with orthonormal columns per sector.
    pub q: SymmetricTensor<T>,
    /// (bond IN, right legs...), upper trapezoidal per sector.
    pub r: SymmetricTensor<T>,
}

/// Sector-resolved thin QR (no truncation; bond dim = Σ min(rows_q, cols_q)).
pub fn qr_sym<T>(
    t: &SymmetricTensor<T>,
    left_labels: &[&str],
    right_labels: &[&str],
    new_bond_label: &str,
) -> Result<SymQr<T>, TnError>
where
    T: LinalgScalar,
{
    gate_fermionic(t.indices(), "qr_sym")?;
    let (left_axes, right_axes) = partition_axes(t.indices(), left_labels, right_labels)?;
    let sym = t.indices()[0].symmetry().clone();
    let sectors = assemble_sectors(t, &left_axes, &right_axes)?;

    let mut bond_charges: Vec<i64> = Vec::new();
    let mut q_blocks: BTreeMap<BlockKey, Tensor<T>> = BTreeMap::new();
    let mut r_blocks: BTreeMap<BlockKey, Tensor<T>> = BTreeMap::new();

    for (qc, sm) in &sectors {
        let f = tn_linalg::qr(&sm.matrix)?;
        let k = f.q.shape()[1];
        bond_charges.extend(std::iter::repeat_n(*qc, k));
        let mut row0 = 0usize;
        for (li, lk) in sm.left_subkeys.iter().enumerate() {
            let n_rows = sm.left_row_sizes[li];
            let shape: Vec<usize> = lk
                .iter()
                .zip(&left_axes)
                .map(|(&c, &ax)| t.indices()[ax].multiplicity(c) as usize)
                .chain([k])
                .collect();
            let mut qb = Tensor::<T>::zeros(&[n_rows, k]);
            for rr in 0..n_rows {
                for cc in 0..k {
                    qb.set(&[rr, cc], f.q.get(&[row0 + rr, cc]).expect("in bounds"))
                        .expect("in bounds");
                }
            }
            let mut key = lk.clone();
            key.push(*qc);
            q_blocks.insert(key, qb.reshape(&shape)?);
            row0 += n_rows;
        }
        let mut col0 = 0usize;
        for (ri, rk) in sm.right_subkeys.iter().enumerate() {
            let n_cols = sm.right_col_sizes[ri];
            let shape: Vec<usize> = [k]
                .into_iter()
                .chain(
                    rk.iter()
                        .zip(&right_axes)
                        .map(|(&c, &ax)| t.indices()[ax].multiplicity(c) as usize),
                )
                .collect();
            let mut rb = Tensor::<T>::zeros(&[k, n_cols]);
            for rr in 0..k {
                for cc in 0..n_cols {
                    rb.set(&[rr, cc], f.r.get(&[rr, col0 + cc]).expect("in bounds"))
                        .expect("in bounds");
                }
            }
            let mut key = vec![*qc];
            key.extend(rk.iter());
            r_blocks.insert(key, rb.reshape(&shape)?);
            col0 += n_cols;
        }
    }

    let bond_out =
        TensorIndex::from_charges(sym.clone(), &bond_charges, Flow::Out, new_bond_label)?;
    let bond_in = TensorIndex::from_charges(sym, &bond_charges, Flow::In, new_bond_label)?;
    let mut q_indices: Vec<TensorIndex> =
        left_axes.iter().map(|&i| t.indices()[i].clone()).collect();
    q_indices.push(bond_out);
    let mut r_indices = vec![bond_in];
    r_indices.extend(right_axes.iter().map(|&i| t.indices()[i].clone()));

    Ok(SymQr {
        q: SymmetricTensor::new(q_blocks, q_indices)?,
        r: SymmetricTensor::new(r_blocks, r_indices)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Flow, SymmetricTensor, Symmetry, TensorIndex};
    use tn_core::{Tensor, matmul};
    use tn_linalg::TruncationSpec;

    fn u1(charges: &[i64], flow: Flow, label: &str) -> TensorIndex {
        TensorIndex::from_charges(Symmetry::U1, charges, flow, label).unwrap()
    }

    fn sample() -> SymmetricTensor<f64> {
        SymmetricTensor::<f64>::rand_normal(
            vec![
                u1(&[0, 1], Flow::In, "a"),
                u1(&[0, 1, 1], Flow::In, "b"),
                u1(&[0, 1, 2, 2], Flow::Out, "c"),
            ],
            101,
        )
        .unwrap()
    }

    /// Matricize todense() over (left axes, right axes) as a dense matrix.
    fn matricized(t: &SymmetricTensor<f64>, left: &[usize], right: &[usize]) -> Tensor<f64> {
        let perm: Vec<usize> = left.iter().chain(right).copied().collect();
        let d = t.todense().permute(&perm).unwrap().contiguous();
        let rows: usize = left.iter().map(|&i| t.indices()[i].dim()).product();
        let cols: usize = right.iter().map(|&i| t.indices()[i].dim()).product();
        d.reshape(&[rows, cols]).unwrap()
    }

    #[test]
    fn spectrum_matches_dense_svd_of_matricized() {
        let t = sample();
        let r = svd_sym(&t, &["a", "b"], &["c"], "bond", &TruncationSpec::default()).unwrap();
        let dense = matricized(&t, &[0, 1], &[2]);
        let ds = tn_linalg::svd(&dense).unwrap();
        let want: Vec<f64> = ds.s.iter_logical().collect();
        assert_eq!(r.s_full.len(), want.len());
        for (g, e) in r.s_full.iter().zip(&want) {
            assert!((g - e).abs() < 1e-10, "sv dev {}", (g - e).abs());
        }
        assert_eq!(r.truncation_err, 0.0);
    }

    #[test]
    fn chi_truncation_dims_and_reconstruction() {
        let t = sample();
        let spec = TruncationSpec {
            max_singular_values: Some(3),
            ..Default::default()
        };
        let r = svd_sym(&t, &["a", "b"], &["c"], "bond", &spec).unwrap();
        assert_eq!(r.s.len(), 3);
        let bond = r.u.indices().last().unwrap();
        assert_eq!(bond.dim(), 3);
        assert_eq!(bond.label(), "bond");
        assert_eq!(bond.flow(), Flow::Out);
        assert_eq!(r.vh.indices()[0].flow(), Flow::In);
        assert_eq!(r.vh.indices()[0].charges(), bond.charges());

        // reconstruction == dense truncated reconstruction (same spectrum ⇒
        // same subspace at a non-degenerate cut)
        let dense = matricized(&t, &[0, 1], &[2]);
        let dr = tn_linalg::svd_truncated(&dense, &spec).unwrap();
        let mut dmat = Tensor::<f64>::zeros(&[3, 3]);
        for i in 0..3 {
            dmat.set(&[i, i], dr.s.get(&[i]).unwrap()).unwrap();
        }
        let dense_recon = matmul(&matmul(&dr.u, &dmat).unwrap(), &dr.vh).unwrap();

        let rows = dense.shape()[0];
        let cols = dense.shape()[1];
        let ud = r.u.todense().reshape(&[rows, 3]).unwrap();
        let vhd = r.vh.todense().reshape(&[3, cols]).unwrap();
        let mut smat = Tensor::<f64>::zeros(&[3, 3]);
        for (i, &v) in r.s.iter().enumerate() {
            smat.set(&[i, i], v).unwrap();
        }
        let ours = matmul(&matmul(&ud, &smat).unwrap(), &vhd).unwrap();
        assert!((&ours - &dense_recon).norm() < 1e-9);
        // reported error matches actual
        let rel = (&ours - &dense).norm() / dense.norm();
        assert!((rel - r.truncation_err).abs() < 1e-9);
    }

    #[test]
    fn label_partition_validation() {
        let t = sample();
        let spec = TruncationSpec::default();
        assert!(svd_sym(&t, &["a"], &["c"], "bond", &spec).is_err()); // b missing
        assert!(svd_sym(&t, &["a", "b"], &["b", "c"], "bond", &spec).is_err()); // overlap
        assert!(svd_sym(&t, &["a", "z"], &["c"], "bond", &spec).is_err()); // unknown
    }

    #[test]
    fn fermionic_is_gated() {
        let t = SymmetricTensor::<f64>::zeros(vec![
            TensorIndex::from_charges(Symmetry::FermionParity, &[0, 1], Flow::In, "a").unwrap(),
            TensorIndex::from_charges(Symmetry::FermionParity, &[0, 1], Flow::Out, "b").unwrap(),
        ])
        .unwrap();
        assert!(svd_sym(&t, &["a"], &["b"], "bond", &TruncationSpec::default()).is_err());
        assert!(qr_sym(&t, &["a"], &["b"], "bond").is_err());
    }

    #[test]
    fn qr_isometry_and_reconstruction() {
        let t = sample();
        let r = qr_sym(&t, &["a", "b"], &["c"], "bond").unwrap();
        let dense = matricized(&t, &[0, 1], &[2]);
        let (rows, cols) = (dense.shape()[0], dense.shape()[1]);
        let k = r.q.indices().last().unwrap().dim();
        let qd = r.q.todense().reshape(&[rows, k]).unwrap();
        let rd = r.r.todense().reshape(&[k, cols]).unwrap();
        // Q isometric on its populated columns: QᴴQ diagonal of 1s
        let qtq = matmul(&qd.t().contiguous(), &qd).unwrap();
        for i in 0..k {
            for j in 0..k {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((qtq.get(&[i, j]).unwrap() - want).abs() < 1e-10);
            }
        }
        // Q·R == matricized dense
        let recon = matmul(&qd, &rd).unwrap();
        assert!((&recon - &dense).norm() < 1e-10);
        // shared bond contractible by construction
        assert_eq!(
            r.q.indices().last().unwrap().charges(),
            r.r.indices()[0].charges()
        );
        assert_eq!(r.q.indices().last().unwrap().flow(), Flow::Out);
        assert_eq!(r.r.indices()[0].flow(), Flow::In);
    }
}
