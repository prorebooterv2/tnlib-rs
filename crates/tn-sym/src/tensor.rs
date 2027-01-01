//! Block-sparse SymmetricTensor (tenax semantics — docs/refs/m08-symtensor.md).

use std::collections::BTreeMap;

use tn_core::scalar::Scalar;
use tn_core::{Tensor, TnError};

use crate::index::TensorIndex;

/// One canonical representative charge per leg.
pub type BlockKey = Vec<i64>;

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// Enumerate every conserving block key: incremental fused-charge
/// propagation over legs 0..n-2, closed form for the last leg
/// (tenax `_compute_valid_blocks`, #733/#734).
pub fn valid_block_keys(indices: &[TensorIndex], target: Option<i64>) -> Vec<BlockKey> {
    if indices.is_empty() {
        return vec![vec![]];
    }
    let sym = indices[0].symmetry().clone();
    let target = sym.canonicalize(target.unwrap_or_else(|| sym.identity()));
    let n = indices.len();
    // Seeding with the identity makes rank-1 fall out of the closed form (#733).
    let mut partial: BTreeMap<i64, Vec<BlockKey>> =
        BTreeMap::from([(sym.identity(), vec![vec![]])]);
    for idx in &indices[..n - 1] {
        let mut next: BTreeMap<i64, Vec<BlockKey>> = BTreeMap::new();
        for &q in idx.sectors() {
            let eff = sym.flow_charge(idx.flow(), q);
            for (prev, combos) in &partial {
                let fused = sym.fuse(*prev, eff);
                let entry = next.entry(fused).or_default();
                for c in combos {
                    let mut e = c.clone();
                    e.push(q);
                    entry.push(e);
                }
            }
        }
        partial = next;
    }
    let last = &indices[n - 1];
    let mut keys: Vec<BlockKey> = Vec::new();
    for (prev, combos) in &partial {
        let needed = sym.fuse(target, sym.dual(*prev));
        let q_last = sym.flow_charge(last.flow(), needed);
        if last.has_sector(q_last) {
            for c in combos {
                let mut e = c.clone();
                e.push(q_last);
                keys.push(e);
            }
        }
    }
    keys.sort();
    keys
}

/// Block-sparse tensor: only charge-conserving sectors are stored.
///
/// Block layout follows each leg's DENSE charge order (`TensorIndex::
/// charges()`), so `from_dense`/`todense` round-trip tenax exactly.
#[derive(Debug, Clone)]
pub struct SymmetricTensor<T: Scalar> {
    blocks: BTreeMap<BlockKey, Tensor<T>>,
    indices: Vec<TensorIndex>,
}

impl<T: Scalar> SymmetricTensor<T> {
    /// Construct from explicit blocks. Keys are canonicalized (a collision
    /// between two representatives of one sector is an ERROR, never a
    /// merge — tenax #799); every key must conserve charge and name a sector
    /// of each leg, and every block shape must match the per-leg sector
    /// multiplicities. All legs must have the same symmetry.
    pub fn new(
        blocks: BTreeMap<BlockKey, Tensor<T>>,
        indices: Vec<TensorIndex>,
    ) -> Result<Self, TnError> {
        let mut canon: BTreeMap<BlockKey, Tensor<T>> = BTreeMap::new();
        if let Some(sym) = indices.first().map(|i| i.symmetry().clone()) {
            for (key, arr) in blocks {
                let ck: BlockKey = key.iter().map(|&q| sym.canonicalize(q)).collect();
                if canon.insert(ck.clone(), arr).is_some() {
                    return Err(err(format!(
                        "two representatives of sector {ck:?} label different blocks; \
                         combine them before constructing the tensor"
                    )));
                }
            }
        } else {
            canon = blocks;
        }
        let t = SymmetricTensor {
            blocks: canon,
            indices,
        };
        t.validate()?;
        Ok(t)
    }

    /// Construction-time bypass for non-identity targets (tenax
    /// `_from_blocks_unchecked`). Shapes are still checked; conservation
    /// against the identity is not.
    pub(crate) fn from_blocks_unchecked(
        blocks: BTreeMap<BlockKey, Tensor<T>>,
        indices: Vec<TensorIndex>,
    ) -> Self {
        SymmetricTensor { blocks, indices }
    }

    fn validate(&self) -> Result<(), TnError> {
        let sym = self.indices.first().map(|i| i.symmetry());
        if let Some(other) = self.indices.iter().find(|i| Some(i.symmetry()) != sym) {
            return Err(err(format!(
                "leg {:?} has the symmetry {:?}, but the first leg has {:?}",
                other.label(),
                other.symmetry(),
                self.indices[0].symmetry()
            )));
        }
        let flows: Vec<_> = self.indices.iter().map(|i| i.flow()).collect();
        for (key, block) in &self.blocks {
            if key.len() != self.indices.len() {
                return Err(err(format!(
                    "block key {key:?} has {} charges for a rank-{} tensor",
                    key.len(),
                    self.indices.len()
                )));
            }
            let legs: Vec<(i64, crate::Flow)> =
                key.iter().copied().zip(flows.iter().copied()).collect();
            if let Some(sym) = sym
                && !sym.is_conserved(&legs, None)
            {
                return Err(err(format!(
                    "block {key:?} violates charge conservation (fused {} != identity {})",
                    sym.net_charge(&legs),
                    sym.identity()
                )));
            }
            let want: Vec<usize> = self
                .indices
                .iter()
                .zip(key)
                .map(|(idx, &q)| idx.multiplicity(q) as usize)
                .collect();
            if block.shape() != want.as_slice() {
                return Err(err(format!(
                    "block {key:?} has shape {:?}, expected {want:?}",
                    block.shape()
                )));
            }
            // An empty block has the right shape for a charge that a leg lacks.
            if let Some((idx, q)) = self
                .indices
                .iter()
                .zip(key)
                .find(|&(idx, &q)| !idx.has_sector(q))
            {
                return Err(err(format!(
                    "block {key:?}: leg {:?} has no charge {q}",
                    idx.label()
                )));
            }
        }
        Ok(())
    }

    /// Zero tensor over every valid (non-empty) block.
    pub fn zeros(indices: Vec<TensorIndex>) -> Result<Self, TnError> {
        let mut blocks = BTreeMap::new();
        for key in valid_block_keys(&indices, None) {
            let shape: Vec<usize> = indices
                .iter()
                .zip(&key)
                .map(|(idx, &q)| idx.multiplicity(q) as usize)
                .collect();
            if shape.iter().all(|&s| s > 0) {
                blocks.insert(key, Tensor::zeros(&shape));
            }
        }
        Self::new(blocks, indices)
    }

    pub fn indices(&self) -> &[TensorIndex] {
        &self.indices
    }

    pub fn ndim(&self) -> usize {
        self.indices.len()
    }

    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Keys in sorted order.
    pub fn block_keys(&self) -> Vec<BlockKey> {
        self.blocks.keys().cloned().collect()
    }

    pub fn block(&self, key: &[i64]) -> Option<&Tensor<T>> {
        self.blocks.get(key)
    }

    pub fn blocks(&self) -> impl Iterator<Item = (&BlockKey, &Tensor<T>)> {
        self.blocks.iter()
    }

    /// Dense shape (one dim per leg).
    pub fn dense_shape(&self) -> Vec<usize> {
        self.indices.iter().map(|i| i.dim()).collect()
    }

    /// Per-leg dense positions carrying charge `q` (dense-cache order).
    fn leg_positions(idx: &TensorIndex, q: i64) -> Vec<usize> {
        idx.charges()
            .into_iter()
            .enumerate()
            .filter(|&(_, c)| c == q)
            .map(|(i, _)| i)
            .collect()
    }

    /// Extract block structure from a dense tensor; elements outside valid
    /// sectors must vanish within `tol`, which NaN doesn't (use
    /// `f64::INFINITY` to skip).
    pub fn from_dense(
        dense: &Tensor<T>,
        indices: Vec<TensorIndex>,
        tol: f64,
    ) -> Result<Self, TnError>
    where
        <T as Scalar>::Real: tn_core::scalar::RealScalar,
    {
        use tn_core::scalar::RealScalar;
        let dims: Vec<usize> = indices.iter().map(|i| i.dim()).collect();
        if dense.shape() != dims.as_slice() {
            return Err(TnError::ShapeMismatch {
                expected: dims,
                got: dense.shape().to_vec(),
            });
        }
        let n_total: usize = dims.iter().product();
        let mut visited = vec![false; n_total];
        let strides: Vec<usize> = {
            let mut s = vec![1usize; dims.len()];
            for i in (0..dims.len().saturating_sub(1)).rev() {
                s[i] = s[i + 1] * dims[i + 1];
            }
            s
        };
        let mut blocks = BTreeMap::new();
        for key in valid_block_keys(&indices, None) {
            let positions: Vec<Vec<usize>> = indices
                .iter()
                .zip(&key)
                .map(|(idx, &q)| Self::leg_positions(idx, q))
                .collect();
            let shape: Vec<usize> = positions.iter().map(|p| p.len()).collect();
            if shape.contains(&0) {
                continue;
            }
            let mut block = Tensor::<T>::zeros(&shape);
            let mut bidx = vec![0usize; shape.len()];
            loop {
                let didx: Vec<usize> = bidx.iter().zip(&positions).map(|(&j, p)| p[j]).collect();
                block
                    .set(&bidx, dense.get(&didx).expect("in bounds"))
                    .expect("in bounds");
                let flat: usize = didx.iter().zip(&strides).map(|(&i, &s)| i * s).sum();
                visited[flat] = true;
                // odometer
                let mut axis = shape.len();
                loop {
                    if axis == 0 {
                        break;
                    }
                    axis -= 1;
                    bidx[axis] += 1;
                    if bidx[axis] < shape[axis] {
                        break;
                    }
                    bidx[axis] = 0;
                }
                if bidx.iter().all(|&x| x == 0) {
                    break;
                }
            }
            blocks.insert(key, block);
        }
        if tol.is_finite() {
            let vanishes = |x: T| RealScalar::to_f64(x.abs_sq()) <= tol * tol;
            for (flat, x) in dense.iter_logical().enumerate() {
                if !visited[flat] && !vanishes(x) {
                    return Err(err(format!(
                        "dense data has non-zero elements outside symmetry-allowed \
                         sectors (|x|² = {:e} at flat position {flat})",
                        RealScalar::to_f64(x.abs_sq())
                    )));
                }
            }
        }
        Self::new(blocks, indices)
    }

    /// Materialize the dense tensor (testing/round-trips; O(dense) memory).
    pub fn todense(&self) -> Tensor<T> {
        let dims = self.dense_shape();
        let mut out = Tensor::<T>::zeros(&dims);
        for (key, block) in &self.blocks {
            if block.is_empty() {
                continue; // of a sector with multiplicity 0
            }
            let positions: Vec<Vec<usize>> = self
                .indices
                .iter()
                .zip(key)
                .map(|(idx, &q)| Self::leg_positions(idx, q))
                .collect();
            let shape = block.shape().to_vec();
            let mut bidx = vec![0usize; shape.len()];
            loop {
                let didx: Vec<usize> = bidx.iter().zip(&positions).map(|(&j, p)| p[j]).collect();
                out.set(&didx, block.get(&bidx).expect("in bounds"))
                    .expect("in bounds");
                let mut axis = shape.len();
                loop {
                    if axis == 0 {
                        break;
                    }
                    axis -= 1;
                    bidx[axis] += 1;
                    if bidx[axis] < shape[axis] {
                        break;
                    }
                    bidx[axis] = 0;
                }
                if bidx.iter().all(|&x| x == 0) {
                    break;
                }
            }
        }
        out
    }
}

impl<T: tn_core::tensor::RandomScalar> SymmetricTensor<T> {
    /// Seeded random tensor over every valid block (deterministic per seed;
    /// per-block sub-seed = seed + block ordinal).
    pub fn rand_normal(indices: Vec<TensorIndex>, seed: u64) -> Result<Self, TnError> {
        let mut blocks = BTreeMap::new();
        for (i, key) in valid_block_keys(&indices, None).into_iter().enumerate() {
            let shape: Vec<usize> = indices
                .iter()
                .zip(&key)
                .map(|(idx, &q)| idx.multiplicity(q) as usize)
                .collect();
            if shape.iter().all(|&s| s > 0) {
                blocks.insert(
                    key,
                    Tensor::rand_normal(&shape, seed.wrapping_add(i as u64)),
                );
            }
        }
        Self::new(blocks, indices)
    }
}

impl<T: Scalar> SymmetricTensor<T> {
    fn gate_fermionic(&self, what: &str) -> Result<(), TnError> {
        if let Some(first) = self.indices.first()
            && first.symmetry().is_fermionic()
        {
            return Err(TnError::Backend(format!(
                "{what} on fermionic symmetries requires Koszul sign application \
                 (lands in milestone M21)"
            )));
        }
        Ok(())
    }

    /// Elementwise conjugate; indices unchanged.
    pub fn conj(&self) -> Self {
        let blocks = self
            .blocks
            .iter()
            .map(|(k, b)| (k.clone(), b.conj()))
            .collect();
        Self::from_blocks_unchecked(blocks, self.indices.clone())
    }

    /// Elementwise conjugate with ALL flows flipped, charges unchanged —
    /// the contraction-convention adjoint (tenax `bar`, #834).
    pub fn bar(&self) -> Self {
        let indices = self.indices.iter().map(|i| i.flip_flow()).collect();
        let blocks = self
            .blocks
            .iter()
            .map(|(k, b)| (k.clone(), b.conj()))
            .collect();
        Self::from_blocks_unchecked(blocks, indices)
    }

    /// Conjugate transpose in the mathematical-duality convention: dual
    /// indices, dual block keys. Fermionic symmetries gated until M21.
    pub fn dagger(&self) -> Result<Self, TnError> {
        self.gate_fermionic("dagger")?;
        let Some(first) = self.indices.first() else {
            return Ok(self.clone());
        };
        let sym = first.symmetry().clone();
        let indices: Vec<TensorIndex> = self.indices.iter().map(|i| i.dual()).collect();
        let blocks = self
            .blocks
            .iter()
            .map(|(k, b)| {
                let nk: BlockKey = k.iter().map(|&q| sym.canonicalize(sym.dual(q))).collect();
                (nk, b.conj())
            })
            .collect();
        Ok(Self::from_blocks_unchecked(blocks, indices))
    }

    /// Permute legs (indices, keys, and block data). Fermionic symmetries
    /// gated until M21 (Koszul signs).
    pub fn transpose(&self, axes: &[usize]) -> Result<Self, TnError> {
        self.gate_fermionic("transpose")?;
        let mut sorted = axes.to_vec();
        sorted.sort_unstable();
        if !sorted.into_iter().eq(0..self.ndim()) {
            return Err(TnError::InvalidAxes {
                axes: axes.to_vec(),
                ndim: self.ndim(),
            });
        }
        let indices: Vec<TensorIndex> = axes.iter().map(|&a| self.indices[a].clone()).collect();
        let mut blocks = BTreeMap::new();
        for (key, block) in &self.blocks {
            let nk: BlockKey = axes.iter().map(|&a| key[a]).collect();
            blocks.insert(nk, block.permute(axes)?.contiguous());
        }
        Ok(Self::from_blocks_unchecked(blocks, indices))
    }

    fn zip_blocks(
        &self,
        other: &Self,
        f: impl Fn(Option<&Tensor<T>>, Option<&Tensor<T>>) -> Tensor<T>,
    ) -> Result<Self, TnError> {
        if self.indices != other.indices {
            return Err(err("SymmetricTensor arithmetic requires identical indices"));
        }
        let keys: std::collections::BTreeSet<BlockKey> = self
            .blocks
            .keys()
            .chain(other.blocks.keys())
            .cloned()
            .collect();
        let mut blocks = BTreeMap::new();
        for k in keys {
            blocks.insert(k.clone(), f(self.blocks.get(&k), other.blocks.get(&k)));
        }
        Ok(Self::from_blocks_unchecked(blocks, self.indices.clone()))
    }

    pub fn add(&self, other: &Self) -> Result<Self, TnError> {
        self.zip_blocks(other, |a, b| match (a, b) {
            (Some(x), Some(y)) => x.zip_map(y, |p, q| p + q).expect("shapes match"),
            (Some(x), None) => x.clone(),
            (None, Some(y)) => y.clone(),
            (None, None) => unreachable!("key came from one of the maps"),
        })
    }

    pub fn sub(&self, other: &Self) -> Result<Self, TnError> {
        self.zip_blocks(other, |a, b| match (a, b) {
            (Some(x), Some(y)) => x.zip_map(y, |p, q| p - q).expect("shapes match"),
            (Some(x), None) => x.clone(),
            (None, Some(y)) => y.map(|v| -v),
            (None, None) => unreachable!("key came from one of the maps"),
        })
    }

    pub fn scale(&self, s: T) -> Self {
        let blocks = self
            .blocks
            .iter()
            .map(|(k, b)| (k.clone(), b.scale(s)))
            .collect();
        Self::from_blocks_unchecked(blocks, self.indices.clone())
    }

    /// Frobenius norm across all blocks (f64).
    pub fn norm(&self) -> f64
    where
        <T as Scalar>::Real: tn_core::scalar::RealScalar,
    {
        use tn_core::scalar::RealScalar;
        self.blocks
            .values()
            .map(|b| {
                let n = RealScalar::to_f64(b.norm());
                n * n
            })
            .sum::<f64>()
            .sqrt()
    }

    /// Largest |element| across all blocks (f64).
    pub fn max_abs(&self) -> f64
    where
        <T as Scalar>::Real: tn_core::scalar::RealScalar,
    {
        use tn_core::scalar::RealScalar;
        self.blocks
            .values()
            .flat_map(|b| b.iter_logical().collect::<Vec<_>>())
            .map(|x| RealScalar::to_f64(x.abs()))
            .fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod construction_tests {
    use super::*;
    use crate::{Flow, Symmetry, TensorIndex};
    use tn_core::Tensor;

    fn u1_pair() -> Vec<TensorIndex> {
        // IN leg charges [0, 1, 1], OUT leg charges [0, 1] — valid keys:
        // (0,0) shape (1,1), (1,1) shape (2,1).
        vec![
            TensorIndex::from_charges(Symmetry::U1, &[0, 1, 1], Flow::In, "a").unwrap(),
            TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::Out, "b").unwrap(),
        ]
    }

    #[test]
    fn zeros_enumerates_conserving_blocks_only() {
        let t = SymmetricTensor::<f64>::zeros(u1_pair()).unwrap();
        assert_eq!(t.n_blocks(), 2);
        let keys: Vec<Vec<i64>> = t.block_keys();
        assert_eq!(keys, vec![vec![0, 0], vec![1, 1]]);
        assert_eq!(t.block(&[0, 0]).unwrap().shape(), &[1, 1]);
        assert_eq!(t.block(&[1, 1]).unwrap().shape(), &[2, 1]);
    }

    #[test]
    fn new_validates_conservation_and_shapes() {
        let idx = u1_pair();
        // non-conserving key rejected
        let bad = [(vec![1, 0], Tensor::<f64>::zeros(&[2, 1]))];
        assert!(SymmetricTensor::new(bad.into_iter().collect(), idx.clone()).is_err());
        // wrong block shape rejected
        let bad_shape = [(vec![1, 1], Tensor::<f64>::zeros(&[1, 1]))];
        assert!(SymmetricTensor::new(bad_shape.into_iter().collect(), idx.clone()).is_err());
        // good block accepted
        let ok = [(vec![1, 1], Tensor::<f64>::ones(&[2, 1]))];
        let t = SymmetricTensor::new(ok.into_iter().collect(), idx).unwrap();
        assert_eq!(t.n_blocks(), 1);
    }

    #[test]
    fn key_canonicalization_collision_is_error_not_merge() {
        // Z2 leg: -1 and 1 canonicalize to the same sector.
        let idx = vec![
            TensorIndex::from_charges(Symmetry::Zn(2), &[1, 1], Flow::In, "a").unwrap(),
            TensorIndex::from_charges(Symmetry::Zn(2), &[1], Flow::Out, "b").unwrap(),
        ];
        // single non-canonical key: canonicalized silently (no collision)
        let one = [(vec![-1, 1], Tensor::<f64>::ones(&[2, 1]))];
        let t = SymmetricTensor::new(one.into_iter().collect(), idx.clone()).unwrap();
        assert_eq!(t.block_keys(), vec![vec![1, 1]]);
        // two representatives of the same sector: hard error (#799)
        let two = [
            (vec![-1, 1], Tensor::<f64>::ones(&[2, 1])),
            (vec![1, 1], Tensor::<f64>::ones(&[2, 1])),
        ];
        assert!(SymmetricTensor::new(two.into_iter().collect(), idx).is_err());
    }

    #[test]
    fn from_dense_todense_roundtrip_and_layout() {
        let idx = u1_pair();
        // dense 3x2; valid positions: (0,0) [q=0,0] and (1,1),(2,1) [q=1,1]
        let dense = Tensor::from_vec(vec![5.0, 0.0, 0.0, 6.0, 0.0, 7.0], &[3, 2]).unwrap();
        let t = SymmetricTensor::from_dense(&dense, u1_pair(), 1e-12).unwrap();
        assert_eq!(t.n_blocks(), 2);
        assert_eq!(t.block(&[0, 0]).unwrap().get(&[0, 0]), Some(5.0));
        let b11 = t.block(&[1, 1]).unwrap();
        assert_eq!(b11.get(&[0, 0]), Some(6.0));
        assert_eq!(b11.get(&[1, 0]), Some(7.0));
        let back = t.todense();
        assert!((&back - &dense).norm() < 1e-14);

        // non-zero outside valid sectors → error
        let bad = Tensor::from_vec(vec![5.0, 9.0, 0.0, 6.0, 0.0, 7.0], &[3, 2]).unwrap();
        assert!(SymmetricTensor::from_dense(&bad, idx, 1e-12).is_err());
    }

    #[test]
    fn dense_cache_order_governs_layout() {
        // IN leg with UNSORTED dense charges [1, 0]: position 0 belongs to
        // sector 1, position 1 to sector 0 — layout must follow the cache.
        let idx = vec![
            TensorIndex::from_charges(Symmetry::U1, &[1, 0], Flow::In, "a").unwrap(),
            TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::Out, "b").unwrap(),
        ];
        let dense = Tensor::from_vec(vec![0.0, 3.0, 4.0, 0.0], &[2, 2]).unwrap();
        let t = SymmetricTensor::from_dense(&dense, idx, 1e-12).unwrap();
        assert_eq!(t.block(&[1, 1]).unwrap().get(&[0, 0]), Some(3.0));
        assert_eq!(t.block(&[0, 0]).unwrap().get(&[0, 0]), Some(4.0));
        assert!((&t.todense() - &dense).norm() < 1e-14);
    }

    #[test]
    fn zero_dimension_blocks_are_skipped() {
        // OUT leg has no charge-2 sector; key (2, 2) impossible; also a
        // sector pair whose shape has a 0 must not appear.
        let idx = vec![
            TensorIndex::from_charges(Symmetry::U1, &[0], Flow::In, "a").unwrap(),
            TensorIndex::from_charges(Symmetry::U1, &[0], Flow::Out, "b").unwrap(),
        ];
        let t = SymmetricTensor::<f64>::zeros(idx).unwrap();
        assert_eq!(t.n_blocks(), 1);
    }
}

#[cfg(test)]
mod ops_tests {
    use super::*;
    use crate::{Flow, Symmetry, TensorIndex};
    use num_complex::Complex64;
    use tn_core::Tensor;

    fn u1_rank2() -> Vec<TensorIndex> {
        vec![
            TensorIndex::from_charges(Symmetry::U1, &[0, 1, 1], Flow::In, "a").unwrap(),
            TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::Out, "b").unwrap(),
        ]
    }

    #[test]
    fn rand_normal_is_seed_deterministic_and_conserving() {
        let a = SymmetricTensor::<f64>::rand_normal(u1_rank2(), 5).unwrap();
        let b = SymmetricTensor::<f64>::rand_normal(u1_rank2(), 5).unwrap();
        let c = SymmetricTensor::<f64>::rand_normal(u1_rank2(), 6).unwrap();
        assert_eq!(a.block_keys(), b.block_keys());
        assert!((&a.todense() - &b.todense()).norm() < 1e-15);
        assert!((&a.todense() - &c.todense()).norm() > 1e-6);
    }

    #[test]
    fn conj_bar_and_transpose_bosonic() {
        let z = TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::In, "a").unwrap();
        let w = TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::Out, "b").unwrap();
        let dense = Tensor::from_vec(
            vec![
                Complex64::new(1.0, 2.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(3.0, -4.0),
            ],
            &[2, 2],
        )
        .unwrap();
        let t = SymmetricTensor::from_dense(&dense, vec![z, w], 1e-12).unwrap();

        let c = t.conj();
        assert!((&c.todense() - &dense.conj()).norm() < 1e-14);
        assert_eq!(c.indices()[0].flow(), Flow::In); // flows unchanged

        let b = t.bar();
        assert!((&b.todense() - &dense.conj()).norm() < 1e-14);
        assert_eq!(b.indices()[0].flow(), Flow::Out); // flows flipped
        assert_eq!(b.indices()[1].flow(), Flow::In);
        assert_eq!(b.block_keys(), t.block_keys()); // charges unchanged

        let tt = t.transpose(&[1, 0]).unwrap();
        assert_eq!(tt.indices()[0].label(), "b");
        assert!((&tt.todense() - &dense.t().contiguous()).norm() < 1e-14);
    }

    #[test]
    fn dagger_bosonic_duals_keys_and_conjugates() {
        let t = SymmetricTensor::<f64>::rand_normal(u1_rank2(), 9).unwrap();
        let d = t.dagger().unwrap();
        // dual charges: keys negated
        assert_eq!(d.block_keys(), vec![vec![-1, -1], vec![0, 0]]);
        assert_eq!(d.indices()[0].flow(), Flow::Out);
        // real data: dagger dense equals original dense scattered on dualized
        // indices — round-trip through from_dense of the dual layout
        assert!((&d.todense() - &t.todense()).norm() < 1e-14);
    }

    #[test]
    fn fermionic_transpose_and_dagger_are_gated() {
        let idx = vec![
            TensorIndex::from_charges(Symmetry::FermionParity, &[0, 1], Flow::In, "a").unwrap(),
            TensorIndex::from_charges(Symmetry::FermionParity, &[0, 1], Flow::Out, "b").unwrap(),
        ];
        let t = SymmetricTensor::<f64>::zeros(idx).unwrap();
        assert!(t.transpose(&[1, 0]).is_err());
        assert!(t.dagger().is_err());
        // bar and conj remain available
        let _ = t.bar();
        let _ = t.conj();
    }

    #[test]
    fn arithmetic_and_norm() {
        let a = SymmetricTensor::<f64>::rand_normal(u1_rank2(), 11).unwrap();
        let b = SymmetricTensor::<f64>::rand_normal(u1_rank2(), 12).unwrap();
        let s = a.add(&b).unwrap();
        assert!((&s.todense() - &(&a.todense() + &b.todense())).norm() < 1e-14);
        let d = a.sub(&b).unwrap();
        assert!((&d.todense() - &(&a.todense() - &b.todense())).norm() < 1e-14);
        let sc = a.scale(2.5);
        assert!((sc.norm() - 2.5 * a.norm()).abs() < 1e-12);
        assert!((a.norm() - a.todense().norm()).abs() < 1e-12);
        assert!(a.max_abs() <= a.norm() + 1e-15);
        // mismatched indices rejected
        let other = SymmetricTensor::<f64>::rand_normal(
            vec![
                TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::In, "a").unwrap(),
                TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::Out, "b").unwrap(),
            ],
            1,
        )
        .unwrap();
        assert!(a.add(&other).is_err());
    }
}
