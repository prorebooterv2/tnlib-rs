//! TensorIndex: quantum-number metadata for one tensor leg (tenax
//! semantics — docs/refs/m07-index.md, invariants #733/#734/#834).

use std::sync::Arc;

use tn_core::TnError;

use crate::symmetry::{Flow, Symmetry};

/// Records the parents of a fused leg so `split_index` (M8) can reverse the
/// fusion, with the flow the leg had at fusion time.
#[derive(Debug, Clone, PartialEq)]
pub struct FuseInfo {
    pub parents: Vec<TensorIndex>,
    pub fused_flow: Option<Flow>,
}

/// Quantum-number metadata for one leg of a symmetric tensor.
///
/// Invariant (tenax #734, enforced by every constructor): `sectors` is
/// sorted, unique, and canonical under the symmetry; binary-search
/// accessors depend on it. Equality mirrors tenax: dense `charges()`
/// order participates, so two indices with equal sectors but different
/// `from_charges` ordering are NOT equal.
#[derive(Debug, Clone)]
pub struct TensorIndex {
    symmetry: Symmetry,
    sectors: Vec<i64>,
    multiplicities: Vec<u32>,
    flow: Flow,
    label: String,
    fuse_info: Option<Arc<FuseInfo>>,
    /// Dense charge order from `from_charges` (None → sorted repeat).
    charges_cache: Option<Vec<i64>>,
}

impl TensorIndex {
    /// Construct from a sector table. Repairs non-canonical input:
    /// canonicalizes representatives, merges duplicate sectors
    /// (scatter-adding multiplicities), and sorts.
    pub fn new(
        symmetry: Symmetry,
        sectors: Vec<i64>,
        multiplicities: Vec<u32>,
        flow: Flow,
        label: &str,
    ) -> Result<Self, TnError> {
        if sectors.len() != multiplicities.len() {
            return Err(TnError::LengthMismatch {
                expected: sectors.len(),
                got: multiplicities.len(),
            });
        }
        let mut merged: std::collections::BTreeMap<i64, u32> = std::collections::BTreeMap::new();
        for (q, m) in sectors.iter().zip(&multiplicities) {
            let q = symmetry.canonicalize(*q);
            let sum = merged.entry(q).or_insert(0);
            *sum = sum.checked_add(*m).ok_or_else(|| {
                TnError::Parse(format!("the multiplicity of charge {q} is too large"))
            })?;
        }
        Ok(TensorIndex {
            symmetry,
            sectors: merged.keys().copied().collect(),
            multiplicities: merged.values().copied().collect(),
            flow,
            label: label.to_string(),
            fuse_info: None,
            charges_cache: None,
        })
    }

    /// Construct from a dense per-basis-state charge array; the (canonical)
    /// dense ordering is preserved for from_dense/todense compatibility.
    pub fn from_charges(
        symmetry: Symmetry,
        charges: &[i64],
        flow: Flow,
        label: &str,
    ) -> Result<Self, TnError> {
        let canon: Vec<i64> = charges.iter().map(|&q| symmetry.canonicalize(q)).collect();
        let mut idx = Self::new(symmetry, canon.clone(), vec![1; canon.len()], flow, label)?;
        idx.charges_cache = Some(canon);
        Ok(idx)
    }

    /// Crate-internal: `from_charges` plus fusion provenance (used by
    /// `fuse_indices`, which must attach `FuseInfo` for later splitting).
    pub(crate) fn from_charges_with_fuse(
        symmetry: Symmetry,
        charges: &[i64],
        flow: Flow,
        label: &str,
        info: Arc<FuseInfo>,
    ) -> Result<Self, TnError> {
        let mut idx = Self::from_charges(symmetry, charges, flow, label)?;
        idx.fuse_info = Some(info);
        Ok(idx)
    }

    pub fn symmetry(&self) -> &Symmetry {
        &self.symmetry
    }

    pub fn sectors(&self) -> &[i64] {
        &self.sectors
    }

    pub fn multiplicities(&self) -> &[u32] {
        &self.multiplicities
    }

    pub fn flow(&self) -> Flow {
        self.flow
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn fuse_info(&self) -> Option<&Arc<FuseInfo>> {
        self.fuse_info.as_ref()
    }

    /// Bond dimension (number of basis states).
    pub fn dim(&self) -> usize {
        self.multiplicities.iter().map(|&m| m as usize).sum()
    }

    pub fn n_sectors(&self) -> usize {
        self.sectors.len()
    }

    /// Dense charges: original order when built by `from_charges`, else the
    /// sorted repeat of sectors.
    pub fn charges(&self) -> Vec<i64> {
        match &self.charges_cache {
            Some(c) => c.clone(),
            None => self
                .sectors
                .iter()
                .zip(&self.multiplicities)
                .flat_map(|(&q, &m)| std::iter::repeat_n(q, m as usize))
                .collect(),
        }
    }

    pub fn multiplicity(&self, charge: i64) -> u32 {
        match self.sectors.binary_search(&charge) {
            Ok(i) => self.multiplicities[i],
            Err(_) => 0,
        }
    }

    pub fn has_sector(&self, charge: i64) -> bool {
        self.sectors.binary_search(&charge).is_ok()
    }

    /// Start offset of a sector in the SORTED dense representation.
    pub fn sector_offset(&self, charge: i64) -> Result<usize, TnError> {
        match self.sectors.binary_search(&charge) {
            Ok(i) => Ok(self.multiplicities[..i].iter().map(|&m| m as usize).sum()),
            Err(_) => Err(TnError::Parse(format!(
                "charge {charge} not in sectors {:?}",
                self.sectors
            ))),
        }
    }

    /// Mathematical dual: flow flipped AND charges dualized. Drops
    /// fuse_info (matches tenax). NOT the contraction pairing — see
    /// `flip_flow` and #834.
    pub fn dual(&self) -> Self {
        let mut d = Self::new(
            self.symmetry.clone(),
            self.sectors
                .iter()
                .map(|&q| self.symmetry.dual(q))
                .collect(),
            self.multiplicities.clone(),
            self.flow.flip(),
            &self.label,
        )
        .expect("lengths preserved");
        if let Some(c) = &self.charges_cache {
            d.charges_cache = Some(
                c.iter()
                    .map(|&q| self.symmetry.canonicalize(self.symmetry.dual(q)))
                    .collect(),
            );
        }
        d
    }

    /// Contraction-convention flip: flow flipped, charges IDENTICAL.
    /// Two legs are contractible iff opposite flows + equal charges (#834).
    /// Keeps fuse_info and the dense cache.
    pub fn flip_flow(&self) -> Self {
        let mut f = self.clone();
        f.flow = self.flow.flip();
        f
    }

    pub fn relabel(&self, new_label: &str) -> Self {
        let mut r = self.clone();
        r.label = new_label.to_string();
        r
    }

    /// Strict mathematical duality (dense-order comparison). WARNING (#834):
    /// this is NOT the contractibility predicate; use flow/charge equality.
    pub fn is_dual_of(&self, other: &TensorIndex) -> bool {
        std::mem::discriminant(&self.symmetry) == std::mem::discriminant(&other.symmetry)
            && self.flow != other.flow
            && self.dim() == other.dim()
            && self.charges()
                == other
                    .charges()
                    .iter()
                    .map(|&q| self.symmetry.dual(q))
                    .collect::<Vec<_>>()
    }

    /// Loose connectability: same symmetry type, same dim, opposite flow.
    pub fn compatible_with(&self, other: &TensorIndex) -> bool {
        std::mem::discriminant(&self.symmetry) == std::mem::discriminant(&other.symmetry)
            && self.dim() == other.dim()
            && self.flow != other.flow
    }
}

impl PartialEq for TensorIndex {
    /// Mirrors tenax `__eq__`: symmetry, DENSE charges (cache-sensitive),
    /// flow, and label all participate; fuse_info does not.
    fn eq(&self, other: &Self) -> bool {
        self.symmetry == other.symmetry
            && self.flow == other.flow
            && self.label == other.label
            && self.charges() == other.charges()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symmetry::{Flow, Symmetry};

    fn u1_from(charges: &[i64], flow: Flow) -> TensorIndex {
        TensorIndex::from_charges(Symmetry::U1, charges, flow, "x").unwrap()
    }

    #[test]
    fn from_charges_derives_sorted_sectors_and_preserves_dense_order() {
        let idx = u1_from(&[1, -1, 0, 1, -1, 1], Flow::In);
        assert_eq!(idx.sectors(), &[-1, 0, 1]);
        assert_eq!(idx.multiplicities(), &[2, 1, 3]);
        assert_eq!(idx.dim(), 6);
        assert_eq!(idx.n_sectors(), 3);
        // dense order preserved (from_charges cache)
        assert_eq!(idx.charges(), vec![1, -1, 0, 1, -1, 1]);
    }

    #[test]
    fn construction_repair_734_canonicalizes_merges_sorts() {
        // Z2: -1 and 1 are the same sector; direct construction must merge.
        let idx = TensorIndex::new(
            Symmetry::Zn(2),
            vec![-1, 1, 0],
            vec![2, 3, 4],
            Flow::In,
            "z",
        )
        .unwrap();
        assert_eq!(idx.sectors(), &[0, 1]);
        assert_eq!(idx.multiplicities(), &[4, 5]); // 2 + 3 merged into sector 1
        assert_eq!(idx.dim(), 9);
        // no cache: charges() falls back to sorted repeat
        assert_eq!(idx.charges(), vec![0, 0, 0, 0, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn sector_lookup_accessors() {
        let idx = u1_from(&[2, 0, 0, 2, 5], Flow::In);
        assert_eq!(idx.multiplicity(0), 2);
        assert_eq!(idx.multiplicity(2), 2);
        assert_eq!(idx.multiplicity(7), 0);
        assert!(idx.has_sector(5));
        assert!(!idx.has_sector(1));
        // offsets are in the SORTED representation
        assert_eq!(idx.sector_offset(0).unwrap(), 0);
        assert_eq!(idx.sector_offset(2).unwrap(), 2);
        assert_eq!(idx.sector_offset(5).unwrap(), 4);
        assert!(idx.sector_offset(9).is_err());
    }

    #[test]
    fn dual_negates_and_resorts_flip_flow_keeps_charges() {
        let idx = u1_from(&[-1, 0, 2], Flow::In);
        let d = idx.dual();
        assert_eq!(d.flow(), Flow::Out);
        assert_eq!(d.sectors(), &[-2, 0, 1]);
        assert_eq!(d.charges(), vec![1, 0, -2]); // dense order dualized

        let f = idx.flip_flow();
        assert_eq!(f.flow(), Flow::Out);
        assert_eq!(f.sectors(), idx.sectors()); // charges IDENTICAL (#834 convention)
        assert_eq!(f.charges(), idx.charges());

        // dual ∘ dual round-trips sectors and flow
        let dd = d.dual();
        assert_eq!(dd.sectors(), idx.sectors());
        assert_eq!(dd.flow(), Flow::In);
    }

    #[test]
    fn is_dual_of_vs_compatible_with() {
        let a = u1_from(&[-1, 0, 1], Flow::In);
        assert!(a.is_dual_of(&a.dual()));
        assert!(!a.is_dual_of(&a)); // same flow
        assert!(!a.is_dual_of(&a.flip_flow())); // charges equal, not dual (asymmetric set)
        // symmetric charge set: flip_flow IS also a dual — the #834 ambiguity
        let sym = u1_from(&[-1, 0, 1], Flow::In);
        let _ = sym; // (kept for narrative; equality of sets makes both true)

        assert!(a.compatible_with(&a.flip_flow()));
        assert!(a.compatible_with(&a.dual()));
        let b = u1_from(&[0, 0], Flow::Out);
        assert!(!a.compatible_with(&b)); // dim mismatch
        let z = TensorIndex::from_charges(Symmetry::Zn(2), &[0, 1, 1], Flow::Out, "x").unwrap();
        assert!(!a.compatible_with(&z)); // different symmetry
    }

    #[test]
    fn eq_is_dense_order_sensitive_and_relabel_works() {
        let a = u1_from(&[1, 0], Flow::In);
        let b = u1_from(&[0, 1], Flow::In);
        assert_ne!(a, b); // same sectors, different dense order (tenax __eq__)
        let c = u1_from(&[1, 0], Flow::In);
        assert_eq!(a, c);
        assert_ne!(a, a.relabel("y"));
        assert_eq!(a.relabel("y").label(), "y");
        assert_ne!(a, a.flip_flow());
    }

    #[test]
    fn asymmetric_dual_of_flip_flow_differs() {
        // charge set {0, 2} is NOT symmetric: dual is {-2, 0} ≠ {0, 2},
        // so is_dual_of(flip_flow) is false while contraction (equality
        // pairing) would accept it — the #834 distinction, concretely.
        let a = u1_from(&[0, 2], Flow::In);
        assert!(!a.is_dual_of(&a.flip_flow()));
        assert!(a.is_dual_of(&a.dual()));
    }

    #[test]
    fn construction_errors() {
        assert!(TensorIndex::new(Symmetry::U1, vec![0, 1], vec![1], Flow::In, "x").is_err());
    }
}
