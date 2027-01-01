//! KrylovVector for SymmetricTensor: the same iterative solvers drive dense
//! and block-sparse vectors (tenax BlockArray pattern, natively).

use tn_linalg::{KrylovVector, LinalgScalar};

use crate::tensor::SymmetricTensor;

impl<T: LinalgScalar> KrylovVector<T> for SymmetricTensor<T> {
    fn dot(&self, other: &Self) -> T {
        let mut acc = T::zero();
        for (k, a) in self.blocks() {
            if let Some(b) = other.block(k) {
                acc = a
                    .iter_logical()
                    .zip(b.iter_logical())
                    .fold(acc, |s, (x, y)| s + x.conj() * y);
            }
        }
        acc
    }
    fn norm(&self) -> f64 {
        SymmetricTensor::norm(self)
    }
    fn scale(&self, s: T) -> Self {
        SymmetricTensor::scale(self, s)
    }
    fn axpy(&self, alpha: T, other: &Self) -> Self {
        // self + alpha·other over the union of block keys.
        self.add(&other.scale(alpha))
            .expect("Krylov vectors share one index structure")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Flow, SymmetricTensor, Symmetry, TensorIndex, contract};
    use tn_linalg::{LinearOp, lanczos_ground};

    /// Hermitian operator on symmetric vectors: v ↦ contract(M, v) with a
    /// symmetric "matrix" M whose row leg matches v's leg.
    struct SymOp {
        m: SymmetricTensor<f64>,
    }
    impl LinearOp<f64> for SymOp {
        type V = SymmetricTensor<f64>;
        fn matvec(&self, v: &SymmetricTensor<f64>) -> SymmetricTensor<f64> {
            // M legs: ("row" IN, "col" OUT); v leg: "col" IN (flip of M's col).
            let out = contract(&self.m, v, None).unwrap();
            // result leg = "row" IN; relabel to "col" and flip to keep the
            // same vector space as v.
            SymmetricTensor::new(
                out.blocks().map(|(k, b)| (k.clone(), b.clone())).collect(),
                vec![out.indices()[0].relabel("col")],
            )
            .unwrap()
        }
    }

    #[test]
    fn lanczos_ground_on_symmetric_vectors_matches_dense_eigh() {
        // Build a block-diagonal symmetric matrix as a SymmetricTensor:
        // legs ("row" IN charges c, "col" OUT charges c) → blocks (q, q).
        let charges = [0i64, 0, 1, 1, 1, 2];
        let row = TensorIndex::from_charges(Symmetry::U1, &charges, Flow::In, "row").unwrap();
        let col = TensorIndex::from_charges(Symmetry::U1, &charges, Flow::Out, "col").unwrap();
        // random symmetric dense restricted to valid blocks
        let g = tn_core::Tensor::<f64>::rand_normal(&[6, 6], 77);
        let sym_dense = (&g + &g.t().contiguous()).scale(0.5);
        // zero out forbidden entries (different charges)
        let mut masked = tn_core::Tensor::<f64>::zeros(&[6, 6]);
        for i in 0..6 {
            for j in 0..6 {
                if charges[i] == charges[j] {
                    masked
                        .set(&[i, j], sym_dense.get(&[i, j]).unwrap())
                        .unwrap();
                }
            }
        }
        let m = SymmetricTensor::from_dense(&masked, vec![row, col], 1e-12).unwrap();

        // ground energy from dense eigh of the full masked matrix
        let e = tn_linalg::eigh(&masked).unwrap();
        let want = e.values.get(&[0]).unwrap();

        // start vector: random symmetric vector on the "col" space (IN flow)
        let vleg = TensorIndex::from_charges(Symmetry::U1, &charges, Flow::In, "col").unwrap();
        let v0 = SymmetricTensor::<f64>::rand_normal(vec![vleg], 3).unwrap();
        // rank-1 U(1) vector only has the charge-0 block; that's fine — the
        // operator is block-diagonal, Lanczos explores within reachable
        // sectors. For a fair global comparison give every sector weight:
        // charge-targeted vectors aren't supported at rank 1, so compare
        // against the ground energy restricted to the sectors v0 spans.
        let spanned: Vec<i64> = v0.block_keys().iter().map(|k| k[0]).collect();
        let mut want_restricted = f64::INFINITY;
        for q in spanned {
            let idxs: Vec<usize> = (0..6).filter(|&i| charges[i] == q).collect();
            let n = idxs.len();
            let mut sub = tn_core::Tensor::<f64>::zeros(&[n, n]);
            for (a, &i) in idxs.iter().enumerate() {
                for (b, &j) in idxs.iter().enumerate() {
                    sub.set(&[a, b], masked.get(&[i, j]).unwrap()).unwrap();
                }
            }
            let se = tn_linalg::eigh(&sub).unwrap();
            want_restricted = want_restricted.min(se.values.get(&[0]).unwrap());
        }

        let op = SymOp { m };
        let r = lanczos_ground(&op, &v0, 100, 1e-12).unwrap();
        assert!(
            (r.eigenvalue - want_restricted).abs() < 1e-10,
            "dev {} (global ground {want:.6}, restricted {want_restricted:.6})",
            (r.eigenvalue - want_restricted).abs()
        );
        // eigenvector conserves and is normalized
        assert!((KrylovVector::<f64>::norm(&r.eigenvector) - 1.0).abs() < 1e-10);
    }
}
