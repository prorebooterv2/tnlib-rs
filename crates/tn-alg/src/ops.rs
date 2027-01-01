//! Local operator library (spin-1/2) and the dense Kronecker product.

use tn_core::{GemmScalar, Tensor, TnError, einsum};

/// 2×2 identity.
pub fn id2() -> Tensor<f64> {
    Tensor::from_vec(vec![1.0, 0.0, 0.0, 1.0], &[2, 2]).unwrap()
}

/// S^z = diag(1/2, −1/2).
pub fn sz() -> Tensor<f64> {
    Tensor::from_vec(vec![0.5, 0.0, 0.0, -0.5], &[2, 2]).unwrap()
}

/// S^+ = |↑⟩⟨↓|.
pub fn sp() -> Tensor<f64> {
    Tensor::from_vec(vec![0.0, 1.0, 0.0, 0.0], &[2, 2]).unwrap()
}

/// S^− = |↓⟩⟨↑|.
pub fn sm() -> Tensor<f64> {
    Tensor::from_vec(vec![0.0, 0.0, 1.0, 0.0], &[2, 2]).unwrap()
}

/// S^x = (S^+ + S^−)/2.
pub fn sx() -> Tensor<f64> {
    Tensor::from_vec(vec![0.0, 0.5, 0.5, 0.0], &[2, 2]).unwrap()
}

/// Dense Kronecker product of two matrices: (m,n)⊗(p,q) → (m·p, n·q),
/// with the LEFT factor most significant (site-0-major convention).
pub fn kron<T: GemmScalar>(a: &Tensor<T>, b: &Tensor<T>) -> Result<Tensor<T>, TnError> {
    if a.ndim() != 2 || b.ndim() != 2 {
        return Err(TnError::ShapeMismatch {
            expected: vec![0, 0],
            got: a.shape().to_vec(),
        });
    }
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let (p, q) = (b.shape()[0], b.shape()[1]);
    einsum("ij,kl->ikjl", &[a, b])?.reshape(&[m * p, n * q])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spin_half_algebra() {
        // [S^+, S^−] = 2 S^z ; S^z S^+ − S^+ S^z = S^+
        let comm =
            &tn_core::matmul(&sp(), &sm()).unwrap() - &tn_core::matmul(&sm(), &sp()).unwrap();
        assert!((&comm - &sz().scale(2.0)).norm() < 1e-15);
        let c2 = &tn_core::matmul(&sz(), &sp()).unwrap() - &tn_core::matmul(&sp(), &sz()).unwrap();
        assert!((&c2 - &sp()).norm() < 1e-15);
    }

    #[test]
    fn kron_hand_values_and_identity() {
        // sz ⊗ id: diag(0.5, 0.5, -0.5, -0.5)
        let k = kron(&sz(), &id2()).unwrap();
        assert_eq!(k.shape(), &[4, 4]);
        for (i, want) in [0.5, 0.5, -0.5, -0.5].iter().enumerate() {
            assert_eq!(k.get(&[i, i]), Some(*want));
        }
        // id ⊗ sz: diag(0.5, -0.5, 0.5, -0.5) — order matters
        let k2 = kron(&id2(), &sz()).unwrap();
        assert_eq!(k2.get(&[1, 1]), Some(-0.5));
        assert_eq!(k2.get(&[2, 2]), Some(0.5));
    }
}
