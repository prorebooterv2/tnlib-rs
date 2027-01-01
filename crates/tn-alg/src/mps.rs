//! Finite matrix product states (dense). Site tensors carry legs
//! (left, phys, right); boundary bond dims are 1; site 0 is the most
//! significant factor in the dense kron ordering.

use tn_core::scalar::{RealScalar, Scalar};
use tn_core::tensor::RandomScalar;
use tn_core::{Tensor, TnError, tensordot};
use tn_linalg::LinalgScalar;

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// Finite MPS.
#[derive(Debug, Clone)]
pub struct Mps<T: Scalar> {
    sites: Vec<Tensor<T>>,
}

impl<T: LinalgScalar + RandomScalar> Mps<T> {
    /// Random MPS with uniform physical dimension `d` and bond dimension
    /// capped at `chi` (exact caps near the boundaries).
    pub fn random(n_sites: usize, d: usize, chi: usize, seed: u64) -> Result<Self, TnError> {
        if n_sites == 0 {
            return Err(err("MPS needs at least one site"));
        }
        let mut sites = Vec::with_capacity(n_sites);
        let mut dl = 1usize;
        for k in 0..n_sites {
            // exact maximal bond dims: min(chi, d^{k+1}, d^{n-k-1})
            let dr = if k + 1 == n_sites {
                1
            } else {
                let left_max = (d as f64).powi((k + 1) as i32);
                let right_max = (d as f64).powi((n_sites - k - 1) as i32);
                (chi as f64).min(left_max).min(right_max) as usize
            };
            sites.push(Tensor::rand_normal(
                &[dl, d, dr],
                seed.wrapping_add(k as u64),
            ));
            dl = dr;
        }
        Ok(Mps { sites })
    }
}

impl<T: LinalgScalar> Mps<T> {
    /// Product state |b_0 b_1 …⟩ with local basis indices `basis`.
    pub fn product_state(d: usize, basis: &[usize]) -> Result<Self, TnError> {
        if basis.is_empty() {
            return Err(err("MPS needs at least one site"));
        }
        let mut sites = Vec::with_capacity(basis.len());
        for &b in basis {
            if b >= d {
                return Err(err(format!("basis index {b} out of range for d={d}")));
            }
            let mut t = Tensor::<T>::zeros(&[1, d, 1]);
            t.set(&[0, b, 0], T::one())?;
            sites.push(t);
        }
        Ok(Mps { sites })
    }

    pub fn from_sites(sites: Vec<Tensor<T>>) -> Result<Self, TnError> {
        if sites.is_empty() {
            return Err(err("MPS needs at least one site"));
        }
        for (k, s) in sites.iter().enumerate() {
            if s.ndim() != 3 {
                return Err(err(format!("site {k} must be rank-3")));
            }
        }
        Ok(Mps { sites })
    }

    pub fn n_sites(&self) -> usize {
        self.sites.len()
    }

    pub fn site(&self, k: usize) -> &Tensor<T> {
        &self.sites[k]
    }

    pub(crate) fn site_mut_internal(&mut self, k: usize) -> &mut Tensor<T> {
        &mut self.sites[k]
    }

    pub fn bond_dims(&self) -> Vec<usize> {
        self.sites.iter().map(|s| s.shape()[2]).collect()
    }

    /// Materialize the full state vector (d^L); testing/small systems only.
    pub fn to_dense(&self) -> Result<Tensor<T>, TnError> {
        // carry (1, P, r) with P the accumulated physical dimension
        let mut acc = self.sites[0].clone(); // (1, d, r)
        for s in &self.sites[1..] {
            // (1, P, r) × (r, d, r') → (1, P, d, r') → (1, P·d, r')
            let t = tensordot(&acc, s, &[2], &[0])?;
            let (p, d, rp) = (t.shape()[1], t.shape()[2], t.shape()[3]);
            acc = t.reshape(&[1, p * d, rp])?;
        }
        let n = acc.shape()[1];
        acc.reshape(&[n])
    }

    /// ⟨self|other⟩ (conjugating self), contracted site by site.
    pub fn overlap(&self, other: &Mps<T>) -> Result<T, TnError> {
        if self.n_sites() != other.n_sites() {
            return Err(err("overlap needs equal site counts"));
        }
        // E: (bra_r, ket_r), starts (1,1)
        let mut e = Tensor::<T>::ones(&[1, 1]);
        for (a, b) in self.sites.iter().zip(&other.sites) {
            // e(br, kr) × conj(a)(br, d, br') → (kr, d, br')
            let t = tensordot(&e, &a.conj(), &[0], &[0])?;
            // (kr, d, br') × b(kr, d, kr') → (br', kr')
            e = tensordot(&t, b, &[0, 1], &[0, 1])?;
        }
        Ok(e.get(&[0, 0]).expect("1x1 environment"))
    }

    /// √⟨ψ|ψ⟩.
    pub fn norm(&self) -> Result<f64, TnError> {
        let n2 = self.overlap(self)?;
        Ok(RealScalar::to_f64(T::real(n2)).max(0.0).sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_state_dense_is_unit_vector() {
        let m = Mps::<f64>::product_state(2, &[0, 1, 0]).unwrap();
        let d = m.to_dense().unwrap();
        assert_eq!(d.shape(), &[8]);
        // |0 1 0⟩ → index 0·4 + 1·2 + 0 = 2 (site 0 most significant)
        assert_eq!(d.get(&[2]), Some(1.0));
        assert!((d.norm() - 1.0).abs() < 1e-15);
        assert!((m.norm().unwrap() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn overlap_matches_dense_inner_product() {
        let a = Mps::<f64>::random(4, 2, 3, 11).unwrap();
        let b = Mps::<f64>::random(4, 2, 3, 12).unwrap();
        let da = a.to_dense().unwrap();
        let db = b.to_dense().unwrap();
        let dense_ip: f64 = da
            .iter_logical()
            .zip(db.iter_logical())
            .map(|(x, y)| x * y)
            .sum();
        let ov = a.overlap(&b).unwrap();
        assert!((ov - dense_ip).abs() < 1e-10 * (1.0 + dense_ip.abs()));
        assert!((a.norm().unwrap() - da.norm()).abs() < 1e-10);
    }

    #[test]
    fn random_respects_bond_caps() {
        let m = Mps::<f64>::random(6, 2, 4, 5).unwrap();
        assert_eq!(m.bond_dims(), vec![2, 4, 4, 4, 2, 1]);
        assert_eq!(m.site(0).shape(), &[1, 2, 2]);
    }
}

impl<T: LinalgScalar> Mps<T> {
    /// Left-canonicalize sites 0..L−2 (each becomes a left isometry
    /// AᴴA = I over its (left·phys) rows); the norm collects at the last site.
    pub fn canonicalize_left(&mut self) -> Result<(), TnError> {
        let n = self.n_sites();
        for k in 0..n - 1 {
            let s = &self.sites[k];
            let (dl, d, dr) = (s.shape()[0], s.shape()[1], s.shape()[2]);
            let m = s.reshape(&[dl * d, dr])?;
            let f = tn_linalg::qr(&m)?;
            let kk = f.q.shape()[1];
            self.sites[k] = f.q.reshape(&[dl, d, kk])?;
            self.sites[k + 1] = tensordot(&f.r, &self.sites[k + 1], &[1], &[0])?;
        }
        Ok(())
    }

    /// Right-canonicalize sites 1..L−1 (each becomes a right isometry
    /// BBᴴ = I over its (phys·right) columns); the norm collects at site 0.
    pub fn canonicalize_right(&mut self) -> Result<(), TnError> {
        let n = self.n_sites();
        for k in (1..n).rev() {
            let s = &self.sites[k];
            let (dl, d, dr) = (s.shape()[0], s.shape()[1], s.shape()[2]);
            // A (dl, d·dr): A = Lᴴ·Qᴴ with qr(Aᴴ) = Q·L
            let m = s.reshape(&[dl, d * dr])?;
            let f = tn_linalg::qr(&m.conj().t().contiguous())?;
            let kk = f.q.shape()[1];
            let b = f.q.conj().t().contiguous().reshape(&[kk, d, dr])?;
            let l = f.r.conj().t().contiguous(); // (dl, kk)
            self.sites[k] = b;
            self.sites[k - 1] = tensordot(&self.sites[k - 1], &l, &[2], &[0])?;
        }
        Ok(())
    }

    /// Scale to unit norm (factor absorbed into site 0).
    pub fn normalize(&mut self) -> Result<(), TnError> {
        let n = self.norm()?;
        if n == 0.0 {
            return Err(err("cannot normalize the zero state"));
        }
        let inv = T::from_real(<T as Scalar>::Real::from_f64(1.0 / n));
        self.sites[0] = self.sites[0].scale(inv);
        Ok(())
    }
}

#[cfg(test)]
mod canon_tests {
    use super::*;
    use tn_core::matmul;

    fn eye_dev(m: &Tensor<f64>) -> f64 {
        let k = m.shape()[0];
        let mut dev: f64 = 0.0;
        for i in 0..k {
            for j in 0..k {
                let want = if i == j { 1.0 } else { 0.0 };
                dev = dev.max((m.get(&[i, j]).unwrap() - want).abs());
            }
        }
        dev
    }

    #[test]
    fn left_canonical_isometries_and_state_invariance() {
        let mut m = Mps::<f64>::random(5, 2, 4, 21).unwrap();
        let before = m.to_dense().unwrap();
        m.canonicalize_left().unwrap();
        for k in 0..4 {
            let s = m.site(k);
            let (dl, d, dr) = (s.shape()[0], s.shape()[1], s.shape()[2]);
            let a = s.reshape(&[dl * d, dr]).unwrap();
            let aa = matmul(&a.conj().t().contiguous(), &a).unwrap();
            assert!(eye_dev(&aa) < 1e-12, "site {k} not left-isometric");
        }
        let after = m.to_dense().unwrap();
        assert!((&before - &after).norm() < 1e-11 * (1.0 + before.norm()));
    }

    #[test]
    fn right_canonical_isometries_and_state_invariance() {
        let mut m = Mps::<f64>::random(5, 2, 4, 22).unwrap();
        let before = m.to_dense().unwrap();
        m.canonicalize_right().unwrap();
        for k in 1..5 {
            let s = m.site(k);
            let (dl, d, dr) = (s.shape()[0], s.shape()[1], s.shape()[2]);
            let b = s.reshape(&[dl, d * dr]).unwrap();
            let bb = matmul(&b, &b.conj().t().contiguous()).unwrap();
            assert!(eye_dev(&bb) < 1e-12, "site {k} not right-isometric");
        }
        let after = m.to_dense().unwrap();
        assert!((&before - &after).norm() < 1e-11 * (1.0 + before.norm()));
    }

    #[test]
    fn normalize_gives_unit_norm() {
        let mut m = Mps::<f64>::random(4, 2, 3, 23).unwrap();
        m.normalize().unwrap();
        assert!((m.norm().unwrap() - 1.0).abs() < 1e-12);
        assert!((m.to_dense().unwrap().norm() - 1.0).abs() < 1e-12);
    }
}
