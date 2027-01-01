//! Abelian symmetry groups with integer charges (tenax semantics —
//! docs/refs/m07-index.md). Charges are i64 everywhere (#799: one wide
//! accumulator width, no mid-computation truncation).

use tn_core::TnError;

/// Leg direction. IN (+1) = ket/incoming, OUT (−1) = bra/outgoing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum Flow {
    In = 1,
    Out = -1,
}

impl Flow {
    pub fn flip(self) -> Flow {
        match self {
            Flow::In => Flow::Out,
            Flow::Out => Flow::In,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BraidingStyle {
    Bosonic,
    Fermionic,
}

/// Abelian symmetry group over integer charges.
///
/// `Product` must be built via [`Symmetry::product`] (validates the
/// no-nesting rule required by the 16-bit component packing); constructing
/// a nested `Product` directly corrupts charge arithmetic.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Symmetry {
    U1,
    Zn(u32),
    FermionParity,
    /// U(1) with fermionic grading `|q| % 2` (tenax default "abs_mod_2").
    FermionicU1,
    Product(Box<Symmetry>, Box<Symmetry>),
}

impl Symmetry {
    /// Direct product of two non-product symmetries (tenax bit-packing:
    /// components live in i16, `encoded = (q2 << 16) | (q1 & 0xFFFF)`).
    pub fn product(a: Symmetry, b: Symmetry) -> Result<Symmetry, TnError> {
        if matches!(a, Symmetry::Product(..)) || matches!(b, Symmetry::Product(..)) {
            return Err(TnError::Parse(
                "nested ProductSymmetry is not supported".into(),
            ));
        }
        Ok(Symmetry::Product(Box::new(a), Box::new(b)))
    }

    pub fn product_encode(q1: i64, q2: i64) -> i64 {
        let lo = (q1 as i16 as i32) & 0xFFFF;
        let hi = (q2 as i16 as i32) << 16;
        (hi | lo) as i64
    }

    pub fn product_decode(q: i64) -> (i64, i64) {
        let v = q as i32;
        let q1 = (v & 0xFFFF) as u16 as i16 as i64;
        let q2 = ((v >> 16) & 0xFFFF) as u16 as i16 as i64;
        (q1, q2)
    }

    pub fn fuse(&self, a: i64, b: i64) -> i64 {
        match self {
            Symmetry::U1 | Symmetry::FermionicU1 => a + b,
            Symmetry::Zn(n) => (a + b).rem_euclid(*n as i64),
            Symmetry::FermionParity => (a + b).rem_euclid(2),
            Symmetry::Product(s1, s2) => {
                let (a1, a2) = Self::product_decode(a);
                let (b1, b2) = Self::product_decode(b);
                Self::product_encode(s1.fuse(a1, b1), s2.fuse(a2, b2))
            }
        }
    }

    pub fn dual(&self, q: i64) -> i64 {
        match self {
            Symmetry::U1 | Symmetry::FermionicU1 => -q,
            Symmetry::Zn(n) => (-q).rem_euclid(*n as i64),
            Symmetry::FermionParity => q, // Z2 is self-dual
            Symmetry::Product(s1, s2) => {
                let (q1, q2) = Self::product_decode(q);
                Self::product_encode(s1.dual(q1), s2.dual(q2))
            }
        }
    }

    pub fn identity(&self) -> i64 {
        match self {
            Symmetry::Product(s1, s2) => Self::product_encode(s1.identity(), s2.identity()),
            _ => 0,
        }
    }

    /// Canonical representative of a charge (numpy `%` convention: `Z_n`
    /// results land in `[0, n)` for any input sign).
    pub fn canonicalize(&self, q: i64) -> i64 {
        match self {
            Symmetry::U1 | Symmetry::FermionicU1 => q,
            Symmetry::Zn(n) => q.rem_euclid(*n as i64),
            Symmetry::FermionParity => q.rem_euclid(2),
            Symmetry::Product(s1, s2) => {
                let (q1, q2) = Self::product_decode(q);
                Self::product_encode(s1.canonicalize(q1), s2.canonicalize(q2))
            }
        }
    }

    pub fn n_values(&self) -> Option<u64> {
        match self {
            Symmetry::U1 | Symmetry::FermionicU1 => None,
            Symmetry::Zn(n) => Some(*n as u64),
            Symmetry::FermionParity => Some(2),
            Symmetry::Product(s1, s2) => Some(s1.n_values()? * s2.n_values()?),
        }
    }

    /// Flow-weighted effective charge: identity on IN, group inverse on OUT.
    /// The ONLY sanctioned flow weighting — `flow * q` is wrong for `Z_n`
    /// and meaningless for packed Product charges (tenax #734).
    pub fn flow_charge(&self, flow: Flow, q: i64) -> i64 {
        match flow {
            Flow::In => q,
            Flow::Out => self.dual(q),
        }
    }

    /// Fuse one flow-weighted charge per leg, seeded with the identity so a
    /// single leg still canonicalizes (tenax #733). Conservation holds iff
    /// this equals `identity()`.
    pub fn net_charge(&self, legs: &[(i64, Flow)]) -> i64 {
        legs.iter().fold(self.identity(), |acc, &(q, f)| {
            self.fuse(acc, self.flow_charge(f, q))
        })
    }

    pub fn is_conserved(&self, legs: &[(i64, Flow)], target: Option<i64>) -> bool {
        let want = self.canonicalize(target.unwrap_or_else(|| self.identity()));
        self.net_charge(legs) == want
    }

    pub fn braiding_style(&self) -> BraidingStyle {
        match self {
            Symmetry::U1 | Symmetry::Zn(_) => BraidingStyle::Bosonic,
            Symmetry::FermionParity | Symmetry::FermionicU1 => BraidingStyle::Fermionic,
            Symmetry::Product(s1, s2) => {
                if s1.is_fermionic() || s2.is_fermionic() {
                    BraidingStyle::Fermionic
                } else {
                    BraidingStyle::Bosonic
                }
            }
        }
    }

    pub fn is_fermionic(&self) -> bool {
        self.braiding_style() == BraidingStyle::Fermionic
    }

    /// Fermionic grading of a charge: 0 (even) or 1 (odd). 0 for bosonic
    /// symmetries.
    pub fn parity(&self, q: i64) -> i64 {
        match self {
            Symmetry::U1 | Symmetry::Zn(_) => 0,
            Symmetry::FermionParity => q.rem_euclid(2),
            Symmetry::FermionicU1 => q.abs() % 2,
            Symmetry::Product(s1, s2) => {
                let (q1, q2) = Self::product_decode(q);
                (s1.parity(q1) + s2.parity(q2)) % 2
            }
        }
    }

    /// −1 when exchanging two odd charges, +1 otherwise.
    pub fn exchange_sign(&self, a: i64, b: i64) -> i64 {
        1 - 2 * (self.parity(a) * self.parity(b))
    }

    /// Topological twist: (−1)^parity.
    pub fn twist_phase(&self, q: i64) -> f64 {
        if self.parity(q) % 2 == 1 { -1.0 } else { 1.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u1_ops() {
        let s = Symmetry::U1;
        assert_eq!(s.fuse(2, 3), 5);
        assert_eq!(s.dual(2), -2);
        assert_eq!(s.identity(), 0);
        assert_eq!(s.canonicalize(-7), -7);
        assert_eq!(s.n_values(), None);
    }

    #[test]
    fn zn_ops_and_negative_wraparound() {
        let s = Symmetry::Zn(3);
        assert_eq!(s.fuse(2, 2), 1);
        assert_eq!(s.dual(1), 2); // (-1) mod 3, numpy convention: in [0, n)
        assert_eq!(s.dual(0), 0);
        assert_eq!(s.canonicalize(-1), 2);
        assert_eq!(s.canonicalize(5), 2);
        assert_eq!(s.n_values(), Some(3));
    }

    #[test]
    fn fermion_parity_ops() {
        let s = Symmetry::FermionParity;
        assert_eq!(s.fuse(1, 1), 0);
        assert_eq!(s.dual(1), 1); // Z2 self-dual
        assert_eq!(s.canonicalize(-3), 1);
        assert!(s.is_fermionic());
        assert_eq!(s.parity(1), 1);
        assert_eq!(s.parity(0), 0);
        assert_eq!(s.exchange_sign(1, 1), -1);
        assert_eq!(s.exchange_sign(0, 1), 1);
    }

    #[test]
    fn fermionic_u1_ops() {
        let s = Symmetry::FermionicU1;
        assert_eq!(s.fuse(2, -3), -1);
        assert_eq!(s.dual(4), -4);
        assert!(s.is_fermionic());
        // default grading |q| % 2
        assert_eq!(s.parity(-3), 1);
        assert_eq!(s.parity(2), 0);
        assert_eq!(s.exchange_sign(-1, 3), -1);
        assert_eq!(s.twist_phase(3), -1.0);
        assert_eq!(s.twist_phase(2), 1.0);
    }

    #[test]
    fn product_packing_matches_tenax_scheme() {
        // encode(q1, q2) = (i16(q2) << 16) | (i16(q1) & 0xFFFF), i32 semantics
        assert_eq!(Symmetry::product_encode(1, 3), (3 << 16) | 1);
        assert_eq!(Symmetry::product_decode((3 << 16) | 1), (1, 3));
        // negative components survive the roundtrip (sign extension via i16)
        for (a, b) in [(-1, 5), (7, -2), (-32768, 32767), (0, 0)] {
            assert_eq!(
                Symmetry::product_decode(Symmetry::product_encode(a, b)),
                (a, b)
            );
        }
    }

    #[test]
    fn product_ops_componentwise() {
        let s = Symmetry::product(Symmetry::FermionParity, Symmetry::U1).unwrap();
        let x = Symmetry::product_encode(1, 3);
        let y = Symmetry::product_encode(1, -1);
        // fuse: parity (1+1)%2 = 0, u1 3 + (-1) = 2
        assert_eq!(s.fuse(x, y), Symmetry::product_encode(0, 2));
        // dual: parity self-dual, u1 negates
        assert_eq!(s.dual(x), Symmetry::product_encode(1, -3));
        assert_eq!(s.identity(), Symmetry::product_encode(0, 0));
        assert_eq!(s.n_values(), None); // U1 factor unbounded
        assert!(s.is_fermionic());
        assert_eq!(s.parity(x), 1);
        // no nesting
        assert!(Symmetry::product(s.clone(), Symmetry::U1).is_err());
    }

    #[test]
    fn net_charge_is_not_naive_flow_sum() {
        // Zn: naive Σ flow·q gives -1; correct group answer is 2.
        let s = Symmetry::Zn(3);
        let net = s.net_charge(&[(1, Flow::In), (2, Flow::Out)]);
        assert_eq!(net, 2); // fuse(1, dual(2)=1) = 2
        assert!(!s.is_conserved(&[(1, Flow::In), (2, Flow::Out)], None));
        assert!(s.is_conserved(&[(1, Flow::In), (1, Flow::Out)], None));

        // Product: naive integer arithmetic on packed charges is meaningless.
        let p = Symmetry::product(Symmetry::Zn(2), Symmetry::U1).unwrap();
        let q = Symmetry::product_encode(1, 4);
        assert!(p.is_conserved(&[(q, Flow::In), (q, Flow::Out)], None));

        // #733: a lone OUT leg canonicalizes through the seed.
        let z = Symmetry::Zn(3);
        assert_eq!(z.net_charge(&[(1, Flow::Out)]), 2);
    }

    #[test]
    fn flow_charge_involution_on_canonical() {
        for s in [
            Symmetry::U1,
            Symmetry::Zn(4),
            Symmetry::FermionParity,
            Symmetry::product(Symmetry::Zn(2), Symmetry::U1).unwrap(),
        ] {
            for q in [-3i64, 0, 1, 2] {
                let c = s.canonicalize(q);
                assert_eq!(
                    s.canonicalize(s.flow_charge(Flow::Out, s.flow_charge(Flow::Out, c))),
                    c
                );
                assert_eq!(s.flow_charge(Flow::In, c), c);
            }
        }
    }
}
