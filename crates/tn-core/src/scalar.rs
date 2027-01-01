//! The closed scalar universe: f32, f64, Complex32, Complex64.

use std::iter::{Product, Sum};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

use num_complex::{Complex32, Complex64};

/// The closed set of element types tensors may hold.
///
/// Implemented for exactly `f32`, `f64`, [`Complex32`], and [`Complex64`];
/// downstream crates must not add impls. Quantum-number charges are plain
/// `i64` metadata and deliberately live outside this trait.
pub trait Scalar:
    Copy
    + Send
    + Sync
    + 'static
    + std::fmt::Debug
    + std::fmt::Display
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + Sum<Self>
    + Product<Self>
{
    type Real: Scalar<Real = Self::Real> + PartialOrd;
    const IS_COMPLEX: bool;
    const NAME: &'static str;
    fn zero() -> Self;
    fn one() -> Self;
    fn conj(self) -> Self;
    fn abs(self) -> Self::Real;
    /// `|z|^2` without the square root.
    fn abs_sq(self) -> Self::Real;
    fn from_real(r: Self::Real) -> Self;
    fn real(self) -> Self::Real;
    /// Zero for real types.
    fn imag(self) -> Self::Real;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
}

/// The two real members of the closed set, with lossless-enough f64 bridging
/// for spectrum bookkeeping (truncation policies work in f64).
pub trait RealScalar: Scalar<Real = Self> + PartialOrd {
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
}
impl RealScalar for f32 {
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}
impl RealScalar for f64 {
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(v: f64) -> Self {
        v
    }
}

macro_rules! impl_real_scalar {
    ($t:ty, $name:literal) => {
        impl Scalar for $t {
            type Real = $t;
            const IS_COMPLEX: bool = false;
            const NAME: &'static str = $name;
            fn zero() -> Self {
                0.0
            }
            fn one() -> Self {
                1.0
            }
            fn conj(self) -> Self {
                self
            }
            fn abs(self) -> Self::Real {
                <$t>::abs(self)
            }
            fn abs_sq(self) -> Self::Real {
                self * self
            }
            fn from_real(r: Self::Real) -> Self {
                r
            }
            fn real(self) -> Self::Real {
                self
            }
            fn imag(self) -> Self::Real {
                0.0
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn exp(self) -> Self {
                <$t>::exp(self)
            }
        }
    };
}
impl_real_scalar!(f32, "f32");
impl_real_scalar!(f64, "f64");

macro_rules! impl_complex_scalar {
    ($t:ty, $real:ty, $name:literal) => {
        impl Scalar for $t {
            type Real = $real;
            const IS_COMPLEX: bool = true;
            const NAME: &'static str = $name;
            fn zero() -> Self {
                <$t>::new(0.0, 0.0)
            }
            fn one() -> Self {
                <$t>::new(1.0, 0.0)
            }
            fn conj(self) -> Self {
                <$t>::conj(&self)
            }
            fn abs(self) -> Self::Real {
                self.norm()
            }
            fn abs_sq(self) -> Self::Real {
                self.norm_sqr()
            }
            fn from_real(r: Self::Real) -> Self {
                <$t>::new(r, 0.0)
            }
            fn real(self) -> Self::Real {
                self.re
            }
            fn imag(self) -> Self::Real {
                self.im
            }
            fn sqrt(self) -> Self {
                <$t>::sqrt(self)
            }
            fn exp(self) -> Self {
                <$t>::exp(self)
            }
        }
    };
}
impl_complex_scalar!(Complex32, f32, "c64");
impl_complex_scalar!(Complex64, f64, "c128");

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::{Complex32, Complex64};

    #[test]
    fn conj_negates_imaginary_part_for_complex() {
        let z = Complex64::new(1.5, -2.5);
        assert_eq!(Scalar::conj(z), Complex64::new(1.5, 2.5));
        let w = Complex32::new(0.0, 1.0);
        assert_eq!(Scalar::conj(w), Complex32::new(0.0, -1.0));
    }

    #[test]
    fn conj_is_identity_for_real() {
        assert_eq!(Scalar::conj(3.25f64), 3.25);
        assert_eq!(Scalar::conj(-1.5f32), -1.5);
    }

    #[test]
    fn abs_and_abs_sq_agree() {
        let z = Complex64::new(3.0, 4.0);
        assert_eq!(Scalar::abs(z), 5.0);
        assert_eq!(z.abs_sq(), 25.0);
        assert_eq!(Scalar::abs(-2.0f64), 2.0);
        assert_eq!((-2.0f64).abs_sq(), 4.0);
    }

    #[test]
    fn from_real_and_parts_roundtrip() {
        let z = Complex64::from_real(2.5);
        assert_eq!(z, Complex64::new(2.5, 0.0));
        assert_eq!(z.real(), 2.5);
        assert_eq!(z.imag(), 0.0);
        assert_eq!(4.0f32.real(), 4.0);
        assert_eq!(4.0f32.imag(), 0.0);
    }

    #[test]
    #[allow(clippy::assertions_on_constants)] // asserting associated consts is the point
    fn flags_and_names() {
        assert!(!f32::IS_COMPLEX);
        assert!(!f64::IS_COMPLEX);
        assert!(Complex32::IS_COMPLEX);
        assert!(Complex64::IS_COMPLEX);
        assert_eq!(f32::NAME, "f32");
        assert_eq!(f64::NAME, "f64");
        assert_eq!(Complex32::NAME, "c64");
        assert_eq!(Complex64::NAME, "c128");
    }

    #[test]
    fn sqrt_of_negative_real_is_nan_but_complex_works() {
        assert!(Scalar::sqrt(-1.0f64).is_nan());
        let i = Scalar::sqrt(Complex64::new(-1.0, 0.0));
        assert!((i - Complex64::new(0.0, 1.0)).abs() < 1e-12);
    }

    #[test]
    fn exp_matches_std() {
        assert!((Scalar::exp(1.0f64) - std::f64::consts::E).abs() < 1e-15);
        let z = Scalar::exp(Complex64::new(0.0, std::f64::consts::PI));
        assert!((z + Complex64::new(1.0, 0.0)).norm() < 1e-15); // e^{iπ} = −1
    }

    #[test]
    fn zero_one_identities() {
        fn check<T: Scalar>() {
            assert_eq!(T::zero() + T::one(), T::one());
            assert_eq!(T::one() * T::one(), T::one());
        }
        check::<f32>();
        check::<f64>();
        check::<Complex32>();
        check::<Complex64>();
    }
}
