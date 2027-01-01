//! Scaling by powers of two, for the decompositions.
//!
//! faer's decompositions expect numbers that are not too far from 1, and don't
//! check. Outside of that range, the facade multiplies the matrix by a power of
//! two, which changes no digit, and undoes it in the result. Inside, faer gets
//! the matrix as it is.

use tn_core::TnError;
use tn_core::scalar::{RealScalar, Scalar};

/// Up to this size, faer's `eigh` uses the QR algorithm, and above it divide
/// and conquer (its default `recursion_threshold`).
const EIGH_QR_MAX: usize = 128;

/// Where faer is accurate, for one real type.
struct Limits {
    /// For the largest number of a matrix, from `2^-safe` to `2^safe`: its
    /// square is far from overflow, and from losing digits to underflow.
    safe: i32,
    /// For the Frobenius norm, in `eigh` above [`EIGH_QR_MAX`]. Measured on
    /// several kinds of matrices from 129 to 1024.
    eigh_norms: (f64, f64),
}

fn limits<T: Scalar<Real: RealScalar>>() -> Limits {
    if size_of::<<T as Scalar>::Real>() == 4 {
        Limits {
            safe: 40,
            eigh_norms: (1.0, 512.0),
        }
    } else {
        Limits {
            safe: 400,
            eigh_norms: (1.0, 131072.0),
        }
    }
}

/// `x · 2^shift`. In two steps, since `2^shift` itself may be out of range.
pub(crate) fn times_power_of_two<T: Scalar<Real: RealScalar>>(x: T, shift: i32) -> T {
    let half = shift / 2;
    let power = |e: i32| T::from_real(<T as Scalar>::Real::from_f64(2f64.powi(e)));
    x * power(half) * power(shift - half)
}

/// Undoes a scaling by `2^shift` in numbers of a result. An error if one of
/// them is too large for the type, as the norm of a matrix of finite numbers
/// can be.
pub(crate) fn undo_shift<T: Scalar<Real: RealScalar>>(
    xs: &mut [T],
    shift: i32,
    what: &str,
) -> Result<(), TnError> {
    if shift != 0 {
        for x in xs {
            *x = times_power_of_two(*x, -shift);
            if !largest_part(*x).is_finite() {
                return Err(TnError::Backend(format!(
                    "{what}: the result is too large for {}",
                    T::NAME
                )));
            }
        }
    }
    Ok(())
}

fn parts<T: Scalar<Real: RealScalar>>(x: T) -> (f64, f64) {
    (
        RealScalar::to_f64(Scalar::real(x)),
        RealScalar::to_f64(Scalar::imag(x)),
    )
}

/// The larger of the real and the imaginary part's sizes, or NaN.
fn largest_part<T: Scalar<Real: RealScalar>>(x: T) -> f64 {
    let (re, im) = parts(x);
    larger(re.abs(), im.abs())
}

/// The maximum, or NaN if one of the two is NaN.
fn larger(a: f64, b: f64) -> f64 {
    if a.is_nan() || a >= b { a } else { b }
}

/// The `shift` for which `largest · 2^shift` is in [1/2, 1). `largest` is
/// positive and finite.
fn shift_to_one(largest: f64) -> i32 {
    let exponent = |x: f64| ((x.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    if largest.is_normal() {
        -exponent(largest) - 1
    } else {
        54 - exponent(largest * 2f64.powi(54)) - 1
    }
}

/// The shift that faer needs for a matrix with this largest number: 0 inside
/// the safe range, and for zero, NaN and infinity, which no scaling helps.
fn shift_for<T: Scalar<Real: RealScalar>>(largest: f64) -> i32 {
    let safe = 2f64.powi(limits::<T>().safe);
    if largest == 0.0 || !largest.is_finite() || (1.0 / safe..=safe).contains(&largest) {
        0
    } else {
        shift_to_one(largest)
    }
}

/// The shift for `svd`, `qr` and `eig` of a matrix with these numbers.
pub(crate) fn shift<T: Scalar<Real: RealScalar>>(xs: impl Iterator<Item = T>) -> i32 {
    shift_for::<T>(xs.fold(0.0, |max, x| larger(max, largest_part(x))))
}

/// The shift for `eigh`, which reads only the lower triangle and the real
/// parts of the diagonal. An error if one of those is NaN or infinite.
///
/// In faer's divide and conquer, the test for negligible numbers takes the
/// maximum of a unit vector and of the matrix's own size, so it takes too much
/// for negligible if the matrix is small. Large ones lose digits too. LAPACK's
/// `dstedc` has the same test, and scales the matrix first.
pub(crate) fn eigh_shift<T: Scalar<Real: RealScalar>>(
    n: usize,
    get: impl Fn(usize, usize) -> T,
) -> Result<i32, TnError> {
    let (mut largest, mut norm_sq) = (0.0, 0.0);
    for j in 0..n {
        let (d, _) = parts(get(j, j));
        largest = larger(largest, d.abs());
        norm_sq += d * d;
        for i in j + 1..n {
            let (re, im) = parts(get(i, j));
            largest = larger(largest, larger(re.abs(), im.abs()));
            norm_sq += 2.0 * (re * re + im * im);
        }
    }
    if !largest.is_finite() {
        return Err(TnError::Backend(
            "eigh: the matrix has a NaN or an infinity".into(),
        ));
    }
    if n <= EIGH_QR_MAX || largest == 0.0 {
        return Ok(shift_for::<T>(largest));
    }
    // A sum that overflowed or underflowed is outside the range too.
    let (low, high) = limits::<T>().eigh_norms;
    if (low * low..=high * high).contains(&norm_sq) {
        Ok(0)
    } else {
        Ok(shift_to_one(largest))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shift_brings_every_size_of_number_near_one() {
        for x in [
            f64::from_bits(1),
            1e-310,
            f64::MIN_POSITIVE,
            1e-300,
            0.3,
            0.5,
            1.0,
            7.0,
            f64::MAX,
        ] {
            let y = times_power_of_two(x, shift_to_one(x));
            assert!((0.5..1.0).contains(&y), "{x:e} becomes {y}");
            assert_eq!(times_power_of_two(y, -shift_to_one(x)), x);
        }
    }

    #[test]
    fn no_shift_in_the_safe_range_or_for_special_numbers() {
        for x in [1.0, 1e-100, 1e100, 0.0, f64::NAN, f64::INFINITY] {
            assert_eq!(shift([x].into_iter()), 0);
        }
        assert_eq!(shift([1e-30f32, 1e-12].into_iter()), 0);
        assert_eq!(shift([f64::NAN, 1e300].into_iter()), 0);
        assert_ne!(shift([1e-30f32].into_iter()), 0);
        assert_ne!(shift([1.0, 1e300].into_iter()), 0);
    }
}
