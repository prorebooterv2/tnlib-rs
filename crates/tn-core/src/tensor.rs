//! Dense strided tensor with Arc/copy-on-write storage.

use std::sync::Arc;

use smallvec::SmallVec;

use crate::error::TnError;
use crate::scalar::Scalar;
use crate::storage::Buffer;

pub type Dims = SmallVec<[usize; 6]>;
pub type Strides = SmallVec<[isize; 6]>;

/// Dense strided tensor. Clones share the buffer (cheap); any mutation
/// copies-on-write via `Arc::make_mut`, so handles never alias observably.
/// Strides are in elements (not bytes), row-major canonical.
#[derive(Debug, Clone)]
pub struct Tensor<T: Scalar> {
    buf: Arc<Buffer<T>>,
    offset: usize,
    shape: Dims,
    strides: Strides,
}

/// The number of elements of a shape. It stops at `usize::MAX`, which no buffer
/// can hold, instead of wrapping around.
pub(crate) fn count(shape: &[usize]) -> usize {
    if shape.contains(&0) {
        return 0;
    }
    shape.iter().fold(1, |n, &d| n.saturating_mul(d))
}

/// The number of elements of a new tensor, or an error if no buffer can hold
/// them.
pub(crate) fn new_len<T>(shape: &[usize]) -> Result<usize, TnError> {
    let n = count(shape);
    if n.saturating_mul(size_of::<T>()) > isize::MAX as usize {
        return Err(TnError::Backend(format!(
            "a tensor of shape {shape:?} is too large"
        )));
    }
    Ok(n)
}

impl<T: Scalar> Tensor<T> {
    fn contiguous_strides(shape: &[usize]) -> Strides {
        let mut strides: Strides = SmallVec::with_capacity(shape.len());
        let mut acc: isize = 1;
        for &d in shape.iter().rev() {
            strides.push(acc);
            // This wraps around only if the tensor is empty.
            acc = acc.wrapping_mul(d as isize);
        }
        strides.reverse();
        strides
    }

    fn from_buffer(data: Vec<T>, shape: &[usize]) -> Self {
        Tensor {
            buf: Arc::new(Buffer::Cpu(data)),
            offset: 0,
            shape: SmallVec::from_slice(shape),
            strides: Self::contiguous_strides(shape),
        }
    }

    /// Panics if the shape has more elements than a buffer can hold, as do
    /// [`ones`](Self::ones), [`full`](Self::full) and the random tensors.
    pub fn zeros(shape: &[usize]) -> Self {
        Self::full(shape, T::zero())
    }

    pub fn ones(shape: &[usize]) -> Self {
        Self::full(shape, T::one())
    }

    pub fn full(shape: &[usize], v: T) -> Self {
        let n = new_len::<T>(shape).unwrap_or_else(|e| panic!("{e}"));
        Self::from_buffer(vec![v; n], shape)
    }

    pub fn from_vec(data: Vec<T>, shape: &[usize]) -> Result<Self, TnError> {
        let expected = count(shape);
        if data.len() != expected {
            return Err(TnError::LengthMismatch {
                expected,
                got: data.len(),
            });
        }
        Ok(Self::from_buffer(data, shape))
    }

    /// Rank-0 tensor holding a single value.
    pub fn scalar(v: T) -> Self {
        Self::from_buffer(vec![v], &[])
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Number of logical elements (product of shape); 1 for rank-0.
    pub fn len(&self) -> usize {
        count(&self.shape)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn flat_index(&self, idx: &[usize]) -> Option<usize> {
        if idx.len() != self.shape.len() {
            return None;
        }
        let mut flat = self.offset as isize;
        for (i, &ix) in idx.iter().enumerate() {
            if ix >= self.shape[i] {
                return None;
            }
            // This wraps around only if a later index is out of range.
            flat = flat.wrapping_add((ix as isize).wrapping_mul(self.strides[i]));
        }
        Some(flat as usize)
    }

    pub fn get(&self, idx: &[usize]) -> Option<T> {
        self.flat_index(idx).map(|f| self.buf.as_slice()[f])
    }

    /// The underlying data as one slice, when the view is canonical
    /// row-major over the whole buffer (e.g. any `contiguous()` output).
    pub(crate) fn contiguous_slice(&self) -> Option<&[T]> {
        if self.is_contiguous() && self.offset == 0 && self.buf.len() == self.len() {
            Some(self.buf.as_slice())
        } else {
            None
        }
    }

    /// Address of the shared allocation — for aliasing tests only.
    #[doc(hidden)]
    pub fn buf_ptr(&self) -> *const T {
        self.buf.as_slice().as_ptr()
    }

    pub fn set(&mut self, idx: &[usize], v: T) -> Result<(), TnError> {
        let flat = self.flat_index(idx).ok_or_else(|| TnError::InvalidAxes {
            axes: idx.to_vec(),
            ndim: self.ndim(),
        })?;
        Arc::make_mut(&mut self.buf).as_mut_slice()[flat] = v;
        Ok(())
    }

    /// Overwrite every logical element of this view with `v`.
    pub fn fill(&mut self, v: T) {
        let flats: Vec<usize> = self.iter_flat_indices().collect();
        let slice = Arc::make_mut(&mut self.buf).as_mut_slice();
        for f in flats {
            slice[f] = v;
        }
    }

    /// Reorder axes; metadata-only (shares the buffer). `axes` must be a
    /// permutation of `0..ndim`.
    pub fn permute(&self, axes: &[usize]) -> Result<Self, TnError> {
        let nd = self.ndim();
        let mut seen = vec![false; nd];
        let valid = axes.len() == nd
            && axes.iter().all(|&a| {
                if a >= nd || seen[a] {
                    false
                } else {
                    seen[a] = true;
                    true
                }
            });
        if !valid {
            return Err(TnError::InvalidAxes {
                axes: axes.to_vec(),
                ndim: nd,
            });
        }
        Ok(Tensor {
            buf: Arc::clone(&self.buf),
            offset: self.offset,
            shape: axes.iter().map(|&a| self.shape[a]).collect(),
            strides: axes.iter().map(|&a| self.strides[a]).collect(),
        })
    }

    /// Reverse all axes (matrix transpose for rank 2).
    pub fn t(&self) -> Self {
        let axes: Vec<usize> = (0..self.ndim()).rev().collect();
        self.permute(&axes).expect("reversed axes are always valid")
    }

    /// Whether the view is row-major with canonical strides.
    pub fn is_contiguous(&self) -> bool {
        self.strides == Self::contiguous_strides(&self.shape)
    }

    /// Materialize the view into a fresh row-major buffer (cheap handle
    /// clone if already contiguous and un-offset).
    pub fn contiguous(&self) -> Self {
        if self.is_contiguous() && self.offset == 0 && self.buf.len() == self.len() {
            return self.clone();
        }
        let data: Vec<T> = self.iter_logical().collect();
        Self::from_buffer(data, &self.shape.clone())
    }

    /// Change shape preserving row-major logical order. Metadata-only on a
    /// contiguous tensor; materializes first otherwise (numpy semantics).
    pub fn reshape(&self, shape: &[usize]) -> Result<Self, TnError> {
        if count(shape) != self.len() {
            return Err(TnError::ShapeMismatch {
                expected: shape.to_vec(),
                got: self.shape.to_vec(),
            });
        }
        let base = if self.is_contiguous() {
            self.clone()
        } else {
            self.contiguous()
        };
        Ok(Tensor {
            buf: base.buf,
            offset: base.offset,
            shape: SmallVec::from_slice(shape),
            strides: Self::contiguous_strides(shape),
        })
    }

    /// Elements of the view in row-major logical order.
    pub fn iter_logical(&self) -> impl Iterator<Item = T> + '_ {
        self.iter_flat_indices().map(|f| self.buf.as_slice()[f])
    }

    /// Apply `f` elementwise; output is a fresh contiguous tensor.
    pub fn map(&self, f: impl Fn(T) -> T) -> Self {
        let data: Vec<T> = self.iter_logical().map(f).collect();
        Self::from_buffer(data, &self.shape.clone())
    }

    /// Combine two same-shaped tensors elementwise.
    pub fn zip_map(&self, rhs: &Self, f: impl Fn(T, T) -> T) -> Result<Self, TnError> {
        if self.shape != rhs.shape {
            return Err(TnError::ShapeMismatch {
                expected: self.shape.to_vec(),
                got: rhs.shape.to_vec(),
            });
        }
        let data: Vec<T> = self
            .iter_logical()
            .zip(rhs.iter_logical())
            .map(|(a, b)| f(a, b))
            .collect();
        Ok(Self::from_buffer(data, &self.shape.clone()))
    }

    pub fn conj(&self) -> Self {
        self.map(|x| x.conj())
    }

    pub fn scale(&self, s: T) -> Self {
        self.map(|x| x * s)
    }

    pub fn sum(&self) -> T {
        self.iter_logical().sum()
    }

    /// Frobenius norm: sqrt(Σ|x|²).
    pub fn norm(&self) -> T::Real {
        self.iter_logical()
            .map(|x| x.abs_sq())
            .sum::<T::Real>()
            .sqrt()
    }

    /// Flat buffer positions of the view's elements, in row-major logical order.
    fn iter_flat_indices(&self) -> impl Iterator<Item = usize> + '_ {
        let n = self.len();
        let mut idx: Dims = smallvec::smallvec![0; self.ndim()];
        let mut first = true;
        std::iter::from_fn(move || {
            if first {
                first = false;
                if n == 0 {
                    return None;
                }
            } else {
                // odometer increment, last axis fastest
                let mut axis = self.ndim();
                loop {
                    if axis == 0 {
                        return None;
                    }
                    axis -= 1;
                    idx[axis] += 1;
                    if idx[axis] < self.shape[axis] {
                        break;
                    }
                    idx[axis] = 0;
                }
            }
            let mut flat = self.offset as isize;
            for (i, &ix) in idx.iter().enumerate() {
                flat += ix as isize * self.strides[i];
            }
            Some(flat as usize)
        })
    }
}

/// Scalars that support seeded random sampling. Closed like [`Scalar`];
/// implemented here for exactly the four scalar types.
pub trait RandomScalar: Scalar {
    fn sample_uniform(rng: &mut rand::rngs::StdRng) -> Self;
    fn sample_normal(rng: &mut rand::rngs::StdRng) -> Self;
}

macro_rules! impl_random_real {
    ($t:ty) => {
        impl RandomScalar for $t {
            fn sample_uniform(rng: &mut rand::rngs::StdRng) -> Self {
                rand::Rng::random::<$t>(rng)
            }
            fn sample_normal(rng: &mut rand::rngs::StdRng) -> Self {
                rand::Rng::sample(rng, rand_distr::StandardNormal)
            }
        }
    };
}
impl_random_real!(f32);
impl_random_real!(f64);

macro_rules! impl_random_complex {
    ($t:ty, $real:ty) => {
        impl RandomScalar for $t {
            fn sample_uniform(rng: &mut rand::rngs::StdRng) -> Self {
                <$t>::new(<$real>::sample_uniform(rng), <$real>::sample_uniform(rng))
            }
            /// Standard complex normal: E|z|² = 1.
            fn sample_normal(rng: &mut rand::rngs::StdRng) -> Self {
                let scale = std::f64::consts::FRAC_1_SQRT_2 as $real;
                <$t>::new(
                    <$real>::sample_normal(rng) * scale,
                    <$real>::sample_normal(rng) * scale,
                )
            }
        }
    };
}
impl_random_complex!(num_complex::Complex32, f32);
impl_random_complex!(num_complex::Complex64, f64);

impl<T: RandomScalar> Tensor<T> {
    /// Uniform [0,1) per component, deterministic per seed.
    pub fn rand_uniform(shape: &[usize], seed: u64) -> Self {
        Self::rand_with(shape, seed, T::sample_uniform)
    }

    /// Standard (complex) normal per element, deterministic per seed.
    pub fn rand_normal(shape: &[usize], seed: u64) -> Self {
        Self::rand_with(shape, seed, T::sample_normal)
    }

    fn rand_with(
        shape: &[usize],
        seed: u64,
        sample: impl Fn(&mut rand::rngs::StdRng) -> T,
    ) -> Self {
        use rand::SeedableRng;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let n = new_len::<T>(shape).unwrap_or_else(|e| panic!("{e}"));
        let data: Vec<T> = (0..n).map(|_| sample(&mut rng)).collect();
        Self::from_buffer(data, shape)
    }
}

macro_rules! impl_binop {
    ($trait:ident, $method:ident, $op:tt) => {
        impl<T: Scalar> std::ops::$trait for &Tensor<T> {
            type Output = Tensor<T>;
            /// Operator sugar over `zip_map`; panics on shape mismatch —
            /// use `zip_map` for the fallible form.
            fn $method(self, rhs: &Tensor<T>) -> Tensor<T> {
                self.zip_map(rhs, |a, b| a $op b).expect("shape mismatch")
            }
        }
    };
}
impl_binop!(Add, add, +);
impl_binop!(Sub, sub, -);
impl_binop!(Mul, mul, *);

impl<T: Scalar> std::ops::Neg for &Tensor<T> {
    type Output = Tensor<T>;
    fn neg(self) -> Tensor<T> {
        self.map(|x| -x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::TnError;
    use num_complex::Complex64;

    #[test]
    fn zeros_ones_full_and_shape_accessors() {
        let t = Tensor::<f64>::zeros(&[2, 3]);
        assert_eq!(t.shape(), &[2, 3]);
        assert_eq!(t.strides(), &[3, 1]);
        assert_eq!(t.ndim(), 2);
        assert_eq!(t.len(), 6);
        assert_eq!(t.get(&[1, 2]), Some(0.0));
        let o = Tensor::<Complex64>::ones(&[2]);
        assert_eq!(o.get(&[0]), Some(Complex64::new(1.0, 0.0)));
        let f = Tensor::<f32>::full(&[2, 2], 7.0);
        assert_eq!(f.get(&[1, 1]), Some(7.0));
    }

    #[test]
    fn from_vec_row_major_and_length_check() {
        let t = Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        assert_eq!(t.get(&[0, 0]), Some(1.0));
        assert_eq!(t.get(&[0, 2]), Some(3.0));
        assert_eq!(t.get(&[1, 0]), Some(4.0));
        assert_eq!(
            Tensor::from_vec(vec![1.0f64], &[2, 3]).unwrap_err(),
            TnError::LengthMismatch {
                expected: 6,
                got: 1
            }
        );
    }

    #[test]
    fn get_rejects_bad_rank_and_out_of_bounds() {
        let t = Tensor::<f64>::zeros(&[2, 3]);
        assert_eq!(t.get(&[1]), None);
        assert_eq!(t.get(&[2, 0]), None);
    }

    #[test]
    fn rank0_scalar_tensor() {
        let s = Tensor::scalar(4.5f64);
        assert_eq!(s.ndim(), 0);
        assert_eq!(s.len(), 1);
        assert_eq!(s.get(&[]), Some(4.5));
    }
}

#[cfg(test)]
mod cow_tests {
    use super::*;

    #[test]
    fn clone_shares_write_unshares() {
        let a = Tensor::from_vec(vec![1.0f64, 2.0], &[2]).unwrap();
        let mut b = a.clone();
        assert_eq!(a.buf_ptr(), b.buf_ptr());
        b.set(&[0], 9.0).unwrap();
        assert_ne!(a.buf_ptr(), b.buf_ptr());
        assert_eq!(a.get(&[0]), Some(1.0));
        assert_eq!(b.get(&[0]), Some(9.0));
    }

    #[test]
    fn fill_overwrites_all_elements() {
        let mut t = Tensor::<f32>::zeros(&[2, 2]);
        t.fill(3.0);
        assert_eq!(t.get(&[1, 0]), Some(3.0));
    }
}

#[cfg(test)]
mod permute_tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn permute_swaps_axes_metadata_only() {
        let t = Tensor::from_vec((0..6).map(|x| x as f64).collect(), &[2, 3]).unwrap();
        let p = t.permute(&[1, 0]).unwrap();
        assert_eq!(p.shape(), &[3, 2]);
        assert_eq!(p.get(&[2, 1]), Some(5.0));
        assert_eq!(p.buf_ptr(), t.buf_ptr());
        assert!(!p.is_contiguous());
        let c = p.contiguous();
        assert!(c.is_contiguous());
        assert_eq!(
            c.iter_logical().collect::<Vec<_>>(),
            vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
    }

    #[test]
    fn permute_rejects_invalid_axes() {
        let t = Tensor::<f64>::zeros(&[2, 3]);
        assert!(t.permute(&[0, 0]).is_err());
        assert!(t.permute(&[0]).is_err());
        assert!(t.permute(&[0, 2]).is_err());
    }

    proptest! {
        #[test]
        fn permute_then_inverse_is_identity(
            (shape, perm) in (1usize..5).prop_flat_map(|nd| (
                proptest::collection::vec(1usize..4, nd),
                Just(nd).prop_perturb(|nd, mut rng| {
                    let mut p: Vec<usize> = (0..nd).collect();
                    for i in (1..nd).rev() {
                        p.swap(i, (rng.random::<u64>() as usize) % (i + 1));
                    }
                    p
                }),
            ))
        ) {
            let n: usize = shape.iter().product();
            let t = Tensor::from_vec((0..n).map(|x| x as f64).collect(), &shape).unwrap();
            let mut inv = vec![0usize; perm.len()];
            for (i, &p) in perm.iter().enumerate() { inv[p] = i; }
            let round = t.permute(&perm).unwrap().permute(&inv).unwrap();
            prop_assert_eq!(round.shape(), t.shape());
            prop_assert!(round.iter_logical().eq(t.iter_logical()));
        }
    }
}

#[cfg(test)]
mod reshape_tests {
    use super::*;

    #[test]
    fn reshape_contiguous_is_view_and_preserves_order() {
        let t = Tensor::from_vec((0..6).map(|x| x as f64).collect(), &[2, 3]).unwrap();
        let r = t.reshape(&[3, 2]).unwrap();
        assert_eq!(r.buf_ptr(), t.buf_ptr());
        assert_eq!(r.get(&[1, 1]), Some(3.0));
        assert!(t.reshape(&[4]).is_err());
    }

    #[test]
    fn reshape_of_permuted_materializes_logical_order() {
        let t = Tensor::from_vec((0..6).map(|x| x as f64).collect(), &[2, 3]).unwrap();
        let r = t.permute(&[1, 0]).unwrap().reshape(&[6]).unwrap();
        assert_eq!(
            r.iter_logical().collect::<Vec<_>>(),
            vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
    }
}

#[cfg(test)]
mod elementwise_tests {
    use super::*;
    use num_complex::Complex64;

    #[test]
    fn add_mul_scale_conj_norm() {
        let a = Tensor::from_vec(vec![1.0f64, 2.0], &[2]).unwrap();
        let b = Tensor::from_vec(vec![10.0f64, 20.0], &[2]).unwrap();
        assert_eq!(
            (&a + &b).iter_logical().collect::<Vec<_>>(),
            vec![11.0, 22.0]
        );
        assert_eq!(
            (&a * &b).iter_logical().collect::<Vec<_>>(),
            vec![10.0, 40.0]
        );
        assert_eq!(
            (&b - &a).iter_logical().collect::<Vec<_>>(),
            vec![9.0, 18.0]
        );
        assert_eq!(
            a.scale(3.0).iter_logical().collect::<Vec<_>>(),
            vec![3.0, 6.0]
        );
        assert_eq!((-&a).sum(), -3.0);
        let z = Tensor::from_vec(vec![Complex64::new(3.0, 4.0)], &[1]).unwrap();
        assert_eq!(z.conj().get(&[0]), Some(Complex64::new(3.0, -4.0)));
        assert!((z.norm() - 5.0).abs() < 1e-12);
        let bad = Tensor::<f64>::zeros(&[3]);
        assert!(a.zip_map(&bad, |x, y| x + y).is_err());
    }

    #[test]
    fn elementwise_respects_views() {
        let t = Tensor::from_vec((0..6).map(|x| x as f64).collect(), &[2, 3]).unwrap();
        let p = t.permute(&[1, 0]).unwrap();
        let s = p.zip_map(&p, |x, y| x + y).unwrap();
        assert_eq!(s.get(&[2, 1]), Some(10.0));
    }
}

#[cfg(test)]
mod rng_tests {
    use super::*;
    use num_complex::Complex64;

    #[test]
    fn rng_is_seed_deterministic_and_type_correct() {
        let a = Tensor::<f64>::rand_normal(&[4, 4], 7);
        let b = Tensor::<f64>::rand_normal(&[4, 4], 7);
        let c = Tensor::<f64>::rand_normal(&[4, 4], 8);
        assert!(a.iter_logical().eq(b.iter_logical()));
        assert!(!a.iter_logical().eq(c.iter_logical()));
        let u = Tensor::<f32>::rand_uniform(&[8], 1);
        assert!(u.iter_logical().all(|x| (0.0..1.0).contains(&x)));
        let z = Tensor::<Complex64>::rand_normal(&[8], 1);
        assert!(z.iter_logical().any(|x| x.im != 0.0));
    }
}
