# Tensors

`Tensor<T>` is a dense strided array over the closed scalar set
(`f32`/`f64`/`Complex32`/`Complex64`). Three properties define how it feels
to use:

1. **Row-major logical order** everywhere (numpy semantics).
2. **Views are cheap**: `permute` is metadata-only; `contiguous()`
   materializes when needed.
3. **Copy-on-write**: `clone()` shares the allocation; the first write
   through a handle privately copies it. Two handles can never observe each
   other's mutations.

## In Rust

### Construction and access

```rust
# extern crate tn_core;
use tn_core::Tensor;

let z = Tensor::<f64>::zeros(&[2, 2]);
let o = Tensor::<f64>::ones(&[2, 2]);
let f = Tensor::<f64>::full(&[2, 2], 42.0);
let v = Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
let s = Tensor::scalar(5.0f64);           // rank-0

assert_eq!(z.get(&[0, 0]), Some(0.0));
assert_eq!(o.get(&[1, 1]), Some(1.0));
assert_eq!(f.get(&[0, 1]), Some(42.0));
assert_eq!(v.get(&[1, 0]), Some(3.0));    // row-major
assert_eq!(s.ndim(), 0);
assert_eq!(s.get(&[]), Some(5.0));

// Out-of-bounds or wrong-rank access is None, not a panic:
assert_eq!(v.get(&[2, 0]), None);
assert_eq!(v.get(&[0]), None);
```

### Copy-on-write, shown live

```rust
# extern crate tn_core;
use tn_core::Tensor;

let a = Tensor::from_vec(vec![1.0f64, 2.0], &[2]).unwrap();
let mut b = a.clone();          // cheap: shares the allocation
b.set(&[0], 99.0).unwrap();     // first write through b copies privately
assert_eq!(a.get(&[0]), Some(1.0));   // a is untouched
assert_eq!(b.get(&[0]), Some(99.0));
```

### Views: permute and reshape

```rust
# extern crate tn_core;
use tn_core::Tensor;

let t = Tensor::from_vec((0..6).map(|x| x as f64).collect(), &[2, 3]).unwrap();

// permute is metadata-only — no data moves:
let p = t.permute(&[1, 0]).unwrap();
assert_eq!(p.shape(), &[3, 2]);
assert_eq!(p.get(&[2, 1]), Some(5.0));
assert!(!p.is_contiguous());

// contiguous() materializes the view in row-major order:
let c = p.contiguous();
assert!(c.is_contiguous());
assert_eq!(c.iter_logical().collect::<Vec<_>>(), vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);

// reshape preserves logical order; it is a view on contiguous tensors and
// materializes first otherwise (numpy semantics):
let r = t.reshape(&[3, 2]).unwrap();
assert_eq!(r.get(&[1, 1]), Some(3.0));
```

### Elementwise operations and reductions

```rust
# extern crate tn_core;
# extern crate num_complex;
use num_complex::Complex64;
use tn_core::Tensor;

let a = Tensor::from_vec(vec![1.0f64, 2.0], &[2]).unwrap();
let b = Tensor::from_vec(vec![10.0f64, 20.0], &[2]).unwrap();

assert_eq!((&a + &b).iter_logical().collect::<Vec<_>>(), vec![11.0, 22.0]);
assert_eq!((&a * &b).iter_logical().collect::<Vec<_>>(), vec![10.0, 40.0]);
assert_eq!(a.scale(3.0).sum(), 9.0);

let z = Tensor::from_vec(vec![Complex64::new(3.0, 4.0)], &[1]).unwrap();
assert_eq!(z.conj().get(&[0]), Some(Complex64::new(3.0, -4.0)));
assert!((z.norm() - 5.0).abs() < 1e-12);   // Frobenius norm

// No broadcasting — shapes must match exactly (this is deliberate):
let bad = Tensor::<f64>::zeros(&[3]);
assert!(a.zip_map(&bad, |x, y| x + y).is_err());
```

### Seeded randomness

```rust
# extern crate tn_core;
# extern crate num_complex;
use num_complex::Complex64;
use tn_core::Tensor;

// Deterministic per seed; complex normal has E|z|² = 1.
let a = Tensor::<f64>::rand_normal(&[3, 3], 42);
let b = Tensor::<f64>::rand_normal(&[3, 3], 42);
assert!(a.iter_logical().eq(b.iter_logical()));

let u = Tensor::<f32>::rand_uniform(&[8], 1);
assert!(u.iter_logical().all(|x| (0.0..1.0).contains(&x)));

let z = Tensor::<Complex64>::rand_normal(&[4], 3);
assert!(z.iter_logical().any(|x| x.im != 0.0));
```

## In Python

The Python `Tensor` is a thin wrapper: construct from numpy, inspect, take
views, convert back. (Mutating methods are not exposed in v0 — treat Python
tensors as immutable values.)

```python
>>> import numpy as np
>>> import tnlib
>>> t = tnlib.Tensor.from_numpy(np.arange(6.0).reshape(2, 3))

>>> t.permute((1, 0)).shape
(3, 2)
>>> np.array_equal(t.permute((1, 0)).to_numpy(), np.arange(6.0).reshape(2, 3).T)
True
>>> np.array_equal(t.reshape((6,)).to_numpy(), np.arange(6.0))
True

>>> z = tnlib.Tensor.from_numpy(np.array([[3 + 4j]]))
>>> z.dtype
'c128'
>>> round(z.norm(), 12)
5.0
>>> complex(z.conj().to_numpy()[0, 0]) == 3 - 4j
True

```

Errors carry the Rust error text:

```python
>>> t.reshape((7,))
Traceback (most recent call last):
    ...
ValueError: shape mismatch: expected [7], got [2, 3]

```
