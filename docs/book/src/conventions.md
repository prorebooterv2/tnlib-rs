# Conventions and Errors

## The closed scalar universe

Exactly four element types exist, and nothing else will be added:

| Rust | Python / numpy | dtype string |
|---|---|---|
| `f32` | `float32` | `"f32"` |
| `f64` | `float64` | `"f64"` |
| `Complex32` | `complex64` | `"c64"` |
| `Complex64` | `complex128` | `"c128"` |

This is a design decision inherited from what tensor-network algorithms
actually use (Cytnx's 12-dtype dispatch table was one of the things this
rewrite set out to kill). Integer data — quantum-number charges, index
bookkeeping — lives *outside* the tensor element type as plain `i64`
metadata.

## No implicit promotion

Mixed-dtype operations are a `TypeError`, not a silent upcast. Convert your
operands explicitly (in numpy: `arr.astype(...)`) so the cost is visible:

```python
>>> import numpy as np
>>> import tnlib
>>> a = tnlib.Tensor.from_numpy(np.zeros((2, 3)))
>>> b = tnlib.Tensor.from_numpy(np.zeros((3, 2), dtype=np.complex128))
>>> tnlib.matmul(a, b)
Traceback (most recent call last):
    ...
TypeError: mixed dtypes; convert operands to a common dtype first

```

## Error model

Rust: fallible operations return `Result<_, TnError>`; nothing panics on bad
user input. Python: `TnError` maps to `ValueError` (with the same message
text), dtype problems map to `TypeError`.

| `TnError` variant | Raised when | Python |
|---|---|---|
| `ShapeMismatch` | reshape/matmul/zip_map shape conflicts | `ValueError` |
| `InvalidAxes` | bad permute/tensordot axes (dup, out of range) | `ValueError` |
| `LengthMismatch` | `from_vec` data length ≠ shape product | `ValueError` |
| `Parse` | malformed einsum subscripts | `ValueError` |
| `Backend` | a faer solver failed to converge | `ValueError` |

```rust
# extern crate tn_core;
use tn_core::{Tensor, TnError};

let t = Tensor::<f64>::zeros(&[2, 3]);
assert!(matches!(
    t.permute(&[0, 0]).unwrap_err(),
    TnError::InvalidAxes { .. }
));
assert!(matches!(
    Tensor::from_vec(vec![1.0f64], &[2, 3]).unwrap_err(),
    TnError::LengthMismatch { expected: 6, got: 1 }
));
```

## Numerical bookkeeping

- Singular-value/eigenvalue **spectra are processed in f64** regardless of
  tensor dtype (an f32 tensor's truncation decisions are made after
  widening) — cheap, and it keeps the truncation policy single-sourced.
- `norm()` is the Frobenius norm: `sqrt(Σ|x|²)`.
- Complex random normals are scaled so `E|z|² = 1`
  (`(re + i·im)/√2` with standard-normal parts).
- Reproducibility: all random constructors take an explicit `u64` seed;
  there is no global RNG state.
