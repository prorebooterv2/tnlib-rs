# Contraction

Three levels of contraction API, all GEMM-backed:

| API | Use when |
|---|---|
| `matmul(a, b)` | plain rank-2 matrix product |
| `tensordot(a, b, axes_a, axes_b)` | contract chosen axis pairs of two tensors |
| `einsum("ij,jk->ik", ...)` | anything else: multi-operand, batch dims, hyperedges |

`einsum` picks the pairwise contraction order for you: **exact
dynamic-programming optimization for up to 14 operands**, a greedy heuristic
above that, and a process-wide path cache keyed by (subscripts, shapes) so
repeated calls in a hot loop plan only once.

## In Rust

```rust
# extern crate tn_core;
use tn_core::{Tensor, einsum, matmul, tensordot};

let a = Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
let b = Tensor::from_vec((0..12).map(|x| x as f64).collect(), &[3, 4]).unwrap();

// The three APIs agree where they overlap:
let m = matmul(&a, &b).unwrap();
let t = tensordot(&a, &b, &[1], &[0]).unwrap();
let e = einsum("ij,jk->ik", &[&a, &b]).unwrap();
assert!((&m - &t).norm() < 1e-12);
assert!((&m - &e).norm() < 1e-12);

// Batch dimensions (shared label kept in the output) run as batched GEMM:
let x = Tensor::<f64>::rand_normal(&[5, 2, 3], 1);
let y = Tensor::<f64>::rand_normal(&[5, 3, 4], 2);
let z = einsum("bij,bjk->bik", &[&x, &y]).unwrap();
assert_eq!(z.shape(), &[5, 2, 4]);

// Free labels sum out; output order is whatever you ask for:
let row_sums = einsum("ij->i", &[&a]).unwrap();
assert_eq!(row_sums.iter_logical().collect::<Vec<_>>(), vec![6.0, 15.0]);
let flipped = einsum("ij,jk->ki", &[&a, &b]).unwrap();
assert_eq!(flipped.shape(), &[4, 2]);
```

Inspect the planner directly — the path is a list of position pairs into the
evolving operand list (opt_einsum convention: contract, remove both, append
result):

```rust
# extern crate tn_core;
use tn_core::{einsum_path, path_cost};

// ab,bc,cd->ad with a=2, b=100, c=2, d=100: contracting (ab,bc) first is
// ~25x cheaper than starting from the right.
let shapes: Vec<&[usize]> = vec![&[2, 100], &[100, 2], &[2, 100]];
let path = einsum_path("ab,bc,cd->ad", &shapes).unwrap();
assert_eq!(path[0], (0, 1));

let ltr = vec![(0, 1), (0, 1)];
assert!(path_cost("ab,bc,cd->ad", &shapes, &path).unwrap()
     <= path_cost("ab,bc,cd->ad", &shapes, &ltr).unwrap());
```

## In Python

`tnlib.einsum` takes the subscripts and tensors as positional arguments
(mirroring `np.einsum`):

```python
>>> import numpy as np
>>> import tnlib
>>> T = tnlib.Tensor.from_numpy
>>> rng = np.random.default_rng(0)
>>> a, b, c = (rng.standard_normal(s) for s in [(2, 6), (6, 3), (3, 4)])

>>> out = tnlib.einsum("ab,bc,cd->ad", T(a), T(b), T(c))
>>> np.allclose(out.to_numpy(), np.einsum("ab,bc,cd->ad", a, b, c))
True

>>> x = rng.standard_normal((3, 4, 2))
>>> y = rng.standard_normal((4, 2, 5))
>>> np.allclose(
...     tnlib.tensordot(T(x), T(y), [1, 2], [0, 1]).to_numpy(),
...     np.tensordot(x, y, axes=([1, 2], [0, 1])),
... )
True

```

## Scope limits (deliberate, checked)

No intra-operand repeated labels (traces/diagonals) and no ellipsis —
tensor-network contractions never produce them, and a loud error beats a
silent wrong answer. The errors, verbatim:

```rust
# extern crate tn_core;
use tn_core::{Tensor, einsum};

let a = Tensor::<f64>::zeros(&[2, 2]);
let err = einsum("ii->i", &[&a]).unwrap_err();
assert_eq!(
    err.to_string(),
    "einsum parse error: repeated label 'i' within one operand (traces unsupported)"
);

let b = Tensor::<f64>::zeros(&[3, 4]);
let err = einsum("ij,jk->ik", &[&a, &b]).unwrap_err();
assert_eq!(
    err.to_string(),
    "einsum parse error: label 'j' bound to both 2 and 3"
);
```

```python
>>> import numpy as np
>>> import tnlib
>>> t = tnlib.Tensor.from_numpy(np.zeros((2, 2)))
>>> tnlib.einsum("ii->i", t)
Traceback (most recent call last):
    ...
ValueError: einsum parse error: repeated label 'i' within one operand (traces unsupported)

```

Performance note: GEMM currently runs single-threaded (`matrixmultiply`
without its threading feature) — see `benches/RESULTS.md` for measured
numbers and the planned levers.
