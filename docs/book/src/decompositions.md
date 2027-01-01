# Decompositions

`tn-linalg` wraps [faer](https://github.com/sarah-quinones/faer-rs) (pure
Rust — no system BLAS/LAPACK needed) behind a small facade. Conventions:

- **SVD**: thin; singular values **descending**, nonnegative. `A = U·diag(S)·Vᴴ`.
- **QR**: thin; `Q` has orthonormal columns, `R` upper trapezoidal.
- **eigh** (self-adjoint): eigenvalues **ascending** (numpy convention);
  the lower triangle of the input is read.
- **eig** (general): complex scalars only for now.
- **Very small and very large numbers**: faer loses digits or fails if the
  entries are far from 1, so we first scale such a matrix by a power of two, and
  scale the result back. A result that is too large for the type is an error.
- **NaN and infinity**: an error in `svd`, `eigh` and `eig`. `qr` passes NaNs on.

## In Rust

```rust
# extern crate tn_core;
# extern crate tn_linalg;
use tn_core::{Tensor, matmul};
use tn_linalg::{eigh, qr, svd};

let a = Tensor::<f64>::rand_normal(&[6, 4], 11);

let s = svd(&a).unwrap();
assert_eq!(s.u.shape(), &[6, 4]);
assert_eq!(s.s.shape(), &[4]);
assert_eq!(s.vh.shape(), &[4, 4]);
let sv: Vec<f64> = s.s.iter_logical().collect();
assert!(sv.windows(2).all(|w| w[0] >= w[1]));       // descending

let q = qr(&a).unwrap();
assert!((&matmul(&q.q, &q.r).unwrap() - &a).norm() < 1e-12);

let g = Tensor::<f64>::rand_normal(&[5, 5], 12);
let h = (&g + &g.t().contiguous()).scale(0.5);       // symmetrize
let e = eigh(&h).unwrap();
let w: Vec<f64> = e.values.iter_logical().collect();
assert!(w.windows(2).all(|p| p[0] <= p[1]));         // ascending
```

## Truncated SVD — the tensor-network workhorse

`svd_truncated` applies the **exact tenax truncation policy** (ported
verbatim for oracle parity — see `docs/refs/m03-truncation.md`):

1. With `max_truncation_err = ε`: walk σ² from the tail; keep the smallest
   head whose *discarded* relative 2-norm stays ≤ ε.
2. With `max_singular_values = χ`: cap at χ (both given: take the min).
3. Always keep ≥ 1 value. `normalize = true` divides kept σ by their **sum**.

```rust
# extern crate tn_linalg;
use tn_linalg::{TruncationSpec, truncate_spectrum};

let spectrum = [2.0, 1.0, 0.5, 0.1];

// χ-cap: keep 2, report sqrt((0.5² + 0.1²) / total):
let t = truncate_spectrum(&spectrum, &TruncationSpec {
    max_singular_values: Some(2), ..Default::default()
});
assert_eq!(t.n_keep, 2);

// ε-budget: ε = 0.3 keeps 2 here (0.5² + 0.1² fits the budget, adding 1² breaks it):
let t = truncate_spectrum(&spectrum, &TruncationSpec {
    max_truncation_err: Some(0.3), ..Default::default()
});
assert_eq!(t.n_keep, 2);
```

**The keep-all quirk** (inherited from tenax deliberately — DMRG results must
match the oracle bit-for-bit): if the ε-budget is so loose that even
discarding *everything but σ₀* would fit, the policy keeps **all** values
rather than the minimum:

```rust
# extern crate tn_linalg;
use tn_linalg::{TruncationSpec, truncate_spectrum};

let t = truncate_spectrum(&[2.0, 1.0, 0.5, 0.1], &TruncationSpec {
    max_truncation_err: Some(10.0), ..Default::default()
});
assert_eq!(t.n_keep, 4);     // NOT 1 — keep-all, by design
assert_eq!(t.truncation_err, 0.0);
```

## In Python

```python
>>> import numpy as np
>>> import tnlib
>>> rng = np.random.default_rng(1)
>>> a = rng.standard_normal((6, 4))

>>> u, s, vh = tnlib.svd(tnlib.Tensor.from_numpy(a))
>>> np.allclose(u.to_numpy() @ np.diag(s.to_numpy()) @ vh.to_numpy(), a)
True
>>> np.allclose(s.to_numpy(), np.linalg.svd(a, compute_uv=False))
True

>>> u, s, vh, s_full, err = tnlib.svd_truncated(
...     tnlib.Tensor.from_numpy(a), max_singular_values=2)
>>> u.shape, s.shape, vh.shape, s_full.shape
((6, 2), (2,), (2, 4), (4,))
>>> round(err, 6) > 0
True

>>> w, v = tnlib.eig(tnlib.Tensor.from_numpy(
...     np.array([[0, 1], [1, 0]], dtype=np.complex128)))
>>> sorted(float(round(x.real, 6)) for x in w.to_numpy())
[-1.0, 1.0]

```

`eig` on a real tensor is a `TypeError` (complex-only for now):

```python
>>> tnlib.eig(tnlib.Tensor.from_numpy(np.zeros((2, 2))))
Traceback (most recent call last):
    ...
TypeError: eig requires a complex tensor (c64/c128)

```

## Iterative solvers

For the large sparse operators that tensor-network algorithms produce
(effective Hamiltonians, transfer matrices), `tn-linalg` ships native
Krylov solvers — no ARPACK, no system dependencies. They work over an
abstract vector space: dense `Tensor`s and block-sparse `SymmetricTensor`s
drive the *same* solver through the `KrylovVector`/`LinearOp` traits.

```rust
# extern crate tn_core;
# extern crate tn_linalg;
use tn_core::{Tensor, matmul};
use tn_linalg::{LinearOp, eigh, gmres, lanczos_expm, lanczos_ground};

struct MatOp(Tensor<f64>);
impl LinearOp<f64> for MatOp {
    type V = Tensor<f64>;
    fn matvec(&self, v: &Tensor<f64>) -> Tensor<f64> {
        let n = v.len();
        matmul(&self.0, &v.reshape(&[n, 1]).unwrap()).unwrap().reshape(&[n]).unwrap()
    }
}

let g = Tensor::<f64>::rand_normal(&[30, 30], 1);
let a = (&g + &g.t().contiguous()).scale(0.5);        // Hermitian

// Ground eigenpair (Lanczos, full reorthogonalization):
let v0 = Tensor::<f64>::rand_normal(&[30], 2);
let ground = lanczos_ground(&MatOp(a.clone()), &v0, 200, 1e-12).unwrap();
let exact = eigh(&a).unwrap().values.get(&[0]).unwrap();
assert!((ground.eigenvalue - exact).abs() < 1e-10);

// Imaginary-time evolution exp(τA)·v (τ may be complex for real time):
let evolved = lanczos_expm(&MatOp(a.clone()), &v0, -0.5, 60, 1e-12).unwrap();
assert!(evolved.norm() > 0.0);

// Linear systems (restarted GMRES):
let b = Tensor::<f64>::rand_normal(&[30], 3);
let x = gmres(&MatOp(a.clone()), &b, None, 30, 20, 1e-10).unwrap();
assert!((&MatOp(a).matvec(&x) - &b).norm() / b.norm() < 1e-8);
```

`arnoldi_dominant` covers non-Hermitian (transfer-matrix) spectra for
complex scalars. Implementation notes: Lanczos uses **full**
reorthogonalization (simpler and more robust than tenax's selective
scheme, at a modest cost that DMRG-scale problems don't notice).
