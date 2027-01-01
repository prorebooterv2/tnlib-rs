# Getting Started — Rust

This walks you from nothing to a running tensor program. Every Rust block in
this book is compiled and executed by `tools/check_docs.sh` — if it's printed
here, it ran.

## Prerequisites

Install the Rust toolchain (stable) via [rustup](https://rustup.rs):

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source ~/.cargo/env
```

## The workspace

Clone the repository and look around:

```sh
tnlib-rs/
├── crates/
│   ├── tn-core/      # dense Tensor<T>, einsum, tensordot, matmul
│   ├── tn-linalg/    # SVD/QR/eigh/eig + truncated SVD (faer-backed)
│   ├── tn-sym/       # symmetric (block-sparse) tensors
│   ├── tn-net/       # labeled tensors, ncon, .net files
│   ├── tn-alg/       # DMRG, TEBD, TRG, CTMRG…
│   └── tnlib/        # facade crate re-exporting the public API
├── python/tnlib-py/  # PyO3 bindings (standalone crate)
└── docs/book/        # this guide
```

Check that everything builds and the test suite is green:

```sh
cargo test --workspace
```

## Your first tensor

Add `tnlib` (the facade) or the individual crates to your `Cargo.toml`. The
core type is `Tensor<T>` where `T` is one of exactly four scalar types:
`f32`, `f64`, `Complex32`, `Complex64` — see [Conventions](conventions.md).

```rust
# extern crate tn_core;
use tn_core::Tensor;

// Constructors: zeros / ones / full / from_vec (row-major) / seeded RNG.
let a = Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
assert_eq!(a.shape(), &[2, 3]);
assert_eq!(a.get(&[0, 2]), Some(3.0)); // row-major: element (0,2) is the 3rd

// Same seed → same tensor, always.
let r1 = Tensor::<f64>::rand_normal(&[4, 4], 7);
let r2 = Tensor::<f64>::rand_normal(&[4, 4], 7);
assert!(r1.iter_logical().eq(r2.iter_logical()));
```

Fallible operations return `Result<_, TnError>` — nothing panics on bad user
input:

```rust
# extern crate tn_core;
use tn_core::{Tensor, TnError};

let t = Tensor::<f64>::zeros(&[2, 3]);
let err = t.reshape(&[7]).unwrap_err();
assert_eq!(
    err.to_string(),
    "shape mismatch: expected [7], got [2, 3]"
);
```

Continue with [Tensors](tensors.md) for views, copy-on-write, and elementwise
operations.
