# tnlib-rs

A tensor-network framework in Rust with first-class Python bindings —
consolidating the primitives of [Cytnx](https://github.com/Cytnx-dev/Cytnx)
(C++/CUDA) and the algorithms of [tenax](https://github.com/tenax-lab/tenax) (Python/JAX) into one memory-safe,
environment-sane codebase.

- **Zero system dependencies**: pure-Rust linear algebra
  ([faer](https://github.com/sarah-quinones/faer-rs)); `cargo build` just works.
- **One Python wheel**: abi3, covers all Python ≥ 3.11; numpy in, numpy out.
- **Executable documentation**: every code block in the
  [user guide](docs/book) is compiled and run on every milestone —
  documented behavior is tested behavior.
- **Oracle-checked numerics**: truncation policies and network contraction
  are differentially tested against tenax on identical data.

## Status (v0.2.0)

| Area | Status |
|---|---|
| Dense tensors, einsum + path optimizer, GEMM/tensordot | ✅ |
| SVD/QR/eigh/eig + tenax-exact truncated SVD | ✅ |
| Labeled tensors, ncon, `.net` files (`NetworkBlueprint`) | ✅ |
| Abelian symmetric (block-sparse) tensors, contraction, block SVD/QR | ✅ |
| Krylov solvers (Lanczos/Arnoldi/expm/GMRES), dense + block vectors | ✅ |
| MPS/MPO, AutoMPO, **DMRG** (dense and U(1) symmetric; oracle-verified) | ✅ |
| TEBD/iTEBD, TDVP, iDMRG, TRG/HOTRG, CTMRG (forward), iPEPS simple update | ✅ v0.2.0 |
| Python bindings (`tnlib` module; TEBD/TDVP not yet) | ✅ (v1) |
| Visualizer (`tn-viz`): DMRG, iTEBD and iPEPS live | ✅ |
| CUDA backend, fermionic tensors | planned (M20–M21) |

Full plan: [ROADMAP.md](ROADMAP.md). Contributions are
welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

> The reference implementations this project consolidates are included as
> **git submodules** (`Cytnx/`, `tenax/`) and are *not* needed to build or
> use tnlib-rs — a plain `git clone` stays small. Fetch them only for
> oracle/differential development: `git submodule update --init`.

## Quickstart — Rust

```sh
cargo test --workspace          # build + run the whole suite
```

```rust
use tn_core::{Tensor, einsum};

let a = Tensor::<f64>::rand_normal(&[2, 3], 7);
let b = Tensor::<f64>::rand_normal(&[3, 4], 8);
let c = einsum("ij,jk->ik", &[&a, &b])?;
```

## Quickstart — Python

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python maturin numpy
cd python/tnlib-py && ../../.venv/bin/python -m maturin develop --release
```

```python
import numpy as np, tnlib
a = tnlib.Tensor.from_numpy(np.random.default_rng(0).standard_normal((2, 3)))
u, s, vh = tnlib.svd(a)
```

## Documentation

The user guide is an [mdBook](docs/book) with paired Rust/Python examples —
build it with `mdbook serve docs/book`. Every example is executed by
`tools/check_docs.sh` (part of the standing verification gate), so the guide
cannot drift from the implementation.

## Verification gate

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./tools/check_docs.sh
```

## License

[Apache-2.0](LICENSE). Parts are ported from tenax, also under Apache-2.0:
[NOTICE](NOTICE) names them and the other sources.
