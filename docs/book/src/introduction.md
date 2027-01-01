# Introduction

**tnlib-rs** is a tensor-network framework written in Rust, with first-class
Python bindings. It consolidates two predecessor codebases:

- [Cytnx](https://github.com/Cytnx-dev/Cytnx) — a C++/CUDA TN framework
  whose strength is primitives: labeled block-sparse tensors and a large
  linalg surface;
- **tenax** — a JAX-based Python framework whose strength is algorithms:
  DMRG, TRG, iPEPS/CTMRG and more, with an extensive validated test suite.

The Rust rewrite keeps what each did well and removes the environment pain:
`cargo build` needs no system BLAS (pure-Rust
[faer](https://github.com/sarah-quinones/faer-rs) backend), `pip install`
gets one abi3 wheel, and memory safety is structural (copy-on-write tensors
— no shared-mutable-handle aliasing).

**tenax remains the differential oracle**: numerically sensitive behavior
(notably SVD truncation) is ported bit-for-bit and cross-checked against it
in a shared Python environment.

## Status

This guide documents what exists **today** (v0.2.0, milestones M0–M19 of the
[roadmap](project.md)). Every code block in this book is executed on every
milestone close — if the book says it, it ran.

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

## Known limitations (deliberate, documented)

- `from_numpy`/`to_numpy` **copy** (zero-copy planned once profiling
  justifies it).
- GEMM is **single-threaded** for now; decompositions are multi-threaded
  via faer/rayon. Measured numbers: `benches/RESULTS.md`.
- einsum rejects traces (`ii->i`) and ellipsis — see
  [Contraction](contraction.md).
- `eig` (general eigendecomposition) is complex-only.
- Autodiff is out of scope; AD-based iPEPS optimization stays in tenax.

Start with [Getting Started — Rust](getting-started-rust.md) or
[Getting Started — Python](getting-started-python.md).
