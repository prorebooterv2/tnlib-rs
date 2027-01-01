# Project Layout and Verification

## Crate map

| Crate | Contents |
|---|---|
| `tn-core` | `Scalar` trait, `Tensor<T>`, storage/views, einsum + path optimizer, GEMM bridge |
| `tn-linalg` | faer facade: svd/qr/eigh/eig, `truncate_spectrum`, `svd_truncated`, (M11) iterative solvers |
| `tn-sym` | (M7+) symmetries, `TensorIndex`, block-sparse `SymmetricTensor` |
| `tn-net` | (M6+) labeled tensors, `contract()`, ncon, `.net` files |
| `tn-alg` | (M12+) MPS/MPO, DMRG, TEBD, TRG, CTMRG, iPEPS simple update |
| `tnlib` | facade re-exporting the public API |
| `python/tnlib-py` | PyO3 bindings (standalone crate, builds the `tnlib` module/wheel) |

The full milestone table with acceptance criteria lives in `ROADMAP.md`. Deliberate
differences from tenax and Cytnx are listed in [Deviations](deviations.md), and
a new one gets an entry there in the same branch.

## Running the checks

```sh
# The standing gate (every milestone lands with all of these green):
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings   # run bare, never piped
cargo test --workspace
./tools/check_docs.sh          # this book: every code block executed

# Python differential suite (bindings vs numpy):
.venv/bin/python -m pytest python/tnlib-py/tests -q

# tenax oracle (shared .venv; recipe in docs/refs/m05-oracle-venv.md):
cd tenax && ../.venv/bin/python -m pytest tests/test_symmetry.py -q -o addopts=''

# Benchmarks (numbers logged in benches/RESULTS.md):
cargo bench -p tn-core
cargo bench -p tn-linalg
```

## Contributing to this book

Every chapter's code is executed by `tools/check_docs.sh`:

- ```` ```rust ```` blocks run under `mdbook test` against a dedicated
  `target/docs-deps` build (isolated so `cargo test`'s dev-dep artifacts
  can't cause E0464 duplicate-rlib errors). Hide setup lines with a leading
  `# ` (e.g. `# extern crate tn_core;` — required for crate discovery).
- ```` ```python ```` blocks are pytest doctests: leave a **blank line
  before the closing fence**, and print only stable output — shapes,
  dtypes, booleans, `round(x, 6)`, `np.allclose(...)`. Never raw float
  arrays or bare numpy scalars (their repr changed across numpy versions —
  wrap in `float()`/`complex()`).
- Behavior claims belong in executed blocks, not prose. If you can't
  execute it, don't claim it.
