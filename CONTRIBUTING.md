# Contributing to tnlib-rs

The bar for merging is
mechanical and non-negotiable: the gate below is green, and behavior changes
ship with executed documentation.

## The verification gate

Run all of these before any merge (CI runs them too). **Never pipe these
commands through `tail`/`grep`** — a pipe's exit status is the last stage's,
and it will silently mask failures:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./tools/check_docs.sh                       # executable user guide
cd python/tnlib-py && cargo fmt --check && cargo clippy --all-targets -- -D warnings
```

Python suite (bindings + oracle differentials):

```sh
.venv/bin/python -m pytest python/tnlib-py/tests -q
```

The tenax oracle tests skip automatically when tenax is not installed; the
full oracle environment recipe is in `docs/refs/m05-oracle-venv.md`.

## Development conventions

- **Test-first**: write the failing test, watch it fail, implement, watch it
  pass.
- **Executable docs**: any change to public API updates the affected chapter
  of `docs/book/` in the same branch. Rust blocks are compiled and run by
  `mdbook test`; Python `>>>` blocks are pytest doctests (blank line before
  the closing fence; print only stable output — shapes, bools, rounded
  values, `np.allclose`).
- **Oracle parity**: numerics that mirror tenax (truncation, contraction
  semantics) are ported *verbatim, quirks included*, and differentially
  tested — see `docs/refs/` for the distilled porting notes. A new deliberate
  deviation gets an entry in `docs/book/src/deviations.md` in the same branch.
- **Errors, not panics**: user-facing failure paths return
  `Result<_, TnError>`; panics are reserved for internal invariant
  violations.

## Unsafe-code policy

`unsafe` is confined to the GEMM FFI bridge call sites
(`crates/tn-core/src/contract.rs`, `crates/tn-core/src/einsum.rs`). Every
`unsafe` block carries a `// SAFETY:` comment justifying the invariants. New
`unsafe` outside these sites needs a strong justification in review.

## Dependency philosophy

Community-standard, well-tested, actively maintained dependencies are
**encouraged** — we would rather stand on faer, matrixmultiply, rand,
proptest and pyo3 than hand-roll their domains. Exceptions are deliberate
forward-looking bets, currently: **cuda-oxide**, **rust-gpu**, and nightly
**`std::autodiff`** — technologies we expect to make prominent feature
improvements possible and are willing to adopt ahead of maturity.
`cargo deny check` enforces license and advisory hygiene.

## Scalar universe

Tensors hold exactly `f32`, `f64`, `Complex32`, `Complex64` — this closed set
is a design decision (see the book's Conventions chapter). Do not add scalar
types or implement the sealed traits downstream.

## License of contributions

Contributions are under [Apache-2.0](LICENSE), like the rest. If you port code from
another project, name it in [NOTICE](NOTICE) with its copyright and license.
