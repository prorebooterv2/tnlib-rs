# tnlib-rs: Rust Tensor Network Framework — Evaluation & Phased Plan

## Context

Two frameworks live in this workspace:

- **Cytnx** (`tnlib-rs/Cytnx`) — ~128K ln C++20 + ~17K ln CUDA + 6.8K ln pybind11. Ships *primitives only*: dense/block-sparse `UniTensor`, ~66 linalg ops with per-dtype function-pointer dispatch, Lanczos/Arnoldi via ARPACK, `.net`-file Network contraction engine. **No algorithms in C++** — DMRG/TDVP/iTEBD are Python example scripts. Hairy: Boost `intrusive_ptr` shared-mutable handles, 12-dtype × 66-op × 2-device hand-specialized tables.
- **tenax** (`tnlib-rs/tenax`) — ~75K ln Python on JAX + 2.2K ln Cython, ~93K ln tests validated vs varipeps/ED/literature. Broad algorithms: DMRG/DMRG3S/CBE/iDMRG/iTEBD/TDVP (1D, ~10K ln), TRG/HOTRG/Gilt (2D classical), iPEPS + CTMRG + AD optimization + fermionic PEPS + excitations (~32K ln, the dominant subsystem). Abelian block-sparse `SymmetricTensor` with U1/Zn/Product/FermionParity/FermionicU1 and graded (Koszul-sign) fermionic support.

Goal: evaluate consolidating both into one Rust-native framework, and if worthwhile, plan it as small independently-landable milestones.

**Decisions (locked):** Rust core crate + PyO3/maturin Python bindings · CPU-first with a device abstraction designed in from day one, CUDA later · symmetric (block-sparse) tensors early, autodiff later/descoped · environment sanity + memory safety are goals (prefer pure-Rust deps, FFI behind feature flags).

## Value assessment — verdict: worth it, with one big descope

**The strongest evidence is inside tenax itself**: `tenax/src/tenax/contraction/_cython_blas.pyx` (2,167 ln — fused Lanczos ground solver, DMRG 1/2-site matvecs, block-plan GEMM via `scipy.linalg.cython_blas`) exists because JAX dispatch overhead dominates DMRG inner loops on small symmetric blocks. In Rust, that fast path is *the default execution model*. Likewise, tenax's padded/stacked block linalg + `lax.scan` machinery is purely a workaround for XLA static shapes — plain Rust loops over a block map replace it with nothing.

Gains: one codebase instead of two (which already disagree on duality conventions — see `index.py` #834); memory safety vs Cytnx's intrusive-ptr aliasing; environment sanity vs JAX/XLA churn and CMake+MKL+CUDA builds (`cargo build` / `pip install` with zero system deps by default); the dtype-table explosion replaced by generics over 4 scalar types; perf headroom in the many-small-blocks regime.

**The descope**: tenax's AD-iPEPS half (~32K ln: 44 `custom_vjp` sites, implicit fixed-point differentiation through CTM with GMRES adjoints, Lorentzian-broadened SVD/eigh backward rules, gauge fixing) is **not portable and not attempted**. Instead: port CTMRG *forward* + iPEPS simple update + observables (genuinely useful without gradients); tenax remains the authoritative AD-iPEPS tool indefinitely; a late uncommitted spike evaluates Enzyme vs burn/candle vs hand-derived CTMRG adjoints (decision memo only, off the critical path).

Also lost with JAX: `vmap`, GSPMD multi-GPU sharding, XLA fusion on large dense TRG/HOTRG tensors. Effort honesty: ~25–40 focused sessions through DMRG parity (M13); ~60+ through the full committed roadmap (M21). Third-framework risk is mitigated structurally: every milestone leaves an independently usable, tested artifact, and tenax stays in the loop as oracle.

## Architecture

### Workspace

```
tnlib-rs/
├── Cargo.toml                  # workspace
├── crates/
│   ├── tn-core/       # Scalar trait, Buffer/CoW storage, dense Tensor<T>,
│   │                  # strided views, permute/reshape, einsum + path optimizer
│   ├── tn-linalg/     # decomposition facade (faer default, `lapack` feature),
│   │                  # truncated SVD, LinearOp, Lanczos/Arnoldi/expm/GMRES
│   ├── tn-sym/        # Symmetry enum, TensorIndex, SymmetricTensor, block ops,
│   │                  # block decompositions, (M21) fermionic grading
│   ├── tn-net/        # labeled API: contract(), ncon, .net files
│   ├── tn-alg/        # MPS/MPO, AutoMPO-lite, DMRG/iDMRG/TDVP/iTEBD,
│   │                  # TRG/HOTRG, CTMRG(forward), iPEPS simple update
│   ├── tn-cuda/       # (M20) cudarc backend, feature-gated
│   └── tnlib/         # facade crate
├── python/tnlib-py/   # PyO3 + maturin; DynTensor enum wrappers
│   └── tests/         # pytest differential harness importing tenax as oracle
└── benches/           # criterion micro + macro runner mirroring tenax/benchmarks
```

### Key decisions

- **Dtypes**: generic `Tensor<T: Scalar>` over a **closed set of 4** (f32/f64/Complex32/Complex64; `Scalar` trait à la faer with `type Real`, `conj`, `abs`). Integer/bool tensors descoped — quantum-number charges are plain `i64` metadata outside the scalar system (as in tenax). Runtime dtype appears only at the Python/file-IO boundary via `enum DynTensor` + a `match_dtype!` dispatch macro (polars/arrow pattern). Cytnx's 12×66×2 table disappears via monomorphization.
- **Storage/ownership**: `Tensor<T> { buf: Arc<Buffer<T>>, offset, shape, strides }` — **Arc + copy-on-write** (`Arc::make_mut` on mutation) replaces Cytnx's shared-mutable handles; no aliasing footguns by construction. Plain **strided views** (permute = stride permutation, `.contiguous()` materializes) replace Cytnx's mapper/invmapper. No lifetimes in public tensor types (Arc-backed, keeps PyO3 + algorithm code simple).
- **Device**: runtime enum on the buffer (`Buffer::Cpu(Vec<T>)` / feature-gated `Cuda`) + a narrow object-safe `Backend` trait (gemm, transpose_copy, elementwise, reductions); decompositions dispatch on the buffer variant in `tn-linalg`. NOT a generic type parameter (would infect every signature). **CUDA via `cudarc`** (safe cuBLAS/cuSOLVER/nvrtc wrappers, builds without CUDA installed). **rust-gpu is ruled out** — it targets SPIR-V/graphics, cannot call cuBLAS/cuSOLVER; wrong tool for a BLAS-dominated workload. cuda-oxide/cust add toolchain weight for nothing cudarc lacks.
- **Linalg**: **faer by default** (pure Rust SVD/eigh/eig/QR, ComplexField generics, rayon, near-MKL gemm) = the environment-sanity choice; **opt-in `lapack` feature** (thin lapack-sys FFI) for MKL-class large-χ throughput. All calls behind a one-module facade (absorbs faer API churn; pin version). **Iterative solvers written natively** (no ARPACK): Lanczos + selective reorth, Arnoldi, Krylov expm, GMRES — direct ports of tenax `_krylov.py` / `_cython_blas.pyx` / `_gmres_eager.py`, generic over a `LinearOp` trait working on dense and block vectors alike.
- **Contraction engine**: no mature Rust opt_einsum exists → build a ~1–2K ln component in `tn-core`: TTGT pairwise execution (blocked N-d transpose; HPTT FFI only if benchmarks demand), **DP-optimal path for ≤14 tensors** (all shipped algorithms use <10) + greedy fallback, path cache keyed by (subscripts, dims) mirroring tenax's `PathCache`. References: opt_einsum optimal/greedy, Cytnx `include/search_tree.hpp`. Label-based `contract()`/ncon/`.net` parser (tenax dialect, Cytnx-tolerant) in `tn-net`.
- **SymmetricTensor**: **tenax's semantics, Cytnx's storage shape** — `BTreeMap<BlockKey, Tensor<T>>` vector-of-blocks (tenax's single flat buffer exists only for JAX pytree tracing; without tracing, per-block tensors are simpler + rayon-parallel). Block access behind accessors so a packed layout can arrive later for GPU batched GEMM. `Symmetry` as a closed enum (U1/Zn(u32)/Product/FermionParity/FermionicU1 — fermionic variants declared day one, operations gated until M21). **Port tenax's hard-won invariants verbatim** from `tenax/src/tenax/core/index.py`: sectors sorted-unique-canonical at construction (#734); net charge only via the symmetry, never `sum(flow*q)`; contraction pairs legs by opposite-flow + equal-charges, NOT mathematical duality (#834 — 28/256 configs silently disagree); strict contract validation on by default under debug assertions. `TensorIndex` mirror with `FuseInfo` for reversible fuse/split. Block decompositions: per-sector SVD/QR/eigh + **global** cross-sector singular-value sort matching `tenax.linalg.truncated_svd` exactly (1:1 oracle comparison).
- **Python bindings early (M5, not last)**: PyO3 + maturin + rust-numpy, abi3 wheels; `DynTensor` wrappers; zero-copy numpy views (CoW-aware). **Mirror tenax's Python API surface** (`TensorIndex`, `FlowDirection`, `contract`, `truncated_svd(t, left_labels, right_labels)`, NetworkBlueprint) so tenax tests transfer near-mechanically. Bindings cost ~2–3 sessions and unlock tenax's 93K-ln test suite as a differential oracle for everything after.

## Validation strategy

1. **proptest in Rust** (every `cargo test`): permute/reshape roundtrips; ‖A−USVᴴ‖≤ε reconstructions; einsum ≡ brute-force loops; block charge conservation; fuse∘split=id; and the crown jewel: `todense(contract(A,B)) ≡ contract_dense(todense(A), todense(B))` on random symmetric tensors (the #834 bug class).
2. **Differential harness vs tenax** (pytest in `python/tnlib-py/tests/`; tenax runs locally): dense ops/decompositions (compare singular values elementwise, subspaces gauge-invariantly); symmetric contraction/decomposition on randomized index configs; algorithm-level — DMRG per-sweep energies, iDMRG fixed point, TRG free energy, CTM observables on identical `.npz`-exchanged inputs.
3. **Physics golden values** (independent of both oracles): L=4/6 Heisenberg vs in-test ED (pattern: `tenax/tests/test_dmrg.py`); infinite Heisenberg e₀ = 1/4 − ln 2; critical TFIM e₀ = −4/π; 2D Ising Onsager free energy; iPEPS Heisenberg vs `tests/oracle_varipeps.py` values; fermionic ED references at M21.
- Cytnx as secondary oracle only for `.net` semantics (needs CMake build — use sparingly).
- **Benchmarks**: criterion micro (GEMM, blocked transpose, block-dispatch overhead) from M2 + macro runner accepting tenax's `benchmarks/bench_dmrg.py`/`bench_trg.py` configs; numbers recorded in tracked `benches/RESULTS.md` (faer-vs-MKL tripwire).

## Dependency philosophy (2026-09-10)

Community-standard, well-tested, actively maintained dependencies are
**encouraged**, not merely tolerated — prefer standing on faer, matrixmultiply,
rand, proptest, pyo3 over hand-rolling their domains. Deliberate
forward-looking exceptions (adopt ahead of
maturity where they unlock prominent features): **cuda-oxide**, **rust-gpu**,
and nightly **`std::autodiff`**. Enforcement: `cargo deny check` (licenses +
advisories) in the gate. Consequences for this roadmap: the M20 GPU milestone
must re-evaluate cuda-oxide/rust-gpu alongside cudarc (the M3-era ruling
against rust-gpu predates this policy); the uncommitted AD spike gains nightly
`std::autodiff` as a first-class candidate.

## Roadmap (each milestone lands on its own)

| # | Milestone | Acceptance criteria |
|---|---|---|
| M0 | Bootstrap: `git init`, commit this roadmap as `ROADMAP.md`, workspace + crate skeletons, CI (fmt/clippy/test), `Scalar` + 4 impls, `docs/refs/` scaffolding | builds green; scalar tests; repo committed |
| M1 | Dense tensor core: CoW buffer, strides, permute/contiguous/reshape, elementwise, RNG | proptest roundtrips |
| M2 | GEMM + tensordot (faer/gemm, blocked transpose, TTGT) | ≤1e-12 vs numpy fixtures; criterion baselines |
| M3 | CPU decompositions: svd/qr/eigh/eig facade + truncated SVD (tenax cutoff policies) | reconstruction proptests; SVD bench @1024–4096 vs numpy/MKL recorded |
| M4 | Einsum + path optimizer (DP ≤14 + greedy, path cache) | ≡ brute force; path cost ≤ opt_einsum greedy on fixtures |
| M5 | **PyO3 bindings v0 (early)**: DynTensor, numpy zero-copy, einsum+linalg | wheel builds; pytest dense differential suite passes |
| M6 | Labels + ncon + `.net` parser (tenax dialect) | parses tenax fixtures; parity vs NetworkBlueprint |
| M6b | Repo maturity essentials: licenses, README, CONTRIBUTING/CHANGELOG/COC, crate metadata + MSRV 1.85, CI (bindings/deny/dependabot), oracle-test skip guard, name-availability check | deny green; pytest green with AND without tenax |
| M7 | Symmetry enum + TensorIndex (canonicalization, net_charge; fermionic gated) | ported tenax index tests; #734 proptests |
| M8 | SymmetricTensor core: blocks, validation, from/todense, permute, fuse/split, flip_flow | todense parity vs tenax; conservation proptest |
| M9 | Symmetric contraction (opposite-flow+equal-charge pairing, strict validation) | densify-parity proptest (#834); parity vs tenax contract |
| M10 | Block decompositions + global truncation | parity vs `tenax.linalg.truncated_svd` (values + sector dims) |
| M11 | LinearOp + Lanczos/Arnoldi/Krylov-expm/GMRES (dense + block vectors) | eigenpairs vs dense eigh ≤1e-10; expm vs reference |
| M12 | MPS/MPO + AutoMPO-lite (1/2-site + long-range terms, spin ops) | MPO→dense ≡ ED Hamiltonian L≤8; canonical invariants |
| M13 | **DMRG** 1+2-site, fused matvecs after `_cython_blas.pyx` plans; dense then symmetric | L=4/6 ≡ ED ≤1e-8; L=32 ≡ tenax ≤1e-8; bench vs tenax Cython recorded |
| M14 | iTEBD + TDVP (Trotter gates, Krylov expm) | TFIM e₀ vs −4/π; TDVP quench vs tenax |
| M15 | iDMRG (GMRES environments) | e₀ vs 1/4−ln2; parity vs tenax |
| M16 | TRG/HOTRG (2D Ising) | free energy vs Onsager ≤1e-6 at 3 temps |
| M17 | CTMRG forward (no AD): directional CTM, rdm/observables | observables ≡ tenax on identical npz inputs |
| M18 | iPEPS simple update + CTM evaluation | 2D Heisenberg e/site ≡ tenax at same (D, χ) |
| M19 | Bindings v1 + docs + abi3 wheels + examples | wheels build; examples run end-to-end |
| M20 | CUDA backend (cudarc: cuBLAS/cuSOLVER/nvrtc kernels) | DMRG/TRG GPU≡CPU parity; speedup recorded |
| M21 | Fermionic tensors (Koszul signs; refs: tenax `_koszul_sign`, Cytnx `BlockFermionicUniTensor.cpp`) | ported fermionic ED tests; t-V SU vs tenax |
| M22 | Ecosystem comparison: feature matrix vs most-downloaded crates.io TN crates → gap-closing plan (post-iteration) | comparison memo + prioritized follow-ups |
| — | (Uncommitted spike) AD assessment: Enzyme / burn-candle / hand-derived CTM adjoints / nightly std::autodiff | decision memo only |

**Explicitly out of scope** (add-on milestones only if wanted after M18): DMRG3S/CBE, split-CTM/C4v/honeycomb CTM variants, iPESS, excitations, AutoMPO compression, GSPMD-style multi-GPU, VUMPS (absent in both sources), SU(2)/non-abelian (stub in both sources).

## Risk register

| Risk | L/I | Mitigation |
|---|---|---|
| faer slower than MKL on large SVD (χ≥2048) | M/M | facade + `lapack` feature; measure at M3; accept ≤2× for v0 |
| faer API churn | H/L | pin version; one facade module |
| Path-optimizer quality | L/M | <10-tensor networks → DP is exact; M4 AC comparison |
| Fermionic sign correctness | M/H | deferred to M21 on stable core; tenax ED differentials; involution proptests |
| Scope creep from 32K-ln AD-iPEPS | H/H | descoped by decision; tenax stays authoritative; spike uncommitted |
| Blocked-transpose perf (HPTT gap) | M/M | criterion from M2; opt-in HPTT FFI only if numbers demand |
| PyO3 4-way enum duplication | M/L | `match_dtype!` macro; thin py layer |
| rayon × BLAS thread oversubscription (`lapack` feature) | M/L | single-threaded BLAS + rayon-outer as documented default |
| Third-framework abandonment | M/H | every milestone independently useful; differential harness = one pytest command |

**Web-checks deferred to their milestones**: faer current version + complex general-eig completeness (M3); crates.io einsum re-scan (M4); PyO3/rust-numpy version pair (M5); cudarc cuSOLVER coverage (M20).

## Key reference files

- `tenax/src/tenax/core/index.py` — TensorIndex/flow invariants (#734/#834/#799) to port verbatim
- `tenax/src/tenax/core/tensor.py` — SymmetricTensor semantics, Koszul-sign reference
- `tenax/src/tenax/contraction/_cython_blas.pyx` — blueprint for Rust DMRG matvec/Lanczos (M11/M13)
- `tenax/src/tenax/linalg.py` — truncation semantics to match for oracle parity
- `tenax/tests/test_dmrg.py`, `tenax/design/cytnx_vs_tenax.md` — ED-comparison pattern; API mapping
- `Cytnx/include/search_tree.hpp`, `Cytnx/include/Network.hpp` — contraction-order optimizer + `.net` reference
- `Cytnx/src/BlockFermionicUniTensor.cpp` — fermionic sign bookkeeping cross-check (M21)

## Verification (per milestone)

Every milestone lands with: `cargo fmt --check && cargo clippy && cargo test` green (clippy run BARE, never piped); the milestone's proptest/differential AC passing (`pytest python/tnlib-py/tests` for M5+); benchmark numbers appended to `benches/RESULTS.md` where the AC says so. The differential harness against locally-installed tenax (`.venv/`, recipe in `docs/refs/m05-oracle-venv.md`) is the standing end-to-end check from M5 onward.

**Executable-docs gate (since M5b):** `./tools/check_docs.sh` green — every Rust block and Python doctest in `docs/book/` is executed. Standing rule: a milestone that adds or changes public API must update the affected book chapters in the same branch; new behavior ships with documented, executed examples or the gate fails.
