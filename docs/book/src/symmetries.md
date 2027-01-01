# Symmetries

Quantum-number conservation is what makes large-scale tensor-network
calculations tractable: a U(1)- or Z\_n-symmetric tensor is block-sparse,
and only charge-conserving blocks are stored or touched. Crate `tn-sym`
provides the foundations and the block-sparse `SymmetricTensor` built on them.

The semantics are ported **verbatim from tenax** — including its documented
hard-won invariants — and verified against tenax-computed fixtures
(`crates/tn-sym/tests/tenax_fixtures.rs`).

## Symmetry groups

`Symmetry` is a closed enum: `U1`, `Zn(n)`, `FermionParity`, `FermionicU1`,
and two-factor `Product`s with bit-packed charges. All charges are `i64`.

```rust
# extern crate tn_sym;
use tn_sym::Symmetry;

let u1 = Symmetry::U1;
assert_eq!(u1.fuse(2, 3), 5);
assert_eq!(u1.dual(2), -2);

// Z_n reduces into [0, n) — including negative inputs:
let z3 = Symmetry::Zn(3);
assert_eq!(z3.fuse(2, 2), 1);
assert_eq!(z3.canonicalize(-1), 2);

// Products pack two i16 component charges into one value:
let p = Symmetry::product(Symmetry::FermionParity, Symmetry::U1).unwrap();
let q = Symmetry::product_encode(1, -3);
assert_eq!(Symmetry::product_decode(q), (1, -3));
assert_eq!(p.dual(q), Symmetry::product_encode(1, 3));

// Fermionic groups carry a grading:
assert!(p.is_fermionic());
assert_eq!(p.exchange_sign(q, q), -1); // odd × odd
```

## Conservation is a group law, not integer arithmetic

A block is valid when fusing each leg's *flow-weighted* charge yields the
identity. `Σ flow·q` is **not** that law — it happens to work for U(1),
and silently fails for Z\_n and packed products:

```rust
# extern crate tn_sym;
use tn_sym::{Flow, Symmetry};

let z3 = Symmetry::Zn(3);
// naive Σ flow·q = 1 - 2 = -1; the group answer:
assert_eq!(z3.net_charge(&[(1, Flow::In), (2, Flow::Out)]), 2);
assert!(!z3.is_conserved(&[(1, Flow::In), (2, Flow::Out)], None));
assert!(z3.is_conserved(&[(1, Flow::In), (1, Flow::Out)], None));
```

## TensorIndex

One leg's quantum-number metadata: sorted-unique-canonical charge sectors
with multiplicities, a `Flow` (IN/OUT), and a label. Every constructor
*repairs* non-canonical input — two representatives of one sector (like
`-1` and `1` under Z₂) can never coexist, because charge equality is how
blocks get paired during contraction:

```rust
# extern crate tn_sym;
use tn_sym::{Flow, Symmetry, TensorIndex};

let idx = TensorIndex::new(Symmetry::Zn(2), vec![-1, 1, 0], vec![2, 3, 4], Flow::In, "z").unwrap();
assert_eq!(idx.sectors(), &[0, 1]);          // -1 canonicalized and merged into 1
assert_eq!(idx.multiplicities(), &[4, 5]);   // 2 + 3
assert_eq!(idx.dim(), 9);

// from_charges preserves the dense basis ordering for dense↔block round-trips:
let leg = TensorIndex::from_charges(Symmetry::U1, &[1, -1, 0, 1], Flow::In, "m").unwrap();
assert_eq!(leg.sectors(), &[-1, 0, 1]);
assert_eq!(leg.charges(), vec![1, -1, 0, 1]);
```

## Two flips, one warning

There are two ways to reverse a leg, and confusing them is the classic
block-sparse bug (tenax measured 28/256 configurations where it silently
changes answers):

- **`flip_flow()`** — flow reversed, charges *identical*. This is the
  **contraction convention**: two legs are contractible iff opposite flows
  and equal charges.
- **`dual()`** — flow reversed, charges *negated* (mathematical duality).
  Correct for daggers/adjoints, **unsound as a contraction predicate**.

```rust
# extern crate tn_sym;
use tn_sym::{Flow, Symmetry, TensorIndex};

let a = TensorIndex::from_charges(Symmetry::U1, &[0, 2], Flow::In, "x").unwrap();
// The charge set {0, 2} is asymmetric, so the two conventions visibly differ:
assert_eq!(a.flip_flow().sectors(), &[0, 2]);   // contractible with `a`
assert_eq!(a.dual().sectors(), &[-2, 0]);       // mathematical dual
assert!(a.is_dual_of(&a.dual()));
assert!(!a.is_dual_of(&a.flip_flow()));
```

## SymmetricTensor: block-sparse storage

`SymmetricTensor<T>` stores only the charge-conserving blocks; each block's
shape comes from the per-leg sector multiplicities. Constructors enumerate
valid blocks for you, and every constructor validates conservation:

```rust
# extern crate tn_core;
# extern crate tn_sym;
use tn_sym::{Flow, Symmetry, SymmetricTensor, TensorIndex};

let indices = vec![
    TensorIndex::from_charges(Symmetry::U1, &[0, 1, 1], Flow::In, "a").unwrap(),
    TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::Out, "b").unwrap(),
];
let t = SymmetricTensor::<f64>::zeros(indices).unwrap();
// only (0,0) and (1,1) conserve U(1) charge here:
assert_eq!(t.block_keys(), vec![vec![0, 0], vec![1, 1]]);
assert_eq!(t.block(&[1, 1]).unwrap().shape(), &[2, 1]);
```

Dense round-trips follow each leg's *dense charge order*, so a tensor built
from dense data slots every element into the right block — and anything
outside a valid sector is rejected loudly:

```rust
# extern crate tn_core;
# extern crate tn_sym;
use tn_core::Tensor;
use tn_sym::{Flow, Symmetry, SymmetricTensor, TensorIndex};

let indices = vec![
    TensorIndex::from_charges(Symmetry::U1, &[0, 1, 1], Flow::In, "a").unwrap(),
    TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::Out, "b").unwrap(),
];
let dense = Tensor::from_vec(vec![5.0, 0.0, 0.0, 6.0, 0.0, 7.0], &[3, 2]).unwrap();
let t = SymmetricTensor::from_dense(&dense, indices.clone(), 1e-12).unwrap();
assert!((&t.todense() - &dense).norm() < 1e-14);

// a value in a forbidden sector is an error, not silent data loss:
let bad = Tensor::from_vec(vec![5.0, 9.0, 0.0, 6.0, 0.0, 7.0], &[3, 2]).unwrap();
assert!(SymmetricTensor::from_dense(&bad, indices, 1e-12).is_err());
```

Legs fuse and split losslessly (`fuse_indices` records the parents in
`FuseInfo` so `split_index` can reverse it):

```rust
# extern crate tn_sym;
use tn_sym::{Flow, Symmetry, SymmetricTensor, TensorIndex, fuse_indices, split_index};

let t = SymmetricTensor::<f64>::rand_normal(vec![
    TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::In, "a").unwrap(),
    TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::In, "b").unwrap(),
    TensorIndex::from_charges(Symmetry::U1, &[0, 1, 2], Flow::Out, "c").unwrap(),
], 7).unwrap();

let f = fuse_indices(&t, 0, 1, "ab", Flow::In).unwrap();
assert_eq!(f.indices()[0].sectors(), &[0, 1, 2]);       // fused charge sectors
assert_eq!(f.indices()[0].multiplicities(), &[1, 2, 1]);
let back = split_index(&f, 0).unwrap();
assert!((&back.todense() - &t.todense()).norm() < 1e-12);
```

Two current limits, both deliberate: fermionic `transpose`/`dagger`/fusion
are gated until the Koszul-sign milestone (M21) — `bar` and `conj` work for
all symmetries — and fuse/split run through a dense round-trip
(correctness-first; the block-level fast path arrives with DMRG profiling).
All of this is parity-tested against tenax-computed fixtures.

## Contracting symmetric tensors

`tn_sym::contract` pairs legs by shared label, matches blocks by charge
value, and accumulates — only compatible sector pairs are ever touched.
The pairing rule is enforced **always**: contracted legs need opposite
flows and elementwise-equal charges (what `flip_flow`/`bar` produce).
This is stricter than tenax's opt-in check, and deliberately so — the
configurations it refuses are exactly the ones where block-sparse and
dense contraction silently disagree:

```rust
# extern crate tn_core;
# extern crate tn_sym;
use tn_sym::{Flow, Symmetry, SymmetricTensor, TensorIndex, contract};
use tn_core::tensordot;

let a = SymmetricTensor::<f64>::rand_normal(vec![
    TensorIndex::from_charges(Symmetry::U1, &[0, 1, 1], Flow::In, "i").unwrap(),
    TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::Out, "k").unwrap(),
], 1).unwrap();

// Sanctioned: share the leg via flip_flow (charges equal, flow reversed).
let b = SymmetricTensor::<f64>::rand_normal(vec![
    a.indices()[1].flip_flow(),
    TensorIndex::from_charges(Symmetry::U1, &[-1, 0, 1], Flow::Out, "j").unwrap(),
], 2).unwrap();

let c = contract(&a, &b, None).unwrap();
// Block-sparse result ≡ dense contraction of the densified operands:
let dense = tensordot(&a.todense(), &b.todense(), &[1], &[0]).unwrap();
assert!((&c.todense() - &dense).norm() < 1e-12);

// Unsanctioned: dual() negates charges — refused loudly, not silently wrong.
let bad = SymmetricTensor::<f64>::rand_normal(vec![
    a.indices()[1].dual(),
    TensorIndex::from_charges(Symmetry::U1, &[0], Flow::Out, "j").unwrap(),
], 3).unwrap();
assert!(contract(&a, &bad, None).is_err());
```

This equivalence — `todense(contract(A, B)) ≡ tensordot(todense(A),
todense(B))` — is property-tested across random symmetries and
differentially tested against tenax's own `contract()` on identical data.

## Block-sparse truncated SVD

`svd_sym` is the tensor-network workhorse: matricize over a label
partition, decompose **each charge sector independently**, then truncate
**globally** — the largest singular values are kept regardless of sector
("democratic" truncation, which minimizes the 2-norm error and is the
standard choice for ground-state DMRG). The bond that stitches `U` and
`Vh` back together carries the kept sectors' charges and is contractible
by construction:

```rust
# extern crate tn_core;
# extern crate tn_linalg;
# extern crate tn_sym;
use tn_linalg::TruncationSpec;
use tn_sym::{Flow, Symmetry, SymmetricTensor, TensorIndex, svd_sym};

let t = SymmetricTensor::<f64>::rand_normal(vec![
    TensorIndex::from_charges(Symmetry::U1, &[0, 1], Flow::In, "a").unwrap(),
    TensorIndex::from_charges(Symmetry::U1, &[0, 1, 1], Flow::In, "b").unwrap(),
    TensorIndex::from_charges(Symmetry::U1, &[0, 1, 2, 2], Flow::Out, "c").unwrap(),
], 1).unwrap();

let spec = TruncationSpec { max_singular_values: Some(3), ..Default::default() };
let r = svd_sym(&t, &["a", "b"], &["c"], "bond", &spec).unwrap();

assert_eq!(r.s.len(), 3);                       // kept values, descending
let bond = r.u.indices().last().unwrap();
assert_eq!(bond.dim(), 3);                      // χ = 3 across ALL sectors
assert_eq!(bond.flow(), Flow::Out);             // U: (a, b, bond OUT)
assert_eq!(r.vh.indices()[0].flow(), Flow::In); // Vh: (bond IN, c)
assert_eq!(r.vh.indices()[0].charges(), bond.charges()); // contractible
assert!(r.truncation_err >= 0.0);
assert_eq!(r.s_full.len() >= r.s.len(), true);  // full spectrum kept for diagnostics
```

`qr_sym` uses the same sector machinery without truncation (per-sector thin
QR) — the canonicalization workhorse for MPS algorithms. Both are
parity-tested against `tenax.linalg` on identical data: full spectra, kept
spectra, bond sector tables, and truncated reconstructions all agree.
Sector-resolved `eigh` is deferred until observables need it.
