# tenax symmetry.py + index.py semantics (distilled 2026-09-10)

Anchors: `tenax/src/tenax/core/symmetry.py` (BaseSymmetry L29, flow_charge
L110, canonicalize L151, net_charge L249, U1 L313, Zn L365, FermionParity
L471, FermionicU1 L545, ProductSymmetry L641), `core/index.py` (FlowDirection
L29, FuseInfo L50, TensorIndex L73, __post_init__ canonicalize-merge L116,
from_charges L165, dual L251, flip_flow L289, is_dual_of L332).

## Symmetry operations (all abelian; charges are integers)

| | fuse | dual | identity | canonicalize | n_values | parity |
|---|---|---|---|---|---|---|
| U1 | a+b | -q | 0 | id (width-preserving) | None | — |
| Zn(n) | (a+b)%n → [0,n) | (-q)%n | 0 | q%n (numpy %: result in [0,n) even for negatives) | n | — |
| FermionParity | (a+b)%2 | q (self-dual) | 0 | q%2 | 2 | q%2 |
| FermionicU1 | a+b | -q | 0 | id | None | grading(q), default \|q\|%2 |
| Product(s1,s2) | componentwise via decode/encode | componentwise | encode(id1,id2) | componentwise | n1*n2 or None | (p1+p2)%2 |

- **Product bit-packing** (mirror EXACTLY for fixture parity):
  `encode(q1,q2) = (i16(q2) << 16) | (i16(q1) & 0xFFFF)` as i32; decode via
  i16 reinterpretation (sign-extending). Components limited to i16 range.
  **No nesting** (constructor error). exchange_sign via combined parity.
- **flow_charge(flow, q)**: q if IN(+1) else dual(q). The ONLY sanctioned
  flow weighting — `flow * q` is wrong for Zn pre-reduction and meaningless
  for packed Product charges (#734). Involution only on canonical reps.
- **net_charge(charges, flows)**: seed with identity(), fuse flow-weighted
  charges left-to-right. Seeding matters: rank-1 OUT leg must canonicalize
  (#733). Conservation: net_charge == identity. NOT Σ flow·q (#734).
- **#799**: accumulate in i64; never truncate width mid-computation. (Rust:
  charges are i64 everywhere; Product packs into the low 32 bits.)
- Fermionic extras: exchange_sign(a,b) = 1-2·(p(a)·p(b)), twist = (-1)^p.
  Arithmetic is trivial + testable now; Koszul sign APPLICATION stays M21.

## TensorIndex

Fields: symmetry, sectors (SORTED UNIQUE CANONICAL, i32 in tenax), mults,
flow (IN=+1/OUT=-1), label, fuse_info (parents + fused_flow, set by
tensor-level fuse in M8), charges_cache (dense order from from_charges).

- **Construction repair (#734)**: canonicalize sectors; if already canonical
  AND strictly sorted → done; else np.unique + scatter-add multiplicities.
  Repairs dual()'s unmerged output too. Sorted is load-bearing:
  multiplicity/sector_offset/has_sector use binary search.
- **from_charges**: canonicalize dense charges FIRST (elementwise, order
  preserved), derive sectors via unique+counts, cache the dense array.
- **charges()**: cache if present else repeat(sectors, mults) (sorted).
- **dual()**: dual+re-sort sectors (post_init merges), flow flipped, cache
  dualized+canonicalized. Drops fuse_info (not propagated!).
- **flip_flow()**: flow flipped, charges IDENTICAL, keeps fuse_info + cache.
  This is the contraction convention (#834): contractible = opposite flows +
  EQUAL charges. `is_dual_of` (opposite flow + dual charges, dense-order
  compare) is NOT the contraction predicate — 28/256 configs disagree.
- **compatible_with**: same symmetry type + same dim + opposite flow (loose).
- **__eq__**: symmetry equal AND dense charges() equal (CACHE-SENSITIVE:
  from_charges order participates) AND flow AND label. Mirror this.
- relabel/flip_flow preserve cache + fuse_info; dual preserves only cache.
