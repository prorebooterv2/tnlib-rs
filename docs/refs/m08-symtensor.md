# tenax SymmetricTensor semantics (distilled 2026-09-10)

Anchors: `tenax/src/tenax/core/tensor.py` (SymmetricTensor L600, key
canonicalization L645, _validate L746, zeros L862, random_normal_np L930,
from_dense L967, todense L1067, conj/dagger/bar L1090-1144, transpose L1145,
_compute_valid_blocks L162, _block_slices L247);
`tenax/src/tenax/algorithms/_tensor_utils.py` (fuse_indices L98,
_fused_charge_array L178 = THE single charge-arithmetic site of fusion,
_compute_fused_charges L273, split_index L506).

## Storage + invariants

- blocks: key = tuple of ONE CANONICAL representative charge per leg; value =
  dense block of shape (mult_leg0(q0), ..., multN(qN)).
- Key canonicalization at construction (#733/#799): canonicalize each key;
  a COLLISION of two written representatives is an ERROR, never a merge.
- Validation: every key conserves — net_charge(zip(key, flows)) == identity.
- Valid-block enumeration (zeros/random): incremental fused-charge
  propagation over legs 0..n-2, then CLOSED FORM for the last leg:
  q_last = flow_charge(flow_last, fuse(target, dual(partial))). Skip blocks
  with any zero dimension. (#734: never integer algebra on packed charges.)

## Dense layout convention (from_dense/todense)

Per leg, per charge q: mask = positions where idx.charges() == q (the DENSE
cache order!). Block (q0..qn) = data[ix_(mask0...maskn)] gather; todense
scatters back. from_dense errors when |elements outside all valid blocks| >
tol (tol=inf disables).

## Ops

- conj: conj data only. bar: conj data + flip_flow ALL indices, keys/blocks
  unchanged (contraction convention).
- dagger: conj + dual ALL indices + dual keys + fermionic super-sign
  (-1)^{Σ_{i<j} p_i p_j} on each block.
- transpose(axes): permute indices, keys, block arrays; FERMIONIC adds
  Koszul sign per block from (parities, axes).
- add/sub: indices must match; union of keys, missing treated as zeros
  (tenax __add__ — verify at port time if needed; M8 requires equal-index).

## Leg fusion (a, b → one leg at position min(a,b))

- Dense route: perm = other[:a] + [a, b] + other[a:] (a=min after sort),
  transpose, reshape merging at a.
- Fused charge (THE formula):
  q_f = canonicalize(flow_charge(fused_flow, fuse(flow_charge(flow_a, qa),
        flow_charge(flow_b, qb)))), pairs in i*db + j (row-major) order over
  the parents' DENSE charges.
- Fused TensorIndex: sectors/mults from unique(fused charges); FuseInfo =
  (parent_a, parent_b, fused_flow); dense cache = fused charge array.
- split_index(axis): requires fuse_info; recompute expected fused charges
  from parents + RECORDED fused_flow (robust to later flip_flow); if the
  fused leg's dense charges differ → (tenax: stable-argsort unpermute;
  ours: error). Reshape axis into (dim_a, dim_b), restore parent indices.

## Rust port decisions (M8)

- Storage: BTreeMap<Vec<i64>, Tensor<T>> (deterministic order; vector-of-
  blocks per plan — flat buffer was a JAX-pytree artifact).
- fuse/split via the DENSE ROUTE (todense → manipulate → from_dense):
  mathematically identical (same fused index + same layout ⇒ same blocks);
  block-level fast path deferred until DMRG profiling demands it.
- Fermionic gating: transpose/dagger on fermionic symmetries → Backend
  error "fermionic sign application lands in M21"; bar/conj work for all.
- RNG: our seeded scheme (seed + block ordinal); data parity with tenax is
  established via from_dense on shared numpy arrays, not shared RNG.
