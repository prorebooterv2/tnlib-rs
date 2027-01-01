# tenax symmetric contraction semantics (distilled 2026-09-10)

Anchors: `tenax/src/tenax/contraction/contractor.py` (`contract` L1156,
`_contract_symmetric` L846 — pre-index blocks by contracted-charge signature,
iterate compatible pairs, ACCUMULATE into output keys;
`_validate_contracted_legs` L766).

- Pairing convention (#834): a leg pair is contractible when flows are
  OPPOSITE and dense `charges()` are ELEMENTWISE EQUAL — what bar()/
  flip_flow() produce. Positional (dense) and by-value (block) pairing then
  agree. `is_dual_of` (negated charges) admits 28/256 wrong configs.
- tenax's strict mode is BLOCK-AWARE (structural refusal restricted to
  populated sectors: 0 false refusals, all 88 wrong configs still refused)
  and OFF by default. **Our deviation: the structural condition
  (opposite flow + equal charges) is enforced ALWAYS.** Stricter than
  necessary (refuses some exact-but-unsanctioned configs); never wrong;
  the sanctioned bar()/flip_flow() workflow always passes. Users hitting a
  refusal normalize with flip_flow.
- Algorithm: index B's blocks by contracted-charge signature; for each
  A-block look up matching signatures; tensordot the dense blocks over the
  contracted axes; out_key = A-free charges ++ B-free charges; ACCUMULATE
  (+=) — distinct contracted charge values feed the same output key.
- Output: free indices of A then free of B (label order overridable →
  transpose). Outer product (no shared labels) is legal.
- Block sub-layouts align automatically BECAUSE charges() are equal:
  within-sector position order is identical on both sides.
- Fermionic contraction needs sign handling → gated to M21 (like
  transpose/dagger).
