# tenax block-sparse truncated SVD semantics (distilled 2026-09-10)

Anchors: `tenax/src/tenax/linalg.py` — `_group_blocks_by_bond_charge` L129
(bond charge q = net_charge of LEFT legs, flow-weighted), sector assembly
L280-400 (per sector: block matrix with rows = left subkeys in first-seen
order over sorted block iteration, sizes = products of multiplicities),
global merge + truncation L420-455 (all (value, q, idx) sorted DESCENDING;
M3 policy for n_keep), reassembly L560-640.

Reassembly (no base_charges — JAX-tracing artifact, skipped):
- kept = first n_keep pairs in GLOBAL DESCENDING order.
- bond_charges = [q of kept] in that global order (NOT charge-sorted) →
  `TensorIndex::from_charges(bond_charges, OUT)` for U's last leg,
  `(bond_charges, IN)` for Vh's first leg — dense caches carry the global
  order; sector tables canonicalize.
- s_final in global order; normalize ⇒ divide by SUM.
- U block key = left_subkey ++ (q,), value = U_q[:, kept cols of q in global
  order] rows split per left_subkey, reshaped (left mults..., n_q).
- Vh block key = (q,) ++ right_subkey, shape (n_q, right mults...).
- Sector iteration order: tenax dict = sorted block keys ⇒ our BTreeMap
  matches; global-sort ties therefore align.
- Returns (U, s_final, Vh, s_full); truncation_err from the M3 walk.

QR (`_qr_symmetric` L1350): same grouping/assembly; per-sector thin QR; no
truncation (k_q = min(rows_q, cols_q)); Q bond OUT / R bond IN.

Rust port (M10): svd_sym + qr_sym in `crates/tn-sym/src/decomp.rs`, reusing
`tn_linalg::{svd, qr, truncate_spectrum}`. eigh_sym DEFERRED until
observables need it. Fermionic gated (matricization needs Koszul signs).
Internal cross-check: s_full must equal the dense singular values of the
matricized `todense()` — sector completeness in one assertion.
