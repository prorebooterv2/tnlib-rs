# tenax truncation semantics (distilled from tenax/src/tenax/linalg.py @ 2026-09-09)

Source anchors: dense n_keep logic `linalg.py:440-455` (mirrored at `:1080-1093`),
public API + docstring `linalg.py:1773-1830`, normalize `:570,:890,:1109`.

## Public dense API shape (mirrored at M5/M10 for oracle parity)

`svd(tensor, left_labels, right_labels, new_bond_label="bond", max_singular_values=None, max_truncation_err=None, normalize=False)`
→ `(U, s_truncated, Vh, s_full)`; U labels = (left..., bond), Vh = (bond, right...);
`s_full` = ALL singular values descending (len = min(m,n)) so callers can compute
truncation error without a second SVD.

## Truncation policy (exact algorithm — mirror verbatim, quirks included)

Given all singular values sorted **descending** (`sv[0] >= sv[1] >= ...`, n_total of them):

1. `n_keep = n_total` initially.
2. If `max_truncation_err` is Some(err) and n_total > 0:
   - `total_sq = Σ sv_i²` (over ALL); if `total_sq > 0`:
   - walk `i` from `n_total-1` down to `1`, accumulating `trunc_sq += sv[i]²`;
     at the FIRST i where `trunc_sq / total_sq > err²`, set `n_keep = i + 1` and stop.
   - **Quirk**: if the walk finishes with the budget never exceeded (even the whole
     tail fits), `n_keep = n_total` — i.e. keep EVERYTHING, not the minimum.
     (Python for-else; do not "fix" this — DMRG oracle parity depends on it.)
   - `err` is RELATIVE 2-norm: bound on `sqrt(Σ_discarded σ² / Σ_all σ²)`.
3. If `max_singular_values` is Some(chi): `n_keep = min(n_keep, chi)`.
4. Clamp: `n_keep = max(1, min(n_keep, n_total))` — never returns an empty spectrum.
5. `normalize=true`: divide kept σ by `sum(kept σ)` (sum-to-1, NOT 2-norm), only
   when the sum is > 0.

Symmetric (M10) addendum: per-sector SVDs, global merge+sort, same policy; the
`base_charges` static-allocation path is a JAX-tracing artifact — skip in Rust.
