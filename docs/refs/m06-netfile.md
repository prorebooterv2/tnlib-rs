# tenax .net dialect + NetworkBlueprint semantics (distilled 2026-09-10)

Source anchors: `tenax/src/tenax/network/netfile.py` (module docstring = format
spec; `parse_netfile` ~L50; `NetworkBlueprint` L339; `_parse_order`),
`tenax/tests/test_netfile.py` (`_make_dense` helper L25 — oracle recipe),
`tenax/src/tenax/contraction/contractor.py:1156` (`contract` semantics).

## .net format (tenax dialect)

```
# comment
TensorA: i, j, k
TensorB: k, l, m
TOUT: i, j, l, m
ORDER: (TensorA, TensorB)
```

Rules (mirror exactly):
- `Name: l1, l2, ...` tensor declaration; duplicate names → error.
- A label may appear on AT MOST TWO tensors (netfile-level rule; error otherwise).
- `TOUT:` output ordering; ABSENT → None (implicit = free labels, first-appearance);
  PRESENT-but-empty → scalar output (contract everything).
- `ORDER: ((A,B),C)` optional pairwise order, parsed + name-validated.
- Comments `#`, blank lines ignored. Labels are multi-char strings.
- Cytnx tolerance (ours): treat `;` in TOUT as `,` (row/col separator).

## NetworkBlueprint lifecycle

parse → `put_tensor(name, tensor)` (KeyError unknown name; ValueError rank
mismatch) → `launch()` → contract via einsum subscripts precomputed from
labels. tenax honors ORDER when given, else opt_einsum "auto".
**Our deviation (documented):** ORDER is parsed + validated for compatibility
but execution always uses our DP-optimal path (≤ any manual order under our
cost model).

## contract(*tensors) semantics (tenax, dense)

Shared labels contract; unique labels → output in FIRST-APPEARANCE order;
`output_labels=` overrides ordering. Hyper-labels (≥3 tensors) legal in
contract() (einsum semantics) but ILLEGAL in .net files.

## ncon (Cytnx-only; standard convention)

Per-tensor integer lists: positive id = contracted bond, must appear EXACTLY
twice (across all tensors, dims equal); negative id = open leg, ids must be
exactly {-1..-k} unique; output axis order = -1, -2, ..., -k. Intra-tensor
repeated positive (partial trace) unsupported → clear error (our einsum has
no traces).

## Oracle differential recipe (shared .venv)

```python
from tenax.core.index import FlowDirection, TensorIndex
from tenax.core.symmetry import U1Symmetry
from tenax.core.tensor import DenseTensor
import jax.numpy as jnp, numpy as np
u1 = U1Symmetry()
idx = lambda dim, lbl: TensorIndex.from_charges(u1, np.zeros(dim, np.int32), FlowDirection.IN, label=lbl)
t = DenseTensor(jnp.array(data_f64), tuple(idx(d, l) for d, l in zip(shape, labels)))
# NetworkBlueprint(src).put_tensor(...).launch() → .todense()? DenseTensor._data via np.asarray(result.data)
```
