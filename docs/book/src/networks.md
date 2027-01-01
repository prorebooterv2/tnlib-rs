# Networks: labels, ncon, .net files

Above raw `einsum` sit three network-level APIs (crate `tn-net`), in
increasing declarativeness:

| API | Style |
|---|---|
| `LabeledTensor` + `contract` | tenax/Cytnx-style: shared string labels contract automatically |
| `ncon` | integer bond ids (the tensor-network literature convention) |
| `.net` files + `NetworkBlueprint` | topology as a reusable text template: parse once, fill, launch repeatedly |

## Labeled contraction (In Rust)

Labels are strings (multi-character welcome). Shared labels contract; unique
labels become the output, ordered by first appearance unless you override:

```rust
# extern crate tn_core;
# extern crate tn_net;
use tn_core::Tensor;
use tn_net::{LabeledTensor, contract};

let a = LabeledTensor::new(
    Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap(),
    &["left", "phys"],
).unwrap();
let b = LabeledTensor::new(
    Tensor::from_vec((0..12).map(|x| x as f64).collect(), &[3, 4]).unwrap(),
    &["phys", "right"],
).unwrap();

let c = contract(&[&a, &b], None).unwrap();
assert_eq!(c.labels(), &["left".to_string(), "right".to_string()]);

// Explicit output ordering:
let ct = contract(&[&a, &b], Some(&["right", "left"])).unwrap();
assert_eq!(ct.tensor().shape(), &[4, 2]);

// Relabeling for reuse across contractions:
let a2 = a.relabel(&[("phys", "sigma")]).unwrap();
assert_eq!(a2.labels()[1], "sigma");

// All pairs are renamed at once, so two labels can be exchanged. Each old
// label has to be one of the tensor's:
let swapped = a.relabel(&[("left", "phys"), ("phys", "left")]).unwrap();
assert_eq!(swapped.labels(), &["phys".to_string(), "left".to_string()]);
assert!(a.relabel(&[("left", "x"), ("x", "y")]).is_err());
```

## ncon (In Rust)

Positive ids are contracted bonds (each appears exactly twice, dims must
match); negative ids are open legs, and the output axes are ordered
`-1, -2, …`:

```rust
# extern crate tn_core;
# extern crate tn_net;
use tn_core::{Tensor, matmul};
use tn_net::ncon;

let a = Tensor::<f64>::rand_normal(&[3, 4], 1);
let b = Tensor::<f64>::rand_normal(&[4, 5], 2);
let c = ncon(&[&a, &b], &[&[-1, 1], &[1, -2]]).unwrap();
assert!((&c - &matmul(&a, &b).unwrap()).norm() < 1e-12);

// Partial traces (an id repeated on ONE tensor) are rejected loudly:
let err = ncon(&[&a], &[&[1, 1]]).unwrap_err();
assert_eq!(
    err.to_string(),
    "einsum parse error: bond 1 repeated on one tensor (partial traces unsupported)"
);
```

## .net files (In Rust)

The tenax dialect (Cytnx's `;` in TOUT is tolerated). Parse once, fill
slots, launch — the template pattern for DMRG-style inner loops:

```rust
# extern crate tn_core;
# extern crate tn_net;
use tn_core::Tensor;
use tn_net::NetworkBlueprint;

let mut bp = NetworkBlueprint::new("
## environment · site contraction
A: i, j
B: j, k
TOUT: k, i
").unwrap();

bp.put_tensor("A", Tensor::<f64>::rand_normal(&[2, 3], 1)).unwrap();
bp.put_tensor("B", Tensor::<f64>::rand_normal(&[3, 4], 2)).unwrap();
let out = bp.launch().unwrap();
assert_eq!(out.tensor().shape(), &[4, 2]);
assert_eq!(out.labels(), &["k".to_string(), "i".to_string()]);
```

Rules: a label may appear on at most two tensors; `TOUT:` absent means
"free labels, first-appearance order" while an *empty* `TOUT:` means a
scalar (contract everything). `ORDER:` lines are parsed and name-validated
for tenax/Cytnx compatibility, **but execution always uses the DP-optimal
path planner** — a documented deviation.

## In Python

```python
>>> import numpy as np
>>> import tnlib
>>> rng = np.random.default_rng(0)
>>> a, b = rng.standard_normal((2, 3)), rng.standard_normal((3, 4))

>>> out = tnlib.net_contract(
...     "A: i, j\nB: j, k\nTOUT: k, i",
...     {"A": tnlib.Tensor.from_numpy(a), "B": tnlib.Tensor.from_numpy(b)},
... )
>>> out.shape
(4, 2)
>>> np.allclose(out.to_numpy(), (a @ b).T)
True

>>> m = tnlib.ncon(
...     [tnlib.Tensor.from_numpy(a), tnlib.Tensor.from_numpy(b)],
...     [[-1, 1], [1, -2]],
... )
>>> np.allclose(m.to_numpy(), a @ b)
True

```

Malformed topologies fail at parse time with the offending rule named:

```python
>>> tnlib.net_contract("A: x\nB: x\nC: x", {})
Traceback (most recent call last):
    ...
ValueError: net_contract needs tensors

>>> t = tnlib.Tensor.from_numpy(np.zeros(2))
>>> tnlib.net_contract("A: x\nB: x\nC: x",
...     {"A": t, "B": t, "C": t})
Traceback (most recent call last):
    ...
ValueError: einsum parse error: label "x" appears on 3 tensors (max 2)

```

> **Oracle note:** `net_contract` is differentially tested against tenax's
> `NetworkBlueprint` on identical inputs
> (`python/tnlib-py/tests/test_tenax_oracle.py`) — the two frameworks agree
> to 1e-10 on every fixture topology.
