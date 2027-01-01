"""M6 oracle parity: tnlib.net_contract vs tenax NetworkBlueprint.

Both frameworks receive IDENTICAL numpy float64 data through the same .net
topology; outputs must agree to 1e-10. Recipe: docs/refs/m06-netfile.md.
"""

import numpy as np
import pytest
import tnlib

# importorskip on a DOTTED module: a bare `import tenax` false-positives as an
# empty namespace package when the cwd contains the tenax/ reference repo.
pytest.importorskip("jax", reason="tenax oracle stack not installed (dev-only)")
pytest.importorskip(
    "tenax.core.tensor", reason="tenax oracle not installed (dev-only)"
)

import jax.numpy as jnp  # noqa: E402  (guarded by importorskip above)
from tenax.core.index import FlowDirection, TensorIndex  # noqa: E402
from tenax.core.symmetry import U1Symmetry  # noqa: E402
from tenax.core.tensor import DenseTensor  # noqa: E402
from tenax.network.netfile import NetworkBlueprint  # noqa: E402

_U1 = U1Symmetry()


def _tenax_dense(data: np.ndarray, labels: tuple[str, ...]) -> DenseTensor:
    indices = tuple(
        TensorIndex.from_charges(
            _U1, np.zeros(dim, dtype=np.int32), FlowDirection.IN, label=lbl
        )
        for dim, lbl in zip(data.shape, labels)
    )
    return DenseTensor(jnp.asarray(data, dtype=jnp.float64), indices)


NETS = [
    # (net source, {name: (shape, labels)})
    (
        "A: i, j\nB: j, k\nTOUT: k, i",
        {"A": ((2, 3), ("i", "j")), "B": ((3, 4), ("j", "k"))},
    ),
    (
        "A: i, j\nB: j, k",  # implicit TOUT
        {"A": ((2, 3), ("i", "j")), "B": ((3, 4), ("j", "k"))},
    ),
    (
        "V: i\nW: i\nTOUT:",  # explicit scalar
        {"V": ((5,), ("i",)), "W": ((5,), ("i",))},
    ),
    (
        # 4-tensor ring with two open legs
        "A: a, b\nB: b, c\nC: c, d\nD: d, e\nTOUT: a, e",
        {
            "A": ((2, 3), ("a", "b")),
            "B": ((3, 4), ("b", "c")),
            "C": ((4, 3), ("c", "d")),
            "D": ((3, 2), ("d", "e")),
        },
    ),
]


@pytest.mark.parametrize("source,slots", NETS)
def test_net_contract_matches_tenax(source, slots):
    rng = np.random.default_rng(20260910)
    arrays = {name: rng.standard_normal(shape) for name, (shape, _) in slots.items()}

    ours = tnlib.net_contract(
        source, {n: tnlib.Tensor.from_numpy(a) for n, a in arrays.items()}
    ).to_numpy()

    bp = NetworkBlueprint(source)
    for name, (_, labels) in slots.items():
        bp.put_tensor(name, _tenax_dense(arrays[name], labels))
    theirs = np.asarray(bp.launch().todense())

    assert ours.shape == theirs.shape
    np.testing.assert_allclose(ours, theirs, atol=1e-10)


def test_ncon_basic():
    rng = np.random.default_rng(7)
    a, b = rng.standard_normal((3, 4)), rng.standard_normal((4, 5))
    out = tnlib.ncon(
        [tnlib.Tensor.from_numpy(a), tnlib.Tensor.from_numpy(b)],
        [[-1, 1], [1, -2]],
    )
    np.testing.assert_allclose(out.to_numpy(), a @ b, atol=1e-12)
    with pytest.raises(ValueError):
        tnlib.ncon([tnlib.Tensor.from_numpy(a)], [[1, 1]])
