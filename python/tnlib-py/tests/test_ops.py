"""einsum + linalg differential suite vs numpy (M5 Task 3)."""

import numpy as np
import pytest
import tnlib

T = tnlib.Tensor.from_numpy


def rnd(shape, dt=np.float64, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(shape)
    if np.issubdtype(dt, np.complexfloating):
        a = a + 1j * rng.standard_normal(shape)
    return a.astype(dt)


SIGNATURES = [
    ("ij,jk->ik", [(3, 4), (4, 5)]),
    ("bij,bjk->bik", [(2, 3, 4), (2, 4, 5)]),
    ("ij,ik,il->jkl", [(2, 3), (2, 4), (2, 5)]),
    ("ij->i", [(3, 5)]),
    ("i,j->ij", [(3,), (4,)]),
    ("ab,bc,cd->ad", [(2, 6), (6, 3), (3, 4)]),
]


@pytest.mark.parametrize("dt", [np.float64, np.complex128])
@pytest.mark.parametrize("sig,shapes", SIGNATURES)
def test_einsum_matches_numpy(sig, shapes, dt):
    arrays = [rnd(s, dt, seed=i) for i, s in enumerate(shapes)]
    ours = tnlib.einsum(sig, *[T(a) for a in arrays]).to_numpy()
    theirs = np.einsum(sig, *arrays)
    np.testing.assert_allclose(ours, theirs, atol=1e-12)


def test_matmul_tensordot():
    a, b = rnd((3, 4), seed=1), rnd((4, 5), seed=2)
    np.testing.assert_allclose(
        tnlib.matmul(T(a), T(b)).to_numpy(), a @ b, atol=1e-12
    )
    x = rnd((3, 4, 2), seed=3)
    y = rnd((4, 2, 5), seed=4)
    np.testing.assert_allclose(
        tnlib.tensordot(T(x), T(y), [1, 2], [0, 1]).to_numpy(),
        np.tensordot(x, y, axes=([1, 2], [0, 1])),
        atol=1e-12,
    )


@pytest.mark.parametrize("dt", [np.float64, np.complex128])
def test_svd_qr_eigh_reconstruct_and_values(dt):
    a = rnd((6, 4), dt, seed=5)
    u, s, vh = tnlib.svd(T(a))
    un, sn, vn = u.to_numpy(), s.to_numpy(), vh.to_numpy()
    np.testing.assert_allclose(un @ np.diag(sn) @ vn, a, atol=1e-12)
    np.testing.assert_allclose(sn, np.linalg.svd(a, compute_uv=False), atol=1e-12)

    q, r = tnlib.qr(T(a))
    np.testing.assert_allclose(q.to_numpy() @ r.to_numpy(), a, atol=1e-12)

    h = rnd((5, 5), dt, seed=6)
    h = (h + h.conj().T) / 2
    w, v = tnlib.eigh(T(h))
    wn, vn = w.to_numpy(), v.to_numpy()
    np.testing.assert_allclose(wn, np.linalg.eigvalsh(h), atol=1e-12)
    np.testing.assert_allclose(vn @ np.diag(wn) @ vn.conj().T, h, atol=1e-12)


def test_eig_complex_only():
    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    w, v = tnlib.eig(tnlib.Tensor.from_numpy(x))
    np.testing.assert_allclose(sorted(w.to_numpy().real), [-1.0, 1.0], atol=1e-12)
    wn, vn = w.to_numpy(), v.to_numpy()
    np.testing.assert_allclose(x @ vn, vn @ np.diag(wn), atol=1e-10)
    with pytest.raises(TypeError):
        tnlib.eig(tnlib.Tensor.from_numpy(np.zeros((2, 2))))


def test_svd_truncated_semantics():
    a = rnd((8, 8), seed=7)
    u, s, vh, s_full, err = tnlib.svd_truncated(T(a), max_singular_values=3)
    assert u.shape == (8, 3) and s.shape == (3,) and vh.shape == (3, 8)
    assert s_full.shape == (8,)
    recon = u.to_numpy() @ np.diag(s.to_numpy()) @ vh.to_numpy()
    rel = np.linalg.norm(recon - a) / np.linalg.norm(a)
    assert abs(rel - err) < 1e-10
    # normalize sums kept to one
    _, s2, _, _, _ = tnlib.svd_truncated(T(a), max_singular_values=4, normalize=True)
    assert abs(s2.to_numpy().sum() - 1.0) < 1e-12


def test_error_propagation():
    with pytest.raises(ValueError):
        tnlib.einsum("ij,jk->ik", T(rnd((2, 3))), T(rnd((4, 5))))
    with pytest.raises(ValueError):
        tnlib.matmul(T(rnd((2, 3))), T(rnd((2, 3))))
    with pytest.raises(TypeError):
        tnlib.matmul(T(rnd((2, 3))), T(rnd((3, 2), np.complex128)))
