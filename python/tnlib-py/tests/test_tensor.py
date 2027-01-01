"""DynTensor numpy I/O roundtrips (M5 Task 2)."""

import numpy as np
import pytest
import tnlib

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]


@pytest.mark.parametrize("dt", DTYPES)
def test_roundtrip_exact(dt):
    rng = np.random.default_rng(1)
    a = rng.standard_normal((2, 3, 4)).astype(dt)
    if np.issubdtype(dt, np.complexfloating):
        a = a + 1j * rng.standard_normal((2, 3, 4)).astype(a.real.dtype)
    t = tnlib.Tensor.from_numpy(a)
    assert t.shape == (2, 3, 4)
    back = t.to_numpy()
    assert back.dtype == dt
    np.testing.assert_array_equal(back, a)


def test_dtype_attr():
    assert tnlib.Tensor.from_numpy(np.zeros(3, dtype=np.float64)).dtype == "f64"
    assert tnlib.Tensor.from_numpy(np.zeros(3, dtype=np.complex128)).dtype == "c128"
    assert tnlib.Tensor.from_numpy(np.zeros(3, dtype=np.float32)).dtype == "f32"
    assert tnlib.Tensor.from_numpy(np.zeros(3, dtype=np.complex64)).dtype == "c64"


def test_reshape_permute_match_numpy():
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    t = tnlib.Tensor.from_numpy(a)
    np.testing.assert_array_equal(t.reshape((6, 4)).to_numpy(), a.reshape(6, 4))
    np.testing.assert_array_equal(
        t.permute((2, 0, 1)).to_numpy(), a.transpose(2, 0, 1)
    )


def test_conj_and_norm():
    z = np.array([[1 + 2j, 3 - 4j]], dtype=np.complex128)
    t = tnlib.Tensor.from_numpy(z)
    np.testing.assert_array_equal(t.conj().to_numpy(), z.conj())
    assert abs(t.norm() - np.linalg.norm(z)) < 1e-12


def test_unsupported_dtype_raises():
    with pytest.raises(TypeError):
        tnlib.Tensor.from_numpy(np.zeros(3, dtype=np.int64))


def test_bad_reshape_raises():
    t = tnlib.Tensor.from_numpy(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        t.reshape((7,))
