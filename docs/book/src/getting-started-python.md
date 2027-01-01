# Getting Started — Python

The `tnlib` Python module wraps the Rust core via PyO3. Every `>>>` example
in this book is executed by pytest against the built module — printed
behavior is real behavior.

## Set up the environment

We use [uv](https://docs.astral.sh/uv/) to manage a standalone Python ≥ 3.11
(no system Python needed):

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv .venv --python 3.12
```

Then either **build from source into the venv** (development):

```sh
uv pip install --python .venv/bin/python maturin numpy pytest
cd python/tnlib-py && ../../.venv/bin/python -m maturin develop --release
```

or **install the prebuilt wheel** (one abi3 wheel covers all Python ≥ 3.11):

```sh
cd python/tnlib-py && ../../.venv/bin/python -m maturin build --release
uv pip install --python .venv/bin/python target/wheels/tnlib-*.whl
```

## Your first tensor

`tnlib.Tensor` accepts numpy arrays of exactly four dtypes — `float32`,
`float64`, `complex64`, `complex128`:

```python
>>> import numpy as np
>>> import tnlib
>>> a = tnlib.Tensor.from_numpy(np.arange(6.0).reshape(2, 3))
>>> a
Tensor(dtype=f64, shape=[2, 3])
>>> a.shape
(2, 3)
>>> back = a.to_numpy()
>>> np.array_equal(back, np.arange(6.0).reshape(2, 3))
True

```

Anything else is rejected up front rather than silently converted:

```python
>>> tnlib.Tensor.from_numpy(np.zeros(3, dtype=np.int64))
Traceback (most recent call last):
    ...
TypeError: expected a numpy array of dtype float32/float64/complex64/complex128

```

> **Note (v0):** `from_numpy`/`to_numpy` copy their data. Zero-copy views are
> planned but deliberately deferred — see the limitations table in the
> [Introduction](introduction.md).

Continue with [Tensors](tensors.md).
