# Oracle venv (created M5, 2026-09-10)

`.venv/` at repo root: uv-managed standalone CPython 3.12 hosting BOTH the
tenax oracle and the tnlib bindings (one interpreter → direct cross-checks).

Recreate (tenax is a git submodule since the remote push — fetch it first):
```sh
git submodule update --init tenax
~/.local/bin/uv venv .venv --python 3.12
~/.local/bin/uv pip install --python .venv/bin/python ./tenax pytest maturin hypothesis pytest-cov
```

Quirks:
- tenax's Cython extension builds fine with system gcc 11.5.
- tenax pyproject hardcodes `--cov` addopts → run its tests with `-o addopts=''`
  (or keep pytest-cov installed, as above).
- Smoke check: `cd tenax && ../.venv/bin/python -m pytest tests/test_symmetry.py tests/test_index.py -q -o addopts=''`
  → 162 passed (2026-09-10).
- tnlib dev-install: `cd python/tnlib-py && ../../.venv/bin/python -m maturin develop`
