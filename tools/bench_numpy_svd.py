#!/usr/bin/env python3
"""Time numpy.linalg.svd at the same sizes as crates/tn-linalg/benches/decomp.rs."""
import time

import numpy as np

rng = np.random.default_rng(7)
for n in [512, 1024, 2048]:
    a = rng.standard_normal((n, n))
    np.linalg.svd(a, full_matrices=False)  # warmup
    reps = 5 if n < 2048 else 3
    t0 = time.perf_counter()
    for _ in range(reps):
        np.linalg.svd(a, full_matrices=False)
    dt = (time.perf_counter() - t0) / reps
    print(f"numpy dsvd_{n}: {dt * 1000:.1f} ms")
