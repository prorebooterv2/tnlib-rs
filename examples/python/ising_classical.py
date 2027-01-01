#!/usr/bin/env python3
"""2D classical Ising: free energy (TRG/HOTRG vs Onsager) and spontaneous
magnetization (CTMRG vs Yang)."""
import math

import numpy as np
import tnlib

for beta in (1 / 3, 0.5):
    t = tnlib.ising_tensor(beta)
    f_exact = tnlib.ising_free_energy_exact(beta)
    f_trg = -tnlib.trg_log_z(t, max_bond_dim=16, num_steps=30) / beta
    f_hotrg = -tnlib.hotrg_log_z(t, max_bond_dim=16, num_steps=30) / beta
    print(f"beta={beta:.4f}: f_TRG={f_trg:.8f} f_HOTRG={f_hotrg:.8f} Onsager={f_exact:.8f}")

beta = 0.5  # below T_c: ordered phase
spins = np.array([1.0, -1.0])
q = np.exp(beta * np.outer(spins, spins))
w, v = np.linalg.eigh(q)
sq = v @ np.diag(np.sqrt(np.maximum(w, 0))) @ v.T
imp = np.einsum("s,us,ds,ls,rs->udlr", spins, sq, sq, sq, sq)
m = tnlib.ctm_expect(tnlib.ising_tensor(beta), tnlib.Tensor.from_numpy(imp), chi=16, projector="eigh")
m_yang = (1 - math.sinh(2 * beta) ** -4) ** 0.125
print(f"beta={beta}: |m|_CTM = {abs(m):.10f}   Yang exact = {m_yang:.10f}")
