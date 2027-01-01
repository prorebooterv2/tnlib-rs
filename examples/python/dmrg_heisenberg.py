#!/usr/bin/env python3
"""Ground state of the L=16 spin-1/2 Heisenberg chain with 2-site DMRG."""
import tnlib

L, CHI = 16, 32
h = tnlib.AutoMpo(L, 2)
sz, sp, sm = tnlib.spin_z(), tnlib.spin_p(), tnlib.spin_m()
for i in range(L - 1):
    h.add_term(1.0, [(i, sz), (i + 1, sz)])
    h.add_term(0.5, [(i, sp), (i + 1, sm)])
    h.add_term(0.5, [(i, sm), (i + 1, sp)])
mpo = h.build()

psi0 = tnlib.Mps.random(L, 2, CHI, seed=1)
e, sweeps, psi = tnlib.dmrg(mpo, psi0, max_bond_dim=CHI, num_sweeps=14)
print(f"L={L} chi={CHI}: E0 = {e:.12f}  ({len(sweeps)} sweeps)")
print(f"bond dims: {psi.bond_dims()}")

# thermodynamic-limit cross-check with iDMRG (Bethe ansatz: 1/4 - ln 2)
w = tnlib.bulk_w_heisenberg()
e_inf, conv = tnlib.idmrg(w, max_bond_dim=16, max_sweeps=400)
print(f"iDMRG e/site = {e_inf:.8f}  (Bethe ansatz {0.25 - __import__('math').log(2):.8f}, converged={conv})")
