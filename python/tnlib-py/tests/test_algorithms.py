"""Algorithm-surface bindings (M19): physics-pinned smoke + accuracy tests.

Oracles are self-contained: exact diagonalization built with numpy here,
Bethe ansatz / Onsager / Yang closed forms, and the variPEPS reference.
"""

import math

import numpy as np
import pytest
import tnlib


def heisenberg_autompo(l):
    h = tnlib.AutoMpo(l, 2)
    sz, sp, sm = tnlib.spin_z(), tnlib.spin_p(), tnlib.spin_m()
    for i in range(l - 1):
        h.add_term(1.0, [(i, sz), (i + 1, sz)])
        h.add_term(0.5, [(i, sp), (i + 1, sm)])
        h.add_term(0.5, [(i, sm), (i + 1, sp)])
    return h.build()


def heisenberg_dense(l):
    sz = np.diag([0.5, -0.5])
    sp = np.array([[0.0, 1.0], [0.0, 0.0]])
    sm = sp.T
    dim = 2**l
    ham = np.zeros((dim, dim))

    def kron_at(op1, op2, i):
        mats = [np.eye(2)] * l
        mats[i] = op1
        mats[i + 1] = op2
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    for i in range(l - 1):
        ham += kron_at(sz, sz, i) + 0.5 * kron_at(sp, sm, i) + 0.5 * kron_at(sm, sp, i)
    return ham


def test_dmrg_matches_numpy_ed():
    l = 6
    mpo = heisenberg_autompo(l)
    e_exact = np.linalg.eigvalsh(heisenberg_dense(l))[0]
    psi0 = tnlib.Mps.random(l, 2, 8, seed=3)
    e, energies, psi = tnlib.dmrg(mpo, psi0, max_bond_dim=16, num_sweeps=12)
    assert abs(e - e_exact) < 1e-8, f"{e} vs ED {e_exact}"
    assert len(energies) >= 1
    assert psi.n_sites() == l
    assert abs(mpo.expectation(psi) - e_exact) < 1e-8
    assert abs(psi.norm() - 1.0) < 1e-10


def test_idmrg_reaches_bethe_ansatz():
    w = tnlib.bulk_w_heisenberg()
    e, converged = tnlib.idmrg(w, max_bond_dim=8, max_sweeps=300)
    assert converged
    exact = 0.25 - math.log(2)
    assert abs(e - exact) < 1e-3, f"{e} vs {exact}"


def test_trg_and_hotrg_match_onsager():
    beta = 1.0 / 3.0
    t = tnlib.ising_tensor(beta)
    exact = tnlib.ising_free_energy_exact(beta)
    for log_z in (
        tnlib.trg_log_z(t, max_bond_dim=8, num_steps=30),
        tnlib.hotrg_log_z(t, max_bond_dim=8, num_steps=30),
    ):
        f = -log_z / beta
        assert abs(f - exact) < 1e-4, f"{f} vs {exact}"


def test_itebd_critical_tfim():
    # Pauli-convention critical TFIM: e0 = -4/pi
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    z = np.diag([1.0, -1.0])
    eye = np.eye(2)
    h = -np.kron(x, x) - 0.5 * (np.kron(z, eye) + np.kron(eye, z))
    ht = tnlib.Tensor.from_numpy(h)
    e = tnlib.itebd_ground(ht, max_bond_dim=8, schedule=[(0.1, 300), (0.05, 200), (0.02, 250)])
    assert abs(e - (-4.0 / math.pi)) < 2e-3, f"{e}"


def test_ctm_ising_magnetization_yang():
    beta = 0.5
    t = tnlib.ising_tensor(beta)
    # impurity: sigma insertion via d/dh trick is not exposed; build it here
    spins = np.array([1.0, -1.0])
    q = np.exp(beta * np.outer(spins, spins))
    w_eig, v_eig = np.linalg.eigh(q)
    sq = v_eig @ np.diag(np.sqrt(np.maximum(w_eig, 0))) @ v_eig.T
    imp = np.einsum("s,us,ds,ls,rs->udlr", spins, sq, sq, sq, sq)
    m = tnlib.ctm_expect(t, tnlib.Tensor.from_numpy(imp), chi=12, projector="eigh")
    exact = (1.0 - math.sinh(2 * beta) ** -4) ** 0.125
    assert abs(abs(m) - exact) < 1e-6, f"{m} vs {exact}"


def test_ipeps_su_heisenberg_varipeps_reference():
    h = tnlib.heisenberg_rotated_bond()
    e, converged = tnlib.ipeps_su(h, d_bond=2, chi=16)
    assert converged
    assert abs(e - (-0.6593)) < 1e-3, f"{e}"


def test_ipeps_energy_product_state():
    # |up> product iPEPS: rotated-gate energy = -0.5 per site
    a = np.zeros((1, 1, 1, 1, 2))
    a[0, 0, 0, 0, 0] = 1.0
    gate = tnlib.heisenberg_rotated_bond().to_numpy().reshape(2, 2, 2, 2)
    e = tnlib.ipeps_energy(
        tnlib.Tensor.from_numpy(a), tnlib.Tensor.from_numpy(gate), chi=2
    )
    assert abs(e - (-0.5)) < 1e-10


def test_f32_tensor_rejected_with_clear_error():
    t32 = tnlib.Tensor.from_numpy(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(TypeError, match="float64"):
        tnlib.trg_log_z(t32)
