//! Algorithm-layer bindings (M19, v1): DMRG, iDMRG, TRG/HOTRG, iTEBD,
//! CTMRG observables and iPEPS simple update — the f64 surface.
//! (TEBD/TDVP real-time evolution needs the complex-MPS surface and is
//! deferred.)

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use tn_alg::ctmrg::{CtmConfig, CtmEnv, ProjectorMethod, double_layer, energy_ctm};
use tn_alg::tebd::two_site_gate;
use tn_alg::{
    AutoMpo, Dmrg, DmrgConfig, Hotrg, ITebd, ITebdState, Idmrg, IdmrgConfig, IpepsSu, Mpo, Mps,
    Trg, TrgConfig,
};
use tn_core::Tensor as CoreTensor;

use crate::{Dyn, PyTensor, tnerr, wrap};

pub(crate) fn as_f64(t: &PyTensor) -> PyResult<CoreTensor<f64>> {
    match &t.inner {
        Dyn::F64(x) => Ok(x.clone()),
        _ => Err(PyTypeError::new_err(
            "this algorithm surface is float64-only; convert the tensor first",
        )),
    }
}

fn wrap_f64(t: CoreTensor<f64>) -> PyTensor {
    wrap(Dyn::F64(t))
}

// ---------------------------------------------------------------- spin ops

#[pyfunction]
pub fn spin_z() -> PyTensor {
    wrap_f64(tn_alg::ops::sz())
}

#[pyfunction]
pub fn spin_p() -> PyTensor {
    wrap_f64(tn_alg::ops::sp())
}

#[pyfunction]
pub fn spin_m() -> PyTensor {
    wrap_f64(tn_alg::ops::sm())
}

#[pyfunction]
pub fn spin_x() -> PyTensor {
    wrap_f64(tn_alg::ops::sx())
}

#[pyfunction]
pub fn eye2() -> PyTensor {
    wrap_f64(tn_alg::ops::id2())
}

// ---------------------------------------------------------------- MPO / MPS

/// Finite MPO built by an automaton over local terms (float64).
#[pyclass(name = "Mpo")]
pub struct PyMpo {
    pub(crate) inner: Mpo<f64>,
}

#[pymethods]
impl PyMpo {
    fn n_sites(&self) -> usize {
        self.inner.n_sites()
    }

    /// ⟨ψ|H|ψ⟩ for a (normalized) MPS.
    fn expectation(&self, psi: &PyMps) -> PyResult<f64> {
        self.inner.expectation(&psi.inner).map_err(tnerr)
    }
}

/// AutoMPO-lite: accumulate 1- and 2-site (incl. long-range) terms.
#[pyclass(name = "AutoMpo")]
pub struct PyAutoMpo {
    inner: AutoMpo<f64>,
}

#[pymethods]
impl PyAutoMpo {
    #[new]
    fn new(n_sites: usize, d: usize) -> Self {
        PyAutoMpo {
            inner: AutoMpo::new(n_sites, d),
        }
    }

    /// Add `coeff · Π op_i(site_i)`; each op is a (d, d) float64 Tensor.
    fn add_term(&mut self, coeff: f64, ops: Vec<(usize, PyTensor)>) -> PyResult<()> {
        let mats: Vec<(usize, CoreTensor<f64>)> = ops
            .iter()
            .map(|(s, t)| Ok((*s, as_f64(t)?)))
            .collect::<PyResult<_>>()?;
        let refs: Vec<(usize, &CoreTensor<f64>)> = mats.iter().map(|(s, t)| (*s, t)).collect();
        self.inner.add_term(coeff, &refs).map_err(tnerr)
    }

    fn build(&self) -> PyResult<PyMpo> {
        Ok(PyMpo {
            inner: self.inner.build().map_err(tnerr)?,
        })
    }
}

/// Finite MPS (float64), legs (left, phys, right) per site.
#[pyclass(name = "Mps", from_py_object)]
#[derive(Clone)]
pub struct PyMps {
    pub(crate) inner: Mps<f64>,
}

#[pymethods]
impl PyMps {
    #[staticmethod]
    fn random(n_sites: usize, d: usize, chi: usize, seed: u64) -> PyResult<Self> {
        Ok(PyMps {
            inner: Mps::random(n_sites, d, chi, seed).map_err(tnerr)?,
        })
    }

    #[staticmethod]
    fn product(d: usize, basis: Vec<usize>) -> PyResult<Self> {
        Ok(PyMps {
            inner: Mps::product_state(d, &basis).map_err(tnerr)?,
        })
    }

    fn n_sites(&self) -> usize {
        self.inner.n_sites()
    }

    fn bond_dims(&self) -> Vec<usize> {
        self.inner.bond_dims()
    }

    fn norm(&self) -> PyResult<f64> {
        self.inner.norm().map_err(tnerr)
    }
}

/// Two-site DMRG. Returns (energy, per-sweep energies, optimized MPS).
#[pyfunction]
#[pyo3(signature = (mpo, psi0, max_bond_dim=32, num_sweeps=10, convergence_tol=1e-10))]
pub fn dmrg(
    mpo: &PyMpo,
    psi0: &PyMps,
    max_bond_dim: usize,
    num_sweeps: usize,
    convergence_tol: f64,
) -> PyResult<(f64, Vec<f64>, PyMps)> {
    let cfg = DmrgConfig {
        max_bond_dim,
        num_sweeps,
        convergence_tol,
        ..Default::default()
    };
    let res = Dmrg::run(&mpo.inner, &psi0.inner, &cfg).map_err(tnerr)?;
    Ok((res.energy, res.energies_per_sweep, PyMps { inner: res.mps }))
}

// ---------------------------------------------------------------- iDMRG

/// Bulk Heisenberg/XXZ W-tensor (5, 2, 2, 5) for `idmrg`.
#[pyfunction]
#[pyo3(signature = (jz=1.0, jxy=1.0, hz=0.0))]
pub fn bulk_w_heisenberg(jz: f64, jxy: f64, hz: f64) -> PyTensor {
    wrap_f64(tn_alg::bulk_w_heisenberg(jz, jxy, hz))
}

/// Infinite DMRG on a bulk MPO tensor (Dw, d, d, Dw).
/// Returns (energy per site, converged).
#[pyfunction]
#[pyo3(signature = (w, max_bond_dim=16, max_sweeps=400, convergence_tol=1e-8))]
pub fn idmrg(
    w: &PyTensor,
    max_bond_dim: usize,
    max_sweeps: usize,
    convergence_tol: f64,
) -> PyResult<(f64, bool)> {
    let cfg = IdmrgConfig {
        max_bond_dim,
        max_sweeps,
        convergence_tol,
        ..Default::default()
    };
    let res = Idmrg::run(&as_f64(w)?, &cfg).map_err(tnerr)?;
    Ok((res.energy_per_site, res.converged))
}

// ---------------------------------------------------------------- 2D classical

#[pyfunction]
#[pyo3(signature = (beta, j=1.0))]
pub fn ising_tensor(beta: f64, j: f64) -> PyResult<PyTensor> {
    Ok(wrap_f64(tn_alg::ising_tensor(beta, j).map_err(tnerr)?))
}

#[pyfunction]
#[pyo3(signature = (beta, j=1.0))]
pub fn ising_free_energy_exact(beta: f64, j: f64) -> f64 {
    tn_alg::ising_free_energy_exact(beta, j)
}

#[pyfunction]
#[pyo3(signature = (t, max_bond_dim=16, num_steps=30))]
pub fn trg_log_z(t: &PyTensor, max_bond_dim: usize, num_steps: usize) -> PyResult<f64> {
    let cfg = TrgConfig {
        max_bond_dim,
        num_steps,
        svd_trunc_err: None,
    };
    Trg::log_z_per_site(&as_f64(t)?, &cfg).map_err(tnerr)
}

#[pyfunction]
#[pyo3(signature = (t, max_bond_dim=16, num_steps=30))]
pub fn hotrg_log_z(t: &PyTensor, max_bond_dim: usize, num_steps: usize) -> PyResult<f64> {
    let cfg = TrgConfig {
        max_bond_dim,
        num_steps,
        svd_trunc_err: None,
    };
    Hotrg::log_z_per_site(&as_f64(t)?, &cfg).map_err(tnerr)
}

// ---------------------------------------------------------------- iTEBD

/// Imaginary-time iTEBD ground search for a uniform bond Hamiltonian
/// ((d², d²) matrix); `schedule` is a list of (dt, steps). Returns the
/// converged energy per site.
#[pyfunction]
#[pyo3(signature = (h_bond, max_bond_dim=16, schedule=None))]
pub fn itebd_ground(
    h_bond: &PyTensor,
    max_bond_dim: usize,
    schedule: Option<Vec<(f64, usize)>>,
) -> PyResult<f64> {
    let h = as_f64(h_bond)?;
    let sched = schedule.unwrap_or_else(|| vec![(0.1, 500), (0.05, 200), (0.02, 250), (0.01, 300)]);
    let d = (h.shape()[0] as f64).sqrt().round() as usize;
    let st0 = ITebdState::<f64>::product(d, [0, 0]).map_err(tnerr)?;
    let st = ITebd::evolve(&st0, &h, &sched, max_bond_dim).map_err(tnerr)?;
    st.energy_per_site(&h).map_err(tnerr)
}

// ---------------------------------------------------------------- CTMRG

fn proj_from_str(s: &str) -> PyResult<ProjectorMethod> {
    match s {
        "svd" => Ok(ProjectorMethod::Svd),
        "eigh" => Ok(ProjectorMethod::Eigh),
        _ => Err(PyTypeError::new_err("projector must be 'svd' or 'eigh'")),
    }
}

/// Classical one-site observable ⟨impurity⟩/⟨bulk⟩ from a converged CTM
/// environment of a 4-leg bulk tensor.
#[pyfunction]
#[pyo3(signature = (bulk, impurity, chi=16, projector="eigh", max_iter=300, conv_tol=1e-10))]
pub fn ctm_expect(
    bulk: &PyTensor,
    impurity: &PyTensor,
    chi: usize,
    projector: &str,
    max_iter: usize,
    conv_tol: f64,
) -> PyResult<f64> {
    let a = as_f64(bulk)?;
    let x = as_f64(impurity)?;
    let cfg = CtmConfig {
        chi,
        max_iter,
        conv_tol,
        projector: proj_from_str(projector)?,
        ..Default::default()
    };
    let (env, _info) = CtmEnv::converge(&a, &cfg).map_err(tnerr)?;
    env.expect_bulk(&a, &x).map_err(tnerr)
}

/// Energy per site of a single-site iPEPS tensor (D, D, D, D, d) under a
/// 2-site gate (d, d, d, d), via the CTM environment.
#[pyfunction]
#[pyo3(signature = (a, gate, chi=16, projector="svd", max_iter=400, conv_tol=1e-10))]
pub fn ipeps_energy(
    a: &PyTensor,
    gate: &PyTensor,
    chi: usize,
    projector: &str,
    max_iter: usize,
    conv_tol: f64,
) -> PyResult<f64> {
    let at = as_f64(a)?;
    let g = as_f64(gate)?;
    let cfg = CtmConfig {
        chi,
        max_iter,
        conv_tol,
        projector: proj_from_str(projector)?,
        ..Default::default()
    };
    let dl = double_layer(&at).map_err(tnerr)?;
    let (env, _info) = CtmEnv::converge(&dl, &cfg).map_err(tnerr)?;
    energy_ctm(&at, &env, &g).map_err(tnerr)
}

// ---------------------------------------------------------------- iPEPS SU

/// Sublattice-rotated Heisenberg bond Hamiltonian (4, 4).
#[pyfunction]
pub fn heisenberg_rotated_bond() -> PyTensor {
    wrap_f64(tn_alg::heisenberg_rotated_bond())
}

/// Checkerboard simple update for a uniform bond Hamiltonian ((d², d²)),
/// then CTM energy of sublattice A. Returns (energy per site, su_converged).
#[pyfunction]
#[pyo3(signature = (h_bond, d_bond=2, dt=0.05, max_cycles=600, tol=1e-11, chi=16, seed=7, init_noise=0.1))]
#[allow(clippy::too_many_arguments)]
pub fn ipeps_su(
    h_bond: &PyTensor,
    d_bond: usize,
    dt: f64,
    max_cycles: usize,
    tol: f64,
    chi: usize,
    seed: u64,
    init_noise: f64,
) -> PyResult<(f64, bool)> {
    let h = as_f64(h_bond)?;
    let d = (h.shape()[0] as f64).sqrt().round() as usize;
    let gate = two_site_gate(&h, -dt).map_err(tnerr)?;
    let mut su = IpepsSu::<f64>::low_entanglement(d_bond, d, 0, init_noise, seed).map_err(tnerr)?;
    let (_cycles, converged) = su.evolve(&gate, d_bond, max_cycles, tol).map_err(tnerr)?;
    let e_gate = h.reshape(&[d, d, d, d]).map_err(tnerr)?;
    let cfg = CtmConfig {
        chi,
        max_iter: 400,
        conv_tol: 1e-10,
        ..Default::default()
    };
    let (e, _info) = su.ctm_energy(true, &e_gate, &cfg).map_err(tnerr)?;
    Ok((e, converged))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMpo>()?;
    m.add_class::<PyAutoMpo>()?;
    m.add_class::<PyMps>()?;
    for f in [
        wrap_pyfunction!(spin_z, m)?,
        wrap_pyfunction!(spin_p, m)?,
        wrap_pyfunction!(spin_m, m)?,
        wrap_pyfunction!(spin_x, m)?,
        wrap_pyfunction!(eye2, m)?,
        wrap_pyfunction!(dmrg, m)?,
        wrap_pyfunction!(bulk_w_heisenberg, m)?,
        wrap_pyfunction!(idmrg, m)?,
        wrap_pyfunction!(ising_tensor, m)?,
        wrap_pyfunction!(ising_free_energy_exact, m)?,
        wrap_pyfunction!(trg_log_z, m)?,
        wrap_pyfunction!(hotrg_log_z, m)?,
        wrap_pyfunction!(itebd_ground, m)?,
        wrap_pyfunction!(ctm_expect, m)?,
        wrap_pyfunction!(ipeps_energy, m)?,
        wrap_pyfunction!(heisenberg_rotated_bond, m)?,
        wrap_pyfunction!(ipeps_su, m)?,
    ] {
        m.add_function(f)?;
    }
    Ok(())
}
