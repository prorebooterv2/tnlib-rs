//! tnlib Python bindings (PyO3): DynTensor over the closed scalar set,
//! einsum/tensordot/matmul, and tn-linalg decompositions.

use num_complex::{Complex32, Complex64};
use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use tn_core::scalar::RealScalar;
use tn_core::{Tensor as CoreTensor, TnError};

mod algorithms;

pub(crate) fn tnerr(e: TnError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[derive(Clone)]
pub(crate) enum Dyn {
    F32(CoreTensor<f32>),
    F64(CoreTensor<f64>),
    C64(CoreTensor<Complex32>),
    C128(CoreTensor<Complex64>),
}

/// Run `$body` with `$t` bound to the concrete tensor; result is returned as-is.
macro_rules! match_dyn {
    ($e:expr, $t:ident => $body:expr) => {
        match $e {
            Dyn::F32($t) => $body,
            Dyn::F64($t) => $body,
            Dyn::C64($t) => $body,
            Dyn::C128($t) => $body,
        }
    };
}

/// Like `match_dyn!` but rewraps the result in the same dtype variant.
macro_rules! match_dyn_wrap {
    ($e:expr, $t:ident => $body:expr) => {
        match $e {
            Dyn::F32($t) => Dyn::F32($body),
            Dyn::F64($t) => Dyn::F64($body),
            Dyn::C64($t) => Dyn::C64($body),
            Dyn::C128($t) => Dyn::C128($body),
        }
    };
}

fn from_numpy_typed<'py, T: tn_core::scalar::Scalar + numpy::Element>(
    arr: &Bound<'py, PyArrayDyn<T>>,
) -> PyResult<CoreTensor<T>> {
    let ro = arr.readonly();
    let v = ro.as_array();
    let shape: Vec<usize> = v.shape().to_vec();
    let data: Vec<T> = v.iter().copied().collect();
    CoreTensor::from_vec(data, &shape).map_err(tnerr)
}

fn to_numpy_typed<'py, T: tn_core::scalar::Scalar + numpy::Element>(
    py: Python<'py>,
    t: &CoreTensor<T>,
) -> Bound<'py, PyAny> {
    let data: Vec<T> = t.iter_logical().collect();
    let arr = ArrayD::from_shape_vec(IxDyn(t.shape()), data).expect("shape matches data");
    arr.into_pyarray(py).into_any()
}

#[pyclass(name = "Tensor", from_py_object)]
#[derive(Clone)]
pub struct PyTensor {
    pub(crate) inner: Dyn,
}

#[pymethods]
impl PyTensor {
    #[staticmethod]
    fn from_numpy(arr: &Bound<'_, PyAny>) -> PyResult<Self> {
        let inner = if let Ok(a) = arr.cast::<PyArrayDyn<f64>>() {
            Dyn::F64(from_numpy_typed(a)?)
        } else if let Ok(a) = arr.cast::<PyArrayDyn<Complex64>>() {
            Dyn::C128(from_numpy_typed(a)?)
        } else if let Ok(a) = arr.cast::<PyArrayDyn<f32>>() {
            Dyn::F32(from_numpy_typed(a)?)
        } else if let Ok(a) = arr.cast::<PyArrayDyn<Complex32>>() {
            Dyn::C64(from_numpy_typed(a)?)
        } else {
            return Err(PyTypeError::new_err(
                "expected a numpy array of dtype float32/float64/complex64/complex128",
            ));
        };
        Ok(PyTensor { inner })
    }

    fn to_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        match_dyn!(&self.inner, t => to_numpy_typed(py, t))
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let s: Vec<usize> = match_dyn!(&self.inner, t => t.shape().to_vec());
        PyTuple::new(py, s)
    }

    #[getter]
    fn dtype(&self) -> &'static str {
        match &self.inner {
            Dyn::F32(_) => "f32",
            Dyn::F64(_) => "f64",
            Dyn::C64(_) => "c64",
            Dyn::C128(_) => "c128",
        }
    }

    fn reshape(&self, shape: Vec<usize>) -> PyResult<Self> {
        let inner = match_dyn_wrap!(&self.inner, t => t.reshape(&shape).map_err(tnerr)?);
        Ok(PyTensor { inner })
    }

    fn permute(&self, axes: Vec<usize>) -> PyResult<Self> {
        let inner = match_dyn_wrap!(&self.inner, t => t.permute(&axes).map_err(tnerr)?);
        Ok(PyTensor { inner })
    }

    fn conj(&self) -> Self {
        PyTensor {
            inner: match_dyn_wrap!(&self.inner, t => t.conj()),
        }
    }

    fn norm(&self) -> f64 {
        match_dyn!(&self.inner, t => RealScalar::to_f64(t.norm()))
    }

    fn __repr__(&self) -> String {
        let s: Vec<usize> = match_dyn!(&self.inner, t => t.shape().to_vec());
        format!("Tensor(dtype={}, shape={s:?})", self.dtype())
    }
}

fn mixed() -> PyErr {
    PyTypeError::new_err("mixed dtypes; convert operands to a common dtype first")
}

/// Dispatch an n-ary op: all operands must share the first operand's dtype.
macro_rules! nary_dispatch {
    ($ts:expr, $s:ident => $body:expr) => {{
        match &$ts[0].inner {
            Dyn::F32(_) => {
                let $s: Vec<&CoreTensor<f32>> = $ts
                    .iter()
                    .map(|p| match &p.inner {
                        Dyn::F32(t) => Ok(t),
                        _ => Err(mixed()),
                    })
                    .collect::<PyResult<_>>()?;
                Dyn::F32($body.map_err(tnerr)?)
            }
            Dyn::F64(_) => {
                let $s: Vec<&CoreTensor<f64>> = $ts
                    .iter()
                    .map(|p| match &p.inner {
                        Dyn::F64(t) => Ok(t),
                        _ => Err(mixed()),
                    })
                    .collect::<PyResult<_>>()?;
                Dyn::F64($body.map_err(tnerr)?)
            }
            Dyn::C64(_) => {
                let $s: Vec<&CoreTensor<Complex32>> = $ts
                    .iter()
                    .map(|p| match &p.inner {
                        Dyn::C64(t) => Ok(t),
                        _ => Err(mixed()),
                    })
                    .collect::<PyResult<_>>()?;
                Dyn::C64($body.map_err(tnerr)?)
            }
            Dyn::C128(_) => {
                let $s: Vec<&CoreTensor<Complex64>> = $ts
                    .iter()
                    .map(|p| match &p.inner {
                        Dyn::C128(t) => Ok(t),
                        _ => Err(mixed()),
                    })
                    .collect::<PyResult<_>>()?;
                Dyn::C128($body.map_err(tnerr)?)
            }
        }
    }};
}

pub(crate) fn wrap(inner: Dyn) -> PyTensor {
    PyTensor { inner }
}

#[pyfunction]
#[pyo3(signature = (subscripts, *tensors))]
fn einsum(subscripts: &str, tensors: Vec<PyTensor>) -> PyResult<PyTensor> {
    if tensors.is_empty() {
        return Err(PyValueError::new_err("einsum needs at least one tensor"));
    }
    Ok(wrap(
        nary_dispatch!(tensors, s => tn_core::einsum(subscripts, &s)),
    ))
}

#[pyfunction]
fn matmul(a: &PyTensor, b: &PyTensor) -> PyResult<PyTensor> {
    let ts = [a.clone(), b.clone()];
    Ok(wrap(nary_dispatch!(ts, s => tn_core::matmul(s[0], s[1]))))
}

#[pyfunction]
fn tensordot(
    a: &PyTensor,
    b: &PyTensor,
    axes_a: Vec<usize>,
    axes_b: Vec<usize>,
) -> PyResult<PyTensor> {
    let ts = [a.clone(), b.clone()];
    Ok(wrap(
        nary_dispatch!(ts, s => tn_core::tensordot(s[0], s[1], &axes_a, &axes_b)),
    ))
}

/// Dispatch a decomposition: pairs each dtype variant with its real variant.
macro_rules! linalg_dispatch {
    ($a:expr, $t:ident, $cw:ident, $rw:ident => $body:expr) => {
        match &$a.inner {
            Dyn::F32($t) => {
                macro_rules! $cw {
                    ($x:expr) => {
                        wrap(Dyn::F32($x))
                    };
                }
                macro_rules! $rw {
                    ($x:expr) => {
                        wrap(Dyn::F32($x))
                    };
                }
                $body
            }
            Dyn::F64($t) => {
                macro_rules! $cw {
                    ($x:expr) => {
                        wrap(Dyn::F64($x))
                    };
                }
                macro_rules! $rw {
                    ($x:expr) => {
                        wrap(Dyn::F64($x))
                    };
                }
                $body
            }
            Dyn::C64($t) => {
                macro_rules! $cw {
                    ($x:expr) => {
                        wrap(Dyn::C64($x))
                    };
                }
                macro_rules! $rw {
                    ($x:expr) => {
                        wrap(Dyn::F32($x))
                    };
                }
                $body
            }
            Dyn::C128($t) => {
                macro_rules! $cw {
                    ($x:expr) => {
                        wrap(Dyn::C128($x))
                    };
                }
                macro_rules! $rw {
                    ($x:expr) => {
                        wrap(Dyn::F64($x))
                    };
                }
                $body
            }
        }
    };
}

#[pyfunction]
fn svd(a: &PyTensor) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
    linalg_dispatch!(a, t, cw, rw => {
        let r = tn_linalg::svd(t).map_err(tnerr)?;
        Ok((cw!(r.u), rw!(r.s), cw!(r.vh)))
    })
}

#[pyfunction]
fn qr(a: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    linalg_dispatch!(a, t, cw, _rw => {
        let r = tn_linalg::qr(t).map_err(tnerr)?;
        Ok((cw!(r.q), cw!(r.r)))
    })
}

#[pyfunction]
fn eigh(a: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    linalg_dispatch!(a, t, cw, rw => {
        let r = tn_linalg::eigh(t).map_err(tnerr)?;
        Ok((rw!(r.values), cw!(r.vectors)))
    })
}

#[pyfunction]
fn eig(a: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
    match &a.inner {
        Dyn::C64(t) => {
            let r = tn_linalg::eig(t).map_err(tnerr)?;
            Ok((wrap(Dyn::C64(r.values)), wrap(Dyn::C64(r.vectors))))
        }
        Dyn::C128(t) => {
            let r = tn_linalg::eig(t).map_err(tnerr)?;
            Ok((wrap(Dyn::C128(r.values)), wrap(Dyn::C128(r.vectors))))
        }
        _ => Err(PyTypeError::new_err(
            "eig requires a complex tensor (c64/c128)",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (a, max_singular_values=None, max_truncation_err=None, normalize=false))]
fn svd_truncated(
    a: &PyTensor,
    max_singular_values: Option<usize>,
    max_truncation_err: Option<f64>,
    normalize: bool,
) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor, f64)> {
    let spec = tn_linalg::TruncationSpec {
        max_singular_values,
        max_truncation_err,
        normalize,
    };
    linalg_dispatch!(a, t, cw, rw => {
        let r = tn_linalg::svd_truncated(t, &spec).map_err(tnerr)?;
        Ok((cw!(r.u), rw!(r.s), cw!(r.vh), rw!(r.s_full), r.truncation_err))
    })
}

#[pyfunction]
fn net_contract(
    source: &str,
    tensors: std::collections::HashMap<String, PyTensor>,
) -> PyResult<PyTensor> {
    if tensors.is_empty() {
        return Err(PyValueError::new_err("net_contract needs tensors"));
    }
    let (names, vals): (Vec<String>, Vec<PyTensor>) = tensors.into_iter().unzip();
    Ok(wrap(nary_dispatch!(vals, s => (|| {
        let mut bp = tn_net::NetworkBlueprint::new(source)?;
        for (name, t) in names.iter().zip(&s) {
            bp.put_tensor(name, (*t).clone())?;
        }
        Ok::<_, TnError>(bp.launch()?.tensor().clone())
    })())))
}

#[pyfunction]
fn ncon(tensors: Vec<PyTensor>, connects: Vec<Vec<i64>>) -> PyResult<PyTensor> {
    if tensors.is_empty() {
        return Err(PyValueError::new_err("ncon needs tensors"));
    }
    let conn_refs: Vec<&[i64]> = connects.iter().map(|c| c.as_slice()).collect();
    Ok(wrap(
        nary_dispatch!(tensors, s => tn_net::ncon(&s, &conn_refs)),
    ))
}

#[pymodule]
fn tnlib(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_function(wrap_pyfunction!(net_contract, m)?)?;
    m.add_function(wrap_pyfunction!(ncon, m)?)?;
    m.add_function(wrap_pyfunction!(einsum, m)?)?;
    m.add_function(wrap_pyfunction!(matmul, m)?)?;
    m.add_function(wrap_pyfunction!(tensordot, m)?)?;
    m.add_function(wrap_pyfunction!(svd, m)?)?;
    m.add_function(wrap_pyfunction!(qr, m)?)?;
    m.add_function(wrap_pyfunction!(eigh, m)?)?;
    m.add_function(wrap_pyfunction!(eig, m)?)?;
    m.add_function(wrap_pyfunction!(svd_truncated, m)?)?;
    algorithms::register(m)?;
    Ok(())
}
