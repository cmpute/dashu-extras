//! Shared conversions between Python ints and dashu integer/float primitives.
//!
//! Modeled on `dashu/python/src/convert.rs` (the published dashu-python binding): the stable
//! `int.to_bytes` / `int.from_bytes` API is used (not CPython FFI), since conversions are not
//! hot-path for a fuzz harness. These helpers are reused by every `*_py.rs` module.

use dashu_float::Repr;
use dashu_int::IBig;
use pyo3::IntoPyObjectExt;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt};

/// Parse a Python `int` into an `IBig` (arbitrary precision, sign carried by the int's sign).
///
/// Mirrors `dashu/python/src/convert.rs::parse_to_ibig`: `bit_length` → `to_bytes(signed, little)`
/// → `IBig::from_le_bytes`. The extra byte in `byte_len` reserves room for the sign.
pub fn parse_to_ibig(ob: &Bound<'_, PyAny>) -> PyResult<IBig> {
    let py = ob.py();
    let bit_len: usize = ob.call_method0(intern!(py, "bit_length"))?.extract()?;
    let byte_len = bit_len / 8 + 1; // extra byte for the sign

    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "signed"), true).unwrap();
    let bytes_obj = ob.call_method(
        intern!(py, "to_bytes"),
        (byte_len, intern!(py, "little")),
        Some(&kwargs),
    )?;
    let bytes = bytes_obj.cast::<PyBytes>()?;
    Ok(IBig::from_le_bytes(bytes.as_bytes()))
}

/// Convert an `IBig` into a Python `int` (signed).
///
/// Mirrors `dashu/python/src/convert.rs::convert_from_ibig`: `IBig::to_le_bytes` →
/// `int.from_bytes(signed, little)`.
pub fn convert_from_ibig<'py>(ob: &IBig, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    let bytes = ob.to_le_bytes();
    let bytes_obj = PyBytes::new(py, &bytes);
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "signed"), true).unwrap();
    py.get_type::<PyInt>().call_method(
        intern!(py, "from_bytes"),
        (bytes_obj, intern!(py, "little")),
        Some(&kwargs),
    )
}

/// Convert a binary midpoint `Repr<2>` (value `significand · 2^exponent`) to its exact
/// `(python_int significand, isize exponent)` parts — the form the oracle harness consumes.
pub fn repr_to_sig_exp(repr: &Repr<2>, py: Python<'_>) -> PyResult<(Py<PyAny>, isize)> {
    let sig = convert_from_ibig(repr.significand(), py)?;
    Ok((sig.into_py_any(py)?, repr.exponent()))
}
