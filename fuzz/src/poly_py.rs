//! Minimal, fuzz-focused PyO3 binding of `dashu_poly::IntPoly`.
//!
//! Method-only, integer-exact surface: construction from ascending Python-int coefficient
//! lists, the algebra the oracle cross-checks (`add`/`mul`/`gcd`/`resultant`/
//! `discriminant`/`factor`), the Sturm family (`distinct_real_roots`, `count_real_roots`,
//! `isolating_intervals` with rational endpoints as (num, den) pairs), and exact `eval_at`.
//! See `tests/test_poly_oracle.py` for the python-flint comparison.

use dashu_int::IBig;
use dashu_poly::{IntPoly, Poly, factor_over_z};
use dashu_ratio::RBig;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::PyAny;

use crate::convert::{convert_from_ibig, parse_to_ibig};

#[pyclass(name = "IntPoly", from_py_object)]
#[derive(Clone)]
pub struct PyIntPoly(pub IntPoly);

/// A rational out as a `(num, den)` Python-int pair.
fn rbig_to_py(py: Python<'_>, x: &RBig) -> PyResult<Py<PyAny>> {
    let num = convert_from_ibig(x.numerator(), py)?.into_py_any(py)?;
    let den = convert_from_ibig(&IBig::from(x.denominator().clone()), py)?.into_py_any(py)?;
    (num, den).into_py_any(py)
}

#[pymethods]
impl PyIntPoly {
    /// The polynomial from an ascending list of Python ints (`coeffs[i]` is the x^i term).
    #[staticmethod]
    fn from_coeffs(py: Python<'_>, coeffs: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut parsed = Vec::new();
        for item in coeffs.try_iter()? {
            parsed.push(parse_to_ibig(&item?)?);
        }
        let _ = py;
        Ok(PyIntPoly(Poly::from_vec(parsed)))
    }

    /// The coefficients back as a list of Python ints (ascending).
    fn coeffs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let items: Vec<Py<PyAny>> = self
            .0
            .iter()
            .map(|c| convert_from_ibig(c, py).and_then(|b| b.into_py_any(py)))
            .collect::<PyResult<Vec<_>>>()?;
        items.into_py_any(py)
    }

    fn add(&self, other: &Self) -> Self {
        PyIntPoly(self.0.add(&other.0))
    }

    fn mul(&self, other: &Self) -> Self {
        PyIntPoly(self.0.mul(&other.0))
    }

    /// The subresultant-PRS gcd (primitive, positive leading coefficient).
    fn gcd(&self, other: &Self) -> Self {
        PyIntPoly(self.0.gcd(&other.0))
    }

    /// The resultant, as a Python int.
    fn resultant(&self, py: Python<'_>, other: &Self) -> PyResult<Py<PyAny>> {
        convert_from_ibig(&self.0.resultant(&other.0), py)?.into_py_any(py)
    }

    /// The discriminant, as a Python int.
    fn discriminant(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        convert_from_ibig(&self.0.discriminant(), py)?.into_py_any(py)
    }

    /// `(content, [(factor, multiplicity)])` — the ℤ factorization.
    fn factor(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (content, factors) = factor_over_z(&self.0);
        let content = convert_from_ibig(&content, py)?.into_py_any(py)?;
        let list: Vec<Py<PyAny>> = factors
            .iter()
            .map(|(f, e)| (PyIntPoly(f.clone()), e).into_py_any(py))
            .collect::<PyResult<Vec<_>>>()?;
        (content, list.into_py_any(py)?).into_py_any(py)
    }

    /// The number of distinct real roots (full Sturm chain).
    fn distinct_real_roots(&self) -> usize {
        self.0.distinct_real_roots()
    }

    /// Distinct real roots in the open interval between the rationals `a_num/a_den` and
    /// `b_num/b_den` (Python ints).
    #[pyo3(signature = (a_num, a_den, b_num, b_den))]
    fn count_real_roots(
        &self,
        a_num: &Bound<'_, PyAny>,
        a_den: &Bound<'_, PyAny>,
        b_num: &Bound<'_, PyAny>,
        b_den: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let mk = |n: &Bound<'_, PyAny>, d: &Bound<'_, PyAny>| -> PyResult<RBig> {
            Ok(RBig::from(parse_to_ibig(n)?) / RBig::from(parse_to_ibig(d)?))
        };
        let lo = mk(a_num, a_den)?;
        let hi = mk(b_num, b_den)?;
        Ok(self.0.count_real_roots(&lo, &hi))
    }

    /// The isolating intervals: a list of `((lo_num, lo_den), (hi_num, hi_den))` pairs.
    fn isolating_intervals(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let items: Vec<Py<PyAny>> = self
            .0
            .isolating_intervals()
            .iter()
            .map(|(lo, hi)| {
                let pair = (rbig_to_py(py, lo)?, rbig_to_py(py, hi)?);
                pair.into_py_any(py)
            })
            .collect::<PyResult<Vec<_>>>()?;
        items.into_py_any(py)
    }

    /// Exact evaluation at a Python int, returned as a Python int.
    fn eval_at(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let x = parse_to_ibig(x)?;
        convert_from_ibig(&self.0.eval_at(&x), py)?.into_py_any(py)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}
