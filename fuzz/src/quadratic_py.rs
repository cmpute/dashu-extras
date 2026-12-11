//! Minimal, fuzz-focused PyO3 binding of `dashu_quadratic` — the oracle surface.
//!
//! [`PyQuadraticSurd`] exposes construction from parts, the canonical quadruple back
//! out (Python computes the value independently with arb — the oracle never trusts our
//! own numerics), the continued-fraction digit stream, convergents, and the Pell
//! solver. [`PyGaussianInt`] exposes the norm-Euclidean surface the norm-factorization
//! oracle cross-checks: `norm` (for `flint.factor`), `gcd`, `is_prime`,
//! `to_canonical_unit`, and the coordinates (for the canonical-sector contract).
//! See `tests/test_quadratic_oracle.py`.

use dashu_int::IBig;
use dashu_quadratic::{
    ComplexQuadraticSurd, GaussianInt, PeriodicContinuedFraction, QuadraticForm, QuadraticSurd,
    reduced_forms,
};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;

use crate::convert::{convert_from_ibig, parse_to_ibig};

#[pyclass(name = "QuadraticSurd", from_py_object)]
#[derive(Clone)]
pub struct PyQuadraticSurd(pub QuadraticSurd);

#[pymethods]
impl PyQuadraticSurd {
    /// `(p + q·√d)/r`, normalized exactly as the crate does (squarefree reduction and
    /// all). Panics on the degenerate shapes — the fuzz corpus never generates them.
    #[staticmethod]
    fn from_parts(
        p: &Bound<'_, pyo3::types::PyAny>,
        q: &Bound<'_, pyo3::types::PyAny>,
        d: &Bound<'_, pyo3::types::PyAny>,
        r: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Self> {
        Ok(PyQuadraticSurd(QuadraticSurd::new(
            parse_to_ibig(p)?,
            parse_to_ibig(q)?,
            parse_to_ibig(d)?,
            parse_to_ibig(r)?,
        )))
    }

    /// The canonical quadruple `(p, q, d, r)` as Python ints — the exact value Python
    /// re-derives with arb.
    fn to_parts(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        let part =
            |x: &IBig, py: Python<'_>| convert_from_ibig(x, py).and_then(|b| b.into_py_any(py));
        let (p, q, d, r) = self.0.to_parts();
        (part(p, py)?, part(q, py)?, part(d, py)?, part(r, py)?).into_py_any(py)
    }

    /// The exact periodic continued fraction as `(prefix, period)` lists of ints.
    fn cf(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        let frac = self.0.to_continued_fraction();
        let digits = |xs: &[IBig]| -> PyResult<Vec<pyo3::Py<pyo3::types::PyAny>>> {
            xs.iter()
                .map(|x| convert_from_ibig(x, py).and_then(|b| b.into_py_any(py)))
                .collect()
        };
        let (prefix, period) = (digits(frac.prefix())?, digits(frac.period())?);
        (prefix, period).into_py_any(py)
    }

    /// The `n`-th convergent `(pₙ, qₙ)` as Python ints.
    fn nth_convergent(&self, py: Python<'_>, n: usize) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        let (p, q) = self.0.to_continued_fraction().nth_convergent(n);
        (
            convert_from_ibig(&p, py)?.into_py_any(py)?,
            convert_from_ibig(&q, py)?.into_py_any(py)?,
        )
            .into_py_any(py)
    }

    /// The fundamental solution `(x, y)` of `x² − d·y² = 1` (`None` degenerate).
    #[staticmethod]
    fn pell_fundamental(
        py: Python<'_>,
        d: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Option<pyo3::Py<pyo3::types::PyAny>>> {
        match dashu_quadratic::pell_fundamental(parse_to_ibig(d)?) {
            Some((x, y)) => Ok(Some(
                (
                    convert_from_ibig(&x, py)?.into_py_any(py)?,
                    convert_from_ibig(&y, py)?.into_py_any(py)?,
                )
                    .into_py_any(py)?,
            )),
            None => Ok(None),
        }
    }

    /// The minimal negative-Pell solution (`None` when the period is even).
    #[staticmethod]
    fn pell_negative(
        py: Python<'_>,
        d: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Option<pyo3::Py<pyo3::types::PyAny>>> {
        match dashu_quadratic::pell_negative(parse_to_ibig(d)?) {
            Some((x, y)) => Ok(Some(
                (
                    convert_from_ibig(&x, py)?.into_py_any(py)?,
                    convert_from_ibig(&y, py)?.into_py_any(py)?,
                )
                    .into_py_any(py)?,
            )),
            None => Ok(None),
        }
    }

    /// The in-field square root, if the value is a square in its own field.
    fn sqrt_in_field(&self) -> Option<Self> {
        self.0.sqrt_in_field().map(PyQuadraticSurd)
    }

    fn __repr__(&self) -> String {
        format!("QuadraticSurd({})", self.0)
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }
}

#[pyclass(name = "GaussianInt", from_py_object)]
#[derive(Clone)]
pub struct PyGaussianInt(pub GaussianInt);

#[pymethods]
impl PyGaussianInt {
    /// `re + im·i` from Python ints.
    #[staticmethod]
    fn from_coords(
        a: &Bound<'_, pyo3::types::PyAny>,
        b: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Self> {
        Ok(PyGaussianInt(GaussianInt::from_coords(
            parse_to_ibig(a)?,
            parse_to_ibig(b)?,
        )))
    }

    /// The coordinates `(a, b)` as Python ints.
    fn coords(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        let (a, b) = self.0.coords();
        (
            convert_from_ibig(a, py)?.into_py_any(py)?,
            convert_from_ibig(b, py)?.into_py_any(py)?,
        )
            .into_py_any(py)
    }

    /// The norm `a² + b²` as a Python int — the oracle's handle into `flint.factor`.
    fn norm(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        convert_from_ibig(&IBig::from(self.0.norm()), py)?.into_py_any(py)
    }

    /// The canonical-sector gcd (first quadrant).
    fn gcd(&self, other: &Self) -> Self {
        PyGaussianInt(self.0.gcd(&other.0))
    }

    /// The Gaussian primality classification.
    fn is_prime(&self) -> bool {
        self.0.is_prime()
    }

    /// The unique first-quadrant unit associate.
    fn to_canonical_unit(&self) -> Self {
        PyGaussianInt(self.0.to_canonical_unit())
    }

    fn __repr__(&self) -> String {
        format!("GaussianInt({})", self.0)
    }
}

#[pyclass(name = "ComplexQuadraticSurd", from_py_object)]
#[derive(Clone)]
pub struct PyComplexSurd(pub ComplexQuadraticSurd);

#[pymethods]
impl PyComplexSurd {
    /// `(p + q·√d)/r` with `d < 0`, canonicalized as the crate does.
    #[staticmethod]
    fn from_parts(
        p: &Bound<'_, pyo3::types::PyAny>,
        q: &Bound<'_, pyo3::types::PyAny>,
        d: &Bound<'_, pyo3::types::PyAny>,
        r: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Self> {
        Ok(PyComplexSurd(ComplexQuadraticSurd::new(
            parse_to_ibig(p)?,
            parse_to_ibig(q)?,
            parse_to_ibig(d)?,
            parse_to_ibig(r)?,
        )))
    }

    /// The canonical quadruple `(p, q, d, r)` as Python ints.
    fn to_parts(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        let part =
            |x: &IBig, py: Python<'_>| convert_from_ibig(x, py).and_then(|b| b.into_py_any(py));
        let (p, q, d, r) = self.0.to_parts();
        (part(p, py)?, part(q, py)?, part(d, py)?, part(r, py)?).into_py_any(py)
    }

    fn conjugate(&self) -> Self {
        PyComplexSurd(self.0.conjugate())
    }

    /// The in-field square root (upper-half-plane branch), if a square in its field.
    fn sqrt_in_field(&self) -> Option<Self> {
        self.0.sqrt_in_field().map(PyComplexSurd)
    }

    fn __add__(&self, other: &Self) -> Self {
        PyComplexSurd(&self.0 + &other.0)
    }

    fn __sub__(&self, other: &Self) -> Self {
        PyComplexSurd(&self.0 - &other.0)
    }

    fn __mul__(&self, other: &Self) -> Self {
        PyComplexSurd(&self.0 * &other.0)
    }

    fn __truediv__(&self, other: &Self) -> Option<Self> {
        if other.0.is_zero() {
            None
        } else {
            Some(PyComplexSurd(&self.0 / &other.0))
        }
    }

    fn __repr__(&self) -> String {
        format!("ComplexQuadraticSurd({})", self.0)
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }
}

/// The canonical factorization of a Gaussian integer: `((ua, ub), [((a, b), e), …])`
/// with the unit's coordinates, the sector-canonical primes' coordinates, and the
/// exponents — the oracle cross-checks against `flint.factor` of the norm.
#[pyfunction]
pub fn gaussian_factor(
    z: &PyGaussianInt,
    py: Python<'_>,
) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
    let pair = |x: &IBig, y: &IBig| -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        (
            convert_from_ibig(x, py)?.into_py_any(py)?,
            convert_from_ibig(y, py)?.into_py_any(py)?,
        )
            .into_py_any(py)
    };
    let (unit, factors) = z.0.factor();
    let unit_pair = pair(unit.coords().0, unit.coords().1)?;
    let factor_list: Vec<pyo3::Py<pyo3::types::PyAny>> = factors
        .iter()
        .map(|(pi, e)| {
            let (a, b) = pi.coords();
            (pair(a, b)?, e).into_py_any(py)
        })
        .collect::<PyResult<_>>()?;
    (unit_pair, factor_list).into_py_any(py)
}

/// The squarefree part `(d0, f)` with `n = f²·d0` — the P4 backend through its public
/// behavior (constructed values' fields), for the rough-radicand oracle checks.
#[pyfunction]
pub fn surd_field_of(
    py: Python<'_>,
    d: &Bound<'_, pyo3::types::PyAny>,
) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
    let s = QuadraticSurd::sqrt_part(parse_to_ibig(d)?);
    let (q, field) = {
        let (_, q, f, _) = s.to_parts();
        (q.clone(), f.clone())
    };
    (
        convert_from_ibig(&q, py)?.into_py_any(py)?,
        convert_from_ibig(&field, py)?.into_py_any(py)?,
    )
        .into_py_any(py)
}

/// A parse helper for the bracket notation, so Python can round-trip spellings.
#[pyfunction]
pub fn parse_cf(s: &str) -> PyResult<PyQuadraticSurd> {
    let frac: PeriodicContinuedFraction =
        s.parse()
            .map_err(|e: dashu_quadratic::ParseContinuedFractionError| {
                pyo3::exceptions::PyValueError::new_err(e.to_string())
            })?;
    Ok(PyQuadraticSurd(frac.to_surd()))
}

#[pyclass(name = "QuadraticForm", from_py_object)]
#[derive(Clone)]
pub struct PyQuadraticForm(pub QuadraticForm);

#[pymethods]
impl PyQuadraticForm {
    /// The form `(a, b, c)`, reduced exactly as the crate does. Panics on
    /// non-positive-definite or non-primitive triples — the fuzz corpus never
    /// generates them.
    #[staticmethod]
    fn from_parts(
        a: &Bound<'_, pyo3::types::PyAny>,
        b: &Bound<'_, pyo3::types::PyAny>,
        c: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Self> {
        Ok(PyQuadraticForm(QuadraticForm::new(
            parse_to_ibig(a)?,
            parse_to_ibig(b)?,
            parse_to_ibig(c)?,
        )))
    }

    /// The reduced triple `(a, b, c)` as Python ints.
    fn to_parts(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        let part =
            |x: &IBig, py: Python<'_>| convert_from_ibig(x, py).and_then(|b| b.into_py_any(py));
        let (a, b, c) = self.0.to_parts();
        (part(a, py)?, part(b, py)?, part(c, py)?).into_py_any(py)
    }

    /// The discriminant as a Python int.
    fn discriminant(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        convert_from_ibig(self.0.discriminant(), py)?.into_py_any(py)
    }

    /// Dirichlet composition — the class-group law (panics across discriminants).
    fn compose(&self, other: &Self) -> Self {
        PyQuadraticForm(self.0.compose(&other.0))
    }

    /// The class inverse.
    fn inverse(&self) -> Self {
        PyQuadraticForm(self.0.inverse())
    }

    /// The `n`-th class power.
    fn powi(&self, n: usize) -> Self {
        PyQuadraticForm(self.0.powi(n))
    }

    /// The principal form of the discriminant (the class-group identity).
    #[staticmethod]
    fn principal(d: &Bound<'_, pyo3::types::PyAny>) -> PyResult<Self> {
        Ok(PyQuadraticForm(QuadraticForm::principal(parse_to_ibig(d)?)))
    }

    fn is_principal(&self) -> bool {
        self.0.is_principal()
    }

    /// Structural equality is class equality (both sides reduced).
    fn __eq__(&self, other: &Self) -> bool {
        self.0 == other.0
    }

    fn __repr__(&self) -> String {
        format!("QuadraticForm({})", self.0)
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }
}

/// The primitive reduced forms of the negative discriminant `d` as `[(a, b, c), …]`,
/// ascending by `(a, b)` — Python cross-checks the class numbers against its own
/// enumeration.
#[pyfunction]
pub fn forms_reduced(
    py: Python<'_>,
    d: &Bound<'_, pyo3::types::PyAny>,
) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
    let forms = reduced_forms(parse_to_ibig(d)?);
    let triples: Vec<pyo3::Py<pyo3::types::PyAny>> = forms
        .iter()
        .map(|f| {
            let (a, b, c) = f.to_parts();
            (
                convert_from_ibig(a, py)?.into_py_any(py)?,
                convert_from_ibig(b, py)?.into_py_any(py)?,
                convert_from_ibig(c, py)?.into_py_any(py)?,
            )
                .into_py_any(py)
        })
        .collect::<PyResult<_>>()?;
    triples.into_py_any(py)
}
