//! Minimal, fuzz-focused PyO3 binding of `dashu_algebraic::RealAlgebraic`.
//!
//! Method-only, exact surface: construction (`from_int`/`from_rational`/`root_of`),
//! the arithmetic the oracle cross-checks (`add`/`sub`/`mul`/`div`/`rem`/`neg`/`recip`/
//! `powi`/`nth_root`), exact comparison (`cmp`), and the observation surface
//! (`minpoly`/`degree`/`is_rational`/`interval`/`to_string_prec`/`to_integer_floor`).
//! See `tests/test_algebraic_oracle.py` for the python-flint cross-checks: minpoly
//! irreducibility, ball enclosure of zero, numeric-ordering agreement, exact identities.

use dashu_int::IBig;
use dashu_ratio::RBig;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;

use crate::convert::{convert_from_ibig, parse_to_ibig};
use crate::poly_py::PyIntPoly;

use dashu_algebraic::RealAlgebraic;

#[pyclass(name = "RealAlgebraic", from_py_object)]
#[derive(Clone)]
pub struct PyRealAlgebraic(pub RealAlgebraic);

fn rbig_from_pair(
    num: &Bound<'_, pyo3::types::PyAny>,
    den: &Bound<'_, pyo3::types::PyAny>,
) -> PyResult<RBig> {
    let num = parse_to_ibig(num)?;
    let den = parse_to_ibig(den)?;
    if den.is_zero() {
        return Err(pyo3::exceptions::PyValueError::new_err("zero denominator"));
    }
    Ok(RBig::from_parts_signed(num, den))
}

#[pymethods]
impl PyRealAlgebraic {
    /// The rational value `num/den` (lowest terms not required).
    #[staticmethod]
    fn from_rational(
        num: &Bound<'_, pyo3::types::PyAny>,
        den: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Self> {
        Ok(PyRealAlgebraic(RealAlgebraic::from(rbig_from_pair(
            num, den,
        )?)))
    }

    /// The integer value.
    #[staticmethod]
    fn from_int(n: &Bound<'_, pyo3::types::PyAny>) -> PyResult<Self> {
        Ok(PyRealAlgebraic(RealAlgebraic::from(parse_to_ibig(n)?)))
    }

    /// The `k`-th distinct real root of the polynomial (`None` out of range).
    #[staticmethod]
    fn root_of(f: &PyIntPoly, k: usize) -> Option<Self> {
        RealAlgebraic::root_of(&f.0, k).map(PyRealAlgebraic)
    }

    fn add(&self, other: &Self) -> Self {
        PyRealAlgebraic(&self.0 + &other.0)
    }

    fn sub(&self, other: &Self) -> Self {
        PyRealAlgebraic(&self.0 - &other.0)
    }

    fn mul(&self, other: &Self) -> Self {
        PyRealAlgebraic(&self.0 * &other.0)
    }

    fn div(&self, other: &Self) -> Self {
        PyRealAlgebraic(&self.0 / &other.0)
    }

    fn rem(&self, other: &Self) -> Self {
        PyRealAlgebraic(&self.0 % &other.0)
    }

    fn neg(&self) -> Self {
        PyRealAlgebraic(RealAlgebraic::neg(&self.0))
    }

    fn recip(&self) -> Self {
        PyRealAlgebraic(self.0.recip())
    }

    fn abs(&self) -> Self {
        PyRealAlgebraic(self.0.abs())
    }

    fn powi(&self, n: i64) -> Self {
        PyRealAlgebraic(self.0.powi(n))
    }

    /// The principal real `q`-th root (`None` on even `q` of a negative).
    fn nth_root(&self, q: u64) -> Option<Self> {
        self.0.nth_root(q).map(PyRealAlgebraic)
    }

    /// Exact total comparison: −1/0/1.
    fn cmp(&self, other: &Self) -> i32 {
        match self.0.cmp(&other.0) {
            core::cmp::Ordering::Less => -1,
            core::cmp::Ordering::Equal => 0,
            core::cmp::Ordering::Greater => 1,
        }
    }

    /// The canonical minimal polynomial as an `IntPoly`.
    fn minpoly(&self) -> PyIntPoly {
        PyIntPoly(self.0.minimal_polynomial())
    }

    fn degree(&self) -> usize {
        self.0.degree()
    }

    fn is_rational(&self) -> bool {
        self.0.is_rational()
    }

    /// The current isolating interval as two `(num, den)` pairs.
    fn interval(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        let (lo, hi) = self.0.interval();
        let to_pair = |x: &RBig| -> PyResult<_> {
            let num = convert_from_ibig(x.numerator(), py)?.into_py_any(py)?;
            let den =
                convert_from_ibig(&IBig::from(x.denominator().clone()), py)?.into_py_any(py)?;
            (num, den).into_py_any(py)
        };
        (to_pair(&lo)?, to_pair(&hi)?).into_py_any(py)
    }

    /// The proven decimal prefix at `prec` digits.
    fn to_string_prec(&self, prec: usize) -> String {
        self.0.to_string_prec(prec)
    }

    /// A refined *copy* with the isolating interval narrowed below `2^-prec`
    /// (the value is unchanged; the oracle tightens enclosures on demand).
    fn refine(&self, prec: usize) -> Self {
        let mut v = self.0.clone();
        v.refine(prec);
        PyRealAlgebraic(v)
    }

    /// The exact floor as a Python int.
    fn to_integer_floor(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        convert_from_ibig(&self.0.to_integer_floor(), py)?.into_py_any(py)
    }

    fn __repr__(&self) -> String {
        format!("RealAlgebraic(deg {}) {}", self.0.degree(), self.0)
    }
}

// ---------------------------------------------------------------------------
// ComplexAlgebraic — the Phase 2 twin (Stage C8).
// ---------------------------------------------------------------------------

use dashu_algebraic::ComplexAlgebraic;

#[pyclass(name = "ComplexAlgebraic", from_py_object)]
#[derive(Clone)]
pub struct PyComplexAlgebraic(pub ComplexAlgebraic);

#[pymethods]
impl PyComplexAlgebraic {
    /// The Gaussian rational `(re_num/re_den) + (im_num/im_den)·i`.
    #[staticmethod]
    fn from_gaussian(
        re_num: &Bound<'_, pyo3::types::PyAny>,
        re_den: &Bound<'_, pyo3::types::PyAny>,
        im_num: &Bound<'_, pyo3::types::PyAny>,
        im_den: &Bound<'_, pyo3::types::PyAny>,
    ) -> PyResult<Self> {
        let re = rbig_from_pair(re_num, re_den)?;
        let im = rbig_from_pair(im_num, im_den)?;
        Ok(PyComplexAlgebraic(ComplexAlgebraic::from((re, im))))
    }

    /// The real algebraic value embedded on the real axis.
    #[staticmethod]
    fn from_real(v: &PyRealAlgebraic) -> Self {
        PyComplexAlgebraic(ComplexAlgebraic::from(v.0.clone()))
    }

    /// The imaginary unit.
    #[staticmethod]
    fn i() -> Self {
        PyComplexAlgebraic(ComplexAlgebraic::i())
    }

    /// The `k`-th distinct complex root in lexicographic (re, im) order.
    #[staticmethod]
    fn root_of(f: &PyIntPoly, k: usize) -> Option<Self> {
        ComplexAlgebraic::root_of(&f.0, k).map(PyComplexAlgebraic)
    }

    fn add(&self, other: &Self) -> Self {
        PyComplexAlgebraic(&self.0 + &other.0)
    }

    fn sub(&self, other: &Self) -> Self {
        PyComplexAlgebraic(&self.0 - &other.0)
    }

    fn mul(&self, other: &Self) -> Self {
        PyComplexAlgebraic(&self.0 * &other.0)
    }

    fn div(&self, other: &Self) -> Self {
        PyComplexAlgebraic(&self.0 / &other.0)
    }

    fn neg(&self) -> Self {
        PyComplexAlgebraic(ComplexAlgebraic::neg(&self.0))
    }

    fn recip(&self) -> Self {
        PyComplexAlgebraic(self.0.recip())
    }

    fn conjugate(&self) -> Self {
        PyComplexAlgebraic(self.0.conjugate())
    }

    fn powi(&self, n: i64) -> Self {
        PyComplexAlgebraic(self.0.powi(n))
    }

    /// The principal `q`-th root (always `Some` in ℂ for `q ≥ 1`).
    fn nth_root(&self, q: u64) -> Option<Self> {
        self.0.nth_root(q).map(PyComplexAlgebraic)
    }

    /// Exact computed equality (conjugates share the minpoly and differ).
    fn equal(&self, other: &Self) -> bool {
        self.0 == other.0
    }

    fn minpoly(&self) -> PyIntPoly {
        PyIntPoly(self.0.minimal_polynomial())
    }

    fn degree(&self) -> usize {
        self.0.degree()
    }

    fn is_rational(&self) -> bool {
        self.0.is_gaussian_rational()
    }

    fn is_real(&self) -> bool {
        self.0.is_real()
    }

    /// The real part as a `RealAlgebraic`.
    fn re(&self) -> PyRealAlgebraic {
        PyRealAlgebraic(self.0.re())
    }

    /// The imaginary part as a `RealAlgebraic`.
    fn im(&self) -> PyRealAlgebraic {
        PyRealAlgebraic(self.0.im())
    }

    /// The modulus as a `RealAlgebraic`.
    fn abs(&self) -> PyRealAlgebraic {
        PyRealAlgebraic(self.0.abs())
    }

    /// The strip test: the value as a `RealAlgebraic` if real.
    fn to_real(&self) -> Option<PyRealAlgebraic> {
        self.0.to_real().map(PyRealAlgebraic)
    }

    /// The Gaussian-rational pair `((re_num, re_den), (im_num, im_den))`, if rational.
    fn to_rational(&self, py: Python<'_>) -> PyResult<Option<pyo3::Py<pyo3::types::PyAny>>> {
        let Some((re, im)) = self.0.to_gaussian_rational() else {
            return Ok(None);
        };
        let to_pair = |x: &RBig| -> PyResult<_> {
            let num = convert_from_ibig(x.numerator(), py)?.into_py_any(py)?;
            let den =
                convert_from_ibig(&IBig::from(x.denominator().clone()), py)?.into_py_any(py)?;
            (num, den).into_py_any(py)
        };
        Ok(Some((to_pair(&re)?, to_pair(&im)?).into_py_any(py)?))
    }

    /// The current isolating rectangle as four `(num, den)` pairs
    /// `(re_lo, re_hi, im_lo, im_hi)`.
    fn rectangle(&self, py: Python<'_>) -> PyResult<pyo3::Py<pyo3::types::PyAny>> {
        let (a, b, c, d) = self.0.rectangle();
        let to_pair = |x: &RBig| -> PyResult<_> {
            let num = convert_from_ibig(x.numerator(), py)?.into_py_any(py)?;
            let den =
                convert_from_ibig(&IBig::from(x.denominator().clone()), py)?.into_py_any(py)?;
            (num, den).into_py_any(py)
        };
        (to_pair(&a)?, to_pair(&b)?, to_pair(&c)?, to_pair(&d)?).into_py_any(py)
    }

    /// The proven decimal prefix at `prec` digits per coordinate.
    fn to_string_prec(&self, prec: usize) -> String {
        self.0.to_string_prec(prec)
    }

    /// A refined *copy* with both rectangle sides narrowed below `2^-prec`
    /// (the value is unchanged; the oracle tightens enclosures on demand).
    fn refine(&self, prec: usize) -> Self {
        let mut v = self.0.clone();
        v.refine(prec);
        PyComplexAlgebraic(v)
    }

    fn __repr__(&self) -> String {
        format!("ComplexAlgebraic(deg {}) {}", self.0.degree(), self.0)
    }
}
