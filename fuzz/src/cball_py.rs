//! Minimal, fuzz-focused PyO3 binding of `dashu_ball::CBall`.
//!
//! Mirrors `ball_py.rs`: method-only, construct from exact dyadic parts, run each operation at a
//! given precision, and read back the two axis balls (`re()`/`im()` — every further readback is
//! `PyBall`'s) to compare against `python-flint`'s `acb`. See `tests/_oracle.py`.

use crate::ball_py::PyBall;
use crate::convert::parse_to_ibig;
use dashu_ball::CBall;
use pyo3::Bound;
use pyo3::prelude::*;

#[pyclass(name = "CBall", from_py_object)]
#[derive(Clone)]
pub struct PyCBall(pub CBall);

#[pymethods]
impl PyCBall {
    // ===================== Construction =====================

    /// `{re ± rad_re} + i·{im ± rad_im}` from two axis balls — the primary constructor.
    #[staticmethod]
    fn from_parts(re: &PyBall, im: &PyBall) -> Self {
        PyCBall(CBall::from_parts(re.0.clone(), im.0.clone()))
    }

    /// A real-axis complex ball (`im` exactly zero).
    #[staticmethod]
    fn from_re(re: &PyBall) -> Self {
        PyCBall(CBall::from_re(re.0.clone()))
    }

    /// Exact real-axis ball from a Python integer.
    #[staticmethod]
    fn from_int(n: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(PyCBall(CBall::from_int(parse_to_ibig(n)?)))
    }

    /// Exact real-axis ball from an `f64` (`NaN` → the whole plane).
    #[staticmethod]
    fn from_f64(c: f64) -> Self {
        PyCBall(CBall::from_f64(c))
    }

    // --- Named constants (static factories, as in `ball_py`) ---
    #[staticmethod]
    fn zero() -> Self {
        PyCBall(CBall::ZERO)
    }
    #[staticmethod]
    fn one() -> Self {
        PyCBall(CBall::ONE)
    }
    #[staticmethod]
    fn neg_one() -> Self {
        PyCBall(CBall::NEG_ONE)
    }
    #[staticmethod]
    fn i() -> Self {
        PyCBall(CBall::I)
    }
    #[staticmethod]
    fn indeterminate() -> Self {
        PyCBall(CBall::INDETERMINATE)
    }

    // ===================== Arithmetic (prec-taking) =====================

    fn add(&self, other: &PyCBall, prec: usize) -> Self {
        PyCBall(self.0.add(&other.0, prec))
    }
    fn sub(&self, other: &PyCBall, prec: usize) -> Self {
        PyCBall(self.0.sub(&other.0, prec))
    }
    fn mul(&self, other: &PyCBall, prec: usize) -> Self {
        PyCBall(self.0.mul(&other.0, prec))
    }
    fn div(&self, other: &PyCBall, prec: usize) -> Self {
        PyCBall(self.0.div(&other.0, prec))
    }
    fn sqr(&self, prec: usize) -> Self {
        PyCBall(self.0.sqr(prec))
    }
    fn fma(&self, b: &PyCBall, c: &PyCBall, negative: bool, prec: usize) -> Self {
        PyCBall(self.0.fma(
            &b.0,
            &c.0,
            if negative {
                dashu_base::Sign::Negative
            } else {
                dashu_base::Sign::Positive
            },
            prec,
        ))
    }
    fn inv(&self, prec: usize) -> Self {
        PyCBall(self.0.inv(prec))
    }
    fn abs(&self, prec: usize) -> PyBall {
        PyBall(self.0.abs(prec))
    }
    fn arg(&self, prec: usize) -> PyBall {
        PyBall(self.0.arg(prec))
    }
    fn sgn(&self, prec: usize) -> Self {
        PyCBall(self.0.sgn(prec))
    }

    // ===================== Transcendentals (Stage 11) =====================

    fn exp(&self, prec: usize) -> Self {
        PyCBall(self.0.exp(prec))
    }
    fn log(&self, prec: usize) -> Self {
        PyCBall(self.0.log(prec))
    }
    fn exp_pi_i(&self, prec: usize) -> Self {
        PyCBall(self.0.exp_pi_i(prec))
    }
    fn sqrt(&self, prec: usize) -> Self {
        PyCBall(self.0.sqrt(prec))
    }
    fn rsqrt(&self, prec: usize) -> Self {
        PyCBall(self.0.rsqrt(prec))
    }
    fn nth_root(&self, n: usize, prec: usize) -> Self {
        PyCBall(self.0.nth_root(n, prec))
    }
    fn powi(&self, n: i64, prec: usize) -> Self {
        PyCBall(self.0.powi(n, prec))
    }
    fn pow(&self, exp: &PyCBall, prec: usize) -> Self {
        PyCBall(self.0.pow(&exp.0, prec))
    }
    fn sin(&self, prec: usize) -> Self {
        PyCBall(self.0.sin(prec))
    }
    fn cos(&self, prec: usize) -> Self {
        PyCBall(self.0.cos(prec))
    }
    fn tan(&self, prec: usize) -> Self {
        PyCBall(self.0.tan(prec))
    }
    fn asin(&self, prec: usize) -> Self {
        PyCBall(self.0.asin(prec))
    }
    fn acos(&self, prec: usize) -> Self {
        PyCBall(self.0.acos(prec))
    }
    fn atan(&self, prec: usize) -> Self {
        PyCBall(self.0.atan(prec))
    }
    fn sinh(&self, prec: usize) -> Self {
        PyCBall(self.0.sinh(prec))
    }
    fn cosh(&self, prec: usize) -> Self {
        PyCBall(self.0.cosh(prec))
    }
    fn tanh(&self, prec: usize) -> Self {
        PyCBall(self.0.tanh(prec))
    }
    fn asinh(&self, prec: usize) -> Self {
        PyCBall(self.0.asinh(prec))
    }
    fn acosh(&self, prec: usize) -> Self {
        PyCBall(self.0.acosh(prec))
    }
    fn atanh(&self, prec: usize) -> Self {
        PyCBall(self.0.atanh(prec))
    }

    // ===================== Exact operations =====================

    fn conj(&self) -> Self {
        PyCBall(self.0.conj())
    }
    fn mul_i(&self, negative: bool) -> Self {
        PyCBall(self.0.mul_i(negative))
    }
    fn neg(&self) -> Self {
        PyCBall(self.0.neg())
    }

    // ===================== Predicates / comparison =====================

    fn is_real(&self) -> bool {
        self.0.is_real()
    }
    fn is_exact(&self) -> bool {
        self.0.is_exact()
    }
    fn is_finite(&self) -> bool {
        self.0.is_finite()
    }
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }
    fn is_int(&self) -> bool {
        self.0.is_int()
    }
    fn contains_zero(&self) -> bool {
        self.0.contains_zero()
    }
    fn bits(&self) -> usize {
        self.0.bits()
    }
    fn contains(&self, other: &PyCBall) -> bool {
        self.0.contains(&other.0)
    }
    fn overlaps(&self, other: &PyCBall) -> bool {
        self.0.overlaps(&other.0)
    }

    // ===================== Readback (exact, for the oracle) =====================

    /// The real-axis ball (all further readback — endpoints, radius parts, indeterminacy — is
    /// `PyBall`'s).
    fn re(&self) -> PyBall {
        PyBall(self.0.re().clone())
    }

    /// The imaginary-axis ball.
    fn im(&self) -> PyBall {
        PyBall(self.0.im().clone())
    }
}
