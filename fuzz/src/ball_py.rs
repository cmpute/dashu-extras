//! Minimal, fuzz-focused PyO3 binding of `dashu_ball::Ball`.
//!
//! Method-only (no dunder operators / `__repr__`): the fuzz harness constructs balls, runs each
//! operation at a given precision, and reads back the exact dyadic midpoint/radius/endpoints to
//! compare against `python-flint`'s `arb`. See `tests/_oracle.py` for the comparison.

use dashu_ball::{Ball, Radius, e, log_sqrt_2pi, log2, log10, pi, sqrt_pi};
use dashu_base::Sign;
use dashu_float::Repr;
use pyo3::Bound;
use pyo3::prelude::*;

use crate::convert::{parse_to_ibig, repr_to_sig_exp};

#[pyclass(name = "Ball", from_py_object)]
#[derive(Clone)]
pub struct PyBall(pub Ball);

#[pymethods]
impl PyBall {
    // ===================== Construction =====================

    /// `[sig·2^exp ± 2^rad_exp]`. `sig` is a Python int (arbitrary precision; sign in the int).
    /// This is the primary constructor for the fuzz harness — both sides (dashu and flint) build
    /// the identical ball from these exact dyadic parts.
    #[staticmethod]
    fn from_parts(sig: &Bound<'_, PyAny>, exp: isize, rad_exp: isize) -> PyResult<Self> {
        let ibig = parse_to_ibig(sig)?;
        let mid = Repr::new(ibig, exp);
        let rad = Radius::from_pow2(rad_exp);
        Ok(PyBall(Ball::from_parts(mid, rad)))
    }

    /// Exact ball from a Python integer (`rad = 0`).
    #[staticmethod]
    fn from_int(n: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(PyBall(Ball::from_int(parse_to_ibig(n)?)))
    }

    /// Exact ball from an `f64` (`±∞` → ±∞ point balls, `NaN` → indeterminate).
    #[staticmethod]
    fn from_f64(c: f64) -> Self {
        PyBall(Ball::from_f64(c))
    }

    // --- Named constants (as static factories, since const pyclasses need extra ceremony) ---
    #[staticmethod]
    fn zero() -> Self {
        PyBall(Ball::ZERO)
    }
    #[staticmethod]
    fn one() -> Self {
        PyBall(Ball::ONE)
    }
    #[staticmethod]
    fn neg_one() -> Self {
        PyBall(Ball::NEG_ONE)
    }
    #[staticmethod]
    fn positive_infinity() -> Self {
        PyBall(Ball::POSITIVE_INFINITY)
    }
    #[staticmethod]
    fn negative_infinity() -> Self {
        PyBall(Ball::NEGATIVE_INFINITY)
    }
    #[staticmethod]
    fn indeterminate() -> Self {
        PyBall(Ball::INDETERMINATE)
    }
    #[staticmethod]
    fn unit_interval() -> Self {
        PyBall(Ball::UNIT_INTERVAL)
    }

    // --- Mathematical constants: the crate-root free functions as static factories ---
    /// π at `prec` (a ball enclosing π; the oracle cross-checks it against flint).
    #[staticmethod]
    fn pi(prec: usize) -> Self {
        PyBall(pi(prec))
    }
    /// e at `prec`.
    #[staticmethod]
    fn e(prec: usize) -> Self {
        PyBall(e(prec))
    }
    /// ln 2 at `prec`.
    #[staticmethod]
    fn log2(prec: usize) -> Self {
        PyBall(log2(prec))
    }
    /// ln 10 at `prec`.
    #[staticmethod]
    fn log10(prec: usize) -> Self {
        PyBall(log10(prec))
    }
    /// √π at `prec`.
    #[staticmethod]
    fn sqrt_pi(prec: usize) -> Self {
        PyBall(sqrt_pi(prec))
    }
    /// ln √(2π) at `prec`.
    #[staticmethod]
    fn log_sqrt_2pi(prec: usize) -> Self {
        PyBall(log_sqrt_2pi(prec))
    }

    // ===================== Arithmetic (prec-taking) =====================

    fn add(&self, other: &PyBall, prec: usize) -> Self {
        PyBall(self.0.add(&other.0, prec))
    }
    fn sub(&self, other: &PyBall, prec: usize) -> Self {
        PyBall(self.0.sub(&other.0, prec))
    }
    fn mul(&self, other: &PyBall, prec: usize) -> Self {
        PyBall(self.0.mul(&other.0, prec))
    }
    fn div(&self, other: &PyBall, prec: usize) -> Self {
        PyBall(self.0.div(&other.0, prec))
    }
    fn sqr(&self, prec: usize) -> Self {
        PyBall(self.0.sqr(prec))
    }
    fn fma(&self, b: &PyBall, c: &PyBall, negative: bool, prec: usize) -> Self {
        PyBall(self.0.fma(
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
    fn mul_pow2(&self, e: isize) -> Self {
        PyBall(self.0.mul_pow2(e))
    }
    fn inv(&self, prec: usize) -> Self {
        PyBall(self.0.inv(prec))
    }

    // ===================== Powers & roots (prec-taking) =====================

    fn sqrt(&self, prec: usize) -> Self {
        PyBall(self.0.sqrt(prec))
    }
    fn rsqrt(&self, prec: usize) -> Self {
        PyBall(self.0.rsqrt(prec))
    }
    fn nth_root(&self, n: usize, prec: usize) -> Self {
        PyBall(self.0.nth_root(n, prec))
    }
    fn powi(&self, n: i64, prec: usize) -> Self {
        PyBall(self.0.powi(n, prec))
    }
    fn pow(&self, exp: &PyBall, prec: usize) -> Self {
        PyBall(self.0.pow(&exp.0, prec))
    }
    fn hypot(&self, other: &PyBall, prec: usize) -> Self {
        PyBall(self.0.hypot(&other.0, prec))
    }

    // ===================== exp / log (prec-taking) =====================

    fn exp(&self, prec: usize) -> Self {
        PyBall(self.0.exp(prec))
    }
    fn exp_m1(&self, prec: usize) -> Self {
        PyBall(self.0.exp_m1(prec))
    }
    fn log(&self, prec: usize) -> Self {
        PyBall(self.0.log(prec))
    }
    fn log1p(&self, prec: usize) -> Self {
        PyBall(self.0.log1p(prec))
    }
    fn log_base(&self, base: &PyBall, prec: usize) -> Self {
        PyBall(self.0.log_base(&base.0, prec))
    }

    // ===================== trigonometric (prec-taking) =====================

    fn sin(&self, prec: usize) -> Self {
        PyBall(self.0.sin(prec))
    }
    fn cos(&self, prec: usize) -> Self {
        PyBall(self.0.cos(prec))
    }
    fn tan(&self, prec: usize) -> Self {
        PyBall(self.0.tan(prec))
    }
    fn asin(&self, prec: usize) -> Self {
        PyBall(self.0.asin(prec))
    }
    fn acos(&self, prec: usize) -> Self {
        PyBall(self.0.acos(prec))
    }
    fn atan(&self, prec: usize) -> Self {
        PyBall(self.0.atan(prec))
    }
    /// `atan2(self = y, x)` — the argument of `(x, y)`.
    fn atan2(&self, x: &PyBall, prec: usize) -> Self {
        PyBall(self.0.atan2(&x.0, prec))
    }
    fn sin_pi(&self, prec: usize) -> Self {
        PyBall(self.0.sin_pi(prec))
    }
    fn cos_pi(&self, prec: usize) -> Self {
        PyBall(self.0.cos_pi(prec))
    }
    fn tan_pi(&self, prec: usize) -> Self {
        PyBall(self.0.tan_pi(prec))
    }
    fn sin_cos(&self, prec: usize) -> (Self, Self) {
        let (s, c) = self.0.sin_cos(prec);
        (PyBall(s), PyBall(c))
    }
    fn sin_cos_pi(&self, prec: usize) -> (Self, Self) {
        let (s, c) = self.0.sin_cos_pi(prec);
        (PyBall(s), PyBall(c))
    }

    // ===================== hyperbolic (prec-taking) =====================

    fn sinh(&self, prec: usize) -> Self {
        PyBall(self.0.sinh(prec))
    }
    fn cosh(&self, prec: usize) -> Self {
        PyBall(self.0.cosh(prec))
    }
    fn sinh_pi(&self, prec: usize) -> Self {
        PyBall(self.0.sinh_pi(prec))
    }
    fn cosh_pi(&self, prec: usize) -> Self {
        PyBall(self.0.cosh_pi(prec))
    }
    fn tanh(&self, prec: usize) -> Self {
        PyBall(self.0.tanh(prec))
    }
    fn asinh(&self, prec: usize) -> Self {
        PyBall(self.0.asinh(prec))
    }
    fn acosh(&self, prec: usize) -> Self {
        PyBall(self.0.acosh(prec))
    }
    fn atanh(&self, prec: usize) -> Self {
        PyBall(self.0.atanh(prec))
    }
    fn sinh_cosh(&self, prec: usize) -> (Self, Self) {
        let (s, c) = self.0.sinh_cosh(prec);
        (PyBall(s), PyBall(c))
    }
    fn sinh_cosh_pi(&self, prec: usize) -> (Self, Self) {
        let (s, c) = self.0.sinh_cosh_pi(prec);
        (PyBall(s), PyBall(c))
    }

    // ===================== Sign & predicates =====================

    fn neg(&self) -> Self {
        PyBall(self.0.neg())
    }
    fn abs(&self) -> Self {
        PyBall(self.0.abs())
    }

    fn is_positive(&self) -> bool {
        self.0.is_positive()
    }
    fn is_negative(&self) -> bool {
        self.0.is_negative()
    }
    fn is_nonnegative(&self) -> bool {
        self.0.is_nonnegative()
    }
    fn is_nonpositive(&self) -> bool {
        self.0.is_nonpositive()
    }
    fn contains_zero(&self) -> bool {
        self.0.contains_zero()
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

    // ===================== Comparison / set operations =====================

    fn contains(&self, other: &PyBall) -> bool {
        self.0.contains(&other.0)
    }
    fn overlaps(&self, other: &PyBall) -> bool {
        self.0.overlaps(&other.0)
    }
    fn union(&self, other: &PyBall) -> Self {
        PyBall(self.0.union(&other.0))
    }
    fn intersection(&self, other: &PyBall) -> Option<Self> {
        self.0.intersection(&other.0).map(PyBall)
    }

    /// Whether the point `sig·2^exp` lies in this ball's interval.
    fn contains_point(&self, sig: &Bound<'_, PyAny>, exp: isize) -> PyResult<bool> {
        let p = Repr::new(parse_to_ibig(sig)?, exp);
        Ok(self.0.contains_point(&p))
    }

    // ===================== Readback (exact, for the oracle) =====================

    /// Midpoint as `(significand: int, exponent: int)`; value = `significand · 2^exponent`.
    /// For an infinite midpoint the significand is `0` (consult `mid_is_infinite` / `mid_sign`).
    fn mid_sig_exp(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, isize)> {
        repr_to_sig_exp(self.0.midpoint(), py)
    }

    /// Radius raw parts `(significand: u64, exponent: int)`; value = `significand · 2^(exp − 64)`.
    /// `(0, 0)` is the zero radius, `(0, 2^63 − 1)` is `+∞` (the whole-line ball). The exponent
    /// is an `isize` (matching the `Radius` field), always within Python's int.
    fn rad_sig_exp(&self) -> (u64, isize) {
        self.0.radius().to_parts()
    }

    /// Exact lower endpoint `mid − rad` as `(significand, exponent)`; `−∞` for a whole-line ball.
    fn lower_sig_exp(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, isize)> {
        repr_to_sig_exp(&self.0.lower_bound(), py)
    }

    /// Exact upper endpoint `mid + rad` as `(significand, exponent)`; `+∞` for a whole-line ball.
    fn upper_sig_exp(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, isize)> {
        repr_to_sig_exp(&self.0.upper_bound(), py)
    }

    /// `True` iff the radius is `+∞` — dashu's whole-line "indeterminate" ball (its NaN analogue).
    fn is_indeterminate(&self) -> bool {
        self.0.radius().is_infinite()
    }

    /// `True` iff the midpoint is `±∞`.
    fn mid_is_infinite(&self) -> bool {
        self.0.midpoint().is_infinite()
    }

    /// Sign of the midpoint as `+1` / `−1` (used to orient ±∞ endpoints when comparing).
    fn mid_sign(&self) -> i8 {
        match self.0.midpoint().sign() {
            Sign::Positive => 1,
            Sign::Negative => -1,
        }
    }

    /// Number of significant bits in the midpoint (Arb's `arb_bits`).
    /// The decimal rendering (Stage 12): `digits` midpoint digits, `no_radius` suppresses.
    fn render(&self, digits: usize, no_radius: bool) -> String {
        self.0.to_str_digits(digits, no_radius)
    }
    /// Parse a decimal ball string (the `FromStr` surface).
    #[staticmethod]
    fn from_str(s: String) -> PyResult<Self> {
        use std::str::FromStr;
        dashu_ball::Ball::from_str(&s)
            .map(PyBall)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }
    /// `(value, error)` of `to_f64` (the error is `None` when exact).
    fn to_f64_pair(&self) -> (f64, Option<f64>) {
        use dashu_base::Approximation;
        match self.0.to_f64() {
            Approximation::Exact(v) => (v, None),
            Approximation::Inexact(v, e) => (v, Some(e)),
        }
    }
    fn bits(&self) -> usize {
        self.0.bits()
    }
}
