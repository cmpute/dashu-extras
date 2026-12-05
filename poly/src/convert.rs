//! Cross-type conversions and rational lifting for the approximate tier.

use dashu_base::Approximation;
use dashu_base::BitTest;
use dashu_cmplx::CBig;
use dashu_float::FBig;
use dashu_float::round::Round;
use dashu_int::Word;
use dashu_ratio::RBig;

use crate::lift::CanLiftRational;
use crate::poly::{IntPoly, Poly, RatPoly};

impl From<&IntPoly> for RatPoly {
    /// The exact embedding of an integer polynomial into the rational tier — lossless
    /// by construction (every integer is a rational).
    fn from(f: &IntPoly) -> Self {
        f.iter().cloned().map(RBig::from).collect()
    }
}

impl<R: Round, const B: Word> From<&IntPoly> for Poly<FBig<R, B>> {
    /// The lossy embedding of an integer polynomial into the float tier — lossless in
    /// value for the unlimited-precision contexts [`FBig::from`] produces; rounding only
    /// enters later arithmetic.
    fn from(f: &IntPoly) -> Self {
        f.iter().map(|c| FBig::from(c.clone())).collect()
    }
}

impl<R: Round, const B: Word> From<&IntPoly> for Poly<CBig<R, B>> {
    /// The complex embedding of an integer polynomial (real coefficients).
    fn from(f: &IntPoly) -> Self {
        f.iter().map(|c| CBig::from(c.clone())).collect()
    }
}

impl<R: Round, const B: Word> CanLiftRational for FBig<R, B> {
    fn from_rational(q: &RBig) -> Option<Self> {
        // Exact-only by contract: a rational embeds iff its reduced denominator
        // divides a power of the base — detectable as an exact `to_float` at the value's
        // natural size (prec covers numerator and denominator, so exactly-representable
        // values never round).
        let prec = q.numerator().bit_len() + q.denominator().bit_len() + 2;
        match q.to_float(prec) {
            Approximation::Exact(v) => Some(v),
            Approximation::Inexact(..) => None,
        }
    }
}

impl<R: Round, const B: Word> CanLiftRational for CBig<R, B> {
    fn from_rational(q: &RBig) -> Option<Self> {
        // Exact iff the real embedding is (imaginary part zero).
        Some(CBig::from(FBig::from_rational(q)?))
    }
}
