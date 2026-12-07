//! The arithmetic kernels shared by [`QuadraticSurd`](crate::surd::QuadraticSurd) and
//! [`ComplexQuadraticSurd`](crate::csurd::ComplexQuadraticSurd).
//!
//! The sign of the radicand `d` enters no arithmetic path — addition clears denominators,
//! multiplication folds `√d·√d = d`, the reciprocal divides by the norm — so both types
//! run **the same** kernels through [`SurdKernels`]: a tiny accessor pair over the
//! identical canonical quadruple `(p, q, d, r)`, with every field operation written once
//! as a provided method. The sign only decides which *surface* exists (order, integer
//! parts, continued fractions on the real side; the complex embedding on the other).

use dashu_base::{DivExact, Gcd, Sign, SquareRoot};
use dashu_int::IBig;
use dashu_ratio::RBig;

/// The canonical-quadruple arithmetic shared by both surd types (crate-internal).
///
/// Implementors are exactly the two quadruple structs; the required items expose their
/// (identical) field layout, and the provided methods are the field kernels — all
/// output re-canonicalized through [`canonicalize_parts`].
pub(crate) trait SurdKernels: Sized {
    /// The type's name, for panic messages.
    const NAME: &'static str;

    /// The canonical quadruple `(p, q, d, r)` by reference — the value is
    /// `(p + q·√d)/r`.
    fn surd_parts(&self) -> (&IBig, &IBig, &IBig, &IBig);

    /// Wraps a quadruple verbatim — the caller must hand over canonicalized parts
    /// (every kernel output is; the constructors canonicalize their inputs).
    fn from_raw_parts(p: IBig, q: IBig, d: IBig, r: IBig) -> Self;

    /// The multiplicative identity, for [`powi_kernel`](SurdKernels::powi_kernel).
    fn surd_one() -> Self;

    /// The additive inverse (already canonical — negation preserves primitiveness).
    fn neg_ref(&self) -> Self {
        let (p, q, d, r) = self.surd_parts();
        Self::from_raw_parts(-p.clone(), -q.clone(), d.clone(), r.clone())
    }

    /// The common field of two operands: equal radicands, or either side rational
    /// (`d = 1`).
    ///
    /// # Panics
    ///
    /// If the operands live in distinct irrational fields (`d₁ ≠ d₂`, neither `1`).
    fn common_field(&self, other: &Self) -> IBig {
        let (_, _, d1, _) = self.surd_parts();
        let (_, _, d2, _) = other.surd_parts();
        if d1 == d2 {
            d1.clone()
        } else if d1.is_one() {
            d2.clone()
        } else if d2.is_one() {
            d1.clone()
        } else {
            panic!(
                "{}: mixed irrational fields √{} and √{} — the result lives in a \
                 biquadratic field; arithmetic requires a common field",
                Self::NAME,
                d1,
                d2
            )
        }
    }

    /// The sum, componentwise over the `lcm` denominator in the common field.
    ///
    /// # Panics
    ///
    /// If the operands live in distinct irrational fields.
    fn add_ref(&self, other: &Self) -> Self {
        let d = self.common_field(other);
        let (p1, q1, _, r1) = self.surd_parts();
        let (p2, q2, _, r2) = other.surd_parts();
        // Bring both to the lcm denominator: mᵢ = rⱼ / gcd(r₁, r₂).
        let g = IBig::from(Gcd::gcd(r1, r2));
        let m_self = r2 / &g;
        let m_other = r1 / &g;
        let l = &m_self * r1;
        let (p, q, d, r) = canonicalize_parts(
            p1.clone() * &m_self + p2.clone() * &m_other,
            q1.clone() * &m_self + q2.clone() * &m_other,
            d,
            l,
        );
        Self::from_raw_parts(p, q, d, r)
    }

    /// The difference `self − other` (the [`add_ref`](SurdKernels::add_ref) kernel with
    /// the second operand negated).
    ///
    /// # Panics
    ///
    /// If the operands live in distinct irrational fields.
    fn sub_ref(&self, other: &Self) -> Self {
        let d = self.common_field(other);
        let (p1, q1, _, r1) = self.surd_parts();
        let (p2, q2, _, r2) = other.surd_parts();
        let g = IBig::from(Gcd::gcd(r1, r2));
        let m_self = r2 / &g;
        let m_other = r1 / &g;
        let l = &m_self * r1;
        let (p, q, d, r) = canonicalize_parts(
            p1.clone() * &m_self - p2.clone() * &m_other,
            q1.clone() * &m_self - q2.clone() * &m_other,
            d,
            l,
        );
        Self::from_raw_parts(p, q, d, r)
    }

    /// The product `(p₁p₂ + d·q₁q₂ + (p₁q₂ + p₂q₁)√d)/(r₁r₂)` in the common field.
    ///
    /// # Panics
    ///
    /// If the operands live in distinct irrational fields.
    fn mul_ref(&self, other: &Self) -> Self {
        let d = self.common_field(other);
        let (p1, q1, _, r1) = self.surd_parts();
        let (p2, q2, _, r2) = other.surd_parts();
        let (p, q, d, r) = canonicalize_parts(
            p1.clone() * p2 + &d * (q1.clone() * q2),
            p1.clone() * q2 + p2.clone() * q1,
            d,
            r1.clone() * r2,
        );
        Self::from_raw_parts(p, q, d, r)
    }

    /// The reciprocal `r/(p + q√d) = (p·r − q·r·√d)/(p² − q²·d)` — norm-based, exact.
    ///
    /// # Panics
    ///
    /// If the value is zero.
    #[track_caller]
    fn recip_ref(&self) -> Self {
        let (p, q, d, r) = self.surd_parts();
        assert!(
            !(p.is_zero() && q.is_zero()),
            "{}: division by zero",
            Self::NAME
        );
        // The norm denominator p² − q²·d ≠ 0 for a nonzero surd (equality would make √d
        // rational — impossible for the squarefree irrational radicands of both types);
        // canonicalize absorbs its sign.
        let (p, q, d, r) = canonicalize_parts(
            p.clone() * r,
            -(q.clone() * r),
            d.clone(),
            p.clone() * p - d * (q.clone() * q),
        );
        Self::from_raw_parts(p, q, d, r)
    }

    /// The quotient, as the product with the reciprocal of `other`.
    ///
    /// # Panics
    ///
    /// If `other` is zero, or if the operands live in distinct irrational fields.
    #[track_caller]
    fn div_ref(&self, other: &Self) -> Self {
        self.mul_ref(&other.recip_ref())
    }

    /// The `n`-th power by binary repeated multiplication.
    fn powi_kernel(&self, n: usize) -> Self {
        // Exponentiation by squaring over mul_ref; the accumulator starts at one so the
        // n = 0 case is exact without a special branch.
        let mut acc = Self::surd_one();
        let (p, q, d, r) = self.surd_parts();
        let mut base = Self::from_raw_parts(p.clone(), q.clone(), d.clone(), r.clone());
        let mut exp = n;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul_ref(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul_ref(&base);
            }
        }
        acc
    }
}

/// Reduces `(p/r, 0, 1, r)` to the canonical rational quadruple.
pub(crate) fn canonicalize_rational_parts(p: IBig, r: IBig) -> (IBig, IBig, IBig, IBig) {
    let mut p = p;
    let mut r = r;
    if r.sign() == Sign::Negative {
        p = -p;
        r = -r;
    }
    let g = IBig::from(Gcd::gcd(&p, &r));
    if !g.is_one() {
        // dashu-int's exact division: the gcd divides both parts, and `None` (a non-divisor)
        // would be a logic error — it panics in every build.
        p = DivExact::div_exact(p, g.clone(), &()).expect("the gcd divides p");
        r = DivExact::div_exact(r, g, &()).expect("the gcd divides r");
    }
    (p, IBig::ZERO, IBig::ONE, r)
}

/// Reduces a surd quadruple `(p, q, d, r)` (any denominator sign, `d` a squarefree
/// irrational radicand) to canonical form: `r > 0` and the three-way
/// `gcd(|p|, |q|, r)` divided out.
pub(crate) fn canonicalize_surd_parts(
    p: IBig,
    q: IBig,
    d: IBig,
    r: IBig,
) -> (IBig, IBig, IBig, IBig) {
    let mut p = p;
    let mut q = q;
    let mut r = r;
    if r.sign() == Sign::Negative {
        p = -p;
        q = -q;
        r = -r;
    }
    let g = IBig::from(Gcd::gcd(Gcd::gcd(&p, &q), &r));
    if !g.is_one() {
        p = DivExact::div_exact(p, g.clone(), &()).expect("the gcd divides p");
        q = DivExact::div_exact(q, g.clone(), &()).expect("the gcd divides q");
        r = DivExact::div_exact(r, g, &()).expect("the gcd divides r");
    }
    (p, q, d, r)
}

/// The single normalization entry point for arithmetic output: dispatches on the surd
/// numerator (`q = 0` collapses to the rational canonical field `d = 1`).
pub(crate) fn canonicalize_parts(p: IBig, q: IBig, d: IBig, r: IBig) -> (IBig, IBig, IBig, IBig) {
    if q.is_zero() {
        canonicalize_rational_parts(p, r)
    } else {
        canonicalize_surd_parts(p, q, d, r)
    }
}

/// The rational square root of `v`, when `v ≥ 0` is a square in ℚ — exact `isqrt`
/// checks on the reduced numerator and denominator (both must be perfect squares).
pub(crate) fn is_rational_square(v: &RBig) -> Option<RBig> {
    if v.numerator().sign() == Sign::Negative {
        return None;
    }
    use dashu_base::UnsignedAbs;
    let num = v.numerator().clone().unsigned_abs();
    let den = v.denominator().clone();
    let (sn, sd) = (num.sqrt(), den.clone().sqrt());
    if &sn * &sn == num && &sd * &sd == den {
        Some(RBig::from_parts(IBig::from(sn), sd))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_rational_square_basics() {
        use dashu_macros::rbig;
        assert_eq!(is_rational_square(&rbig!(9 / 16)), Some(rbig!(3 / 4)));
        assert_eq!(is_rational_square(&rbig!(2)), None);
        assert_eq!(is_rational_square(&rbig!(0)), Some(rbig!(0)));
        assert_eq!(is_rational_square(&-rbig!(4)), None);
        assert_eq!(is_rational_square(&rbig!(1)), Some(rbig!(1)));
    }
}
