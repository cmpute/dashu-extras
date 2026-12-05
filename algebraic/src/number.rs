//! The [`RealAlgebraic`] type: representation, invariants, canonicalization, classification.

use core::cmp::Ordering;

use dashu_base::Sign;
use dashu_int::IBig;
use dashu_poly::IntPoly;
use dashu_ratio::RBig;

/// An exact **real algebraic number**: a real root of its canonical minimal polynomial
/// `poly` (nonconstant, primitive, irreducible over ℤ, positive leading coefficient),
/// pinned down by the exact rational isolating interval `[lo, hi]`.
///
/// The invariants (debug-asserted at every construction site, maintained eagerly):
///
/// 1. `poly` is *the* minimal polynomial of the value — so equal values carry identical
///    polynomials, and structural equality on `poly` coincides with mathematical equality.
/// 2. The interval isolates exactly one distinct root of `poly` in the closed-interval
///    sense: when `lo < hi` both endpoints are non-roots, the root lies in the open
///    interior, and the open-interval root count is exactly 1; when `lo == hi` the value
///    *is* that rational endpoint and `poly` is linear.
/// 3. `lo ≤ hi`, both exact rationals; `lo == hi` exactly in the rational case above.
///
/// Irreducibility makes `poly` squarefree (a repeated root would give a nontrivial
/// `gcd(f, f′)`), so the isolated root is *simple* — the endpoint signs are opposite and
/// sign-based bisection refines the interval without Sturm machinery.
///
/// Rationals live uniformly as degree-1 values (`poly = q·x − p` for `p/q` in lowest
/// terms, `lo == hi == p/q`): no enum fast path, one shape for every algorithm.
#[derive(Clone, Debug)]
pub struct RealAlgebraic {
    pub(crate) poly: IntPoly,
    pub(crate) lo: RBig,
    pub(crate) hi: RBig,
}

impl RealAlgebraic {
    /// Assembles a value from parts, trusting the caller for the mathematical content
    /// (irreducibility comes from the algorithm, never checked) — the single construction
    /// funnel; every path funnels here after canonicalizing, so the debug assertions below
    /// guard the whole crate.
    pub(crate) fn from_parts(poly: IntPoly, lo: RBig, hi: RBig) -> Self {
        debug_assert!(
            invariants_hold(&poly, &lo, &hi),
            "invariant violation: {poly:?} on [{lo}, {hi}]"
        );
        Self { poly, lo, hi }
    }

    /// The canonical form of a would-be minimal polynomial: primitive part with positive
    /// leading coefficient. Polynomial automorphisms (translation, dilation, reflection,
    /// reversal) and `factor_over_z` outputs pass through here on their way in.
    pub(crate) fn canonical_poly(p: IntPoly) -> IntPoly {
        let mut p = p.into_primitive_part();
        if p.lc().is_some_and(|c| c.sign() == Sign::Negative) {
            p = p.neg();
        }
        p
    }

    /// The **minimal polynomial** of the value: nonconstant, primitive, irreducible over ℤ,
    /// positive leading coefficient (a clone of the stored canonical form).
    pub fn minimal_polynomial(&self) -> IntPoly {
        self.poly.clone()
    }

    /// The degree of the minimal polynomial — `1` exactly for rational values.
    pub fn degree(&self) -> usize {
        self.poly
            .degree()
            .expect("the minimal polynomial is nonconstant")
    }

    /// Whether the value is rational (equivalently: of degree 1).
    pub fn is_rational(&self) -> bool {
        self.degree() == 1
    }

    /// The exact rational value, if the degree is 1 (`None` for irrational values).
    pub fn to_rational(&self) -> Option<RBig> {
        if !self.is_rational() {
            return None;
        }
        debug_assert_eq!(self.lo, self.hi);
        Some(self.lo.clone())
    }

    /// Whether the value is an integer (a rational with unit denominator).
    pub fn is_integer(&self) -> bool {
        self.is_rational() && self.lo.is_int()
    }

    /// Whether the value is zero.
    pub fn is_zero(&self) -> bool {
        self.lo == self.hi && self.lo.is_zero()
    }

    /// Whether the value is one.
    pub fn is_one(&self) -> bool {
        self.lo == self.hi && self.lo.is_one()
    }

    /// The exact sign of the value (dashu's two-valued convention: zero is positive).
    ///
    /// Decided from the isolating interval when it already excludes zero; otherwise the
    /// interval is bisected (on a local copy) until it does.
    pub fn sign(&self) -> Sign {
        if self.lo == self.hi {
            return self.lo.sign();
        }
        if self.lo.sign() == Sign::Positive {
            return Sign::Positive;
        }
        if self.hi.sign() == Sign::Negative {
            return Sign::Negative;
        }
        // Zero lies in the open interval, hence is not the root (it is irrational there):
        // refine until it falls outside — terminating because the root is a positive
        // distance away from zero.
        let mut iv = (self.lo.clone(), self.hi.clone());
        match self.poly.cmp_with_rational(&mut iv, &RBig::ZERO) {
            Ordering::Less => Sign::Negative,
            Ordering::Equal | Ordering::Greater => Sign::Positive,
        }
    }
}

/// Checks invariants 1–3 of the [representation](RealAlgebraic) (the cheap structural
/// parts; irreducibility is guaranteed by the construction paths and never re-derived).
pub(crate) fn invariants_hold(poly: &IntPoly, lo: &RBig, hi: &RBig) -> bool {
    let Some(deg) = poly.degree() else {
        return false; // zero or constant polynomials are not minimal polynomials
    };
    if poly.lc().is_none_or(|c| c.sign() != Sign::Positive) {
        return false;
    }
    if poly.content() != IBig::ONE {
        return false;
    }
    if lo > hi {
        return false;
    }
    if lo == hi {
        // The rational case: a linear polynomial vanishing exactly at the endpoint.
        return deg == 1 && poly.sign_at(lo).is_none();
    }
    // The irrational case: exactly one root strictly inside, endpoints non-roots.
    poly.sign_at(lo).is_some() && poly.sign_at(hi).is_some() && poly.count_real_roots(lo, hi) == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    #[test]
    fn invariants_reject_malformed_representations() {
        let zero = RBig::ZERO;
        let one = RBig::ONE;

        // A zero/constant polynomial is never a minimal polynomial.
        assert!(!invariants_hold(&IntPoly::new(), &zero, &zero));
        assert!(!invariants_hold(&ip(&[5]), &zero, &zero));
        // Non-primitive or negative-lc input.
        assert!(!invariants_hold(&ip(&[-4, 0, 2]), &zero, &zero));
        assert!(!invariants_hold(&ip(&[2, 0, -1]), &one, &one));
        // lo > hi.
        assert!(!invariants_hold(&ip(&[-2, 0, 1]), &one, &zero));

        // Rational singleton: only the linear polynomial vanishing there.
        assert!(invariants_hold(&ip(&[-3, 2]), &rbig!(3 / 2), &rbig!(3 / 2)));
        assert!(!invariants_hold(
            &ip(&[-3, 2]),
            &rbig!(5 / 2),
            &rbig!(5 / 2)
        ));
        // A quadratic with a rational singleton interval is malformed (irrational only).
        assert!(!invariants_hold(&ip(&[-2, 0, 1]), &zero, &zero));

        // Irrational case: x² − 2 around √2 — endpoints non-roots, exactly one root inside.
        assert!(invariants_hold(&ip(&[-2, 0, 1]), &rbig!(1), &rbig!(2)));
        // …but the whole span [−2, 2] holds two roots, and [2, 3] holds none.
        assert!(!invariants_hold(&ip(&[-2, 0, 1]), &rbig!(2), &rbig!(2)));
        assert!(!invariants_hold(&ip(&[-2, 0, 1]), &rbig!(2), &rbig!(3)));
    }

    #[test]
    fn canonical_poly_normalizes() {
        // Content and leading sign both need fixing: −6x² + 12 → x² − 2.
        assert_eq!(
            RealAlgebraic::canonical_poly(ip(&[12, 0, -6])),
            ip(&[-2, 0, 1])
        );
        // Already canonical passes through.
        assert_eq!(
            RealAlgebraic::canonical_poly(ip(&[-2, 0, 1])),
            ip(&[-2, 0, 1])
        );
    }
}
