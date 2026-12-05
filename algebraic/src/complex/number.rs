//! The [`ComplexAlgebraic`] struct: representation, invariants, canonicalization,
//! and classification.

use dashu_base::{Sign, UnsignedAbs};
use dashu_int::IBig;
use dashu_poly::IntPoly;
use dashu_ratio::RBig;

use super::construct::Rect;
use super::winding::{Winding, count_roots, edge_polys, eval_qpoint};

/// An exact **complex algebraic number**: a complex root of its canonical minimal
/// polynomial `poly` (nonconstant, primitive, irreducible over ℤ, *real* coefficients,
/// positive leading coefficient), pinned down by a closed isolating rectangle
/// `[re_lo, re_hi] × [im_lo, im_hi]` with rational corners — the complex twin of
/// [`RealAlgebraic`](crate::RealAlgebraic), in the `Ball`/`CBall` pair pattern.
///
/// The invariants (debug-asserted at the single construction funnel, maintained
/// eagerly):
///
/// 1. `poly` is *the* minimal polynomial of the value — equal values carry identical
///    polynomials; the polynomial determines the value up to conjugacy (its root set).
/// 2. The closed rectangle contains the value and **exactly one distinct root** of
///    `poly`, strictly inside when the rectangle has positive area (the winding
///    certificate certifies it root-free on the boundary).
/// 3. A side collapse (`re_lo == re_hi`, resp. `im_lo == im_hi`) **implies** the
///    value's coordinate *is* that rational (closed-box containment forces it); the
///    converse is deliberately false — `root_of` boxes around rational coordinates
///    keep positive width (`i` has re-coordinate exactly 0 in a subdivision box).
///    Collapsed sides arise only through exact constructors.
///
/// The uniform shapes (no enum): Gaussian rationals are point rectangles with the
/// degree-≤2 minpoly `x² − 2a·x + (a² + b²)` (linear when `b = 0`); real algebraic
/// values carry `im = [0, 0]` and the real crate's Sturm-certified interval;
/// everything else is a winding-certified positive-area rectangle.
#[derive(Clone, Debug)]
pub struct ComplexAlgebraic {
    pub(crate) poly: IntPoly,
    pub(crate) re_lo: RBig,
    pub(crate) re_hi: RBig,
    pub(crate) im_lo: RBig,
    pub(crate) im_hi: RBig,
}

impl ComplexAlgebraic {
    /// Assembles a value from parts, trusting the caller for the mathematical content
    /// (irreducibility comes from the algorithm, never checked) — the single
    /// construction funnel; every path funnels here after canonicalizing.
    pub(crate) fn from_parts(
        poly: IntPoly,
        re_lo: RBig,
        re_hi: RBig,
        im_lo: RBig,
        im_hi: RBig,
    ) -> Self {
        debug_assert!(
            invariants_hold(&poly, &re_lo, &re_hi, &im_lo, &im_hi),
            "invariant violation: {poly:?} on [{re_lo}, {re_hi}] × [{im_lo}, {im_hi}]"
        );
        Self {
            poly,
            re_lo,
            re_hi,
            im_lo,
            im_hi,
        }
    }

    /// The isolating rectangle as a [`Rect`] (in isolation/refinement flight).
    pub(crate) fn rect(&self) -> Rect {
        Rect {
            re_lo: self.re_lo.clone(),
            re_hi: self.re_hi.clone(),
            im_lo: self.im_lo.clone(),
            im_hi: self.im_hi.clone(),
        }
    }

    /// The canonical form of a would-be minimal polynomial: primitive part with
    /// positive leading coefficient (the real crate's funnel, verbatim).
    pub(crate) fn canonical_poly(p: IntPoly) -> IntPoly {
        let mut p = p.into_primitive_part();
        if p.lc().is_some_and(|c| c.sign() == Sign::Negative) {
            p = p.neg();
        }
        p
    }

    /// The **minimal polynomial** of the value: nonconstant, primitive, irreducible
    /// over ℤ with real coefficients and positive leading coefficient (a clone of the
    /// stored canonical form).
    pub fn minimal_polynomial(&self) -> IntPoly {
        self.poly.clone()
    }

    /// The degree of the minimal polynomial — `1` exactly for real rational values,
    /// `2` for the non-real Gaussian rationals.
    pub fn degree(&self) -> usize {
        self.poly
            .degree()
            .expect("the minimal polynomial is nonconstant")
    }

    /// Whether the value is a **Gaussian rational** `a + b·i` (`a, b ∈ ℚ`) — a value
    /// property, not a box shape: it holds exactly in degree ≤ 2 with the quadratic's
    /// discriminant `4q − p²` a positive perfect square (`i√2` has degree 2 and is
    /// *not* Gaussian-rational; subdivision boxes around rational coordinates are
    /// irrelevant to the test).
    pub fn is_gaussian_rational(&self) -> bool {
        match self.degree() {
            1 => true,
            2 => {
                let c = self.poly.lc().expect("quadratic");
                let p = self.poly.coeff(1).expect("quadratic");
                let q = self.poly.coeff(0).expect("quadratic");
                // cx² + px + q has the root pair (−p ± i·√(4cq − p²))/(2c) — Gaussian
                // exactly when the discriminant is a positive square (the lc matters:
                // 2x² + 1 has discriminant 8 and roots ±i/√2, not Gaussian).
                let d = IBig::from(4u8) * (c * q) - p * p;
                if d.sign() != Sign::Positive {
                    return false;
                }
                let da = d.unsigned_abs();
                let m = crate::pow::integer_nth_root_floor(2, &da);
                &m * &m == da
            }
            _ => false,
        }
    }

    /// The exact Gaussian-rational value `(re, im)`, if the value is Gaussian-rational
    /// (`None` otherwise). The conjugate's sign is decided by refining the box's
    /// im-span past one of the two candidates.
    pub fn to_gaussian_rational(&self) -> Option<(RBig, RBig)> {
        // The point rectangle: the value is exactly the corner (invariant 3).
        if self.re_lo == self.re_hi && self.im_lo == self.im_hi {
            return Some((self.re_lo.clone(), self.im_lo.clone()));
        }
        match self.degree() {
            1 => {
                let a = self.poly.coeff(1).expect("linear").clone();
                let b = self.poly.coeff(0).expect("linear").clone();
                Some((RBig::from(-b) / RBig::from(a), RBig::ZERO))
            }
            2 if self.is_gaussian_rational() => {
                let c = self.poly.lc().expect("quadratic").clone();
                let p = self.poly.coeff(1).expect("quadratic").clone();
                let q = self.poly.coeff(0).expect("quadratic").clone();
                // The conjugate pair (−p ± b·i)/(2c)·… with b = √(4cq − p²); the
                // is_gaussian_rational test guarantees the discriminant is a positive integer
                // square, so both coordinates are rational.
                let d = IBig::from(4u8) * &c * &q - &p * &p;
                let da = d.unsigned_abs();
                let m = crate::pow::integer_nth_root_floor(2, &da);
                debug_assert_eq!(&m * &m, da);
                let two_c = RBig::from(IBig::from(2u8) * c);
                let b = RBig::from(m) / &two_c;
                let half = RBig::from(-p) / two_c;
                // Which conjugate: refine the im-span until it excludes one of ±b
                // (the value's im-coordinate is the other, and b ≠ 0 here).
                let mut rect = Rect {
                    re_lo: self.re_lo.clone(),
                    re_hi: self.re_hi.clone(),
                    im_lo: self.im_lo.clone(),
                    im_hi: self.im_hi.clone(),
                };
                loop {
                    if rect.im_hi < b || rect.im_lo > b {
                        return Some((half, -b));
                    }
                    if rect.im_hi < -b.clone() || rect.im_lo > -b.clone() {
                        return Some((half, b));
                    }
                    rect = super::cmp::refine_any(&self.poly, &rect);
                }
            }
            _ => None,
        }
    }

    /// Whether the value is zero.
    pub fn is_zero(&self) -> bool {
        // The canonical minpoly of 0 is x.
        self.degree() == 1 && self.poly.coeff(0).is_some_and(|c| c.is_zero())
    }

    /// Whether the value is one.
    pub fn is_one(&self) -> bool {
        // The canonical minpoly of 1 is x − 1.
        self.degree() == 1
            && self.poly.coeff(1).is_some_and(|c| c == &IBig::ONE)
            && self.poly.coeff(0).is_some_and(|c| c == &IBig::from(-1))
    }

    /// Whether the value is real — the **strip test**: a collapsed im-side
    /// decides immediately; otherwise refine until 0 exits the im-span (not real) or
    /// the re-span isolates exactly one real root of `poly` with `0` still in the
    /// im-span (real: that root lies in the box, the box holds one root, so the value
    /// *is* it).
    pub fn is_real(&self) -> bool {
        self.strip_span().is_some()
    }

    /// The strip test core: `Some(refined re-span)` when the value is real —
    /// the span isolating its real root against `poly` — `None` when not.
    ///
    /// A collapsed im-side decides immediately (containment forces the coordinate);
    /// otherwise refine until 0 exits the im-span (not real) or the re-span isolates
    /// exactly one real root of `poly` with `0` still in the im-span (real: that root
    /// lies in the box, the box holds one root, so the value *is* it).
    pub(crate) fn strip_span(&self) -> Option<(RBig, RBig)> {
        if self.im_lo == self.im_hi {
            if self.im_lo != RBig::ZERO {
                return None;
            }
            return Some((self.re_lo.clone(), self.re_hi.clone()));
        }
        if self.im_lo > RBig::ZERO || self.im_hi < RBig::ZERO {
            return None;
        }
        let mut rect = Rect {
            re_lo: self.re_lo.clone(),
            re_hi: self.re_hi.clone(),
            im_lo: self.im_lo.clone(),
            im_hi: self.im_hi.clone(),
        };
        loop {
            if rect.im_lo > RBig::ZERO || rect.im_hi < RBig::ZERO {
                return None;
            }
            if self.poly.count_real_roots(&rect.re_lo, &rect.re_hi) == 1 {
                return Some((rect.re_lo.clone(), rect.re_hi.clone()));
            }
            rect = super::construct::refine_step(&self.poly, &rect);
        }
    }
}

/// Checks the [representation invariants](ComplexAlgebraic) — the cheap structural
/// parts plus the exact isolation condition per box shape (a winding certificate for
/// positive area, a slice-gcd count for segments, evaluation at a point); irreducibility
/// is guaranteed by the construction paths and never re-derived.
pub(crate) fn invariants_hold(
    poly: &IntPoly,
    re_lo: &RBig,
    re_hi: &RBig,
    im_lo: &RBig,
    im_hi: &RBig,
) -> bool {
    let Some(deg) = poly.degree() else {
        return false; // zero or constant polynomials are not minimal polynomials
    };
    if poly.lc().is_none_or(|c| c.sign() != Sign::Positive) {
        return false;
    }
    if poly.content() != IBig::ONE {
        return false;
    }
    if re_lo > re_hi || im_lo > im_hi {
        return false;
    }
    if re_lo == re_hi && im_lo == im_hi {
        // A point rectangle: the value is the Gaussian-rational corner, whose minpoly
        // has degree ≤ 2 and vanishes there.
        return deg <= 2 && point_is_root(poly, re_lo, im_lo);
    }
    isolates_one_root(poly, re_lo, re_hi, im_lo, im_hi)
}

/// Whether the Gaussian-rational point is a root of `poly` (exact ℚ[i] evaluation).
pub(crate) fn point_is_root(poly: &IntPoly, re: &RBig, im: &RBig) -> bool {
    let v = eval_qpoint(poly, &(re.clone(), im.clone()));
    v.0.is_zero() && v.1.is_zero()
}

/// Whether the (non-point, well-ordered) rectangle isolates **exactly one distinct
/// root** of `poly` — the shape-dispatched isolation core shared by the invariant
/// funnel and the union-certificate equality: a winding certificate for positive area,
/// a slice-gcd count for segments.
pub(crate) fn isolates_one_root(
    poly: &IntPoly,
    re_lo: &RBig,
    re_hi: &RBig,
    im_lo: &RBig,
    im_hi: &RBig,
) -> bool {
    debug_assert!(re_lo <= re_hi && im_lo <= im_hi && !(re_lo == re_hi && im_lo == im_hi));
    if re_lo < re_hi && im_lo < im_hi {
        // Positive area: the winding certificate owns the invariant.
        return count_roots(poly, re_lo, re_hi, im_lo, im_hi) == Winding::Count(1);
    }
    // A segment: substitute the collapsed coordinate; the value is the unique common
    // real root of the Re/Im parts in the open span.
    let (lo, hi, p, q) = if im_lo == im_hi {
        // horizontal: z = t + c·i for t ∈ [re_lo, re_hi]
        (
            re_lo,
            re_hi,
            (RBig::ZERO, im_lo.clone()),
            (RBig::ONE, im_hi.clone()),
        )
    } else {
        // vertical: z = c + i·t for t ∈ [im_lo, im_hi]
        (
            im_lo,
            im_hi,
            (re_lo.clone(), RBig::ZERO),
            (re_hi.clone(), RBig::ONE),
        )
    };
    let (x, y) = edge_polys(poly, &p, &q);
    x.gcd(&y).count_real_roots(lo, hi) == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    #[test]
    fn invariants_reject_malformed_representations() {
        let zero = RBig::ZERO;
        let one = RBig::ONE;

        // Not a minimal polynomial / not primitive / negative lc.
        assert!(!invariants_hold(&ip(&[7]), &zero, &zero, &zero, &zero));
        assert!(!invariants_hold(
            &ip(&[2, 0, 2]),
            &zero,
            &zero,
            &zero,
            &zero
        ));
        assert!(!invariants_hold(
            &ip(&[-1, 0, -1]),
            &zero,
            &zero,
            &zero,
            &zero
        ));
        // Sides out of order.
        assert!(!invariants_hold(&ip(&[-1, 1]), &one, &zero, &zero, &zero));

        // Point rectangles: degree ≤ 2 and vanishing at the corner.
        assert!(invariants_hold(&ip(&[1, 0, 1]), &zero, &zero, &one, &one)); // i
        assert!(!invariants_hold(&ip(&[1, 0, 1]), &one, &one, &one, &one)); // 1+i no
        assert!(!invariants_hold(&ip(&[-2, 0, 1]), &one, &one, &zero, &zero)); // deg 2 at √2
        assert!(invariants_hold(
            &ip(&[-3, 2]),
            &rbig!(3 / 2),
            &rbig!(3 / 2),
            &zero,
            &zero
        ));

        // Positive area: winding count exactly 1 — the i-isolating box holds, the
        // whole square (two roots) and an empty quadrant do not.
        assert!(invariants_hold(
            &ip(&[1, 0, 1]),
            &r(-1),
            &r(1),
            &r(0),
            &r(2)
        ));
        assert!(!invariants_hold(
            &ip(&[1, 0, 1]),
            &r(-2),
            &r(2),
            &r(-2),
            &r(2)
        ));
        assert!(!invariants_hold(
            &ip(&[1, 0, 1]),
            &r(0),
            &r(2),
            &r(0),
            &r(2)
        ));

        // Segments: From<RealAlgebraic>'s shape (im = [0,0], the real root isolated).
        assert!(invariants_hold(
            &ip(&[-2, 0, 1]),
            &r(1),
            &r(2),
            &zero,
            &zero
        ));
        assert!(!invariants_hold(
            &ip(&[-2, 0, 1]),
            &r(-2),
            &r(2),
            &zero,
            &zero
        ));
    }

    #[test]
    fn gaussian_minpoly_is_canonical() {
        // 1 + i: x² − 2x + 2; 1/2 + (3/2)i: 2x² − 2x + 5 (primitive).
        let g = ComplexAlgebraic::from((r(1), r(1)));
        assert_eq!(g.minimal_polynomial(), ip(&[2, -2, 1]));
        let h = ComplexAlgebraic::from((rbig!(1 / 2), rbig!(3 / 2)));
        assert_eq!(h.minimal_polynomial(), ip(&[5, -2, 2]));
        // Negative and zero coordinates.
        let n = ComplexAlgebraic::from((rbig!(-1 / 3), rbig!(1 / 6)));
        // x² + (2/3)x + (1/9 + 1/36) = x² + (2/3)x + 5/36 → 36x² + 24x + 5.
        assert_eq!(n.minimal_polynomial(), ip(&[5, 24, 36]));
    }

    #[test]
    fn classification_tests() {
        let i = ComplexAlgebraic::i();
        assert!(i.is_gaussian_rational() && !i.is_real());
        assert_eq!(i.to_gaussian_rational(), Some((r(0), r(1))));

        // i√2 = root_of(x² + 2, 1): degree 2, discriminant 8 — not Gaussian.
        let is2 = ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap();
        assert_eq!(is2.degree(), 2);
        assert!(!is2.is_gaussian_rational());
        assert!(is2.to_gaussian_rational().is_none());
        assert!(!is2.is_real());

        // The lc matters: ±i/√2 (minpoly 2x² + 1, stored [1, 0, 2]) have
        // 4·lc·q − p² = 8 — not a square, despite q = 1 being one. A regression for
        // the formula that read the constant as the monic q and claimed b = 1.
        let inv = ComplexAlgebraic::root_of(&ip(&[1, 0, 2]), 1).unwrap();
        assert_eq!(inv.degree(), 2);
        assert!(!inv.is_gaussian_rational());
        assert!(inv.to_gaussian_rational().is_none());

        // 2i as a root (not a constructor): still Gaussian, conjugate resolved by box.
        let two_i = ComplexAlgebraic::root_of(&ip(&[4, 0, 1]), 1).unwrap();
        assert!(two_i.is_gaussian_rational());
        assert_eq!(two_i.to_gaussian_rational(), Some((r(0), r(2))));
        let minus_two_i = ComplexAlgebraic::root_of(&ip(&[4, 0, 1]), 0).unwrap();
        assert_eq!(minus_two_i.to_gaussian_rational(), Some((r(0), r(-2))));

        // Reals from the real crate: rational and irrational.
        let sqrt2 = ComplexAlgebraic::from(
            crate::number::RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap(),
        );
        assert!(sqrt2.is_real());
        assert!(!sqrt2.is_gaussian_rational());
        assert!(sqrt2.to_gaussian_rational().is_none());
        assert!(!ComplexAlgebraic::one().is_zero());
        assert!(ComplexAlgebraic::one().is_one());
        assert!(ComplexAlgebraic::zero().is_zero());
        assert!(ComplexAlgebraic::zero().is_gaussian_rational());
        assert!(!ComplexAlgebraic::from(5u8).is_one());

        // Real roots found by subdivision: x³ − 2's k = 2 is real, k = 0/1 are not.
        let c = ip(&[-2, 0, 0, 1]);
        assert!(ComplexAlgebraic::root_of(&c, 2).unwrap().is_real());
        assert!(!ComplexAlgebraic::root_of(&c, 0).unwrap().is_real());
    }
}
