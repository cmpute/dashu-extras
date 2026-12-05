//! The general engine, boxed: resultant candidates reused verbatim, box targets,
//! identify-with-retry by winding counts, operators, real-affine fast paths, and the
//! validated `recip`.
//!
//! The real crate's `sum_candidate`/`product_candidate` are coefficient-shaped and
//! order-free — they lift to complex operands unchanged; only the target (Minkowski
//! sums for `+`, corner products for `×` — sound because each coordinate of a product
//! is *bilinear*, and multilinear maps attain their extrema at box corners) and the
//! identification (winding/slice counts instead of Sturm counts) swap sides. The
//! retry criterion: refine both operands until the target
//! isolates **exactly one distinct root of the whole candidate**, then the unique
//! owning factor is the minimal polynomial — the real crate's discipline, translated.
//!
//! Fast paths are **real-affine only**: reflection, real-rational
//! translation and dilation are automorphisms of ℤ[x]; complex shifts
//! `z ↦ z + w`, `w ∈ ℚ[i]` are norm-constructions (degree up to doubled) and ride the
//! engine by design. `recip` keeps the reversal automorphism `xⁿ·P(1/x)` (complex-safe)
//! but its target is a *validated* enclosure of `1/z` — `CBall::inv` on the operand
//! box, never the corner images (`w ↦ 1/w` is not multilinear; corner ranges can
//! exclude the true image).

use core::ops::{Add, Div, Mul, Neg, Sub};

use dashu_ball::CBall;
use dashu_base::Sign;
use dashu_int::IBig;
use dashu_poly::{IntPoly, factor_over_z};
use dashu_ratio::RBig;

use crate::arithmetic::{product_candidate, sum_candidate};
use crate::refine::{ball_to_interval, interval_to_ball};

use crate::number::RealAlgebraic;

use super::cmp::refine_any;
use super::construct::Rect;
use super::number::{ComplexAlgebraic, isolates_one_root, point_is_root};

impl ComplexAlgebraic {
    /// The additive inverse `−self`: the reflection automorphism `P(−x)` on the box
    /// reflected through the origin.
    pub fn neg(&self) -> Self {
        let reflected = RealAlgebraic::reflect(&self.poly);
        Self::from_parts(
            Self::canonical_poly(reflected),
            -self.re_hi.clone(),
            -self.re_lo.clone(),
            -self.im_hi.clone(),
            -self.im_lo.clone(),
        )
    }

    /// `self + r` for the **real rational** `r` — the translation automorphism, kept
    /// integer-only exactly as the real crate's `add_rational` (the coefficient map
    /// `aᵢ ↦ aᵢ·q^(n−i)` then compose with `q·x − p`); the im-side is untouched.
    pub fn add_rational(&self, r: &RBig) -> Self {
        let p = r.numerator().clone();
        let q = IBig::from(r.denominator().clone());
        let n = self.degree();
        let scaled: Vec<IBig> = self
            .poly
            .coeffs()
            .iter()
            .enumerate()
            .map(|(i, a)| a.clone() * q.pow(n - i))
            .collect();
        let shifted = IntPoly::from_vec(scaled).compose(&IntPoly::from_vec(vec![-p, q]));
        Self::from_parts(
            Self::canonical_poly(shifted),
            &self.re_lo + r,
            &self.re_hi + r,
            self.im_lo.clone(),
            self.im_hi.clone(),
        )
    }

    /// `self · r` for the **real rational** `r` — the dilation automorphism
    /// (`aᵢ ↦ aᵢ·p^(n−i)·q^i`); both box sides scale (each flipping when `r < 0`).
    pub fn mul_rational(&self, r: &RBig) -> Self {
        if r.is_zero() {
            return Self::zero();
        }
        let (num, den) = (r.numerator().clone(), IBig::from(r.denominator().clone()));
        let n = self.degree();
        let coeffs: Vec<IBig> = self
            .poly
            .coeffs()
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let mut c = a.clone() * num.pow(n - i);
                if i > 0 {
                    c *= den.pow(i);
                }
                c
            })
            .collect();
        let scaled = IntPoly::from_vec(coeffs);
        let flip = |lo: &RBig, hi: &RBig| -> (RBig, RBig) {
            if r.sign() == Sign::Positive {
                (lo * r, hi * r)
            } else {
                (hi * r, lo * r)
            }
        };
        let (re_lo, re_hi) = flip(&self.re_lo, &self.re_hi);
        let (im_lo, im_hi) = flip(&self.im_lo, &self.im_hi);
        Self::from_parts(Self::canonical_poly(scaled), re_lo, re_hi, im_lo, im_hi)
    }

    /// The multiplicative inverse `1/self`.
    ///
    /// Gaussian rationals invert in closed form; otherwise the reversed polynomial
    /// `xⁿ·P(1/x)` (an automorphism — the roots are the conjugates' reciprocals) is
    /// identified against a **validated** enclosure of `1/self`: the operand box
    /// refined past the origin, wrapped as a `CBall`, inverted by `dashu-ball`'s
    /// dedicated kernel, and taken as its bounding rectangle.
    ///
    /// # Panics
    ///
    /// Panics when `self` is zero.
    pub fn recip(&self) -> Self {
        assert!(
            !self.is_zero(),
            "reciprocal of zero: the value has no inverse"
        );
        // The Gaussian-rational closed form (a − bi)/(a² + b²).
        if let Some((a, b)) = self.to_gaussian_rational() {
            let d = &a * &a + &b * &b;
            return Self::from_gaussian(&a / &d, -&b / &d);
        }
        let n = self.degree();
        let reversed = IntPoly::from_vec(self.poly.coeffs().iter().rev().cloned().collect());
        let reversed = Self::canonical_poly(reversed);
        debug_assert_eq!(reversed.degree(), Some(n));

        let mut rect = self.rect();
        loop {
            // Push the origin out of the box (the value is nonzero; refinement of
            // either side past 0 suffices, and refine_any shrinks the wider side).
            while rect.re_lo <= RBig::ZERO
                && RBig::ZERO <= rect.re_hi
                && rect.im_lo <= RBig::ZERO
                && RBig::ZERO <= rect.im_hi
            {
                rect = refine_any(&self.poly, &rect);
            }
            let target = match inv_enclosure(&rect) {
                Some(t) => t,
                // The box is origin-free but its ball enclosure still straddles the
                // origin (power-of-two radii run up to 4× the half-width) — refine
                // and retry; the balls tighten to the nonzero reciprocal.
                None => {
                    rect = refine_any(&self.poly, &rect);
                    continue;
                }
            };
            if isolates_one_root(
                &reversed,
                &target.re_lo,
                &target.re_hi,
                &target.im_lo,
                &target.im_hi,
            ) {
                return Self::from_parts(
                    reversed,
                    target.re_lo,
                    target.re_hi,
                    target.im_lo,
                    target.im_hi,
                );
            }
            rect = refine_any(&self.poly, &rect);
        }
    }
}

/// The bounding rectangle of `CBall::inv` on a ball enclosure of the box — the
/// validated image enclosure `1/rect` (over-approximation; the identify-retry loop
/// shrinks past it).
fn inv_enclosure(rect: &Rect) -> Option<Rect> {
    const PREC: usize = 64;
    let re = interval_to_ball(&rect.re_lo, &rect.re_hi, PREC);
    let im = interval_to_ball(&rect.im_lo, &rect.im_hi, PREC);
    let inv = CBall::from_parts(re, im).inv(PREC);
    let (re_lo, re_hi) = ball_to_interval(inv.re())?;
    let (im_lo, im_hi) = ball_to_interval(inv.im())?;
    Some(Rect {
        re_lo,
        re_hi,
        im_lo,
        im_hi,
    })
}

/// The endpoint-arithmetic target box containing `a ∘ b`: the Minkowski sum for `+`,
/// the bounding box of the sixteen corner products for `×` (bilinear coordinates —
/// multilinear maps attain extrema at corners; over-approximations, as on the real
/// side).
fn target_box(a: &Rect, b: &Rect, product: bool) -> Rect {
    if !product {
        return Rect {
            re_lo: &a.re_lo + &b.re_lo,
            re_hi: &a.re_hi + &b.re_hi,
            im_lo: &a.im_lo + &b.im_lo,
            im_hi: &a.im_hi + &b.im_hi,
        };
    }
    let mut re_cands = Vec::with_capacity(16);
    let mut im_cands = Vec::with_capacity(16);
    for (x1, y1) in [
        (&a.re_lo, &a.im_lo),
        (&a.re_lo, &a.im_hi),
        (&a.re_hi, &a.im_lo),
        (&a.re_hi, &a.im_hi),
    ] {
        for (x2, y2) in [
            (&b.re_lo, &b.im_lo),
            (&b.re_lo, &b.im_hi),
            (&b.re_hi, &b.im_lo),
            (&b.re_hi, &b.im_hi),
        ] {
            re_cands.push(x1 * x2 - y1 * y2);
            im_cands.push(x1 * y2 + y1 * x2);
        }
    }
    let lo = |v: Vec<RBig>| v.into_iter().min().expect("sixteen candidates");
    let hi = |v: Vec<RBig>| v.into_iter().max().expect("sixteen candidates");
    let re_all: Vec<RBig> = re_cands.clone();
    Rect {
        re_lo: lo(re_cands),
        re_hi: hi(re_all),
        im_lo: lo(im_cands.clone()),
        im_hi: hi(im_cands),
    }
}

impl ComplexAlgebraic {
    /// The general engine for non-fast-path pairs: resultant candidate → one
    /// factorization → identify with retries against the shrinking box target.
    ///
    /// Termination: the target always contains the value (endpoint arithmetic) and
    /// shrinks to it as the operands refine; every other conjugate value sits a
    /// positive distance away, so the one-root isolation arrives in finitely many
    /// steps.
    pub(crate) fn combine(a: &Self, b: &Self, product: bool) -> Self {
        let candidate = if product {
            product_candidate(&a.poly, &b.poly)
        } else {
            sum_candidate(&a.poly, &b.poly)
        };
        // The winding certificate counts roots **with multiplicity**, and a resultant
        // multiple is not squarefree (e.g. Res(y²−2, x²+2y²) = (x²+4)² — the value's
        // root arrives doubled, and the one-root criterion would never fire). The
        // radical (a positive multiple of the squarefree part, via the pseudo-quotient
        // by gcd(f, f′)) carries the same distinct roots; Sturm-based identification
        // on the real side is multiplicity-blind, so only this side needs the step.
        let radical = {
            let g = candidate.gcd(&candidate.derivative());
            candidate.pseudo_div(&g).into_primitive_part()
        };
        let (_, factors) = factor_over_z(&radical);

        if product {
            debug_assert!(
                !b.poly.coeff(0).expect("nonconstant").is_zero(),
                "the zero value never reaches the product engine"
            );
        }
        let mut ra = a.rect();
        let mut rb = b.rect();
        loop {
            let target = target_box(&ra, &rb, product);
            if let Some(value) = target_isolated(&radical, &factors, &target) {
                return value;
            }
            // Refine both operands and retry (the wider side of each, shape-aware).
            ra = refine_any(&a.poly, &ra);
            rb = refine_any(&b.poly, &rb);
        }
    }

    /// The finish of the identify loop: given the candidate's factorization and a
    /// target isolating exactly one distinct root of the whole candidate, the unique
    /// factor owning that root is the minimal polynomial — a linear owner collapses
    /// to its Gaussian-rational point.
    ///
    /// `None` defers to the refine-retry loop: the whole-candidate count and a single
    /// factor's count are independent winding queries, and a *bounding-box* corner of
    /// the product target (not an image of any operand corner) can sit exactly on one
    /// factor's degeneracy set while the candidate's query succeeds — e.g. ω·ω, whose
    /// target corner `0 − i` maps to the imaginary axis under `x² + x + 1` but not
    /// under the radical `x³ − 1`. Both queries succeed on sufficiently refined
    /// targets (the degeneracy positions are discrete), so the refinement terminates.
    fn identified_box(factors: &[(IntPoly, usize)], target: &Rect) -> Option<ComplexAlgebraic> {
        let owner = factors.iter().map(|(g, _)| g).find(|g| {
            if target.re_lo == target.re_hi && target.im_lo == target.im_hi {
                point_is_root(g, &target.re_lo, &target.im_lo)
            } else {
                isolates_one_root(
                    g,
                    &target.re_lo,
                    &target.re_hi,
                    &target.im_lo,
                    &target.im_hi,
                )
            }
        })?;
        if owner.degree() == Some(1) {
            let a = owner.coeff(1).expect("linear").clone();
            let b = owner.coeff(0).expect("linear").clone();
            let root = RBig::from(-b) / RBig::from(a);
            return Some(ComplexAlgebraic::from_gaussian(root, RBig::ZERO));
        }
        Some(ComplexAlgebraic::from_parts(
            ComplexAlgebraic::canonical_poly(owner.clone()),
            target.re_lo.clone(),
            target.re_hi.clone(),
            target.im_lo.clone(),
            target.im_hi.clone(),
        ))
    }
}

/// Whether the target isolates exactly one distinct root of the whole candidate (and
/// the value it would produce — `None` means "keep refining").
fn target_isolated(
    candidate: &IntPoly,
    factors: &[(IntPoly, usize)],
    target: &Rect,
) -> Option<ComplexAlgebraic> {
    let isolated = if target.re_lo == target.re_hi && target.im_lo == target.im_hi {
        point_is_root(candidate, &target.re_lo, &target.im_lo)
    } else {
        isolates_one_root(
            candidate,
            &target.re_lo,
            &target.re_hi,
            &target.im_lo,
            &target.im_hi,
        )
    };
    if isolated {
        ComplexAlgebraic::identified_box(factors, target)
    } else {
        None
    }
}

/// The real rational value of a degree-1 operand, if any (the fast-path dispatch).
fn real_rational_of(v: &ComplexAlgebraic) -> Option<RBig> {
    if v.degree() == 1 {
        v.to_gaussian_rational().map(|(re, _)| re)
    } else {
        None
    }
}

fn add_core(a: &ComplexAlgebraic, b: &ComplexAlgebraic) -> ComplexAlgebraic {
    if let Some(r) = real_rational_of(a) {
        return b.add_rational(&r);
    }
    if let Some(r) = real_rational_of(b) {
        return a.add_rational(&r);
    }
    ComplexAlgebraic::combine(a, b, false)
}

fn sub_core(a: &ComplexAlgebraic, b: &ComplexAlgebraic) -> ComplexAlgebraic {
    add_core(a, &b.neg())
}

fn mul_core(a: &ComplexAlgebraic, b: &ComplexAlgebraic) -> ComplexAlgebraic {
    if let Some(r) = real_rational_of(a) {
        return b.mul_rational(&r);
    }
    if let Some(r) = real_rational_of(b) {
        return a.mul_rational(&r);
    }
    ComplexAlgebraic::combine(a, b, true)
}

fn div_core(a: &ComplexAlgebraic, b: &ComplexAlgebraic) -> ComplexAlgebraic {
    assert!(
        !b.is_zero(),
        "division by zero: the divisor is the zero value"
    );
    mul_core(a, &b.recip())
}

macro_rules! impl_binop {
    ($trait:ident, $method:ident, $core:ident) => {
        impl $trait<&ComplexAlgebraic> for &ComplexAlgebraic {
            type Output = ComplexAlgebraic;
            fn $method(self, rhs: &ComplexAlgebraic) -> ComplexAlgebraic {
                $core(self, rhs)
            }
        }

        impl $trait<ComplexAlgebraic> for &ComplexAlgebraic {
            type Output = ComplexAlgebraic;
            fn $method(self, rhs: ComplexAlgebraic) -> ComplexAlgebraic {
                $core(self, &rhs)
            }
        }

        impl $trait<&ComplexAlgebraic> for ComplexAlgebraic {
            type Output = ComplexAlgebraic;
            fn $method(self, rhs: &ComplexAlgebraic) -> ComplexAlgebraic {
                $core(&self, rhs)
            }
        }

        impl $trait<ComplexAlgebraic> for ComplexAlgebraic {
            type Output = ComplexAlgebraic;
            fn $method(self, rhs: ComplexAlgebraic) -> ComplexAlgebraic {
                $core(&self, &rhs)
            }
        }
    };
}

impl_binop!(Add, add, add_core);
impl_binop!(Sub, sub, sub_core);
impl_binop!(Mul, mul, mul_core);
impl_binop!(Div, div, div_core);

impl Neg for ComplexAlgebraic {
    type Output = ComplexAlgebraic;
    fn neg(self) -> ComplexAlgebraic {
        ComplexAlgebraic::neg(&self)
    }
}

impl Neg for &ComplexAlgebraic {
    type Output = ComplexAlgebraic;
    fn neg(self) -> ComplexAlgebraic {
        ComplexAlgebraic::neg(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::RealAlgebraic;
    use dashu_macros::rbig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    fn gauss(re: i64, im: i64) -> ComplexAlgebraic {
        ComplexAlgebraic::from((r(re), r(im)))
    }

    fn isqrt2() -> ComplexAlgebraic {
        // i·√2 — root_of(x² + 2, 1).
        ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap()
    }

    fn sqrt2() -> ComplexAlgebraic {
        ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap())
    }

    #[test]
    fn gaussian_engine_collapses() {
        // i + i = 2i: point target, quadratic owner (x² + 4) — the Gaussian shape.
        let two_i = &ComplexAlgebraic::i() + &ComplexAlgebraic::i();
        assert_eq!(two_i.minimal_polynomial(), ip(&[4, 0, 1]));
        assert_eq!(two_i.to_gaussian_rational(), Some((r(0), r(2))));
        // (1+i)(1−i) = 2: linear owner, rational collapse.
        let prod = &gauss(1, 1) * &gauss(1, -1);
        assert_eq!(prod.to_gaussian_rational(), Some((r(2), r(0))));
        // (1+i) + (2+3i) = 3+4i.
        let sum = &gauss(1, 1) + &gauss(2, 3);
        assert_eq!(sum.to_gaussian_rational(), Some((r(3), r(4))));
        // Complex shifts go through the engine by design: √2 + i has degree 4
        // (x⁴ − 2x² + 9 … on its own roots: compute it as z = √2 + i via the engine).
        let z = &sqrt2() + &ComplexAlgebraic::i();
        assert_eq!(z.degree(), 4);
        assert_eq!(z.minimal_polynomial(), ip(&[9, 0, -2, 0, 1])); // x⁴ − 2x² + 9
        assert_eq!(
            (&z - &ComplexAlgebraic::i()).minimal_polynomial(),
            ip(&[-2, 0, 1])
        );
    }

    #[test]
    fn known_minpolys_of_engine_results() {
        // √2 + i√2 = 2·e^{iπ/4}: x⁴ + 16.
        let z = &sqrt2() + &isqrt2();
        assert_eq!(z.degree(), 4);
        assert_eq!(z.minimal_polynomial(), ip(&[16, 0, 0, 0, 1]));
        // √2 · i√2 = 2i: the quadratic Gaussian collapse through a point target.
        let p = &sqrt2() * &isqrt2();
        assert_eq!(p.minimal_polynomial(), ip(&[4, 0, 1]));
        assert_eq!(p.to_gaussian_rational(), Some((r(0), r(2))));
        // (i√2)² = −2 — the rational collapse (a linear owner) to a real point.
        let sq = &isqrt2() * &isqrt2();
        assert!(sq.is_real());
        assert!(sq.is_gaussian_rational());
        assert_eq!(sq.to_gaussian_rational(), Some((r(-2), r(0))));
    }

    #[test]
    fn exact_identities_hold() {
        // (a + b) − b == a and (a·b)/b == a through the engine.
        let a = sqrt2();
        let b = isqrt2();
        assert_eq!(&(&a + &b) - &b, a);
        assert_eq!(&(&a * &b) / &b, a);
        // recip round-trips, engine and closed form alike.
        assert_eq!(ComplexAlgebraic::i().recip().recip(), ComplexAlgebraic::i());
        assert_eq!(isqrt2().recip().recip(), isqrt2());
        assert_eq!(&gauss(3, 4).recip() * gauss(3, 4), ComplexAlgebraic::one());
        // a·conj(a) == |a|² exactly (a real value).
        let z = &sqrt2() + &ComplexAlgebraic::i(); // √2 + i
        let norm = &z * &z.conjugate();
        assert!(norm.is_real());
        let expect = {
            let re = RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap();
            &re * &re + RealAlgebraic::from(1)
        };
        assert_eq!(norm.to_real(), Some(expect));
        // a − a == 0.
        assert!((&sqrt2() - &sqrt2()).is_zero());
    }

    #[test]
    fn fast_paths_are_real_affine() {
        // Translation by a real rational: √2 + i shifted by 1 → (√2+1) + i, minpoly
        // ((x−1)² − 2)² + 1 = x⁴ − 4x³ + 6x² − 8x + 5… computed via the automorphism
        // and verified by degree plus a value identity.
        let z = &sqrt2() + &ComplexAlgebraic::i();
        let shifted = z.add_rational(&r(1));
        assert_eq!(shifted.degree(), 4);
        assert_eq!(&shifted - &ComplexAlgebraic::from(1), z);
        // Dilation by −1 is the negation.
        assert_eq!(z.mul_rational(&r(-1)), z.neg());
        // The reflection automorphism on i√2: −i√2, the conjugate.
        let n = isqrt2().neg();
        assert_eq!(n, isqrt2().conjugate());
        assert_eq!(n.minimal_polynomial(), ip(&[2, 0, 1]));
        // Scaling by 2 and back.
        let dbl = isqrt2().mul_rational(&r(2));
        assert_eq!(dbl.minimal_polynomial(), ip(&[8, 0, 1]));
        assert_eq!(dbl.mul_rational(&rbig!(1 / 2)), isqrt2());
        // Rational operands dispatch to the fast paths from the operators.
        assert_eq!(
            &isqrt2() + &ComplexAlgebraic::from(3),
            isqrt2().add_rational(&r(3))
        );
        assert_eq!(
            &ComplexAlgebraic::from(3) + &isqrt2(),
            isqrt2().add_rational(&r(3))
        );
        assert_eq!(
            &isqrt2() * &ComplexAlgebraic::from(-2),
            isqrt2().mul_rational(&r(-2))
        );
        assert_eq!(
            &ComplexAlgebraic::from(-2) * &isqrt2(),
            isqrt2().mul_rational(&r(-2))
        );
        // Zero collapses through mul_rational.
        assert!((&isqrt2() * &ComplexAlgebraic::zero()).is_zero());
    }

    #[test]
    fn recip_classics() {
        // 1/i = −i (closed form); 1/(1+i) = (1−i)/2.
        assert_eq!(
            ComplexAlgebraic::i().recip(),
            ComplexAlgebraic::root_of(&ip(&[1, 0, 1]), 0).unwrap()
        );
        assert_eq!(
            gauss(1, 1).recip().to_gaussian_rational(),
            Some((rbig!(1 / 2), rbig!(-1 / 2)))
        );
        // The reversal automorphism: 1/(i√2) = −i/√2 = −i√2/2, minpoly 2x² + 1.
        let v = isqrt2().recip();
        assert_eq!(v.minimal_polynomial(), ip(&[1, 0, 2]));
        assert_eq!(v.im().minimal_polynomial(), ip(&[-1, 0, 2])); // −√2/2
        assert_eq!(v.im().sign(), Sign::Negative);
        // A straddling operand box must refine past the origin first: √2 embedded
        // with a wide interval — recip is still exact.
        let wide =
            ComplexAlgebraic::from_parts(ip(&[-2, 0, 1]), r(-1), r(3), RBig::ZERO, RBig::ZERO);
        assert_eq!(wide.recip().minimal_polynomial(), ip(&[-1, 0, 2]));
        assert!(wide.recip().to_real().unwrap() > RealAlgebraic::from(0));
    }

    #[test]
    fn close_conjugate_pairs_through_the_engine() {
        // The 2⁻⁸⁰ pair 1 ± i·2⁻⁴⁰√3: sum exactly 2, product exactly 1 + 3·2⁻⁸⁰.
        let big = IBig::ONE << 80usize;
        let f = IntPoly::from_vec(vec![
            big.clone() + IBig::from(3),
            -(big.clone() << 1usize),
            big,
        ]);
        let hi = ComplexAlgebraic::root_of(&f, 1).unwrap();
        let lo = ComplexAlgebraic::root_of(&f, 0).unwrap();
        let sum = &hi + &lo;
        assert_eq!(sum.to_gaussian_rational(), Some((r(2), r(0))));
        let prod = &hi * &lo;
        let expect = RBig::ONE + RBig::from(3) / RBig::from(IBig::ONE << 80usize);
        assert_eq!(prod.to_gaussian_rational(), Some((expect, r(0))));
    }

    #[test]
    fn division_by_zero_panics() {
        assert!(
            std::panic::catch_unwind(|| &ComplexAlgebraic::i() / ComplexAlgebraic::zero()).is_err()
        );
        assert!(std::panic::catch_unwind(|| ComplexAlgebraic::zero().recip()).is_err());
    }

    #[test]
    fn operator_forms_agree() {
        let a = sqrt2();
        let b = isqrt2();
        assert_eq!(a.clone() + b.clone(), &a + &b);
        assert_eq!(&a + b.clone(), &a + &b);
        assert_eq!(a.clone() + &b, &a + &b);
        assert_eq!(-&a, a.clone().neg());
        assert_eq!(-a.clone(), a.clone().neg());
        assert_eq!(&a - &b, &a + &b.clone().neg());
        assert_eq!(&b / &a, &b * &a.recip());
    }
}
