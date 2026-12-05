//! Refinement, interval bookkeeping, and validated numeric evaluation.

use dashu_ball::{Ball, Radius};
use dashu_base::{BitTest, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_poly::{IntPoly, eval_ball};
use dashu_ratio::RBig;

use crate::cmp::bisect_once;
use crate::number::{RealAlgebraic, invariants_hold};

/// The floor of an exact rational (`IBig`'s `DivRem` truncates toward zero, so negative
/// non-integers need the −1 correction — the same helper dashu-poly keeps private).
pub(crate) fn floor_rational(x: &RBig) -> IBig {
    let num = x.numerator().clone();
    let den = IBig::from(x.denominator().clone());
    let (q, r) = dashu_base::DivRem::div_rem(num.clone(), den);
    if !r.is_zero() && num.sign() == dashu_base::Sign::Negative {
        q - IBig::ONE
    } else {
        q
    }
}

/// The smallest-ish power-of-two exponent `e` with `2^e ≥ num/den` (`num, den > 0`) —
/// the dyadic over-approximation [`Radius::from_pow2`] consumes.
pub(crate) fn pow2_exp_at_least(num: &UBig, den: &UBig) -> isize {
    let holds = |e: isize| -> bool {
        if e >= 0 {
            num <= &(den << e as usize)
        } else {
            &(num << -(e as i64) as usize) <= den
        }
    };
    let mut e = num.bit_len() as isize - den.bit_len() as isize;
    while !holds(e) {
        e += 1;
    }
    e
}

/// The exact rational value of a binary float's parts (`sig × 2^exp`).
pub(crate) fn dyadic_to_rational(sig: IBig, e: isize) -> RBig {
    if e >= 0 {
        RBig::from(sig << e as usize)
    } else {
        RBig::from(sig) / RBig::from(UBig::ONE << -(e as i64) as usize)
    }
}

/// The exact rational bounds of a ball (`None` on an infinite endpoint).
pub(crate) fn ball_to_interval(b: &Ball) -> Option<(RBig, RBig)> {
    let lo = b.lower_bound();
    let hi = b.upper_bound();
    if lo.is_infinite() || hi.is_infinite() {
        return None;
    }
    Some((
        dyadic_to_rational(lo.significand().clone(), lo.exponent()),
        dyadic_to_rational(hi.significand().clone(), hi.exponent()),
    ))
}

/// A ball enclosing `[lo, hi]` at working precision `prec`: the midpoint rounded toward
/// zero, plus the dyadic over-approximation of the half-width and one slack bit for the
/// midpoint's own rounding.
pub(crate) fn interval_to_ball(lo: &RBig, hi: &RBig, prec: usize) -> Ball {
    let mid = (lo + hi) / RBig::from(2u8);
    let half = (hi - lo) / RBig::from(2u8);
    let e = pow2_exp_at_least(&half.numerator().unsigned_abs(), half.denominator()) + 1;
    let mid_ball = Ball::from_ratio(
        mid.numerator(),
        &IBig::from(mid.denominator().clone()),
        prec,
    );
    mid_ball.add_error(Radius::from_pow2(e))
}

/// One **validated interval-Newton** step: for the ball `x` enclosing a simple root `α`
/// of `poly`, the image `m − f(m)/f′(x)` — with `m = x`'s midpoint (exact, unrounded)
/// and the derivative enclosed over *all* of `x` — provably contains `α`: by the mean
/// value theorem `0 = f(α) = f(m) + f′(ξ)(α − m)` for some `ξ` between `α` and `m`, so
/// `α = m − f(m)/f′(ξ)` with `f′(ξ) ∈ f′(x)`. `None` when the derivative ball contains
/// zero — the iteration is not yet in its contraction region.
fn newton_image(poly: &IntPoly, deriv: &IntPoly, x: &Ball, prec: usize) -> Option<Ball> {
    let dfx = eval_ball(deriv, x, prec);
    if dfx.contains_zero() {
        return None; // not contracting: the image would be the whole line
    }
    let m = Ball::from_repr(x.midpoint().clone());
    let fm = eval_ball(poly, &m, prec);
    Some(m.sub(&fm.div(&dfx, prec), prec))
}

/// The hybrid refinement engine: **Newton where it contracts, bisection where it does
/// not** — quadratic convergence in the tail (the number of correct bits doubles per
/// accepted step), unconditional ≥ 1 bit per iteration, exact rational endpoints
/// throughout.
///
/// Working precision doubles per accepted step up to `target + 64` (plus the value's
/// own bit-length headroom), so the total cost is dominated by the last evaluation —
/// linear in `target`, against pure bisection's one-cheap-step-per-bit quadratic total.
/// Soundness never depends on the schedule: every accepted image provably contains the
/// root, and the result is intersected with the previous interval (a sub-interval of an
/// isolating interval isolates the same root; the endpoints are dyadic, never roots of
/// an irreducible of degree ≥ 2).
pub(crate) fn newton_refine(
    poly: &IntPoly,
    mut lo: RBig,
    mut hi: RBig,
    target: usize,
) -> (RBig, RBig) {
    let limit = RBig::ONE / RBig::from(UBig::ONE << target);
    let deriv = poly.derivative();
    // Iteration budget: bisection alone needs ≤ target + 64 + log2(width) steps; Newton
    // only replaces steps. The cap turns an engine bug into a panic, not a hang.
    let mut budget = target + 128;
    let mut prec = 64usize;
    while &hi - &lo > limit {
        budget -= 1;
        debug_assert!(budget > 0, "refinement exceeded its iteration budget");
        let width = &hi - &lo;
        let mid = (&lo + &hi) / RBig::from(2u8);
        let head = prec + mid.numerator().bit_len() + 8;
        let x = interval_to_ball(&lo, &hi, head);
        let mut stepped = false;
        if let Some(img) =
            ball_to_interval(&newton_image(poly, &deriv, &x, head).unwrap_or(Ball::INDETERMINATE))
        {
            // Intersect with the current interval: the image contains the root, but may
            // stick out of the isolating interval on the far side.
            let nlo = if img.0 > lo { img.0 } else { lo.clone() };
            let nhi = if img.1 < hi { img.1 } else { hi.clone() };
            if nlo < nhi && &nhi - &nlo < &width / RBig::from(2u8) {
                lo = nlo;
                hi = nhi;
                stepped = true;
                prec = (prec * 2).min(target + 64);
            }
        }
        if !stepped {
            bisect_once(poly, &mut lo, &mut hi);
        }
    }
    (lo, hi)
}

impl RealAlgebraic {
    /// The current isolating interval `[lo, hi]` (exact rationals; the value lies
    /// within, strictly inside unless rational).
    pub fn interval(&self) -> (RBig, RBig) {
        (self.lo.clone(), self.hi.clone())
    }

    /// Narrows the isolating interval in place until its width is below `2^−prec`
    /// (a rational value's interval is already the exact singleton and never moves).
    ///
    /// Validated interval-Newton with bisection fallback:
    /// quadratic convergence, every result provably still isolates the root. Results
    /// are reproducible on a platform, but no longer pinned bit-for-bit across
    /// platforms/versions — the enclosure, not a canonical interval, is the contract.
    pub fn refine(&mut self, prec: usize) {
        if self.lo == self.hi {
            return;
        }
        let (lo, hi) = newton_refine(&self.poly, self.lo.clone(), self.hi.clone(), prec);
        self.lo = lo;
        self.hi = hi;
        debug_assert!(
            invariants_hold(&self.poly, &self.lo, &self.hi),
            "refine broke the invariants"
        );
    }

    /// A validated [`Ball`] enclosing the value with at least `prec` bits of relative
    /// accuracy — interval-Newton refinement to `prec + 2`, midpoint at
    /// `prec + bit-length` headroom, radius the dyadic over-approximation of the
    /// half-width.
    ///
    /// The ball is *certified* by construction: the Newton image provably contains the
    /// value, so evaluating the minimal polynomial on it (poly's `eval_ball`) provably
    /// contains zero.
    pub fn to_ball(&self, prec: usize) -> Ball {
        if self.lo == self.hi {
            let q = &self.lo;
            let mid = Ball::from_ratio(
                q.numerator(),
                &IBig::from(q.denominator().clone()),
                prec + q.numerator().bit_len() + 8,
            );
            return mid; // exact value: no radius needed beyond the midpoint's rounding
        }
        let (lo, hi) = newton_refine(&self.poly, self.lo.clone(), self.hi.clone(), prec + 2);
        let mid = (&lo + &hi) / RBig::from(2u8);
        let half = (&hi - &lo) / RBig::from(2u8);
        let e = pow2_exp_at_least(&half.numerator().unsigned_abs(), half.denominator());
        let ball_mid = Ball::from_ratio(
            mid.numerator(),
            &IBig::from(mid.denominator().clone()),
            prec + mid.numerator().bit_len() + 8,
        );
        ball_mid.add_error(Radius::from_pow2(e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;
    use dashu_poly::{IntPoly, eval_ball};

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn sqrt2() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap()
    }

    #[test]
    fn refine_narrows_and_preserves_invariants() {
        let mut v = sqrt2();
        let before = v.interval();
        v.refine(40);
        let (lo, hi) = v.interval();
        assert!(lo > before.0 && hi < before.1, "interval must shrink");
        assert!(&hi - &lo <= RBig::ONE / RBig::from(UBig::ONE << 40usize));
        // Still bracketing √2 (both endpoints positive, squares straddling 2).
        assert!((&lo * &lo) < rbig!(2) && (&hi * &hi) > rbig!(2));

        // Refinement is monotone under precision increase.
        v.refine(80);
        assert!(&v.hi - &v.lo <= RBig::ONE / RBig::from(UBig::ONE << 80usize));

        // Rationals never move.
        let mut q = RealAlgebraic::from(rbig!(22 / 7));
        q.refine(64);
        assert_eq!(q.interval(), (rbig!(22 / 7), rbig!(22 / 7)));
    }

    #[test]
    fn refinement_is_deterministic_under_double_run() {
        // Same-platform reproducibility: two runs produce bit-identical refined intervals
        // — including through the Newton path (the arithmetic is pure; only the
        // cross-platform/cross-version bit-pinning is waived by design now).
        for (f, k) in [
            (ip(&[-2, 0, 1]), 1usize),
            (ip(&[-2, 0, 0, 0, 1]), 1),
            (ip(&[-10, 0, 0, 1]), 0),
            (ip(&[-1, -1, 1]), 1),
        ] {
            let mut a = RealAlgebraic::root_of(&f, k).unwrap();
            let mut b = a.clone();
            a.refine(120);
            b.refine(120);
            assert_eq!(a.interval(), b.interval());
            // And the pinned decimal spelling agrees with itself.
            assert_eq!(a.to_string_prec(30), b.to_string_prec(30));
        }
    }

    #[test]
    fn newton_refines_deep_precision_correctly() {
        // Deep precision is where interval-Newton earns its keep (quadratic: the number
        // of correct bits doubles per accepted step, against one bit per bisection).
        let mut v = sqrt2();
        v.refine(1024);
        let (lo, hi) = v.interval();
        assert!(&hi - &lo <= RBig::ONE / RBig::from(UBig::ONE << 1024usize));
        // Still bracketing, exactly: lo² < 2 < hi² with both endpoints positive.
        assert!((&lo * &lo) < rbig!(2) && (&hi * &hi) > rbig!(2));
        // The validated ball at depth self-certifies.
        let b = v.to_ball(512);
        assert!(b.rel_accuracy_bits() >= 500, "not tight enough");
        assert!(eval_ball(&v.minimal_polynomial(), &b, 576).contains_zero());
        // 40 decimal digits of √2, exactly the known prefix.
        let mut w = sqrt2();
        w.refine(160);
        assert_eq!(
            w.to_string_prec(40),
            "1.4142135623730950488016887242096980785696"
        );
        // A degree-4 value with a huge exponent stays correct too: 2^(1/4)·10^40.
        let big = RealAlgebraic::root_of(&ip(&[-2, 0, 0, 0, 1]), 1)
            .unwrap()
            .mul_rational(&RBig::from(IBig::from(10).pow(40)));
        let bb = big.to_ball(256);
        assert!(eval_ball(&big.minimal_polynomial(), &bb, 320).contains_zero());
        assert!(bb.rel_accuracy_bits() >= 240);
    }

    /// Close conjugates: the irreducible 2⁸⁰x² − 2⁸¹x + (2⁸⁰ − 3) has the root pair
    /// 1 ± 2⁻⁴⁰·√3 — a 2⁻³⁹-wide gap between roots of one polynomial.
    fn close_conjugate(k: usize) -> RealAlgebraic {
        let big = IBig::ONE << 80usize;
        let f = IntPoly::from_vec(vec![
            big.clone() - IBig::from(3),
            -(big.clone() << 1usize),
            big,
        ]);
        RealAlgebraic::root_of(&f, k).unwrap()
    }

    #[test]
    fn close_conjugates_refine_and_separate() {
        let (lo, hi) = (close_conjugate(0), close_conjugate(1));
        assert!(lo < RealAlgebraic::one() && hi > RealAlgebraic::one());
        assert!(lo < hi);
        // Deep refinement stays isolating and invariant-preserving (debug-asserted).
        let mut a = lo.clone();
        a.refine(160);
        let mut b = hi.clone();
        b.refine(160);
        assert!(a < b);
        assert!((&a.hi - &a.lo) < RBig::ONE / RBig::from(UBig::ONE << 160usize));
        // The exact difference is √3·2⁻³⁹ — computed through the general engine and
        // compared exactly against the fast-path spelling.
        let d = &hi - &lo;
        let expect = RealAlgebraic::root_of(&ip(&[-3, 0, 1]), 1)
            .unwrap()
            .mul_rational(&(&RBig::ONE / RBig::from(UBig::ONE << 39usize)));
        assert_eq!(d, expect);
    }

    #[test]
    fn to_ball_encloses_and_certifies_the_root() {
        let v = sqrt2();
        let b = v.to_ball(64);
        assert!(b.rel_accuracy_bits() >= 60, "not tight enough");
        // The self-certification invariant: the minpoly evaluated on the value's
        // ball contains zero.
        let ev = eval_ball(&v.minimal_polynomial(), &b, 128);
        assert!(
            ev.contains_zero(),
            "minpoly must vanish inside the value ball: {ev:?}"
        );
        // Enclosure, rigorously: a point within 2^−200 of the root lies in the ball.
        let mut w = v.clone();
        w.refine(200);
        let mid = (&w.lo + &w.hi) / RBig::from(2u8);
        let point = Ball::from_ratio(mid.numerator(), &IBig::from(mid.denominator().clone()), 250);
        assert!(b.contains(&point), "the ball must enclose the root");

        // Rationals produce exact balls evaluating to exactly zero.
        let q = RealAlgebraic::from(rbig!(3 / 2));
        let qb = q.to_ball(32);
        assert!(qb.is_exact());
        assert!(eval_ball(&q.minimal_polynomial(), &qb, 64).is_zero());

        // Every classic value certifies itself.
        for (f, k) in [
            (ip(&[-1, -1, 1]), 0usize),
            (ip(&[-1, -1, 1]), 1),
            (ip(&[-2, 0, 0, 0, 1]), 1),
            (ip(&[-2, 0, 0, 0, 1]), 0),
            (ip(&[-10, 0, 0, 1]), 0),
        ] {
            let v = RealAlgebraic::root_of(&f, k).unwrap();
            let b = v.to_ball(128);
            assert!(eval_ball(&v.minimal_polynomial(), &b, 128).contains_zero());
        }
    }

    #[test]
    fn floor_rational_matches_semantics() {
        assert_eq!(floor_rational(&rbig!(7 / 3)), IBig::from(2));
        assert_eq!(floor_rational(&rbig!(-7 / 3)), IBig::from(-3));
        assert_eq!(floor_rational(&rbig!(-6 / 3)), IBig::from(-2));
        assert_eq!(floor_rational(&RBig::ZERO), IBig::ZERO);
        assert_eq!(floor_rational(&RBig::ONE), IBig::ONE);
    }
}
