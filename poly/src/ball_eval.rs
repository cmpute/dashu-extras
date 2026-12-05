//! Ball-arithmetic integration: validated evaluation, proven signs, and ball-valued roots.
//!
//! [`eval_ball`] is Horner with per-op precision over [`dashu-ball`]'s `Ball` (a direct
//! loop rather than [`eval_generic`](crate::Poly::eval_generic): the generic's operator
//! squaring cannot carry `prec`). [`sgn_at`] returns a sign only when it is *proven*: the
//! evaluation ball excludes zero, or — the exact fallback — the ball's float bounds (exact
//! dyadic rationals) contain no root by Sturm counting. [`roots_balls`] wraps Stage 15's
//! exact isolation and refinement in enclosing balls.

use dashu_ball::{Ball, Radius};
use dashu_base::{BitTest, Sign, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;

use crate::poly::IntPoly;

/// The exact rational value of the binary float representation given by its parts
/// (`significand × 2^exp`; `None` for the infinities). Taking parts instead of the repr
/// type keeps this crate free of a direct dashu-float dependency until the approximate
/// tier lands (Stage 17).
fn dyadic_to_rational(infinite: bool, sig: IBig, e: isize) -> Option<RBig> {
    if infinite {
        return None;
    }
    Some(if e >= 0 {
        RBig::from(sig << e as usize)
    } else {
        RBig::from(sig) / RBig::from(UBig::ONE << -(e as i64) as usize)
    })
}

/// The ball's rational bounds (`None` on any infinite endpoint). The repr extraction is
/// spelled out — a generic signature would have to name the float-repr type.
fn bounds_rational(x: &Ball) -> Option<(RBig, RBig)> {
    let lo = x.lower_bound();
    let hi = x.upper_bound();
    Some((
        dyadic_to_rational(lo.is_infinite(), lo.significand().clone(), lo.exponent())?,
        dyadic_to_rational(hi.is_infinite(), hi.significand().clone(), hi.exponent())?,
    ))
}

/// The smallest-ish power-of-two exponent `e` with `2^e ≥ num/den` (`num, den > 0`) —
/// the dyadic over-approximation [`Radius::from_pow2`] consumes.
fn pow2_exp_at_least(num: &UBig, den: &UBig) -> isize {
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

/// Validated evaluation of an integer polynomial at a ball, at `prec` bits per operation:
/// for every point `t` of `x`, the exact value `f(t)` lies in the result.
///
/// # Examples
///
/// ```
/// use dashu_ball::Ball;
/// use dashu_int::IBig;
/// use dashu_poly::eval_ball;
///
/// let f: dashu_poly::IntPoly = [IBig::from(-2), IBig::ZERO, IBig::ONE].into_iter().collect();
/// let at = Ball::from_int(IBig::from(3));
/// let v = eval_ball(&f, &at, 64);
/// assert_eq!(v.get_unique_int(), Some(IBig::from(7))); // 9 − 2, exact
/// ```
pub fn eval_ball(f: &IntPoly, x: &Ball, prec: usize) -> Ball {
    debug_assert!(f.is_normal());
    let mut acc = Ball::ZERO;
    for c in f.coeffs().iter().rev() {
        acc = acc.mul(x, prec);
        acc = acc.add_int(c, prec);
    }
    acc
}

/// The proven sign of `f` over the ball `x` — `None` when no sign can be proven.
///
/// Two-stage: the [`eval_ball`] result excludes zero → its sign; otherwise the exact
/// Sturm fallback counts `f`'s roots between the ball's (exact dyadic) bounds — no root
/// there means the sign is constant on the interval and is read off the exact midpoint.
/// A ball genuinely straddling a root of a sign-changing factor has no sign to prove.
pub fn sgn_at(f: &IntPoly, x: &Ball, prec: usize) -> Option<Sign> {
    let v = eval_ball(f, x, prec);
    if !v.contains_zero() {
        return Some(if v.is_positive() {
            Sign::Positive
        } else {
            Sign::Negative
        });
    }
    let (lo, hi) = bounds_rational(x)?;
    if f.count_real_roots(&lo, &hi) == 0 {
        f.sign_at(&((lo + hi) / RBig::from(2u8)))
    } else {
        None
    }
}

impl IntPoly {
    /// Enclosing balls of the distinct real roots, each accurate to at least `prec` bits:
    /// Stage 15 isolation + exact refinement, wrapped as mid-plus-radius balls (the
    /// radius is the dyadic over-approximation of half the refined width, plus the
    /// midpoint's own rounding slack).
    ///
    /// The ball acceleration described above is the *refinement* engine for
    /// [`refine_interval`](IntPoly::refine_interval) users; this method remains the one
    /// ball-valued root API.
    pub fn roots_balls(&self, prec: usize) -> Vec<Ball> {
        assert!(
            !self.is_zero(),
            "the zero polynomial has no roots to enclose"
        );
        let mut out = Vec::new();
        for mut iv in self.isolating_intervals() {
            self.refine_interval(&mut iv, prec + 2);
            let mid = (&iv.0 + &iv.1) / RBig::from(2u8);
            let half = (&iv.1 - &iv.0) / RBig::from(2u8);
            // Radius: 2^e ≥ half (+ one more bit of slack for the midpoint's rounding,
            // which the extra precision below keeps far below that scale).
            let e = pow2_exp_at_least(&half.numerator().unsigned_abs(), half.denominator());
            let ball_mid = Ball::from_ratio(
                mid.numerator(),
                &IBig::from(mid.denominator().clone()),
                prec + mid.numerator().bit_len() + 8,
            );
            out.push(ball_mid.add_error(Radius::from_pow2(e)));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::{ibig, rbig};

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    /// The ball's rational bounds.
    fn bounds(b: &Ball) -> (RBig, RBig) {
        bounds_rational(b).unwrap()
    }

    #[test]
    fn exact_input_evaluates_exactly() {
        let f = ip(&[6, 7, 1]);
        for n in [0i64, 1, -3, 100] {
            let v = eval_ball(&f, &Ball::from_int(IBig::from(n)), 64);
            assert!(v.is_exact(), "rounding crept in at {n}");
            assert_eq!(v.get_unique_int(), Some(f.eval_at(&IBig::from(n))));
        }
    }

    #[test]
    fn point_containment_and_monotonicity() {
        let f = ip(&[-2, 0, 1]); // x² − 2
        // A rational sample point inside a ball: the exact value is enclosed.
        let x = Ball::from_ratio(&ibig!(3), &ibig!(2), 53);
        let v = eval_ball(&f, &x, 53);
        let exact = Ball::from_ratio(&ibig!(1), &ibig!(4), 200); // (3/2)² − 2 = 1/4
        assert!(v.contains(&exact));

        // Radius monotonicity in the input radius: a wider input never narrows the result.
        let wider = x.add_error(Radius::from_pow2(-20));
        let v_wide = eval_ball(&f, &wider, 53);
        assert!(v_wide.into_parts().1 >= v.clone().into_parts().1);

        // …and in prec: raising prec never widens the result.
        let v_coarse = eval_ball(&f, &x, 16);
        assert!(v.into_parts().1 <= v_coarse.into_parts().1);
    }

    #[test]
    fn proven_sign_matches_exact_sign() {
        let f = ip(&[-2, 0, 1]);
        // Around a positive-value point: proven positive, agreeing with the exact sign.
        let x = Ball::from_ratio(&ibig!(2), &ibig!(1), 53);
        assert_eq!(sgn_at(&f, &x, 53), Some(Sign::Positive));
        assert_eq!(sgn_at(&f, &x, 53), f.sign_at(&rbig!(2)));

        // A coarse evaluation straddles zero, but the interval provably has no root →
        // the Sturm fallback still proves the sign (x²+2 never changes sign).
        let g = ip(&[2, 0, 1]);
        let wide = Ball::from_ratio(&ibig!(0), &ibig!(1), 4).add_error(Radius::from_pow2(4));
        assert_eq!(sgn_at(&g, &wide, 4), Some(Sign::Positive));

        // A ball genuinely straddling a root of f (±√2): the eval result contains 0 and
        // the Sturm fallback finds the root inside — no sign is provable.
        let straddling =
            Ball::from_ratio(&ibig!(3), &ibig!(2), 53).add_error(Radius::from_pow2(-1)); // [1, 2]
        assert_eq!(sgn_at(&f, &straddling, 53), None);

        // …while a ball *containing 0* but no root still proves its sign (x²−2 < 0 on it).
        let around_zero =
            Ball::from_ratio(&ibig!(0), &ibig!(1), 53).add_error(Radius::from_pow2(-4));
        assert_eq!(sgn_at(&f, &around_zero, 53), Some(Sign::Negative));
    }

    #[test]
    fn roots_balls_enclose_and_are_tight() {
        let f = ip(&[-2, 0, 1]);
        let balls = f.roots_balls(64);
        assert_eq!(balls.len(), 2);
        for b in &balls {
            let (lo, hi) = bounds(b);
            // Enclosure via the exact machinery: exactly one root in the ball's interval.
            assert_eq!(
                f.count_real_roots(&lo, &hi),
                1,
                "root not enclosed in [{lo}, {hi}]"
            );
            assert!(b.rel_accuracy_bits() >= 60, "not tight enough");
        }
        assert!(!balls[0].overlaps(&balls[1]), "±√2 balls overlap");

        // x³ − 10: the single root 10^{1/3} ≈ 2.154.
        let g = ip(&[-10, 0, 0, 1]);
        let b = &g.roots_balls(64)[0];
        let (lo, hi) = bounds(b);
        assert_eq!(g.count_real_roots(&lo, &hi), 1);

        // Integer roots collapse to exact balls.
        let h = ip(&[-4, 0, 1]);
        for b in h.roots_balls(32) {
            let (lo, hi) = bounds(&b);
            let n = h.floor(&mut (lo.clone(), hi.clone()));
            assert_eq!(h.eval_at(&n), IBig::ZERO);
        }
    }
}
