//! Addition, subtraction, the fused multiply-add (the `fma(b, c, sign)` interface of
//! `FBig`/`CBig`) on [`Ball`](crate::Ball), plus the integer fast-paths. Radius propagation
//! follows the standard
//! interval rules; the midpoint rounding error is one ulp of the result when
//! inexact. The complex-ball [`CBall`] addition/subtraction/fma live
//! here too — purely componentwise, so radii and special values compose through [`Ball::add`].

use crate::ball::{Ball, finish_mid};
use crate::cball::CBall;
use crate::radius::Radius;
use dashu_base::Sign;
use dashu_float::Context;
use dashu_int::IBig;

impl Ball {
    /// `self + other` at `prec` midpoint bits. Radius: `a.rad + b.rad (+ ulp)`.
    pub fn add(&self, other: &Ball, prec: usize) -> Ball {
        // A whole-line operand (infinite radius) absorbs everything.
        if self.rad.is_infinite() || other.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        // Point-infinity midpoints.
        if self.mid.is_infinite() && other.mid.is_infinite() {
            if self.mid.sign() != other.mid.sign() {
                return Ball::INDETERMINATE; // +inf + (-inf)
            }
            return point_inf(self.mid.sign());
        }
        if self.mid.is_infinite() {
            return point_inf(self.mid.sign()); // ±inf + finite = ±inf
        }
        if other.mid.is_infinite() {
            return point_inf(other.mid.sign());
        }
        // Both finite: round the midpoint, propagate the radii, add one ulp if inexact.
        let (mid, eps) = finish_mid(Context::new(prec).add(&self.mid, &other.mid), prec);
        let rad = self.rad.add(&other.rad).add(&eps);
        Ball { mid, rad }
    }

    /// `self − other` at `prec` midpoint bits. Implemented as `self + (−other)`,
    /// so all the special-value handling (∞−∞, etc.) is inherited from [`Ball::add`].
    #[inline]
    pub fn sub(&self, other: &Ball, prec: usize) -> Ball {
        self.add(&other.neg(), prec)
    }

    /// Fused multiply-add, matching `FBig::fma`'s interface: [`Sign::Positive`] gives
    /// `self·b + c`, [`Sign::Negative`] gives `c − self·b` — both fused to a single midpoint
    /// rounding. (`self + a·b` / `self − a·b` spell as `a.fma(b, self, ±, prec)`.)
    ///
    /// Radius: the `a·b` propagation (`|a.mid|·b.rad + |b.mid|·a.rad + a.rad·b.rad`) plus `c.rad`,
    /// plus one ulp if the fused midpoint is inexact — independent of `sign` (interval radii add
    /// regardless of the combination's sign).
    pub fn fma(&self, b: &Ball, c: &Ball, sign: Sign, prec: usize) -> Ball {
        if self.rad.is_infinite() || b.rad.is_infinite() || c.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        if self.mid.is_infinite() || b.mid.is_infinite() || c.mid.is_infinite() {
            // fall back to mul + add/sub, whose special-value handling covers inf·finite, ∞±∞, etc.
            let ab = self.mul(b, prec);
            return match sign {
                Sign::Positive => ab.add(c, prec),
                Sign::Negative => c.sub(&ab, prec),
            };
        }
        let (mid, eps) = finish_mid(
            Context::new(prec).fma(&self.mid, &b.mid, &c.mid, sign),
            prec,
        );
        let am = Radius::from_repr(&self.mid);
        let bm = Radius::from_repr(&b.mid);
        let zr = am
            .mul(&b.rad)
            .add(&bm.mul(&self.rad))
            .add(&self.rad.mul(&b.rad));
        let rad = zr.add(&c.rad).add(&eps);
        Ball { mid, rad }
    }

    /// `self + n` at `prec` bits (integer fast-path).
    #[inline]
    pub fn add_int(&self, n: &IBig, prec: usize) -> Ball {
        self.add(&Ball::from_int(n.clone()), prec)
    }

    /// `self − n` at `prec` bits (integer fast-path).
    #[inline]
    pub fn sub_int(&self, n: &IBig, prec: usize) -> Ball {
        self.sub(&Ball::from_int(n.clone()), prec)
    }
}

/// The point infinity matching `sign` (`+∞` / `−∞` with zero radius).
#[inline]
fn point_inf(sign: Sign) -> Ball {
    if sign == Sign::Positive {
        Ball::POSITIVE_INFINITY
    } else {
        Ball::NEGATIVE_INFINITY
    }
}

impl CBall {
    /// `self + other` at `prec` midpoint bits — componentwise, so each axis inherits
    /// [`Ball::add`]'s rules (`∞ + finite` = point infinity, `∞ + (−∞)` = indeterminate, a
    /// whole-line axis absorbs its axis).
    #[inline]
    pub fn add(&self, other: &CBall, prec: usize) -> CBall {
        CBall {
            re: self.re.add(&other.re, prec),
            im: self.im.add(&other.im, prec),
        }
    }

    /// `self − other` at `prec` bits — componentwise (each axis via [`Ball::sub`], i.e.
    /// `self.re + (−other.re)` and the negation's special-value handling inherited).
    #[inline]
    pub fn sub(&self, other: &CBall, prec: usize) -> CBall {
        CBall {
            re: self.re.sub(&other.re, prec),
            im: self.im.sub(&other.im, prec),
        }
    }

    /// Fused multiply-add at `prec` bits, matching `CBig::fma`'s interface:
    /// [`Sign::Positive`] gives `self·b + c`, [`Sign::Negative`] gives `c − self·b`. Composed as
    /// [`CBall::mul`] + [`CBall::add`]/[`CBall::sub`]. There is no
    /// single-rounding fused form over the real `fma` kernel (the complex product's `ac − bd`
    /// needs three real terms per axis), so this costs one extra ulp per axis over a hypothetical
    /// fused kernel — the same fallback real [`Ball::fma`] takes on infinite midpoints.
    #[inline]
    pub fn fma(&self, b: &CBall, c: &CBall, sign: Sign, prec: usize) -> CBall {
        let ab = self.mul(b, prec);
        match sign {
            Sign::Positive => ab.add(c, prec),
            Sign::Negative => c.sub(&ab, prec),
        }
    }
}

#[cfg(test)]
mod cball_tests {
    use crate::Ball;
    use crate::cball::fixtures::{cb, cball_rad, icb, rball};
    use dashu_base::Sign;

    #[test]
    fn add_sub_exact() {
        let z = icb(3, 4).add(&icb(1, -1), 200);
        assert_eq!(z, icb(4, 3));
        assert!(z.is_exact());

        let s = icb(3, 4).sub(&icb(1, -1), 200);
        assert_eq!(s, icb(2, 5));
    }

    #[test]
    fn add_radius_is_axiswise_sum() {
        // [3 ± 1] + [5 ± 1] ⊇ [8 ± 2] per axis
        let z = cball_rad(3, 0, 0, -3).add(&cball_rad(5, 0, 2, 0), 200);
        assert!(
            z.re()
                .contains(&crate::Ball::from_int(dashu_macros::ibig!(8)))
        );
        assert!(z.re().rad.cmp_pow2(1) != std::cmp::Ordering::Less); // ≥ 2
        assert!(
            z.im()
                .contains(&crate::Ball::from_int(dashu_macros::ibig!(2)))
        );
    }

    #[test]
    fn add_indeterminate_axis_absorbs() {
        // a whole-line real axis absorbs the real axis only
        let z = cb(Ball::INDETERMINATE, rball(4, 0)).add(&icb(1, 1), 53);
        assert!(z.re().radius().is_infinite());
        assert_eq!(z.im(), &rball(5, 0));

        // ∞ + (−∞) on one axis → that axis indeterminate, the other unaffected
        let w = cb(Ball::POSITIVE_INFINITY, rball(1, 0))
            .add(&cb(Ball::NEGATIVE_INFINITY, rball(1, 0)), 53);
        assert!(w.re().radius().is_infinite());
        assert_eq!(w.im(), &rball(2, 1)); // [1±1] + [1±1] = [2 ± 2]
    }

    #[test]
    fn add_infinities_per_axis() {
        // (∞ + 0i) + (1 + 0i) = ∞ + 0i
        let z = cb(Ball::POSITIVE_INFINITY, Ball::ZERO).add(&icb(1, 0), 53);
        assert!(z.re_mid().is_infinite());
        assert!(z.im().is_zero());
        // (∞ + 0i) + (0 − ∞i): both axes become point infinities
        let w = cb(Ball::POSITIVE_INFINITY, Ball::ZERO)
            .add(&cb(Ball::ZERO, Ball::NEGATIVE_INFINITY), 53);
        assert!(w.re_mid().is_infinite());
        assert!(w.im_mid().is_infinite());
    }

    #[test]
    fn fma_matches_mul_add() {
        // (1+i)·2 + 3i = 2 + 5i
        let z = icb(1, 1).fma(&icb(2, 0), &icb(0, 3), Sign::Positive, 200);
        assert_eq!(z, icb(2, 5));
        // identical to the explicit composition
        let w = icb(1, 1).mul(&icb(2, 0), 200).add(&icb(0, 3), 200);
        assert_eq!(z, w);
        // the negative sign: (1+i) − 2·(1+i) = −(1+i)
        let n = icb(2, 0).fma(&icb(1, 1), &icb(1, 1), Sign::Negative, 200);
        assert_eq!(n, icb(1, 1).sub(&icb(1, 1).mul(&icb(2, 0), 200), 200));
        // radii propagate on inexact inputs, and the exact corner fma stays enclosed:
        // z = [1 ± 2^-2] + [0 ± 2^-2]i, b = [2 ± 2^-3], c = [0 ± 2^-2] + [3 ± 2^-2]i
        // corner (1 + 0i)(2) + (0 + 3i) = 2 + 3i
        let u = cball_rad(1, -2, 0, -2).fma(
            &cball_rad(2, -3, 0, -3),
            &cball_rad(0, -2, 3, -2),
            Sign::Positive,
            60,
        );
        assert!(!u.is_exact());
        assert!(u.re().radius().is_finite() && u.im().radius().is_finite());
        assert!(u.re().contains(icb(2, 0).re()));
        assert!(u.im().contains(icb(0, 3).im()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_macros::ibig;

    fn iball(n: i64) -> Ball {
        Ball::from_int(IBig::from(n))
    }
    fn ball_rad(mid: i64, e: isize) -> Ball {
        Ball {
            mid: dashu_float::Repr::new(IBig::from(mid), 0),
            rad: Radius::from_pow2(e),
        }
    }

    #[test]
    fn add_encloses_on_exact_inputs() {
        // 3 + 4 = 7
        let z = iball(3).add(&iball(4), 53);
        assert!(z.contains(&iball(7)));
        assert!(z.is_exact()); // exact integers at ample precision stay exact
        // 3 + 4 via the operator
        assert!((&iball(3) + &iball(4)).contains(&iball(7)));
    }

    #[test]
    fn add_radius_is_sum_plus_ulp() {
        // [3 ± 1] + [5 ± 1] ⊇ [8 ± 2]
        let z = ball_rad(3, 0).add(&ball_rad(5, 0), 200);
        assert!(z.contains(&iball(8)));
        assert!(z.contains(&iball(10))); // 5 + 3 + 1 + 1 = 10
        assert!(z.contains(&iball(6))); // 3 - 1 + 5 - 1 = 6
        // radius is at least the sum of input radii
        assert!(z.rad.cmp_pow2(1) != std::cmp::Ordering::Less); // ≥ 2
    }

    #[test]
    fn sub_uses_add_of_neg() {
        // [10 ± 1] - [3 ± 1] ⊇ [7 ± 2]
        let z = ball_rad(10, 0).sub(&ball_rad(3, 0), 200);
        assert!(z.contains(&iball(7)));
        assert!(z.contains(&iball(5)) && z.contains(&iball(9)));
        // inf - inf = indeterminate
        assert!(
            Ball::POSITIVE_INFINITY
                .sub(&Ball::POSITIVE_INFINITY, 53)
                .rad
                .is_infinite()
        );
    }

    #[test]
    fn add_infinities() {
        assert!(
            Ball::POSITIVE_INFINITY
                .add(&iball(5), 53)
                .midpoint()
                .is_infinite()
        );
        assert_eq!(
            Ball::POSITIVE_INFINITY.add(&iball(5), 53).midpoint().sign(),
            Sign::Positive
        );
        // +inf + (-inf) = indeterminate
        assert!(
            Ball::POSITIVE_INFINITY
                .add(&Ball::NEGATIVE_INFINITY, 53)
                .rad
                .is_infinite()
        );
        // whole-line + anything = whole line
        assert!(Ball::INDETERMINATE.add(&iball(5), 53).rad.is_infinite());
    }

    #[test]
    fn radius_monotone_in_inputs() {
        // doubling an input radius cannot shrink the result radius
        let small = ball_rad(3, 0).add(&ball_rad(5, 0), 200);
        let big = ball_rad(3, 0).add(&ball_rad(5, 2), 200); // [5 ± 4] vs [5 ± 1]
        assert!(big.rad.cmp(&small.rad) != std::cmp::Ordering::Less);
    }

    #[test]
    fn fma_signs() {
        // 2·3 + 4 = 10; 4 − 2·3 = −2
        let z = iball(2).fma(&iball(3), &iball(4), Sign::Positive, 200);
        assert!(z.contains(&iball(10)));
        let n = iball(2).fma(&iball(3), &iball(4), Sign::Negative, 200);
        assert!(n.contains(&iball(-2)));
        // the old add_mul/sub_mul shapes: 5 + 2·3 = 11; 5 − 2·3 = −1
        let z2 = iball(2).fma(&iball(3), &iball(5), Sign::Positive, 200);
        assert!(z2.contains(&iball(11)));
        let z3 = iball(2).fma(&iball(3), &iball(5), Sign::Negative, 200);
        assert!(z3.contains(&iball(-1)));
    }

    #[test]
    fn int_fast_paths() {
        assert!(iball(3).add_int(&ibig!(4), 53).contains(&iball(7)));
        assert!(iball(10).sub_int(&ibig!(3), 53).contains(&iball(7)));
        // big integer (>64 bits): 1 + big encloses big + 1
        let big = ibig!(12345678901234567890);
        assert!(
            iball(1)
                .add_int(&big, 200)
                .contains(&Ball::from_int(big.clone() + IBig::from(1)))
        );
    }

    #[test]
    fn rounding_error_one_ulp_when_inexact() {
        // 1/3 is not dyadic: at a low precision the midpoint rounds and the radius picks up one ulp.
        let third = iball(1).div(&iball(3), 10);
        assert!(!third.is_exact()); // inexact ⇒ nonzero radius
        // soundness: third ⊇ 1/3, so third · 3 ⊇ 1
        assert!(third.mul(&iball(3), 200).contains(&iball(1)));
        // raising precision shrinks the radius (more accuracy bits)
        let third_hi = iball(1).div(&iball(3), 100);
        assert!(third_hi.rad.cmp(&third.rad) == std::cmp::Ordering::Less);
    }
}
