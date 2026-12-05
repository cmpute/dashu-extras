//! Proven sign/zero predicates and sign operations on [`Ball`](crate::Ball) and
//! [`CBall`](crate::CBall).
//!
//! The predicates are *proven*: each returns `true` only when the property holds for the *entire*
//! interval `[mid ± rad]`, never for just the midpoint. They are derived from the exact interval
//! endpoints ([`Ball::lo_repr`] / [`Ball::hi_repr`]): since `mid ± rad` is dyadic, the
//! endpoints are exact and the predicates are exact too. `neg` / `abs` (exact sign operations),
//! and the complex-ball exact ops `neg` / `conj` / `mul_i`, also live here.

use crate::ball::{Ball, repr_bracketed};
use crate::cball::CBall;
use dashu_base::Sign;
use dashu_float::Repr;

impl Ball {
    /// `true` if `0 ∈ [mid ± rad]`.
    ///
    /// Equivalent to `|mid| ≤ rad`; computed here as `lo ≤ 0 ≤ hi` on the exact endpoints.
    #[inline]
    pub fn contains_zero(&self) -> bool {
        repr_bracketed(&self.lo_repr(), &Repr::zero(), &self.hi_repr())
    }

    /// `true` if the whole ball is strictly positive (`lo > 0`).
    #[inline]
    pub fn is_positive(&self) -> bool {
        self.lo_repr().cmp(&Repr::zero()) == core::cmp::Ordering::Greater
    }

    /// `true` if the whole ball is `≥ 0` (`lo ≥ 0`).
    #[inline]
    pub fn is_nonnegative(&self) -> bool {
        self.lo_repr().cmp(&Repr::zero()) != core::cmp::Ordering::Less
    }

    /// `true` if the whole ball is strictly negative (`hi < 0`).
    #[inline]
    pub fn is_negative(&self) -> bool {
        self.hi_repr().cmp(&Repr::zero()) == core::cmp::Ordering::Less
    }

    /// `true` if the whole ball is `≤ 0` (`hi ≤ 0`).
    #[inline]
    pub fn is_nonpositive(&self) -> bool {
        self.hi_repr().cmp(&Repr::zero()) != core::cmp::Ordering::Greater
    }

    /// `−self` — negate the midpoint, keep the radius (exact). No precision arg:
    /// negation never rounds.
    #[inline]
    pub fn neg(&self) -> Ball {
        Ball {
            mid: -self.mid.clone(),
            rad: self.rad,
        }
    }

    /// `|mid|` with the radius unchanged — the *cheap* absolute value (flip the
    /// midpoint sign), not the set-absolute-value of the interval. It is a sound enclosure of the
    /// true image `{|x| : x ∈ [mid ± rad]}` (loose when the interval straddles the origin). Exact;
    /// no precision arg.
    #[inline]
    pub fn abs(&self) -> Ball {
        let mid = if self.mid.sign() == Sign::Negative {
            -self.mid.clone()
        } else {
            self.mid.clone()
        };
        Ball { mid, rad: self.rad }
    }
}

impl CBall {
    /// `−self` — negate both midpoints, keep both radii (exact).
    /// No precision argument: negation never rounds.
    #[inline]
    pub fn neg(&self) -> CBall {
        CBall {
            re: self.re.neg(),
            im: self.im.neg(),
        }
    }

    /// The complex conjugate `\bar{z}` — the real part unchanged, the imaginary part negated
    /// (exact).
    #[inline]
    pub fn conj(&self) -> CBall {
        CBall {
            re: self.re.clone(),
            im: self.im.neg(),
        }
    }

    /// Multiply by `±i` (exact rotation), matching `CBig::mul_i`: `×i` (`negative == false`)
    /// maps `(x, y) ↦ (−y, x)`, `×(−i)` (`negative == true`) maps `(x, y) ↦ (y, −x)`; radii
    /// swap unchanged. No precision argument: the rotation never rounds.
    #[inline]
    pub fn mul_i(&self, negative: bool) -> CBall {
        if negative {
            CBall {
                re: self.im.clone(),
                im: self.re.neg(),
            }
        } else {
            CBall {
                re: self.im.neg(),
                im: self.re.clone(),
            }
        }
    }
}

#[cfg(test)]
mod cball_tests {
    use crate::Ball;
    use crate::cball::CBall;
    use crate::cball::fixtures::{cb, cball_rad, icb, rball};

    #[test]
    fn exact_ops_are_exact_rotations() {
        assert_eq!(icb(3, 4).mul_i(false), icb(-4, 3)); // (3+4i)·i = −4+3i
        assert_eq!(icb(3, 4).mul_i(true), icb(4, -3)); // (3+4i)·(−i) = 4−3i
        assert_eq!(icb(3, 4).conj(), icb(3, -4));
        assert_eq!(icb(3, 4).neg(), icb(-3, -4));

        // round trips
        let z = cball_rad(3, -2, 4, -3);
        assert_eq!(z.mul_i(false).mul_i(true), z);
        assert_eq!(z.conj().conj(), z);
        assert_eq!(z.neg().neg(), z);
        assert_eq!(z.mul_i(false).mul_i(false).mul_i(false).mul_i(false), z); // i⁴ = 1
    }

    #[test]
    fn exact_ops_preserve_radii() {
        let z = cball_rad(3, -2, 4, -3);
        // per-axis: mul_i swaps the radii; conj/neg keep them in place
        assert_eq!(z.mul_i(false).re().radius(), z.im().radius());
        assert_eq!(z.mul_i(false).im().radius(), z.re().radius());
        assert_eq!(z.mul_i(true).re().radius(), z.im().radius());
        assert_eq!(z.mul_i(true).im().radius(), z.re().radius());
        assert_eq!(z.conj().re().radius(), z.re().radius());
        assert_eq!(z.conj().im().radius(), z.im().radius());
        assert_eq!(z.neg().re().radius(), z.re().radius());
        assert_eq!(z.neg().im().radius(), z.im().radius());
    }

    #[test]
    fn exact_ops_pass_infinities_through() {
        let z = cb(Ball::POSITIVE_INFINITY, rball(4, 0));
        // mul_i moves the infinite real midpoint to the imaginary axis
        assert!(z.mul_i(false).im_mid().is_infinite());
        assert_eq!(
            z.mul_i(false).im().midpoint().sign(),
            dashu_base::Sign::Positive
        );
        assert!(z.conj().re_mid().is_infinite());
        // a purely real ball rotates to a purely imaginary one (the other axis exactly zero)
        let r = CBall::from_re(rball(3, 0));
        assert!(r.mul_i(false).re().is_zero());
        assert!(r.mul_i(true).re().is_zero());
        assert!(r.conj().is_real());
    }
}
