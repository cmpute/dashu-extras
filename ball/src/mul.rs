//! Multiplication, squaring, the `mul_pow2` exact scaling, and the integer fast-path on
//! [`Ball`](crate::Ball). Radius propagation is the standard product rule
//! `‖a.mid‖·b.rad + ‖b.mid‖·a.rad + a.rad·b.rad`, plus one ulp of the result
//! midpoint when inexact. The complex-ball [`CBall`] `mul`/`sqr` live here too: the four
//! tracked products composed through [`Ball::mul`], with the exact-axis shortcuts in front.

use crate::ball::{Ball, finish_mid};
use crate::cball::CBall;
use crate::radius::Radius;
use dashu_float::{Context, Repr};
use dashu_int::IBig;

impl Ball {
    /// `self · other` at `prec` midpoint bits.
    ///
    /// Radius: `‖a.mid‖·b.rad + ‖b.mid‖·a.rad + a.rad·b.rad (+ ulp)`. `0 · [±∞]` and
    /// `[±∞] · (ball meeting 0)` are indeterminate; `±∞ · (sign-definite nonzero)` is the signed
    /// point infinity.
    pub fn mul(&self, other: &Ball, prec: usize) -> Ball {
        // A whole-line operand makes the product indeterminate (this also covers 0 · [±∞]).
        if self.rad.is_infinite() || other.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        if self.mid.is_infinite() || other.mid.is_infinite() {
            // inf · 0 (exact) or inf · (a ball meeting 0) ⇒ sign ambiguous ⇒ indeterminate
            if self.contains_zero() || other.contains_zero() {
                return Ball::INDETERMINATE;
            }
            // otherwise ±∞ · (sign-definite) = ±∞ by the sign product
            let pos = self.mid.sign() == other.mid.sign();
            return if pos {
                Ball::POSITIVE_INFINITY
            } else {
                Ball::NEGATIVE_INFINITY
            };
        }
        // Both finite midpoints, finite radii.
        let (mid, eps) = finish_mid(Context::new(prec).mul(&self.mid, &other.mid), prec);
        let am = Radius::from_repr(&self.mid);
        let bm = Radius::from_repr(&other.mid);
        let zr = am
            .mul(&other.rad)
            .add(&bm.mul(&self.rad))
            .add(&self.rad.mul(&other.rad));
        let rad = zr.add(&eps);
        Ball { mid, rad }
    }

    /// `self²` at `prec` bits (the squaring specialization of [`Ball::mul`]). Radius
    /// `2·|mid|·rad + rad² (+ ulp)`.
    #[inline]
    pub fn sqr(&self, prec: usize) -> Ball {
        self.mul(self, prec)
    }

    /// `self · 2^e`, exact — shifts the midpoint exponent and scales the
    /// radius, with no rounding. No precision argument.
    pub fn mul_pow2(&self, e: isize) -> Ball {
        let mid = if self.mid.is_infinite() || self.mid.significand().is_zero() {
            // ±0 · 2^e = ±0, ±∞ · 2^e = ±∞ (sentinels unchanged)
            self.mid.clone()
        } else {
            Repr::new(
                self.mid.significand().clone(),
                self.mid.exponent().saturating_add(e),
            )
        };
        Ball {
            mid,
            rad: self.rad.mul_pow2(e),
        }
    }

    /// `self · n` at `prec` bits (integer fast-path).
    #[inline]
    pub fn mul_int(&self, n: &IBig, prec: usize) -> Ball {
        self.mul(&Ball::from_int(n.clone()), prec)
    }
}

impl CBall {
    /// `self · other` at `prec` midpoint bits.
    ///
    /// An operand with an **exactly-zero axis** short-circuits to two real products:
    /// `(a + 0i)·(c + di) = ac + ad·i` and `bi·(c + di)` rotates
    /// likewise — tighter than the general form, and a whole-line axis then pollutes only the
    /// products it actually touches. Otherwise the general form composes the four tracked
    /// products through [`Ball::mul`] — `re = ac − bd`, `im = ad + bc` — so each axis radius is
    /// the standard product-rule fold over its pair (the composition costs a few extra ulp of
    /// midpoint rounding, noise next to the input-radius
    /// terms).
    pub fn mul(&self, other: &CBall, prec: usize) -> CBall {
        // (a + 0i)·(c + di) = a·c + (a·d)i
        if self.im.is_zero() {
            return CBall {
                re: self.re.mul(&other.re, prec),
                im: self.re.mul(&other.im, prec),
            };
        }
        // (bi)·(c + di) = (−b·d) + (b·c)i — build b·c + b·d·i, then the exact quarter-turn
        if self.re.is_zero() {
            return CBall {
                re: self.im.mul(&other.re, prec),
                im: self.im.mul(&other.im, prec),
            }
            .mul_i(false);
        }
        // (c + 0i)·(a + bi) = c·a + (c·b)i (the other operand's exact axis)
        if other.im.is_zero() {
            return CBall {
                re: other.re.mul(&self.re, prec),
                im: other.re.mul(&self.im, prec),
            };
        }
        // (di)·(a + bi) = (−b·d) + (a·d)i — build a·d + b·d·i, then the exact quarter-turn
        if other.re.is_zero() {
            return CBall {
                re: self.re.mul(&other.im, prec),
                im: self.im.mul(&other.im, prec),
            }
            .mul_i(false);
        }
        // General case: the four tracked products.
        let ac = self.re.mul(&other.re, prec);
        let bd = self.im.mul(&other.im, prec);
        let ad = self.re.mul(&other.im, prec);
        let bc = self.im.mul(&other.re, prec);
        CBall {
            re: ac.sub(&bd, prec),
            im: ad.add(&bc, prec),
        }
    }

    /// `self²` at `prec` bits — the squaring form `re = a² − b²`, `im = ab + ab`
    /// (three real products instead of four, and the imaginary
    /// doubling `ab + ab` rounds *exactly* (same significand, exponent + 1), so its rounding
    /// error is counted once.
    pub fn sqr(&self, prec: usize) -> CBall {
        // the exact-axis shortcuts of `mul` degenerate correctly through the general form, but
        // the exact-zero axis deserves the cheap real squarings: (a + 0i)² = a² + 0i
        if self.im.is_zero() {
            return CBall {
                re: self.re.sqr(prec),
                im: self.re.mul(&self.im, prec),
            };
        }
        if self.re.is_zero() {
            // (bi)² = −b² — an exactly-real result
            return CBall {
                re: self.im.sqr(prec).neg(),
                im: self.im.mul(&self.re, prec),
            };
        }
        let a2 = self.re.sqr(prec);
        let b2 = self.im.sqr(prec);
        let ab = self.re.mul(&self.im, prec);
        CBall {
            re: a2.sub(&b2, prec),
            im: ab.add(&ab, prec),
        }
    }
}

#[cfg(test)]
mod cball_tests {
    use crate::Ball;
    use crate::cball::CBall;
    use crate::cball::fixtures::{cb, cball_rad, icb, rball};
    use dashu_macros::ibig;

    #[test]
    fn mul_exact_algebra() {
        // (3+4i)(3−4i) = 25 — a Stage 10 verification bullet
        let z = icb(3, 4).mul(&icb(3, -4), 200);
        assert_eq!(z, icb(25, 0));
        // (1+0i)·(0+1i) = 0+1i
        assert_eq!(icb(1, 0).mul(&icb(0, 1), 200), CBall::I);
        // i² = −1 (via sqr)
        assert_eq!(CBall::I.sqr(200), icb(-1, 0));
        // (1+i)² = 2i — the ε-free ab + ab doubling
        assert_eq!(icb(1, 1).sqr(200), icb(0, 2));
        // (3+4i)² = −7+24i
        assert_eq!(icb(3, 4).sqr(200), icb(-7, 24));
    }

    #[test]
    fn mul_exact_axis_shortcuts() {
        // exact real × complex stays exact on both axes
        let z = icb(2, 0).mul(&icb(3, 4), 200);
        assert_eq!(z, icb(6, 8));
        // exact imaginary × complex
        let w = icb(0, 2).mul(&icb(3, 4), 200);
        assert_eq!(w, icb(-8, 6));
        // commutation of the shortcut and general forms (equal here since exact)
        assert_eq!(z, icb(3, 4).mul(&icb(2, 0), 200));
        assert_eq!(w, icb(3, 4).mul(&icb(0, 2), 200));
    }

    #[test]
    fn mul_encloses_corner_images() {
        // [3 ± 1] × ([1 ± 1]i): corners (2..4)·(0..2i) → re ∈ [−8, 0]... exercise both axes
        let z = cball_rad(3, 0, 0, -60).mul(&cball_rad(1, 0, 1, 0), 200);
        // real corners: (3±1)(1±1) ⊇ [2·0, 4·2] = [0, 8]
        assert!(z.re().contains(&Ball::from_int(ibig!(0))));
        assert!(z.re().contains(&Ball::from_int(ibig!(8))));
        // imaginary corners likewise ⊇ [0, 8]
        assert!(z.im().contains(&Ball::from_int(ibig!(0))));
        assert!(z.im().contains(&Ball::from_int(ibig!(8))));
    }

    #[test]
    fn mul_whole_line_axis() {
        // a whole-line real axis → both products touching it are indeterminate
        let z = cb(Ball::INDETERMINATE, rball(4, 0)).mul(&icb(2, 3), 53);
        assert!(z.re().radius().is_infinite());
        assert!(z.im().radius().is_infinite());
        // exact zero × anything is exact zero (the shortcut's real mul: 0·finite = 0)
        let w = CBall::ZERO.mul(&icb(3, 4), 53);
        assert_eq!(w, CBall::ZERO);
    }

    #[test]
    fn sqr_real_and_imaginary_axes() {
        // (a + 0i)² = a² — the exact-zero imaginary axis keeps the result exactly real
        let z = cb(rball(3, 0), Ball::ZERO).sqr(200);
        assert!(z.im().is_zero());
        assert!(z.re().contains(&Ball::from_int(ibig!(9))));
        assert!(z.re().contains(&Ball::from_int(ibig!(4)))); // (3±1)² ⊇ [4, 16]
        // (bi)² = −b² — exactly real, negated
        let w = cb(Ball::ZERO, rball(2, 0)).sqr(200);
        assert!(w.im().is_zero());
        assert!(w.re().contains(&Ball::from_int(ibig!(-4))));
        assert!(w.re().contains(&Ball::from_int(ibig!(-1)))); // (2±1)² ⊇ [1, 9], negated
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;

    fn iball(n: i64) -> Ball {
        Ball::from_int(IBig::from(n))
    }
    fn ball_rad(mid: i64, e: isize) -> Ball {
        Ball {
            mid: Repr::new(IBig::from(mid), 0),
            rad: Radius::from_pow2(e),
        }
    }

    #[test]
    fn mul_encloses_exact_product() {
        // 6 · 7 = 42
        let z = iball(6).mul(&iball(7), 53);
        assert!(z.contains(&iball(42)));
        assert!(z.is_exact());
        assert!((&iball(6) * &iball(7)).contains(&iball(42)));
    }

    #[test]
    fn mul_radius_propagates() {
        // [3 ± 1] · [5 ± 1]: midpoint 15, radius ≥ 3·1 + 5·1 + 1·1 = 9
        let z = ball_rad(3, 0).mul(&ball_rad(5, 0), 200);
        assert!(z.contains(&iball(15)));
        assert!(z.rad.cmp_pow2(3) != std::cmp::Ordering::Less); // ≥ 8
        // enclosure of the corner images: (3±1)(5±1) ∈ [2·4, 4·6] = [8, 24]
        assert!(z.contains(&iball(8)));
        assert!(z.contains(&iball(24)));
    }

    #[test]
    fn sqr_matches_mul() {
        let z = ball_rad(3, 0).sqr(200); // [3±1]² ⊇ [4, 16]
        assert!(z.contains(&iball(9)));
        assert!(z.contains(&iball(4)) && z.contains(&iball(16)));
    }

    #[test]
    fn mul_infinities_and_zero_times_inf() {
        // +inf · 2 = +inf
        assert!(
            Ball::POSITIVE_INFINITY
                .mul(&iball(2), 53)
                .midpoint()
                .is_infinite()
        );
        // +inf · -3 = -inf
        assert_eq!(
            Ball::POSITIVE_INFINITY
                .mul(&iball(-3), 53)
                .midpoint()
                .sign(),
            dashu_base::Sign::Negative
        );
        // 0 · inf = indeterminate
        assert!(iball(0).mul(&Ball::POSITIVE_INFINITY, 53).rad.is_infinite());
        // +inf · [0 ± 1] (meets 0) = indeterminate
        assert!(
            Ball::POSITIVE_INFINITY
                .mul(&ball_rad(0, 0), 53)
                .rad
                .is_infinite()
        );
        // whole-line · finite = whole line
        assert!(Ball::INDETERMINATE.mul(&iball(2), 53).rad.is_infinite());
    }

    #[test]
    fn mul_pow2_scales_exactly() {
        // 3 · 2^5 = 96
        assert!(iball(3).mul_pow2(5).contains(&iball(96)));
        assert!(iball(3).mul_pow2(5).is_exact());
        // radius scales too: [3 ± 1] · 2^2 = [12 ± 4] = [8, 16]
        let z = ball_rad(3, 0).mul_pow2(2);
        assert!(z.contains(&iball(16)) && z.contains(&iball(8)));
        assert!(!z.contains(&iball(4))); // 4 < 8, outside [8, 16]
        // ±0 and ±∞ pass through
        assert!(Ball::ZERO.mul_pow2(100).is_zero());
        assert!(
            Ball::POSITIVE_INFINITY
                .mul_pow2(-100)
                .midpoint()
                .is_infinite()
        );
    }

    #[test]
    fn mul_int_path() {
        assert!(
            iball(6)
                .mul_int(&dashu_macros::ibig!(7), 53)
                .contains(&iball(42))
        );
    }
}
