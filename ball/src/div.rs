//! Division and reciprocal on [`Ball`](crate::Ball). Radius propagation follows the general
//! formula — `(‖a.mid‖·b.rad + ‖b.mid‖·a.rad) / (LB(|b.mid|)·LB(|b|))` — which is
//! sound for any accuracy (no fast-path `(1+2⁻¹⁶)` fudge or accuracy gate). Division by a ball that
//! meets `0` is indeterminate. The crate-internal [`Ball::div_with_mag_lower`] lets callers supply
//! a tighter proven lower bound on the divisor than the divisor ball's own `mag_lower`.

use crate::ball::{Ball, finish_mid, ulp_radius};
use crate::cball::CBall;
use crate::radius::{RADIUS_BITS, Radius};
use dashu_base::Approximation::{Exact, Inexact};
use dashu_float::round::mode::Zero;
use dashu_float::{Context, FBig, FpError};
use dashu_int::IBig;

impl Ball {
    /// `self / other` at `prec` midpoint bits.
    ///
    /// Returns [`Ball::INDETERMINATE`] when `other` meets `0` (the denominator interval spans the
    /// pole). `±∞ / finite` is the signed point infinity; `finite / ±∞` is `0`.
    pub fn div(&self, other: &Ball, prec: usize) -> Ball {
        self.div_with_mag_lower(other, other.mag_lower(), prec)
    }

    /// [`Ball::div`] with a caller-supplied **proven lower bound on `|other|`** in place of
    /// `other.mag_lower()` — for callers that can derive a tighter bound than the divisor ball's
    /// own `mag_lower` (the complex reciprocal uses the exact rectangle minimum of `‖z‖²`, the
    /// complex sign the square root of it). The bound must satisfy `mag_lower ≤ |other|` for every
    /// point of the divisor ball; a zero bound means "the divisor may touch `0`" and yields
    /// [`Ball::INDETERMINATE`].
    ///
    /// Note the guard precedes the `±∞` branches: an unbounded divisor verdict must win over the
    /// signed-point-infinity shortcut (`∞ / [0 ± 1]` is indeterminate, not `+∞`).
    pub(crate) fn div_with_mag_lower(&self, other: &Ball, mag_lower: Radius, prec: usize) -> Ball {
        // A vanishing proven denominator bound ⇒ the divisor may touch 0 ⇒ the image is unbounded
        // ⇒ indeterminate (covers x/0, 0/0, and division by a ball meeting 0).
        if mag_lower.is_zero() {
            return Ball::INDETERMINATE;
        }
        // ±∞ denominator: finite / ±∞ = 0; ±∞ / ±∞ = indeterminate.
        if other.mid.is_infinite() {
            if self.mid.is_infinite() {
                return Ball::INDETERMINATE;
            }
            return Ball::ZERO;
        }
        // ±∞ numerator over a finite nonzero denominator ⇒ signed point infinity.
        if self.mid.is_infinite() {
            let pos = self.mid.sign() == other.mid.sign();
            return if pos {
                Ball::POSITIVE_INFINITY
            } else {
                Ball::NEGATIVE_INFINITY
            };
        }
        // A whole-line numerator over a finite nonzero denominator ⇒ whole line.
        if self.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        // Both finite, denominator sign-definite and bounded away from 0.
        let (mid, eps) = finish_mid(Context::new(prec).div(&self.mid, &other.mid), prec);
        // denom = LB(|b.mid|) · mag_lower, both rounded down (a lower bound on |b.mid|·|b|).
        let b_mid_lo = Radius::from_repr_lower(&other.mid);
        // Defensive: a midpoint magnitude too small for the fixed-width `Radius` flushes to 0.
        if b_mid_lo.is_zero() {
            return Ball::INDETERMINATE;
        }
        let denom = b_mid_lo.mul_down(&mag_lower);
        let num = Radius::from_repr(&self.mid)
            .mul(&other.rad)
            .add(&Radius::from_repr(&other.mid).mul(&self.rad));
        let rad = num.div(&denom).add(&eps);
        Ball { mid, rad }
    }

    /// `1 / self` at `prec` bits. A specialization of [`Ball::div`].
    #[inline]
    pub fn inv(&self, prec: usize) -> Ball {
        Ball::ONE.div(self, prec)
    }

    /// `self / n` at `prec` bits (integer fast-path).
    #[inline]
    pub fn div_int(&self, n: &IBig, prec: usize) -> Ball {
        self.div(&Ball::from_int(n.clone()), prec)
    }
}

impl CBall {
    /// `1 / self` at `prec` midpoint bits — a dedicated kernel, *not* a
    /// composition.
    ///
    /// The reason a dedicated kernel earns its keep: the composed form `conj(z)/‖z‖²` needs a
    /// `‖z‖²` *ball*, which can dip below zero through its radius — washing a legitimately
    /// bounded reciprocal out to the whole plane (`inv([1 ± 0.75] + 0i)`; the true image is
    /// `[4/7, 4]`). This kernel never builds a `‖z‖²` ball. In order:
    ///
    /// 1. an **exactly-zero axis** reduces to the real reciprocal (`(a + 0i)⁻¹ = (1/a) + 0i` and
    ///    `(bi)⁻¹ = −(1/b)·i`) — a real ball meeting `0` then correctly yields
    ///    `{whole-line, 0}`, tighter than the whole plane;
    /// 2. any infinite midpoint or whole-line axis ⇒ the whole plane (the input is unbounded, so
    ///    `1/z` is unbounded);
    /// 3. the origin gate: `dx = mag_lower(re)`, `dy = mag_lower(im)`; `dx = dy = 0` ⟺ the
    ///    rectangle contains the origin ⟺ `1/z` unbounded;
    /// 4. the **midpoints'** sum of squares `d` at guard precision `hprec = max(prec+3, 64)`,
    ///    rounded toward zero — the input radii never enter a ball, they fold into the analytic
    ///    numerator below;
    /// 5. denominator `t = (dx² + dy²) · LB(d)`, every factor and the product round-down — the
    ///    exact minimum of `‖z‖²` over the rectangle (the axes vary independently) times the
    ///    midpoint norm² bound: precisely the two lower-bound factors the real division
    ///    formula's denominator needs;
    /// 6. numerators — the exact propagation bound of the perturbation
    ///    `(a+x′) + (b+y′)i` (derivable from `(a+x′)/((a+x′)² + (b+y′)²) − a/(a²+b²)`):
    ///    `u_re = (2·|b|·y + x² + y²)·|a| + |a²−b²|·x`, `u_im = (2·|a|·x + x² + y²)·|b| +
    ///    |a²−b²|·y` with `|a²−b²| ≤ max(|a|², |b|²)`;
    /// 7. radius `u/t + ε`, where `ε` is one ulp when the division rounded, escalated to two ulp
    ///    (an ulp at `prec − 1`) when the guard-precision `d` itself rounded — the escalation
    ///    covers the composition's three guard roundings (`≤ 3·2^−hprec` relative, always under
    ///    half the escalated ulp). At `prec = 0` (unlimited) every step is exact and `ε = 0`.
    pub fn inv(&self, prec: usize) -> CBall {
        // 1. exact-axis shortcuts (a component ball that is exactly zero)
        if self.im.is_zero() {
            return CBall::from_parts(self.re.inv(prec), Ball::ZERO);
        }
        if self.re.is_zero() {
            return CBall::from_parts(Ball::ZERO, self.im.inv(prec).neg());
        }
        // 2. any infinite midpoint or whole-line axis ⇒ unbounded input. (Like the real kernels,
        //    `prec` must be ≥ 1 here — the unlimited setting is only meaningful for the exact
        //    operations, which never round.)
        if !self.is_finite() {
            return CBall::INDETERMINATE;
        }
        // 3. origin gate: the rectangle contains the origin iff both lower magnitudes vanish
        let dx = self.re.mag_lower();
        let dy = self.im.mag_lower();
        if dx.is_zero() && dy.is_zero() {
            return CBall::INDETERMINATE;
        }
        // 4. the midpoints' sum of squares at guard precision, rounded toward zero
        let hprec = (prec + 3).max(RADIUS_BITS as usize);
        let ctx = Context::<Zero>::new(hprec);
        let mut d_inexact = false;
        let re2 = match ctx.sqr(&self.re.mid) {
            Ok(Exact(f)) => f,
            Ok(Inexact(f, _)) => {
                d_inexact = true;
                f
            }
            // ‖z‖² beyond the representable range ⇒ 1/z is indistinguishable from 0
            Err(FpError::Overflow(_)) => return CBall::ZERO,
            // flushed to zero at guard precision; the `t.is_zero()` gate below catches it
            Err(FpError::Underflow(_)) => FBig::<Zero, 2>::from_parts(IBig::ZERO, 0),
            Err(_) => {
                debug_assert!(false, "sqr of a finite midpoint reports no other errors");
                return CBall::INDETERMINATE;
            }
        };
        let im2 = match ctx.sqr(&self.im.mid) {
            Ok(Exact(f)) => f,
            Ok(Inexact(f, _)) => {
                d_inexact = true;
                f
            }
            Err(FpError::Overflow(_)) => return CBall::ZERO,
            Err(FpError::Underflow(_)) => FBig::<Zero, 2>::from_parts(IBig::ZERO, 0),
            Err(_) => {
                debug_assert!(false, "sqr of a finite midpoint reports no other errors");
                return CBall::INDETERMINATE;
            }
        };
        let d = match ctx.add(&re2.into_repr(), &im2.into_repr()) {
            Ok(Exact(f)) => f,
            Ok(Inexact(f, _)) => {
                d_inexact = true;
                f
            }
            Err(FpError::Overflow(_)) => return CBall::ZERO,
            Err(_) => {
                debug_assert!(
                    false,
                    "add of two nonnegative squares reports no other errors"
                );
                return CBall::INDETERMINATE;
            }
        };
        let d_repr = d.into_repr(); // ≥ 0
        if d_repr.is_infinite() {
            return CBall::ZERO; // the Repr exponent range exhausted ⇒ 1/z ≈ 0
        }
        // 5. denominator: the exact rectangle minimum of ‖z‖², times LB(‖mid‖²), round-down
        let t = dx
            .mul_down(&dx)
            .add_down(&dy.mul_down(&dy))
            .mul_down(&Radius::from_repr_lower(&d_repr));
        if t.is_zero() {
            return CBall::INDETERMINATE; // defensive: the midpoint norm² flushed away
        }
        // 6. analytic numerators (both round up)
        let am = Radius::from_repr(&self.re.mid); // |a|
        let bm = Radius::from_repr(&self.im.mid); // |b|
        let x = self.re.radius();
        let y = self.im.radius();
        let v = x.mul(x).addmul(y, y); // x² + y²
        let w = am.mul(&am).max(bm.mul(&bm)); // |a² − b²| ≤ max(|a|², |b|²)
        let u_re = bm.mul(y).mul_pow2(1).add(&v).mul(&am).addmul(&w, x);
        let u_im = am.mul(x).mul_pow2(1).add(&v).mul(&bm).addmul(&w, y);
        // 7. midpoints at prec + the ε rule
        let (re_mid, eps_re) = finish_mid(Context::new(prec).div(&self.re.mid, &d_repr), prec);
        let (im_mid, eps_im) = finish_mid(Context::new(prec).div(&self.im.mid, &d_repr), prec);
        let e_re = if d_inexact && !re_mid.significand().is_zero() {
            ulp_radius(&re_mid, prec.saturating_sub(1))
        } else {
            eps_re
        };
        let e_im = if d_inexact && !im_mid.significand().is_zero() {
            ulp_radius(&im_mid, prec.saturating_sub(1))
        } else {
            eps_im
        };
        CBall {
            re: Ball {
                mid: re_mid,
                rad: u_re.div(&t).add(&e_re),
            },
            im: Ball {
                mid: im_mid,
                rad: u_im.div(&t).add(&e_im),
            }
            .neg(),
        }
    }

    /// `self / other` at `prec` midpoint bits.
    ///
    /// A divisor with an **exactly-zero axis** short-circuits to componentwise real division
    /// (`(a + bi)/(c + 0i) = a/c + (b/c)i`, `(a + bi)/(di) = b/d − (a/d)i`) — the real kernel
    /// then owns the origin-overlap and `±∞` branches. Otherwise `z/w = z · inv(w)`.
    pub fn div(&self, other: &CBall, prec: usize) -> CBall {
        if other.im.is_zero() {
            return CBall::from_parts(self.re.div(&other.re, prec), self.im.div(&other.re, prec));
        }
        if other.re.is_zero() {
            let d = &other.im;
            return CBall::from_parts(self.im.div(d, prec), self.re.div(d, prec).neg());
        }
        self.mul(&other.inv(prec), prec)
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
            mid: dashu_float::Repr::new(IBig::from(mid), 0),
            rad: Radius::from_pow2(e),
        }
    }

    #[test]
    fn div_encloses_exact_quotient() {
        // 6 / 2 = 3
        let z = iball(6).div(&iball(2), 53);
        assert!(z.contains(&iball(3)));
        assert!(z.is_exact());
        assert!((&iball(6) / &iball(2)).contains(&iball(3)));
    }

    #[test]
    fn div_radius_propagates() {
        // 1 / [2 ± 1] = 1 / [1, 3] = [1/3, 1]; midpoint 1/2, so the symmetric ball must reach up to
        // 1 (radius ≥ 1/2), which means it also reaches down to 0 — z ⊇ [0, 1] ⊇ [1/3, 1].
        let z = iball(1).div(&ball_rad(2, 0), 200);
        assert!(z.contains(&iball(0))); // [0.5 ± 0.5] reaches 0
        assert!(z.contains(&iball(1))); // and 1
        // the radius is at least 1/2 (cmp_pow2(-1) != Less means ≥ 2^-1)
        assert!(z.rad.cmp_pow2(-1) != std::cmp::Ordering::Less);
    }

    #[test]
    fn div_by_zero_is_indeterminate() {
        assert!(iball(1).div(&iball(0), 53).rad.is_infinite());
        assert!(iball(0).div(&iball(0), 53).rad.is_infinite()); // 0/0
        // division by a ball meeting 0
        assert!(iball(1).div(&ball_rad(0, 0), 53).rad.is_infinite()); // 1 / [0 ± 1]
    }

    #[test]
    fn div_infinities() {
        // +inf / 2 = +inf
        assert!(
            Ball::POSITIVE_INFINITY
                .div(&iball(2), 53)
                .midpoint()
                .is_infinite()
        );
        // 5 / +inf = 0
        assert!(iball(5).div(&Ball::POSITIVE_INFINITY, 53).is_zero());
        // +inf / -inf = indeterminate
        assert!(
            Ball::POSITIVE_INFINITY
                .div(&Ball::NEGATIVE_INFINITY, 53)
                .rad
                .is_infinite()
        );
        // whole-line / finite = whole line
        assert!(Ball::INDETERMINATE.div(&iball(2), 53).rad.is_infinite());
        // ±∞ over a divisor meeting 0: the unbounded-denominator verdict wins over the
        // signed-point-infinity shortcut
        assert!(
            Ball::POSITIVE_INFINITY
                .div(&ball_rad(0, 0), 53)
                .rad
                .is_infinite()
        );
    }

    #[test]
    fn inv_recovers_one_over() {
        // 1 / 4 = 0.25
        let z = iball(4).inv(53);
        assert!(z.contains_point(&dashu_float::Repr::new(IBig::from(1), -2))); // 0.25
        // 1 / 0 = indeterminate
        assert!(iball(0).inv(53).rad.is_infinite());
    }

    #[test]
    fn div_int_path() {
        // 6 / 2 via integer fast-path
        assert!(
            iball(6)
                .div_int(&dashu_macros::ibig!(2), 53)
                .contains(&iball(3))
        );
    }
}

#[cfg(test)]
mod cball_tests {
    use crate::Ball;
    use crate::cball::CBall;
    use crate::cball::fixtures::{cb, cball_rad, icb, rball};
    use crate::radius::Radius;
    use core::cmp::Ordering;
    use dashu_float::Repr;
    use dashu_int::IBig;

    /// `[1 ± 0.75]` — a ball whose composed `‖z‖²` would dip below zero.
    fn wide_around_one() -> Ball {
        Ball {
            mid: Repr::one(),
            rad: Radius::from_f64(0.75),
        }
    }

    #[test]
    fn inv_exact_reciprocal() {
        // inv(3+4i) = (3−4i)/25 = 0.12 − 0.16i — not dyadic, so the midpoints round at prec
        let z = icb(3, 4).inv(200);
        assert!(!z.is_exact());
        // defining property: inv(z)·z ∋ 1 (checked at ample precision)
        assert!(z.mul(&icb(3, 4), 400).contains(&icb(1, 0)));
        // signs: real part > 0, imaginary part < 0
        assert!(z.re().is_positive());
        assert!(z.im().is_negative());
    }

    #[test]
    fn inv_real_axis_shortcut() {
        // an exactly-zero imaginary axis reduces to the real reciprocal
        let z = cb(rball(2, 0), Ball::ZERO).inv(200); // 1 / [2 ± 1] ⊇ [1/3, 1]
        assert!(z.im().is_zero());
        assert!(z.re().contains_point(&Repr::new(IBig::from(1), -1))); // 1/2
        assert!(z.re().contains_point(&Repr::new(IBig::from(1), 0))); // 1
        assert!(z.re().rad.is_finite());

        // a real ball containing 0: {whole-line, 0} — tighter than the whole plane
        let w = cb(rball(0, 0), Ball::ZERO).inv(53);
        assert!(w.re().radius().is_infinite());
        assert!(w.im().is_zero());

        // +∞ + 0i goes through the real kernel too: 1/∞ = 0
        let inf = cb(Ball::POSITIVE_INFINITY, Ball::ZERO).inv(53);
        assert!(inf.is_zero());
    }

    #[test]
    fn inv_gates() {
        // rectangle containing the origin ⇒ unbounded ⇒ whole plane
        assert_eq!(cball_rad(0, 0, 0, 0).inv(53), CBall::INDETERMINATE);
        assert_eq!(cball_rad(1, 1, 0, 0).inv(53), CBall::INDETERMINATE);
        // re straddles 0 but im does not ⇒ bounded — must NOT wash out
        let z = cb(rball(0, 0), rball(5, 0)).inv(100);
        assert!(z.re().rad.is_finite() && z.im().rad.is_finite());
        // non-real-axis infinite midpoint ⇒ whole plane
        assert_eq!(
            cb(Ball::POSITIVE_INFINITY, rball(3, 0)).inv(53),
            CBall::INDETERMINATE
        );
        // a genuinely whole-line (infinite-radius) axis ⇒ whole plane
        assert_eq!(
            cb(rball(1, -2), Ball::INDETERMINATE).inv(53),
            CBall::INDETERMINATE
        );
    }

    #[test]
    fn inv_no_wash_out_regression() {
        // [1 ± 0.75] + 0i: the composed ‖z‖² ball is [1 ± 2.0625], whose lower bound dips below
        // zero — the real shortcut (via the real kernel's proven mag_lower) keeps it finite, and
        // the true image [4/7, 4] stays enclosed with its endpoint
        let z = cb(wide_around_one(), Ball::ZERO).inv(200);
        assert!(z.re().rad.is_finite());
        assert!(z.re().contains_point(&Repr::new(IBig::from(4), 0))); // true image's upper endpoint
        assert!(z.im().is_zero());

        // the kernel path proper (both axes wide, but neither reaching 0):
        // [1 ± 0.75] + [1 ± 0.75]i — true image of re(1/z) ⊇ [~0.56, 2]; the result must stay
        // finite and enclose 1/(1+i) = ½ − ½i
        let wide = Ball {
            mid: Repr::one(),
            rad: Radius::from_f64(0.75),
        };
        let w = cb(wide.clone(), wide).inv(200);
        assert!(w.re().rad.is_finite() && w.im().rad.is_finite());
        assert!(w.re().contains_point(&Repr::new(IBig::from(1), -1)));
        assert!(w.im().contains_point(&Repr::new(IBig::from(-1), -1)));
    }

    #[test]
    fn inv_small_norm_kernel_path() {
        // [2^-10 ± 2^-12] + [2^-10 ± 2^-12]i — both mids tiny, so the denominator factor
        // LB(‖mid‖²) is load-bearing: dropping it (dividing by dx²+dy² alone) shrinks the radius
        // by a factor ‖mid‖² = 2^-19, turning an unsound under-bound into ~2^-7.
        let w = CBall::from_parts(
            Ball {
                mid: Repr::new(IBig::from(1), -10),
                rad: Radius::from_pow2(-12),
            },
            Ball {
                mid: Repr::new(IBig::from(1), -10),
                rad: Radius::from_pow2(-12),
            },
        );
        let r = w.inv(200);
        // the true image contains 1/z at the corner (5·2^-12, 3·2^-12): re = 5·2^12/34 ≈ 602,
        // so the radius must exceed 602 − 512 = 90 (> 2^6). The mids' norm² is 2^-19: an
        // implementation that forgets the LB(‖mid‖²) denominator factor yields ~2^-7 instead.
        assert!(r.re().rad.cmp_pow2(6) != Ordering::Less);
        assert!(r.im().rad.cmp_pow2(6) != Ordering::Less);
        // full soundness smoke: inv(z)·z ∋ 1
        assert!(r.mul(&w, 400).contains(&icb(1, 0)));
    }

    #[test]
    fn div_axis_shortcuts() {
        // divisor exactly real: componentwise real division — (3+4i)/2 = 1.5 + 2i, exact
        let z = icb(3, 4).div(&icb(2, 0), 200);
        assert!(z.is_exact());
        assert!(z.re().contains_point(&Repr::new(IBig::from(3), -1)));
        assert!(z.im().contains_point(&Repr::new(IBig::from(2), 0)));
        // divisor exactly imaginary: (3+4i)/(2i) = 2 − 1.5i
        let w = icb(3, 4).div(&icb(0, 2), 200);
        assert!(w.re().contains_point(&Repr::new(IBig::from(2), 0)));
        assert!(w.im().contains_point(&Repr::new(IBig::from(-3), -1)));
        // general divisor: (3+4i)/(3−4i) = (3+4i)²/25 = −0.28 + 0.96i
        let g = icb(3, 4).div(&icb(3, -4), 200);
        assert!(g.re().is_negative());
        assert!(g.im().is_positive());
        assert!(g.mul(&icb(3, -4), 400).contains(&icb(3, 4)));
    }

    #[test]
    fn div_gates() {
        // divisor rectangle containing the origin ⇒ whole plane
        assert_eq!(
            icb(3, 4).div(&cball_rad(0, 0, 0, 0), 53),
            CBall::INDETERMINATE
        );
        // divisor = whole plane ⇒ whole plane
        assert_eq!(
            icb(3, 4).div(&CBall::INDETERMINATE, 53),
            CBall::INDETERMINATE
        );
        // divisor with an infinite non-real midpoint ⇒ whole plane
        assert!(
            icb(3, 4)
                .div(&cb(Ball::POSITIVE_INFINITY, rball(3, 0)), 53)
                .re()
                .radius()
                .is_infinite()
        );
        // divisor +∞ + 0i: componentwise real division ⇒ 0 + 0i
        assert!(
            icb(3, 4)
                .div(&cb(Ball::POSITIVE_INFINITY, Ball::ZERO), 53)
                .is_zero()
        );
        // divisor rectangle avoiding the origin (re straddles, im doesn't) stays finite
        let z = icb(3, 4).div(&cb(rball(0, 0), rball(5, 0)), 100);
        assert!(z.re().rad.is_finite() && z.im().rad.is_finite());
    }
}
