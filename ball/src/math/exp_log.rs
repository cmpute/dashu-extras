//! Exponential and logarithmic functions on [`Ball`](crate::Ball) and [`CBall`](crate::CBall).
//!
//! Radius propagation: `log` uses `1 / LB(|self|)`, `log1p` uses `1 / (1 + lo)` where `lo` is
//! the ball's lower endpoint. `exp`/`exp_m1` share the derivative `exp`, and the input-error
//! fold evaluates it at the *upper endpoint* and at the *result's own scale*:
//! `|e^{x+θ} − e^x| ≤ rad·e^{x+rad} = rad · e^{x.mid} · e^{rad}`, with `e^{x.mid}` bounded by
//! the result's own magnitude (`‖result‖` for `exp`; `‖result‖ + 1` for `exp_m1`, since
//! `e^{mid} = exp_m1(mid) + 1`) and `e^{rad}` by the pure-integer [`Radius::exp_upper`]. Sizing the
//! fold by `‖result‖` instead of `exp(|x|)` matters for large *negative* midpoints, where
//! `exp(|x|)` inflates the radius by `e^{2|x|}` (e.g. `exp(−1000 ± 2⁻⁵³)` gets a radius factor
//! of `e^{1000}` for a true value of `2⁻⁵³`-scale). The midpoint comes from
//! `Context::<mode::Zero>`, whose `exp`/`exp_m1` resolve infinite inputs internally; the `log`/
//! `log1p` domains are enforced at the ball level first.
//!
//! The complex functions compose through these real balls and the complex arithmetic —
//! `e^{x+iy} = e^x(cos y + i·sin y)`, `log z = (ln‖z‖, arg z)` — so radii and special values
//! propagate mechanically; the one hand-managed quantity is `log`'s modulus fold, whose
//! denominator is the *proven* rectangle minimum `√(dx² + dy²)` (the composed `‖z‖` ball can dip
//! to zero through its correlation-blind radius and would wash the real part out to the whole
//! line).

use crate::ball::{Ball, finish_mid};
use crate::cball::CBall;
use crate::math::consts::pi;
use crate::radius::Radius;
use dashu_base::Sign;
use dashu_float::{Context, Repr};

impl Ball {
    /// `exp(self)` at `prec` midpoint bits.
    ///
    /// Radius: `‖result‖ · exp_upper(rad) · rad + ε` — the input-error fold evaluated at the
    /// result's own scale (see the module docs; sound because the result ball encloses `e^{mid}`,
    /// so its magnitude bounds it). `exp(+∞)`/`exp(−∞)` are the point balls `+∞`/`0`; a whole-line
    /// ball yields [`Ball::INDETERMINATE`].
    pub fn exp(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        let (mid, eps) = finish_mid(Context::new(prec).exp(&self.mid, None), prec);
        // ‖result‖ includes the midpoint's own rounding ulp, so it bounds e^{mid} from above
        let result_mag = Radius::from_repr(&mid).add(&eps);
        let rad = result_mag
            .mul(&self.rad.exp_upper())
            .mul(&self.rad)
            .add(&eps);
        Ball { mid, rad }
    }

    /// `exp(self) − 1` at `prec` bits.
    ///
    /// Radius as [`Ball::exp`], with `e^{mid} = exp_m1(mid) + 1` bounded by `‖result‖ + 1`
    /// (the result magnitude alone would under-bound the derivative for negative midpoints).
    /// `exp_m1(+∞)`/`exp_m1(−∞)` → `+∞`/`−1`; `exp_m1(0)` is exactly `0`.
    pub fn exp_m1(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        let (mid, eps) = finish_mid(Context::new(prec).exp_m1(&self.mid, None), prec);
        let e_mid = Radius::from_repr(&mid).add(&Radius::ONE).add(&eps);
        let rad = e_mid.mul(&self.rad.exp_upper()).mul(&self.rad).add(&eps);
        Ball { mid, rad }
    }

    /// `log(self)` — the natural logarithm — at `prec` bits.
    ///
    /// A ball that is not entirely positive (meets `0` or is negative) yields
    /// [`Ball::INDETERMINATE`]. Radius: `self.rad / LB(|self|)` plus one ulp, where `LB` is the
    /// round-down magnitude bound [`Ball::mag_lower`]. `log(+∞)` is the point ball `+∞`.
    pub fn log(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() || !self.is_positive() {
            return Ball::INDETERMINATE;
        }
        if self.mid.is_infinite() {
            return Ball::POSITIVE_INFINITY; // log(+∞) = +∞
        }
        let (mid, eps) = finish_mid(Context::new(prec).ln(&self.mid, None), prec);
        let rad = self.rad.div(&self.mag_lower()).add(&eps);
        Ball { mid, rad }
    }

    /// `log(1 + self)` at `prec` bits.
    ///
    /// Domain: `self > −1` — a ball whose lower endpoint is `≤ −1` yields [`Ball::INDETERMINATE`].
    /// Radius: `self.rad / (1 + lo)` plus one ulp, where `lo` is the exact lower endpoint (the
    /// derivative `1/(1+x)` peaks there). `log1p(+∞)` is the point ball `+∞`.
    pub fn log1p(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        if self.mid.is_infinite() {
            return if self.mid.sign() == Sign::Positive {
                Ball::POSITIVE_INFINITY
            } else {
                Ball::INDETERMINATE
            };
        }
        let one_plus_lo = &Repr::one() + &self.lower_bound();
        if one_plus_lo.significand().is_zero() || one_plus_lo.sign() == Sign::Negative {
            return Ball::INDETERMINATE;
        }
        let (mid, eps) = finish_mid(Context::new(prec).ln_1p(&self.mid, None), prec);
        let denom_lb = Radius::from_repr_lower(&one_plus_lo);
        let rad = self.rad.div(&denom_lb).add(&eps);
        Ball { mid, rad }
    }

    /// `log_{base}(self)` at `prec` bits — the change-of-base `log(self) / log(base)`.
    pub fn log_base(&self, base: &Ball, prec: usize) -> Ball {
        self.log(prec).div(&base.log(prec), prec)
    }
}

impl CBall {
    /// The complex exponential `e^z = e^x(cos y + i·sin y)` at `prec` midpoint bits:
    /// the real [`Ball::exp`] carries `rad_x` through its result-scaled fold, the
    /// 1-Lipschitz real `sin_cos` carries `rad_y`, and the two tracked products compose the
    /// rectangle — so an exact `0 + 0i` maps to the exact `1 + 0i` with no gates at all.
    ///
    /// Infinite inputs inherit [`Ball::mul`]'s point-`±∞` rules: `e^{−∞+iy} = 0` (both axes
    /// exactly zero), `e^{+∞+iy}` has no limit — the rectangle collapses to infinite point
    /// components (`+∞ + 0i` yields the `{+∞, indeterminate}` hybrid, since `±∞·0` is
    /// indeterminate). An infinite *imaginary* part with a bounded real part merely spreads the
    /// angle over the full circle — the finite rectangle hull of the annulus `|w| = e^x`; only
    /// an unbounded real part (whole plane in, infinite modulus out) yields
    /// [`CBall::INDETERMINATE`].
    pub fn exp(&self, prec: usize) -> CBall {
        let ex = self.re.exp(prec);
        let (sy, cy) = self.im.sin_cos(prec);
        CBall {
            re: ex.mul(&cy, prec),
            im: ex.mul(&sy, prec),
        }
    }

    /// The principal logarithm `log z = (ln‖z‖, arg z)` at `prec` bits.
    ///
    /// The argument is [`CBall::arg`] — the real `atan2` kernel owns the branch table (exact
    /// axes, the `[0 ± π]` fallback when the rectangle crosses the negative real axis). The
    /// modulus needs two gates of its own: a rectangle touching the origin (or not finite) has
    /// an unbounded `ln‖z‖` → [`CBall::INDETERMINATE`]; and the fold's denominator is the
    /// *proven* modulus minimum `√(dx² + dy²)` in round-down [`Radius`] — the composed `‖z‖` ball
    /// can dip to zero through its correlation-blind radius (`x ∈ [1,1999], y = 1`), which
    /// would wash a bounded `ln` out to the whole line.
    ///
    /// Exact-axis shortcuts keep the zero-radius structure (and the cut values): `log(x > 0) =
    /// (ln x, 0)`, `log(x < 0) = (ln|x|, +π)` — the principal `+iπ` side — and `log(±iy) =
    /// (ln|y|, ±π/2)`. A real ball straddling the origin is `INDETERMINATE` (matches the real
    /// [`Ball::log`]; note the real function's `log(+∞) = +∞` point has no complex analogue
    /// here — an infinite midpoint is `INDETERMINATE`, since the argument is undefined).
    pub fn log(&self, prec: usize) -> CBall {
        if !self.is_finite() || self.contains_zero() {
            return CBall::INDETERMINATE;
        }
        if self.im.is_zero() {
            // exact real axis — the branch cut itself
            if self.re.is_positive() {
                return CBall::from_parts(self.re.log(prec), Ball::ZERO);
            }
            if self.re.is_negative() {
                return CBall::from_parts(self.re.neg().log(prec), pi(prec));
            }
            return CBall::INDETERMINATE; // straddles 0 (unreachable after contains_zero, defensive)
        }
        if self.re.is_zero() {
            // exact imaginary axis: `Ball::log` requires an entirely positive ball, so the
            // negative side negates first
            let l = if self.im.is_positive() {
                self.im.log(prec)
            } else {
                self.im.neg().log(prec)
            };
            let half_pi = pi(prec).mul_pow2(-1);
            return CBall::from_parts(
                l,
                if self.im.is_positive() {
                    half_pi
                } else {
                    half_pi.neg()
                },
            );
        }
        // generic: the midpoint kernel evaluates ln(hypot) once; the radius divides the norm
        // ball's radius by the proven rectangle minimum — every factor round-down
        let r = self.re.hypot(&self.im, prec);
        let (mid, eps) = finish_mid(Context::new(prec).ln(r.midpoint(), None), prec);
        let dx = self.re.mag_lower();
        let dy = self.im.mag_lower();
        let lb = dx.mul_down(&dx).add_down(&dy.mul_down(&dy)).sqrt_lower();
        let ln_r = Ball {
            mid,
            rad: r.radius().div(&lb).add(&eps),
        };
        CBall::from_parts(ln_r, self.im.atan2(&self.re, prec))
    }

    /// `e^{iπz}` at `prec` bits — `e^{−πy}(cos πx + i·sin πx)`, the
    /// unit-circle point of the phase `πz`. The π ball's own ulp radius enters through the
    /// tracked real product into [`Ball::exp`]'s result-scaled fold; an exact real `z` takes
    /// the `(cos πx, sin πx)` kernel pair directly (the quarter-integer exact cases come from
    /// the real ×π kernels).
    pub fn exp_pi_i(&self, prec: usize) -> CBall {
        let (s, c) = self.re.sin_cos_pi(prec);
        if self.im.is_zero() {
            return CBall::from_parts(c, s);
        }
        let e = pi(prec).mul(&self.im.neg(), prec).exp(prec);
        CBall::from_parts(e.mul(&c, prec), e.mul(&s, prec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_float::{Context, FBig, Repr, round::mode::Zero};
    use dashu_int::IBig;

    const REF_PREC: usize = 200;

    /// Exact integer ball `n`.
    fn iball(n: i64) -> Ball {
        Ball::from_int(IBig::from(n))
    }

    /// An `FBig` at `REF_PREC` bits, for high-precision reference values.
    fn ifbig(n: i64) -> FBig<Zero, 2> {
        FBig::from_repr(Repr::new(IBig::from(n), 0), Context::new(REF_PREC))
    }

    #[test]
    fn exp_encloses() {
        // exp(1) ≈ e at 53 bits encloses the 200-bit reference
        let e_ref = ifbig(1).exp();
        assert!(iball(1).exp(53).contains_point(e_ref.repr()));
        // exp(0) = 1 exact; exp(-∞) = 0
        assert!(iball(0).exp(200).is_exact());
        assert!(iball(0).exp(200).contains(&iball(1)));
        assert!(Ball::NEGATIVE_INFINITY.exp(200).is_zero());
        // radius shrinks as precision grows
        assert!(iball(1).exp(200).rad < iball(1).exp(50).rad);
    }

    #[test]
    fn exp_m1_cases() {
        assert!(iball(0).exp_m1(200).is_zero());
        // exp(1) − 1 ≈ 1.71828
        let e_m1 = ifbig(1).exp() - ifbig(1);
        assert!(iball(1).exp_m1(53).contains_point(e_m1.repr()));
    }

    #[test]
    fn log_encloses() {
        // log(1) = 0 exact
        assert!(iball(1).log(200).is_zero());
        // log(e) contains 1 (via the exp(1) ball, whose image log maps back to 1)
        assert!(iball(1).exp(100).log(100).contains(&iball(1)));
        // log(2) at 53 bits encloses the 200-bit reference
        let ln2 = ifbig(2).ln();
        assert!(iball(2).log(53).contains_point(ln2.repr()));
        // non-positive input → indeterminate
        assert!(iball(0).log(200).rad.is_infinite());
        assert!(iball(-1).log(200).rad.is_infinite());
    }

    #[test]
    fn log1p_cases() {
        // log1p(0) = 0 exact; log1p(1) = log(2)
        assert!(iball(0).log1p(200).is_zero());
        let ln2 = ifbig(2).ln();
        assert!(iball(1).log1p(53).contains_point(ln2.repr()));
        // x ≤ −1 → indeterminate
        assert!(iball(-1).log1p(200).rad.is_infinite());
        assert!(iball(-2).log1p(200).rad.is_infinite());
    }

    #[test]
    fn log_base_cases() {
        // log_2(8) = 3
        assert!(iball(8).log_base(&iball(2), 200).contains(&iball(3)));
        // log_10(100) = 2
        assert!(iball(100).log_base(&iball(10), 200).contains(&iball(2)));
    }

    #[test]
    fn compositions() {
        // exp(log(x)) ⊇ x for x > 0
        assert!(iball(2).exp(200).log(200).contains(&iball(2)));
        // √x² ⊇ x
        assert!(iball(2).sqrt(200).sqr(200).contains(&iball(2)));
    }

    #[test]
    fn exp_fold_scales_with_result_magnitude() {
        // Regression (‖result‖-scaled input-error fold, mirroring dashu-float 0.6.1): for a large
        // NEGATIVE midpoint the old `exp(|x|)·rad` factor inflated the radius by e^{2|x|}
        // (e^{1000}-scale for a true value of 2⁻⁵³-scale); the fold now tracks the result.
        let x = Ball::from_repr(Repr::new(IBig::from(-1000), 0)).add_error(Radius::from_pow2(-53));
        let r = x.exp(53);
        assert!(
            r.rad < Radius::ONE,
            "exp(−1000 ± 2⁻⁵³) radius must be O(e^−1000)"
        );
        // exp_m1(−50 ± 2⁻²⁰): the derivative e^{−50} is tiny; ‖result‖+1 keeps it sound while
        // staying far below the old e^{50}-scale factor
        let y = Ball::from_repr(Repr::new(IBig::from(-50), 0)).add_error(Radius::from_pow2(-20));
        let m1 = y.exp_m1(53);
        let true_m1: FBig<Zero, 2> = ifbig(-50).exp() - ifbig(1);
        assert!(m1.contains_point(true_m1.repr()));
        assert!(m1.rad < Radius::from_pow2(-15), "got rad = {:?}", m1.rad);
        // positive midpoints are unchanged in shape: still enclose, and exact inputs stay exact
        assert!(iball(1).exp(53).contains_point(ifbig(1).exp().repr()));
        assert!(iball(0).exp_m1(200).is_zero());
    }
}

#[cfg(test)]
mod cball_tests {
    use crate::Ball;
    use crate::cball::CBall;
    use crate::cball::fixtures::{cb, cball_rad, icb, rball};
    use crate::math::consts::pi;
    use crate::radius::Radius;
    use dashu_float::Repr;
    use dashu_int::IBig;

    const REF_PREC: usize = 200;

    /// The same value as a real ball (for reference evaluation through the real kernels).
    fn refball(n: i64) -> Ball {
        Ball::from_repr(Repr::new(IBig::from(n), 0))
    }

    #[test]
    fn exp_cases() {
        // e^0 = 1 exact
        assert_eq!(CBall::ZERO.exp(200), CBall::ONE);
        // e^{iπ} = −1
        let e_pi = cb(Ball::ZERO, pi(REF_PREC)).exp(53);
        assert!(e_pi.re().contains_point(&Repr::neg_one()));
        assert!(e_pi.im().contains_point(&Repr::zero()));
        // e^{2i} = cos 2 + i·sin 2 (not dyadic — enclose the 200-bit real-kernel values)
        let e_2i = icb(0, 2).exp(53);
        assert!(
            e_2i.re()
                .contains_point(&refball(2).cos(REF_PREC).into_midpoint())
        );
        assert!(
            e_2i.im()
                .contains_point(&refball(2).sin(REF_PREC).into_midpoint())
        );
        // radius shrinks with precision
        assert!(icb(1, 1).exp(200).re().rad < icb(1, 1).exp(50).re().rad);
    }

    #[test]
    fn exp_infinite_outcomes() {
        // e^{−∞+iy} = 0 exactly (real exp(−∞) = 0 point, tracked products)
        let z = cb(Ball::NEGATIVE_INFINITY, rball(1, -3)).exp(200);
        assert!(z.re().is_zero() && z.im().is_zero());
        // e^{+∞+0i}: the real part keeps the +∞ point; ±∞·0 is indeterminate on the imag axis
        let z = cb(Ball::POSITIVE_INFINITY, Ball::ZERO).exp(53);
        assert!(z.re().midpoint().is_infinite());
        assert!(z.im().rad.is_infinite());
        // an infinite imaginary part spreads the angle over the full circle: the rectangle
        // hull of the annulus {|w| = e^x} — finite (radius ≥ e), loose, and sound
        let z = cb(Ball::ONE, Ball::INDETERMINATE).exp(53);
        assert!(z.re().rad.is_finite() && z.im().rad.is_finite());
        assert!(
            z.re()
                .contains_point(&refball(1).exp(REF_PREC).into_midpoint())
        );
        assert!(
            z.im()
                .contains_point(&refball(1).exp(REF_PREC).neg().into_midpoint())
        );
        // an unbounded real part has an unbounded modulus: the whole plane
        assert_eq!(
            cb(Ball::INDETERMINATE, rball(1, -3)).exp(53),
            CBall::INDETERMINATE
        );
    }

    #[test]
    fn log_axis_table() {
        let p200 = pi(REF_PREC);
        // log(1) = 0, both axes exact
        assert_eq!(icb(1, 0).log(200), CBall::ZERO);
        // log(x) for positive real x stays exactly real
        assert_eq!(icb(2, 0).log(200).im(), &Ball::ZERO);
        // cut values: log(−1) = iπ, log(i) = iπ/2, log(−i) = −iπ/2 — the negative-imag gate
        // must negate before the real log (Ball::log requires an entirely positive modulus)
        assert!(icb(-1, 0).log(200).re().contains_point(&Repr::zero()));
        assert!(icb(-1, 0).log(200).im().contains(&p200));
        assert!(icb(0, 1).log(200).im().contains(&p200.mul_pow2(-1)));
        assert!(icb(0, -1).log(200).im().contains(&p200.mul_pow2(-1).neg()));
        // log(3+4i) = ln 5 + i·atan2(4, 3)
        let z = icb(3, 4).log(200);
        assert!(
            z.re()
                .contains_point(&refball(5).log(REF_PREC).into_midpoint())
        );
        assert!(
            z.im()
                .contains_point(&refball(4).atan2(&refball(3), REF_PREC).into_midpoint())
        );
    }

    #[test]
    fn log_gates() {
        // origin-touching / whole-line → indeterminate
        assert_eq!(cball_rad(0, 0, 0, 0).log(53), CBall::INDETERMINATE);
        assert_eq!(cb(rball(0, 0), rball(0, 0)).log(53), CBall::INDETERMINATE);
        assert_eq!(CBall::INDETERMINATE.log(53), CBall::INDETERMINATE);
        // a real ball straddling 0 → indeterminate (matches the real log's gate)
        assert_eq!(cb(rball(0, 0), Ball::ZERO).log(53), CBall::INDETERMINATE);
        // infinite midpoint → indeterminate (the argument is undefined; no real-log +∞ point)
        assert_eq!(
            cb(Ball::POSITIVE_INFINITY, rball(0, -3)).log(53),
            CBall::INDETERMINATE
        );
    }

    #[test]
    fn log_wide_rectangle_stays_finite() {
        // Regression (proven modulus lower bound): x ∈ [1, 1999], y = 1 — the composed ‖z‖ ball
        // dips below zero through its correlation-blind radius, which used to wash ln‖z‖ out to
        // the whole line; the proven √(dx² + dy²) keeps it finite and enclosing
        let wide = Ball {
            mid: Repr::new(IBig::from(1000), 0),
            rad: Radius::from_f64(999.0),
        };
        let z = cb(wide, Ball::ONE).log(200);
        assert!(z.re().rad.is_finite(), "log washed out: {:?}", z.re());
        // ln|z| ranges over [ln √2, ln √(1999² + 1)] ⊇ [ln √2, ln 1999]
        assert!(
            z.re()
                .contains_point(&refball(2).log(REF_PREC).mul_pow2(-1).into_midpoint())
        );
        assert!(
            z.re()
                .contains_point(&refball(1999).log(REF_PREC).into_midpoint())
        );
        // the argument's true range is (atan(1/1999), π/4]; the atan2 fold clamps at π, so on
        // this wide rectangle the arg ball is finite and enclosing without being tight
        assert!(z.im().rad.is_finite(), "arg washed out: {:?}", z.im());
        assert!(z.im().contains_point(&Repr::zero()));
        assert!(
            z.im()
                .contains_point(&refball(1).atan2(&refball(1), REF_PREC).into_midpoint())
        );
    }

    #[test]
    fn exp_pi_i_cases() {
        // e^{iπ·0} = 1, e^{iπ·1} = −1, e^{iπ/2} = i — exact/enclosing through the ×π kernels
        assert_eq!(CBall::ZERO.exp_pi_i(200), CBall::ONE);
        assert!(
            icb(1, 0)
                .exp_pi_i(200)
                .re()
                .contains_point(&Repr::neg_one())
        );
        assert!(icb(1, 0).exp_pi_i(200).im().contains_point(&Repr::zero()));
        let half = CBall::from_parts(Ball::from_repr(Repr::new(IBig::from(1), -1)), Ball::ZERO);
        let w = half.exp_pi_i(200);
        assert!(w.re().contains_point(&Repr::zero()));
        assert!(w.im().contains_point(&Repr::one()));
        // e^{iπ(1+i)} = e^{−π}·e^{iπ} = −e^{−π} (real, negative); the π ulp radius rides the
        // tracked product
        let w = icb(1, 1).exp_pi_i(53);
        let neg_e_pi = pi(REF_PREC).neg().exp(REF_PREC).neg();
        assert!(w.re().contains_point(&neg_e_pi.into_midpoint()));
        assert!(w.im().contains_point(&Repr::zero()));
    }
}
