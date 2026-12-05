//! Trigonometric functions on [`Ball`](crate::Ball).
//!
//! Radius propagation: narrow balls take the Lipschitz baseline — `sin`/`cos` are
//! 1-Lipschitz (`|sin'| = |cos| ≤ 1`), so the radius is the input radius (plus one ulp); `tan` is
//! `sin/cos` (poles ⇒ indeterminate via the division); `asin`/`acos`/`atan2` are composed from the
//! verified ball ops (and π via [`pi_ball`]). Two refinements over that baseline:
//!
//! * **`atan`'s radius is the derivative bound** `rad/(1 + LB(|x|)²)` — `1/(1+x²)` is decreasing
//!   in `|x|`, so for large arguments this is dramatically tighter than the 1-Lipschitz `rad` —
//!   clamped at the full atan width `π`; a ball meeting `0` takes the tighter of that hull
//!   `[0 ± atan(|x|)]` (via the series-tight [`Radius::atan`]) and the Lipschitz radius.
//! * **Wide balls get the interval reduction**: a ball of radius
//!   `≥ 1/4` (but narrower than a full period) is shifted into `[0, 4π)` — by `2πk`,
//!   `k = ⌊lo/2π⌋` (×1 family, at a magnitude-scaled guard precision) or by the *exact integer*
//!   `2k`, `k = ⌊lo/2⌋` (×π family) — and the result is the hull of the endpoint images plus the
//!   `±1` attained at any quadrant crossing the interval may contain (sin/cos are monotone
//!   between crossings, so those candidates cover the image exactly). Near an extremum this is
//!   far tighter than `mid ± rad`: e.g. `sin([3 ± 1/4])` resolves to radius ≈ `2⁻⁵` instead of
//!   `1/4`, and `sin_pi(2^100 + 1/2 ± 1/4)` to `≈ 2⁻³` instead of `π/4`.
//!
//! The ×π family computes its midpoint through `dashu-float` 0.6.1's ×π family — whose exact
//! integer mod-1 reduction resolves the quadrant cases (e.g. `sin_pi(1) = 0`,
//! `sin_pi(1/2) = ±1`) with a *zero radius* (the exact-path goal for `sin_pi`).
//! Midpoints otherwise come from `Context::<mode::Zero>`; the fuzz harness cross-checks every
//! function against an independent high-precision oracle.

use crate::ball::{Ball, finish_mid, radius_to_repr, ulp_radius};
use crate::cball::CBall;
use crate::cmp::floor_repr;
use crate::math::consts::pi;
use crate::radius::Radius;
use dashu_base::Sign;
use dashu_float::round::mode::Zero;
use dashu_float::{Context, FBig, FpError, Repr};
use dashu_int::IBig;
use std::cmp::Ordering;

/// Radius above which `sin`/`cos` switch from the 1-Lipschitz radius to the interval reduction.
/// Below `1/4` the Lipschitz bound loses at most a few percent; above it the reduction recovers
/// the genuinely narrower image near the extrema.
fn wide_min_rad() -> Radius {
    Radius::from_pow2(-2)
}

/// Bit length of a finite `Repr` magnitude (`exponent + digits`); `0` for zero.
fn mid_bit_length(v: &Repr<2>) -> usize {
    if v.significand().is_zero() {
        0
    } else {
        (v.exponent() + v.digits() as isize).max(0) as usize
    }
}

impl Ball {
    /// The full sin/cos range `[-1, 1]` as `mid = 0, rad = 1`.
    fn minus_one_to_one() -> Ball {
        Ball::from_parts(Repr::zero(), Radius::ONE)
    }

    /// `sin(self)` at `prec` bits.
    ///
    /// Narrow balls (radius `< 1/4`): radius `self.rad + ε` (sin is 1-Lipschitz). A ball of
    /// radius ≥ π (a full period wide), or any infinite input, yields the full range `[-1, 1]`;
    /// in between, the interval reduction returns the tight image over the ball.
    pub fn sin(&self, prec: usize) -> Ball {
        self.sin_cos_impl(prec).0
    }

    /// `cos(self)` at `prec` bits; same method and radius rule as [`Ball::sin`].
    pub fn cos(&self, prec: usize) -> Ball {
        self.sin_cos_impl(prec).1
    }

    /// `(sin(self), cos(self))` at `prec` bits; shares the special cases
    /// and the wide-ball interval reduction with [`Ball::sin`]/[`Ball::cos`].
    pub fn sin_cos(&self, prec: usize) -> (Ball, Ball) {
        self.sin_cos_impl(prec)
    }

    /// The shared `sin`/`cos` body: special cases, then wide (interval reduction) or narrow
    /// (1-Lipschitz radius) evaluation.
    fn sin_cos_impl(&self, prec: usize) -> (Ball, Ball) {
        if self.rad.is_infinite()
            || self.mid.is_infinite()
            || self.rad.cmp(&Radius::const_pi()) != Ordering::Less
        {
            return (Self::minus_one_to_one(), Self::minus_one_to_one());
        }
        if self.rad.cmp(&wide_min_rad()) != Ordering::Less {
            return self.sin_cos_wide(prec);
        }
        // one shared kernel call — a single argument reduction and Ziv loop for both axes
        let (sr, cr) = Context::new(prec).sin_cos(&self.mid, None);
        let (sm, se) = finish_mid(sr, prec);
        let (cm, ce) = finish_mid(cr, prec);
        (
            Ball {
                mid: sm,
                rad: self.rad.add(&se),
            },
            Ball {
                mid: cm,
                rad: self.rad.add(&ce),
            },
        )
    }

    /// The wide-ball interval reduction behind [`Ball::sin`]/[`Ball::cos`], in rigorous ball
    /// arithmetic: shift the ball down by `2πk`
    /// (`k = ⌊lo/2π⌋`, computed at a guard precision scaled by the midpoint's magnitude — the π
    /// ball's own error shows up as `|k|` ulps of shift) into `[0, 4π)`, then take the hull of
    /// the endpoint images and of the `±1` attained at any quadrant crossing the interval may
    /// contain. Soundness needs only containment, so overlapping the hull of the reduced interval
    /// is the correct (conservative) crossing test.
    fn sin_cos_wide(&self, prec: usize) -> (Ball, Ball) {
        let full = (Self::minus_one_to_one(), Self::minus_one_to_one());
        // the shift needs π at guard ≈ prec + bits(|mid|); astronomically large midpoints cannot
        // pay for it — the full range is the sound exit
        let mb = mid_bit_length(&self.mid);
        if mb > 4 * prec.max(16384) {
            return full;
        }
        let guard = prec + mb + 32;
        let two_pi = pi(guard).mul_pow2(1);
        // k = ⌊lo/2π⌋; if the quotient ball reaches into the next integer, the reduction
        // precision is exhausted — fall back to the full range
        let t = Ball::from_repr(self.lo_repr()).div(&two_pi, guard);
        let k = floor_repr(&t.lower_bound());
        if t.upper_bound().cmp(&Repr::new(IBig::from(1) + &k, 0)) != Ordering::Less {
            return full;
        }
        let shift = two_pi.mul_int(&k, guard);
        let a = Ball::from_repr(self.lo_repr()).sub(&shift, guard);
        let b = Ball::from_repr(self.hi_repr()).sub(&shift, guard);
        // endpoint images — a and b carry only the reduction noise (≪ 1/4), so the narrow path
        // applies to them (and the Context sees reduced, small arguments)
        let (sa, ca) = a.sin_cos(prec);
        let (sb, cb) = b.sin_cos(prec);
        let mut s = sa.union(&sb);
        let mut c = ca.union(&cb);
        // quadrant crossings within [a, b] ⊂ [0, 4π): maxima of sin at π/2 + 2πj, minima at
        // 3π/2 + 2πj, extrema of cos at jπ with value (−1)^j
        let half_pi = two_pi.mul_pow2(-2);
        let pi = two_pi.mul_pow2(-1);
        let reaches = |pt: &Ball| {
            pt.lower_bound().cmp(&b.upper_bound()) != Ordering::Greater
                && pt.upper_bound().cmp(&a.lower_bound()) != Ordering::Less
        };
        for j in 0..=1u32 {
            let max_pt = if j == 0 {
                half_pi.clone()
            } else {
                half_pi.add(&two_pi, guard)
            };
            if reaches(&max_pt) {
                s = s.union(&Ball::ONE);
            }
            let min_pt = max_pt.add(&pi, guard);
            if reaches(&min_pt) {
                s = s.union(&Ball::NEG_ONE);
            }
        }
        for (pt, v) in [
            (Ball::ZERO, Ball::ONE),
            (pi.clone(), Ball::NEG_ONE),
            (two_pi.clone(), Ball::ONE),
            (pi.add(&two_pi, guard), Ball::NEG_ONE),
        ] {
            if reaches(&pt) {
                c = c.union(&v);
            }
        }
        // the image hull never leaves [-1, 1]; trim the rounding noise at the edges
        let unit = Self::minus_one_to_one();
        (
            s.intersection(&unit).unwrap_or_else(|| unit.clone()),
            c.intersection(&unit).unwrap_or_else(|| unit.clone()),
        )
    }

    /// `tan(self)` at `prec` bits — the [`Context::tan`] kernel (one
    /// correctly-rounded midpoint where the `sin/cos` composition spent three). A ball meeting a
    /// pole (`π/2 + kπ`) yields [`Ball::INDETERMINATE`].
    pub fn tan(&self, prec: usize) -> Ball {
        self.tan_impl(|ctx, mid| ctx.tan(mid, None), Radius::ONE, prec)
    }

    /// `tan(π·self)` at `prec` bits — the [`Context::tan_unit`] kernel
    /// (the ×u family at `u = 2`, whose exact integer reduction makes the cost independent of
    /// `|x|`). A ball meeting an odd half-integer (`±1/2, ±3/2, …`) yields
    /// [`Ball::INDETERMINATE`].
    pub fn tan_pi(&self, prec: usize) -> Ball {
        self.tan_impl(
            |ctx, mid| ctx.tan_unit(mid, 2, None),
            Radius::const_pi(),
            prec,
        )
    }

    /// Shared `tan` body: the kernel midpoint plus the derivative radius `lip·rad / cos²`,
    /// where `cos_lb = 1/√(1 + (|tan| + ε)²) − lip·rad` is a *proven* lower bound of `|cos|`
    /// over the ball — `|cos(lip·x)| ≥ |cos(lip·m)| − lip·|x − m|` (reverse triangle inequality;
    /// `lip` is the argument's frequency: 1 for `tan`, π for `tan_pi`) and
    /// `|cos| = 1/√(1 + tan²)` with `|tan| ≤ |mid| + ε`. The bound carries no rounding noise of
    /// its own, so — unlike the old `sin/cos` composition — no near-pole precision escalation is
    /// needed: the pole is outside the ball iff `cos_lb > 0`, at any precision (`tan(π/2 +
    /// 2⁻⁷⁰⁰)` resolves at `prec = 200` in one shot; the true tan spans `±2^698`).
    fn tan_impl(
        &self,
        kern: impl Fn(&Context<Zero>, &Repr<2>) -> dashu_float::FpResult<FBig<Zero, 2>>,
        lip: Radius,
        prec: usize,
    ) -> Ball {
        if self.rad.is_infinite() || self.mid.is_infinite() {
            return Ball::INDETERMINATE; // tan of the whole line / at ±∞ is unbounded
        }
        let raw = kern(&Context::new(prec), &self.mid);
        if matches!(raw, Err(FpError::Indeterminate)) {
            // the kernel's exact-eighth table: the midpoint sits exactly on a pole, so the
            // tangent is unbounded on any ball around it
            return Ball::INDETERMINATE;
        }
        let (mid, eps) = finish_mid(raw, prec);
        let mag_t = Radius::from_repr(&mid).add(&eps);
        let cos_lb = Radius::ONE
            .add(&mag_t.mul(&mag_t))
            .rsqrt_lower()
            .sub_down(&self.rad.mul(&lip));
        if cos_lb.is_zero() {
            return Ball::INDETERMINATE; // cos vanishes somewhere on the ball
        }
        let rad = self
            .rad
            .mul(&lip)
            .mul(&cos_lb.mul_down(&cos_lb).inv())
            .add(&eps);
        Ball { mid, rad }
    }

    /// `atan(self)` at `prec` bits.
    ///
    /// Radius: the derivative `1/(1+x²)` is decreasing in `|x|`, so
    /// over a ball clear of zero the variation is at most `rad/(1 + LB(|x|)²)` — dramatically
    /// tighter than the 1-Lipschitz `rad` for large `|x|` (`atan([1000 ± 1/8])` has radius
    /// `≈ 2⁻²³`) — clamped at the full atan width π. A ball meeting `0`, where that bound
    /// degenerates, takes the tighter of the symmetric hull `[0 ± atan(|x|)]` of the monotone
    /// image (via the series-tight [`Radius::atan`]) and the 1-Lipschitz radius. `atan(±∞) = ±π/2`;
    /// `atan([−∞, +∞]) = [−π/2, π/2]`.
    pub fn atan(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() {
            return Ball::from_parts(Repr::zero(), Radius::const_pi().mul_pow2(-1)); // [0 ± π/2]
        }
        if self.mid.is_infinite() {
            let half_pi = pi(prec).mul_pow2(-1); // [π/2 ± ε]
            return if self.mid.sign() == Sign::Positive {
                half_pi
            } else {
                half_pi.neg()
            };
        }
        let (mid, eps) = finish_mid(Context::new(prec).atan(&self.mid, None), prec);
        let lb = self.mag_lower();
        if lb.is_zero() {
            // ball meets 0 (the derivative bound degenerates): two sound shapes — the image
            // hull `[0 ± atan(|x|)]` *centered at 0* (`|atan(u)| ≤ atan(|u|)`), or the
            // 1-Lipschitz `[atan(mid) ± rad]` around the computed midpoint. They have different
            // centers, so keep the pair with the smaller radius, not just the radius.
            let lipschitz = self.rad.add(&eps);
            let hull = self.mag().atan().add(&eps);
            if hull.cmp(&lipschitz) == Ordering::Less {
                return Ball::from_parts(Repr::zero(), hull);
            }
            return Ball {
                mid,
                rad: lipschitz,
            };
        }
        // denominator factors rounded down so the quotient rounds up; clamped at the full
        // atan width π
        let denom = lb.mul_down(&lb).add_down(&Radius::ONE);
        let rad = Radius::min(self.rad.div(&denom), Radius::const_pi()).add(&eps);
        Ball { mid, rad }
    }

    /// `asin(self)` at `prec` bits — the [`Context::asin`] kernel (which
    /// resolves `±0` and the `±1` endpoints itself, with its own Ziv loop) plus the derivative
    /// radius: `asin' = 1/√(1−x²)` is increasing in `|x|`, so the supremum sits at the
    /// endpoint nearer `±1`, with the gap `1 − |x|` computed in exact dyadic arithmetic
    /// (Sterbenz — a `Radius` would round `1 − 2⁻⁵⁰⁰⁰` onto 1 and wash the ball out), clamped at
    /// the full width π. A ball whose closure reaches `|x| ≥ 1` — the vertical-tangent
    /// endpoint — yields [`Ball::INDETERMINATE`] (parity with the composed form's radicand
    /// gate).
    pub fn asin(&self, prec: usize) -> Ball {
        if self.is_zero() {
            return Ball::ZERO;
        }
        if self.is_exact() {
            if self.mid.cmp(&Repr::one()) == Ordering::Equal {
                return pi(prec).mul_pow2(-1); // π/2 — an actual π ball, tighter than the kernel
            }
            if self.mid.cmp(&Repr::neg_one()) == Ordering::Equal {
                return pi(prec).mul_pow2(-1).neg(); // −π/2
            }
        }
        // exact-endpoint gate (a `Radius` magnitude rounds 1 − 2⁻⁵⁰⁰⁰ up onto 1 — the closure
        // test must be exact): the |x| = 1 endpoint inside the ball ⇒ unbounded derivative
        if self.hi_repr().cmp(&Repr::one()) != Ordering::Less
            || self.lo_repr().cmp(&Repr::neg_one()) != Ordering::Greater
        {
            return Ball::INDETERMINATE;
        }
        let (mid, eps) = finish_mid(Context::new(prec).asin(&self.mid, None), prec);
        // sup of asin' = 1/√(1−x²) sits at the endpoint nearer ±1; the gap 1 − |near| is exact
        // dyadic arithmetic (Sterbenz), so depths far below the `Radius` granularity stay finite
        let near = self.near_endpoint();
        let denom = Radius::from_repr_lower(&(&Repr::one() - &near))
            .mul_down(&Radius::from_repr(&(&Repr::one() + &near)))
            .sqrt_lower();
        let rad = Radius::min(self.rad.div(&denom), Radius::const_pi()).add(&eps);
        Ball { mid, rad }
    }

    /// The endpoint of the ball with the larger absolute value, as an exact dyadic `Repr`
    /// (shared by the `asin`/`acos`/`atanh` derivative folds). Both endpoints are finite —
    /// callers gate the domain closure first.
    fn near_endpoint(&self) -> Repr<2> {
        if self.mid.sign() == Sign::Positive {
            self.hi_repr()
        } else {
            &Repr::zero() - &self.lo_repr()
        }
    }

    /// `acos(self)` at `prec` bits — the [`Context::acos`] kernel plus the
    /// derivative radius (identical fold to [`Ball::asin`]: `|acos'| = 1/√(1−x²)`, supremum at
    /// the nearer endpoint with the exact Sterbenz gap), clamped at π. Same domain verdicts: the exact points `acos(0) = π/2`, `acos(±1)` are special-cased
    /// (tighter π balls than the kernel's rounded midpoints), a ball reaching `|x| ≥ 1` yields
    /// [`Ball::INDETERMINATE`].
    pub fn acos(&self, prec: usize) -> Ball {
        if self.is_zero() {
            return pi(prec).mul_pow2(-1); // acos(0) = π/2
        }
        if self.is_exact() {
            if self.mid.cmp(&Repr::one()) == Ordering::Equal {
                return Ball::ZERO; // acos(1) = 0
            }
            if self.mid.cmp(&Repr::neg_one()) == Ordering::Equal {
                return pi(prec); // acos(-1) = π
            }
        }
        if self.hi_repr().cmp(&Repr::one()) != Ordering::Less
            || self.lo_repr().cmp(&Repr::neg_one()) != Ordering::Greater
        {
            return Ball::INDETERMINATE;
        }
        let (mid, eps) = finish_mid(Context::new(prec).acos(&self.mid, None), prec);
        let near = self.near_endpoint();
        let denom = Radius::from_repr_lower(&(&Repr::one() - &near))
            .mul_down(&Radius::from_repr(&(&Repr::one() + &near)))
            .sqrt_lower();
        let rad = Radius::min(self.rad.div(&denom), Radius::const_pi()).add(&eps);
        Ball { mid, rad }
    }

    /// `atan2(self = y, x)` at `prec` bits — the argument of `(x, y)`,
    /// in `(−π, π]`, via the [`Context::atan2`] kernel (which owns the quadrant reduction,
    /// the `±∞`/zero-midpoint IEEE table, and the `x < 0` π adjustment — one rounding where
    /// the composed `div → atan` spent two plus a quadrant dispatch).
    ///
    /// Radius: the gradient fold — `|∂θ/∂x| = |y|/D`, `|∂θ/∂y| = |x|/D` with `D = x²+y²` —
    /// supremized over the rectangle (`mag`/`mag_lower`) with the *exact rectangle minimum*
    /// `dx² + dy²` (round-down `Radius`) as the denominator, clamped at π (a convex rectangle
    /// avoiding the origin spans less than π of angle). Whole-line axes, an origin-containing
    /// rectangle, and a crossing of the branch cut `{x < 0, y = 0}` (where θ wraps ±π) return
    /// the full range `[0 ± π]`; the exact-zero axis tables stay ahead of the kernel for their
    /// exact π constants.
    pub fn atan2(&self, x: &Ball, prec: usize) -> Ball {
        let y = self;
        let full_range = || Ball::from_parts(Repr::zero(), Radius::const_pi());
        // y exactly 0: atan2(0, x) ∈ {0, π, [0, π]}
        if y.is_zero() {
            if x.is_zero() || x.is_positive() {
                return Ball::ZERO; // atan2(0, +0/+x) = 0
            }
            if x.is_negative() {
                return pi(prec); // atan2(0, −x) = π
            }
            // x straddles 0 ⇒ argument is 0 or π ⇒ [0, π] = [π/2 ± π/2]
            return Ball::from_parts(
                pi(prec).mul_pow2(-1).into_midpoint(),
                Radius::const_pi().mul_pow2(-1),
            );
        }
        // x exactly 0: atan2(y, 0) ∈ {±π/2, [−π/2, π/2]}
        if x.is_zero() {
            if y.is_positive() {
                return pi(prec).mul_pow2(-1); // π/2
            }
            if y.is_negative() {
                return pi(prec).mul_pow2(-1).neg(); // −π/2
            }
            return Ball::from_parts(Repr::zero(), Radius::const_pi().mul_pow2(-1)); // [−π/2, π/2]
        }
        // unbounded rectangle, the origin inside it, or the branch cut crossed: no finite
        // gradient fold — the image is (contained in) the full circle
        if y.rad.is_infinite() || x.rad.is_infinite() {
            return full_range();
        }
        if x.mag_lower().is_zero() && y.mag_lower().is_zero() {
            return full_range();
        }
        if x.is_negative() && y.contains_zero() {
            return full_range();
        }
        let (mid, eps) = finish_mid(Context::new(prec).atan2(&y.mid, &x.mid, None), prec);
        // The kernel's zero/∞ table returns multiples of π *tagged Exact* (its π/2 at the work
        // precision re-rounds onto itself) — but π is never exact, so the midpoint's own
        // rounding error is charged unconditionally (identical to `eps` on the general path).
        let eps = if !mid.significand().is_zero() {
            ulp_radius(&mid, prec)
        } else {
            eps
        };
        let dx = x.mag_lower();
        let dy = y.mag_lower();
        let lb_d = dx.mul_down(&dx).add_down(&dy.mul_down(&dy));
        // cross-paired: |∂θ/∂x| = |y|/D scales x's radius, |∂θ/∂y| = |x|/D scales y's
        let rad = Radius::min(
            y.mag().mul(&x.rad).add(&x.mag().mul(&y.rad)).div(&lb_d),
            Radius::const_pi(),
        )
        .add(&eps);
        Ball { mid, rad }
    }
    /// `sin(π·self)` at `prec` bits.
    ///
    /// The midpoint goes through `Context::sin_pi` — `dashu-float` 0.6.1's ×π family (the ×u
    /// family at `u = 2`), which reduces the argument *exactly* mod 1 in integer arithmetic and
    /// resolves the quadrant cases (`x ∈ ½ℤ`, incl. every integer) to exact values before any
    /// series work, at a cost independent of `|x|` (`sin_pi(2^1000)` needs no extra guard bits).
    /// Radius: `π·rad + ε` (`|d/dx sin πx| = π·|cos πx| ≤ π`) for narrow balls; a ball spanning a
    /// full period (radius ≥ 1) yields the full range `[-1, 1]`; in between, the interval
    /// reduction returns the tight image (exact integer shift — see [`Ball::sin_cos_pi_wide`]).
    pub fn sin_pi(&self, prec: usize) -> Ball {
        self.sin_cos_pi_impl(prec).0
    }

    /// `cos(π·self)` at `prec` bits; same method and radius rule as
    /// [`Ball::sin_pi`].
    pub fn cos_pi(&self, prec: usize) -> Ball {
        self.sin_cos_pi_impl(prec).1
    }

    /// `(sin(π·self), cos(π·self))` at `prec` bits — one shared exact
    /// reduction; same radius rule as [`Ball::sin_pi`].
    pub fn sin_cos_pi(&self, prec: usize) -> (Ball, Ball) {
        self.sin_cos_pi_impl(prec)
    }

    /// The shared ×π body: special cases, then wide (interval reduction) or narrow
    /// (`π·rad` Lipschitz radius) evaluation.
    fn sin_cos_pi_impl(&self, prec: usize) -> (Ball, Ball) {
        if self.rad.is_infinite()
            || self.mid.is_infinite()
            || self.rad.cmp(&Radius::ONE) != Ordering::Less
        {
            return (Self::minus_one_to_one(), Self::minus_one_to_one());
        }
        if self.rad.cmp(&wide_min_rad()) != Ordering::Less {
            return self.sin_cos_pi_wide(prec);
        }
        let (s, c) = Context::new(prec).sin_cos_pi(&self.mid, None);
        let (sm, se) = finish_mid(s, prec);
        let (cm, ce) = finish_mid(c, prec);
        (
            Ball {
                mid: sm,
                rad: self.rad.mul(&Radius::const_pi()).add(&se),
            },
            Ball {
                mid: cm,
                rad: self.rad.mul(&Radius::const_pi()).add(&ce),
            },
        )
    }

    /// The wide-ball reduction behind the ×π family: the shift is by the *exact integer* `2k`
    /// with `k = ⌊lo/2⌋` — pure dyadic arithmetic, no π ball, no magnitude bail-out
    /// (`sin_pi(2^100 + 1/2 ± 1/4)` reduces as cheaply as `sin_pi(3.5)`) — into `[0, 4)`, then
    /// the same endpoint-plus-crossing hull as [`Ball::sin_cos_wide`] with sin's crossings at
    /// `1/2 + 2j` / `3/2 + 2j` and cos's at the integers `j = 0..4` (value `(−1)^j`). The
    /// crossings are exact dyadic points, so the containment tests need no radius slack.
    fn sin_cos_pi_wide(&self, prec: usize) -> (Ball, Ball) {
        let lo = self.lo_repr();
        let hi = self.hi_repr();
        // k = ⌊lo/2⌋, exact (halving a dyadic is exact; `floor_repr` rounds toward −∞)
        let k = floor_repr(&Repr::new(lo.significand().clone(), lo.exponent() - 1));
        let shift = Ball::from_int(IBig::from(2) * &k);
        let a = Ball::from_repr(lo).sub(&shift, prec);
        let b = Ball::from_repr(hi).sub(&shift, prec);
        // endpoint images (exact shift, so a and b carry at most one rounding ulp each)
        let (sa, ca) = a.sin_cos_pi(prec);
        let (sb, cb) = b.sin_cos_pi(prec);
        let mut s = sa.union(&sb);
        let mut c = ca.union(&cb);
        // crossings: maxima of sin(πx) at 1/2 + 2j, minima at 3/2 + 2j (j ∈ {0, 1} covers
        // [0, 4)); extrema of cos(πx) at the integers 0..4 with value (−1)^j
        let reaches = |pt: &Repr<2>| {
            pt.cmp(&b.upper_bound()) != Ordering::Greater
                && pt.cmp(&a.lower_bound()) != Ordering::Less
        };
        for j in 0..=1u32 {
            let max_pt = Repr::new(IBig::from(1 + 4 * j), -1); // 1/2 + 2j
            if reaches(&max_pt) {
                s = s.union(&Ball::ONE);
            }
            let min_pt = Repr::new(IBig::from(3 + 4 * j), -1); // 3/2 + 2j
            if reaches(&min_pt) {
                s = s.union(&Ball::NEG_ONE);
            }
        }
        for j in 0..=3u32 {
            if reaches(&Repr::new(IBig::from(j), 0)) {
                let v = if j % 2 == 0 { Ball::ONE } else { Ball::NEG_ONE };
                c = c.union(&v);
            }
        }
        let unit = Self::minus_one_to_one();
        (
            s.intersection(&unit).unwrap_or_else(|| unit.clone()),
            c.intersection(&unit).unwrap_or_else(|| unit.clone()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_float::{Context, FBig, Repr, round::mode::Zero};
    use dashu_int::IBig;

    const REF_PREC: usize = 200;

    fn iball(n: i64) -> Ball {
        Ball::from_int(IBig::from(n))
    }

    /// `[mid ± 2^e]`.
    fn ball_rad(mid: i64, e: isize) -> Ball {
        Ball {
            mid: Repr::new(IBig::from(mid), 0),
            rad: Radius::from_pow2(e),
        }
    }

    fn ifbig(n: i64) -> FBig<Zero, 2> {
        FBig::from_repr(Repr::new(IBig::from(n), 0), Context::new(REF_PREC))
    }

    /// `π` reference via `4·atan(1)` at REF_PREC bits.
    fn pi_ref() -> FBig<Zero, 2> {
        ifbig(1).atan() * &ifbig(4)
    }

    #[test]
    fn sin_cos_exact_and_enclosure() {
        // sin(0) = 0, cos(0) = 1 exact
        assert!(iball(0).sin(200).is_zero());
        let c0 = iball(0).cos(200);
        assert!(c0.is_exact() && c0.contains(&iball(1)));
        // tan(0) = 0
        assert!(iball(0).tan(200).contains(&iball(0)));
        // sin(1)/cos(1) at 53 bits enclose the 200-bit reference
        assert!(iball(1).sin(53).contains_point(ifbig(1).sin().repr()));
        assert!(iball(1).cos(53).contains_point(ifbig(1).cos().repr()));
        // radius shrinks as precision grows
        assert!(iball(1).sin(200).rad < iball(1).sin(50).rad);
    }

    #[test]
    fn sin_wide_and_infinite_is_full_range() {
        // radius ≥ π (a full period) ⇒ the image [-1, 1], midpoint 0
        let w = ball_rad(0, 2).sin(53); // [0 ± 4], rad = 4 ≥ π
        assert!(w.midpoint().significand().is_zero());
        assert!(w.contains_point(&Repr::new(IBig::from(-1), 0)));
        assert!(w.contains_point(&Repr::new(IBig::from(1), 0)));
        // sin(±∞) and sin([-∞,+∞]) = [-1, 1] (not indeterminate)
        assert!(
            Ball::POSITIVE_INFINITY
                .sin(53)
                .contains_point(&Repr::new(IBig::from(1), 0))
        );
        assert!(
            Ball::INDETERMINATE
                .sin(53)
                .contains_point(&Repr::new(IBig::from(-1), 0))
        );
    }

    #[test]
    fn atan_acos_asin_enclosure() {
        // atan(0) = 0; atan(1) ≈ π/4 encloses the reference
        assert!(iball(0).atan(200).is_zero());
        assert!(iball(1).atan(53).contains_point(ifbig(1).atan().repr()));
        // asin(0) = 0; asin(1) = π/2 encloses a π/2 reference (2·atan(1))
        assert!(iball(0).asin(200).is_zero());
        let half_pi = ifbig(1).atan() * &ifbig(2);
        assert!(iball(1).asin(53).contains_point(half_pi.repr()));
        // acos(0) = π/2; acos(1) = 0; acos(-1) = π
        assert!(iball(0).acos(53).contains_point(half_pi.repr()));
        assert!(iball(1).acos(200).contains(&iball(0)));
        assert!(iball(-1).acos(53).contains_point(pi_ref().repr()));
        // out-of-domain: asin/acos of |x| > 1 ⇒ indeterminate
        assert!(iball(2).asin(200).rad.is_infinite());
        assert!(iball(-2).acos(200).rad.is_infinite());
    }

    #[test]
    fn sin_pi_cos_pi_basic() {
        // the exact-reduction path: quadrant cases come back
        // as *exact* balls (zero radius), not `[0 ± ε]` enclosures
        assert!(iball(0).sin_pi(200).is_zero());
        assert!(iball(0).cos_pi(200).is_exact() && iball(0).cos_pi(200).contains(&iball(1)));
        // sin_pi(1/2) = 1, sin_pi(1) = 0, cos_pi(1/2) = 0, cos_pi(1) = -1 — all exact
        let half = Ball::from_f64(0.5);
        assert!(half.sin_pi(100).is_exact() && half.sin_pi(100).contains(&iball(1)));
        assert!(half.cos_pi(100).is_zero());
        assert!(iball(1).sin_pi(100).is_zero());
        assert!(iball(1).cos_pi(100).is_exact() && iball(1).cos_pi(100).contains(&iball(-1)));
        // a non-exact case still encloses, and the radius is the π·rad Lipschitz bound
        let x = Ball::from_f64(0.25).add_error(Radius::from_pow2(-20));
        let x04: FBig<Zero, 2> =
            FBig::from_repr(Repr::new(IBig::from(1), -2), Context::new(REF_PREC));
        assert!(x.sin_pi(100).contains_point(x04.sin_pi().repr()));
    }

    #[test]
    fn sin_pi_reduction_is_magnitude_independent() {
        // sin(π·2^1000) = 0 exactly (2^1000 ∈ ℤ), resolved by the exact mod-1 reduction — no
        // magnitude-scaled guard bits, unlike the old (π·x).sin() composition
        let big = Ball::from_repr(Repr::new(IBig::from(1), 1000));
        assert!(big.sin_pi(53).is_zero());
        assert!(big.cos_pi(53).is_exact());
        // negative half-integer: sin_pi(−3/2) = +1 exactly (≡ π/2 mod 2π)
        let neg_half = Ball::from_repr(Repr::new(IBig::from(-3), -1));
        assert!(neg_half.sin_pi(100).is_exact());
        assert!(neg_half.sin_pi(100).contains(&iball(1)));
    }

    #[test]
    fn sin_cos_pair_consistency() {
        // sin_cos shares special-case logic; for a normal input both components match sin/cos
        let (s, c) = iball(1).sin_cos(53);
        assert!(s.contains_point(ifbig(1).sin().repr()));
        assert!(c.contains_point(ifbig(1).cos().repr()));
        // sin² + cos² ⊇ 1
        assert!(s.sqr(100).add(&c.sqr(100), 100).contains(&iball(1)));
    }

    #[test]
    fn tan_pi_exact_and_poles() {
        // tan_pi(0) = 0 exact; tan_pi(1/4) = 1 — the composition's sin_pi/cos_pi midpoints are
        // the exact-reduction √2/2 pair, so the quotient encloses 1 within a couple of ulps
        assert!(iball(0).tan_pi(100).is_zero());
        let quarter = Ball::from_f64(0.25);
        let tq = quarter.tan_pi(100);
        assert!(tq.contains(&iball(1)));
        assert!(tq.rad < Radius::from_pow2(-90));
        // a non-exact input still encloses (self-consistency: tighter precision narrows it)
        let x = Ball::from_f64(0.3).add_error(Radius::from_pow2(-20));
        assert!(x.tan_pi(53).contains(&Ball::from_f64(0.3).tan_pi(200)));
        // poles: odd half-integers ⇒ indeterminate
        assert!(Ball::from_f64(0.5).tan_pi(100).rad.is_infinite());
        assert!(
            Ball::from_repr(Repr::new(IBig::from(-3), -1))
                .tan_pi(100)
                .rad
                .is_infinite()
        );
    }

    #[test]
    fn tan_pi_near_pole_resolves() {
        // x = 1/2 + 2^-700 (exact dyadic): the pole distance sits far below `prec = 200`. True
        // value: tan_pi = −1/(π·2^-700) ≈ −2^698.4. (The old sin/cos composition needed a
        // near-pole precision escalation here; the kernel + cos-bound radius resolves in one
        // shot, since its pole test `cos_lb > 0` carries no rounding noise.)
        let x = Ball::from_repr(Repr::new((IBig::ONE << 699) + 1, -700));
        let t = x.tan_pi(200);
        assert!(
            !t.rad.is_infinite(),
            "tan_pi(1/2 + 2^-700) must resolve via escalation"
        );
        assert_eq!(t.midpoint().sign(), Sign::Negative);
        // 2^700/π ∈ (2^698, 2^699) since π ∈ (3, 4); the 200-bit midpoint stays in that bracket
        assert!(t.mag() >= Radius::from_pow2(697));
        assert!(t.mag() <= Radius::from_pow2(700));
    }

    #[test]
    fn asin_near_endpoint_resolves() {
        // x = 1 − 2^-5000 (exact dyadic, whose narrow radicand the 1 − x·x form would round away
        // at prec = 100): the factored form keeps 1 − x exact (Sterbenz), so asin resolves to a
        // finite ball enclosing π/2 instead of collapsing to indeterminate.
        let x = Ball::from_repr(Repr::new((IBig::ONE << 5000) - 1, -5000));
        let a = x.asin(100);
        assert!(!a.rad.is_infinite(), "asin(1 − 2^-5000) must resolve");
        let half_pi = ifbig(1).atan() * &ifbig(2);
        assert!(a.contains_point(half_pi.repr()));
        // an inexact ball overlapping 1 (radicand straddling 0) propagates the whole-line `t`
        // through atan → the full range [0 ± π/2] — sound, finite, unchanged from the x² form
        let over = Ball::from_f64(1.0).add_error(Radius::from_pow2(-60));
        let ao = over.asin(100);
        assert!(ao.midpoint().significand().is_zero());
        assert!(ao.contains_point(half_pi.repr()));
    }

    #[test]
    fn atan2_quadrants() {
        // atan2(1, 0) = π/2; atan2(0, 1) = 0; atan2(1, -1) = 3π/4; atan2(-1, 0) = -π/2
        let half_pi = ifbig(1).atan() * &ifbig(2); // π/2
        let three_q_pi = ifbig(1).atan() * &ifbig(3); // 3π/4
        assert!(
            iball(1)
                .atan2(&iball(0), 100)
                .contains_point(half_pi.repr())
        );
        assert!(iball(0).atan2(&iball(1), 100).contains(&iball(0)));
        assert!(
            iball(1)
                .atan2(&iball(-1), 100)
                .contains_point(three_q_pi.repr())
        );
        assert!(
            iball(-1)
                .atan2(&iball(0), 100)
                .contains_point((-&half_pi).repr())
        );
    }

    /// A dyadic `fref(sig, exp)` alias for endpoint references at REF_PREC bits.
    fn dyadic_ref(sig: i64, exp: isize) -> FBig<Zero, 2> {
        FBig::from_repr(Repr::new(IBig::from(sig), exp), Context::new(REF_PREC))
    }

    #[test]
    fn atan_radius_derivative_bound() {
        // large |x|: the radius is rad/(1+LB²) — for [1000 ± 1/8] that is ≈ 1.25·2⁻²³, not 1/8
        let a = ball_rad(1000, -3).atan(53);
        assert!(a.contains_point(ifbig(1000).atan().repr()));
        assert!(a.rad < Radius::from_pow2(-22));
        // radius shrinks as the ball moves out (derivative decays like 1/x²)
        assert!(ball_rad(10000, -3).atan(53).rad < a.rad);
        // ball meeting 0: tighter of the image hull [0 ± atan(|x|)] and the 1-Lipschitz radius
        let z = ball_rad(0, 0).atan(53); // [0 ± 1]
        assert!(z.midpoint().significand().is_zero());
        assert!(z.contains_point(ifbig(1).atan().repr()));
        assert!(z.contains_point(ifbig(-1).atan().repr()));
        assert!(z.rad < Radius::ONE);
        // an interval just touching 0 keeps the (tighter) Lipschitz radius — the hull would
        // widen [1/2 ± 1/2] to [0 ± atan(1)]
        // [1/2 ± 1/2] touches 0: the Lipschitz radius 1/2 beats the hull [0 ± atan(1)]
        let t = Ball::from_parts(Repr::new(IBig::from(1), -1), Radius::from_pow2(-1)).atan(53);
        assert!(t.contains_point(&Repr::zero()));
        assert!(t.contains_point(ifbig(1).atan().repr()));
        assert!(t.rad < Radius::from_repr(&Repr::new(IBig::from(51), -6))); // < 0.51
        // infinities unchanged
        let half_pi = ifbig(1).atan() * &ifbig(2);
        assert!(
            Ball::POSITIVE_INFINITY
                .atan(53)
                .contains_point(half_pi.repr())
        );
        assert!(Ball::INDETERMINATE.atan(53).contains_point(half_pi.repr()));
    }

    #[test]
    fn sin_cos_wide_reduction() {
        // near a maximum: sin([3/2 ± 1/4]) ⊇ [sin(5/4), 1] — the hull radius is ≈ 0.026 ≪ 1/4
        let x = Ball::from_parts(Repr::new(IBig::from(3), -1), Radius::from_pow2(-2));
        let s = x.sin(53);
        assert!(s.contains_point(&Repr::one()));
        assert!(s.contains_point(dyadic_ref(5, -2).sin().repr()));
        assert!(s.rad < Radius::from_pow2(-4));
        // crossing a minimum: sin([19/4 ± 1/4]) contains 3π/2 ≈ 4.712, so −1 is attained
        let x = Ball::from_parts(Repr::new(IBig::from(19), -2), Radius::from_pow2(-2));
        let s = x.sin(53);
        assert!(s.contains_point(&Repr::neg_one()));
        assert!(s.contains_point(dyadic_ref(19, -2).sin().repr()));
        assert!(s.rad < Radius::from_pow2(-4));
        // cos([3 ± 1/4]) crosses π: −1 attained, far tighter than the crude rad 1/4
        let x = Ball::from_parts(Repr::new(IBig::from(3), 0), Radius::from_pow2(-2));
        let c = x.cos(53);
        assert!(c.contains_point(&Repr::neg_one()));
        assert!(c.contains_point(dyadic_ref(11, -2).cos().repr()));
        assert!(c.contains_point(dyadic_ref(13, -2).cos().repr()));
        assert!(c.rad < Radius::from_pow2(-4));
        // a huge midpoint reduces at magnitude-scaled guard precision, and stays sound
        let big = Ball::from_parts(Repr::new(IBig::from(1), 40), Radius::from_pow2(-1));
        let s = big.sin(53);
        // 2^40 ∓ 1/2 = (2^41 ∓ 1)·2^-1
        let lo = dyadic_ref((1i64 << 41) - 1, -1);
        let hi = dyadic_ref((1i64 << 41) + 1, -1);
        assert!(s.contains_point(lo.sin().repr()));
        assert!(s.contains_point(hi.sin().repr()));
        assert!(s.rad < Radius::ONE);
        // sin_cos shares the reduction and stays consistent
        let (s2, c2) = x.sin_cos(53);
        assert!(s2.contains_point(dyadic_ref(11, -2).sin().repr()));
        assert!(c2.contains_point(&Repr::neg_one()));
    }

    #[test]
    fn sin_pi_wide_reduction() {
        // sin_pi([50 ± 3/8]): exact shift by 48 puts the interval in [1.625, 2.375] — no
        // crossing, so the image hull (radius ≈ 0.93) beats both the crude π·rad ≈ 1.18 and the
        // full range [-1, 1]
        let x = Ball::from_parts(
            Repr::new(IBig::from(50), 0),
            Radius::from_repr(&Repr::new(IBig::from(3), -3)),
        );
        let s = x.sin_pi(53);
        assert!(s.contains_point(dyadic_ref(13, -3).sin_pi().repr()));
        assert!(s.contains_point(dyadic_ref(19, -3).sin_pi().repr()));
        assert!(s.rad < Radius::ONE);
        // cos_pi of the same ball crosses the integer 2: +1 attained
        let c = x.cos_pi(53);
        assert!(c.contains_point(&Repr::one()));
        assert!(c.rad < Radius::ONE);
        // the exact integer reduction is magnitude-independent: sin_pi(2^100 + 1/2 ± 1/4)
        // reduces to [1/4, 3/4], which contains the maximum 1/2 — radius ≈ 0.15, not π/4
        let y = Ball::from_parts(
            Repr::new((IBig::from(1) << 101) + 1, -1),
            Radius::from_pow2(-2),
        );
        let s = y.sin_pi(53);
        assert!(s.contains_point(&Repr::one()));
        assert!(s.contains_point(dyadic_ref(1, -2).sin_pi().repr())); // sin(π/4)
        assert!(s.rad < Radius::from_pow2(-2));
        // boundary crossings count: sin_pi([4.5 ± 1]) reduces to exactly [1.5, 3.5], touching
        // the minima 3/2, 7/2 and the maximum 5/2 ⇒ the full [-1, 1]
        let z = Ball::from_parts(Repr::new(IBig::from(9), -1), Radius::from_pow2(0));
        let s = z.sin_pi(53);
        assert!(s.contains_point(&Repr::one()) && s.contains_point(&Repr::neg_one()));
    }
}

impl CBall {
    /// The lower bound of `min cos 2x` over the ball `x` (a signed `Repr`, since it dips to
    /// `−1`): the endpoint minima when the doubled interval provably contains no odd multiple
    /// of π (a trough of cos), else `-1` — a trough inside makes `−1` the only cheap sound
    /// bound. The trough test compares the floors of `(lo − π)/2π` and `(hi − π)/2π` at a
    /// magnitude-scaled precision (the same shift pattern the wide `sin`/`cos` reduction
    /// uses); any ambiguity
    /// escapes to `-1`, which is always valid.
    fn min_cos_doubled(x: &Ball, prec: usize) -> Repr<2> {
        let x2 = x.mul_pow2(1);
        if x2.rad.is_infinite() || x2.mid.is_infinite() {
            return Repr::neg_one();
        }
        let mb = mid_bit_length(&x2.mid);
        if mb > 4 * prec.max(16384) {
            return Repr::neg_one();
        }
        let guard = prec + mb + 32;
        let two_pi = pi(guard).mul_pow2(1);
        // k = the half-period index of an endpoint; equal *conservative* floors prove that no
        // odd multiple of π lies between them
        let t_lo = Ball::from_repr(x2.lo_repr())
            .sub(&pi(guard), guard)
            .div(&two_pi, guard);
        let t_hi = Ball::from_repr(x2.hi_repr())
            .sub(&pi(guard), guard)
            .div(&two_pi, guard);
        let k_lo = floor_repr(&t_lo.lower_bound());
        let k_hi = floor_repr(&t_hi.upper_bound());
        if k_lo != k_hi {
            return Repr::neg_one();
        }
        // cos is monotone on each half-period, so the minimum sits at an endpoint
        let c_lo = Ball::from_repr(x2.lo_repr()).cos(guard).lower_bound();
        let c_hi = Ball::from_repr(x2.hi_repr()).cos(guard).lower_bound();
        if c_lo.cmp(&c_hi) == Ordering::Less {
            c_lo
        } else {
            c_hi
        }
    }
}

impl CBall {
    /// `(sin z, cos z)` at `prec` bits — the cancellation-free
    /// decomposition `sin z = sin x·cosh y + i·cos x·sinh y`, `cos z = cos x·cosh y −
    /// i·sin x·sinh y`: four real kernel products sharing one `sin_cos` and one `sinh_cosh`
    /// evaluation, with every radius fold tracked (no `exp(±iz)` blow-up for large `|Im z|`).
    /// No special gates: an exact `0` maps to `(0, 1)` exactly, and whole-line or infinite
    /// inputs propagate the full range / point infinities soundly.
    pub fn sin_cos(&self, prec: usize) -> (CBall, CBall) {
        let (sx, cx) = self.re.sin_cos(prec);
        let (shy, chy) = self.im.sinh_cosh(prec);
        (
            CBall::from_parts(sx.mul(&chy, prec), cx.mul(&shy, prec)),
            CBall::from_parts(cx.mul(&chy, prec), sx.mul(&shy, prec).neg()),
        )
    }

    /// `sin z` at `prec` bits; the shared body of [`CBall::sin_cos`].
    pub fn sin(&self, prec: usize) -> CBall {
        self.sin_cos(prec).0
    }

    /// `cos z` at `prec` bits; the shared body of [`CBall::sin_cos`].
    pub fn cos(&self, prec: usize) -> CBall {
        self.sin_cos(prec).1
    }

    /// `tan z` at `prec` bits: an exactly real input takes the real kernel;
    /// everything else (the imaginary axis included — `tan(iy) = i·sinh 2y/(1 + cosh 2y)`,
    /// with the real part `0/D` *exactly* zero through the same path) uses the
    /// cancellation-free double-angle form
    /// `tan z = (sin 2x + i·sinh 2y)/(cos 2x + cosh 2y)`, whose denominator cannot cancel to a
    /// true zero away from the poles (`cosh 2y ≥ 1`).
    ///
    /// The division prices the denominator with its *proven* rectangle minimum — `min cos 2x +
    /// min cosh 2y`, separable, both factors round-down — instead of the composed ball's own
    /// lower endpoint, which `cosh`'s input-radius fold can push below zero already at
    /// `|Im z| ≈ ½` (e.g. `0.3 ± 0.01 + (0.5 ± 0.5)i`, where `min D = 1.81`). A non-positive
    /// proven bound (wide `x`, or a pole inside the rectangle) falls back to the plain division
    /// whose guard yields the whole plane — the honest answer at a pole.
    pub fn tan(&self, prec: usize) -> CBall {
        if self.im.is_zero() {
            return CBall::from_re(self.re.tan(prec));
        }
        if !self.is_finite() {
            return CBall::INDETERMINATE;
        }
        let (s2x, c2x) = self.re.mul_pow2(1).sin_cos(prec);
        let (sh2y, ch2y) = self.im.mul_pow2(1).sinh_cosh(prec);
        let denom = c2x.add(&ch2y, prec);
        // proven denominator bound: min cosh 2y = cosh(2·dist(im, 0)) (1 for a straddling im)
        let min_cosh = if self.im.contains_zero() {
            Radius::ONE
        } else {
            let d = if self.im.is_positive() {
                Radius::from_repr_lower(&self.im.lo_repr())
            } else {
                Radius::from_repr_lower(&self.im.hi_repr())
            };
            d.mul_pow2(1).cosh_lower()
        };
        let d_lb = radius_to_repr(&min_cosh) + &Self::min_cos_doubled(&self.re, prec);
        if d_lb.sign() == Sign::Positive {
            let lb = Radius::from_repr_lower(&d_lb);
            CBall::from_parts(
                s2x.div_with_mag_lower(&denom, lb, prec),
                sh2y.div_with_mag_lower(&denom, lb, prec),
            )
        } else {
            CBall::from_parts(s2x.div(&denom, prec), sh2y.div(&denom, prec))
        }
    }

    /// `asin z` at `prec` bits: the Kahan form
    /// `−i·log(iz + √((1−z)(1+z)))` — the factored argument is Sterbenz-exact near `z = ±1`,
    /// where the unfactored `1 − z²` would cancel catastrophically. An exact real input inside
    /// `[-1, 1]` takes the real kernel (the imaginary part is *exactly* zero); on the cut and
    /// beyond it the composition picks the principal side mechanically (`asin(2) =
    /// π/2 − i·ln(2+√3)`, `asin(1) = π/2`).
    pub fn asin(&self, prec: usize) -> CBall {
        if self.im.is_zero() && self.re.mag().cmp(&Radius::ONE) != Ordering::Greater {
            return CBall::from_parts(self.re.asin(prec), Ball::ZERO);
        }
        let one_m_z = CBall::ONE.sub(self, prec);
        let one_p_z = CBall::ONE.add(self, prec);
        let sqrt_term = one_m_z.mul(&one_p_z, prec).sqrt(prec);
        let w = self.mul_i(false).add(&sqrt_term, prec); // iz + √(1−z²)
        w.log(prec).mul_i(true)
    }

    /// `acos z` at `prec` bits: `−i·log(z + i·√((1−z)(1+z)))` — its own
    /// formula, not `π/2 − asin` (which doubles the rounding) and not `±i·asin` (wrong branch).
    /// The principal `+i√` choice of [`CBall::sqrt`] selects the correct cut side on its own:
    /// for `z = 2`, `√(1−z²) = +i√3`, so `w = 2 − √3 > 0` is *positive real* and
    /// `−i·log w = +i·ln(1/(2−√3)) = +i·arcosh 2` — the principal `acos(x > 1) = +i·arcosh x`.
    /// An exact
    /// real input inside `[-1, 1]` takes the real kernel; `acos(1) = 0` and `acos(−1) = π` are
    /// exact through it.
    pub fn acos(&self, prec: usize) -> CBall {
        if self.im.is_zero() && self.re.mag().cmp(&Radius::ONE) != Ordering::Greater {
            return CBall::from_parts(self.re.acos(prec), Ball::ZERO);
        }
        let one_m_z = CBall::ONE.sub(self, prec);
        let one_p_z = CBall::ONE.add(self, prec);
        let sqrt_term = one_m_z.mul(&one_p_z, prec).sqrt(prec);
        let w = self.add(&sqrt_term.mul_i(false), prec); // z + i·√(1−z²)
        w.log(prec).mul_i(true)
    }

    /// `atan z` at `prec` bits. Axis dispatch: an exact real input is the
    /// real kernel (the imaginary part exactly zero), and an exact imaginary input with
    /// `|y| < 1` is `i·atanh y` — a cancelling two-log composition can never produce those
    /// exactly-zero components. The branch points are explicit: `atan(±i) = ±iπ/4` exact, while
    /// a rectangle *reaching* `±i` through its radius is unbounded → [`CBall::INDETERMINATE`];
    /// exact `|y| > 1` stays on the general path (its logs are sign-definite there). The
    /// general case is `atan z = (i/2)·(log(1−iz) − log(1+iz))` — the final rotation is
    /// `+i` (`mul_i`), unlike the `−i`-factored [`CBall::asin`].
    ///
    /// The two logs cancel for small `z`; their *absolute* radius stays at the ulp level (the
    /// difference is tracked), so this is absolute-accuracy-only — there is no retry loop to
    /// recover the relative accuracy.
    pub fn atan(&self, prec: usize) -> CBall {
        if self.im.is_zero() {
            return CBall::from_parts(self.re.atan(prec), Ball::ZERO);
        }
        if !self.is_finite() {
            return CBall::INDETERMINATE;
        }
        if self.re.is_zero() {
            if self.im.mag().cmp(&Radius::ONE) == Ordering::Less {
                return CBall::from_parts(Ball::ZERO, self.im.atanh(prec));
            }
            if self.im.is_exact() {
                let quarter_pi = pi(prec).mul_pow2(-2);
                if *self.im.midpoint() == Repr::one() {
                    return CBall::from_parts(Ball::ZERO, quarter_pi); // atan(i) = iπ/4
                }
                if *self.im.midpoint() == Repr::neg_one() {
                    return CBall::from_parts(Ball::ZERO, quarter_pi.neg()); // atan(−i) = −iπ/4
                }
            }
            if self.im.mag_lower().cmp(&Radius::ONE) != Ordering::Greater {
                return CBall::INDETERMINATE; // reaches the ±i branch points
            }
            // exact |y| > 1: fall through — the general path is correct there
        }
        let iz = self.mul_i(false);
        let a = CBall::ONE.sub(&iz, prec); // 1 − iz
        let b = CBall::ONE.add(&iz, prec); // 1 + iz
        let diff = a.log(prec).sub(&b.log(prec), prec);
        // (i/2)·(u+iv) = (−v/2) + i·(u/2): exact halving, then the +i rotation
        CBall::from_parts(diff.im.mul_pow2(-1).neg(), diff.re.mul_pow2(-1))
    }
}

impl CBall {
    /// The argument (phase) of `z` at `prec` bits — the angle in `(−π, π]`,
    /// `atan2(im, re, prec)`. [`Ball::atan2`] owns every branch: exact-zero axes,
    /// the half-plane reductions, and the `[0 ± π]` fallback when both axes cross quadrant
    /// boundaries.
    #[inline]
    pub fn arg(&self, prec: usize) -> Ball {
        self.im.atan2(&self.re, prec)
    }
}

#[cfg(test)]
mod cball_tests {
    use crate::cball::CBall;
    use crate::cball::fixtures::{cb, cball_rad, icb, rball};
    use crate::math::consts::pi;
    use crate::radius::Radius;
    use dashu_float::Repr;
    use dashu_int::IBig;

    #[test]
    fn arg_quadrant_table() {
        let p200 = pi(200);
        let half_pi = p200.mul_pow2(-1);
        // arg(i) = π/2 (not dyadic, so enclose the π/2 ball rather than a point)
        assert!(CBall::I.arg(200).contains(&half_pi));
        // arg(−1) = π, arg(1) = 0
        assert!(icb(-1, 0).arg(200).contains(&p200));
        assert!(icb(1, 0).arg(200).contains(&crate::Ball::ZERO));
        assert!(icb(1, 0).arg(200).is_exact());
        // arg of a zero ball → 0 (atan2's convention)
        assert!(
            cball_rad(0, -3, 0, -3)
                .arg(200)
                .contains(&crate::Ball::ZERO)
        );
    }

    #[test]
    fn arg_straddling_axes() {
        // im exactly 0, re straddling 0: the argument is 0 or π → [0, π] = [π/2 ± π/2]
        let a = cb(rball(0, 0), crate::Ball::ZERO).arg(200);
        assert!(a.contains(&crate::Ball::ZERO));
        assert!(a.contains(&pi(200)));
        assert!(a.rad.cmp(&Radius::const_pi()) != core::cmp::Ordering::Greater);

        // both axes straddling: the full range [0 ± π]
        let b = cball_rad(0, 0, 0, 0).arg(200);
        assert!(b.contains(&pi(200)));
        assert!(b.contains(&pi(200).neg()));
    }

    #[test]
    fn arg_first_quadrant_encloses_arctan() {
        // arg(1 + [1 ± 2^-10]i) ≈ π/4 — the exact corner (1, 1) gives π/4
        let z = cb(
            rball(1, 0),
            crate::Ball {
                mid: Repr::new(IBig::from(1), 0),
                rad: Radius::from_pow2(-10),
            },
        );
        let a = z.arg(200);
        assert!(a.contains(&pi(200).mul_pow2(-2)));
    }
}

#[cfg(test)]
mod cball_trig_tests {
    use crate::Ball;
    use crate::cball::CBall;
    use crate::cball::fixtures::{cb, cball_rad, icb, rball};
    use crate::math::consts::pi;
    use crate::radius::Radius;
    use dashu_float::Repr;
    use dashu_int::IBig;
    use std::cmp::Ordering;

    const REF_PREC: usize = 200;

    /// The same value as a real ball (for reference evaluation through the real kernels).
    fn refball(n: i64) -> Ball {
        Ball::from_repr(Repr::new(IBig::from(n), 0))
    }

    /// `[mid ± 2^e]` with an integral mid.
    fn ball_rad(mid: i64, e: isize) -> Ball {
        Ball {
            mid: Repr::new(IBig::from(mid), 0),
            rad: Radius::from_pow2(e),
        }
    }

    #[test]
    fn sin_cos_cases() {
        // sin(0) = 0, cos(0) = 1 — exact
        let (s, c) = CBall::ZERO.sin_cos(200);
        assert!(s.is_exact() && s.re().is_zero() && s.im().is_zero());
        assert!(c.is_exact() && c.re().contains_point(&Repr::one()) && c.im().is_zero());
        // sin(i) = i·sinh(1): the real part is EXACTLY zero (products by exact 0)
        let z = CBall::I.sin(200);
        assert!(z.re().is_zero());
        assert!(
            z.im()
                .contains_point(&refball(1).sinh(REF_PREC).into_midpoint())
        );
        // cos(i) = cosh(1), exactly real
        let w = CBall::I.cos(200);
        assert!(w.im().is_zero());
        assert!(
            w.re()
                .contains_point(&refball(1).cosh(REF_PREC).into_midpoint())
        );
        // sin(3+4i): encloses the kernel decomposition, radius shrinks with precision
        let p = icb(3, 4).sin(53);
        let s3 = refball(3).sin(REF_PREC);
        let c4 = refball(4).cosh(REF_PREC);
        let re_ref = s3.mul(&c4, REF_PREC);
        assert!(p.re().contains_point(&re_ref.into_midpoint()));
        assert!(icb(3, 4).sin(200).re().rad < p.re().rad);
    }

    #[test]
    fn tan_cases() {
        assert_eq!(CBall::ZERO.tan(200), CBall::ZERO);
        // real axis: the real kernel owns the poles
        let pole = CBall::from_parts(pi(REF_PREC).mul_pow2(-1), Ball::ZERO);
        assert!(pole.tan(200).re().rad.is_infinite());
        assert!(icb(1, 0).tan(200).im().is_zero());
        // imaginary axis: tan(iy) = i·tanh(y), exact-zero real part
        let z = icb(0, 2).tan(200);
        assert!(z.re().is_zero());
        assert!(
            z.im()
                .contains_point(&refball(2).tanh(REF_PREC).into_midpoint())
        );
        // infinite input → indeterminate
        assert_eq!(CBall::INDETERMINATE.tan(53), CBall::INDETERMINATE);
    }

    #[test]
    fn tan_double_angle_stays_finite_off_pole() {
        // Regression (review fix 8): 0.3 ± 0.01 + (0.5 ± 0.5)i — the composed denominator
        // ball dips below zero through cosh's input-radius fold (true min D = 1.81), which
        // used to wash tan out to the whole plane. (0.3 = 3·2^-10·2^8/3 — not dyadic; use a
        // nearby dyadic rectangle 77/256 ± 1/128 with the same geometry.)
        let z = cb(
            ball_rad(77, -8).add_error(Radius::from_pow2(-7)),
            ball_rad(1, -1),
        );
        let w = z.tan(200);
        assert!(w.re().rad.is_finite(), "tan washed out: {:?}", w.re());
        assert!(w.im().rad.is_finite(), "tan washed out: {:?}", w.im());
        // soundness: the image contains tan of the midpoint-ish point 77/256 + i/2
        let (sh2y, chy) = Ball::from_repr(Repr::new(IBig::from(1), 0)).sinh_cosh(REF_PREC);
        let (s2x, c2x) = Ball::from_repr(Repr::new(IBig::from(77), -7)).sin_cos(REF_PREC);
        let denom = c2x.add(&chy, REF_PREC);
        let tan_re = s2x.div(&denom, REF_PREC);
        let tan_im = sh2y.div(&denom, REF_PREC);
        assert!(w.re().contains_point(&tan_re.into_midpoint()));
        assert!(w.im().contains_point(&tan_im.into_midpoint()));
        // near (but strictly clear of) the real pole — π/2 + 0.3 ± 0.05, pole distance ≥ ¼ —
        // the value is large but bounded (a rectangle CONTAINING the pole stays whole-plane)
        let near = CBall::from_parts(
            pi(REF_PREC)
                .mul_pow2(-1)
                .add(&Ball::from_repr(Repr::new(IBig::from(77), -8)), REF_PREC)
                .add_error(Radius::from_pow2(-4)),
            Ball {
                mid: Repr::zero(),
                rad: Radius::from_f64(0.1),
            },
        )
        .tan(200);
        assert!(
            near.re().rad.is_finite(),
            "tan washed out near pole: {:?}",
            near.re()
        );
        assert!(near.im().rad.is_finite());
        // ... and a rectangle containing the pole itself IS the whole plane
        let on_pole = CBall::from_parts(
            pi(REF_PREC).mul_pow2(-1).add_error(Radius::from_pow2(-4)),
            Ball {
                mid: Repr::zero(),
                rad: Radius::from_f64(0.1),
            },
        )
        .tan(200);
        assert!(on_pole.re().rad.is_infinite() && on_pole.im().rad.is_infinite());
    }

    #[test]
    fn asin_cases() {
        // real input inside [-1, 1]: exactly real through the dispatch
        let z = icb(1, 0).asin(200);
        assert!(z.im().is_zero());
        assert!(
            z.re()
                .contains_point(&pi(REF_PREC).mul_pow2(-1).into_midpoint())
        );
        let half = CBall::from_parts(Ball::from_repr(Repr::new(IBig::from(1), -1)), Ball::ZERO);
        let w = half.asin(200);
        assert!(w.im().is_zero());
        assert!(
            w.re().contains_point(
                &Ball::from_repr(Repr::new(IBig::from(1), -1))
                    .asin(REF_PREC)
                    .into_midpoint()
            )
        );
        // asin(2) = π/2 − i·ln(2+√3) = π/2 − i·arcosh(2)
        let z = icb(2, 0).asin(200);
        assert!(
            z.re()
                .contains_point(&pi(REF_PREC).mul_pow2(-1).into_midpoint())
        );
        let arcosh2 = refball(2).acosh(REF_PREC);
        assert!(z.im().contains_point(&arcosh2.neg().into_midpoint()));
        // asin(−2) = −π/2 + i·arcosh(2)
        let w = icb(-2, 0).asin(200);
        assert!(
            w.re()
                .contains_point(&pi(REF_PREC).mul_pow2(-1).neg().into_midpoint())
        );
        assert!(w.im().contains_point(&arcosh2.into_midpoint()));
    }

    #[test]
    fn acos_cases() {
        // acos(1) = 0 exact; acos(−1) = π; real interior stays exactly real
        assert_eq!(icb(1, 0).acos(200), CBall::ZERO);
        assert!(icb(-1, 0).acos(200).re().contains(&pi(REF_PREC)));
        let half = CBall::from_parts(Ball::from_repr(Repr::new(IBig::from(1), -1)), Ball::ZERO);
        let w = half.acos(200);
        assert!(w.im().is_zero());
        // Regression (review fix 11): acos(2) = +i·arcosh(2) — the POSITIVE imaginary side
        // (the principal +i√ choice makes z + i√(1−z²) = 2 − √3 positive real)
        let z = icb(2, 0).acos(200);
        assert!(z.re().contains_point(&Repr::zero()));
        assert!(
            z.im()
                .contains_point(&refball(2).acosh(REF_PREC).into_midpoint())
        );
        assert!(z.im().is_positive());
    }

    #[test]
    fn atan_cases() {
        // real axis: exactly real
        assert!(icb(1, 0).atan(200).im().is_zero());
        assert!(
            icb(1, 0)
                .atan(200)
                .re()
                .contains_point(&pi(REF_PREC).mul_pow2(-2).into_midpoint())
        );
        // Regression (review fix 6): atan(1/4 + i/2) must be in the first quadrant — the
        // `mul_i(true)` rotation returns the negation, which fails both of these
        let x = Ball {
            mid: Repr::new(IBig::from(1), -2),
            rad: Radius::from_pow2(-8),
        };
        let y = Ball {
            mid: Repr::new(IBig::from(1), -1),
            rad: Radius::from_pow2(-8),
        };
        let z = cb(x.clone(), y.clone()).atan(200);
        assert!(z.re().is_positive() && z.im().is_positive());
        // reference via the real identity on the exact midpoints:
        //   re = ½·atan2(2x, 1−x²−y²), im = ¼·ln((x²+(y+1)²)/(x²+(y−1)²))
        let x = Ball::from_repr(Repr::new(IBig::from(1), -2));
        let y = Ball::from_repr(Repr::new(IBig::from(1), -1));
        let x2 = x.sqr(REF_PREC);
        let y2 = y.sqr(REF_PREC);
        let re_ref = refball(2)
            .mul(&x, REF_PREC)
            .atan2(&refball(1).sub(&x2.add(&y2, REF_PREC), REF_PREC), REF_PREC)
            .mul_pow2(-1);
        let num = x2.add(&y.add(&refball(1), REF_PREC).sqr(REF_PREC), REF_PREC);
        let den = x2.add(&y.sub(&refball(1), REF_PREC).sqr(REF_PREC), REF_PREC);
        let im_ref = num.div(&den, REF_PREC).log(REF_PREC).mul_pow2(-2);
        println!("DBG re_ref = {:?}", re_ref);
        println!("DBG im_ref = {:?}", im_ref);
        assert!(z.re().contains_point(&re_ref.into_midpoint()));
        assert!(z.im().contains_point(&im_ref.into_midpoint()));
        // atan(±i) = ±iπ/4
        let w = CBall::I.atan(200);
        assert!(w.re().is_zero());
        assert!(
            w.im()
                .contains_point(&pi(REF_PREC).mul_pow2(-2).into_midpoint())
        );
        // atan(2i) = π/2 + i·(ln3)/2 through the generic path
        let w = icb(0, 2).atan(200);
        assert!(
            w.re()
                .contains_point(&pi(REF_PREC).mul_pow2(-1).into_midpoint())
        );
        assert!(
            w.im()
                .contains_point(&refball(3).log(REF_PREC).mul_pow2(-1).into_midpoint())
        );
        // a rectangle reaching the ±i branch points is unbounded
        assert_eq!(cb(Ball::ZERO, rball(1, 0)).atan(53), CBall::INDETERMINATE);
        let _ = cball_rad(0, 0, 0, 0); // fixtures kept warm
        assert_eq!(cball_rad(0, 0, 0, 0).atan(53).re().rad, Radius::INFINITY);
        let _ = Ordering::Equal;
    }
}
