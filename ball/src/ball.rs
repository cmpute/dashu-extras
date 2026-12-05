//! The real-ball type [`Ball { mid, rad }`] — the interval `[mid − rad, mid + rad]`.
//!
//! `mid` is a binary `Repr<2>` midpoint (a float with no attached precision); `rad`
//! is a nonnegative [`Radius`](crate::Radius) radius — a rigorous upper bound on `|mid − true value|`.
//! Every operation (later stages) rounds the radius *outward*, so a `Ball` always encloses the
//! exact result.
//!
//! This stage delivers the type itself: construction, the named constants, accessors, the
//! proven sign/zero predicates, precision queries, and `Clone`/`Debug`/`Display`. Arithmetic,
//! comparison, and the transcendental methods are built on top in later stages.
//!
//! [`Ball { mid, rad }`]: Ball
//!
//! # No `NaN`
//!
//! A ball represents "unknown" as the whole real line [`Ball::INDETERMINATE`] (`mid = 0,
//! rad = +∞`), which propagates correctly through every operation. There is no `NaN` midpoint and
//! arithmetic never returns a `Result` (it widens).

use crate::radius::{RADIUS_BITS, Radius};
use core::cmp::Ordering;
use core::fmt::{self, Debug, Formatter};
use dashu_base::Sign;
use dashu_float::round::mode::Zero;
use dashu_float::{Context, FBig, Repr};
use dashu_int::{IBig, UBig};

/// A real ball: the interval `[mid − rad, mid + rad]`.
///
/// `mid` is a binary `Repr<2>` midpoint (no attached precision/context); `rad` is a
/// nonnegative [`Radius`] radius — a rigorous upper bound on `|mid − true value|`. Every operation
/// rounds the radius outward, so a `Ball` always encloses the exact result.
///
/// Precision is supplied **per operation** (in later stages), not stored. The midpoint is rounded
/// toward zero internally (matching `FBig`'s default); this is invisible to callers —
/// the radius is rigorous regardless of midpoint rounding.
///
/// Follows dashu's no-NaN model: an indeterminate form yields the whole-line ball
/// [`Ball::INDETERMINATE`] (`mid = 0, rad = +∞`), never a panic and never a `Result`.
///
/// # Examples
///
/// ```
/// use dashu_ball::Ball;
/// use dashu_macros::ibig;
///
/// let x = Ball::from_int(ibig!(7));      // exact: [7 ± 0]
/// assert!(x.is_exact());
/// assert!(x.contains_zero() == false);
/// let huge = Ball::INDETERMINATE;        // [−∞, +∞]
/// assert!(huge.contains_zero());
/// ```
#[derive(Clone)]
pub struct Ball {
    /// The binary midpoint.
    pub(crate) mid: Repr<2>,
    /// The radius: a rigorous upper bound on `|mid − true value|`.
    pub(crate) rad: Radius,
}

impl Ball {
    // ========================================================================
    // Construction
    // ========================================================================

    /// Build a ball from its parts: an exact midpoint and a radius.
    #[inline]
    pub const fn from_parts(mid: Repr<2>, rad: Radius) -> Ball {
        Ball { mid, rad }
    }

    /// An exact ball from a bare midpoint (`rad = 0`).
    #[inline]
    pub const fn from_repr(mid: Repr<2>) -> Ball {
        Ball {
            mid,
            rad: Radius::ZERO,
        }
    }

    /// An exact ball enclosing the integer `n` (`mid = n`, `rad = 0`).
    ///
    /// Every integer is exactly representable in the binary midpoint.
    #[inline]
    pub fn from_int(n: IBig) -> Ball {
        Ball {
            mid: Repr::new(n, 0),
            rad: Radius::ZERO,
        }
    }

    /// An exact ball from a base-2 [`FBig`] (any rounding mode — only the value matters).
    ///
    /// Only base-2 floats can back a ball midpoint; convert a decimal float to base 2 first.
    #[inline]
    pub fn from_fbig<R: dashu_float::round::Round>(x: FBig<R, 2>) -> Ball {
        Ball {
            mid: x.into_repr(),
            rad: Radius::ZERO,
        }
    }

    /// An exact ball enclosing the `f64` `c` (`mid = c` exactly, `rad = 0`).
    ///
    /// Every finite `f64` is exactly representable in the wider binary midpoint. `±∞` yield
    /// [`Ball::POSITIVE_INFINITY`] / [`Ball::NEGATIVE_INFINITY`]; `NaN` (which has no real value)
    /// yields [`Ball::INDETERMINATE`].
    pub fn from_f64(c: f64) -> Ball {
        match Repr::<2>::try_from(c) {
            Ok(mid) => Ball::from_repr(mid),
            Err(_) => Ball::INDETERMINATE, // NaN → the whole-line ball
        }
    }

    // ========================================================================
    // Constants
    // ========================================================================

    /// The exact ball `0` — `[0 ± 0]`.
    pub const ZERO: Ball = Ball {
        mid: Repr::zero(),
        rad: Radius::ZERO,
    };

    /// The exact ball `1` — `[1 ± 0]`.
    pub const ONE: Ball = Ball {
        mid: Repr::one(),
        rad: Radius::ZERO,
    };

    /// The exact ball `−1` — `[−1 ± 0]`.
    pub const NEG_ONE: Ball = Ball {
        mid: Repr::neg_one(),
        rad: Radius::ZERO,
    };

    /// The point ball `+∞` — `[+∞ ± 0]`.
    pub const POSITIVE_INFINITY: Ball = Ball {
        mid: Repr::infinity(),
        rad: Radius::ZERO,
    };

    /// The point ball `−∞` — `[−∞ ± 0]`.
    pub const NEGATIVE_INFINITY: Ball = Ball {
        mid: Repr::neg_infinity(),
        rad: Radius::ZERO,
    };

    /// The whole real line `[−∞, +∞]` — `mid = 0, rad = +∞`.
    ///
    /// This is `dashu-ball`'s NaN-free "indeterminate" token: it propagates through every
    /// operation (anything combined with `[−∞, +∞]` is `[−∞, +∞]`) and contains every finite value.
    pub const INDETERMINATE: Ball = Ball {
        mid: Repr::zero(),
        rad: Radius::INFINITY,
    };

    /// The unit interval `[0, 1]` — `[½ ± ½]`.
    pub const UNIT_INTERVAL: Ball = Ball {
        mid: Repr::new_const(Sign::Positive, 1, -1), // 0.5
        rad: Radius::from_pow2(-1),                  // 0.5
    };

    // ========================================================================
    // Accessors
    // ========================================================================

    /// Borrow the binary midpoint.
    #[inline]
    pub const fn midpoint(&self) -> &Repr<2> {
        &self.mid
    }

    /// Borrow the radius.
    #[inline]
    pub const fn radius(&self) -> &Radius {
        &self.rad
    }

    /// The midpoint as a magnitude upper bound (`|mid|` rounded up to a [`Radius`]).
    /// This is *not* `|ball|` — [`Ball::mag`] gives that. A `±∞`
    /// midpoint yields [`Radius::INFINITY`] (`Radius::from_repr` of an infinite `Repr` is `ZERO`,
    /// which is not a magnitude bound).
    #[inline]
    pub fn mid_mag(&self) -> Radius {
        if self.mid.is_infinite() {
            Radius::INFINITY
        } else {
            Radius::from_repr(&self.mid)
        }
    }

    /// An upper bound on `|ball|` = `|mid| + rad`. For an infinite midpoint or
    /// radius this is [`Radius::INFINITY`].
    #[inline]
    pub fn mag(&self) -> Radius {
        self.mid_mag().add(&self.rad)
    }

    /// A lower bound on `|ball|` = `max(|mid| − rad, 0)` — zero when the
    /// ball straddles the origin, otherwise the smaller endpoint magnitude.
    pub fn mag_lower(&self) -> Radius {
        if self.rad.is_infinite() {
            return Radius::ZERO; // whole line — magnitude spans down to 0
        }
        if self.mid.is_infinite() {
            return Radius::INFINITY; // point ±∞
        }
        // ball entirely one sign ⇒ inf|x| = min(|lo|, |hi|); else (straddles 0) ⇒ 0
        let lo = self.lo_repr();
        let hi = self.hi_repr();
        let zero = Repr::zero();
        if lo.cmp(&zero) == Ordering::Greater || hi.cmp(&zero) == Ordering::Less {
            Radius::min(Radius::from_repr_lower(&lo), Radius::from_repr_lower(&hi))
        } else {
            Radius::ZERO
        }
    }

    /// Consume into the midpoint, dropping the radius.
    #[inline]
    pub fn into_midpoint(self) -> Repr<2> {
        self.mid
    }

    /// Consume into `(midpoint, radius)`.
    #[inline]
    pub fn into_parts(self) -> (Repr<2>, Radius) {
        (self.mid, self.rad)
    }

    // ========================================================================
    // Predicates
    // ========================================================================

    /// `true` if the radius is zero (the midpoint is the whole story).
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.rad.is_zero()
    }

    /// `true` if both midpoint and radius are finite (neither is `±∞`/`+∞`).
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.mid.is_finite() && self.rad.is_finite()
    }

    /// `true` if this is exactly zero — midpoint `±0` *and* radius `0`.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.rad.is_zero() && self.mid.significand().is_zero() && self.mid.is_finite()
    }

    /// `true` if this is an exact integer (radius `0` and the midpoint is an integer).
    #[inline]
    pub fn is_int(&self) -> bool {
        self.rad.is_zero() && self.mid.is_int()
    }

    /// The number of significant bits in the midpoint. Returns `0` for an infinite midpoint.
    pub fn bits(&self) -> usize {
        if self.mid.is_infinite() {
            0
        } else {
            self.mid.digits()
        }
    }

    /// Relative *error* in bits: very negative means "essentially exact", very positive means
    /// "no significant digits" (indeterminate).
    ///
    /// Roughly `log2(rad / |mid|)`; the exact ball returns a large negative value, an
    /// indeterminate / zero-midpoint ball a large positive value.
    pub fn rel_error_bits(&self) -> isize {
        if self.rad.is_zero() {
            -isize::MAX // exact: −∞ error
        } else if self.mid.significand().is_zero() || self.rad.is_infinite() {
            isize::MAX // zero midpoint with nonzero rad, or infinite rad: +∞ error
        } else {
            // ARF_EXP(mid) = exponent + digits; rel_error = MAG_EXP(rad) + 1 − ARF_EXP(mid).
            // Computed at the internal `i128` width (the `Radius` field is `isize`), then clamped
            // into `isize` — an int-to-int `as` truncates, and the clamp is the *outward*
            // saturation the arms above mean: a too-huge relative error is still "+∞ error"
            // and a too-deep one still "−∞ error".
            let e = self.rad.exponent() as i128 + 1
                - (self.mid.exponent() as i128 + self.mid.digits() as i128);
            e.clamp(isize::MIN as i128, isize::MAX as i128) as isize
        }
    }

    /// Relative *accuracy* in bits (the negation of [`Ball::rel_error_bits`]):
    /// how many correct leading bits the midpoint carries. A large positive value means the ball
    /// is tight; a large negative value means the radius swamps the midpoint.
    #[inline]
    pub fn rel_accuracy_bits(&self) -> isize {
        self.rel_error_bits().saturating_neg()
    }

    /// Return a copy of this ball with `err` added to the radius (round up).
    #[inline]
    pub fn add_error(&self, err: Radius) -> Ball {
        Ball {
            mid: self.mid.clone(),
            rad: self.rad.add(&err),
        }
    }

    /// Trim trailing midpoint bits that are already absorbed by the radius.
    ///
    /// Reduces a loose ball's midpoint precision to (roughly) its relative accuracy (plus a little
    /// padding), folding the discarded bits into the radius. An exact or indeterminate ball is
    /// returned unchanged; a ball whose radius dwarfs its midpoint collapses to `[0 ± |mid|+rad]`.
    pub fn trim(&self) -> Ball {
        const TRIM_PADDING: isize = 16;
        if self.rad.is_zero() || self.mid.significand().is_zero() || self.mid.is_infinite() {
            // exact, or midpoint is a special value (±0, ±∞): nothing to trim
            return self.clone();
        }
        if self.rad.is_infinite() {
            // finite midpoint, infinite radius → the whole line
            return Ball::INDETERMINATE;
        }
        let bits = self.bits();
        let accuracy = self.rel_accuracy_bits();
        if accuracy < -TRIM_PADDING {
            // midpoint contributes nothing: collapse to [0 ± (|mid| + rad)]
            Ball {
                mid: Repr::zero(),
                rad: self.mid_mag().add(&self.rad),
            }
        } else if accuracy < bits as isize - TRIM_PADDING {
            let prec = accuracy.max(0) as usize + TRIM_PADDING as usize;
            self.set_round(prec)
        } else {
            self.clone()
        }
    }

    /// Round this ball's midpoint to `prec` bits (toward zero), folding any rounding error into
    /// the radius.
    pub(crate) fn set_round(&self, prec: usize) -> Ball {
        // unlimited-precision source so the only rounding is the `with_precision` step
        let f = FBig::<Zero, 2>::from_repr(self.mid.clone(), Context::new(0));
        match f.with_precision(prec) {
            dashu_base::Approximation::Exact(g) => Ball {
                mid: g.into_repr(),
                rad: self.rad,
            },
            dashu_base::Approximation::Inexact(g, _) => {
                // one ulp of the *rounded* result midpoint
                let new_mid = g.into_repr();
                let err = ulp_radius(&new_mid, prec);
                Ball {
                    mid: new_mid,
                    rad: self.rad.add(&err),
                }
            }
        }
    }

    // ========================================================================
    // Interval endpoints (exact; shared with the sign predicates and Stage 5)
    // ========================================================================

    /// The exact lower endpoint `mid − rad` as a `Repr<2>` (exact, not directed-rounded —
    /// `mid ± rad` is dyadic, so no rounding is needed).
    ///
    /// `+∞` for an infinite-radius (whole-line) ball.
    pub(crate) fn lo_repr(&self) -> Repr<2> {
        if self.rad.is_infinite() {
            return Repr::neg_infinity();
        }
        match self.mid.sign() {
            // midpoint +∞ (point) or finite
            Sign::Positive if self.mid.is_infinite() => Repr::infinity(),
            Sign::Negative if self.mid.is_infinite() => Repr::neg_infinity(),
            _ => {
                // both midpoint and radius finite: subtract the exact radius magnitude
                let r = radius_to_repr(&self.rad);
                &self.mid - &r
            }
        }
    }

    /// The exact upper endpoint `mid + rad` as a `Repr<2>` (exact).
    ///
    /// `+∞` for an infinite-radius (whole-line) ball.
    pub(crate) fn hi_repr(&self) -> Repr<2> {
        if self.rad.is_infinite() {
            return Repr::infinity();
        }
        match self.mid.sign() {
            Sign::Positive if self.mid.is_infinite() => Repr::infinity(),
            Sign::Negative if self.mid.is_infinite() => Repr::neg_infinity(),
            _ => {
                let r = radius_to_repr(&self.rad);
                &self.mid + &r
            }
        }
    }
}

// ============================================================================
// Clone / Debug / Display
// ============================================================================

impl Debug for Ball {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ball")
            .field("mid", &self.mid)
            .field("rad", &self.rad)
            .finish()
    }
}

// ============================================================================
// Free helpers
// ============================================================================

/// The exact dyadic value of a (finite or sentinel) [`Radius`] as a base-2 [`Repr`].
///
/// `0 → +0`, `+∞ → +∞`; otherwise `man · 2^(exp − RADIUS_BITS)` (always dyadic, so always exact).
/// The field is exactly the `Repr` exponent's width, so the value always fits from above (a
/// finite exponent is at most `isize::MAX − 1`, and subtracting `RADIUS_BITS` only moves it
/// down); only a deep-underflow radius can fall *below* `isize::MIN` — it clamps up to
/// `isize::MIN`, an over-estimate that keeps the `mid ± rad` endpoint arithmetic sound (a
/// clamped-up radius widens the ball).
pub(crate) fn radius_to_repr(m: &Radius) -> Repr<2> {
    if m.is_zero() {
        Repr::zero()
    } else if m.is_infinite() {
        Repr::infinity()
    } else {
        let sig = IBig::from_parts(Sign::Positive, UBig::from(m.significand()));
        match m.exponent() as i128 - RADIUS_BITS as i128 {
            e if e < isize::MIN as i128 => Repr::new(sig, isize::MIN),
            e => Repr::new(sig, e as isize),
        }
    }
}

/// One ulp of a midpoint computed at precision `prec`, as a [`Radius`] —
/// `2^(exponent + digits − prec)`. Assumes the midpoint was rounded at `prec > 0` (so the
/// result is a positive, finite power of two). Used by [`Ball::set_round`] and the radius
/// propagation of Stage 6.
pub(crate) fn ulp_radius(mid: &Repr<2>, prec: usize) -> Radius {
    debug_assert!(prec > 0, "ulp is undefined at unlimited precision");
    debug_assert!(!mid.is_infinite() && !mid.significand().is_zero());
    let e = mid.exponent() + mid.digits() as isize - prec as isize;
    Radius::from_pow2(e)
}

/// `true` iff `a ≤ b ≤ c` under total [`Repr`] ordering (endpoints included).
pub(crate) fn repr_bracketed(a: &Repr<2>, b: &Repr<2>, c: &Repr<2>) -> bool {
    a.cmp(b) != Ordering::Greater && b.cmp(c) != Ordering::Greater
}

/// Unpack a midpoint computation's [`FpResult`] into `(rounded midpoint, rounding error)`.
///
/// The rounding error is one ulp of the result when the computation was inexact, else zero.
/// Overflow → a signed point-infinity midpoint (exact, no error).
/// Underflow → a signed zero midpoint; with `isize` exponents underflow is unreachable in practice,
/// so the error is taken as zero (the input-propagation radius dominates).
///
/// Callers must special-case infinite input midpoints *before* calling the `Context` operation —
/// [`FpError::InfiniteInput`] (and `OutOfDomain` / `Indeterminate`, not produced by add/sub/mul/div)
/// are reported via `debug_assert!` here; `ZivRetryLimitExceeded` — by dashu-float's documented
/// contract reachable only if a Ziv radius bound is buggy (the retry loop provably terminates;
/// the retry cap is a sanity backstop) — additionally falls back to the sound whole-line ball
/// in release builds.
pub(crate) fn finish_mid(result: FpResult, prec: usize) -> (Repr<2>, Radius) {
    use dashu_base::Approximation::{Exact, Inexact};
    use dashu_float::FpError;
    match result {
        Ok(Exact(f)) => (f.into_repr(), Radius::ZERO),
        Ok(Inexact(f, _)) => {
            let mid = f.into_repr();
            // Inexact ⇒ prec > 0 (unlimited precision is always exact), so the ulp is well-defined.
            let eps = ulp_radius(&mid, prec);
            (mid, eps)
        }
        Err(FpError::Overflow(sign)) => {
            // the true finite result overflowed; the signed infinity is a sound midpoint
            let mid = if sign == Sign::Positive {
                Repr::infinity()
            } else {
                Repr::neg_infinity()
            };
            (mid, Radius::ZERO)
        }
        Err(FpError::Underflow(sign)) => {
            let mid = if sign == Sign::Positive {
                Repr::zero()
            } else {
                Repr::neg_zero()
            };
            (mid, Radius::ZERO)
        }
        Err(FpError::InfiniteInput) => {
            debug_assert!(false, "callers must special-case infinite midpoints first");
            (Repr::zero(), Radius::ZERO)
        }
        Err(FpError::OutOfDomain | FpError::Indeterminate) => {
            debug_assert!(false, "not produced by add/sub/mul/div/fma");
            (Repr::zero(), Radius::ZERO)
        }
        Err(FpError::ZivRetryLimitExceeded) => {
            // dashu-float's documented contract: the Ziv loop provably terminates, so exhausting
            // the retry cap can only mean a radius-bound bug upstream. Defensive regardless: the
            // whole-line ball stays sound, where a `(0 ± 0)` would claim exactness. (The other
            // unreachable arms are prevented by the documented caller contract — infinite inputs
            // are pre-filtered — so they keep the plain fallback.)
            debug_assert!(false, "ZivRetryLimitExceeded: a dashu-float Ziv radius bound is buggy");
            (Repr::zero(), Radius::INFINITY)
        }
    }
}

/// `dashu_float`'s midpoint-result type for base-2 round-toward-zero arithmetic.
type FpResult = dashu_float::FpResult<FBig<Zero, 2>>;

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::ibig;

    /// Test-only ball from a primitive literal: `ball!(ibig!(7))` == the exact ball `[7 ± 0]`
    /// (local ergonomics helper, not public API).
    macro_rules! ball {
        ($e:expr) => {
            Ball::from_int($e)
        };
    }

    /// Exact integer ball `n`.
    fn iball(n: i64) -> Ball {
        Ball::from_int(IBig::from(n))
    }

    /// A ball centered at `mid` with radius `2^e`.
    fn ball_with_rad(mid: i64, e: isize) -> Ball {
        Ball {
            mid: Repr::new(IBig::from(mid), 0),
            rad: Radius::from_pow2(e),
        }
    }

    /// Expected integer-valued midpoint, for value (not raw-significand) comparison. `Repr::new`
    /// normalizes away trailing zero bits, so two equal values share one canonical form.
    fn rval(n: i64) -> Repr<2> {
        Repr::new(IBig::from(n), 0)
    }

    #[test]
    fn construction_round_trips() {
        let x = Ball::from_int(ibig!(7));
        assert_eq!(x.midpoint().significand(), &ibig!(7));
        assert!(x.radius().is_zero());
        assert!(x.is_exact());
        assert!(x.is_int());

        // from_f64: finite values are exact
        let h = Ball::from_f64(2.5);
        assert!(h.is_exact());
        assert_eq!(h.midpoint().exponent(), -1); // 2.5 = 5·2^-1
        assert_eq!(h.midpoint().significand(), &ibig!(5));

        // from_fbig carries only the value (10 = 0b1010, normalizes to 5·2^1)
        let f = FBig::<Zero, 2>::from_parts(ibig!(10), 0);
        assert_eq!(*Ball::from_fbig(f).midpoint(), rval(10));
    }

    #[test]
    fn constants_are_what_they_claim() {
        assert!(Ball::ZERO.is_zero());
        assert!(Ball::ZERO.is_exact());
        assert_eq!(Ball::ONE.midpoint().significand(), &ibig!(1));
        assert_eq!(Ball::NEG_ONE.midpoint().significand(), &ibig!(-1));
        assert!(Ball::POSITIVE_INFINITY.midpoint().is_infinite());
        assert_eq!(Ball::POSITIVE_INFINITY.midpoint().sign(), Sign::Positive);
        assert_eq!(Ball::NEGATIVE_INFINITY.midpoint().sign(), Sign::Negative);
        assert!(Ball::INDETERMINATE.radius().is_infinite());
        assert!(Ball::INDETERMINATE.midpoint().significand().is_zero());

        // UNIT_INTERVAL = [0, 1]: lower = 0, upper = 1
        let u = Ball::UNIT_INTERVAL;
        assert_eq!(u.lo_repr(), Repr::zero());
        assert_eq!(u.hi_repr(), Repr::one());
    }

    #[test]
    fn from_f64_specials() {
        assert!(Ball::from_f64(f64::INFINITY).midpoint().is_infinite());
        assert_eq!(
            Ball::from_f64(f64::INFINITY).midpoint().sign(),
            Sign::Positive
        );
        assert!(Ball::from_f64(f64::NEG_INFINITY).midpoint().is_infinite());
        // NaN has no real value → the whole-line ball
        assert!(Ball::from_f64(f64::NAN).radius().is_infinite());
    }

    #[test]
    fn indeterminate_contains_everything() {
        let top = Ball::INDETERMINATE;
        for n in [0, 1, -1, 7, -123456789] {
            let z = iball(n);
            assert!(top.contains_zero() || n != 0); // always contains 0
            assert!(repr_bracketed(&top.lo_repr(), &z.mid, &top.hi_repr()));
        }
        assert!(!Ball::POSITIVE_INFINITY.is_finite());
    }

    #[test]
    fn predicates_on_a_table() {
        // exact positive / negative
        assert!(iball(5).is_positive());
        assert!(iball(5).is_nonnegative());
        assert!(!iball(5).is_zero());
        assert!(iball(-3).is_negative());
        assert!(iball(-3).is_nonpositive());

        // a ball straddling 0 is none of the proven signs
        let straddle = ball_with_rad(5, 2); // [5 ± 4] contains 1..9, but also [5±4] doesn't contain 0
        assert!(!straddle.contains_zero()); // |5| > 4
        assert!(straddle.is_positive()); // 5 - 4 = 1 > 0
        let straddle0 = ball_with_rad(3, 2); // [3 ± 4] contains 0
        assert!(straddle0.contains_zero());
        assert!(!straddle0.is_positive());
        assert!(!straddle0.is_negative());

        // exact zero
        assert!(iball(0).is_zero());
        assert!(iball(0).contains_zero());
        assert!(iball(0).is_nonnegative());
        assert!(iball(0).is_nonpositive());
    }

    #[test]
    fn endpoints_and_bounds() {
        // [3 ± 1] → lower 2, upper 4 (values; significands normalize away trailing zeros)
        let b = ball_with_rad(3, 0);
        assert_eq!(b.lo_repr(), rval(2));
        assert_eq!(b.hi_repr(), rval(4));

        // exact ball: endpoints == midpoint
        let e = iball(7);
        assert_eq!(e.lo_repr(), rval(7));
        assert_eq!(e.hi_repr(), rval(7));

        // whole line: endpoints ±∞
        let top = Ball::INDETERMINATE;
        assert!(top.lo_repr().is_infinite());
        assert!(top.hi_repr().is_infinite());
        assert_eq!(top.lo_repr().sign(), Sign::Negative);
        assert_eq!(top.hi_repr().sign(), Sign::Positive);

        // point infinities
        assert!(Ball::POSITIVE_INFINITY.lo_repr().is_infinite());
        assert_eq!(Ball::POSITIVE_INFINITY.hi_repr().sign(), Sign::Positive);
    }

    #[test]
    fn bits_and_accuracy() {
        let x = iball(7); // 111₂
        assert_eq!(x.bits(), 3);
        assert!(x.rel_accuracy_bits() > (1 << 30)); // exact → huge accuracy
        assert!(x.rel_error_bits() < -(1 << 30));

        // [1 ± 1]: rad ≈ |mid| → ~0 accuracy bits
        let y = ball_with_rad(1, 0);
        assert!(y.rel_accuracy_bits() <= 1);

        // [1 ± 2]: rad > |mid| → negative accuracy
        let z = Ball {
            mid: Repr::one(),
            rad: Radius::from_u64(2),
        };
        assert!(z.rel_accuracy_bits() < 0);
    }

    #[test]
    fn add_error_grows_radius() {
        let x = iball(3);
        let y = x.add_error(Radius::from_u64(2));
        assert!(!y.is_exact());
        assert_eq!(y.hi_repr().significand(), &ibig!(5)); // 3 + 2
        assert_eq!(y.lo_repr().significand(), &ibig!(1)); // 3 - 2
    }

    #[test]
    fn trim_drops_surplus_midpoint_bits() {
        // 1.0 stored with a many-bit significand, plus a radius that dwarfs its low bits.
        // Midpoint 2^40 with radius 2^10: accuracy ≈ 30, bits ≈ 1 (after normalization) — exercise
        // the "round midpoint down" branch with a many-bit significand.
        let mid = Repr::new(ibig!(1099511627777), -40); // (2^40 + 1)·2^-40 ≈ 1.00000000000091
        let x = Ball {
            mid,
            rad: Radius::from_pow2(-10),
        };
        let t = x.trim();
        // the trimmed ball still encloses 1 and has a radius at least as large
        assert!(repr_bracketed(&t.lo_repr(), &Repr::one(), &t.hi_repr()));

        // exact ball is unchanged by trim
        let e = iball(123);
        assert_eq!(e.trim().midpoint().significand(), &ibig!(123));

        // a ball whose radius swamps its midpoint collapses toward [0 ± …]
        let swamp = Ball {
            mid: Repr::one(),
            rad: Radius::from_pow2(100),
        };
        let s = swamp.trim();
        assert!(s.midpoint().significand().is_zero()); // midpoint → 0
    }

    #[test]
    fn display_forms() {
        // decimal Display (Stage 12): an exact ball shows n digits, no radius
        assert_eq!(format!("{}", iball(7)), "7.00000");
        assert_eq!(format!("{:#}", iball(7)), "7.00000");
        assert_eq!(format!("{:.3}", iball(7)), "7.00");
        let dbg = format!("{:?}", iball(7));
        assert!(dbg.contains("Ball") && dbg.contains("mid") && dbg.contains("rad"));
    }

    // keep the helper macro referenced in case future tests move out of this module
    #[test]
    fn ball_macro_smoke() {
        let b = ball!(ibig!(42));
        assert_eq!(*b.midpoint(), rval(42)); // 42 = 21·2^1 after normalization
    }
}
