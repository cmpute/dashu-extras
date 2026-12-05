//! The complex-ball type [`CBall { re, im }`] — a pair of real balls, the *rectangle model*:
//! the set `{x + i·y : x ∈ re, y ∈ im}`.
//!
//! Every operation is composed through the existing real-ball operations (the complex product's
//! four tracked products, the componentwise add, …), so radius propagation and special values
//! (`±∞` midpoints, the whole-line [`Ball::INDETERMINATE`]) inherit real-ball semantics
//! mechanically. The one dedicated kernel is [`CBall::inv`] (in `div.rs`), a dedicated
//! implementation rather than a composition — a composed `‖z‖²` ball can dip below zero through
//! its radius and wash a legitimately bounded reciprocal out to the whole plane.
//!
//! The transcendentals (Stage 11) compose the same way — `e^{x+iy} = e^x(cos y + i·sin y)`,
//! `log z = (ln‖z‖, arg z)`, the Kahan `asin`/`acos` forms, the double-angle `tan`, and the
//! `±i`-rotation hyperbolic family. Where a composed ball's lower endpoint is
//! correlation-blind (a fold can push a pointwise-positive quantity across zero), the division
//! uses a **proven** rectangle minimum instead: `√(dx² + dy²)` for `log`'s modulus, the exact
//! `min (|z| ± x)/2` in `sqrt`, and `min cos 2x + min cosh 2y` in `tan` — the same discipline
//! as `sgn`. Deliberate asymmetries against the real surface:
//! [`CBall::nth_root`](crate::CBall::nth_root)
//! takes the principal branch (`(−8)^{1/3} = 1 + i√3`, where the real `nth_root` returns `±2` or
//! the whole line); `log` of an infinite midpoint is the whole plane (the argument is undefined —
//! no real `log(+∞) = +∞` point); `exp` of `+∞ + iy` has point-infinite components (no limit
//! exists); and `sqrt`/`rsqrt`/`log` of a rectangle touching the origin or the cut are the
//! whole plane (a lopsided tight enclosure for origin-touching `sqrt` inputs is a possible
//! future refinement).
//!
//! # No `NaN`
//!
//! Like [`Ball`], a complex ball has no `NaN`: "unknown" is the whole plane
//! [`CBall::INDETERMINATE`] (both axes whole-line), which every operation propagates. Arithmetic
//! never returns a `Result`; it widens.

use crate::ball::Ball;
use core::fmt::{self, Display, Formatter};
use dashu_float::Repr;
use dashu_int::IBig;

/// A complex ball: the rectangle `{x + i·y : x ∈ re, y ∈ im}` — a pair of real balls.
///
/// This is the pair-of-real-balls shape (amended from an original flat four-field sketch):
/// the axis-aligned rectangle decomposes containment and overlap exactly, component by
/// component, and it is what lets `mul`/`sqr`/`inv` radii compose through the real-ball
/// propagation rules.
///
/// Precision is supplied **per operation** (a single `prec` rounds both midpoints), not stored.
/// Follows the crate's no-NaN model: an indeterminate form yields the whole plane
/// [`CBall::INDETERMINATE`], never a panic and never a `Result`.
///
/// Structural equality (`PartialEq`/`Eq`/`Hash`, derived) is componentwise; since `(re, im)`
/// uniquely determines the rectangle, structural equality *is* set-equality — sound for
/// `HashMap` keys and `assert_eq!`. There is deliberately **no `PartialOrd`**: ℂ admits no order
/// compatible with its field structure, so none is defined for complex balls.
///
/// # Examples
///
/// ```
/// use dashu_ball::{Ball, CBall};
/// use dashu_macros::ibig;
///
/// let z = CBall::from_parts(Ball::from_int(ibig!(3)), Ball::from_int(ibig!(4)));
/// assert!(z.is_exact());
/// assert!(!z.is_real());               // the imaginary part is not exactly zero
/// assert!(z.abs(200).contains(&Ball::from_int(ibig!(5))));  // |3 + 4i| = 5
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CBall {
    /// The real axis as a ball.
    pub(crate) re: Ball,
    /// The imaginary axis as a ball.
    pub(crate) im: Ball,
}

impl CBall {
    // ========================================================================
    // Construction
    // ========================================================================

    /// Build a complex ball from its two axis balls.
    #[inline]
    pub const fn from_parts(re: Ball, im: Ball) -> CBall {
        CBall { re, im }
    }

    /// A complex ball on the real axis: `re + 0i` (an exact imaginary part).
    #[inline]
    pub const fn from_re(re: Ball) -> CBall {
        CBall { re, im: Ball::ZERO }
    }

    /// An exact complex ball enclosing the integer `n` on the real axis (`n + 0i`, `rad = 0`).
    #[inline]
    pub fn from_int(n: IBig) -> CBall {
        CBall::from_re(Ball::from_int(n))
    }

    /// An exact complex ball enclosing the `f64` `c` on the real axis.
    ///
    /// `±∞` yield the real-axis point infinities. `NaN` has no complex value either, so it maps
    /// to [`CBall::INDETERMINATE`] (the whole plane — *not* `{whole-line, 0}`, which would
    /// falsely claim the value lies on the real axis).
    pub fn from_f64(c: f64) -> CBall {
        let re = Ball::from_f64(c);
        if re.radius().is_infinite() {
            return CBall::INDETERMINATE; // NaN: the whole plane, not {whole-line, 0}
        }
        CBall::from_re(re)
    }

    // ========================================================================
    // Constants
    // ========================================================================

    /// The exact complex zero — `0 + 0i`.
    pub const ZERO: CBall = CBall {
        re: Ball::ZERO,
        im: Ball::ZERO,
    };

    /// The exact complex one — `1 + 0i`.
    pub const ONE: CBall = CBall {
        re: Ball::ONE,
        im: Ball::ZERO,
    };

    /// The exact complex negative one — `−1 + 0i`.
    pub const NEG_ONE: CBall = CBall {
        re: Ball::NEG_ONE,
        im: Ball::ZERO,
    };

    /// The imaginary unit — `0 + 1i` (exact).
    pub const I: CBall = CBall {
        re: Ball::ZERO,
        im: Ball::ONE,
    };

    /// The whole plane — both axes whole-line. `dashu-ball`'s NaN-free "indeterminate" token for
    /// the complex type: it propagates through every operation and contains every finite point.
    pub const INDETERMINATE: CBall = CBall {
        re: Ball::INDETERMINATE,
        im: Ball::INDETERMINATE,
    };

    // ========================================================================
    // Accessors
    // ========================================================================

    /// Borrow the real-axis ball.
    #[inline]
    pub const fn re(&self) -> &Ball {
        &self.re
    }

    /// Borrow the imaginary-axis ball.
    #[inline]
    pub const fn im(&self) -> &Ball {
        &self.im
    }

    /// Borrow the real-axis midpoint.
    #[inline]
    pub const fn re_mid(&self) -> &Repr<2> {
        &self.re.mid
    }

    /// Borrow the imaginary-axis midpoint.
    #[inline]
    pub const fn im_mid(&self) -> &Repr<2> {
        &self.im.mid
    }

    /// Consume into `(re, im)`.
    #[inline]
    pub fn into_parts(self) -> (Ball, Ball) {
        (self.re, self.im)
    }

    /// The number of significant midpoint bits — the max over both axes. Returns `0` when both
    /// midpoints are infinite; this is also the operator-default precision basis.
    pub fn bits(&self) -> usize {
        self.re.bits().max(self.im.bits())
    }

    // ========================================================================
    // Predicates
    // ========================================================================

    /// `true` if the ball provably represents a real number — the imaginary part is *exactly*
    /// zero (midpoint `±0` and radius `0`).
    #[inline]
    pub fn is_real(&self) -> bool {
        self.im.is_zero()
    }

    /// `true` if both axis balls are exact.
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.re.is_exact() && self.im.is_exact()
    }

    /// `true` if both axes have finite midpoint and finite radius.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// `true` if this is exactly zero — both midpoints `±0` *and* both radii `0`.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }

    /// `true` if this is an exact integer on the real axis (imaginary part exactly zero, real
    /// part an exact integer).
    #[inline]
    pub fn is_int(&self) -> bool {
        self.im.is_zero() && self.re.is_int()
    }

    /// `true` if the rectangle contains the origin — both axis intervals contain `0`. This is the
    /// exact condition under which `1/z` (and `z/|z|`) is unbounded on the rectangle.
    #[inline]
    pub fn contains_zero(&self) -> bool {
        self.re.contains_zero() && self.im.contains_zero()
    }
}

// ============================================================================
// Display
// ============================================================================

impl Display for CBall {
    /// Structural form `([re] + i·[im])`, delegating to [`Ball`]'s decimal rendering (`fmt.rs`).
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "({} + i·{})", self.re, self.im)
    }
}

#[cfg(test)]
pub(crate) mod fixtures {
    //! Shared `CBall` test fixtures (test-only helpers, as functions). Not public
    //! API; imported by the per-op test modules via `use crate::cball::fixtures::*`.

    use crate::ball::Ball;
    use crate::cball::CBall;
    use crate::radius::Radius;
    use dashu_float::Repr;
    use dashu_int::IBig;

    /// Exact complex point `re + im·i`.
    pub(crate) fn icb(re: i64, im: i64) -> CBall {
        CBall::from_parts(
            Ball::from_int(IBig::from(re)),
            Ball::from_int(IBig::from(im)),
        )
    }

    /// A complex ball from its axis balls.
    pub(crate) fn cb(re: Ball, im: Ball) -> CBall {
        CBall::from_parts(re, im)
    }

    /// A real ball centered at `mid` with radius `2^e`.
    pub(crate) fn rball(mid: i64, e: isize) -> Ball {
        Ball {
            mid: Repr::new(IBig::from(mid), 0),
            rad: Radius::from_pow2(e),
        }
    }

    /// A complex ball with each axis centered at `mid` with radius `2^e`.
    pub(crate) fn cball_rad(re_mid: i64, re_e: isize, im_mid: i64, im_e: isize) -> CBall {
        cb(rball(re_mid, re_e), rball(im_mid, im_e))
    }

    /// Expected integer-valued midpoint, for value (not raw-significand) comparison.
    pub(crate) fn rval(n: i64) -> Repr<2> {
        Repr::new(IBig::from(n), 0)
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{cb, cball_rad, icb, rball, rval};
    use super::*;
    use dashu_macros::ibig;

    #[test]
    fn construction_round_trips() {
        let z = icb(3, 4);
        // value comparison — `Repr::new` normalizes away trailing zero bits (4 = 1·2²)
        assert_eq!(*z.re_mid(), rval(3));
        assert_eq!(*z.im_mid(), rval(4));
        assert!(z.re().radius().is_zero() && z.im().radius().is_zero());
        assert!(z.is_exact());

        // from_re puts an exact zero on the imaginary axis
        let r = CBall::from_re(rball(5, 0));
        assert!(r.im().is_zero());
        assert!(r.is_real());

        // into_parts round-trips
        let (re, im) = z.clone().into_parts();
        assert_eq!(cb(re, im), z);

        // re_mid/im_mid are the axis midpoints
        assert_eq!(z.re_mid(), z.re().midpoint());
        assert_eq!(z.im_mid(), z.im().midpoint());
    }

    #[test]
    fn constants_are_what_they_claim() {
        assert!(CBall::ZERO.is_zero());
        assert!(CBall::ZERO.is_real());
        assert_eq!(CBall::ONE, icb(1, 0));
        assert_eq!(CBall::NEG_ONE, icb(-1, 0));
        assert_eq!(CBall::I, icb(0, 1));
        assert!(!CBall::I.is_real());
        assert!(CBall::INDETERMINATE.re().radius().is_infinite());
        assert!(CBall::INDETERMINATE.im().radius().is_infinite());
        assert!(CBall::INDETERMINATE.contains_zero());
    }

    #[test]
    fn from_f64_specials() {
        // finite f64: exact, on the real axis
        let h = CBall::from_f64(2.5);
        assert!(h.is_exact() && h.is_real());
        assert_eq!(h.re_mid().significand(), &ibig!(5)); // 2.5 = 5·2^-1
        // ±∞: real-axis point infinities
        assert!(CBall::from_f64(f64::INFINITY).re_mid().is_infinite());
        assert!(CBall::from_f64(f64::INFINITY).is_real());
        // NaN has no complex value → the whole plane (not {whole-line, 0}, which would claim
        // realness)
        let nan = CBall::from_f64(f64::NAN);
        assert_eq!(nan, CBall::INDETERMINATE);
    }

    #[test]
    fn predicates_on_a_table() {
        assert!(icb(3, 4).is_exact());
        assert!(!cb(rball(3, 0), Ball::ZERO).is_exact());
        assert!(icb(3, 4).is_finite());
        assert!(!cb(rball(3, 0), Ball::INDETERMINATE).is_finite());
        assert!(!icb(3, 4).is_zero());

        // is_real: only an exactly-zero imaginary part counts
        assert!(icb(3, 0).is_real());
        assert!(!cb(rball(3, 0), rball(0, -5)).is_real()); // im = [0 ± 2^-5]

        // is_int: real axis + exact integer
        assert!(icb(7, 0).is_int());
        assert!(!icb(7, 1).is_int());
        assert!(!cb(rball(7, 0), rball(0, -100)).is_int()); // im inexact → not real
        assert!(!cb(rball(7, -1), Ball::ZERO).is_int()); // 7 ± 1/2 is no integer

        // contains_zero: the rectangle contains the origin iff BOTH axes contain 0
        assert!(cball_rad(0, 0, 0, 0).contains_zero());
        assert!(cball_rad(1, 1, 0, 0).contains_zero()); // [1 ± 2] × [0 ± 1] — both straddle
        // re straddles 0 but im does not ⇒ the rectangle avoids the origin (the `inv` gate's
        // fine print: "contains the origin" needs both axes, not either)
        assert!(!cb(rball(0, 0), rball(5, 0)).contains_zero());
    }

    #[test]
    fn bits_and_display() {
        // bits = max over the axes (significant-bit counts, so 2^k counts as one bit)
        assert_eq!(icb(3, 4).bits(), 2); // 3 = 11₂
        assert_eq!(cb(rball(3, 20), Ball::ZERO).bits(), 2); // 3·2^20 → significand 3
        // an infinite midpoint contributes 0
        assert_eq!(
            cb(Ball::POSITIVE_INFINITY, rball(1, 20)).bits(),
            rball(1, 20).bits()
        );
        assert_eq!(CBall::INDETERMINATE.bits(), 0);

        // the axes render in decimal through Ball's Display
        let s = format!("{}", icb(3, 4));
        assert!(s.starts_with('(') && s.contains('+') && s.contains('i'));
        let dbg = format!("{:?}", icb(3, 4));
        assert!(dbg.contains("CBall") && dbg.contains("re") && dbg.contains("im"));
    }
}
