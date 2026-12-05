//! Comparison and set operations on [`Ball`](crate::Ball).
//!
//! Two notions of equality coincide here: structural equality (same midpoint `Repr` + same `Radius`)
//! *is* set-equality, because `(mid, rad)` uniquely determines the interval `[mid ± rad]`. So the
//! standard [`PartialEq`]/[`Eq`]/[`Hash`] traits are structural, and `assert_eq!` / `HashMap` keys
//! work on any ball.
//!
//! The *order* on intervals, by contrast, is only partial: [`PartialOrd`] returns `Some(Less)` /
//! `Some(Greater)` only when one ball lies strictly clear of the other (proven), `Some(Equal)` for
//! the same interval, and `None` when they overlap without coinciding (indeterminate); a total
//! `Ord` on intervals would be meaningless, so none is provided.
//!
//! Containment, overlap, union, and intersection are computed from the **exact** interval
//! endpoints [`Ball::lo_repr`] / [`Ball::hi_repr`] (`mid ± rad` is dyadic, hence exact), so every
//! result is exact too.
//!
//! For the complex ball [`CBall`], containment and overlap decompose exactly along the two axes
//! (axis-aligned rectangles), and there is no order at all: ℂ admits no order compatible with its
//! field structure, so `CBall` implements neither [`PartialOrd`] nor [`Ord`] — only the structural
//! (derived) equality, which is likewise set-equality for rectangles.

use crate::ball::Ball;
use crate::cball::CBall;
use crate::radius::Radius;
use core::cmp::Ordering;
use core::hash::{Hash, Hasher};
use dashu_float::round::mode::{Down, Up};
use dashu_float::{Context, FBig, Repr};
use dashu_int::IBig;

impl Ball {
    /// The exact lower endpoint `mid − rad`.
    ///
    /// `−∞` for an infinite-radius (whole-line) ball.
    #[inline]
    pub fn lower_bound(&self) -> Repr<2> {
        self.lo_repr()
    }

    /// The exact upper endpoint `mid + rad`.
    ///
    /// `+∞` for an infinite-radius (whole-line) ball.
    #[inline]
    pub fn upper_bound(&self) -> Repr<2> {
        self.hi_repr()
    }

    /// `true` iff this ball's interval contains the point `p`.
    pub fn contains_point(&self, p: &Repr<2>) -> bool {
        crate::ball::repr_bracketed(&self.lo_repr(), p, &self.hi_repr())
    }

    /// `true` iff this ball's interval contains all of `other`'s:
    /// `[lo_self, hi_self] ⊇ [lo_other, hi_other]`.
    pub fn contains(&self, other: &Ball) -> bool {
        // lo_self ≤ lo_other  AND  hi_other ≤ hi_self
        self.lo_repr().cmp(&other.lo_repr()) != Ordering::Greater
            && other.hi_repr().cmp(&self.hi_repr()) != Ordering::Greater
    }

    /// `true` iff the two intervals meet (share at least one point) —
    /// `max(lo) ≤ min(hi)` on the exact endpoints.
    pub fn overlaps(&self, other: &Ball) -> bool {
        // NOT (self entirely left of other) AND NOT (self entirely right of other)
        self.hi_repr().cmp(&other.lo_repr()) != Ordering::Less
            && other.hi_repr().cmp(&self.lo_repr()) != Ordering::Less
    }

    /// The smallest ball enclosing both `self` and `other`.
    ///
    /// A union spanning a half-line (one endpoint `±∞`) or the whole line is over-approximated as
    /// [`Ball::INDETERMINATE`] (`[−∞, +∞]`) — there is no finite `(mid, rad)` for a
    /// half-line, so the whole line is the sound enclosing ball.
    pub fn union(&self, other: &Ball) -> Ball {
        if self.rad.is_infinite() || other.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        let lo = Repr::min(self.lo_repr(), other.lo_repr());
        let hi = Repr::max(self.hi_repr(), other.hi_repr());
        from_interval(lo, hi)
    }

    /// The intersection `self ∩ other`, or [`None`] if the intervals are disjoint.
    pub fn intersection(&self, other: &Ball) -> Option<Ball> {
        if !self.overlaps(other) {
            return None;
        }
        let lo = Repr::max(self.lo_repr(), other.lo_repr());
        let hi = Repr::min(self.hi_repr(), other.hi_repr());
        Some(from_interval(lo, hi))
    }

    /// If this ball contains exactly one integer, return it; otherwise [`None`].
    ///
    /// That happens iff `ceil(lo) == floor(hi)` on the exact endpoints — the interval pins a
    /// single integer. A non-finite ball, or one spanning multiple integers (or none), yields
    /// [`None`].
    pub fn get_unique_int(&self) -> Option<IBig> {
        if !self.is_finite() {
            return None;
        }
        let lo = self.lo_repr();
        let hi = self.hi_repr();
        let n_lo = ceil_repr(&lo);
        let n_hi = floor_repr(&hi);
        if n_lo == n_hi { Some(n_lo) } else { None }
    }

    /// The certified integer floor: the unique `n` with `n ≤ x < n + 1` for every value
    /// `x` in the ball, or [`None`] when the enclosure does not determine it.
    ///
    /// That happens iff `floor(lo) == floor(hi)` on the exact endpoints — the interval lies
    /// within one unit interval `[n, n + 1)`. (An exact ball at the integer `n` qualifies:
    /// both endpoints floor to `n`.) An interval straddling an integer boundary, spanning
    /// several unit intervals, or non-finite yields [`None`].
    pub fn floor(&self) -> Option<IBig> {
        if !self.is_finite() {
            return None;
        }
        let n_lo = floor_repr(&self.lo_repr());
        let n_hi = floor_repr(&self.hi_repr());
        if n_lo == n_hi { Some(n_lo) } else { None }
    }

    /// Whether the midpoint can be correctly rounded to `prec` bits given the radius
    /// (conservative form).
    ///
    /// True for an exact ball; otherwise requires the relative accuracy `ARF_EXP(mid) −
    /// MAG_EXP(rad)` to exceed `prec` (so the radius is below half a target ulp). This is a sound
    /// *sufficient* condition — a sticky-bit decision could return `true` in a few more
    /// boundary cases.
    pub fn can_round(&self, prec: usize) -> bool {
        if !self.is_finite() {
            return false;
        }
        if self.rad.is_zero() {
            return true;
        }
        if self.mid.significand().is_zero() {
            return false; // midpoint is ±0 — no significant bits to round
        }
        let arf_exp = self.mid.exponent() as i128 + self.mid.digits() as i128;
        arf_exp - self.rad.exponent() as i128 > prec as i128
    }
}

impl CBall {
    /// `true` iff this rectangle contains all of `other`'s — componentwise containment
    /// `[re_self, im_self] ⊇ [re_other, im_other]` (exact: containment of axis-aligned
    /// rectangles decomposes along the axes).
    pub fn contains(&self, other: &CBall) -> bool {
        self.re.contains(&other.re) && self.im.contains(&other.im)
    }

    /// `true` iff the two rectangles meet (share at least one point) — componentwise overlap.
    pub fn overlaps(&self, other: &CBall) -> bool {
        self.re.overlaps(&other.re) && self.im.overlaps(&other.im)
    }
}

// ============================================================================
// The partial order on intervals (proven comparisons only)
// ============================================================================

impl PartialOrd for Ball {
    /// `Some(Less)` / `Some(Greater)` only when one ball lies strictly clear of the other;
    /// `Some(Equal)` for the same interval; `None` when they overlap without coinciding.
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.mid == other.mid && self.rad == other.rad {
            return Some(Ordering::Equal);
        }
        // disjoint intervals are provably ordered by their midpoints (a disjoint pair satisfies
        // hi_low < lo_high, hence mid_low < mid_high); overlapping pairs are indeterminate.
        if self.overlaps(other) {
            None
        } else {
            Some(self.mid.cmp(&other.mid))
        }
    }
}

// ============================================================================
// Structural equality (== set-equality): derive PartialEq/Eq, hand-written Hash
// ============================================================================

impl PartialEq for Ball {
    /// Structural equality: same midpoint value and same radius. Since `(mid, rad)` uniquely
    /// determines `[mid ± rad]`, this *is* set-equality (so `HashMap`/`assert_eq!` are sound).
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.mid == other.mid && self.rad == other.rad
    }
}

impl Eq for Ball {}

impl Hash for Ball {
    /// Hash consistent with [`PartialEq`] (which delegates to `Repr`'s value-equality: `+0` and
    /// `-0` compare equal, same-sign infinities compare equal). Two structurally equal balls always
    /// hash the same.
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_repr(&self.mid, state);
        self.rad.hash(state);
    }
}

// ============================================================================
// Helpers
// ============================================================================

/// The smallest ball enclosing the interval `[lo, hi]` (assumed `lo ≤ hi`). `mid = (lo+hi)/2`
/// exact; `rad = (hi−lo)/2` rounded up to a [`Radius`]. A span touching `±∞` yields
/// [`Ball::INDETERMINATE`] (no finite ball encloses a half-line except the whole line).
fn from_interval(lo: Repr<2>, hi: Repr<2>) -> Ball {
    if lo.is_infinite() || hi.is_infinite() {
        return Ball::INDETERMINATE;
    }
    // mid = (lo + hi) / 2 — exact (dyadic).
    let (s, e) = (&lo + &hi).into_parts();
    let mid = Repr::new(s, e - 1);
    // rad = (hi − lo) / 2 — exact difference (≥ 0), rounded up to a Radius, then halved.
    let diff = &hi - &lo;
    let rad = Radius::from_repr(&diff).mul_pow2(-1);
    Ball { mid, rad }
}

/// Hash a [`Repr`] consistently with its value-equality: nonzero values hash
/// `(significand, exponent)`; `±0` hash the same token; infinities hash by sign.
fn hash_repr<H: Hasher>(mid: &Repr<2>, state: &mut H) {
    if mid.significand().is_zero() {
        if mid.is_infinite() {
            0u8.hash(state);
            mid.sign().hash(state);
        } else {
            // +0 and -0 are equal as values — hash identically
            1u8.hash(state);
        }
    } else {
        2u8.hash(state);
        mid.significand().hash(state);
        mid.exponent().hash(state);
    }
}

/// `⌈v⌉` — the smallest integer `≥ v` (round toward +∞).
fn ceil_repr(v: &Repr<2>) -> IBig {
    FBig::<Up, 2>::from_repr(v.clone(), Context::new(0))
        .to_int()
        .value()
}

/// `⌊v⌋` — the largest integer `≤ v` (round toward −∞).
pub(crate) fn floor_repr(v: &Repr<2>) -> IBig {
    FBig::<Down, 2>::from_repr(v.clone(), Context::new(0))
        .to_int()
        .value()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::Sign;
    use dashu_int::IBig;
    use dashu_macros::ibig;
    use std::collections::HashSet;

    /// Exact integer ball `n`.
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

    /// Expected integer-valued midpoint.
    fn rval(n: i64) -> Repr<2> {
        Repr::new(IBig::from(n), 0)
    }

    #[test]
    fn partial_order_proven_and_indeterminate() {
        // disjoint: provably ordered
        assert_eq!(iball(1).partial_cmp(&iball(2)), Some(Ordering::Less));
        assert_eq!(iball(2).partial_cmp(&iball(1)), Some(Ordering::Greater));
        // equal: same interval
        assert_eq!(iball(3).partial_cmp(&iball(3)), Some(Ordering::Equal));
        // overlapping: indeterminate
        assert_eq!(ball_rad(0, 2).partial_cmp(&ball_rad(1, 2)), None); // [-2,2] vs [-1,3]
        // same midpoint, different radius (one contains the other): indeterminate
        assert_eq!(ball_rad(5, 1).partial_cmp(&ball_rad(5, 2)), None);
        // disjoint balls whose midpoints still order correctly across a gap
        assert_eq!(
            ball_rad(0, 0).partial_cmp(&ball_rad(10, 0)),
            Some(Ordering::Less)
        ); // {0} vs {10}
    }

    #[test]
    fn structural_eq_is_set_eq() {
        assert_eq!(iball(7), iball(7));
        assert_ne!(iball(7), iball(8));
        assert_eq!(ball_rad(3, 1), ball_rad(3, 1));
        assert_ne!(ball_rad(3, 1), ball_rad(3, 2));
        // +0 and -0 midpoints compare equal (value equality)
        let pos0 = Ball::ZERO;
        let neg0 = Ball {
            mid: Repr::neg_zero(),
            rad: Radius::ZERO,
        };
        assert_eq!(pos0, neg0);
    }

    #[test]
    fn hash_matches_eq() {
        // equal balls hash the same (the Hash/Eq contract), including the +0/-0 case
        let mut a = HashSet::new();
        a.insert(Ball::ZERO);
        a.insert(Ball {
            mid: Repr::neg_zero(),
            rad: Radius::ZERO,
        });
        assert_eq!(a.len(), 1, ":+0 and -0 must collapse under Hash+Eq");

        let mut b = HashSet::new();
        b.insert(ball_rad(3, 1));
        b.insert(ball_rad(3, 1)); // duplicate
        b.insert(ball_rad(3, 2)); // distinct
        assert_eq!(b.len(), 2);

        // infinities hash distinctly by sign
        let mut c = HashSet::new();
        c.insert(Ball::POSITIVE_INFINITY);
        c.insert(Ball::NEGATIVE_INFINITY);
        c.insert(Ball::INDETERMINATE);
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn contains_and_point() {
        let big = ball_rad(0, 3); // [0 ± 8] = [-8, 8]
        assert!(big.contains(&iball(2)));
        assert!(big.contains(&iball(0)));
        assert!(big.contains(&iball(4))); // 4 ∈ [-8, 8]
        assert!(!big.contains(&iball(10))); // 10 > 8
        assert!(big.contains_point(&rval(1)));
        assert!(!big.contains_point(&rval(10)));
        // INDETERMINATE contains every finite ball
        assert!(Ball::INDETERMINATE.contains(&iball(12345)));
        assert!(Ball::INDETERMINATE.contains_point(&rval(-99)));
        // a finite ball does not contain the whole line
        assert!(!big.contains(&Ball::INDETERMINATE));
        // nested containment
        assert!(ball_rad(0, 5).contains(&ball_rad(0, 3)));
        assert!(!ball_rad(0, 3).contains(&ball_rad(0, 5)));
    }

    #[test]
    fn overlaps_table() {
        assert!(ball_rad(0, 1).overlaps(&ball_rad(1, 1))); // [-2,2] & [-1,3]
        assert!(!ball_rad(0, 1).overlaps(&ball_rad(5, 1))); // [-2,2] & [3,7]
        assert!(ball_rad(0, 1).overlaps(&ball_rad(4, 1))); // touch at 2: [-2,2] & [2,6]
        assert!(iball(7).overlaps(&iball(7)));
        assert!(!iball(7).overlaps(&iball(8)));
        // INDETERMINATE overlaps everything finite
        assert!(Ball::INDETERMINATE.overlaps(&iball(0)));
    }

    #[test]
    fn union_endpoints_and_whole_line() {
        // union of [-1,3] and [3,7]: smallest enclosing = [-1,7]
        let u = ball_rad(1, 1).union(&ball_rad(5, 1));
        assert!(u.contains(&iball(0)));
        assert!(u.contains(&iball(6)));
        assert!(u.rad.cmp_pow2(1) != Ordering::Less); // rad ≥ 4 ≥ 2
        // overlapping union stays tight: [-1,3] ∪ [0,4] = [-1,4]
        let o = ball_rad(1, 1).union(&ball_rad(2, 1));
        assert!(o.contains(&iball(0)));
        assert!(o.contains(&iball(3)));
        assert!(o.contains(&iball(4))); // closed interval: endpoint 4 included
        assert!(!o.contains(&iball(5)));
        // union with the whole line is the whole line
        assert!(ball_rad(0, 1).union(&Ball::INDETERMINATE).rad.is_infinite());
        // point +∞ unioned with a finite ball → whole line (half-line over-bound)
        assert!(iball(5).union(&Ball::POSITIVE_INFINITY).rad.is_infinite());
    }

    #[test]
    fn intersection_disjoint_and_nested() {
        // disjoint → None
        assert_eq!(ball_rad(0, 1).intersection(&ball_rad(5, 1)), None); // [-2,2] vs [3,7]
        // touching at a point: [-2,2] ∩ [2,6] = {2}
        let touch = ball_rad(0, 1).intersection(&ball_rad(4, 1)).unwrap();
        assert_eq!(touch.get_unique_int(), Some(ibig!(2)));
        assert!(touch.is_exact() || touch.rad.cmp_pow2(0) == Ordering::Less);
        // nested: [0 ± 32] ∩ [0 ± 2] = [-2, 2]
        let nest = ball_rad(0, 5).intersection(&ball_rad(0, 1)).unwrap();
        assert!(nest.contains(&iball(1)));
        assert!(nest.contains(&iball(2))); // endpoint included
        assert!(!nest.contains(&iball(3)));
        // whole line ∩ [1,5] = [1,5]
        let cut = Ball::INDETERMINATE.intersection(&ball_rad(3, 1)).unwrap();
        assert!(cut.contains(&iball(3)));
        assert!(cut.contains(&iball(5))); // endpoint included
        assert!(!cut.contains(&iball(6)));
    }

    #[test]
    fn get_unique_int_cases() {
        // exact integer
        assert_eq!(iball(7).get_unique_int(), Some(ibig!(7)));
        // exact non-integer (e.g. 5/2) → None
        let half = Ball::from_f64(2.5);
        assert_eq!(half.get_unique_int(), None);
        // [5 ± 0.5] = [4.5, 5.5] pins exactly 5
        assert_eq!(ball_rad(5, -1).get_unique_int(), Some(ibig!(5)));
        // [5 ± 2] = [3, 7] spans several integers → None
        assert_eq!(ball_rad(5, 1).get_unique_int(), None);
        // [0.1, 0.2] pins no integer → None
        let frac = Ball {
            mid: Repr::new(ibig!(3), -4), // 3·2^-4 = 0.1875
            rad: Radius::from_pow2(-4),
        };
        assert_eq!(frac.get_unique_int(), None);
        // non-finite → None
        assert_eq!(Ball::INDETERMINATE.get_unique_int(), None);
        assert_eq!(Ball::POSITIVE_INFINITY.get_unique_int(), None);
    }

    #[test]
    fn can_round_behaviour() {
        // exact ball can always be rounded
        assert!(iball(7).can_round(53));
        // a tight ball can be rounded to modest precision
        let tight = Ball {
            mid: Repr::one(),
            rad: Radius::from_pow2(-60),
        };
        assert!(tight.can_round(53));
        assert!(!tight.can_round(70)); // not enough accuracy for 70 bits
        // a wide ball cannot be rounded
        let wide = ball_rad(1, 0); // [0, 2]
        assert!(!wide.can_round(10));
        // non-finite → false
        assert!(!Ball::INDETERMINATE.can_round(10));
    }

    #[test]
    fn bounds_are_exact_endpoints() {
        let b = ball_rad(3, 0); // [3 ± 1] = [2, 4]
        assert_eq!(b.lower_bound(), rval(2));
        assert_eq!(b.upper_bound(), rval(4));
        let top = Ball::INDETERMINATE;
        assert!(top.lower_bound().is_infinite());
        assert_eq!(top.lower_bound().sign(), Sign::Negative);
        assert_eq!(top.upper_bound().sign(), Sign::Positive);
    }

    // (Stage 5 comparison & set-operation tests live above.)
}
