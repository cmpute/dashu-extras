//! `num-order` integration: [`Ord`] on [`Radius`] and [`NumOrd`] comparisons for [`Radius`] and
//! [`Ball`] against the primitives, `IBig`/`UBig` and `FBig`/`Repr`.
//!
//! * [`Radius`] is genuinely totally ordered by value (normalized significands make the
//!   `(exponent, significand)` pair lexicographic — a bigger exponent is a bigger value since
//!   significands live in `[2^63, 2^64)`; the sentinels `0` and `+∞` sit at the ends). Its
//!   `NumOrd` comparisons against negative numbers are always `Greater`.
//! * [`Ball`] is a *set*: `num_partial_cmp` decides only under strict separation (`Some` when
//!   the whole interval lies on one side of the other value, `Some(Equal)` for the exact point,
//!   `None` when they overlap) — deliberately no total `Ord`.

use core::cmp::Ordering;

use num_order::NumOrd;

use crate::ball::Ball;
use crate::radius::Radius;

// ---------------------------------------------------------------------------
// Radius: NumOrd against the other numeric types (`Ord` on `Radius` itself already
// lives in `radius.rs` — the value ordering on normalized significands)
// ---------------------------------------------------------------------------

/// The exact value of a `Radius` compared against an `IBig`-valued quantity: `man·2^(exp−64)` vs
/// `n·2^k` — compare by shifting the smaller-exponent significand up (exact `IBig` arithmetic;
/// the `Radius` exponent fits `i64` and `k` is caller-bounded, the shifted magnitudes by the
/// significand sizes, both small here: a `Radius` has 64 significand bits).
fn radius_cmp_int(m: &Radius, n: &dashu_int::IBig, k: i128) -> Ordering {
    use dashu_int::IBig;
    if m.is_infinite() {
        return Ordering::Greater; // callers never see negative n here for the inf case
    }
    // m = man·2^em (em = exp − 64, the value-level exponent of the 64-bit significand);
    // the other side is n·2^k. Align by the exponent DIFFERENCE: man·2^em vs n·2^k
    // ⟺ man·2^(em−k) vs n.
    let man: IBig = IBig::from(m.significand());
    let diff = m.exponent() as i128 - 64 - k;
    let diff = diff.clamp(isize::MIN as i128, isize::MAX as i128) as isize;
    if diff >= 0 {
        (man << diff as usize).cmp(n)
    } else {
        man.cmp(&(n.clone() << (-diff) as usize))
    }
}

macro_rules! radius_num_ord_int {
    ($($t:ty),* $(,)?) => {$(
        impl NumOrd<$t> for Radius {
            fn num_partial_cmp(&self, other: &$t) -> Option<Ordering> {
                if *other < 0 {
                    return Some(Ordering::Greater); // a magnitude is ≥ 0
                }
                Some(radius_cmp_int(self, &dashu_int::IBig::from(*other), 0))
            }
        }
        impl NumOrd<Radius> for $t {
            fn num_partial_cmp(&self, other: &Radius) -> Option<Ordering> {
                other.num_partial_cmp(self).map(|o| o.reverse())
            }
        }
    )*};
}

radius_num_ord_int!(i8, i16, i32, i64, i128);

macro_rules! radius_num_ord_uint {
    ($($t:ty),* $(,)?) => {$(
        impl NumOrd<$t> for Radius {
            fn num_partial_cmp(&self, other: &$t) -> Option<Ordering> {
                Some(radius_cmp_int(self, &dashu_int::IBig::from(*other), 0))
            }
        }
        impl NumOrd<Radius> for $t {
            fn num_partial_cmp(&self, other: &Radius) -> Option<Ordering> {
                other.num_partial_cmp(self).map(|o| o.reverse())
            }
        }
    )*};
}

radius_num_ord_uint!(u8, u16, u32, u64, u128);

impl NumOrd<dashu_int::IBig> for Radius {
    fn num_partial_cmp(&self, other: &dashu_int::IBig) -> Option<Ordering> {
        if other.sign() == dashu_base::Sign::Negative {
            return Some(Ordering::Greater);
        }
        Some(radius_cmp_int(self, other, 0))
    }
}

impl NumOrd<Radius> for dashu_int::IBig {
    fn num_partial_cmp(&self, other: &Radius) -> Option<Ordering> {
        other.num_partial_cmp(self).map(|o| o.reverse())
    }
}

/// Compare against a nonnegative, finite `f64`'s exact dyadic value (its significand and
/// binary exponent are extracted from the bit pattern).
fn radius_cmp_f64(m: &Radius, v: f64) -> Ordering {
    debug_assert!(v.is_finite() && v >= 0.0);
    let raw = v.to_bits(); // sign bit is 0
    let (man, exp) = match raw {
        0 => (0u64, 0i64),
        r if r < (1 << 52) => (r, -1074i64), // subnormal
        r => {
            let biased = ((r >> 52) & 0x7ff) as i64;
            debug_assert_ne!(biased, 0x7ff); // finite + non-NaN
            ((r & ((1 << 52) - 1)) | (1 << 52), biased - 1075)
        }
    };
    radius_cmp_int(m, &dashu_int::IBig::from(man), exp as i128)
}

impl NumOrd<f64> for Radius {
    fn num_partial_cmp(&self, other: &f64) -> Option<Ordering> {
        if other.is_nan() {
            return None;
        }
        if *other < 0.0 {
            return Some(Ordering::Greater);
        }
        if other.is_infinite() {
            return Some(Ordering::Less);
        }
        Some(radius_cmp_f64(self, *other))
    }
}

impl NumOrd<Radius> for f64 {
    fn num_partial_cmp(&self, other: &Radius) -> Option<Ordering> {
        other.num_partial_cmp(self).map(|o| o.reverse())
    }
}

impl NumOrd<f32> for Radius {
    fn num_partial_cmp(&self, other: &f32) -> Option<Ordering> {
        // f32 → f64 is exact, so route through the f64 comparison
        Radius::num_partial_cmp(self, &(*other as f64))
    }
}

impl NumOrd<Radius> for f32 {
    fn num_partial_cmp(&self, other: &Radius) -> Option<Ordering> {
        other.num_partial_cmp(self).map(|o| o.reverse())
    }
}

// ---------------------------------------------------------------------------
// Ball: separation-only comparisons
// ---------------------------------------------------------------------------

/// An integer primitive as a base-2 `Repr` point (the `From` impls cover only the unsigned
/// primitives, so route through `IBig`).
fn repr_from_int<T>(v: T) -> dashu_float::Repr<2>
where
    dashu_int::IBig: From<T>,
{
    dashu_float::Repr::from(dashu_int::IBig::from(v))
}

/// The point-vs-ball comparison shared by every `Ball` `NumOrd` impl: `Some` only when the
/// value sits strictly clear of the interval, `Some(Equal)` for the exact point ball.
fn point_cmp_ball(repr: &dashu_float::Repr<2>, b: &Ball) -> Option<Ordering> {
    b.partial_cmp(&Ball::from_repr(repr.clone()))
}

macro_rules! ball_num_ord {
    ($($t:ty),* $(,)?) => {$(
        impl NumOrd<$t> for Ball {
            /// `Some` only under strict separation (or the exact point ball); `None` when the
            /// ball straddles the value — a ball is a *set* (see the module docs).
            fn num_partial_cmp(&self, other: &$t) -> Option<Ordering> {
                point_cmp_ball(&repr_from_int(*other), self)
            }
        }
        impl NumOrd<Ball> for $t {
            fn num_partial_cmp(&self, other: &Ball) -> Option<Ordering> {
                point_cmp_ball(&repr_from_int(*self), other).map(|o| o.reverse())
            }
        }
    )*};
}

ball_num_ord!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128);

macro_rules! ball_num_ord_float {
    ($($t:ty),* $(,)?) => {$(
        impl NumOrd<$t> for Ball {
            /// As the integer comparisons, but a `NaN` other is `None` (no order with `NaN`).
            fn num_partial_cmp(&self, other: &$t) -> Option<Ordering> {
                if other.is_nan() {
                    return None;
                }
                // every finite f32/f64 is dyadic; infinities map to the point balls
                let b = if other.is_infinite() {
                    if *other < 0.0 { Ball::NEGATIVE_INFINITY } else { Ball::POSITIVE_INFINITY }
                } else {
                    Ball::from_f64(*other as f64)
                };
                self.partial_cmp(&b)
            }
        }
        impl NumOrd<Ball> for $t {
            fn num_partial_cmp(&self, other: &Ball) -> Option<Ordering> {
                other.num_partial_cmp(self).map(|o| o.reverse())
            }
        }
    )*};
}

ball_num_ord_float!(f32, f64);

impl NumOrd<dashu_int::IBig> for Ball {
    fn num_partial_cmp(&self, other: &dashu_int::IBig) -> Option<Ordering> {
        point_cmp_ball(&dashu_float::Repr::from(other.clone()), self)
    }
}

impl NumOrd<Ball> for dashu_int::IBig {
    fn num_partial_cmp(&self, other: &Ball) -> Option<Ordering> {
        point_cmp_ball(&dashu_float::Repr::from(self.clone()), other).map(|o| o.reverse())
    }
}

impl<R: dashu_float::round::Round> NumOrd<dashu_float::FBig<R, 2>> for Ball {
    fn num_partial_cmp(&self, other: &dashu_float::FBig<R, 2>) -> Option<Ordering> {
        point_cmp_ball(&other.repr().clone(), self)
    }
}

impl<R: dashu_float::round::Round> NumOrd<Ball> for dashu_float::FBig<R, 2> {
    fn num_partial_cmp(&self, other: &Ball) -> Option<Ordering> {
        point_cmp_ball(&self.repr().clone(), other).map(|o| o.reverse())
    }
}

impl NumOrd<crate::radius::Radius> for Ball {
    /// The ball vs a magnitude (a nonnegative value): separation-only, like every `Ball`
    /// comparison — `Some(Equal)` when the ball is exactly the point `mag`'s value.
    fn num_partial_cmp(&self, other: &crate::radius::Radius) -> Option<Ordering> {
        point_cmp_ball(&crate::ball::radius_to_repr(other), self)
    }
}

impl NumOrd<Ball> for crate::radius::Radius {
    fn num_partial_cmp(&self, other: &Ball) -> Option<Ordering> {
        point_cmp_ball(&crate::ball::radius_to_repr(self), other).map(|o| o.reverse())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ball::Ball;
    use crate::radius::Radius;
    use dashu_macros::ibig;

    fn ball(mid: i64, rad_e: isize) -> Ball {
        Ball::from_parts(
            dashu_float::Repr::new(dashu_int::IBig::from(mid), 0),
            Radius::from_pow2(rad_e),
        )
    }

    #[test]
    fn radius_total_order() {
        let mut v = vec![
            Radius::ZERO,
            Radius::from_f64(1e-300),
            Radius::from_f64(0.5),
            Radius::ONE,
            Radius::from_f64(1.5),
            Radius::from_f64(2.0),
            Radius::from_f64(1e300),
            Radius::INFINITY,
        ];
        let sorted = v.clone();
        v.sort();
        assert_eq!(v, sorted, "Radius's Ord must be monotone in value");
        // a dense manual check against f64 references (round-up stays in the same binade order)
        let mut prev: Option<f64> = None;
        for m in &sorted[..sorted.len() - 1] {
            if let Some(p) = prev {
                assert!(m.to_f64() >= p);
            }
            prev = Some(m.to_f64());
        }
    }

    #[test]
    fn radius_num_ord() {
        assert_eq!(Radius::ONE.num_cmp(&1u8), Ordering::Equal);
        assert_eq!(Radius::ONE.num_cmp(&2i64), Ordering::Less);
        assert_eq!(Radius::ONE.num_cmp(&-3i64), Ordering::Greater);
        assert_eq!(Radius::ZERO.num_cmp(&0u32), Ordering::Equal);
        assert_eq!(Radius::from_f64(2.5).num_cmp(&2.5f64), Ordering::Equal);
        assert_eq!(Radius::from_f64(2.5).num_cmp(&3.0f64), Ordering::Less);
        assert_eq!(Radius::INFINITY.num_cmp(&f64::MAX), Ordering::Greater);
        assert_eq!(Radius::ONE.num_cmp(&ibig!(1)), Ordering::Equal);
        assert_eq!(Radius::ONE.num_cmp(&ibig!(-1)), Ordering::Greater);
        // reverse direction
        assert_eq!(2i64.num_cmp(&Radius::ONE), Ordering::Greater);
        assert_eq!(0.5f64.num_cmp(&Radius::ONE), Ordering::Less);
    }

    #[test]
    fn ball_num_ord() {
        let b = ball(2, -4); // [1.9375, 2.0625]
        assert_eq!(b.num_partial_cmp(&3i64), Some(Ordering::Less));
        assert_eq!(b.num_partial_cmp(&1i64), Some(Ordering::Greater));
        assert_eq!(b.num_partial_cmp(&2i64), None); // straddles
        assert_eq!(ball(2, -100).num_partial_cmp(&2i64), None); // nonzero radius still straddles
        assert_eq!(
            Ball::from_int(ibig!(5)).num_partial_cmp(&5i64),
            Some(Ordering::Equal)
        );
        // reverse direction
        assert_eq!(3i64.num_partial_cmp(&b), Some(Ordering::Greater));
        assert_eq!(ibig!(1).num_partial_cmp(&b), Some(Ordering::Less));
        // f64 / FBig / Radius
        assert_eq!(b.num_partial_cmp(&3.0f64), Some(Ordering::Less));
        assert_eq!(b.num_partial_cmp(&2.0f64), None);
        assert_eq!(
            b.num_partial_cmp(&Radius::from_f64(3.0)),
            Some(Ordering::Less)
        );
    }
}
