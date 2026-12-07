//! Conversions between [`Ball`] and the other numeric types.
//!
//! Infallible directions are `From` impls: an [`IBig`](dashu_int::IBig) (exact midpoint), an
//! `f64`/`f32`/integer primitive (exact — every finite primitive is dyadic;
//! `NaN` → [`Ball::INDETERMINATE`]), an [`FBig`](dashu_float::FBig) (the value only; the
//! float's *context precision* does not transfer — a ball's precision is per-op). The
//! rational → ball direction is precision-explicit ([`Ball::from_ratio`]) because a non-dyadic
//! rational has no natural midpoint — a plain `From` would hide the rounding.
//!
//! The outbound direction rounds: [`Ball::to_f64`] returns the midpoint rounded to nearest with
//! an **absolute error bound** covering the radius and the conversion — `value ± error`
//! encloses every point of the ball.

use crate::ball::Ball;
use dashu_base::Approximation;
use dashu_float::Repr;
use dashu_int::IBig;

impl From<IBig> for Ball {
    /// The exact integer ball `[n ± 0]` (same as [`Ball::from_int`]).
    fn from(n: IBig) -> Ball {
        Ball::from_int(n)
    }
}

macro_rules! from_primitive {
    ($($t:ty),* $(,)?) => {
        $(
            impl From<$t> for Ball {
                /// The exact ball `[x ± 0]` (every finite primitive value is dyadic; `NaN`
                /// maps to [`Ball::INDETERMINATE`], infinities to the point balls).
                fn from(x: $t) -> Ball {
                    Ball::from_f64(x as f64)
                }
            }
        )*
    };
}

from_primitive!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128, f32, f64);

impl<R: dashu_float::round::Round> From<dashu_float::FBig<R, 2>> for Ball {
    /// The ball carrying exactly the float's value (same as [`Ball::from_fbig`]).
    fn from(x: dashu_float::FBig<R, 2>) -> Ball {
        Ball::from_fbig(x)
    }
}

impl From<Ball> for Repr<2> {
    /// The midpoint (drops the radius) — the cheap direction of [`Ball::into_midpoint`].
    fn from(b: Ball) -> Repr<2> {
        b.into_midpoint()
    }
}

impl Ball {
    /// The ball enclosing the rational `num/den` at `prec` bits: the midpoint from the
    /// division kernel, the radius from the division's own fold — the non-dyadic case is why
    /// this is a method and not a `From` (the rounding must be explicit).
    ///
    /// A zero denominator yields [`Ball::INDETERMINATE`] — the whole line is the honest
    /// enclosure of "undefined" on this NaN-free surface.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_ball::Ball;
    /// use dashu_float::Repr;
    /// use dashu_macros::ibig;
    ///
    /// // 1/2 is dyadic: exact
    /// assert!(Ball::from_ratio(&ibig!(1), &ibig!(2), 53).is_exact());
    /// // 1/3 is not: a one-ulp-radius enclosure
    /// let x = Ball::from_ratio(&ibig!(1), &ibig!(3), 53);
    /// assert!(!x.is_exact());
    /// // a 250-bit reference midpoint sits well inside
    /// let deep = Ball::from_ratio(&ibig!(1), &ibig!(3), 250).into_midpoint();
    /// assert!(x.contains_point(&deep));
    /// ```
    pub fn from_ratio(num: &IBig, den: &IBig, prec: usize) -> Ball {
        if den.is_zero() {
            return Ball::INDETERMINATE;
        }
        let n = Ball::from_int(num.clone());
        let d = Ball::from_int(den.clone());
        n.div(&d, prec)
    }

    /// The midpoint rounded to `f64` (nearest), with the radius plus the conversion error as
    /// an **absolute error bound**: `value ± error` encloses every point of the ball
    /// ([`Exact`](Approximation::Exact) only when the ball is a point exactly representable
    /// in `f64`). The error saturates to `∞` for unrepresentable magnitudes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_ball::Ball;
    /// use dashu_base::Approximation::*;
    ///
    /// assert_eq!(Ball::from(3.5).to_f64(), Exact(3.5));
    /// let y = Ball::from_str_prec("[1 +/- 0.25]", 53).unwrap();
    /// assert_eq!(y.to_f64(), Inexact(1.0, 0.25));
    /// ```
    pub fn to_f64(&self) -> Approximation<f64, f64> {
        let conv = self.mid.to_f64();
        let v = conv.value();
        if self.rad.is_zero() && (matches!(conv, Approximation::Exact(_)) || self.mid.is_infinite())
        {
            // a point ball whose midpoint survives the f64 round trip exactly
            return Approximation::Exact(v);
        }
        // error = radius (saturating to f64) + one f64 ulp when the midpoint itself rounded
        let rad_f = self.rad.to_f64();
        let ulp = if matches!(conv, Approximation::Inexact(..)) {
            if v.is_finite() && v != 0.0 {
                f64::from_bits(v.to_bits() + 1) - v.abs() // the ulp above |v| (nonnegative)
            } else if v == 0.0 {
                f64::from_bits(1) // the smallest subnormal
            } else {
                0.0 // infinite: no conversion error beyond the saturation
            }
        } else {
            0.0
        };
        let err = rad_f + ulp;
        Approximation::Inexact(v, err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radius::Radius;
    use dashu_macros::ibig;

    #[test]
    fn from_impls() {
        assert_eq!(Ball::from(ibig!(-7)), Ball::from_int(ibig!(-7)));
        assert_eq!(Ball::from(42i64), Ball::from_int(ibig!(42)));
        assert_eq!(Ball::from(7u8), Ball::from_int(ibig!(7)));
        assert_eq!(Ball::from(0.5f64), Ball::from_f64(0.5));
        assert_eq!(Ball::from(0.25f32), Ball::from_f64(0.25));
        assert_eq!(Ball::from(f64::NAN), Ball::INDETERMINATE);
        assert_eq!(Ball::from(f64::INFINITY), Ball::POSITIVE_INFINITY);
        // Repr direction
        assert_eq!(Repr::from(Ball::from_int(ibig!(5))), Repr::new(ibig!(5), 0));
    }

    #[test]
    fn from_ratio_cases() {
        assert!(Ball::from_ratio(&ibig!(1), &ibig!(2), 53).is_exact());
        // 1/3 ∈ (0.333, 0.334)
        let third = Ball::from_ratio(&ibig!(1), &ibig!(3), 100);
        // the 250-bit midpoint of 1/3 sits well inside the 100-bit enclosure
        let ref_mid = Ball::from_ratio(&ibig!(1), &ibig!(3), 250).into_midpoint();
        assert!(third.contains_point(&ref_mid));
        assert_eq!(
            Ball::from_ratio(&ibig!(1), &ibig!(0), 53),
            Ball::INDETERMINATE
        );
        // a negative denominator works (the division carries the sign)
        let neg = Ball::from_ratio(&ibig!(1), &ibig!(-2), 53);
        assert!(neg.is_exact());
        assert!(neg.contains_point(&Repr::new(ibig!(-1), -1)));
    }

    #[test]
    fn to_f64_cases() {
        assert_eq!(Ball::from(3.5).to_f64(), Approximation::Exact(3.5));
        assert_eq!(
            Ball::from_int(ibig!(1) << 100).to_f64().value(),
            2f64.powi(100)
        );
        // a wide ball reports a covering error
        let y = Ball::from_parts(Repr::new(ibig!(1), 0), Radius::from_f64(0.25));
        assert_eq!(y.to_f64(), Approximation::Inexact(1.0, 0.25));
        // the conversion error of a sub-f64-precision midpoint joins the bound
        let z = Ball::from_parts(
            Repr::new(ibig!(1) + (ibig!(1) << 60), -60), // 1 + 2⁻⁶⁰
            Radius::ZERO,
        );
        assert!(matches!(z.to_f64(), Approximation::Inexact(1.0, e) if e > 0.0 && e <= 2.3e-16));
        // whole line saturates
        let w = Ball::INDETERMINATE.to_f64();
        assert_eq!(w.value(), 0.0);
        assert!(w.error().unwrap().is_infinite());
        // point infinities are exact
        assert_eq!(
            Ball::POSITIVE_INFINITY.to_f64(),
            Approximation::Exact(f64::INFINITY)
        );
    }
}
