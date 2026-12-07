//! Decimal rendering for [`Ball`].
//!
//! The midpoint and radius are jointly scaled by a power of ten (chosen so the scaled value has
//! ~`n + 5` decimal digits), rounded to *integers* in exact `IBig` arithmetic (the scale factor
//! is a correctly-rounded `powi` ball, and the product runs through the tracked ball
//! multiplication, so the pipeline keeps a rigorous radius — the power of ten is computed at
//! `n·3.33 + 30` bits, a cost independent of the exponent), then truncated to the requested
//! digit count with the rounding error folded back into the radius:
//!
//! * the midpoint truncation charges its dropped tail into the radius,
//! * the radius is rounded **up** to 3 digits (`RADIUS_DIGITS`),
//! * with `more = false` the digit count is first capped at the ball's *relative accuracy*
//!   (`acc·0.301 + 2` decimal digits), and a second rigorous pass may drop one more digit when
//!   a midpoint ulp plus the radius's leading digit would overstate the accuracy — so every
//!   printed midpoint digit is actually significant, or the midpoint folds to `0`.
//!
//! Layout: `[mid +/- rad]` (radius suppressed when zero or under
//! `no_radius`), `[+/- rad]` when no midpoint digit survives, fixed-point when the decimal
//! exponent lands in `[-4, max(6, n-1))` and `x.yyye±zz` otherwise.
//! [`Display`](core::fmt::Display) maps `{:.n}` to the digit count (default 6) and `{:#}` to
//! `no_radius`.

use crate::ball::Ball;
use crate::cmp::floor_repr;
use dashu_base::Sign;
use dashu_float::Repr;
use dashu_int::IBig;

/// Radius digits kept by the renderer.
const RADIUS_DIGITS: usize = 3;

/// The ball's decimal string parts: value `= ±mid_digits·10^mid_exp ± rad_digits·10^rad_exp`
/// (`negative` carries the midpoint's sign; digit strings carry no sign and no leading zeros,
/// except the all-zero midpoint `"0"`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StrParts {
    pub(crate) negative: bool,
    pub(crate) mid_digits: String,
    pub(crate) mid_exp: i128,
    pub(crate) rad_digits: String,
    pub(crate) rad_exp: i128,
}

/// Round the decimal digit string `s` to at most `n` digits, returning `(digits, shift, error)`
/// with `int(s) = int(digits)·10^shift + error` exactly. `up = true` rounds the value **up**
/// whenever the tail is nonzero (radii); `up = false` rounds to nearest, ties up (midpoints).
fn round_digits(s: &str, n: usize, up: bool) -> (String, i128, IBig) {
    let m = s.len();
    if m <= n {
        return (s.to_string(), 0, IBig::from(0));
    }
    let bytes = s.as_bytes();
    let round_up = if up {
        bytes[n..].iter().any(|&c| c != b'0')
    } else {
        bytes[n] >= b'5'
    };
    let tail: IBig = s[n..].parse().unwrap();
    if !round_up {
        // value rounded down: error = +dropped tail
        (s[..n].to_string(), (m - n) as i128, tail)
    } else {
        // value rounded up: error = −(10^(m−n) − tail)
        let err = IBig::from(10).pow(m - n) - &tail;
        let kept: IBig = s[..n].parse::<IBig>().unwrap() + 1;
        let kept_str = kept.to_string();
        if kept_str.len() > n {
            // all 9s rolled over: the n kept digits became "1" followed by n−1 zeros, and the
            // leading 1 sits one decimal place higher (the digit string keeps n digits)
            debug_assert_eq!(kept_str, format!("1{}", "0".repeat(n)));
            let digits = format!("1{}", "0".repeat(n - 1));
            (digits, (m - n + 1) as i128, -err)
        } else {
            (kept_str, (m - n) as i128, -err)
        }
    }
}

/// Format the digit string `d` (value `int(d)·10^e`) as a floating/fixed-point literal:
/// fixed-point when `e' ∈ [minfix, maxfix]` with `e' = e + len − 1` (the leading digit's
/// exponent) and `e' < len − 1`, otherwise `x[.yyy]e±zz`.
fn digits_as_float_str(d: &str, e: i128, minfix: i128, maxfix: i128) -> String {
    let n = d.len() as i128;
    if d.starts_with('0') {
        return d.to_string();
    }
    let e = e + n - 1;
    if e >= minfix && e <= maxfix && e < n - 1 {
        if e < 0 {
            format!("0.{}{}", "0".repeat((-1 - e) as usize), d)
        } else {
            let dot = (e + 1) as usize;
            format!("{}.{}", &d[..dot], &d[dot..])
        }
    } else {
        let sign = if e < 0 { '-' } else { '+' };
        if n > 1 {
            format!("{}.{}e{}{}", &d[..1], &d[1..], sign, e.abs())
        } else {
            format!("{}e{}{}", d, sign, e.abs())
        }
    }
}

/// `10^m` as a ball at `prec` bits — the correctly-rounded `powi` kernel (one midpoint rounding,
/// ε radius); exact for `m = 0`. `None` when `|m|` outruns the kernel's `i64` exponent (the
/// value's decimal exponent is then beyond ±10¹⁸ — the caller falls back to the structural
/// rendering rather than print a wrong number).
fn pow10_ball(m: i128, prec: usize) -> Option<Ball> {
    let m = i64::try_from(m).ok()?;
    Some(if m == 0 {
        Ball::ONE
    } else {
        Ball::from_repr(Repr::new(IBig::from(10), 0)).powi(m, prec)
    })
}

/// Round the exact `Repr` to the nearest integer (ties up), returning `(int, inexact)` where
/// `inexact` marks that any rounding happened — the callers charge +1 to the radius for it,
/// sound because each rounding moves the value by < 1.
/// The caller guarantees the scaled value sits at `O(10^(n+5))`, so the shift is small.
fn repr_to_nearest_int(v: &Repr<2>) -> (IBig, bool) {
    let e = v.exponent();
    let sig = v.significand();
    if e >= 0 {
        return (sig.clone() << e as usize, false);
    }
    // floor division + nonnegative remainder (IBig's `>>` is the arithmetic shift, `&` the
    // two's-complement low bits), then round to nearest: +1 past the half
    let shift = (-e) as usize;
    let q = sig.clone() >> shift;
    let mask: IBig = (IBig::from(1) << shift) - 1;
    let r = sig.clone() & &mask;
    let half: IBig = IBig::from(1) << (shift - 1);
    if r >= half {
        (q + 1, true)
    } else {
        (q, !r.is_zero())
    }
}

/// Integers `mid`, `rad ≥ 0` and `exp` with `ball ⊆ mid·10^exp ± rad·10^exp`, the scaled
/// values carrying ~`n + 5` digits. `None` for exponents beyond the `powi` kernel's reach
/// (see [`pow10_ball`]).
fn mid_rad_10exp(x: &Ball, n: usize) -> Option<(IBig, IBig, i128)> {
    // leading-bit position of max(|mid|, rad): both share the "value ∈ [2^(e−1), 2^e)"
    // convention (`Radius`'s exp field; a `Repr`'s exponent + digits)
    let e = match x.mid.significand().is_zero() {
        false => {
            let ml = x.mid.exponent() as i128 + x.mid.digits() as i128;
            if x.rad.is_zero() {
                ml
            } else {
                ml.max(x.rad.exponent() as i128)
            }
        }
        true => x.rad.exponent() as i128,
    };
    let prec = ((128 - e.unsigned_abs().leading_zeros()) as usize)
        .max(usize::BITS as usize - n.max(1).leading_zeros() as usize)
        + 15;
    // m = floor((n+5) − e·log10(2)) — heuristic (±1 is absorbed by the +5 slack and the
    // round-up radius); log10(2) = ln2/ln10 as balls at `prec`
    let ln2 = Ball::from_int(IBig::from(2)).log(prec);
    let ln10 = Ball::from_int(IBig::from(10)).log(prec);
    let t = Ball::from_int(IBig::from(n as i64 + 5))
        .sub(&ln2.div(&ln10, prec).mul_int(&IBig::from(e), prec), prec);
    let m = i128::try_from(floor_repr(t.midpoint())).ok()?;

    // scale by 10^|m| at n·3.33 + 30 bits
    let prec2 = (n as f64 * std::f64::consts::LOG2_10 + 30.0) as usize;
    // multiply by 10^m for m ≥ 0, divide by 10^|m| for m < 0 — the power itself is
    // always of |m| (dividing by 10^-k would multiply)
    let p10 = pow10_ball(m.abs(), prec2)?;
    let scaled = if m >= 0 {
        x.mul(&p10, prec2)
    } else {
        x.div(&p10, prec2)
    };

    let (mid_int, inexact_mid) = repr_to_nearest_int(scaled.midpoint());
    let (rad_int, inexact_rad) = if scaled.radius().is_zero() {
        (IBig::from(0), false)
    } else {
        repr_to_nearest_int(&crate::ball::radius_to_repr(scaled.radius()))
    };
    // |true − mid_int| ≤ rad_scaled + 0.5·(rounded mid) ≤ round(rad_scaled) + 1 + inexact flags
    let mut rad_total = rad_int;
    if inexact_mid {
        rad_total += 1;
    }
    if inexact_rad {
        rad_total += 1;
    }
    Some((mid_int, rad_total, -m))
}

/// The ball's decimal string parts — see the module docs for the pipeline.
pub(crate) fn ball_str_parts(x: &Ball, n: usize, more: bool) -> StrParts {
    if !x.is_finite() {
        return StrParts {
            negative: false,
            mid_digits: "0".into(),
            mid_exp: 0,
            rad_digits: "inf".into(),
            rad_exp: 0,
        };
    }
    // heuristic cap: no more midpoint digits than the relative accuracy carries
    let n = if more {
        n
    } else {
        let good = (x.rel_accuracy_bits().max(0) as f64 * std::f64::consts::LOG10_2 + 2.0) as usize;
        n.min(good)
    };
    let Some((mut mid_int, mut rad_int, exp)) = mid_rad_10exp(x, n.max(1)) else {
        // exponents beyond the kernel's reach: the honest exit is the structural binary form
        return StrParts {
            negative: false,
            mid_digits: format!("binary:{}", x.mid),
            mid_exp: 0,
            rad_digits: format!("{:?}", x.rad),
            rad_exp: 0,
        };
    };
    let negative = mid_int.sign() == Sign::Negative;
    if negative {
        mid_int = -mid_int;
    }

    // rigorous truncation so that 1 ulp of accuracy can be guaranteed
    let mut n = n;
    if n >= 1 && !(more || rad_int.is_zero()) {
        let mid_str = mid_int.to_string();
        let rad_str = rad_int.to_string();
        let (lenmid, lenrad) = (mid_str.len(), rad_str.len());
        if lenmid > lenrad {
            let mut good = lenmid - lenrad;
            // nearest-rounding adds ≤ 0.5 ulp; the radius's leading digit adds its own
            let first_omitted = mid_str.as_bytes()[good] - b'0';
            let rem = (if first_omitted < 5 {
                first_omitted + 1
            } else {
                10 - first_omitted
            }) as i64
                + (rad_str.as_bytes()[0] - b'0') as i64
                + 1;
            if rem > 10 {
                good -= 1;
            }
            n = n.min(good);
        } else {
            n = 0;
        }
    }

    let mid_digits;
    let mut mid_exp = exp;
    if n < 1 {
        rad_int += mid_int;
        mid_digits = "0".to_string();
    } else {
        let (digits, shift, err) = round_digits(&mid_int.to_string(), n, false);
        mid_digits = digits;
        mid_exp += shift;
        rad_int += if err.sign() == Sign::Negative {
            -err.clone()
        } else {
            err.clone()
        };
    }

    // the radius keeps the ORIGINAL scale exponent (it was extracted before the mid truncation)
    let (rad_digits, rad_exp) = if rad_int.is_zero() {
        ("0".to_string(), 0)
    } else {
        let (digits, shift, _) = round_digits(&rad_int.to_string(), RADIUS_DIGITS, true);
        (digits, exp + shift)
    };

    StrParts {
        negative,
        mid_digits,
        mid_exp,
        rad_digits,
        rad_exp,
    }
}

/// Render the ball as a decimal string: `digits` midpoint digits (default 6), `no_radius`
/// suppresses the radius.
///
/// # Examples
///
/// ```
/// use dashu_ball::{Ball, Radius};
/// use dashu_float::Repr;
/// use dashu_macros::ibig;
///
/// let x = Ball::from_parts(Repr::new(ibig!(7074237752028440), -51), Radius::from_pow2(-50));
/// assert_eq!(dashu_ball::fmt::render(&x, 6, false), "[3.14159 +/- 2.66e-6]");
/// assert_eq!(dashu_ball::fmt::render(&x, 6, true), "3.14159");
/// ```
pub fn render(x: &Ball, digits: usize, no_radius: bool) -> String {
    if x.is_zero() {
        return "0".into();
    }
    if !x.is_finite() {
        return "[+/- inf]".into();
    }
    let n = digits.max(1);
    let parts = ball_str_parts(x, n, false);
    if parts.mid_digits.starts_with("binary:") {
        // exponent beyond the decimal pipeline: the structural form (sound, documented escape)
        return format!("[{} ± {}]", parts.mid_digits, parts.rad_digits);
    }
    if no_radius && parts.mid_digits.starts_with('0') {
        // "0e±k" — the ball carries no accurate midpoint digit; print the accuracy itself
        let e = parts.rad_exp + parts.rad_digits.len() as i128;
        return format!("0e{}{}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    let skip_mid = parts.mid_digits.starts_with('0');
    let skip_rad = parts.rad_digits.starts_with('0') || (no_radius && !skip_mid);
    let mid = digits_as_float_str(&parts.mid_digits, parts.mid_exp, -4, 6.max(n as i128 - 1));
    let rad = digits_as_float_str(&parts.rad_digits, parts.rad_exp, -2, 2);
    if skip_rad {
        format!("{}{}", if parts.negative { "-" } else { "" }, mid)
    } else if skip_mid {
        format!("[+/- {}]", rad)
    } else {
        format!(
            "[{}{} +/- {}]",
            if parts.negative { "-" } else { "" },
            mid,
            rad
        )
    }
}

impl Ball {
    /// The decimal rendering behind [`Display`](core::fmt::Display) — see the
    /// [`fmt`](crate::fmt) module.
    /// `digits` = midpoint digit count, `no_radius` suppresses the `+/- …` part.
    pub fn to_str_digits(&self, digits: usize, no_radius: bool) -> String {
        render(self, digits, no_radius)
    }
}

impl core::fmt::Display for Ball {
    /// Decimal rendering: `[mid +/- rad]`, the radius
    /// rounded up to 3 digits, the midpoint digit count capped at the ball's accuracy.
    /// `{:.n}` selects the digit count (default 6); `{:#}` suppresses the radius.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let digits = f.precision().unwrap_or(6);
        f.write_str(&render(self, digits, f.alternate()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radius::Radius;
    use dashu_macros::ibig;

    fn b(mid_sig: i64, mid_exp: isize, rad_exp: isize) -> Ball {
        Ball::from_parts(
            Repr::new(IBig::from(mid_sig), mid_exp),
            Radius::from_pow2(rad_exp),
        )
    }

    #[test]
    fn render_exact() {
        assert_eq!(render(&Ball::from_int(ibig!(0)), 6, false), "0");
        assert_eq!(render(&Ball::from_int(ibig!(4)), 6, false), "4.00000");
        assert_eq!(render(&Ball::from_int(ibig!(-4)), 6, false), "-4.00000");
        assert_eq!(render(&Ball::from_int(ibig!(4)), 3, false), "4.00");
        assert_eq!(render(&Ball::from_int(ibig!(4)), 3, true), "4.00");
    }

    #[test]
    fn render_radius_forms() {
        // expectations cross-checked against an independent high-precision oracle
        assert_eq!(render(&b(1, -4, -8), 6, false), "[0.06 +/- 6.41e-3]");
        assert_eq!(render(&b(1, -4, -6), 6, false), "[+/- 0.0782]");
        assert_eq!(render(&b(1, -4, 0), 6, false), "[+/- 1.07]");
        // a tiny radius keeps all requested midpoint digits
        assert_eq!(render(&b(1, -4, -40), 6, false), "[0.0625000 +/- 1e-11]");
        assert_eq!(render(&b(1, -4, -40), 6, true), "0.0625000");
        assert!(render(&b(1, -4, 0), 6, true).starts_with("0e"));
    }

    #[test]
    fn render_scientific() {
        let x = Ball::from_int(ibig!(10)).powi(1000, 53);
        let s = render(&x, 6, false);
        assert!(s.starts_with("[1.00000e+1000"), "{s}");
        let y = b(1, -1000, -1080);
        let s = render(&y, 6, false);
        assert!(s.contains("e-"), "{s}");
        // 95872·10^9 ± 2·10^7 (dyadic-exact mid, radius rounded up from 2e7)
        let z = Ball::from_parts(
            Repr::new(IBig::from(95872) * IBig::from(10).pow(9), 0),
            Radius::from_f64(2.0e7),
        );
        assert_eq!(render(&z, 3, false), "[9.59e+13 +/- 2.81e+10]");
    }

    #[test]
    fn round_digits_cases() {
        assert_eq!(
            round_digits("123", 5, false),
            ("123".into(), 0, IBig::from(0))
        );
        assert_eq!(
            round_digits("1234", 2, false),
            ("12".into(), 2, IBig::from(34))
        );
        assert_eq!(
            round_digits("1254", 2, false),
            ("13".into(), 2, -IBig::from(46))
        );
        assert_eq!(
            round_digits("1291", 2, true),
            ("13".into(), 2, -IBig::from(9))
        );
        assert_eq!(
            round_digits("999", 2, false),
            ("10".into(), 2, -IBig::from(1))
        );
    }

    #[test]
    fn float_str_cases() {
        // a lone digit has no fractional part → scientific per the `e' < n−1` rule
        assert_eq!(digits_as_float_str("5", 0, -4, 6), "5e+0");
        assert_eq!(digits_as_float_str("50", 0, -4, 6), "5.0e+1");
        assert_eq!(digits_as_float_str("500000", -4, -4, 6), "50.0000");
        assert_eq!(digits_as_float_str("5", -1, -4, 6), "0.5");
        assert_eq!(digits_as_float_str("5", -4, -4, 6), "0.0005");
        assert_eq!(digits_as_float_str("5", -6, -4, 6), "5e-6");
        assert_eq!(digits_as_float_str("123", 8, -4, 6), "1.23e+10");
    }
}

#[cfg(test)]
mod dbg_case {
    use super::*;
    use crate::radius::Radius;
    use dashu_macros::ibig;
    #[test]
    fn dbg_case15() {
        // mid −17279.3125 (sig −276469 exp −4), rad 2⁻³⁸
        let x = Ball::from_parts(Repr::new(ibig!(-276469), -4), Radius::from_pow2(-38));
        for n in [13usize, 6] {
            let p = ball_str_parts(&x, n, false);
            println!(
                "n={n}: mid={:?}@{} rad={:?}@{} -> {}",
                p.mid_digits,
                p.mid_exp,
                p.rad_digits,
                p.rad_exp,
                render(&x, n, false)
            );
        }
    }
}
