//! Parsing decimal strings into [`Ball`]s.
//!
//! Grammar (a superset of what [`Display`](crate::fmt) emits):
//!
//! ```text
//! ball    := "[:"? mid [ sep rad ] "]:"?     — brackets optional
//! mid/rad := sign? digits [ "." digits ] [ ("e"|"E") sign? digits ]   |  sign? "inf"
//! sep     := "+/-" | "±"                      — surrounding spaces allowed
//! ```
//!
//! The value `man·10^exp` is constructed exactly: the significand as an exact
//! integer ball, `10^|exp|` through the `powi` kernel at `prec + 4` bits, one tracked
//! multiplication or division — so the parsed ball *contains* the exact decimal value with a
//! radius of ~one ulp. The radius part parses the same way and is folded in through its own
//! round-up magnitude. `"inf"`/`"nan"` map to the point infinities / [`Ball::INDETERMINATE`].
//!
//! [`FromStr`](core::str::FromStr) picks the working precision from the input (`4·digits + 16`
//! bits — every given digit is significant); [`Ball::from_str_prec`] takes it explicitly.

use crate::ball::Ball;
use core::str::FromStr;
use dashu_float::Repr;
use dashu_int::IBig;

/// The error produced by [`Ball::from_str`](FromStr) — an unparseable string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseBallError;

impl core::fmt::Display for ParseBallError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "invalid ball string (expected `[mid]`, `[mid +/- rad]`, a decimal, or `inf`)"
        )
    }
}

impl core::error::Error for ParseBallError {}

/// One parsed decimal component: `(negative, digits, exp10)` with the value
/// `±int(digits)·10^exp10`; `None` digits means infinity.
struct Dec {
    negative: bool,
    inf: bool,
    digits: String,
    exp: i128,
}

/// Parse `s` as an optional sign followed by digits[`.`digits][`e`±digits] or `inf`
/// (the standard decimal grammar, plus `+`-prefixed exponents).
fn parse_dec(s: &str) -> Result<Dec, ParseBallError> {
    let s = s.trim();
    let (negative, s) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    if s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("infinity") {
        return Ok(Dec {
            negative,
            inf: true,
            digits: String::new(),
            exp: 0,
        });
    }
    // split off the exponent
    let (mantissa, exp_part) = match s.find(['e', 'E']) {
        Some(i) => (&s[..i], Some(&s[i + 1..])),
        None => (s, None),
    };
    let exp: i128 = match exp_part {
        None => 0,
        Some(e) => e
            .trim_start_matches('+')
            .parse()
            .map_err(|_| ParseBallError)?,
    };
    // mantissa: digits with at most one dot; trailing zeros of the fraction fold into exp
    let mut digits = String::new();
    let mut frac = 0i128;
    let mut seen_dot = false;
    for c in mantissa.chars() {
        match c {
            '0'..='9' => {
                if seen_dot {
                    frac += 1;
                }
                digits.push(c);
            }
            '.' if !seen_dot => seen_dot = true,
            _ => return Err(ParseBallError),
        }
    }
    if digits.is_empty() {
        return Err(ParseBallError);
    }
    while digits.len() > 1 && digits.ends_with('0') && frac > 0 {
        digits.pop();
        frac -= 1;
    }
    Ok(Dec {
        negative,
        inf: false,
        digits,
        exp: exp - frac,
    })
}

/// The ball enclosing `±digits·10^exp` at `prec` bits (exact significand,
/// `powi` power of ten at `prec + 4`, one tracked mul/div).
fn dec_to_ball(d: &Dec, prec: usize) -> Result<Ball, ParseBallError> {
    if d.inf {
        return Ok(if d.negative {
            Ball::NEGATIVE_INFINITY
        } else {
            Ball::POSITIVE_INFINITY
        });
    }
    let man: IBig = d.digits.parse().unwrap();
    if man.is_zero() {
        return Ok(Ball::ZERO);
    }
    let signed = if d.negative { -man } else { man };
    if d.exp == 0 {
        return Ok(Ball::from_int(signed).set_round(prec));
    }
    // man·10^exp: multiply by 10^exp for exp > 0, divide by 10^|exp| otherwise (the power
    // itself is always of |exp| — dividing by 10^-k would multiply)
    let exp = i64::try_from(d.exp).map_err(|_| ParseBallError)?;
    let p10 = Ball::from_repr(Repr::new(IBig::from(10), 0)).powi(exp.abs(), prec + 4);
    let m = Ball::from_int(signed);
    Ok(if exp > 0 {
        m.mul(&p10, prec)
    } else {
        m.div(&p10, prec)
    })
}

impl Ball {
    /// Parse a decimal ball at an explicit working precision — see the [`parse`](crate::parse)
    /// module for the grammar. `FromStr` is this at a digits-derived precision.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_ball::Ball;
    /// use dashu_float::Repr;
    /// use dashu_macros::ibig;
    ///
    /// // 0.1 is not dyadic: the parsed ball encloses it with a one-ulp radius
    /// let x = Ball::from_str_prec("[0.1 +/- 0.05]", 53).unwrap();
    /// // the interval (0.05, 0.15) contains 1/16 and 1/8, but not 0
    /// assert!(x.contains_point(&Repr::new(ibig!(1), -4)));
    /// assert!(x.contains_point(&Repr::new(ibig!(1), -3)));
    /// assert!(!x.contains(&Ball::from_int(ibig!(0))));
    /// ```
    pub fn from_str_prec(s: &str, prec: usize) -> Result<Ball, ParseBallError> {
        let s = s.trim();
        let inner = s.strip_prefix('[').unwrap_or(s);
        let inner = inner.strip_suffix(']').unwrap_or(inner);
        // split on the radius separator: "+/-" or "±", with surrounding spaces
        let (mid_s, rad_s) = match inner.find("+/-") {
            Some(i) => (inner[..i].trim(), Some(inner[i + 3..].trim())),
            None => match inner.find('±') {
                Some(i) => (inner[..i].trim(), Some(inner[i + 3..].trim())),
                None => (inner.trim(), None),
            },
        };
        if mid_s.eq_ignore_ascii_case("nan") {
            return Ok(Ball::INDETERMINATE);
        }
        // the radius-only form "[+/- rad]" has an empty midpoint
        let mid = if mid_s.is_empty() {
            if rad_s.is_none() {
                return Err(ParseBallError);
            }
            Ball::ZERO
        } else {
            dec_to_ball(&parse_dec(mid_s)?, prec)?
        };
        let Some(rad_s) = rad_s else {
            return Ok(mid);
        };
        if rad_s.eq_ignore_ascii_case("inf") {
            return Ok(Ball::INDETERMINATE);
        }
        if rad_s.is_empty() {
            return Err(ParseBallError);
        }
        let rad = dec_to_ball(&parse_dec(rad_s)?, prec)?;
        // fold the radius in through its round-up magnitude (|mid| + rad_mag ≥ the written radius)
        let rad_mag = rad.mag();
        Ok(Ball {
            mid: mid.midpoint().clone(),
            rad: mid.radius().clone().add(&rad_mag),
        })
    }
}

impl FromStr for Ball {
    type Err = ParseBallError;

    /// Parse a decimal ball; the working precision is `4·(digit count) + 16` bits, so every
    /// written digit stays significant. See [`Ball::from_str_prec`].
    fn from_str(s: &str) -> Result<Ball, ParseBallError> {
        let digits = s.chars().filter(|c| c.is_ascii_digit()).count();
        let prec = digits.saturating_mul(4).saturating_add(16);
        Ball::from_str_prec(s, prec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radius::Radius;
    use dashu_macros::ibig;

    fn p(s: &str) -> Ball {
        s.parse().unwrap()
    }

    #[test]
    fn decimals() {
        assert_eq!(p("4"), Ball::from_int(ibig!(4)));
        assert_eq!(p("-4"), Ball::from_int(ibig!(-4)));
        assert_eq!(p("0"), Ball::ZERO);
        // exponent forms
        assert_eq!(p("1e3"), Ball::from_int(ibig!(1000)));
        assert_eq!(p("1E3"), Ball::from_int(ibig!(1000)));
        assert_eq!(p("1.5e1"), Ball::from_int(ibig!(15)));
        assert_eq!(p("1e+3"), Ball::from_int(ibig!(1000)));
        // non-dyadic: enclosure, not equality
        let x = p("0.5");
        assert!(x.is_exact());
        let y = p("0.1");
        assert!(!y.is_exact());
        // 0.1 ∈ [0.099999…, 0.1000…1]: contains the exact rational endpoints' bracket
        assert!(y.contains_point(&Repr::new(ibig!(3602879701896397), -55)));
    }

    #[test]
    fn radius_forms() {
        let x = p("[1 +/- 0.5]");
        assert!(x.contains_point(&Repr::new(ibig!(1), -1)));
        assert!(x.contains_point(&Repr::one()));
        assert!(!x.contains_point(&Repr::new(ibig!(3), 0)));
        // unicode separator and spaces
        let y = p("[1 ± 0.5]");
        assert_eq!(x, y);
        let z = p("1 ± 0.5");
        assert_eq!(x, z);
    }

    #[test]
    fn specials() {
        assert_eq!(p("inf"), Ball::POSITIVE_INFINITY);
        assert_eq!(p("+inf"), Ball::POSITIVE_INFINITY);
        assert_eq!(p("-inf"), Ball::NEGATIVE_INFINITY);
        assert_eq!(p("nan"), Ball::INDETERMINATE);
        assert_eq!(p("[+/- inf]"), Ball::INDETERMINATE);
        assert_eq!(p("[1 +/- inf]"), Ball::INDETERMINATE);
    }

    #[test]
    fn errors() {
        assert!("".parse::<Ball>().is_err());
        assert!(".".parse::<Ball>().is_err());
        assert!("1.2.3".parse::<Ball>().is_err());
        assert!("1e".parse::<Ball>().is_err());
        assert!("1e99z".parse::<Ball>().is_err());
        assert!("abc".parse::<Ball>().is_err());
        assert!("[1 +/- ]".parse::<Ball>().is_err());
    }

    #[test]
    fn display_round_trip() {
        // every rendered ball re-parses to an enclosure of the original
        let cases = [
            Ball::from_int(ibig!(4)),
            Ball::from_parts(
                Repr::new(ibig!(7074237752028440), -51),
                Radius::from_pow2(-50),
            ),
            Ball::from_parts(Repr::new(ibig!(1), -4), Radius::from_pow2(-8)),
            Ball::from_int(ibig!(10)).powi(1000, 53),
        ];
        for x in cases {
            for digits in [3usize, 6, 12] {
                let s = x.to_str_digits(digits, false);
                let y: Ball = s.parse().unwrap();
                assert!(
                    y.contains(&x),
                    "round trip failed: {s:?} does not enclose {x:?}"
                );
            }
        }
    }
}
