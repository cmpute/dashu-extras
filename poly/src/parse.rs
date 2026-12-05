//! `FromStr` for [`Poly`] — the [`Display`](core::fmt::Display) syntax.
//!
//! The grammar is exactly what [`fmt`](crate) writes: descending `coef`, `coef*x`,
//! `coef*x^k`, `x`, `x^k` terms joined by `" + "` / `" - "` (spaces carry the split —
//! `CBig`'s internal `1+2i` algebraic notation contains no spaces, so complex
//! coefficients stay intact), each coefficient delegated to `C`'s own `FromStr`. The
//! zero polynomial is `"0"`.

use core::str::FromStr;

use crate::poly::Poly;
use crate::ring::Ring;

/// A failed polynomial parse: malformed structure, or a coefficient `C` rejected its
/// substring.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsePolyError<E> {
    /// The term/term-by-term structure did not match the `Display` grammar.
    Malformed(&'static str),
    /// A coefficient substring failed to parse.
    Coefficient(E),
}

impl<E: core::fmt::Display> core::fmt::Display for ParsePolyError<E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Malformed(what) => write!(f, "malformed polynomial: {what}"),
            Self::Coefficient(e) => write!(f, "bad coefficient: {e}"),
        }
    }
}

impl<E: core::fmt::Display + core::fmt::Debug> std::error::Error for ParsePolyError<E> {}

impl<C> FromStr for Poly<C>
where
    C: Ring<Ctx = ()> + FromStr,
{
    type Err = ParsePolyError<C::Err>;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        if s.is_empty() {
            return Err(ParsePolyError::Malformed("empty input"));
        }
        if s == "0" {
            return Ok(Poly::zero());
        }

        // Signed term split at depth 0: Display joins terms with " + " / " - " and glues a
        // leading "-"; parenthesized or space-free coefficient bodies never match.
        let mut terms: Vec<(bool, &str)> = Vec::new(); // (negative, body)
        // Term split at depth 0 on Display's " + " / " - " separators. A separator minus
        // is a *true negation* of a faithful magnitude (fmt.rs guarantees faithfulness
        // whenever it emits that form); any other leading '-' — a first term like
        // "-3+4i*x^2" — belongs to the coefficient's own notation and travels raw into
        // `C::from_str` (the two are distinguishable precisely because Display emits
        // " + -c…*x" when the coefficient's sign cannot be stripped faithfully).
        let bytes = s.as_bytes();
        let mut start = 0;
        let mut negate = false;
        let mut i = 0;
        let mut depth = 0usize;
        while i < bytes.len() {
            match bytes[i] {
                b'(' => depth += 1,
                b')' => depth = depth.saturating_sub(1),
                b'+' | b'-'
                    if depth == 0
                        && i >= 1
                        && bytes[i - 1] == b' '
                        && i + 1 < bytes.len()
                        && bytes[i + 1] == b' ' =>
                {
                    terms.push((negate, s[start..i - 1].trim()));
                    negate = bytes[i] == b'-';
                    start = i + 2;
                    i = start;
                    continue;
                }
                _ => {}
            }
            i += 1;
        }
        terms.push((negate, s[start..].trim()));

        let mut slots: Vec<Option<C>> = Vec::new();
        for (negative, body) in terms {
            if body.is_empty() {
                return Err(ParsePolyError::Malformed("empty term"));
            }
            // Coefficient/exponent: split at the trailing *x, or an implied coefficient ±1
            // (a leading '-' on those forms is the coefficient's, e.g. "-x^3").
            let (coef_str, exp) = match body.rfind("*x") {
                Some(pos) => {
                    let exp_part = &body[pos + 2..];
                    let exp = if exp_part.is_empty() {
                        1
                    } else if let Some(digits) = exp_part.strip_prefix('^') {
                        digits
                            .parse::<usize>()
                            .map_err(|_| ParsePolyError::Malformed("bad exponent"))?
                    } else {
                        return Err(ParsePolyError::Malformed("bad exponent"));
                    };
                    (&body[..pos], exp)
                }
                None => {
                    let (sign, rest) = match body.strip_prefix('-') {
                        Some(rest) => ("-1", rest),
                        None => ("1", body),
                    };
                    match rest.strip_prefix("x^") {
                        Some(digits) => {
                            let exp = digits
                                .parse::<usize>()
                                .map_err(|_| ParsePolyError::Malformed("bad exponent"))?;
                            (sign, exp)
                        }
                        _ if rest == "x" => (sign, 1),
                        _ => (body, 0),
                    }
                }
            };
            let mut coef = C::from_str(coef_str).map_err(ParsePolyError::Coefficient)?;
            if negative {
                coef = -coef;
            }
            if slots.len() <= exp {
                slots.resize(exp + 1, None);
            }
            slots[exp] = Some(coef);
        }

        let coeffs = slots
            .into_iter()
            .map(|slot| slot.unwrap_or_else(C::zero_in_ctx_free))
            .collect();
        Ok(Poly::from_vec(coeffs))
    }
}

/// The ctx-free zero construction `parse` needs (a tiny adapter so the closure above can
/// fill skipped slots without naming `()` through generic code twice).
trait ZeroCtxFree: Ring<Ctx = ()> {
    fn zero_in_ctx_free() -> Self;
}

impl<T: Ring<Ctx = ()>> ZeroCtxFree for T {
    fn zero_in_ctx_free() -> Self {
        T::zero_in(&())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_float::FBig;
    use dashu_float::round::mode::HalfEven;
    use dashu_int::IBig;

    type Dec = FBig<HalfEven, 10>;

    #[test]
    fn round_trip_display_parse() {
        let cases = [
            ("0", vec![0i64]),
            ("5", vec![5]),
            ("-5", vec![-5]),
            ("x^2 + 7*x + 6", vec![6, 7, 1]),
            ("3*x^2 - 1", vec![-1, 0, 3]),
            ("-x", vec![0, -1]),
            ("x^3 - 1", vec![-1, 0, 0, 1]),
        ];
        for (text, coeffs) in cases {
            let p: Poly<IBig> = text.parse().unwrap();
            let expected: Poly<IBig> = coeffs.iter().map(|&c| IBig::from(c)).collect();
            assert_eq!(p, expected, "{text}");
            assert_eq!(p.to_string(), text, "round trip {text}");
        }

        // Float coefficients parse through FBig's own grammar.
        let q: Poly<Dec> = "1.5*x^2 - 0.25*x + 10".parse().unwrap();
        let expected: Poly<Dec> = ["10", "-0.25", "1.5"]
            .iter()
            .map(|s| s.parse::<Dec>().unwrap())
            .collect();
        assert_eq!(q, expected);
        assert_eq!(q.to_string(), "1.5*x^2 - 0.25*x + 10");
    }

    #[test]
    fn complex_coefficients_survive_the_split() {
        use dashu_cmplx::CBig;
        // CBig's algebraic notation has no spaces, so terms stay intact through the split.
        // A coefficient whose sign lives inside its notation (both parts negative) prints
        // under a '+' separator with the raw string (fmt.rs's complex-safe rule).
        let p: Poly<CBig<HalfEven, 10>> = "1+2i*x^2 + -3-4i*x + 5".parse().unwrap();
        let c0: CBig<HalfEven, 10> = "5".parse().unwrap();
        let c1: CBig<HalfEven, 10> = "-3-4i".parse().unwrap();
        let c2: CBig<HalfEven, 10> = "1+2i".parse().unwrap();
        let expected: Poly<CBig<HalfEven, 10>> = vec![c0, c1, c2].into_iter().collect();
        assert_eq!(p, expected);
        assert_eq!(p.to_string(), "1+2i*x^2 + -3-4i*x + 5");

        // A cleanly-negatable complex coefficient (re<0<im) still uses the '-' separator.
        let q: Poly<CBig<HalfEven, 10>> = "-3+4i*x^2 + 7".parse().unwrap();
        assert_eq!(q.to_string(), "-3+4i*x^2 + 7");
        let round: Poly<CBig<HalfEven, 10>> = q.to_string().parse().unwrap();
        assert_eq!(round, q);
    }

    #[test]
    fn rejects_malformed_input() {
        let ok = || "x + 1".parse::<Poly<IBig>>().is_ok();
        assert!(ok());
        assert!("".parse::<Poly<IBig>>().is_err());
        assert!("x^".parse::<Poly<IBig>>().is_err());
        assert!("x^z".parse::<Poly<IBig>>().is_err());
        assert!("*x".parse::<Poly<IBig>>().is_err());
        assert!("x + ".parse::<Poly<IBig>>().is_err());
        // "1 ++ 2" is a single malformed term (the double + is not a separator):
        assert!("1 ++ 2".parse::<Poly<IBig>>().is_err());
    }
}
