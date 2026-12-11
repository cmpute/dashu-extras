//! `Display` for the crate's types: [`QuadraticSurd`] here (the integer rings and the
//! continued fraction arrive with their stages).
//!
//! The surd rendering drops every trivial part: a unit surd coefficient renders as `√d`
//! (never `1√d`), a zero rational part vanishes, and the denominator is omitted when 1 —
//! `√2`, `(1 + √5)/2`, `2 + 3√5`, `-7`, `3/2`.

use crate::bases::QuadraticBase;
use crate::cf::PeriodicContinuedFraction;
use crate::forms::QuadraticForm;
use crate::quad_int::QuadraticInteger;
use crate::surd::QuadraticSurd;
use core::fmt::{Display, Formatter};
use dashu_base::{Sign, UnsignedAbs};
use dashu_int::IBig;

/// Renders the numerator/denominator shape shared by the public `Display` and the internal
/// part-level rendering (the quadruple `(p, q, d, r)`, not necessarily a live value).
pub(crate) fn render_surd_parts(
    f: &mut Formatter<'_>,
    p: &IBig,
    q: &IBig,
    d: &IBig,
    r: &IBig,
) -> core::fmt::Result {
    debug_assert!(r.sign() == Sign::Positive);
    if q.is_zero() {
        if r.is_one() {
            write!(f, "{p}")
        } else {
            write!(f, "{p}/{r}")
        }
    } else {
        let q_mag = q.clone().unsigned_abs();
        // The surd coefficient: √d for ±1, |q|√d otherwise.
        let surd_term = if q_mag.is_one() {
            format!("√{d}")
        } else {
            format!("{q_mag}√{d}")
        };
        let numerator = if p.is_zero() {
            if q.sign() == Sign::Negative {
                format!("-{surd_term}")
            } else {
                surd_term
            }
        } else if q.sign() == Sign::Negative {
            format!("{p} - {surd_term}")
        } else {
            format!("{p} + {surd_term}")
        };
        if r.is_one() {
            f.write_str(&numerator)
        } else {
            write!(f, "({numerator})/{r}")
        }
    }
}

impl core::fmt::Display for QuadraticSurd {
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        render_surd_parts(f, &self.p, &self.q, &self.d, &self.r)
    }
}

impl core::fmt::Display for QuadraticForm {
    /// The polynomial in `x`, `y`, the `dashu-poly` term conventions: omitted `±1`
    /// coefficients, `*` between coefficient and indeterminates, the sign carried
    /// inside the coefficient — `x^2 + x*y + 6*y^2`, `2*x^2 - x*y + 3*y^2`.
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        let mut first = true;
        for (coeff, body) in [(&self.a, "x^2"), (&self.b, "x*y"), (&self.c, "y^2")] {
            if coeff.is_zero() {
                continue;
            }
            let s = coeff.to_string();
            let stripped = s.strip_prefix('-');
            let negative = stripped.is_some_and(|mag| (-coeff.clone()).to_string() == mag);
            let mag = if negative {
                stripped.expect("checked above")
            } else {
                s.as_str()
            };
            let body = if mag == "1" {
                body.to_string()
            } else {
                format!("{mag}*{body}")
            };
            match (first, negative) {
                (true, false) => f.write_str(&body)?,
                (true, true) => write!(f, "-{body}")?,
                (false, negative) => write!(f, " {} {body}", if negative { '-' } else { '+' })?,
            }
            first = false;
        }
        if first {
            // Unreachable on a reduced form (`a` and `c` are positive); kept as the
            // total-function backstop, like `Poly`'s renderer.
            f.write_str("0")
        } else {
            Ok(())
        }
    }
}

impl Display for PeriodicContinuedFraction {
    /// The bracket notation: `[a₀; (b₁, …, bₘ)]` when periodic, `[a₀; c₁, …, cₖ]`
    /// when finite (no empty parens), and `[a₀]` alone for integers.
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        write!(f, "[{}", self.prefix[0])?;
        for (i, a) in self.prefix[1..].iter().enumerate() {
            write!(f, "{} {a}", if i == 0 { ";" } else { "," })?;
        }
        if !self.period.is_empty() {
            write!(f, "{} (", if self.prefix.len() > 1 { "," } else { ";" })?;
            for (i, b) in self.period.iter().enumerate() {
                if i > 0 {
                    f.write_str(", ")?;
                }
                write!(f, "{b}")?;
            }
            f.write_str(")")?;
        }
        f.write_str("]")
    }
}

impl<B: QuadraticBase> core::fmt::Display for QuadraticInteger<B> {
    /// The base's notation through its `SYMBOL`: `3`, `i`, `2i`, `-3-2i`, `1+ω` — the
    /// unit coefficient is spelled bare, and a zero coordinate drops its term.
    fn fmt(&self, f: &mut Formatter<'_>) -> core::fmt::Result {
        let symbol = B::SYMBOL;
        if self.b.is_zero() {
            return write!(f, "{}", self.a);
        }
        let b_mag = self.b.clone().unsigned_abs();
        let b_term = if b_mag.is_one() {
            symbol.to_string()
        } else {
            format!("{b_mag}{symbol}")
        };
        if self.a.is_zero() {
            if self.b.sign() == Sign::Negative {
                return write!(f, "-{b_term}");
            }
            return f.write_str(&b_term);
        }
        if self.b.sign() == Sign::Negative {
            write!(f, "{}-{b_term}", self.a)
        } else {
            write!(f, "{}+{b_term}", self.a)
        }
    }
}
