//! Decimal rendering.
//!
//! Descending human order (the storage is ascending; only `Display` reverses), omitted
//! leading `±1` coefficients, `*` between coefficient and indeterminate, spaces around the
//! infix signs. The sign is read off the coefficient's own `Display` (a leading `-`), so no
//! ordering bound is needed on `C`.

use core::fmt::{self, Display, Formatter};

use crate::poly::Poly;
use crate::ring::Ring;

/// The `mag·x^i` monomial body of a term: the coefficient is omitted when it is `1` on a
/// non-constant term, and the indeterminate reads `x`, `x^i` (or nothing, on the constant).
fn term_body(mag: &str, i: usize) -> String {
    match i {
        0 => mag.to_string(),
        1 if mag == "1" => "x".to_string(),
        1 => format!("{mag}*x"),
        _ if mag == "1" => format!("x^{i}"),
        _ => format!("{mag}*x^{i}"),
    }
}

impl<C: Ring<Ctx = ()> + Display> Display for Poly<C> {
    /// Renders `f` in descending order: `poly![-1, 0, 3]` (i.e. `3x² − 1`) as `"3*x^2 - 1"`.
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }
        let mut first = true;
        for (i, c) in self.coeffs.iter().enumerate().rev() {
            let s = c.to_string();
            if s == "0" {
                continue; // interior zero slots render nothing
            }
            // The ± separator can absorb the coefficient's leading '-' only when the
            // strip is faithful — `Display(−c) == stripped`. That holds for ℤ/ℚ/floats
            // but NOT for complex coefficients (dashu's `CBig` renders −(−3−4i) as
            // "3+4i" while stripping "-3-4i" yields "3-4i"); for those the sign travels
            // inside the coefficient's own algebraic notation and the '+' separator
            // carries the raw string (round-trippable through `parse.rs`).
            let stripped = s.strip_prefix('-');
            let negative = stripped.is_some_and(|mag| (-c.clone()).to_string() == mag);
            let mag = if negative {
                stripped.expect("checked above")
            } else {
                s.as_str()
            };
            let body = term_body(mag, i);
            match (first, negative) {
                (true, false) => f.write_str(&body)?,
                (true, true) => write!(f, "-{body}")?,
                (false, negative) => write!(f, " {} {body}", if negative { '-' } else { '+' })?,
            }
            first = false;
        }
        if first {
            // Every coefficient was skipped — only reachable for the all-zero list, which the
            // normalization invariant forbids; kept as a total-function backstop.
            f.write_str("0")
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_macros::rbig;
    use dashu_ratio::RBig;

    fn ip(c: &[i64]) -> Poly<IBig> {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    #[test]
    fn display_pretty_table() {
        // The plan's Stage 5 pin (poly![-1, 0, 3] is 3x² − 1).
        assert_eq!(format!("{}", ip(&[-1, 0, 3])), "3*x^2 - 1");
        assert_eq!(format!("{}", ip(&[6, 7, 1])), "x^2 + 7*x + 6");
        assert_eq!(format!("{}", ip(&[0, 0, 1])), "x^2");
        assert_eq!(format!("{}", ip(&[0, -1])), "-x");
        assert_eq!(format!("{}", ip(&[5])), "5");
        assert_eq!(format!("{}", ip(&[-5])), "-5");
        assert_eq!(format!("{}", ip(&[-1, 0, 0, 1])), "x^3 - 1");
        assert_eq!(format!("{}", ip(&[0, 2])), "2*x");
        // Zero polynomial, and zero interior slots skipped.
        assert_eq!(format!("{}", ip(&[])), "0");
        assert_eq!(format!("{}", ip(&[1, 0, -3, 0, 5])), "5*x^4 - 3*x^2 + 1");
    }

    #[test]
    fn display_rational_coefficients() {
        let f = Poly::from_vec(vec![rbig!(-1 / 2), RBig::ZERO, RBig::ONE]);
        assert_eq!(format!("{f}"), "x^2 - 1/2");
    }
}
