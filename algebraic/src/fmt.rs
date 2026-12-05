//! Decimal rendering: a proven-correct decimal prefix at a chosen precision.

use core::fmt::{self, Display, Formatter};

use dashu_base::Sign;
use dashu_int::{IBig, UBig};
use dashu_poly::IntPoly;
use dashu_ratio::RBig;

use crate::cmp::bisect_once;
use crate::number::RealAlgebraic;
use crate::refine::{floor_rational, newton_refine};

/// The default decimal precision of [`Display`]: 16 digits after the point.
pub const DISPLAY_PRECISION: usize = 16;

impl RealAlgebraic {
    /// The decimal prefix of the value: `prec` digits after the point, sign included.
    ///
    /// The digits are a *proven* prefix of the true decimal expansion — exact interval
    /// refinement decides every shown digit (agreement of the endpoint floors after
    /// scaling), with no rounding of the last digit. Algebraic values have infinite or
    /// eventually-periodic expansions; what is rendered is an enclosure prefix, not a
    /// full expansion.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_algebraic::RealAlgebraic;
    /// use dashu_int::IBig;
    /// use dashu_poly::IntPoly;
    ///
    /// let f: IntPoly = [IBig::from(-2), IBig::ZERO, IBig::ONE].into_iter().collect();
    /// let sqrt2 = RealAlgebraic::root_of(&f, 1).unwrap();
    /// assert_eq!(sqrt2.to_string_prec(6), "1.414213");
    /// assert_eq!(RealAlgebraic::from(-3).to_string_prec(2), "-3.00");
    /// ```
    pub fn to_string_prec(&self, prec: usize) -> String {
        let negative = self.sign() == Sign::Negative;
        // Digits are decided on |v|: the reflected polynomial (its root is −v) on the
        // flipped interval.
        let (poly, lo, hi) = if negative {
            let reflected = Self::reflect(&self.poly);
            (reflected, -self.hi.clone(), -self.lo.clone())
        } else {
            (self.poly.clone(), self.lo.clone(), self.hi.clone())
        };
        let digits = decimal_digits(&poly, lo, hi, prec);
        let scale = IBig::from(UBig::from(10u8).pow(prec));
        let (int_part, rem) = dashu_base::DivRem::div_rem(digits, &scale);
        debug_assert!(rem.sign() != Sign::Negative && int_part.sign() != Sign::Negative);
        let mut out = String::new();
        if negative {
            out.push('-');
        }
        out.push_str(&int_part.to_string());
        if prec > 0 {
            let frac = format!("{:0>width$}", rem.to_string(), width = prec);
            out.push('.');
            out.push_str(&frac);
        }
        out
    }
}

impl Display for RealAlgebraic {
    /// The decimal prefix at the crate default precision
    /// ([`DISPLAY_PRECISION`] digits after the point).
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_prec(DISPLAY_PRECISION))
    }
}

impl RealAlgebraic {
    /// `P(−x)`: negate the odd-degree coefficients (the reflection automorphism —
    /// the root `r` of `P` becomes the root `−r`).
    pub(crate) fn reflect(p: &IntPoly) -> IntPoly {
        p.coeffs()
            .iter()
            .enumerate()
            .map(|(i, c)| if i % 2 == 1 { -c.clone() } else { c.clone() })
            .collect()
    }
}

/// `floor(|v| · 10^prec)` for the root isolated by `[lo, hi]`: interval-Newton
/// pre-refinement to comfortably beyond the decimal scale, then endpoint-floor
/// agreement (with sign-bisection as the rare boundary-case fallback — an irrational
/// value sits a positive distance from every scaled grid point; a rational one is the
/// exact singleton).
fn decimal_digits(poly: &IntPoly, lo: RBig, hi: RBig, prec: usize) -> IBig {
    let scale = RBig::from(UBig::from(10u8).pow(prec));
    let (mut lo, mut hi) = newton_refine(poly, lo, hi, prec * 4 + 16);
    loop {
        let fl = floor_rational(&(&lo * &scale));
        let fh = floor_rational(&(&hi * &scale));
        if fl == fh {
            return fl;
        }
        bisect_once(poly, &mut lo, &mut hi);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn sqrt2() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap()
    }

    #[test]
    fn known_decimal_prefixes() {
        // √2 = 1.41421356237309504880…
        assert_eq!(sqrt2().to_string_prec(0), "1");
        assert_eq!(sqrt2().to_string_prec(1), "1.4");
        assert_eq!(sqrt2().to_string_prec(6), "1.414213");
        assert_eq!(sqrt2().to_string_prec(16), "1.4142135623730950");
        assert_eq!(
            sqrt2().to_string_prec(30),
            "1.414213562373095048801688724209"
        );

        // −√2 = −1.41421356…
        let neg = RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 0).unwrap();
        assert_eq!(neg.to_string_prec(6), "-1.414213");
        assert_eq!(neg.to_string_prec(0), "-1"); // |v| = 1.414 → prefix "1", sign −

        // φ = 1.61803398874989484820…
        let phi = RealAlgebraic::root_of(&ip(&[-1, -1, 1]), 1).unwrap();
        assert_eq!(phi.to_string_prec(4), "1.6180");
        assert_eq!(phi.to_string_prec(10), "1.6180339887");

        // 2^(1/4) = 1.18920711500272106671…
        let r4 = RealAlgebraic::root_of(&ip(&[-2, 0, 0, 0, 1]), 1).unwrap();
        assert_eq!(r4.to_string_prec(8), "1.18920711");

        // Rationals: exact prefixes (with zeros — a prefix, not shortest-repr).
        assert_eq!(
            RealAlgebraic::from(rbig!(1 / 3)).to_string_prec(5),
            "0.33333"
        );
        assert_eq!(RealAlgebraic::from(rbig!(1 / 2)).to_string_prec(3), "0.500");
        assert_eq!(
            RealAlgebraic::from(rbig!(-2 / 3)).to_string_prec(4),
            "-0.6666"
        );
        assert_eq!(RealAlgebraic::zero().to_string_prec(3), "0.000");
        assert_eq!(RealAlgebraic::from(7).to_string_prec(0), "7");
        assert_eq!(RealAlgebraic::from(-7).to_string_prec(2), "-7.00");
    }

    #[test]
    fn display_default_precision() {
        assert_eq!(sqrt2().to_string(), "1.4142135623730950");
        assert_eq!(
            format!("{}", RealAlgebraic::from(rbig!(1 / 4))),
            "0.2500000000000000"
        );
        assert_eq!(DISPLAY_PRECISION, 16);
    }

    #[test]
    fn boundary_values_decide_their_digits() {
        // A value just above a scaled grid point exercises the agreement loop:
        // 1000000·x − 1414214 has root 1.414214 (exactly on the grid at 6 digits).
        let v = RealAlgebraic::root_of(&ip(&[-1414214, 1000000]), 0).unwrap();
        assert_eq!(v.to_string_prec(6), "1.414214");
        // And one just below: 1.4142139… truncates to 1.414213 at 6 digits.
        let w = RealAlgebraic::root_of(&ip(&[-14142139, 10000000]), 0).unwrap();
        assert_eq!(w.to_string_prec(6), "1.414213");
        assert_eq!(w.to_string_prec(7), "1.4142139");
    }
}
