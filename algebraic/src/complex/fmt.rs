//! Decimal rendering: `Display`/`to_string_prec` as `(re_prefix + im_prefix·i)` with
//! both coordinates proven prefixes — per-coordinate endpoint-floor
//! agreement on the isolating rectangle, the real crate's `to_string_prec` recipe per
//! axis, no polynomial re-derivation (the rectangle alone certifies every shown
//! digit). One complex-specific subtlety: a coordinate can be *exactly* zero inside a
//! positive-width span (`i`'s real part) — the floors then straddle zero forever, so
//! a span inside ±10^−prec renders as the zero prefix (a proven enclosure prefix).

use core::fmt::{self, Display, Formatter};

use dashu_base::Sign;
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;

use crate::fmt::DISPLAY_PRECISION;
use crate::refine::{floor_rational, newton_refine};

use super::number::{ComplexAlgebraic, point_is_root};
use super::refine::krawczyk_refine;
use super::winding::edge_polys;

impl ComplexAlgebraic {
    /// The decimal prefix of the value: `prec` digits after the point for both
    /// coordinates, rendered `"(re + im·i)"` — a negative imaginary part renders as
    /// `"(re − |im|i)"`.
    ///
    /// The digits are a *proven* prefix of the true decimal expansions of both
    /// coordinates — exact rectangle refinement decides every shown digit (agreement
    /// of the endpoint floors after scaling), with no rounding of the last digit. A
    /// coordinate within ±10^−prec of zero renders as the zero prefix.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_algebraic::ComplexAlgebraic;
    /// use dashu_int::IBig;
    /// use dashu_poly::IntPoly;
    ///
    /// // x² + 2: i√2 (k = 1) renders the √2 prefix on the imaginary axis.
    /// let f: IntPoly = [IBig::from(2), IBig::ZERO, IBig::ONE].into_iter().collect();
    /// let v = ComplexAlgebraic::root_of(&f, 1).unwrap();
    /// assert_eq!(v.to_string_prec(6), "(0.000000 + 1.414213i)");
    /// assert_eq!(ComplexAlgebraic::from(-3).to_string_prec(2), "(-3.00 + 0.00i)");
    /// ```
    pub fn to_string_prec(&self, prec: usize) -> String {
        let spans = self.spans_refined_for_display(prec);
        let re = axis_prefix(&spans.0, &spans.1, prec);
        let im = axis_prefix(&spans.2, &spans.3, prec);
        match im.strip_prefix('-') {
            Some(mag) => format!("({re} - {mag}i)"),
            None => format!("({re} + {im}i)"),
        }
    }

    /// Both coordinate spans refined until every shown digit is decided: bulk
    /// refinement to `4·prec + 16` bits, then doubling until each axis's floors
    /// agree. A coordinate that lies **exactly on a decimal grid point** (re = 1/4
    /// at 6 fractional digits, say) never floor-agrees — the spans keep positive
    /// width under any refinement — so the straddled grid point is decided exactly
    /// against the minimal polynomial: the coordinate equals it iff the polynomial
    /// has a root on the axis-parallel segment through it (the same slice-gcd test
    /// the invariant funnel uses). Found live by the fuzz oracle (seed 31337: the
    /// re-part of the roots of −2x² + x − 4 is exactly 1/4).
    fn spans_refined_for_display(&self, prec: usize) -> (RBig, RBig, RBig, RBig) {
        let mut s = (
            self.re_lo.clone(),
            self.re_hi.clone(),
            self.im_lo.clone(),
            self.im_hi.clone(),
        );
        if self.re_lo == self.re_hi && self.im_lo == self.im_hi {
            return s; // the exact point: digits are already decided
        }
        let scale = RBig::from(UBig::from(10u8).pow(prec));
        let mut target = prec * 4 + 16;
        let mut rounds = 0usize;
        // Grid points already ruled out per axis (the segment count is the
        // expensive step — each candidate is tested at most once).
        let mut tested: [Option<IBig>; 2] = [None, None];
        loop {
            rounds += 1;
            assert!(rounds <= 64, "the display decision never converged");
            s = if self.im_lo == self.im_hi && self.im_lo == RBig::ZERO {
                let (lo, hi) = newton_refine(&self.poly, s.0, s.1, target);
                (lo, hi, s.2, s.3)
            } else {
                krawczyk_refine(&self.poly, s.0, s.1, s.2, s.3, target)
            };
            if axis_decided(&s.0, &s.1, prec) && axis_decided(&s.2, &s.3, prec) {
                return s;
            }
            // Grid-collision rescue: an axis whose scaled floors are adjacent may
            // hold a coordinate exactly on the grid point between them — the
            // polynomial decides, and a hit collapses the span to that point.
            // (`tested` memoizes ruled-out grid points per axis — the segment
            // count is the expensive step.)
            for (axis, tested_slot) in tested.iter_mut().enumerate() {
                // (scoped borrows: the rescue may collapse this axis' span)
                let (lo, hi, fl, fh, grid) = {
                    let (lo, hi) = if axis == 0 {
                        (&s.0, &s.1)
                    } else {
                        (&s.2, &s.3)
                    };
                    let fl = floor_rational(&(lo * &scale));
                    let fh = floor_rational(&(hi * &scale));
                    let grid = RBig::from(fh.clone()) / &scale;
                    (lo.clone(), hi.clone(), fl, fh, grid)
                };
                if fh != fl.clone() + IBig::ONE {
                    continue; // floors agree (done) or are far apart (keep refining)
                }
                if tested_slot.is_some() {
                    continue; // this axis' nearest grid point is already ruled out
                }
                if !(lo < grid && grid <= hi) {
                    continue;
                }
                // edge_polys parametrizes the segment by t ∈ [0, 1] — the root
                // count runs over the parameter interval, not the coordinates.
                // A degenerate all-zero pair (the whole segment on a root —
                // impossible for a nonzero minpoly, but guarded all the same)
                // carries no count.
                // The other axis may already have collapsed (its rescue hit
                // first): the "segment" is then the single Gaussian point
                // (grid, other-grid) — and f vanishing there decides directly.
                // (Degenerate edge_polys would return the all-zero pair, which
                // the gcd count would misread as "not on the line" — the exact
                // trap of a root with BOTH coordinates on the grid, found by the
                // oracle's replay of −2x²−2x−5 = roots (−1 ± 3i)/2.)
                let on_line = if axis == 0 {
                    if s.2 == s.3 {
                        point_is_root(&self.poly, &grid, &s.2)
                    } else {
                        let (a, b) = edge_polys(
                            &self.poly,
                            &(grid.clone(), s.2.clone()),
                            &(grid.clone(), s.3.clone()),
                        );
                        let g = a.gcd(&b);
                        !g.is_zero() && g.count_real_roots(&RBig::ZERO, &RBig::ONE) == 1
                    }
                } else if s.0 == s.1 {
                    point_is_root(&self.poly, &s.0, &grid)
                } else {
                    let (a, b) = edge_polys(
                        &self.poly,
                        &(s.0.clone(), grid.clone()),
                        &(s.1.clone(), grid.clone()),
                    );
                    let g = a.gcd(&b);
                    !g.is_zero() && g.count_real_roots(&RBig::ZERO, &RBig::ONE) == 1
                };
                if on_line {
                    match axis {
                        0 => {
                            s.0 = grid.clone();
                            s.1 = grid;
                        }
                        _ => {
                            s.2 = grid.clone();
                            s.3 = grid;
                        }
                    }
                } else {
                    *tested_slot = Some(fl);
                }
            }
            if axis_decided(&s.0, &s.1, prec) && axis_decided(&s.2, &s.3, prec) {
                return s;
            }
            target *= 2;
        }
    }
}

/// Whether every digit of the coordinate isolated by `[lo, hi]` is decided at
/// `prec` fractional digits: the scaled endpoint floors agree (on the magnitude
/// span, once the sign is settled), or the span is the zero-straddle that renders as
/// the zero prefix.
fn axis_decided(lo: &RBig, hi: &RBig, prec: usize) -> bool {
    let scale = RBig::from(UBig::from(10u8).pow(prec));
    if lo <= &RBig::ZERO && &RBig::ZERO <= hi {
        return hi - lo < RBig::ONE / &scale;
    }
    let (mlo, mhi) = if hi < &RBig::ZERO {
        (-hi, -lo)
    } else {
        (lo.clone(), hi.clone())
    };
    floor_rational(&(&mlo * &scale)) == floor_rational(&(&mhi * &scale))
}

/// Render the decided coordinate span (see [`axis_decided`]).
fn axis_prefix(lo: &RBig, hi: &RBig, prec: usize) -> String {
    let scale = RBig::from(UBig::from(10u8).pow(prec));
    // The zero-straddle shortcut: any value in the span has the zero prefix.
    if lo <= &RBig::ZERO && &RBig::ZERO <= hi {
        let mut out = String::from("0");
        if prec > 0 {
            out.push('.');
            out.push_str(&"0".repeat(prec));
        }
        return out;
    }
    let negative = hi < &RBig::ZERO;
    let (mlo, mhi) = if negative {
        (-hi, -lo)
    } else {
        (lo.clone(), hi.clone())
    };
    let digits = floor_rational(&(&mlo * &scale));
    debug_assert_eq!(digits, floor_rational(&(&mhi * &scale)));
    debug_assert!(digits.sign() != Sign::Negative);
    let iscale = IBig::from(UBig::from(10u8).pow(prec));
    let (int_part, rem) = dashu_base::DivRem::div_rem(digits, &iscale);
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

impl Display for ComplexAlgebraic {
    /// The decimal prefix at the crate default precision
    /// ([`DISPLAY_PRECISION`] digits after the point, per coordinate).
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_string_prec(DISPLAY_PRECISION))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::RealAlgebraic;
    use dashu_poly::IntPoly;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    #[test]
    fn known_decimal_prefixes() {
        // i: exactly "(0.00… + 1.00…i)" — the zero-straddle real coordinate.
        assert_eq!(ComplexAlgebraic::i().to_string_prec(3), "(0.000 + 1.000i)");
        // i√2: the √2 prefix on the imaginary axis, 0 on the real one.
        let v = ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap();
        assert_eq!(v.to_string_prec(6), "(0.000000 + 1.414213i)");
        assert_eq!(
            v.to_string_prec(16),
            "(0.0000000000000000 + 1.4142135623730950i)"
        );
        // The conjugate renders the minus spelling.
        assert_eq!(v.conjugate().to_string_prec(4), "(0.0000 - 1.4142i)");
        // A negative real part and a negative imaginary part together.
        let w = ComplexAlgebraic::root_of(&ip(&[1, 0, 0, 0, 1]), 0).unwrap(); // e^{5iπ/4}
        assert_eq!(w.to_string_prec(4), "(-0.7071 - 0.7071i)");
        // Gaussian rationals render exact prefixes.
        assert_eq!(
            ComplexAlgebraic::from(-3).to_string_prec(2),
            "(-3.00 + 0.00i)"
        );
        // √2 embedded: the real-axis prefix.
        let s = ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap());
        assert_eq!(s.to_string_prec(4), "(1.4142 + 0.0000i)");
    }

    #[test]
    fn display_default_precision() {
        assert_eq!(
            ComplexAlgebraic::i().to_string(),
            "(0.0000000000000000 + 1.0000000000000000i)"
        );
        assert_eq!(
            format!("{}", ComplexAlgebraic::from((RBig::from(1), -RBig::ONE))),
            "(1.0000000000000000 - 1.0000000000000000i)"
        );
        assert_eq!(DISPLAY_PRECISION, 16);
    }

    #[test]
    fn deep_digits_decide() {
        // 40 digits of i√2's imaginary part: exactly the √2 prefix.
        let v = ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap();
        assert_eq!(
            v.to_string_prec(40),
            "(0.0000000000000000000000000000000000000000 + 1.4142135623730950488016887242096980785696i)"
        );
    }
}
