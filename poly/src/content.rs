//! Content, primitive part, and the canonical forms.
//!
//! Two canonicalization conventions live side by side: over a
//! [`GcdRing`] (ℤ and its images) the canonical form is *primitive with positive leading
//! coefficient* — [`Poly::primitive_part`]'s job; over a [`Field`] (ℚ and friends) it is
//! *monic* — [`Poly::monic`]'s job. A ℤ leading coefficient is not invertible, so `monic` is
//! deliberately field-only and `primitive_part` is deliberately gcd-tier-only.

use dashu_base::Signed;

use crate::poly::Poly;
use crate::ring::{ExactDiv, Field, GcdRing, IntegralDomain};

impl<C: GcdRing<Ctx = ()> + ExactDiv + Signed> Poly<C> {
    /// The content: the gcd of the coefficients, signed so that `self / content` has a
    /// positive leading coefficient (`content(0) == 0`, `content(c·f) == ±c·content(f)`).
    ///
    /// Over ℤ this is the integer content with the sign convention pinned by the
    /// canonical-form table: the primitive part — not the content — carries the positivity.
    pub fn content(&self) -> C {
        debug_assert!(self.is_normal());
        if self.is_zero() {
            return C::zero_in(&());
        }
        // Fold from zero: gcd(0, c) is the unit-canonical |c|, so a lone coefficient (or the
        // first fold step) already lands in the canonical non-negative value.
        let mut g = C::zero_in(&());
        for c in &self.coeffs {
            if g.is_one() {
                // The unit gcd can only stay a unit — stop folding.
                break;
            }
            g = g.gcd(c);
        }
        // Sign the content by the leading coefficient so the primitive part comes out
        // positive.
        if self
            .lc()
            .is_some_and(|lc| lc.sign() == dashu_base::Sign::Negative)
        {
            -g
        } else {
            g
        }
    }

    /// The primitive part `self / content(self)` — positive leading coefficient, content 1.
    /// The zero polynomial maps to itself.
    pub fn primitive_part(&self) -> Self {
        debug_assert!(self.is_normal());
        if self.is_zero() {
            return self.clone();
        }
        let content = self.content();
        let coeffs = self.coeffs.iter().map(|c| c.exact_div(&content)).collect();
        Self { coeffs }
    }

    /// The consuming [`Poly::primitive_part`] — same normalization, no intermediate clone.
    pub fn into_primitive_part(mut self) -> Self {
        debug_assert!(self.is_normal());
        if self.is_zero() {
            return self;
        }
        let content = self.content();
        for c in &mut self.coeffs {
            *c = c.exact_div(&content);
        }
        self
    }
}

impl<C: Field<Ctx = ()>> Poly<C> {
    /// The monic associate `self / lc(self)` (leading coefficient 1). The zero polynomial
    /// maps to itself. **Field only**: over ℤ the leading coefficient is generally not
    /// invertible — the ℤ canonical form is [`Poly::primitive_part`] (positive lc), not this.
    pub fn monic(&self) -> Self {
        debug_assert!(self.is_normal());
        match self.lc() {
            Some(lc) => self.div_scalar(lc),
            None => self.clone(),
        }
    }

    /// The consuming [`Poly::monic`].
    pub fn into_monic(mut self) -> Self {
        debug_assert!(self.is_normal());
        if let Some(lc) = self.lc().cloned() {
            self.div_scalar_assign(&lc);
        }
        self
    }
}

impl<C: IntegralDomain<Ctx = ()> + Signed + Ord> Poly<C> {
    /// The maximum norm: the largest `|c_i|` as a coefficient value (`0` for the zero
    /// polynomial) — the *height* of a polynomial. Needs an order, hence the `Ord` bound
    /// beyond [`SignedRing`](crate::SignedRing)'s sign.
    pub fn max_norm(&self) -> C {
        debug_assert!(self.is_normal());
        let abs = |c: &C| match c.sign() {
            dashu_base::Sign::Negative => -c.clone(),
            _ => c.clone(),
        };
        let mut m: Option<C> = None;
        for c in &self.coeffs {
            let a = abs(c);
            m = Some(match m {
                Some(cur) => cur.max(a),
                None => a,
            });
        }
        m.unwrap_or_else(|| C::zero_in(&()))
    }

    /// The height of the polynomial — the [`Poly::max_norm`] (max `|c_i|` as a coefficient
    /// value; the float tier's `bits()` is the bit-counting analogue).
    pub fn height(&self) -> C {
        self.max_norm()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_macros::{ibig, rbig};
    use dashu_ratio::RBig;

    use crate::poly::RatPoly;

    fn ip(c: &[i64]) -> Poly<IBig> {
        c.iter().map(|&x| IBig::from(x)).collect()
    }
    fn rp(c: &[i64]) -> RatPoly {
        c.iter().map(|&x| RBig::from(x)).collect()
    }

    #[test]
    fn content_times_primitive_part_is_identity() {
        for f in [
            ip(&[]),
            ip(&[0, 0]),
            ip(&[6]),
            ip(&[2, 4, 6]),
            ip(&[-4, -6, -2, -10]),
            ip(&[7, 0, 0]),
        ] {
            let c = f.content();
            let pp = f.primitive_part();
            assert_eq!(f, pp.mul_scalar(&c), "content·pp != f for {f:?}");
            // content(0) = 0 and pp(0) = 0 — the degenerate table.
            if f.is_zero() {
                assert!(c.is_zero() && pp.is_zero());
            }
        }
    }

    #[test]
    fn primitive_part_canonical_form() {
        // Positive leading coefficient, content 1, idempotent.
        let f = ip(&[-10, -5, -15, -5]); // −5·(2 + x + 3x² + x³) = −5·(x+1)(x²+2)… just check form
        let pp = f.primitive_part();
        assert_eq!(pp, ip(&[2, 1, 3, 1]));
        assert_eq!(pp.content(), ibig!(1));
        assert_eq!(pp.primitive_part(), pp); // pp(pp(f)) == pp(f)

        // The negative-leading case is what pins the content's sign.
        let g = ip(&[-2, -3, -1]); // −(x² + 3x + 2)
        assert_eq!(g.content(), ibig!(-1));
        assert_eq!(g.primitive_part(), ip(&[2, 3, 1]));

        // Constants: content(c) = ±c with the same sign rule.
        assert_eq!(ip(&[-12]).content(), ibig!(-12));
        assert_eq!(ip(&[12]).primitive_part(), ip(&[1]));

        // Consuming variant agrees.
        assert_eq!(f.clone().into_primitive_part(), f.primitive_part());
    }

    #[test]
    fn monic_over_field_only() {
        assert_eq!(rp(&[2, 2]).monic(), rp(&[1, 1])); // (2x + 2)/2 = x + 1
        assert_eq!(rp(&[4, 0, -2]).monic(), rp(&[-2, 0, 1])); // x² − 2
        assert!(RatPoly::zero().monic().is_zero());
        // monic divides by the *leading* coefficient: (3 + 9x)/9 = x + 1/3.
        assert_eq!(
            rp(&[3, 9]).into_monic(),
            Poly::from_vec(vec![rbig!(1 / 3), RBig::ONE])
        );
    }

    #[test]
    fn max_norm_and_height() {
        assert_eq!(ip(&[1, -5, 3]).max_norm(), ibig!(5));
        assert_eq!(ip(&[1, -5, 3]).height(), ibig!(5));
        assert_eq!(ip(&[-7]).max_norm(), ibig!(7));
        assert!(ip(&[]).max_norm().is_zero());
        // ℚ coefficients take the same path.
        let q = Poly::from_vec(vec![rbig!(1 / 2), rbig!(-3 / 4), rbig!(1 / 8)]);
        assert_eq!(q.max_norm(), rbig!(3 / 4));
    }
}
