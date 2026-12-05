//! The field path: Euclid with monic steps.

use crate::poly::Poly;
use crate::ring::Field;

impl<C: Field<Ctx = ()>> Poly<C> {
    /// The monic Euclidean gcd — **the field path**, crate-internal: the public [`Poly::gcd`]
    /// (Stage 7) runs the fraction-free PRS over every [`GcdRing`](crate::GcdRing)
    /// coefficient, and this monic Euclid is what `lcm`, Yun and the cross-check tests lean
    /// on. `gcd(f, 0) == monic(f)`, `gcd(0, 0) == 0`.
    ///
    /// Deliberately no half-gcd dispatch here: over ℚ the monic divisions' rational swell
    /// dominates, and the half-gcd's matrix bookkeeping measured a stable 3× *slower* than
    /// this chain on `RatPoly` (release, degree 24–96 — see [`super::hgcd`]'s module doc).
    /// The half-gcd serves the ℤ/p tier, where coefficients never swell.
    pub(crate) fn gcd_monic(&self, other: &Self) -> Self {
        debug_assert!(self.is_normal() && other.is_normal());
        let (mut a, mut b) = (self.clone(), other.clone());
        while !b.is_zero() {
            let r = a.rem(&b);
            a = b;
            b = r;
        }
        a.monic()
    }

    /// The least common multiple, monic-normalized (`lcm(f, 0) == 0` — the absorbing zero):
    /// `(f / gcd(f, g)) · g` — exact over a field, the monic associate of the ideal-theoretic
    /// lcm.
    pub fn lcm(&self, other: &Self) -> Self {
        debug_assert!(self.is_normal() && other.is_normal());
        if self.is_zero() || other.is_zero() {
            return Self::new();
        }
        self.div(&self.gcd_monic(other)).mul(other).monic()
    }
}

#[cfg(test)]
mod tests {
    use dashu_macros::rbig;
    use dashu_ratio::RBig;

    use crate::poly::{Poly, RatPoly};

    fn rp(c: &[i64]) -> RatPoly {
        c.iter().map(|&x| RBig::from(x)).collect()
    }

    /// The fixed pathological pair (Collins' classic): the ℚ remainder sequence's
    /// coefficients swell exactly the way fraction-free algorithms were invented to bound.
    fn collins_pair() -> (RatPoly, RatPoly) {
        (
            rp(&[-5, 2, 8, 0, -3, 0, 1, 0, 1]), // x⁸ + x⁶ − 3x⁴ − 3x³ + 8x² + 2x − 5
            rp(&[21, -9, -4, 0, 5, 0, 3]),      // 3x⁶ + 5x⁴ − 4x² − 9x + 21
        )
    }

    #[test]
    fn gcd_table_and_divisibility() {
        let f = rp(&[6, 7, 1]); // (x + 1)(x + 6)
        let g = rp(&[2, 5, 3]); // (x + 1)(3x + 2)
        let d = f.gcd_monic(&g);
        assert_eq!(d, rp(&[1, 1])); // monic x + 1
        // d | f and d | g
        assert!(f.div_exact(&d).is_some());
        assert!(g.div_exact(&d).is_some());
        // gcd(f/d, g/d) is a unit
        let fd = f.div_exact(&d).unwrap();
        let gd = g.div_exact(&d).unwrap();
        assert_eq!(fd.gcd_monic(&gd), rp(&[1]));

        // Degenerate conventions.
        assert_eq!(f.gcd_monic(&RatPoly::zero()), f.clone().monic());
        assert_eq!(RatPoly::zero().gcd_monic(&f), f.monic());
        assert!(RatPoly::zero().gcd_monic(&RatPoly::zero()).is_zero());
        // gcd(f, f) is the monic associate of f.
        assert_eq!(f.gcd_monic(&f), f.clone().monic());
        // Non-monic inputs: gcd comes out monic (lc == 1) — here x + 1/2.
        assert_eq!(
            rp(&[2, 4]).gcd_monic(&rp(&[4, 8])),
            Poly::from_vec(vec![rbig!(1 / 2), RBig::ONE])
        );
    }

    #[test]
    fn gcd_determinism_double_run() {
        let (f, g) = collins_pair();
        assert_eq!(f.gcd_monic(&g), f.gcd_monic(&g));
        // The classic pair is coprime.
        assert_eq!(f.gcd_monic(&g), rp(&[1]));
    }

    #[test]
    fn lcm_table() {
        let f = rp(&[6, 7, 1]); // (x + 1)(x + 6)
        let g = rp(&[2, 5, 3]); // (x + 1)(3x + 2)
        let l = f.lcm(&g);
        // lcm is monic and divisible by both.
        assert_eq!(l.lc(), Some(&RBig::ONE));
        assert!(l.div_exact(&f).is_some());
        assert!(l.div_exact(&g).is_some());
        // deg lcm = deg f + deg g − deg gcd.
        assert_eq!(l.degree(), Some(3));
        // (x + 1)(x + 6)(x + 2/3) = x³ + 23/3·x² + 32/3·x + 4
        assert_eq!(
            l,
            Poly::from_vec(vec![rbig!(4), rbig!(32 / 3), rbig!(23 / 3), RBig::ONE])
        );
        // lcm(f, 0) = 0; lcm(f, f) = monic(f).
        assert!(f.lcm(&RatPoly::zero()).is_zero());
        assert_eq!(f.lcm(&f), f.clone().monic());
        // Constants: lcm(c₁, c₂) is 1 (monic normalization).
        assert_eq!(rp(&[6]).lcm(&rp(&[10])), rp(&[1]));
    }

    #[test]
    fn pathological_pair_completes() {
        // The motivating case for Stage 7: run the ℚ remainder chain to the end — it
        // terminates with correct gcd despite the coefficient swell (RBig absorbs it).
        let (f, g) = collins_pair();
        let mut a = f.clone();
        let mut b = g.clone();
        let mut steps = 0;
        while !b.is_zero() {
            let r = a.rem(&b);
            a = b;
            b = r;
            steps += 1;
        }
        assert!(steps >= 5, "expected a long remainder chain, got {steps}");
        assert_eq!(a.monic(), rp(&[1]));
        // The swell is real: some intermediate carries multi-digit numerators (this is what
        // primitive/subresultant PRS bound away over ℤ).
        let mut a = f.clone();
        let mut b = g.clone();
        let mut max_digits = 0usize;
        while !b.is_zero() {
            for c in b.coeffs() {
                let digits = c.numerator().to_string();
                max_digits = max_digits.max(digits.trim_start_matches('-').len());
            }
            let r = a.rem(&b);
            a = b;
            b = r;
        }
        assert!(
            max_digits > 10,
            "expected coefficient swell, max {max_digits} digits"
        );
    }
}
