//! Bézout coefficients over fields — the extended Euclidean algorithm.

use crate::poly::Poly;
use crate::ring::Field;

impl<C: Field<Ctx = ()>> Poly<C> {
    /// The extended gcd `(g, u, v)` with `u·self + v·other == g` and `g` monic (the zero
    /// triple when both inputs are zero, where "the" gcd is 0 and any pair works).
    ///
    /// Classic extended Euclid tracking the cofactor polynomials alongside the remainders
    /// (the half-gcd loses over ℚ — see `super::hgcd`'s module doc); the final monic
    /// normalization scales all three by the inverse of `g`'s leading coefficient, which
    /// keeps the identity exact.
    pub fn xgcd(&self, other: &Self) -> (Self, Self, Self) {
        debug_assert!(self.is_normal() && other.is_normal());
        // Invariant at every step: r_i == s_i·f + t_i·g (with f = self, g = other).
        let mut r0 = self.clone();
        let mut r1 = other.clone();
        let mut s0 = Poly::one();
        let mut s1 = Poly::zero();
        let mut t0 = Poly::zero();
        let mut t1 = Poly::one();
        while !r1.is_zero() {
            let (q, r) = r0.div_rem(&r1);
            let s2 = s0.sub(&s1.mul(&q));
            let t2 = t0.sub(&t1.mul(&q));
            r0 = r1;
            r1 = r;
            s0 = s1;
            s1 = s2;
            t0 = t1;
            t1 = t2;
        }
        if r0.is_zero() {
            // Both inputs zero: 0 = 0·f + 0·g.
            return (r0, Poly::zero(), Poly::zero());
        }
        // Scale the triple monic — one division by the leading coefficient, applied to all
        // three, preserves u·f + v·g == g exactly.
        let lc = r0.lc().cloned();
        match lc {
            Some(lc) => (r0.div_scalar(&lc), s0.div_scalar(&lc), t0.div_scalar(&lc)),
            None => (r0, s0, t0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;
    use dashu_ratio::RBig;

    use crate::poly::RatPoly;

    fn rp(c: &[i64]) -> RatPoly {
        c.iter().map(|&x| RBig::from(x)).collect()
    }

    #[test]
    fn bezout_identity_table() {
        let cases = [
            (rp(&[6, 7, 1]), rp(&[2, 5, 3])), // (x+1)(x+6), (x+1)(3x+2)
            (
                rp(&[-5, 2, 8, 0, -3, 0, 1, 0, 1]),
                rp(&[21, -9, -4, 0, 5, 0, 3]),
            ), // Collins
            (rp(&[12, 4]), rp(&[0, 3])),
            (rp(&[5]), rp(&[0, 0, 7])),
        ];
        for (f, g) in cases {
            let (d, u, v) = f.xgcd(&g);
            assert_eq!(
                u.mul(&f).add(&v.mul(&g)),
                d,
                "Bézout failed for {f:?}, {g:?}"
            );
            assert!(
                d.is_zero() || d.lc() == Some(&RBig::ONE),
                "gcd not monic: {d:?}"
            );
        }
    }

    #[test]
    fn bezout_degenerate_inputs() {
        // Coprime pair: u·f + v·g == 1 with monic gcd 1.
        let f = rp(&[1, 1]);
        let g = rp(&[1, 2]);
        let (d, u, v) = f.xgcd(&g);
        assert_eq!(d, rp(&[1]));
        assert_eq!(u.mul(&f).add(&v.mul(&g)), rp(&[1]));

        // gcd(f, 0) = monic(f) — here (6 + 4x)/4 = x + 3/2; the identity still holds.
        let (d, u, v) = rp(&[6, 4]).xgcd(&RatPoly::zero());
        assert_eq!(d, Poly::from_vec(vec![rbig!(3 / 2), RBig::ONE]));
        assert_eq!(u.mul(&rp(&[6, 4])), d);
        assert!(v.is_zero());

        // Both zero: the zero triple.
        let (d, u, v) = RatPoly::zero().xgcd(&RatPoly::zero());
        assert!(d.is_zero() && u.is_zero() && v.is_zero());
    }
}
