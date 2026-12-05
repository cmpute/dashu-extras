//! Resultant and discriminant — the subresultant chain's scalar harvest.
//!
//! The resultant is the last **scalar subresultant** of Brown's PRS (the same chain
//! [`gcd`](crate::Poly::gcd) walks): zero exactly when the two
//! polynomials share a factor, and the seed of the discriminant. The
//! `res(f, g) = lc(g)^m ∏_{g(β)=0} f(β)` evaluation recursion over ℚ — derived independently
//! — is the second opinion the tests check the battery against.

use crate::gcd::{neg_one_pow, scalar_pow};
use crate::poly::Poly;
use crate::ring::{ExactDiv, GcdRing};
use dashu_base::Signed;

impl<C: GcdRing<Ctx = ()> + ExactDiv + Signed> Poly<C> {
    /// The resultant `res(self, other)`: `0` iff the two share a non-constant common factor
    /// (or either input is the zero polynomial), `res(f, c) == c^(deg f)` for a constant
    /// `c`, and `res` of two nonzero constants is `1`.
    ///
    /// Read off the subresultant PRS chain — fraction-free, no rational ever created —
    /// **on the primitive parts**: `res(c₁f, c₂g) == c₁^(deg g)·c₂^(deg f)·res(f, g)`, so
    /// the input contents are extracted up front (the `gcd` entry's preprocessing)
    /// and multiplied back at the end. The
    /// `(−1)^(deg f · deg g)` antisymmetry correction for the swapped-order chain is applied
    /// here (the raw chain always orders by degree).
    pub fn resultant(&self, other: &Self) -> C {
        debug_assert!(self.is_normal() && other.is_normal());
        if self.is_zero() || other.is_zero() {
            return C::zero_in(&());
        }
        let (f, g) = (self.primitive_part(), other.primitive_part());
        let (m, n) = (f.degree().unwrap(), g.degree().unwrap());
        let content_factor =
            scalar_pow::<C>(&self.content(), n) * &scalar_pow::<C>(&other.content(), m);
        let sign = if n > m {
            neg_one_pow::<C>(m * n)
        } else {
            C::one_in(&())
        };
        let (last, s_last) = f.subresultant_prs(&g);
        if last.degree().is_some_and(|d| d > 0) {
            // the chain ends in a positive-degree gcd: common factor, resultant zero
            C::zero_in(&())
        } else {
            (sign * &s_last) * &content_factor
        }
    }

    /// The discriminant: `(−1)^(n(n−1)/2)·res(f, f′)/lc(f)` for `n = deg f ≥ 2`; `1` for
    /// degree exactly 1, and `0` for constants and the zero polynomial (the degenerate
    /// convention — a constant has nothing to discriminate).
    pub fn discriminant(&self) -> C {
        debug_assert!(self.is_normal());
        let n = match self.degree() {
            Some(n) if n >= 2 => n,
            Some(1) => return C::one_in(&()),
            _ => return C::zero_in(&()),
        };
        let dp = self.derivative();
        let res = self.resultant(&dp);
        let sign = neg_one_pow::<C>(n * (n - 1) / 2);
        let signed = sign * &res;
        let lc = self.lc().cloned().unwrap();
        signed.exact_div(&lc)
    }
}

#[cfg(test)]
mod tests {
    use crate::poly::{IntPoly, RatPoly};
    use dashu_int::IBig;
    use dashu_macros::ibig;
    use dashu_ratio::RBig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }
    fn rp(p: &IntPoly) -> RatPoly {
        p.iter().map(|c| RBig::from(c.clone())).collect()
    }
    fn rpow(b: &RBig, e: usize) -> RBig {
        let mut acc = RBig::ONE;
        for _ in 0..e {
            acc *= b;
        }
        acc
    }

    /// The independent ℚ evaluation recursion
    /// (`res(a, b) = (−1)^(k·n)·lc(b)^(m−k)·res(b, a mod b)`) — the second opinion.
    fn res_field(a: &RatPoly, b: &RatPoly) -> RBig {
        if a.is_zero() || b.is_zero() {
            return RBig::ZERO;
        }
        let (m, n) = (a.degree().unwrap(), b.degree().unwrap());
        if n == 0 {
            return rpow(b.lc().unwrap(), m);
        }
        if m < n {
            let s = if m * n % 2 == 0 { 1 } else { -1 };
            return RBig::from(s) * res_field(b, a);
        }
        let r = a.rem(b);
        if r.is_zero() {
            return RBig::ZERO;
        }
        let k = r.degree().unwrap();
        // res(A, B) = (−1)^(m·n)·lc(B)^(m−k)·res(B, r) — Form-2 over B's roots
        let sign = if m * n % 2 == 0 { 1 } else { -1 };
        RBig::from(sign) * rpow(b.lc().unwrap(), m - k) * res_field(b, &r)
    }

    #[test]
    fn resultant_battery_vs_field_recursion() {
        let cases = [
            (ip(&[1, 0, 1]), ip(&[-1, 0, 1])), // x²+1 vs x²−1 → 4
            (ip(&[1, 1]), ip(&[3, 1])),        // x+1 vs x+3 → 2
            (
                ip(&[-5, 2, 8, 0, -3, 0, 1, 0, 1]),
                ip(&[21, -9, -4, 0, 5, 0, 3]),
            ), // Collins
            (ip(&[0, 1]), ip(&[0, 0, 1])),     // x vs x² → 0
            (ip(&[4, 1]), ip(&[1, 0, 2])),     // linear vs irreducible quadratic
            (ip(&[2]), ip(&[1, 3, 1])),        // constant vs quadratic → 2²
            (ip(&[5]), ip(&[7])),              // constants → 1
            (ip(&[1, 2, 1]), ip(&[1, 1])),     // (x+1)² vs x+1 → 0
        ];
        for (f, g) in cases {
            assert_eq!(
                RBig::from(f.resultant(&g)),
                res_field(&rp(&f), &rp(&g)),
                "res({f:?}, {g:?}) disagrees with the ℚ recursion"
            );
        }
        // pinned classics
        assert_eq!(ip(&[1, 0, 1]).resultant(&ip(&[-1, 0, 1])), ibig!(4));
        assert_eq!(ip(&[1, 1]).resultant(&ip(&[3, 1])), ibig!(2));
        assert_eq!(ip(&[2]).resultant(&ip(&[1, 3, 1])), ibig!(4));
        assert_eq!(ip(&[5]).resultant(&ip(&[7])), ibig!(1));

        // content extraction: res(c₁f, c₂g) = c₁^deg g·c₂^deg f·res(f, g), both orders
        // (3x² + 3, 5x² − 5) = 3²·5²·res(x²+1, x²−1) = 225·4 = 900
        assert_eq!(ip(&[3, 0, 3]).resultant(&ip(&[-5, 0, 5])), ibig!(900));
        assert_eq!(ip(&[-5, 0, 5]).resultant(&ip(&[3, 0, 3])), ibig!(900));
        // content × common factor still hits the zero
        assert_eq!(ip(&[2, 2]).resultant(&ip(&[3, 3])), ibig!(0));
    }

    #[test]
    fn resultant_laws() {
        // antisymmetry: res(f, g) == (−1)^{mn}·res(g, f) — both degree orders, incl. odd mn
        let cases = [
            (ip(&[1, 0, 1]), ip(&[-1, 0, 1])),
            (ip(&[4, 1]), ip(&[1, 0, 2])),
            (ip(&[0, 1]), ip(&[5, 0, 0, 1])), // 1×3 — the odd product
            (
                ip(&[-5, 2, 8, 0, -3, 0, 1, 0, 1]),
                ip(&[21, -9, -4, 0, 5, 0, 3]),
            ),
        ];
        for (f, g) in cases {
            let (m, n) = (f.degree().unwrap(), g.degree().unwrap());
            let expect = if m * n % 2 == 0 {
                f.resultant(&g)
            } else {
                -f.resultant(&g)
            };
            assert_eq!(g.resultant(&f), expect, "antisymmetry on {f:?} {g:?}");
        }

        // multiplicativity: res(f·g, h) == res(f, h)·res(g, h)
        let f = ip(&[2, 1]);
        let g = ip(&[-3, 0, 1]);
        let h = ip(&[5, 1]);
        assert_eq!(f.mul(&g).resultant(&h), f.resultant(&h) * g.resultant(&h));

        // zero iff a common factor
        let shared = ip(&[1, 1]);
        let a = ip(&[2, 3, 1]); // (x+1)(x+2)
        assert_eq!(a.resultant(&shared), ibig!(0));
        assert_ne!(
            ip(&[-5, 2, 8, 0, -3, 0, 1, 0, 1]).resultant(&ip(&[21, -9, -4, 0, 5, 0, 3])),
            ibig!(0)
        );

        // evaluation closed form: res(x − a, g) == g(a)
        let x_minus_3 = ip(&[-3, 1]);
        let g = ip(&[1, 0, 1]); // g(3) = 10
        assert_eq!(x_minus_3.resultant(&g), ibig!(10));
        assert_eq!(g.resultant(&x_minus_3), ibig!(10)); // even product 1·2
    }

    #[test]
    fn discriminant_closed_forms() {
        // disc(x² + bx + c) == b² − 4c
        for (b, c) in [(0, -1), (3, 2), (-5, 7), (1, 1)] {
            let f = ip(&[c, b, 1]);
            assert_eq!(f.discriminant(), IBig::from(b * b - 4 * c));
        }
        // disc(x³ + px + q) == −4p³ − 27q²
        let (p, q) = (2, -3);
        assert_eq!(
            ip(&[q, p, 0, 1]).discriminant(),
            IBig::from(-4 * p * p * p - 27 * q * q)
        );

        // repeated roots → 0; degree < 2 → 1
        assert_eq!(ip(&[1, 2, 1]).discriminant(), ibig!(0)); // (x+1)²
        assert_eq!(ip(&[0, 0, 0, 1]).discriminant(), ibig!(0)); // x³
        assert_eq!(ip(&[7]).discriminant(), ibig!(0)); // constant → 0
        assert_eq!(ip(&[3, 1]).discriminant(), ibig!(1)); // linear
        // a degree-6 spot check against the defining formula
        let f = ip(&[-5, 2, 8, 0, -3, 0, 1]);
        let n = 6;
        let sign = if n * (n - 1) / 2 % 2 == 0 { 1 } else { -1 };
        let dp = f.derivative();
        let want = IBig::from(sign) * f.resultant(&dp);
        assert_eq!(f.discriminant(), want);
    }
}
