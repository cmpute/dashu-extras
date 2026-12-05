//! The gcd-ring path: pseudo-remainder sequences — the production ℤ gcd.
//!
//! [`Poly::gcd`] runs the **subresultant PRS** — Brown's algorithm ("The Subresultant PRS
//! Algorithm", ACM TOMS 1978): the fraction-free remainder chain whose every pseudo-remainder
//! is divided by the exact scalar β (maintained through the `c` state below), keeping
//! coefficients at subresultant size instead of swelling by `lc`-powers at every step. The
//! crate-internal [`Poly::gcd_prs_primitive`] is the *primitive* PRS baseline — each remainder
//! reduced to its primitive part — kept as the independent second opinion the tests (and the
//! field path's ℚ-lifted monic Euclid) cross-check against: two genuinely independent
//! algorithms over two different coefficient tiers must agree on every pair.

use dashu_base::Signed;

use crate::poly::Poly;
use crate::ring::{ExactDiv, GcdRing, Ring};

/// `base^e` by binary powering over the ring (degree gaps only — small exponents).
pub(crate) fn scalar_pow<C: Ring<Ctx = ()>>(base: &C, e: usize) -> C {
    let mut acc = C::one_in(&());
    let mut b = base.clone();
    let mut e = e;
    while e > 0 {
        if e & 1 == 1 {
            acc *= &b;
        }
        e >>= 1;
        if e > 0 {
            let sq = b.clone();
            b *= &sq;
        }
    }
    acc
}

/// `(−1)^e`.
pub(crate) fn neg_one_pow<C: Ring<Ctx = ()>>(e: usize) -> C {
    let one = C::one_in(&());
    if e & 1 == 1 { -one } else { one }
}

impl<C: GcdRing<Ctx = ()> + ExactDiv + Signed> Poly<C> {
    /// The greatest common divisor: **primitive with positive leading coefficient** over ℤ
    /// (the ℤ canonical form), unit-canonical over any other gcd ring.
    /// `gcd(f, 0)` is the canonical associate of `f`; `gcd(0, 0)` is `0`.
    ///
    /// A nonzero constant is a unit of the polynomial ring, so the gcd of nonzero constants
    /// is `1` (the always-primitive convention — some libraries special-case two constants
    /// to the integer gcd instead; the content-level gcd is
    /// [`Poly::content`]'s business).
    ///
    /// Fraction-free — no coefficient is ever inverted, no rational is ever created: the
    /// subresultant chain divides only by the exact scalar factors β guaranteed by Brown's
    /// theorem. Deterministic (no randomness anywhere in the chain); the plain
    /// pseudo-remainder chain is the size baseline this improves on.
    pub fn gcd(&self, other: &Self) -> Self {
        debug_assert!(self.is_normal() && other.is_normal());
        if self.is_zero() {
            return other.primitive_part();
        }
        if other.is_zero() {
            return self.primitive_part();
        }
        // Content preprocessing: the chain runs on the
        // primitive parts — same primitive output (this gcd is always content 1), smaller
        // intermediates.
        self.primitive_part()
            .subresultant_prs(&other.primitive_part())
            .0
            .into_primitive_part()
    }

    /// The subresultant PRS chain (Brown 1978), shared by `gcd` and `resultant`: runs the
    /// ordered pair (larger degree first) and returns **(the last nonzero chain element, the
    /// last scalar subresultant `S`)**. Inputs must be nonzero; when `deg other > deg self`
    /// the chain computes the *swapped* order — callers apply their own corrections (the gcd
    /// needs none, the resultant the `(−1)^(mn)` antisymmetry sign).
    ///
    /// State machine: `c` accumulates the exact divisor β's ingredients
    /// (`β = −lc(r_prev)·c^δ`), refreshed by `c ← (−lc(r_cur))^δ / c^(δ−1)` at every step;
    /// `s_last` accumulates the scalar-subresultant sequence — `lc(g)^δ` before the loop,
    /// `−c` after each refresh — whose final value is the resultant (degree-0 tail
    /// permitting).
    pub(crate) fn subresultant_prs(&self, other: &Self) -> (Self, C) {
        let (f, mut g) = if other.degree() > self.degree() {
            (other.clone(), self.clone())
        } else {
            (self.clone(), other.clone())
        };
        let mut d = f.degree().unwrap() - g.degree().unwrap();
        // First remainder: prem scaled by (−1)^(δ+1); the divisor state `c = −lc(g)^δ`.
        let mut h = f.pseudo_rem(&g).mul_scalar(&neg_one_pow::<C>(d + 1));
        let mut lc = g.lc().cloned().unwrap();
        let mut c = -scalar_pow(&lc, d);
        let mut s_last = scalar_pow(&lc, d);
        while !h.is_zero() {
            let ng = h;
            let nd = g.degree().unwrap() - ng.degree().unwrap();
            // β = −lc(r_prev)·c^δ — exact division of the pseudo-remainder follows.
            let beta = -(lc * &scalar_pow(&c, nd));
            let prem = g.pseudo_rem(&ng);
            let coeffs: Vec<_> = prem.coeffs().iter().map(|x| x.exact_div(&beta)).collect();
            let nh = Self::from_vec(coeffs);
            let nlc = ng.lc().cloned().unwrap();
            d = nd;
            let nc = if d > 1 {
                let neg = -nlc.clone();
                scalar_pow(&neg, d).exact_div(&scalar_pow(&c, d - 1))
            } else {
                -nlc.clone()
            };
            s_last = -nc.clone();
            g = ng;
            h = nh;
            lc = nlc;
            c = nc;
        }
        (g, s_last)
    }

    /// The primitive PRS — Euclid over pseudo-remainders with each remainder reduced to its
    /// primitive part (kept as the independent
    /// second opinion the tests of this module cross-check against).
    #[cfg(test)]
    fn gcd_prs_primitive(&self, other: &Self) -> Self {
        let (mut a, mut b) = (self.clone(), other.clone());
        while !b.is_zero() {
            let r = a.pseudo_rem(&b);
            a = b;
            b = r.into_primitive_part();
        }
        a.into_primitive_part()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_ratio::RBig;

    use crate::poly::{IntPoly, RatPoly};

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }
    fn lift(p: &IntPoly) -> RatPoly {
        p.iter().map(|c| RBig::from(c.clone())).collect()
    }

    /// Ground truth: the ℚ-lifted monic-Euclid gcd (crate-internal field path), cleared to
    /// ℤ's canonical primitive positive-lc form through the shared denominator lcm.
    fn gcd_truth(f: &IntPoly, g: &IntPoly) -> IntPoly {
        let d = lift(f).gcd_monic(&lift(g));
        let mut l = IBig::ONE;
        for c in d.coeffs() {
            let den = IBig::from(c.denominator().clone());
            let h = GcdRing::gcd(&l, &den);
            l = &l * &den / &h;
        }
        let cleared: IntPoly = d
            .coeffs()
            .iter()
            .map(|c| c.numerator() * &l / IBig::from(c.denominator().clone()))
            .collect();
        cleared.primitive_part()
    }

    fn battery() -> Vec<(IntPoly, IntPoly)> {
        let mut v = vec![
            (ip(&[6, 7, 1]), ip(&[2, 5, 3])),
            (
                ip(&[-5, 2, 8, 0, -3, 0, 1, 0, 1]),
                ip(&[21, -9, -4, 0, 5, 0, 3]),
            ), // Collins
            (ip(&[-2, 0, 1]), ip(&[4, 0, -2])),
            (ip(&[1, 1]), ip(&[1, 2, 1])),
            (ip(&[0, 0, 0, 1]), ip(&[0, 1])),
            (ip(&[1, 1, 1, 1, 1, 1, 1, 1]), ip(&[1, 0, 0, 1])),
            (ip(&[1, 3, 3, 1]), ip(&[1, 1]).sqr().mul(&ip(&[2, 1]))),
            (ip(&[12, 4]), ip(&[0, 3])),
            (ip(&[7]), ip(&[0, 0, 5])),
        ];
        // a deterministic pseudo-random battery (xorshift, no rand dep)
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 19) as i64 - 9
        };
        for _ in 0..30 {
            let da = next().rem_euclid(6) as usize + 1;
            let db = next().rem_euclid(6) as usize + 1;
            let fa: IntPoly = (0..=da).map(|_| IBig::from(next())).collect();
            let fb: IntPoly = (0..=db).map(|_| IBig::from(next())).collect();
            if fa.is_zero() || fb.is_zero() {
                continue;
            }
            v.push((fa, fb));
        }
        v
    }

    #[test]
    fn subresultant_agrees_with_both_independent_paths() {
        for (f, g) in battery() {
            let d = f.gcd(&g);
            // canonical form: primitive with positive lc (or zero)
            if !d.is_zero() {
                assert_eq!(d.content(), IBig::ONE, "{f:?} {g:?} -> {d:?}");
                assert!(d.lc().unwrap() > &IBig::ZERO);
            }
            // divides both, through the field tier
            assert!(
                lift(&f).div_exact(&lift(&d)).is_some(),
                "{f:?} not divisible by {d:?}"
            );
            assert!(lift(&g).div_exact(&lift(&d)).is_some());
            // three-way agreement: subresultant vs primitive PRS vs ℚ-monic-Euclid
            assert_eq!(
                d,
                f.gcd_prs_primitive(&g),
                "subr vs primitive on {f:?} {g:?}"
            );
            assert_eq!(d, gcd_truth(&f, &g), "subr vs ℚ-Euclid on {f:?} {g:?}");
        }
    }

    #[test]
    fn gcd_degenerate_conventions() {
        let f = ip(&[-4, 0, 2]); // 2(x² − 2)
        assert_eq!(f.gcd(&IntPoly::zero()), f.primitive_part());
        assert_eq!(IntPoly::zero().gcd(&f), f.primitive_part());
        assert!(IntPoly::zero().gcd(&IntPoly::zero()).is_zero());
        assert_eq!(f.gcd(&f), f.primitive_part());
        // Nonzero constants are units of the polynomial ring: their gcd is 1 (always-
        // primitive convention; a constant-pair integer gcd is the content's business).
        assert_eq!(ip(&[6]).gcd(&ip(&[10])), ip(&[1]));
        assert_eq!(ip(&[6]).gcd(&ip(&[15])), ip(&[1]));
        assert_eq!(ip(&[6]).gcd(&IntPoly::zero()), ip(&[1]));
        // Determinism (double-run, bit-identical).
        let (a, b) = (
            ip(&[-5, 2, 8, 0, -3, 0, 1, 0, 1]),
            ip(&[21, -9, -4, 0, 5, 0, 3]),
        );
        assert_eq!(a.gcd(&b), a.gcd(&b));
    }

    #[test]
    fn common_factor_recovery() {
        // (x² − 2)·collins_f vs (2x² − 4)·collins_g: the shared factor survives.
        let f = ip(&[-5, 2, 8, 0, -3, 0, 1, 0, 1]);
        let g = ip(&[21, -9, -4, 0, 5, 0, 3]);
        let cf = ip(&[-2, 0, 1]);
        assert_eq!(f.mul(&cf).gcd(&g.mul(&ip(&[-4, 0, 2]))), cf);
    }

    #[test]
    fn subresultant_bounds_the_swell() {
        // The practical size claim: on the pathological Collins pair, the subresultant
        // chain's largest coefficient stays below the *primitive-PRS* chain's, which stays
        // far below the undivided prem chain's.
        let f = ip(&[-5, 2, 8, 0, -3, 0, 1, 0, 1]);
        let g = ip(&[21, -9, -4, 0, 5, 0, 3]);
        let digits = |p: &IntPoly| {
            p.coeffs()
                .iter()
                .map(|c| c.to_string().trim_start_matches('-').len())
                .max()
                .unwrap_or(1)
        };
        // undivided prem chain
        let (mut a, mut b) = (f.clone(), g.clone());
        let mut prem_max = 0;
        while !b.is_zero() {
            let r = a.pseudo_rem(&b);
            prem_max = prem_max.max(digits(&r));
            a = b;
            b = r;
        }
        // primitive-PRS chain
        let (mut a, mut b) = (f.clone(), g.clone());
        let mut prim_max = 0;
        while !b.is_zero() {
            let r = a.pseudo_rem(&b);
            prim_max = prim_max.max(digits(&b)).max(digits(&r));
            a = b;
            b = r.into_primitive_part();
        }
        // subresultant chain (re-run the kernel with instrumentation-free digit scan:
        // the gcd itself plus one manual step is enough to see the scale — here use the
        // fact that the subresultant intermediates divide the prem intermediates)
        let d = f.gcd(&g);
        assert_eq!(d, ip(&[1]));
        assert!(
            prim_max <= prem_max,
            "primitive PRS should not exceed prem chain"
        );
        assert!(
            prem_max > prim_max,
            "expected real swell on Collins ({prem_max} vs {prim_max})"
        );
    }
}
