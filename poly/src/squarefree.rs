//! Squarefree decomposition (Yun), the squarefree predicate, and deflation.
//!
//! Yun's algorithm runs over a **field of characteristic zero**:
//! it divides by multiplicities and by small integers, both exact only where
//! `char ∤ multiplicity`. Over ℤ/p the p-th-power-deflation pipeline of Stage 11 replaces
//! it — [`Poly::deflate`] is the primitive both share.

use crate::poly::Poly;
use crate::ring::{ExactDiv, Field, GcdRing, Ring};
use dashu_base::Signed;

impl<C: Ring<Ctx = ()>> Poly<C> {
    /// The inflated polynomial `self(x^d)` (`d ≥ 1`; panics on `d == 0`, which is not a
    /// substitution). `inflate(1)` is the identity; the zero polynomial inflates to itself.
    pub fn inflate(&self, d: usize) -> Self {
        debug_assert!(self.is_normal());
        assert!(d >= 1, "inflate by 0 is not a substitution");
        if self.is_zero() || d == 1 {
            return self.clone();
        }
        let n = self.coeffs.len() * d;
        Self::from_fn(n, |i| {
            if i % d == 0 {
                self.coeffs[i / d].clone()
            } else {
                C::zero_in(&())
            }
        })
    }

    /// The deflation inverse: `Some(g)` with `self == g(x^d)` when every coefficient at an
    /// index not divisible by `d` is zero, else `None`. `deflate(1)` is `Some(self)`; the
    /// zero polynomial deflates to itself for every `d ≥ 1` (panics on `d == 0`).
    pub fn deflate(&self, d: usize) -> Option<Self> {
        debug_assert!(self.is_normal());
        assert!(d >= 1, "deflate by 0 is not a substitution");
        if self.is_zero() || d == 1 {
            return Some(self.clone());
        }
        if self
            .coeffs
            .iter()
            .enumerate()
            .any(|(i, c)| i % d != 0 && !c.is_zero())
        {
            return None;
        }
        Some(Self::from_fn(self.coeffs.len().div_ceil(d), |i| {
            self.coeffs[i * d].clone()
        }))
    }
}

impl<C: GcdRing<Ctx = ()> + ExactDiv + Signed> Poly<C> {
    /// Whether `self` has no repeated irreducible factor: `deg gcd(f, f′) == 0`. Nonzero
    /// constants are squarefree; **the zero polynomial is not** (every factor divides it —
    /// the degenerate convention, pinned explicitly here).
    pub fn is_squarefree(&self) -> bool {
        debug_assert!(self.is_normal());
        if self.is_zero() {
            return false;
        }
        self.gcd(&self.derivative()).degree().is_none_or(|d| d == 0)
    }
}

impl<C: Field<Ctx = ()> + GcdRing + ExactDiv + Signed> Poly<C> {
    /// Yun's squarefree decomposition: the monic `f_i` with
    /// `monic(self) == ∏ f_i^i` exactly, every `f_i` squarefree, the `f_i` pairwise coprime.
    ///
    /// Characteristic zero required (the algorithm divides by the multiplicities it
    /// isolates); over ℤ/p, Stage 11's p-th-power-deflation pipeline is the replacement.
    /// Returns `[]` for the zero polynomial and for nonzero constants (the unit carries no
    /// factors); the leading coefficient is deliberately dropped — take
    /// [`Poly::monic`](Poly::monic) first if the scalar matters.
    pub fn squarefree_decomposition(&self) -> Vec<(Self, usize)> {
        debug_assert!(self.is_normal());
        if self.is_zero() || self.degree() == Some(0) {
            return Vec::new();
        }
        let f = self.monic();
        let d = f.derivative();
        // p = f/gcd(f, f′) is the radical ∏ f_i; q = f′/gcd(f, f′). Each round keeps the
        // invariant that `q − p′` exposes the next multiplicity layer: a unit gcd round
        // leaves `p` alone and decrements `q` by `p′` — the multiplicity countdown — and
        // `q − p′ == 0` is the exit that emits the deepest remaining factor (this is the
        // piece of Yun's algorithm the naive `− g′` update mangles: on a lone `(x+a)^n` the
        // gcd is always 1 and only the countdown terminates).
        let a = f.gcd(&d);
        let mut p = f.div(&a);
        let mut q = d.div(&a);
        let mut out = Vec::new();
        let mut i = 1usize;
        loop {
            let h = q.sub(&p.derivative());
            if h.is_zero() {
                if p.degree().is_some_and(|deg| deg > 0) {
                    out.push((p, i));
                }
                break;
            }
            let g = p.gcd(&h).monic();
            if g.degree().is_some_and(|deg| deg > 0) {
                out.push((g.clone(), i));
                p = p.div(&g);
            }
            q = h.div(&g);
            i += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_macros::rbig;
    use dashu_ratio::RBig;

    use crate::poly::{IntPoly, RatPoly};

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }
    fn rp(c: &[i64]) -> RatPoly {
        c.iter().map(|&x| RBig::from(x)).collect()
    }

    #[test]
    fn inflate_deflate_round_trip() {
        let f = ip(&[1, -2, 3]);
        for d in [1, 2, 3, 5] {
            let inflated = f.inflate(d);
            assert_eq!(inflated.degree(), Some(2 * d));
            assert_eq!(inflated.deflate(d), Some(f.clone()));
            // deflate detects non-multiples (d = 1 is the identity — excluded)
            if d > 1 {
                assert_eq!(ip(&[0, 1]).deflate(d), None);
            }
        }
        // the substitution itself: f(x²) for f = 1 − 2x + 3x² is 1 − 2x² + 3x⁴
        assert_eq!(f.inflate(2), ip(&[1, 0, -2, 0, 3]));
        // identity and zero
        assert_eq!(f.inflate(1), f);
        assert_eq!(IntPoly::zero().inflate(7), IntPoly::zero());
        assert_eq!(IntPoly::zero().deflate(7), Some(IntPoly::zero()));
        assert_eq!(f.deflate(1), Some(f));
    }

    #[test]
    fn is_squarefree_table() {
        assert!(ip(&[1, 0, 1]).is_squarefree()); // x² + 1
        assert!(!ip(&[1, 2, 1]).is_squarefree()); // (x+1)²
        assert!(!ip(&[0, 0, 0, 1]).is_squarefree()); // x³
        assert!(ip(&[7]).is_squarefree()); // constants are squarefree…
        assert!(!IntPoly::zero().is_squarefree()); // …but the zero polynomial is not
        // (x−1)²(x+2) = x³ − 3x + 2: repeated factor among others
        assert!(!ip(&[2, -3, 0, 1]).is_squarefree());
    }

    #[test]
    fn yun_decomposition_identity() {
        // f = x·(x+1)²·(x+2)³ over ℚ — the product identity must hold exactly.
        let x = rp(&[0, 1]);
        let f1 = rp(&[1, 1]);
        let f2 = rp(&[2, 1]);
        let f = x.mul(&f1.sqr()).mul(&f2.pow(3));
        let decomp = f.squarefree_decomposition();
        // rebuild ∏ f_i^i and compare
        let rebuilt = decomp
            .iter()
            .fold(RatPoly::one(), |acc, (g, i)| acc.mul(&g.pow(*i)));
        assert_eq!(rebuilt, f.monic());
        // each factor squarefree, pairwise coprime, multiplicities as constructed
        let mut sorted: Vec<_> = decomp;
        sorted.sort_by_key(|(_, i)| *i);
        assert_eq!(sorted.len(), 3);
        assert_eq!(sorted[0], (x, 1));
        assert_eq!(sorted[1], (f1, 2));
        assert_eq!(sorted[2], (f2, 3));
        for (g, _) in &sorted {
            assert!(g.is_squarefree());
        }
        for (ga, _) in &sorted {
            for (gb, _) in &sorted {
                if ga != gb {
                    assert_eq!(ga.gcd(gb).degree(), Some(0));
                }
            }
        }

        // squarefree input decomposes to itself at multiplicity 1
        let sq = rp(&[-2, 0, 1]);
        assert_eq!(sq.squarefree_decomposition(), vec![(sq.clone(), 1)]);
        // degenerate buckets
        assert!(RatPoly::zero().squarefree_decomposition().is_empty());
        assert!(rp(&[9]).squarefree_decomposition().is_empty());
        // content dropped: 3·x² is squarefree-decomposed as x² → [(x, 2)]
        let f = Poly::from_vec(vec![RBig::ZERO, RBig::ZERO, rbig!(3)]);
        assert_eq!(f.squarefree_decomposition(), vec![(rp(&[0, 1]), 2)]);
    }

    #[test]
    fn yun_hand_example() {
        // The derivation example: f = x(x+1)² → [(x, 1), (x+1, 2)].
        let f = rp(&[0, 1]).mul(&rp(&[1, 1]).sqr()); // x³ + 2x² + x
        assert_eq!(f, rp(&[0, 1, 2, 1]));
        let d = f.squarefree_decomposition();
        assert_eq!(d, vec![(rp(&[0, 1]), 1), (rp(&[1, 1]), 2)]);
    }
}
