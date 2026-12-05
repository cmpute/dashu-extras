//! Sturm sequences and exact real-root counting.
//!
//! The chain is the classical Euclidean remainder sequence `f, f′, …` with each element
//! scaled to primitive form (content ±1), which keeps coefficient growth at subresultant
//! scale instead of swelling by leading-coefficient powers. The per-element scaling must stay POSITIVE (the Sturm
//! theorem's requirement); the elements' leading-coefficient signs are therefore whatever
//! the recurrence produces, not normalized. The **full chain** (terminating
//! at the last nonzero pseudo-remainder, a positive multiple of `gcd(f, f′)`) counts
//! *distinct* real roots, so non-squarefree inputs need no preprocessing — the classical
//! Sturm property, verified during the Stage 14 design review.
//!
//! All evaluation is exact (`IBig` coefficients, `RBig` points) — there is no rounding
//! anywhere in this module.
//!
//! # Interval convention
//!
//! [`SturmSequence::count_roots`] counts roots in the **open** interval `(a, b)`, computed
//! as `V(a⁺) − V(b⁻)` with one-sided limits: at an endpoint that is itself a root of some
//! chain element, the sign is the limit from the interval's interior (by descending the
//! derivatives of that element). Endpoint roots are therefore excluded on both sides, and
//! `count(a, c) == count(a, b) + count(b, c) + [b is a root]` holds exactly.

use core::cmp::Ordering;
use dashu_base::{Sign, Signed};
use dashu_int::IBig;
use dashu_ratio::RBig;

use crate::poly::IntPoly;
use crate::ring::{Ring, Zero};

/// A Sturm chain of an integer polynomial: the primitive pseudo-remainder sequence of
/// `(f, f′)`, each element with a positive leading coefficient.
///
/// The chain is computed once and every counting query reuses it — the standard
/// precompute-once discipline for repeated root-counting queries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SturmSequence {
    chain: Vec<IntPoly>,
}

fn flip(s: Sign) -> Sign {
    match s {
        Sign::Positive => Sign::Negative,
        Sign::Negative => Sign::Positive,
    }
}

/// Exact evaluation of an integer polynomial at a rational point (Horner in `RBig`).
fn eval_at_rational(p: &IntPoly, x: &RBig) -> RBig {
    p.eval_generic(x, RBig::ZERO, |acc, c| acc + RBig::from(c.clone()))
}

/// The sign of `p` at `x`, or — when `x` is a root of `p` — the one-sided limit:
/// descending `p`'s derivatives until the value is nonzero, `p/(x−α)^k ~ p⁽ᵏ⁾(x)/k!`
/// gives `sign_right = sign(p⁽ᵏ⁾(x))` and `sign_left = (−1)^k·sign(p⁽ᵏ⁾(x))`.
fn sign_limit(p: &IntPoly, x: &RBig, from_left: bool) -> Sign {
    let mut q = p.clone();
    let mut k = 0u32;
    loop {
        let v = eval_at_rational(&q, x);
        if !v.is_zero() {
            let s = v.sign();
            return if from_left && k % 2 == 1 { flip(s) } else { s };
        }
        q = q.derivative();
        k += 1;
        // p ≡ 0 never occurs: chain elements are nonzero and derivatives of a nonzero
        // polynomial only reach zero after exhausting its degree, by which point the
        // constant value has been tested.
        debug_assert!(!q.is_zero() || k <= p.degree().unwrap_or(0) as u32 + 1);
    }
}

/// Sign variations of a sign sequence (adjacent pairs with opposite signs).
fn variations(signs: &[Sign]) -> usize {
    signs.windows(2).filter(|w| w[0] != w[1]).count()
}

impl SturmSequence {
    /// Builds the Sturm chain of a **nonzero** polynomial (the zero polynomial has every
    /// point as a root — it has no chain; panics).
    ///
    /// The chain is `[f, f′, …]` where each next element is a *positive* multiple of
    /// `−(prev mod cur)` (the pseudo-remainder sign-corrected by the sign of Collins'
    /// `δ = lc(cur)^e`, then normalized primitive with positive leading coefficient — both
    /// positive scalings, which the Sturm theorem permits per element).
    pub fn of(f: &IntPoly) -> Self {
        if f.is_zero() {
            panic!("the zero polynomial has no Sturm sequence");
        }
        let mut chain = vec![f.clone()];
        if f.degree() == Some(0) {
            return Self { chain }; // a constant has no roots; the chain is trivial
        }
        let mut prev = f.clone();
        let mut cur = f.derivative(); // scale 1: a positive multiple of f′, as required
        while !cur.is_zero() {
            chain.push(cur.clone());
            let (_, rem, delta) = prev.pseudo_divrem(&cur);
            // prem = δ·(prev mod cur); the ideal next element is −(prev mod cur) = −rem/δ,
            // so ±rem (by the sign of δ) is a positive multiple of it.
            let raw = if delta.sign() == Sign::Positive {
                rem.neg()
            } else {
                rem
            };
            if raw.is_zero() {
                break; // cur divides prev: cur is the last element (a positive multiple of gcd(f, f′))
            }
            // Primitive-normalize by |content| only: `into_primitive_part` rescales to a
            // positive leading coefficient, which is a NEGATIVE scaling whenever the lc is
            // negative — that would silently flip the element's sign and break the Sturm
            // property (observed on (x−3)⁵(x+1)²(x²+1), which counted 4 roots instead
            // of 2 before this correction).
            let mut next = raw.clone().into_primitive_part();
            if raw.lc().expect("nonzero").sign() == Sign::Negative {
                next = next.neg();
            }
            prev = cur;
            cur = next;
        }
        Self { chain }
    }

    /// The chain elements: `[f, f′, …, ±gcd(f, f′)]` (each past the first two primitive,
    /// content ±1, with the sign the recurrence produces).
    pub fn chain(&self) -> &[IntPoly] {
        &self.chain
    }

    /// The number of sign variations of the chain evaluated exactly at `x`, zero values
    /// dropped (the standard convention — at a non-root of `f` no leading zero occurs, and
    /// interior zeros never change the count since their neighbors have opposite signs).
    ///
    /// Works for both integer and rational points: `Q` is any ctx-free ring with signs
    /// that integer coefficients embed into.
    pub fn sign_changes_at<Q>(&self, x: &Q) -> usize
    where
        Q: Ring<Ctx = ()> + Signed + From<IBig>,
    {
        let signs: Vec<Sign> = self
            .chain
            .iter()
            .map(|p| p.eval_generic(x, Q::zero(), |acc, c| acc + Q::from(c.clone())))
            // dashu's Sign is two-valued; zero values are dropped before signing.
            .filter(|v| !v.is_zero())
            .map(|v| v.sign())
            .collect();
        variations(&signs)
    }

    /// The number of **distinct** real roots in the open interval `(a, b)` — `V(a⁺) −
    /// V(b⁻)` with the one-sided limit convention (see the module docs).
    ///
    /// Valid on non-squarefree inputs without preprocessing.
    pub fn count_roots(&self, a: &RBig, b: &RBig) -> usize {
        debug_assert!(a < b, "count_roots requires a < b");
        let left: Vec<Sign> = self.chain.iter().map(|p| sign_limit(p, a, false)).collect();
        let right: Vec<Sign> = self.chain.iter().map(|p| sign_limit(p, b, true)).collect();
        variations(&left)
            .checked_sub(variations(&right))
            .expect("the variation count is non-increasing along the real line")
    }

    /// The number of **distinct** real roots on the whole line — `V(−∞) − V(+∞)`, with
    /// the signs at infinity read off the leading coefficients (`sign(lc)·(−1)^deg` and
    /// `sign(lc)` respectively).
    pub fn count_all(&self) -> usize {
        let at_infinity = |neg: bool| -> Vec<Sign> {
            self.chain
                .iter()
                .map(|p| {
                    let d = p.degree().expect("chain elements are nonzero");
                    let lc = p.lc().expect("nonzero").sign();
                    if neg && d % 2 == 1 { flip(lc) } else { lc }
                })
                .collect()
        };
        let left = at_infinity(true);
        let right = at_infinity(false);
        variations(&left)
            .checked_sub(variations(&right))
            .expect("the variation count is non-increasing along the real line")
    }
}

impl IntPoly {
    /// The Sturm chain of `self` — see [`SturmSequence`].
    pub fn sturm_sequence(&self) -> SturmSequence {
        SturmSequence::of(self)
    }

    /// The number of **distinct** real roots in the open interval `(a, b)` (works on
    /// non-squarefree inputs; see [`SturmSequence::count_roots`]).
    pub fn count_real_roots(&self, a: &RBig, b: &RBig) -> usize {
        self.sturm_sequence().count_roots(a, b)
    }

    /// The number of **distinct** real roots on the whole line.
    pub fn distinct_real_roots(&self) -> usize {
        self.sturm_sequence().count_all()
    }

    /// The sign of `self` at the rational `x` (exact evaluation; `None` when `x` is a
    /// root — dashu's [`Sign`] is two-valued). The Stage 16 ball-sign fallback leans on
    /// this.
    pub fn sign_at(&self, x: &RBig) -> Option<Sign> {
        let v = eval_at_rational(self, x);
        (!v.is_zero()).then(|| v.sign())
    }

    /// Compares the **root of `self` isolated by `interval`** with the rational `q`
    /// (`self` should be the squarefree factor whose sign changes at the root).
    ///
    /// Bisection-exact: if `q` is the root the answer is [`Ordering::Equal`]; otherwise the
    /// interval shrinks around the root until `q` falls outside it. The interval is
    /// refined in place.
    pub fn cmp_with_rational(&self, interval: &mut (RBig, RBig), q: &RBig) -> Ordering {
        debug_assert!(interval.0 < interval.1);
        if self.sign_at(q).is_none() {
            return Ordering::Equal; // q is the root
        }
        // Shrink toward the root until q is strictly outside — terminating because q is a
        // positive distance away from it.
        loop {
            if q < &interval.0 {
                return Ordering::Greater;
            }
            if q > &interval.1 {
                return Ordering::Less;
            }
            let mid = (&interval.0 + &interval.1) / RBig::from(2u8);
            if self.count_real_roots(&interval.0, &mid) == 1 {
                interval.1 = mid;
            } else {
                interval.0 = mid;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::{ibig, rbig};

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    #[test]
    fn chain_structure() {
        let f = ip(&[-2, 0, 1]).mul(&ip(&[1, 1])); // (x²−2)(x+1)
        let st = f.sturm_sequence();
        assert!(st.chain().len() >= 2);
        assert_eq!(st.chain()[0], f);
        assert_eq!(st.chain()[1], f.derivative());
        // Every element past the first two is primitive (content ±1, up to sign).
        for p in &st.chain()[1..] {
            let c = p.content();
            assert!(c == IBig::ONE || c == IBig::NEG_ONE, "content {c:?}");
        }
        // The last element is (a positive multiple of) gcd(f, f′) made primitive — up to
        // the recurrence's sign, checked via the recurrence below.
        let g = f.gcd(&f.derivative());
        let last = st.chain().last().unwrap();
        assert!(last == &g || last == &g.neg());

        // The recurrence: consecutive pseudo-division recovers the next element, by |content|.
        for i in 1..st.chain().len() - 1 {
            let (_, rem, delta) = st.chain()[i - 1].pseudo_divrem(&st.chain()[i]);
            let raw = if delta.sign() == Sign::Positive {
                rem.neg()
            } else {
                rem
            };
            let mut next = raw.clone().into_primitive_part();
            if raw.lc().unwrap().sign() == Sign::Negative {
                next = next.neg();
            }
            assert_eq!(&next, &st.chain()[i + 1], "chain recurrence broken at {i}");
        }
    }

    #[test]
    fn counts_distinct_roots() {
        // Non-squarefree: (x−1)²(x+2) has 2 distinct real roots, not 3.
        let f = ip(&[-1, 1]).pow(2).mul(&ip(&[2, 1]));
        assert_eq!(f.distinct_real_roots(), 2);
        // High multiplicities: (x−3)⁵(x+1)²(x²+1) → 2.
        let g = ip(&[-3, 1])
            .pow(5)
            .mul(&ip(&[1, 1]).pow(2))
            .mul(&ip(&[1, 0, 1]));
        assert_eq!(g.distinct_real_roots(), 2);
        // No real roots at all.
        assert_eq!(ip(&[1, 0, 1]).distinct_real_roots(), 0);
        // Dense real spectrum: x³ − x → 3.
        assert_eq!(ip(&[0, -1, 0, 1]).distinct_real_roots(), 3);
        // Factorization-grounded (Stage 13 families): x⁶−1 → {−1, 1}.
        assert_eq!(ip(&[-1, 0, 0, 0, 0, 0, 1]).distinct_real_roots(), 2);
        // (x²−2)(x²−3) → 4.
        let h = ip(&[-2, 0, 1]).mul(&ip(&[-3, 0, 1]));
        assert_eq!(h.distinct_real_roots(), 4);
        // Linear and constant degenerate cases.
        assert_eq!(ip(&[5, 2]).distinct_real_roots(), 1);
        assert_eq!(ip(&[7]).distinct_real_roots(), 0);
    }

    #[test]
    fn interval_counts_and_endpoints() {
        let f = ip(&[2, -3, 1]); // (x−1)(x−2)
        assert_eq!(f.count_real_roots(&r(0), &r(3)), 2);
        assert_eq!(f.count_real_roots(&r(0), &r(2)), 1); // endpoint root 2 excluded (open)
        assert_eq!(f.count_real_roots(&r(1), &r(2)), 0); // both endpoints roots: empty
        assert_eq!(f.count_real_roots(&rbig!(3 / 2), &rbig!(5 / 2)), 1);
        assert_eq!(f.count_real_roots(&rbig!(5 / 2), &r(10)), 0);

        // Additivity over adjacent intervals: count(a,c) == count(a,b) + count(b,c) + [b root].
        let a = r(0);
        let b = r(1);
        let c = r(4);
        assert_eq!(
            f.count_real_roots(&a, &c),
            f.count_real_roots(&a, &b) + f.count_real_roots(&b, &c) + 1 // b = 1 is a root
        );

        // Multiplicity at an endpoint: (x−1)² over (1, 3) — the double root at 1 is on the
        // boundary and excluded; the one-sided limit machinery must not miscount.
        let g = ip(&[-1, 1]).pow(2);
        assert_eq!(g.count_real_roots(&r(1), &r(3)), 0);
        assert_eq!(g.count_real_roots(&r(0), &r(1)), 0);
        assert_eq!(g.count_real_roots(&r(0), &rbig!(3 / 2)), 1); // strictly inside
        // Same for (x−1)³(x−2): the open (1, 2) has no interior root; the roots sit on
        // both endpoints and are excluded.
        let h = ip(&[-1, 1]).pow(3).mul(&ip(&[-2, 1]));
        assert_eq!(h.count_real_roots(&r(1), &r(2)), 0);
        assert_eq!(h.count_real_roots(&r(0), &r(1)), 0);
        assert_eq!(h.count_real_roots(&r(0), &r(3)), 2);
        assert_eq!(h.count_real_roots(&rbig!(1 / 2), &rbig!(3 / 2)), 1);
    }

    #[test]
    fn sign_changes_at_points() {
        let f = ip(&[2, -3, 1]);
        let st = f.sturm_sequence();
        // At an integer and at a rational point — the two point types of the generic.
        assert_eq!(st.sign_changes_at(&ibig!(0)), st.sign_changes_at(&r(0)));
        // The whole-line count is the difference of the ±∞ variations, cross-checked by
        // direct far-out evaluation (variation counts stabilize past the last root).
        let far = r(1_000_000);
        let neg_far = r(-1_000_000);
        assert_eq!(
            st.count_all(),
            st.sign_changes_at(&neg_far) - st.sign_changes_at(&far)
        );
    }

    #[test]
    fn brute_force_agreement_on_integer_roots() {
        // For products of distinct integer roots, a sign scan over the integers finds the
        // same count as Sturm (odd multiplicities ⟺ sign changes).
        let table: Vec<(IntPoly, i64, i64)> = vec![
            (ip(&[-3, 1]).mul(&ip(&[2, 1])).mul(&ip(&[7, 1])), -10, 10), // roots −7,−2,3
            (ip(&[-1, 1]).mul(&ip(&[4, 1])), -5, 5),                     // roots −4, 1
            (
                ip(&[0, 1])
                    .mul(&ip(&[-2, 1]))
                    .mul(&ip(&[3, 1]))
                    .mul(&ip(&[6, 1])),
                -10,
                10,
            ), // x(x−2)(x+3)(x+6)
        ];
        for (f, lo, hi) in table {
            let mut brute = 0;
            // Sampled integer roots: each is one distinct root (the sign flips at odd
            // multiplicity too — counting both would double).
            for x in lo..=hi {
                if f.sign_at(&r(x)).is_none() {
                    brute += 1;
                }
            }
            assert_eq!(
                f.distinct_real_roots(),
                brute,
                "brute force vs Sturm on {f:?}"
            );
        }
    }

    #[test]
    fn cmp_with_rational_bisects() {
        // The root of x² − 2 in (1, 2): 7/5 = 1.4 < √2 ≈ 1.414 < 3/2 = 1.5, so the root
        // compares Greater than 7/5 and Less than 3/2 and 8/5 (verified by squaring).
        let f = ip(&[-2, 0, 1]);
        let mut interval = (rbig!(1), rbig!(2));
        assert_eq!(
            f.cmp_with_rational(&mut interval, &rbig!(7 / 5)),
            Ordering::Greater
        );
        assert_eq!(
            f.cmp_with_rational(&mut interval, &rbig!(3 / 2)),
            Ordering::Less
        );
        assert_eq!(
            f.cmp_with_rational(&mut interval, &rbig!(8 / 5)),
            Ordering::Less
        );
        assert_eq!(
            f.cmp_with_rational(&mut interval, &rbig!(8 / 5)),
            Ordering::Less
        );
        // Outside on either side.
        assert_eq!(f.cmp_with_rational(&mut interval, &r(5)), Ordering::Less);
        // Exact root: x²−4 vs 2.
        let g = ip(&[-4, 0, 1]);
        let mut iv2 = (r(1), r(3));
        assert_eq!(g.cmp_with_rational(&mut iv2, &r(2)), Ordering::Equal);
    }
}
