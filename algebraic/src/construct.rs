//! Construction: conversions, the constants, and `root_of`.

use dashu_int::IBig;
use dashu_poly::IntPoly;
use dashu_ratio::RBig;

use crate::number::RealAlgebraic;

impl RealAlgebraic {
    /// The rational embedding: `poly = q·x − p` for `p/q` in lowest terms (canonical —
    /// `RBig` normalizes, the positive denominator is the positive leading coefficient),
    /// `lo == hi == p/q`. The uniform degree-1 representation of
    /// [the design](RealAlgebraic): no enum fast path.
    pub(crate) fn from_rational(q: &RBig) -> Self {
        let poly = IntPoly::from_vec(vec![
            -q.numerator().clone(),
            IBig::from(q.denominator().clone()),
        ]);
        Self::from_parts(poly, q.clone(), q.clone())
    }

    /// The additive identity.
    ///
    /// A function rather than a `const` (the minimal polynomial's inline buffer has no
    /// const constructor — the `Poly::zero()`/`Poly::one()` precedent).
    pub fn zero() -> Self {
        Self::from_rational(&RBig::ZERO)
    }

    /// The multiplicative identity (see [`zero`](Self::zero) for the function spelling).
    pub fn one() -> Self {
        Self::from_rational(&RBig::ONE)
    }

    /// The `k`-th **distinct real root** of `f` in ascending order (`k` is 0-based),
    /// or `None` when `k` exceeds the root count. `f` need not be irreducible or
    /// squarefree — the minimal polynomial of the selected root is the irreducible factor
    /// that owns it.
    ///
    /// # Panics
    ///
    /// Panics on the zero polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_algebraic::RealAlgebraic;
    /// use dashu_int::IBig;
    /// use dashu_poly::IntPoly;
    ///
    /// // x² − 2: the roots −√2 (k = 0) and +√2 (k = 1).
    /// let f: IntPoly = [IBig::from(-2), IBig::ZERO, IBig::ONE].into_iter().collect();
    /// let sqrt2 = RealAlgebraic::root_of(&f, 1).unwrap();
    /// assert_eq!(sqrt2.degree(), 2);
    /// assert!(!sqrt2.is_rational());
    /// assert!(RealAlgebraic::root_of(&f, 2).is_none());
    /// ```
    pub fn root_of(f: &IntPoly, k: usize) -> Option<Self> {
        assert!(!f.is_zero(), "root_of: the zero polynomial has no roots");
        let intervals = f.isolating_intervals();
        if k >= intervals.len() {
            return None;
        }
        let (lo, hi) = intervals[k].clone();

        // Exactly one irreducible factor owns the isolated root (distinct irreducibles
        // have disjoint root sets): the singleton interval meets it by evaluation, the
        // open interval by root counting.
        let (_, factors) = f.factor();
        let owner = |g: &IntPoly| -> bool {
            if lo == hi {
                g.sign_at(&lo).is_none()
            } else {
                g.count_real_roots(&lo, &hi) == 1
            }
        };
        let mut minpoly = None;
        for (g, _) in &factors {
            if owner(g) {
                minpoly = Some(g.clone());
                break;
            }
        }
        let minpoly = minpoly.expect("exactly one irreducible factor owns the isolated root");

        // A linear owner means a rational root: the value collapses to its singleton
        // (invariant 2), whatever the isolating interval looked like.
        if minpoly.degree() == Some(1) {
            let a = minpoly.coeff(1).expect("linear");
            let b = minpoly.coeff(0).expect("linear");
            let root = RBig::from(-b.clone()) / RBig::from(a.clone());
            return Some(Self::from_rational(&root));
        }
        // `factor_over_z` emits primitive positive-lc factors; `canonical_poly` is still
        // the funnel (cheap defense — content 1 and positive lc asserted by invariant).
        // The interval keeps isolating the same root against the factor (every root of
        // the factor is a root of `f`).
        Some(Self::from_parts(Self::canonical_poly(minpoly), lo, hi))
    }
}

macro_rules! from_small_int {
    ($($t:ty),* $(,)?) => {
        $(
            impl From<$t> for RealAlgebraic {
                fn from(n: $t) -> Self {
                    Self::from(IBig::from(n))
                }
            }
        )*
    };
}

// The dashu breadth: both signednesses, every machine width (dashu-int converts them all).
from_small_int!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128);

impl From<IBig> for RealAlgebraic {
    fn from(n: IBig) -> Self {
        Self::from_rational(&RBig::from(n))
    }
}

impl From<&IBig> for RealAlgebraic {
    fn from(n: &IBig) -> Self {
        Self::from_rational(&RBig::from(n.clone()))
    }
}

impl From<RBig> for RealAlgebraic {
    fn from(q: RBig) -> Self {
        Self::from_rational(&q)
    }
}

impl From<&RBig> for RealAlgebraic {
    fn from(q: &RBig) -> Self {
        Self::from_rational(q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::{BitTest, Sign};
    use dashu_macros::rbig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    #[test]
    fn constants_and_rational_conversions() {
        let zero = RealAlgebraic::zero();
        assert!(zero.is_zero());
        assert!(zero.is_rational());
        assert!(zero.is_integer());
        assert_eq!(zero.degree(), 1);
        assert_eq!(zero.to_rational(), Some(r(0)));
        assert_eq!(zero.sign(), Sign::Positive);

        let one = RealAlgebraic::one();
        assert!(one.is_one());
        assert_eq!(one.to_rational(), Some(r(1)));
        assert_eq!(one.sign(), Sign::Positive);
        assert!(!one.is_zero());

        // The full conversion surface, through IBig/RBig at the bottom.
        let a = RealAlgebraic::from(-7i32);
        assert_eq!(a.to_rational(), Some(r(-7)));
        assert_eq!(a.sign(), Sign::Negative);
        assert!(a.is_integer());
        let b = RealAlgebraic::from(5u8);
        assert_eq!(b.to_rational(), Some(r(5)));
        let c = RealAlgebraic::from(IBig::from(1) << 200usize);
        assert_eq!(c.to_rational().map(|q| q.numerator().bit_len()), Some(201));
        let d = RealAlgebraic::from(&IBig::from(-9));
        assert_eq!(d.to_rational(), Some(r(-9)));
        let e: RealAlgebraic = rbig!(22 / 7).into();
        assert_eq!(e.to_rational(), Some(rbig!(22 / 7)));
        assert!(!e.is_integer());
        assert_eq!(e.sign(), Sign::Positive);
        let f = RealAlgebraic::from(&rbig!(-1 / 2));
        assert_eq!(f.to_rational(), Some(rbig!(-1 / 2)));
        assert_eq!(f.sign(), Sign::Negative);
    }

    #[test]
    fn rational_minpoly_is_canonical() {
        // p/q → q·x − p, primitive with positive lc: 6/4 reduces to 3/2 → 2x − 3.
        let a = RealAlgebraic::from(rbig!(6 / 4));
        assert_eq!(a.minimal_polynomial(), ip(&[-3, 2]));
        assert_eq!(a.to_rational(), Some(rbig!(3 / 2)));
        // Negative and zero values.
        assert_eq!(
            RealAlgebraic::from(rbig!(-5 / 3)).minimal_polynomial(),
            ip(&[5, 3])
        );
        assert_eq!(RealAlgebraic::zero().minimal_polynomial(), ip(&[0, 1]));
        assert_eq!(RealAlgebraic::one().minimal_polynomial(), ip(&[-1, 1]));
    }

    #[test]
    fn root_of_irreducible_classics() {
        // √2: the classic — degree 2, irrational, positive. The interval brackets √2
        // (opposite exact signs), whatever width isolation happened to stop at.
        let f = ip(&[-2, 0, 1]);
        let sqrt2 = RealAlgebraic::root_of(&f, 1).unwrap();
        assert_eq!(sqrt2.degree(), 2);
        assert!(!sqrt2.is_rational());
        assert_eq!(sqrt2.to_rational(), None);
        assert_eq!(sqrt2.sign(), Sign::Positive);
        assert_eq!(sqrt2.minimal_polynomial(), f);
        assert_eq!(f.sign_at(&sqrt2.lo), Some(Sign::Negative));
        assert_eq!(f.sign_at(&sqrt2.hi), Some(Sign::Positive));

        // −√2: the k = 0 root, negative.
        let neg = RealAlgebraic::root_of(&f, 0).unwrap();
        assert_eq!(neg.sign(), Sign::Negative);
        assert_eq!(f.sign_at(&neg.lo), Some(Sign::Positive));
        assert_eq!(f.sign_at(&neg.hi), Some(Sign::Negative));

        // The golden ratio φ: x² − x − 1, root in [1, 2] (the separation pass stops
        // exactly at the root-free integer endpoint); its conjugate in (−1, 0).
        let g = ip(&[-1, -1, 1]);
        let phi = RealAlgebraic::root_of(&g, 1).unwrap();
        assert!(phi.lo >= r(1) && phi.hi <= r(2));
        assert!(phi.lo < r(2) && phi.hi > r(1));
        assert_eq!(
            RealAlgebraic::root_of(&g, 0).unwrap().sign(),
            Sign::Negative
        );

        // 2^(1/4): x⁴ − 2 (k = 1 — the positive of the ± pair); 10^(1/3): x³ − 10.
        let h = ip(&[-2, 0, 0, 0, 1]);
        let root = RealAlgebraic::root_of(&h, 1).unwrap();
        assert_eq!(root.degree(), 4);
        assert!(root.lo > r(0) && root.hi < r(3));
        assert_eq!(
            RealAlgebraic::root_of(&h, 0).unwrap().sign(),
            Sign::Negative
        );
        let cubic = RealAlgebraic::root_of(&ip(&[-10, 0, 0, 1]), 0).unwrap();
        assert_eq!(cubic.degree(), 3);
        // A lone root is emitted at the unrefined Cauchy range — still bracketing.
        assert_eq!(ip(&[-10, 0, 0, 1]).sign_at(&cubic.lo), Some(Sign::Negative));
        assert_eq!(ip(&[-10, 0, 0, 1]).sign_at(&cubic.hi), Some(Sign::Positive));
    }

    #[test]
    fn sign_refines_a_straddling_interval() {
        // 1000x³ − 2000x − 1 (ascending coefficients): irreducible (no rational root —
        // the near-miss −1/2000 evaluates to −5/4·10⁻⁷), three real roots; the small
        // one sits at ≈ −1/2000, so its isolating interval straddles zero and `sign`
        // must bisect to decide.
        let f: IntPoly = [
            IBig::from(-1),
            IBig::from(-2000),
            IBig::ZERO,
            IBig::from(1000),
        ]
        .into_iter()
        .collect();
        assert_eq!(f.isolating_intervals().len(), 3);
        let v = RealAlgebraic::root_of(&f, 1).unwrap(); // the middle root, near −1/2000
        assert!(v.lo < r(0) && v.hi >= r(0), "interval should straddle zero");
        assert_eq!(v.sign(), Sign::Negative);
    }

    #[test]
    fn root_of_reducible_and_multiple() {
        // (2x − 1)(x − 3): distinct rational roots 1/2 and 3 — linear factors, collapsed
        // to singletons regardless of where isolation stopped.
        let f = ip(&[-1, 2]).mul(&ip(&[-3, 1]));
        let r0 = RealAlgebraic::root_of(&f, 0).unwrap();
        let r1 = RealAlgebraic::root_of(&f, 1).unwrap();
        assert_eq!(r0.to_rational(), Some(rbig!(1 / 2)));
        assert_eq!(r1.to_rational(), Some(r(3)));
        assert!(r0.is_rational() && r1.is_rational());

        // (x − 1)²(x + 2): multiplicities ignored — distinct roots −2 (k=0), 1 (k=1).
        let g = ip(&[-1, 1]).pow(2).mul(&ip(&[2, 1]));
        assert_eq!(
            RealAlgebraic::root_of(&g, 0).unwrap().to_rational(),
            Some(r(-2))
        );
        assert_eq!(
            RealAlgebraic::root_of(&g, 1).unwrap().to_rational(),
            Some(r(1))
        );

        // Mixed: x·(x² − 2) → −√2, 0, √2 in ascending order.
        let h = ip(&[-2, 0, 1]).mul(&ip(&[0, 1]));
        let roots: Vec<Option<RealAlgebraic>> =
            (0..3).map(|k| RealAlgebraic::root_of(&h, k)).collect();
        assert!(roots.iter().all(Option::is_some));
        assert_eq!(roots[1].as_ref().unwrap().to_rational(), Some(r(0)));
        assert_eq!(roots[0].as_ref().unwrap().degree(), 2);
        assert!(roots[0].as_ref().unwrap().lo < r(0));
        assert!(roots[2].as_ref().unwrap().lo > r(0));

        // Non-primitive input: 3·(x² − 2) → the canonical x² − 2 comes back.
        let scaled = ip(&[-6, 0, 3]);
        assert_eq!(
            RealAlgebraic::root_of(&scaled, 1)
                .unwrap()
                .minimal_polynomial(),
            ip(&[-2, 0, 1])
        );
    }

    #[test]
    fn root_of_bounds_and_panics() {
        // No real roots → None at every k; constants too.
        assert!(RealAlgebraic::root_of(&ip(&[1, 0, 1]), 0).is_none());
        assert!(RealAlgebraic::root_of(&ip(&[7]), 0).is_none());
        // k beyond the count.
        assert!(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 5).is_none());
        // The zero polynomial panics.
        let result = std::panic::catch_unwind(|| RealAlgebraic::root_of(&IntPoly::new(), 0));
        assert!(result.is_err());
    }
}
