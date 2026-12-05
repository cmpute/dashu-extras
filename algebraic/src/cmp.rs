//! Exact comparison: the refine-until-disjoint engine, the
//! `Ord`/`Eq`/`Hash` surface, and comparison against rationals.

use core::cmp::Ordering;
use std::hash::{Hash, Hasher};

use dashu_ball::Ball;
use dashu_base::BitTest;
use dashu_int::IBig;
use dashu_poly::{IntPoly, sgn_at};
use dashu_ratio::RBig;

use crate::number::RealAlgebraic;

/// One sign-bisection step on an interval isolating a simple root — the refinement
/// engine: exact rational midpoint, **ball-accelerated** sign decision
/// (`sgn_at`'s validated enclosure proves the sign without the exact big-rational
/// evaluation), exact fallback when the ball is inconclusive. Determinism survives: a
/// *proven* ball sign is the true sign, so every branch decision matches the exact-sign
/// path bit for bit.
///
/// The `None` branch (the midpoint is the root) is unreachable through the public
/// surface — an irreducible polynomial of degree ≥ 2 has no rational root — but the
/// function stays total for the general simple-root setting it is written for.
pub(crate) fn bisect_once(poly: &IntPoly, lo: &mut RBig, hi: &mut RBig) {
    debug_assert!(*lo <= *hi);
    if lo == hi {
        return; // already the exact root
    }
    let mid = (&*lo + &*hi) / RBig::from(2u8);
    // The ball tracks the midpoint's own size (its numerator grows linearly with the
    // refinement depth), keeping ~64 bits of decisive margin at every depth.
    let prec = 64 + mid.numerator().bit_len();
    let ball = Ball::from_ratio(
        mid.numerator(),
        &IBig::from(mid.denominator().clone()),
        prec,
    );
    match sgn_at(poly, &ball, prec).or_else(|| poly.sign_at(&mid)) {
        None => {
            *lo = mid.clone();
            *hi = mid;
        }
        Some(s) => {
            let lo_sign = poly.sign_at(lo).expect("endpoint is not a root");
            if s == lo_sign {
                *lo = mid;
            } else {
                *hi = mid;
            }
        }
    }
}

impl RealAlgebraic {
    /// The exact total order: refine-until-disjoint, terminated by the
    /// Sturm-count-on-union equality test.
    ///
    /// The intervals are refined on local copies (`Ord` is `&self` — no persistence);
    /// the result is deterministic and independent of the operands' current refinement.
    pub(crate) fn cmp_exact(a: &Self, b: &Self) -> Ordering {
        // Equal canonical minpolys with a singleton interval: both rational, and equal —
        // a linear minpoly `q·x − p` is canonical, so equal polys mean equal rationals.
        // (This also keeps the loop's Sturm count off degenerate intervals.)
        if a.poly == b.poly && a.lo == a.hi {
            return Ordering::Equal;
        }
        let mut a_iv = (a.lo.clone(), a.hi.clone());
        let mut b_iv = (b.lo.clone(), b.hi.clone());
        loop {
            if a_iv.1 < b_iv.0 {
                return Ordering::Less;
            }
            if b_iv.1 < a_iv.0 {
                return Ordering::Greater;
            }
            if a.poly == b.poly {
                // Equal canonical minpolys: the values are conjugates — the same root
                // exactly when the union interval isolates one root. Overlap alone would
                // be unsound (two roots of one polynomial can sit in overlapping
                // isolating intervals); the count decides.
                let lo = a_iv.0.clone().min(b_iv.0.clone());
                let hi = a_iv.1.clone().max(b_iv.1.clone());
                if lo < hi && a.poly.count_real_roots(&lo, &hi) == 1 {
                    return Ordering::Equal;
                }
            }
            // Not decided: refine the wider interval (either one when equal — `>=`
            // picks `a`, deterministically).
            let wa = &a_iv.1 - &a_iv.0;
            let wb = &b_iv.1 - &b_iv.0;
            if wa >= wb {
                bisect_once(&a.poly, &mut a_iv.0, &mut a_iv.1);
            } else {
                bisect_once(&b.poly, &mut b_iv.0, &mut b_iv.1);
            }
        }
    }

    /// Compares the value with the exact rational `q`.
    pub fn cmp_rational(&self, q: &RBig) -> Ordering {
        if self.lo == self.hi {
            return self.lo.cmp(q);
        }
        let mut iv = (self.lo.clone(), self.hi.clone());
        self.poly.cmp_with_rational(&mut iv, q)
    }
}

// The three equality/ordering models, with one amendment forced by mathematics:
// - `Eq` is *computed* via the comparison engine, not structural: conjugates (±√2) share
//   one canonical minimal polynomial but are different numbers — the minpoly determines
//   the value only up to conjugacy, so `poly` equality alone cannot be `Eq`. (Structural
//   `Eq` would also contradict `Ord`: `cmp` distinguishes conjugates.)
// - `Hash` hashes the polynomial only — sound under computed `Eq` (equal values carry
//   identical canonical minpolys, hence equal hashes; conjugates merely collide, which
//   `Hash` permits), and the interval cannot participate (it is refinement-dependent).
// - `Ord` computed, exact, total (the reals are totally ordered; `PartialOrd` never
//   returns `None`).
impl PartialEq for RealAlgebraic {
    fn eq(&self, other: &Self) -> bool {
        // Cheap sound pre-filter: different minpolys mean different values.
        self.poly == other.poly && self.cmp(other) == Ordering::Equal
    }
}

impl Eq for RealAlgebraic {}

impl Hash for RealAlgebraic {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.poly.hash(state);
    }
}

impl PartialOrd for RealAlgebraic {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RealAlgebraic {
    fn cmp(&self, other: &Self) -> Ordering {
        Self::cmp_exact(self, other)
    }
}

impl PartialEq<RBig> for RealAlgebraic {
    fn eq(&self, other: &RBig) -> bool {
        self.cmp_rational(other) == Ordering::Equal
    }
}

impl PartialOrd<RBig> for RealAlgebraic {
    fn partial_cmp(&self, other: &RBig) -> Option<Ordering> {
        Some(self.cmp_rational(other))
    }
}

impl PartialEq<IBig> for RealAlgebraic {
    fn eq(&self, other: &IBig) -> bool {
        self.cmp_rational(&RBig::from(other.clone())) == Ordering::Equal
    }
}

impl PartialOrd<IBig> for RealAlgebraic {
    fn partial_cmp(&self, other: &IBig) -> Option<Ordering> {
        Some(self.cmp_rational(&RBig::from(other.clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;
    use std::collections::HashSet;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    fn sqrt2() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap()
    }

    #[test]
    fn rational_comparison_is_direct() {
        let a = RealAlgebraic::from(2);
        let b = RealAlgebraic::from(rbig!(6 / 4));
        let c = RealAlgebraic::from(rbig!(3 / 2));
        assert_eq!(a, RealAlgebraic::from(2));
        assert_eq!(b, c); // 6/4 == 3/2 structurally: both reduce to 2x − 3
        assert!(b < a);
        assert!(a > b);
        assert_eq!(a.cmp(&a), Ordering::Equal);
        assert_eq!(
            RealAlgebraic::from(-3).cmp(&RealAlgebraic::zero()),
            Ordering::Less
        );
    }

    #[test]
    fn equality_across_constructions() {
        // Two constructions of √2 (x² − 2 directly, and via the nonprimitive 2x² − 4):
        // equal minpolys, equal values, equal hashes.
        let a = sqrt2();
        let b = RealAlgebraic::root_of(&ip(&[-4, 0, 2]), 0).unwrap();
        assert!(b.lo < r(0)); // the negative root of the scaled poly — pick k = 1
        let b = RealAlgebraic::root_of(&ip(&[-4, 0, 2]), 1).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.cmp(&b), Ordering::Equal);
        let mut set = HashSet::new();
        set.insert(a.clone());
        assert!(set.contains(&b));
        set.insert(b);
        assert_eq!(set.len(), 1);
    }

    #[test]
    fn conjugates_are_distinguished() {
        // ±√2 share the minpoly — the union count returns 2, refinement separates.
        let pos = sqrt2();
        let neg = RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 0).unwrap();
        assert_eq!(pos.poly, neg.poly);
        assert_ne!(pos, neg);
        assert!(neg < pos);
        assert!(pos > neg);

        // The golden pair: φ ≈ 1.618 and its conjugate ≈ −0.618.
        let g = ip(&[-1, -1, 1]);
        let phi = RealAlgebraic::root_of(&g, 1).unwrap();
        let psi = RealAlgebraic::root_of(&g, 0).unwrap();
        assert!(psi < phi);
        assert!(phi > psi);
        assert_ne!(phi, psi);
    }

    #[test]
    fn comparisons_against_rationals() {
        let v = sqrt2();
        assert!(v > r(1));
        assert!(v < r(2));
        assert!(v < rbig!(3 / 2));
        assert!(v > rbig!(7 / 5)); // 1.4
        assert!(v < rbig!(99 / 70)); // 1.41428…
        assert!(v > rbig!(1393 / 985)); // 1.4142131… < 1.41421356…
        assert!(v < rbig!(114243 / 80782)); // the next convergent, above √2
        assert_eq!(
            v.cmp_rational(&rbig!(14142135623 / 10000000000)),
            Ordering::Greater
        );
        assert_eq!(v, v);
        // The reflected side: −√2.
        let neg = RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 0).unwrap();
        assert!(neg < r(-1));
        assert!(neg > r(-2));
        assert!(neg < rbig!(-7 / 5));
        // Rational values compare exactly equal only with themselves.
        assert_eq!(
            RealAlgebraic::from(rbig!(3 / 2)).cmp_rational(&rbig!(3 / 2)),
            Ordering::Equal
        );
        // Cross-type impls.
        assert!(v > rbig!(7 / 5));
        assert!(v < IBig::from(2));
        assert!(v > IBig::from(1));
    }

    #[test]
    fn classic_cross_irrational_orderings() {
        let sqrt2 = sqrt2();
        let root4 = RealAlgebraic::root_of(&ip(&[-2, 0, 0, 0, 1]), 1).unwrap(); // 2^(1/4)
        let phi = RealAlgebraic::root_of(&ip(&[-1, -1, 1]), 1).unwrap();
        let cbrt10 = RealAlgebraic::root_of(&ip(&[-10, 0, 0, 1]), 0).unwrap();
        // 2^(1/4) < √2 < φ < 10^(1/3).
        assert!(root4 < sqrt2);
        assert!(sqrt2 < phi);
        assert!(phi < cbrt10);
        assert!(cbrt10 > root4);
        // …and every flipped spelling agrees.
        assert!(sqrt2 > root4);
        assert!(phi > sqrt2);
    }

    #[test]
    fn total_order_sorts_mixed_values() {
        let values = vec![
            RealAlgebraic::from(3),
            sqrt2(),
            RealAlgebraic::from(-10),
            RealAlgebraic::one(),
            RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 0).unwrap(),
            RealAlgebraic::from(rbig!(1 / 2)),
            RealAlgebraic::root_of(&ip(&[-1, -1, 1]), 1).unwrap(),
        ];
        let mut sorted = values.clone();
        sorted.sort();
        // −√2 < −10? No: −10 < −√2 ≈ −1.414.
        assert_eq!(sorted[0], RealAlgebraic::from(-10));
        assert_eq!(
            sorted[1],
            RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 0).unwrap()
        );
        assert_eq!(sorted[2], RealAlgebraic::from(rbig!(1 / 2)));
        assert_eq!(sorted[3], RealAlgebraic::one());
        assert_eq!(sorted[4], sqrt2());
        assert_eq!(
            sorted[5],
            RealAlgebraic::root_of(&ip(&[-1, -1, 1]), 1).unwrap()
        );
        assert_eq!(sorted[6], RealAlgebraic::from(3));
        // sort is total: consecutive pairs strictly increase.
        for w in sorted.windows(2) {
            assert!(w[0] < w[1] && w[0] <= w[1]);
        }
    }

    /// A deterministic coefficient stream (the reproducible-seed discipline): a tiny LCG over
    /// small signed coefficients.
    struct Seed(u64);
    impl Seed {
        fn next(&mut self) -> i64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (self.0 >> 33) % 21;
            (bits as i64) - 10 // −10..=10
        }
    }

    #[test]
    fn seeded_random_polynomial_orderings() {
        // Exact `Ord` must agree with any high-precision numeric comparison that
        // decides: cross-check against f64 midpoints whenever the intervals are narrow
        // enough for the midpoint order to be conclusive.
        let mut seed = Seed(0x5EED_2026);
        let mut values = Vec::new();
        for _ in 0..12 {
            let deg = 2 + (seed.next().unsigned_abs() as usize) % 3; // 2..=4
            let coeffs: Vec<IBig> = (0..=deg).map(|_| IBig::from(seed.next())).collect();
            let f = IntPoly::from_vec(coeffs);
            if f.is_zero() {
                continue;
            }
            for k in 0..f.isolating_intervals().len() {
                if let Some(v) = RealAlgebraic::root_of(&f, k) {
                    values.push(v);
                }
            }
        }
        assert!(values.len() >= 10, "the stream must produce enough roots");
        for i in 0..values.len() {
            for j in 0..values.len() {
                let (a, b) = (&values[i], &values[j]);
                let ord = a.cmp(b);
                // Numeric cross-check on refined midpoints: conclusive when the
                // midpoint gap exceeds both interval widths.
                let mid = |v: &RealAlgebraic| (&v.lo + &v.hi) / RBig::from(2u8);
                let (ma, mb) = (mid(a), mid(b));
                let wa = &a.hi - &a.lo;
                let wb = &b.hi - &b.lo;
                // Conclusive when the midpoint gap exceeds both interval widths: the
                // midpoint order then decides the interval order.
                let gap = if ma < mb { &mb - &ma } else { &ma - &mb };
                let conclusive = gap > (wa + wb);
                if conclusive {
                    let numeric = if ma < mb {
                        Ordering::Less
                    } else if ma > mb {
                        Ordering::Greater
                    } else {
                        Ordering::Equal
                    };
                    assert_eq!(ord, numeric, "values {a:?} vs {b:?}");
                }
                // Reflexivity/antisymmetry always.
                assert_eq!(b.cmp(a), ord.reverse());
                if i == j {
                    assert_eq!(ord, Ordering::Equal);
                }
            }
        }
    }
}
