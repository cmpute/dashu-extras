//! Powering and root extraction: `powi`, `nth_root`, `sqrt`,
//! `pow_ratio`.

use dashu_base::{BitTest, Sign, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_poly::{IntPoly, factor_over_z};
use dashu_ratio::RBig;

use crate::cmp::bisect_once;
use crate::number::RealAlgebraic;

impl RealAlgebraic {
    /// The `n`-th power: `powi(0)` is one (also on the zero base); a negative `n`
    /// reciprocates.
    ///
    /// Rational bases stay rational; irrational bases run binary powering through the
    /// general engine — each step's identification lands back on the true minimal
    /// polynomial, so intermediate degrees never exceed the honest bound (conjugate
    /// power collisions collapse in factoring: `2^(1/4)` squared is `√2`, degree 2).
    ///
    /// # Panics
    ///
    /// Panics on a negative power of zero (the reciprocal of zero).
    pub fn powi(&self, n: i64) -> Self {
        match n.cmp(&0) {
            core::cmp::Ordering::Equal => Self::one(),
            core::cmp::Ordering::Less => self.pow_usize(n.unsigned_abs() as usize).recip(),
            core::cmp::Ordering::Greater => self.pow_usize(n as usize),
        }
    }

    fn pow_usize(&self, mut n: usize) -> Self {
        if self.lo == self.hi {
            // Rational: exact binary powering on the value.
            let mut acc = RBig::ONE;
            let mut base = self.lo.clone();
            while n > 0 {
                if n & 1 == 1 {
                    acc = &acc * &base;
                }
                n >>= 1;
                if n > 0 {
                    base = &base * &base;
                }
            }
            return Self::from_rational(&acc);
        }
        let mut result = Self::one();
        let mut base = self.clone();
        while n > 0 {
            if n & 1 == 1 {
                result = &result * &base;
            }
            n >>= 1;
            if n > 0 {
                base = &base * &base;
            }
        }
        result
    }

    /// The principal real `q`-th root: `None` on an even `q` of a negative value.
    ///
    /// Rational perfect `q`-th powers stay rational; otherwise the candidate is
    /// `P(x^q)` (the minimal polynomial composed with `x^q` — the roots are the real
    /// `q`-th roots of the conjugates), factored and identified against the target
    /// interval built from rational `q`-th-root endpoint bounds.
    ///
    /// # Panics
    ///
    /// Panics on `q == 0`.
    pub fn nth_root(&self, q: u64) -> Option<Self> {
        assert!(q != 0, "nth_root: the 0th root is undefined");
        if self.is_zero() {
            return Some(Self::zero());
        }
        let even = q % 2 == 0;
        if even && self.sign() == Sign::Negative {
            return None;
        }
        // Rational bases: the exact rational root when numerator and denominator are
        // both perfect q-th powers.
        if let Some(root) = self
            .to_rational()
            .and_then(|r| rational_nth_root_exact(q, &r))
        {
            return Some(Self::from_rational(&root));
        }
        // The candidate P(x^q), canonicalized (a linear P clears to d·x^q − n).
        let candidate = Self::canonical_poly(self.poly.compose(&IntPoly::monomial(q as usize)));
        let (_, factors) = factor_over_z(&candidate);

        let mut iv = (self.lo.clone(), self.hi.clone());
        let mut target = (nth_floor(q, &iv.0), nth_ceil(q, &iv.1));
        loop {
            if candidate.count_real_roots(&target.0, &target.1) == 1 {
                return Some(Self::identified(&factors, target));
            }
            // A rational base cannot refine further — but its target isolates on the
            // first pass (the root is irrational, so the floor/ceil bounds are strict),
            // so the loop always exits above before reaching here twice.
            if iv.0 == iv.1 {
                unreachable!("a rational base's target must isolate on the first pass");
            }
            bisect_once(&self.poly, &mut iv.0, &mut iv.1);
            target = (nth_floor(q, &iv.0), nth_ceil(q, &iv.1));
        }
    }

    /// The principal square root (see [`nth_root`](Self::nth_root) for the semantics).
    pub fn sqrt(&self) -> Option<Self> {
        self.nth_root(2)
    }

    /// The rational power `self^(p/q)` = `(self^p)^(1/q)` with sign analysis first.
    ///
    /// `p = 0` gives one; a negative `q` is normalized by flipping `p`; an even `q` of
    /// a negative value is `None` — the real side has no root there, which is why this
    /// returns an `Option` where the complex twin
    /// [`ComplexAlgebraic::pow_ratio`](crate::ComplexAlgebraic::pow_ratio) is total.
    ///
    /// # Panics
    ///
    /// Panics on `q == 0` (the zeroth root), on a negative exponent of the zero base
    /// (via [`powi`](Self::powi)), and on exponents whose magnitude exceeds `i64`
    /// (practically unreachable — the value would be astronomically expensive anyway).
    pub fn pow_ratio(&self, p: &IBig, q: &IBig) -> Option<Self> {
        assert!(!q.is_zero(), "pow_ratio: the exponent denominator is zero");
        let (p, q) = if q.sign() == Sign::Negative {
            (-p.clone(), -q.clone())
        } else {
            (p.clone(), q.clone())
        };
        if p.is_zero() {
            return Some(Self::one());
        }
        let q: u64 = u64::try_from(q).expect("the exponent denominator fits u64");
        if q % 2 == 0 && self.sign() == Sign::Negative {
            return None;
        }
        let e: i64 = i64::try_from(&p).expect("the exponent numerator fits i64");
        self.powi(e).nth_root(q)
    }
}

/// `floor(n^(1/q))` for the nonnegative integer `n` — exact bisection
/// (`dashu-int` ships only the square/cube root intrinsics).
pub(crate) fn integer_nth_root_floor(q: u64, n: &UBig) -> UBig {
    assert!(q >= 1, "the 0th root is undefined");
    if q == 1 || n.is_zero() {
        return n.clone();
    }
    // 2^(⌈bit_len/q⌉) > n^(1/q): a safe upper bound.
    let mut lo = UBig::ZERO;
    let mut hi = UBig::ONE << (n.bit_len() / q as usize + 1);
    while &lo + UBig::ONE < hi {
        let mid = (&lo + &hi) >> 1usize;
        if mid.pow(q as usize) <= *n {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// `floor(r^(1/q))` for the rational `r` — odd `q` any sign, even `q` requires `r ≥ 0`.
/// Exact: `(p/d)^(1/q) = (p·d^(q−1))^(1/q)/d`, and the integer floor of the quotient is
/// the quotient of the integer floor.
pub(crate) fn nth_floor(q: u64, r: &RBig) -> RBig {
    if r.sign() == Sign::Negative {
        // (−x)^(1/q) = −x^(1/q) on odd q: floor(−y) = −ceil(y).
        return -nth_ceil(q, &(-r));
    }
    let den = r.denominator().clone();
    let n = r.numerator().unsigned_abs() * den.pow(q as usize - 1);
    let root = integer_nth_root_floor(q, &n); // floor(n^(1/q))
    let (floor, _) = dashu_base::DivRem::div_rem(IBig::from(root), IBig::from(den));
    RBig::from(floor)
}

/// `ceil(r^(1/q))` — the exact rational root when `r` is a perfect `q`-th power, the
/// floor stepped up otherwise.
pub(crate) fn nth_ceil(q: u64, r: &RBig) -> RBig {
    if r.sign() == Sign::Negative {
        return -nth_floor(q, &(-r));
    }
    match rational_nth_root_exact(q, r) {
        Some(root) => root,
        None => nth_floor(q, r) + RBig::ONE,
    }
}

/// The exact rational `q`-th root of `r`, when both parts are perfect `q`-th powers.
fn rational_nth_root_exact(q: u64, r: &RBig) -> Option<RBig> {
    if r.sign() == Sign::Negative && q % 2 == 0 {
        return None;
    }
    let negative = r.numerator().sign() == Sign::Negative;
    let mag_num = r.numerator().unsigned_abs();
    let num = integer_nth_root_floor(q, &mag_num);
    let den = integer_nth_root_floor(q, r.denominator());
    if num.pow(q as usize) == mag_num && den.pow(q as usize) == *r.denominator() {
        let num: IBig = if negative {
            -IBig::from(num)
        } else {
            IBig::from(num)
        };
        Some(RBig::from_parts(num, den))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    fn sqrt2() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap()
    }

    fn root4() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-2, 0, 0, 0, 1]), 1).unwrap()
    }

    fn phi() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-1, -1, 1]), 1).unwrap()
    }

    #[test]
    fn powi_on_classics() {
        let two = RealAlgebraic::from(2);
        assert_eq!(two.powi(4), RealAlgebraic::from(16));
        assert_eq!(two.powi(-2), RealAlgebraic::from(rbig!(1 / 4)));
        assert_eq!(two.powi(0), RealAlgebraic::one());
        // Degree honesty: 2^(1/4) squared is √2 (2, not 16); its 4th power is 2.
        let v = root4();
        assert_eq!(v.powi(2), sqrt2());
        assert_eq!(v.powi(2).degree(), 2);
        assert_eq!(v.powi(4), two);
        assert_eq!(v.powi(8), RealAlgebraic::from(4));
        assert_eq!(v.powi(-4), RealAlgebraic::from(rbig!(1 / 2)));
        // φ² = φ + 1 — degree stays 2 under powering.
        let phi2 = phi().powi(2);
        assert_eq!(phi2.degree(), 2);
        assert_eq!(phi2, phi().add_rational(&r(1)));
        // Zero conventions.
        assert_eq!(RealAlgebraic::zero().powi(0), RealAlgebraic::one());
        assert!(std::panic::catch_unwind(|| RealAlgebraic::zero().powi(-1)).is_err());
        // (a^p)^q == a^(pq) exactly through the engine.
        let a = root4();
        assert_eq!(a.powi(2).powi(3), a.powi(6));
    }

    #[test]
    fn nth_root_round_trips_and_matches() {
        // Exact equalities across constructions: 2^(1/2) is the √2 of the minpoly table.
        assert_eq!(RealAlgebraic::from(2).nth_root(2).unwrap(), sqrt2());
        assert_eq!(RealAlgebraic::from(2).nth_root(4).unwrap(), root4());
        assert_eq!(sqrt2().nth_root(2).unwrap(), root4()); // (√2)^(1/2) = 2^(1/4)
        // Rational perfect powers collapse exactly.
        assert_eq!(
            RealAlgebraic::from(4).nth_root(2).unwrap(),
            RealAlgebraic::from(2)
        );
        assert_eq!(
            RealAlgebraic::from(-8).nth_root(3).unwrap(),
            RealAlgebraic::from(-2)
        );
        assert_eq!(
            RealAlgebraic::from(rbig!(1 / 4)).nth_root(2).unwrap(),
            RealAlgebraic::from(rbig!(1 / 2))
        );
        assert_eq!(
            RealAlgebraic::from(rbig!(27 / 8)).nth_root(3).unwrap(),
            RealAlgebraic::from(rbig!(3 / 2))
        );
        // The round-trip identity: (a^(1/q))^q == a.
        for (v, q) in [
            (sqrt2(), 2u64),
            (sqrt2(), 3),
            (root4(), 3),
            (phi(), 2),
            (phi(), 5),
        ] {
            let root = v.nth_root(q).unwrap();
            assert_eq!(root.powi(q as i64), v);
        }
        // Odd roots of negatives.
        let neg_cbrt2 = RealAlgebraic::from(-2).nth_root(3).unwrap();
        assert_eq!(neg_cbrt2.powi(3), RealAlgebraic::from(-2));
        assert_eq!(neg_cbrt2.sign(), Sign::Negative);
        let neg = sqrt2().neg();
        let r5 = neg.nth_root(5).unwrap();
        assert_eq!(r5.powi(5), neg);
        // Even roots of negatives are None; sqrt spelling agrees.
        assert!(RealAlgebraic::from(-2).nth_root(2).is_none());
        assert!(RealAlgebraic::from(-2).sqrt().is_none());
        assert!(neg.nth_root(4).is_none());
        assert_eq!(
            RealAlgebraic::zero().nth_root(7).unwrap(),
            RealAlgebraic::zero()
        );
        // q = 0 panics.
        assert!(std::panic::catch_unwind(|| sqrt2().nth_root(0)).is_err());
        // Degree honesty and irrationality of the general case.
        let v = RealAlgebraic::from(2).nth_root(5).unwrap();
        assert_eq!(v.degree(), 5);
        assert!(!v.is_rational());
    }

    #[test]
    fn pow_ratio_spelled_out() {
        let two = RealAlgebraic::from(2);
        assert_eq!(
            two.pow_ratio(&IBig::from(1), &IBig::from(2)).unwrap(),
            sqrt2()
        );
        assert_eq!(
            two.pow_ratio(&IBig::from(1), &IBig::from(4)).unwrap(),
            root4()
        );
        assert_eq!(
            two.pow_ratio(&IBig::from(3), &IBig::from(4)).unwrap(),
            root4().powi(3)
        );
        // Negative exponent, normalized negative denominator.
        assert_eq!(
            two.pow_ratio(&IBig::from(-1), &IBig::from(2)).unwrap(),
            sqrt2().recip()
        );
        assert_eq!(
            two.pow_ratio(&IBig::from(1), &IBig::from(-2)).unwrap(),
            sqrt2().recip()
        );
        // Zero power is one; even-of-negative is None; odd-of-negative works.
        assert_eq!(
            two.pow_ratio(&IBig::ZERO, &IBig::from(5)).unwrap(),
            RealAlgebraic::one()
        );
        assert!(
            RealAlgebraic::from(-2)
                .pow_ratio(&IBig::from(1), &IBig::from(2))
                .is_none()
        );
        assert_eq!(
            RealAlgebraic::from(-8)
                .pow_ratio(&IBig::from(1), &IBig::from(3))
                .unwrap(),
            RealAlgebraic::from(-2)
        );
        assert_eq!(
            RealAlgebraic::from(4)
                .pow_ratio(&IBig::from(1), &IBig::from(2))
                .unwrap(),
            RealAlgebraic::from(2)
        );
        assert!(
            std::panic::catch_unwind(|| {
                let _ = two.pow_ratio(&IBig::ONE, &IBig::ZERO);
            })
            .is_err()
        );
    }

    #[test]
    fn integer_nth_root_helper() {
        assert_eq!(
            integer_nth_root_floor(2, &UBig::from(15u8)),
            UBig::from(3u8)
        );
        assert_eq!(
            integer_nth_root_floor(2, &UBig::from(16u8)),
            UBig::from(4u8)
        );
        assert_eq!(
            integer_nth_root_floor(3, &UBig::from(26u8)),
            UBig::from(2u8)
        );
        assert_eq!(
            integer_nth_root_floor(3, &UBig::from(27u8)),
            UBig::from(3u8)
        );
        assert_eq!(integer_nth_root_floor(5, &UBig::ZERO), UBig::ZERO);
        // A big one: floor((10^30)^(1/7)).
        let n = UBig::from(10u8).pow(30);
        let root = integer_nth_root_floor(7, &n);
        assert!(root.pow(7) <= n);
        assert!((root + UBig::ONE).pow(7) > n);
    }

    #[test]
    fn rational_nth_bounds() {
        assert_eq!(nth_floor(2, &r(2)), r(1));
        assert_eq!(nth_ceil(2, &r(2)), r(2));
        assert_eq!(nth_floor(4, &rbig!(1 / 16)), r(0));
        assert_eq!(nth_ceil(4, &rbig!(1 / 16)), rbig!(1 / 2)); // exact (1/2)^4 = 1/16
        // Negative odd-q floors/ceils mirror.
        assert_eq!(nth_floor(3, &r(-2)), r(-2)); // (−2)^(1/3) ≈ −1.26 → floor −2
        assert_eq!(nth_ceil(3, &r(-2)), r(-1));
        // Perfect powers hit exactly.
        assert_eq!(nth_floor(3, &r(27)), r(3));
        assert_eq!(nth_ceil(3, &r(27)), r(3));
    }
}
