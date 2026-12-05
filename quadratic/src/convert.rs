//! Cross-type structure conversions — the in-field square root (the `to_ball` validated
//! numerics conversion arrives behind the `ball` feature with Stage 7).

use crate::kernel::{SurdKernels, is_rational_square};
use crate::surd::QuadraticSurd;
use dashu_base::{Sign, UnsignedAbs};
use dashu_int::IBig;
use dashu_ratio::RBig;

impl dashu_base::Inverse for QuadraticSurd {
    type Output = QuadraticSurd;

    /// The exact field inverse (never rounds — the `Field`
    /// tier's obligation when the `poly` feature is on).
    ///
    /// # Panics
    ///
    /// If the value is zero.
    #[track_caller]
    fn inv(self) -> QuadraticSurd {
        self.recip()
    }
}

impl QuadraticSurd {
    /// The positive square root of `self` **within its own field** ℚ(√d), if it exists.
    ///
    /// `s = a + b·√d` (with rational `a`, `b`) is a square in ℚ(√d) iff its norm
    /// `N = a² − d·b²` is a rational square `w²`, and (trying both signs of `w`)
    /// `(a + w)/2` and `(a − w)/(2d)` are both rational squares — then
    /// `√s = x + y·√d` with `x² = (a + w)/2`, `y² = (a − w)/(2d)` and the sign pairing
    /// fixed by `2xy = b`. Every test is an exact `isqrt` check on a numerator and
    /// denominator — no integer factoring.
    ///
    /// Roots that leave the field (`√(1 + √2)` is quartic) are [`None`] — that is
    /// `RealAlgebraic` territory.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_quadratic::QuadraticSurd;
    ///
    /// // (1 + √2)² = 3 + 2√2
    /// let s = QuadraticSurd::new(3, 2, 2, 1);
    /// assert_eq!(s.sqrt_in_field(), Some(QuadraticSurd::new(1, 1, 2, 1)));
    ///
    /// // A negative value has no root at all.
    /// assert_eq!((-&s).sqrt_in_field(), None);
    /// ```
    pub fn sqrt_in_field(&self) -> Option<QuadraticSurd> {
        if self.is_zero() {
            return Some(QuadraticSurd::ZERO);
        }
        // A square t² has norm N(t)² ≥ 0 — a negative value or norm disqualifies at once.
        if self.sign() == Sign::Negative {
            return None;
        }
        let two = RBig::from(2u8);
        let a = RBig::from_parts(self.p.clone(), self.r.clone().unsigned_abs());
        let b = RBig::from_parts(self.q.clone(), self.r.clone().unsigned_abs());
        let d = RBig::from(self.d.clone());
        let w = is_rational_square(&self.norm())?;
        for w in [w.clone(), -w] {
            let Some(x) = is_rational_square(&((&a + &w) / &two)) else {
                continue;
            };
            let Some(y) = is_rational_square(&((&a - &w) / (&two * &d))) else {
                continue;
            };
            // The sign pairing 2xy = b selects between x + y√d and x − y√d (when x or y
            // vanishes both coincide, and b must be zero).
            let product = &two * &x * &y;
            let q_positive = if b == product {
                true
            } else if b == -product {
                false
            } else {
                continue;
            };
            let (xn, xd) = (x.numerator().clone(), x.denominator().clone());
            let (yn, yd) = (y.numerator().clone(), y.denominator().clone());
            let q_num = yn * &xd;
            let root = QuadraticSurd::new(
                xn * &yd,
                if q_positive { q_num } else { -q_num },
                self.d.clone(),
                IBig::from(xd * &yd),
            );
            // (x ± y√d)² = s > 0, so the root is nonzero; report the positive one.
            return Some(if root.sign() == Sign::Negative {
                root.neg_ref()
            } else {
                root
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surd::tests::SeededStream;
    use dashu_macros::rbig;

    #[test]
    fn worked_vectors() {
        // (3 + 2√2) = (1 + √2)² — the worked example.
        let s = QuadraticSurd::new(3, 2, 2, 1);
        let root = QuadraticSurd::new(1, 1, 2, 1);
        assert_eq!(s.sqrt_in_field(), Some(root.clone()));
        assert_eq!(root.powi(2), s);

        // 9 + 4√5 = (2 + √5)².
        let s = QuadraticSurd::new(9, 4, 5, 1);
        assert_eq!(s.sqrt_in_field(), Some(QuadraticSurd::new(2, 1, 5, 1)));

        // 2 + √3: N = 1 but neither sign of w yields rational squares — √(2 + √3) is
        // quartic, not in ℚ(√3).
        assert_eq!(QuadraticSurd::new(2, 1, 3, 1).sqrt_in_field(), None);

        // φ = (1+√5)/2: norm −1 < 0 — not a square (its square root is quartic).
        assert_eq!(QuadraticSurd::new(1, 1, 5, 2).sqrt_in_field(), None);

        // Rationals: 9/4 → 3/2; 2 → None; negatives and zero.
        assert_eq!((-&QuadraticSurd::from(rbig!(9 / 4))).sqrt_in_field(), None);
        assert_eq!(
            QuadraticSurd::from(rbig!(9 / 4)).sqrt_in_field(),
            Some(QuadraticSurd::from(rbig!(3 / 2)))
        );
        assert_eq!(QuadraticSurd::from(2).sqrt_in_field(), None);
        assert_eq!(
            QuadraticSurd::ZERO.sqrt_in_field(),
            Some(QuadraticSurd::ZERO)
        );

        // A square with a denominator: ((3 + √3)/2)² = (6 + 3√3)/4 — recovers t.
        let t = QuadraticSurd::new(3, 1, 3, 2); // (3 + √3)/2
        let sq = t.powi(2);
        assert_eq!(sq.sqrt_in_field(), Some(t));
        // 2 has no root in ℚ(√1) = ℚ (√2 is irrational): the *field* matters, not the
        // factorization history — the value 2 is rational.
        assert_eq!(QuadraticSurd::from(2).sqrt_in_field(), None);
    }

    #[test]
    fn squares_round_trip_under_seeds() {
        // Every irrational t (both parts nonzero) keeps t² in the field, so the root is
        // recoverable exactly; the positive branch of ±t is reported.
        let mut rng = SeededStream::new(0x5AB0);
        let mut squares = 0;
        while squares < 100 {
            let t = loop {
                let t = QuadraticSurd::new(
                    rng.next_i64(30) - 15,
                    rng.next_i64(20) - 10,
                    7,
                    1 + rng.next_i64(6),
                );
                let (tp, tq, _, _) = t.to_parts();
                if !tp.is_zero() && !tq.is_zero() {
                    break t; // both parts nonzero ⟺ t² keeps its irrational part (2pq ≠ 0)
                }
            };
            let sq = t.powi(2);
            let root = sq.sqrt_in_field().expect("an irrational square has a root");
            assert!(!root.is_rational());
            assert!(root.sign() == Sign::Positive);
            assert_eq!(root.powi(2), sq);
            assert!(root == t || root == t.neg_ref());
            squares += 1;
        }

        // Field sensitivity: (6√7)² = 252 collapses to the *rational* value 252, whose
        // square root 6√7 is not in ℚ = ℚ(√1) — the canonical field of the value decides,
        // not the factorization history.
        let t = QuadraticSurd::new(0, 6, 7, 1);
        assert_eq!(t.powi(2), QuadraticSurd::from(252));
        assert_eq!(QuadraticSurd::from(252).sqrt_in_field(), None);
    }
}

#[cfg(feature = "ball")]
mod ball_convert {
    //! Validated-numerics conversions (feature `ball`).

    use crate::csurd::ComplexQuadraticSurd;
    use crate::surd::QuadraticSurd;
    use dashu_ball::{Ball, CBall};
    use dashu_base::UnsignedAbs;
    use dashu_int::IBig;

    impl ComplexQuadraticSurd {
        /// The value as a complex ball at `prec` bits: the exact rational part `p/r`
        /// over the validated `√|d|`, scaled by `q/r`.
        ///
        /// The ball always encloses the exact value — every radius rounds outward.
        pub fn to_cball(&self, prec: usize) -> CBall {
            let re = Ball::from_int(self.p.clone()).div_int(&self.r, prec);
            let im = Ball::from_int(IBig::from(self.d.clone().unsigned_abs()))
                .sqrt(prec)
                .mul_int(&self.q, prec)
                .div_int(&self.r, prec);
            CBall::from_parts(re, im)
        }
    }

    impl QuadraticSurd {
        /// The value as a real ball at `prec` bits: `(p + q·√d)/r` with `√d` a validated
        /// ball square root and the integer parts on the exact integer fast paths.
        ///
        /// The ball always encloses the exact value — every radius rounds outward.
        pub fn to_ball(&self, prec: usize) -> Ball {
            let root = Ball::from_int(self.d.clone()).sqrt(prec);
            let surd_part = root.mul_int(&self.q, prec);
            let numerator = surd_part.add_int(&self.p, prec);
            numerator.div_int(&self.r, prec)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::kernel::SurdKernels as _;
        use crate::surd::tests::SeededStream;
        use core::cmp::Ordering;

        #[test]
        fn to_ball_brackets_known_values() {
            // Two balls built at different precisions both enclose the exact value, so
            // they must overlap — the enclosure property itself, no float references.
            let sqrt2 = QuadraticSurd::sqrt_part(2);
            assert_eq!(sqrt2.to_ball(40).partial_cmp(&sqrt2.to_ball(120)), None);
            let phi = QuadraticSurd::new(1, 1, 5, 2);
            assert_eq!(phi.to_ball(40).partial_cmp(&phi.to_ball(120)), None);
            let t = QuadraticSurd::new(1, 1, 3, 2);
            assert_eq!(t.to_ball(40).partial_cmp(&t.to_ball(120)), None);
            let neg = QuadraticSurd::sqrt_part(2).neg_ref();
            assert_eq!(neg.to_ball(40).partial_cmp(&neg.to_ball(120)), None);
            // Integers land exactly; accuracy improves with precision.
            assert!(QuadraticSurd::from(-7).to_ball(53).is_int());
            assert!(sqrt2.to_ball(200).rel_accuracy_bits() > 190);
            assert!(sqrt2.to_ball(60).rel_accuracy_bits() > 50);
            // The ball contains the floor: [mid − rad, mid + rad] straddles ⌊√2⌋ = 1.
            let b = sqrt2.to_ball(120);
            assert_eq!(
                b.partial_cmp(&Ball::from_int(1.into())),
                Some(core::cmp::Ordering::Greater)
            );
        }

        #[test]
        fn ball_order_agrees_with_exact_order() {
            // Whenever the balls decide, the exact `Ord` agrees — over
            // same-field and cross-field pairs alike.
            let mut rng = SeededStream::new(0xBA11);
            let mut decided = 0;
            for _ in 0..200 {
                let a = QuadraticSurd::new(
                    rng.next_i64(30) - 15,
                    rng.next_i64(12) - 6,
                    2,
                    1 + rng.next_i64(5),
                );
                let b = QuadraticSurd::new(
                    rng.next_i64(30) - 15,
                    rng.next_i64(12) - 6,
                    if rng.next_i64(2) == 0 { 2 } else { 3 },
                    1 + rng.next_i64(5),
                );
                let ord_ball = a.to_ball(120).partial_cmp(&b.to_ball(120));
                if let Some(ord) = ord_ball {
                    assert_eq!(a.cmp(&b), ord);
                    decided += 1;
                }
            }
            assert!(decided > 100, "only {decided} pairs decided by the balls");
            // The pinned cross-field order, ball-checked.
            let (x, y) = (QuadraticSurd::sqrt_part(2), QuadraticSurd::sqrt_part(3));
            assert_eq!(
                x.to_ball(120).partial_cmp(&y.to_ball(120)),
                Some(Ordering::Less)
            );
        }
    }
}
