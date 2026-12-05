//! The `dashu-poly` coefficient tier for the quadratic types (feature `poly`).
//!
//! [`QuadraticSurd`] is a field — `Ring + IntegralDomain + Field`, with the trivial
//! unit-canonical `GcdRing` (zero when both operands are zero, one otherwise — the
//! monic-canonical field gcd). The whole [`QuadraticInteger<B>`] family gets **one
//! blanket** — `Ring + IntegralDomain + GcdRing + ExactDiv`: every shipped base is
//! norm-Euclidean, and the base trait is sealed, so the blanket cannot over-promise.
//! Local types, foreign traits — the orphan-rule-legal direction.
//!
//! What the tier unlocks, per side: over the surd field, monic polynomial division
//! (`div_rem`) and the Bézout `xgcd`; over the integer rings, Collins'
//! [`pseudo_divrem`](dashu_poly::Poly::pseudo_divrem) (the PRS family's primitive) — the
//! subresultant/PRS gcd itself is `Signed`-bound in dashu-poly and legitimately stays on
//! the ordered coefficients. The `Signed`-bound surfaces (content, Sturm) exclude all of
//! these types — the unordered-coefficient story, same as `CBig`.

use dashu_poly::ring::{ExactDiv, Field, GcdRing, IntegralDomain, Ring};

use crate::bases::QuadraticBase;
use crate::csurd::ComplexQuadraticSurd;
use crate::quad_int::QuadraticInteger;
use crate::surd::QuadraticSurd;

impl Ring for QuadraticSurd {
    type Ctx = ();

    #[inline]
    fn zero_in(_: &()) -> Self {
        Self::ZERO
    }
    #[inline]
    fn one_in(_: &()) -> Self {
        Self::ONE
    }

    #[inline]
    fn is_zero(&self) -> bool {
        QuadraticSurd::is_zero(self)
    }
    #[inline]
    fn is_one(&self) -> bool {
        QuadraticSurd::is_one(self)
    }
}

impl IntegralDomain for QuadraticSurd {}

impl Field for QuadraticSurd {}

impl GcdRing for QuadraticSurd {
    fn gcd(&self, rhs: &Self) -> Self {
        // The unit-canonical field gcd: gcd(0, 0) = 0, everything else's gcd is 1.
        if self.is_zero() && rhs.is_zero() {
            Self::ZERO
        } else {
            Self::ONE
        }
    }
}

impl Ring for ComplexQuadraticSurd {
    type Ctx = ();

    #[inline]
    fn zero_in(_: &()) -> Self {
        Self::ZERO
    }
    #[inline]
    fn one_in(_: &()) -> Self {
        Self::ONE
    }

    #[inline]
    fn is_zero(&self) -> bool {
        ComplexQuadraticSurd::is_zero(self)
    }
    #[inline]
    fn is_one(&self) -> bool {
        ComplexQuadraticSurd::is_one(self)
    }
}

impl IntegralDomain for ComplexQuadraticSurd {}

impl Field for ComplexQuadraticSurd {}

impl GcdRing for ComplexQuadraticSurd {
    fn gcd(&self, rhs: &Self) -> Self {
        // The unit-canonical field gcd, exactly as over the real surd field.
        if self.is_zero() && rhs.is_zero() {
            Self::ZERO
        } else {
            Self::ONE
        }
    }
}

impl<B: QuadraticBase> Ring for QuadraticInteger<B> {
    type Ctx = ();

    #[inline]
    fn zero_in(_: &()) -> Self {
        Self::ZERO
    }
    #[inline]
    fn one_in(_: &()) -> Self {
        Self::ONE
    }

    #[inline]
    fn is_zero(&self) -> bool {
        QuadraticInteger::is_zero(self)
    }
    #[inline]
    fn is_one(&self) -> bool {
        QuadraticInteger::is_one(self)
    }
}

impl<B: QuadraticBase> IntegralDomain for QuadraticInteger<B> {}

impl<B: QuadraticBase> GcdRing for QuadraticInteger<B> {
    fn gcd(&self, rhs: &Self) -> Self {
        // The inherent norm-Euclid loop (canonical-sector output) is the gcd meant here.
        QuadraticInteger::gcd(self, rhs)
    }
}

impl<B: QuadraticBase> ExactDiv for QuadraticInteger<B> {
    fn exact_div(&self, rhs: &Self) -> Self {
        // div_exact already checks the remainder in every build.
        QuadraticInteger::div_exact(self, rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::SurdKernels;
    use crate::surd::tests::SeededStream;
    use crate::{EisensteinInt, GaussianInt};
    use dashu_poly::poly;
    use dashu_poly::ring::{One, Zero};

    type SurdPoly = dashu_poly::Poly<QuadraticSurd>;
    type GaussPoly = dashu_poly::Poly<GaussianInt>;
    type EisPoly = dashu_poly::Poly<EisensteinInt>;

    fn seeded_surd(rng: &mut SeededStream) -> QuadraticSurd {
        QuadraticSurd::new(
            rng.next_i64(20) - 10,
            rng.next_i64(20) - 10,
            7, // one field, so the polynomials mix freely
            1 + rng.next_i64(5),
        )
    }

    #[test]
    fn tier0_and_kernel_idioms() {
        // Tier 0 derives from Ring<Ctx = ()>: the blanket's zero/one agree with the consts.
        assert_eq!(QuadraticSurd::zero(), QuadraticSurd::ZERO);
        assert_eq!(QuadraticSurd::one(), QuadraticSurd::ONE);
        assert_eq!(GaussianInt::zero(), GaussianInt::ZERO);

        // The kernel idiom the higher-ranked supertraits exist for.
        fn kernel_product<C: Ring>(a: &C, b: &C, acc: &mut C) {
            *acc += a.clone() * b;
            *acc -= a;
            *acc += a.clone() * b;
        }
        let mut acc = QuadraticSurd::from(10);
        kernel_product(&QuadraticSurd::from(6), &QuadraticSurd::from(7), &mut acc);
        assert_eq!(acc, QuadraticSurd::from(88)); // 10 + 42 − 6 + 42

        let mut g = GaussianInt::from(10);
        kernel_product(&GaussianInt::from(6), &GaussianInt::from(7), &mut g);
        assert_eq!(g, GaussianInt::from(88));
    }

    #[test]
    fn surd_poly_division_and_xgcd() {
        // (x² − 2) over ℚ(√7) — division with exact identity checks.
        let x2: SurdPoly = poly![
            QuadraticSurd::from(-7),
            QuadraticSurd::ZERO,
            QuadraticSurd::ONE
        ];
        let d: SurdPoly = poly![QuadraticSurd::sqrt_part(7).neg_ref(), QuadraticSurd::ONE];
        let (q, r) = x2.div_rem(&d);
        // x² − 7 = (x + √7)(x − √7) + 0.
        assert!(r.is_zero());
        assert_eq!(q, poly![QuadraticSurd::sqrt_part(7), QuadraticSurd::ONE]);
        // The identity q·d + r == f in general.
        assert_eq!(&q * &d + &r, x2);

        // Seeded field division: f = q·g + r with deg r < deg g, exactly.
        let mut rng = SeededStream::new(0x9017);
        for _ in 0..30 {
            let f: SurdPoly = poly![
                seeded_surd(&mut rng),
                seeded_surd(&mut rng),
                seeded_surd(&mut rng),
                seeded_surd(&mut rng),
            ];
            let g: SurdPoly = poly![seeded_surd(&mut rng), seeded_surd(&mut rng), 1];
            let (q, r) = f.div_rem(&g);
            assert_eq!(&q * &g + &r, f);
            assert!(r.degree().is_none_or(|k| k < g.degree().unwrap()));
        }

        // Bézout over the field: s·f + t·g = gcd, and the gcd divides both.
        let f: SurdPoly = poly![
            QuadraticSurd::from(-5),
            QuadraticSurd::ZERO,
            QuadraticSurd::ONE
        ]; // x² − 5
        let g: SurdPoly = poly![
            QuadraticSurd::from(-1),
            QuadraticSurd::ZERO,
            QuadraticSurd::ONE
        ]; // x² − 1
        let (h, s, t) = f.xgcd(&g);
        assert_eq!(&s * &f + &t * &g, h);
        assert!(f.rem(&h).is_zero());
        assert!(g.rem(&h).is_zero());
        // gcd(x² − 5, x² − 1) = gcd(x² − 5, −4) = 1 (monic).
        assert_eq!(h, poly![1]);
    }

    #[test]
    fn complex_surd_poly_division() {
        // The complex surd field rides the same coefficient tier: seeded field division
        // with the exact identity f = q·g + r, deg r < deg g, over ℚ(√−7).
        type CSurdPoly = dashu_poly::Poly<ComplexQuadraticSurd>;
        let mut rng = SeededStream::new(0xC5D7);
        let mk = |rng: &mut SeededStream| -> ComplexQuadraticSurd {
            ComplexQuadraticSurd::new(
                rng.next_i64(20) - 10,
                rng.next_i64(20) - 10,
                -7,
                1 + rng.next_i64(5),
            )
        };
        for _ in 0..30 {
            let f: CSurdPoly = poly![mk(&mut rng), mk(&mut rng), mk(&mut rng), mk(&mut rng)];
            let g: CSurdPoly = poly![mk(&mut rng), mk(&mut rng), 1];
            let (q, r) = f.div_rem(&g);
            assert_eq!(&q * &g + &r, f);
            assert!(r.degree().is_none_or(|k| k < g.degree().unwrap()));
        }
        // x² + 1 splits over ℚ(i): (x + i)(x − i).
        let x2_plus_1: CSurdPoly = poly![
            ComplexQuadraticSurd::ONE,
            ComplexQuadraticSurd::ZERO,
            ComplexQuadraticSurd::ONE
        ];
        let xi: CSurdPoly = poly![
            ComplexQuadraticSurd::sqrt_part(-1),
            ComplexQuadraticSurd::ONE
        ];
        let (q, r) = x2_plus_1.div_rem(&xi);
        assert!(r.is_zero());
        assert_eq!(
            q,
            poly![
                ComplexQuadraticSurd::sqrt_part(-1).neg_ref(),
                ComplexQuadraticSurd::ONE
            ]
        );
    }

    #[test]
    fn gaussian_poly_pseudo_division() {
        // Collins' pseudo-division through the blanket: δ·f == q·g + r with deg r < deg g.
        let f: GaussPoly = poly![
            GaussianInt::new(1, 1),
            GaussianInt::new(0, 2),
            GaussianInt::new(3, 0),
            GaussianInt::new(1, -1),
        ];
        let g: GaussPoly = poly![
            GaussianInt::new(1, 0),
            GaussianInt::new(2, 1),
            GaussianInt::new(1, 1),
        ];
        let (q, r, delta) = f.pseudo_divrem(&g);
        // δ·f as scalar multiplication of every coefficient.
        let scaled: GaussPoly = f
            .iter()
            .map(|c| c.clone() * delta.clone())
            .collect::<Vec<_>>()
            .into();
        assert_eq!(&q * &g + &r, scaled);
        assert!(r.degree().is_none_or(|k| k < g.degree().unwrap()));

        // Seeded battery — the ring laws behind the PRS machinery.
        let mut rng = SeededStream::new(0x6A01);
        for _ in 0..30 {
            let mk = |rng: &mut SeededStream| -> GaussianInt {
                GaussianInt::new(rng.next_i64(12) - 6, rng.next_i64(12) - 6)
            };
            let f: GaussPoly = poly![mk(&mut rng), mk(&mut rng), mk(&mut rng), mk(&mut rng)];
            let g: GaussPoly = poly![mk(&mut rng), mk(&mut rng), mk(&mut rng)];
            let g = if g.is_zero() { poly![1, 1] } else { g };
            let (q, r, delta) = f.pseudo_divrem(&g);
            let scaled: GaussPoly = f
                .iter()
                .map(|c| c.clone() * delta.clone())
                .collect::<Vec<_>>()
                .into();
            assert_eq!(&q * &g + &r, scaled);
        }
    }

    #[test]
    fn eisenstein_poly_through_the_same_blanket() {
        // The same pseudo-division, through the same blanket impl, on the hexagonal ring.
        let f: EisPoly = poly![
            EisensteinInt::new(1, 0),
            EisensteinInt::new(0, 1),
            EisensteinInt::new(2, -1),
            EisensteinInt::new(3, 2),
        ];
        let g: EisPoly = poly![
            EisensteinInt::new(1, 1),
            EisensteinInt::new(-1, 0),
            EisensteinInt::new(2, 0),
        ];
        let (q, r, delta) = f.pseudo_divrem(&g);
        let scaled: EisPoly = f
            .iter()
            .map(|c| c.clone() * delta.clone())
            .collect::<Vec<_>>()
            .into();
        assert_eq!(&q * &g + &r, scaled);
        assert!(r.degree().is_none_or(|k| k < g.degree().unwrap()));
    }

    /// The P1 bases ride the same blanket for free — one seeded battery on the τ₇
    /// lattice and one worked vector each on ℤ\[√−2\] and ℤ\[τ₁₁\].
    #[test]
    fn p1_bases_through_the_same_blanket() {
        type N2Poly = dashu_poly::Poly<crate::SqrtNeg2Int>;
        type T7Poly = dashu_poly::Poly<crate::Tau7Int>;
        type T11Poly = dashu_poly::Poly<crate::Tau11Int>;

        // ℤ[√−2] worked vector: δ·f = q·g + r with deg r < deg g.
        let f: N2Poly = poly![
            crate::SqrtNeg2Int::new(1, 1),
            crate::SqrtNeg2Int::new(2, 0),
            crate::SqrtNeg2Int::new(0, -3),
        ];
        let g: N2Poly = poly![crate::SqrtNeg2Int::ONE, crate::SqrtNeg2Int::new(0, 1)];
        let (q, r, delta) = f.pseudo_divrem(&g);
        let scaled: N2Poly = f
            .iter()
            .map(|c| c.clone() * delta.clone())
            .collect::<Vec<_>>()
            .into();
        assert_eq!(&q * &g + &r, scaled);
        assert!(r.degree().is_none_or(|k| k < g.degree().unwrap()));

        // ℤ[τ₁₁] worked vector.
        let f: T11Poly = poly![
            crate::Tau11Int::new(1, 2),
            crate::Tau11Int::new(-1, 0),
            crate::Tau11Int::new(3, 1),
        ];
        let g: T11Poly = poly![crate::Tau11Int::new(2, 1), crate::Tau11Int::TAU11];
        let (q, r, delta) = f.pseudo_divrem(&g);
        let scaled: T11Poly = f
            .iter()
            .map(|c| c.clone() * delta.clone())
            .collect::<Vec<_>>()
            .into();
        assert_eq!(&q * &g + &r, scaled);

        // Seeded τ₇ battery.
        let mut rng = SeededStream::new(0x7A0D);
        for _ in 0..30 {
            let mk = |rng: &mut SeededStream| -> crate::Tau7Int {
                crate::Tau7Int::new(rng.next_i64(12) - 6, rng.next_i64(12) - 6)
            };
            let f: T7Poly = poly![mk(&mut rng), mk(&mut rng), mk(&mut rng), mk(&mut rng)];
            let g: T7Poly = poly![mk(&mut rng), mk(&mut rng), mk(&mut rng)];
            let g = if g.is_zero() { poly![1, 1] } else { g };
            let (q, r, delta) = f.pseudo_divrem(&g);
            let scaled: T7Poly = f
                .iter()
                .map(|c| c.clone() * delta.clone())
                .collect::<Vec<_>>()
                .into();
            assert_eq!(&q * &g + &r, scaled);
        }
    }
}
