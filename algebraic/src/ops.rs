//! Operator overloads: `Neg`/`Add`/`Sub`/`Mul`/`Div`/`Rem` over the reference/value
//! matrix.
//!
//! Every operator is total (the values are real numbers); rational operands take the
//! rational fast paths, irrational pairs the general engine. `Rem` is the truncated
//! remainder `a − b·trunc(a/b)` (sign of the dividend, the `IBig` convention). Division
//! or remainder by zero panics (the dashu convenience-layer convention).

use core::ops::{Add, Div, Mul, Neg, Rem, Sub};

use dashu_ratio::RBig;

use crate::number::RealAlgebraic;

fn add_core(a: &RealAlgebraic, b: &RealAlgebraic) -> RealAlgebraic {
    match (a.is_rational(), b.is_rational()) {
        // The rational+ rational case flows through `add_rational`'s direct path.
        (_, true) => a.add_rational(&b.interval().0),
        (true, false) => b.add_rational(&a.interval().0),
        (false, false) => RealAlgebraic::combine(a, b, false),
    }
}

fn sub_core(a: &RealAlgebraic, b: &RealAlgebraic) -> RealAlgebraic {
    match (a.is_rational(), b.is_rational()) {
        (_, true) => {
            let r = -b.interval().0;
            a.add_rational(&r)
        }
        (true, false) => b.neg().add_rational(&a.interval().0),
        (false, false) => RealAlgebraic::combine(a, &b.neg(), false),
    }
}

fn mul_core(a: &RealAlgebraic, b: &RealAlgebraic) -> RealAlgebraic {
    match (a.is_rational(), b.is_rational()) {
        (_, true) => a.mul_rational(&b.interval().0),
        (true, false) => b.mul_rational(&a.interval().0),
        (false, false) => RealAlgebraic::combine(a, b, true),
    }
}

fn div_core(a: &RealAlgebraic, b: &RealAlgebraic) -> RealAlgebraic {
    assert!(
        !b.is_zero(),
        "division by zero: the divisor is the zero value"
    );
    match (a.is_rational(), b.is_rational()) {
        (_, true) => {
            let r = &RBig::ONE / &b.interval().0;
            a.mul_rational(&r)
        }
        (true, false) => b.recip().mul_rational(&a.interval().0),
        (false, false) => RealAlgebraic::combine(a, &b.recip(), true),
    }
}

/// The truncated remainder `a − b·trunc(a/b)` — the sign of the dividend, matching
/// `IBig`'s `Rem` convention.
fn rem_core(a: &RealAlgebraic, b: &RealAlgebraic) -> RealAlgebraic {
    assert!(
        !b.is_zero(),
        "remainder by zero: the divisor is the zero value"
    );
    let q = div_core(a, b);
    let t = q.to_integer_trunc();
    // a − b·t: the integer multiple rides the rational fast path; the final subtract
    // dispatches by rationality.
    let bt = b.mul_rational(&RBig::from(t));
    sub_core(a, &bt)
}

macro_rules! impl_binop {
    ($trait:ident, $method:ident, $core:ident) => {
        impl $trait<&RealAlgebraic> for &RealAlgebraic {
            type Output = RealAlgebraic;
            fn $method(self, rhs: &RealAlgebraic) -> RealAlgebraic {
                $core(self, rhs)
            }
        }

        impl $trait<RealAlgebraic> for &RealAlgebraic {
            type Output = RealAlgebraic;
            fn $method(self, rhs: RealAlgebraic) -> RealAlgebraic {
                $core(self, &rhs)
            }
        }

        impl $trait<&RealAlgebraic> for RealAlgebraic {
            type Output = RealAlgebraic;
            fn $method(self, rhs: &RealAlgebraic) -> RealAlgebraic {
                $core(&self, rhs)
            }
        }

        impl $trait<RealAlgebraic> for RealAlgebraic {
            type Output = RealAlgebraic;
            fn $method(self, rhs: RealAlgebraic) -> RealAlgebraic {
                $core(&self, &rhs)
            }
        }
    };
}

impl_binop!(Add, add, add_core);
impl_binop!(Sub, sub, sub_core);
impl_binop!(Mul, mul, mul_core);
impl_binop!(Div, div, div_core);
impl_binop!(Rem, rem, rem_core);

impl Neg for RealAlgebraic {
    type Output = RealAlgebraic;
    fn neg(self) -> RealAlgebraic {
        RealAlgebraic::neg(&self)
    }
}

impl Neg for &RealAlgebraic {
    type Output = RealAlgebraic;
    fn neg(self) -> RealAlgebraic {
        RealAlgebraic::neg(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_macros::rbig;
    use dashu_poly::IntPoly;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    fn sqrt2() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap()
    }

    fn sqrt3() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-3, 0, 1]), 1).unwrap()
    }

    fn root4() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-2, 0, 0, 0, 1]), 1).unwrap()
    }

    fn cbrt10() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-10, 0, 0, 1]), 0).unwrap()
    }

    #[test]
    fn known_minpolys_of_sums_and_products() {
        // The plan's quartic: 2^(1/4) + √2 → x⁴ − 4x² − 8x + 2.
        let s = &root4() + &sqrt2();
        assert_eq!(s.degree(), 4);
        assert_eq!(s.minimal_polynomial().to_string(), "x^4 - 4*x^2 - 8*x + 2");

        // √2 + √3 → x⁴ − 10x² + 1 (the classic compositum).
        let t = &sqrt2() + &sqrt3();
        assert_eq!(t.degree(), 4);
        assert_eq!(t.minimal_polynomial(), ip(&[1, 0, -10, 0, 1]));
        // Value sanity: 3.14626…
        assert!(t.to_string_prec(5).starts_with("3.1462"));

        // √2·√3 = √6, and √2·√2 = 2 — degree honesty, the rational collapse.
        let p = &sqrt2() * &sqrt3();
        assert_eq!(p.degree(), 2);
        assert_eq!(p.minimal_polynomial(), ip(&[-6, 0, 1]));
        let sq = &sqrt2() * sqrt2();
        assert!(sq.is_rational());
        assert_eq!(sq, RealAlgebraic::from(2));

        // 2^(1/4) squared is √2: factoring reduces honestly (degree 2, not 16).
        let q = &root4() * root4();
        assert_eq!(q.degree(), 2);
        assert_eq!(q, sqrt2());
    }

    #[test]
    fn exact_identities_hold() {
        // (a + b) − b == a and (a·b)/b == a for irrational pairs, exactly.
        let a = root4();
        let b = sqrt3();
        assert_eq!(&(&a + &b) - &b, a);
        assert_eq!(&(&a * &b) / &b, a);
        // √2 + (2 − √2) == 2: irrational operands summing to a rational (the translated
        // conjugate carries minpoly x² − 4x + 2).
        let two_minus = sqrt2().neg().add_rational(&r(2));
        assert_eq!(two_minus.minimal_polynomial(), ip(&[2, -4, 1]));
        assert_eq!(&sqrt2() + &two_minus, RealAlgebraic::from(2));
        // (√2 + √3)·(√2 − √3) == −1: conjugate products collapse.
        let d = &sqrt2() - &sqrt3();
        let e = &(&sqrt2() + &sqrt3()) * &d;
        assert!(e.is_rational());
        assert_eq!(e, RealAlgebraic::from(-1));
        // a − a == 0 through the general engine.
        assert_eq!(&root4() - &root4(), RealAlgebraic::zero());
        // Division identities.
        assert_eq!(&sqrt2() / &sqrt2(), RealAlgebraic::one());
        let half = &sqrt2() / &root4();
        assert_eq!(half, root4()); // √2/2^(1/4) = 2^(1/4)
    }

    #[test]
    fn mixed_rational_irrational_operators() {
        let v = sqrt2();
        // Both orders, all four operations, against machine integers and RBig.
        assert_eq!(&v + &RealAlgebraic::from(1), v.add_rational(&r(1)));
        assert_eq!(&RealAlgebraic::from(1) + &v, v.add_rational(&r(1)));
        assert_eq!(&v - &RealAlgebraic::from(1), v.add_rational(&r(-1)));
        assert_eq!(
            &RealAlgebraic::from(1) - &v,
            v.clone().neg().add_rational(&r(1))
        );
        assert_eq!(&v * &RealAlgebraic::from(2), v.mul_rational(&r(2)));
        assert_eq!(&RealAlgebraic::from(2) * &v, v.mul_rational(&r(2)));
        assert_eq!(&v / &RealAlgebraic::from(2), v.mul_rational(&rbig!(1 / 2)));
        let by = &RealAlgebraic::from(2) / &v;
        assert_eq!(by, v); // 2/√2 = √2
        // Value-form and mixed-form operators all agree.
        assert_eq!(
            v.clone() + RealAlgebraic::from(1),
            &v + &RealAlgebraic::from(1)
        );
        assert_eq!(&v + RealAlgebraic::from(1), &v + &RealAlgebraic::from(1));
        assert_eq!(v.clone() * v.clone(), &v * &v);
        // Neg operators.
        assert_eq!(-&v, v.clone().neg());
        assert_eq!(-v.clone(), v.neg());
    }

    #[test]
    fn general_engine_on_wide_intervals() {
        // 10^(1/3) arrives with the unrefined Cauchy range (−11, 11) — the retry loop
        // must narrow through it. 10^(1/3) + √2 ≈ 3.56864…
        let s = &cbrt10() + &sqrt2();
        assert_eq!(s.degree(), 6);
        assert!(s.to_string_prec(4).starts_with("3.5686"));
        let p = &cbrt10() * &sqrt2();
        assert!(p.to_string_prec(3).starts_with("3.046")); // 2.15443·1.41421 = 3.04683…
        assert_eq!(&(&cbrt10() + &sqrt2()) - &sqrt2(), cbrt10());
    }

    #[test]
    fn division_by_zero_panics() {
        assert!(std::panic::catch_unwind(|| sqrt2() / RealAlgebraic::zero()).is_err());
    }

    #[test]
    fn remainders_truncate_toward_zero() {
        // Rational % rational, IBig convention: sign of the dividend.
        assert_eq!(
            &RealAlgebraic::from(7) % &RealAlgebraic::from(3),
            RealAlgebraic::from(1)
        );
        assert_eq!(
            &RealAlgebraic::from(-7) % &RealAlgebraic::from(3),
            RealAlgebraic::from(-1)
        );
        // 2^(1/4) % 1/2 = 2^(1/4) − 1 (the appendix value), exactly.
        let root = RealAlgebraic::root_of(
            &[
                IBig::from(-2),
                IBig::ZERO,
                IBig::ZERO,
                IBig::ZERO,
                IBig::ONE,
            ]
            .into_iter()
            .collect(),
            1,
        )
        .unwrap();
        let one_half = RealAlgebraic::from(2).recip();
        let rem = &root % &one_half;
        assert_eq!(rem, &root - RealAlgebraic::from(1));
        assert!(rem > RealAlgebraic::zero());
        assert!(rem < one_half); // |a % b| < |b|
        // Irrational pair: √3 % √2 = √3 − √2 (quotient √(3/2) ≈ 1.22 truncates to 1).
        let sqrt3 = RealAlgebraic::root_of(
            &[IBig::from(-3), IBig::ZERO, IBig::ONE]
                .into_iter()
                .collect(),
            1,
        )
        .unwrap();
        let r2 = &sqrt2() % &sqrt3; // quotient √(2/3) ≈ 0.816 truncates to 0
        assert_eq!(r2, sqrt2());
        let r = &sqrt3 % &sqrt2();
        assert_eq!(r, &sqrt3 - &sqrt2());
        // Negative dividend keeps its sign.
        let neg = sqrt2().neg() % sqrt2(); // quotient −1 exactly: remainder 0
        assert!(neg.is_zero());
        let neg2 = sqrt3.clone().neg() % sqrt2(); // −1.22 → trunc −1 → rem = −√3 + √2 < 0
        assert!(neg2 < RealAlgebraic::zero());
        assert_eq!(neg2, (&sqrt3 - &sqrt2()).neg());
        // By zero panics.
        assert!(
            std::panic::catch_unwind(|| {
                let _ = &sqrt2() % RealAlgebraic::zero();
            })
            .is_err()
        );
    }

    #[test]
    fn self_certification_after_general_ops() {
        use dashu_poly::eval_ball;
        for v in [
            &root4() + &sqrt2(),
            &sqrt2() * &sqrt3(),
            &cbrt10() + &sqrt2(),
            &sqrt2() / &cbrt10(),
            &sqrt2() - &root4(),
        ] {
            let b = v.to_ball(128);
            assert!(
                eval_ball(&v.minimal_polynomial(), &b, 128).contains_zero(),
                "{v} failed self-certification"
            );
        }
    }
}
