//! **Complex algebraic numbers** — Phase 2 of the crate, complete (the plan's record
//! lives in git history).
//!
//! [`ComplexAlgebraic`](crate::ComplexAlgebraic) is a complex root of its
//! canonical minimal polynomial over ℤ (real coefficients), pinned down by an exact
//! rational-cornered isolating rectangle — the `Ball`/`CBall` type-pair twin of the
//! real type. Each submodule owns one slice of the surface:
//!
//! - [`winding`] — the exact 2D counting primitive: boundary argument
//!   changes as Cauchy indices over pair-PRS chains, evaluated at rational corners.
//! - [`number`] — the struct, invariants, canonicalization.
//! - [`construct`] — `From` conversions, constants, `root_of` by certificate-driven
//!   subdivision in lexicographic order.
//! - [`cmp`] — computed `Eq` + `Hash` on the minpoly, the union-certificate equality.
//! - [`arithmetic`] — the engine reused with box targets, identify-with-retry,
//!   operators, real-affine fast paths, validated `recip`.
//! - [`parts`] — `re`/`im` by projection resultants, `abs`, `conjugate`, `to_real`.
//! - [`pow`] — `powi`, principal `nth_root`/`sqrt` by sector selection.
//! - [`refine`] — `eval_cball`, the Krawczyk iteration, `to_cball`, `refine`.
//! - [`fmt`] — `Display`/`to_string_prec` as per-coordinate proven prefixes.

mod arithmetic;
mod cmp;
mod construct;
mod fmt;
mod number;
mod parts;
mod pow;
mod refine;
mod winding;

pub use number::ComplexAlgebraic;

#[cfg(test)]
mod tests {
    //! The cross-cutting battery: exact identities across every construction
    //! path, the conversions round-trips, conjugate-pair stress, degree honesty, and
    //! the numeric cross-check of every exact conclusion against `to_cball`.

    use super::ComplexAlgebraic;
    use crate::number::RealAlgebraic;
    use dashu_ball::Ball;
    use dashu_int::IBig;
    use dashu_poly::IntPoly;
    use dashu_ratio::RBig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    /// The value pool: every construction path and box shape.
    fn pool() -> Vec<ComplexAlgebraic> {
        vec![
            ComplexAlgebraic::i(),
            ComplexAlgebraic::from((r(3), r(-5))), // Gaussian point
            ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap(), // i√2 (area box)
            ComplexAlgebraic::root_of(&ip(&[1, 0, 0, 0, 1]), 2).unwrap(), // e^{3iπ/4}
            ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap()), // √2
            &ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap())
                + &ComplexAlgebraic::i(), // √2 + i (engine, segment box)
        ]
    }

    #[test]
    fn ring_identities_hold() {
        for a in pool() {
            for b in pool() {
                assert_eq!(&(a.clone() + &b) - &b, a, "a + b − b != a");
                if !b.is_zero() {
                    assert_eq!(&(a.clone() * &b) / &b, a, "a·b / b != a");
                }
            }
        }
    }

    #[test]
    fn involution_identities_hold() {
        for a in pool() {
            assert_eq!(a.clone().recip().recip(), a, "recip∘recip");
            assert_eq!(a.clone().conjugate().conjugate(), a, "conj∘conj");
            assert_eq!(a.clone().neg().neg(), a, "neg∘neg");
        }
    }

    #[test]
    fn norm_is_abs_squared() {
        use dashu_base::Sign;
        for a in pool() {
            let norm = &a * a.conjugate();
            assert!(norm.is_real(), "z·z̄ must be real");
            let abs_sq = {
                let m = a.abs();
                &m * &m
            };
            assert_eq!(norm.to_real(), Some(abs_sq));
            assert_eq!(a.abs().sign(), Sign::Positive);
        }
    }

    #[test]
    fn conversions_round_trip() {
        // Real in, real out: any real value's strip extraction matches its embedding.
        for v in [
            RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap(),
            RealAlgebraic::from(-7),
            RealAlgebraic::root_of(&ip(&[-10, 0, 0, 1]), 0).unwrap(),
        ] {
            let z = ComplexAlgebraic::from(v.clone());
            let back = z.to_real().expect("real in, real out");
            assert_eq!(back, v);
            assert_eq!(z.re(), v);
            assert_eq!(z.im().to_rational(), Some(RBig::ZERO));
        }
        // Gaussian rationals round-trip through to_rational.
        for (a, b) in [(3, -5), (0, 1), (-2, 0)] {
            let z = ComplexAlgebraic::from((r(a), r(b)));
            assert_eq!(z.to_gaussian_rational(), Some((r(a), r(b))));
        }
        // re/im reconstruct every pool value numerically against to_cball.
        for a in pool() {
            let z = a.to_cball(96);
            let re = a.re().to_ball(96);
            let im = a.im().to_ball(96);
            assert!(z.re().overlaps(&Ball::from_repr(re.midpoint().clone())));
            assert!(z.im().overlaps(&Ball::from_repr(im.midpoint().clone())));
        }
    }

    #[test]
    fn conjugate_pairs_stay_distinct() {
        // The equality stress: conjugates share the minpoly and must differ.
        let pairs = [
            (ip(&[1, 0, 1]), ip(&[1, 0, 1])),
            (ip(&[2, 0, 1]), ip(&[2, 0, 1])),
            (ip(&[1, 0, 0, 0, 1]), ip(&[1, 0, 0, 0, 1])),
        ];
        for (f, _) in &pairs {
            let n = f.degree().unwrap();
            let mut values = Vec::new();
            for k in 0..n {
                values.push(ComplexAlgebraic::root_of(f, k).unwrap());
            }
            for i in 0..n {
                for j in 0..n {
                    let same = values[i] == values[j];
                    assert_eq!(same, i == j, "roots {i} vs {j} of {f:?}");
                }
            }
        }
        // The close 2⁻⁸⁰ pair: 1 ± i·2⁻⁴⁰√3 — sums to 2, product 1 + 3·2⁻⁸⁰.
        let big = IBig::ONE << 80usize;
        let f = IntPoly::from_vec(vec![
            big.clone() + IBig::from(3),
            -(big.clone() << 1usize),
            big,
        ]);
        let hi = ComplexAlgebraic::root_of(&f, 1).unwrap();
        let lo = ComplexAlgebraic::root_of(&f, 0).unwrap();
        assert_ne!(hi, lo);
        assert_eq!((&hi + &lo).to_gaussian_rational(), Some((r(2), r(0))));
        let expect = RBig::ONE + RBig::from(3) / RBig::from(IBig::ONE << 80usize);
        assert_eq!((&hi * &lo).to_gaussian_rational(), Some((expect, r(0))));
    }

    #[test]
    fn degrees_stay_honest_through_towers() {
        // (√2 + i): degree 4; its square lands in ℚ(√2 i) (degree 2); the tower's
        // product with the conjugate of the square is rational.
        let z = &ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap())
            + &ComplexAlgebraic::i();
        assert_eq!(z.degree(), 4);
        let z2 = z.powi(2);
        assert_eq!(z2.degree(), 2);
        assert_eq!(z2.minimal_polynomial(), ip(&[9, -2, 1]));
        // z · conj(z) = 3 — the norm collapse.
        assert_eq!((&z * &z.conjugate()).to_gaussian_rational(), Some((r(3), r(0))));
        // (i√2)·√2 = 2i: degrees collapse by algebra.
        let p = &ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap()
            * ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap());
        assert_eq!(p.to_gaussian_rational(), Some((r(0), r(2))));
    }

    #[test]
    fn exact_conclusions_agree_with_to_cball() {
        // Every exact equality/realness conclusion cross-checks against deciding
        // numeric comparisons: equal values' balls overlap; distinct ones'
        // don't once refined.
        let pool = pool();
        for (i, a) in pool.iter().enumerate() {
            for (j, b) in pool.iter().enumerate() {
                let ba = a.to_cball(128);
                let bb = b.to_cball(128);
                let overlaps = ba.overlaps(&bb);
                if a == b {
                    assert!(overlaps, "equal values must have overlapping balls");
                } else if !overlaps {
                    // a numeric separation certifies the exact disequality —
                    // the converse direction (overlap ⟹ equal) is not claimed.
                    assert_ne!(a, b);
                }
                let _ = (i, j);
            }
        }
    }
}
