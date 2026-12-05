//! The `dashu-quadratic` conversions (feature `quadratic`) — Stages Q and R of the
//! plan.
//!
//! The fast degree-2 slice of the exact-algebraic world, both directions and both
//! sides: real — [`QuadraticSurd`](dashu_quadratic::QuadraticSurd) in by a hand-built
//! minimal polynomial with an isqrt-seeded isolating interval (no subdivision, no
//! factorization), out by reading the degree-2 minimal polynomial `Ax² + Bx + C` back
//! as `(−B ± √D)/2A`; complex — the Gaussian and Eisenstein integer rings in by exact
//! point/segment rectangles, out by the trace/norm arithmetic that recognizes
//! membership in ℤ[i] and ℤ\[ω\]. Stage R (the quadratic plan's P6) completes the
//! correspondence for every degree-2 complex number:
//! [`ComplexQuadraticSurd`](dashu_quadratic::ComplexQuadraticSurd) embeds by the same
//! vertical-segment shape, and [`to_quadratic_surd`](ComplexAlgebraic::to_quadratic_surd)
//! recognizes the whole non-real degree-2 slice — the two out-conversions partition by
//! the sign of `S = 4AC − B²` (Stage Q's real side takes `S < 0`, Stage R's complex
//! side `S > 0`; no element is both, none is neither).
//!
//! The impls live here (local types, orphan-rule-legal; the quadratic plan's decision
//! #12); `dashu-quadratic` itself stays dependency-light with a zero-workspace-
//! dependency default build.

use dashu_base::{Sign, SquareRoot, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_poly::IntPoly;
use dashu_quadratic::{ComplexQuadraticSurd, EisensteinInt, GaussianInt, QuadraticSurd};
use dashu_ratio::RBig;

use crate::ComplexAlgebraic;
use crate::number::RealAlgebraic;

impl From<QuadraticSurd> for RealAlgebraic {
    /// The exact embedding — the degree-2 slice's fast lane in: the minimal polynomial
    /// `x² − (2p/r)x + (p² − q²·d)/r²` cleared to a primitive integer polynomial, plus
    /// an isolating interval seeded by `⌊√d⌋` (`(p + q·⌊√d⌋)/r` to
    /// `(p + q·(⌊√d⌋+1))/r`, endpoints ordered by the sign of `q`).
    ///
    /// The interval provably excludes the conjugate `(p − q·√d)/r`: with `q ≠ 0` and
    /// `⌊√d⌋ ≥ 1`, `−|q|·√d < |q|·⌊√d⌋` places it strictly outside the bracket — so
    /// no subdivision, no factorization: three integer operations and an `isqrt`
    /// against the general engine's isolation pass. Rational surds (`q = 0`) take the
    /// rational fast path.
    fn from(s: QuadraticSurd) -> RealAlgebraic {
        let (p, q, d, r) = s.to_parts();
        if q.is_zero() {
            return RealAlgebraic::from_rational(&RBig::from_parts(
                p.clone(),
                r.clone().unsigned_abs(),
            ));
        }
        debug_assert!(
            *d > IBig::ONE,
            "the canonical irrational surd has squarefree d > 1"
        );
        // r²·x² − 2·p·r·x + (p² − q²·d), then the primitive positive-lc funnel.
        let poly = RealAlgebraic::canonical_poly(IntPoly::from_vec(vec![
            p * p - d * (q * q),
            -2 * p * r,
            r * r,
        ]));
        // The isqrt bracket on √d, mapped through x ↦ (p + q·x)/r.
        let s_floor = IBig::from(d.clone().unsigned_abs().sqrt());
        let t_lo = p.clone() + q * &s_floor;
        let t_hi = p + q * &(s_floor + IBig::ONE);
        let (lo, hi) = if q.sign() == Sign::Negative {
            (t_hi, t_lo) // q < 0: the bracket maps decreasingly
        } else {
            (t_lo, t_hi)
        };
        let den = r.clone().unsigned_abs();
        RealAlgebraic::from_parts(
            poly,
            RBig::from_parts(lo, den.clone()),
            RBig::from_parts(hi, den),
        )
    }
}

impl RealAlgebraic {
    /// The value as a [`QuadraticSurd`], exactly — `Some` precisely for degree ≤ 2
    /// (every real quadratic field is ℚ(√d), so every degree-2 real algebraic number
    /// *is* a surd; higher degrees leave the quadratic world).
    ///
    /// The degree-2 read-back: the minimal polynomial `A·x² + B·x + C` (primitive,
    /// `A > 0`) has discriminant `D = B² − 4·A·C > 0` (two real roots — the value is
    /// real), and the root inside the isolating interval is `(−B ± √D)/(2A)` — the
    /// branch selected by exact [`QuadraticSurd::cmp_rational`] comparisons against
    /// the interval endpoints.
    pub fn to_surd(&self) -> Option<QuadraticSurd> {
        match self.degree() {
            1 => Some(QuadraticSurd::from(self.to_rational()?)),
            2 => {
                let coeffs: Vec<IBig> = self
                    .minimal_polynomial()
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>();
                let (c, b, a) = (coeffs[0].clone(), coeffs[1].clone(), coeffs[2].clone());
                let disc = &b * &b - (&a * &c) * 4i8;
                debug_assert!(
                    disc > IBig::ZERO,
                    "a degree-2 minpoly of a real value has two real roots"
                );
                // The two roots; exactly one lies in [lo, hi].
                let den = &a * 2i8;
                let candidates = [
                    QuadraticSurd::new(-b.clone(), IBig::ONE, disc.clone(), den.clone()),
                    QuadraticSurd::new(-b, IBig::from(-1i8), disc, den),
                ];
                candidates
                    .iter()
                    .find(|cand| {
                        use core::cmp::Ordering;
                        cand.cmp_rational(&self.lo) != Ordering::Less
                            && cand.cmp_rational(&self.hi) != Ordering::Greater
                    })
                    .cloned()
            }
            _ => None,
        }
    }
}

impl From<GaussianInt> for ComplexAlgebraic {
    /// The exact embedding of ℤ\[i\] — `a + b·i` has rational coordinates, so the box
    /// collapses to the Gaussian-rational point and the invariant takes its exact
    /// ℚ\[i\] evaluation path.
    fn from(z: GaussianInt) -> ComplexAlgebraic {
        let (re, im) = z.coords();
        ComplexAlgebraic::from_gaussian(RBig::from(re.clone()), RBig::from(im.clone()))
    }
}

impl From<EisensteinInt> for ComplexAlgebraic {
    /// The exact embedding of ℤ\[ω\] — `a + b·ω = (a − b/2) + i·b√3/2` has an exact
    /// rational real part but an irrational imaginary one (`b ≠ 0`), so the rectangle
    /// is the vertical segment `re = (2a − b)/2` over the isqrt-seeded `√3` bracket on
    /// `b·√3/2`; the conjugate sits at negative imaginary part, strictly outside. For
    /// `b = 0` the value is rational and the segment collapses to the point.
    fn from(z: EisensteinInt) -> ComplexAlgebraic {
        let (a, b) = z.coords();
        if b.is_zero() {
            return ComplexAlgebraic::from_gaussian(RBig::from(a.clone()), RBig::ZERO);
        }
        // minpoly x² − (2a − b)·x + (a² − ab + b²); irreducible (disc = −3b² < 0).
        let poly = ComplexAlgebraic::canonical_poly(IntPoly::from_vec(vec![
            a * a - a * b + b * b,
            b - 2 * a,
            IBig::ONE,
        ]));
        // re = (2a − b)/2 exactly; im = b·√3/2 with √3 ∈ [1, 2) seeded.
        let re = RBig::from_parts(2i8 * a - b, UBig::from(2u8));
        let b_over_2 = RBig::from_parts(b.clone(), UBig::from(2u8));
        let (im_lo, im_hi) = if b.sign() == Sign::Negative {
            (&b_over_2 * RBig::from(2u8), b_over_2) // b < 0: b·[1, 2) maps decreasingly
        } else {
            (b_over_2.clone(), b_over_2 * RBig::from(2u8))
        };
        ComplexAlgebraic::from_parts(poly, re.clone(), re, im_lo, im_hi)
    }
}

impl From<ComplexQuadraticSurd> for ComplexAlgebraic {
    /// The exact embedding of every complex quadratic field — Stage R, the
    /// generalization of the ℤ\[ω\] shape: `(p + q√d)/r` with `d ≤ −1` squarefree has an
    /// exact rational real part and the isolating rectangle is the **vertical segment**
    /// `re = p/r` over the isqrt-seeded `|d|` bracket on `q·√|d|/r` — the conjugate
    /// sits at the negated imaginary part, strictly outside (the bracket is one-signed
    /// away from zero: `⌊√|d|⌋ ≥ 1`). Rational surds (`q = 0`) take the rational fast
    /// path.
    fn from(s: ComplexQuadraticSurd) -> ComplexAlgebraic {
        let (p, q, d, r) = s.to_parts();
        if q.is_zero() {
            return ComplexAlgebraic::from_gaussian(
                RBig::from_parts(p.clone(), r.clone().unsigned_abs()),
                RBig::ZERO,
            );
        }
        debug_assert!(
            *d < IBig::ZERO,
            "the canonical irrational complex surd has squarefree d ≤ −1"
        );
        // r²·x² − 2·p·r·x + (p² − q²·d), then the primitive positive-lc funnel.
        let poly = ComplexAlgebraic::canonical_poly(IntPoly::from_vec(vec![
            p * p - d * (q * q),
            -2 * p * r,
            r * r,
        ]));
        // re = p/r exactly; im = q·√|d|/r with √|d| ∈ [s, s+1) seeded (s ≥ 1 since
        // |d| ≥ 1). For d = −1 (the Gaussian rationals' slice — the only squarefree
        // negative with |d| a perfect square) the root is exact and the segment
        // collapses to its point: a root on a box *boundary* breaks isolation, and the
        // point rectangle is the from_gaussian shape.
        let re = RBig::from_parts(p.clone(), r.clone().unsigned_abs());
        let mag = d.clone().unsigned_abs();
        let root_floor = IBig::from(mag.clone().sqrt());
        let t_lo = q * &root_floor;
        let (im_lo, im_hi) = if &root_floor * &root_floor == IBig::from(mag) {
            (t_lo.clone(), t_lo) // d = −1: q·√1/r is rational — the exact point
        } else if q.sign() == Sign::Negative {
            (q * &(root_floor + IBig::ONE), t_lo) // q < 0: the bracket maps decreasingly
        } else {
            (t_lo, q * &(root_floor + IBig::ONE))
        };
        let den = r.clone().unsigned_abs();
        ComplexAlgebraic::from_parts(
            poly,
            re.clone(),
            re,
            RBig::from_parts(im_lo, den.clone()),
            RBig::from_parts(im_hi, den),
        )
    }
}

impl ComplexAlgebraic {
    /// The value as a [`GaussianInt`], exactly — `Some` precisely when the value is an
    /// element of ℤ\[i\].
    ///
    /// Recognition by trace/norm arithmetic: the minimal polynomial `A·x² + B·x + C`
    /// of `α + β·i` has `S = 4AC − B² = (2Aβ)²`, so membership in ℚ(i) is a perfect
    /// square test on `S`, membership in ℤ\[i\] adds the integrality of `α = −B/2A` and
    /// `β = √S/2A`, and the sign of `β` is the sign of the imaginary part. Rational
    /// values pass through their integrality alone.
    pub fn to_gaussian(&self) -> Option<GaussianInt> {
        if self.degree() == 1 {
            let re = self.re().to_rational()?;
            return re
                .is_int()
                .then(|| GaussianInt::from(re.numerator().clone()));
        }
        let (alpha, beta) = self.quadratic_i_coords()?;
        if !alpha.is_int() || !beta.is_int() {
            return None; // in ℚ(i) but not ℤ[i] (e.g. i/2)
        }
        let mut b = beta.numerator().clone();
        if self.im().sign() == Sign::Negative {
            b = -b;
        }
        Some(GaussianInt::from_coords(alpha.numerator().clone(), b))
    }

    /// The value as an [`EisensteinInt`], exactly — `Some` precisely when the value is
    /// an element of ℤ\[ω\].
    ///
    /// The same arithmetic in the hexagonal lattice's shape: for `a + b·ω` the
    /// minimal polynomial `A·x² + B·x + C` has `S = 4AC − B² = 3·(Ab)²`, so membership
    /// in ℚ(ω) is "`S/3` is a perfect square", membership in ℤ\[ω\] adds the integrality
    /// of `b = ±√(S/3)/A` and `a = (−B/A + b)/2`.
    pub fn to_eisenstein(&self) -> Option<EisensteinInt> {
        if self.degree() == 1 {
            let re = self.re().to_rational()?;
            return re
                .is_int()
                .then(|| EisensteinInt::from(re.numerator().clone()));
        }
        let (t, s, a) = self.quadratic_trace_norm()?;
        if s < IBig::ZERO {
            return None; // a real quadratic lives in no imaginary lattice
        }
        // b² = S/(3A²): S/3 must be a perfect square, then b = ±√(S/3)/A ∈ ℤ.
        if (&s % IBig::from(3u8)) != IBig::ZERO {
            return None;
        }
        let s_third = &s / IBig::from(3u8);
        let m = s_third.clone().unsigned_abs().sqrt();
        if &m * &m != s_third.unsigned_abs() {
            return None;
        }
        let b_rat = RBig::from_parts(IBig::from(m), UBig::ONE) / RBig::from(a);
        if !b_rat.is_int() {
            return None; // in ℚ(ω), not ℤ[ω] (e.g. ω/2)
        }
        let mut b = b_rat.numerator().clone();
        if self.im().sign() == Sign::Negative {
            b = -b;
        }
        // a = (t + b)/2 must be a (rational) integer.
        let sum = t + RBig::from_parts(b.clone(), UBig::ONE);
        let a_rat = &sum / RBig::from(2u8);
        if !a_rat.is_int() {
            return None;
        }
        Some(EisensteinInt::from_coords(a_rat.numerator().clone(), b))
    }

    /// The degree-2 trace/norm raw material from the minimal polynomial
    /// `A·x² + B·x + C`: `(t, S, A)` with `t = −B/A` (the trace, a rational), `S = 4AC − B²`
    /// and the positive `A` — `None` outside degree 2. `S > 0` marks a non-real value
    /// (the two roots are conjugates); `S ≤ 0` belongs to a real quadratic and to no
    /// imaginary lattice.
    fn quadratic_trace_norm(&self) -> Option<(RBig, IBig, IBig)> {
        if self.degree() != 2 {
            return None;
        }
        let coeffs: Vec<IBig> = self
            .minimal_polynomial()
            .iter()
            .cloned()
            .collect::<Vec<_>>();
        let (c, b, a) = (coeffs[0].clone(), coeffs[1].clone(), coeffs[2].clone());
        debug_assert!(a > IBig::ZERO, "the canonical minpoly has positive lc");
        let s = (&a * &c) * 4i8 - &b * &b;
        let t = RBig::from_parts(-b, a.clone().unsigned_abs());
        Some((t, s, a))
    }

    /// The value as a [`ComplexQuadraticSurd`], exactly — `Some` for every **non-real**
    /// degree ≤ 2 element and for every rational; a real irrational belongs to
    /// [`RealAlgebraic::to_surd`](RealAlgebraic::to_surd) instead (the two
    /// out-conversions partition the degree-2 world by the sign of `S = 4AC − B²`).
    ///
    /// The recognition: with `S = 4AC − B² > 0` and `m` its squarefree kernel, the
    /// roots of `Ax² + Bx + C` are `−B/(2A) ± √S/(2A)·i = −B/(2A) ± (s/(2A))·√−m` with
    /// `S = s²·m` — the quadruple `(−B, ±s, −S, 2A)` handed to
    /// [`ComplexQuadraticSurd::new`], whose squarefree reduction folds `s` into the
    /// surd coefficient and lands exactly on the canonical form (nothing is guessed:
    /// `S/m` is a perfect square by construction of `m`). The conjugate branch is
    /// selected by the sign of the imaginary part.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_algebraic::ComplexAlgebraic;
    /// use dashu_quadratic::ComplexQuadraticSurd;
    ///
    /// // i is the √−1 slice.
    /// assert_eq!(
    ///     ComplexAlgebraic::i().to_quadratic_surd(),
    ///     Some(ComplexQuadraticSurd::sqrt_part(-1))
    /// );
    /// // ω = (−1 + √−3)/2, recognized through its embedding (minpoly x² + x + 1).
    /// let omega = ComplexAlgebraic::from(ComplexQuadraticSurd::new(-1, 1, -3, 2));
    /// assert_eq!(
    ///     omega.to_quadratic_surd(),
    ///     Some(ComplexQuadraticSurd::new(-1, 1, -3, 2))
    /// );
    /// ```
    pub fn to_quadratic_surd(&self) -> Option<ComplexQuadraticSurd> {
        match self.degree() {
            1 => {
                let (re, im) = self.to_gaussian_rational()?;
                debug_assert!(im.is_zero(), "a degree-1 complex algebraic is real");
                Some(ComplexQuadraticSurd::from(re))
            }
            2 => {
                let (_t, s, a) = self.quadratic_trace_norm()?;
                if s < IBig::ZERO {
                    return None; // a real quadratic: RealAlgebraic::to_surd's side
                }
                debug_assert!(s > IBig::ZERO, "an irreducible quadratic has S ≠ 0");
                // The roots are −B/(2A) ± √S/(2A)·i — the quadruple (−B, ±1, −S, 2A)
                // lands canonical through new's squarefree reduction.
                let coeffs: Vec<IBig> = self
                    .minimal_polynomial()
                    .iter()
                    .cloned()
                    .collect::<Vec<_>>();
                let neg_b = -coeffs[1].clone();
                let two_a = &a * 2i8;
                let sign = if self.im().sign() == Sign::Negative {
                    -1i8
                } else {
                    1i8
                };
                Some(ComplexQuadraticSurd::new(
                    neg_b,
                    IBig::from(sign),
                    -s,
                    two_a,
                ))
            }
            _ => None,
        }
    }

    /// The rational coordinates `(α, β)` of the value in ℚ(i) — or `None` when the
    /// value is not in ℚ(i) (a real quadratic, a foreign imaginary field, or degree
    /// ≥ 3).
    fn quadratic_i_coords(&self) -> Option<(RBig, RBig)> {
        let (t, s, a) = self.quadratic_trace_norm()?;
        if s < IBig::ZERO {
            return None; // a real quadratic: ℚ(i) ∩ ℝ = ℚ, and degree 2 ≠ 1
        }
        // S = (2Aβ)² must hold with the square root rational — S a perfect square.
        let m = s.clone().unsigned_abs().sqrt();
        if &m * &m != s.unsigned_abs() {
            return None;
        }
        let alpha = &t / RBig::from(2u8);
        let beta = RBig::from_parts(IBig::from(m), UBig::ONE) / (RBig::from(a) * RBig::from(2u8));
        Some((alpha, beta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_quadratic::pell_fundamental;

    /// The deterministic stream of the sibling crates (LCG), no `rand` dependency.
    struct Seeded(u64);

    impl Seeded {
        fn next(&mut self, bound: i64) -> i64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as i64) % bound
        }
    }

    fn surd(p: i64, q: i64, d: i64, r: i64) -> QuadraticSurd {
        QuadraticSurd::new(p, q, d, r)
    }

    fn sqrt2_general_engine() -> RealAlgebraic {
        let f: IntPoly = [IBig::from(-2), IBig::ZERO, IBig::ONE]
            .into_iter()
            .collect();
        RealAlgebraic::root_of(&f, 1).unwrap()
    }

    #[test]
    fn surd_in_and_out_round_trip() {
        let vectors = [
            surd(0, 1, 2, 1),  // √2
            surd(1, 1, 5, 2),  // φ
            surd(1, 1, 3, 2),  // (1+√3)/2
            surd(3, 2, 2, 1),  // 3 + 2√2
            surd(1, -1, 5, 2), // (1−√5)/2 < 0
            surd(-2, 3, 7, 5), // (−2 + 3√7)/5
            surd(1, -2, 6, 3), // exercises new's squarefree reduction first
            surd(7, 0, 1, 4),  // rational 7/4
            surd(-3, 0, 1, 1), // integer
        ];
        for s in &vectors {
            let a = RealAlgebraic::from(s.clone());
            assert_eq!(
                a.to_surd().as_ref(),
                Some(s),
                "round trip failed for {s} (→ {a:?})"
            );
            assert_eq!(a.degree(), if s.is_rational() { 1 } else { 2 });
        }

        // Agreement with the general engine on the canonical vector — same value, same
        // minimal polynomial.
        let ours = RealAlgebraic::from(QuadraticSurd::sqrt_part(2));
        let theirs = sqrt2_general_engine();
        assert_eq!(ours, theirs);
        assert_eq!(ours.minimal_polynomial(), theirs.minimal_polynomial());

        // Seeded battery, both fields and signs.
        let mut rng = Seeded(0x5EED);
        for _ in 0..100 {
            let s = surd(
                rng.next(40) - 20,
                rng.next(20) - 10,
                if rng.next(2) == 0 { 2 } else { 5 },
                1 + rng.next(6),
            );
            assert_eq!(RealAlgebraic::from(s.clone()).to_surd().as_ref(), Some(&s));
        }
    }

    #[test]
    fn to_surd_rejects_higher_degree() {
        // ∛2 is cubic: not a surd.
        let f: IntPoly = [IBig::from(-2), IBig::ZERO, IBig::ZERO, IBig::ONE]
            .into_iter()
            .collect();
        assert_eq!(RealAlgebraic::root_of(&f, 0).unwrap().to_surd(), None);
        // The quartic √(1+√2) too.
        let g: IntPoly = [
            IBig::from(-1),
            IBig::ZERO,
            IBig::from(-2),
            IBig::ZERO,
            IBig::ONE,
        ]
        .into_iter()
        .collect();
        let quartic = RealAlgebraic::root_of(&g, 1).unwrap();
        assert_eq!(quartic.degree(), 4);
        assert_eq!(quartic.to_surd(), None);
        // But a degree-2 root of a *reducible* polynomial still comes out: a root of
        // x⁴ − 5x² + 6 = (x²−2)(x²−3) is √2.
        let h: IntPoly = [
            IBig::from(6),
            IBig::ZERO,
            IBig::from(-5),
            IBig::ZERO,
            IBig::ONE,
        ]
        .into_iter()
        .collect();
        let x = RealAlgebraic::root_of(&h, 2).unwrap(); // k = 2: −√3, −√2, +√2, +√3
        assert_eq!(x.to_surd(), Some(QuadraticSurd::sqrt_part(2)));
    }

    #[test]
    fn order_agrees_with_the_surd_engine() {
        // Exact order agreement on seeded pairs (cross-field included — both engines
        // are total).
        let mut rng = Seeded(0x0DDE);
        for _ in 0..100 {
            let a = surd(rng.next(30) - 15, rng.next(12) - 6, 2, 1 + rng.next(5));
            let b = surd(
                rng.next(30) - 15,
                rng.next(12) - 6,
                if rng.next(2) == 0 { 2 } else { 3 },
                1 + rng.next(5),
            );
            let (aa, bb) = (
                RealAlgebraic::from(a.clone()),
                RealAlgebraic::from(b.clone()),
            );
            assert_eq!(aa.cmp(&bb), a.cmp(&b));
        }
    }

    #[test]
    fn gaussian_round_trips() {
        let vectors = [
            GaussianInt::new(3, 4),
            GaussianInt::new(-5, 2),
            GaussianInt::new(0, -7),
            GaussianInt::new(11, 0),
            GaussianInt::I,
            GaussianInt::ZERO,
        ];
        for z in &vectors {
            let c = ComplexAlgebraic::from(z.clone());
            assert_eq!(c.to_gaussian().as_ref(), Some(z), "failed for {z}");
        }
        // The unit i is exactly the crate's i().
        assert_eq!(
            ComplexAlgebraic::from(GaussianInt::I),
            ComplexAlgebraic::i()
        );
        // Non-members: i/2 (in ℚ(i), not ℤ[i]) and a rational non-integer.
        let f: IntPoly = [IBig::ONE, IBig::ZERO, IBig::from(4)].into_iter().collect();
        let i_half = ComplexAlgebraic::root_of(&f, 1).unwrap();
        assert_eq!(i_half.degree(), 2);
        assert_eq!(i_half.to_gaussian(), None);
        assert_eq!(
            ComplexAlgebraic::from(RBig::from(1) / RBig::from(2)).to_gaussian(),
            None
        );
        // A seeded battery.
        let mut rng = Seeded(0x6A55);
        for _ in 0..50 {
            let z = GaussianInt::new(rng.next(24) - 12, rng.next(24) - 12);
            assert_eq!(
                ComplexAlgebraic::from(z.clone()).to_gaussian().as_ref(),
                Some(&z)
            );
        }
    }

    #[test]
    fn eisenstein_round_trips() {
        let vectors = [
            EisensteinInt::new(3, 1),  // 3 + ω
            EisensteinInt::new(2, -1), // 2 − ω
            EisensteinInt::new(-4, 7),
            EisensteinInt::new(0, 5),
            EisensteinInt::new(9, 0),
            EisensteinInt::OMEGA,
        ];
        for z in &vectors {
            let c = ComplexAlgebraic::from(z.clone());
            assert_eq!(c.to_eisenstein().as_ref(), Some(z), "failed for {z}");
        }
        // Cross-family: a non-real Gaussian integer is not Eisenstein, and vice versa.
        assert_eq!(
            ComplexAlgebraic::from(GaussianInt::new(3, 4)).to_eisenstein(),
            None
        );
        assert_eq!(
            ComplexAlgebraic::from(EisensteinInt::new(3, 1)).to_gaussian(),
            None
        );
        // Rational integers live in both.
        let n = ComplexAlgebraic::from(GaussianInt::new(7, 0));
        assert_eq!(n.to_gaussian(), Some(GaussianInt::new(7, 0)));
        assert_eq!(n.to_eisenstein(), Some(EisensteinInt::new(7, 0)));
        // Non-member: ω/2 (in ℚ(ω), not ℤ[ω]) — minpoly 4x² + 2x + 1.
        let f: IntPoly = [IBig::ONE, IBig::from(2), IBig::from(4)]
            .into_iter()
            .collect();
        let om_half = ComplexAlgebraic::root_of(&f, 1).unwrap();
        assert_eq!(om_half.degree(), 2);
        assert_eq!(om_half.to_eisenstein(), None);
        // A seeded battery.
        let mut rng = Seeded(0xE15E);
        for _ in 0..50 {
            let z = EisensteinInt::new(rng.next(24) - 12, rng.next(24) - 12);
            assert_eq!(
                ComplexAlgebraic::from(z.clone()).to_eisenstein().as_ref(),
                Some(&z)
            );
        }
    }

    #[test]
    fn complex_surd_round_trips_stage_r() {
        use dashu_quadratic::ComplexQuadraticSurd;
        fn cs(p: i64, q: i64, d: i64, r: i64) -> ComplexQuadraticSurd {
            ComplexQuadraticSurd::new(p, q, d, r)
        }
        let vectors = [
            cs(0, 1, -1, 1),  // i
            cs(3, 4, -1, 1),  // 3 + 4i
            cs(-1, 1, -3, 2), // ω
            cs(1, 1, -7, 2),  // τ₇
            cs(1, 1, -11, 2), // τ₁₁
            cs(0, 2, -2, 1),  // 2√−2
            cs(5, -3, -6, 4), // (5 − 3√−6)/4 — negative q, non-squarefree input
            cs(0, 1, -12, 1), // √−12 → 2√−3 by construction first
            cs(7, 0, 1, 4),   // rational 7/4
            cs(-3, 0, 1, 1),  // integer
        ];
        for s in &vectors {
            let c = ComplexAlgebraic::from(s.clone());
            assert_eq!(
                c.to_quadratic_surd().as_ref(),
                Some(s),
                "round trip failed for {s}"
            );
            assert_eq!(c.degree(), if s.is_rational() { 1 } else { 2 });
        }
        // The embedding is a homomorphism: (1+i)⁴ = −4 and ω² + ω + 1 = 0.
        let one_i = ComplexAlgebraic::from(cs(1, 1, -1, 1));
        let four = &one_i * &one_i;
        let sixteen = &four * &four;
        assert_eq!(sixteen, ComplexAlgebraic::from(-4));
        let omega = ComplexAlgebraic::from(cs(-1, 1, -3, 2));
        assert_eq!(
            &omega * &omega + &omega + ComplexAlgebraic::from(1),
            ComplexAlgebraic::zero()
        );
        // Seeded battery across fields and signs.
        let mut rng = Seeded(0x57D2);
        for _ in 0..80 {
            let s = ComplexQuadraticSurd::new(
                rng.next(40) - 20,
                rng.next(20) - 10,
                -1 - rng.next(11), // d ∈ [−11, −1], squarefree after reduction
                1 + rng.next(6),
            );
            assert_eq!(
                ComplexAlgebraic::from(s.clone())
                    .to_quadratic_surd()
                    .as_ref(),
                Some(&s)
            );
        }
    }

    #[test]
    fn the_out_conversions_partition_by_s() {
        use dashu_quadratic::ComplexQuadraticSurd;
        // A real quadratic inside ComplexAlgebraic: S < 0 — to_quadratic_surd declines,
        // the real side (Stage Q) owns it.
        let sqrt2 = ComplexAlgebraic::from(RealAlgebraic::from(QuadraticSurd::sqrt_part(2)));
        assert_eq!(sqrt2.to_quadratic_surd(), None);
        assert_eq!(
            sqrt2.re().to_surd().as_ref(),
            Some(&QuadraticSurd::sqrt_part(2))
        );
        // Degree 4 declines on both sides: the primitive 8th root (1+i)/√2 has the
        // genuinely quartic minpoly x⁴ + 1.
        let f: IntPoly = [IBig::ONE, IBig::ZERO, IBig::ZERO, IBig::ZERO, IBig::ONE]
            .into_iter()
            .collect();
        let zeta8 = ComplexAlgebraic::root_of(&f, 1).unwrap();
        assert_eq!(zeta8.degree(), 4);
        assert_eq!(zeta8.to_quadratic_surd(), None);
        assert_eq!(zeta8.to_gaussian(), None);
        assert_eq!(zeta8.to_eisenstein(), None);
        // The Stage Q recognizers agree with the field-level one on ring members.
        let mut rng = Seeded(0x9A7);
        for _ in 0..40 {
            let g = GaussianInt::new(rng.next(20) - 10, rng.next(20) - 10);
            let c = ComplexAlgebraic::from(g.clone());
            assert_eq!(c.to_quadratic_surd(), Some(ComplexQuadraticSurd::from(g)));
            let e = EisensteinInt::new(rng.next(20) - 10, rng.next(20) - 10);
            let c = ComplexAlgebraic::from(e.clone());
            assert_eq!(c.to_quadratic_surd(), Some(ComplexQuadraticSurd::from(e)));
        }
        // ℚ(i) but not ℤ[i]: the field recognizer still answers.
        let f: IntPoly = [IBig::ONE, IBig::ZERO, IBig::from(4)].into_iter().collect();
        let i_half = ComplexAlgebraic::root_of(&f, 1).unwrap();
        assert_eq!(
            i_half.to_quadratic_surd(),
            Some(ComplexQuadraticSurd::new(0, 1, -1, 2)) // i/2
        );
        assert_eq!(i_half.to_gaussian(), None);
    }

    #[test]
    fn arithmetic_flows_through_the_conversion() {
        // The embedding is a homomorphism on the nose: (1+√2)(1−√2) = −1.
        let a = RealAlgebraic::from(surd(1, 1, 2, 1));
        let b = RealAlgebraic::from(surd(1, -1, 2, 1));
        assert_eq!(&a * &b, RealAlgebraic::from(-1));
        // The Pell corollary survives: x² − 61·y² = 1 in RealAlgebraic arithmetic.
        let (x, y) = pell_fundamental(61.into()).unwrap();
        let (xr, yr) = (RealAlgebraic::from(x), RealAlgebraic::from(y));
        let sqrt61 = RealAlgebraic::from(QuadraticSurd::sqrt_part(61));
        let one = RealAlgebraic::from(1);
        assert_eq!(&xr * &xr - (&sqrt61 * &yr) * (&sqrt61 * &yr), one);
        // Complex: (1+i)² = 2i and (3+ω)(2−ω) = 7 flow through.
        let z = ComplexAlgebraic::from(GaussianInt::new(1, 1));
        assert_eq!(&z * &z, ComplexAlgebraic::from(GaussianInt::new(0, 2)));
        // ω² = ω̄ — the multiplication engine's bounding-box degeneracy regression
        // (the product target's corner 0−i maps onto the imaginary axis under x² + x + 1;
        // identified_box now defers to refinement instead of panicking).
        let w = ComplexAlgebraic::from(EisensteinInt::OMEGA);
        assert_eq!(&w * &w, ComplexAlgebraic::from(EisensteinInt::OMEGA2));
        let (u, v) = (
            ComplexAlgebraic::from(EisensteinInt::new(3, 1)),
            ComplexAlgebraic::from(EisensteinInt::new(2, -1)),
        );
        assert_eq!(&u * &v, ComplexAlgebraic::from(7));
    }
}
