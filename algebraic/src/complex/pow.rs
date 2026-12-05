//! Powering and principal roots: `powi` through the engine, `nth_root`/`sqrt` by
//! validated numeric hint + exact certificate, `pow_ratio`.
//!
//! The principal `q`-th root of `z` is the unique `w` with `w^q = z` and argument in
//! the sector `{0 ≤ arg < 2π/q}` (the `[0, 2π)` argument convention — the branch
//! `dashu-ball`'s `(−8)^{1/3} = 1 + i√3` also selects). A positive-real base's
//! principal root is the positive real one (the real crate's).
//!
//! Branch selection follows the hint-then-certify discipline: factor the squarefree
//! candidate `P(x^q)` once,
//! compute a **validated numeric hint** of the target branch at doubling precision,
//! and certify the hinted root exactly — the other `d·q − 1` branches are never
//! isolated. Here the hint is `CBall::nth_root` of the base's own ball (the
//! `exp(log z/q)` branch, argument on `(−π, π]`), rotated by a validated `e^{2πi/q}`
//! ball when the base's imaginary part is negative — exactly the disagreement of the
//! two conventions; and the certificate is the winding count: exactly one
//! irreducible factor with exactly one root in the hinted rational rectangle. The
//! hint box provably contains the principal root at every round (validated balls
//! enclose set images), so only ambiguity — neighboring branches sharing the box, or
//! a degenerate corner — forces a retry at higher precision, and branch separations
//! are positive algebraic distances: the loop terminates.

use dashu_ball::{Ball, CBall};
use dashu_base::{Abs, Sign, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_poly::{IntPoly, factor_over_z};
use dashu_ratio::RBig;

use super::cmp::refine_any;
use super::construct::{Rect, count};
use super::number::ComplexAlgebraic;
use super::winding::{Winding, qmul};
use crate::refine::ball_to_interval;

impl ComplexAlgebraic {
    /// The `n`-th power: `powi(0)` is one (also on the zero base); a negative `n`
    /// reciprocates.
    ///
    /// Gaussian-rational bases power exactly in ℚ\[i\]; irrational bases run binary
    /// powering through the general engine — each step's identification lands back on
    /// the true minimal polynomial, so intermediate degrees stay honest.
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
        if let Some((a, b)) = self.to_gaussian_rational() {
            // A Gaussian-rational base: exact binary powering in ℚ[i].
            let mut acc: (RBig, RBig) = (RBig::ONE, RBig::ZERO);
            let mut base: (RBig, RBig) = (a, b);
            while n > 0 {
                if n & 1 == 1 {
                    acc = qmul(&acc, &base);
                }
                n >>= 1;
                if n > 0 {
                    base = qmul(&base, &base);
                }
            }
            return Self::from_gaussian(acc.0, acc.1);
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

    /// The **principal** `q`-th root — always `Some` in ℂ for `q ≥ 1` (there is no
    /// even-root-of-negative case): the unique `w` with `w^q = self` and argument in
    /// `{0 ≤ arg < 2π/q}`. A positive-real base keeps its positive real root; `0`
    /// roots to `0`.
    ///
    /// Selection runs in two exact phases. First, **elimination**: among the roots of
    /// the candidate `P(x^q)` (squarefree — irreducible `P` with `P(0) ≠ 0`), the
    /// branches of *self* are exactly those whose ball-powered `q`-th power keeps
    /// meeting the base's ball — conjugates sit a positive distance away, so at
    /// doubling precision exactly `q` survivors remain. Then the **sector** picks
    /// the principal branch — and among self's branches boundary-sitting is
    /// impossible (a branch on either boundary ray would power self onto the positive
    /// real axis), so strict half-plane tests terminate.
    ///
    /// # Panics
    ///
    /// Panics on `q == 0`.
    pub fn nth_root(&self, q: u64) -> Option<Self> {
        assert!(q != 0, "nth_root: the 0th root is undefined");
        if q == 1 {
            return Some(self.clone());
        }
        if self.is_zero() {
            return Some(Self::zero());
        }
        // Positive-real bases: the principal root is the positive real one.
        if let Some(v) = self.to_real() {
            if v.sign() == Sign::Positive {
                return v.nth_root(q).map(Self::from);
            }
        }

        // The candidate P(x^q) — every branch of every conjugate, squarefree (an
        // irreducible P with P(0) ≠ 0 makes the x^q = α preimages simple), factored
        // once.
        let candidate = Self::canonical_poly(self.poly.compose(&IntPoly::monomial(q as usize)));
        let radical = {
            let g = candidate.gcd(&candidate.derivative());
            candidate.pseudo_div(&g).into_primitive_part()
        };
        let (_, factors) = factor_over_z(&radical);

        // Certify the *hinted* branch at doubling precision (the hint-then-certify
        // discipline): the validated numeric principal root of
        // the base's ball localizes the target among the candidate's roots, and one
        // small-box winding certificate per factor identifies the owner — the other
        // d·q − 1 branches are never isolated at all. The hint box provably
        // contains the principal root at every round, so only ambiguity
        // (neighboring branches sharing the box, or a degenerate certificate)
        // forces a retry, and branch separations are positive algebraic distances.
        let mut prec = 64usize;
        // The corner-quantization cursor: certificates pay for every bit of corner
        // precision (degree-n edge chains grow ~n·k bits on k-bit dyadic corners),
        // so the hinted box is quantized coarsely first and tightened on retry.
        let mut bits = 24usize;
        let mut rounds = 0usize;
        loop {
            rounds += 1;
            assert!(
                rounds <= 64,
                "the numeric hint never localized the principal branch"
            );
            let Some(rect) = self.principal_root_hint(q, prec, bits) else {
                prec *= 2;
                continue;
            };
            let mut owner: Option<&IntPoly> = None;
            let mut ambiguous = false;
            for (g, _) in &factors {
                if g.degree().is_none_or(|d| d == 0) {
                    continue;
                }
                match count(g, &rect) {
                    Winding::Count(1) => {
                        if owner.is_some() {
                            ambiguous = true; // two roots of the radical in the box
                            break;
                        }
                        owner = Some(g);
                    }
                    Winding::Count(0) => {}
                    Winding::Count(_) | Winding::Degenerate => {
                        ambiguous = true;
                        break;
                    }
                }
            }
            if let Some(g) = owner {
                if !ambiguous {
                    return Some(Self::from_parts(
                        Self::canonical_poly(g.clone()),
                        rect.re_lo,
                        rect.re_hi,
                        rect.im_lo,
                        rect.im_hi,
                    ));
                }
            }
            prec *= 2;
            bits = (bits * 2).min(prec);
        }
    }

    /// A rational-cornered rectangle around a validated enclosure of the principal
    /// `q`-th root, at `prec` working bits — the numeric hint the certificate loop
    /// localizes (the crate's `[0, 2π)` principal convention versus `CBall`'s
    /// `exp(log z / q)` branch with argument on `(−π, π]`: the two agree unless the
    /// base's imaginary part is negative, where the target branch sits one
    /// `e^{2πi/q}` rotation further counterclockwise — supplied by a validated
    /// `exp(2πi/q)` ball, so the hint stays tight at every precision).
    fn principal_root_hint(&self, q: u64, prec: usize, bits: usize) -> Option<Rect> {
        let base = self.to_cball(prec);
        let mut w = base.nth_root(q as usize, prec);
        if !w.is_finite() {
            return None;
        }
        if self.im_is_negative() {
            // ω = e^{2πi/q} as a validated ball: exp of the pure imaginary 2π/q.
            let theta = dashu_ball::pi(prec)
                .mul_int(&IBig::from(2u8), prec)
                .div_int(&IBig::from(q), prec);
            let omega = CBall::from_parts(Ball::ZERO, theta).exp(prec);
            w = w.mul(&omega, prec);
            if !w.is_finite() {
                return None;
            }
        }
        // The bounding rectangle of the hint ball, with corners quantized outward
        // at `bits` relative bits (one padding step beyond the interval, then
        // floored/ceiled to the dyadic-ish grid of that scale): containment is
        // preserved by construction, isolation needs only that the slack stay
        // below the branch separations — and retries tighten `bits`.
        let (re_lo, re_hi) = ball_to_interval(w.re())?;
        let (im_lo, im_hi) = ball_to_interval(w.im())?;
        // A power-of-two quantum: rounding the scale up to 2^e first keeps every
        // corner on a dyadic grid — a `scale/2^bits` quantum with scale itself a
        // wide dyadic rational bakes that denominator into every corner and the
        // edge chains pay for it degree-fold (measured 18× on a degree-12 box).
        let scale = [&re_lo, &re_hi, &im_lo, &im_hi]
            .into_iter()
            .map(|x| x.clone().abs())
            .max()
            .unwrap_or(RBig::ONE)
            .max(RBig::ONE);
        let e = crate::refine::pow2_exp_at_least(
            &scale.numerator().unsigned_abs(),
            scale.denominator(),
        );
        let exp = e - bits.min(1024) as isize;
        let step = if exp >= 0 {
            RBig::from(UBig::ONE << exp as usize)
        } else {
            RBig::ONE / RBig::from(UBig::ONE << -exp as usize)
        };
        let out_lo = |x: &RBig| -> RBig {
            let t = (x - &step) / &step;
            RBig::from(crate::refine::floor_rational(&t)) * &step
        };
        let out_hi = |x: &RBig| -> RBig {
            let t = (x + &step) / &step;
            RBig::from(-crate::refine::floor_rational(&(-t))) * &step
        };
        Some(Rect {
            re_lo: out_lo(&re_lo),
            re_hi: out_hi(&re_hi),
            im_lo: out_lo(&im_lo),
            im_hi: out_hi(&im_hi),
        })
    }

    /// The exact decision `Im(self) < 0` (collapsed sides decide immediately;
    /// otherwise refine until the im-span leaves the real axis — the value is
    /// either real, handled by the caller, or a positive distance away).
    fn im_is_negative(&self) -> bool {
        if self.im_lo == self.im_hi {
            return self.im_hi < RBig::ZERO;
        }
        let mut rect = self.rect();
        while rect.im_lo <= RBig::ZERO && RBig::ZERO <= rect.im_hi {
            rect = refine_any(&self.poly, &rect);
        }
        rect.im_hi < RBig::ZERO
    }

    /// The principal square root (see [`nth_root`](Self::nth_root)).
    pub fn sqrt(&self) -> Option<Self> {
        self.nth_root(2)
    }

    /// The principal-branch rational power `self^(p/q)` = `(self^(1/q))^p`.
    ///
    /// Total over ℂ: every complex value has a principal `q`-th root, which is why this
    /// returns `Self` where the real twin [`RealAlgebraic::pow_ratio`](crate::RealAlgebraic::pow_ratio)
    /// is `Option`-shaped (an even root of a negative value does not exist there).
    /// `p = 0` gives one; a negative `q` is normalized by flipping `p`.
    ///
    /// # Panics
    ///
    /// Panics on `q == 0` (the zeroth root), on a negative exponent of the zero
    /// base, and on exponents whose magnitude exceeds `i64` (practically
    /// unreachable — the value would be astronomically expensive anyway).
    pub fn pow_ratio(&self, p: &IBig, q: &IBig) -> Self {
        assert!(!q.is_zero(), "pow_ratio: the exponent denominator is zero");
        let (p, q) = if q.sign() == Sign::Negative {
            (-p.clone(), -q.clone())
        } else {
            (p.clone(), q.clone())
        };
        if p.is_zero() {
            return Self::one();
        }
        let q: u64 = u64::try_from(q).expect("the exponent denominator fits u64");
        let e: i64 = i64::try_from(&p).expect("the exponent numerator fits i64");
        self.nth_root(q)
            .expect("every complex value has a principal q-th root")
            .powi(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::RealAlgebraic;
    use dashu_base::Abs;
    use dashu_macros::rbig;

    /// Ball powering by squaring (validated enclosure of `z^q`).
    fn power_cball(z: &CBall, q: u64, prec: usize) -> CBall {
        let mut result = CBall::ONE;
        let mut base = z.clone();
        let mut n = q;
        while n > 0 {
            if n & 1 == 1 {
                result = result.mul(&base, prec);
            }
            n >>= 1;
            if n > 0 {
                base = base.mul(&base, prec);
            }
        }
        result
    }

    /// The argument of a value, numerically (for convention checks only).
    fn arg_f64(v: &ComplexAlgebraic) -> f64 {
        let b = v.to_cball(128);
        let (re, im) = b.into_parts();
        let (x, y) = (re.to_f64().value(), im.to_f64().value());
        y.atan2(x)
    }

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    fn isqrt2() -> ComplexAlgebraic {
        ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap()
    }

    #[test]
    fn powi_classics() {
        // i^2 = −1, i^4 = 1: Gaussian powering in closed form.
        assert_eq!(
            ComplexAlgebraic::i().powi(2).to_gaussian_rational(),
            Some((r(-1), r(0)))
        );
        assert_eq!(
            ComplexAlgebraic::i().powi(4).to_gaussian_rational(),
            Some((r(1), r(0)))
        );
        assert_eq!(
            ComplexAlgebraic::i().powi(-1).to_gaussian_rational(),
            Some((r(0), r(-1)))
        );
        assert_eq!(
            ComplexAlgebraic::i().powi(0).to_gaussian_rational(),
            Some((r(1), r(0)))
        );
        // (1+i)^2 = 2i.
        assert_eq!(
            ComplexAlgebraic::from((r(1), r(1))).powi(2).to_gaussian_rational(),
            Some((r(0), r(2)))
        );
        // (i√2)^4 = 4 through the engine; (i√2)^2 = −2 (the rational collapse).
        let v = isqrt2();
        assert_eq!(v.powi(2).to_gaussian_rational(), Some((r(-2), r(0))));
        assert_eq!(v.powi(4).to_gaussian_rational(), Some((r(4), r(0))));
        assert_eq!(v.powi(-2).to_gaussian_rational(), Some((rbig!(-1 / 2), r(0))));
        // Degree honesty: (√2 + i)^2 has degree 4, its square's square collapses.
        let z = &ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap())
            + &ComplexAlgebraic::i();
        // ((√2+i)² = 1 + 2√2i and z⁴ = −7 + 4√2i live in the quadratic subfield
        // ℚ(√2·i) — degrees collapse to 2, not 4.)
        let z2 = z.powi(2);
        assert_eq!(z2.degree(), 2);
        assert_eq!(z2.minimal_polynomial(), ip(&[9, -2, 1])); // (x−1)² + 8
        let z4 = z.powi(4);
        assert_eq!(z4.degree(), 2);
        assert_eq!(z4.minimal_polynomial(), ip(&[81, 14, 1])); // (x+7)² + 32
        assert_eq!(&z2 * &z2, z4);
        // powi(0) on zero is one; zero to positive powers stays zero.
        assert_eq!(
            ComplexAlgebraic::zero().powi(0).to_gaussian_rational(),
            Some((r(1), r(0)))
        );
        assert!(ComplexAlgebraic::zero().powi(3).is_zero());
        std::panic::catch_unwind(|| ComplexAlgebraic::zero().powi(-1)).unwrap_err();
    }

    #[test]
    fn nth_root_principal_branches() {
        // Positive real: the real path. 4^(1/2) = 2, 8^(1/3) = 2.
        assert_eq!(
            ComplexAlgebraic::from(4).nth_root(2).unwrap().to_gaussian_rational(),
            Some((r(2), r(0)))
        );
        assert_eq!(
            ComplexAlgebraic::from(8).nth_root(3).unwrap().to_gaussian_rational(),
            Some((r(2), r(0)))
        );
        // The dashu-ball parity example: (−8)^(1/3) = 1 + i√3 — minpoly x² − 2x + 4.
        let w = ComplexAlgebraic::from(-8).nth_root(3).unwrap();
        assert_eq!(w.minimal_polynomial(), ip(&[4, -2, 1]));
        // (−i)^(1/2): arg(−i) = 3π/2 on [0, 2π) → the root e^{3iπ/4} = (−1+i)/√2.
        let s = ComplexAlgebraic::root_of(&ip(&[1, 0, 1]), 0)
            .unwrap()
            .sqrt()
            .unwrap(); // sqrt(−i)
        assert_eq!(
            &s * s.clone(),
            ComplexAlgebraic::root_of(&ip(&[1, 0, 1]), 0).unwrap()
        );
        // The root is in the upper half plane with negative real part (e^{3iπ/4}).
        let mut v = s.clone();
        v.refine(20);
        assert!(v.im_lo > r(0));
        assert!(v.re_hi < r(0));
        // Round trip: (w^(1/q))^q == w — exact powering where the engine cost stays
        // sane, validated ball-power agreement on the heavy high-degree branches
        // (the elimination phase has already done the exact branch work).
        for (val, q) in [
            (ComplexAlgebraic::i(), 2u64),
            (ComplexAlgebraic::i(), 3),
            (isqrt2(), 2),
            (ComplexAlgebraic::from(-4), 2),
        ] {
            let w = val.nth_root(q).unwrap();
            assert_eq!(w.powi(q as i64), val, "round trip failed for q = {q}");
        }
        for (val, q) in [
            (isqrt2(), 5u64),
            (
                &ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap())
                    + &ComplexAlgebraic::i(),
                3,
            ),
        ] {
            let w = val.nth_root(q).unwrap();
            let powered = power_cball(&w.to_cball(64), q, 64);
            let d = powered.sub(&val.to_cball(64), 96);
            let (rlo, rhi) = crate::refine::ball_to_interval(d.re()).expect("finite difference");
            let (ilo, ihi) = crate::refine::ball_to_interval(d.im()).expect("finite difference");
            let tiny = |lo: &RBig, hi: &RBig| {
                let mag = lo.clone().abs().max(hi.clone().abs());
                mag * RBig::from(65536u32) < RBig::ONE
            };
            assert!(
                tiny(&rlo, &rhi) && tiny(&ilo, &ihi),
                "power disagreement for q = {q}"
            );
        }
        // The principal root of i is e^{iπ/4} — a primitive 8th root of unity,
        // whose minpoly is Φ₈ = x⁴ + 1.
        let w = ComplexAlgebraic::i().nth_root(2).unwrap();
        assert_eq!(w.degree(), 4);
        assert_eq!(w.minimal_polynomial(), ip(&[1, 0, 0, 0, 1]));
    }

    #[test]
    fn negative_im_bases_take_the_upper_rotation() {
        // The [0, 2π) convention: for im(z) < 0 the principal q-th root carries the
        // e^{2πi/q} rotation — arg(w) = (arg(z) + 2π)/q ∈ (0, 2π/q), never the
        // negative-argument branch `exp(log z/q)` would suggest.
        for (z, q) in [
            (ComplexAlgebraic::root_of(&ip(&[1, 0, 1]), 0).unwrap(), 2u64), // −i
            (ComplexAlgebraic::from((RBig::from(1), -RBig::from(2))), 3),
            (ComplexAlgebraic::from((RBig::from(1), -RBig::from(2))), 5),
            (isqrt2().conjugate(), 3), // −i√2, an area-boxed base
        ] {
            let w = z.nth_root(q).unwrap();
            let a = arg_f64(&w);
            assert!(
                a > 0.0 && a < 2.0 * std::f64::consts::PI / q as f64,
                "q = {q}: principal argument {a} outside the sector"
            );
            // The power round-trips numerically.
            let powered = power_cball(&w.to_cball(96), q, 96);
            assert!(powered.overlaps(&z.to_cball(96)), "q = {q}: power mismatch");
        }
    }

    #[test]
    fn sqrt_and_pow_ratio() {
        // sqrt(2i): arg(2i) = π/2 → root e^{iπ/4}·√2 = 1 + i.
        let w = ComplexAlgebraic::from((r(0), r(2))).sqrt().unwrap();
        assert_eq!(w.to_gaussian_rational(), Some((r(1), r(1))));
        // pow_ratio: 2^(3/2) = 2√2 (real path), (−1)^(1/2) = i.
        let v = ComplexAlgebraic::from(2).pow_ratio(&IBig::from(3), &IBig::from(2));
        assert_eq!(v.minimal_polynomial(), ip(&[-8, 0, 1]));
        assert_eq!(
            ComplexAlgebraic::from(-1)
                .pow_ratio(&IBig::ONE, &IBig::from(2))
                .to_gaussian_rational(),
            Some((r(0), r(1)))
        );
        // (1/4)^(−1/2) = 2; negative q normalizes.
        assert_eq!(
            ComplexAlgebraic::from(rbig!(1 / 4))
                .pow_ratio(&IBig::ONE, &IBig::from(-2))
                .to_gaussian_rational(),
            Some((r(2), r(0)))
        );
        // i^(2/4): the principal 4th root of i is e^{iπ/8}, squared → e^{iπ/4} ≠ −1's…
        // (the (root-then-power) order is the principal-branch semantics).
        let w = ComplexAlgebraic::i().pow_ratio(&IBig::from(2), &IBig::from(4));
        assert_eq!(w.degree(), 4);
        // Zero exponents and zero bases.
        assert_eq!(
            ComplexAlgebraic::i()
                .pow_ratio(&IBig::ZERO, &IBig::from(3))
                .to_gaussian_rational(),
            Some((r(1), r(0)))
        );
        assert!(
            ComplexAlgebraic::zero()
                .pow_ratio(&IBig::ONE, &IBig::from(3))
                .is_zero()
        );
        std::panic::catch_unwind(|| {
            ComplexAlgebraic::i().pow_ratio(&IBig::ONE, &IBig::ZERO);
        })
        .unwrap_err();
    }
}
