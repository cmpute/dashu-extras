//! Numeric refinement: the private `eval_cball` kernel, the Krawczyk iteration with
//! exact 2D-bisection fallback, `refine`, `rectangle`, and `to_cball`.
//!
//! The real crate's interval-Newton step does not lift to rectangles (the complex
//! mean value theorem fails in the needed form; the naive rectangle Newton operator
//! is classically unsound). The sound rectangle iteration is **Krawczyk**: `f(z) = 0`
//! read as the real 2×2 system `R(x, y) = 0, I(x, y) = 0` with
//!
//! ```text
//! K(B) = m − Y·F(m) + (I₂ − Y·J(B))·(B − m)
//! ```
//!
//! `m` the exact box midpoint, `F = (R, I)`, `J` the interval Jacobian over `B` — its
//! entries are the Re/Im parts of `f′` and `i·f′`, i.e. **one `eval_cball` of `f′`
//! over the box** — and `Y` any fixed approximate inverse (Krawczyk is sound for
//! every `Y`; only the rate depends on it — the identity serves when the determinant
//! ball straddles zero). Soundness is the real multivariate mean value theorem,
//! componentwise; `K(B) ⊆ B` moreover certifies uniqueness of the root in `B` — the
//! isolation invariant comes for free in the contraction region.
//!
//! The hybrid mirrors the real engine: accept when the intersection at least halves
//! the box perimeter, else fall back to exact certificate-driven 2D bisection
//! (`refine_step` — winding-certified, so every fallback step keeps the invariant);
//! working precision doubles toward `target + 64`; an iteration budget turns bugs
//! into panics. Real-valued boxes (im-side collapsed at zero) take the real engine's
//! interval-Newton on the re-span — the polynomial is already their real minpoly.

use dashu_ball::{Ball, CBall, Radius};
use dashu_base::{BitTest, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_poly::IntPoly;
use dashu_ratio::RBig;

use crate::refine::{ball_to_interval, interval_to_ball, newton_refine, pow2_exp_at_least};

use super::cmp::refine_any;
use super::construct::Rect;
use super::number::ComplexAlgebraic;

/// Horner evaluation of `f` over a complex ball at `prec` midpoint bits — the private
/// kernel (promotion to `dashu-poly` beside `eval_ball` waits for a second
/// consumer).
pub(crate) fn eval_cball(f: &IntPoly, z: &CBall, prec: usize) -> CBall {
    let mut acc = CBall::ZERO;
    for c in f.coeffs().iter().rev() {
        acc = acc.mul(z, prec);
        acc = acc.add(&CBall::from_int(c.clone()), prec);
    }
    acc
}

/// A ball enclosing the exact rational `q` at `prec` bits: the rounded midpoint plus
/// one ulp of slack (rounding is toward zero, so the error is under one ulp; `q = 0`
/// rounds exactly and needs none).
fn rational_ball(q: &RBig, prec: usize) -> Ball {
    let b = Ball::from_ratio(q.numerator(), &IBig::from(q.denominator().clone()), prec);
    if b.is_exact() {
        return b; // dyadic rationals (0, 1, 1/2, …) rounded exactly: no slack needed
    }
    let e = b.midpoint().exponent();
    b.add_error(Radius::from_pow2(e))
}

/// The half-width ball of a span: `[−w, +w]` with `2^w` the dyadic
/// over-approximation of the half-width (`mid = 0`).
fn half_width_ball(lo: &RBig, hi: &RBig) -> Ball {
    let half = (hi - lo) / RBig::from(2u8);
    let e = pow2_exp_at_least(&half.numerator().unsigned_abs(), half.denominator());
    Ball::ZERO.add_error(Radius::from_pow2(e))
}

/// One Krawczyk image `K(B)` as per-axis balls — `None` marks an unusable step (a
/// degenerate enclosure; the caller bisects instead).
fn krawczyk_image(
    f: &IntPoly,
    deriv: &IntPoly,
    re_lo: &RBig,
    re_hi: &RBig,
    im_lo: &RBig,
    im_hi: &RBig,
    prec: usize,
) -> Option<CBall> {
    // The box as a validated ball enclosure…
    let box_ball = CBall::from_parts(
        interval_to_ball(re_lo, re_hi, prec),
        interval_to_ball(im_lo, im_hi, prec),
    );
    // …the exact midpoints as balls…
    let m_re = rational_ball(&((re_lo + re_hi) / RBig::from(2u8)), prec);
    let m_im = rational_ball(&((im_lo + im_hi) / RBig::from(2u8)), prec);
    let m = CBall::from_parts(m_re.clone(), m_im.clone());
    // F(m): the validated 2×2 system value at the midpoint.
    let fm = eval_cball(f, &m, prec);
    // J(B): one eval of f′ over the box ball gives all four interval entries
    // (J = [[Re f′, −Im f′], [Im f′, Re f′]]).
    let df = eval_cball(deriv, &box_ball, prec);
    let (a, b) = (df.re().clone(), df.im().clone());
    // Y ≈ J(m)⁻¹ — any fixed approximate inverse keeps the step sound; the identity
    // serves when the determinant ball straddles zero.
    let dfm = eval_cball(deriv, &m, prec);
    let (am, bm) = (dfm.re().clone(), dfm.im().clone());
    let det = am
        .clone()
        .mul(&am, prec)
        .add(&bm.clone().mul(&bm, prec), prec);
    let (y00, y01, y10, y11) = if det.contains_zero() {
        (Ball::ONE, Ball::ZERO, Ball::ZERO, Ball::ONE)
    } else {
        (
            am.clone().div(&det, prec),
            bm.clone().div(&det, prec),
            bm.clone().neg().div(&det, prec),
            am.clone().div(&det, prec),
        )
    };
    // Y·F(m).
    let yfm0 = y00
        .mul(&fm.re().clone(), prec)
        .add(&y01.mul(&fm.im().clone(), prec), prec);
    let yfm1 = y10
        .mul(&fm.re().clone(), prec)
        .add(&y11.mul(&fm.im().clone(), prec), prec);
    // (I − Y·J(B))·(B − m): the per-axis radii are the half-width balls.
    let d_re = half_width_ball(re_lo, re_hi);
    let d_im = half_width_ball(im_lo, im_hi);
    let m00 = Ball::ONE.sub(&y00.mul(&a, prec).add(&y01.mul(&b, prec), prec), prec);
    let m01 = y00.mul(&b, prec).sub(&y01.mul(&a, prec), prec);
    let m10 = y10.mul(&a, prec).add(&y11.mul(&b, prec), prec).neg();
    let m11 = Ball::ONE.sub(&y11.mul(&a, prec).sub(&y10.mul(&b, prec), prec), prec);
    let k0 = m_re
        .sub(&yfm0, prec)
        .add(&m00.mul(&d_re, prec).add(&m01.mul(&d_im, prec), prec), prec);
    let k1 = m_im
        .sub(&yfm1, prec)
        .add(&m10.mul(&d_re, prec).add(&m11.mul(&d_im, prec), prec), prec);
    if !k0.is_finite() || !k1.is_finite() {
        return None;
    }
    Some(CBall::from_parts(k0, k1))
}

/// The hybrid refinement engine: **Krawczyk where it contracts, exact certificate
/// bisection where it does not** — every accepted image provably contains the root
/// (the multivariate MVT), every fallback step is winding-certified, so the result
/// still isolates exactly one root with rational corners.
///
/// Working precision doubles per accepted step up to `target + 64` plus headroom for
/// the corners' own magnitudes, and the budget turns engine bugs into panics.
pub(crate) fn krawczyk_refine(
    poly: &IntPoly,
    mut re_lo: RBig,
    mut re_hi: RBig,
    mut im_lo: RBig,
    mut im_hi: RBig,
    target: usize,
) -> (RBig, RBig, RBig, RBig) {
    let limit = RBig::ONE / RBig::from(UBig::ONE << target);
    let deriv = poly.derivative();
    let mut budget = target + 256;
    let mut prec = 64usize;
    let perimeter = |a: &RBig, b: &RBig, c: &RBig, d: &RBig| (b - a) + (d - c);
    while perimeter(&re_lo, &re_hi, &im_lo, &im_hi) > limit {
        budget -= 1;
        debug_assert!(budget > 0, "refinement exceeded its iteration budget");
        // Headroom: the working precision must carry the corners' own magnitudes.
        let corner_bits = re_lo
            .numerator()
            .bit_len()
            .max(re_hi.numerator().bit_len())
            .max(im_lo.numerator().bit_len())
            .max(im_hi.numerator().bit_len());
        let head = prec + corner_bits + 8;
        let old = perimeter(&re_lo, &re_hi, &im_lo, &im_hi);
        let mut stepped = false;
        if let Some(k) = krawczyk_image(poly, &deriv, &re_lo, &re_hi, &im_lo, &im_hi, head) {
            if let (Some((klo, khi)), Some((mlo, mhi))) =
                (ball_to_interval(k.re()), ball_to_interval(k.im()))
            {
                // Intersect with the current box: K contains the root, but may stick
                // out on the far side.
                let nre_lo = if klo > re_lo { klo } else { re_lo.clone() };
                let nre_hi = if khi < re_hi { khi } else { re_hi.clone() };
                let nim_lo = if mlo > im_lo { mlo } else { im_lo.clone() };
                let nim_hi = if mhi < im_hi { mhi } else { im_hi.clone() };
                if nre_lo < nre_hi
                    && nim_lo < nim_hi
                    && perimeter(&nre_lo, &nre_hi, &nim_lo, &nim_hi) < &old / RBig::from(2u8)
                {
                    re_lo = nre_lo;
                    re_hi = nre_hi;
                    im_lo = nim_lo;
                    im_hi = nim_hi;
                    stepped = true;
                    prec = (prec * 2).min(target + 64);
                }
            }
        }
        if !stepped {
            // Exact 2D bisection: certificate-driven, invariant-preserving — and
            // shape-aware (a Krawczyk intersection may collapse a side to a dyadic
            // point, which the winding certificate cannot take; segments bisect on
            // their slice instead).
            let r = refine_any(
                poly,
                &Rect {
                    re_lo: re_lo.clone(),
                    re_hi: re_hi.clone(),
                    im_lo: im_lo.clone(),
                    im_hi: im_hi.clone(),
                },
            );
            re_lo = r.re_lo;
            re_hi = r.re_hi;
            im_lo = r.im_lo;
            im_hi = r.im_hi;
        }
    }
    (re_lo, re_hi, im_lo, im_hi)
}

impl ComplexAlgebraic {
    /// The current isolating rectangle `(re_lo, re_hi, im_lo, im_hi)` (exact
    /// rationals; the value lies within, strictly inside unless a side is collapsed).
    pub fn rectangle(&self) -> (RBig, RBig, RBig, RBig) {
        (
            self.re_lo.clone(),
            self.re_hi.clone(),
            self.im_lo.clone(),
            self.im_hi.clone(),
        )
    }

    /// Narrows the isolating rectangle in place until both side widths are below
    /// `2^−prec` (points never move; real values ride the real engine's interval
    /// Newton on the re-span).
    ///
    /// Validated Krawczyk with exact certificate bisection fallback: quadratic
    /// convergence where the iteration contracts, unconditional ≥ 1 bit per fallback
    /// step, every result provably still isolating. Results are reproducible on a
    /// platform, not pinned bit-for-bit across platforms — the enclosure, not a
    /// canonical rectangle, is the contract.
    pub fn refine(&mut self, prec: usize) {
        if self.re_lo == self.re_hi && self.im_lo == self.im_hi {
            return; // the exact point never moves
        }
        if self.im_lo == self.im_hi && self.im_lo == RBig::ZERO {
            // A real value: the polynomial is its real minpoly — the real engine's
            // interval-Newton owns the re-span.
            let (lo, hi) = newton_refine(&self.poly, self.re_lo.clone(), self.re_hi.clone(), prec);
            self.re_lo = lo;
            self.re_hi = hi;
            debug_assert!(
                self.re_lo == self.re_hi
                    || super::number::isolates_one_root(
                        &self.poly,
                        &self.re_lo,
                        &self.re_hi,
                        &self.im_lo,
                        &self.im_hi,
                    ),
                "refine broke the invariants"
            );
            return;
        }
        let (re_lo, re_hi, im_lo, im_hi) = krawczyk_refine(
            &self.poly,
            self.re_lo.clone(),
            self.re_hi.clone(),
            self.im_lo.clone(),
            self.im_hi.clone(),
            prec,
        );
        self.re_lo = re_lo;
        self.re_hi = re_hi;
        self.im_lo = im_lo;
        self.im_hi = im_hi;
        debug_assert!(
            super::number::isolates_one_root(
                &self.poly,
                &self.re_lo,
                &self.re_hi,
                &self.im_lo,
                &self.im_hi
            ),
            "refine broke the invariants"
        );
    }

    /// A validated [`CBall`] enclosing the value with at least `prec` bits of
    /// relative accuracy per axis — Krawczyk refinement to `prec + 2`, per-axis
    /// midpoints at headroom precision, dyadic over-approximated half-widths.
    ///
    /// The ball is *certified* by construction: the refined rectangle provably
    /// isolates the value, so evaluating the minimal polynomial on it
    /// (`eval_cball`) provably contains zero.
    pub fn to_cball(&self, prec: usize) -> CBall {
        if self.re_lo == self.re_hi && self.im_lo == self.im_hi {
            // The exact Gaussian point: per-coordinate rounding only.
            return CBall::from_parts(
                rational_ball(&self.re_lo, prec + self.re_lo.numerator().bit_len() + 8),
                rational_ball(&self.im_lo, prec + self.im_lo.numerator().bit_len() + 8),
            );
        }
        let (re_lo, re_hi, im_lo, im_hi) = if self.im_lo == self.im_hi && self.im_lo == RBig::ZERO {
            // Real values: the real engine is tighter.
            let (lo, hi) =
                newton_refine(&self.poly, self.re_lo.clone(), self.re_hi.clone(), prec + 2);
            (lo, hi, RBig::ZERO, RBig::ZERO)
        } else {
            krawczyk_refine(
                &self.poly,
                self.re_lo.clone(),
                self.re_hi.clone(),
                self.im_lo.clone(),
                self.im_hi.clone(),
                prec + 2,
            )
        };
        let mid_re = (&re_lo + &re_hi) / RBig::from(2u8);
        let mid_im = (&im_lo + &im_hi) / RBig::from(2u8);
        let hr = (&re_hi - &re_lo) / RBig::from(2u8);
        let hw = (&im_hi - &im_lo) / RBig::from(2u8);
        // A collapsed side (segments, exact coordinates) carries an exact ball —
        // a sentinel "2^−(2^61)" radius would detonate the next `mid − rad`
        // alignment (an OOM shift), so zero width means no error term at all.
        let axis = |mid: &RBig, half: &RBig| -> Ball {
            let b = rational_ball(mid, prec + mid.numerator().bit_len() + 8);
            if half.is_zero() {
                b
            } else {
                let e = pow2_exp_at_least(&half.numerator().unsigned_abs(), half.denominator());
                b.add_error(Radius::from_pow2(e))
            }
        };
        CBall::from_parts(axis(&mid_re, &hr), axis(&mid_im, &hw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::RealAlgebraic;
    use dashu_macros::rbig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn isqrt2() -> ComplexAlgebraic {
        ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap()
    }

    fn limit(p: usize) -> RBig {
        RBig::ONE / RBig::from(UBig::ONE << p)
    }

    #[test]
    fn refine_narrows_and_preserves_isolation() {
        let mut v = isqrt2();
        let before = v.rectangle();
        v.refine(40);
        let (re_lo, re_hi, im_lo, im_hi) = v.rectangle();
        assert!(
            (&re_hi - &re_lo) + (&im_hi - &im_lo) <= limit(40),
            "both sides below 2^-40"
        );
        // The value i√2 ≈ (0, 1.414) stays bracketed.
        assert!(im_lo > rbig!(7 / 5) && im_hi < rbig!(3 / 2));
        assert!(re_lo < rbig!(1 / 100) && re_hi > rbig!(-1 / 100));
        assert!(re_lo >= before.0 || re_hi <= before.1 || im_lo >= before.2 || im_hi <= before.3);

        // Deep precision exercises the Krawczyk contraction region.
        v.refine(512);
        assert!((&v.re_hi - &v.re_lo) + (&v.im_hi - &v.im_lo) <= limit(512));
        assert!(v.im_lo > rbig!(7 / 5) && v.im_hi < rbig!(3 / 2));

        // Points never move.
        let mut z = ComplexAlgebraic::i();
        z.refine(64);
        assert_eq!(
            z.rectangle(),
            (RBig::ZERO, RBig::ZERO, RBig::ONE, RBig::ONE)
        );
        // Real values ride the real engine: √2 refined through the complex type.
        let mut s = ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap());
        s.refine(64);
        let (lo, hi, ilo, ihi) = s.rectangle();
        assert!(&hi - &lo <= limit(64));
        assert_eq!((ilo, ihi), (RBig::ZERO, RBig::ZERO));
        assert!((&lo * &lo) < rbig!(2) && (&hi * &hi) > rbig!(2));
    }

    #[test]
    fn refinement_is_deterministic_under_double_run() {
        // Same-platform reproducibility through the Krawczyk path.
        for (f, k) in [
            (ip(&[2, 0, 1]), 1usize),
            (ip(&[1, 0, 0, 0, 1]), 2), // e^{3iπ/4}: (−.707, .707)
            (ip(&[-1, 0, 0, 1]), 2),   // the real 2^{1/3} via subdivision
        ] {
            let mut a = ComplexAlgebraic::root_of(&f, k).unwrap();
            let mut b = a.clone();
            a.refine(96);
            b.refine(96);
            assert_eq!(a.rectangle(), b.rectangle());
        }
    }

    #[test]
    fn to_cball_encloses_and_certifies() {
        // The self-certification invariant: the minpoly vanishes on the value's
        // own ball, for every classic from every construction path.
        let mut values = vec![
            ComplexAlgebraic::i(),
            ComplexAlgebraic::root_of(&ip(&[1, 0, 0, 0, 1]), 0).unwrap(),
            ComplexAlgebraic::root_of(&ip(&[1, 0, 0, 0, 1]), 2).unwrap(),
            isqrt2(),
            ComplexAlgebraic::from((rbig!(3 / 4), rbig!(7 / 5))),
            ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap()),
            // Engine results too: √2 + i and its reciprocal.
        ];
        values.push(
            &ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap())
                + &ComplexAlgebraic::i(),
        );
        values.push(values.last().cloned().unwrap().recip());
        for v in &values {
            let b = v.to_cball(96);
            // Axes away from zero carry ≥ 88 bits of relative accuracy; a zero
            // coordinate (i√2's real part) is carried at the box's absolute
            // 2^−98 bound instead (rel_error_bits is midpoint-relative and reads
            // +∞ there); exact points are better than accurate.
            let axis_ok = |b: &dashu_ball::Ball| {
                b.is_exact() || b.midpoint().significand().is_zero() || b.rel_error_bits() <= -88
            };
            assert!(axis_ok(b.re()) && axis_ok(b.im()), "too loose for {v:?}");
            assert!(
                eval_cball(&v.minimal_polynomial(), &b, 128).contains_zero(),
                "minpoly must vanish inside the value ball for {v:?}"
            );
        }
        // Deep precision: 512-bit refinement, certified at depth.
        let v = isqrt2();
        let b = v.to_cball(512);
        assert!(eval_cball(&v.minimal_polynomial(), &b, 576).contains_zero());
        // The exact Gaussian point evaluates cleanly too.
        let p = ComplexAlgebraic::from((rbig!(3), rbig!(4)));
        let pb = p.to_cball(32);
        assert!(eval_cball(&p.minimal_polynomial(), &pb, 64).contains_zero());
    }

    #[test]
    fn krawczyk_reaches_deep_precision_quickly() {
        // The contraction region should make 1024 bits cheap (quadratic doubling of
        // correct bits per accepted step against one bit per bisection).
        let t = std::time::Instant::now();
        let mut v = isqrt2();
        v.refine(1024);
        assert!((&v.re_hi - &v.re_lo) + (&v.im_hi - &v.im_lo) <= limit(1024));
        assert!(
            t.elapsed().as_secs() < 20,
            "deep refinement took {:?}",
            t.elapsed()
        );
    }
}
