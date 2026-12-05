//! Hyperbolic functions on [`Ball`](crate::Ball) and [`CBall`](crate::CBall) — the complex
//! family is the circular family plus the sign-exact `±i` rotations.
//!
//! Radius propagation (the Lipschitz baseline): `sinh`'s derivative is `cosh`, bounded by
//! `cosh(|self|)` ⇒ radius `rad · cosh(mag)`; `cosh`'s derivative is `sinh`, bounded by
//! `sinh(|self|)` ⇒ radius `rad · sinh(mag)` (the direct Lipschitz form — the former
//! "cosh radius" deferral, enabled by `dashu-float` 0.6.1's cancellation-free `Context::cosh`);
//! `tanh` is 1-Lipschitz (`1 − tanh² ≤ 1`) ⇒ radius `rad`. The ×π family (`sinh_pi`/`cosh_pi`)
//! carries the same rules scaled by `π` (derivative of `sinh(πx)` is `π·cosh(πx)`), with the
//! midpoints from `dashu-float` 0.6.1's ×π hyperbolic family. The inverse family uses the
//! `Context` kernels with derivative radii: `asinh` is 1-Lipschitz, `acosh`'s derivative is
//! `1/√(x²−1)` (supremum at the ball's lower bound), `atanh`'s is `1/(1−x²)` (supremum at the
//! ball's magnitude).
//!
//! Midpoints come from `Context::<mode::Zero>` (where available); the fuzz harness cross-checks
//! every function against an independent high-precision oracle.

use crate::ball::{Ball, finish_mid};
use crate::cball::CBall;
use crate::radius::Radius;
use core::cmp::Ordering;
use dashu_base::Sign;
use dashu_float::{Context, Repr};
use dashu_int::IBig;

impl Ball {
    /// `sinh(self)` at `prec` bits.
    ///
    /// Radius: `rad · cosh(|self|) + ε` (sinh' = cosh, monotone in `|x|`). Infinite input ⇒
    /// [`Ball::INDETERMINATE`] (sinh is unbounded: `sinh(±∞) = ±∞`).
    pub fn sinh(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() || self.mid.is_infinite() {
            return Ball::INDETERMINATE;
        }
        let (mid, eps) = finish_mid(Context::new(prec).sinh(&self.mid, None), prec);
        let rad = self.rad.mul(&self.mag().cosh()).add(&eps);
        Ball { mid, rad }
    }

    /// `cosh(self)` at `prec` bits.
    ///
    /// Radius: `rad · sinh(|self|) + ε` — the direct Lipschitz bound (cosh′ = sinh, monotone in
    /// `|x|`; `Radius::sinh` bounds it), ~2× tighter than propagating the `(exp + exp⁻¹)/2`
    /// composition. `cosh(±∞) = +∞`; `cosh([−∞, +∞])` widens to indeterminate.
    pub fn cosh(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        if self.mid.is_infinite() {
            return Ball::POSITIVE_INFINITY; // cosh(±∞) = +∞, a point ball
        }
        let (mid, eps) = finish_mid(Context::new(prec).cosh(&self.mid, None), prec);
        let rad = self.rad.mul(&self.mag().sinh()).add(&eps);
        Ball { mid, rad }
    }

    /// `(sinh(self), cosh(self))` at `prec` bits — one shared kernel
    /// call ([`Context::sinh_cosh`], one argument reduction and Ziv loop for both), each axis
    /// carrying its own Lipschitz radius.
    pub fn sinh_cosh(&self, prec: usize) -> (Ball, Ball) {
        if self.rad.is_infinite() {
            return (Ball::INDETERMINATE, Ball::INDETERMINATE);
        }
        if self.mid.is_infinite() {
            // sinh(±∞) = ±∞ (indeterminate); cosh(±∞) = +∞, a point ball
            return (Ball::INDETERMINATE, Ball::POSITIVE_INFINITY);
        }
        let (sr, cr) = Context::new(prec).sinh_cosh(&self.mid, None);
        let (sm, se) = finish_mid(sr, prec);
        let (cm, ce) = finish_mid(cr, prec);
        (
            Ball {
                mid: sm,
                rad: self.rad.mul(&self.mag().cosh()).add(&se),
            },
            Ball {
                mid: cm,
                rad: self.rad.mul(&self.mag().sinh()).add(&ce),
            },
        )
    }

    /// `sinh(π·self)` at `prec` bits.
    ///
    /// Midpoint via `Context::sinh_pi` — `dashu-float` 0.6.1's ×π hyperbolic family (the shared
    /// cached-π argument ball, exact series/exp split at `|πx| ≤ 1`). Radius:
    /// `π·rad·cosh(π·mag) + ε` (sinh_pi′ = π·cosh(πx), monotone in `|x|`). `sinh_pi(±∞) = ±∞` ⇒
    /// [`Ball::INDETERMINATE`].
    pub fn sinh_pi(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() || self.mid.is_infinite() {
            return Ball::INDETERMINATE;
        }
        let (mid, eps) = finish_mid(Context::new(prec).sinh_pi(&self.mid, None), prec);
        let pi = Radius::const_pi();
        let rad = self.rad.mul(&pi).mul(&self.mag().mul(&pi).cosh()).add(&eps);
        Ball { mid, rad }
    }

    /// `cosh(π·self)` at `prec` bits.
    ///
    /// Radius: `π·rad·sinh(π·mag) + ε` (cosh_pi′ = π·sinh(πx), monotone in `|x|`) — the same
    /// direct-Lipschitz rule as [`Ball::cosh`], scaled by `π`. `cosh_pi(±∞) = +∞`; a whole-line
    /// ball widens to [`Ball::INDETERMINATE`].
    pub fn cosh_pi(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        if self.mid.is_infinite() {
            return Ball::POSITIVE_INFINITY; // cosh_pi(±∞) = +∞, a point ball
        }
        let (mid, eps) = finish_mid(Context::new(prec).cosh_pi(&self.mid, None), prec);
        let pi = Radius::const_pi();
        let rad = self.rad.mul(&pi).mul(&self.mag().mul(&pi).sinh()).add(&eps);
        Ball { mid, rad }
    }

    /// `(sinh(π·self), cosh(π·self))` at `prec` bits — one shared
    /// evaluation; same radius rules as [`Ball::sinh_pi`]/[`Ball::cosh_pi`].
    pub fn sinh_cosh_pi(&self, prec: usize) -> (Ball, Ball) {
        if self.rad.is_infinite() {
            return (Ball::INDETERMINATE, Ball::INDETERMINATE);
        }
        if self.mid.is_infinite() {
            return (Ball::INDETERMINATE, Ball::POSITIVE_INFINITY);
        }
        let (s, c) = Context::new(prec).sinh_cosh_pi(&self.mid, None);
        let (sm, se) = finish_mid(s, prec);
        let (cm, ce) = finish_mid(c, prec);
        let pi = Radius::const_pi();
        let mag_pi = self.mag().mul(&pi);
        (
            Ball {
                mid: sm,
                rad: self.rad.mul(&pi).mul(&mag_pi.cosh()).add(&se),
            },
            Ball {
                mid: cm,
                rad: self.rad.mul(&pi).mul(&mag_pi.sinh()).add(&ce),
            },
        )
    }

    /// `tanh(self)` at `prec` bits.
    ///
    /// Radius: `rad + ε` (tanh is 1-Lipschitz, `1 − tanh² ≤ 1`). `tanh(±∞) = ±1`;
    /// `tanh([−∞, +∞]) = [−1, 1]`.
    pub fn tanh(&self, prec: usize) -> Ball {
        if self.rad.is_infinite() {
            return Ball::from_parts(Repr::zero(), Radius::ONE); // [-1, 1]
        }
        if self.mid.is_infinite() {
            return if self.mid.sign() == Sign::Positive {
                Ball::ONE
            } else {
                Ball::NEG_ONE
            };
        }
        let (mid, eps) = finish_mid(Context::new(prec).tanh(&self.mid, None), prec);
        Ball {
            mid,
            rad: self.rad.add(&eps),
        }
    }

    /// `asinh(self)` at `prec` bits. Defined for all real input;
    /// `asinh(±∞) = ±∞` (the kernel resolves infinities itself).
    pub fn asinh(&self, prec: usize) -> Ball {
        // Midpoint via the kernel (one rounding where the log∘sqrt composition spent four);
        // radius: asinh' = 1/√(1+x²) ≤ 1 — the 1-Lipschitz bound, decreasing in |x|.
        let (mid, eps) = finish_mid(Context::new(prec).asinh(&self.mid, None), prec);
        Ball {
            mid,
            rad: self.rad.add(&eps),
        }
    }

    /// `acosh(self)` at `prec` bits, domain `x ≥ 1`. A ball whose interior
    /// is entirely in the domain takes the kernel midpoint with the derivative-fold radius; a
    /// ball touching or crossing the domain edge keeps the composed form (its `sqrt`-straddle
    /// stays bounded where the derivative at `1` blows up). A ball entirely below `1` yields
    /// [`Ball::INDETERMINATE`] via the fallback's negative radicand.
    pub fn acosh(&self, prec: usize) -> Ball {
        let lb = self.mag_lower();
        if self.is_positive() && lb.cmp(&Radius::ONE) == Ordering::Greater {
            // In-domain interior (lo ≥ 1, so the kernel's exact domain check passes): midpoint
            // via the kernel; radius: acosh' = 1/√(x²−1) is decreasing, so the supremum over the
            // ball is at the lower bound — `rad / √(LB² − 1)`, every denominator factor down.
            let (mid, eps) = finish_mid(Context::new(prec).acosh(&self.mid, None), prec);
            let denom = lb.mul_down(&lb).sub_down(&Radius::ONE).sqrt_lower();
            let rad = self.rad.div(&denom).add(&eps);
            return Ball { mid, rad };
        }
        // Touching or crossing the domain edge (or whole-line): the composed fallback, whose
        // `sqrt`-straddle keeps the image bounded where the derivative fold would blow up.
        let s = self
            .sqr(prec + 4)
            .sub_int(&IBig::from(1), prec + 4)
            .sqrt(prec + 4);
        self.add(&s, prec + 4).log(prec)
    }

    /// `atanh(self)` at `prec` bits, domain `|x| < 1`. A ball reaching
    /// `|x| ≥ 1` yields [`Ball::INDETERMINATE`] (parity with the composed form's `log1p` gate);
    /// the radius is the derivative fold `rad/(1 − mag²)` over the ball's magnitude.
    pub fn atanh(&self, prec: usize) -> Ball {
        // Domain |x| < 1 — parity with the composed form's `log1p` gate (reaching |x| ≥ 1 ⇒
        // indeterminate); this also pre-filters infinite midpoints for the kernel.
        if self.mag().cmp(&Radius::ONE) != Ordering::Less {
            return Ball::INDETERMINATE;
        }
        // Midpoint via the kernel; radius: atanh' = 1/(1−x²) is increasing in |x|, so the
        // supremum over the ball is 1/(1 − mag²). The denominator factors as (1−mag)(1+mag)
        // (both round down) — near mag ≈ 1 the direct `1 − mag²` would round onto zero at the
        // 64-bit `Radius` granularity where the factored form stays nonzero.
        let (mid, eps) = finish_mid(Context::new(prec).atanh(&self.mid, None), prec);
        let mag = self.mag();
        let denom = Radius::ONE.sub_down(&mag).mul_down(&Radius::ONE.add(&mag));
        let rad = self.rad.div(&denom).add(&eps);
        Ball { mid, rad }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_float::{Context, FBig, Repr, round::mode::Zero};
    use dashu_int::IBig;

    const REF_PREC: usize = 200;

    fn iball(n: i64) -> Ball {
        Ball::from_int(IBig::from(n))
    }

    fn ifbig(n: i64) -> FBig<Zero, 2> {
        FBig::from_repr(Repr::new(IBig::from(n), 0), Context::new(REF_PREC))
    }

    /// `sig · 2^exp` as a base-2 `FBig` reference at REF_PREC bits.
    fn fref(sig: i64, exp: isize) -> FBig<Zero, 2> {
        FBig::from_repr(Repr::new(IBig::from(sig), exp), Context::new(REF_PREC))
    }

    #[test]
    fn sinh_cosh_tanh_exact_and_enclosure() {
        // sinh(0) = 0, cosh(0) = 1, tanh(0) = 0 exact
        assert!(iball(0).sinh(200).is_zero());
        let c0 = iball(0).cosh(200);
        assert!(c0.contains(&iball(1)) && c0.is_exact());
        assert!(iball(0).tanh(200).is_zero());
        // sinh(1)/cosh(1)/tanh(1) at 53 bits enclose the 200-bit reference
        assert!(iball(1).sinh(53).contains_point(ifbig(1).sinh().repr()));
        assert!(iball(1).cosh(53).contains_point(ifbig(1).cosh().repr()));
        assert!(iball(1).tanh(53).contains_point(ifbig(1).tanh().repr()));
        // radius shrinks as precision grows
        assert!(iball(1).sinh(200).rad < iball(1).sinh(50).rad);
    }

    #[test]
    fn sinh_cosh_infinities() {
        // sinh is unbounded: sinh(±∞) = ±∞ ⇒ indeterminate (whole line propagated)
        assert!(Ball::POSITIVE_INFINITY.sinh(53).rad.is_infinite());
        assert!(Ball::INDETERMINATE.sinh(53).rad.is_infinite());
        // cosh(±∞) = +∞
        assert!(Ball::POSITIVE_INFINITY.cosh(53).midpoint().is_infinite());
        assert!(Ball::NEGATIVE_INFINITY.cosh(53).midpoint().is_infinite());
        // tanh(±∞) = ±1; tanh([-∞,+∞]) = [-1, 1]
        assert!(Ball::POSITIVE_INFINITY.tanh(53).contains(&iball(1)));
        assert!(Ball::NEGATIVE_INFINITY.tanh(53).contains(&iball(-1)));
        let whole = Ball::INDETERMINATE.tanh(53);
        assert!(whole.contains(&iball(1)) && whole.contains(&iball(-1)));
    }

    #[test]
    fn inverse_hyperbolic_exact_and_domain() {
        // asinh(0) = 0, acosh(1) = 0, atanh(0) = 0
        assert!(iball(0).asinh(200).is_zero());
        assert!(iball(1).acosh(200).is_zero());
        assert!(iball(0).atanh(200).is_zero());
        // references: asinh(1), atanh(0.5) enclose the 200-bit values
        assert!(iball(1).asinh(53).contains_point(ifbig(1).asinh().repr()));
        let half = Ball::from_f64(0.5);
        assert!(half.atanh(53).contains_point(fref(1, -1).atanh().repr()));
        // domains: acosh(x < 1) and atanh(|x| ≥ 1) ⇒ indeterminate
        assert!(iball(0).acosh(200).rad.is_infinite());
        assert!(iball(2).atanh(200).rad.is_infinite());
        assert!(iball(-1).atanh(200).rad.is_infinite());
    }

    #[test]
    fn cosh_identity() {
        // cosh² − sinh² = 1
        let (s, c) = iball(2).sinh_cosh(80);
        assert!(c.sqr(100).sub(&s.sqr(100), 100).contains(&iball(1)));
    }

    #[test]
    fn sinh_pi_cosh_pi_exact_and_enclosure() {
        // sinh_pi(0) = 0, cosh_pi(0) = 1 exact
        assert!(iball(0).sinh_pi(200).is_zero());
        let c0 = iball(0).cosh_pi(200);
        assert!(c0.is_exact() && c0.contains(&iball(1)));
        // enclosures vs 200-bit FBig references
        assert!(
            iball(1)
                .sinh_pi(53)
                .contains_point(ifbig(1).sinh_pi().repr())
        );
        assert!(
            iball(1)
                .cosh_pi(53)
                .contains_point(ifbig(1).cosh_pi().repr())
        );
        let (s, c) = iball(2).sinh_cosh_pi(53);
        assert!(s.contains_point(ifbig(2).sinh_pi().repr()));
        assert!(c.contains_point(ifbig(2).cosh_pi().repr()));
        // a non-exact input encloses and stays finite
        let x = Ball::from_f64(1.0).add_error(Radius::from_pow2(-10));
        let sp = x.sinh_pi(53);
        assert!(sp.contains_point(ifbig(1).sinh_pi().repr()));
        assert!(!sp.rad.is_infinite());
        // radius shrinks as precision grows
        assert!(iball(1).sinh_pi(200).rad < iball(1).sinh_pi(50).rad);
    }

    #[test]
    fn sinh_pi_cosh_pi_infinities() {
        // sinh_pi(±∞) = ±∞ ⇒ indeterminate; cosh_pi(±∞) = +∞ point
        assert!(Ball::POSITIVE_INFINITY.sinh_pi(53).rad.is_infinite());
        assert!(Ball::NEGATIVE_INFINITY.cosh_pi(53).midpoint().is_infinite());
        let (s, c) = Ball::POSITIVE_INFINITY.sinh_cosh_pi(53);
        assert!(s.rad.is_infinite());
        assert!(c.midpoint().is_infinite());
        // huge finite magnitudes stay sound: e^(π·2^100) has an exponent ≈ 2^102.2, far beyond
        // the midpoint's representable range → the kernel overflows to a point infinity (and
        // the Radius radius bookkeeping saturates without panicking)
        let huge = Ball::from_repr(Repr::new(IBig::from(1), 100));
        assert!(huge.sinh_pi(53).midpoint().is_infinite());
        assert!(huge.cosh_pi(53).midpoint().is_infinite());
        let (sh, ch) = huge.sinh_cosh_pi(53);
        assert!(sh.midpoint().is_infinite() && ch.midpoint().is_infinite());
    }

    #[test]
    fn cosh_radius_direct_lipschitz() {
        // the "cosh radius" refinement (closed): the radius is the direct `rad·sinh(mag)`
        // Lipschitz bound — strictly tighter than the old (exp + exp⁻¹)/2 composition's
        // propagated radius, and still a rigorous enclosure.
        let x = Ball::from_f64(1.0).add_error(Radius::from_pow2(-10));
        let prec = 53;
        let new = x.cosh(prec);
        assert!(new.contains_point(ifbig(1).cosh().repr()));
        let old = x.exp(prec).add(&x.neg().exp(prec), prec).mul_pow2(-1);
        assert!(new.rad < old.rad);
        // the composition remains exact at zero
        assert!(iball(0).cosh(200).is_exact());
    }
}

/// The componentwise hull of both rotations of `a` — `mul_i(a, false) = (−v, u)` and
/// `mul_i(a, true) = (v, −u)` — as the symmetric balls `[0 ± |v|] + i·[0 ± |u|]`. Used where the
/// input's image genuinely contains both branches (a straddling imaginary part, or a real
/// input straddling the `acosh` cut at `x = 1`).
fn acosh_rotations_hull(a: &CBall) -> CBall {
    CBall::from_parts(
        Ball::from_parts(Repr::zero(), a.im().mag()),
        Ball::from_parts(Repr::zero(), a.re().mag()),
    )
}

impl CBall {
    /// `sinh z = −i·sin(iz)` at `prec` bits — the sign-exact rotation of [`CBall::sin`]
    /// (rotations move digits, never round, so the inner certification carries unchanged).
    /// An exact `0` maps to `0` exactly.
    pub fn sinh(&self, prec: usize) -> CBall {
        self.mul_i(false).sin(prec).mul_i(true)
    }

    /// `cosh z = cos(iz)` at `prec` bits — the exact `+i` rotation of [`CBall::cos`]
    /// (rotation only, no counter-rotation: `cosh` *is* the even circular partner).
    pub fn cosh(&self, prec: usize) -> CBall {
        self.mul_i(false).cos(prec)
    }

    /// `(sinh z, cosh z)` at `prec` bits — one shared [`CBall::sin_cos`] evaluation of `iz`.
    pub fn sinh_cosh(&self, prec: usize) -> (CBall, CBall) {
        let (s, c) = self.mul_i(false).sin_cos(prec);
        (s.mul_i(true), c)
    }

    /// `tanh z = −i·tan(iz)` at `prec` bits — the sign-exact rotation of [`CBall::tan`]
    /// (whose imaginary-axis path makes this exactly `i·tanh y` on the imaginary axis).
    pub fn tanh(&self, prec: usize) -> CBall {
        self.mul_i(false).tan(prec).mul_i(true)
    }

    /// `asinh z = −i·asin(iz)` at `prec` bits — the sign-exact rotation of [`CBall::asin`].
    pub fn asinh(&self, prec: usize) -> CBall {
        self.mul_i(false).asin(prec).mul_i(true)
    }

    /// `atanh z = −i·atan(iz)` at `prec` bits — the sign-exact rotation of [`CBall::atan`].
    /// The `±i` branch points of `atan` land on `±1`, where `atanh` diverges logarithmically:
    /// a real rectangle meeting `±1` (including the exact points — the limit does not exist,
    /// unlike `atan(±i) = ±iπ/4` which has a defined principal value) yields
    /// [`CBall::INDETERMINATE`].
    pub fn atanh(&self, prec: usize) -> CBall {
        if self.im.is_zero()
            && self.re.mag().cmp(&Radius::ONE) != Ordering::Less
            && self.re.mag_lower().cmp(&Radius::ONE) != Ordering::Greater
        {
            return CBall::INDETERMINATE; // the rectangle meets ±1
        }
        self.mul_i(false).atan(prec).mul_i(true)
    }

    /// `acosh z` at `prec` bits — `±i·acos z` with the rotation that
    /// keeps the principal branch (`Re ≥ 0`, `Im ∈ [0, π]`): `−i` when `Im z < 0` or (`Im z = 0`
    /// exactly with `Re z > 1` — `acosh(2) = +arcosh 2`, real positive), `+i` when `Im z > 0` or
    /// `Re z ≤ 1` on the real axis (`acosh(x ≤ 1) = i·acos x`, e.g. `acosh(−2) = arcosh 2 + iπ`).
    /// An `Im z` straddling zero — or a real `Re z` straddling the cut point `1` — spans both
    /// branches, and the symmetric hull of the two rotations is emitted.
    pub fn acosh(&self, prec: usize) -> CBall {
        let a = self.acos(prec);
        if self.im.is_zero() {
            // exact real axis — the branch pivots at x = 1
            if self.re.is_negative() {
                return a.mul_i(false); // x < 0: acosh(x) = arcosh|x| + iπ (acos(−2) = π − i·arcosh 2)
            }
            if self.re.mag_lower().cmp(&Radius::ONE) == Ordering::Greater {
                return a.mul_i(true); // x > 1 provably: acosh(x) = +arcosh x
            }
            if self.re.hi_repr().cmp(&Repr::one()) != Ordering::Greater {
                return a.mul_i(false); // 0 ≤ x ≤ 1 provably (acos(1) = 0: either, exact)
            }
            return acosh_rotations_hull(&a); // x straddles 1: both branches occur
        }
        if self.im.contains_zero() {
            return acosh_rotations_hull(&a); // Im straddles 0: both branches occur
        }
        if self.im.is_negative() {
            a.mul_i(true)
        } else {
            a.mul_i(false)
        }
    }
}

#[cfg(test)]
mod cball_tests {
    use crate::Ball;
    use crate::cball::CBall;
    use crate::cball::fixtures::{cb, icb};
    use crate::math::consts::pi;
    use crate::radius::Radius;
    use dashu_float::Repr;
    use dashu_int::IBig;

    const REF_PREC: usize = 200;

    /// The same value as a real ball (for reference evaluation through the real kernels).
    fn refball(n: i64) -> Ball {
        Ball::from_repr(Repr::new(IBig::from(n), 0))
    }

    #[test]
    fn rotation_families() {
        // exact zeros
        assert_eq!(CBall::ZERO.sinh(200), CBall::ZERO);
        assert_eq!(CBall::ZERO.cosh(200), CBall::ONE);
        assert_eq!(CBall::ZERO.tanh(200), CBall::ZERO);
        assert_eq!(CBall::ZERO.asinh(200), CBall::ZERO);
        assert_eq!(CBall::ZERO.atanh(200), CBall::ZERO);
        // sinh(1) is exactly real; cosh(i) = cos(1) exactly real
        let s = icb(1, 0).sinh(200);
        assert!(s.im().is_zero());
        assert!(
            s.re()
                .contains_point(&refball(1).sinh(REF_PREC).into_midpoint())
        );
        let c = icb(0, 1).cosh(200);
        assert!(c.im().is_zero());
        assert!(
            c.re()
                .contains_point(&refball(1).cos(REF_PREC).into_midpoint())
        );
        // tanh(iy) is exactly imaginary: tanh(2i) = i·tan(2)
        let t = icb(0, 2).tanh(200);
        assert!(t.re().is_zero());
        assert!(
            t.im()
                .contains_point(&refball(2).tan(REF_PREC).into_midpoint())
        );
        // asinh(i) = i·asin(1) = iπ/2
        let a = CBall::I.asinh(200);
        assert!(a.re().is_zero());
        assert!(
            a.im()
                .contains_point(&pi(REF_PREC).mul_pow2(-1).into_midpoint())
        );
        // atanh(2) = ½·[ln 3 − ln(−1)] = 0.5493 − iπ/2 through atan's |y|>1 path
        let w = icb(2, 0).atanh(200);
        assert!(
            w.re()
                .contains_point(&refball(3).log(REF_PREC).mul_pow2(-1).into_midpoint())
        );
        // branch points: atanh(±1) diverges (atan's ±iπ/4 principal value does NOT extend here)
        assert_eq!(icb(1, 0).atanh(53), CBall::INDETERMINATE);
        assert_eq!(icb(-1, 0).atanh(53), CBall::INDETERMINATE);
        // a rectangle reaching ±1 through its radius as well
        assert_eq!(
            cb(
                Ball {
                    mid: Repr::one(),
                    rad: Radius::from_pow2(-3)
                },
                Ball::ZERO
            )
            .atanh(53),
            CBall::INDETERMINATE
        );
        // whole-plane input propagates
        assert_eq!(CBall::INDETERMINATE.sinh(53), CBall::INDETERMINATE);
    }

    #[test]
    fn acosh_branch_table() {
        // Regression (review fix 7): acosh(2) = +arcosh(2) — REAL POSITIVE, the −i rotation
        let z = icb(2, 0).acosh(200);
        assert!(z.im().is_zero());
        assert!(z.re().is_positive());
        assert!(
            z.re()
                .contains_point(&refball(2).acosh(REF_PREC).into_midpoint())
        );
        // acosh(−2) = arcosh(2) + iπ — the +i rotation
        let w = icb(-2, 0).acosh(200);
        assert!(
            w.re()
                .contains_point(&refball(2).acosh(REF_PREC).into_midpoint())
        );
        assert!(w.im().contains(&pi(REF_PREC)));
        // |x| < 1 real: acosh(x) = i·acos(x), purely imaginary with POSITIVE imaginary part
        let half = CBall::from_parts(Ball::from_repr(Repr::new(IBig::from(1), -1)), Ball::ZERO);
        let h = half.acosh(200);
        assert!(h.re().is_zero());
        assert!(h.im().is_positive());
        let half_ref = Ball::from_repr(Repr::new(IBig::from(1), -1));
        assert!(
            h.im()
                .contains_point(&half_ref.acos(REF_PREC).into_midpoint())
        );
        // acosh(1) = 0 exact
        assert_eq!(icb(1, 0).acosh(200), CBall::ZERO);
        // Im z < 0: negative imaginary side; Im z > 0: positive. (The radius must be small:
        // the composed acos amplifies by |w|⁻¹ ≈ 1/(2−√3) near z = 2.)
        let neg_im = Ball {
            mid: Repr::new(IBig::from(-1), -12),
            rad: Radius::from_pow2(-30),
        };
        let pos_im = neg_im.neg();
        let lo = cb(ball_mid(2, 0), neg_im).acosh(200);
        assert!(lo.im().is_negative());
        let hi = cb(ball_mid(2, 0), pos_im).acosh(200);
        assert!(hi.im().is_positive());
    }

    #[test]
    fn acosh_straddling_im_hull() {
        // Im straddles 0: both branches genuinely occur — the hull must contain BOTH the +i
        // and −i rotations (e.g. arcosh(2 + i·ε) ≈ 1.317 ± i·something → real part ≈ ±(the
        // imaginary of the other branch))
        let z = cb(
            ball_mid(2, 0),
            Ball {
                mid: Repr::zero(),
                rad: Radius::from_pow2(-4),
            },
        )
        .acosh(200);
        // acos(2) = i·arcosh(2), so the hull is re = [0 ± arcosh(2)], im ⊇ 0
        let acosh2 = refball(2).acosh(REF_PREC).into_midpoint();
        assert!(z.re().contains_point(&acosh2));
        assert!(z.re().contains_point(&-acosh2.clone()));
        assert!(z.im().contains_point(&Repr::zero()));
        // a real axis straddling the pivot x = 1: the inner acos meets the singular endpoint
        // through the straddling real sqrt — INDETERMINATE, consistent with the real acos gate
        let w = cb(
            Ball {
                mid: Repr::one(),
                rad: Radius::from_pow2(-3),
            },
            Ball::ZERO,
        )
        .acosh(200);
        assert_eq!(w, CBall::INDETERMINATE);
    }

    /// `[mid·2^exp ± 0]` — an exact dyadic ball.
    fn ball_mid(sig: i64, e: isize) -> Ball {
        Ball::from_repr(Repr::new(IBig::from(sig), e))
    }
}
