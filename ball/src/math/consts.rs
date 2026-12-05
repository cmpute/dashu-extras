//! Computed mathematical constants — thin rigorous wrappers over `dashu-float`'s constant
//! kernels (Stage 9, as amended): float computes the midpoint (Chudnovsky π, factorial-series
//! *e*, Gourdon–Sebah ln 2 / ln 10), and ball supplies the rigorous radius — zero for a kernel
//! result that reports itself exact, one ulp of the midpoint otherwise (the kernel guarantees a
//! sub-half-ulp rounding, so a full ulp is a sound bound). Derived constants (`sqrt_pi`,
//! `log_sqrt_2pi`) compose the base ones through the verified ball ops.
//!
//! Each constant is a plain function recomputing on every call — no cache (the Stage 9
//! decision): callers reusing a constant at a fixed precision should store the returned ball
//! themselves.
//!
//! The constants `dashu-float` does not kernel — Euler's γ, Catalan's G, Khinchin's K,
//! Glaisher–Kinkelin's A, and Apery's ζ(3) — are deferred to Phase 2, where the
//! special-function machinery (digamma/zeta) they are instances of lands (the Stage 9 scope
//! amendment).

use crate::ball::{Ball, ulp_radius};
use dashu_base::Approximation::{self, Exact, Inexact};
use dashu_float::math::cache::ConstCache;
use dashu_float::{Context, FBig, round::mode::Zero};

/// Packs a constant kernel result into a ball: an exact value keeps radius `0`; an inexact one
/// takes its own ulp (kernel rounding errors are sub-half-ulp, so the full ulp is sound).
fn wrap<E>(v: Approximation<FBig<Zero, 2>, E>, prec: usize) -> Ball {
    match v {
        Exact(f) => Ball::from_repr(f.into_repr()),
        Inexact(f, _) => {
            let mid = f.into_repr();
            let rad = ulp_radius(&mid, prec);
            Ball { mid, rad }
        }
    }
}

/// π at `prec` midpoint bits, via `dashu-float`'s Chudnovsky kernel (binary splitting,
/// ~14.18 decimal digits per term).
///
/// # Examples
///
/// ```
/// use dashu_ball::{Ball, pi};
///
/// let p = pi(53);
/// assert!(p.contains(&Ball::from_f64(3.141592653589793)));
/// assert!(p.radius().to_f64() < 1e-15); // ≲ 2^-53
/// ```
pub fn pi(prec: usize) -> Ball {
    wrap(Context::<Zero>::new(prec).pi::<2>(None), prec)
}

/// *e* = Σ 1/k! at `prec` midpoint bits, via `dashu-float`'s binary-splitting factorial series.
pub fn e(prec: usize) -> Ball {
    wrap(Context::<Zero>::new(prec).e::<2>(), prec)
}

/// ln 2 at `prec` midpoint bits, via `dashu-float`'s Gourdon–Sebah atanh series
/// (`4·L(6) + 2·L(99)`). The kernel returns an unflagged value, so the radius is one ulp.
pub fn log2(prec: usize) -> Ball {
    let mid = ConstCache::new().ln2::<2, Zero>(prec).into_repr();
    let rad = ulp_radius(&mid, prec);
    Ball { mid, rad }
}

/// ln 10 at `prec` midpoint bits, via `dashu-float`'s atanh series
/// (`12·L(6) + 6·L(99) + 2·L(9)`). One-ulp radius, as for [`log2`].
pub fn log10(prec: usize) -> Ball {
    let mid = ConstCache::new().ln10::<2, Zero>(prec).into_repr();
    let rad = ulp_radius(&mid, prec);
    Ball { mid, rad }
}

/// √π at `prec` midpoint bits — [`pi`] composed with [`Ball::sqrt`].
pub fn sqrt_pi(prec: usize) -> Ball {
    pi(prec + 4).sqrt(prec)
}

/// ln √(2π) = (ln 2 + ln π)/2 at `prec` midpoint bits — [`log2`] and [`pi`] composed with
/// [`Ball::log`].
pub fn log_sqrt_2pi(prec: usize) -> Ball {
    log2(prec + 4)
        .add(&pi(prec + 4).log(prec + 4), prec + 4)
        .mul_pow2(-1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Radius;

    #[test]
    // the decimal literals below are *reference values* (f64-rounded π/e/ln2/ln10), not the
    // stdlib constants clippy wants substituted
    #[allow(clippy::approx_constant)]
    fn constants_enclose_kernel_references() {
        // the reference is the same kernel evaluated at 2× the bits — the prec-ball must
        // enclose a value within 2^(-2·prec) of the true constant
        assert!(pi(100).contains_point(FBig::<Zero, 2>::pi(200).repr()));
        assert!(e(100).contains_point(FBig::<Zero, 2>::e(200).repr()));
        assert!(log2(100).contains_point(ConstCache::new().ln2::<2, Zero>(200).repr()));
        assert!(log10(100).contains_point(ConstCache::new().ln10::<2, Zero>(200).repr()));
        // sanity against decimal literals — and rejection of a wrong value
        assert!(pi(53).contains(&Ball::from_f64(3.141592653589793)));
        assert!(!pi(100).contains(&Ball::from_f64(3.141592653589793)));
        assert!(e(53).contains(&Ball::from_f64(2.718281828459045)));
        assert!(log2(53).contains(&Ball::from_f64(0.6931471805599453)));
        assert!(log10(53).contains(&Ball::from_f64(2.302585092994046)));
    }

    #[test]
    fn constants_are_prec_bit_accurate() {
        // radius ≲ 2^-(prec − 4): the kernel rounds to prec bits (plus slack)
        let rad_max = Radius::from_pow2(-96);
        assert!(pi(100).rad < rad_max);
        assert!(e(100).rad < rad_max);
        assert!(log2(100).rad < rad_max);
        assert!(log10(100).rad < rad_max);
        // accuracy scales with prec
        assert!(pi(200).rad < pi(100).rad);
        assert!(e(200).rad < e(100).rad);
    }

    #[test]
    fn derived_constants() {
        // √π = 1.7724538509055… ; ln√(2π) = 0.91893853320467… (an f64 literal only carries
        // ~2^-62 of truth, so the literal-containment checks run at prec 40, radius ≈ 2^-42;
        // the 200-bit kernel references carry the high-precision check)
        let sp = sqrt_pi(40);
        assert!(sp.contains(&Ball::from_f64(1.7724538509055159)));
        assert!(sqrt_pi(100).contains_point(FBig::<Zero, 2>::pi(200).sqrt().repr()));
        let ls = log_sqrt_2pi(40);
        assert!(ls.contains(&Ball::from_f64(0.9189385332046727)));
        assert!(log_sqrt_2pi(100).rad < Radius::from_pow2(-90));
    }
}
