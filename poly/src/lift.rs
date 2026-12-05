//! Rational lifting — Tier-3 glue (coefficient-specific traits implemented locally for
//! dashu's foreign types).
//!
//! [`CanLiftRational`] moves exact rational values into the coefficient rings that can hold
//! them: a `RatPoly` GCD result back into ℤ after clearing denominators, an exact rational
//! seed into `Poly<FBig>`. Deliberately **not** implemented for `IBig`: an integer ring only
//! embeds those rationals whose denominator is 1, and the trait's `Option` is for "this ring
//! cannot hold the value at all", not "this particular value happens to be non-integral" —
//! integer lifting stays with `From<IBig>`, which is infallible for every big-integer-derived
//! coefficient.

use dashu_ratio::{RBig, Relaxed};

/// Embed a rational coefficient exactly, if the target ring can hold it.
pub trait CanLiftRational: Sized {
    /// `Some(q)` embedded in the target ring, or `None` when the ring cannot represent `q`.
    fn from_rational(q: &RBig) -> Option<Self>;
}

impl CanLiftRational for RBig {
    fn from_rational(q: &RBig) -> Option<Self> {
        Some(q.clone())
    }
}

impl CanLiftRational for Relaxed {
    fn from_rational(q: &RBig) -> Option<Self> {
        Some(Self::from_parts(
            q.numerator().clone(),
            q.denominator().clone(),
        ))
    }
}

// The float-tier impls (FBig/CBig, converting at a per-call precision) arrive with Stage 17,
// where the precision parameter has a home.

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;

    #[test]
    fn rationals_lift_into_their_own_tiers() {
        let q = rbig!(3 / 4);
        assert_eq!(RBig::from_rational(&q), Some(rbig!(3 / 4)));
        let rel = Relaxed::from_rational(&q).unwrap();
        // Relaxed compares by canonical value.
        assert_eq!(rel.clone().canonicalize(), q);

        // Zero and negatives embed unchanged.
        assert_eq!(RBig::from_rational(&rbig!(-5)), Some(rbig!(-5)));
        assert!(RBig::from_rational(&RBig::ZERO).is_some());
    }
}
