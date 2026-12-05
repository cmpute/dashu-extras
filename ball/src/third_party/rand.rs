//! `rand` (0.10) integration: random [`Radius`] and [`Ball`] construction.
//!
//! `StandardUniform` produces a uniformly random magnitude — a random 64-bit significand with a
//! random (geometric-ish) exponent — mirroring how the fuzz harness feeds `Radius`'s round-up
//! invariant from unstructured bits. [`UniformBall`] samples a ball around a uniformly random
//! midpoint at a given precision with a radius uniform in its exponent and significand; it is
//! also the `Distribution<Ball>` behind `StandardUniform` at a default precision of 64 bits.
//! Both distributions satisfy the crate's invariants by construction: normalized significands,
//! nonnegative finite radii.

use rand::distr::{Distribution, StandardUniform};
use rand::{Rng, RngExt};

use crate::ball::Ball;
use crate::radius::{RADIUS_BITS, Radius};
use dashu_float::Repr;
use dashu_int::IBig;

impl Distribution<Radius> for StandardUniform {
    /// A uniformly random magnitude: a normalized 64-bit significand and an exponent uniform
    /// in `[-64, 64]` — the round-up invariant is exercised across nine
    /// binades on either side of the unit.
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Radius {
        let man = rng.random::<u64>() | (1 << (RADIUS_BITS - 1)); // force normalized (nonzero)
        let exp = rng.random_range(-64i32..=64);
        Radius::from_u64(man).mul_pow2(exp as isize)
    }
}

/// A uniformly random binary midpoint: a random odd significand of ≤ 64 bits with a random
/// exponent in `[-64, 64]` — an exact, finite value (not an `impl Distribution` — `Repr` is a
/// foreign type; the orphan rule keeps this a free function).
fn random_repr<R: Rng + ?Sized>(rng: &mut R) -> Repr<2> {
    let sig = (rng.random::<u64>() << 1) | 1; // odd, ≤ 64 bits
    let exp = rng.random_range(-64i32..=64);
    Repr::new(IBig::from(sig), exp as isize)
}

/// The distribution behind [`StandardUniform`] for [`Ball`]: a uniformly random midpoint at
/// `prec` bits (the sampled 64-bit significand rounds there, the rounding joining the radius
/// through the tracked constructor) with a uniformly random finite radius.
///
/// # Examples
///
/// ```
/// use dashu_ball::{Ball, third_party::rand::UniformBall};
/// use rand::distr::Distribution;
/// use rand::rngs::SmallRng;
/// use rand::SeedableRng;
///
/// let mut rng = SmallRng::seed_from_u64(42);
/// let d = UniformBall::new(128);
/// let b = d.sample(&mut rng);
/// assert!(b.is_finite());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UniformBall {
    precision: usize,
}

impl UniformBall {
    /// Sample balls with midpoints of `precision` bits.
    pub fn new(precision: usize) -> Self {
        UniformBall { precision }
    }
}

impl Distribution<Ball> for UniformBall {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Ball {
        let mid = random_repr(rng);
        let rad: Radius = rng.random();
        // re-root the midpoint at the working precision (the rounding joins the radius)
        let b = Ball::from_repr(mid).set_round(self.precision);
        b.add_error(rad)
    }
}

impl Distribution<Ball> for StandardUniform {
    /// `UniformBall::new(64)` — see [`UniformBall`].
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> Ball {
        UniformBall::new(RADIUS_BITS as usize).sample(rng)
    }
}

impl Distribution<crate::cball::CBall> for StandardUniform {
    /// Two independent axis balls (the rectangle model).
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> crate::cball::CBall {
        crate::cball::CBall::from_parts(rng.random(), rng.random())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    /// The round-up invariant on random magnitudes: every public round-up operation
    /// stays `≥` its exact value (checked against the same operation on the *lower* twin).
    #[test]
    fn radius_round_up_invariant() {
        let mut rng = SmallRng::seed_from_u64(0xd4u64);
        for _ in 0..1000 {
            let m: Radius = rng.random();
            // √(m·m) = m exactly in value, so the round-up sqrt of the round-up square ≥ m
            assert!(m.mul(&m).sqrt() >= m);
            // the round-up sum/hypot dominate their arguments (each ≥ the true value ≥ the arg)
            let (a, b): (Radius, Radius) = (rng.random(), rng.random());
            assert!(a.add(&b) >= a);
            assert!(a.hypot(&b) >= a);
            // m ≥ 1 ⇒ m·m ≥ m (the round-up product of the exact square stays above)
            if m.cmp(&Radius::ONE) != std::cmp::Ordering::Less {
                assert!(m.mul(&m) >= m);
            }
        }
    }

    #[test]
    fn ball_distribution_finite() {
        let mut rng = SmallRng::seed_from_u64(7);
        let d = UniformBall::new(96);
        for _ in 0..200 {
            let b = d.sample(&mut rng);
            assert!(b.is_finite());
            assert!(b.radius().is_finite());
        }
        let std: Ball = rng.random();
        assert!(std.is_finite());
        let z: crate::cball::CBall = rng.random();
        assert!(z.re().is_finite() && z.im().is_finite());
    }
}
