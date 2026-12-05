//! `rand` (0.10) integration: seeded-stream sampling of the crate's types — the fuzz
//! rig for downstream invariants.
//!
//! [`StandardUniform`] covers every [`QuadraticInteger<B>`](crate::QuadraticInteger)
//! (two machine-word coordinates — the base is a type parameter, so no configuration
//! is needed). The surds get **field-parameterized** distributions instead: a field is
//! a parameter, not a default — [`UniformSurd`] samples `(p, q, r)` uniformly in a
//! bound over a caller-chosen radicand, [`UniformComplexSurd`] its `d < 0` twin, both
//! through the canonicalizing constructors (a zero surd numerator may collapse the
//! value to a rational — that is the sampler's documented shape, not a defect).
//!
//! # Examples
//!
//! ```
//! use dashu_quadratic::{GaussianInt, third_party::rand::UniformSurd};
//! use rand::rngs::SmallRng;
//! use rand::distr::{Distribution, StandardUniform};
//! use rand::{RngExt, SeedableRng};
//!
//! let mut rng = SmallRng::seed_from_u64(42);
//! // A random Gaussian integer — coordinates uniform over the machine words.
//! let z: GaussianInt = rng.random();
//! // Random surds in ℚ(√7): p, q ∈ [−10⁶, 10⁶], r ∈ [1, 10⁶], canonicalized.
//! let d = UniformSurd { radicand: 7, mag: 1_000_000 };
//! let s = d.sample(&mut rng);
//! // Seeded streams are reproducible: a fresh seed draws the same pair again.
//! let mut rng2 = SmallRng::seed_from_u64(42);
//! let z2: GaussianInt = rng2.random();
//! let s2 = d.sample(&mut rng2);
//! assert_eq!((z, s), (z2, s2));
//! ```

use rand::distr::{Distribution, StandardUniform};
use rand::{Rng, RngExt};

use crate::bases::QuadraticBase;
use crate::csurd::ComplexQuadraticSurd;
use crate::quad_int::QuadraticInteger;
use crate::surd::QuadraticSurd;
use dashu_int::IBig;

impl<B: QuadraticBase> Distribution<QuadraticInteger<B>> for StandardUniform {
    /// Random coordinates: two independent machine-word integers (`i64` uniforms).
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> QuadraticInteger<B> {
        let a: i64 = rng.random();
        let b: i64 = rng.random();
        QuadraticInteger::from_coords(IBig::from(a), IBig::from(b))
    }
}

/// A field-parameterized uniform surd sampler: `p`, `q` uniform in `[-mag, mag]` and
/// `r` uniform in `[1, mag]` over the fixed radicand — canonicalized through
/// [`QuadraticSurd::new`] (the squarefree reduction may move parts; a zero `q`
/// collapses the value to a rational).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UniformSurd {
    /// The radicand `d > 1` of the field ℚ(√d) — any shape; `new` reduces it.
    pub radicand: i64,
    /// The coordinate bound (also the denominator bound).
    pub mag: i64,
}

impl Distribution<QuadraticSurd> for UniformSurd {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> QuadraticSurd {
        QuadraticSurd::new(
            rng.random_range(-self.mag..=self.mag),
            rng.random_range(-self.mag..=self.mag),
            self.radicand,
            rng.random_range(1..=self.mag),
        )
    }
}

/// The `d < 0` twin of [`UniformSurd`] over [`ComplexQuadraticSurd`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct UniformComplexSurd {
    /// The radicand `d < 0` of the field ℚ(√d).
    pub radicand: i64,
    /// The coordinate bound (also the denominator bound).
    pub mag: i64,
}

impl Distribution<ComplexQuadraticSurd> for UniformComplexSurd {
    fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> ComplexQuadraticSurd {
        ComplexQuadraticSurd::new(
            rng.random_range(-self.mag..=self.mag),
            rng.random_range(-self.mag..=self.mag),
            self.radicand,
            rng.random_range(1..=self.mag),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EisensteinInt, Tau7Int};
    use rand::SeedableRng;
    use rand::rngs::SmallRng;

    /// Seeded streams reproduce bit-identically, and the samples are *useful*: the
    /// Euclidean property holds on sampled pairs, and same-field surd arithmetic
    /// satisfies its identities — the distributions are drop-in fuzz rigs.
    #[test]
    fn seeded_streams_reproduce_and_samples_are_sound() {
        let mut rng = SmallRng::seed_from_u64(0x5EED);
        let mut rng2 = SmallRng::seed_from_u64(0x5EED);

        // The integer rings: coordinates uniform, div_rem sound on sampled pairs.
        for _ in 0..25 {
            let z: crate::GaussianInt = rng.random();
            let w: crate::GaussianInt = rng.random();
            let z2: crate::GaussianInt = rng2.random();
            let w2: crate::GaussianInt = rng2.random();
            assert_eq!((z.clone(), w.clone()), (z2, w2), "streams diverged");
            if !w.is_zero() {
                let (q, r) = z.div_rem(&w);
                assert!(r.norm() < w.norm());
                assert_eq!(&q * &w + &r, z);
            }
        }
        // Both streams advance identically (same draws from both).
        let _: EisensteinInt = rng.random();
        let _: EisensteinInt = rng2.random();
        let _: Tau7Int = rng.random();
        let _: Tau7Int = rng2.random();

        // The surds, both sides: identity-checked same-field arithmetic.
        let d = UniformSurd {
            radicand: 12, // non-squarefree on purpose — exercises the reduction
            mag: 10_000,
        };
        let dc = UniformComplexSurd {
            radicand: -12,
            mag: 10_000,
        };
        for _ in 0..25 {
            let a = d.sample(&mut rng);
            let b = d.sample(&mut rng);
            let a2 = d.sample(&mut rng2);
            let b2 = d.sample(&mut rng2);
            assert_eq!((a.clone(), b.clone()), (a2, b2), "streams diverged");
            // Same field (or rational collapse): distributivity over the samples.
            let c = d.sample(&mut rng);
            let c2 = d.sample(&mut rng2);
            assert_eq!(c.clone(), c2, "streams diverged");
            assert_eq!(&a * &(&b + &c), &(&a * &b) + &(&a * &c));
            assert_eq!((&a * &b).norm(), a.norm() * b.norm());

            let x = dc.sample(&mut rng);
            let x2 = dc.sample(&mut rng2);
            assert_eq!(x.clone(), x2, "streams diverged");
            assert_eq!(&x * &x.conjugate(), ComplexQuadraticSurd::from(x.norm()));
            let y = dc.sample(&mut rng);
            let y2 = dc.sample(&mut rng2);
            assert_eq!(y.clone(), y2, "streams diverged");
            let _ = y;
        }
    }

    /// The documented collapse: a zero surd numerator yields a rational sometimes —
    /// and the sampler still lands in the field otherwise.
    #[test]
    fn sampler_shapes() {
        let mut rng = SmallRng::seed_from_u64(7);
        let d = UniformSurd {
            radicand: 7,
            mag: 50,
        };
        let mut irrationals = 0;
        for _ in 0..200 {
            let s = d.sample(&mut rng);
            assert!(s.is_rational() || s.field() == &IBig::from(7));
            if !s.is_rational() {
                irrationals += 1;
            }
        }
        assert!(irrationals > 100, "only {irrationals} irrational samples");
    }
}
