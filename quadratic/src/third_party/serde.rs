//! `serde` integration: serialization of the crate's value types.
//!
//! Every type serializes as its **canonical data** in plain tuple form — the surds as
//! `(p, q, d, r)`, the integer rings as `(a, b)`, the continued fraction as
//! `(prefix, period)` — and deserialization re-runs the constructors, so what
//! round-trips is the *value under the canonical invariants*, never a byte image: a
//! payload with a non-canonical shape (say `√4`) comes back as its canonical value
//! (`2`), and a genuinely malformed one (a zero or negative denominator, a real
//! radicand where the complex type demands a negative) is an error, not a panic.

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::bases::QuadraticBase;
use crate::cf::PeriodicContinuedFraction;
use crate::csurd::ComplexQuadraticSurd;
use crate::forms::QuadraticForm;
use crate::quad_int::QuadraticInteger;
use crate::surd::QuadraticSurd;
use dashu_base::{Gcd, Sign};
use dashu_int::IBig;

impl Serialize for QuadraticForm {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (a, b, c) = self.to_parts();
        (a, b, c).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for QuadraticForm {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (a, b, c): (IBig, IBig, IBig) = Deserialize::deserialize(deserializer)?;
        // The constructor's panics, error-shaped: positive definite and primitive (the
        // discriminant is derived, and reduction re-runs on the way in).
        let d = &b * &b - ((&a * &c) << 2usize);
        if a.sign() != Sign::Positive || d.sign() != Sign::Negative {
            return Err(D::Error::custom(
                "QuadraticForm: the form must be positive definite",
            ));
        }
        if !IBig::from(Gcd::gcd(Gcd::gcd(&a, &b), &c)).is_one() {
            return Err(D::Error::custom(
                "QuadraticForm: the form must be primitive",
            ));
        }
        Ok(QuadraticForm::new(a, b, c))
    }
}

impl Serialize for QuadraticSurd {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (p, q, d, r) = self.to_parts();
        (p, q, d, r).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for QuadraticSurd {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (p, q, d, r): (IBig, IBig, IBig, IBig) = Deserialize::deserialize(deserializer)?;
        // Explicit comparisons — dashu's two-valued sign counts zero as positive, so
        // `sign() != Negative` would not catch a zero denominator.
        if r.clone() <= IBig::ZERO {
            return Err(D::Error::custom(
                "QuadraticSurd: the denominator must be positive",
            ));
        }
        if d.clone() <= IBig::ZERO {
            return Err(D::Error::custom(
                "QuadraticSurd: the radicand must be positive",
            ));
        }
        Ok(QuadraticSurd::new(p, q, d, r))
    }
}

impl Serialize for ComplexQuadraticSurd {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (p, q, d, r) = self.to_parts();
        (p, q, d, r).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ComplexQuadraticSurd {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (p, q, d, r): (IBig, IBig, IBig, IBig) = Deserialize::deserialize(deserializer)?;
        if r.clone() <= IBig::ZERO {
            return Err(D::Error::custom(
                "ComplexQuadraticSurd: the denominator must be positive",
            ));
        }
        if !q.is_zero() && d.sign() != Sign::Negative {
            return Err(D::Error::custom(
                "ComplexQuadraticSurd: the radicand must be negative when the surd \
                 numerator is nonzero",
            ));
        }
        Ok(ComplexQuadraticSurd::new(p, q, d, r))
    }
}

impl<B: QuadraticBase> Serialize for QuadraticInteger<B> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let (a, b) = self.coords();
        (a, b).serialize(serializer)
    }
}

impl<'de, B: QuadraticBase> Deserialize<'de> for QuadraticInteger<B> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (a, b): (IBig, IBig) = Deserialize::deserialize(deserializer)?;
        Ok(QuadraticInteger::from_coords(a, b))
    }
}

impl Serialize for PeriodicContinuedFraction {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (self.prefix(), self.period()).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PeriodicContinuedFraction {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (prefix, period): (Vec<IBig>, Vec<IBig>) = Deserialize::deserialize(deserializer)?;
        // The constructor's validation (assertion-shaped there), error-shaped here.
        if prefix.is_empty() {
            return Err(D::Error::custom(
                "PeriodicContinuedFraction: prefix must hold a₀",
            ));
        }
        if prefix.iter().skip(1).any(|a| *a < IBig::ONE) {
            return Err(D::Error::custom(
                "PeriodicContinuedFraction: entries after a₀ must be ≥ 1",
            ));
        }
        if period.iter().any(|b| *b < IBig::ONE) {
            return Err(D::Error::custom(
                "PeriodicContinuedFraction: period entries must be ≥ 1",
            ));
        }
        Ok(PeriodicContinuedFraction { prefix, period })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EisensteinInt, GaussianInt};
    use dashu_macros::ibig;

    /// The JSON round trip, value-exact, for every type.
    #[test]
    fn json_round_trips() {
        let surds = [
            QuadraticSurd::sqrt_part(2),
            QuadraticSurd::new(1, 1, 5, 2),
            QuadraticSurd::from(ibig!(-7)),
        ];
        for s in &surds {
            let j = serde_json::to_string(s).unwrap();
            assert_eq!(
                serde_json::from_str::<QuadraticSurd>(&j).unwrap(),
                *s,
                "{j}"
            );
        }
        let csurds = [
            ComplexQuadraticSurd::sqrt_part(-1),
            ComplexQuadraticSurd::new(1, 1, -7, 2),
            ComplexQuadraticSurd::from(ibig!(9)),
        ];
        for s in &csurds {
            let j = serde_json::to_string(s).unwrap();
            assert_eq!(
                serde_json::from_str::<ComplexQuadraticSurd>(&j).unwrap(),
                *s,
                "{j}"
            );
        }
        // The integer rings (both classic bases) and the continued fraction.
        let z = GaussianInt::new(3, 4);
        let j = serde_json::to_string(&z).unwrap();
        assert_eq!(serde_json::from_str::<GaussianInt>(&j).unwrap(), z);
        let e = EisensteinInt::new(2, -1);
        let j = serde_json::to_string(&e).unwrap();
        assert_eq!(serde_json::from_str::<EisensteinInt>(&j).unwrap(), e);
        let cf = "[1; (2)]".parse::<PeriodicContinuedFraction>().unwrap();
        let j = serde_json::to_string(&cf).unwrap();
        assert_eq!(
            serde_json::from_str::<PeriodicContinuedFraction>(&j).unwrap(),
            cf
        );
        // The binary quadratic forms: the reduced triple round-trips.
        let forms = [QuadraticForm::principal(-23), QuadraticForm::new(13, 9, 2)];
        for f in &forms {
            let j = serde_json::to_string(f).unwrap();
            assert_eq!(
                serde_json::from_str::<QuadraticForm>(&j).unwrap(),
                *f,
                "{j}"
            );
        }
    }

    /// Deserialization canonicalizes (a non-canonical payload is its *value*) and
    /// rejects the malformed shapes with errors, never panics.
    #[test]
    fn deserialization_validates() {
        // IBig's human-readable form is a *string*, so JSON payloads are string tuples.
        // Non-canonical but legal: √4 comes back as the rational 2.
        let s: QuadraticSurd = serde_json::from_str("[\"0\", \"1\", \"4\", \"1\"]").unwrap();
        assert_eq!(s, QuadraticSurd::from(2));
        // Malformed: zero/negative denominators, a real radicand in the complex type.
        assert!(serde_json::from_str::<QuadraticSurd>("[\"1\", \"1\", \"2\", \"0\"]").is_err());
        assert!(serde_json::from_str::<QuadraticSurd>("[\"1\", \"1\", \"2\", \"-2\"]").is_err());
        assert!(serde_json::from_str::<QuadraticSurd>("[\"1\", \"1\", \"-2\", \"1\"]").is_err());
        assert!(
            serde_json::from_str::<ComplexQuadraticSurd>("[\"1\", \"1\", \"2\", \"1\"]").is_err()
        );
        assert!(
            serde_json::from_str::<ComplexQuadraticSurd>("[\"1\", \"1\", \"-2\", \"0\"]").is_err()
        );
        // A zero q ignores the radicand's shape in both types.
        let s: ComplexQuadraticSurd =
            serde_json::from_str("[\"3\", \"0\", \"-3\", \"1\"]").unwrap();
        assert_eq!(s, ComplexQuadraticSurd::from(3));
        // The CF constructor's validation, error-shaped here (never a panic).
        assert!(serde_json::from_str::<PeriodicContinuedFraction>("[[\"0\", \"0\"], []]").is_err());
        assert!(serde_json::from_str::<PeriodicContinuedFraction>("[[\"1\"], [\"0\"]]").is_err());
        // The empty prefix is malformed; the bare a₀ prefix is fine.
        assert!(serde_json::from_str::<PeriodicContinuedFraction>("[[], []]").is_err());
        assert!(serde_json::from_str::<PeriodicContinuedFraction>("[[\"0\"], []]").is_ok());
        // The forms: an unreduced payload comes back reduced (construction is reduction);
        // the malformed shapes — indefinite, negative-leading, non-primitive — are errors.
        let f: QuadraticForm = serde_json::from_str("[\"13\", \"9\", \"2\"]").unwrap();
        assert_eq!(f.to_parts(), (&ibig!(2), &ibig!(-1), &ibig!(3)));
        assert!(serde_json::from_str::<QuadraticForm>("[\"1\", \"2\", \"1\"]").is_err());
        assert!(serde_json::from_str::<QuadraticForm>("[\"-2\", \"1\", \"3\"]").is_err());
        assert!(serde_json::from_str::<QuadraticForm>("[\"2\", \"0\", \"2\"]").is_err());
    }
}
