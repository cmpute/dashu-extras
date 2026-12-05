//! The plan's appendix flow, verbatim — the acceptance test.
use dashu_quadratic::{
    EisensteinInt, GaussianInt, PeriodicContinuedFraction, QuadraticSurd, pell_fundamental,
};

#[test]
fn the_emphasized_flow() {
    // √2 and the golden ratio — canonical construction
    let sqrt2 = QuadraticSurd::sqrt_part(2);
    let phi = QuadraticSurd::new(1, 1, 5, 2); // (1 + √5)/2

    // THE feature: exact periodic continued fractions
    assert_eq!(sqrt2.to_continued_fraction().to_string(), "[1; (2)]");
    assert_eq!(phi.to_continued_fraction().to_string(), "[1; (1)]"); // purely periodic

    // the pre-period case, and a negative value
    assert_eq!(
        QuadraticSurd::new(1, 1, 3, 2)
            .to_continued_fraction()
            .to_string(),
        "[1; (2, 1)]"
    );
    assert_eq!(
        (-&sqrt2).to_continued_fraction().to_string(),
        "[-2; 1, 1, (2)]"
    );

    // exact convergents, forever: 1/1, 3/2, 7/5, 17/12, 41/29, … for √2
    let (p4, q4) = sqrt2.to_continued_fraction().nth_convergent(4);
    assert_eq!(p4.to_string(), "41");
    assert_eq!(q4.to_string(), "29");

    // the exact inverse — Lagrange's converse
    assert_eq!(
        "[2; (1, 1, 1, 4)]"
            .parse::<PeriodicContinuedFraction>()
            .unwrap()
            .to_surd(),
        QuadraticSurd::sqrt_part(7)
    );

    // Pell from the period: the Bhāskara solution of x² − 61·y² = 1
    assert_eq!(
        pell_fundamental(61.into()),
        Some((1766319049.into(), 226153980.into()))
    );

    // exact field arithmetic: 1/(1 + √2) = √2 − 1
    let one = QuadraticSurd::ONE;
    assert_eq!(
        one.clone() / (one.clone() + sqrt2.clone()),
        sqrt2.clone() - one.clone()
    );

    // is this surd a square in its own field?  (3 + 2√2) = (1 + √2)²
    // (The appendix's spelling compares the root against its own square — a typo; the
    // worked example this follows returns the root 1 + √2.)
    let s = QuadraticSurd::new(3, 2, 2, 1);
    assert_eq!(s.sqrt_in_field(), Some(one.clone() + sqrt2.clone()));
    assert_eq!((one + sqrt2.clone()).powi(2), s);

    // Gaussian integers: norm-Euclidean, canonical first-quadrant gcd
    let g = GaussianInt::new(3, 4).gcd(&GaussianInt::new(4, -3)); // associates!
    assert_eq!(g, GaussianInt::new(3, 4));
    assert!(GaussianInt::new(1, 1).is_prime());
    assert!(!GaussianInt::new(2, 0).is_prime()); // 2 = (1+i)(1−i)

    // Eisenstein integers: same generic machinery, hexagonal lattice, six units
    let e = EisensteinInt::new(3, 1); // 3 + ω, norm 7 — an Eisenstein prime
    assert!(e.is_prime());
    assert!(EisensteinInt::new(2, 0).is_prime()); // 2 ≡ 2 (mod 3): inert — a prime here!
    assert!(!EisensteinInt::new(7, 0).is_prime()); // 7 = (3+ω)(2−ω), splits
    assert_eq!(
        (EisensteinInt::new(3, 1)) * (EisensteinInt::new(2, -1)),
        EisensteinInt::new(7, 0)
    );
    // canonicalization rotates by units into the a > b ≥ 0 sector: 2−ω ↦ 3+2ω
    assert_eq!(
        EisensteinInt::new(2, -1).to_canonical_unit(),
        EisensteinInt::new(3, 2)
    );
}
