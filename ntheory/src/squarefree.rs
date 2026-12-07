//! `squarefree_part` and `is_squarefree` — the multiplicative structure behind `n = f²·d₀`.

use dashu_base::{DivRem, SquareRootRem};
use dashu_int::UBig;

use crate::factor::factor;

/// The smooth bound of the first phase: trial division by 2 and the odd numbers below it.
const SMOOTH_BOUND: u64 = 10_000;

/// The squarefree decomposition `n = f²·d₀` with `d₀` squarefree, as `(d₀, f)`.
///
/// Three phases, cheapest first:
///
/// 1. Trial division by 2 and the odd numbers below 10 000. Whether a divisor is prime does
///    not matter for correctness, only for speed. A residue that survives up to its own
///    square root is prime, and completes the answer on its own.
/// 2. A perfect-square residue is entirely the square factor. This is the shape of a
///    continued-fraction round trip — the discriminant is `f²·d₀` with `d₀`'s primes small —
///    so the answer completes in closed form at any size.
/// 3. A genuinely rough residue falls to [`factor`].
///
/// The result is deterministic: an input always yields the same decomposition.
///
/// # Panics
///
/// If `n` is zero, which has no squarefree decomposition.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::squarefree_part;
/// // 360 = 2³·3²·5 = 6²·10
/// assert_eq!(
///     squarefree_part(UBig::from(360u16)),
///     (UBig::from(10u8), UBig::from(6u8))
/// );
/// ```
#[must_use]
#[track_caller]
pub fn squarefree_part(n: UBig) -> (UBig, UBig) {
    assert!(
        !n.is_zero(),
        "squarefree_part: 0 has no squarefree decomposition"
    );
    let mut rest = n;
    let mut squarefree = UBig::ONE;
    let mut square = UBig::ONE;

    // Strip the powers of `p` out of `rest`: an odd exponent leaves one `p` in the squarefree
    // kernel, half of the exponent goes into the square factor.
    let mut strip = |rest: &mut UBig, p: u64| {
        let mut e = 0u32;
        while let (quotient, 0) = DivRem::div_rem(&*rest, p) {
            *rest = quotient;
            e += 1;
        }
        if e % 2 == 1 {
            squarefree *= p;
        }
        for _ in 0..e / 2 {
            square *= p;
        }
    };

    strip(&mut rest, 2);
    let mut p: u64 = 3;
    // Phase 1: the smooth primes (2 and the odds — primality of the divisor is not needed
    // for correctness, only for speed).
    while p < SMOOTH_BOUND && UBig::from(p * p) <= rest {
        strip(&mut rest, p);
        p += 2;
    }
    if UBig::from(p * p) > rest {
        // The classical termination: whatever survived is prime with exponent 1.
        if !rest.is_one() {
            squarefree *= rest;
        }
        return (squarefree, square);
    }
    // Phase 2: a perfect-square rough residue is entirely the square factor.
    let (rough_sqrt, rem) = rest.sqrt_rem();
    if rem.is_zero() {
        return (squarefree, square * rough_sqrt);
    }
    // Phase 3: genuinely rough — the factoring backend.
    for (p, e) in factor(&rest) {
        if e % 2 == 1 {
            squarefree *= &p;
        }
        for _ in 0..e / 2 {
            square *= &p;
        }
    }
    (squarefree, square)
}

/// Whether `n` is squarefree: divisible by no square but 1.
///
/// 1 is squarefree. Zero is not, by convention — it is divisible by every square.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::is_squarefree;
/// assert!(is_squarefree(&UBig::from(1u8)));
/// assert!(is_squarefree(&UBig::from(30u8))); // 2·3·5
/// assert!(!is_squarefree(&UBig::from(12u8))); // 2²·3
/// assert!(!is_squarefree(&UBig::from(0u8)));
/// ```
#[must_use]
pub fn is_squarefree(n: &UBig) -> bool {
    if n.is_zero() {
        return false;
    }
    squarefree_part(n.clone()).1.is_one()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::Xoshiro256PlusPlus};

    /// The deterministic test vehicle: the crate's own generator, from a seed.
    fn stream(seed: u64) -> impl FnMut() -> u64 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        move || rng.next_u64()
    }

    #[test]
    fn table() {
        assert_eq!(
            squarefree_part(UBig::from(2u8)),
            (UBig::from(2u8), UBig::from(1u8))
        );
        assert_eq!(
            squarefree_part(UBig::from(12u8)),
            (UBig::from(3u8), UBig::from(2u8))
        );
        assert_eq!(
            squarefree_part(UBig::from(49u8)),
            (UBig::from(1u8), UBig::from(7u8))
        );
        // 2³·3²·5 → f = 2·3, d₀ = 2·5
        assert_eq!(
            squarefree_part(UBig::from(360u16)),
            (UBig::from(10u8), UBig::from(6u8))
        );
        assert_eq!(
            squarefree_part(UBig::from(1u8)),
            (UBig::from(1u8), UBig::from(1u8))
        );
        assert_eq!(
            squarefree_part(UBig::from(8u8)),
            (UBig::from(2u8), UBig::from(2u8))
        );
    }

    /// Every input below 2¹⁶ against the definition: `f²·d₀ = n`, and `n` is squarefree
    /// exactly when no square below 2¹⁶ divides it.
    #[test]
    fn matches_the_definition_below_2_pow_16() {
        let limit = 1usize << 16;
        let mut squarefree = vec![true; limit];
        squarefree[0] = false;
        for p in 2..(1usize << 8) {
            for multiple in (p * p..limit).step_by(p * p) {
                squarefree[multiple] = false;
            }
        }
        for (n, &by_definition) in squarefree.iter().enumerate().skip(1) {
            let (d0, f) = squarefree_part(UBig::from(n as u32));
            assert_eq!(&f * &f * &d0, UBig::from(n as u32), "n = {n}");
            assert_eq!(
                is_squarefree(&UBig::from(n as u32)),
                by_definition,
                "n = {n}"
            );
        }
        assert!(!is_squarefree(&UBig::from(0u8)));
    }

    /// The shapes of the three phases at size. A prime survives intact. The continued-
    /// fraction round trip — a 40-digit square factor times a smooth kernel — completes in
    /// phase 2's closed form. A genuinely rough residue falls to the factoring backend.
    #[test]
    fn the_three_phases() {
        // Phase 1: the classical termination on a large prime.
        let (d0, f) = squarefree_part(UBig::from(1_000_003u32));
        assert_eq!((d0, f), (UBig::from(1_000_003u32), UBig::from(1u8)));

        // Phase 2: f²·6 with f = 10^40 + 7.
        let big_f = UBig::from(10u32).pow(40) + UBig::from(7u8);
        let (d0, f) = squarefree_part(&big_f * &big_f * 6u32);
        assert_eq!((d0, f), (UBig::from(6u32), big_f));

        // Phase 3: 998 009 and 999 983 are primes, so 998009²·999983 has one rough prime
        // of odd exponent and one of even.
        let (d0, f) = squarefree_part(
            UBig::from(998_009u64) * UBig::from(998_009u64) * UBig::from(999_983u64),
        );
        assert_eq!((d0, f), (UBig::from(999_983u64), UBig::from(998_009u64)));

        // A rough perfect square — phase 2 again, past the smooth bound.
        let p = UBig::from(999_999_937u64);
        assert_eq!(squarefree_part(&p * &p), (UBig::from(1u8), p));
    }

    /// Seeded inputs of both shapes: the identities `f²·d₀ = n` and `is_squarefree(d₀)`
    /// hold on each, and double runs are bit-identical.
    #[test]
    fn seeded_identities() {
        let mut next = stream(0x5A4EFE);
        let primes = [
            2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
        ];
        let mut cases = Vec::new();
        for _ in 0..40 {
            // The round-trip shape: a random square factor times a smooth kernel.
            let f = UBig::from(2u64 + next() % (1 << 40)) * UBig::from(2u64 + next() % (1 << 40));
            let mut kernel = UBig::ONE;
            for _ in 0..(1 + next() % 6) {
                kernel *= primes[(next() % primes.len() as u64) as usize];
            }
            cases.push(&f * &f * kernel);
            // The rough shape: a random square factor times an odd number past the smooth
            // bound — the number itself, or its square.
            let rough = UBig::from(10_019u64 + 2 * (next() % 4000));
            let kernel = if next() % 2 == 0 {
                rough.clone()
            } else {
                &rough * &rough
            };
            cases.push(&f * &f * kernel);
        }
        for n in &cases {
            let (d0, f) = squarefree_part(n.clone());
            let second = squarefree_part(n.clone());
            assert_eq!(
                (&d0, &f),
                (&second.0, &second.1),
                "not deterministic for n = {n}"
            );
            assert_eq!(&f * &f * &d0, *n, "n = {n}");
            assert!(is_squarefree(&d0), "d₀ = {d0} of n = {n}");
        }
    }

    #[test]
    #[should_panic(expected = "0 has no squarefree decomposition")]
    fn zero_panics() {
        drop(squarefree_part(UBig::from(0u8)));
    }
}
