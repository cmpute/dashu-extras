//! `factor` — the canonical prime factorization, and the engines behind it.

use dashu_base::{BitTest, SquareRootRem};
use dashu_int::{UBig, Word};
use rand::{Rng, SeedableRng, rngs::Xoshiro256PlusPlus};

use crate::primality::{SMALL_PRIMES, is_probable_prime};
use crate::rho::pollard_rho_split;
use crate::siqs::siqs_split;

/// The size from which a composite cofactor goes to the quadratic sieve instead of
/// Pollard's rho. Rho's cost follows the smallest prime factor — about its square root — and
/// the sieve's follows the cofactor's own size. Measured on twin-prime semiprimes, the two
/// cross near 64 bits: at 18 digits rho takes 0.15 ms against the sieve's 0.8 ms, at 21
/// digits 6 ms against 1 ms.
const SIQS_MIN_BITS: usize = 64;

/// The canonical prime factorization of `n`: the primes ascending, each with its positive
/// exponent, their product being `n`. `factor(1)` is the empty vector.
///
/// The primes below 100 are divided out first. Each remaining cofactor is certified prime by
/// [`is_probable_prime`] and split by its root when it is a perfect power; otherwise the
/// engine is chosen by the cofactor's size — [`factor_siqs`]'s quadratic sieve from 64 bits
/// (about 20 digits) up, [`factor_rho`]'s Pollard-rho below.
///
/// The result is deterministic: an input always yields the same factorization.
///
/// # Panics
///
/// If `n` is zero, which has no prime factorization.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::factor;
/// assert!(factor(&UBig::from(1u8)).is_empty());
/// // 360 = 2³·3²·5
/// assert_eq!(
///     factor(&UBig::from(360u16)),
///     [(UBig::from(2u8), 3), (UBig::from(3u8), 2), (UBig::from(5u8), 1)]
/// );
/// ```
#[must_use]
#[track_caller]
pub fn factor(n: &UBig) -> Vec<(UBig, u32)> {
    assert!(!n.is_zero(), "factor: 0 has no prime factorization");
    let (found, rest) = trial_divide(n, Some(97));
    finish(found, rest, |m| {
        if m.bit_len() >= SIQS_MIN_BITS {
            siqs_split(m, &mut seeded_from(m))
        } else {
            rho_split(m)
        }
    })
}

/// The canonical prime factorization of `n` by trial division alone: `2`, then the odd
/// numbers, each divided out completely, up to the square root of the residue. Every divisor
/// met on the way is prime (a composite has lost its prime factors to earlier candidates),
/// and the residue that survives its own square root is prime. `factor(1)` is the empty
/// vector.
///
/// The cost follows the smallest prime factor `p` — about `√p` divisions — whatever the other
/// factors are: the engine for smooth numbers, and not one for a large prime factor.
///
/// The result is deterministic: an input always yields the same factorization.
///
/// # Panics
///
/// If `n` is zero, which has no prime factorization.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::factor_td;
/// // 30! = 2²⁶·3¹⁴·5⁷·7⁴·11²·13²·17·19·23·29
/// let n = (2..=30u32).map(UBig::from).product::<UBig>();
/// assert_eq!(
///     factor_td(&n),
///     [
///         (UBig::from(2u8), 26),
///         (UBig::from(3u8), 14),
///         (UBig::from(5u8), 7),
///         (UBig::from(7u8), 4),
///         (UBig::from(11u8), 2),
///         (UBig::from(13u8), 2),
///         (UBig::from(17u8), 1),
///         (UBig::from(19u8), 1),
///         (UBig::from(23u8), 1),
///         (UBig::from(29u8), 1)
///     ]
/// );
/// ```
#[must_use]
#[track_caller]
pub fn factor_td(n: &UBig) -> Vec<(UBig, u32)> {
    assert!(!n.is_zero(), "factor_td: 0 has no prime factorization");
    let (mut out, rest) = trial_divide(n, None);
    if !rest.is_one() {
        out.push((rest, 1));
    }
    out
}

/// The canonical prime factorization of `n`, every composite cofactor split by Brent's
/// Pollard-rho: [`factor`]'s pipeline with rho at every split.
///
/// The primes below 100 are divided out first; each remaining cofactor is certified prime by
/// [`is_probable_prime`], split by its root when it is a perfect power, or split by the rho
/// engine (Brent's cycle search with batched gcds, seeded from the value itself).
///
/// Rho's cost follows the smallest prime factor — about its square root: the engine for a
/// cofactor with a moderately sized factor. Two large factors are the sieve's case,
/// [`factor_siqs`].
///
/// The result is deterministic: an input always yields the same factorization.
///
/// # Panics
///
/// If `n` is zero, which has no prime factorization.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::factor_rho;
/// // 999 999 937 and 999 999 893 are primes.
/// assert_eq!(
///     factor_rho(&(UBig::from(999_999_937u64) * UBig::from(999_999_893u64))),
///     [(UBig::from(999_999_893u64), 1), (UBig::from(999_999_937u64), 1)]
/// );
/// ```
#[must_use]
#[track_caller]
pub fn factor_rho(n: &UBig) -> Vec<(UBig, u32)> {
    assert!(!n.is_zero(), "factor_rho: 0 has no prime factorization");
    let (found, rest) = trial_divide(n, Some(97));
    finish(found, rest, rho_split)
}

/// The canonical prime factorization of `n`, every composite cofactor split by the
/// self-initializing quadratic sieve: [`factor`]'s pipeline with the sieve at every split.
///
/// The primes below 100 are divided out first; each remaining cofactor is certified prime by
/// [`is_probable_prime`], split by its root when it is a perfect power (a prime power has no
/// nontrivial congruence of squares), or split by the sieve — factor base, polynomial groups,
/// a logarithm sieve with single large primes, Gaussian elimination over 𝔽₂, and
/// `gcd(X − Y, n)`.
///
/// The sieve's cost follows the cofactor's own size, not its smallest prime factor: the
/// engine for two large factors, where [`factor_rho`]'s `O(√p)` is hopeless. Below about 20
/// digits the factor base and the linear algebra dominate and rho is faster — [`factor`]
/// makes that choice by size.
///
/// The engine is single-threaded with a dense elimination: about 0.6 s for a 50-digit
/// semiprime of twin primes, 8 s at 60 digits and 140 s at 70, in a release build.
///
/// The result is deterministic: an input always yields the same factorization.
///
/// # Panics
///
/// If `n` is zero, which has no prime factorization.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::factor_siqs;
/// // 999 999 999 999 989 and 1 000 000 000 000 037 are primes.
/// assert_eq!(
///     factor_siqs(&(UBig::from(999_999_999_999_989u64) * UBig::from(1_000_000_000_000_037u64))),
///     [
///         (UBig::from(999_999_999_999_989u64), 1),
///         (UBig::from(1_000_000_000_000_037u64), 1)
///     ]
/// );
/// ```
#[must_use]
#[track_caller]
pub fn factor_siqs(n: &UBig) -> Vec<(UBig, u32)> {
    assert!(!n.is_zero(), "factor_siqs: 0 has no prime factorization");
    let (found, rest) = trial_divide(n, Some(97));
    finish(found, rest, |m| siqs_split(m, &mut seeded_from(m)))
}

/// The generator behind the deterministic entry points: seeded from the cofactor itself, so
/// that the same value always meets the same rho constants and the same polynomial groups.
fn seeded_from(m: &UBig) -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(m % u64::MAX)
}

/// [`pollard_rho_split`] with the constants drawn from a generator seeded by `n`, until one
/// of them splits — the rho of [`factor`] and [`factor_rho`], where `finish` hands over a
/// composite that rho can split.
pub(crate) fn rho_split(n: &UBig) -> UBig {
    let mut rng = seeded_from(n);
    loop {
        // Never 0: the squaring map is not a random walk, and its cycles are not rho's.
        if let Some(d) = pollard_rho_split(n, rng.next_u64() | 1) {
            return d;
        }
    }
}

/// Trial division: the primes below 100, then the odd numbers from 101 — each divided out
/// completely — up to `limit`, or up to the square root of the residue when `limit` is
/// `None`. Returns the divisors found (ascending, with their exponents) and the residue.
///
/// Every divisor found is prime. A residue left by a finite limit has no prime factor up to
/// it; one left by the square-root limit is 1 or prime.
fn trial_divide(n: &UBig, limit: Option<u64>) -> (Vec<(UBig, u32)>, UBig) {
    let mut rest = n.clone();
    let mut found: Vec<(UBig, u32)> = Vec::new();
    let mut record = |rest: &mut UBig, p: u64| {
        let e = strip_word(rest, p);
        if e > 0 {
            found.push((UBig::from(p), e));
        }
    };
    for &p in &SMALL_PRIMES {
        record(&mut rest, p);
    }
    let mut d = 101u64;
    loop {
        match limit {
            Some(l) if d > l => break,
            None if !square_at_most(&rest, d) => break,
            _ => {}
        }
        record(&mut rest, d);
        d += 2;
    }
    (found, rest)
}

/// Divides `p` out of `rest` completely, returning the exponent (0 when `p` does not divide).
pub(crate) fn strip_word(rest: &mut UBig, p: u64) -> u32 {
    // `remove_word` probes divisibility read-only and divides in place by Hensel 2-adic exact
    // division — nothing is stored on an inexact division (`div_rem_assign` stores a quotient).
    debug_assert!(!rest.is_zero() && p > 1);
    u32::try_from(
        rest.remove_word(p as Word)
            .expect("rest and p are nonzero, p > 1"),
    )
    .expect("an exponent below 2³²")
}

/// The odd perfect power `m = rᵏ` with `k ≥ 3`, as `(r, k)` for the least such `k`.
fn perfect_odd_power(m: &UBig) -> Option<(UBig, usize)> {
    // An odd `k`-th power of an integer above 1 has more than `k` bits.
    (3..)
        .step_by(2)
        .take_while(|&k| k <= m.bit_len())
        .find_map(|k| {
            let root = m.nth_root(k);
            (root.pow(k) == *m).then_some((root, k))
        })
}

/// Whether `d² ≤ rest` — a word comparison whenever the residue fits in two words.
fn square_at_most(rest: &UBig, d: u64) -> bool {
    match u128::try_from(rest) {
        Ok(r) => (d as u128) * (d as u128) <= r,
        Err(_) => true,
    }
}

/// The work stack behind the engines: each cofactor is certified prime, split by its integer
/// root when it is a perfect power (rho and the sieve are hopeless on a large square, squares
/// are exactly what even exponents produce, and a prime power is beyond every congruence of
/// squares), or split by `split`. The primes the stack yields are merged with the ones
/// already in `out`.
fn finish(
    mut out: Vec<(UBig, u32)>,
    rest: UBig,
    split: impl Fn(&UBig) -> UBig,
) -> Vec<(UBig, u32)> {
    let mut stack: Vec<UBig> = Vec::new();
    if !rest.is_one() {
        stack.push(rest);
    }
    while let Some(m) = stack.pop() {
        if is_probable_prime(&m) {
            out.push((m, 1));
            continue;
        }
        let (root, rem) = m.sqrt_rem();
        if rem.is_zero() {
            stack.push(root.clone());
            stack.push(root);
            continue;
        }
        // No engine working through a congruence of squares can split a prime power —
        // `X² ≡ Y² (mod p^k)` forces `X ≡ ±Y (mod p^k)` — so an odd perfect power goes by
        // its integer root too.
        if let Some((root, exponent)) = perfect_odd_power(&m) {
            for _ in 0..exponent {
                stack.push(root.clone());
            }
            continue;
        }
        let d = split(&m);
        stack.push(d.clone());
        stack.push(&m / &d);
    }
    out.sort();
    let mut merged: Vec<(UBig, u32)> = Vec::new();
    for (p, e) in out {
        match merged.last_mut() {
            Some(last) if last.0 == p => last.1 += e,
            _ => merged.push((p, e)),
        }
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primality::tests::prime_near;

    /// The deterministic test vehicle: the crate's own generator, from a seed.
    fn stream(seed: u64) -> impl FnMut() -> u64 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        move || rng.next_u64()
    }

    /// A factorization is checked in full: the primes are prime and strictly ascending, the
    /// exponents positive, and the product is `n`.
    fn check(n: &UBig, f: &[(UBig, u32)]) {
        let mut prod = UBig::ONE;
        for (p, e) in f {
            assert!(is_probable_prime(p), "{p} is not prime (in {n})");
            assert!(*e > 0, "{p} has exponent {e} (in {n})");
            for _ in 0..*e {
                prod *= p;
            }
        }
        assert_eq!(&prod, n, "the factors do not multiply back");
        for w in f.windows(2) {
            assert!(w[0].0 < w[1].0, "not ascending: {f:?}");
        }
    }

    #[test]
    fn matches_the_product_below_2_pow_16() {
        // Every input in a range, checked in full.
        for n in 1..=1u32 << 16 {
            let n = UBig::from(n);
            check(&n, &factor(&n));
        }
    }

    #[test]
    fn round_trips_and_is_deterministic() {
        // Seeded composites — semiprimes with 8–9-digit and 12-digit factors, the rho
        // regime — factor back exactly, and double runs are bit-identical.
        let mut next = stream(0xFAC70F);
        let mut cases = vec![
            UBig::from(2u64 * 2 * 2 * 3 * 5 * 5 * 97 * 97), // 5 645 400 = 2³·3·5²·97²
            UBig::from(999_999_937u64) * UBig::from(999_999_893u64), // two 9-digit primes
            prime_near(1_000_000_000_000u64) * prime_near(1_000_000_000_000 + (1 << 20)),
        ];
        for _ in 0..10 {
            let a = prime_near(100_000_007 + next() % 900_000_000);
            let b = prime_near(100_000_007 + next() % 900_000_000);
            cases.push(&a * &b);
        }
        for n in &cases {
            let f1 = factor(n);
            let f2 = factor(n);
            assert_eq!(f1, f2, "factorization is not deterministic");
            check(n, &f1);
        }
    }

    /// The shapes the stack loop is built for: pure powers of a prime split as squares all
    /// the way down, and a large prime's square — on which rho alone would not terminate in
    /// practice — is split by the integer root.
    #[test]
    fn squares_split_by_the_root() {
        assert_eq!(factor(&UBig::from(3u8).pow(9)), [(UBig::from(3u8), 9)]);

        for p in [999_999_937u64, 1_000_000_007] {
            let p = UBig::from(p);
            let n = &p * &p;
            assert_eq!(factor(&n), [(p.clone(), 2)]);
            let n = &n * &n; // p⁴
            assert_eq!(factor(&n), [(p.clone(), 4)]);
            let n = &n * &p * &p * &p * &p; // p⁸
            assert_eq!(factor(&n), [(p, 8)]);
        }
        // A Mersenne prime's square, and 2⁶¹ − 1 itself.
        let m61 = (UBig::from(1u8) << 61) - UBig::from(1u8);
        assert_eq!(factor(&m61), [(m61.clone(), 1)]);
        assert_eq!(factor(&(&m61 * &m61)), [(m61, 2)]);
    }

    /// An odd perfect power splits by its root too — on every engine: a prime's cube, fifth
    /// and ninth power, and a semiprime's cube. (A prime power has no nontrivial congruence
    /// of squares, so the sieve alone could never split one.)
    #[test]
    fn odd_powers_split_by_the_root() {
        let p = prime_near(1_000_003u64);
        for e in [3usize, 5, 7, 9] {
            assert_eq!(factor(&p.pow(e)), [(p.clone(), e as u32)]);
            assert_eq!(factor_rho(&p.pow(e)), [(p.clone(), e as u32)]);
            assert_eq!(factor_siqs(&p.pow(e)), [(p.clone(), e as u32)]);
        }
        let q = prime_near(1_000_099u64);
        assert_eq!(factor(&(&p * &q).pow(3)), [(p.clone(), 3), (q.clone(), 3)]);
        // The least odd exponent is reported: `r⁹ = (r³)³`.
        assert_eq!(perfect_odd_power(&p.pow(9)), Some((p.pow(3), 3)));
        assert_eq!(perfect_odd_power(&(&p * &q)), None);
        assert_eq!(perfect_odd_power(&p), None);
    }

    /// A large prime times a rho-sized one: the large cofactor is certified by the BPSW tier.
    #[test]
    fn large_cofactor_certified_by_bpsw() {
        let big = UBig::from(10u8).pow(30) + 57u8; // prime
        let small = UBig::from(999_999_999_989u64); // prime
        assert_eq!(factor(&(&big * &small)), [(small, 1), (big, 1)]);
    }

    #[test]
    fn degenerate_shapes() {
        assert!(factor(&UBig::from(1u8)).is_empty());
        assert_eq!(factor(&UBig::from(97u8)), vec![(UBig::from(97u8), 1)]);
        assert_eq!(
            factor(&(UBig::from(1u8) << 100)),
            vec![(UBig::from(2u8), 100)]
        );
        // 2⁶⁴ − 1 = (2³² − 1)(2³² + 1) = 3·5·17·257·65537·641·6700417
        assert_eq!(
            factor(&UBig::from(u64::MAX)),
            [
                (UBig::from(3u8), 1),
                (UBig::from(5u8), 1),
                (UBig::from(17u8), 1),
                (UBig::from(257u16), 1),
                (UBig::from(641u16), 1),
                (UBig::from(65_537u32), 1),
                (UBig::from(6_700_417u64), 1)
            ]
        );
    }

    #[test]
    #[should_panic(expected = "0 has no prime factorization")]
    fn zero_panics() {
        drop(factor(&UBig::from(0u8)));
    }

    /// Trial division alone: a large power of a small prime, a prime (certified by its own
    /// square root), a prime below 100, and a residue that is 1. Every input below 2²⁰
    /// against `factor`.
    #[test]
    fn trial_division_alone() {
        assert_eq!(
            factor_td(&(UBig::from(1u8) << 100)),
            vec![(UBig::from(2u8), 100)]
        );
        assert_eq!(factor_td(&UBig::from(97u8)), vec![(UBig::from(97u8), 1)]);
        assert_eq!(factor_td(&UBig::from(1u8)), vec![]);
        assert_eq!(
            factor_td(&UBig::from(360u16)),
            [
                (UBig::from(2u8), 3),
                (UBig::from(3u8), 2),
                (UBig::from(5u8), 1)
            ]
        );
        let big_prime = prime_near(1u64 << 19);
        assert_eq!(factor_td(&big_prime), [(big_prime, 1)]);
        for n in 1..=1u32 << 20 {
            let n = UBig::from(n);
            assert_eq!(factor_td(&n), factor(&n), "n = {n}");
        }
    }

    /// The bounded kernel's contract: the primes below 100 divided out with their exponents,
    /// and a residue free of them.
    #[test]
    fn bounded_trial_division() {
        // 2³·3²·5·97²·101·103
        let n = UBig::from(2u64 * 2 * 2 * 3 * 3 * 5 * 97 * 97)
            * UBig::from(101u32)
            * UBig::from(103u32);
        let (found, rest) = trial_divide(&n, Some(97));
        assert_eq!(
            found,
            [
                (UBig::from(2u8), 3),
                (UBig::from(3u8), 2),
                (UBig::from(5u8), 1),
                (UBig::from(97u8), 2)
            ]
        );
        assert_eq!(rest, UBig::from(101u32) * UBig::from(103u32));
        for &p in &SMALL_PRIMES {
            assert_ne!(&rest % p, 0, "{p} still divides the residue");
        }
        // The unbounded kernel stops at the residue's square root: 103 is left — a prime.
        let (found, rest) = trial_divide(&n, None);
        assert_eq!(found.last(), Some(&(UBig::from(101u8), 1)));
        assert_eq!(rest, UBig::from(103u8));
        let n = UBig::from(999_999_937u64) * UBig::from(97u8);
        let (found, rest) = trial_divide(&n, None);
        assert_eq!(found, vec![(UBig::from(97u8), 1)]);
        assert_eq!(rest, UBig::from(999_999_937u64));
    }

    /// `factor_rho` is `factor` with rho at every split: the two agree on every input in a
    /// range, on the shaped composites, and on seeded ones in the rho regime — and the run
    /// is bit-identical twice.
    #[test]
    fn factor_rho_matches_factor() {
        for n in 1..=1u32 << 16 {
            let n = UBig::from(n);
            assert_eq!(factor_rho(&n), factor(&n), "n = {n}");
        }
        let mut next = stream(0x47_4F_4C_44);
        let mut cases =
            vec![UBig::from(2u64).pow(40) * UBig::from(97u32) * prime_near(10u64.pow(9))];
        for _ in 0..10 {
            cases.push(
                prime_near(10u64.pow(8) + next() % 900_000_000)
                    * prime_near(10u64.pow(8) + next() % 900_000_000),
            );
        }
        for n in &cases {
            let f1 = factor_rho(n);
            assert_eq!(f1, factor_rho(n), "not deterministic for n = {n}");
            assert_eq!(f1, factor(n), "n = {n}");
            check(n, &f1);
        }
        assert!(factor_rho(&UBig::from(1u8)).is_empty());
        assert_eq!(factor_rho(&UBig::from(97u8)), vec![(UBig::from(97u8), 1)]);
    }

    #[test]
    #[should_panic(expected = "0 has no prime factorization")]
    fn factor_td_zero_panics() {
        drop(factor_td(&UBig::from(0u8)));
    }

    #[test]
    #[should_panic(expected = "0 has no prime factorization")]
    fn factor_rho_zero_panics() {
        drop(factor_rho(&UBig::from(0u8)));
    }

    /// `factor_siqs` is `factor` with the sieve at every split: the two agree on the odd
    /// composites of a stretch, on the degenerate shapes, and on seeded semiprimes of the
    /// sieve's regime — and the run is bit-identical twice.
    #[test]
    fn factor_siqs_matches_factor() {
        let mut next = stream(0x53_49_51_53);
        // The odd composites past 100 in a stretch — every one goes through the sieve.
        let mut cases: Vec<UBig> = (101 * 103..101 * 103 + 600)
            .filter(|v| v % 2 == 1)
            .map(|v| UBig::from(v as u32))
            .collect();
        for _ in 0..6 {
            let a = prime_near(10u64.pow(14) + next() % 800_000_000_000_000);
            let b = prime_near(10u64.pow(14) + next() % 800_000_000_000_000);
            cases.push(&a * &b);
        }
        for n in &cases {
            let f1 = factor_siqs(n);
            assert_eq!(f1, factor_siqs(n), "not deterministic for n = {n}");
            assert_eq!(f1, factor(n), "n = {n}");
            check(n, &f1);
        }
        assert!(factor_siqs(&UBig::from(1u8)).is_empty());
        assert_eq!(factor_siqs(&UBig::from(97u8)), vec![(UBig::from(97u8), 1)]);
        assert_eq!(
            factor_siqs(&(UBig::from(1u8) << 20)),
            vec![(UBig::from(2u8), 20)]
        );
        assert_eq!(factor_siqs(&UBig::from(3u8).pow(9)), [(UBig::from(3u8), 9)]);
    }

    /// The size dispatch: from `SIQS_MIN_BITS` a cofactor goes to the sieve, below it to rho.
    #[test]
    fn factor_dispatches_by_size() {
        let twins = |v: u64| {
            let p = prime_near(v);
            let q = prime_near(u64::try_from(&p).expect("a small prime") + 2);
            &p * &q
        };
        let large = twins(1u64 << 52);
        assert!(large.bit_len() >= SIQS_MIN_BITS, "{} bits", large.bit_len());
        assert_eq!(factor(&large), factor_siqs(&large));
        let small = twins(1u64 << 30);
        assert!(small.bit_len() < SIQS_MIN_BITS, "{} bits", small.bit_len());
        assert_eq!(factor(&small), factor_rho(&small));
        // At the crossover itself: twins just above 2³² give 64 or 65 bits, just below 2³¹
        // give 62 or 63.
        let at = twins(1u64 << 32);
        assert!(at.bit_len() >= SIQS_MIN_BITS, "{} bits", at.bit_len());
        let under = twins(1u64 << 31);
        assert!(under.bit_len() < SIQS_MIN_BITS, "{} bits", under.bit_len());
    }

    #[test]
    #[should_panic(expected = "0 has no prime factorization")]
    fn factor_siqs_zero_panics() {
        drop(factor_siqs(&UBig::from(0u8)));
    }
}
