//! `is_probable_prime` — the three-tier dispatch.

use dashu_base::BitTest;
use dashu_int::{UBig, monty::MontgomeryRepr};

use crate::{lucas::strong_lucas_selfridge, miller_rabin::strong_miller_rabin};

/// The trial-division pre-filter: the 25 primes below 100.
pub(crate) const SMALL_PRIMES: [u64; 25] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
];

/// The Miller–Rabin bases that prove primality through 32 bits (Jaeschke 1993): the least
/// common strong pseudoprime to 2, 7 and 61 is 4 759 123 141, above 2³².
const BASES_32: [u64; 3] = [2, 7, 61];

/// The bases that prove it through 64 bits (Sinclair).
const BASES_64: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1795265022];

/// A sieve of Eratosthenes over `[0, limit]`: `true` exactly at the primes. Test-only —
/// the public segmented sieve is [`crate::primes::prime_segments`], and this stays as the
/// tests' independent second opinion.
#[cfg(test)]
pub(crate) fn sieve(limit: usize) -> Vec<bool> {
    let mut flags = vec![true; limit + 1];
    flags[0] = false;
    flags[1] = false;
    let mut p = 2usize;
    while p * p <= limit {
        if flags[p] {
            let mut m = p * p;
            while m <= limit {
                flags[m] = false;
                m += p;
            }
        }
        p += 1;
    }
    flags
}

/// Whether `n` is prime.
///
/// The verdict is *proven* through 64 bits and *probable* above, by three tiers:
///
/// - **Through 2³²**: strong Miller–Rabin with the bases 2, 7 and 61 — a proving set, the
///   least common strong pseudoprime being 4 759 123 141.
/// - **Through 2⁶⁴**: strong Miller–Rabin with the bases 2, 325, 9375, 28178, 450775,
///   9780504 and 1795265022 — a proving set.
/// - **Beyond**: the BPSW test — strong Miller–Rabin to base 2, then the strong
///   Lucas–Selfridge test. No composite passing both is known.
///
/// Trial division by the primes below 100 answers every small input. The test is
/// deterministic: an input always gets the same verdict.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::is_probable_prime;
/// assert!(!is_probable_prime(&UBig::from(0u8)));
/// assert!(!is_probable_prime(&UBig::from(1u8)));
/// assert!(is_probable_prime(&UBig::from(2u8)));
/// assert!(!is_probable_prime(&UBig::from(91u8))); // 7·13
///
/// // The largest prime below 2³², and the Mersenne prime 2⁶¹ − 1.
/// assert!(is_probable_prime(&((UBig::from(1u8) << 32) - UBig::from(5u8))));
/// assert!(is_probable_prime(&((UBig::from(1u8) << 61) - UBig::from(1u8))));
///
/// // Beyond 64 bits the verdict is BPSW's: 2⁸⁹ − 1 is a Mersenne prime, and the
/// // product of two large primes is rejected.
/// let m89 = (UBig::from(1u8) << 89) - UBig::from(1u8);
/// assert!(is_probable_prime(&m89));
/// assert!(!is_probable_prime(&(&m89 * &m89)));
/// ```
#[must_use]
pub fn is_probable_prime(n: &UBig) -> bool {
    if *n < UBig::from(2u8) {
        return false;
    }
    for &p in &SMALL_PRIMES {
        if *n == UBig::from(p) {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    is_probable_prime_sieved(n)
}

/// The Miller–Rabin and Lucas tiers for odd `n > 97` sharing no factor with the primes below
/// 100 — the trial division already done, by [`is_probable_prime`]'s own loop or by the
/// window sieve behind [`crate::next_prime`] / [`crate::prev_prime`], whose survivors it saves
/// from repeating it.
pub(crate) fn is_probable_prime_sieved(n: &UBig) -> bool {
    debug_assert!(
        *n > UBig::from(97u8) && n.bit(0) && SMALL_PRIMES[1..].iter().all(|&p| n % p != 0),
        "odd, above 97 and coprime to the primes below 100"
    );
    // n is odd and > 97, and above every base of its tier: below 100 on the 32-bit tier,
    // below 2³² on the others.
    let ring = MontgomeryRepr::new(n.clone());
    let n_minus_1 = n - UBig::from(1u8);
    let s = n_minus_1.trailing_zeros().expect("n is odd");
    let d = &n_minus_1 >> s;
    let passes = |bases: &[u64]| bases.iter().all(|&a| strong_miller_rabin(&ring, s, &d, a));
    if n.bit_len() <= 32 {
        passes(&BASES_32)
    } else if n.bit_len() <= 64 {
        passes(&BASES_64)
    } else {
        passes(&[2]) && strong_lucas_selfridge(&ring, n)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The tiers behind the trial division agree with the whole test on every odd value above
    /// 97 that survives it — the shape [`super::is_probable_prime_sieved`] receives.
    #[test]
    fn sieved_tiers_match_the_whole_test() {
        let flags = sieve(100_000);
        for (n, &is_p) in flags.iter().enumerate().skip(98) {
            if n % 2 == 1 && SMALL_PRIMES[1..].iter().all(|&p| n as u64 % p != 0) {
                assert_eq!(
                    is_probable_prime_sieved(&UBig::from(n as u64)),
                    is_p,
                    "the sieved tiers disagree with the sieve at {n}"
                );
            }
        }
    }

    /// The first odd prime at least `v` — the test vehicle for shaped composites.
    pub(crate) fn prime_near(v: u64) -> UBig {
        let mut p = v | 1;
        while !is_probable_prime(&UBig::from(p)) {
            p += 2;
        }
        UBig::from(p)
    }

    /// The first odd prime at least `v`, at any size.
    pub(crate) fn prime_near_big(v: &UBig) -> UBig {
        let mut p = if v.bit(0) {
            v.clone()
        } else {
            v + UBig::from(1u8)
        };
        while !is_probable_prime(&p) {
            p += 2u8;
        }
        p
    }

    #[test]
    fn matches_the_sieve_below_2_pow_20() {
        let flags = sieve(1 << 20);
        for (n, &is_p) in flags.iter().enumerate() {
            assert_eq!(
                is_probable_prime(&UBig::from(n as u64)),
                is_p,
                "is_probable_prime({n}) disagrees with the sieve"
            );
        }
    }

    /// The tiers are pinned at their edges: the largest primes of 32 and 64 bits are prime
    /// and the powers of two above them are not.
    ///
    /// Two composites pin the tier boundaries. 3 215 031 751 = 151·751·28 351, the least
    /// common strong pseudoprime to the bases 2, 3, 5 and 7, lies inside the 32-bit tier and
    /// falls there. 4 759 123 141, the least common one to 2, 7 and 61, sits just above
    /// 2³²: the three 32-bit bases pass it, and the seven-base tier that owns the range
    /// rejects it.
    #[test]
    fn tier_thresholds() {
        assert!(is_probable_prime(
            &((UBig::from(1u8) << 32) - UBig::from(5u8))
        ));
        assert!(is_probable_prime(
            &((UBig::from(1u8) << 64) - UBig::from(59u8))
        ));
        assert!(!is_probable_prime(&(UBig::from(1u8) << 32)));
        assert!(!is_probable_prime(&(UBig::from(1u8) << 64)));

        assert!(!is_probable_prime(&UBig::from(3_215_031_751u64)));
        let n = UBig::from(4_759_123_141u64);
        assert!(!is_probable_prime(&n));
        let n_minus_1 = &n - UBig::from(1u8);
        let s = n_minus_1.trailing_zeros().expect("n odd");
        let ring = MontgomeryRepr::new(n.clone());
        let d = &n_minus_1 >> s;
        for a in BASES_32 {
            assert!(strong_miller_rabin(&ring, s, &d, a), "base {a} rejects {n}");
        }
    }

    /// Neither half of BPSW suffices alone. The strong base-2 pseudoprimes 2047, 3277 and
    /// 4033 pass the Miller–Rabin kernel at base 2 and fail Lucas; the first strong Lucas
    /// pseudoprimes 5459, 5777, 10877 and 16109 pass the Lucas kernel and fail Miller–Rabin;
    /// the Carmichael numbers 561, 1105 and 1729 fail Lucas.
    #[test]
    fn neither_half_of_bpsw_suffices_alone() {
        let miller_rabin_base_2 = |n: &UBig| {
            let n_minus_1 = n - UBig::from(1u8);
            let s = n_minus_1.trailing_zeros().expect("n odd");
            strong_miller_rabin(&MontgomeryRepr::new(n.clone()), s, &(&n_minus_1 >> s), 2)
        };
        let lucas = |n: &UBig| strong_lucas_selfridge(&MontgomeryRepr::new(n.clone()), n);
        for n in [2047u32, 3277, 4033] {
            let n = UBig::from(n);
            assert!(miller_rabin_base_2(&n) && !lucas(&n), "{n}");
            assert!(!is_probable_prime(&n));
        }
        for n in [5459u32, 5777, 10877, 16109] {
            let n = UBig::from(n);
            assert!(!miller_rabin_base_2(&n) && lucas(&n), "{n}");
            assert!(!is_probable_prime(&n));
        }
        for n in [561u32, 1105, 1729] {
            assert!(!lucas(&UBig::from(n)), "{n}");
        }
    }

    /// The BPSW tier at size: the Mersenne primes 2⁸⁹ − 1, 2¹⁰⁷ − 1 and 2¹²⁷ − 1 are
    /// accepted; products of large primes, a large prime's square, and the composite next
    /// to a large prime are rejected.
    #[test]
    fn bpsw_tier() {
        let mersenne = |e: usize| (UBig::from(1u8) << e) - UBig::from(1u8);
        let (m61, m89, m107, m127) = (mersenne(61), mersenne(89), mersenne(107), mersenne(127));
        for m in [&m89, &m107, &m127] {
            assert!(is_probable_prime(m), "2^{} − 1", m.bit_len());
        }
        assert!(!is_probable_prime(&(&m89 * &m61)));
        assert!(!is_probable_prime(&(&m89 * &m89)));
        assert!(!is_probable_prime(&(&m127 * &m127)));

        // 10^30 + 57 is a prime beyond 64 bits; its neighbor 10^30 + 63 is composite.
        let ten = UBig::from(10u8);
        let (a, b) = (ten.pow(30) + 57u8, ten.pow(30) + 63u8);
        assert!(is_probable_prime(&a));
        assert!(!is_probable_prime(&b));
        assert!(!is_probable_prime(&(&a * &b)));
    }
}
