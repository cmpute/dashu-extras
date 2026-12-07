//! One strong Miller–Rabin round.

use dashu_int::{UBig, monty::MontgomeryRepr};

/// Whether `n` is a strong probable prime to base `a`, for odd `n` with `n − 1 = d·2^s`
/// (`d` odd): `a^d ≡ ±1 (mod n)`, or `a^(d·2^r) ≡ −1 (mod n)` for some `0 < r < s`.
///
/// The caller guarantees `2 ≤ a < n`. A base that shares a prime factor with `n` keeps the
/// power sequence at `0` modulo that factor, so the sequence never reaches `±1 (mod n)`: the
/// round reports composite — the correct verdict for every composite `n`, and a prime `n`
/// has no factor in common with a smaller base.
pub(crate) fn strong_miller_rabin(ring: &MontgomeryRepr, s: usize, d: &UBig, a: u64) -> bool {
    let one = ring.reduce(1u8);
    let minus_one = -one.clone();
    let mut x = ring.reduce(a).pow(d);
    if x == one || x == minus_one {
        return true;
    }
    for _ in 1..s {
        x = x.sqr();
        if x == minus_one {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One round with the decomposition the dispatch computes: `n − 1 = d·2^s`.
    fn round(n: &UBig, a: u64) -> bool {
        let n_minus_1 = n - UBig::from(1u8);
        let s = n_minus_1.trailing_zeros().expect("n odd");
        strong_miller_rabin(&MontgomeryRepr::new(n.clone()), s, &(&n_minus_1 >> s), a)
    }

    #[test]
    fn primes_pass_every_base() {
        // A prime is a strong probable prime to every base below it.
        let flags = crate::primality::sieve(2000);
        for (p, &is_p) in flags.iter().enumerate() {
            if is_p {
                for a in 2..p as u64 {
                    assert!(round(&UBig::from(p as u64), a), "prime {p} failed base {a}");
                }
            }
        }
    }

    #[test]
    fn the_first_base_2_pseudoprimes() {
        // The odd composites passing base 2 below 100 000 start 2047 = 23·89, 3277 = 29·113,
        // 4033 = 37·109, 4681 = 31·151 (the sieve is the second opinion).
        let limit = 100_000u64;
        let flags = crate::primality::sieve(limit as usize);
        let mut fooled = Vec::new();
        for n in (3..=limit).step_by(2) {
            let passes = round(&UBig::from(n), 2);
            assert!(!flags[n as usize] || passes, "prime {n} failed base 2");
            if passes && !flags[n as usize] {
                fooled.push(n);
            }
        }
        assert!(fooled.starts_with(&[2047, 3277, 4033, 4681]), "{fooled:?}");
    }
}
