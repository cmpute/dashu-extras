//! The strong Lucas probable-prime test, with Selfridge's method-A parameters.

use dashu_base::{BitTest, Gcd, SquareRootRem};
use dashu_int::{UBig, monty::MontgomeryRepr};
use num_modular::ModularSymbols;

/// The backstop of the parameter search. An input meets its `D` among the first few
/// candidates in practice; the limit keeps the search — and with it the whole test — total
/// on every input, reporting composite when it is reached.
const D_SEARCH_LIMIT: u64 = 10_000_000;

/// Whether `n` passes the strong Lucas test with Selfridge's method-A parameters: the first
/// `D ≡ 1 (mod 4)` in `5, −7, 9, −11, …` with `(D/n) = −1`, with `P = 1` and `Q = (1 − D)/4`,
/// and the strong condition on `U_d`, `V_{d·2^r}` for `n + 1 = d·2^s`.
///
/// `n` is odd and at least 3. Every prime passes.
///
/// The sequence itself is [`MontgomeryRepr::lucas_uv`]'s: `(D/n) = −1` makes `D` a unit, so
/// dashu-int runs it as a V-chain — one scratch allocation for the whole ladder, `P` and `Q`
/// multiplied as plain small integers — recovering `U_d` through `D⁻¹` at the end. The
/// strong condition needs only the `s` doublings of `V` past index `d`, and `s` is small.
pub(crate) fn strong_lucas_selfridge(ring: &MontgomeryRepr, n: &UBig) -> bool {
    // A perfect square is composite, and no `D` has Jacobi symbol −1 modulo it: the search
    // would run to its limit.
    if n.sqrt_rem().1.is_zero() {
        return false;
    }
    let Some((_d, q)) = method_a_parameters(n) else {
        return false;
    };

    // n + 1 = d·2^s with d odd. |Q| = |(1 − D)/4| ≤ D_SEARCH_LIMIT/4, well inside i32.
    let n_plus_1 = n + UBig::from(1u8);
    let s = n_plus_1.trailing_zeros().expect("n is odd");
    let d_odd = &n_plus_1 >> s;
    let (u, mut v, mut qk) = ring.lucas_uv(1, q as i32, &d_odd);

    // The strong condition: U_d ≡ 0, or V_{d·2^r} ≡ 0 for some 0 ≤ r < s.
    if u.is_zero() {
        return true;
    }
    for _ in 0..s {
        if v.is_zero() {
            return true;
        }
        // V_{2k} = V_k² − 2Q^k, and Q ← Q². The square of Q must be taken before `dbl`
        // consumes it.
        let qk_squared = qk.sqr();
        v = v.sqr() - qk.dbl();
        qk = qk_squared;
    }
    false
}

/// Selfridge's method-A parameters `(D, Q)` for odd `n ≥ 3`: the first `D ≡ 1 (mod 4)` in
/// `5, −7, 9, −11, …` with `(D/n) = −1`, and `Q = (1 − D)/4`.
///
/// `None` when a `D` turns up a proper factor of `n` (`(D/n) = 0` while `n ∤ D`) — a
/// composite verdict — or when the limit is reached, which is reported the same way.
fn method_a_parameters(n: &UBig) -> Option<(i64, i64)> {
    // (−D/n) = (−1/n)·(D/n), and (−1/n) = −1 exactly for n ≡ 3 (mod 4).
    let minus_one_over_n: i8 = if n.bit(1) { -1 } else { 1 };
    let (mut d_abs, mut negative) = (5u64, false);
    loop {
        let jacobi = UBig::from(d_abs).checked_jacobi(n).expect("n is odd");
        let signed = if negative {
            minus_one_over_n * jacobi
        } else {
            jacobi
        };
        if signed == -1 {
            let d = if negative {
                -(d_abs as i64)
            } else {
                d_abs as i64
            };
            return Some((d, (1 - d) / 4));
        }
        if signed == 0 && Gcd::gcd(&UBig::from(d_abs), n) < *n {
            return None;
        }
        if d_abs > D_SEARCH_LIMIT {
            return None;
        }
        d_abs += 2;
        negative = !negative;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel on its own, with the ring the dispatch builds.
    fn lucas(n: u64) -> bool {
        let n = UBig::from(n);
        strong_lucas_selfridge(&MontgomeryRepr::new(n.clone()), &n)
    }

    /// `(U_k, V_k, Q^k)` against the linear recurrences — the independent second opinion:
    /// `U₀ = 0`, `U₁ = 1`, `V₀ = 2`, `V₁ = P`, and `X_{k+1} = P·X_k − Q·X_{k−1}`. The `Q`
    /// values whose discriminant shares a factor with the modulus exercise the (U, V)
    /// ladder fallback; the rest run the V-chain.
    #[test]
    fn sequence_matches_the_linear_recurrences() {
        for n in [101u64, 1001, 9973, 1_000_003] {
            let ring = MontgomeryRepr::new(UBig::from(n));
            for q in [-7i64, -2, -1, 1, 2, 3, 10] {
                // The recurrences in plain residue arithmetic: (cur − Q·prev) mod n.
                let q_mod = q.rem_euclid(n as i64) as u64;
                let step = |cur: u64, prev: u64| -> u64 {
                    ((cur as u128 + (n - q_mod) as u128 * prev as u128) % n as u128) as u64
                };
                let (mut u_prev, mut u) = (0, 1);
                let (mut v_prev, mut v) = (2 % n, 1);
                let mut qk = q_mod;
                for k in 1..=150u64 {
                    let (lu, lv, lq) = ring.lucas_uv(1, q as i32, &UBig::from(k));
                    assert_eq!(
                        (lu.residue(), lv.residue(), lq.residue()),
                        (UBig::from(u), UBig::from(v), UBig::from(qk)),
                        "U_{k}, V_{k}, Q^{k} modulo {n} with Q = {q}"
                    );
                    (u_prev, u) = (u, step(u, u_prev));
                    (v_prev, v) = (v, step(v, v_prev));
                    qk = qk * q_mod % n;
                }
            }
        }
    }

    /// Every odd prime below 100 000 passes, and exactly twelve odd composites pass — the
    /// strong Lucas pseudoprimes of the method-A parameters, all twelve below 100 000 (the
    /// sieve is the second opinion on which numbers are composite).
    #[test]
    fn primes_pass_and_the_pseudoprimes_are_the_known_twelve() {
        let limit = 100_000u64;
        let flags = crate::primality::sieve(limit as usize);
        let mut passed = Vec::new();
        for n in (3..=limit).step_by(2) {
            assert!(
                !flags[n as usize] || lucas(n),
                "prime {n} failed the Lucas test"
            );
            if !flags[n as usize] && lucas(n) {
                passed.push(n);
            }
        }
        assert_eq!(
            passed,
            [
                5459, 5777, 10877, 16109, 18971, 22499, 24569, 25199, 40309, 58519, 75077, 97439
            ]
        );
    }

    /// The Mersenne primes 2⁶¹ − 1 and 2⁸⁹ − 1 pass — the V-chain and the strong condition
    /// at size.
    #[test]
    fn large_primes_pass() {
        for e in [61usize, 89] {
            let m = (UBig::from(1u8) << e) - UBig::from(1u8);
            assert!(
                strong_lucas_selfridge(&MontgomeryRepr::new(m.clone()), &m),
                "2^{e} − 1"
            );
        }
    }

    /// Composites the Lucas half must reject: the Carmichael numbers that fool Fermat tests
    /// (561, 1105, 1729), the strong base-2 pseudoprimes (2047, 3277, 4033), and squares —
    /// a large prime's square among them, answered by the up-front check instead of a
    /// search to the limit.
    #[test]
    fn composites_fail() {
        for c in [561u64, 1105, 1729, 2047, 3277, 4033, 9, 121] {
            assert!(!lucas(c), "{c}");
        }
        let m89 = (UBig::from(1u8) << 89) - UBig::from(1u8);
        assert!(!strong_lucas_selfridge(
            &MontgomeryRepr::new(&m89 * &m89),
            &(&m89 * &m89)
        ));
    }

    /// The three properties of the Jacobi symbol the parameter search relies on, pinned
    /// against `dashu-int`'s powering: `None` exactly for an even modulus, `Some(0)` exactly
    /// when the numerator shares a factor with the modulus, and Euler's criterion
    /// `(a/p) ≡ a^((p−1)/2)` on odd primes.
    #[test]
    fn jacobi_contract() {
        for n in [2u8, 4, 6, 8, 100] {
            assert_eq!(
                UBig::from(3u8).checked_jacobi(&UBig::from(n)),
                None,
                "n = {n}"
            );
        }
        for n in [3u8, 5, 9, 15] {
            assert!(
                UBig::from(3u8).checked_jacobi(&UBig::from(n)).is_some(),
                "n = {n}"
            );
        }
        assert_eq!(UBig::from(6u8).checked_jacobi(&UBig::from(9u8)), Some(0));
        assert_eq!(UBig::from(0u8).checked_jacobi(&UBig::from(9u8)), Some(0));
        assert_eq!(UBig::from(5u8).checked_jacobi(&UBig::from(9u8)), Some(1));
        assert_eq!(UBig::from(2u8).checked_jacobi(&UBig::from(3u8)), Some(-1));

        for p in [101u64, 103, 107, 109, 113, 997, 1009] {
            let p = UBig::from(p);
            let ring = MontgomeryRepr::new(p.clone());
            for a in 1..30u64 {
                let euler = ring
                    .reduce(a)
                    .pow(&((&p - UBig::from(1u8)) >> 1usize))
                    .residue();
                let expected: i8 = if euler.is_one() {
                    1
                } else if euler == &p - UBig::from(1u8) {
                    -1
                } else {
                    0
                };
                assert_eq!(
                    UBig::from(a).checked_jacobi(&p),
                    Some(expected),
                    "({a}/{p})"
                );
            }
        }
    }
}
