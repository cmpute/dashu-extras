//! Fast integer primality and factorization — self-implemented (nothing upstream is
//! needed; when `dashu-int` grows primality, this swaps).
//!
//! - **[`is_prime`]** — trial division by the primes below 100 as the pre-filter, then
//!   *deterministic* Miller–Rabin with the first-13-prime base set below the exact
//!   bound `3 317 044 064 679 887 385 961 981` (Sorenson–Webster), and **BPSW** beyond
//!   (strong base-2 MR + strong Lucas–Selfridge) — no known counterexamples, the
//!   standard primality-library stance. Every step is deterministic arithmetic: bit-identical across
//!   runs.
//! - **[`factor_ubig`]** — canonical prime factorization: the small primes, then
//!   Brent's Pollard-rho with value-derived seeds (the polynomial constant climbs from
//!   the value's own residue; no entropy — the poly Stage-11 precedent), splitting
//!   until every cofactor passes [`is_prime`]; output sorted by prime with exponents.

use dashu_base::{BitTest, Gcd, SquareRoot};
use dashu_int::UBig;

/// The trial-division pre-filter: the 25 primes below 100.
const SMALL_PRIMES: [u64; 25] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
];

/// The exact bound of the 13-base deterministic Miller–Rabin (the first 13 primes are
/// a proving set below it — Sorenson & Webster 2015).
const MR_EXACT_BOUND: u128 = 3_317_044_064_679_887_385_961_981;

/// The proving base set: the first 13 primes.
const MR_BASES: [u64; 13] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41];

/// Whether `n` is prime — exact below [`MR_EXACT_BOUND`], BPSW beyond (no known
/// counterexamples; the standard primality-library stance).
pub(crate) fn is_prime(n: &UBig) -> bool {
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
    // n is odd and > 97 here, so every base below 100 is a valid non-multiple.
    if *n < UBig::from(MR_EXACT_BOUND) {
        return MR_BASES.iter().all(|&a| strong_miller_rabin(n, a));
    }
    // BPSW: strong base-2 MR + strong Lucas–Selfridge.
    strong_miller_rabin(n, 2) && strong_lucas_selfridge(n)
}

/// One strong Miller–Rabin round: whether `n` is a strong probable prime to base `a`
/// (`n` odd, `3 ≤ a < n`).
pub(crate) fn strong_miller_rabin(n: &UBig, a: u64) -> bool {
    let n_minus_1 = n - UBig::from(1u8);
    let s = n_minus_1.trailing_zeros().expect("n odd");
    let d = &n_minus_1 >> s;
    let mut x = mod_pow(&UBig::from(a), &d, n);
    if x.is_one() || x == n_minus_1 {
        return true;
    }
    for _ in 1..s {
        x = &x * &x % n;
        if x == n_minus_1 {
            return true;
        }
    }
    false
}

/// `base^exp mod n` by binary powering (exact `UBig` arithmetic — the inputs are
/// big-int sized by construction).
pub(crate) fn mod_pow(base: &UBig, exp: &UBig, n: &UBig) -> UBig {
    let mut result = UBig::ONE;
    let mut base = base % n;
    let mut exp = exp.clone();
    while !exp.is_zero() {
        if exp.bit(0) {
            result = &result * &base % n;
        }
        base = &base * &base % n;
        exp >>= 1usize;
    }
    result
}

/// The Jacobi symbol `(a/n)` for odd `n > 0` (the Kronecker restriction) — the binary
/// algorithm, exact.
pub(crate) fn jacobi_symbol(mut a: UBig, mut n: UBig) -> i32 {
    debug_assert!(&n % 2u8 == 1 && !n.is_zero());
    a %= &n;
    let mut acc = 1i32;
    while !a.is_zero() {
        // Strip the powers of 2: (2/n) = (−1)^((n²−1)/8), so each odd count of twos
        // flips by n mod 8 ∈ {3, 5}.
        let z = a.trailing_zeros().expect("loop guard");
        a >>= z;
        if z & 1 == 1 {
            let r = &n % 8u8;
            if r == 3 || r == 5 {
                acc = -acc;
            }
        }
        // Quadratic reciprocity: both ≡ 3 (mod 4) flips the sign.
        if &a % 4u8 == 3 && &n % 4u8 == 3 {
            acc = -acc;
        }
        // (a/n) = (n mod a / a) — the recursion, magnitudes strictly shrinking.
        let t = &n % &a;
        n = a;
        a = t;
    }
    if n.is_one() {
        acc
    } else {
        0 // gcd(a, n) > 1 surfaced
    }
}

/// A square root of `a` modulo the odd prime `p` (Tonelli–Shanks; the caller has
/// checked `(a/p) = 1`). Deterministic: the non-residue search climbs 2, 3, 5, ….
pub(crate) fn tonelli_shanks(a: &UBig, p: &UBig) -> UBig {
    debug_assert!(p % 2u8 == 1);
    if a.is_zero() {
        return UBig::ZERO;
    }
    let pm1 = p - UBig::from(1u8);
    let s = pm1.trailing_zeros().expect("p odd");
    let q = &pm1 >> s;
    if s == 1 {
        // p ≡ 3 (mod 4): the closed form a^((p+1)/4).
        return mod_pow(a, &((p + UBig::from(1u8)) >> 2usize), p);
    }
    // The non-residue for the ladder.
    let mut z = UBig::from(2u8);
    while jacobi_symbol(z.clone(), p.clone()) != -1 {
        z += UBig::from(1u8);
    }
    let mut c = mod_pow(&z, &q, p);
    let mut t = mod_pow(a, &q, p);
    let mut m = s;
    let mut r = mod_pow(a, &((q.clone() + UBig::from(1u8)) >> 1usize), p);
    while t != UBig::ONE {
        // The least i with t^(2^i) ≡ 1 (0 < i < m — the invariant guarantees it).
        let mut i = 0usize;
        let mut t2 = t.clone();
        while t2 != UBig::ONE {
            t2 = &t2 * &t2 % p;
            i += 1;
        }
        let mut b = c.clone();
        for _ in 0..m - i - 1 {
            b = &b * &b % p;
        }
        c = &b * &b % p;
        t = &t * &c % p;
        r = &r * &b % p;
        m = i;
    }
    debug_assert_eq!(&r * &r % p, a % p);
    r
}

/// The strong Lucas–Selfridge probable-prime test with method-A parameters: the first
/// `D ≡ 1 (mod 4)` in `5, −7, 9, −11, …` with `(D/n) = −1`, `P = 1`, `Q = (1−D)/4`,
/// and the strong condition on `U_d`, `V_{d·2^r}` where `n + 1 = d·2^s`.
fn strong_lucas_selfridge(n: &UBig) -> bool {
    // Find D with Jacobi(D, n) = −1. The sign of D folds into (−1/n) = (−1)^((n−1)/2).
    let n_mod_4 = n % 4u8;
    let mut d_abs: u64 = 5;
    let mut d_negative = false;
    let found = loop {
        let j = jacobi_symbol(UBig::from(d_abs), n.clone());
        let j_signed = if d_negative && n_mod_4 == 3 { -j } else { j };
        if j_signed == -1 {
            break true;
        }
        if d_abs > 10_000_000 {
            // Every n > 1 hits a D in this sequence well before here; the guard is a
            // total-function backstop for pathological composite inputs.
            break false;
        }
        d_abs += 2;
        d_negative = !d_negative;
    };
    if !found {
        return false;
    }
    // Q = (1 − D)/4 (integral: D ≡ 1 mod 4 by the sequence's construction), and D
    // itself, both reduced into [0, n).
    let dd = if d_negative {
        n - UBig::from(d_abs) % n
    } else {
        UBig::from(d_abs) % n
    };
    let qq = if d_negative {
        (UBig::from(d_abs) + UBig::from(1u8)) / UBig::from(4u8) % n
    } else {
        // (1 − D)/4 is negative: reduce (D − 1)/4 against n.
        let mag = (UBig::from(d_abs) - UBig::from(1u8)) / UBig::from(4u8);
        n - mag % n
    };

    // n + 1 = d·2^s with d odd; inv2 = (n+1)/2 is 2⁻¹ mod n.
    let n_plus_1 = n + UBig::from(1u8);
    let s = n_plus_1.trailing_zeros().expect("n odd");
    let d_odd = &n_plus_1 >> s;
    let inv2 = &n_plus_1 >> 1usize;

    // The MSB-first ladder over d_odd, maintaining (U_k, V_k, Q^k) from k = 1.
    let (mut u, mut v, mut qk) = (UBig::ONE, UBig::ONE, qq.clone());
    let bits = d_odd.bit_len();
    for i in (0..bits - 1).rev() {
        // Doubling k → 2k.
        u = &u * &v % n;
        v = (&v * &v % n + n * UBig::from(2u8) - &qk * UBig::from(2u8)) % n;
        qk = &qk * &qk % n;
        if d_odd.bit(i) {
            // 2k → 2k + 1 with P = 1: U' = (U + V)/2, V' = (D·U + V)/2.
            let u2 = (&u + &v) * &inv2 % n;
            v = (&dd * &u + &v) * &inv2 % n;
            u = u2;
            qk = &qk * &qq % n;
        }
    }

    // The strong condition: U_d ≡ 0, or V_{d·2^r} ≡ 0 for some 0 ≤ r < s.
    if u.is_zero() {
        return true;
    }
    for _ in 0..s {
        if v.is_zero() {
            return true;
        }
        v = (&v * &v % n + n * UBig::from(2u8) - &qk * UBig::from(2u8)) % n;
        qk = &qk * &qk % n;
    }
    false
}

/// Splits a nontrivial factor out of an odd composite `n` by Brent's Pollard-rho —
/// the polynomial constant seeded from `n`'s own residue and climbing on backtrack
/// failure (deterministic; no entropy).
fn pollard_rho_split(n: &UBig) -> UBig {
    let small_square = UBig::from(97u8) * UBig::from(97u8);
    debug_assert!(n % 2u8 == 1 && n > &small_square);
    let mut c: u64 = (n % 251u8) as u64 + 1;
    loop {
        let step = |x: &UBig| -> UBig { (x * x + c) % n };
        // Brent's cycle search with batched gcd (batch 128).
        let (mut x, mut y) = (UBig::from(2u8), UBig::from(2u8));
        let mut r: u64 = 1;
        let mut g = UBig::ONE;
        let mut q = UBig::ONE;
        let mut ys = UBig::ZERO;
        'outer: while g == UBig::ONE {
            x = y.clone();
            for _ in 0..r {
                y = step(&y);
            }
            let mut k = 0u64;
            while k < r && g == UBig::ONE {
                ys = y.clone();
                let m = 128u64.min(r - k);
                for _ in 0..m {
                    y = step(&y);
                    // |x − y| mod n — the (x + n − y) form avoids unsigned underflow
                    // and carries the same gcd information (q and −q have it).
                    q = &q * &(&x + n - &y) % n;
                }
                g = Gcd::gcd(&q, n);
                k += m;
            }
            r *= 2;
            if r > 1u64 << 62 {
                break 'outer; // pathological — fall through to the next constant
            }
        }
        if g > UBig::ONE && g < *n {
            return g;
        }
        if g == *n {
            // Backtrack: the batch hid which difference carried the factor — recompute
            // one step at a time from ys.
            let mut h = UBig::ONE;
            while h == UBig::ONE {
                ys = step(&ys);
                let diff = (&x + n - &ys) % n;
                h = Gcd::gcd(&diff, n);
            }
            if h < *n {
                return h;
            }
        }
        // This constant failed (or hit the step cap) — climb deterministically.
        c += 1;
    }
}

/// The canonical prime factorization of `n ≥ 1`: primes ascending with positive
/// exponents (`1` factors to the empty vector; `0` is invalid — the callers guard).
pub(crate) fn factor_ubig(n: &UBig) -> Vec<(UBig, u32)> {
    debug_assert!(!n.is_zero());
    let mut rest = n.clone();
    let mut primes: Vec<UBig> = Vec::new();
    for &p in &SMALL_PRIMES {
        while &rest % p == 0 {
            primes.push(UBig::from(p));
            rest /= p;
        }
    }
    // The rough cofactor: split by rho until every piece proves prime.
    let mut stack: Vec<UBig> = Vec::new();
    if !rest.is_one() {
        stack.push(rest);
    }
    while let Some(m) = stack.pop() {
        if is_prime(&m) {
            primes.push(m);
            continue;
        }
        // A perfect square splits by `isqrt` in closed form — rho on a large square
        // is hopeless, and squares are exactly what repeated even exponents produce.
        let root = m.clone().sqrt();
        if &root * &root == m {
            stack.push(root.clone());
            stack.push(root);
            continue;
        }
        let d = pollard_rho_split(&m);
        stack.push(d.clone());
        stack.push(&m / &d);
    }
    primes.sort();
    let mut out: Vec<(UBig, u32)> = Vec::new();
    for p in primes {
        match out.last_mut() {
            Some(last) if last.0 == p => last.1 += 1,
            _ => out.push((p, 1)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::UnsignedAbs;
    use dashu_int::IBig;

    /// A sieve of Eratosthenes over `u64` — the independent second opinion.
    fn sieve(limit: u64) -> Vec<bool> {
        let mut flags = vec![true; limit as usize + 1];
        flags[0] = false;
        if limit >= 1 {
            flags[1] = false;
        }
        let mut p = 2u64;
        while p * p <= limit {
            if flags[p as usize] {
                let mut m = p * p;
                while m <= limit {
                    flags[m as usize] = false;
                    m += p;
                }
            }
            p += 1;
        }
        flags
    }

    #[test]
    fn matches_the_sieve_below_200k() {
        let flags = sieve(200_000);
        for (n, &is_p) in flags.iter().enumerate() {
            assert_eq!(
                is_prime(&UBig::from(n as u64)),
                is_p,
                "is_prime({n}) disagrees with the sieve"
            );
        }
    }

    #[test]
    fn exact_miller_rabin_bound_region() {
        // The bound value itself and the region just below it exercise the full
        // 13-base path (all pins cross-checked against the oracle).
        assert!(!is_prime(&UBig::from(MR_EXACT_BOUND)));
        assert!(!is_prime(&(UBig::from(MR_EXACT_BOUND) - UBig::from(2u8))));
        // The largest prime below the bound.
        assert!(is_prime(&UBig::from(3_317_044_064_679_887_385_961_813u128)));
        // A strong base-2 pseudoprime that the other bases catch: 2047 = 23·89.
        assert!(strong_miller_rabin(&UBig::from(2047u32), 2));
        assert!(!is_prime(&UBig::from(2047u32)));
    }

    #[test]
    fn bpsw_beyond_the_bound() {
        // 2^89 − 1 = 618970019642690137449562111 (a Mersenne prime, ≈ 6.2e26 > the
        // deterministic bound): BPSW accepts.
        let m89 = (UBig::from(1u8) << 89usize) - UBig::from(1u8);
        assert!(is_prime(&m89));
        // Products of large primes are composites the BPSW path must reject.
        let p = UBig::from(3_317_044_064_679_887_385_961_929u128); // the pinned prime above
        let q = UBig::from(2_305_843_009_213_693_951u64); // 2^61 − 1
        assert!(is_prime(&q));
        assert!(!is_prime(&(&p * &q)));
        assert!(!is_prime(&(&m89 * &m89)));
        // 10^30 + 57 is a prime beyond the bound (BPSW accepts); 10^30 + 63 is
        // composite; their product is a semiprime the BPSW path rejects.
        let a = IBig::from(10u8).pow(30).unsigned_abs() + 57u8;
        let b = IBig::from(10u8).pow(30).unsigned_abs() + 63u8;
        assert!(is_prime(&a));
        assert!(!is_prime(&b));
        assert!(!is_prime(&(&a * &b)));
    }

    #[test]
    fn jacobi_against_euler_criterion() {
        // For an odd prime p, (a/p) ≡ a^((p−1)/2) (mod p) — Euler's criterion, the
        // independent second opinion.
        for &p in &[101u64, 103, 107, 109, 113, 997, 1009] {
            let pp = UBig::from(p);
            for a in 1..30u64 {
                let j = jacobi_symbol(UBig::from(a), pp.clone());
                let e = mod_pow(
                    &UBig::from(a),
                    &((pp.clone() - UBig::from(1u8)) >> 1usize),
                    &pp,
                );
                let expected = match e {
                    ref one if one.is_one() => 1,
                    ref pm if *pm == pp.clone() - UBig::from(1u8) => -1,
                    _ => 0, // impossible for prime p ∤ a
                };
                assert_eq!(j, expected, "jacobi({a}/{p})");
            }
        }
        // Composite modulus: shares a factor ⟹ 0.
        assert_eq!(jacobi_symbol(UBig::from(6u8), UBig::from(9u8)), 0);
        assert_eq!(jacobi_symbol(UBig::from(5u8), UBig::from(3u8)), -1); // (5/3) = (2/3) = −1
        assert_eq!(jacobi_symbol(UBig::from(1u8), UBig::from(9u8)), 1);
    }

    #[test]
    fn strong_lucas_accepts_primes_beyond_the_bound() {
        // Every cofactor the factorizer meets passes; here, direct primes: the ladder
        // and the strong condition over the BPSW region.
        let m61 = (UBig::from(1u8) << 61usize) - UBig::from(1u8);
        let m89 = (UBig::from(1u8) << 89usize) - UBig::from(1u8);
        assert!(strong_lucas_selfridge(&m61));
        assert!(strong_lucas_selfridge(&m89));
        // Carmichael-style composites that fool Fermat tests: 561, 1105, 1729.
        for c in [561u32, 1105, 1729] {
            assert!(!strong_lucas_selfridge(&UBig::from(c)));
        }
        // The strong base-2 pseudoprime 2047 passes base-2 MR but not Lucas.
        assert!(!strong_lucas_selfridge(&UBig::from(2047u32)));
    }

    #[test]
    fn tonelli_roots_squares() {
        // For each odd prime p and each residue a, a root x comes back with x² ≡ a,
        // and only QRs have roots.
        for &p in &[7u64, 13, 17, 41, 97, 101, 1009] {
            let pp = UBig::from(p);
            for a in 0..p {
                let aa = UBig::from(a);
                let j = jacobi_symbol(aa.clone(), pp.clone());
                if j == 1 {
                    let x = tonelli_shanks(&aa, &pp);
                    assert_eq!(&x * &x % &pp, aa, "tonelli({a} mod {p})");
                }
            }
        }
    }

    #[test]
    fn factor_round_trips_and_is_deterministic() {
        // Seeded composites (including semiprimes with 8–9-digit factors — the rho
        // regime) factor back exactly, all prime, sorted, and double runs are
        // bit-identical.
        let mut state = 0xFAC70Fu64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut cases = vec![
            UBig::from(2u64 * 2 * 2 * 3 * 5 * 5 * 97 * 97), // 5 645 400 = 2³·3·5²·97²
            UBig::from(999_999_937u64) * UBig::from(999_999_893u64), // two 9-digit primes
            UBig::from(100_000_007u64) * UBig::from(100_000_037u64) * UBig::from(100_000_039u64),
            UBig::from(2305843009213693951u64), // 2^61 − 1, prime
            UBig::from(999_983u64) * UBig::from(999_979u64), // 6-digit pair
        ];
        for _ in 0..20 {
            let a = UBig::from(100_000_007u64 + next() % 900_000_000);
            let b = UBig::from(100_000_007u64 + next() % 900_000_000);
            cases.push(&a * &b);
        }
        for n in cases {
            let f1 = factor_ubig(&n);
            let f2 = factor_ubig(&n);
            assert_eq!(f1, f2, "factorization is not deterministic");
            let mut prod = UBig::ONE;
            for (p, e) in &f1 {
                assert!(is_prime(p), "{p} is not prime (in {n})");
                for _ in 0..*e {
                    prod = &prod * p;
                }
            }
            assert_eq!(prod, n, "factor-back multiplication failed");
            // Sorted ascending with grouped exponents.
            for w in f1.windows(2) {
                assert!(w[0].0 < w[1].0);
            }
        }
        // Degenerate shapes: 1 → empty; a prime → itself.
        assert!(factor_ubig(&UBig::from(1u8)).is_empty());
        assert_eq!(factor_ubig(&UBig::from(97u8)), vec![(UBig::from(97u8), 1)]);
        assert_eq!(
            factor_ubig(&UBig::from(1u32 << 10)),
            vec![(UBig::from(2u8), 10)]
        );
    }
}
