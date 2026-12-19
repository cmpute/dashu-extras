//! The Cornacchia battery — the exhaustive small oracle against a brute-force
//! enumeration, root-independence, the composite caveat, the class-number-one
//! certainties at scale, seeded primes across the classical discriminants, and the
//! pinned PARI table.
//!
//! Fixture provenance: `tests/data/cornacchia_fixtures.gp` (PARI/GP 2.15), regenerated
//! deliberately. Every fixture line was cross-validated in-script: `qfbsolve` on the
//! principal form (PARI's engine) against "kronecker(D, p) = 1 and the reduced prime
//! form is principal", every emitted solution against `(2x + b·y)² + |D|·y² = 4p`, and
//! the solution's lift congruence `t ≡ ±x₀·v (mod 2p)` on the parity lift the Rust
//! side constructs. The primes are BPSW-certified probable primes (deterministic
//! `setrand` stream — regeneration is bit-identical on the same PARI version).

use dashu_base::{BitTest, Gcd};
use dashu_int::fast_div::ConstDivisor;
use dashu_int::{IBig, UBig, Word};
use dashu_ntheory::{is_probable_prime, primes_up_to};
use dashu_quadratic::cornacchia;

const CORNACCHIA_TABLE: &str = include_str!("data/cornacchia.txt");

/// The class-number-one discriminants: a root decides, since the principal form is the
/// whole class group.
const CLASS_NUMBER_ONE: [i64; 9] = [-3, -4, -7, -8, -11, -19, -43, -67, -163];

/// The deterministic seeded stream (the crates' shared discipline, no `rand`).
struct Seeded(u64);

impl Seeded {
    fn new(seed: u64) -> Seeded {
        Seeded(seed | 1)
    }

    fn next(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % bound
    }
}

/// An odd candidate of exactly `words` words with the top bit set — the seed stream's
/// odd numbers for the primality walk (`from_words` takes the words little-endian).
fn seeded_odd_candidate(rng: &mut Seeded, words: usize) -> UBig {
    let mut ws: Vec<Word> = Vec::with_capacity(words);
    for _ in 0..words {
        ws.push(rng.next(u64::MAX));
    }
    ws[words - 1] |= 1 << 63; // the top bit
    ws[0] |= 1; // odd
    UBig::from_words(&ws)
}

/// The floor square root of a `u64` — the float estimate corrected exactly (the
/// forms battery's helper).
fn isqrt_u64(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut g = (n as f64).sqrt() as u64;
    while g > 0 && g * g > n {
        g -= 1;
    }
    while (g + 1).checked_mul(g + 1).is_some_and(|s| s <= n) {
        g += 1;
    }
    g
}

/// One solution `(t, v)` of `t² + |d|·v² = 4p` — `p` prime, `|d| < p` — by brute force
/// over the explicit bounds (`v² ≤ 4p/|d|`, the square test on the rest). The
/// definitional oracle for the small corpus.
fn brute_force_representations(p: u64, d: i64) -> Option<(u64, u64)> {
    let dd = d.unsigned_abs();
    let four_p = 4 * p;
    let mut v = 0u64;
    loop {
        let dv2 = dd * v * v;
        if dv2 > four_p {
            return None;
        }
        let t2 = four_p - dv2;
        let t = isqrt_u64(t2);
        if t * t == t2 {
            return Some((t, v));
        }
        v += 1;
    }
}

/// `table[residue]` = the smallest root of the residue modulo the odd `m`, or
/// `u64::MAX` when it is not a square — one `O(m)` table per prime, looked up by every
/// discriminant.
fn square_root_table(m: u64) -> Vec<u64> {
    let mut table = vec![u64::MAX; m as usize];
    for r in 0..=(m / 2) {
        table[((r * r) % m) as usize] = r;
    }
    table
}

/// The negative discriminants `|d| ≤ limit`, ascending by magnitude: `d ≡ 0, 1 (mod 4)`
/// means `|d| ≡ 0, 3 (mod 4)`.
fn discriminants_up_to(limit: u64) -> Vec<i64> {
    (1..=limit)
        .filter(|m| m % 4 == 0 || m % 4 == 3)
        .map(|m| -(m as i64))
        .collect()
}

/// Checks a returned pair against the identity and the documented ranges.
fn assert_solution(p: u64, d: i64, t: &UBig, v: &UBig) {
    let du = d.unsigned_abs();
    let tu = u64::try_from(t).expect("test size fits u64");
    let vu = u64::try_from(v).expect("test size fits u64");
    assert_eq!(tu * tu + du * vu * vu, 4 * p, "identity, d = {d}, p = {p}");
    assert!(tu > 0, "t is positive, d = {d}, p = {p}");
    assert!(tu <= isqrt_u64(4 * p), "t ≤ ⌊√4p⌋, d = {d}, p = {p}");
}

#[test]
fn small_discriminants_match_the_brute_force_oracle() {
    // The issue's transferable verification: below 10⁴, `None` really means no
    // solution — checked exhaustively for every negative discriminant `|d| ≤ 1000` and
    // every odd prime `p < 10⁴` against the explicit bounds. (The debug build takes a
    // fifth of the corpus to keep the inner loop off the developer's back.)
    let (d_limit, p_limit) = if cfg!(debug_assertions) {
        (200, 2000)
    } else {
        (1000, 10_000)
    };
    let primes = primes_up_to(p_limit);
    let ds = discriminants_up_to(d_limit);
    let (mut represented, mut missing, mut inert) = (0usize, 0usize, 0usize);
    for &p in &primes {
        if p == 2 {
            continue;
        }
        let table = square_root_table(p as u64);
        for &d in &ds {
            let du = d.unsigned_abs();
            if du % p as u64 == 0 {
                continue; // gcd(p, d) > 1 — outside the precondition
            }
            let d_mod_p = p as u64 - du % p as u64; // nonzero after the gcd guard
            let expected = brute_force_representations(p as u64, d);
            match table[d_mod_p as usize] {
                u64::MAX => {
                    // no root of d: no solution — the necessity direction, checked
                    assert!(
                        expected.is_none(),
                        "d = {d}, p = {p} solves without a root of d"
                    );
                    inert += 1;
                }
                r => {
                    let got = cornacchia(&UBig::from(p), d, &UBig::from(r));
                    assert_eq!(
                        got.is_some(),
                        expected.is_some(),
                        "verdict, d = {d}, p = {p}, root {r}"
                    );
                    if let Some((t, v)) = &got {
                        assert_solution(p as u64, d, t, v);
                        represented += 1;
                    } else {
                        missing += 1;
                    }
                    // the negated root answers the same question
                    let other = cornacchia(&UBig::from(p), d, &UBig::from(p as u64 - r));
                    assert_eq!(
                        other.is_some(),
                        expected.is_some(),
                        "root symmetry, d = {d}, p = {p}"
                    );
                }
            }
        }
    }
    // the corpus exercises all three verdicts, plenty of each (scaled to the build)
    let (r_min, m_min, i_min) = if cfg!(debug_assertions) {
        (1_000, 1_000, 10_000)
    } else {
        (10_000, 1_000, 100_000)
    };
    assert!(
        represented > r_min && missing > m_min && inert > i_min,
        "{represented} represented, {missing} missing, {inert} inert"
    );
}

#[test]
fn roots_and_lifts_answer_identically() {
    // The answer reads off (n, d) alone: x₀, its negation, and lifts by multiples of
    // `n` all name the same parity lift modulo 2n.
    for d in [-3i64, -4, -7, -8, -11, -20, -23, -84] {
        for p in [53u64, 101, 1009, 5003] {
            let du = d.unsigned_abs();
            if du % p == 0 {
                continue;
            }
            let n = UBig::from(p);
            let ring = ConstDivisor::new(n.clone());
            let Some(r) = ring.reduce(IBig::from(d)).sqrt().map(|x| x.residue()) else {
                continue; // inert: nothing to pass
            };
            let base = cornacchia(&n, d, &r);
            let neg = &n - &r;
            let mut answers = vec![base.clone()];
            for k in [1u64, 3, 17] {
                let lift = &r + UBig::from(k) * &n;
                answers.push(cornacchia(&n, d, &lift));
                let neg_lift = &neg + UBig::from(k) * &n;
                answers.push(cornacchia(&n, d, &neg_lift));
            }
            for answer in answers {
                assert_eq!(answer, base, "d = {d}, p = {p}");
            }
        }
    }
}

#[test]
fn composite_n_only_promises_the_identity() {
    // Over a composite `n` the equation may lack a solution that another form of the
    // same order represents: `None` proves nothing — but a returned pair must still
    // satisfy the identity, whatever `n` is.
    for n in [
        9u64, 15, 21, 25, 27, 33, 35, 45, 49, 63, 91, 105, 121, 125, 343,
    ] {
        for d in [-3i64, -4, -7, -8, -11, -20, -23, -84] {
            let du = d.unsigned_abs();
            if Gcd::gcd(n, du) != 1 {
                continue; // gcd(n, d) > 1 — outside the precondition
            }
            let d_mod_n = n - du % n; // nonzero after the gcd guard
            for r in 1..n {
                if (r * r) % n == d_mod_n {
                    if let Some((t, v)) = cornacchia(&UBig::from(n), d, &UBig::from(r)) {
                        assert_solution(n, d, &t, &v);
                    }
                }
            }
        }
    }
}

#[test]
fn class_number_one_certainties_at_scale() {
    // For a class-number-one discriminant, a root of d mod p forces a solution — the
    // principal form is the whole class group. The Mersenne primes 2^q − 1 (fixed
    // constants; the stress suite pins their primality through BPSW) ride the
    // multi-word Lehmer path of `partial_euclid`. For D = −20 — two genera, one class
    // each — the residue mod 20 decides: 1, 9 sit in the principal genus; 3, 7 split
    // into the other one. (The debug build keeps only the smallest Mersenne — the
    // closed-form modular roots are minutes-long exponentiations there.)
    let qs: &[u64] = if cfg!(debug_assertions) {
        &[521]
    } else {
        &[521, 607, 1279, 2203]
    };
    for &q in qs {
        let p = (UBig::from(1u8) << q as usize) - 1u32;
        for d in CLASS_NUMBER_ONE.into_iter().chain([-20]) {
            let dd = UBig::from(d.unsigned_abs());
            if Gcd::gcd(&p, &dd).is_one() {
                let ring = ConstDivisor::new(p.clone());
                let Some(r) = ring.reduce(IBig::from(d)).sqrt().map(|x| x.residue()) else {
                    continue; // inert: nothing to pass
                };
                let got = cornacchia(&p, d, &r);
                if d == -20 {
                    let p20 = (&p % 20u32) as u8;
                    match p20 {
                        1 | 9 => assert!(got.is_some(), "d = −20, p ≡ {p20} is principal"),
                        3 | 7 => {
                            assert!(got.is_none(), "d = −20, p ≡ {p20} sits in the other genus")
                        }
                        _ => unreachable!("a Mersenne prime is 7 or 11 (mod 20)"),
                    }
                } else {
                    assert!(got.is_some(), "h = 1: d = {d} must represent 2^{q} − 1");
                }
                if let Some((t, v)) = &got {
                    let four_p = &p << 2usize;
                    assert_eq!(t * t + &dd * (v * v), four_p, "identity, d = {d}");
                    assert!(!v.is_zero(), "v > 0 on a prime's solution");
                }
            }
        }
    }
}

#[test]
fn random_primes_honor_the_class_rules() {
    // Seeded primes from 64 to 512 bits across the classical discriminants: h = 1
    // forces a solution on every root; D = −20 follows the residue mod 20. The roots
    // come off the modular ring — the consumer's own path. (The debug build stays at
    // 128 bits: the BPSW walk over 512-bit candidates is minutes-long there.)
    let word_pool = [1usize, 2, 4, 8];
    let (widths, target) = if cfg!(debug_assertions) {
        (2, 3)
    } else {
        (4, 8)
    };
    let mut rng = Seeded::new(0x_C0_9A);
    let mut proven = 0usize;
    while proven < target {
        let words = word_pool[rng.next(widths) as usize];
        let mut p = seeded_odd_candidate(&mut rng, words);
        while !is_probable_prime(&p) {
            p += 2u32;
        }
        proven += 1;
        for d in CLASS_NUMBER_ONE.into_iter().chain([-20]) {
            let dd = d.unsigned_abs();
            if (&p % dd) == 0u64 {
                continue; // the tiny case p | |d| — outside the precondition
            }
            let ring = ConstDivisor::new(p.clone());
            let Some(r) = ring.reduce(IBig::from(d)).sqrt().map(|x| x.residue()) else {
                continue;
            };
            let got = cornacchia(&p, d, &r);
            if d == -20 {
                let p20 = (&p % 20u32) as u8;
                match p20 {
                    1 | 9 => assert!(got.is_some(), "d = −20, p ≡ {p20} is principal"),
                    3 | 7 => assert!(got.is_none(), "d = −20, p ≡ {p20} sits in the other genus"),
                    _ => panic!("a rooted p ≡ {p20} (mod 20) cannot happen"),
                }
            } else {
                assert!(got.is_some(), "h = 1: d = {d} must represent p");
            }
            if let Some((t, v)) = &got {
                let four_p = &p << 2usize;
                let dd = UBig::from(d.unsigned_abs());
                assert_eq!(t * t + &dd * (v * v), four_p, "identity, d = {d}");
            }
        }
    }
}

#[test]
fn the_pinned_pari_table_matches() {
    // `D p x0 [t v | -]` — PARI's `qfbsolve` decides the existence question at the
    // sizes where the Lehmer path runs; both the fixture root and its negation must
    // answer the same through `cornacchia`, with the identity holding on every `Some`.
    // (The debug build takes the 1024-bit primes only — the arithmetic itself is
    // release-benchmarked.)
    let max_bits = if cfg!(debug_assertions) {
        1024
    } else {
        usize::MAX
    };
    for line in CORNACCHIA_TABLE
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let mut f = line.split_whitespace();
        let d: i64 = f
            .next()
            .expect("a discriminant")
            .parse()
            .expect("d fits i64");
        let p: UBig = f.next().expect("a prime").parse().expect("p parses");
        if p.bit_len() > max_bits {
            continue;
        }
        let x0: UBig = f.next().expect("a root").parse().expect("x0 parses");
        let expected = match f.next().expect("a verdict") {
            "-" => None,
            t => Some((
                t.parse::<UBig>().expect("t parses"),
                f.next().expect("a v").parse::<UBig>().expect("v parses"),
            )),
        };
        let neg = &p - &x0;
        for root in [&x0, &neg] {
            let got = cornacchia(&p, d, root);
            assert_eq!(
                got.is_some(),
                expected.is_some(),
                "line `{line}`: verdict mismatch"
            );
            if let Some((t, v)) = &got {
                let dd = UBig::from(d.unsigned_abs());
                assert_eq!(
                    t * t + &dd * (v * v),
                    &p << 2usize,
                    "line `{line}`: identity"
                );
            }
        }
    }
}
