//! `next_prime` / `prev_prime` — the primes neighboring a value.
//!
//! Through 64 bits the odd candidates step straight to [`is_probable_prime`]: its trial
//! division exits at the first divisor found, so a rejected candidate costs a few word
//! remainders, and the rest is the modular powers, which no sieve saves — a 2·3·5·7·11 wheel
//! measures within 2% of the plain scan, and the primes below 100 as a presieve 7% ahead at
//! 64 bits and 14% behind at 32. Above, a window of [`SLOTS`] odd candidates beside the value
//! is presieved by the odd primes up to a bound stepped by size ([`TIERS`]), and only the
//! survivors reach the test's Miller–Rabin / Lucas tiers. The bound trades one word remainder
//! per prime against the modular powers the survivors cost: each decade of primes removes a
//! shrinking share of the candidates (about `e^−γ / ln(bound)` survive, against the test's
//! own 12%), so the deeper bounds pay only where a modular power is expensive. The `timings`
//! probe (ignored) is the standing measurement behind the tiers: on the same random odd
//! starts, the mean time of the direct scan against every bound, at the sizes around each
//! crossover.

use dashu_base::BitTest;
use dashu_int::UBig;

use crate::primality::{is_probable_prime, is_probable_prime_sieved};
use crate::primes::PrimeList;

/// The odd candidates per window: a window spans twice as many numbers, its flags 32 bytes.
const SLOTS: usize = 256;

/// The numbers a window spans — even, so that every window starts and ends on odd candidates.
const WIDTH: u32 = 2 * SLOTS as u32;

/// The presieve by the bit length of the first candidate: each row is an inclusive limit, the
/// kept prime list and the bound its prefix is cut at. Measured on random odd starts (the
/// `timings` probe): the direct scan is every bound's match through 64 bits; 10³ takes 128
/// bits from the scan's 18 µs to 13 and meets 10⁴ between 144 and 176 bits; 10⁴ takes 256
/// bits from 391 µs to 226 and meets 10⁵ between 448 and 512; 10⁵ takes 1 024 bits from the
/// scan's 30.7 ms to 13.1 and meets 10⁶ between 1 152 and 1 280; 10⁶ takes 2 048 bits from
/// 365 ms to 313.
const TIERS: [(usize, PrimeList, u64); 4] = [
    (160, PrimeList::TenThousand, 1_000),
    (512, PrimeList::TenThousand, 10_000),
    (1_280, PrimeList::Million, 100_000),
    (usize::MAX, PrimeList::Million, 1_000_000),
];

/// The least prime greater than `n`.
///
/// Each candidate is judged by [`is_probable_prime`], so the answer is *proven* through 64
/// bits and *probable* beyond (BPSW). The search is deterministic: the same `n` always meets
/// the same primes.
///
/// Through 64 bits the odd candidates go to the test one by one. Above, a window of 256 odd
/// candidates beside `n` is presieved by the primes up to a bound stepped by size — 10³, 10⁴,
/// 10⁵ and 10⁶ through 160, 512 and 1 280 bits and beyond — so that only the survivors reach
/// the test's modular powers; a window without a prime hands its residues to the next. The
/// direct scan takes about 2.3 times longer at 1 024 bits and 2.7 times at 2 048.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::next_prime;
/// assert_eq!(next_prime(&UBig::from(0u8)), UBig::from(2u8));
/// assert_eq!(next_prime(&UBig::from(2u8)), UBig::from(3u8));
/// assert_eq!(next_prime(&UBig::from(8u8)), UBig::from(11u8));
///
/// // The first prime above 2⁶⁴: the search starts inside the word and crosses out of it.
/// let p = next_prime(&UBig::from(u64::MAX));
/// assert_eq!(p, (UBig::from(1u8) << 64) + UBig::from(13u8));
/// ```
#[must_use]
pub fn next_prime(n: &UBig) -> UBig {
    if *n < UBig::from(2u8) {
        return UBig::from(2u8);
    }
    // The first odd candidate above `n` — `n + 1` or `n + 2`, from 3 up.
    let first = n + if n.bit(0) { 2u8 } else { 1u8 };
    if n.bit_len() <= 64 {
        scan(first, Way::Up)
    } else {
        let primes = presieve(first.bit_len());
        seek(first, Way::Up, primes)
    }
}

/// The greatest prime less than `n`, or `None` when `n ≤ 2`.
///
/// The mirror of [`next_prime`]: the same verdict on each candidate, the same two searches
/// — the odd candidates one by one through 64 bits, presieved by the size-stepped bound
/// above — stepping down instead of up.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::prev_prime;
/// assert_eq!(prev_prime(&UBig::from(2u8)), None);
/// assert_eq!(prev_prime(&UBig::from(3u8)), Some(UBig::from(2u8)));
/// assert_eq!(prev_prime(&UBig::from(11u8)), Some(UBig::from(7u8)));
///
/// // The largest prime below 2⁶⁴.
/// let p = prev_prime(&(UBig::from(1u8) << 64)).unwrap();
/// assert_eq!(p, (UBig::from(1u8) << 64) - UBig::from(59u8));
/// ```
#[must_use]
pub fn prev_prime(n: &UBig) -> Option<UBig> {
    if *n <= UBig::from(2u8) {
        return None;
    }
    if *n == UBig::from(3u8) {
        return Some(UBig::from(2u8));
    }
    // The first odd candidate below `n` — `n − 1` or `n − 2`, from 3 up.
    let first = n - if n.bit(0) { 2u8 } else { 1u8 };
    if n.bit_len() <= 64 {
        Some(scan(first, Way::Down))
    } else {
        let primes = presieve(first.bit_len());
        Some(seek(first, Way::Down, primes))
    }
}

/// The direction of a search.
#[derive(Clone, Copy)]
enum Way {
    /// Toward the larger values.
    Up,
    /// Toward the smaller values.
    Down,
}

/// `x` moved by `k` in `way`'s direction.
fn step(x: &mut UBig, way: Way, k: u64) {
    match way {
        Way::Up => *x += k,
        Way::Down => *x -= k,
    }
}

/// The first prime among the odd candidates from `first` on, stepping by 2 in `way`'s
/// direction — each candidate through the whole of [`is_probable_prime`].
fn scan(first: UBig, way: Way) -> UBig {
    let mut candidate = first;
    while !is_probable_prime(&candidate) {
        step(&mut candidate, way, 2);
    }
    candidate
}

/// The odd primes the window is cleared with, for a first candidate of `bits` bits.
fn presieve(bits: usize) -> &'static [u32] {
    let &(_, list, bound) = TIERS
        .iter()
        .find(|&&(limit, ..)| bits <= limit)
        .expect("the last tier covers every size");
    list.odd_primes_to(bound)
}

/// The first prime among the odd candidates from `first` on, stepping by 2 in `way`'s
/// direction — window by window, each cleared by the odd primes of `primes`, the survivors
/// through [`is_probable_prime_sieved`]. `first` is above every prime of the list, so a
/// candidate divisible by one of them is never that prime itself.
fn seek(first: UBig, way: Way, primes: &[u32]) -> UBig {
    debug_assert!(
        primes
            .iter()
            .all(|&p| u64::from(p) < u64::try_from(&first).unwrap_or(u64::MAX)),
        "the first candidate is above every presieve prime"
    );
    let mut base = first;
    if let Way::Down = way {
        // The window's lowest odd number: the first candidate is its highest.
        step(&mut base, Way::Down, 2 * (SLOTS - 1) as u64);
    }
    // Every window's flags are read off the residue of its lowest number.
    let mut residues: Vec<u32> = primes
        .iter()
        .map(|&p| (&base % u64::from(p)) as u32)
        .collect();
    let mut flags = [u64::MAX; SLOTS / u64::BITS as usize];
    loop {
        flags.fill(u64::MAX);
        for (r, &p) in residues.iter_mut().zip(primes) {
            // The least odd multiple of `p` at or above `base` lies `p − r` ahead when
            // `r ≠ 0` — an even offset away, or one more `p` past an odd one.
            let t = if *r == 0 { 0 } else { p - *r };
            let offset = t + (t & 1) * p;
            if offset < WIDTH {
                for slot in (offset as usize / 2..SLOTS).step_by(p as usize) {
                    flags[slot / u64::BITS as usize] &= !(1 << (slot % u64::BITS as usize));
                }
            }
            *r = next_window_residue(*r, p, way);
        }
        if let Some(prime) = first_survivor_prime(&base, &flags, way) {
            return prime;
        }
        step(&mut base, way, u64::from(WIDTH));
    }
}

/// The residue of the next window's start: `r ± WIDTH (mod p)`, without a division wherever
/// the window is narrower than `p` — one conditional subtraction does it then.
fn next_window_residue(r: u32, p: u32, way: Way) -> u32 {
    match way {
        Way::Up if p <= WIDTH => (r + WIDTH) % p,
        Way::Up => {
            let r = r + WIDTH;
            r - u32::from(r >= p) * p
        }
        Way::Down if p <= WIDTH => (r + p - WIDTH % p) % p,
        Way::Down => {
            let r = r + p - WIDTH;
            r - u32::from(r >= p) * p
        }
    }
}

/// The first prime among the window's survivors, in `way`'s order: the odd numbers `base`,
/// `base + 2`, …, `base + 2·(SLOTS − 1)`, a bit each in `flags`.
fn first_survivor_prime(base: &UBig, flags: &[u64], way: Way) -> Option<UBig> {
    let bits = u64::BITS as usize;
    let probe = |slot: usize| {
        let candidate = base + (2 * slot) as u64;
        is_probable_prime_sieved(&candidate).then_some(candidate)
    };
    match way {
        Way::Up => flags.iter().enumerate().find_map(|(wi, &word)| {
            let mut rest = word;
            while rest != 0 {
                let slot = wi * bits + rest.trailing_zeros() as usize;
                if let Some(prime) = probe(slot) {
                    return Some(prime);
                }
                rest &= rest - 1;
            }
            None
        }),
        Way::Down => flags.iter().enumerate().rev().find_map(|(wi, &word)| {
            let mut rest = word;
            while rest != 0 {
                let bit = bits - 1 - rest.leading_zeros() as usize;
                if let Some(prime) = probe(wi * bits + bit) {
                    return Some(prime);
                }
                rest &= !(1 << bit);
            }
            None
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primality::sieve;
    use rand::{Rng, SeedableRng, rngs::Xoshiro256PlusPlus};

    /// A random odd number of exactly `bits` bits.
    fn random_odd(bits: usize, rng: &mut Xoshiro256PlusPlus) -> UBig {
        let words = bits.div_ceil(64);
        let top_bits = bits - 64 * (words - 1);
        let mut limbs: Vec<u64> = (0..words).map(|_| rng.next_u64()).collect();
        limbs[0] |= 1;
        let top = &mut limbs[words - 1];
        *top |= 1 << (top_bits - 1);
        if top_bits < 64 {
            *top &= (1u64 << top_bits) - 1;
        }
        let mut n = UBig::from(limbs[words - 1]);
        for &limb in limbs[..words - 1].iter().rev() {
            n = (n << 64) + UBig::from(limb);
        }
        n
    }

    /// The bottom of the number line: 2 is the first prime and the only even one, so nothing
    /// precedes it, and the first odd candidates are 3 and 5.
    #[test]
    fn the_edges() {
        for n in 0u8..=1 {
            assert_eq!(
                next_prime(&UBig::from(n)),
                UBig::from(2u8),
                "next_prime({n})"
            );
        }
        for n in 0u8..=2 {
            assert_eq!(prev_prime(&UBig::from(n)), None, "prev_prime({n})");
        }
        assert_eq!(next_prime(&UBig::from(3u8)), UBig::from(5u8));
        assert_eq!(next_prime(&UBig::from(4u8)), UBig::from(5u8));
        assert_eq!(prev_prime(&UBig::from(3u8)), Some(UBig::from(2u8)));
        assert_eq!(prev_prime(&UBig::from(4u8)), Some(UBig::from(3u8)));
        assert_eq!(prev_prime(&UBig::from(5u8)), Some(UBig::from(3u8)));
        assert_eq!(prev_prime(&UBig::from(6u8)), Some(UBig::from(5u8)));
    }

    /// Both directions against the monolithic sieve at every value below 2¹⁶: the first
    /// prime above and the last prime below each of them, the prime values included.
    #[test]
    fn matches_the_sieve_below_2_pow_16() {
        let limit = 1usize << 16;
        let flags = sieve(limit + 512);
        let primes: Vec<usize> = flags
            .iter()
            .enumerate()
            .filter(|&(_, is_p)| *is_p)
            .map(|(n, _)| n)
            .collect();
        for n in 0..=limit {
            let above = primes[primes.partition_point(|&p| p <= n)];
            let below = (n >= 3).then(|| primes[primes.partition_point(|&p| p < n) - 1]);
            assert_eq!(
                next_prime(&UBig::from(n as u64)),
                UBig::from(above as u64),
                "next_prime({n})"
            );
            assert_eq!(
                prev_prime(&UBig::from(n as u64)),
                below.map(|p| UBig::from(p as u64)),
                "prev_prime({n})"
            );
        }
    }

    /// The direct scan through the record gaps of its range — the first gaps of 34, 72, 112,
    /// 114 and 148 numbers, after 1 327, 31 397, 370 261, 492 113 and 2 010 733: every odd
    /// value inside a gap looks past it in both directions, and each end is found from the
    /// other. The gaps are the test's own: every odd value between the ends is composite.
    #[test]
    fn record_gaps_in_the_word() {
        for (p, q) in [
            (1_327u64, 1_361),
            (31_397, 31_469),
            (370_261, 370_373),
            (492_113, 492_227),
            (2_010_733, 2_010_881),
        ] {
            assert!(
                is_probable_prime(&UBig::from(p)) && is_probable_prime(&UBig::from(q)),
                "{p} → {q}"
            );
            assert_eq!(next_prime(&UBig::from(p)), UBig::from(q), "next_prime({p})");
            assert_eq!(
                prev_prime(&UBig::from(q)),
                Some(UBig::from(p)),
                "prev_prime({q})"
            );
            for m in (p + 2..q).step_by(2) {
                assert!(!is_probable_prime(&UBig::from(m)), "{m} inside {p} → {q}");
                assert_eq!(next_prime(&UBig::from(m)), UBig::from(q), "next_prime({m})");
                assert_eq!(
                    prev_prime(&UBig::from(m)),
                    Some(UBig::from(p)),
                    "prev_prime({m})"
                );
            }
        }
    }

    /// Around 2³² and 2⁶⁴, where the test's base sets change and the direct scan hands over
    /// to the presieve: the same primes are found from both sides of each line. The first
    /// prime above 2³² is 2³² + 15 and the last below it 2³² − 5; above 2⁶⁴, 2⁶⁴ + 13 and
    /// below it 2⁶⁴ − 59. The scan from `u64::MAX` crosses out of the word; the presieve from
    /// 2⁶⁴ stays above it.
    #[test]
    fn the_word_boundaries() {
        let one = UBig::from(1u8);
        let (p32, p64) = (&one << 32, &one << 64);
        for n in [&(&p32 - UBig::from(1u8)), &p32, &(&p32 + UBig::from(1u8))] {
            assert_eq!(next_prime(n), &p32 + UBig::from(15u8), "next_prime({n})");
        }
        for n in [&p32, &(&p32 + UBig::from(1u8)), &(&p32 + UBig::from(13u8))] {
            assert_eq!(
                prev_prime(n),
                Some(&p32 - UBig::from(5u8)),
                "prev_prime({n})"
            );
        }
        let max = UBig::from(u64::MAX);
        for n in [&max, &(&p64 - UBig::from(1u8)), &p64] {
            assert_eq!(next_prime(n), &p64 + UBig::from(13u8), "next_prime({n})");
        }
        for n in [&p64, &(&p64 + UBig::from(1u8)), &(&p64 + UBig::from(13u8))] {
            assert_eq!(
                prev_prime(n),
                Some(&p64 - UBig::from(59u8)),
                "prev_prime({n})"
            );
        }
        assert_eq!(
            next_prime(&(&p64 + UBig::from(13u8))),
            &p64 + UBig::from(37u8)
        );
    }

    /// A pinned gap: the bits of the power of two it sits above, the prime's offset from
    /// that power, and the length of the gap that follows it.
    const LONG_GAPS: [(usize, u64, u64); 4] = [
        (65, 17_602_127, 654),
        (192, 5_071, 692),
        (512, 1_273, 1_470),
        (768, 2_161, 690),
    ];

    /// The presieve across windows: four gaps longer than a window's 512 numbers — the first
    /// such gap above 2⁶⁵, 2¹⁹², 2⁵¹² and 2⁷⁶⁸, found by walking primes up from each —
    /// through three of the four tiers. The gaps are the test's own: every odd value between
    /// the ends is composite and the ends are prime, by `is_probable_prime`. From either end
    /// and from inside — at the window edges included — the two entries find exactly the ends.
    #[test]
    fn long_gaps_cross_windows() {
        for &(bits, offset, gap) in &LONG_GAPS {
            let p = (UBig::from(1u8) << bits) + UBig::from(offset);
            let q = &p + UBig::from(gap);
            assert!(is_probable_prime(&p) && is_probable_prime(&q), "{p} → {q}");
            for k in (2..gap).step_by(2) {
                let inside = &p + UBig::from(k);
                assert!(!is_probable_prime(&inside), "{inside} inside the gap");
            }
            assert_eq!(next_prime(&p), q, "next_prime({p})");
            assert_eq!(prev_prime(&q), Some(p.clone()), "prev_prime({q})");
            for k in [2, 510, 512, 514, gap - 514, gap - 512, gap - 510, gap - 2] {
                let inside = &p + UBig::from(k);
                assert_eq!(next_prime(&inside), q, "next_prime({inside})");
                assert_eq!(prev_prime(&inside), Some(p.clone()), "prev_prime({inside})");
            }
        }
    }

    /// The deepest tier on a value a few bits above 2⁶⁴: the primes up to 10⁶ — all of them,
    /// the marking and the residues across the same gap — answer as the entries do with
    /// their own tier there, in both directions.
    #[test]
    fn the_deepest_tier() {
        let &(_, offset, gap) = &LONG_GAPS[0];
        let p = (UBig::from(1u8) << 65) + UBig::from(offset);
        let q = &p + UBig::from(gap);
        let primes = PrimeList::Million.odd_primes_to(1_000_000);
        assert_eq!(primes.len(), 78_497);
        assert_eq!(seek(&p + UBig::from(2u8), Way::Up, primes), q);
        assert_eq!(seek(&q - UBig::from(2u8), Way::Down, primes), p);
    }

    /// The presieve against the direct scan — every odd candidate through the whole test —
    /// from seeded random odd starts around the tier edges, up to 384 bits: the same prime
    /// in each direction, itself prime, strictly around the start, and each found back from
    /// the other — through the start when it is prime itself.
    #[test]
    fn random_starts_match_the_direct_scan() {
        for bits in [65usize, 66, 160, 161, 192, 256, 384] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5EED_0000 + bits as u64);
            for _ in 0..3 {
                let n = random_odd(bits, &mut rng);
                let q = next_prime(&n);
                let p = prev_prime(&n).unwrap();
                assert_eq!(q, scan(&n + UBig::from(2u8), Way::Up), "up from {n}");
                assert_eq!(p, scan(&n - UBig::from(2u8), Way::Down), "down from {n}");
                assert!(is_probable_prime(&q) && is_probable_prime(&p));
                assert!(p < n && n < q);
                let through = is_probable_prime(&n).then(|| n.clone());
                assert_eq!(
                    next_prime(&p),
                    through.clone().unwrap_or_else(|| q.clone()),
                    "from {p}"
                );
                assert_eq!(prev_prime(&q), Some(through.unwrap_or(p)), "from {q}");
            }
        }
    }

    /// Starts inside the upper tiers at their own sizes, 513, 769 and 1 024 bits, where the
    /// direct scan is too slow to stand as the oracle (the pinned gaps do that above): the
    /// two entries bracket the start strictly with primes and find the bracket's ends back
    /// from each other, and at 513 bits the whole list of the primes up to 10⁶ sieves its
    /// way to the same pair.
    #[test]
    fn large_starts_bracket_the_start() {
        for bits in [513usize, 769, 1024] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5EED_0000 + bits as u64);
            let n = random_odd(bits, &mut rng);
            let q = next_prime(&n);
            let p = prev_prime(&n).unwrap();
            assert!(
                is_probable_prime(&q) && is_probable_prime(&p),
                "{bits} bits"
            );
            assert!(p < n && n < q);
            let through = is_probable_prime(&n).then(|| n.clone());
            assert_eq!(
                next_prime(&p),
                through.clone().unwrap_or_else(|| q.clone()),
                "from {p}"
            );
            assert_eq!(
                prev_prime(&q),
                Some(through.unwrap_or(p.clone())),
                "from {q}"
            );
            if bits == 513 {
                let all = PrimeList::Million.odd_primes_to(1_000_000);
                assert_eq!(seek(&n + UBig::from(2u8), Way::Up, all), q);
                assert_eq!(seek(&n - UBig::from(2u8), Way::Down, all), p);
            }
        }
    }

    /// The tiers are where the measurement put them: the bound changes right past 160, 512
    /// and 1 280 bits, and every list is the odd primes up to its bound.
    #[test]
    fn the_tiers() {
        for (bits, count, last) in [
            (65usize, 167usize, 997u64),
            (160, 167, 997),
            (161, 1_228, 9_973),
            (512, 1_228, 9_973),
            (513, 9_591, 99_991),
            (1_280, 9_591, 99_991),
            (1_281, 78_497, 999_983),
            (4_096, 78_497, 999_983),
        ] {
            let primes = presieve(bits);
            assert_eq!(primes.len(), count, "{bits} bits");
            assert_eq!(
                primes.last().map(|&p| u64::from(p)),
                Some(last),
                "{bits} bits"
            );
            assert!(primes.iter().all(|&p| p % 2 == 1));
            assert!(primes.windows(2).all(|w| w[0] < w[1]));
        }
    }

    /// The timing probe behind the tiers: for each size, the mean time over the same random
    /// odd starts of the direct scan against the window presieve at every bound, and of
    /// `next_prime` at its pinned tier. `prev_prime` is the same search stepping down. The
    /// scan and the two smallest bounds are never in the race above a thousand bits, and
    /// cost seconds there.
    #[test]
    #[ignore = "a timing probe, not a test: run it with --ignored --nocapture"]
    fn timings() {
        use std::hint::black_box;
        use std::time::Instant;

        use crate::primality::SMALL_PRIMES;

        // The sizes, each with its sample count — denser around the tiers' crossovers.
        const PLAN: [(usize, usize); 23] = [
            (32, 2000),
            (64, 1000),
            (65, 400),
            (96, 300),
            (128, 200),
            (144, 200),
            (176, 120),
            (192, 120),
            (256, 60),
            (384, 30),
            (416, 60),
            (448, 60),
            (480, 60),
            (512, 60),
            (576, 40),
            (640, 30),
            (768, 12),
            (1024, 12),
            (1152, 8),
            (1280, 8),
            (1408, 6),
            (1536, 6),
            (2048, 2),
        ];

        let small: Vec<u32> = SMALL_PRIMES[1..].iter().map(|&p| p as u32).collect();
        let bounds: [(u64, &[u32]); 5] = [
            (100, &small),
            (1_000, PrimeList::TenThousand.odd_primes_to(1_000)),
            (10_000, PrimeList::TenThousand.odd_primes_to(10_000)),
            (100_000, PrimeList::Million.odd_primes_to(100_000)),
            (1_000_000, PrimeList::Million.odd_primes_to(1_000_000)),
        ];

        /// The mean time of `f` over the starts, in microseconds.
        fn mean<R>(starts: &[UBig], mut f: impl FnMut(&UBig) -> R) -> f64 {
            let start = Instant::now();
            for n in starts {
                black_box(f(n));
            }
            start.elapsed().as_secs_f64() * 1e6 / starts.len() as f64
        }
        let cell = |t: Option<f64>| {
            t.map(|t| {
                if t >= 1e6 {
                    format!("{:.2}s", t / 1e6)
                } else if t >= 1e3 {
                    format!("{:.2}ms", t / 1e3)
                } else {
                    format!("{t:.2}")
                }
            })
            .unwrap_or_else(|| "-".to_string())
        };

        println!(
            "{:>5} {:>4} | {:>9} | {:>9} {:>9} {:>9} {:>9} {:>9} | {:>7} | {:>9}",
            "bits", "n", "scan", "1e2", "1e3", "1e4", "1e5", "1e6", "best", "pinned"
        );
        for &(bits, samples) in &PLAN {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5EED_0000 + bits as u64);
            let starts: Vec<UBig> = (0..samples).map(|_| random_odd(bits, &mut rng)).collect();
            let first = |n: &UBig| n + if n.bit(0) { 2u8 } else { 1u8 };
            let race = bits <= 1024;
            let scan_up = race.then(|| mean(&starts, |n| scan(first(n), Way::Up)));
            let times: Vec<Option<f64>> = bounds
                .iter()
                .enumerate()
                .map(|(i, &(_, primes))| {
                    (race || i >= 2).then(|| mean(&starts, |n| seek(first(n), Way::Up, primes)))
                })
                .collect();
            let next = mean(&starts, next_prime);
            let names = ["scan", "1e2", "1e3", "1e4", "1e5", "1e6"];
            let best = std::iter::once(scan_up)
                .chain(times.iter().copied())
                .zip(names)
                .filter_map(|(t, name)| t.map(|t| (t, name)))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map_or(String::new(), |(_, name)| name.to_string());
            println!(
                "{:>5} {:>4} | {:>9} | {:>9} {:>9} {:>9} {:>9} {:>9} | {:>7} | {:>9}",
                bits,
                samples,
                cell(scan_up),
                cell(times[0]),
                cell(times[1]),
                cell(times[2]),
                cell(times[3]),
                cell(times[4]),
                best,
                cell(Some(next)),
            );
        }
    }
}
