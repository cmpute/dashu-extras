//! `prime_segments` — the primes by segment, and their products.
//!
//! The sieve of Eratosthenes, segmented and odd-only: the base primes (those up to `√limit`)
//! are found once by a small monolithic sieve, then every segment of `2¹⁹`
//! numbers is cleared independently — one bit per odd number, a segment's flags never more
//! than 32 KiB. A large limit therefore costs no more than one segment in memory, and the
//! primes come out in ascending order segment by segment ([`prime_segments`]).
//!
//! On top of it sit [`primes_up_to`] (the flatten), [`primorial_segments`] (each segment's
//! primes multiplied into one piece, four primes per `u128` leaf) and [`primorial`] (the
//! pieces multiplied by a balanced [`product`](crate::product)) — the shapes the batch
//! remainder entry points ([`crate::remainder_tree`], [`crate::remainder_tree_pieces`])
//! consume. Two sieved lists are kept for the crate's own kernels ([`PrimeList`]): the
//! primes up to 10 000 and up to 1 000 000, each built once.

use std::iter::FusedIterator;
use std::sync::OnceLock;

use dashu_int::UBig;

use crate::batch::product;

/// The odd numbers per segment — the segment covers twice as many, and its flags are a bit
/// per odd number: `2¹⁸` bits, 32 KiB.
const SEGMENT_ODDS: u64 = 1 << 18;

/// The numbers per segment — even, so that every segment starts and ends on even numbers and
/// the odd-only bit packing has a fixed shape.
const SEGMENT_NUMBERS: u64 = SEGMENT_ODDS * 2;

/// The primes up to `limit`, segment by segment; each vector ascending and never empty, the
/// whole stream ascending from 2. Segmented so that a large limit needs no more than one
/// segment in memory: the base primes (up to `√limit`) are sieved once, then every segment —
/// `2¹⁹` numbers, one bit per odd number — is cleared on its own.
///
/// The final segment covers the tail: the last vector carries every prime up to and
/// including `limit`. For the whole list at once, [`primes_up_to`] is the flatten.
///
/// # Panics
///
/// If `limit` exceeds `u32::MAX`, which the primes cannot represent.
///
/// # Examples
///
/// ```
/// # use dashu_ntheory::prime_segments;
/// // Every segment below 2¹⁹ numbers is the whole list — the segmentation shows above it.
/// let mut segments = prime_segments(30);
/// assert_eq!(segments.next(), Some(vec![2u32, 3, 5, 7, 11, 13, 17, 19, 23, 29]));
/// assert_eq!(segments.next(), None);
/// ```
#[track_caller]
pub fn prime_segments(limit: u64) -> impl FusedIterator<Item = Vec<u32>> + Clone {
    // No function name in the message: the public entries (`primes_up_to`, `primorial`,
    // `primorial_segments`) funnel through here, and their `#[track_caller]` chain points
    // the panic at the caller's own line — the message attributes to no single entry.
    assert!(
        limit <= u32::MAX as u64,
        "the limit exceeds u32::MAX, which the primes cannot represent"
    );
    Segments {
        limit,
        lo: 0,
        base_primes: odd_base_primes(limit),
    }
}

/// All primes up to `limit`, ascending, `2` first. The flatten of
/// [`prime_segments`] — [`primorial`] is their product.
///
/// # Panics
///
/// If `limit` exceeds `u32::MAX`, which the primes cannot represent.
///
/// # Examples
///
/// ```
/// # use dashu_ntheory::primes_up_to;
/// assert!(primes_up_to(1).is_empty());
/// assert_eq!(primes_up_to(2), [2]);
/// assert_eq!(primes_up_to(30), [2u32, 3, 5, 7, 11, 13, 17, 19, 23, 29]);
/// ```
#[must_use]
#[track_caller]
pub fn primes_up_to(limit: u64) -> Vec<u32> {
    let mut out = Vec::new();
    for segment in prime_segments(limit) {
        out.extend(segment);
    }
    out
}

/// The product of the primes up to `limit` (2 included) — the primorial `limit#` — as one
/// [`UBig`], multiplied by a balanced [`product`] of the segments' pieces (four primes per
/// `u128` leaf). `1` below `limit = 2` (the empty product).
///
/// # Panics
///
/// If `limit` exceeds `u32::MAX`, which the primes cannot represent.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::primorial;
/// assert_eq!(primorial(1), UBig::ONE);
/// assert_eq!(primorial(2), UBig::from(2u8));
/// assert_eq!(primorial(10), UBig::from(210u16)); // 2·3·5·7
/// assert_eq!(primorial(11), UBig::from(2310u16)); // 2·3·5·7·11
/// ```
#[must_use]
#[track_caller]
pub fn primorial(limit: u64) -> UBig {
    product(primorial_segments(limit))
}

/// The primorial of `limit` as one [`UBig`] piece per sieve segment: piece *k* is the product
/// of the primes of `k`-th segment of [`prime_segments`] (a segment is never empty, so the
/// pieces are never 1). Their product is [`primorial`], and the pieces are the shapes
/// [`remainder_tree_pieces`](crate::remainder_tree_pieces) reduces against a modulus tree on
/// their own — the whole primorial is never formed.
///
/// # Panics
///
/// If `limit` exceeds `u32::MAX`, which the primes cannot represent.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::{primorial, primorial_segments};
/// // Below 2¹⁹ numbers the whole primorial is one piece.
/// assert_eq!(primorial_segments(30).collect::<Vec<_>>(), [UBig::from(2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23 * 29u64)]);
/// ```
#[track_caller]
pub fn primorial_segments(limit: u64) -> impl FusedIterator<Item = UBig> + Clone {
    prime_segments(limit).map(|segment| {
        product(segment.chunks(4).map(|chunk| {
            // Up to four primes below 2³² multiply into one `u128` — a leaf that never
            // allocates (`UBig` holds two words inline).
            UBig::from(chunk.iter().map(|&p| p as u128).product::<u128>())
        }))
    })
}

/// The segment iterator behind [`prime_segments`].
#[derive(Clone)]
struct Segments {
    /// The inclusive upper end.
    limit: u64,
    /// The segment's first number — even, a multiple of [`SEGMENT_NUMBERS`].
    lo: u64,
    /// The odd primes up to `√limit`: each clears its multiples in every segment.
    base_primes: Vec<u32>,
}

impl Iterator for Segments {
    type Item = Vec<u32>;

    fn next(&mut self) -> Option<Vec<u32>> {
        loop {
            if self.lo > self.limit {
                return None;
            }
            // The segment `[lo, hi)`: the full width in the interior (a multiple of
            // `SEGMENT_NUMBERS`, hence even), the tail at the end.
            let hi = (self.lo + SEGMENT_NUMBERS).min(self.limit + 1);
            let first = self.lo == 0;
            let primes = sieve_segment(self.lo, hi, &self.base_primes, first && self.limit >= 2);
            self.lo = hi;
            // A segment without primes — only the tail below its second prime can be one —
            // is not yielded.
            if !primes.is_empty() {
                return Some(primes);
            }
        }
    }
}

impl FusedIterator for Segments {}

/// The primes of the segment `[lo, hi)` — `lo` even, `hi` exclusive — ascending, by the odd
/// base primes. `lo + 2·slot + 1` is the odd number of bit `slot`; `lead_2` puts `2` first
/// (the first segment's job).
fn sieve_segment(lo: u64, hi: u64, base_primes: &[u32], lead_2: bool) -> Vec<u32> {
    // The odd numbers of the segment, one bit each: `count` slots, the tail bits beyond the
    // last odd number cleared.
    let count = ((hi - lo + u64::from(hi % 2 == 0)) / 2) as usize;
    if count == 0 {
        // `limit` below 2: not even the number 1 is in the segment.
        return Vec::new();
    }
    let words = count.div_ceil(u64::BITS as usize);
    let mut flags = vec![u64::MAX; words];
    if count % u64::BITS as usize != 0 {
        flags[words - 1] >>= u64::BITS - (count % u64::BITS as usize) as u32;
    }
    if lo == 0 {
        // The number 1 — bit 0 of the first segment — is not a prime.
        flags[0] &= !1;
    }
    for &p in base_primes {
        let p = p as u64;
        // The least odd multiple of `p` in the segment, never below `p²` (below that, the
        // multiples' other factor is smaller than `p` and has cleared them already).
        let mut start = p * p;
        if start < lo {
            start = lo.div_ceil(p) * p;
            if start % 2 == 0 {
                start += p;
            }
        }
        if start >= hi {
            continue;
        }
        let first_slot = ((start - lo - 1) / 2) as usize;
        // Stride `p` slots — a stride of `2p` in numbers keeps the multiples odd.
        for slot in (first_slot..count).step_by(p as usize) {
            flags[slot / u64::BITS as usize] &= !(1 << (slot % u64::BITS as usize));
        }
    }
    let mut primes = Vec::new();
    if lead_2 {
        primes.push(2u32);
    }
    for (wi, &word) in flags.iter().enumerate() {
        let mut rest = word;
        while rest != 0 {
            let bit = rest.trailing_zeros();
            let number = lo + 1 + 2 * ((wi as u64) * u64::BITS as u64 + bit as u64);
            primes.push(number as u32);
            rest &= rest - 1;
        }
    }
    primes
}

/// The odd primes up to `√limit` ascending — the base primes every segment is cleared with —
/// by a small monolithic odd-only sieve.
fn odd_base_primes(limit: u64) -> Vec<u32> {
    // `floor(√limit)`, corrected against floating-point rounding.
    let mut root = (limit as f64).sqrt() as u64;
    while root > 0 && root * root > limit {
        root -= 1;
    }
    while (root + 1) * (root + 1) <= limit {
        root += 1;
    }
    if root < 3 {
        return Vec::new();
    }
    // One bit per odd number in `[3, root]`.
    let count = ((root - 1) / 2) as usize; // the odds 3, 5, …, root
    let mut flags = vec![u64::MAX; count.div_ceil(u64::BITS as usize)];
    if count % u64::BITS as usize != 0 {
        let last = flags.len() - 1;
        flags[last] >>= u64::BITS - (count % u64::BITS as usize) as u32;
    }
    // slot s ↔ the odd number 2s + 3
    for slot in 0..count {
        let p = 2 * slot as u64 + 3;
        if p * p > root {
            break;
        }
        if flags[slot / u64::BITS as usize] & (1 << (slot % u64::BITS as usize)) == 0 {
            continue;
        }
        let first_square_slot = ((p * p - 3) / 2) as usize;
        for s in (first_square_slot..count).step_by(p as usize) {
            flags[s / u64::BITS as usize] &= !(1 << (s % u64::BITS as usize));
        }
    }
    let mut primes = Vec::new();
    for (wi, &word) in flags.iter().enumerate() {
        let mut rest = word;
        while rest != 0 {
            let bit = rest.trailing_zeros();
            primes.push((2 * ((wi as u64) * u64::BITS as u64 + bit as u64) + 3) as u32);
            rest &= rest - 1;
        }
    }
    primes
}

/// A sieved prime list, built once on its first use and shared by every caller afterward —
/// `factor_pm1`'s stage one and the neighboring primes' presieve ([`crate::next_prime`])
/// take prefixes of these.
#[derive(Clone, Copy)]
pub(crate) enum PrimeList {
    /// The primes up to 10 000.
    TenThousand,
    /// The primes up to 1 000 000.
    Million,
}

impl PrimeList {
    /// The list's primes, ascending with `2` first.
    pub(crate) fn get(self) -> &'static [u32] {
        static TEN_THOUSAND: OnceLock<Vec<u32>> = OnceLock::new();
        static MILLION: OnceLock<Vec<u32>> = OnceLock::new();
        let (cell, limit) = match self {
            Self::TenThousand => (&TEN_THOUSAND, 10_000),
            Self::Million => (&MILLION, 1_000_000),
        };
        cell.get_or_init(|| primes_up_to(limit))
    }

    /// The list's odd primes up to `bound`, ascending — a prefix of the list with `2`
    /// dropped. A bound inside the list always answers; one beyond it ends at the list's last
    /// prime.
    pub(crate) fn odd_primes_to(self, bound: u64) -> &'static [u32] {
        let all = self.get();
        &all[1..all.partition_point(|&p| u64::from(p) <= bound)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::is_probable_prime;
    use crate::primality::sieve;
    use dashu_base::BitTest;

    /// The kept lists are the sieve's own output, and the odd prefixes cut at the bounds the
    /// kernels use: every prime up to the bound but `2`, whatever lands between two primes.
    #[test]
    fn kept_lists_and_odd_prefixes() {
        for (list, last) in [
            (PrimeList::TenThousand, 9_973u32),
            (PrimeList::Million, 999_983),
        ] {
            let all = list.get();
            assert_eq!(all, primes_up_to(u64::from(last)), "the {last} list");
            for bound in [
                997u64, 1_000, 1_003, 9_973, 9_974, 100_000, 999_983, 1_000_000,
            ] {
                let expect: Vec<u32> = all
                    .iter()
                    .copied()
                    .filter(|&p| p != 2 && u64::from(p) <= bound)
                    .collect();
                assert_eq!(list.odd_primes_to(bound), expect, "bound {bound}");
            }
        }
        assert_eq!(PrimeList::TenThousand.odd_primes_to(1_000).len(), 167);
        assert_eq!(PrimeList::TenThousand.odd_primes_to(10_000).len(), 1_228);
        assert_eq!(PrimeList::Million.odd_primes_to(100_000).len(), 9_591);
        assert_eq!(PrimeList::Million.odd_primes_to(1_000_000).len(), 78_497);
    }

    /// The π counts pinned at the standard sizes — every decimal decade to a million and
    /// the powers of two at 20 and 24 bits, the latter spanning several segments.
    #[test]
    fn prime_counts_pinned() {
        let counts = [
            (10, 4),
            (100, 25),
            (1_000, 168),
            (10_000, 1_229),
            (100_000, 9_592),
            (1_000_000, 78_498),
        ];
        for (limit, pi) in counts {
            assert_eq!(primes_up_to(limit).len() as u64, pi, "π({limit})");
        }
        assert_eq!(primes_up_to(1 << 20).len(), 82_025);
        assert_eq!(primes_up_to(1 << 24).len(), 1_077_871);
    }

    /// Both directions against trial division to 10⁵: every listed value is prime by
    /// [`is_probable_prime`], and every value prime by [`is_probable_prime`] is listed.
    #[test]
    fn matches_trial_division_to_100_000() {
        let primes = primes_up_to(100_000);
        for n in 0..=100_000u64 {
            assert_eq!(
                primes.binary_search(&(n as u32)).is_ok(),
                is_probable_prime(&UBig::from(n)),
                "{n}"
            );
        }
    }

    /// Equal to the crate's monolithic sieve — the tests' oracle — across the segment
    /// boundaries: one, two and three segments, each probed at the boundary itself and
    /// straddling it.
    #[test]
    fn matches_the_monolithic_sieve_across_segments() {
        let seg = SEGMENT_NUMBERS;
        for limit in [
            seg - 1,
            seg,
            seg + 1,
            2 * seg - 1,
            2 * seg,
            2 * seg + 1,
            3 * seg + 12_345,
        ] {
            let flags = sieve(limit as usize);
            let oracle: Vec<u32> = (0..=limit)
                .filter(|&n| flags[n as usize])
                .map(|n| n as u32)
                .collect();
            assert_eq!(primes_up_to(limit), oracle, "limit = {limit}");
        }
    }

    /// The segmentation is in the shape, not the values: the segment count follows the
    /// nonempty segments (a primeless tail — the limits `2¹⁹` and `2²⁰`, whose tails hold
    /// only the even power of two — is not yielded), the values ascend across the whole
    /// stream, and the first segment leads with 2.
    #[test]
    fn segment_shapes() {
        let seg = SEGMENT_NUMBERS;
        for (limit, segments) in [
            (0, 0),
            (1, 0),
            (2, 1),
            (seg - 1, 1),
            (seg, 1),
            (2 * seg, 2),
            (3 * seg, 3),
        ] {
            let collected: Vec<Vec<u32>> = prime_segments(limit).collect();
            assert_eq!(collected.len(), segments, "limit = {limit}");
            assert!(!collected.iter().any(Vec::is_empty), "limit = {limit}");
            let flat: Vec<u32> = collected.iter().flatten().copied().collect();
            assert!(
                flat.windows(2).all(|w| w[0] < w[1]),
                "not ascending at {limit}"
            );
            if limit >= 2 {
                assert_eq!(flat[0], 2, "the first prime at {limit}");
            }
        }
    }

    /// The primes cannot represent a limit above `u32::MAX`.
    #[test]
    #[should_panic(expected = "the limit exceeds u32::MAX")]
    fn panics_above_u32_max() {
        drop(primes_up_to(u32::MAX as u64 + 1));
    }

    /// The primorials pinned: 1 below the first prime, then the products of the prime
    /// prefixes — 10# = 210, 11# = 2310, 29# = 6 469 693 230 and 31# = 200 560 490 130.
    #[test]
    fn primorials_pinned() {
        assert_eq!(primorial(0), UBig::ONE);
        assert_eq!(primorial(1), UBig::ONE);
        assert_eq!(primorial(2), UBig::from(2u8));
        assert_eq!(primorial(3), UBig::from(6u8));
        assert_eq!(primorial(4), UBig::from(6u8));
        assert_eq!(primorial(10), UBig::from(210u16));
        assert_eq!(primorial(11), UBig::from(2310u16));
        assert_eq!(primorial(29), UBig::from(6_469_693_230u64));
        assert_eq!(primorial(31), UBig::from(200_560_490_130u64));
    }

    /// The primorial is the product of the explicit prime list, and its bit length sits in
    /// the interval the logarithms fix: `Σ⌊log₂p⌋ < bit_len ≤ Σ⌊log₂p⌋ + π(limit)`.
    #[test]
    fn primorial_matches_the_prime_list() {
        for limit in [50u64, 100, 257, 1_000] {
            let primes = primes_up_to(limit);
            let product: UBig = primes.iter().map(|&p| UBig::from(p as u64)).product();
            assert_eq!(primorial(limit), product, "limit = {limit}");
            let floor_sum: u32 = primes.iter().map(|&p| u64::from(p).ilog2()).sum();
            let count = primes.len() as u32;
            let bits = primorial(limit).bit_len() as u32;
            assert!(
                bits > floor_sum && bits <= floor_sum + count,
                "limit = {limit}"
            );
        }
    }

    /// The pieces multiply back to the whole, none of them 1: three full segments and the
    /// empty fourth (the tail holds no primes), whose skip the piece count pins.
    #[test]
    fn primorial_pieces_multiply_back() {
        let limit = 3 * SEGMENT_NUMBERS;
        let pieces: Vec<UBig> = primorial_segments(limit).collect();
        let segments_with_primes = prime_segments(limit).filter(|s| !s.is_empty()).count();
        assert_eq!(pieces.len(), segments_with_primes);
        assert!(pieces.iter().all(|p| !p.is_one()));
        let whole: UBig = pieces.iter().product();
        assert_eq!(whole, primorial(limit));
    }
}
