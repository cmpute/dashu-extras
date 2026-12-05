//! The periodic continued fraction — Lagrange's signature of the quadratic world.
//!
//! [`PeriodicContinuedFraction`] is a first-class value, not a conversion that dumps
//! digits: the pre-period and repeating period are both exact (the `(P, Q)` iteration,
//! integer-only), [`to_surd`](PeriodicContinuedFraction::to_surd) is the
//! exact inverse (the period's Möbius fixed point), convergents stream exactly,
//! and `Display`/`FromStr` render the `[a₀; (b₁, …, bₘ)]` notation.

use core::str::FromStr;
use dashu_base::{DivRem, Sign, SquareRoot, UnsignedAbs};
use dashu_int::IBig;
use dashu_ratio::RBig;
use std::collections::HashMap;

use crate::surd::QuadraticSurd;

/// A (possibly finite) regular continued fraction: the pre-period `prefix` (starting with
/// `a₀`, any sign, then entries `≥ 1`) and the repeating `period` (entries `≥ 1`, or
/// empty for a rational value).
///
/// A value type: `Eq`/`Hash` are structural on `(prefix, period)` — two spellings may
/// denote the same surd (`[2; (2)]` vs `[2; (2, 2)]`); canonical-spelling normalization is
/// deliberately not attempted, and [`to_surd`](Self::to_surd) is the semantic equality.
///
/// # Examples
///
/// ```
/// use dashu_quadratic::{PeriodicContinuedFraction, QuadraticSurd};
///
/// let sqrt2 = QuadraticSurd::sqrt_part(2);
/// assert_eq!(sqrt2.to_continued_fraction().to_string(), "[1; (2)]");
///
/// // Lagrange's converse: parse the notation, recover the exact surd.
/// let cf = "[2; (1, 1, 1, 4)]".parse::<PeriodicContinuedFraction>().unwrap();
/// assert_eq!(cf.to_surd(), QuadraticSurd::sqrt_part(7));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PeriodicContinuedFraction {
    /// `a₀` (any sign), then `a₁…` — all entries after the first are `≥ 1`.
    pub(crate) prefix: Vec<IBig>,
    /// The repeating block `b₁…bₘ`, all `≥ 1`; empty ⟺ the value is rational.
    pub(crate) period: Vec<IBig>,
}

impl PeriodicContinuedFraction {
    /// Constructs from validated parts.
    ///
    /// # Panics
    ///
    /// If `prefix` is empty (every value needs its `a₀`), if any entry after the first is
    /// `< 1`, or if any period entry is `< 1`.
    #[track_caller]
    pub fn new(prefix: Vec<IBig>, period: Vec<IBig>) -> PeriodicContinuedFraction {
        assert!(
            !prefix.is_empty(),
            "PeriodicContinuedFraction: prefix must hold a₀"
        );
        for a in prefix.iter().skip(1) {
            assert!(
                *a >= IBig::ONE,
                "PeriodicContinuedFraction: entries after a₀ must be ≥ 1"
            );
        }
        for b in &period {
            assert!(
                *b >= IBig::ONE,
                "PeriodicContinuedFraction: period entries must be ≥ 1"
            );
        }
        PeriodicContinuedFraction { prefix, period }
    }

    /// The pre-period `[a₀, a₁, …]` (`a₀` any sign, later entries `≥ 1`).
    pub fn prefix(&self) -> &[IBig] {
        &self.prefix
    }

    /// The repeating period `[b₁, …, bₘ]` (all `≥ 1`); empty for a rational value.
    pub fn period(&self) -> &[IBig] {
        &self.period
    }

    /// Whether the value is rational (empty period — the expansion is finite).
    pub fn is_rational(&self) -> bool {
        self.period.is_empty()
    }

    /// The value as a rational, if the expansion is finite.
    pub fn to_rational(&self) -> Option<RBig> {
        let (p, q) = self.convergent_at(self.prefix.len() - 1);
        Some(RBig::from_parts(p, q.unsigned_abs()))
    }

    /// The exact inverse — the value as a [`QuadraticSurd`].
    ///
    /// The periodic tail `τ` is the positive fixed point of the period's Möbius
    /// transformation (`γτ² + (δ − α)τ − β = 0`, one exact quadratic-formula evaluation);
    /// the prefix matrix then maps `τ` to the value — one more exact evaluation,
    /// normalized to the canonical quadruple by [`QuadraticSurd::new`]. A finite
    /// expansion is the plain convergent recursion (rational).
    pub fn to_surd(&self) -> QuadraticSurd {
        if self.period.is_empty() {
            let (p, q) = self.convergent_at(self.prefix.len() - 1);
            return QuadraticSurd::from(RBig::from_parts(p, q.unsigned_abs()));
        }
        // The period convergents (α, β, γ, δ) = (p_m, p_{m−1}, q_m, q_{m−1}).
        let (alpha, beta, gamma, delta) = self.convergent_matrix(&self.period);
        // τ = (u + √disc)/w is the positive root of γτ² + (δ − α)τ − β = 0.
        let u = &alpha - &delta;
        let w = &gamma + &gamma;
        let disc = &u * &u + (&beta * &gamma) * 4u8;
        // The prefix convergents (A, B, C, D); the empty prefix is the identity.
        let (a, b, c, d) = self.convergent_matrix(&self.prefix);
        // value = (Aτ + B)/(Cτ + D), rationalized over the conjugate of the denominator:
        // P + Q√disc over R.
        let x = &a * &u + &b * &w;
        let y = &c * &u + &d * &w;
        let p = &x * &y - &a * &c * &disc;
        let q = &w * (&a * &d - &b * &c);
        let r = &y * &y - &c * &c * &disc;
        QuadraticSurd::new(p, q, disc, r)
    }

    /// The lazy stream of convergents `(pₙ, qₙ)` — infinite for a periodic fraction,
    /// exactly `prefix.len()` items for a rational one.
    pub fn convergents(&self) -> Convergents<'_> {
        Convergents { cf: self, n: 0 }
    }

    /// The `n`-th convergent (0-based: `p₀/q₀` from `a₀` alone), by the classical
    /// two-term recurrence `pᵢ = aᵢ·pᵢ₋₁ + pᵢ₋₂` over prefix and repeating period.
    ///
    /// # Panics
    ///
    /// If the expansion is finite and `n` is past its last convergent.
    #[track_caller]
    pub fn nth_convergent(&self, n: usize) -> (IBig, IBig) {
        self.convergent_at(n)
    }

    /// The digit at sequence index `k` (prefix first, then the period cycled forever).
    fn digit(&self, k: usize) -> &IBig {
        if k < self.prefix.len() {
            &self.prefix[k]
        } else if self.period.is_empty() {
            panic!("PeriodicContinuedFraction: convergent {k} of a finite expansion");
        } else {
            &self.period[(k - self.prefix.len()) % self.period.len()]
        }
    }

    /// The convergent at index `n` (seeds `p₋₂ = 0, p₋₁ = 1`, mirrored for `q`).
    fn convergent_at(&self, n: usize) -> (IBig, IBig) {
        let mut p_prev = IBig::ONE; // p₋₁
        let mut p_prev2 = IBig::ZERO; // p₋₂
        let mut q_prev = IBig::ZERO; // q₋₁
        let mut q_prev2 = IBig::ONE; // q₋₂
        for i in 0..=n {
            let a = self.digit(i);
            let p = a * &p_prev + &p_prev2;
            let q = a * &q_prev + &q_prev2;
            p_prev2 = p_prev;
            p_prev = p;
            q_prev2 = q_prev;
            q_prev = q;
        }
        (p_prev, q_prev)
    }

    /// The convergent matrix `[[p_k, p_{k−1}], [q_k, q_{k−1}]]` of a digit block.
    fn convergent_matrix(&self, digits: &[IBig]) -> (IBig, IBig, IBig, IBig) {
        let mut p_prev = IBig::ONE;
        let mut p_prev2 = IBig::ZERO;
        let mut q_prev = IBig::ZERO;
        let mut q_prev2 = IBig::ONE;
        for a in digits {
            let p = a * &p_prev + &p_prev2;
            let q = a * &q_prev + &q_prev2;
            p_prev2 = p_prev;
            p_prev = p;
            q_prev2 = q_prev;
            q_prev = q;
        }
        (p_prev, p_prev2, q_prev, q_prev2)
    }
}

impl QuadraticSurd {
    /// The exact periodic continued fraction — **the** quadratic signature: the complete
    /// pre-period and repeating period, by the integer-only `(P, Q)` iteration.
    ///
    /// Rational values get Euclid's finite expansion (empty period); negative values use
    /// the floor convention (`a₀` may be negative, all later entries `≥ 1`).
    pub fn to_continued_fraction(&self) -> PeriodicContinuedFraction {
        if self.is_rational() {
            // is_rational ⟹ Some; Euclid on p/r.
            return PeriodicContinuedFraction::from(self.to_rational().expect("rational"));
        }
        // Standard form α₀ = (P₀ + ε·√D)/Q₀ with ε = sign(q) preserved by the
        // iteration, and the divisibility invariant Q₀ | D − P₀² holding by
        // construction: multiply through by the denominator — P₀ = p·r, Q₀ = r²,
        // D = q²·r²·d (positive non-square).
        let (p, q, d, r) = self.to_parts();
        let dd = q * q * r * d * r;
        let s = IBig::from(dd.clone().unsigned_abs().sqrt());
        let eps_positive = q.sign() == Sign::Positive;

        let mut state = (p * r, r * r);
        let mut digits: Vec<IBig> = Vec::new();
        let mut seen: HashMap<(IBig, IBig), usize> = HashMap::new();
        loop {
            // The complete quotient is a function of (P, Q) alone and the step is
            // deterministic; the states are bounded (|P| ≤ ⌊√D⌋ + |Q₀| after the first
            // step, Q | D − P²), so a state must repeat — and from its first repetition
            // the emission is periodic. This is Lagrange's theorem by counting.
            if let Some(&j) = seen.get(&state) {
                if j == 0 {
                    // The value is purely periodic (a reduced quadratic irrational —
                    // a₀ ≥ 1, so the period stays legal): the stream cycle is all of
                    // `digits`, and the tail after a₀ is the cycle *rotated* to start
                    // at index 1.
                    let mut period = digits.clone();
                    period.rotate_left(1);
                    digits.truncate(1);
                    return PeriodicContinuedFraction::new(digits, period);
                }
                let period = digits.split_off(j);
                return PeriodicContinuedFraction::new(digits, period);
            }
            seen.insert(state.clone(), digits.len());
            let (pp, qq) = &state;
            let a = floor_pq(pp, qq, &s, eps_positive);
            digits.push(a.clone());
            let p_next = &a * qq - pp;
            // The invariant Q | D − P² holds throughout — the division is exact.
            let (q_next, rem) = DivRem::div_rem(dd.clone() - &p_next * &p_next, qq.clone());
            debug_assert!(rem.is_zero(), "the (P, Q) divisibility invariant failed");
            state = (p_next, q_next);
        }
    }
}

/// The floor of `(P + ε·√D)/Q` with `s = ⌊√D⌋` precomputed, `√D` irrational, `Q ≠ 0`.
///
/// With `Q > 0` and `ε = +1`: `⌊(P + s)/Q⌋` (writing `√D = s + f`, `0 < f < 1`, the
/// fractional part of `(P+s)/Q` is a multiple of `1/Q`, so adding `f/Q < 1/Q` never
/// crosses the next integer). With `ε = −1`: one Euclidean division plus the `rem = 0`
/// correction. A negative `Q` negates the value: `⌊−x⌋ = −⌊x⌋ − 1` for the non-integer
/// `x` (irrational throughout).
fn floor_pq(p: &IBig, q: &IBig, s: &IBig, eps_positive: bool) -> IBig {
    if q.sign() == Sign::Negative {
        let inner = floor_pq(p, &(-q), s, eps_positive);
        return -(inner + IBig::ONE);
    }
    let num = if eps_positive { p + s } else { p - s };
    let (mut floor, rem) = floor_div_rem(num, q.clone());
    if !eps_positive && rem.is_zero() {
        // (rem − f)/Q ∈ (−1/Q, 0): one lower.
        floor -= IBig::ONE;
    }
    floor
}

/// Euclidean floor division: `num = q·den + rem` with `0 ≤ rem < den` (`den > 0`).
pub(crate) fn floor_div_rem(num: IBig, den: IBig) -> (IBig, IBig) {
    let (q, r) = DivRem::div_rem(num.clone(), den.clone());
    if !r.is_zero() && num.sign() == Sign::Negative {
        (q - IBig::ONE, r + den)
    } else {
        (q, r)
    }
}

/// The lazy convergent stream of a [`PeriodicContinuedFraction`] — created by
/// [`convergents`](PeriodicContinuedFraction::convergents).
pub struct Convergents<'a> {
    cf: &'a PeriodicContinuedFraction,
    n: usize,
}

impl Iterator for Convergents<'_> {
    type Item = (IBig, IBig);

    fn next(&mut self) -> Option<(IBig, IBig)> {
        if self.cf.is_rational() && self.n >= self.cf.prefix.len() {
            return None;
        }
        let item = self.cf.nth_convergent(self.n);
        self.n += 1;
        Some(item)
    }
}

impl From<RBig> for PeriodicContinuedFraction {
    /// Euclid's finite expansion of a rational (empty period); `a₀` carries the floor
    /// convention for negatives.
    fn from(x: RBig) -> PeriodicContinuedFraction {
        let mut num = x.numerator().clone();
        let den = IBig::from(x.denominator().clone());
        let mut digits = Vec::new();
        let mut den = den;
        loop {
            let (a, rem) = floor_div_rem(num, den.clone());
            digits.push(a);
            if rem.is_zero() {
                return PeriodicContinuedFraction::new(digits, Vec::new());
            }
            // x = a + rem/den; the next complete quotient is den/rem.
            num = den;
            den = rem;
        }
    }
}

impl From<QuadraticSurd> for PeriodicContinuedFraction {
    fn from(s: QuadraticSurd) -> PeriodicContinuedFraction {
        s.to_continued_fraction()
    }
}

/// The error produced by [`PeriodicContinuedFraction`]'s `FromStr`: malformed bracket
/// notation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParseContinuedFractionError;

impl core::fmt::Display for ParseContinuedFractionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(
            "malformed continued fraction (expected `[a0; (b1, ..., bm)]` or `[a0; c1, ..., ck]`)",
        )
    }
}

impl std::error::Error for ParseContinuedFractionError {}

impl FromStr for PeriodicContinuedFraction {
    type Err = ParseContinuedFractionError;

    /// Parses the bracket notation of `Display`: `[a₀; (b₁, …, bₘ)]` (periodic) or
    /// `[a₀; c₁, …, cₖ]` (finite); whitespace between tokens is ignored.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut chars = s.chars().peekable();
        let skip_ws = |chars: &mut std::iter::Peekable<core::str::Chars>| {
            while matches!(chars.peek(), Some(c) if c.is_whitespace()) {
                chars.next();
            }
        };
        let parse_int = |chars: &mut std::iter::Peekable<core::str::Chars>| -> Option<IBig> {
            skip_ws(chars);
            let mut text = String::new();
            if matches!(chars.peek(), Some('-')) {
                text.push('-');
                chars.next();
            }
            while matches!(chars.peek(), Some(c) if c.is_ascii_digit()) {
                text.push(chars.next().unwrap());
            }
            text.parse::<IBig>().ok()
        };

        skip_ws(&mut chars);
        if chars.next() != Some('[') {
            return Err(ParseContinuedFractionError);
        }
        let a0 = parse_int(&mut chars).ok_or(ParseContinuedFractionError)?;
        skip_ws(&mut chars);
        let (mut prefix, mut period) = (vec![a0], Vec::new());
        skip_ws(&mut chars);
        if chars.peek() == Some(&';') {
            chars.next();
            loop {
                skip_ws(&mut chars);
                // The period opens here — either directly after `;` or after a comma
                // following pre-period digits (the mixed `[-2; 1, 1, (2)]` form).
                if chars.peek() == Some(&'(') {
                    chars.next();
                    loop {
                        let b = parse_int(&mut chars).ok_or(ParseContinuedFractionError)?;
                        period.push(b);
                        skip_ws(&mut chars);
                        match chars.next() {
                            Some(',') => continue,
                            Some(')') => break,
                            _ => return Err(ParseContinuedFractionError),
                        }
                    }
                    break;
                }
                let Some(c) = parse_int(&mut chars) else {
                    break;
                };
                prefix.push(c);
                skip_ws(&mut chars);
                if chars.peek() != Some(&',') {
                    break;
                }
                chars.next();
            }
        }
        skip_ws(&mut chars);
        if chars.next() != Some(']') {
            return Err(ParseContinuedFractionError);
        }
        skip_ws(&mut chars);
        if chars.next().is_some() {
            return Err(ParseContinuedFractionError);
        }
        // Validation (same rules as new) mapped to the parse error.
        if prefix[1..].iter().any(|a| *a < IBig::ONE) || period.iter().any(|b| *b < IBig::ONE) {
            return Err(ParseContinuedFractionError);
        }
        Ok(PeriodicContinuedFraction { prefix, period })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::SurdKernels;
    use crate::surd::tests::SeededStream;
    use core::cmp::Ordering;
    use dashu_macros::ibig;

    fn cf(s: &str) -> PeriodicContinuedFraction {
        s.parse().expect("valid cf")
    }

    #[test]
    fn pinned_tables() {
        assert_eq!(
            QuadraticSurd::sqrt_part(2)
                .to_continued_fraction()
                .to_string(),
            "[1; (2)]"
        );
        assert_eq!(
            QuadraticSurd::sqrt_part(3)
                .to_continued_fraction()
                .to_string(),
            "[1; (1, 2)]"
        );
        assert_eq!(
            QuadraticSurd::sqrt_part(5)
                .to_continued_fraction()
                .to_string(),
            "[2; (4)]"
        );
        assert_eq!(
            QuadraticSurd::sqrt_part(7)
                .to_continued_fraction()
                .to_string(),
            "[2; (1, 1, 1, 4)]"
        );
        // √61: period length 11 — the classical stress case and the original Display example.
        let cf61 = QuadraticSurd::sqrt_part(61).to_continued_fraction();
        assert_eq!(cf61.period().len(), 11);
        assert_eq!(cf61.to_string(), "[7; (1, 4, 3, 1, 2, 2, 1, 3, 4, 1, 14)]");
        // φ — purely periodic.
        assert_eq!(
            QuadraticSurd::new(1, 1, 5, 2)
                .to_continued_fraction()
                .to_string(),
            "[1; (1)]"
        );
        // Pre-period + period.
        assert_eq!(
            QuadraticSurd::new(1, 1, 3, 2)
                .to_continued_fraction()
                .to_string(),
            "[1; (2, 1)]"
        );
        // Negative value: negative a₀, pre-period.
        let neg_sqrt2 = QuadraticSurd::sqrt_part(2).neg_ref();
        assert_eq!(
            neg_sqrt2.to_continued_fraction().to_string(),
            "[-2; 1, 1, (2)]"
        );
        // Rationals — Euclid's finite expansion.
        let r = RBig::from(ibig!(355)) / RBig::from(ibig!(113));
        assert_eq!(
            QuadraticSurd::from(r).to_continued_fraction().to_string(),
            "[3; 7, 16]"
        );
        assert_eq!(
            QuadraticSurd::from(-7i64)
                .to_continued_fraction()
                .to_string(),
            "[-7]"
        );
    }

    #[test]
    fn parse_round_trips_notation() {
        for text in [
            "[1; (2)]",
            "[2; (1, 1, 1, 4)]",
            "[7; (1, 4, 3, 1, 2, 2, 1, 3, 4, 1, 14)]",
            "[3; 7, 16]",
            "[-2; 1, 1, (2)]",
            "[0]",
        ] {
            let parsed = cf(text);
            assert_eq!(parsed.to_string(), text, "{text}");
        }
        // Whitespace between tokens is ignored (parsed value identical, not spelling).
        assert_eq!(cf("[ 1 ; ( 2 ) ]"), cf("[1; (2)]"));
        assert_eq!(cf("[ -2 ; 1 , 1 , ( 2 ) ]"), cf("[-2; 1, 1, (2)]"));
        assert!("[1; (0)]".parse::<PeriodicContinuedFraction>().is_err());
        assert!("[]".parse::<PeriodicContinuedFraction>().is_err());
        assert!("[1; 2, )".parse::<PeriodicContinuedFraction>().is_err());
        assert!("[1; (2)".parse::<PeriodicContinuedFraction>().is_err());
        assert!("1; (2)]".parse::<PeriodicContinuedFraction>().is_err());
        assert!(
            "[1; (2)] junk"
                .parse::<PeriodicContinuedFraction>()
                .is_err()
        );
        assert!("[1; (2, )]".parse::<PeriodicContinuedFraction>().is_err());
    }

    #[test]
    fn construction_validates() {
        let ok = PeriodicContinuedFraction::new(vec![ibig!(1)], vec![ibig!(2)]);
        assert_eq!(ok.to_string(), "[1; (2)]");
        assert!(
            std::panic::catch_unwind(|| { PeriodicContinuedFraction::new(Vec::new(), Vec::new()) })
                .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                PeriodicContinuedFraction::new(vec![ibig!(1), ibig!(0)], Vec::new())
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                PeriodicContinuedFraction::new(vec![ibig!(1)], vec![ibig!(0)])
            })
            .is_err()
        );
        // A negative a₀ is legal — the floor convention.
        assert_eq!(
            PeriodicContinuedFraction::new(vec![ibig!(-2), ibig!(1), ibig!(1)], vec![ibig!(2)])
                .to_string(),
            "[-2; 1, 1, (2)]"
        );
    }

    #[test]
    fn surd_round_trips_exact() {
        // The pinned vectors both ways.
        let vectors = [
            (QuadraticSurd::sqrt_part(2), "[1; (2)]"),
            (QuadraticSurd::sqrt_part(3), "[1; (1, 2)]"),
            (QuadraticSurd::sqrt_part(5), "[2; (4)]"),
            (QuadraticSurd::sqrt_part(7), "[2; (1, 1, 1, 4)]"),
            (
                QuadraticSurd::sqrt_part(61),
                "[7; (1, 4, 3, 1, 2, 2, 1, 3, 4, 1, 14)]",
            ),
            (QuadraticSurd::new(1, 1, 5, 2), "[1; (1)]"),
            (QuadraticSurd::new(1, 1, 3, 2), "[1; (2, 1)]"),
            (QuadraticSurd::sqrt_part(2).neg_ref(), "[-2; 1, 1, (2)]"),
            // A purely periodic value with cycle length 3: (4+√37)/7 = overline(1, 2, 3)
            // — pins the j = 0 rotation (the period is the cycle *started at index 1*).
            (QuadraticSurd::new(4, 1, 37, 7), "[1; (2, 3, 1)]"),
        ];
        for (s, text) in &vectors {
            assert_eq!(&s.to_continued_fraction().to_string(), text);
            assert_eq!(&cf(text).to_surd(), s);
            // And the double round trip is the identity on the spelling.
            assert_eq!(
                cf(text).to_surd().to_continued_fraction().to_string(),
                *text
            );
        }

        // Seeded surds → CF → to_surd → exact Eq, both signs and shapes.
        let mut rng = SeededStream::new(0xCF00D);
        for _ in 0..150 {
            let s = QuadraticSurd::new(
                rng.next_i64(60) - 30,
                rng.next_i64(30) - 15,
                2 + 2 * rng.next_i64(60), // exercises the squarefree reduction too
                1 + rng.next_i64(9),
            );
            if s.is_rational() {
                continue; // the irrational battery; rationals covered above
            }
            let frac = s.to_continued_fraction();
            assert!(!frac.period().is_empty());
            assert_eq!(frac.to_surd(), s, "round trip failed for {s}");
        }

        // A coefficient stress with the cost model in mind: the engine's state space is
        // governed by D₀ = q²·r²·d, so a large q lengthens the period like √D₀ — 1000√2
        // (D₀ = 2·10⁶) is a real large-period exercise without the exponential blowup of
        // scaling further.
        let big = QuadraticSurd::new(0, 1000i64, 2, 1);
        assert_eq!(big.to_continued_fraction().to_surd(), big);
    }

    #[test]
    fn convergent_laws() {
        let sqrt2 = QuadraticSurd::sqrt_part(2);
        let frac = sqrt2.to_continued_fraction();
        // The appendix vector: 1/1, 3/2, 7/5, 17/12, 41/29.
        let expected = [
            (ibig!(1), ibig!(1)),
            (ibig!(3), ibig!(2)),
            (ibig!(7), ibig!(5)),
            (ibig!(17), ibig!(12)),
            (ibig!(41), ibig!(29)),
        ];
        for (n, want) in expected.iter().enumerate() {
            assert_eq!(frac.nth_convergent(n), want.clone());
        }
        let streamed: Vec<_> = frac.convergents().take(5).collect();
        assert_eq!(streamed, expected.to_vec());

        // Determinant identity pₙqₙ₋₁ − pₙ₋₁qₙ = (−1)ⁿ⁻¹ and |α − pₙ/qₙ| < 1/qₙ²,
        // exactly (the surd-sign machinery — no floats), over seeded values.
        let mut rng = SeededStream::new(0xC0_0115);
        for _ in 0..40 {
            let s = QuadraticSurd::new(
                rng.next_i64(40) - 20,
                rng.next_i64(20) - 10,
                2 + rng.next_i64(50),
                1 + rng.next_i64(6),
            );
            if s.is_rational() {
                continue;
            }
            let frac = s.to_continued_fraction();
            let mut prev: Option<(IBig, IBig)> = None;
            for n in 0..24 {
                let (p, q) = frac.nth_convergent(n);
                if let Some((pp, qq)) = &prev {
                    let det = &p * qq - pp * &q;
                    let want = if n % 2 == 1 { ibig!(1) } else { ibig!(-1) };
                    assert_eq!(det, want, "determinant identity at n = {n} of {s}");
                }
                // |q²·α − p·q| < 1 as exact order tests.
                let t = &s * &QuadraticSurd::from(q.clone() * &q)
                    - &QuadraticSurd::from(p.clone() * &q);
                assert!(t.cmp_rational(&RBig::from(-1i64)) == Ordering::Greater);
                assert!(t.cmp_rational(&RBig::ONE) == Ordering::Less);
                prev = Some((p, q));
            }
        }
    }

    #[test]
    fn rational_expansions() {
        // Euclid's finite expansion, including negatives and integers.
        let x = RBig::from(ibig!(355)) / RBig::from(ibig!(113));
        let frac = PeriodicContinuedFraction::from(x.clone());
        assert!(frac.is_rational());
        assert_eq!(frac.to_rational(), Some(x.clone()));
        assert_eq!(frac.to_surd(), QuadraticSurd::from(x));
        assert_eq!(frac.convergents().count(), 3);

        let y = RBig::from(ibig!(-7)) / RBig::from(ibig!(2));
        let frac = PeriodicContinuedFraction::from(y.clone());
        assert_eq!(frac.to_string(), "[-4; 2]");
        assert_eq!(frac.to_rational(), Some(y));

        // Finite convergents terminate and panic past the end.
        assert_eq!(frac.convergents().count(), 2);
        assert_eq!(frac.nth_convergent(1), (ibig!(-7), ibig!(2)));
        assert!(std::panic::catch_unwind(|| frac.nth_convergent(2)).is_err());

        // Zero and one.
        assert_eq!(
            PeriodicContinuedFraction::from(RBig::ZERO).to_string(),
            "[0]"
        );
        assert_eq!(
            PeriodicContinuedFraction::from(RBig::ONE).to_string(),
            "[1]"
        );
    }

    #[test]
    fn prefix_truncated_re_expansion() {
        // A truncated expansion of an irrational is rational, and its convergent tail
        // matches the parent's convergents.
        let sqrt3 = QuadraticSurd::sqrt_part(3);
        let frac = sqrt3.to_continued_fraction();
        let truncated = PeriodicContinuedFraction::new(frac.prefix().to_vec(), Vec::new());
        assert!(truncated.is_rational());
        // Its single value equals the (len−1)-th convergent of the parent.
        let (p, q) = frac.nth_convergent(frac.prefix.len() - 1);
        assert_eq!(
            truncated.to_rational(),
            Some(RBig::from_parts(p, q.unsigned_abs()))
        );
    }
}
