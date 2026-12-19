//! Cornacchia's algorithm — representation by the principal form.
//!
//! Given a negative discriminant `d ≡ 0, 1 (mod 4)`, an odd `n` coprime to `d`, and a
//! square root of `d` modulo `n`, Cornacchia decides whether
//!
//! ```text
//! t² + |d|·v² = 4n
//! ```
//!
//! has an integer solution and returns one. This is the representation question for the
//! **principal form** `(1, b, (b² − d)/4)` of the order `ℤ[(d + √d)/2]` — `n` is
//! represented exactly when `n = x² + b·xy + c·y²` has an integral `(x, y)`, and then
//! `4n = (2x + b·y)² + |d|·y²` — the definite-sign sibling of Pell's equation on the
//! real side, and with the forms module it completes the classical pair: the class
//! group of the order, and "does its identity represent this number". The stop-early
//! Euclid rides [`PartialEuclid`](dashu_base::PartialEuclid), whose early stop exists
//! for exactly this call. Reference: Cohen, *A Course in Computational Algebraic Number
//! Theory*, Algorithm 1.5.3 (the modified Cornacchia, with the parity lift of the
//! root).

use crate::forms::check_discriminant;
use dashu_base::{BitTest, DivExact, Gcd, PartialEuclid, SquareRoot, SquareRootRem};
use dashu_int::{IBig, UBig};

/// Solves **Cornacchia's equation** `t² + |d|·v² = 4n`: given the negative discriminant
/// `d`, the odd `n` coprime to `d`, and a square root of `d` modulo `n`, returns one
/// solution `(t, v)` with `0 < t ≤ ⌊√(4n)⌋` and `v ≥ 0`, or `None` when the equation has
/// none. For a prime `n`, `None` proves that the principal form of the discriminant
/// does not represent `n`; over a composite `n` it settles nothing (the identity holds
/// on every returned pair, whatever `n` is, so the caller can always check the answer).
///
/// A root of `d` modulo `n` is a *necessary* input: a prime-`n` solution satisfies
/// `t ≡ ±√d·v (mod n)` with `v` invertible, so `d` must be a quadratic residue. It is
/// not sufficient — when the class group carries more than one class per genus, only a
/// fraction of the split primes are represented (`d = −23`: a single genus, yet the
/// principal form represents one split prime in three). Which root is passed makes no
/// difference: the function lifts it to `x₀ ≡ √d (mod n)` with the parity of `d`
/// (so `x₀² ≡ d (mod 2n)` — the *modified* Cornacchia), and the two roots, of opposite
/// parities against an odd `n`, collapse onto the same lift, as do all lifts by
/// multiples of `n`. The modular square root itself stays the caller's job (the ℤ/n
/// operations are `dashu-int`'s): a caller that roots a pool of discriminants computes
/// each root once, under a shared plan.
///
/// # Panics
///
/// Panics if `d` is not a negative discriminant (`d < 0` and `d ≡ 0, 1 (mod 4)`), if
/// `n` is even, or if `gcd(n, d) ≠ 1`. A wrong `sqrt_d` is not a panic outside debug
/// builds (certifying it would cost a modular squaring on every call of a hot descent):
/// it can at most cost a `None`, never a wrong solution.
///
/// # Examples
///
/// ```
/// use dashu_int::UBig;
/// use dashu_quadratic::cornacchia;
///
/// // 6² + 20·2² = 116 = 4·29 — the principal form of D = −20 represents 29.
/// let n = UBig::from(29u32);
/// assert_eq!(
///     cornacchia(&n, -20, &UBig::from(3u32)), // 3² ≡ −20 (mod 29)
///     Some((UBig::from(6u8), UBig::from(2u8)))
/// );
/// // The other root (26 = −3) and lifts by multiples of `n` answer the same.
/// assert_eq!(
///     cornacchia(&n, -20, &UBig::from(26u32)),
///     cornacchia(&n, -20, &UBig::from(61u32))
/// );
/// // A root without a representation: 1² ≡ −20 (mod 7), yet t² + 20v² = 28 has no
/// // integral solution.
/// assert_eq!(cornacchia(&UBig::from(7u32), -20, &UBig::from(1u32)), None);
/// ```
#[track_caller]
pub fn cornacchia(n: &UBig, d: i64, sqrt_d: &UBig) -> Option<(UBig, UBig)> {
    const SITE: &str = "cornacchia";
    check_discriminant(&IBig::from(d), SITE);
    assert!(n.bit(0), "{SITE}: {n} is not odd");
    let dd = UBig::from(d.unsigned_abs());
    assert!(Gcd::gcd(n, &dd).is_one(), "{SITE}: gcd({n}, {d}) != 1");
    if n.is_one() {
        // The principal form represents 1 at (x, y) = (1, 0), i.e. (t, v) = (2, 0) —
        // the generic path below would trip `partial_euclid`'s `a > bound` on it.
        return Some((UBig::from(2u8), UBig::from(0u8)));
    }

    // The parity lift of the root: x₀ ≡ sqrt_d (mod n), x₀ ≡ d (mod 2), 0 < x₀ < n —
    // so x₀² ≡ d (mod 2n), the lift the solution's `t ≡ ±x₀·v (mod 2n)` reads.
    let mut x0 = sqrt_d % n;
    if x0.bit(0) != dd.bit(0) {
        x0 = n - &x0;
    }
    // Certify the caller's root in debug builds only: a hot descent pays a modular
    // squaring per call otherwise, and a wrong root can at most cost a `None` (the
    // identity holds on whatever comes back).
    debug_assert_eq!(
        &x0 * &x0 % n,
        n - (&dd % n), // nonzero: gcd(n, d) = 1 and n > 1
        "sqrt_d must satisfy sqrt_d² ≡ d (mod n)"
    );

    // The first remainder b ≤ ⌊√(4n)⌋ of the Euclid sequence of (2n, x₀) — exactly the
    // certified-crossing pair `PartialEuclid` returns. The bound is ⌊√(4n)⌋ = ⌊2√n⌋
    // (Cohen's ⌊√m⌋ on the 4n scale — *not* 2⌊√n⌋, which stops a step early when the
    // fractional part of √n crosses ½ and misses the solution), and it pins b² ≤ 4n, so
    // the subtraction below cannot underflow even on a wrong root.
    let bound = (n << 2usize).sqrt();
    let (_, b) = (n << 1usize).partial_euclid(x0, &bound);

    // Then 4n − b² must be |d| times a square.
    let four_n = n << 2usize;
    let v2 = DivExact::div_exact(four_n.clone() - &b * &b, dd.clone(), &())?;
    let (v, rem) = v2.sqrt_rem();
    if !rem.is_zero() {
        return None;
    }
    debug_assert_eq!(&b * &b + &dd * (&v * &v), four_n);
    Some((b, v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::ubig;

    #[test]
    fn the_classical_examples() {
        // 6² + 20·2² = 116 = 4·29 — D = −20 represents 29.
        assert_eq!(
            cornacchia(&ubig!(29), -20, &ubig!(3)),
            Some((ubig!(6), ubig!(2)))
        );
        // 4² + 7·2² = 44 = 4·11 — h(−7) = 1: the root 2² ≡ −7 (mod 11) decides.
        assert_eq!(
            cornacchia(&ubig!(11), -7, &ubig!(2)),
            Some((ubig!(4), ubig!(2)))
        );
        // The negated root and lifts by multiples of `n` read off (n, d) alone.
        assert_eq!(
            cornacchia(&ubig!(29), -20, &ubig!(26)),
            Some((ubig!(6), ubig!(2)))
        );
        assert_eq!(
            cornacchia(&ubig!(29), -20, &ubig!(55)), // 26 + 29
            Some((ubig!(6), ubig!(2)))
        );
        assert_eq!(
            cornacchia(&ubig!(29), -20, &ubig!(61)), // 3 + 2·29
            Some((ubig!(6), ubig!(2)))
        );
    }

    #[test]
    fn the_trivial_one_represents_itself() {
        // The principal form represents 1 at (x, y) = (1, 0) — no root of anything.
        assert_eq!(
            cornacchia(&ubig!(1), -3, &ubig!(0)),
            Some((ubig!(2), ubig!(0)))
        );
        assert_eq!(
            cornacchia(&ubig!(1), -163, &ubig!(123)),
            Some((ubig!(2), ubig!(0)))
        );
    }

    #[test]
    #[should_panic(expected = "not a negative discriminant")]
    fn non_discriminants_panic() {
        let _ = cornacchia(&ubig!(29), 0, &ubig!(0)); // d ≥ 0
    }

    #[test]
    #[should_panic(expected = "not a negative discriminant")]
    fn discriminants_of_wrong_parity_panic() {
        let _ = cornacchia(&ubig!(29), -2, &ubig!(0)); // −2 ≡ 2 (mod 4)
    }

    #[test]
    #[should_panic(expected = "is not odd")]
    fn even_n_panics() {
        let _ = cornacchia(&ubig!(30), -3, &ubig!(1));
    }

    #[test]
    #[should_panic(expected = "gcd")]
    fn shared_prime_panics() {
        // gcd(5, 20) = 5 — n shares a prime with the discriminant.
        let _ = cornacchia(&ubig!(5), -20, &ubig!(1));
    }

    #[test]
    #[should_panic(expected = "gcd")]
    fn n_dividing_d_panics() {
        let _ = cornacchia(&ubig!(3), -3, &ubig!(0));
    }
}
