//! `pollard_rho_split` — Brent's Pollard-rho, the engine behind [`factor_rho`](crate::factor_rho).

use dashu_base::Gcd;
use dashu_int::{
    UBig,
    monty::{Montgomery, MontgomeryRepr},
};

/// A nontrivial factor of the odd composite `n`, by Brent's Pollard-rho: the cycle search
/// with batched gcds, over the polynomial `x² + c` with the caller's constant.
///
/// `None` when this `c` closes a cycle without a proper factor — an unlucky constant, which
/// another one almost surely is not. The constants themselves are the caller's draw.
///
/// `n` is odd and has no prime factor below 100.
pub(crate) fn pollard_rho_split(n: &UBig, c: u64) -> Option<UBig> {
    debug_assert!(n % 2u8 == 1 && n > &UBig::from(97u16 * 97));
    let ring = MontgomeryRepr::new(n.clone());
    let cc = ring.reduce(c);
    // Brent's cycle search with batched gcd (batch 128): `q` accumulates the
    // differences `x − y`, and one gcd per batch tests them all.
    let x0 = ring.reduce(2u8);
    let (mut x, mut y) = (x0.clone(), x0.clone());
    let mut r: u64 = 1;
    let mut g = UBig::ONE;
    let mut q = ring.reduce(1u8);
    let mut ys = x0;
    let mut batch = 0;
    while g.is_one() {
        x = y.clone();
        for _ in 0..r {
            y = rho_step(&y, &cc);
        }
        let mut k = 0u64;
        while k < r && g.is_one() {
            ys = y.clone();
            let m = 128u64.min(r - k);
            for _ in 0..m {
                y = rho_step(&y, &cc);
                q = &q * &(&x - &y);
            }
            g = Gcd::gcd(&q.residue(), n);
            k += m;
            batch = m;
        }
        r *= 2;
        if r > 1u64 << 62 {
            break;
        }
    }
    if g > UBig::ONE && g < *n {
        return Some(g);
    }
    if g == *n {
        // The batch hid which difference carried the factor: redo its steps one at a
        // time, each difference tested on its own.
        let mut h = UBig::ONE;
        for _ in 0..batch {
            ys = rho_step(&ys, &cc);
            h = Gcd::gcd(&(&x - &ys).residue(), n);
            if !h.is_one() {
                break;
            }
        }
        if h > UBig::ONE && h < *n {
            return Some(h);
        }
    }
    None
}

/// One step of the rho sequence: `x² + c`.
fn rho_step<'a>(x: &Montgomery<'a>, c: &Montgomery<'a>) -> Montgomery<'a> {
    x.sqr() + c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primality::tests::prime_near;

    /// The first constant that splits `n`, scanning from 1 — `c = 0` is the squaring map,
    /// whose cycles are not rho's.
    fn split(n: &UBig) -> UBig {
        (1u64..)
            .find_map(|c| pollard_rho_split(n, c))
            .expect("some constant splits a semiprime")
    }

    /// Every split is a proper divisor: rho's own regime, semiprimes whose factors are too
    /// large for trial division and too small for a sieve.
    #[test]
    fn splits_semiprimes() {
        let check = |n: &UBig| {
            let d = split(n);
            assert!(
                d > UBig::ONE && d < *n && (n % &d).is_zero(),
                "n = {n}, d = {d}"
            );
        };
        check(&(prime_near(100_000_007) * prime_near(1_000_000_007)));
        check(&(prime_near(999_999_000u64) * prime_near(999_999_893u64)));
        // A large prime times a rho-sized one, and a prime times its square.
        let (p, q) = (prime_near(10u64.pow(12)), prime_near(10u64.pow(11)));
        check(&(&p * &q));
        check(&(&p * &p * &q));
    }

    /// The result is a function of `(n, c)` alone: the same constant walks the same walk.
    #[test]
    fn is_deterministic() {
        let n = prime_near(400_000_007u64) * prime_near(500_000_003u64);
        for c in 0..8u64 {
            assert_eq!(
                pollard_rho_split(&n, c),
                pollard_rho_split(&n, c),
                "c = {c}"
            );
        }
    }
}
