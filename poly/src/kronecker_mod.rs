//! Kronecker-substitution multiplication for the ℤ/n backends — the packed fast path for
//! `PolyInCtx` arithmetic.
//!
//! The same idea as [`crate::kronecker`] (evaluate at a power of two, one big multiply,
//! read the windows back), in the residue setting where signs and carries never enter:
//! each coefficient's residue is a nonnegative `UBig`, packed into fixed-width machine-word
//! windows ([`UBig::from_words`] / [`as_words`]); the product's windows are the convolution
//! values *before reduction*, each reduced back into the ring by the caller-supplied
//! closure. `dashu-int`'s subquadratic big multiply then carries the whole convolution —
//! where the schoolbook kernel pays `m·n` modular products, this pays one big multiply of
//! `(m+n)·w` words plus `m+n` reductions.
//!
//! The window width `w = ceil((2·bits(p) + bits(min(m, n)) + 1)/64)` words bounds every
//! unreduced convolution value by `min(m, n)·(p−1)² < 2^(64w)`, so no window overflows
//! into its neighbor (the `+1` is carry headroom). This is the multiply the half-gcd
//! ([`crate::gcd::hgcd`]) needs under it to pay off: with the schoolbook convolution the
//! half-gcd's recursion degenerates to the same quadratic work as the plain chain.

use dashu_base::BitTest;
use dashu_int::UBig;

/// The gated packed product of two normalized coefficient slices: `Some(a·b)` when the
/// cost model engages, `None` for the schoolbook fallback. `pack` reads a coefficient's
/// residue, `unpack` reduces a `UBig` back into the ring.
pub(crate) fn kron_mul_mod<T>(
    a: &[T],
    b: &[T],
    pack: impl Fn(&T) -> UBig,
    unpack: impl Fn(UBig) -> T,
) -> Option<Vec<T>> {
    let (m, n) = (a.len(), b.len());
    if m == 0 || n == 0 {
        return None;
    }
    // Residues are canonical, so their maximal bit length bounds the modulus.
    let bits = a
        .iter()
        .chain(b.iter())
        .map(|x| pack(x).bit_len())
        .max()
        .unwrap_or(1);
    let loglen = (usize::BITS - m.min(n).leading_zeros()) as usize;
    let w = (2 * bits + loglen + 1).div_ceil(64);
    if !kron_wins(m, n, w) {
        return None;
    }
    Some(kron_mul_packed(a, b, w, pack, unpack))
}

/// The ungated product (the differential test surface — every shape, gate off).
#[cfg(test)]
pub(crate) fn kron_mul_mod_exact<T>(
    a: &[T],
    b: &[T],
    w: usize,
    pack: impl Fn(&T) -> UBig,
    unpack: impl Fn(UBig) -> T,
) -> Vec<T> {
    kron_mul_packed(a, b, w, pack, unpack)
}

/// The packed product at a fixed window width (the gated entry's body and the
/// differential tests' ungated surface).
fn kron_mul_packed<T>(
    a: &[T],
    b: &[T],
    w: usize,
    pack: impl Fn(&T) -> UBig,
    unpack: impl Fn(UBig) -> T,
) -> Vec<T> {
    let pack_side = |xs: &[T]| -> Vec<u64> {
        let mut buf = vec![0u64; xs.len() * w];
        for (i, x) in xs.iter().enumerate() {
            let residue = pack(x);
            let words = residue.as_words();
            debug_assert!(words.len() <= w);
            buf[i * w..i * w + words.len()].copy_from_slice(words);
        }
        buf
    };
    let pa = UBig::from_words(&pack_side(a));
    let pb = UBig::from_words(&pack_side(b));
    let product = pa * pb;

    let total = (a.len() + b.len() - 1) * w;
    let words = product.as_words();
    debug_assert!(words.len() <= total);
    let mut buf = vec![0u64; total];
    let prefix = words.len().min(total);
    buf[..prefix].copy_from_slice(&words[..prefix]);
    buf.chunks_exact(w)
        .map(|win| unpack(UBig::from_words(win)))
        .collect()
}

/// Word-op cost model: schoolbook pays `m·n` modular products (`MUL_OPS` word-ops each);
/// the packed path pays one `N^1.585` big multiply plus linear packing and `m+n`
/// reductions (`RED_OPS` each). Both paths are exact — a mispredict only costs speed.
fn kron_wins(m: usize, n: usize, window_words: usize) -> bool {
    /// A backend modular product, in word-ops.
    const MUL_OPS: f64 = 12.0;
    /// A residue reduction, in word-ops.
    const RED_OPS: f64 = 20.0;
    let school = m as f64 * n as f64 * MUL_OPS;
    let total_words = (m + n) as f64 * window_words as f64;
    let kron = total_words.powf(1.585) + (m + n) as f64 * (window_words as f64 + RED_OPS);
    kron < school
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mul::schoolbook_kern;
    use dashu_base::BitTest;
    use dashu_int::UBig;
    use dashu_int::fast_div::ConstDivisor;
    use dashu_int::modular::{IntoRing, Reduced};
    use dashu_int::monty::{IntoMontgomeryRing, Montgomery, MontgomeryRepr};

    /// The seeded coefficient stream (the house reproducibility discipline).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }

    #[test]
    fn differential_both_backends() {
        let p = UBig::from(2u64).pow(61) - UBig::from(1u8);
        let barrett = ConstDivisor::new(p.clone());
        let monty = MontgomeryRepr::new(p.clone());
        let mut rng = Lcg(0x0DD);
        for &(m, n) in &[(1, 1), (3, 5), (16, 16), (17, 40), (64, 64), (100, 25)] {
            // Reduced (Barrett)
            let a: Vec<Reduced> = (0..m)
                .map(|_| barrett.reduce(UBig::from(rng.next() % (1 << 20))))
                .collect();
            let b: Vec<Reduced> = (0..n)
                .map(|_| barrett.reduce(UBig::from(rng.next() % (1 << 20))))
                .collect();
            let bits = p.clone().bit_len();
            let w = (2 * bits + 2).div_ceil(64); // generous width, all shapes ungated
            let got = kron_mul_mod_exact(&a, &b, w, |c| c.residue(), |v| barrett.reduce(v));
            let expect: Vec<Reduced> = schoolbook_kern(&a, &b, &&barrett).into_vec();
            assert_eq!(got, expect, "Reduced {m}×{n}");
        }
        for &(m, n) in &[(1, 1), (16, 16), (64, 64), (100, 25)] {
            // Montgomery
            let a: Vec<Montgomery> = (0..m)
                .map(|_| monty.reduce(UBig::from(rng.next() % (1 << 20))))
                .collect();
            let b: Vec<Montgomery> = (0..n)
                .map(|_| monty.reduce(UBig::from(rng.next() % (1 << 20))))
                .collect();
            let w = (2usize * 61 + 2).div_ceil(64);
            let got = kron_mul_mod_exact(&a, &b, w, |c| c.residue(), |v| monty.reduce(v));
            let expect: Vec<Montgomery> = schoolbook_kern(&a, &b, &&monty).into_vec();
            assert_eq!(got, expect, "Montgomery {m}×{n}");
        }
    }

    #[test]
    fn large_modulus_representation() {
        // p > 2^128: the Large representation, multi-word residues.
        let p = UBig::from(2u8).pow(129) + UBig::from(9u8);
        let barrett = ConstDivisor::new(p.clone());
        let mut rng = Lcg(0x1A2E);
        let a: Vec<Reduced> = (0..24)
            .map(|_| barrett.reduce(UBig::from(rng.next()).pow(2) % &p))
            .collect();
        let b: Vec<Reduced> = (0..18)
            .map(|_| barrett.reduce(UBig::from(rng.next()).pow(2) % &p))
            .collect();
        let bits = p.clone().bit_len();
        let w = (2 * bits + 2).div_ceil(64);
        let got = kron_mul_mod_exact(&a, &b, w, |c| c.residue(), |v| barrett.reduce(v));
        let expect: Vec<Reduced> = schoolbook_kern(&a, &b, &&barrett).into_vec();
        assert_eq!(got, expect);
    }

    #[test]
    fn gate_engages_where_expected() {
        // Machine-word residues, 2-word windows: mid sizes engage, tiny ones decline.
        assert!(kron_wins(32, 32, 2));
        assert!(kron_wins(100, 100, 2));
        assert!(!kron_wins(4, 4, 2));
        assert!(!kron_wins(1, 1000, 2));
    }
}
