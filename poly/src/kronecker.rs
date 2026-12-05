//! Kronecker-substitution multiplication for `IntPoly` — the classic packed-multiplication
//! discipline, on `dashu-int`'s word views
//! (`UBig::from_words` / `UBig::as_words` / `IBig::as_sign_words`) instead of mpn bit
//! surgery.
//!
//! The product is evaluated at a power of two: each coefficient is stored in a
//! fixed-width window of `k` machine words, the two packed integers are multiplied by
//! `dashu-int`'s subquadratic kernel, and the windows of the product are the convolution
//! coefficients. Signs ride two complement chains, one per side — all in `u64` word
//! arithmetic, no per-coefficient `IBig` operation:
//!
//! - **Packing** (the borrow chain): window `i` stores the `64k`-bit two's complement of
//!   `(±a_i) − borrow` (negating the whole polynomial when its leading coefficient is
//!   negative), then *lends* one unit to the next window when the result's top bit is
//!   set — the next window's `−1` repays the two's complement's `+2^(64k)`. The packed
//!   integer then equals `Σ (±a_i)·2^(64k·i)` *exactly*, because a positive leading
//!   coefficient never lends out of the last window.
//! - **Unpacking** (the carry chain): the base-`2^(64k)` digits of the product (both
//!   packed integers nonnegative, so the product's words are its digits directly) read
//!   with sign extension need the inverse correction — a window that came out negative
//!   lent one unit to the next, so a carry of `+1` propagates upward. A final carry is
//!   impossible: the top coefficient is a product of two nonzero leads.
//!
//! The window width `k = ceil((bits(a) + bits(b) + bits(min(m, n)) + 1)/64)` words makes
//! every convolution coefficient — bounded by `min(m, n)·max|a|·max|b|` — a signed
//! `64k`-bit value, so no window ever overflows into its neighbor. (Word alignment
//! rounds the tight bit width up to a multiple of 64 — at most 63 wasted bits per
//! window; bit-level packing stays a profiling-demand item.)

use dashu_base::{BitTest, Sign, UnsignedAbs};
use dashu_int::{IBig, UBig};

/// In-place `+1` across a little-endian word slice (no carry escapes: callers guarantee
/// the value fits).
fn add_one(words: &mut [u64]) {
    for word in words.iter_mut() {
        let (sum, overflow) = word.overflowing_add(1);
        *word = sum;
        if !overflow {
            return;
        }
    }
}

/// In-place `−1` with wraparound across a little-endian word slice (a zero slice wraps
/// to all ones — exactly the borrow the packing chain needs).
fn sub_one(words: &mut [u64]) {
    for word in words.iter_mut() {
        let (diff, underflow) = word.overflowing_sub(1);
        *word = diff;
        if !underflow {
            return;
        }
    }
}

/// The maximal magnitude bit length among the coefficients.
fn max_bits(a: &[IBig]) -> usize {
    a.iter()
        .map(|c| c.unsigned_abs().bit_len())
        .max()
        .unwrap_or(0)
}

/// Trims trailing zero coefficients ([`crate::mul::mul_kern`] admits unnormalized inputs;
/// the borrow chain needs a nonzero leading coefficient).
fn trim(a: &[IBig]) -> &[IBig] {
    let mut len = a.len();
    while len > 0 && a[len - 1].is_zero() {
        len -= 1;
    }
    &a[..len]
}

/// Packs one trimmed, nonempty polynomial into windows of `k` words. Returns the packed
/// integer and whether the polynomial was negated (its leading coefficient was negative).
fn pack(a: &[IBig], k: usize) -> (UBig, bool) {
    debug_assert!(!a.is_empty() && !a[a.len() - 1].is_zero());
    let flip = a[a.len() - 1].sign() == Sign::Negative;
    let mut buf = vec![0u64; a.len() * k];
    let mut borrow = false;
    for (i, ai) in a.iter().enumerate() {
        let (sign, magnitude) = ai.as_sign_words();
        let negative = (sign == Sign::Negative) != flip && !magnitude.is_empty();
        debug_assert!(magnitude.len() <= k);
        let window = &mut buf[i * k..(i + 1) * k];
        if negative {
            // The 64k-bit two's complement of the magnitude: !magnitude + 1.
            for (j, word) in window.iter_mut().enumerate() {
                *word = !magnitude.get(j).copied().unwrap_or(0);
            }
            add_one(window);
        } else {
            window[..magnitude.len()].copy_from_slice(magnitude);
        }
        if borrow {
            // v = (±a_i) − 1: repays the previous window's lent unit. A zero window
            // wraps to all ones and the loan travels on.
            sub_one(window);
        }
        // A negative v has its top bit set — it lends one unit to the next window.
        borrow = window[k - 1] >> 63 == 1;
    }
    // A positive leading coefficient never lends out.
    debug_assert!(!borrow);
    (UBig::from_words(&buf), flip)
}

/// Unpacks `count` convolution coefficients from the packed product's `k`-word windows.
fn unpack(product: &UBig, k: usize, count: usize) -> Vec<IBig> {
    let words = product.as_words();
    debug_assert!(words.len() <= count * k);
    let mut buf = vec![0u64; count * k];
    let prefix = words.len().min(buf.len());
    buf[..prefix].copy_from_slice(&words[..prefix]);
    let mut out = Vec::with_capacity(count);
    let mut scratch = Vec::with_capacity(k);
    let mut carry = false;
    for i in 0..count {
        let window = &buf[i * k..(i + 1) * k];
        let negative = window[k - 1] >> 63 == 1;
        // The signed window value s (two's complement), then c = s + carry — the carry
        // folds into the word-level magnitude: +D + 1, or −M − (−1).
        let value = if negative {
            scratch.clear();
            scratch.extend(window.iter().map(|w| !*w));
            add_one(&mut scratch); // M = 2^(64k) − D, the magnitude of s
            if carry {
                sub_one(&mut scratch); // |s + 1| = M − 1
            }
            -IBig::from(UBig::from_words(&scratch))
        } else {
            scratch.clear();
            scratch.extend_from_slice(window);
            if carry {
                add_one(&mut scratch); // D + 1 stays below the sign bit
            }
            IBig::from(UBig::from_words(&scratch))
        };
        // This window's sign bit is the loan to the next one.
        carry = negative;
        out.push(value);
    }
    debug_assert!(!carry, "the top coefficient cannot lend a unit");
    out
}

/// The ungated Kronecker product of two trimmed, nonempty, normalized slices. Exactly the
/// schoolbook convolution by construction (the differential battery pins that).
fn kron_mul_packed(a: &[IBig], b: &[IBig]) -> Vec<IBig> {
    let (m, n) = (a.len(), b.len());
    let (bits1, bits2) = (max_bits(a), max_bits(b));
    // bits(min(m, n)) ≥ 1: |c_k| ≤ (2^bits1 − 1)(2^bits2 − 1)·min(m, n) < 2^(64k − 1),
    // the +1 being the sign headroom.
    let loglen = (usize::BITS - m.min(n).leading_zeros()) as usize;
    let k = (bits1 + bits2 + loglen + 1).div_ceil(64);
    let (pa, flip_a) = pack(a, k);
    let (pb, flip_b) = if a.as_ptr() == b.as_ptr() && m == n {
        (pa.clone(), flip_a)
    } else {
        pack(b, k)
    };
    let product = pa * pb;
    let mut out = unpack(&product, k, m + n - 1);
    if flip_a != flip_b {
        for c in &mut out {
            *c = -c.clone();
        }
    }
    out
}

/// Word-op cost model deciding between the packed kernel and the schoolbook convolution.
///
/// Schoolbook pays one coefficient product per `(i, j)` pair, modeled as
/// `window_words + SMALL_OP` word-ops — the constant standing for the allocation-class
/// cost of a small `IBig` product. The packed path pays linear packing/unpacking plus one
/// big multiplication over the concatenated windows, `N^1.585` word-ops for `N` total
/// words (Karatsuba-class). Both paths are exact, so a mispredicted shape only costs
/// speed, never correctness.
fn kron_wins(m: usize, n: usize, bits1: usize, bits2: usize) -> bool {
    /// Per-small-`IBig`-operation overhead, in word-ops (the allocation class).
    const SMALL_OP: f64 = 24.0;
    let loglen = (usize::BITS - m.min(n).leading_zeros()) as usize;
    let window_words = ((bits1 + bits2 + loglen + 1).div_ceil(64)) as f64;
    let per_coef = window_words + SMALL_OP;
    let school = m as f64 * n as f64 * per_coef;
    let words = (m + n) as f64 * window_words;
    let kron = words.powf(1.585) + 3.0 * (m + n) as f64 * per_coef;
    kron < school
}

/// The gated Kronecker path, as [`crate::ring::Ring::kron_mul`] serves it to
/// [`crate::mul::mul_kern`]: `Some(a·b)` when the cost model engages, `None` for the
/// schoolbook fallback. Inputs may be unnormalized (trailing zeros keep their
/// schoolbook-length zero padding in the output).
pub(crate) fn kron_mul(a: &[IBig], b: &[IBig]) -> Option<Vec<IBig>> {
    let (at, bt) = (trim(a), trim(b));
    if !kron_wins(at.len(), bt.len(), max_bits(at), max_bits(bt)) {
        return None;
    }
    let mut out = kron_mul_packed(at, bt);
    out.resize(a.len() + b.len() - 1, IBig::ZERO);
    Some(out)
}

/// The ungated product (the differential test surface — every shape, gate off).
#[cfg(test)]
pub(crate) fn kron_mul_exact(a: &[IBig], b: &[IBig]) -> Vec<IBig> {
    let (at, bt) = (trim(a), trim(b));
    let out_len = a.len() + b.len() - 1;
    if at.is_empty() || bt.is_empty() {
        return vec![IBig::ZERO; out_len];
    }
    let mut out = kron_mul_packed(at, bt);
    out.resize(out_len, IBig::ZERO);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mul::schoolbook_kern;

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
        /// A coefficient with `bits` magnitude bits and a random sign.
        fn coef(&mut self, bits: usize) -> IBig {
            let mag = self.next() % (1u64 << bits.min(63));
            if self.next() & 1 == 0 {
                IBig::from(mag)
            } else {
                -IBig::from(mag)
            }
        }
    }

    fn schoolbook(a: &[IBig], b: &[IBig]) -> Vec<IBig> {
        schoolbook_kern(a, b, &()).to_vec()
    }

    #[test]
    fn known_vectors() {
        // Single coefficients — the packed path degenerates to a plain product.
        let a = vec![IBig::from(-7)];
        let b = vec![IBig::from(6)];
        assert_eq!(kron_mul_exact(&a, &b), vec![IBig::from(-42)]);

        // (−1 + x)² = 1 − 2x + x² — both sides borrow-packed, both flipped.
        let a = vec![IBig::from(-1), IBig::from(1)];
        assert_eq!(
            kron_mul_exact(&a, &a),
            vec![IBig::from(1), IBig::from(-2), IBig::from(1)]
        );

        // A borrow chain running through zero coefficients (and an unnormalized input:
        // the trailing zeros below belong to the output, not to any packed window).
        let a = vec![IBig::from(-1), IBig::ZERO, IBig::ZERO];
        let b = vec![IBig::from(3), IBig::from(5)];
        assert_eq!(
            kron_mul_exact(&a, &b),
            vec![IBig::from(-3), IBig::from(-5), IBig::ZERO, IBig::ZERO]
        );

        // Leading-negative × leading-negative, fat interiors (one flip each side).
        let a = vec![IBig::from(2), IBig::from(-9), IBig::from(-1)];
        let b = vec![IBig::from(-1), IBig::from(4), IBig::from(1)];
        assert_eq!(kron_mul_exact(&a, &b), schoolbook(&a, &b));
        let top = kron_mul_exact(&a, &b);
        assert_eq!(top[top.len() - 1], IBig::from(-1));
    }

    #[test]
    fn differential_battery() {
        let mut rng = Lcg(0x5EC0_42);
        // Shapes across the gate: tiny pairs, square shapes, skew shapes, and fat
        // coefficients; the exact kernel runs ungated on all of them.
        for &(m, n, bits) in &[
            (1, 1, 8),
            (2, 3, 1),
            (4, 4, 31),
            (4, 4, 32),
            (5, 17, 64),
            (16, 16, 64),
            (16, 16, 200),
            (33, 33, 63),
            (32, 32, 33), // min length a power of two — the tightest window bound
            (64, 8, 128),
            (3, 100, 17),
        ] {
            for _ in 0..8 {
                let mut a: Vec<_> = (0..m).map(|_| rng.coef(bits)).collect();
                let mut b: Vec<_> = (0..n).map(|_| rng.coef(bits)).collect();
                // Keep the leading coefficients nonzero where the generator didn't.
                if a[m - 1].is_zero() {
                    a[m - 1] = IBig::from(1u32);
                }
                if b[n - 1].is_zero() {
                    b[n - 1] = IBig::from(-1i32);
                }
                assert_eq!(kron_mul_exact(&a, &b), schoolbook(&a, &b), "{m}×{n}×{bits}");
            }
        }
    }

    #[test]
    fn worst_case_bound_is_tight_but_safe() {
        // Every coefficient ±(2^bits − 1), lengths exactly a power of two: the middle
        // convolution coefficients attain min(m,n)·max|a|·max|b| — the bound the window
        // width is derived from. The top coefficient doubles as a direct check of the
        // flip bookkeeping (lead·lead, not just differential agreement).
        for &(len, bits) in &[(2usize, 40usize), (4, 20), (8, 100)] {
            let full = (IBig::from(1u8) << bits) - IBig::from(1u8);
            let a: Vec<_> = (0..len)
                .map(|i| {
                    if i % 2 == 0 {
                        full.clone()
                    } else {
                        -full.clone()
                    }
                })
                .collect();
            let out = kron_mul_exact(&a, &a);
            assert_eq!(out, schoolbook(&a, &a));
            assert_eq!(out[out.len() - 1], &full * &full);
        }
    }

    #[test]
    fn gate_engages_where_expected() {
        // Square mid-size shapes with machine-word coefficients: the packed path wins.
        assert!(kron_wins(64, 64, 64, 64));
        assert!(kron_wins(32, 32, 128, 128));
        // Tiny shapes stay schoolbook (8×8 with 1-word windows sits right at the
        // crossover and may engage — the model is a speed guess, not a contract).
        assert!(!kron_wins(3, 3, 64, 64));
        assert!(!kron_wins(3, 3, 8, 8));
        // Few huge coefficients: direct products beat packing.
        assert!(!kron_wins(2, 2, 10_000, 10_000));
        // A long times a constant: packing the long side costs like multiplying it.
        assert!(!kron_wins(1, 1000, 64, 64));
    }
}
