//! Division over fields, exact division, and truncated multiplication.
//!
//! The monic-adjusted basecase: each elimination step scales the
//! divisor's leading coefficient by its exact inverse, so the kernel runs over any
//! [`Field`] coefficient — ℚ through `RBig`, and every later field tier. Pseudo-division (the
//! ℤ path) lives in the `GcdRing` block below; the ℤ/n twin ([`div_rem_mod_kern`], Stage 10)
//! is the same basecase with the inversion *probed* — fallible division as a `Result`.

use crate::poly::{CoeffBuf, Poly};
use crate::ring::{Field, GcdRing, NonInvertible, Ring, TryField};

/// The Euclidean division `a = q·b + r` with `deg r < deg b` on the coefficient slices, by
/// monic-adjusted basecase long division. Inputs may be unnormalized; the outputs may carry
/// trailing zeros — callers funnel through [`Poly::from_buf`]. Panics only on an empty `b`
/// (the zero divisor), like every division surface of this crate.
///
/// (Context parameter for kernel-shape uniformity with `mul_kern` — a field's context is
/// always `()`; the Stage 9 `PolyInCtx` kernels forward a real one.)
pub(crate) fn div_rem_kern<C: Field>(a: &[C], b: &[C], ctx: &C::Ctx) -> (CoeffBuf<C>, CoeffBuf<C>) {
    if b.is_empty() {
        panic!("polynomial division by the zero polynomial");
    }
    if a.is_empty() {
        return (CoeffBuf::new(), CoeffBuf::new());
    }
    let db = b.len() - 1;
    let mut r: CoeffBuf<C> = a.iter().cloned().collect();
    if a.len() - 1 < db {
        // deg a < deg b: the quotient is 0 and the remainder is `a` itself.
        return (CoeffBuf::new(), r);
    }
    let mut q: CoeffBuf<C> = (0..a.len() - db).map(|_| C::zero_in(ctx)).collect();
    // The divisor's leading coefficient is inverted once and reused; each
    // elimination step then costs one multiplication, not a fresh field division.
    let inv_lc = b[db].clone().inv();
    for k in (db..a.len()).rev() {
        if r[k].is_zero() {
            continue;
        }
        let factor = r[k].clone() * &inv_lc;
        q[k - db] = factor.clone();
        for (j, bj) in b.iter().enumerate() {
            // r[k−db+j] −= factor·b[j]; at j = db this cancels r[k] exactly over a field.
            r[k - db + j] -= factor.clone() * bj;
        }
    }
    // Every coefficient from db up has been exactly cancelled — truncate to the remainder's
    // degree range (trailing zeros inside are the caller's normalize job).
    r.truncate(db);
    (q, r)
}

/// The ℤ/n twin of [`div_rem_kern`]: the Euclidean division `a = q·b + r` with `deg r < deg b`
/// over a [`TryField`] coefficient, monic-adjusted with the leading-coefficient inverse
/// **probed** — a non-unit (zero divisor of a composite modulus) fails with
/// [`NonInvertible`](crate::NonInvertible) instead of panicking: fallible division as a
/// `Result`. The degree-drop subtleties of the field kernel carry over unchanged (exact
/// cancellation at `j == db` holds whenever the probe succeeded).
pub(crate) fn div_rem_mod_kern<C: TryField>(
    a: &[C],
    b: &[C],
    ctx: &C::Ctx,
) -> Result<(CoeffBuf<C>, CoeffBuf<C>), NonInvertible> {
    if b.is_empty() {
        panic!("polynomial division by the zero polynomial");
    }
    if a.is_empty() {
        return Ok((CoeffBuf::new(), CoeffBuf::new()));
    }
    let db = b.len() - 1;
    let mut r: CoeffBuf<C> = a.iter().cloned().collect();
    if a.len() - 1 < db {
        // deg a < deg b: the quotient is 0 and the remainder is `a` itself.
        return Ok((CoeffBuf::new(), r));
    }
    let mut q: CoeffBuf<C> = (0..a.len() - db).map(|_| C::zero_in(ctx)).collect();
    let inv_lc = TryField::inv_in(&b[db], ctx).ok_or(NonInvertible)?;
    for k in (db..a.len()).rev() {
        if r[k].is_zero() {
            continue;
        }
        let factor = r[k].clone() * &inv_lc;
        q[k - db] = factor.clone();
        for (j, bj) in b.iter().enumerate() {
            r[k - db + j] -= factor.clone() * bj;
        }
    }
    r.truncate(db);
    Ok((q, r))
}

/// The truncated product `(a·b) mod x^n` on the coefficient slices (indices ≥ `n` never
/// computed) — the seed of all series/Newton work.
pub(crate) fn mul_low_kern<C: Ring>(a: &[C], b: &[C], n: usize, ctx: &C::Ctx) -> CoeffBuf<C> {
    if a.is_empty() || b.is_empty() || n == 0 {
        return CoeffBuf::new();
    }
    let len = n.min(a.len() + b.len() - 1);
    let mut out: CoeffBuf<C> = (0..len).map(|_| C::zero_in(ctx)).collect();
    for (i, ai) in a.iter().enumerate() {
        if i >= n {
            break;
        }
        for (j, bj) in b.iter().enumerate() {
            if i + j >= n {
                break;
            }
            out[i + j] += ai.clone() * bj;
        }
    }
    out
}

impl<C: Field<Ctx = ()>> Poly<C> {
    /// The Euclidean division `(q, r)` with `self == q·other + r` and `deg r < deg other`.
    ///
    /// Panics when `other` is the zero polynomial.
    pub fn div_rem(&self, other: &Self) -> (Self, Self) {
        debug_assert!(self.is_normal() && other.is_normal());
        let (q, r) = div_rem_kern(&self.coeffs, &other.coeffs, &());
        (Self::from_buf(q), Self::from_buf(r))
    }

    /// The quotient `self / other` (the remainder discarded).
    pub fn div(&self, other: &Self) -> Self {
        self.div_rem(other).0
    }

    /// The remainder `self % other`.
    pub fn rem(&self, other: &Self) -> Self {
        self.div_rem(other).1
    }

    /// The exact quotient when `other` divides `self` evenly, else `None`.
    pub fn div_exact(&self, other: &Self) -> Option<Self> {
        let (q, r) = self.div_rem(other);
        r.is_zero().then_some(q)
    }

    /// Whether `other = self·h` for some polynomial `h` — i.e. **`self` divides `other`**.
    pub fn divides(&self, other: &Self) -> bool {
        !self.is_zero() && other.rem(self).is_zero()
    }
}

impl<C: Ring<Ctx = ()>> Poly<C> {
    /// The truncated product `(self · other) mod x^n`.
    pub fn mul_low(&self, other: &Self, n: usize) -> Self {
        debug_assert!(self.is_normal() && other.is_normal());
        Self::from_buf(mul_low_kern(&self.coeffs, &other.coeffs, n, &()))
    }
}

impl<C: GcdRing<Ctx = ()>> Poly<C> {
    /// Collins' pseudo-division: `(q, r, δ)` with **`δ·self == q·other + r`**, `deg r <
    /// deg other`, and — unconditionally, even when an elimination step drops the degree by
    /// more than one — `δ == lc(other)^(deg self − deg other + 1)`: the canonical
    /// pseudo-remainder is always `lc(other)^(deg self − deg other + 1)·(self mod other)`
    /// over the fraction field, and this kernel multiplies the raw elimination result up to
    /// that exact exponent. When `deg self < deg other` the triple is `(0, self, 1)`; the
    /// zero `self` gives `(0, 0, 1)`.
    ///
    /// The returned scaling factor makes the identity *checkable*, which is the whole point
    /// of pseudo-division over a ring without division: no coefficient is ever inverted.
    /// Panics when `other` is the zero polynomial.
    pub fn pseudo_divrem(&self, other: &Self) -> (Self, Self, C) {
        debug_assert!(self.is_normal() && other.is_normal());
        if other.is_zero() {
            panic!("polynomial division by the zero polynomial");
        }
        let n = other.degree().unwrap();
        if self.degree().is_none_or(|m| m < n) {
            return (Self::new(), self.clone(), C::one_in(&()));
        }
        let d = other.lc().cloned().unwrap();
        // δ must end at d^(m − n + 1); abnormal steps cancel more than one degree each, so
        // track the shortfall and scale the whole triple up at the end.
        let total_steps = self.len() - n;
        let mut steps = 0usize;
        let mut delta = C::one_in(&());
        let mut r = self.coeffs.clone();
        let mut q: CoeffBuf<C> = CoeffBuf::new();
        q.resize(total_steps, C::zero_in(&()));
        while r.len() >= other.len() {
            let k = r.len() - other.len();
            let c = r.last().cloned().unwrap();
            // r ← d·r − c·x^k·other  (the leading term cancels exactly, in any ring)
            for x in r.iter_mut() {
                *x *= &d;
            }
            for (j, bj) in other.coeffs.iter().enumerate() {
                r[k + j] -= c.clone() * bj;
            }
            // q ← d·q + c·x^k ;  δ ← δ·d
            for x in q.iter_mut() {
                *x *= &d;
            }
            q[k] += &c;
            delta *= &d;
            steps += 1;
            while r.last().is_some_and(Ring::is_zero) {
                r.pop();
            }
        }
        for _ in 0..total_steps - steps {
            // restore the canonical δ exponent after an abnormal degree drop
            for x in q.iter_mut() {
                *x *= &d;
            }
            for x in r.iter_mut() {
                *x *= &d;
            }
            delta *= &d;
        }
        (Self::from_buf(q), Self { coeffs: r }, delta)
    }

    /// The pseudo-quotient — [`Poly::pseudo_divrem`]'s `q`.
    pub fn pseudo_div(&self, other: &Self) -> Self {
        self.pseudo_divrem(other).0
    }

    /// The pseudo-remainder — [`Poly::pseudo_divrem`]'s `r` (the PRS workhorse).
    pub fn pseudo_rem(&self, other: &Self) -> Self {
        self.pseudo_divrem(other).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_macros::rbig;
    use dashu_ratio::RBig;

    use crate::poly::RatPoly;

    fn ip(c: &[i64]) -> Poly<IBig> {
        c.iter().map(|&x| IBig::from(x)).collect()
    }
    fn rp(c: &[i64]) -> RatPoly {
        c.iter().map(|&x| RBig::from(x)).collect()
    }

    /// The division identity `a == b·q + r ∧ deg r < deg b` on one rational pair.
    fn assert_division_identity(a: &RatPoly, b: &RatPoly) {
        let (q, r) = a.div_rem(b);
        assert!(
            *a == b.mul(&q).add(&r),
            "identity failed: {a:?} != {b:?}·{q:?} + {r:?}"
        );
        assert!(
            r.degree().is_none_or(|d| d < b.degree().unwrap()),
            "deg r not below deg b: r={r:?} b={b:?}"
        );
        assert!(q.is_normal() && r.is_normal());
    }

    #[test]
    fn division_identity_table() {
        // (x³ + 2x² + 3x + 4) / (x + 1) = x² + x + 2, rem 2 — over ℚ (monic divisor).
        let (q, r) = rp(&[4, 3, 2, 1]).div_rem(&rp(&[1, 1]));
        assert_eq!(q, rp(&[2, 1, 1]));
        assert_eq!(r, rp(&[2]));
        assert_division_identity(&rp(&[4, 3, 2, 1]), &rp(&[1, 1]));

        // Non-monic divisor: (2x² + 3x + 1) / (2x + 1) = x + 1 exact — only over ℚ.
        let (q, r) = rp(&[1, 3, 2]).div_rem(&rp(&[1, 2]));
        assert!(r.is_zero());
        assert_eq!(q, rp(&[1, 1]));
        assert_division_identity(&rp(&[1, 3, 2]), &rp(&[1, 2]));

        // Degenerate: deg a < deg b ⇒ (0, a).
        assert_division_identity(&rp(&[1, 1]), &rp(&[1, 2, 3]));

        // Constant divisor scales everything: (x + 2) / 3 over ℚ.
        let (q, r) = rp(&[2, 1]).div_rem(&rp(&[3]));
        assert_eq!(q, Poly::from_vec(vec![rbig!(2 / 3), rbig!(1 / 3)]));
        assert!(r.is_zero());

        // Self-division: f / f = 1, remainder 0 (the aliasing case).
        let f = rp(&[7, -3, 12]);
        let (q, r) = f.div_rem(&f);
        assert_eq!(q, rp(&[1]));
        assert!(r.is_zero());

        // Interior cancellation: (x² − 1) / (x − 1) = x + 1.
        let (q, r) = rp(&[-1, 0, 1]).div_rem(&rp(&[-1, 1]));
        assert_eq!(q, rp(&[1, 1]));
        assert!(r.is_zero());
    }

    #[test]
    #[should_panic(expected = "zero polynomial")]
    fn division_by_zero_panics() {
        let _ = rp(&[1, 2]).div_rem(&RatPoly::zero());
    }

    #[test]
    fn quotient_shortens_to_normal() {
        // (x³) / (x²) = x: the quotient buffer's upper slots are zeroed and must strip.
        let (q, r) = rp(&[0, 0, 0, 1]).div_rem(&rp(&[0, 0, 1]));
        assert_eq!(q, rp(&[0, 1]));
        assert!(r.is_zero());

        // (x³ + x²) / (x² + x) = x: exact with cancellation all the way.
        let (q, r) = rp(&[0, 0, 1, 1]).div_rem(&rp(&[0, 1, 1]));
        assert_eq!(q, rp(&[0, 1]));
        assert!(r.is_zero());
        assert!(q.is_normal());
    }

    #[test]
    fn div_exact_and_divides() {
        let f = rp(&[6, 7, 1]); // (x + 1)(x + 6)
        let g1 = rp(&[1, 1]);
        let g2 = rp(&[6, 1]); // x + 6 (ascending!)
        assert_eq!(f.div_exact(&g1), Some(rp(&[6, 1])));
        assert_eq!(f.div_exact(&g2), Some(rp(&[1, 1])));
        assert_eq!(f.div_exact(&rp(&[1, 2])), None);

        // divides: `self | other` — reading direction pinned by the test.
        assert!(g1.divides(&f));
        assert!(f.divides(&f));
        assert!(!rp(&[1, 2]).divides(&f));
        // 0 = h·0: every polynomial divides the zero polynomial…
        assert!(g1.divides(&RatPoly::zero()));
        // …and the zero polynomial divides nothing.
        assert!(!RatPoly::zero().divides(&f));

        assert_eq!(f.div_exact(&f), Some(rp(&[1])));
    }

    #[test]
    fn operators_agree_with_inherent() {
        let p = rp(&[1, 3, 2]); // (2x + 1)(x + 1)
        let q = rp(&[1, 2]);
        assert_eq!(&p / &q, p.div(&q));
        assert_eq!(&p % &q, p.rem(&q));
        assert_eq!(p.clone() / q.clone(), p.div(&q));
        // ℤ is not a field tier — `IntPoly` has no `/` operator; pseudo-division (Stage 7) is
        // the explicit surface there.
    }

    #[test]
    fn mul_low_truncates() {
        let f = ip(&[1, 2, 3]);
        let g = ip(&[4, 5]);
        // full product: 4 + 13x + 22x² + 15x³
        assert_eq!(f.mul_low(&g, 10), ip(&[4, 13, 22, 15]));
        assert_eq!(f.mul_low(&g, 3), ip(&[4, 13, 22]));
        assert_eq!(f.mul_low(&g, 2), ip(&[4, 13]));
        assert_eq!(f.mul_low(&g, 0), Poly::zero());
        // Truncation can also cancel down: (1 + x)(1 − x) = 1 − x², so mod x² it is just 1.
        let a = ip(&[1, 1]);
        let b = ip(&[1, -1]);
        assert_eq!(a.mul_low(&b, 3), ip(&[1, 0, -1])); // x² still below the truncation
        assert_eq!(a.mul_low(&b, 2), ip(&[1])); // −x² slot truncated away, then normalized
    }
}
