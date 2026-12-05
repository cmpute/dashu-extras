//! Addition and subtraction: slice kernels and the `Poly` surface.
//!
//! The kernels are private free functions over coefficient slices so
//! `PolyInCtx` (Stage 9) can forward the very same code with its own context handle. The inner
//! loops use only the assign forms of the `Ring` bound — no by-value rebinding, no
//! materialized zero-padding: the shorter operand rides along, and the longer one's tail is
//! cloned once.

use crate::poly::{CoeffBuf, Poly};
use crate::ring::Ring;

/// `a + b` on the coefficient slices. Inputs may be unnormalized; the output may carry
/// trailing zeros — callers funnel through [`Poly::from_buf`] to normalize once.
pub(crate) fn add_kern<C: Ring>(a: &[C], b: &[C]) -> CoeffBuf<C> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out: CoeffBuf<C> = long.iter().cloned().collect();
    for (x, y) in out.iter_mut().zip(short) {
        *x += y;
    }
    out
}

/// `a − b` on the coefficient slices; `b`'s tail beyond `a` is negated.
pub(crate) fn sub_kern<C: Ring>(a: &[C], b: &[C]) -> CoeffBuf<C> {
    let mut out: CoeffBuf<C> = a.iter().cloned().collect();
    for (x, y) in out.iter_mut().zip(b) {
        *x -= y;
    }
    for y in b.iter().skip(a.len()) {
        out.push(-y.clone());
    }
    out
}

/// `−a` on the coefficient slices.
pub(crate) fn neg_kern<C: Ring>(a: &[C]) -> CoeffBuf<C> {
    a.iter().map(|c| -c.clone()).collect()
}

impl<C: Ring<Ctx = ()>> Poly<C> {
    /// The sum `self + other`.
    pub fn add(&self, other: &Self) -> Self {
        debug_assert!(self.is_normal() && other.is_normal());
        Self::from_buf(add_kern(&self.coeffs, &other.coeffs))
    }

    /// `self += other`, reusing the destination's buffer where it is long enough.
    pub fn add_assign(&mut self, other: &Self) {
        debug_assert!(self.is_normal() && other.is_normal());
        if self.coeffs.len() < other.coeffs.len() {
            self.coeffs
                .resize_with(other.coeffs.len(), || C::zero_in(&()));
        }
        for (x, y) in self.coeffs.iter_mut().zip(&other.coeffs) {
            *x += y;
        }
        self.normalize();
    }

    /// The difference `self − other`.
    pub fn sub(&self, other: &Self) -> Self {
        debug_assert!(self.is_normal() && other.is_normal());
        Self::from_buf(sub_kern(&self.coeffs, &other.coeffs))
    }

    /// `self −= other`, reusing the destination's buffer (a shorter `self` is grown with
    /// zeros first, which the subtract then fills with `−other`'s tail).
    pub fn sub_assign(&mut self, other: &Self) {
        debug_assert!(self.is_normal() && other.is_normal());
        if self.coeffs.len() < other.coeffs.len() {
            self.coeffs
                .resize_with(other.coeffs.len(), || C::zero_in(&()));
        }
        for (x, y) in self.coeffs.iter_mut().zip(&other.coeffs) {
            *x -= y;
        }
        self.normalize();
    }

    /// The negation `−self` (flips every sign; the normalization invariant is preserved —
    /// only the trailing zero test matters, and `−0 == 0`).
    pub fn neg(&self) -> Self {
        debug_assert!(self.is_normal());
        Self {
            coeffs: neg_kern(&self.coeffs),
        }
    }

    /// The sum `self + c` with a constant — the fold hook polynomial composition is built
    /// on. Cancelling the only coefficient normalizes to the empty
    /// buffer.
    pub fn add_scalar(&self, c: &C) -> Self {
        debug_assert!(self.is_normal());
        let mut out = self.coeffs.clone();
        if out.is_empty() {
            out.push(c.clone());
        } else {
            out[0] += c;
        }
        Self::from_buf(out)
    }

    /// `self += c` (a constant), in place.
    pub fn add_scalar_assign(&mut self, c: &C) {
        debug_assert!(self.is_normal());
        if self.coeffs.is_empty() {
            self.coeffs.push(c.clone());
        } else {
            self.coeffs[0] += c;
        }
        self.normalize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_macros::ibig;

    fn ip(c: &[i64]) -> Poly<IBig> {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    #[test]
    fn add_tables() {
        // math: (x + 2) + (3) = x + 5
        let p: Poly<IBig> = crate::poly![1, 2];
        let q: Poly<IBig> = crate::poly![3];
        assert_eq!(p + q, crate::poly![4, 2]);
        // math: (1 + 2x) + (3 + 4x + 5x²) = 4 + 6x + 5x² (both length orders)
        assert_eq!(ip(&[1, 2]).add(&ip(&[3, 4, 5])), ip(&[4, 6, 5]));
        assert_eq!(ip(&[3, 4, 5]).add(&ip(&[1, 2])), ip(&[4, 6, 5]));

        // Commutativity and identity on a fixed table.
        let (a, b) = (ip(&[7, -3, 12]), ip(&[-7, 3, 5, 9]));
        assert_eq!(a.add(&b), b.add(&a));
        let zero = Poly::<IBig>::zero();
        assert_eq!(a.add(&zero), a);
        assert_eq!(zero.add(&a), a);

        // Annihilator: a − a normalizes all the way to the empty buffer.
        let d = a.sub(&a);
        assert!(d.is_zero() && d.coeffs().is_empty() && d.is_normal());
    }

    #[test]
    fn sub_handles_length_mismatch() {
        // math: (1 + x) − (2 + 3x + 4x²) = −1 − 2x − 4x²
        assert_eq!(ip(&[1, 1]).sub(&ip(&[2, 3, 4])), ip(&[-1, -2, -4]));
        // math: (2 + 3x + 4x²) − (1 + x) = 1 + 2x + 4x²
        assert_eq!(ip(&[2, 3, 4]).sub(&ip(&[1, 1])), ip(&[1, 2, 4]));
        // math: 0 − (5) = −5
        assert_eq!(Poly::<IBig>::zero().sub(&ip(&[5])), ip(&[-5]));

        // Cancellation shortening: (x + 1) − (x) = 1 — leading zero must vanish.
        let s = ip(&[1, 1]).sub(&ip(&[0, 1]));
        assert_eq!(s, ip(&[1]));
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn neg_flips_signs() {
        let a = ip(&[3, -4, 5]);
        assert_eq!(a.neg(), ip(&[-3, 4, -5]));
        // Double negation.
        assert_eq!(a.neg().neg(), a);
        // Negating zero stays the empty buffer.
        let z = Poly::<IBig>::zero().neg();
        assert!(z.is_zero() && z.is_normal());
    }

    #[test]
    fn assign_equals_allocating() {
        let (a, b) = (ip(&[7, -3, 12]), ip(&[-7, 3, 5, 9]));
        let mut s = a.clone();
        s.add_assign(&b);
        assert_eq!(s, a.add(&b));
        assert!(s.is_normal());

        let mut d = a.clone();
        d.sub_assign(&b);
        assert_eq!(d, a.sub(&b));
        assert!(d.is_normal());

        // Shorter destination growth path.
        let mut g = ip(&[1, 1]);
        g.sub_assign(&ip(&[2, 3, 4]));
        assert_eq!(g, ip(&[-1, -2, -4]));
    }

    #[test]
    fn operators_cover_ref_value_matrix() {
        let (p, q) = (ip(&[1, 2]), ip(&[3, 4]));
        // math: (1 + 2x) + (3 + 4x) = 4 + 6x — all four ref/value combinations.
        assert_eq!(&p + &q, ip(&[4, 6]));
        assert_eq!(&p + q.clone(), ip(&[4, 6]));
        assert_eq!(p.clone() + &q, ip(&[4, 6]));
        assert_eq!(p.clone() + q.clone(), ip(&[4, 6]));

        // math: (1 + 2x) − (3 + 4x) = −2 − 2x
        assert_eq!(&p - &q, ip(&[-2, -2]));
        assert_eq!(p.clone() - q.clone(), ip(&[-2, -2]));

        // Neg through both receiver forms.
        assert_eq!(-&p, ip(&[-1, -2]));
        assert_eq!(-p.clone(), ip(&[-1, -2]));

        // Operators agree with the inherent methods.
        assert_eq!(&p + &q, p.add(&q));
        assert_eq!(&p - &q, p.sub(&q));
    }

    #[test]
    fn aliasing_self_operands() {
        // f.add(&f) doubles; f.sub(&f) annihilates; &f + &f through the operator.
        let f = ip(&[1, 2, 3]);
        assert_eq!(f.add(&f), ip(&[2, 4, 6]));
        assert_eq!(&f + &f, ip(&[2, 4, 6]));
        assert!(f.sub(&f).is_zero());

        // Primitive coefficients take the same paths.
        let (u, v): (Poly<i32>, Poly<i32>) = (
            vec![1, 2].into_iter().collect(),
            vec![10].into_iter().collect(),
        );
        assert_eq!(u.add(&v), vec![11, 2].into_iter().collect());
        assert_eq!(&u + &v, u.add(&v));
    }

    #[test]
    fn add_normalizes_trailing_cancellation() {
        // math: (x² + x) + (−x²) = x
        let s = ip(&[0, 1, 1]).add(&ip(&[0, 0, -1]));
        assert_eq!(s, ip(&[0, 1]));
        assert_eq!(s.degree(), Some(1));
        assert!(s.is_normal());
    }

    #[test]
    fn add_scalar_on_constant_slot() {
        // Zero polynomial absorbs the constant.
        let z = Poly::<IBig>::zero().add_scalar(&ibig!(5));
        assert_eq!(z, ip(&[5]));

        // math: (x + 1) + (−1) = x — the surviving constant cancels.
        let s = ip(&[1, 1]).add_scalar(&ibig!(-1));
        assert_eq!(s, ip(&[0, 1]));
        assert!(s.is_normal());

        // Identity with zero, and in-place agreement.
        let f = ip(&[3, 4]);
        assert_eq!(f.add_scalar(&IBig::ZERO), f);
        let mut g = ip(&[1, 2]);
        g.add_scalar_assign(&ibig!(9));
        assert_eq!(g, ip(&[10, 2]));

        // Cancelling the only coefficient empties the buffer in place.
        let mut h = ip(&[7]);
        h.add_scalar_assign(&ibig!(-7));
        assert!(h.is_zero() && h.coeffs().is_empty());
    }
}
