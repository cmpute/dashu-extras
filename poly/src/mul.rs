//! Multiplication, squaring and scalar operations.
//!
//! The schoolbook convolution over the coefficient slices is the generic kernel (its
//! output buffer is pre-filled with `zero_in`); `IBig` coefficients dispatch first to
//! the Kronecker-substitution fast path ([`crate::kronecker`]) when its cost model
//! engages. Karatsuba over the coefficient slices remains a backlog item (repo-root
//! `PERF.md`).

use crate::poly::{CoeffBuf, Poly};
use crate::ring::{Field, Ring};

/// The convolution `a·b` on the coefficient slices: the packed kernel when the
/// coefficient offers one and its cost model engages, the schoolbook otherwise. Inputs
/// may be unnormalized; the output may carry trailing zeros (visible over rings with zero
/// divisors — Stage 9), callers funnel through [`Poly::from_buf`] to normalize once.
pub(crate) fn mul_kern<C: Ring>(a: &[C], b: &[C], ctx: &C::Ctx) -> CoeffBuf<C> {
    if a.is_empty() || b.is_empty() {
        return CoeffBuf::new();
    }
    if let Some(product) = C::kron_mul_in(a, b, ctx) {
        return CoeffBuf::from_vec(product);
    }
    schoolbook_kern(a, b, ctx)
}

/// The generic schoolbook convolution — every coefficient type's baseline and the
/// fallback behind [`Ring::kron_mul`](crate::ring::Ring::kron_mul).
pub(crate) fn schoolbook_kern<C: Ring>(a: &[C], b: &[C], ctx: &C::Ctx) -> CoeffBuf<C> {
    let mut out: CoeffBuf<C> = (0..a.len() + b.len() - 1)
        .map(|_| C::zero_in(ctx))
        .collect();
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            // The Ring bound's reference forms: `C * &C -> C` then `C += C` — one left-operand
            // clone per product.
            out[i + j] += ai.clone() * bj;
        }
    }
    out
}

impl<C: Ring<Ctx = ()>> Poly<C> {
    /// The product `self · other`.
    pub fn mul(&self, other: &Self) -> Self {
        debug_assert!(self.is_normal() && other.is_normal());
        Self::from_buf(mul_kern(&self.coeffs, &other.coeffs, &()))
    }

    /// `self *= other`. A fresh buffer is unavoidable — schoolbook convolution reads every
    /// input coefficient while writing, so the destination cannot be reused.
    pub fn mul_assign(&mut self, other: &Self) {
        debug_assert!(self.is_normal() && other.is_normal());
        let product = mul_kern(&self.coeffs, &other.coeffs, &());
        self.coeffs = product;
        self.normalize();
    }

    /// The square `self²` (the same schoolbook kernel on both operands).
    pub fn sqr(&self) -> Self {
        debug_assert!(self.is_normal());
        Self::from_buf(mul_kern(&self.coeffs, &self.coeffs, &()))
    }

    /// The scalar multiple `c · self` (the zero polynomial — empty buffer — when `c` is zero).
    pub fn mul_scalar(&self, c: &C) -> Self {
        debug_assert!(self.is_normal());
        let mut out = self.coeffs.clone();
        for x in &mut out {
            *x *= c;
        }
        Self::from_buf(out)
    }

    /// `self *= c` in place (re-normalizes: a zero scalar collapses to the empty buffer).
    pub fn mul_scalar_assign(&mut self, c: &C) {
        debug_assert!(self.is_normal());
        for x in &mut self.coeffs {
            *x *= c;
        }
        self.normalize();
    }
}

impl<C: Field<Ctx = ()>> Poly<C> {
    /// Divides every coefficient by the nonzero `c` — exact over a field.
    pub fn div_scalar(&self, c: &C) -> Self {
        debug_assert!(self.is_normal());
        let out = self.coeffs.iter().map(|x| x.clone() / c).collect();
        Self { coeffs: out }
    }

    /// `self /= c` in place, coefficient by coefficient.
    pub fn div_scalar_assign(&mut self, c: &C) {
        debug_assert!(self.is_normal());
        for x in &mut self.coeffs {
            let q = x.clone() / c;
            *x = q;
        }
        self.normalize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_macros::{ibig, rbig};
    use dashu_ratio::RBig;

    use crate::poly::RatPoly;

    fn ip(c: &[i64]) -> Poly<IBig> {
        c.iter().map(|&x| IBig::from(x)).collect()
    }
    fn rp(c: &[i64]) -> RatPoly {
        c.iter().map(|&x| RBig::from(x)).collect()
    }

    #[test]
    fn mul_degree_law_and_tables() {
        // math: (1 + 2x)(3 + 4x) = 3 + 10x + 8x²
        assert_eq!(ip(&[1, 2]).mul(&ip(&[3, 4])), ip(&[3, 10, 8]));
        // math: (2x)(3x) = 6x² — normalization keeps degree 2
        let t = ip(&[0, 2]).mul(&ip(&[0, 3]));
        assert_eq!(t, ip(&[0, 0, 6]));
        assert_eq!(t.degree(), Some(2));

        // Degree law deg(fg) = deg f + deg g over an integral domain.
        let (f, g) = (ip(&[5, 0, -3, 2]), ip(&[1, 1]));
        let fg = f.mul(&g);
        assert_eq!(fg.degree(), f.degree().zip(g.degree()).map(|(a, b)| a + b));

        // Identity and annihilator.
        let one = Poly::<IBig>::one();
        assert_eq!(f.mul(&one), f);
        assert_eq!(one.mul(&f), f);
        assert!(f.mul(&Poly::<IBig>::zero()).is_zero());

        // Commutativity.
        assert_eq!(f.mul(&g), g.mul(&f));
    }

    #[test]
    fn mul_distributes_over_add() {
        let (f, g, h) = (ip(&[1, 2, 3]), ip(&[4, 5]), ip(&[-1, 0, 7]));
        assert_eq!(f.mul(&g.add(&h)), f.mul(&g).add(&f.mul(&h)));
        assert!(f.mul(&g.add(&h)).is_normal());
    }

    #[test]
    fn sqr_matches_self_product() {
        let f = ip(&[1, -2, 3, 4]);
        assert_eq!(f.sqr(), f.mul(&f));
        assert!(Poly::<IBig>::zero().sqr().is_zero());
        assert_eq!(Poly::<IBig>::one().sqr(), Poly::<IBig>::one());
        // Self-aliasing through both spellings.
        assert_eq!(f.mul(&f), f.sqr());
        assert_eq!(&f * &f, f.sqr());
    }

    #[test]
    fn mul_assign_matches_allocating() {
        let (f, g) = (ip(&[1, 2, 3]), ip(&[4, 5]));
        let mut p = f.clone();
        p.mul_assign(&g);
        assert_eq!(p, f.mul(&g));
        assert!(p.is_normal());

        let mut z = ip(&[9, 9]);
        z.mul_assign(&Poly::<IBig>::zero());
        assert!(z.is_zero() && z.coeffs().is_empty());
    }

    #[test]
    fn scalar_ops() {
        let f = ip(&[1, -2, 3]);

        // Scalar multiple, including the zero collapse.
        assert_eq!(f.mul_scalar(&ibig!(2)), ip(&[2, -4, 6]));
        let z = f.mul_scalar(&IBig::ZERO);
        assert!(z.is_zero() && z.coeffs().is_empty() && z.is_normal());

        let mut p = f.clone();
        p.mul_scalar_assign(&ibig!(-3));
        assert_eq!(p, ip(&[-3, 6, -9]));
        p.mul_scalar_assign(&IBig::ZERO);
        assert!(p.is_zero());

        // Scalar multiplication commutes into products: (2·f)·g == 2·(f·g).
        let g = ip(&[5, 1]);
        assert_eq!(
            f.mul_scalar(&ibig!(2)).mul(&g),
            f.mul(&g).mul_scalar(&ibig!(2))
        );
    }

    #[test]
    fn div_scalar_exact_over_field() {
        // math: (2 + 4x)/2 = 1 + 2x over ℚ
        assert_eq!(rp(&[2, 4]).div_scalar(&rbig!(2)), rp(&[1, 2]));
        let mut p = rp(&[3, -6, 9]);
        p.div_scalar_assign(&rbig!(3));
        assert_eq!(p, rp(&[1, -2, 3]));

        // Fractions appear exactly: (1 + x)/(2) = 1/2 + x/2.
        assert_eq!(
            rp(&[1, 1]).div_scalar(&rbig!(2)),
            vec![rbig!(1 / 2), rbig!(1 / 2)]
                .into_iter()
                .collect::<RatPoly>()
        );
    }
}
