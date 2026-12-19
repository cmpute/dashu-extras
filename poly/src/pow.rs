//! Powering, differentiation and integration.
//!
//! `pow` is square-and-multiply over the Stage 3 multiplication; `derivative`/`integral` build
//! their index weights (`i+1`, `1/(i+1)`) from `usize` by double-and-add over the `Ring`
//! bound — no `Mul<primitive>` assumption exists to lean on.

use crate::in_ctx::PolyInCtx;
use crate::poly::{CoeffBuf, Poly};
use crate::ring::{Field, NonInvertible, Ring, TryField};

use dashu_base::BitTest;
use dashu_int::UBig;

/// The coefficient-ring image of `n`, by binary double-and-add.
///
/// Building weights generically is the whole point: `IBig::from(usize)` exists but the `Ring`
/// bound does not promise it, and `Mul<i32>` certainly does not exist for ℤ/n elements —
/// double-and-add needs only the assign forms. Context-threaded so [`PolyInCtx`](crate::PolyInCtx)
/// forwards the very same construction.
pub(crate) fn coeff_weight_in<C: Ring>(n: usize, ctx: &C::Ctx) -> C {
    let one = C::one_in(ctx);
    let mut w = C::zero_in(ctx);
    let mut seen = false;
    for i in (0..usize::BITS).rev() {
        if seen {
            let double = w.clone();
            w += &double;
        }
        if (n >> i) & 1 == 1 {
            w += &one;
            seen = true;
        }
    }
    w
}

fn coeff_weight<C: Ring<Ctx = ()>>(n: usize) -> C {
    coeff_weight_in(n, &())
}

impl<C: Ring<Ctx = ()>> Poly<C> {
    /// `self^exp` by square-and-multiply. `pow(0)` is the constant `1` (also for the zero
    /// polynomial — the empty-product convention); `pow(1)` is a clone.
    pub fn pow(&self, exp: usize) -> Self {
        debug_assert!(self.is_normal());
        let mut result = Self::one();
        let mut base = self.clone();
        let mut e = exp;
        while e > 0 {
            if e & 1 == 1 {
                result.mul_assign(&base);
            }
            e >>= 1;
            if e > 0 {
                base = base.sqr();
            }
        }
        result
    }

    /// The formal derivative `d(self)/dx`: `Σ (i+1)·c_{i+1}·x^i`. The derivative of a constant
    /// is the zero polynomial — and so is that of the zero polynomial itself.
    pub fn derivative(&self) -> Self {
        debug_assert!(self.is_normal());
        let out = self
            .coeffs
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .enumerate()
            .map(|(i, c)| c.clone() * &coeff_weight::<C>(i + 1))
            .collect();
        Self::from_buf(out)
    }

    /// `self ← d(self)/dx` in place: shifts the coefficients down, multiplying each by its new
    /// index + 1 (ascending order, so every read happens before its slot is overwritten).
    pub fn derivative_assign(&mut self) {
        debug_assert!(self.is_normal());
        let n = self.coeffs.len();
        for i in 0..n.saturating_sub(1) {
            let shifted = self.coeffs[i + 1].clone();
            self.coeffs[i] = shifted * &coeff_weight::<C>(i + 1);
        }
        self.coeffs.pop();
        self.normalize();
    }
}

impl<C: Field<Ctx = ()>> Poly<C> {
    /// The antiderivative with zero constant term: `∫self = Σ c_i/(i+1)·x^(i+1)`. Exact over
    /// a field; over ℤ the fractions generally do not exist, which is why this method is
    /// `Field`-bounded.
    pub fn integral(&self) -> Self {
        debug_assert!(self.is_normal());
        let mut out: CoeffBuf<C> = CoeffBuf::with_capacity(self.coeffs.len() + 1);
        out.push(C::zero_in(&()));
        for (i, c) in self.coeffs.iter().enumerate() {
            let w = coeff_weight::<C>(i + 1);
            out.push(c.clone() / &w);
        }
        Self::from_buf(out)
    }
}

impl<C: TryField> PolyInCtx<C> {
    /// `self^exp mod modulus` by binary powering — the exponent is a [`UBig`], so Frobenius
    /// sizes (`p^d`, `p^i`) never materialize as polynomials and the cost stays at
    /// `O(log exp)` modular squarings.
    ///
    /// Panics when `modulus` is the zero polynomial; fails with [`NonInvertible`] when a
    /// reduction step's division hits a non-unit leading coefficient (composite moduli).
    /// `powmod(·, 0, ·)` is the constant 1 — also when `self` is zero, matching [`Poly::pow`].
    pub fn powmod(&self, exp: &UBig, modulus: &Self) -> Result<Self, NonInvertible> {
        if modulus.is_zero() {
            panic!("powering modulo the zero polynomial");
        }
        let mut result = Self::one(self.ctx.clone());
        // Reduce the base into the residue range once; then square-and-multiply.
        let mut base = self.rem(modulus)?;
        let bits = exp.bit_len();
        for i in 0..bits {
            if exp.bit(i) {
                result = result.mul(&base).rem(modulus)?;
            }
            if i + 1 < bits {
                base = base.sqr().rem(modulus)?;
            }
        }
        Ok(result)
    }

    /// `x^exp mod modulus` — the Frobenius/DDF workhorse ([`powmod`](Self::powmod) with the
    /// base `x`; a separate name because the base cannot be built from `modulus` alone in a
    /// ring whose one is context-threaded).
    pub fn x_pow_mod(exp: &UBig, modulus: &Self) -> Result<Self, NonInvertible> {
        Self::monomial(modulus.ctx.clone(), 1).powmod(exp, modulus)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_ratio::RBig;

    use crate::poly::RatPoly;

    fn ip(c: &[i64]) -> Poly<IBig> {
        c.iter().map(|&x| IBig::from(x)).collect()
    }
    fn rp(c: &[i64]) -> RatPoly {
        c.iter().map(|&x| RBig::from(x)).collect()
    }

    #[test]
    fn pow_square_and_multiply() {
        let f = ip(&[1, 1]); // x + 1

        // math: (x+1)³ = x³ + 3x² + 3x + 1 — the binomial row.
        assert_eq!(f.pow(3), ip(&[1, 3, 3, 1]));
        // …and equals the threefold product.
        assert_eq!(f.pow(3), f.mul(&f).mul(&f));

        // Edges: pow(0) = 1 (also for the zero polynomial — the empty product), pow(1) = f.
        assert_eq!(f.pow(0), Poly::<IBig>::one());
        assert_eq!(f.pow(1), f);
        assert_eq!(Poly::<IBig>::zero().pow(0), Poly::<IBig>::one());
        assert!(Poly::<IBig>::zero().pow(7).is_zero());

        // math: (x+2)⁵ = x⁵ + 10x⁴ + 40x³ + 80x² + 80x + 32
        assert_eq!(ip(&[2, 1]).pow(5), ip(&[32, 80, 80, 40, 10, 1]));

        // An even exponent exercises the final skipped squaring.
        let g = ip(&[0, 1, 1]);
        assert_eq!(g.pow(4), g.mul(&g).sqr());
    }

    #[test]
    fn derivative_rules() {
        // math: d(xⁿ) = n·xⁿ⁻¹
        let x3 = Poly::<IBig>::monomial(3);
        assert_eq!(x3.derivative(), ip(&[0, 0, 3]));
        // Derivative of a constant is the zero polynomial — and so is the zero polynomial's
        // own, which used to index past the empty buffer.
        assert_eq!(ip(&[7]).derivative(), Poly::<IBig>::zero());
        assert!(ip(&[7]).derivative().is_normal());
        assert_eq!(Poly::<IBig>::zero().derivative(), Poly::<IBig>::zero());
        assert!(Poly::<IBig>::zero().derivative().is_normal());

        // Product rule: (fg)' = f'g + fg'.
        let (f, g) = (ip(&[1, 2, 3]), ip(&[4, 5, -6]));
        let lhs = f.mul(&g).derivative();
        let rhs = f.derivative().mul(&g).add(&f.mul(&g.derivative()));
        assert_eq!(lhs, rhs);

        // In-place matches allocating.
        let mut p = f.clone();
        p.derivative_assign();
        assert_eq!(p, f.derivative());
        let mut c = ip(&[9]);
        c.derivative_assign();
        assert!(c.is_zero() && c.coeffs().is_empty());

        // Big weights through double-and-add: d(x^70) = 70x^69.
        let big = Poly::<IBig>::monomial(70);
        assert_eq!(big.derivative().lc(), Some(&IBig::from(70)));
        assert_eq!(big.derivative().degree(), Some(69));
    }

    #[test]
    fn integral_inverts_derivative_over_field() {
        // d(∫f) == f exactly, and ∫(f') == f − f(0).
        let f = rp(&[3, -4, 5, 2]);
        assert_eq!(f.integral().derivative(), f);
        let f2 = rp(&[7, 1, -1]);
        let integral_of_derivative = f2.derivative().integral();
        assert_eq!(integral_of_derivative, rp(&[0, 1, -1]));

        // Zero and constants.
        assert!(RatPoly::zero().integral().is_zero());
        assert_eq!(rp(&[2]).integral(), rp(&[0, 2])); // ∫2 dx = 2x

        // math: ∫(3x²)dx = x³
        assert_eq!(rp(&[0, 0, 3]).integral(), rp(&[0, 0, 0, 1]));
    }

    #[test]
    fn weights_are_exact_for_large_indices() {
        // derivative/integral round-trip at an index whose weight needs several double-add
        // rounds and is not a power of two.
        let f = rp(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(f.integral().derivative(), f);
        assert_eq!(
            f.derivative().integral(),
            rp(&[0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        );
    }
}

#[cfg(test)]
mod powmod_tests {
    use super::*;
    use dashu_int::UBig;
    use dashu_int::fast_div::ConstDivisor;

    use crate::in_ctx::ModPoly;

    fn mp<'a>(ring: &'a ConstDivisor, c: &[i64]) -> ModPoly<'a> {
        crate::in_ctx::PolyInCtx::from_vec(ring, c.iter().map(|&x| ring.reduce(x)).collect())
    }

    fn residues(p: &ModPoly) -> Vec<i64> {
        p.iter()
            .map(|c| c.residue().to_string().parse().unwrap())
            .collect()
    }

    #[test]
    fn powmod_matches_bruteforce() {
        let ring = ConstDivisor::new(UBig::from(5u8));
        let f = mp(&ring, &[0, 1, 1]); // x² + x  — degree-2 modulus
        let base = mp(&ring, &[1, 1]); // x + 1

        // Brute force: repeated multiplication with reduction, e ∈ 0..=8.
        for e in 0..=8u32 {
            let got = base.powmod(&UBig::from(e), &f).unwrap();
            let mut want = ModPoly::one(&ring);
            for _ in 0..e {
                want = want.mul(&base).rem(&f).unwrap();
            }
            assert_eq!(residues(&got), residues(&want), "powmod(e = {e})");
        }

        // powmod(·, 0, ·) = 1 — including base 0 (the empty product again).
        assert!(base.powmod(&UBig::ZERO, &f).unwrap().lc().unwrap().is_one());
        assert!(f.powmod(&UBig::ZERO, &f).unwrap().lc().unwrap().is_one());
        // 0^e = 0 for e ≥ 1; and a base ≡ 0 (mod f) by reduction first.
        assert!(
            ModPoly::zero(&ring)
                .powmod(&UBig::from(3u8), &f)
                .unwrap()
                .is_zero()
        );
        let x3 = mp(&ring, &[0, 0, 0, 1]); // x³ ≡ −x·(x²+x) + x² ≡ x (mod x²+x)
        assert_eq!(
            residues(&x3.powmod(&UBig::from(1u8), &f).unwrap()),
            vec![0, 1]
        );
    }

    #[test]
    fn x_pow_mod_at_frobenius_scale() {
        let ring = ConstDivisor::new(UBig::from(5u8));
        let f = mp(&ring, &[1, 1, 0, 1]); // x³ + x + 1

        // x^(2^64) by 64 iterated squarings of x, vs the UBig-exponent binary powering.
        let mut h = mp(&ring, &[0, 1]); // x
        for _ in 0..64 {
            h = h.sqr().rem(&f).unwrap();
        }
        let got = ModPoly::x_pow_mod(&UBig::from(2u8).pow(64), &f).unwrap();
        assert_eq!(residues(&got), residues(&h));

        // Frobenius agreement: x^(p^n) == n-fold iterated x ↦ x^p for tiny p, n.
        for n in 1..=3u32 {
            let mut iterated = mp(&ring, &[0, 1]);
            for _ in 0..n {
                iterated = iterated.powmod(&UBig::from(5u8), &f).unwrap();
            }
            let direct = ModPoly::x_pow_mod(&UBig::from(5u8).pow(n as usize), &f).unwrap();
            assert_eq!(residues(&iterated), residues(&direct), "p^n with n = {n}");
        }

        // x^p ≡ x (mod x^p − x) — the polynomial-level Fermat identity, coefficient-free.
        let modulus = mp(&ring, &[0, 4, 0, 0, 0, 1]); // x^5 − x (mod 5)
        assert_eq!(
            residues(&ModPoly::x_pow_mod(&UBig::from(5u8), &modulus).unwrap()),
            vec![0, 1]
        );
    }

    #[test]
    fn powmod_errs_on_composite_modulus() {
        let ring = ConstDivisor::new(UBig::from(6u8));
        let f = mp(&ring, &[1, 0, 2]); // 2x² + 1 — non-unit lc
        assert_eq!(
            mp(&ring, &[0, 1]).powmod(&UBig::from(3u8), &f),
            Err(crate::ring::NonInvertible)
        );
    }
}
