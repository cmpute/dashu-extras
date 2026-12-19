//! Polynomials over context-carrying coefficients (ℤ/n) — [`PolyInCtx`].
//!
//! A bare [`Poly<Reduced<'a>>`](Poly) is storage only: the kernels that build output buffers
//! need a `zero` from the ring, and modular elements cannot produce one without their ring
//! handle — which is private inside `dashu-int`'s values and cannot be recovered.
//! [`PolyInCtx`] therefore **owns the handle by value** and threads it into the very same
//! slice kernels the ctx-free `Poly<C>` surface uses. The handle
//! is a `Copy` reference per backend (`&ConstDivisor`, `&MontgomeryRepr`), so owning it costs
//! nothing and collapses `PolyInCtx<Reduced<'a>>` to a single lifetime.
//!
//! # One polynomial, one ring
//!
//! Two `ConstDivisor`s with equal moduli are *different rings* (dashu-int compares ring
//! identity by address), and any attempt to mix their elements panics. Constructing a
//! `PolyInCtx` from a polynomial whose elements belong to a different ring instance than the
//! stored handle therefore panics on the first mixed operation — the documented runtime
//! backstop; the shared lifetime already rules out most such mixing at compile time.

use core::fmt;
use dashu_int::modular::Reduced;

use crate::add::{add_kern, neg_kern, sub_kern};
use crate::div::div_rem_mod_kern;
use crate::eval::eval_kern;
use crate::gcd::{HGCD_MIN_LEN, gcd_hgcd, xgcd_hgcd};
use crate::mul::mul_kern;
use crate::poly::Poly;
use crate::pow::coeff_weight_in;
use crate::ring::{NonInvertible, Ring, TryField};

/// A dense univariate polynomial over a context-carrying coefficient ring (ℤ/n): the
/// polynomial together with its ring handle, so the full arithmetic surface of
/// [`Poly`] is available without a static `Zero`/`One`.
///
/// This is the context-carrying polynomial shape with value semantics: the context lives
/// next to the polynomial because a modular polynomial without its modulus is meaningless.
/// Division over ℤ/p lives here, `Result`-shaped around
/// [`NonInvertible`].
///
/// # Examples
///
/// ```
/// use dashu_int::fast_div::ConstDivisor;
/// use dashu_int::UBig;
/// use dashu_poly::{ModPoly, PolyInCtx};
///
/// let ring = ConstDivisor::new(UBig::from(7u8));
/// // 3x + 5 times 2x + 1 = 6x² + 13x + 5 ≡ 6x² + 6x + 5 (mod 7)
/// let f = PolyInCtx::from_vec(&ring, vec![ring.reduce(5), ring.reduce(3)]);
/// let g = PolyInCtx::from_vec(&ring, vec![ring.reduce(1), ring.reduce(2)]);
/// let h = f.mul(&g);
/// assert_eq!(h.coeff(1).map(|c| c.residue()), Some(UBig::from(6u8)));
/// ```
pub struct PolyInCtx<C: Ring> {
    pub(crate) poly: Poly<C>,
    pub(crate) ctx: C::Ctx,
}

/// Polynomials over ℤ/n with the Barrett backend ([`Reduced`] coefficients). Pick
/// [`Montgomery`](dashu_int::monty::Montgomery) coefficients instead for
/// mul-heavy work at large moduli (Stage 9 supports both identically).
pub type ModPoly<'a> = PolyInCtx<Reduced<'a>>;

impl<C: Ring> Clone for PolyInCtx<C> {
    fn clone(&self) -> Self {
        Self {
            poly: self.poly.clone(),
            ctx: self.ctx.clone(),
        }
    }
}

impl<C: Ring> PartialEq for PolyInCtx<C> {
    /// Polynomial equality within one ring. Panics if the operands were built from different
    /// ring instances (the elements' own comparison is the runtime backstop); the contexts
    /// themselves are not compared — equal polynomials imply the same ring.
    fn eq(&self, other: &Self) -> bool {
        self.poly == other.poly
    }
}

impl<C: Ring> Eq for PolyInCtx<C> {}

impl<C: Ring + fmt::Debug> fmt::Debug for PolyInCtx<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The ring handle is omitted (not every Ctx is Debug); it stays reachable via ctx().
        f.debug_struct("PolyInCtx")
            .field("poly", &self.poly)
            .finish()
    }
}

impl<C: Ring> PolyInCtx<C> {
    /// Wraps a polynomial with the ring its coefficients belong to.
    ///
    /// The coefficients must already be elements of `ctx`'s ring (they carry their own handle
    /// internally); a mismatch is not detectable here and panics at the first mixed operation.
    pub fn new(ctx: C::Ctx, poly: Poly<C>) -> Self {
        debug_assert!(poly.is_normal());
        Self { poly, ctx }
    }

    /// The zero polynomial in the ring `ctx` designates.
    pub fn zero(ctx: C::Ctx) -> Self {
        Self {
            poly: Poly::zero(),
            ctx,
        }
    }

    /// The constant polynomial 1 in the ring `ctx` designates.
    pub fn one(ctx: C::Ctx) -> Self {
        let one = C::one_in(&ctx);
        Self::constant(ctx, one)
    }

    /// The constant polynomial `c` (must be an element of `ctx`'s ring).
    pub fn constant(ctx: C::Ctx, c: C) -> Self {
        Self {
            poly: Poly::constant(c),
            ctx,
        }
    }

    /// The monomial `x^exp` in the ring `ctx` designates.
    pub fn monomial(ctx: C::Ctx, exp: usize) -> Self {
        let one = C::one_in(&ctx);
        Self::monomial_coeff(ctx, one, exp)
    }

    /// The monomial `c·x^exp` (the zero polynomial if `c` is zero).
    pub fn monomial_coeff(ctx: C::Ctx, c: C, exp: usize) -> Self {
        let mut coeffs = Vec::with_capacity(exp + 1);
        coeffs.extend((0..exp).map(|_| C::zero_in(&ctx)));
        coeffs.push(c);
        Self::from_vec(ctx, coeffs)
    }

    /// The polynomial with the given ascending coefficients (elements of `ctx`'s ring),
    /// trailing zeros stripped — the construction funnel, as [`Poly::from_vec`].
    pub fn from_vec(ctx: C::Ctx, v: Vec<C>) -> Self {
        Self {
            poly: Poly::from_vec(v),
            ctx,
        }
    }

    /// The ring handle this polynomial's coefficients live in.
    pub fn ctx(&self) -> &C::Ctx {
        &self.ctx
    }

    /// The wrapped polynomial (storage view — no ring handle attached).
    pub fn poly(&self) -> &Poly<C> {
        &self.poly
    }

    /// Unwraps into the bare polynomial, dropping the ring handle.
    pub fn into_poly(self) -> Poly<C> {
        self.poly
    }

    /// The number of stored coefficients — `degree() + 1`, or `0` for the zero polynomial.
    #[inline]
    pub fn len(&self) -> usize {
        self.poly.len()
    }

    /// Whether no coefficient is stored (the zero polynomial).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.poly.is_empty()
    }

    /// Whether this is the zero polynomial (structural: `coeffs.is_empty()`).
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.poly.is_zero()
    }

    /// The degree, or `None` for the zero polynomial.
    #[inline]
    pub fn degree(&self) -> Option<usize> {
        self.poly.degree()
    }

    /// The stored coefficients in ascending order.
    pub fn coeffs(&self) -> &[C] {
        self.poly.coeffs()
    }

    /// The coefficient of `x^i`, or `None` beyond the degree.
    #[inline]
    pub fn coeff(&self, i: usize) -> Option<&C> {
        self.poly.coeff(i)
    }

    /// The leading coefficient, or `None` for the zero polynomial.
    #[inline]
    pub fn lc(&self) -> Option<&C> {
        self.poly.lc()
    }

    /// The constant term, or `None` for the zero polynomial.
    #[inline]
    pub fn const_term(&self) -> Option<&C> {
        self.poly.const_term()
    }

    /// Iterates the stored coefficients in ascending order.
    pub fn iter(&self) -> std::slice::Iter<'_, C> {
        self.poly.iter()
    }

    /// The sum `self + other` (same ring).
    pub fn add(&self, other: &Self) -> Self {
        debug_assert!(self.poly.is_normal() && other.poly.is_normal());
        Self {
            poly: Poly::from_buf(add_kern(&self.poly.coeffs, &other.poly.coeffs)),
            ctx: self.ctx.clone(),
        }
    }

    /// `self += other`, reusing the destination's buffer where it is long enough.
    pub fn add_assign(&mut self, other: &Self) {
        debug_assert!(self.poly.is_normal() && other.poly.is_normal());
        if self.poly.coeffs.len() < other.poly.coeffs.len() {
            let grown = other.poly.coeffs.len();
            let ctx = &self.ctx;
            self.poly.coeffs.resize_with(grown, || C::zero_in(ctx));
        }
        for (x, y) in self.poly.coeffs.iter_mut().zip(&other.poly.coeffs) {
            *x += y;
        }
        self.poly.normalize();
    }

    /// The difference `self − other` (same ring).
    pub fn sub(&self, other: &Self) -> Self {
        debug_assert!(self.poly.is_normal() && other.poly.is_normal());
        Self {
            poly: Poly::from_buf(sub_kern(&self.poly.coeffs, &other.poly.coeffs)),
            ctx: self.ctx.clone(),
        }
    }

    /// `self −= other`, reusing the destination's buffer.
    pub fn sub_assign(&mut self, other: &Self) {
        debug_assert!(self.poly.is_normal() && other.poly.is_normal());
        if self.poly.coeffs.len() < other.poly.coeffs.len() {
            let grown = other.poly.coeffs.len();
            let ctx = &self.ctx;
            self.poly.coeffs.resize_with(grown, || C::zero_in(ctx));
        }
        for (x, y) in self.poly.coeffs.iter_mut().zip(&other.poly.coeffs) {
            *x -= y;
        }
        self.poly.normalize();
    }

    /// The negation `−self`.
    pub fn neg(&self) -> Self {
        debug_assert!(self.poly.is_normal());
        Self {
            poly: Poly {
                coeffs: neg_kern(&self.poly.coeffs),
            },
            ctx: self.ctx.clone(),
        }
    }

    /// The product `self · other`, over the shared schoolbook kernel (same ring).
    pub fn mul(&self, other: &Self) -> Self {
        debug_assert!(self.poly.is_normal() && other.poly.is_normal());
        Self {
            poly: Poly::from_buf(mul_kern(&self.poly.coeffs, &other.poly.coeffs, &self.ctx)),
            ctx: self.ctx.clone(),
        }
    }

    /// `self *= other` (a fresh buffer — the convolution reads every input coefficient).
    pub fn mul_assign(&mut self, other: &Self) {
        debug_assert!(self.poly.is_normal() && other.poly.is_normal());
        let product = mul_kern(&self.poly.coeffs, &other.poly.coeffs, &self.ctx);
        self.poly.coeffs = product;
        self.poly.normalize();
    }

    /// The square `self²`.
    pub fn sqr(&self) -> Self {
        debug_assert!(self.poly.is_normal());
        self.mul(&self.clone())
    }

    /// The sum `self + c` with a constant of the same ring.
    pub fn add_scalar(&self, c: &C) -> Self {
        let mut out = self.clone();
        out.add_scalar_assign(c);
        out
    }

    /// `self += c` (a constant), in place.
    pub fn add_scalar_assign(&mut self, c: &C) {
        if self.poly.coeffs.is_empty() {
            self.poly.coeffs.push(c.clone());
        } else {
            self.poly.coeffs[0] += c;
        }
        self.poly.normalize();
    }

    /// The scalar multiple `c · self`.
    pub fn mul_scalar(&self, c: &C) -> Self {
        debug_assert!(self.poly.is_normal());
        let mut out = self.poly.coeffs.clone();
        for x in &mut out {
            *x *= c;
        }
        Self {
            poly: Poly::from_buf(out),
            ctx: self.ctx.clone(),
        }
    }

    /// `self^exp` by square-and-multiply (`pow(0)` is the constant 1, also for the zero
    /// polynomial — the empty-product convention).
    pub fn pow(&self, exp: usize) -> Self {
        debug_assert!(self.poly.is_normal());
        let mut result = Self::one(self.ctx.clone());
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

    /// The formal derivative `d(self)/dx`: `Σ (i+1)·c_{i+1}·x^i`, with the index weight built
    /// in the ring (double-and-add — no `Mul<primitive>` assumption). The zero polynomial and
    /// the constants derive to the zero polynomial.
    pub fn derivative(&self) -> Self {
        debug_assert!(self.poly.is_normal());
        let ctx = &self.ctx;
        let out = self
            .poly
            .coeffs
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .enumerate()
            .map(|(i, c)| c.clone() * &coeff_weight_in(i + 1, ctx))
            .collect();
        Self {
            poly: Poly::from_buf(out),
            ctx: self.ctx.clone(),
        }
    }

    /// The polynomial evaluated at `x`: `Σ cᵢ·xⁱ` by Horner's rule, in the ring the context
    /// designates. The zero polynomial evaluates to the ring's zero.
    ///
    /// `len` ring multiplications and one ring addition per coefficient — nothing
    /// ring-specific beyond the [`Ring`] operator surface, which is why the ctx-free
    /// [`Poly::eval_at`](crate::Poly::eval_at) is the same kernel (`eval_kern`). The
    /// single-point primitive the subproduct-tree multipoint evaluation (`PERF.md` #2)
    /// would build on. `x` must belong to the same ring instance as the coefficients (a
    /// mismatch panics on the first operation, the documented runtime backstop).
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_int::fast_div::ConstDivisor;
    /// use dashu_int::UBig;
    /// use dashu_poly::ModPoly;
    ///
    /// let ring = ConstDivisor::new(UBig::from(7u8));
    /// // x² + 6 ≡ x² − 1: zero at x = ±1 (mod 7), and 2² + 6 = 10 ≡ 3 (mod 7).
    /// let f = ModPoly::from_vec(&ring, vec![ring.reduce(6), ring.reduce(0), ring.reduce(1)]);
    /// assert!(f.eval(&ring.reduce(1)).is_zero());
    /// assert!(f.eval(&ring.reduce(6)).is_zero());
    /// assert_eq!(f.eval(&ring.reduce(2)).residue(), UBig::from(3u8));
    /// ```
    pub fn eval(&self, x: &C) -> C {
        debug_assert!(self.poly.is_normal());
        eval_kern(&self.poly.coeffs, x, &self.ctx)
    }
}

/// The inverse of the leading coefficient — the probe every monic normalization of this
/// tier bottoms out in. `Err` exactly when that coefficient is a non-unit; the polynomial
/// must be nonzero (`lc` is present).
fn lc_inverse<C: TryField>(p: &PolyInCtx<C>) -> Result<C, NonInvertible> {
    let lc = p.lc().expect("nonzero polynomial has an lc").clone();
    TryField::inv_in(&lc, &p.ctx).ok_or(NonInvertible)
}

/// The ℤ/p-tier surface: division, inversion, Bézout and GCD — `Result`-shaped because a
/// leading coefficient may be a zero divisor of a composite modulus (the `TryField`
/// contract: probe [`TryField::inv_in`], never rely on `Div`'s panic).
impl<C: TryField> PolyInCtx<C> {
    /// The Euclidean division `(q, r)` with `self == q·other + r` and `deg r < deg other`.
    ///
    /// Fails with [`NonInvertible`] when `other`'s leading coefficient is a non-unit (e.g. a
    /// zero divisor of a composite modulus); panics only when `other` is the zero polynomial,
    /// like every division surface of this crate.
    pub fn div_rem(&self, other: &Self) -> Result<(Self, Self), NonInvertible> {
        debug_assert!(self.poly.is_normal() && other.poly.is_normal());
        let (q, r) = div_rem_mod_kern(&self.poly.coeffs, &other.poly.coeffs, &self.ctx)?;
        Ok((
            Self {
                poly: Poly::from_buf(q),
                ctx: self.ctx.clone(),
            },
            Self {
                poly: Poly::from_buf(r),
                ctx: self.ctx.clone(),
            },
        ))
    }

    /// The quotient `self / other` (the remainder discarded) — see [`div_rem`](Self::div_rem).
    pub fn div(&self, other: &Self) -> Result<Self, NonInvertible> {
        Ok(self.div_rem(other)?.0)
    }

    /// The remainder `self % other` — see [`div_rem`](Self::div_rem).
    pub fn rem(&self, other: &Self) -> Result<Self, NonInvertible> {
        Ok(self.div_rem(other)?.1)
    }

    /// The exact quotient when `other` divides `self` evenly, else `None` — `Err` carries the
    /// same non-unit-leading-coefficient failure as [`div_rem`](Self::div_rem).
    pub fn div_exact(&self, other: &Self) -> Result<Option<Self>, NonInvertible> {
        let (q, r) = self.div_rem(other)?;
        Ok(r.is_zero().then_some(q))
    }

    /// The extended gcd `(g, u, v)` with `u·self + v·other == g`, `g` monic (the zero triple
    /// when both inputs are zero).
    ///
    /// This is the Hensel-lift input of ℤ factorization: over ℤ/p with
    /// coprime inputs the triple is `(1, u, v)` — a Bézout relation mod p. Fails with [`NonInvertible`] when an
    /// intermediate division or the final monic normalization hits a non-unit — ℤ/p is not a
    /// [`Field`](crate::ring::Field) in this design, so the field-tier `xgcd` does not apply.
    ///
    /// Large degrees dispatch to the **half-gcd engine** — the same quotient sequence from
    /// divide & conquer on the high halves, quasi-linear in the degree where this chain is
    /// quadratic; over ℤ/p the coefficients never swell, which is exactly the regime it
    /// wins.
    pub fn xgcd_mod(&self, other: &Self) -> Result<(Self, Self, Self), NonInvertible> {
        if !self.is_zero() && !other.is_zero() && self.len().max(other.len()) >= HGCD_MIN_LEN {
            let (d, u, v) = xgcd_hgcd(&self.poly.coeffs, &other.poly.coeffs, &self.ctx)?;
            let d = Self::from_vec(self.ctx.clone(), d);
            let inv_lc = lc_inverse(&d)?;
            return Ok((
                d.mul_scalar(&inv_lc),
                Self::from_vec(self.ctx.clone(), u).mul_scalar(&inv_lc),
                Self::from_vec(self.ctx.clone(), v).mul_scalar(&inv_lc),
            ));
        }
        let zero = || Self::zero(self.ctx.clone());
        // Invariant at every step: r_i == s_i·f + t_i·g (with f = self, g = other).
        let mut r0 = self.clone();
        let mut r1 = other.clone();
        let mut s0 = Self::one(self.ctx.clone());
        let mut s1 = zero();
        let mut t0 = zero();
        let mut t1 = Self::one(self.ctx.clone());
        while !r1.is_zero() {
            let (q, r) = r0.div_rem(&r1)?;
            let s2 = s0.sub(&s1.mul(&q));
            let t2 = t0.sub(&t1.mul(&q));
            r0 = r1;
            r1 = r;
            s0 = s1;
            s1 = s2;
            t0 = t1;
            t1 = t2;
        }
        if r0.is_zero() {
            // Both inputs zero: 0 = 0·f + 0·g.
            return Ok((r0, zero(), zero()));
        }
        // Scale the triple monic — one probed inversion, applied to all three, preserves
        // u·f + v·g == g exactly.
        let inv_lc = lc_inverse(&r0)?;
        Ok((
            r0.mul_scalar(&inv_lc),
            s0.mul_scalar(&inv_lc),
            t0.mul_scalar(&inv_lc),
        ))
    }

    /// The gcd with `other`, monic — [`Err`](NonInvertible) on the same non-unit failures as
    /// [`xgcd_mod`](Self::xgcd_mod) (Euclid with monic steps; the canonical form over ℤ/n).
    ///
    /// Large degrees dispatch to the **half-gcd engine** (`xgcd_mod`'s doc covers the
    /// regime).
    pub fn gcd_mod(&self, other: &Self) -> Result<Self, NonInvertible> {
        if !self.is_zero() && !other.is_zero() && self.len().max(other.len()) >= HGCD_MIN_LEN {
            let (hi, lo) = if self.len() >= other.len() {
                (self, other)
            } else {
                (other, self)
            };
            let g = gcd_hgcd(&hi.poly.coeffs, &lo.poly.coeffs, &self.ctx)?;
            let g = Self::from_vec(self.ctx.clone(), g);
            if g.is_zero() {
                return Ok(g);
            }
            return g.monic();
        }
        let mut r0 = self.clone();
        let mut r1 = other.clone();
        while !r1.is_zero() {
            let r = r0.div_rem(&r1)?.1;
            r0 = r1;
            r1 = r;
        }
        if r0.is_zero() {
            return Ok(r0);
        }
        r0.monic()
    }

    /// The monic associate: `self` scaled by the inverse of the leading coefficient — the
    /// canonical form this tier's [`gcd_mod`](Self::gcd_mod)/[`xgcd_mod`](Self::xgcd_mod)
    /// outputs already carry, exposed as one step of that existing path. The zero
    /// polynomial maps to zero (the same convention as `gcd_mod`), and a leading
    /// coefficient that is already one returns the polynomial unchanged.
    ///
    /// Fails with [`NonInvertible`] when the leading coefficient is a non-unit (e.g. a zero
    /// divisor of a composite modulus) — and since only `&self` is borrowed, the caller
    /// still holds both the failing coefficient ([`lc`](Self::lc)) and the ring
    /// ([`ctx`](Self::ctx)): over a composite modulus, `gcd(lc, modulus)` names a nontrivial
    /// factor. Composite-`n` root finding detects a composite through exactly this failure.
    ///
    /// # Examples
    ///
    /// Over 𝔽₇ every nonzero leading coefficient is a unit:
    ///
    /// ```
    /// use dashu_int::fast_div::ConstDivisor;
    /// use dashu_int::UBig;
    /// use dashu_poly::ModPoly;
    ///
    /// let ring = ConstDivisor::new(UBig::from(7u8));
    /// let f = ModPoly::from_vec(&ring, vec![ring.reduce(4), ring.reduce(2)]); // 2x + 4
    /// let m = f.monic().unwrap();
    /// assert_eq!(
    ///     m.iter().map(|c| c.residue()).collect::<Vec<_>>(),
    ///     vec![UBig::from(2u8), UBig::ONE] // x + 2
    /// );
    /// ```
    ///
    /// Over a composite modulus the failure carries a factor of `n`:
    ///
    /// ```
    /// use dashu_base::Gcd;
    /// use dashu_int::fast_div::ConstDivisor;
    /// use dashu_int::UBig;
    /// use dashu_poly::{ModPoly, NonInvertible};
    ///
    /// let ring = ConstDivisor::new(UBig::from(10403u32)); // 101 · 103
    /// let f = ModPoly::from_vec(&ring, vec![ring.reduce(1), ring.reduce(103)]);
    /// assert_eq!(f.monic(), Err(NonInvertible));
    /// let lc = f.lc().unwrap();
    /// assert_eq!(lc.residue().gcd(&lc.modulus()), UBig::from(103u8)); // a factor of 10403
    /// ```
    pub fn monic(&self) -> Result<Self, NonInvertible> {
        debug_assert!(self.poly.is_normal());
        if self.is_zero() || self.lc().is_some_and(|lc| lc.is_one()) {
            return Ok(self.clone());
        }
        Ok(self.mul_scalar(&lc_inverse(self)?))
    }

    /// The inverse of `self` modulo `modulus`: the `u` with `u·self ≡ 1 (mod modulus)`, or
    /// `None` when the two are not coprime (the gcd is not a unit).
    pub fn inverse(&self, modulus: &Self) -> Result<Option<Self>, NonInvertible> {
        let (g, u, _) = self.xgcd_mod(modulus)?;
        // xgcd_mod's output is monic when nonzero, so a constant gcd (degree exactly 0) is 1
        // and u is already the inverse; anything of higher degree means "not coprime", and
        // the zero gcd (both inputs zero) is not invertible either.
        if !g.is_zero() && g.degree() == Some(0) {
            Ok(Some(u))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::UBig;
    use dashu_int::fast_div::ConstDivisor;
    use dashu_int::monty::{Montgomery, MontgomeryRepr};

    /// `ModPoly` from an ascending machine-integer list.
    fn mp<'a>(ring: &'a ConstDivisor, c: &[i64]) -> ModPoly<'a> {
        PolyInCtx::from_vec(ring, c.iter().map(|&x| ring.reduce(x)).collect())
    }

    /// The residues of a `ModPoly`'s coefficients, as `i64`s (moduli here are tiny).
    fn residues(p: &ModPoly) -> Vec<i64> {
        p.iter()
            .map(|c| c.residue().to_string().parse().unwrap())
            .collect()
    }

    #[test]
    fn ring_axioms_reduced_across_size_classes() {
        // ConstDivisor selects its repr by size: Single ≤ 2^64, Double above, Large above
        // 2^128 — cover all three explicitly (Stage 9 verification).
        let m5 = ConstDivisor::new(UBig::from(5u8));
        let m_d = ConstDivisor::new(UBig::from(2u8).pow(64) + UBig::from(5u8));
        let m_l = ConstDivisor::new(UBig::from(2u8).pow(129) + UBig::from(9u8));
        for ring in [&m5, &m_d, &m_l] {
            let a = ring.reduce(7);
            let b = ring.reduce(11);
            let c = ring.reduce(13);
            // commutativity, associativity, distributivity, annihilator
            assert!(a.clone() + &b == b.clone() + &a);
            assert_eq!((a.clone() + &b).clone() + &c, a.clone() + &(b.clone() + &c));
            assert_eq!(
                a.clone() * &(b.clone() + &c),
                (a.clone() * &b) + (a.clone() * &c)
            );
            assert!((a.clone() * <Reduced as Ring>::zero_in(&ring)).is_zero());
            // −a + a == 0 and the one acts as identity
            assert!((a.clone() + &-a.clone()).is_zero());
            assert!(a.clone() * <Reduced as Ring>::one_in(&ring) == a);
        }
    }

    #[test]
    fn ring_axioms_montgomery() {
        // Montgomery requires odd moduli; 2^64+5 and 2^129+9 are odd.
        let m5 = MontgomeryRepr::new(UBig::from(5u8));
        let m_d = MontgomeryRepr::new(UBig::from(2u8).pow(64) + UBig::from(5u8));
        let m_l = MontgomeryRepr::new(UBig::from(2u8).pow(129) + UBig::from(9u8));
        for ring in [&m5, &m_d, &m_l] {
            let a = ring.reduce(7);
            let b = ring.reduce(11);
            let c = ring.reduce(13);
            assert!(a.clone() + &b == b.clone() + &a);
            assert_eq!((a.clone() + &b).clone() + &c, a.clone() + &(b.clone() + &c));
            assert_eq!(
                a.clone() * &(b.clone() + &c),
                (a.clone() * &b) + (a.clone() * &c)
            );
            assert!((a.clone() + &-a.clone()).is_zero());
            assert!(a.clone() * <Montgomery as Ring>::one_in(&ring) == a);
        }
    }

    #[test]
    #[should_panic(expected = "odd")]
    fn montgomery_rejects_even_modulus() {
        MontgomeryRepr::new(UBig::from(12u8));
    }

    #[test]
    fn polyinctx_construction_roundtrip() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        let f = mp(&ring, &[5, 3]);
        assert_eq!(f.degree(), Some(1));
        assert_eq!(
            f.poly(),
            &Poly::from_vec(vec![ring.reduce(5), ring.reduce(3)])
        );
        assert_eq!(f.ctx(), &&ring);
        assert_eq!(f.into_poly().len(), 2);

        // Zero from a ctx alone; one is the constant 1.
        let z: ModPoly = PolyInCtx::zero(&ring);
        assert!(z.is_zero() && z.degree().is_none());
        assert_eq!(residues(&PolyInCtx::one(&ring)), vec![1]);
        assert_eq!(residues(&PolyInCtx::monomial(&ring, 3)), vec![0, 0, 0, 1]);
        assert!(PolyInCtx::monomial_coeff(&ring, ring.reduce(0), 5).is_zero());

        // Trailing zeros strip through the ctx-carrying funnel as well.
        let t = PolyInCtx::from_vec(&ring, vec![ring.reduce(3), ring.reduce(0)]);
        assert_eq!(t.degree(), Some(0));
    }

    #[test]
    fn polyinctx_arithmetic_mod_7() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        let f = mp(&ring, &[5, 3]); // 3x + 5
        let g = mp(&ring, &[1, 2]); // 2x + 1
        assert_eq!(residues(&f.add(&g)), vec![6, 5]); // 5x + 6
        assert_eq!(residues(&f.sub(&g)), vec![4, 1]); // x + 4
        assert_eq!(residues(&f.mul(&g)), vec![5, 6, 6]); // 6x² + 6x + 5
        assert_eq!(residues(&f.neg()), vec![2, 4]); // −3x − 5 ≡ 4x + 2

        // assign variants agree with the allocating ones
        let mut h = f.clone();
        h.add_assign(&g);
        assert_eq!(h, f.add(&g));
        h.sub_assign(&g);
        assert_eq!(h, f);
        h.mul_assign(&g);
        assert_eq!(h, f.mul(&g));
        assert_eq!(residues(&f.sqr()), residues(&f.mul(&f)));

        // scalar hooks
        assert_eq!(residues(&f.add_scalar(&ring.reduce(4))), vec![2, 3]);
        assert_eq!(residues(&f.mul_scalar(&ring.reduce(3))), vec![1, 2]); // 9x ≡ 2x

        // (x+1)^2 = x² + 2x + 1
        let xp1 = mp(&ring, &[1, 1]);
        assert_eq!(residues(&xp1.pow(2)), vec![1, 2, 1]);
    }

    #[test]
    fn zero_divisors_shorten_the_product() {
        // The worked example: (2x)·(3x) = 6x² over ℤ, the zero polynomial over ℤ/6 —
        // the normalization invariant does the algebra, degree arithmetic breaks.
        let ring = ConstDivisor::new(UBig::from(6u8));
        let f = mp(&ring, &[0, 2]);
        let g = mp(&ring, &[0, 3]);
        let h = f.mul(&g);
        assert!(h.is_zero());
        assert_eq!(h.degree(), None);
    }

    #[test]
    fn freshmans_dream_mod_5() {
        // (x + 1)^5 = x^5 + 1 (mod 5) — the Frobenius endomorphism, via plain pow.
        let ring = ConstDivisor::new(UBig::from(5u8));
        let f = mp(&ring, &[1, 1]);
        assert_eq!(residues(&f.pow(5)), vec![1, 0, 0, 0, 0, 1]);
    }

    #[test]
    fn derivative_mod_n() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        // d/dx (2x³ + x² + 4x + 6) = 6x² + 2x + 4
        let f = mp(&ring, &[6, 4, 1, 2]);
        assert_eq!(residues(&f.derivative()), vec![4, 2, 6]);

        // The derivative of a constant is zero, mod anything — and so is the zero
        // polynomial's own.
        assert!(mp(&ring, &[3]).derivative().is_zero());
        assert!(mp(&ring, &[]).derivative().is_zero());

        // d/dx x^p = p·x^(p−1) = 0 (mod p) — the inseparable degenerate case Stage 11
        // detects via f′ == 0.
        let ring5 = ConstDivisor::new(UBig::from(5u8));
        let m: ModPoly = PolyInCtx::monomial(&ring5, 5);
        assert!(m.derivative().is_zero());
    }

    #[test]
    #[should_panic(expected = "different rings")]
    fn mixed_ring_panics() {
        // Two ConstDivisors with the same modulus are different rings; mixing their elements
        // panics — the documented runtime backstop.
        let ring1 = ConstDivisor::new(UBig::from(7u8));
        let ring2 = ConstDivisor::new(UBig::from(7u8));
        let f = mp(&ring1, &[1, 2]);
        let g = mp(&ring2, &[3, 4]);
        let _ = f.add(&g);
    }

    #[test]
    fn tryfield_probes_composite_modulus() {
        use crate::ring::TryField;

        let m12 = ConstDivisor::new(UBig::from(12u8));
        // gcd(4, 12) = 4 — a zero divisor, never invertible.
        assert!(
            TryField::inv_in(&m12.reduce(4), &&m12).is_none(),
            "4 must not be invertible mod 12"
        );
        // 5·5 = 25 ≡ 1 (mod 12) — a unit.
        let inv = TryField::inv_in(&m12.reduce(5), &&m12).unwrap();
        assert_eq!(inv.residue(), UBig::from(5u8));

        let m5 = ConstDivisor::new(UBig::from(5u8));
        let inv2 = TryField::inv_in(&m5.reduce(2), &&m5).unwrap();
        assert_eq!((m5.reduce(2) * inv2).residue(), UBig::ONE);
    }

    #[test]
    fn debug_shows_the_polynomial() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        let s = format!("{:?}", mp(&ring, &[1, 2]));
        assert!(s.contains("PolyInCtx") && s.contains('2'), "{s}");
    }

    #[test]
    fn div_rem_identity_mod_5() {
        let ring = ConstDivisor::new(UBig::from(5u8));
        type Case = (
            &'static [i64],
            &'static [i64],
            &'static [i64],
            &'static [i64],
        );
        let cases: &[Case] = &[
            (&[1, 2, 0, 1], &[1, 0, 1], &[0, 1], &[1, 1]), // x³+2x+1 = x·(x²+1) + x+1
            (&[1, 1], &[1, 0, 1], &[], &[1, 1]),           // deg a < deg b: q = 0, r = a
            (&[2, 1, 2, 1], &[1, 0, 1], &[2, 1], &[]),     // (x²+1)(x+2): exact
        ];
        for (a, b, q, r) in cases {
            let fa = mp(&ring, a);
            let fb = mp(&ring, b);
            let (got_q, got_r) = fa.div_rem(&fb).expect("division over F5 cannot fail");
            assert_eq!(residues(&got_q), *q, "quotient for {a:?}/{b:?}");
            assert_eq!(residues(&got_r), *r, "remainder for {a:?}/{b:?}");
            // The identity a == q·b + r, checked in the ring.
            assert_eq!(residues(&got_q.mul(&fb).add(&got_r)), residues(&fa));
            assert!(
                got_r.degree() < fb.degree() || got_r.is_zero(),
                "deg r must be < deg b"
            );
        }

        // div_exact: Some on the exact case, None when a remainder survives.
        let fa = mp(&ring, &[2, 1, 2, 1]);
        let fb = mp(&ring, &[1, 0, 1]);
        assert_eq!(residues(&fa.div_exact(&fb).unwrap().unwrap()), vec![2, 1]);
        assert!(fa.div_exact(&mp(&ring, &[1, 1, 1])).unwrap().is_none());
    }

    #[test]
    fn div_rem_errs_not_panics_on_composite_modulus() {
        // The TryField design's flagship: lc(b) = 2 is a zero divisor of ℤ/6, so the
        // monic-adjusted basecase must fail with Err(NonInvertible) — never panic.
        let ring = ConstDivisor::new(UBig::from(6u8));
        let a = mp(&ring, &[0, 1, 0, 1]); // x³ + x
        let b = mp(&ring, &[1, 0, 2]); // 2x² + 1
        assert_eq!(a.div_rem(&b), Err(crate::NonInvertible));
        assert_eq!(a.rem(&b), Err(crate::NonInvertible));
        assert_eq!(a.div_exact(&b), Err(crate::NonInvertible));

        // The same inputs over the prime 7 divide fine (2 is a unit there): x³+x =
        // (4x)·(2x²+1) + (3x+1)·… — trust the identity check instead of hand-derived values.
        let ring7 = ConstDivisor::new(UBig::from(7u8));
        let a7 = mp(&ring7, &[0, 1, 0, 1]);
        let b7 = mp(&ring7, &[1, 0, 2]);
        let (q, r) = a7.div_rem(&b7).unwrap();
        assert_eq!(residues(&q.mul(&b7).add(&r)), residues(&a7));
        assert!(r.degree() < b7.degree());
    }

    #[test]
    fn xgcd_mod_bezout_identity() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        let cases = [
            (vec![1i64, 0, 1], vec![1i64, 1]), // x²+1, x+1 — coprime
            (vec![6, 0, 1], vec![6, 1]),       // x²−1, x−1 — gcd x−1
            (vec![2, 3, 1], vec![3, 4, 1]),    // (x+1)(x+2), (x+1)(x+3) — gcd x+1
            (vec![1, 2, 0, 1], vec![1, 0, 1]), // Collins-lite pair
        ];
        for (f, g) in cases {
            let pf = mp(&ring, &f);
            let pg = mp(&ring, &g);
            let (d, u, v) = pf.xgcd_mod(&pg).expect("F7 Euclid cannot fail");
            assert_eq!(
                residues(&u.mul(&pf).add(&v.mul(&pg))),
                residues(&d),
                "Bézout failed for {f:?}, {g:?}"
            );
            // Canonical: monic (or zero).
            assert!(
                d.is_zero() || d.lc().is_some_and(|c| c.is_one()),
                "gcd not monic: {:?}",
                d
            );
            // The gcd really divides both inputs (exact division over F7).
            if !d.is_zero() {
                assert!(pf.div_exact(&d).unwrap().is_some(), "gcd ∤ f: {f:?}, {g:?}");
                assert!(pg.div_exact(&d).unwrap().is_some(), "gcd ∤ g: {f:?}, {g:?}");
            }
        }

        // Known outputs: gcd((x+1)(x+2), (x+1)(x+3)) = x+1, monic.
        let d = mp(&ring, &[2, 3, 1])
            .gcd_mod(&mp(&ring, &[3, 4, 1]))
            .unwrap();
        assert_eq!(residues(&d), vec![1, 1]);

        // gcd(f, 0) = monic(f): gcd(2x+4, 0) = x + 2.
        let dz = mp(&ring, &[4, 2]).gcd_mod(&PolyInCtx::zero(&ring)).unwrap();
        assert_eq!(residues(&dz), vec![2, 1]);
        // gcd(0, 0) = 0.
        let z: ModPoly = PolyInCtx::zero(&ring);
        assert!(z.gcd_mod(&z).unwrap().is_zero());
    }

    #[test]
    fn inverse_mod_polynomial() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        // x·(−x) = −x² ≡ 1 (mod x²+1), so the inverse of x is −x = 6x.
        let u = mp(&ring, &[0, 1])
            .inverse(&mp(&ring, &[1, 0, 1]))
            .unwrap()
            .unwrap();
        assert_eq!(residues(&u), vec![0, 6]);
        let prod = u
            .mul(&mp(&ring, &[0, 1]))
            .rem(&mp(&ring, &[1, 0, 1]))
            .unwrap();
        assert_eq!(residues(&prod), vec![1]);

        // Not coprime: gcd(x, x²) = x — no inverse.
        assert!(
            mp(&ring, &[0, 1])
                .inverse(&mp(&ring, &[0, 0, 1]))
                .unwrap()
                .is_none()
        );
        // Zero is never invertible.
        assert!(
            PolyInCtx::zero(&ring)
                .inverse(&mp(&ring, &[1, 0, 1]))
                .unwrap()
                .is_none()
        );

        // Composite modulus: Euclid reduces gcd(x+1, 2x²) to gcd(x+1, 2) — dividing by the
        // constant 2, a zero divisor of ℤ/6, fails with Err (never a panic). (Note that
        // gcd(x, 2x²+1) itself runs cleanly over ℤ/6 — every divisor it meets is a unit —
        // and genuinely yields the inverse 4x, since 3 lies in the ideal (2x²+1).)
        let m6 = ConstDivisor::new(UBig::from(6u8));
        assert_eq!(
            mp(&m6, &[1, 1]).inverse(&mp(&m6, &[0, 0, 2])),
            Err(crate::NonInvertible)
        );
    }

    #[test]
    fn div_rem_works_over_montgomery_too() {
        // The surface is generic over TryField: same identities on the Montgomery backend.
        let ring = dashu_int::monty::MontgomeryRepr::new(UBig::from(5u8));
        let f = PolyInCtx::from_vec(
            &ring,
            vec![
                ring.reduce(1),
                ring.reduce(2),
                ring.reduce(0),
                ring.reduce(1),
            ],
        );
        let g = PolyInCtx::from_vec(&ring, vec![ring.reduce(1), ring.reduce(0), ring.reduce(1)]);
        let (q, r) = f.div_rem(&g).unwrap();
        fn reconstruct(p: &PolyInCtx<dashu_int::monty::Montgomery<'_>>) -> Vec<i64> {
            p.iter()
                .map(|c| c.residue().to_string().parse::<i64>().unwrap())
                .collect()
        }
        assert_eq!(reconstruct(&q), vec![0, 1]);
        assert_eq!(reconstruct(&r), vec![1, 1]);
        assert_eq!(reconstruct(&q.mul(&g).add(&r)), reconstruct(&f));

        // xgcd over the Montgomery backend, identity only.
        let (d, u, v) = f.xgcd_mod(&g).unwrap();
        assert!(d.lc().unwrap().is_one());
        assert_eq!(reconstruct(&u.mul(&f).add(&v.mul(&g))), reconstruct(&d));
    }

    /// A deterministic word stream (the `kronecker_mod` shape) — the crate's tests stay
    /// reproducible without the `rand` feature.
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

    /// `Σ cᵢ·xⁱ` at the `UBig` level, reduced with `%` — the same Horner recurrence on
    /// plain integers: independent of the backend's arithmetic and of the ring's entry
    /// and exit, not of the recurrence.
    fn eval_oracle(coeffs: &[UBig], x: &UBig, m: &UBig) -> UBig {
        let mut acc = UBig::ZERO;
        for c in coeffs.iter().rev() {
            acc = (acc * x + c) % m.clone();
        }
        acc
    }

    #[test]
    fn eval_matches_the_explicit_sum() {
        // Prime, composite, and all three ConstDivisor size classes (Single ≤ 2⁶⁴,
        // Double above, Large above 2¹²⁸ — Stage 9's coverage rule).
        let moduli = [
            UBig::from(7u8),
            UBig::from(6u8),
            UBig::from(12u8),
            UBig::from(2u8).pow(64) + UBig::from(5u8),
            UBig::from(2u8).pow(129) + UBig::from(9u8),
        ];
        let mut rng = Lcg(0x_E7A1);
        for m in &moduli {
            let ring = ConstDivisor::new(m.clone());
            for trial in 0..8 {
                let coeffs: Vec<UBig> = (0..trial % 6)
                    .map(|_| UBig::from(rng.next()) % m.clone())
                    .collect();
                let f = PolyInCtx::from_vec(
                    &ring,
                    coeffs.iter().map(|c| ring.reduce(c.clone())).collect(),
                );
                let x = UBig::from(rng.next()) % m.clone();
                assert_eq!(
                    f.eval(&ring.reduce(x.clone())).residue(),
                    eval_oracle(&coeffs, &x, m),
                    "eval mismatch mod {m}, coeffs {coeffs:?}, x {x}"
                );
            }

            // Degenerate inputs: the zero polynomial evaluates to the ring's zero, a
            // constant to itself, x = 0 to the constant term, x = 1 to the coefficient sum.
            let z: ModPoly = PolyInCtx::zero(&ring);
            assert!(z.eval(&ring.reduce(9)).is_zero());
            assert_eq!(
                mp(&ring, &[9]).eval(&ring.reduce(3)).residue(),
                UBig::from(9u8) % m.clone()
            );
            let f = mp(&ring, &[5, 3, 2]);
            assert_eq!(
                f.eval(&ring.reduce(0)).residue(),
                UBig::from(5u8) % m.clone()
            );
            assert_eq!(
                f.eval(&ring.reduce(1)).residue(),
                UBig::from(10u8) % m.clone()
            );
        }
    }

    #[test]
    fn eval_is_a_ring_homomorphism() {
        // (f + g)(x) == f(x) + g(x) and (f·g)(x) == f(x)·g(x), in the ring — prime and
        // composite moduli alike (over ℤ/6 the composite's zero divisors must not break it).
        for m in [7u64, 6u64] {
            let ring = ConstDivisor::new(UBig::from(m));
            let f = mp(&ring, &[1, 4, 2]);
            let g = mp(&ring, &[3, 0, m as i64 - 1, 2]);
            let x = ring.reduce(3);
            assert_eq!(
                f.add(&g).eval(&x).residue(),
                (f.eval(&x) + g.eval(&x)).residue()
            );
            assert_eq!(
                f.mul(&g).eval(&x).residue(),
                (f.eval(&x) * g.eval(&x)).residue()
            );
        }
    }

    #[test]
    fn eval_and_monic_over_montgomery() {
        // The same surface on the second ℤ/p backend — the oracle is backend-blind (plain
        // `UBig` arithmetic on residues).
        let m = UBig::from(2u8).pow(64) + UBig::from(5u8);
        let ring = MontgomeryRepr::new(m.clone());
        let mut rng = Lcg(0x_5EED);
        let coeffs: Vec<UBig> = (0..5).map(|_| UBig::from(rng.next()) % m.clone()).collect();
        let f = PolyInCtx::from_vec(
            &ring,
            coeffs.iter().map(|c| ring.reduce(c.clone())).collect(),
        );
        let x = UBig::from(rng.next()) % m.clone();
        assert_eq!(
            f.eval(&ring.reduce(x.clone())).residue(),
            eval_oracle(&coeffs, &x, &m)
        );

        // monic: leading coefficient one, the round trip returns f.
        let monic_f = f
            .monic()
            .expect("odd prime modulus: every nonzero lc is a unit");
        assert_eq!(monic_f.lc().unwrap().residue(), UBig::ONE);
        assert_eq!(monic_f.mul_scalar(f.lc().unwrap()), f);
    }

    #[test]
    fn monic_over_prime_moduli() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        // Known values: monic(2x + 4) = x + 2; monic(3x² + x + 6) = x² + 5x + 2 — inv(3) = 5
        // (mod 7), 5·6 = 30 ≡ 2.
        assert_eq!(residues(&mp(&ring, &[4, 2]).monic().unwrap()), vec![2, 1]);
        assert_eq!(
            residues(&mp(&ring, &[6, 1, 3]).monic().unwrap()),
            vec![2, 5, 1]
        );

        // Already monic: unchanged (a clone, not a rescale).
        let f = mp(&ring, &[1, 1]);
        assert_eq!(f.monic().unwrap(), f);
        // The zero polynomial maps to zero — the same convention as gcd_mod.
        let z: ModPoly = PolyInCtx::zero(&ring);
        assert!(z.monic().unwrap().is_zero());

        // Sweep: lc forced nonzero, so monic cannot fail over a prime modulus.
        for m in [7u64, 13u64] {
            let ring = ConstDivisor::new(UBig::from(m));
            let mut rng = Lcg(0x_3141);
            for _ in 0..16 {
                let mut coeffs: Vec<i64> = (0..5).map(|_| (rng.next() % m) as i64).collect();
                coeffs.push((rng.next() % (m - 1)) as i64 + 1);
                let f = mp(&ring, &coeffs);
                let monic_f = f
                    .monic()
                    .expect("prime modulus: every nonzero lc is a unit");
                assert_eq!(monic_f.lc().unwrap().residue(), UBig::ONE);
                assert_eq!(
                    monic_f.monic().unwrap(),
                    monic_f,
                    "monic must be idempotent"
                );
                // The round trip: scaling the associate back by the original lc returns f.
                assert_eq!(monic_f.mul_scalar(f.lc().unwrap()), f);
                // A unit scale does not change the associate.
                let u = ring.reduce((rng.next() % (m - 1)) as i64 + 1);
                assert_eq!(f.mul_scalar(&u).monic().unwrap(), monic_f);
            }
        }
    }

    #[test]
    fn monic_errs_on_composite_modulus_and_recovers_a_factor() {
        use dashu_base::Gcd;

        // ℤ/6: lc = 2 shares the factor 2 — the monic probe is the div_rem failure.
        let ring = ConstDivisor::new(UBig::from(6u8));
        let f = mp(&ring, &[1, 2]); // 2x + 1
        assert_eq!(f.monic(), Err(crate::NonInvertible));
        let lc = f.lc().unwrap();
        assert_eq!(lc.residue().gcd(&lc.modulus()), UBig::from(2u8));

        // A unit leading coefficient still normalizes over the composite modulus:
        // inv(5) = 5 (mod 6), so monic(5x + 2) = x + 4.
        assert_eq!(residues(&mp(&ring, &[2, 5]).monic().unwrap()), vec![4, 1]);

        // A semiprime modulus: the failure names exactly the factor that blocked it.
        let ring = ConstDivisor::new(UBig::from(10403u32)); // 101 · 103
        let f = mp(&ring, &[1, 0, 103]);
        assert_eq!(f.monic(), Err(crate::NonInvertible));
        let lc = f.lc().unwrap();
        let factor = lc.residue().gcd(&lc.modulus());
        assert_eq!(factor, UBig::from(103u8));
        assert!(factor > UBig::ONE && factor < UBig::from(10403u32));
    }

    #[test]
    fn monic_agrees_with_gcd_mod() {
        // gcd(f, 0) is documented as monic(f): the two surfaces must agree on both sides of
        // the Result — including the Err a composite modulus produces.
        let ring = ConstDivisor::new(UBig::from(7u8));
        let zero: ModPoly = PolyInCtx::zero(&ring);
        for coeffs in [&[4i64, 2][..], &[6, 1, 3][..], &[5][..]] {
            let f = mp(&ring, coeffs);
            assert_eq!(f.gcd_mod(&zero).unwrap(), f.monic().unwrap());
        }
        let ring6 = ConstDivisor::new(UBig::from(6u8));
        let zero6: ModPoly = PolyInCtx::zero(&ring6);
        let f = mp(&ring6, &[1, 2]);
        assert_eq!(f.gcd_mod(&zero6), f.monic());
    }
}
