//! The certified prime-field surface: [`FpRing`] and
//! [`FpPoly`] — 𝔽_p as a ring whose modulus passed `is_probable_prime`,
//! and polynomials over it whose division, gcd and factorization are infallible
//! (`PERF.md` #7).
//!
//! [`PolyInCtx`] treats ℤ/p as ℤ/n, which is the honest thing to do: over
//! a composite modulus a leading coefficient can be a zero divisor, so every division, gcd
//! and factorization is `Result`-shaped around [`NonInvertible`].
//! When the modulus *is* prime that `Result` is pure noise, and this module removes it at a
//! price paid once per modulus — [`FpRing::new`](crate::fp::FpRing::new) runs the primality
//! test, and every polynomial built from the ring divides, takes gcds and factors without
//! an error arm. The kernels are the `TryField` ones unchanged: this buys surface, not speed.
//!
//! # One certificate per modulus
//!
//! The certificate belongs to the *ring*, not to the polynomial. An `FpRing` is built once
//! and every `FpPoly` descends from it — through its constructors, through
//! [`adopt`](crate::fp::FpRing::adopt), or as the result of an operation on another
//! `FpPoly` — so the primality test runs once however many polynomials follow. This matters at the sizes the
//! consumers work at: a large BPSW is a measurable cost, and a root-finding step builds
//! dozens of polynomials under one modulus.
//!
//! # What "certified" means
//!
//! "Prime" is [`is_probable_prime`](dashu_ntheory::is_probable_prime): trial division, the
//! proven Miller–Rabin base sets through 2⁶⁴, and BPSW beyond — a probable prime, the
//! strongest statement `dashu-ntheory` makes. A composite that passes it (none is known)
//! would void every promise on this surface: the `expect`s behind it may panic, and where
//! the kernels meet only units they compute on, over a ring that is not a field, and a
//! wrong answer comes out instead. The infallibility is as good as the primality test,
//! and no better.
//!
//! # Root finding under a contract
//!
//! [`roots_split`](crate::fp::FpPoly::roots_split) and
//! [`root_split`](crate::fp::FpPoly::root_split) are for a polynomial *known* to split
//! over 𝔽_p: by radicals in degrees 2–4, by random splitting above. A contract can be
//! wrong, so every answer is verified against the polynomial, and the exact engine behind
//! [`roots`](crate::fp::FpPoly::roots) answers whenever the fast route stops short — the
//! contract decides the path, never the answer.
//!
//! # Examples
//!
//! ```
//! use dashu_int::{UBig, fast_div::ConstDivisor};
//! use dashu_poly::fp::FpBarrettRing;
//!
//! let ring = ConstDivisor::new(UBig::from(7u8));
//! let fp = FpBarrettRing::new(&ring).expect("7 is prime");
//! // x² − 2 = (x − 3)(x − 4) over 𝔽₇ — division, roots, and no `Result` anywhere.
//! let f = fp.poly(vec![ring.reduce(5), ring.reduce(0), ring.reduce(1)]);
//! let (quot, rem) = f.div_rem(&fp.poly(vec![ring.reduce(4), ring.reduce(1)]));
//! assert!(rem.is_zero());
//! assert_eq!(quot.coeff(0).map(|c| c.residue()), Some(UBig::from(3u8)));
//! assert_eq!(f.roots().iter().map(|r| r.residue()).collect::<Vec<_>>(),
//!            [UBig::from(3u8), UBig::from(4u8)]);
//! // A composite modulus never gets a ring.
//! assert!(FpBarrettRing::new(&ConstDivisor::new(UBig::from(15u8))).is_none());
//! ```

use core::fmt;

use dashu_int::UBig;
use dashu_int::modular::Reduced;
use dashu_int::monty::Montgomery;
use dashu_ntheory::is_probable_prime;

use crate::factor_fp::{FpCoefficient, seed_from};
use crate::in_ctx::PolyInCtx;
use crate::ring::{NonInvertible, TryField};

/// 𝔽_p as a **certified** ring: a ℤ/p ring handle whose modulus passed
/// [`is_probable_prime`] when the ring was built, and from which every
/// [`FpPoly`] descends.
///
/// Generic over the dashu-int backend exactly like [`PolyInCtx`]: the
/// [`Reduced`] (Barrett) and [`Montgomery`] rings are certified by the same code, and the
/// [`FpBarrettRing`]/[`FpMontyRing`] aliases name them.
///
/// # Examples
///
/// ```
/// use dashu_int::{UBig, fast_div::ConstDivisor, monty::MontgomeryRepr};
/// use dashu_poly::fp::{FpBarrettRing, FpMontyRing};
///
/// // A Mersenne prime on the Montgomery backend.
/// let p = UBig::from(2u8).pow(607) - UBig::ONE;
/// let monty = MontgomeryRepr::new(p.clone());
/// let fp = FpMontyRing::new(&monty).expect("2^607 − 1 is prime");
/// assert_eq!(fp.modulus(), p);
/// // 2^11 − 1 = 23 · 89 is not a prime.
/// let m11 = ConstDivisor::new(UBig::from(2u8).pow(11) - UBig::ONE);
/// assert!(FpBarrettRing::new(&m11).is_none());
/// ```
#[derive(Clone)]
pub struct FpRing<C: FpCoefficient> {
    ctx: C::Ctx,
}

/// 𝔽_p on the Barrett backend ([`Reduced`] over a `ConstDivisor`).
pub type FpBarrettRing<'a> = FpRing<Reduced<'a>>;
/// 𝔽_p on the Montgomery backend ([`Montgomery`] over a `MontgomeryRepr`).
pub type FpMontyRing<'a> = FpRing<Montgomery<'a>>;

impl<C: FpCoefficient> fmt::Debug for FpRing<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FpRing")
            .field("modulus", &self.modulus())
            .finish()
    }
}

impl<C: FpCoefficient> FpRing<C> {
    /// The certified ring over `ctx` — `None` when the modulus does not pass
    /// [`is_probable_prime`]. The primality test runs here and only here: every polynomial
    /// built from the returned ring inherits the certificate for free.
    pub fn new(ctx: C::Ctx) -> Option<Self> {
        is_probable_prime(&C::modulus(&ctx)).then(|| Self { ctx: ctx.clone() })
    }

    /// The characteristic — the prime the ring was certified on.
    pub fn modulus(&self) -> UBig {
        C::modulus(&self.ctx)
    }

    /// The underlying ring handle, for the dashu-int operations this surface does not
    /// carry (a `SqrtPlan`, a Lucas ladder).
    pub fn ctx(&self) -> &C::Ctx {
        &self.ctx
    }

    /// The element of 𝔽_p congruent to the integer `x`.
    pub fn elem(&self, x: UBig) -> C {
        C::from_ubig(x, &self.ctx)
    }

    /// The zero polynomial.
    pub fn zero(&self) -> FpPoly<C> {
        FpPoly {
            inner: PolyInCtx::zero(self.ctx.clone()),
        }
    }

    /// The constant polynomial 1.
    pub fn one(&self) -> FpPoly<C> {
        FpPoly {
            inner: PolyInCtx::one(self.ctx.clone()),
        }
    }

    /// The constant polynomial `c` (an element of this ring).
    pub fn constant(&self, c: C) -> FpPoly<C> {
        FpPoly {
            inner: PolyInCtx::constant(self.ctx.clone(), c),
        }
    }

    /// The monomial `x^exp`.
    pub fn monomial(&self, exp: usize) -> FpPoly<C> {
        FpPoly {
            inner: PolyInCtx::monomial(self.ctx.clone(), exp),
        }
    }

    /// The polynomial with the given ascending coefficients (elements of this ring),
    /// trailing zeros stripped.
    pub fn poly(&self, coeffs: Vec<C>) -> FpPoly<C> {
        FpPoly {
            inner: PolyInCtx::from_vec(self.ctx.clone(), coeffs),
        }
    }

    /// Wraps a [`PolyInCtx`] over a ring of **this ring's modulus** — the bridge for
    /// polynomials that were constructed before the certificate existed. The coefficients
    /// are taken over into this ring's instance, so the result is this ring's polynomial
    /// in every sense: no other ring handle travels through an `FpPoly`, its `ring()` is
    /// this ring, and the certificate — a property of the modulus — carries over.
    ///
    /// # Panics
    ///
    /// If `poly`'s modulus is not this ring's. A polynomial of another modulus is not
    /// this ring's polynomial; wrapping it anyway would have put an uncertified modulus
    /// behind an `FpPoly`, and every infallible method after that would have been a
    /// promise made about a modulus nobody checked.
    pub fn adopt(&self, poly: PolyInCtx<C>) -> FpPoly<C> {
        let foreign = C::modulus(poly.ctx());
        if foreign != self.modulus() {
            panic!(
                "FpRing::adopt: the polynomial lives modulo {foreign}, this ring modulo {}",
                self.modulus()
            );
        }
        let coeffs: Vec<C> = poly
            .iter()
            .map(|c| C::from_ubig(c.residue_ubig(), &self.ctx))
            .collect();
        FpPoly {
            inner: PolyInCtx::from_vec(self.ctx.clone(), coeffs),
        }
    }
}

/// A polynomial over a [certified prime field](FpRing): a
/// [`PolyInCtx`] that can only have been built from an [`FpRing`], which
/// is what makes its division, gcd and factorization infallible — over 𝔽_p every nonzero
/// element is a unit, so the `Result`s of the ℤ/n surface have nothing left to report.
///
/// There is deliberately no `Deref` to `PolyInCtx`: the `Result`-shaped methods would come
/// along with it and the two surfaces would mix on one value. [`inner`](Self::inner) and
/// [`into_inner`](Self::into_inner) are the explicit ways back out.
///
/// The surface is not a mirror of all of `PolyInCtx`: it repeats the accessors, the
/// arithmetic (so that a result is again an `FpPoly`), and every method whose ℤ/n form is
/// `Result`-shaped; whatever else `PolyInCtx` has is reached through [`inner`](Self::inner)
/// unchanged.
///
/// The zero polynomial keeps the crate's conventions: it is not irreducible, it has
/// neither a factorization nor roots ([`factor`](Self::factor) and its kin panic), and
/// division *by* it panics like everywhere else.
///
/// Equality is [`PolyInCtx`]'s: the coefficient lists'. Two of different lengths are
/// unequal; two of one length are compared element by element, with dashu-int's
/// comparison — which panics on two ring instances, ring identity being equality for it.
/// The zero polynomial has an empty list, and so equals every zero polynomial, whatever
/// the ring.
#[derive(Clone, PartialEq, Eq)]
pub struct FpPoly<C: FpCoefficient> {
    inner: PolyInCtx<C>,
}

/// A polynomial over a certified 𝔽_p on the Barrett backend.
pub type FpBarrettPoly<'a> = FpPoly<Reduced<'a>>;
/// A polynomial over a certified 𝔽_p on the Montgomery backend.
pub type FpMontyPoly<'a> = FpPoly<Montgomery<'a>>;

impl<C: FpCoefficient + fmt::Debug> fmt::Debug for FpPoly<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FpPoly").field("poly", &self.inner).finish()
    }
}

/// Unwraps a `TryField`-shaped result over the certified field: a non-unit cannot occur
/// over 𝔽_p. The `expect` is unreachable unless the modulus passed `is_probable_prime`
/// without being prime — and it is then only the first thing that can go wrong: where the
/// kernels meet a unit they simply compute on, over a ring that is not a field.
fn certified<T>(r: Result<T, NonInvertible>) -> T {
    r.expect("certified prime modulus: every nonzero element is a unit")
}

impl<C: FpCoefficient> FpPoly<C> {
    /// The certified ring this polynomial's coefficients live in — a handle to build
    /// siblings from, at no cost (the certificate is the ring's, not the polynomial's).
    pub fn ring(&self) -> FpRing<C> {
        FpRing {
            ctx: self.inner.ctx.clone(),
        }
    }

    /// The polynomial as the uncertified [`PolyInCtx`] — leaving the certified surface.
    pub fn into_inner(self) -> PolyInCtx<C> {
        self.inner
    }

    /// The uncertified view, borrowed — for the [`PolyInCtx`] methods
    /// this surface does not repeat. Its `Result`-shaped division and gcd are still
    /// infallible here (the modulus is certified); only the spelling is the ℤ/n one.
    pub fn inner(&self) -> &PolyInCtx<C> {
        &self.inner
    }

    /// The number of stored coefficients — `degree() + 1`, or `0` for the zero polynomial.
    #[inline]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Whether no coefficient is stored — the zero polynomial, structurally.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Whether this is the zero polynomial (no coefficient stored).
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    /// The degree, or `None` for the zero polynomial.
    #[inline]
    pub fn degree(&self) -> Option<usize> {
        self.inner.degree()
    }

    /// The stored coefficients in ascending order (`coeffs[i]` multiplies `x^i`).
    pub fn coeffs(&self) -> &[C] {
        self.inner.coeffs()
    }

    /// The coefficient of `x^i`, or `None` beyond the degree.
    #[inline]
    pub fn coeff(&self, i: usize) -> Option<&C> {
        self.inner.coeff(i)
    }

    /// The leading coefficient, or `None` for the zero polynomial.
    #[inline]
    pub fn lc(&self) -> Option<&C> {
        self.inner.lc()
    }

    /// The constant term, or `None` for the zero polynomial.
    #[inline]
    pub fn const_term(&self) -> Option<&C> {
        self.inner.const_term()
    }

    /// Iterates the stored coefficients in ascending order.
    pub fn iter(&self) -> std::slice::Iter<'_, C> {
        self.inner.iter()
    }

    /// The sum `self + other` (same ring).
    pub fn add(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.add(&other.inner),
        }
    }

    /// The difference `self − other`.
    pub fn sub(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.sub(&other.inner),
        }
    }

    /// The additive inverse `−self`.
    pub fn neg(&self) -> Self {
        Self {
            inner: self.inner.neg(),
        }
    }

    /// The product `self · other`.
    pub fn mul(&self, other: &Self) -> Self {
        Self {
            inner: self.inner.mul(&other.inner),
        }
    }

    /// The square `self²`.
    pub fn sqr(&self) -> Self {
        Self {
            inner: self.inner.sqr(),
        }
    }

    /// The scalar multiple `c · self` (`c` an element of the same ring).
    pub fn mul_scalar(&self, c: &C) -> Self {
        Self {
            inner: self.inner.mul_scalar(c),
        }
    }

    /// The sum `self + c` with a constant of the same ring.
    pub fn add_scalar(&self, c: &C) -> Self {
        Self {
            inner: self.inner.add_scalar(c),
        }
    }

    /// `self += other`.
    pub fn add_assign(&mut self, other: &Self) {
        self.inner.add_assign(&other.inner);
    }

    /// `self -= other`.
    pub fn sub_assign(&mut self, other: &Self) {
        self.inner.sub_assign(&other.inner);
    }

    /// `self *= other`.
    pub fn mul_assign(&mut self, other: &Self) {
        self.inner.mul_assign(&other.inner);
    }

    /// `self += c` (a constant), in place.
    pub fn add_scalar_assign(&mut self, c: &C) {
        self.inner.add_scalar_assign(c);
    }

    /// `self^exp` by square-and-multiply; `pow(0)` is the constant 1.
    pub fn pow(&self, exp: usize) -> Self {
        Self {
            inner: self.inner.pow(exp),
        }
    }

    /// The formal derivative `d(self)/dx`: the zero polynomial for the zero polynomial and
    /// for a constant.
    pub fn derivative(&self) -> Self {
        Self {
            inner: self.inner.derivative(),
        }
    }

    /// `self` evaluated at `x`: `Σ cᵢ·xⁱ` by Horner's rule.
    pub fn eval(&self, x: &C) -> C {
        self.inner.eval(x)
    }

    /// The monic associate — `self` scaled by the inverse of its leading coefficient
    /// (infallible: that coefficient is a unit over 𝔽_p). The zero polynomial maps to
    /// zero.
    pub fn monic(&self) -> Self {
        Self {
            inner: certified(self.inner.monic()),
        }
    }

    /// The Euclidean division `(q, r)` with `self == q·other + r` and
    /// `deg r < deg other`. Panics when `other` is the zero polynomial, like every
    /// division surface of this crate.
    pub fn div_rem(&self, other: &Self) -> (Self, Self) {
        let (q, r) = certified(self.inner.div_rem(&other.inner));
        (Self { inner: q }, Self { inner: r })
    }

    /// The quotient `self / other` (the remainder discarded).
    ///
    /// # Panics
    ///
    /// If `other` is the zero polynomial — as for [`div_rem`](Self::div_rem).
    pub fn div(&self, other: &Self) -> Self {
        self.div_rem(other).0
    }

    /// The remainder `self % other`.
    ///
    /// # Panics
    ///
    /// If `other` is the zero polynomial — as for [`div_rem`](Self::div_rem).
    pub fn rem(&self, other: &Self) -> Self {
        self.div_rem(other).1
    }

    /// The exact quotient when `other` divides `self` evenly, else `None`.
    ///
    /// # Panics
    ///
    /// If `other` is the zero polynomial — as for [`div_rem`](Self::div_rem).
    pub fn div_exact(&self, other: &Self) -> Option<Self> {
        let (q, r) = self.div_rem(other);
        r.is_zero().then_some(q)
    }

    /// Whether `other = self·h` for some polynomial `h` — i.e. **`self` divides `other`**.
    pub fn divides(&self, other: &Self) -> bool {
        !self.is_zero() && other.rem(self).is_zero()
    }

    /// The polynomial with every coefficient divided by the scalar `c`.
    ///
    /// # Panics
    ///
    /// If `c` is the zero element of the ring — division by a zero scalar, as everywhere
    /// in a field.
    pub fn div_scalar(&self, c: &C) -> Self {
        let inv = TryField::inv_in(c, self.inner.ctx())
            .expect("division of a polynomial by the zero scalar");
        self.mul_scalar(&inv)
    }

    /// The gcd with `other`, monic (`gcd(0, 0) == 0`) — Euclid with monic steps, the
    /// canonical form over 𝔽_p.
    pub fn gcd(&self, other: &Self) -> Self {
        Self {
            inner: certified(self.inner.gcd_mod(&other.inner)),
        }
    }

    /// The extended gcd `(g, u, v)` with `u·self + v·other == g`, `g` monic (the zero
    /// triple when both inputs are zero). Over 𝔽_p coprime inputs give `(1, u, v)` — a
    /// Bézout relation, the input a Hensel lift starts from.
    pub fn xgcd(&self, other: &Self) -> (Self, Self, Self) {
        let (g, u, v) = certified(self.inner.xgcd_mod(&other.inner));
        (Self { inner: g }, Self { inner: u }, Self { inner: v })
    }

    /// The inverse of `self` modulo `modulus`: the `u` with `u·self ≡ 1 (mod modulus)`,
    /// or `None` when the two are not coprime — which over 𝔽_p means a shared factor.
    /// A `modulus` that is a nonzero constant is a unit: everything is invertible modulo
    /// it, the zero polynomial included (the quotient ring is the zero ring, where `1 = 0`),
    /// and the inverse is `0`; a zero `self` has an inverse modulo no other modulus.
    pub fn inverse(&self, modulus: &Self) -> Option<Self> {
        certified(self.inner.inverse(&modulus.inner)).map(|inner| Self { inner })
    }

    /// `self^exp mod modulus` by binary powering (`powmod(·, 0, ·)` is the constant 1).
    /// Panics when `modulus` is the zero polynomial.
    pub fn powmod(&self, exp: &UBig, modulus: &Self) -> Self {
        Self {
            inner: certified(self.inner.powmod(exp, &modulus.inner)),
        }
    }

    /// Rabin's irreducibility test: true iff `self` does not factor over 𝔽_p. Constants
    /// and the zero polynomial are not irreducible; every degree-1 polynomial is.
    pub fn is_irreducible(&self) -> bool {
        certified(self.inner.is_irreducible())
    }

    /// Factorization over 𝔽_p: the irreducible monic factors with multiplicities, sorted
    /// by degree. Deterministic — the Cantor–Zassenhaus stream is seeded from the
    /// coefficients (the `rand` feature's `factor_with` takes entropy instead).
    ///
    /// # Panics
    ///
    /// If `self` is the zero polynomial. A constant input has no factors.
    pub fn factor(&self) -> Vec<(Self, usize)> {
        certified(self.inner.factor_fp())
            .into_iter()
            .map(|(inner, e)| (Self { inner }, e))
            .collect()
    }

    /// The squarefree splitting with multiplicities — the first stage of
    /// [`factor`](Self::factor), public because squarefree-part computations want it
    /// directly.
    ///
    /// # Panics
    ///
    /// If `self` is the zero polynomial.
    pub fn squarefree(&self) -> Vec<(Self, usize)> {
        certified(self.inner.squarefree_fp())
            .into_iter()
            .map(|(inner, e)| (Self { inner }, e))
            .collect()
    }

    /// The roots of `self` in 𝔽_p, each distinct root once, sorted by residue — an empty
    /// list when there are none. For a polynomial known to be a product of linear factors,
    /// [`roots_split`](Self::roots_split) reaches the same list by a shorter road.
    ///
    /// # Panics
    ///
    /// If `self` is the zero polynomial.
    pub fn roots(&self) -> Vec<C> {
        certified(self.inner.roots_fp())
    }

    /// Every root of `self` in 𝔽_p under the **splits-completely contract**: `Some(roots)`
    /// — each distinct root once, sorted by residue — exactly when `self` is a product of
    /// linear factors over 𝔽_p, and `None` when it is not.
    ///
    /// This is the entry for a caller who *knows* the polynomial splits — a product
    /// `∏(x − rᵢ)` built on purpose, or one whose roots are being searched for — and wants
    /// the roots without paying for the factorization pipeline [`roots`](Self::roots) runs
    /// (`gcd(f, x^p − x)`, then equal-degree splitting):
    ///
    /// - degree 2: the square root of the discriminant;
    /// - degree 3: Cardano on `t³ + P·t + Q` — a square root and a cube root in 𝔽_p when
    ///   `p ≡ 1 (mod 3)`, in the quadratic extension
    ///   ([`Fp2Barrett`](crate::fp_ext::Fp2Barrett) / [`Fp2Monty`](crate::fp_ext::Fp2Monty))
    ///   when `p ≡ 2 (mod 3)`, where the radicals of a splitting cubic live;
    /// - degree 4: Ferrari — one root of the resolvent cubic, then two quadratics;
    /// - degree ≥ 5: random splitting, Cantor–Zassenhaus at degree 1 with the pipeline's
    ///   Frobenius and distinct-degree stages left out — the stages a polynomial known to
    ///   split does not need.
    ///
    /// Degrees 2–4 cost a bounded number of roots and powers whatever the size of `p`, and
    /// the saving over [`roots`](Self::roots) grows with it.
    ///
    /// # The contract picks the path, never the answer
    ///
    /// A wrong contract costs time, not truth. Every candidate root is verified against
    /// the polynomial — evaluated, and divided out of it down to the constant 1 — and when
    /// the fast route stops short (the square root of a non-residue, a cube root that does
    /// not exist, a factor that used up its sixteen random draws), the exact engine behind
    /// [`roots`](Self::roots) runs and its answer is returned. So `roots_split` is a
    /// function of the polynomial alone: `Some(roots)` exactly when `self` factors into
    /// linear factors over 𝔽_p — `roots` is then the list [`roots`](Self::roots) returns —
    /// and `None` otherwise, including for a polynomial with some roots and a factor of
    /// degree ≥ 2. Repeated roots are listed once each. A constant or linear polynomial
    /// splits (to the empty list and to its one root); over 𝔽₂ and 𝔽₃, where the formulas'
    /// divisors vanish, the exact engine answers directly.
    ///
    /// The square roots are dashu-int's own, the cube roots [`nth_root`](crate::fp_ext::nth_root)'s.
    /// The random draws derive from the coefficients, so the answer is deterministic; the
    /// `rand` feature's `roots_split_with` takes entropy instead.
    ///
    /// # Panics
    ///
    /// If `self` is the zero polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// # use dashu_int::{UBig, fast_div::ConstDivisor};
    /// # use dashu_poly::fp::FpBarrettRing;
    /// let ring = ConstDivisor::new(UBig::from(1_000_000_007u32));
    /// let fp = FpBarrettRing::new(&ring).unwrap();
    /// let p = 1_000_000_007u32;
    /// let linear = |a: u32| fp.poly(vec![ring.reduce(p - a), ring.reduce(1)]);
    /// // ∏(x − a) for a = 1, 2, 3: three roots, by residue.
    /// let f = linear(1).mul(&linear(2)).mul(&linear(3));
    /// assert_eq!(f.roots_split().unwrap().iter().map(|r| r.residue()).collect::<Vec<_>>(),
    ///            [UBig::from(1u8), UBig::from(2u8), UBig::from(3u8)]);
    /// // A violated contract: p ≡ 3 (mod 4), so x² + 1 has no root and (x − 5)(x² + 1)
    /// // does not split — `None`, though its one root is still found by `root_split`.
    /// let g = linear(5).mul(&fp.poly(vec![ring.reduce(1), ring.reduce(0), ring.reduce(1)]));
    /// assert!(g.roots_split().is_none());
    /// assert_eq!(g.roots().iter().map(|r| r.residue()).collect::<Vec<_>>(), [UBig::from(5u8)]);
    /// assert_eq!(g.root_split().unwrap().residue(), UBig::from(5u8));
    /// // A constant has no roots and splits for having none.
    /// assert_eq!(fp.constant(ring.reduce(1)).roots_split(), Some(Vec::new()));
    /// ```
    pub fn roots_split(&self) -> Option<Vec<C>> {
        certified(self.inner.roots_split_seeded(seed_from(&self.inner)))
    }

    /// One root of `self` in 𝔽_p under the **splits-completely contract**: `Some(r)` with
    /// `self(r) = 0` exactly when `self` has a root in 𝔽_p, `None` when it has none. Which
    /// root comes back is not specified.
    ///
    /// The single-root road of [`roots_split`](Self::roots_split): the same formulas
    /// stopped after the first root — one cube instead of three for the cubic, the first
    /// quadratic for the quartic — and in degree ≥ 5 only the smaller half of every random
    /// split is descended: about two powering steps at any degree, against the full
    /// recursive split that finding every root costs.
    ///
    /// The contract decides the path here too, never the answer: a candidate is verified by
    /// evaluation before it is returned, and when the fast route stops short the exact
    /// engine behind [`roots`](Self::roots) supplies the root (its least one, by residue).
    /// `root_split` returning `None` therefore means the polynomial has no root in 𝔽_p,
    /// whatever the caller promised.
    ///
    /// # Panics
    ///
    /// If `self` is the zero polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// # use dashu_int::{UBig, fast_div::ConstDivisor};
    /// # use dashu_poly::fp::FpBarrettRing;
    /// let ring = ConstDivisor::new(UBig::from(1_000_000_007u32));
    /// let fp = FpBarrettRing::new(&ring).unwrap();
    /// let f = fp.poly(vec![ring.reduce(6), ring.reduce(11), ring.reduce(999_999_995), ring.reduce(1)]);
    /// let r = f.root_split().unwrap();
    /// assert!(f.eval(&r).is_zero());
    /// // x² + 1 has no root over 𝔽_p (p ≡ 3 mod 4), and a constant none either.
    /// let g = fp.poly(vec![ring.reduce(1), ring.reduce(0), ring.reduce(1)]);
    /// assert!(g.root_split().is_none());
    /// assert!(fp.constant(ring.reduce(1)).root_split().is_none());
    /// ```
    pub fn root_split(&self) -> Option<C> {
        certified(self.inner.root_split_seeded(seed_from(&self.inner)))
    }
}

/// The entropy-taking variants, gated like the [`PolyInCtx`] ones: the
/// Cantor–Zassenhaus stream is seeded from the caller's RNG instead of the pinned
/// coefficient derivation.
#[cfg(feature = "rand")]
mod rand_variants {
    use super::{FpPoly, certified};
    use crate::factor_fp::{FpCoefficient, roots_of_linear_part};

    impl<C: FpCoefficient> FpPoly<C> {
        /// The entropy-taking [`factor`](FpPoly::factor). The zero polynomial panics.
        pub fn factor_with(&self, rng: &mut impl rand::Rng) -> Vec<(Self, usize)> {
            certified(self.inner.factor_fp_seeded(rng.next_u64()))
                .into_iter()
                .map(|(inner, e)| (Self { inner }, e))
                .collect()
        }

        /// The entropy-taking [`roots`](FpPoly::roots). The zero polynomial panics.
        pub fn roots_with(&self, rng: &mut impl rand::Rng) -> Vec<C> {
            let p = C::modulus(self.inner.ctx());
            let g = certified(self.inner.linear_part(&p));
            certified(roots_of_linear_part(&g, &p, rng.next_u64()))
        }

        /// The entropy-taking [`roots_split`](FpPoly::roots_split): the random splitting's
        /// draws come from the caller's RNG instead of the coefficient derivation. The zero
        /// polynomial panics.
        pub fn roots_split_with(&self, rng: &mut impl rand::Rng) -> Option<Vec<C>> {
            certified(self.inner.roots_split_seeded(rng.next_u64()))
        }

        /// The entropy-taking [`root_split`](FpPoly::root_split). The zero polynomial
        /// panics.
        pub fn root_split_with(&self, rng: &mut impl rand::Rng) -> Option<C> {
            certified(self.inner.root_split_seeded(rng.next_u64()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::fast_div::ConstDivisor;
    use dashu_int::monty::MontgomeryRepr;

    use crate::in_ctx::PolyInCtx;

    /// A deterministic word stream (the crate's test discipline — no `rand`).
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

    /// The residues of a Barrett-backend polynomial, as `i64`s (small moduli only).
    fn small(f: &FpBarrettPoly<'_>) -> Vec<i64> {
        f.iter()
            .map(|c| c.residue().to_string().parse().unwrap())
            .collect()
    }

    /// A random polynomial of degree at most `deg` over the certified ring (the leading
    /// draw may reduce to zero, which only lowers the degree).
    fn random_poly<C: FpCoefficient>(fp: &FpRing<C>, deg: usize, rng: &mut Lcg) -> FpPoly<C> {
        let coeffs = (0..=deg)
            .map(|_| C::from_word(rng.next(), fp.ctx()))
            .collect();
        fp.poly(coeffs)
    }

    #[test]
    fn certifies_primes_and_rejects_composites() {
        let ring_of = |m: u64| ConstDivisor::new(UBig::from(m));
        // Primes, through the three ConstDivisor size classes: Single (≤ 2⁶⁴), Double,
        // Large (> 2¹²⁸) — the Mersenne primes 2¹²⁷ − 1 and 2⁵²¹ − 1 need no search.
        for m in [2u64, 3, 5, 7, 97, 2305843009213693951] {
            assert!(FpBarrettRing::new(&ring_of(m)).is_some(), "{m} is prime");
        }
        let m127 = UBig::from(2u8).pow(127) - UBig::ONE;
        let m521 = UBig::from(2u8).pow(521) - UBig::ONE;
        assert!(FpBarrettRing::new(&ConstDivisor::new(m127.clone())).is_some());
        assert!(FpBarrettRing::new(&ConstDivisor::new(m521.clone())).is_some());

        // Composites: 1, a square, a Carmichael number (561), a semiprime, the smallest
        // strong pseudoprime to the bases 2, 3, 5 and 7 (3215031751), and Mersenne
        // numbers that are not prime (2¹¹ − 1 = 23 · 89, 2²³ − 1 = 47 · 178481).
        for m in [1u64, 4, 15, 561, 10403, 8388607, 3215031751] {
            assert!(
                FpBarrettRing::new(&ring_of(m)).is_none(),
                "{m} is composite"
            );
        }
        let m11 = UBig::from(2u8).pow(11) - UBig::ONE;
        assert!(FpBarrettRing::new(&ConstDivisor::new(m11)).is_none());
        // 2¹²⁷ + 1 is divisible by 3: a composite that is odd, so the Montgomery backend
        // below takes it as a modulus too (it refuses even ones before any of this).
        let odd_composite = m127.clone() + UBig::from(2u8);
        assert!(FpBarrettRing::new(&ConstDivisor::new(odd_composite.clone())).is_none());

        // The Montgomery backend certifies through the same code (odd moduli only).
        for m in [3u64, 5, 2305843009213693951] {
            assert!(FpMontyRing::new(&MontgomeryRepr::new(UBig::from(m))).is_some());
        }
        for m in [9u64, 561, 3215031751] {
            assert!(FpMontyRing::new(&MontgomeryRepr::new(UBig::from(m))).is_none());
        }
        assert!(FpMontyRing::new(&MontgomeryRepr::new(m521)).is_some());
        assert!(FpMontyRing::new(&MontgomeryRepr::new(odd_composite)).is_none());
    }

    #[test]
    fn construction_and_ring_identity() {
        // `foreign`, `other` and `eleven` are declared before `ring`: adopt's argument and
        // the comparisons below make the element type's lifetime cover all four rings, and
        // the types only check that.
        let foreign = ConstDivisor::new(UBig::from(15u8));
        let other = ConstDivisor::new(UBig::from(7u8));
        let eleven = ConstDivisor::new(UBig::from(11u8));
        let ring = ConstDivisor::new(UBig::from(7u8));
        let fp = FpBarrettRing::new(&ring).unwrap();
        assert_eq!(fp.modulus(), UBig::from(7u8));
        assert_eq!(fp.ctx(), &&ring);
        assert_eq!(fp.elem(UBig::from(30u8)).residue(), UBig::from(2u8));
        assert!(format!("{fp:?}").starts_with("FpRing { modulus: 7"));

        // The polynomial constructors, and the certificate travelling with them.
        assert!(fp.zero().is_zero());
        assert_eq!(small(&fp.one()), vec![1]);
        assert_eq!(small(&fp.constant(ring.reduce(3))), vec![3]);
        assert_eq!(fp.monomial(3).degree(), Some(3));
        assert_eq!(small(&fp.monomial(3)), vec![0, 0, 0, 1]);
        let f = fp.poly(vec![ring.reduce(5), ring.reduce(0), ring.reduce(1)]);
        assert_eq!(f.degree(), Some(2));
        assert_eq!(small(&f), vec![5, 0, 1]);
        assert_eq!(f.ring().ctx(), &&ring);
        assert!(format!("{f:?}").starts_with("FpPoly {"));

        // Accessors.
        assert_eq!(f.len(), 3);
        assert_eq!(f.lc().map(|c| c.residue()), Some(UBig::ONE));
        assert_eq!(f.const_term().map(|c| c.residue()), Some(UBig::from(5u8)));
        assert_eq!(f.coeff(1).map(|c| c.residue()), Some(UBig::from(0u8)));
        assert_eq!(f.coeff(2).map(|c| c.residue()), Some(UBig::ONE));
        assert_eq!(f.coeff(3), None);
        assert_eq!(f.coeffs().len(), 3);
        assert_eq!(f.iter().count(), 3);

        // adopt: a polynomial of this ring joins as it is; one of another ring *instance*
        // of the same modulus is taken over into this instance — it mixes freely with this
        // ring's polynomials afterwards, and its `ring()` is this ring; one of another
        // modulus is refused: wrapping it would have put an uncertified modulus behind an
        // `FpPoly`.
        let g = PolyInCtx::from_vec(&ring, vec![ring.reduce(1), ring.reduce(1)]);
        assert_eq!(fp.adopt(g).ring().ctx(), &&ring);
        let stranger = PolyInCtx::from_vec(&other, vec![other.reduce(5), other.reduce(1)]);
        let adopted = fp.adopt(stranger);
        assert!(std::ptr::eq(*adopted.inner().ctx(), &ring));
        assert_eq!(adopted, fp.poly(vec![ring.reduce(5), ring.reduce(1)]));
        assert_eq!(
            adopted.add(&f),
            f.add(&fp.poly(vec![ring.reduce(5), ring.reduce(1)]))
        );
        assert_eq!(adopted.ring().modulus(), UBig::from(7u8));
        let stranger = PolyInCtx::from_vec(&foreign, vec![foreign.reduce(1), foreign.reduce(1)]);
        assert!(std::panic::catch_unwind(|| fp.adopt(stranger)).is_err());

        // Equality is PolyInCtx's: the zero polynomial is every ring's zero (an empty
        // coefficient list compares no elements, so even another modulus' zero is equal),
        // while two nonzero polynomials of the same length over two ring instances are not
        // comparable — the elements' comparison, dashu-int's, panics on two rings (a
        // length mismatch answers false before any element is looked at).
        let fp_other = FpBarrettRing::new(&other).unwrap();
        assert_eq!(fp.zero(), fp_other.zero());
        assert_eq!(fp.zero(), FpBarrettRing::new(&eleven).unwrap().zero());
        assert_ne!(f, fp_other.poly(vec![other.reduce(5), other.reduce(1)]));
        let g = fp_other.poly(vec![other.reduce(5), other.reduce(0), other.reduce(1)]);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f == g)).is_err());

        // The ways back out.
        assert_eq!(*f.inner().ctx(), *fp.ctx());
        assert_eq!(*f.clone().into_inner().ctx(), *fp.ctx());
    }

    #[test]
    fn infallible_surface_agrees_with_the_result_shaped_one() {
        // Every infallible method is its PolyInCtx twin with the impossible error removed:
        // the two must agree value for value, on every size class of the Barrett backend.
        let moduli = [
            UBig::from(7u8),
            UBig::from(2305843009213693951u64),   // Single
            UBig::from(2u8).pow(127) - UBig::ONE, // Double
            UBig::from(2u8).pow(521) - UBig::ONE, // Large
        ];
        let mut rng = Lcg(0xCE12_7A11);
        for m in &moduli {
            let ring = ConstDivisor::new(m.clone());
            let fp = FpBarrettRing::new(&ring).unwrap();
            let modulus = fp.poly((0..3).map(|_| ring.reduce(1)).collect());
            for deg_a in 0..5usize {
                for deg_b in 0..5usize {
                    let a = random_poly(&fp, deg_a, &mut rng);
                    let b = random_poly(&fp, deg_b, &mut rng);
                    let (ia, ib) = (a.inner(), b.inner());

                    let expected = ia.div_rem(ib).unwrap();
                    let (q, r) = a.div_rem(&b);
                    assert_eq!((q.inner(), r.inner()), (&expected.0, &expected.1));
                    assert_eq!(a.div(&b).inner(), &expected.0);
                    assert_eq!(a.rem(&b).inner(), &expected.1);
                    assert_eq!(a.div_exact(&b).map(|x| x.into_inner()), {
                        let (eq, er) = expected;
                        er.is_zero().then_some(eq)
                    });
                    assert_eq!(a.gcd(&b).inner(), &ia.gcd_mod(ib).unwrap());
                    let (g, u, v) = a.xgcd(&b);
                    let (eg, eu, ev) = ia.xgcd_mod(ib).unwrap();
                    assert_eq!((g.inner(), u.inner(), v.inner()), (&eg, &eu, &ev));
                    assert_eq!(a.monic().inner(), &ia.monic().unwrap());
                    assert_eq!(a.sqr().inner(), &ia.sqr());
                    let (mut sum, mut diff, mut prod) = (a.clone(), a.clone(), a.clone());
                    sum.add_assign(&b);
                    diff.sub_assign(&b);
                    prod.mul_assign(&b);
                    assert_eq!(sum.inner(), &ia.add(ib));
                    assert_eq!(diff.inner(), &ia.sub(ib));
                    assert_eq!(prod.inner(), &ia.mul(ib));
                    let scalar = ring.reduce(3);
                    assert_eq!(a.add_scalar(&scalar).inner(), &ia.add_scalar(&scalar));
                    let mut shifted = a.clone();
                    shifted.add_scalar_assign(&scalar);
                    assert_eq!(shifted.inner(), &ia.add_scalar(&scalar));
                    assert_eq!(
                        a.inverse(&b).map(FpPoly::into_inner),
                        ia.inverse(ib).unwrap()
                    );
                    assert_eq!(
                        a.powmod(&UBig::from(17u8), &modulus).inner(),
                        &ia.powmod(&UBig::from(17u8), modulus.inner()).unwrap()
                    );
                    assert_eq!(a.is_irreducible(), ia.is_irreducible().unwrap());

                    if a.is_zero() {
                        // The zero polynomial has no factorization: both surfaces panic.
                        continue;
                    }
                    let factors = a.factor();
                    let expected = ia.factor_fp().unwrap();
                    assert_eq!(factors.len(), expected.len());
                    for ((f, e), (g, ie)) in factors.iter().zip(&expected) {
                        assert_eq!((f.inner(), *e), (g, *ie));
                    }
                    assert_eq!(a.roots(), ia.roots_fp().unwrap());
                    let sq = a.squarefree();
                    let expected = ia.squarefree_fp().unwrap();
                    assert_eq!(sq.len(), expected.len());
                    for ((f, e), (g, ie)) in sq.iter().zip(&expected) {
                        assert_eq!((f.inner(), *e), (g, *ie));
                    }
                }
            }
        }
    }

    #[test]
    fn identities_over_the_certified_field() {
        let ring = ConstDivisor::new(UBig::from(1_000_000_007u32));
        let fp = FpBarrettRing::new(&ring).unwrap();
        let mut rng = Lcg(0xFACE);
        for _ in 0..12 {
            let f = random_poly(&fp, 6, &mut rng);
            let g = random_poly(&fp, 3, &mut rng);

            // a == q·b + r with deg r < deg b; div_exact and divides mirror the remainder.
            let (q, r) = f.div_rem(&g);
            assert_eq!(q.mul(&g).add(&r), f);
            assert!(r.degree().is_none_or(|d| d < g.degree().unwrap()));
            assert_eq!(f.div_exact(&g), r.is_zero().then_some(q));
            assert_eq!(g.divides(&f), r.is_zero());
            assert!(g.divides(&f.clone().mul(&g)));

            // monic is idempotent and loses nothing but the leading unit.
            let fm = f.monic();
            assert_eq!(fm.monic(), fm);
            assert_eq!(fm.lc().map(|c| c.residue()), Some(UBig::ONE));

            // The gcd is monic and divides both; the Bézout identity holds.
            let (d, u, v) = f.xgcd(&g);
            assert_eq!(d, f.gcd(&g));
            assert_eq!(u.mul(&f).add(&v.mul(&g)), d);
            if !d.is_zero() {
                assert_eq!(d.lc().map(|c| c.residue()), Some(UBig::ONE));
                assert!(d.divides(&f) && d.divides(&g));
            }

            // The scalar division inverts the scalar multiplication.
            let c = ring.reduce((rng.next() % 1_000_000_006 + 1) as u32);
            assert_eq!(f.mul_scalar(&c).div_scalar(&c), f);

            // The arithmetic is PolyInCtx's — by value and in place.
            assert_eq!(f.add(&g).sub(&g), f);
            assert_eq!(f.sub(&f), fp.zero());
            assert_eq!(f.neg().neg(), f);
            assert_eq!(f.pow(0), fp.one());
            assert_eq!(f.pow(3), f.mul(&f).mul(&f));
            assert_eq!(f.sqr(), f.mul(&f));
            assert_eq!(f.add_scalar(&c), f.add(&fp.constant(c.clone())));
            let (mut sum, mut diff, mut prod) = (f.clone(), f.clone(), f.clone());
            sum.add_assign(&g);
            diff.sub_assign(&g);
            prod.mul_assign(&g);
            assert_eq!((sum, diff, prod), (f.add(&g), f.sub(&g), f.mul(&g)));
            let mut shifted = f.clone();
            shifted.add_scalar_assign(&c);
            assert_eq!(shifted, f.add(&fp.constant(c.clone())));
            assert_eq!(f.derivative().inner(), &f.inner().derivative());
            assert_eq!(fp.zero().derivative(), fp.zero());
            assert_eq!(fp.constant(ring.reduce(9)).derivative(), fp.zero());
            let x = ring.reduce(5);
            assert_eq!(f.eval(&x), f.inner().eval(&x));

            // powmod is a power, reduced.
            let modulus = fp.poly((0..3).map(|_| ring.reduce(1)).collect());
            assert_eq!(f.powmod(&UBig::from(3u8), &modulus), f.pow(3).rem(&modulus));
        }
    }

    #[test]
    fn zero_polynomial_and_zero_scalar_conventions() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        let fp = FpBarrettRing::new(&ring).unwrap();
        let z = fp.zero();
        let f = fp.poly(vec![ring.reduce(1), ring.reduce(2), ring.reduce(1)]);

        // Not irreducible, divides nothing, monic(zero) is zero.
        assert!(!z.is_irreducible());
        assert!(!z.divides(&f));
        assert!(f.divides(&z));
        assert!(z.monic().is_zero());

        // The crate's documented panics: division by zero, and no factorization, no
        // squarefree split and no roots of the zero polynomial.
        assert!(std::panic::catch_unwind(|| f.div_rem(&z)).is_err());
        assert!(std::panic::catch_unwind(|| z.factor()).is_err());
        assert!(std::panic::catch_unwind(|| z.squarefree()).is_err());
        assert!(std::panic::catch_unwind(|| z.roots()).is_err());
        assert!(std::panic::catch_unwind(|| z.roots_split()).is_err());
        assert!(std::panic::catch_unwind(|| z.root_split()).is_err());
        assert!(std::panic::catch_unwind(|| f.powmod(&UBig::from(2u8), &z)).is_err());
        assert!(std::panic::catch_unwind(|| f.div_scalar(&ring.reduce(0))).is_err());
        assert!(f.mul_scalar(&ring.reduce(0)).is_zero());

        // gcd with zero is the monic associate; the zero Bézout triple is all zero.
        assert_eq!(f.gcd(&z), f.clone().monic());
        assert!(z.gcd(&z).is_zero());
        let (g, u, v) = z.xgcd(&z);
        assert!(g.is_zero() && u.is_zero() && v.is_zero());
    }

    #[test]
    fn constants_and_linears() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        let fp = FpBarrettRing::new(&ring).unwrap();

        // A constant has no factors, no roots and no squarefree split.
        let c = fp.constant(ring.reduce(3));
        assert!(c.factor().is_empty());
        assert!(c.roots().is_empty());
        assert!(c.squarefree().is_empty());
        assert!(!c.is_irreducible());
        assert_eq!(small(&c.monic()), vec![1]);

        // 3x + 2 factors as its monic associate x + 3, with the root −2·3⁻¹ = −10 ≡ 4.
        let l = fp.poly(vec![ring.reduce(2), ring.reduce(3)]);
        let factors = l.factor();
        assert_eq!(factors.len(), 1);
        assert_eq!((small(&factors[0].0), factors[0].1), (vec![3, 1], 1));
        assert!(l.is_irreducible());
        assert_eq!(
            l.roots().iter().map(|r| r.residue()).collect::<Vec<_>>(),
            [UBig::from(4u8)]
        );
        assert_eq!(small(&l.div(&l)), vec![1]);
        assert!(l.rem(&l).is_zero());
        // Not coprime with itself; coprime with the irreducible x² + 1 (−1 is a
        // non-residue modulo 7), where the inverse multiplies back to 1.
        assert!(l.inverse(&l).is_none());
        let modulus = fp.monomial(2).add(&fp.one());
        let inv = l.inverse(&modulus).unwrap();
        assert_eq!(l.mul(&inv).rem(&modulus), fp.one());
        // The zero polynomial is its own inverse modulo a (unit) constant — the quotient
        // ring is the zero ring — and has none modulo anything of positive degree.
        assert_eq!(fp.zero().inverse(&c), Some(fp.zero()));
        assert_eq!(fp.zero().inverse(&l), None);
        assert_eq!(fp.zero().inverse(&fp.zero()), None);
        assert_eq!(l.inverse(&c), Some(fp.zero()));
    }

    #[test]
    fn montgomery_backend_and_characteristic_two() {
        // The Montgomery backend rides the same surface — adopt included: a polynomial of
        // another instance of the same modulus is taken over into the certified one
        // (`other` is declared first for the lifetime, as in the test above).
        let other = MontgomeryRepr::new(UBig::from(7u8));
        let monty = MontgomeryRepr::new(UBig::from(7u8));
        let fp = FpMontyRing::new(&monty).unwrap();
        let f = fp.poly(vec![monty.reduce(5), monty.reduce(0), monty.reduce(1)]);
        assert_eq!(
            f.roots().iter().map(|r| r.residue()).collect::<Vec<_>>(),
            [UBig::from(3u8), UBig::from(4u8)]
        );
        assert_eq!(f.factor().len(), 2);
        let g = fp.adopt(PolyInCtx::from_vec(
            &other,
            vec![other.reduce(6), other.reduce(1)],
        ));
        assert_eq!(g, fp.poly(vec![monty.reduce(6), monty.reduce(1)]));
        assert_eq!(g.mul(&f).inner(), &f.inner().mul(&g.inner()));

        // 𝔽₂ is a certified field too: x³ + x + 1 is irreducible, x³ + 1 = (x + 1)(x² + x + 1).
        let ring = ConstDivisor::new(UBig::from(2u8));
        let fp2 = FpBarrettRing::new(&ring).unwrap();
        let poly = |v: &[u8]| fp2.poly(v.iter().map(|&b| ring.reduce(b)).collect());
        assert!(poly(&[1, 1, 0, 1]).is_irreducible());
        let factors = poly(&[1, 0, 0, 1]).factor();
        assert_eq!(
            factors.iter().map(|(g, _)| g.degree()).collect::<Vec<_>>(),
            [Some(1), Some(2)]
        );
        assert_eq!(
            poly(&[1, 1])
                .roots()
                .iter()
                .map(|r| r.residue())
                .collect::<Vec<_>>(),
            [UBig::from(1u8)]
        );
    }

    /// An engine's answer as residues.
    fn residues<C: FpCoefficient>(roots: Option<Vec<C>>) -> Option<Vec<UBig>> {
        roots.map(|roots| roots.iter().map(|r| r.residue_ubig()).collect())
    }

    /// `∏(x − rᵢ)` for `degree` random roots over the certified ring.
    fn product_of_linears<C: FpCoefficient>(
        fp: &FpRing<C>,
        m: &UBig,
        degree: usize,
        rng: &mut Lcg,
    ) -> FpPoly<C> {
        let mut f = fp.one();
        for _ in 0..degree {
            let r = &UBig::from(rng.next()) % m;
            let minus_r = if r.is_zero() { UBig::ZERO } else { m - &r };
            f = f.mul(&fp.poly(vec![fp.elem(minus_r), fp.elem(UBig::ONE)]));
        }
        f
    }

    #[test]
    fn split_roots_are_roots_whenever_the_polynomial_splits() {
        // `roots_split` is `Some` exactly when the polynomial is a product of linear
        // factors — judged here by `factor()`, a third road — and then carries the list
        // `roots()` does; `root_split` is one of its members. Random polynomials, plus
        // the products the contract is written for, under a random leading unit.
        let mut rng = Lcg(0x5F1F);
        let moduli = [
            UBig::from(7u8),
            UBig::from(1_000_000_007u32),
            UBig::from(2305843009213693951u64),
            UBig::from(2u8).pow(127) - UBig::ONE,
        ];
        for m in &moduli {
            let ring = ConstDivisor::new(m.clone());
            let fp = FpBarrettRing::new(&ring).unwrap();
            let agree = |f: &FpBarrettPoly<'_>| {
                if f.is_zero() {
                    return; // its panics are the other test's
                }
                let splits = f.factor().iter().all(|(g, _)| g.degree() == Some(1));
                let roots = f.roots();
                assert_eq!(f.roots_split(), splits.then(|| roots.clone()));
                // The draws derive from the coefficients: a second call answers the same.
                assert_eq!(f.roots_split(), f.roots_split());
                let first = f.root_split();
                assert_eq!(f.root_split(), first);
                match f.root_split() {
                    Some(r) => {
                        assert!(roots.contains(&r));
                        assert!(f.eval(&r).is_zero());
                    }
                    None => assert!(roots.is_empty()),
                }
            };
            for degree in 0..=8usize {
                for _ in 0..5 {
                    agree(&random_poly(&fp, degree, &mut rng));
                }
                let f = product_of_linears(&fp, m, degree, &mut rng);
                agree(&f);
                agree(&f.mul_scalar(&fp.elem(UBig::from(rng.next() | 1))));
            }
            // The same on the Montgomery backend: the radical degrees and above, then a
            // quadratic that splits exactly when −1 is a square.
            let monty = MontgomeryRepr::new(m.clone());
            let fp = FpMontyRing::new(&monty).unwrap();
            for degree in [2usize, 3, 4, 5, 6] {
                let f = product_of_linears(&fp, m, degree, &mut rng);
                assert_eq!(residues(f.roots_split()), residues(Some(f.roots())));
                assert!(f.root_split().is_some_and(|r| f.eval(&r).is_zero()));
            }
            let g = fp.monomial(2).add(&fp.one());
            assert_eq!(g.roots_split().is_some(), !g.roots().is_empty());
            assert_eq!(g.root_split().is_some(), !g.roots().is_empty());
        }
    }

    /// The entropy-taking variants: same outputs as the seeded engines, from any seed.
    #[cfg(feature = "rand")]
    #[test]
    fn rand_variants_agree_with_the_seeded_engines() {
        /// A deterministic stand-in for an entropy source.
        struct Counter(u64);
        impl Counter {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                self.0 >> 11
            }
        }
        impl rand::rand_core::TryRng for Counter {
            type Error = std::convert::Infallible;
            fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
                Ok(self.next_u64() as u32)
            }
            fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
                Ok(self.next_u64())
            }
            fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
                for chunk in dst.chunks_mut(8) {
                    chunk.copy_from_slice(&self.next_u64().to_le_bytes()[..chunk.len()]);
                }
                Ok(())
            }
        }

        let ring = ConstDivisor::new(UBig::from(7u8));
        let fp = FpBarrettRing::new(&ring).unwrap();
        // (x + 1)²·(x² − 1)·(x − 1) = (x + 1)³·(x − 1)².
        let f = fp
            .poly(vec![ring.reduce(1), ring.reduce(1)])
            .pow(2)
            .mul(&fp.poly(vec![ring.reduce(6), ring.reduce(0), ring.reduce(1)]))
            .mul(&fp.poly(vec![ring.reduce(6), ring.reduce(1)]));
        let key = |fs: &[(FpBarrettPoly<'_>, usize)]| -> Vec<(Vec<i64>, usize)> {
            let mut k: Vec<(Vec<i64>, usize)> = fs.iter().map(|(g, e)| (small(g), *e)).collect();
            k.sort();
            k
        };
        let expected = key(&f.factor());
        let expected_roots = f.roots();
        // The root-finding contract: (x + 1)³(x − 1)² by Cardano, x⁷ − x = ∏_{a ∈ 𝔽₇}(x − a)
        // by random splitting.
        let g = fp.monomial(7).sub(&fp.monomial(1));
        let expected_split = f.roots_split();
        let expected_g = g.roots_split();
        assert_eq!(expected_g.as_ref().map(|roots| roots.len()), Some(7));
        for seed in [0u64, 1, 0xDEAD_BEEF, u64::MAX] {
            assert_eq!(key(&f.factor_with(&mut Counter(seed))), expected);
            assert_eq!(f.roots_with(&mut Counter(seed)), expected_roots);
            assert_eq!(f.roots_split_with(&mut Counter(seed)), expected_split);
            assert_eq!(g.roots_split_with(&mut Counter(seed)), expected_g);
            assert!(
                f.root_split_with(&mut Counter(seed))
                    .is_some_and(|r| expected_roots.contains(&r))
            );
            assert!(
                g.root_split_with(&mut Counter(seed))
                    .is_some_and(|r| g.eval(&r).is_zero())
            );
        }
    }
}
