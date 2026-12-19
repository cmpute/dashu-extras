//! Factorization over prime fields: squarefree splitting, distinct-degree and equal-degree
//! factorization, Rabin irreducibility, and roots mod p.
//!
//! The pipeline:
//!
//! 1. **Squarefree with multiplicities** — Cohen's *A Course in Computational Algebraic Number
//!    Theory*, Algorithm 3.4.2: the gcd chain `d = gcd(f, f′)`, `c = f/d` peels one
//!    multiplicity per round; the residual `d` is then exactly an `h(x^p)` (the factors whose
//!    multiplicity is divisible by the characteristic), which the Frobenius endomorphism
//!    deflates by `p` with all multiplicities scaled by `p`. This is why Yun alone would fail
//!    on `(x+1)^p`: its derivative is zero and the char-0 countdown never starts.
//! 2. **Distinct-degree** (Cohen 3.4.3): the gcd of the squarefree input with `x^(p^i) − x`
//!    extracts the product of all irreducible factors of degree exactly `i`.
//! 3. **Equal-degree** (Cantor–Zassenhaus): a product of `m` irreducibles of common degree
//!    `d` splits by `gcd(a^((p^d−1)/2) − 1, v)` for random `a` (odd p), or by the trace map
//!    `a + a² + a⁴ + … + a^(2^(d−1))` when `p = 2`.
//!
//! # Randomness is deterministic by default
//!
//! CZ draws its random polynomials from a `splitmix64` stream **seeded from the input's own
//! coefficients** by a pinned derivation: the accumulator starts at the degree, then every
//! coefficient's canonical residue is folded in as little-endian magnitude bytes (ℤ/p has no
//! sign — magnitudes replace the signed fold), one `splitmix64` round per
//! byte. The scheme is pinned by the `seed_derivation_is_pinned` test, so factorizations are
//! reproducible across platforms and versions. The `rand` feature adds entropy-taking
//! variants for callers who need them.
//!
//! # The modulus is assumed prime
//!
//! Over a composite modulus the pipeline may fail with [`NonInvertible`] (division probes) or
//! report lost exactness as [`NonInvertible`]; it never relies on `Div`'s panic. Correct
//! output is only promised over 𝔽_p.

use dashu_int::UBig;
use dashu_int::modular::Reduced;
use dashu_int::monty::Montgomery;

use crate::in_ctx::PolyInCtx;
use crate::ring::{NonInvertible, Ring, TryField};

/// The prime-field adapter: what the ℤ/p factorization pipeline needs from a coefficient
/// beyond [`TryField`] — a canonical byte view (seed derivation), word-shaped construction
/// (random draws), the characteristic itself (Frobenius exponents, deflation), and the three
/// operations every root formula stands on: powering, the square root and the reduction of
/// an arbitrary integer.
///
/// Implemented for both dashu-int backends ([`Reduced`] and [`Montgomery`]); the impls are
/// one-liners over their public `residue()`/`reduce()`/`modulus()`/`pow()`/`sqrt()` surfaces.
pub trait FpCoefficient: TryField {
    /// Folds this coefficient's canonical residue (little-endian magnitude bytes) into the
    /// seed accumulator, one `splitmix64` round per byte.
    fn seed_fold(&self, acc: &mut u64);

    /// The ring element congruent to the machine word `x` (for moduli beyond 64 bits the
    /// draws are biased toward the low range — harmless for CZ, which needs no uniformity,
    /// only unpredictability relative to the input).
    fn from_word(x: u64, ctx: &Self::Ctx) -> Self;

    /// The modulus/characteristic of the ring `ctx` designates.
    fn modulus(ctx: &Self::Ctx) -> UBig;

    /// The canonical residue as an unsigned integer in `[0, p)` — the total order used
    /// to sort root lists into a deterministic output order.
    fn residue_ubig(&self) -> UBig;

    /// The ring element congruent to the integer `x` — the reduction of an arbitrary
    /// precision value, where [`from_word`](Self::from_word) covers the machine-word draws.
    fn from_ubig(x: UBig, ctx: &Self::Ctx) -> Self;

    /// `x^exp` — dashu-int's modular powering, the base of every root formula here. In
    /// both backends the element carries its ring, and that is the ring which computes:
    /// `ctx` is here for the kernels' shape (the parameter [`from_word`](Self::from_word)
    /// needs) and is the ring `x` belongs to, in every caller.
    fn pow_in(x: &Self, exp: &UBig, ctx: &Self::Ctx) -> Self;

    /// A square root of `x`, or `None` when `x` is a quadratic non-residue — dashu-int's
    /// own `sqrt` (closed forms by the modulus's residue class, Tonelli–Shanks beyond),
    /// through the backend-blind spelling. As for [`pow_in`](Self::pow_in), the ring which
    /// computes is the element's.
    fn sqrt_in(x: &Self, ctx: &Self::Ctx) -> Option<Self>;
}

impl FpCoefficient for Reduced<'_> {
    fn seed_fold(&self, acc: &mut u64) {
        for byte in self.residue().to_le_bytes().iter() {
            mix64(acc, u64::from(*byte));
        }
    }

    fn from_word(x: u64, ctx: &Self::Ctx) -> Self {
        (*ctx).reduce(x)
    }

    fn modulus(ctx: &Self::Ctx) -> UBig {
        Self::one_in(ctx).modulus()
    }

    fn residue_ubig(&self) -> UBig {
        self.residue()
    }

    fn from_ubig(x: UBig, ctx: &Self::Ctx) -> Self {
        (*ctx).reduce(x)
    }

    fn pow_in(x: &Self, exp: &UBig, _ctx: &Self::Ctx) -> Self {
        x.pow(exp)
    }

    fn sqrt_in(x: &Self, _ctx: &Self::Ctx) -> Option<Self> {
        x.sqrt()
    }
}

impl FpCoefficient for Montgomery<'_> {
    fn seed_fold(&self, acc: &mut u64) {
        for byte in self.residue().to_le_bytes().iter() {
            mix64(acc, u64::from(*byte));
        }
    }

    fn from_word(x: u64, ctx: &Self::Ctx) -> Self {
        (*ctx).reduce(x)
    }

    fn modulus(ctx: &Self::Ctx) -> UBig {
        Self::one_in(ctx).modulus()
    }

    fn residue_ubig(&self) -> UBig {
        self.residue()
    }

    fn from_ubig(x: UBig, ctx: &Self::Ctx) -> Self {
        (*ctx).reduce(x)
    }

    fn pow_in(x: &Self, exp: &UBig, _ctx: &Self::Ctx) -> Self {
        x.pow(exp)
    }

    fn sqrt_in(x: &Self, _ctx: &Self::Ctx) -> Option<Self> {
        x.sqrt()
    }
}

/// One `splitmix64` round folding `x` into the accumulator (the pinned seed mixer).
fn mix64(acc: &mut u64, x: u64) {
    let mut state = *acc ^ x;
    *acc = splitmix64(&mut state);
}

/// The `splitmix64` stream step: advances `state` and returns the draw.
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The pinned seed derivation: degree, then each coefficient's residue bytes
/// little-endian, folded by [`mix64`] — deterministic across platforms and versions.
pub(crate) fn seed_from<C: FpCoefficient>(f: &PolyInCtx<C>) -> u64 {
    let mut acc = f.degree().map_or(0, |d| d as u64);
    for c in f.coeffs() {
        c.seed_fold(&mut acc);
    }
    acc
}

/// A uniformly-*shaped* random polynomial of degree at most `max_deg` (all coefficients
/// drawn; the leading draw may land on zero, which only lowers the degree — CZ tolerates
/// that, the retry loop covers the degenerate all-zero case).
fn random_poly<C: FpCoefficient>(ctx: &C::Ctx, max_deg: usize, rng: &mut u64) -> PolyInCtx<C> {
    let mut state = *rng;
    let coeffs = (0..=max_deg)
        .map(|_| C::from_word(splitmix64(&mut state), ctx))
        .collect();
    *rng = state;
    PolyInCtx::from_vec(ctx.clone(), coeffs)
}

/// Whether `p` has degree ≥ 1 — the "nonconstant" test. **Not** `degree().is_some()`: a
/// constant polynomial has degree `Some(0)`; only the zero polynomial has degree `None`.
/// Every pipeline branch below that means "nonconstant" must use this helper.
fn nonconstant<C: TryField>(p: &PolyInCtx<C>) -> bool {
    p.degree().is_some_and(|d| d > 0)
}

/// Unwraps a pipeline exact division: over the assumed-prime modulus the divisor is a monic
/// gcd factor and division is exact; `None` means the pipeline lost exactness (the caller's
/// modulus is not prime), reported as the tier's `NonInvertible` failure. Shared with the
/// contract root-finding engines (`roots_split.rs`).
pub(crate) fn exact<C: TryField>(
    q: Result<Option<PolyInCtx<C>>, NonInvertible>,
) -> Result<PolyInCtx<C>, NonInvertible> {
    q?.ok_or(NonInvertible)
}

/// The `h(x^p) → h` Frobenius deflation: `d`-th coefficients only, all others zero by
/// construction (checked in debug). Requires `d ≥ 1`.
fn deflate_by<C: TryField>(f: &PolyInCtx<C>, d: usize) -> PolyInCtx<C> {
    debug_assert!(d >= 1);
    debug_assert!(
        f.coeffs()
            .iter()
            .enumerate()
            .all(|(i, c)| i % d == 0 || c.is_zero()),
        "deflation of a polynomial that is not an h(x^p)"
    );
    let ctx = f.ctx().clone();
    let kept: Vec<_> = f.coeffs().iter().step_by(d).cloned().collect();
    PolyInCtx::from_vec(ctx, kept)
}

/// Cohen 3.4.2 with the Frobenius tail: `(squarefree factor, multiplicity)` pairs of a monic
/// nonconstant `f` over 𝔽_p. Every output factor is monic and squarefree; the product of
/// `factor^multiplicity` over the output is exactly `f`.
fn squarefree_fp<C: FpCoefficient>(
    f: &PolyInCtx<C>,
    p: &UBig,
) -> Result<Vec<(PolyInCtx<C>, usize)>, NonInvertible> {
    let mut out = Vec::new();
    // (polynomial, multiplicity scale) — the Frobenius tail re-enters through this stack,
    // which also covers the top-level `f′ == 0` case (there gcd(f, 0) = f, `c = 1`, and the
    // whole polynomial flows to the tail).
    let mut stack = vec![(f.clone(), 1usize)];
    while let Some((f, scale)) = stack.pop() {
        let mut d = f.gcd_mod(&f.derivative())?;
        let mut c = exact(f.div_exact(&d))?;
        let mut i = 1usize;
        while nonconstant(&c) {
            let y = c.gcd_mod(&d)?;
            let z = exact(c.div_exact(&y))?;
            if nonconstant(&z) {
                out.push((z, scale * i));
            }
            d = exact(d.div_exact(&y))?;
            c = y;
            i += 1;
        }
        if nonconstant(&d) {
            // d = h(x^p) exactly; a nonconstant tail bounds p by deg d, so the word
            // conversion cannot overflow.
            let step = usize::try_from(p).expect("p ≤ deg of its own p-th power");
            stack.push((deflate_by(&d, step), scale * step));
        }
    }
    Ok(out)
}

/// Distinct-degree factorization (Cohen 3.4.3): `(product of the irreducible factors of
/// degree exactly i, i)` pairs of a monic squarefree nonconstant `f` over 𝔽_p.
fn ddf<C: FpCoefficient>(
    f: &PolyInCtx<C>,
    p: &UBig,
) -> Result<Vec<(PolyInCtx<C>, usize)>, NonInvertible> {
    let mut v = f.clone();
    let mut h = PolyInCtx::monomial(v.ctx().clone(), 1); // x = x^(p^0) mod v
    let mut i = 0usize;
    let mut out = Vec::new();
    loop {
        let dv = v.degree().expect("v stays nonconstant inside the loop");
        if dv == 0 {
            // Fully consumed by the extracted gcd classes (`v == 1`; the constant's degree
            // is Some(0), not None — the normalization invariant only empties the zero poly).
            return Ok(out);
        }
        // Remaining factors all have degree ≥ i+1; two of them would force deg ≥ 2i+2 —
        // so a remainder of degree ≤ 2i is itself irreducible.
        if dv <= 2 * i {
            out.push((v, dv));
            return Ok(out);
        }
        i += 1;
        h = h.powmod(p, &v)?;
        let g = v.gcd_mod(&h.sub(&PolyInCtx::monomial(h.ctx().clone(), 1)))?;
        if nonconstant(&g) {
            let rest = exact(v.div_exact(&g))?;
            out.push((g, i));
            v = rest;
            h = h.rem(&v)?;
        }
    }
}

/// Equal-degree factorization (Cantor–Zassenhaus): splits `v`, a product of irreducibles of
/// common degree `d`, into its factors. Odd `p` via `gcd(a^((p^d−1)/2) − 1, v)`, `p = 2` via
/// the trace map. Retries (deterministically, advancing `rng`) until a nontrivial split.
fn edf<C: FpCoefficient>(
    v: &PolyInCtx<C>,
    d: usize,
    p: &UBig,
    rng: &mut u64,
) -> Result<Vec<PolyInCtx<C>>, NonInvertible> {
    let dv = v.degree().expect("nonconstant input");
    if dv == d {
        return Ok(vec![v.clone()]);
    }
    let p_two = p == &UBig::from(2u8);
    let half_order = if p_two {
        UBig::ZERO // unused by the p = 2 trace path
    } else {
        (p.pow(d) - UBig::ONE) / UBig::from(2u8)
    };
    loop {
        let a = random_poly(v.ctx(), dv - 1, rng);
        if !nonconstant(&a) {
            continue; // the all-zero or constant draw — redraw
        }
        // The cheap shot: a may already share a factor with v.
        let g = a.gcd_mod(v)?;
        let dg = g.degree().unwrap_or(0);
        if dg > 0 && dg < dv {
            return edf_split(v, &g, d, p, rng);
        }
        let b = if p_two {
            // Trace map T(a) = a + a² + a⁴ + … + a^(2^(d−1)) — the 𝔽_{2^d} field trace,
            // whose kernel and image split v half/half.
            let mut t = a.clone();
            let mut sq = a;
            for _ in 1..d {
                sq = sq.sqr().rem(v)?;
                t = t.add(&sq);
            }
            t
        } else {
            a.powmod(&half_order, v)?
        };
        let target = if p_two {
            b
        } else {
            b.sub(&PolyInCtx::one(v.ctx().clone()))
        };
        let g = v.gcd_mod(&target)?;
        let dg = g.degree().unwrap_or(0);
        if dg > 0 && dg < dv {
            return edf_split(v, &g, d, p, rng);
        }
        // Unlucky draw — the stream has advanced, so the retry is still deterministic.
    }
}

/// Recurses into both halves of a discovered split, factors of `g` first.
fn edf_split<C: FpCoefficient>(
    v: &PolyInCtx<C>,
    g: &PolyInCtx<C>,
    d: usize,
    p: &UBig,
    rng: &mut u64,
) -> Result<Vec<PolyInCtx<C>>, NonInvertible> {
    let rest = exact(v.div_exact(g))?;
    let mut factors = edf(g, d, p, rng)?;
    factors.extend(edf(&rest, d, p, rng)?);
    Ok(factors)
}

/// The distinct roots of a squarefree product of linear factors (the shared core of the
/// deterministic and entropy-taking `roots` variants): EDF at degree 1, then `r = −c₀` of
/// each monic linear factor.
fn roots_of_linear_product<C: FpCoefficient>(
    g: &PolyInCtx<C>,
    p: &UBig,
    rng: &mut u64,
) -> Result<Vec<C>, NonInvertible> {
    // No linear factors: the gcd is trivial — either the constant 1 (degree Some(0)) or, for
    // a zero/constant input upstream, the zero polynomial (degree None).
    if g.degree().is_none_or(|d| d == 0) {
        return Ok(Vec::new());
    }
    let mut roots = Vec::new();
    for factor in edf(g, 1, p, rng)? {
        // A monic linear factor is x − r; its constant coefficient is −r.
        roots.push(-factor.coeff(0).expect("linear factor").clone());
    }
    Ok(roots)
}

/// The prime factors of `n` by trial division (Rabin's exponent divisors; degrees are small).
fn prime_factors(n: usize) -> Vec<usize> {
    let mut n = n;
    let mut out = Vec::new();
    let mut q = 2usize;
    while q * q <= n {
        if n % q == 0 {
            out.push(q);
            while n % q == 0 {
                n /= q;
            }
        }
        q += 1;
    }
    if n > 1 {
        out.push(n);
    }
    out
}

impl<C: FpCoefficient> PolyInCtx<C> {
    /// Rabin's irreducibility test: `self` (degree `n`) is irreducible over 𝔽_p iff
    /// `x^(p^n) ≡ x (mod self)` and `gcd(x^(p^(n/q)) − x, self)` is trivial for every prime
    /// `q | n`.
    ///
    /// Constants and the zero polynomial are not irreducible (`false`); every degree-1
    /// polynomial is. Fails with [`NonInvertible`] under the same prime-modulus probing
    /// rules as the rest of this module.
    ///
    /// # Examples
    ///
    /// ```
    /// # use dashu_int::{UBig, fast_div::ConstDivisor};
    /// # use dashu_poly::ModPoly;
    /// let ring = ConstDivisor::new(UBig::from(7u8));
    /// // −1 is a non-residue modulo 7, so x² + 1 has no root — it is irreducible.
    /// let f = ModPoly::from_vec(&ring, vec![ring.reduce(1), ring.reduce(0), ring.reduce(1)]);
    /// assert!(f.is_irreducible().unwrap());
    /// // x² − 1 = (x − 1)(x + 1) is not.
    /// let g = ModPoly::from_vec(&ring, vec![ring.reduce(6), ring.reduce(0), ring.reduce(1)]);
    /// assert!(!g.is_irreducible().unwrap());
    /// ```
    pub fn is_irreducible(&self) -> Result<bool, NonInvertible> {
        let n = match self.degree() {
            Some(1) => return Ok(true),
            Some(n) => n,
            None => return Ok(false), // zero polynomial
        };
        let p = C::modulus(&self.ctx);
        let x = PolyInCtx::monomial(self.ctx.clone(), 1);
        if Self::x_pow_mod(&p.pow(n), self)? != x {
            return Ok(false);
        }
        for q in prime_factors(n) {
            let hq = Self::x_pow_mod(&p.pow(n / q), self)?;
            if nonconstant(&self.gcd_mod(&hq.sub(&x))?) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Factorization over 𝔽_p: the irreducible monic factors with multiplicities, sorted by
    /// degree (the within-degree order is the deterministic pipeline order).
    ///
    /// The input is made monic first and its leading unit discarded (the canonical form over
    /// ℤ/n). The zero polynomial panics; a constant input has no
    /// factors.
    ///
    /// # Examples
    ///
    /// ```
    /// # use dashu_int::{UBig, fast_div::ConstDivisor};
    /// # use dashu_poly::ModPoly;
    /// let ring = ConstDivisor::new(UBig::from(5u8));
    /// let mp = |c: &[i64]| ModPoly::from_vec(&ring, c.iter().map(|&x| ring.reduce(x)).collect());
    /// // f = (x+1)²·(x²+2) over 𝔽₅ — x²+2 is irreducible (3 is a non-residue).
    /// let f = mp(&[1, 1]).pow(2).mul(&mp(&[2, 0, 1]));
    /// let factors = f.factor_fp().unwrap();
    /// assert_eq!(factors.len(), 2);
    /// assert_eq!(factors.iter().map(|(g, _)| g.degree()).collect::<Vec<_>>(), [Some(1), Some(2)]);
    /// assert_eq!(factors.iter().map(|(_, e)| *e).collect::<Vec<_>>(), [2, 1]);
    /// ```
    pub fn factor_fp(&self) -> Result<Vec<(Self, usize)>, NonInvertible> {
        let rng = seed_from(self);
        self.factor_fp_seeded(rng)
    }

    /// The ℤ/p squarefree splitting with multiplicities — the first stage of
    /// [`factor_fp`](Self::factor_fp), public because Hensel lifting and squarefree-part
    /// computations want it directly.
    ///
    /// Same contract as `factor_fp` on input shape (nonzero, made monic internally).
    pub fn squarefree_fp(&self) -> Result<Vec<(Self, usize)>, NonInvertible> {
        if self.is_zero() {
            panic!("squarefree factorization of the zero polynomial");
        }
        let f = self.monic()?;
        if f.degree().is_none_or(|d| d == 0) {
            return Ok(Vec::new());
        }
        squarefree_fp(&f, &C::modulus(&self.ctx))
    }

    /// The roots of `self` in 𝔽_p (each distinct root once, sorted by residue): `gcd(f,
    /// x^p − x)` followed by equal-degree factorization of the linear part. The zero
    /// polynomial panics.
    ///
    /// # Examples
    ///
    /// ```
    /// # use dashu_int::{UBig, fast_div::ConstDivisor};
    /// # use dashu_poly::ModPoly;
    /// let ring = ConstDivisor::new(UBig::from(7u8));
    /// // x² − 2 over 𝔽₇: 3² = 2 and 4² = 2.
    /// let f = ModPoly::from_vec(&ring, vec![ring.reduce(5), ring.reduce(0), ring.reduce(1)]);
    /// let roots = f.roots_fp().unwrap();
    /// assert_eq!(roots.iter().map(|r| r.residue()).collect::<Vec<_>>(),
    ///            [UBig::from(3u8), UBig::from(4u8)]);
    /// ```
    pub fn roots_fp(&self) -> Result<Vec<C>, NonInvertible> {
        let p = C::modulus(&self.ctx);
        let g = self.linear_part(&p)?;
        roots_of_linear_part(&g, &p, seed_from(&g))
    }

    /// `gcd(self, x^p − x)`: the squarefree product of the linear factors, made monic.
    /// Returns the constant 1 when there are no roots in 𝔽_p.
    pub(crate) fn linear_part(&self, p: &UBig) -> Result<Self, NonInvertible> {
        if self.is_zero() {
            panic!("roots of the zero polynomial");
        }
        if self.degree().is_none_or(|d| d == 0) {
            return Ok(Self::one(self.ctx.clone()));
        }
        let x = Self::monomial(self.ctx.clone(), 1);
        let h = Self::x_pow_mod(p, self)?;
        self.gcd_mod(&h.sub(&x))
    }

    /// The engine under [`factor_fp`](Self::factor_fp) with an explicit seed — the `rand`
    /// feature's entry point passes entropy here.
    pub(crate) fn factor_fp_seeded(&self, rng: u64) -> Result<Vec<(Self, usize)>, NonInvertible> {
        if self.is_zero() {
            panic!("factorization of the zero polynomial");
        }
        let f = self.monic()?;
        if f.degree() == Some(0) {
            return Ok(Vec::new());
        }
        let p = C::modulus(&self.ctx);
        let mut rng = rng;
        let mut out = Vec::new();
        for (g, mult) in squarefree_fp(&f, &p)? {
            for (h, d) in ddf(&g, &p)? {
                for factor in edf(&h, d, &p, &mut rng)? {
                    out.push((factor, mult));
                }
            }
        }
        out.sort_by_key(|(factor, _)| factor.degree());
        Ok(out)
    }
}

/// The distinct roots of a squarefree product of linear factors (the shared core of
/// [`roots_fp`](PolyInCtx::roots_fp) and its entropy-taking twin): EDF at degree 1, then
/// `r = −c₀` of each monic linear factor, sorted by residue.
pub(crate) fn roots_of_linear_part<C: FpCoefficient>(
    g: &PolyInCtx<C>,
    p: &UBig,
    mut rng: u64,
) -> Result<Vec<C>, NonInvertible> {
    let mut roots = roots_of_linear_product(g, p, &mut rng)?;
    roots.sort_by_key(|c| c.residue_ubig());
    Ok(roots)
}

#[cfg(feature = "rand")]
mod rand_variants {
    use super::{FpCoefficient, roots_of_linear_part};
    use crate::in_ctx::PolyInCtx;
    use crate::ring::NonInvertible;

    impl<C: FpCoefficient> PolyInCtx<C> {
        /// The entropy-taking [`factor_fp`](PolyInCtx::factor_fp): the CZ stream is seeded
        /// from the caller's RNG instead of the pinned coefficient derivation. The zero
        /// polynomial panics.
        pub fn factor_fp_with(
            &self,
            rng: &mut impl rand::Rng,
        ) -> Result<Vec<(Self, usize)>, NonInvertible> {
            if self.is_zero() {
                panic!("factorization of the zero polynomial");
            }
            self.factor_fp_seeded(rng.next_u64())
        }

        /// The entropy-taking [`roots_fp`](PolyInCtx::roots_fp): the equal-degree stream is
        /// seeded from the caller's RNG. The zero polynomial panics.
        pub fn roots_fp_with(&self, rng: &mut impl rand::Rng) -> Result<Vec<C>, NonInvertible> {
            let p = C::modulus(&self.ctx);
            let g = self.linear_part(&p)?;
            roots_of_linear_part(&g, &p, rng.next_u64())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::UBig;
    use dashu_int::fast_div::ConstDivisor;
    use dashu_int::monty::MontgomeryRepr;

    use crate::in_ctx::ModPoly;

    fn mp<'a>(ring: &'a ConstDivisor, c: &[i64]) -> ModPoly<'a> {
        PolyInCtx::from_vec(ring, c.iter().map(|&x| ring.reduce(x)).collect())
    }

    fn residues(p: &ModPoly) -> Vec<i64> {
        p.iter()
            .map(|c| c.residue().to_string().parse().unwrap())
            .collect()
    }

    /// (factor residues, multiplicity) multiset, sorted — the round-trip comparison key.
    fn factor_key(factors: &[(ModPoly, usize)]) -> Vec<(Vec<i64>, usize)> {
        let mut key: Vec<(Vec<i64>, usize)> =
            factors.iter().map(|(f, m)| (residues(f), *m)).collect();
        key.sort();
        key
    }

    #[test]
    fn factor_round_trip_mod_5() {
        let ring = ConstDivisor::new(UBig::from(5u8));
        // Fixed irreducibles over F5: x+1; x²+2 (−2 = 3 is a nonresidue — x²+1 would NOT
        // do, −1 = 2² is a square mod 5); x³+2x+1 (no roots: values 1, 4, 3, 4, 3 at 0..4).
        let l1 = mp(&ring, &[1, 1]);
        let q1 = mp(&ring, &[2, 0, 1]);
        let c1 = mp(&ring, &[1, 2, 0, 1]);
        for f in [&l1, &q1, &c1] {
            assert!(f.is_irreducible().unwrap(), "{:?}", residues(f));
        }

        // f = (x+1)²·(x²+1)·(x³+2x+1) — mixed multiplicities, three degree classes.
        let f = l1.pow(2).mul(&q1).mul(&c1);
        let factors = f.factor_fp().unwrap();
        assert_eq!(
            factor_key(&factors),
            vec![(vec![1, 1], 2), (vec![1, 2, 0, 1], 1), (vec![2, 0, 1], 1)]
        );

        // The exact product identity ∏ fᵢ^eᵢ == the monic input.
        let mut product = ModPoly::one(&ring);
        for (factor, e) in &factors {
            product = product.mul(&factor.pow(*e));
        }
        assert_eq!(residues(&product), residues(&f));

        // Every factor passes the independent Rabin certificate.
        for (factor, _) in &factors {
            assert!(factor.is_irreducible().unwrap());
        }

        // Squarefree input ⇒ all multiplicities 1.
        let g = q1.mul(&c1);
        for (_, e) in g.factor_fp().unwrap() {
            assert_eq!(e, 1);
        }

        // Determinism: two calls are bit-identical.
        assert_eq!(factor_key(&f.factor_fp().unwrap()), factor_key(&factors));
    }

    #[test]
    fn inseparable_inputs_recover_powers() {
        let ring = ConstDivisor::new(UBig::from(5u8));
        // The adversarial (x+1)^p: Yun alone would return nothing (f′ = 0); the Frobenius
        // deflation must recover ((x+1), p) exactly.
        let f = mp(&ring, &[1, 1]).pow(5); // (x+1)^5 = x^5 + 5x^4 + … = x^5 + 1 over F5
        assert_eq!(residues(&f), vec![1, 0, 0, 0, 0, 1]);
        assert_eq!(factor_key(&f.factor_fp().unwrap()), vec![(vec![1, 1], 5)]);

        // Mixed: (x²+2)^5·(x+1)² — a p-th power and an ordinary multiplicity together.
        let g = mp(&ring, &[2, 0, 1]).pow(5).mul(&mp(&ring, &[1, 1]).pow(2));
        assert_eq!(
            factor_key(&g.factor_fp().unwrap()),
            vec![(vec![1, 1], 2), (vec![2, 0, 1], 5)]
        );

        // Deep Frobenius: (x+1)^25 = ((x+1)^5)^5.
        let h = mp(&ring, &[1, 1]).pow(25);
        assert_eq!(factor_key(&h.factor_fp().unwrap()), vec![(vec![1, 1], 25)]);
    }

    #[test]
    fn factor_over_f2() {
        let ring = ConstDivisor::new(UBig::from(2u8));
        // x³ + 1 = (x+1)(x²+x+1) over F2 — the classic trace-map EDF case.
        let f = mp(&ring, &[1, 0, 0, 1]);
        assert_eq!(
            factor_key(&f.factor_fp().unwrap()),
            vec![(vec![1, 1], 1), (vec![1, 1, 1], 1)]
        );

        // (x²+x+1)² = x⁴+x²+1 (the cross terms vanish): f′ = 0, the p = 2 deflation path.
        let g = mp(&ring, &[1, 1, 1]).pow(2);
        assert_eq!(residues(&g), vec![1, 0, 1, 0, 1]);
        assert_eq!(
            factor_key(&g.factor_fp().unwrap()),
            vec![(vec![1, 1, 1], 2)]
        );

        // x⁴+x+1 and Φ₅ = x⁴+x³+x²+x+1 are irreducible over F2 (2 has order 4 mod 5).
        assert!(mp(&ring, &[1, 1, 0, 0, 1]).is_irreducible().unwrap());
        assert!(mp(&ring, &[1, 1, 1, 1, 1]).is_irreducible().unwrap());
        // x⁴+x²+1 above is (x²+x+1)² — not irreducible, Rabin must agree.
        assert!(!mp(&ring, &[1, 0, 1, 0, 1]).is_irreducible().unwrap());
    }

    #[test]
    fn squarefree_fp_wrapper() {
        let ring = ConstDivisor::new(UBig::from(5u8));
        // (x+1)²(x²+2): the first pipeline stage alone.
        let f = mp(&ring, &[1, 1]).pow(2).mul(&mp(&ring, &[2, 0, 1]));
        assert_eq!(
            factor_key(&f.squarefree_fp().unwrap()),
            vec![(vec![1, 1], 2), (vec![2, 0, 1], 1)]
        );
        // Constants have no squarefree factors; monic-ization happens internally (2·f factors
        // the same as f).
        assert!(mp(&ring, &[3]).squarefree_fp().unwrap().is_empty());
        let scaled = f.mul_scalar(&ring.reduce(2));
        assert_eq!(
            factor_key(&scaled.squarefree_fp().unwrap()),
            factor_key(&f.squarefree_fp().unwrap())
        );
    }

    #[test]
    fn roots_tables() {
        let ring = ConstDivisor::new(UBig::from(5u8));
        let roots_of = |c: &[i64]| -> Vec<i64> {
            let mut r: Vec<i64> = mp(&ring, c)
                .roots_fp()
                .unwrap()
                .iter()
                .map(|x| x.residue().to_string().parse().unwrap())
                .collect();
            r.sort();
            r
        };

        // (x−2)(x+2)(x−3) = x³ + 2x² + x + 2 (mod 5): distinct roots {−2, 2, 3} = {2, 3}.
        assert_eq!(roots_of(&[2, 1, 2, 1]), vec![2, 3]);
        // x²+2 has no roots in F5 (3 is a nonresidue).
        assert!(roots_of(&[2, 0, 1]).is_empty());
        // x^5 + 1 = (x+1)^5: one root, 4.
        assert_eq!(roots_of(&[1, 0, 0, 0, 0, 1]), vec![4]);
        // x(x−1)(x−2) = x³ − 3x² + 2x ≡ x³ + 2x² + 2x (mod 5): roots 0, 1, 2.
        assert_eq!(roots_of(&[0, 2, 2, 1]), vec![0, 1, 2]);

        // The count identity: #roots == deg gcd(f, x^p − x), on a polynomial with a nontrivial
        // squarefree part beyond the linear factors.
        let f = mp(&ring, &[1, 1])
            .pow(2)
            .mul(&mp(&ring, &[2, 0, 1]))
            .mul(&mp(&ring, &[3, 1]));
        let p = UBig::from(5u8);
        let x = PolyInCtx::monomial(&ring, 1);
        let g = f
            .gcd_mod(&PolyInCtx::x_pow_mod(&p, &f).unwrap().sub(&x))
            .unwrap();
        let roots = f.roots_fp().unwrap();
        assert_eq!(roots.len(), g.degree().unwrap());
        // (x+1)²(x²+2)(x+3): only roots are −1 = 4 and −3 = 2.
        let mut rs: Vec<i64> = roots
            .iter()
            .map(|c| c.residue().to_string().parse().unwrap())
            .collect();
        rs.sort();
        assert_eq!(rs, vec![2, 4]);
    }

    #[test]
    fn is_irreducible_agrees_with_trial_division_mod_3() {
        let ring = ConstDivisor::new(UBig::from(3u8));
        // All monic divisor candidates of degree 1 and 2 over F3.
        let mut divisors: Vec<Vec<i64>> = Vec::new();
        for a in 0..3 {
            divisors.push(vec![a, 1]);
        }
        for a in 0..3 {
            for b in 0..3 {
                if !(a == 0 && b == 0) {
                    divisors.push(vec![a, b, 1]);
                }
            }
        }
        let divisors: Vec<ModPoly> = divisors.iter().map(|d| mp(&ring, d)).collect();

        // Every monic polynomial of degree 1..=4: irreducible by trial division ⟺ Rabin.
        let coeffs = [0i64, 1, 2];
        let check = |c: &[i64]| {
            let f = mp(&ring, c);
            let by_trial = match f.degree() {
                Some(0) | None => false,
                Some(1) => true,
                Some(d) => divisors
                    .iter()
                    .filter(|g| g.degree().unwrap() * 2 <= d)
                    .all(|g| !g.is_zero() && f.rem(g).map(|r| !r.is_zero()).unwrap_or(true)),
            };
            assert_eq!(
                f.is_irreducible().unwrap(),
                by_trial,
                "disagreement on {:?}",
                c
            );
        };
        for &a in &coeffs {
            check(&[a, 1]);
            for &b in &coeffs {
                check(&[a, b, 1]);
                for &c in &coeffs {
                    check(&[a, b, c, 1]);
                    for &d in &coeffs {
                        check(&[a, b, c, d, 1]);
                    }
                }
            }
        }
    }

    #[test]
    fn factor_works_over_montgomery_backend() {
        // The pipeline is generic over FpCoefficient: same output on the Montgomery backend.
        let ring = MontgomeryRepr::new(UBig::from(5u8));
        let build = |c: &[i64]| -> PolyInCtx<Montgomery<'_>> {
            PolyInCtx::from_vec(&ring, c.iter().map(|&x| ring.reduce(x)).collect())
        };
        let residues = |p: &PolyInCtx<Montgomery<'_>>| -> Vec<i64> {
            p.iter()
                .map(|c| c.residue().to_string().parse().unwrap())
                .collect()
        };
        let f = build(&[1, 1]).pow(2).mul(&build(&[2, 0, 1]));
        let factors = f.factor_fp().unwrap();
        let mut key: Vec<(Vec<i64>, usize)> =
            factors.iter().map(|(g, e)| (residues(g), *e)).collect();
        key.sort();
        assert_eq!(key, vec![(vec![1, 1], 2), (vec![2, 0, 1], 1)]);
        for (g, _) in &factors {
            assert!(g.is_irreducible().unwrap());
        }
    }

    #[test]
    fn degenerate_inputs() {
        let ring = ConstDivisor::new(UBig::from(5u8));
        // A constant has no factors and no roots; a linear polynomial is its own factorization.
        assert!(mp(&ring, &[3]).factor_fp().unwrap().is_empty());
        assert!(mp(&ring, &[3]).roots_fp().unwrap().is_empty());
        let l = mp(&ring, &[2, 4]); // 4x + 2 — non-monic linear
        assert_eq!(factor_key(&l.factor_fp().unwrap()), vec![(vec![3, 1], 1)]);

        assert!(!mp(&ring, &[3]).is_irreducible().unwrap());
        assert!(mp(&ring, &[2, 1]).is_irreducible().unwrap());
        assert!(!ModPoly::zero(&ring).is_irreducible().unwrap());

        // Zero polynomial: documented panics.
        assert!(std::panic::catch_unwind(|| ModPoly::zero(&ring).factor_fp()).is_err());
        assert!(std::panic::catch_unwind(|| ModPoly::zero(&ring).roots_fp()).is_err());
    }

    #[test]
    fn seed_derivation_is_pinned() {
        // Degree first, then each coefficient's residue as little-endian bytes, one
        // splitmix64 round per byte. The literal below is the pinned value for this exact
        // input over F5 — any change to the derivation is a breaking, test-visible event.
        let ring = ConstDivisor::new(UBig::from(5u8));
        let f = mp(&ring, &[3, 0, 4, 1, 2]);
        let mut acc = f.degree().unwrap() as u64;
        for c in f.coeffs() {
            c.seed_fold(&mut acc);
        }
        // Computed once from the implementation; regenerate this literal after any *deliberate*
        // derivation change (a documented, deliberate step — never a silent edit).
        assert_eq!(acc, 15755172322473296496);
        assert_eq!(seed_from(&f), acc);
    }

    /// The entropy-taking variants: same factorizations and roots, from any seed.
    #[cfg(feature = "rand")]
    #[test]
    fn rand_variants_agree_with_the_seeded_engines() {
        /// A deterministic stand-in for an entropy source: a plain counter.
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

        let ring = ConstDivisor::new(UBig::from(5u8));
        let f = mp(&ring, &[1, 1])
            .pow(2)
            .mul(&mp(&ring, &[2, 0, 1]))
            .mul(&mp(&ring, &[3, 1]));
        let expected = factor_key(&f.factor_fp().unwrap());
        let expected_roots = f.roots_fp().unwrap();
        for seed in [0u64, 1, 0xDEAD_BEEF, u64::MAX] {
            assert_eq!(
                factor_key(&f.factor_fp_with(&mut Counter(seed)).unwrap()),
                expected
            );
            assert_eq!(f.roots_fp_with(&mut Counter(seed)).unwrap(), expected_roots);
        }
    }
}
