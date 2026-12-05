//! The generic [`QuadraticInteger<B>`] — one implementation of the norm-Euclidean
//! machinery for every base.
//!
//! All the *orchestration* is written once against [`QuadraticBase`]: operators,
//! `div_rem` by the four-floor-corner minimum-norm rule (one generic rule covering
//! the square *and* the hexagonal lattice), the Euclid `gcd` loop with canonical-unit
//! output, `is_prime` as the base's classification, and IO through the base symbol.
//! Per-base conveniences are inherent impls on the instantiations.

use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Mul, MulAssign, Rem, Sub, SubAssign};
use core::str::FromStr;
use dashu_base::UnsignedAbs;
use dashu_int::{IBig, UBig};

use crate::bases::QuadraticBase;
use crate::cf::floor_div_rem;

/// An element `a + b·β` of a norm-Euclidean imaginary quadratic integer ring with basis
/// `(1, β)` — generic over the base's mathematics.
///
/// `Eq`/`Hash` are structural on the coordinates (distinct bases are distinct types — no
/// mixing is even expressible); there is deliberately **no `Ord`** (no natural order on a
/// lattice — the `CBig` treatment).
///
/// The public aliases: [`GaussianInt`](crate::GaussianInt) = ℤ\[i\] (Stage 5),
/// `EisensteinInt` = ℤ\[ω\] (Stage 6).
// A derived Clone/Debug/Eq/Hash would demand `B: Clone`-style bounds that the
// stateless PhantomData marker does not actually need — the manual impls keep the type
// cloneable/comparable for every base unconditionally.
pub struct QuadraticInteger<B: QuadraticBase> {
    /// The coordinate of `1`.
    pub(crate) a: IBig,
    /// The coordinate of `β`.
    pub(crate) b: IBig,
    pub(crate) base: PhantomData<B>,
}

impl<B: QuadraticBase> Clone for QuadraticInteger<B> {
    fn clone(&self) -> Self {
        QuadraticInteger {
            a: self.a.clone(),
            b: self.b.clone(),
            base: PhantomData,
        }
    }
}

impl<B: QuadraticBase> core::fmt::Debug for QuadraticInteger<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // The base is stateless — the coordinates are the whole value.
        f.debug_struct("QuadraticInteger")
            .field("a", &self.a)
            .field("b", &self.b)
            .finish()
    }
}

impl<B: QuadraticBase> PartialEq for QuadraticInteger<B> {
    fn eq(&self, other: &Self) -> bool {
        self.a == other.a && self.b == other.b
    }
}

impl<B: QuadraticBase> Eq for QuadraticInteger<B> {}

impl<B: QuadraticBase> core::hash::Hash for QuadraticInteger<B> {
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.a.hash(state);
        self.b.hash(state);
    }
}

impl<B: QuadraticBase> QuadraticInteger<B> {
    /// The additive identity.
    pub const ZERO: Self = QuadraticInteger {
        a: IBig::ZERO,
        b: IBig::ZERO,
        base: PhantomData,
    };

    /// The multiplicative identity.
    pub const ONE: Self = QuadraticInteger {
        a: IBig::ONE,
        b: IBig::ZERO,
        base: PhantomData,
    };

    /// Constructs `a + b·β` from coordinates.
    pub fn from_coords<T: Into<IBig>>(a: T, b: T) -> Self {
        QuadraticInteger {
            a: a.into(),
            b: b.into(),
            base: PhantomData,
        }
    }

    /// The coordinates `(a, b)` — the value is `a + b·β`.
    pub fn coords(&self) -> (&IBig, &IBig) {
        (&self.a, &self.b)
    }

    /// Whether the element is zero.
    pub fn is_zero(&self) -> bool {
        self.a.is_zero() && self.b.is_zero()
    }

    /// Whether the element is one.
    pub fn is_one(&self) -> bool {
        self.a.is_one() && self.b.is_zero()
    }

    /// The norm `N(a + b·β) = a·ā` — a nonnegative integer, positive-definite.
    pub fn norm(&self) -> UBig {
        B::norm_form(&self.a, &self.b)
    }

    /// The field conjugate `a + b·β̄`.
    pub fn conjugate(&self) -> Self {
        let (a, b) = B::conj_coords(&self.a, &self.b);
        QuadraticInteger {
            a,
            b,
            base: PhantomData,
        }
    }

    /// Whether the element is a unit (`N = 1`).
    pub fn is_unit(&self) -> bool {
        self.norm() == UBig::ONE
    }

    /// The `n`-th power by binary repeated multiplication (`n = 0` gives one) —
    /// the same exponent convention as [`QuadraticSurd::powi`](crate::QuadraticSurd::powi).
    pub fn powi(&self, n: usize) -> Self {
        let mut acc = Self::ONE;
        for i in (0..(usize::BITS - n.leading_zeros()) as usize).rev() {
            acc = acc.mul_ref(&acc);
            if (n >> i) & 1 == 1 {
                acc = acc.mul_ref(self);
            }
        }
        acc
    }

    /// The additive inverse.
    pub fn neg_ref(&self) -> Self {
        QuadraticInteger {
            a: -self.a.clone(),
            b: -self.b.clone(),
            base: PhantomData,
        }
    }

    /// The sum, coordinate-wise.
    pub fn add_ref(&self, other: &Self) -> Self {
        QuadraticInteger {
            a: &self.a + &other.a,
            b: &self.b + &other.b,
            base: PhantomData,
        }
    }

    /// The difference, coordinate-wise.
    pub fn sub_ref(&self, other: &Self) -> Self {
        QuadraticInteger {
            a: &self.a - &other.a,
            b: &self.b - &other.b,
            base: PhantomData,
        }
    }

    /// The product in the base's multiplication law.
    pub fn mul_ref(&self, other: &Self) -> Self {
        let (a, b) = B::mul_coords(&self.a, &self.b, &other.a, &other.b);
        QuadraticInteger {
            a,
            b,
            base: PhantomData,
        }
    }

    /// The remainder half of [`div_rem`](Self::div_rem).
    #[inline]
    #[track_caller]
    pub(crate) fn rem_ref(&self, rhs: &Self) -> Self {
        self.div_rem(rhs).1
    }

    /// **Euclidean division** by the four-floor-corner minimum-norm rule: the
    /// exact rational coordinates of `z·w̄/N(w)`, the four corners
    /// `(⌊x⌋ + ε, ⌊y⌋ + ε′)` for `ε, ε′ ∈ {0, 1}`, and the corner minimizing the residual
    /// norm `N(z − q·w)` — ties broken lexicographically on the corner (deterministic,
    /// and any tie member serves Euclid). For basis angles in `[60°, 120°]` — both
    /// shipped bases qualify — the minimum is within `N(w)/2 < N(w)` of the divisor.
    ///
    /// # Panics
    ///
    /// If `rhs` is zero.
    #[track_caller]
    pub fn div_rem(&self, rhs: &Self) -> (Self, Self) {
        assert!(!rhs.is_zero(), "QuadraticInteger: division by zero");
        let n = rhs.norm();
        let n_ibig = IBig::from(n);
        // z·w̄ over N(w): the exact rational coordinates of the quotient.
        let (ca, cb) = B::conj_coords(&rhs.a, &rhs.b);
        let (n1, n2) = B::mul_coords(&self.a, &self.b, &ca, &cb);
        let (fx, _) = floor_div_rem(n1, n_ibig.clone());
        let (fy, _) = floor_div_rem(n2, n_ibig);

        let corners_x = [fx.clone(), fx + IBig::ONE];
        let corners_y = [fy.clone(), fy + IBig::ONE];
        let mut best: Option<(UBig, IBig, IBig)> = None; // (residual norm, corner a, corner b)
        for corner_a in &corners_x {
            for corner_b in &corners_y {
                let (qa, qb) = B::mul_coords(corner_a, corner_b, &rhs.a, &rhs.b);
                let ra = &self.a - qa;
                let rb = &self.b - qb;
                let nr = B::norm_form(&ra, &rb);
                // Strictly better norms only: the first minimum in lexicographic corner
                // order is kept — the pinned tie rule.
                let better = match &best {
                    None => true,
                    Some((bn, _, _)) => nr < *bn,
                };
                if better {
                    best = Some((nr, corner_a.clone(), corner_b.clone()));
                }
            }
        }
        let (_, qa, qb) = best.expect("four corners are always evaluated");
        let q = QuadraticInteger {
            a: qa,
            b: qb,
            base: PhantomData,
        };
        let r = self.sub_ref(&q.mul_ref(rhs));
        if rhs.is_unit() {
            // The rational coordinates are integers: the exact corner exists and wins.
            debug_assert!(r.is_zero(), "division by a unit is exact");
        } else {
            debug_assert!(r.norm() < rhs.norm(), "Euclidean norm decrease failed");
        }
        (q, r)
    }

    /// The exact quotient, when `rhs` divides `self`.
    ///
    /// # Panics
    ///
    /// If `rhs` is zero or does not divide `self`.
    #[track_caller]
    pub fn div_exact(&self, rhs: &Self) -> Self {
        let (q, r) = self.div_rem(rhs);
        assert!(
            r.is_zero(),
            "QuadraticInteger: {self} is not divisible by {rhs}"
        );
        q
    }

    /// The greatest common divisor by Euclid's loop through [`div_rem`](Self::div_rem),
    /// the output rotated into the base's canonical sector (`gcd(0, 0) = 0`).
    pub fn gcd(&self, other: &Self) -> Self {
        let mut x = self.clone();
        let mut y = other.clone();
        while !y.is_zero() {
            let (_, r) = x.div_rem(&y);
            x = y;
            y = r;
        }
        x.to_canonical_unit()
    }

    /// The extended gcd `(g, s, t)` with `s·self + t·other == g` and `g` in the base's
    /// canonical sector — the [`gcd`](Self::gcd) contract, extended with Bézout
    /// cofactors (`gcd(0, 0)` is the zero triple).
    ///
    /// Extended Euclid tracks cofactors alongside the remainders of the same loop; the
    /// final rotation of `g` into the sector multiplies back into `s` and `t` (by a
    /// unit — the identity survives exactly).
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_quadratic::GaussianInt;
    ///
    /// let (g, s, t) = GaussianInt::new(1, 1).xgcd(&GaussianInt::new(2, 3));
    /// // The Bézout identity, checked directly.
    /// assert_eq!(&s * &GaussianInt::new(1, 1) + &t * &GaussianInt::new(2, 3), g);
    /// ```
    pub fn xgcd(&self, other: &Self) -> (Self, Self, Self) {
        let mut r0 = self.clone();
        let mut r1 = other.clone();
        let mut s0 = Self::ONE;
        let mut s1 = Self::ZERO;
        let mut t0 = Self::ZERO;
        let mut t1 = Self::ONE;
        while !r1.is_zero() {
            let (q, r2) = r0.div_rem(&r1);
            let s2 = s0.sub_ref(&q.mul_ref(&s1));
            let t2 = t0.sub_ref(&q.mul_ref(&t1));
            r0 = r1;
            r1 = r2;
            s0 = s1;
            s1 = s2;
            t0 = t1;
            t1 = t2;
        }
        if r0.is_zero() {
            return (r0, Self::ZERO, Self::ZERO);
        }
        // r0 = s0·z + t0·w; rotate g = u·r0 into the sector and push the unit u into
        // the cofactors: g = u·r0 = (u·s0)·z + (u·t0)·w.
        let g = r0.to_canonical_unit();
        let u = g.div_exact(&r0);
        (g, u.mul_ref(&s0), u.mul_ref(&t0))
    }

    /// The canonical associate: the unique element of the unit orbit lying in the base's
    /// canonical sector (zero is its own canonical self).
    pub fn to_canonical_unit(&self) -> Self {
        if self.is_zero() {
            return self.clone();
        }
        let mut best: Option<(IBig, IBig)> = None;
        for (a, b) in B::unit_orbit(&self.a, &self.b) {
            if B::in_canonical_sector(&a, &b) {
                // Exactly one orbit element qualifies (the sector contract).
                if best.replace((a, b)).is_some() {
                    debug_assert!(false, "canonical sector selected two orbit elements");
                }
            }
        }
        let (a, b) = best.expect("the sector contract: one canonical element per orbit");
        QuadraticInteger {
            a,
            b,
            base: PhantomData,
        }
    }

    /// Ring primality — the base's splitting classification.
    pub fn is_prime(&self) -> bool {
        B::coords_are_prime(&self.a, &self.b)
    }

    /// The canonical prime factorization `z = unit · ∏ πᵢ^{eᵢ}`, as `(unit, factors)`
    /// with every `πᵢ` a prime element in the base's canonical sector and the list
    /// sorted by `(N(π), a, b)` — deterministic, bit-identical across runs.
    ///
    /// The route: factor `N(z)` over ℤ; each rational prime classifies by
    /// the roots of β's minimal polynomial `x² − T·x − M` modulo `p` — *inert* (no
    /// root: `p` itself is the prime element, exponent halved since `N(p) = p²`),
    /// *ramified* (the double root: one prime element over `p`, exponent kept), or
    /// *split* (two roots: the conjugate pair over `p`, each found as the ring-gcd of
    /// `p` with `β − sᵢ`, the multiplicity distributed by exact trial division).
    ///
    /// `factor(0)` is `(ZERO, [])` (the zero "unit", empty product); a unit factors to
    /// itself with no primes.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_quadratic::GaussianInt;
    ///
    /// // 5 splits in ℤ[i] as (2+i)(2−i); the sector-canonical associates are 2+i and
    /// // its rotated twin 1+2i, and the quarter turn's unit folds in.
    /// let (u, f) = GaussianInt::from(5).factor();
    /// assert_eq!(u, GaussianInt::new(0, -1));
    /// assert_eq!(f, vec![(GaussianInt::new(1, 2), 1), (GaussianInt::new(2, 1), 1)]);
    ///
    /// // 2 ramifies: 2 = −i·(1+i)².
    /// let (u, f) = GaussianInt::from(2).factor();
    /// assert_eq!(u, GaussianInt::new(0, -1));
    /// assert_eq!(f, vec![(GaussianInt::new(1, 1), 2)]);
    /// ```
    pub fn factor(&self) -> (Self, Vec<(Self, u32)>) {
        if self.is_zero() {
            return (Self::ZERO, Vec::new());
        }
        if self.is_unit() {
            return (self.clone(), Vec::new());
        }
        let (t, m) = B::BETA_MINPOLY;
        let mut factors: Vec<(Self, u32)> = Vec::new();
        for (p, e) in crate::factor::factor_ubig(&self.norm()) {
            let p_el = QuadraticInteger {
                a: IBig::from(p.clone()),
                b: IBig::ZERO,
                base: PhantomData,
            };
            // The roots of x² − T·x − M mod p, in [0, p).
            match minpoly_roots_mod(t, m, &p) {
                None => {
                    // Inert: p is itself prime, N(p) = p² — the exponent must halve.
                    debug_assert!(e % 2 == 0, "inert prime with odd norm exponent");
                    factors.push((p_el, e / 2));
                }
                Some((s1, None)) => {
                    // Ramified: the one prime over p, N(π) = p, exponent kept.
                    let pi = p_el.gcd(&beta_minus::<B>(s1)).to_canonical_unit();
                    factors.push((pi, e));
                }
                Some((s1, Some(s2))) => {
                    // Split: the conjugate pair; the multiplicity of the first is
                    // measured by exact trial division, the second takes the rest.
                    let pi1 = p_el.gcd(&beta_minus::<B>(s1)).to_canonical_unit();
                    let pi2 = p_el.gcd(&beta_minus::<B>(s2)).to_canonical_unit();
                    debug_assert_ne!(pi1, pi2);
                    let mut e1 = 0u32;
                    let mut rest = self.clone();
                    while e1 < e {
                        let (q, r) = rest.div_rem(&pi1);
                        if !r.is_zero() {
                            break;
                        }
                        rest = q;
                        e1 += 1;
                    }
                    let e2 = e - e1;
                    if e1 > 0 {
                        factors.push((pi1, e1));
                    }
                    if e2 > 0 {
                        factors.push((pi2, e2));
                    }
                }
            }
        }
        // Canonical order: (norm, a, b) lexicographic.
        factors.sort_by(|x, y| (x.0.norm(), &x.0.a, &x.0.b).cmp(&(y.0.norm(), &y.0.a, &y.0.b)));
        // The unit is what the prime product leaves — exact division asserts the
        // reconstruction (and with it the exponent distribution) everywhere.
        let mut product = Self::ONE;
        for (pi, e) in &factors {
            debug_assert!(pi.is_prime(), "{pi} is not a prime element");
            debug_assert!(*pi == pi.to_canonical_unit(), "{pi} not canonical");
            for _ in 0..*e {
                product = product.mul_ref(pi);
            }
        }
        let unit = self.div_exact(&product);
        (unit, factors)
    }
}

/// The element `β − s` (the gcd's second argument of the splitting search).
fn beta_minus<B: QuadraticBase>(s: IBig) -> QuadraticInteger<B> {
    QuadraticInteger {
        a: -s,
        b: IBig::ONE,
        base: PhantomData,
    }
}

/// The roots of `x² − T·x − M ≡ 0 (mod p)`, reduced into `[0, p)`:
/// `None` when inert, `(s, None)` when ramified (the double root), `(s₁, Some(s₂))`
/// when split.
fn minpoly_roots_mod(t: i64, m: i64, p: &UBig) -> Option<(IBig, Option<IBig>)> {
    let p_ibig = IBig::from(p.clone());
    let reduce = |x: IBig| -> IBig {
        let r = x % &p_ibig;
        if r.sign() == dashu_base::Sign::Negative {
            r + &p_ibig
        } else {
            r
        }
    };
    let f_at = |x: i64| -> IBig {
        // x² − T·x − M over the machine-sized inputs, then reduced.
        reduce(IBig::from(x * x - t * x - m))
    };
    if *p == UBig::from(2u8) {
        // The two residues answer directly.
        return match (f_at(0), f_at(1)) {
            (r0, r1) if r0.is_zero() && r1.is_zero() => Some((IBig::ZERO, Some(IBig::ONE))),
            (r0, _) if r0.is_zero() => Some((IBig::ZERO, None)),
            (_, r1) if r1.is_zero() => Some((IBig::ONE, None)),
            _ => None,
        };
    }
    // Odd p: the discriminant decides (Tonelli–Shanks finds its root).
    let disc = reduce(IBig::from(t * t + 4 * m));
    let disc_ubig = disc.unsigned_abs();
    match crate::factor::jacobi_symbol(disc_ubig.clone(), p.clone()) {
        -1 => None,
        0 => {
            // The double root T/2 (p odd, so 2 is invertible).
            let inv2 = mod_pow_half(p);
            Some((reduce(IBig::from(t) * inv2), None))
        }
        1 => {
            let r = crate::factor::tonelli_shanks(&disc_ubig, p);
            let inv2 = mod_pow_half(p);
            let r_ibig = IBig::from(r);
            let s1 = reduce((IBig::from(t) + &r_ibig) * &inv2);
            let s2 = reduce((IBig::from(t) - &r_ibig) * inv2);
            debug_assert_ne!(s1, s2);
            Some((s1, Some(s2)))
        }
        _ => unreachable!("the Jacobi symbol is one of −1, 0, 1"),
    }
}

/// `2⁻¹ mod p` as an `IBig` (p odd): `(p + 1)/2`.
fn mod_pow_half(p: &UBig) -> IBig {
    IBig::from((p + UBig::from(1u8)) >> 1usize)
}

impl QuadraticInteger<crate::bases::Gaussian> {
    /// Constructs the Gaussian integer `re + im·i`.
    pub fn new<T: Into<IBig>>(re: T, im: T) -> Self {
        Self::from_coords(re, im)
    }

    /// The real coordinate.
    pub fn re(&self) -> &IBig {
        &self.a
    }

    /// The imaginary coordinate.
    pub fn im(&self) -> &IBig {
        &self.b
    }

    /// The unit `i`.
    pub const I: Self = QuadraticInteger {
        a: IBig::ZERO,
        b: IBig::ONE,
        base: PhantomData,
    };

    /// Exact multiplication by `i` — a quarter turn, no division.
    pub fn mul_i(&self) -> Self {
        // (a + b·i)·i = −b + a·i
        Self::from_coords(-self.b.clone(), self.a.clone())
    }

    /// Exact division by `i` — multiplication by `−i`.
    pub fn div_i(&self) -> Self {
        // (a + b·i)·(−i) = b − a·i
        Self::from_coords(self.b.clone(), -self.a.clone())
    }
}

impl QuadraticInteger<crate::bases::Eisenstein> {
    /// Constructs the Eisenstein integer `a + b·ω`.
    pub fn new<T: Into<IBig>>(a: T, b: T) -> Self {
        Self::from_coords(a, b)
    }

    /// The unit `ω` = (−1 + √−3)/2.
    pub const OMEGA: Self = QuadraticInteger {
        a: IBig::ZERO,
        b: IBig::ONE,
        base: PhantomData,
    };

    /// The unit `ω²` = −1 − ω.
    pub const OMEGA2: Self = QuadraticInteger {
        a: IBig::NEG_ONE,
        b: IBig::NEG_ONE,
        base: PhantomData,
    };

    /// Exact multiplication by `ω` — a sixth of a turn, no division.
    pub fn mul_omega(&self) -> Self {
        // (a + b·ω)·ω = −b + (a − b)·ω
        Self::from_coords(-self.b.clone(), &self.a - &self.b)
    }

    /// Exact division by `ω` — multiplication by `ω²`.
    pub fn div_omega(&self) -> Self {
        // (a + b·ω)·ω² = (b − a) − a·ω
        Self::from_coords(&self.b - &self.a, -self.a.clone())
    }
}

impl QuadraticInteger<crate::bases::SqrtNeg2> {
    /// Constructs the ℤ\[√−2\] integer `a + b·√−2`.
    pub fn new<T: Into<IBig>>(a: T, b: T) -> Self {
        Self::from_coords(a, b)
    }

    /// The basis element `√−2` — norm 2, **not** a unit in this ring (unlike `i`/`ω`
    /// in their bases; `2 = −(√−2)²` ramifies).
    pub const SQRT_NEG2: Self = QuadraticInteger {
        a: IBig::ZERO,
        b: IBig::ONE,
        base: PhantomData,
    };
}

impl QuadraticInteger<crate::bases::Tau7> {
    /// Constructs the ℤ\[τ₇\] integer `a + b·τ₇` with `τ₇ = (1 + √−7)/2` — the
    /// half-integral basis of the discriminant −7.
    pub fn new<T: Into<IBig>>(a: T, b: T) -> Self {
        Self::from_coords(a, b)
    }

    /// The basis element `τ₇` — norm 2 (`2 = τ₇·τ̄₇` splits), not a unit.
    pub const TAU7: Self = QuadraticInteger {
        a: IBig::ZERO,
        b: IBig::ONE,
        base: PhantomData,
    };
}

impl QuadraticInteger<crate::bases::Tau11> {
    /// Constructs the ℤ\[τ₁₁\] integer `a + b·τ₁₁` with `τ₁₁ = (1 + √−11)/2` — the
    /// half-integral basis of the discriminant −11.
    pub fn new<T: Into<IBig>>(a: T, b: T) -> Self {
        Self::from_coords(a, b)
    }

    /// The basis element `τ₁₁` — norm 3 (`3 = τ₁₁·τ̄₁₁` splits), not a unit.
    pub const TAU11: Self = QuadraticInteger {
        a: IBig::ZERO,
        b: IBig::ONE,
        base: PhantomData,
    };
}

impl<B: QuadraticBase> AsRef<QuadraticInteger<B>> for QuadraticInteger<B> {
    #[inline]
    fn as_ref(&self) -> &QuadraticInteger<B> {
        self
    }
}

/// The binary operator matrix for a base: both `&QuadraticInteger<B>` and owned left
/// operands, either form on the right.
macro_rules! impl_binop {
    ($trait:ident, $method:ident, $kernel:ident) => {
        impl<B: QuadraticBase, T: AsRef<QuadraticInteger<B>>> $trait<T> for &QuadraticInteger<B> {
            type Output = QuadraticInteger<B>;
            #[inline]
            fn $method(self, rhs: T) -> QuadraticInteger<B> {
                self.$kernel(rhs.as_ref())
            }
        }
        impl<B: QuadraticBase, T: AsRef<QuadraticInteger<B>>> $trait<T> for QuadraticInteger<B> {
            type Output = QuadraticInteger<B>;
            #[inline]
            fn $method(self, rhs: T) -> QuadraticInteger<B> {
                self.$kernel(rhs.as_ref())
            }
        }
    };
}

impl_binop!(Add, add, add_ref);
impl_binop!(Sub, sub, sub_ref);
impl_binop!(Mul, mul, mul_ref);
impl_binop!(Rem, rem, rem_ref);

/// The compound-assign forms (the `Ring` tier's supertraits): one generic impl per
/// operator covers both owned and reference right operands.
macro_rules! impl_assign {
    ($trait:ident, $method:ident, $kernel:ident) => {
        impl<B: QuadraticBase, T: AsRef<QuadraticInteger<B>>> $trait<T> for QuadraticInteger<B> {
            #[inline]
            fn $method(&mut self, rhs: T) {
                *self = self.$kernel(rhs.as_ref());
            }
        }
    };
}

impl_assign!(AddAssign, add_assign, add_ref);
impl_assign!(SubAssign, sub_assign, sub_ref);
impl_assign!(MulAssign, mul_assign, mul_ref);

impl<B: QuadraticBase> core::ops::Neg for QuadraticInteger<B> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.neg_ref()
    }
}

impl<B: QuadraticBase> core::ops::Neg for &QuadraticInteger<B> {
    type Output = QuadraticInteger<B>;
    #[inline]
    fn neg(self) -> QuadraticInteger<B> {
        self.neg_ref()
    }
}

impl<B: QuadraticBase, T: Into<IBig>> From<T> for QuadraticInteger<B> {
    #[inline]
    fn from(n: T) -> Self {
        QuadraticInteger {
            a: n.into(),
            b: IBig::ZERO,
            base: PhantomData,
        }
    }
}

/// The error produced by `QuadraticInteger`'s `FromStr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParseQuadraticIntegerError;

impl core::fmt::Display for ParseQuadraticIntegerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "malformed quadratic integer (expected forms like `3`, `i`, `2i`, `3+4i`)"
        )
    }
}

impl std::error::Error for ParseQuadraticIntegerError {}

impl<B: QuadraticBase> FromStr for QuadraticInteger<B> {
    type Err = ParseQuadraticIntegerError;

    /// Parses the `Display` notation of the base: `a`, `b·β` (`i`, `2i`, `-3i`) and the
    /// sums `a ± b·β` with the unit coefficient spelled bare (`3+i`, `3-i`, `3+4i`).
    /// At most one rational and one `β` term — `3+4` is malformed, not `7`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let mut rest = s.trim();
        let mut a = IBig::ZERO;
        let mut b = IBig::ZERO;
        let (mut rational_terms, mut beta_terms) = (0usize, 0usize);

        while !rest.is_empty() {
            rest = rest.trim_start();
            if rest.is_empty() {
                break;
            }
            let (sign, tail) = match rest.strip_prefix('-') {
                Some(t) => (IBig::from(-1i8), t),
                None => match rest.strip_prefix('+') {
                    Some(t) => (IBig::ONE, t),
                    None => (IBig::ONE, rest),
                },
            };
            if tail.starts_with(['+', '-']) || tail.is_empty() {
                return Err(ParseQuadraticIntegerError);
            }
            if let Some(after) = tail.strip_prefix(B::SYMBOL) {
                // Bare symbol: the unit coefficient, sign already consumed.
                b += sign;
                beta_terms += 1;
                rest = after;
                continue;
            }
            let digits_len = tail.chars().take_while(|c| c.is_ascii_digit()).count();
            if digits_len == 0 {
                return Err(ParseQuadraticIntegerError);
            }
            let (num, after) = tail.split_at(digits_len);
            let num: IBig = num.parse().map_err(|_| ParseQuadraticIntegerError)?;
            match after.strip_prefix(B::SYMBOL) {
                Some(after_sym) => {
                    b += sign * num;
                    beta_terms += 1;
                    rest = after_sym;
                }
                None => {
                    a += sign * num;
                    rational_terms += 1;
                    rest = after;
                }
            }
        }
        if rational_terms > 1 || beta_terms > 1 || (rational_terms == 0 && beta_terms == 0) {
            return Err(ParseQuadraticIntegerError);
        }
        Ok(QuadraticInteger {
            a,
            b,
            base: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bases::{Gaussian, int_is_prime};
    use crate::surd::tests::SeededStream;
    use dashu_base::Sign;
    use dashu_macros::ibig;

    type G = QuadraticInteger<Gaussian>;

    #[test]
    fn arithmetic_basics() {
        // (3 + 4i)(3 − 4i) = 25.
        let z = G::new(3, 4);
        assert_eq!(&z * &z.conjugate(), G::from(25));
        assert_eq!(z.norm(), UBig::from(25u8));
        // (1 + i)² = 2i.
        let w = G::new(1, 1);
        assert_eq!(&w * &w, G::new(0, 2));
        // Coordinate ops and the operator matrix.
        assert_eq!(&z + G::new(1, -1), G::new(4, 3));
        assert_eq!(&z - G::new(3, 4), G::ZERO);
        assert_eq!(z.clone() * G::new(0, 1), z.mul_i());
        assert_eq!(-&z, G::new(-3, -4));
        // Units.
        assert!(G::I.is_unit());
        assert!(G::ONE.is_unit());
        assert!(!z.is_unit());
        assert_eq!(z.mul_i().div_i(), z);
        assert_eq!(z.mul_i(), G::new(-4, 3));
        // From primitives and consts.
        assert_eq!(G::from(-7), G::new(-7, 0));
        assert_eq!(G::from(2u8), G::new(2, 0));
        assert!(G::ZERO.is_zero());
        assert!(G::ONE.is_one());
        assert_eq!(z.re(), &ibig!(3));
        assert_eq!(z.im(), &ibig!(4));
    }

    #[test]
    fn division_the_tie_vector() {
        // The worked vector: (3+4i)/(1+i) ties at N(r) = 1 across all four corners;
        // the lexicographic pick is q = 3, r = i.
        let z = G::new(3, 4);
        let w = G::new(1, 1);
        let (q, r) = z.div_rem(&w);
        assert_eq!((q, r), (G::new(3, 0), G::new(0, 1)));
        // Exact division goes through clean.
        assert_eq!(G::new(0, 2).div_exact(&G::new(1, 1)), G::new(1, 1));
        // Division by a unit is exact with zero remainder (z/i = z·(−i)).
        let (q, r) = z.div_rem(&G::I);
        assert_eq!((q, r), (z.div_i(), G::ZERO));
        // Rem operator and div-by-zero panic.
        assert_eq!(&z % &w, G::new(0, 1));
        assert!(std::panic::catch_unwind(|| z.div_rem(&G::ZERO)).is_err());
        assert!(std::panic::catch_unwind(|| G::new(1, 0).div_exact(&G::new(2, 0))).is_err());
    }

    #[test]
    fn norm_decrease_on_seeded_pairs() {
        let mut rng = SeededStream::new(0x6A55);
        for _ in 0..300 {
            let x = G::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
            let y = G::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
            if y.is_zero() {
                continue;
            }
            let (q, r) = x.div_rem(&y);
            // The Euclidean property itself, and the identity z = q·w + r.
            assert!(
                r.norm() < y.norm(),
                "{x} / {y}: N(r) = {} !< N(w) = {}",
                r.norm(),
                y.norm()
            );
            assert_eq!(&q * &y + &r, x);
        }
    }

    #[test]
    fn gcd_canonical_and_dividing() {
        // Associates: gcd(3+4i, 4−3i) = 3+4i (already canonical).
        let z = G::new(3, 4);
        assert_eq!(z.gcd(&G::new(4, -3)), z);
        // gcd(2, 1+i) = 1+i (2 ramifies); the sector output satisfies a > 0, b ≥ 0.
        let g = G::new(2, 0).gcd(&G::new(1, 1));
        assert_eq!(g, G::new(1, 1));
        // 2 divides 2i exactly (quotient i), so their gcd is the canonical 2.
        assert_eq!(G::new(0, 2).gcd(&G::new(2, 0)), G::new(2, 0));
        // gcd(0, 0) = 0; gcd(z, 0) = the canonical z.
        assert_eq!(G::ZERO.gcd(&G::ZERO), G::ZERO);
        assert_eq!(G::new(-3, -4).gcd(&G::ZERO), G::new(3, 4));
        // Seeded: g divides both inputs, sits in the canonical sector, and associates
        // of the same elements agree.
        let mut rng = SeededStream::new(0x6C6F);
        for _ in 0..100 {
            let x = G::new(rng.next_i64(30) - 15, rng.next_i64(30) - 15);
            let y = G::new(rng.next_i64(30) - 15, rng.next_i64(30) - 15);
            if x.is_zero() || y.is_zero() {
                continue;
            }
            let g = x.gcd(&y);
            assert!(x.div_rem(&g).1.is_zero(), "{g} does not divide {x}");
            assert!(y.div_rem(&g).1.is_zero(), "{g} does not divide {y}");
            let (ga, gb) = g.coords();
            assert!(ga.sign() == Sign::Positive && gb.sign() != Sign::Negative);
            assert_eq!(x.mul_i().gcd(&y.mul_i().mul_i()), g);
        }
    }

    /// The generic factorization battery: reconstruction, primality and canonicity of
    /// every factor, the (norm, a, b) order, double-run bit-identity, and the norm
    /// factorization matching `factor_ubig(N(z))` prime-for-prime.
    fn factor_battery<B: QuadraticBase>(z: &QuadraticInteger<B>) {
        let (u, f) = z.factor();
        let (u2, f2) = z.factor();
        assert_eq!(u, u2);
        assert_eq!(f, f2, "factorization is not deterministic for {z}");
        let mut prod = u.clone();
        let mut norm_primes: Vec<UBig> = Vec::new();
        for (pi, e) in &f {
            assert!(pi.is_prime(), "{pi} (of {z}) is not prime");
            assert_eq!(
                *pi,
                pi.to_canonical_unit(),
                "{pi} not in the canonical sector"
            );
            for _ in 0..*e {
                prod = prod.mul_ref(pi);
                norm_primes.push(pi.norm());
            }
        }
        assert_eq!(prod, *z, "factor-back multiplication failed for {z}");
        for w in f.windows(2) {
            assert!(
                (w[0].0.norm(), &w[0].0.a, &w[0].0.b) < (w[1].0.norm(), &w[1].0.a, &w[1].0.b),
                "factors out of canonical order for {z}"
            );
        }
        // The factors' norms multiply back to N(z) (an inert rational prime enters as
        // one element of norm p², a split pair as two of norm p).
        let mut norm_product = UBig::ONE;
        for n in &norm_primes {
            norm_product *= n;
        }
        assert_eq!(norm_product, z.norm(), "factor norms disagree with N({z})");
    }

    #[test]
    fn factor_classification_tables() {
        // ℤ[i]: 2 ramified (−i·(1+i)²), 3 inert, 5 split with the folded unit.
        let (u, f) = G::from(2).factor();
        assert_eq!((u, f), (G::new(0, -1), vec![(G::new(1, 1), 2)]));
        let (u, f) = G::from(3).factor();
        assert_eq!((u, f), (G::ONE, vec![(G::from(3), 1)]));
        let (u, f) = G::from(5).factor();
        assert_eq!(u, G::new(0, -1));
        assert_eq!(f, vec![(G::new(1, 2), 1), (G::new(2, 1), 1)]);
        // 25 keeps the split pair with doubled exponents; the unit squares: −i² = −1.
        let (u, f) = G::from(25).factor();
        assert_eq!(u, G::ONE.mul_i().mul_i()); // (−i)² = −1
        assert_eq!(f, vec![(G::new(1, 2), 2), (G::new(2, 1), 2)]);

        // ℤ[ω]: 2 and 5 are inert primes (the element itself, unit ONE); 3 ramifies
        // (the canonical associate of 1−ω is 2+ω); 7 splits ((3+ω)(2−ω)).
        let (u, f) = crate::EisensteinInt::from(2).factor();
        assert_eq!(
            (u, f),
            (
                crate::EisensteinInt::ONE,
                vec![(crate::EisensteinInt::from(2), 1)]
            )
        );
        let (_, f) = crate::EisensteinInt::from(3).factor();
        assert_eq!(f, vec![(crate::EisensteinInt::new(2, 1), 2)]); // ramified
        let (_, f) = crate::EisensteinInt::from(7).factor();
        assert_eq!(f.len(), 2); // split pair over 7

        // ℤ[τ₇]: 2 splits as τ·τ̄ (both already canonical, τ first by the a-order).
        let (u, f) = crate::Tau7Int::from(2).factor();
        assert_eq!(u, crate::Tau7Int::ONE);
        assert_eq!(
            f,
            vec![
                (crate::Tau7Int::new(0, 1), 1),
                (crate::Tau7Int::new(1, -1), 1)
            ]
        );
        // 7 ramifies: 7 = −(2τ₇−1)², canonical associate 1−2τ₇.
        let (_, f) = crate::Tau7Int::from(7).factor();
        assert_eq!(f, vec![(crate::Tau7Int::new(1, -2), 2)]);
        // 3 is inert here (the τ₇ contrast with ℤ[i]'s split 3 and ℤ[ω]'s ramified 3).
        let (u, f) = crate::Tau7Int::from(3).factor();
        assert_eq!(u, crate::Tau7Int::ONE);
        assert_eq!(f, vec![(crate::Tau7Int::from(3), 1)]);

        // ℤ[τ₁₁]: 2 inert, 3 splits (3 = τ₁₁·τ̄₁₁), 11 ramifies.
        let (u, f) = crate::Tau11Int::from(2).factor();
        assert_eq!(u, crate::Tau11Int::ONE);
        assert_eq!(f, vec![(crate::Tau11Int::from(2), 1)]);
        let (u, f) = crate::Tau11Int::from(3).factor();
        assert_eq!(u, crate::Tau11Int::ONE);
        assert_eq!(
            f,
            vec![
                (crate::Tau11Int::new(0, 1), 1),
                (crate::Tau11Int::new(1, -1), 1)
            ]
        );
        let (_, f) = crate::Tau11Int::from(11).factor();
        assert_eq!(f, vec![(crate::Tau11Int::new(1, -2), 2)]);

        // ℤ[√−2]: 2 ramifies (2 = −β², canonical β = (0,1)); 3 splits ((1+β)(1−β));
        // 5 inert.
        let (u, f) = crate::SqrtNeg2Int::from(2).factor();
        assert_eq!(u, crate::SqrtNeg2Int::from(-1));
        assert_eq!(f, vec![(crate::SqrtNeg2Int::new(0, 1), 2)]);
        let (u, f) = crate::SqrtNeg2Int::from(3).factor();
        assert_eq!(u, crate::SqrtNeg2Int::ONE);
        assert_eq!(
            f,
            vec![
                (crate::SqrtNeg2Int::new(1, -1), 1),
                (crate::SqrtNeg2Int::new(1, 1), 1)
            ]
        );
        let (u, f) = crate::SqrtNeg2Int::from(5).factor();
        assert_eq!(u, crate::SqrtNeg2Int::ONE);
        assert_eq!(f, vec![(crate::SqrtNeg2Int::from(5), 1)]);

        // Degenerate shapes: zero and every unit.
        assert_eq!(G::ZERO.factor(), (G::ZERO, vec![]));
        for u in [G::ONE, -&G::ONE, G::I, G::I.mul_i().neg_ref()] {
            assert_eq!(u.factor(), (u, vec![]));
        }
    }

    #[test]
    fn factor_seeded_all_five_rings() {
        let mut rng = SeededStream::new(0xFAC7);
        for _ in 0..40 {
            let g = G::new(rng.next_i64(24) - 12, rng.next_i64(24) - 12);
            if !g.is_zero() {
                factor_battery(&g);
            }
            let e = crate::EisensteinInt::new(rng.next_i64(24) - 12, rng.next_i64(24) - 12);
            if !e.is_zero() {
                factor_battery(&e);
            }
            let n2 = crate::SqrtNeg2Int::new(rng.next_i64(24) - 12, rng.next_i64(24) - 12);
            if !n2.is_zero() {
                factor_battery(&n2);
            }
            let t7 = crate::Tau7Int::new(rng.next_i64(24) - 12, rng.next_i64(24) - 12);
            if !t7.is_zero() {
                factor_battery(&t7);
            }
            let t11 = crate::Tau11Int::new(rng.next_i64(24) - 12, rng.next_i64(24) - 12);
            if !t11.is_zero() {
                factor_battery(&t11);
            }
        }
    }

    #[test]
    fn xgcd_bezout_identity_seeded() {
        // s·z + t·w = g, g canonical and equal to the plain gcd — over both classic
        // rings and one P1 base (the generic machinery's proof).
        let mut rng = SeededStream::new(0xBE20);
        for _ in 0..100 {
            let x = G::new(rng.next_i64(20) - 10, rng.next_i64(20) - 10);
            let y = G::new(rng.next_i64(20) - 10, rng.next_i64(20) - 10);
            if x.is_zero() && y.is_zero() {
                continue;
            }
            let (g, s, t) = x.xgcd(&y);
            assert_eq!(&s * &x + &t * &y, g, "Bézout failed for {x}, {y}");
            assert_eq!(g, x.gcd(&y));
            let (ga, gb) = g.coords();
            assert!(*ga > IBig::ZERO && *gb >= IBig::ZERO);
        }
        // A pinned coprime pair.
        let (g, s, t) = G::new(1, 1).xgcd(&G::new(2, 3));
        assert_eq!(&s * &G::new(1, 1) + &t * &G::new(2, 3), g);
        assert_eq!(g, G::ONE); // 1+i and 2+3i are coprime
        // Degenerate shapes.
        let (g, s, t) = G::new(3, 4).xgcd(&G::ZERO);
        assert_eq!(&s * &G::new(3, 4), g); // g = canonical(3+4i), identity intact
        assert!(t.is_zero()); // the zero operand contributes nothing
        let (g, s, t) = G::ZERO.xgcd(&G::ZERO);
        assert!(g.is_zero() && s.is_zero() && t.is_zero());

        // The hexagonal ring and τ₇ — the same generic loop.
        for _ in 0..60 {
            let x = crate::EisensteinInt::new(rng.next_i64(16) - 8, rng.next_i64(16) - 8);
            let y = crate::EisensteinInt::new(rng.next_i64(16) - 8, rng.next_i64(16) - 8);
            if x.is_zero() || y.is_zero() {
                continue;
            }
            let (g, s, t) = x.xgcd(&y);
            assert_eq!(&s * &x + &t * &y, g);
            assert_eq!(g, x.gcd(&y));
        }
        for _ in 0..60 {
            let x = crate::Tau7Int::new(rng.next_i64(16) - 8, rng.next_i64(16) - 8);
            let y = crate::Tau7Int::new(rng.next_i64(16) - 8, rng.next_i64(16) - 8);
            if x.is_zero() || y.is_zero() {
                continue;
            }
            let (g, s, t) = x.xgcd(&y);
            assert_eq!(&s * &x + &t * &y, g);
            assert_eq!(g, x.gcd(&y));
            let (ga, gb) = g.coords();
            assert!(*ga > IBig::ZERO || (ga.is_zero() && *gb > IBig::ZERO));
        }
    }

    #[test]
    fn canonical_sector_selects_exactly_one() {
        // Over full unit orbits (seeded enumeration), the sector predicate
        // a > 0, b ≥ 0 hits exactly one element — the canonical-unit contract. The earlier
        // trait-analysis sketch (0 ≤ im < re) could not reach 2+3i at all; here the
        // orbit {2+3i, −3+2i, −2−3i, 3−2i} yields its already-canonical self.
        let mut rng = SeededStream::new(0x0B17);
        for _ in 0..200 {
            let a = rng.next_i64(30) - 15;
            let b = rng.next_i64(30) - 15;
            let orbit = <Gaussian as QuadraticBase>::unit_orbit(&IBig::from(a), &IBig::from(b));
            let hits: Vec<_> = orbit
                .iter()
                .filter(|(x, y)| <Gaussian as QuadraticBase>::in_canonical_sector(x, y))
                .collect();
            if a == 0 && b == 0 {
                assert!(hits.is_empty());
            } else {
                assert_eq!(hits.len(), 1, "orbit of ({a}, {b}): {hits:?}");
                let z = G::new(a, b);
                assert_eq!(z.to_canonical_unit().coords(), (&hits[0].0, &hits[0].1));
            }
        }
        // The sketch's counterexample and its orbit rotations.
        assert_eq!(G::new(2, 3).to_canonical_unit(), G::new(2, 3));
        assert_eq!(G::new(-2, -3).to_canonical_unit(), G::new(2, 3));
        assert_eq!(G::new(-3, 2).to_canonical_unit(), G::new(2, 3));
        assert_eq!(G::new(3, -2).to_canonical_unit(), G::new(2, 3));
        // A negative-b coordinate canonicalizes by quarter-turn.
        assert_eq!(G::new(3, -4).to_canonical_unit(), G::new(4, 3));
    }

    #[test]
    fn primality_classification() {
        // The Gaussian primality table.
        assert!(G::new(1, 1).is_prime()); // 1+i, N = 2 (ramified)
        assert!(!G::new(2, 0).is_prime()); // 2 = −i(1+i)²
        assert!(G::new(3, 0).is_prime()); // inert, 3 ≡ 3 (mod 4)
        assert!(G::new(2, 1).is_prime()); // N = 5 (split)
        assert!(!G::new(5, 0).is_prime()); // 5 = (2+i)(2−i)
        assert!(G::new(0, 3).is_prime()); // the inert line on the other axis
        assert!(!G::new(1, 0).is_prime()); // units are not prime
        assert!(!G::I.is_prime());
        assert!(!G::ZERO.is_prime());
        assert!(G::new(4, 1).is_prime()); // N = 17
        assert!(!G::new(3, 3).is_prime()); // N = 18
        assert!(!G::new(6, 0).is_prime());
        assert!(G::new(7, 0).is_prime()); // 7 ≡ 3 (mod 4)
        // Negative associates of inert primes are prime (the residue reads the magnitude).
        assert!(G::new(-3, 0).is_prime());
        assert!(G::new(0, -3).is_prime());
        assert!(!G::new(-5, 0).is_prime()); // 5 ≡ 1 (mod 4): split, its associate isn't prime
    }

    #[test]
    fn notation_round_trips() {
        for (z, text) in [
            (G::new(3, 4), "3+4i"),
            (G::new(3, -4), "3-4i"),
            (G::new(0, 1), "i"),
            (G::new(0, -1), "-i"),
            (G::new(0, 2), "2i"),
            (G::new(5, 0), "5"),
            (G::new(-5, 0), "-5"),
            (G::new(-3, -2), "-3-2i"),
            (G::new(1, 1), "1+i"),
            (G::new(1, -1), "1-i"),
            (G::ZERO, "0"),
        ] {
            assert_eq!(z.to_string(), text);
            assert_eq!(text.parse::<G>().unwrap(), z, "{text}");
        }
        assert!("".parse::<G>().is_err());
        assert!("3+".parse::<G>().is_err());
        assert!("j".parse::<G>().is_err());
        assert!("3+4".parse::<G>().is_err());
        assert!("3 4".parse::<G>().is_err());
        assert!("--3".parse::<G>().is_err());
        assert!("i+i".parse::<G>().is_err());
    }

    #[test]
    fn int_is_prime_table() {
        assert!(!int_is_prime(&UBig::from(0u8)));
        assert!(!int_is_prime(&UBig::from(1u8)));
        assert!(int_is_prime(&UBig::from(2u8)));
        assert!(int_is_prime(&UBig::from(3u8)));
        assert!(!int_is_prime(&UBig::from(4u8)));
        assert!(int_is_prime(&UBig::from(97u8)));
        assert!(!int_is_prime(&UBig::from(91u8))); // 7·13
        assert!(int_is_prime(&UBig::from(1000003u32)));
        assert!(!int_is_prime(&UBig::from(1000007u32))); // 29·34483
    }

    #[test]
    fn euclid_reaches_one_on_coprimes() {
        // Coprime inputs drive the Euclid loop all the way to a unit; the canonical
        // unit is then ONE (norm 1, b = 0 in the sector).
        let mut rng = SeededStream::new(0xC0DE5);
        let mut coprimes = 0;
        for _ in 0..100 {
            let x = G::new(rng.next_i64(20) - 10, rng.next_i64(20) - 10);
            let y = G::new(rng.next_i64(20) - 10, rng.next_i64(20) - 10);
            if x.is_zero() || y.is_zero() {
                continue;
            }
            let g = x.gcd(&y);
            if g == G::ONE {
                coprimes += 1;
            }
        }
        assert!(coprimes > 10, "only {coprimes} coprime pairs");
    }

    #[cfg(test)]
    mod eisenstein {
        use super::super::*;
        use crate::bases::Eisenstein;
        use crate::surd::tests::SeededStream;

        type E = QuadraticInteger<Eisenstein>;

        #[test]
        fn arithmetic_and_units() {
            // (3+ω)(2−ω) = 7 exactly — the split of the rational 7.
            let u = E::new(3, 1);
            let v = E::new(2, -1);
            assert_eq!(&u * &v, E::new(7, 0));
            assert_eq!(u.norm(), UBig::from(7u8));
            // The norm identity a·ā = N.
            assert_eq!(&u * &u.conjugate(), E::from(7));
            assert_eq!(u.conjugate(), E::new(2, -1)); // 3+ω and 2−ω are conjugates!
            // Units: six of them; ω³ = 1.
            assert!(E::OMEGA.is_unit());
            assert!(E::OMEGA2.is_unit());
            assert!(E::ONE.is_unit());
            assert_eq!(E::OMEGA.mul_omega().mul_omega(), E::ONE); // ω·ω = ω², ω²·ω = 1
            assert_eq!(E::OMEGA.mul_omega(), E::OMEGA2);
            assert_eq!(E::new(5, 2).mul_omega().div_omega(), E::new(5, 2));
            assert_eq!(E::new(5, 2).mul_omega(), E::new(-2, 3));
            // The appendix canonicalization: 2−ω ↦ 3+2ω.
            assert_eq!(E::new(2, -1).to_canonical_unit(), E::new(3, 2));
        }

        #[test]
        fn hexagon_rounding_the_tie_vector() {
            // The worked vector: (3+ω)/(1−ω) = (5+4ω)/3 — a three-way tie at
            // N(r) = 1 < N(1−ω) = 3; the lexicographic pick is q = 1+ω.
            let z = E::new(3, 1);
            let w = E::new(1, -1);
            let (q, r) = z.div_rem(&w);
            assert_eq!((q, r), (E::new(1, 1), E::new(1, 0)));
        }

        #[test]
        fn norm_decrease_on_seeded_pairs() {
            let mut rng = SeededStream::new(0xE15E);
            for _ in 0..300 {
                let x = E::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
                let y = E::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
                if y.is_zero() {
                    continue;
                }
                let (q, r) = x.div_rem(&y);
                assert!(
                    r.norm() < y.norm(),
                    "{x} / {y}: N(r) = {} !< N(w) = {}",
                    r.norm(),
                    y.norm()
                );
                assert_eq!(&q * &y + &r, x);
            }
        }

        #[test]
        fn canonical_sector_selects_exactly_one() {
            // Over full six-element orbits (seeded), a > b ≥ 0 hits exactly one element —
            // including the boundary: the orbit of 1 contains 1+ω on the open edge,
            // excluded by a > b.
            let mut rng = SeededStream::new(0x0E55);
            for _ in 0..200 {
                let a = rng.next_i64(30) - 15;
                let b = rng.next_i64(30) - 15;
                let orbit =
                    <Eisenstein as QuadraticBase>::unit_orbit(&IBig::from(a), &IBig::from(b));
                let hits: Vec<_> = orbit
                    .iter()
                    .filter(|(x, y)| <Eisenstein as QuadraticBase>::in_canonical_sector(x, y))
                    .collect();
                if a == 0 && b == 0 {
                    assert!(hits.is_empty());
                } else {
                    assert_eq!(hits.len(), 1, "orbit of ({a}, {b}): {hits:?}");
                    let z = E::new(a, b);
                    assert_eq!(z.to_canonical_unit().coords(), (&hits[0].0, &hits[0].1));
                }
            }
            // The orbit of 1: {1, ω, ω², −1, −ω, −ω²}; only 1 satisfies a > b ≥ 0.
            assert_eq!(E::OMEGA.to_canonical_unit(), E::ONE);
            assert_eq!(E::OMEGA2.to_canonical_unit(), E::ONE);
            // 1+ω = −ω² is itself a unit: its canonical associate is 1.
            assert_eq!(E::new(1, 1).to_canonical_unit(), E::ONE);
        }

        #[test]
        fn gcd_machine_room() {
            // The rational 7 splits: gcd(7, 3+ω) = 3+ω (canonical), and the two factors
            // are coprime.
            let u = E::new(3, 1);
            let v = E::new(2, -1);
            assert_eq!(E::new(7, 0).gcd(&u), u);
            assert_eq!(u.gcd(&v), E::ONE);
            assert_eq!(E::ZERO.gcd(&E::ZERO), E::ZERO);
            // Seeded: divides both, in the sector, associates agree.
            let mut rng = SeededStream::new(0x6CD6);
            for _ in 0..100 {
                let x = E::new(rng.next_i64(25) - 12, rng.next_i64(25) - 12);
                let y = E::new(rng.next_i64(25) - 12, rng.next_i64(25) - 12);
                if x.is_zero() || y.is_zero() {
                    continue;
                }
                let g = x.gcd(&y);
                assert!(x.div_rem(&g).1.is_zero());
                assert!(y.div_rem(&g).1.is_zero());
                let (ga, gb) = g.coords();
                assert!(*ga > *gb && *gb >= IBig::ZERO);
                assert_eq!(x.mul_omega().gcd(&y.mul_omega().mul_omega()), g);
            }
        }

        #[test]
        fn primality_classification() {
            // The Eisenstein primality table — the mod-3 contrast with Gaussian.
            assert!(E::new(1, -1).is_prime()); // 1−ω, N = 3 (ramified)
            assert!(E::new(2, 0).is_prime()); // 2 ≡ 2 (mod 3): inert — a prime here!
            assert!(E::new(3, 1).is_prime()); // N = 7 (split)
            assert!(E::new(5, 0).is_prime()); // 5 ≡ 2 (mod 3): inert
            assert!(!E::new(7, 0).is_prime()); // 7 = (3+ω)(2−ω)
            assert!(!E::new(1, 0).is_prime()); // units
            assert!(!E::new(1, 1).is_prime()); // 1+ω = −ω², a unit
            assert!(!E::ZERO.is_prime());
            assert!(E::new(0, 2).is_prime()); // the inert line a = 0
            assert!(E::new(2, 2).is_prime()); // the inert line a = b (2·(1+ω))
            assert!(E::new(-2, 0).is_prime()); // the negative associate of the inert 2
            assert!(!E::new(3, 0).is_prime()); // 3 ramifies
            assert!(!E::new(6, 0).is_prime());
            assert!(E::new(4, 1).is_prime()); // N = 16 − 4 + 1 = 13 (split)
            assert!(E::new(5, 2).is_prime()); // N = 25 − 10 + 4 = 19, an ordinary prime
        }

        #[test]
        fn notation_round_trips() {
            for (z, text) in [
                (E::new(3, 1), "3+ω"),
                (E::new(3, -1), "3-ω"),
                (E::new(0, 1), "ω"),
                (E::new(0, -2), "-2ω"),
                (E::new(5, 0), "5"),
                (E::new(-3, -4), "-3-4ω"),
                (E::new(1, 1), "1+ω"),
                (E::ZERO, "0"),
            ] {
                assert_eq!(z.to_string(), text);
                assert_eq!(text.parse::<E>().unwrap(), z, "{text}");
            }
            assert!("3+4".parse::<E>().is_err());
            assert!("3+i".parse::<E>().is_err()); // symbols do not cross bases
        }
    }

    #[cfg(test)]
    mod sqrt_neg2 {
        use super::super::*;
        use crate::bases::SqrtNeg2;
        use crate::surd::tests::SeededStream;

        type N2 = QuadraticInteger<SqrtNeg2>;

        #[test]
        fn arithmetic_and_conjugate() {
            // (3 + √−2)(3 − √−2) = 11 — the split of the rational 11 (11 ≡ 3 mod 8).
            let u = N2::new(3, 1);
            assert_eq!(&u * &u.conjugate(), N2::from(11));
            assert_eq!(u.norm(), UBig::from(11u8));
            assert_eq!(u.conjugate(), N2::new(3, -1)); // β̄ = −β: the plain flip
            // β² = −2, and 2 = −β² ramifies; 3 splits as (1 + β)(1 − β).
            assert_eq!(&N2::SQRT_NEG2 * &N2::SQRT_NEG2, N2::from(-2));
            assert_eq!(N2::SQRT_NEG2.norm(), UBig::from(2u8));
            assert_eq!(&N2::new(1, 1) * &N2::new(1, -1), N2::from(3));
            // The units are exactly ±1.
            assert!(N2::ONE.is_unit() && (-&N2::ONE).is_unit());
            assert!(!N2::SQRT_NEG2.is_unit());
            assert!(!u.is_unit());
            // The operator matrix and conversions.
            assert_eq!(&u + N2::new(1, -1), N2::new(4, 0));
            assert_eq!(&u - &u.clone(), N2::ZERO);
            assert_eq!(-&u, N2::new(-3, -1));
            assert_eq!(N2::from(2u8), N2::new(2, 0));
            assert!(N2::ZERO.is_zero() && N2::ONE.is_one());
        }

        #[test]
        fn norm_decrease_on_seeded_pairs() {
            let mut rng = SeededStream::new(0x0F02);
            for _ in 0..300 {
                let x = N2::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
                let y = N2::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
                if y.is_zero() {
                    continue;
                }
                let (q, r) = x.div_rem(&y);
                assert!(
                    r.norm() < y.norm(),
                    "{x} / {y}: N(r) = {} !< N(w) = {}",
                    r.norm(),
                    y.norm()
                );
                assert_eq!(&q * &y + &r, x);
            }
        }

        #[test]
        fn canonical_sector_selects_exactly_one() {
            // Over full 2-element ±-orbits (seeded), the half-plane sector a > 0, or
            // a = 0 ∧ b > 0 hits exactly one element — the canonical-unit contract.
            let mut rng = SeededStream::new(0x0F03);
            for _ in 0..200 {
                let a = rng.next_i64(30) - 15;
                let b = rng.next_i64(30) - 15;
                let orbit = <SqrtNeg2 as QuadraticBase>::unit_orbit(&IBig::from(a), &IBig::from(b));
                let hits: Vec<_> = orbit
                    .iter()
                    .filter(|(x, y)| <SqrtNeg2 as QuadraticBase>::in_canonical_sector(x, y))
                    .collect();
                if a == 0 && b == 0 {
                    assert!(hits.is_empty());
                } else {
                    assert_eq!(hits.len(), 1, "orbit of ({a}, {b}): {hits:?}");
                    let z = N2::new(a, b);
                    assert_eq!(z.to_canonical_unit().coords(), (&hits[0].0, &hits[0].1));
                }
            }
            // The axis: the orbit {(0, ±b)} picks the positive member.
            assert_eq!(N2::new(0, -1).to_canonical_unit(), N2::new(0, 1));
            assert_eq!(N2::SQRT_NEG2.to_canonical_unit(), N2::SQRT_NEG2);
            assert_eq!(N2::new(-5, 3).to_canonical_unit(), N2::new(5, -3));
        }

        #[test]
        fn gcd_machine_room() {
            // 2 ramifies: gcd(2, β) = β itself (β | 2 since 2 = −β²).
            assert_eq!(N2::from(2).gcd(&N2::SQRT_NEG2), N2::SQRT_NEG2);
            // The split of 11: gcd(11, 3+β) = 3+β (already canonical, a > 0).
            let u = N2::new(3, 1);
            assert_eq!(N2::from(11).gcd(&u), u);
            assert_eq!(u.gcd(&u.conjugate()), N2::ONE); // coprime conjugate pair
            // The inert 5: nothing in common with a norm-11 element.
            assert_eq!(N2::from(5).gcd(&u), N2::ONE);
            assert_eq!(N2::ZERO.gcd(&N2::ZERO), N2::ZERO);
            assert_eq!(N2::new(-3, -1).gcd(&N2::ZERO), N2::new(3, 1));
            // Seeded: divides both, in the sector, ±-associates agree.
            let mut rng = SeededStream::new(0x0F04);
            for _ in 0..100 {
                let x = N2::new(rng.next_i64(25) - 12, rng.next_i64(25) - 12);
                let y = N2::new(rng.next_i64(25) - 12, rng.next_i64(25) - 12);
                if x.is_zero() || y.is_zero() {
                    continue;
                }
                let g = x.gcd(&y);
                assert!(x.div_rem(&g).1.is_zero(), "{g} does not divide {x}");
                assert!(y.div_rem(&g).1.is_zero(), "{g} does not divide {y}");
                let (ga, gb) = g.coords();
                assert!(*ga > IBig::ZERO || (ga.is_zero() && *gb > IBig::ZERO));
                assert_eq!(x.neg_ref().gcd(&y.neg_ref()), g);
            }
        }

        #[test]
        fn primality_classification() {
            assert!(N2::SQRT_NEG2.is_prime()); // ramified, N = 2
            assert!(!N2::from(2).is_prime()); // 2 = −β²
            assert!(N2::new(1, 1).is_prime()); // N = 3 (11's split sibling, 3 ≡ 3 mod 8)
            assert!(!N2::from(3).is_prime()); // 3 splits
            assert!(N2::from(5).is_prime()); // inert, 5 ≡ 5 (mod 8)
            assert!(N2::from(7).is_prime()); // inert, 7 ≡ 7 (mod 8)
            assert!(!N2::from(11).is_prime()); // 11 ≡ 3 (mod 8): splits
            assert!(N2::new(3, 1).is_prime()); // N = 11
            assert!(N2::new(3, 2).is_prime()); // N = 9 + 8 = 17 (17 ≡ 1 mod 8 splits)
            assert!(N2::new(1, 3).is_prime()); // N = 1 + 18 = 19 (19 ≡ 3 mod 8 splits)
            assert!(!N2::new(1, 2).is_prime()); // N = 9 = 3²
            assert!(N2::new(-5, 0).is_prime()); // the negative inert associate
            assert!(!N2::ONE.is_prime() && !N2::ZERO.is_prime());
            assert!(!(-&N2::ONE).is_prime());
        }

        #[test]
        fn notation_round_trips() {
            for (z, text) in [
                (N2::new(3, 4), "3+4√-2"),
                (N2::new(3, -4), "3-4√-2"),
                (N2::SQRT_NEG2, "√-2"),
                (N2::new(0, -2), "-2√-2"),
                (N2::new(5, 0), "5"),
                (N2::new(-5, 0), "-5"),
                (N2::new(1, 1), "1+√-2"),
                (N2::new(1, -1), "1-√-2"),
                (N2::ZERO, "0"),
            ] {
                assert_eq!(z.to_string(), text);
                assert_eq!(text.parse::<N2>().unwrap(), z, "{text}");
            }
            assert!("√2".parse::<N2>().is_err()); // the radicand is part of the symbol
            assert!("3+4".parse::<N2>().is_err());
            assert!("3+i".parse::<N2>().is_err()); // symbols do not cross bases
            assert!("τ₇".parse::<N2>().is_err());
        }
    }

    #[cfg(test)]
    mod tau7 {
        use super::super::*;
        use crate::bases::Tau7;
        use crate::surd::tests::SeededStream;

        type T7 = QuadraticInteger<Tau7>;

        #[test]
        fn arithmetic_and_conjugate() {
            // τ̄₇ = 1 − τ₇: the conjugate shifts the rational coordinate.
            assert_eq!(T7::TAU7.conjugate(), T7::new(1, -1));
            // 2 splits in this ring: 2 = τ₇·τ̄₇.
            assert_eq!(&T7::TAU7 * &T7::TAU7.conjugate(), T7::from(2));
            assert_eq!(T7::TAU7.norm(), UBig::from(2u8));
            // τ² = τ − 2.
            assert_eq!(&T7::TAU7 * &T7::TAU7, T7::new(-2, 1));
            // √−7 = 2τ₇ − 1 lives in the ring, squared = −7 (the ramified prime).
            let sqrt_neg7 = T7::new(-1, 2);
            assert_eq!(&sqrt_neg7 * &sqrt_neg7, T7::from(-7));
            assert_eq!(sqrt_neg7.norm(), UBig::from(7u8));
            // 11 ≡ 4 (mod 7) splits: 11 = (1 + 2τ₇)(1 + 2τ̄₇), N(1, 2) = 1 + 2 + 8.
            let u = T7::new(1, 2);
            assert_eq!(&u * &u.conjugate(), T7::from(11));
            // The units are exactly ±1; τ₇ (norm 2) is not one.
            assert!(!T7::TAU7.is_unit());
            assert!(T7::ONE.is_unit() && (-&T7::ONE).is_unit());
            // u + ū = Tr(u) = 2a + b on the rational line.
            assert_eq!(&u + &u.conjugate(), T7::from(4));
        }

        #[test]
        fn norm_decrease_on_seeded_pairs() {
            let mut rng = SeededStream::new(0x7A07);
            for _ in 0..300 {
                let x = T7::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
                let y = T7::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
                if y.is_zero() {
                    continue;
                }
                let (q, r) = x.div_rem(&y);
                assert!(
                    r.norm() < y.norm(),
                    "{x} / {y}: N(r) = {} !< N(w) = {}",
                    r.norm(),
                    y.norm()
                );
                assert_eq!(&q * &y + &r, x);
            }
        }

        #[test]
        fn canonical_sector_selects_exactly_one() {
            let mut rng = SeededStream::new(0x7A08);
            for _ in 0..200 {
                let a = rng.next_i64(30) - 15;
                let b = rng.next_i64(30) - 15;
                let orbit = <Tau7 as QuadraticBase>::unit_orbit(&IBig::from(a), &IBig::from(b));
                let hits: Vec<_> = orbit
                    .iter()
                    .filter(|(x, y)| <Tau7 as QuadraticBase>::in_canonical_sector(x, y))
                    .collect();
                if a == 0 && b == 0 {
                    assert!(hits.is_empty());
                } else {
                    assert_eq!(hits.len(), 1, "orbit of ({a}, {b}): {hits:?}");
                    let z = T7::new(a, b);
                    assert_eq!(z.to_canonical_unit().coords(), (&hits[0].0, &hits[0].1));
                }
            }
            // The ramified prime's orbit {(−1, 2), (1, −2)}: the sector picks (1, −2).
            assert_eq!(T7::new(-1, 2).to_canonical_unit(), T7::new(1, -2));
            assert_eq!(T7::new(0, -1).to_canonical_unit(), T7::new(0, 1));
        }

        #[test]
        fn gcd_machine_room() {
            // 7 ramifies: gcd(7, 2τ₇ − 1) is its canonical associate 1 − 2τ₇.
            let pi7 = T7::new(1, -2);
            assert_eq!(T7::from(7).gcd(&pi7), pi7);
            // The split of 2: gcd(2, τ₇) = τ₇.
            assert_eq!(T7::from(2).gcd(&T7::TAU7), T7::TAU7);
            // The split of 11.
            let u = T7::new(1, 2);
            assert_eq!(T7::from(11).gcd(&u), u);
            // The inert 3.
            assert_eq!(T7::from(3).gcd(&u), T7::ONE);
            assert_eq!(T7::ZERO.gcd(&T7::ZERO), T7::ZERO);
            // Seeded: divides both, in the sector, ±-associates agree.
            let mut rng = SeededStream::new(0x7A09);
            for _ in 0..100 {
                let x = T7::new(rng.next_i64(25) - 12, rng.next_i64(25) - 12);
                let y = T7::new(rng.next_i64(25) - 12, rng.next_i64(25) - 12);
                if x.is_zero() || y.is_zero() {
                    continue;
                }
                let g = x.gcd(&y);
                assert!(x.div_rem(&g).1.is_zero());
                assert!(y.div_rem(&g).1.is_zero());
                let (ga, gb) = g.coords();
                assert!(*ga > IBig::ZERO || (ga.is_zero() && *gb > IBig::ZERO));
                assert_eq!(x.neg_ref().gcd(&y.neg_ref()), g);
            }
        }

        #[test]
        fn primality_classification() {
            assert!(T7::TAU7.is_prime()); // N = 2: the split of 2
            assert!(!T7::from(2).is_prime()); // 2 = τ₇τ̄₇
            assert!(T7::new(1, -2).is_prime()); // √−7's associate, N = 7 (ramified)
            assert!(!T7::from(7).is_prime()); // 7 ramifies
            assert!(T7::from(3).is_prime()); // inert, 3 ≡ 3 (mod 7)
            assert!(T7::from(5).is_prime()); // inert, 5 ≡ 5 (mod 7)
            assert!(T7::from(13).is_prime()); // inert, 13 ≡ 6 (mod 7)
            assert!(!T7::from(11).is_prime()); // 11 ≡ 4 (mod 7): splits
            assert!(T7::new(1, 2).is_prime()); // N = 11
            assert!(T7::new(3, 2).is_prime()); // N = 9 + 6 + 8 = 23 (23 ≡ 2 mod 7 splits)
            assert!(!T7::new(1, 3).is_prime()); // N = 1 + 3 + 18 = 22
            assert!(T7::new(-3, 0).is_prime()); // the negative inert associate
            assert!(!T7::ONE.is_prime() && !T7::ZERO.is_prime());
        }

        #[test]
        fn notation_round_trips() {
            for (z, text) in [
                (T7::new(3, 4), "3+4τ₇"),
                (T7::new(3, -4), "3-4τ₇"),
                (T7::TAU7, "τ₇"),
                (T7::new(0, -2), "-2τ₇"),
                (T7::new(5, 0), "5"),
                (T7::new(-3, -4), "-3-4τ₇"),
                (T7::new(1, 1), "1+τ₇"),
                (T7::ZERO, "0"),
            ] {
                assert_eq!(z.to_string(), text);
                assert_eq!(text.parse::<T7>().unwrap(), z, "{text}");
            }
            assert!("τ".parse::<T7>().is_err()); // the subscript is part of the symbol
            assert!("τ₁₁".parse::<T7>().is_err()); // symbols do not cross bases
            assert!("3+i".parse::<T7>().is_err());
        }
    }

    #[cfg(test)]
    mod tau11 {
        use super::super::*;
        use crate::bases::Tau11;
        use crate::surd::tests::SeededStream;

        type T11 = QuadraticInteger<Tau11>;

        #[test]
        fn arithmetic_and_conjugate() {
            // τ₁₁² = τ₁₁ − 3, and 3 splits: 3 = τ₁₁·τ̄₁₁.
            assert_eq!(&T11::TAU11 * &T11::TAU11, T11::new(-3, 1));
            assert_eq!(&T11::TAU11 * &T11::TAU11.conjugate(), T11::from(3));
            assert_eq!(T11::TAU11.norm(), UBig::from(3u8));
            assert_eq!(T11::TAU11.conjugate(), T11::new(1, -1));
            // √−11 = 2τ₁₁ − 1, squared = −11 (the ramified prime).
            let sqrt_neg11 = T11::new(-1, 2);
            assert_eq!(&sqrt_neg11 * &sqrt_neg11, T11::from(-11));
            assert_eq!(sqrt_neg11.norm(), UBig::from(11u8));
            // 5 ≡ 5 (mod 11) splits: 5 = (1 + τ₁₁)(1 + τ̄₁₁), N(1, 1) = 1 + 1 + 3.
            let u = T11::new(1, 1);
            assert_eq!(&u * &u.conjugate(), T11::from(5));
            // The units are exactly ±1.
            assert!(!T11::TAU11.is_unit());
            assert!(T11::ONE.is_unit() && (-&T11::ONE).is_unit());
        }

        #[test]
        fn norm_decrease_on_seeded_pairs() {
            let mut rng = SeededStream::new(0x0B11);
            for _ in 0..300 {
                let x = T11::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
                let y = T11::new(rng.next_i64(40) - 20, rng.next_i64(40) - 20);
                if y.is_zero() {
                    continue;
                }
                let (q, r) = x.div_rem(&y);
                assert!(
                    r.norm() < y.norm(),
                    "{x} / {y}: N(r) = {} !< N(w) = {}",
                    r.norm(),
                    y.norm()
                );
                assert_eq!(&q * &y + &r, x);
            }
        }

        #[test]
        fn canonical_sector_selects_exactly_one() {
            let mut rng = SeededStream::new(0x0B12);
            for _ in 0..200 {
                let a = rng.next_i64(30) - 15;
                let b = rng.next_i64(30) - 15;
                let orbit = <Tau11 as QuadraticBase>::unit_orbit(&IBig::from(a), &IBig::from(b));
                let hits: Vec<_> = orbit
                    .iter()
                    .filter(|(x, y)| <Tau11 as QuadraticBase>::in_canonical_sector(x, y))
                    .collect();
                if a == 0 && b == 0 {
                    assert!(hits.is_empty());
                } else {
                    assert_eq!(hits.len(), 1, "orbit of ({a}, {b}): {hits:?}");
                    let z = T11::new(a, b);
                    assert_eq!(z.to_canonical_unit().coords(), (&hits[0].0, &hits[0].1));
                }
            }
            assert_eq!(T11::new(-1, 2).to_canonical_unit(), T11::new(1, -2));
            assert_eq!(T11::new(0, -1).to_canonical_unit(), T11::new(0, 1));
        }

        #[test]
        fn gcd_machine_room() {
            // 11 ramifies: gcd(11, 2τ₁₁ − 1) is its canonical associate 1 − 2τ₁₁.
            let pi11 = T11::new(1, -2);
            assert_eq!(T11::from(11).gcd(&pi11), pi11);
            // The split of 5.
            let u = T11::new(1, 1);
            assert_eq!(T11::from(5).gcd(&u), u);
            // The inert 2 (the τ₇ contrast: 2 is a prime here).
            assert_eq!(T11::from(2).gcd(&T11::TAU11), T11::ONE);
            assert!(T11::from(2).is_prime());
            assert_eq!(T11::ZERO.gcd(&T11::ZERO), T11::ZERO);
            let mut rng = SeededStream::new(0x0B13);
            for _ in 0..100 {
                let x = T11::new(rng.next_i64(25) - 12, rng.next_i64(25) - 12);
                let y = T11::new(rng.next_i64(25) - 12, rng.next_i64(25) - 12);
                if x.is_zero() || y.is_zero() {
                    continue;
                }
                let g = x.gcd(&y);
                assert!(x.div_rem(&g).1.is_zero());
                assert!(y.div_rem(&g).1.is_zero());
                let (ga, gb) = g.coords();
                assert!(*ga > IBig::ZERO || (ga.is_zero() && *gb > IBig::ZERO));
                assert_eq!(x.neg_ref().gcd(&y.neg_ref()), g);
            }
        }

        #[test]
        fn primality_classification() {
            assert!(T11::TAU11.is_prime()); // N = 3: the split of 3
            assert!(!T11::from(3).is_prime()); // 3 = τ₁₁τ̄₁₁
            assert!(T11::new(1, -2).is_prime()); // N = 11 (ramified)
            assert!(!T11::from(11).is_prime()); // 11 ramifies
            assert!(T11::from(2).is_prime()); // inert, 2 ≡ 2 (mod 11)
            assert!(T11::from(7).is_prime()); // inert, 7 ≡ 7 (mod 11)
            assert!(!T11::from(5).is_prime()); // 5 ≡ 5 (mod 11): splits
            assert!(T11::new(1, 1).is_prime()); // N = 5
            assert!(T11::new(4, 1).is_prime()); // N = 16 + 4 + 3 = 23 (23 ≡ 1 mod 11)
            assert!(!T11::new(1, 2).is_prime()); // N = 1 + 2 + 12 = 15
            assert!(T11::new(-2, 0).is_prime()); // the negative inert associate
            assert!(!T11::ONE.is_prime() && !T11::ZERO.is_prime());
        }

        #[test]
        fn notation_round_trips() {
            for (z, text) in [
                (T11::new(3, 4), "3+4τ₁₁"),
                (T11::new(3, -4), "3-4τ₁₁"),
                (T11::TAU11, "τ₁₁"),
                (T11::new(0, -2), "-2τ₁₁"),
                (T11::new(5, 0), "5"),
                (T11::new(1, 1), "1+τ₁₁"),
                (T11::ZERO, "0"),
            ] {
                assert_eq!(z.to_string(), text);
                assert_eq!(text.parse::<T11>().unwrap(), z, "{text}");
            }
            assert!("τ₇".parse::<T11>().is_err()); // symbols do not cross bases
            assert!("3+4".parse::<T11>().is_err());
        }
    }
}

#[cfg(feature = "ball")]
mod ball_convert {
    //! Validated-numerics conversions (feature `ball`) — per-base, like the other
    //! conveniences: the complex embedding of β is the base's own geometry.

    use crate::bases::{Eisenstein, Gaussian, SqrtNeg2, Tau7, Tau11};
    use crate::quad_int::QuadraticInteger;
    use dashu_ball::{Ball, CBall};
    use dashu_int::IBig;

    /// The `(1 + √−n)/2`-basis embedding shared by the τ family: `re = a + b/2`,
    /// `im = b·√n/2` (the Eisenstein base's ω has the *negative* real half — its own
    /// formula stays separate).
    fn tau_cball(a: IBig, b: IBig, n: u8, prec: usize) -> CBall {
        let half_b = Ball::from_int(b).div_int(&IBig::from(2), prec);
        let im = half_b.mul(&Ball::from_int(IBig::from(n)).sqrt(prec), prec);
        CBall::from_parts(Ball::from_int(a).add(&half_b, prec), im)
    }

    impl QuadraticInteger<Gaussian> {
        /// The value as a complex ball — exact coordinates (i is rational to place).
        pub fn to_cball(&self, _prec: usize) -> CBall {
            CBall::from_parts(
                Ball::from_int(self.a.clone()),
                Ball::from_int(self.b.clone()),
            )
        }
    }

    impl QuadraticInteger<Eisenstein> {
        /// The value as a complex ball: `a + b·ω` with `ω = (−1 + i√3)/2`, so
        /// `re = a − b/2` and `im = b·√3/2` (the validated `√3` at `prec` bits).
        pub fn to_cball(&self, prec: usize) -> CBall {
            let sqrt3 = Ball::from_int(IBig::from(3)).sqrt(prec);
            let half_b = Ball::from_int(self.b.clone()).div_int(&IBig::from(2), prec);
            let im = half_b.mul(&sqrt3, prec);
            let re = Ball::from_int(self.a.clone()).sub(&half_b, prec);
            CBall::from_parts(re, im)
        }
    }

    impl QuadraticInteger<SqrtNeg2> {
        /// The value as a complex ball: exact real coordinate, `im = b·√2` (the
        /// validated `√2` at `prec` bits).
        pub fn to_cball(&self, prec: usize) -> CBall {
            let im = Ball::from_int(IBig::from(2))
                .sqrt(prec)
                .mul_int(&self.b, prec);
            CBall::from_parts(Ball::from_int(self.a.clone()), im)
        }
    }

    impl QuadraticInteger<Tau7> {
        /// The value as a complex ball: `a + b·τ₇` with `τ₇ = (1 + i√7)/2`, so
        /// `re = a + b/2` and `im = b·√7/2`.
        pub fn to_cball(&self, prec: usize) -> CBall {
            tau_cball(self.a.clone(), self.b.clone(), 7, prec)
        }
    }

    impl QuadraticInteger<Tau11> {
        /// The value as a complex ball: `a + b·τ₁₁` with `τ₁₁ = (1 + i√11)/2`, so
        /// `re = a + b/2` and `im = b·√11/2`.
        pub fn to_cball(&self, prec: usize) -> CBall {
            tau_cball(self.a.clone(), self.b.clone(), 11, prec)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn gaussian_cball_is_exact() {
            let z = QuadraticInteger::<Gaussian>::new(3, 4);
            let c = z.to_cball(53);
            assert!(c.re().is_int() && c.im().is_int());
            // The norm identity inside ball arithmetic: z·z̄ − N(z) contains zero.
            let prod = c.mul(&z.conjugate().to_cball(53), 53);
            let diff = prod.sub(&CBall::from_int(IBig::from(z.norm())), 53);
            assert!(diff.contains_zero());
        }

        #[test]
        fn eisenstein_cball_brackets() {
            // 2 − ω: re = 2.5 (exact, dyadic), im = −√3/2. The two-precision overlap
            // check is the enclosure property; the norm identity N(2−ω) = 7 holds inside
            // ball arithmetic (the difference ball contains zero).
            let z = QuadraticInteger::<Eisenstein>::new(2, -1);
            let c = z.to_cball(100);
            // Two enclosures of the same exact value never strictly separate (they may
            // coincide exactly — dyadic values like re = 2.5 give Some(Equal)).
            let wide = z.to_cball(200);
            let separated = |x: &Ball, y: &Ball| {
                !matches!(x.partial_cmp(y), None | Some(core::cmp::Ordering::Equal))
            };
            assert!(!separated(c.re(), wide.re()));
            assert!(!separated(c.im(), wide.im()));
            let prod = c.mul(&z.conjugate().to_cball(100), 100);
            let diff = prod.sub(&CBall::from_int(IBig::from(z.norm())), 100);
            assert!(diff.contains_zero());
            // ω itself: (−1 + i√3)/2, re exact at −1/2.
            let om = QuadraticInteger::<Eisenstein>::OMEGA.to_cball(100);
            let om_wide = QuadraticInteger::<Eisenstein>::OMEGA.to_cball(200);
            assert!(!separated(om.re(), om_wide.re()));
            assert!(!separated(om.im(), om_wide.im()));
        }

        /// The three P1 bases share one enclosure battery: the two-precision
        /// non-separation property and the norm identity `z·z̄ − N(z) ∋ 0` in ball
        /// arithmetic, one worked value per base.
        #[test]
        fn p1_base_cball_enclosures() {
            let separated = |x: &Ball, y: &Ball| {
                !matches!(x.partial_cmp(y), None | Some(core::cmp::Ordering::Equal))
            };
            // √−2 itself: re exact at 0, im = √2; and 3+4√−2 for a rational offset.
            for z in [
                QuadraticInteger::<SqrtNeg2>::SQRT_NEG2,
                QuadraticInteger::<SqrtNeg2>::new(3, 4),
            ] {
                let (c, wide) = (z.to_cball(100), z.to_cball(200));
                assert!(!separated(c.re(), wide.re()));
                assert!(!separated(c.im(), wide.im()));
                let prod = c.mul(&z.conjugate().to_cball(100), 100);
                let diff = prod.sub(&CBall::from_int(IBig::from(z.norm())), 100);
                assert!(diff.contains_zero());
            }
            // τ₇ (re exact at 1/2) and the split factor 1+2τ₇ of 11.
            for z in [
                QuadraticInteger::<Tau7>::TAU7,
                QuadraticInteger::<Tau7>::new(1, 2),
            ] {
                let (c, wide) = (z.to_cball(100), z.to_cball(200));
                assert!(!separated(c.re(), wide.re()));
                assert!(!separated(c.im(), wide.im()));
                let prod = c.mul(&z.conjugate().to_cball(100), 100);
                let diff = prod.sub(&CBall::from_int(IBig::from(z.norm())), 100);
                assert!(diff.contains_zero());
            }
            // τ₁₁ and the ramified associate 1 − 2τ₁₁ (N = 11).
            for z in [
                QuadraticInteger::<Tau11>::TAU11,
                QuadraticInteger::<Tau11>::new(1, -2),
            ] {
                let (c, wide) = (z.to_cball(100), z.to_cball(200));
                assert!(!separated(c.re(), wide.re()));
                assert!(!separated(c.im(), wide.im()));
                let prod = c.mul(&z.conjugate().to_cball(100), 100);
                let diff = prod.sub(&CBall::from_int(IBig::from(z.norm())), 100);
                assert!(diff.contains_zero());
            }
        }
    }
}
