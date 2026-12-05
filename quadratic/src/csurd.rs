//! The complex quadratic surd — an exact element `(p + q·√d)/r` of ℚ(√d) with **`d < 0`**.
//!
//! The canonical quadruple, the invariants, and every arithmetic kernel are those of
//! [`QuadraticSurd`](crate::surd::QuadraticSurd) verbatim — the sign of `d` enters no
//! arithmetic path (the kernels are shared through
//! [`SurdKernels`](crate::kernel::SurdKernels); only the *surface* differs). What is
//! absent here is absent by mathematics, not by omission: no `sign`/`Ord` (no order on
//! ℂ), no `floor`/`ceil`/`trunc`, no continued fraction, no Pell. What carries over:
//! the field structure, `sqrt_in_field`, the ball conversion, the `poly` field tier,
//! and IO. The `d = −1` slice is the Gaussian rationals ℚ(i); every
//! [`QuadraticInteger`](crate::quad_int::QuadraticInteger) of the five norm-Euclidean
//! rings embeds exactly.

use core::str::FromStr;
use dashu_base::{DivRem, Sign, UnsignedAbs};
use dashu_int::IBig;
use dashu_ratio::RBig;

use crate::kernel::{
    SurdKernels, canonicalize_rational_parts, canonicalize_surd_parts, is_rational_square,
};
use crate::surd::{QuadraticSurd, squarefree_part};

/// An exact element `(p + q·√d)/r` of a complex quadratic field ℚ(√d) with `d < 0`, in
/// canonical form.
///
/// # Invariants (canonical form — the [`QuadraticSurd`](crate::surd::QuadraticSurd) shape)
///
/// 1. `r > 0` and `gcd(|p|, |q|, r) = 1` (a three-way primitive triple).
/// 2. `q ≠ 0` ⟹ `d` is squarefree and `d ≤ −1`; `q = 0` ⟹ `d = 1` (the rational case —
///    the quadruple of a rational is identical in both surd types, so the real ↔ complex
///    handoff for rationals is the identity on parts).
/// 3. A negative radicand never collapses: `√d` is irrational for squarefree `d ≤ −1`,
///    so `d = −f²·d₀` folds into `q` as `q·f·√(−d₀)` and stays a surd.
///
/// # Examples
///
/// ```
/// use dashu_quadratic::ComplexQuadraticSurd;
///
/// let i = ComplexQuadraticSurd::sqrt_part(-1);
/// assert_eq!(&i * &i, ComplexQuadraticSurd::from(-1)); // i² = −1, exactly
/// assert_eq!(i.powi(4), ComplexQuadraticSurd::ONE); // i⁴ = 1
/// assert_eq!(ComplexQuadraticSurd::new(1, 1, -1, 1).powi(4), ComplexQuadraticSurd::from(-4));
///
/// // ω = (−1 + √−3)/2 satisfies ω² + ω + 1 = 0
/// let omega = ComplexQuadraticSurd::new(-1, 1, -3, 2);
/// let one = ComplexQuadraticSurd::ONE;
/// assert_eq!(&omega * &omega + &omega + &one, ComplexQuadraticSurd::ZERO);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ComplexQuadraticSurd {
    /// Numerator of the rational part.
    pub(crate) p: IBig,
    /// Numerator of the surd coefficient (of `√d`).
    pub(crate) q: IBig,
    /// The radicand: squarefree, `d ≤ −1` when `q ≠ 0`; `d = 1` when `q = 0`.
    pub(crate) d: IBig,
    /// The common denominator, `r > 0`.
    pub(crate) r: IBig,
}

impl SurdKernels for ComplexQuadraticSurd {
    const NAME: &'static str = "ComplexQuadraticSurd";

    #[inline]
    fn surd_parts(&self) -> (&IBig, &IBig, &IBig, &IBig) {
        (&self.p, &self.q, &self.d, &self.r)
    }

    #[inline]
    fn from_raw_parts(p: IBig, q: IBig, d: IBig, r: IBig) -> Self {
        ComplexQuadraticSurd { p, q, d, r }
    }

    #[inline]
    fn surd_one() -> Self {
        ComplexQuadraticSurd::ONE
    }
}

impl ComplexQuadraticSurd {
    /// The additive identity.
    pub const ZERO: ComplexQuadraticSurd = ComplexQuadraticSurd {
        p: IBig::ZERO,
        q: IBig::ZERO,
        d: IBig::ONE,
        r: IBig::ONE,
    };

    /// The multiplicative identity.
    pub const ONE: ComplexQuadraticSurd = ComplexQuadraticSurd {
        p: IBig::ONE,
        q: IBig::ZERO,
        d: IBig::ONE,
        r: IBig::ONE,
    };

    /// Constructs `(p + q·√d)/r` with `d < 0`, normalizing `d` to its squarefree part
    /// (folding the square factor into `q` — for a negative radicand the value never
    /// collapses: `√−12 = 2·√−3`) and reducing the quadruple to canonical form.
    ///
    /// # Panics
    ///
    /// If `r = 0`, or if `d ≥ 0` while `q ≠ 0` (a real field belongs to
    /// [`QuadraticSurd`](crate::surd::QuadraticSurd)).
    #[track_caller]
    pub fn new<T: Into<IBig>>(p: T, q: T, d: T, r: T) -> ComplexQuadraticSurd {
        let (p, q, d, r) = (p.into(), q.into(), d.into(), r.into());
        assert!(
            !r.is_zero(),
            "ComplexQuadraticSurd::new: the denominator r must be nonzero"
        );
        if q.is_zero() {
            let (p, q, d, r) = canonicalize_rational_parts(p, r);
            return ComplexQuadraticSurd { p, q, d, r };
        }
        assert!(
            d.sign() == Sign::Negative,
            "ComplexQuadraticSurd::new: the radicand d must be negative (got {d}; real \
             fields are QuadraticSurd's)"
        );
        let (d0, f) = squarefree_part(d.unsigned_abs());
        let (p, q, d, r) = canonicalize_surd_parts(p, q * f, -IBig::from(d0), r);
        ComplexQuadraticSurd { p, q, d, r }
    }

    /// Constructs `(p + q·√d)/r` from an already-reduced quadruple, skipping the
    /// squarefree reduction — the trusted spelling for hot paths and internal
    /// construction: `d` must be squarefree and `≤ −1` when `q ≠ 0` (checked in debug).
    ///
    /// # Panics
    ///
    /// If `r = 0`, or if `d ≥ 0` while `q ≠ 0`.
    #[track_caller]
    pub fn new_squarefree<T: Into<IBig>>(p: T, q: T, d: T, r: T) -> ComplexQuadraticSurd {
        let (p, q, d, r) = (p.into(), q.into(), d.into(), r.into());
        assert!(
            !r.is_zero(),
            "ComplexQuadraticSurd::new: the denominator r must be nonzero"
        );
        if q.is_zero() {
            let (p, q, d, r) = canonicalize_rational_parts(p, r);
            return ComplexQuadraticSurd { p, q, d, r };
        }
        assert!(
            d.sign() == Sign::Negative,
            "ComplexQuadraticSurd::new: the radicand d must be negative (got {d})"
        );
        debug_assert!(
            is_squarefree_negative(&d),
            "ComplexQuadraticSurd::new_squarefree: d = {d} must be squarefree and ≤ −1"
        );
        let (p, q, d, r) = canonicalize_surd_parts(p, q, d, r);
        ComplexQuadraticSurd { p, q, d, r }
    }

    /// Constructs `√d` for `d ≤ −1` (the value is `|d|`'s squarefree part's root —
    /// `sqrt_part(-12)` is `2·√−3`, `sqrt_part(-4)` is `2i`).
    ///
    /// # Panics
    ///
    /// If `d ≥ 0` (that is a real value — `QuadraticSurd::sqrt_part`'s territory).
    #[track_caller]
    pub fn sqrt_part<T: Into<IBig>>(d: T) -> ComplexQuadraticSurd {
        let d = d.into();
        assert!(
            d.sign() == Sign::Negative,
            "ComplexQuadraticSurd::sqrt_part: the radicand d must be negative"
        );
        let (d0, f) = squarefree_part(d.unsigned_abs());
        // √d = f·√(−d0) — always a genuine surd for d < 0 (d0 = 1 gives f·i).
        ComplexQuadraticSurd {
            p: IBig::ZERO,
            q: IBig::from(f),
            d: -IBig::from(d0),
            r: IBig::ONE,
        }
    }

    /// The canonical quadruple `(p, q, d, r)` — the value is `(p + q·√d)/r`.
    pub fn to_parts(&self) -> (&IBig, &IBig, &IBig, &IBig) {
        (&self.p, &self.q, &self.d, &self.r)
    }

    /// Whether the value is rational (`q = 0`, the canonical `d = 1` field).
    pub fn is_rational(&self) -> bool {
        self.q.is_zero()
    }

    /// The value as a rational, if it is one.
    pub fn to_rational(&self) -> Option<RBig> {
        self.is_rational()
            .then(|| RBig::from_parts(self.p.clone(), self.r.clone().unsigned_abs()))
    }

    /// The value as an integer, if it is one (rational with denominator 1).
    pub fn is_integer(&self) -> Option<IBig> {
        (self.is_rational() && self.r.is_one()).then(|| self.p.clone())
    }

    /// Whether the value is an **algebraic integer** — a root of some monic integer
    /// polynomial.
    ///
    /// The quadratic criterion, identical in shape to the real type's: integral trace
    /// *and* integral norm — `2p/r ∈ ℤ` and `(p² − q²·d)/r² ∈ ℤ`. It classifies
    /// membership in every imaginary integer ring this crate carries at once (ℤ\[i\],
    /// ℤ\[ω\], ℤ\[√−2\], ℤ\[τ₇\], ℤ\[τ₁₁\]) — each [`QuadraticInteger`](crate::QuadraticInteger)
    /// embeds as an algebraic integer, and conversely.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_quadratic::ComplexQuadraticSurd;
    ///
    /// // ω = (−1+√−3)/2 is a root of x² + x + 1 — an algebraic integer.
    /// assert!(ComplexQuadraticSurd::new(-1, 1, -3, 2).is_algebraic_integer());
    /// // (3+√−7)/2 = 1 + τ̄₇ is one (trace 3, norm 4); (1+√−7)/4 is not (trace 1/2).
    /// assert!(ComplexQuadraticSurd::new(3, 1, -7, 2).is_algebraic_integer());
    /// assert!(!ComplexQuadraticSurd::new(1, 1, -7, 4).is_algebraic_integer());
    /// // i is one; the rational algebraic integers are exactly ℤ.
    /// assert!(ComplexQuadraticSurd::sqrt_part(-1).is_algebraic_integer());
    /// assert!(!ComplexQuadraticSurd::new(1, 0, 1, 2).is_algebraic_integer());
    /// ```
    pub fn is_algebraic_integer(&self) -> bool {
        // r | 2p — the integral trace.
        let (_, rem) = DivRem::div_rem(self.p.clone() * 2u8, self.r.clone());
        if !rem.is_zero() {
            return false;
        }
        // r² | (p² − q²·d) — the integral norm.
        let norm_num = self.p.clone() * &self.p - &self.d * (self.q.clone() * &self.q);
        let (_, rem) = DivRem::div_rem(norm_num, self.r.clone() * &self.r);
        rem.is_zero()
    }

    /// Whether the value is zero.
    pub fn is_zero(&self) -> bool {
        self.p.is_zero() && self.q.is_zero()
    }

    /// Whether the value is one.
    pub fn is_one(&self) -> bool {
        self.p.is_one() && self.q.is_zero()
    }

    /// The field conjugate — `p → p, q → −q`, the other root of the same minimal
    /// polynomial. Already canonical.
    pub fn conjugate(&self) -> ComplexQuadraticSurd {
        ComplexQuadraticSurd {
            p: self.p.clone(),
            q: -self.q.clone(),
            d: self.d.clone(),
            r: self.r.clone(),
        }
    }

    /// The field norm `N(s) = s·s̄ = (p² − q²·d)/r²` — a **positive** rational for every
    /// nonzero value (`d < 0` makes the form positive-definite).
    pub fn norm(&self) -> RBig {
        let num = self.p.clone() * &self.p - &self.d * (self.q.clone() * &self.q);
        RBig::from_parts(num, (self.r.clone() * &self.r).unsigned_abs())
    }

    /// The field trace `Tr(s) = s + s̄ = 2p/r` — a rational.
    pub fn trace(&self) -> RBig {
        RBig::from_parts(self.p.clone() * 2u8, self.r.clone().unsigned_abs())
    }

    /// The real part `p/r` — a rational (the real axis slice of the field).
    pub fn re(&self) -> RBig {
        RBig::from_parts(self.p.clone(), self.r.clone().unsigned_abs())
    }

    /// The imaginary part `q·√|d|/r` as a real quadratic surd of the field ℚ(√|d|) —
    /// a rational exactly when `d = −1` (the ℚ(i) slice).
    pub fn im(&self) -> QuadraticSurd {
        if self.d == IBig::NEG_ONE {
            QuadraticSurd::from(RBig::from_parts(self.q.clone(), self.r.clone().unsigned_abs()))
        } else {
            QuadraticSurd::new(IBig::ZERO, self.q.clone(), -self.d.clone(), self.r.clone())
        }
    }

    /// The reciprocal — the exact inverse in the field.
    ///
    /// # Panics
    ///
    /// If the value is zero.
    #[track_caller]
    pub fn recip(&self) -> ComplexQuadraticSurd {
        self.recip_ref()
    }

    /// The `n`-th power by binary repeated multiplication (the shared kernel).
    pub fn powi(&self, n: usize) -> ComplexQuadraticSurd {
        self.powi_kernel(n)
    }

    /// A square root of `self` **within its own field** ℚ(√d), if it exists.
    ///
    /// The same recipe as the real type, sign-agnostic in `d`: the norm must be a
    /// rational square `w²`, and both `(a ± w)`-halves rational squares (`y² =
    /// (a − w)/(2d)` with `d < 0` works unchanged — for a positive-definite norm the
    /// consistency `w ≥ |a|` is automatic). Every test is an exact `isqrt` check; no
    /// integer factoring.
    ///
    /// With no order on ℂ there is no "positive" root: the deterministic branch is the
    /// **upper half-plane** — the root with `q > 0` (and the nonnegative one when the
    /// root is rational, `q = 0`).
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_quadratic::ComplexQuadraticSurd;
    ///
    /// // (1 + i)² = 2i — the root of the ℚ(i) value 2i is 1 + i.
    /// let two_i = ComplexQuadraticSurd::new(0, 2, -1, 1);
    /// assert_eq!(
    ///     two_i.sqrt_in_field(),
    ///     Some(ComplexQuadraticSurd::new(1, 1, -1, 1))
    /// );
    /// // −1 is *rational*: its canonical field is ℚ, and √(−1) ∉ ℚ — None (the value's
    /// // field decides, not the factorization history).
    /// assert_eq!(ComplexQuadraticSurd::from(-1).sqrt_in_field(), None);
    /// // (3 + 4i)² = −7 + 24i
    /// let s = ComplexQuadraticSurd::new(-7, 24, -1, 1);
    /// assert_eq!(s.sqrt_in_field(), Some(ComplexQuadraticSurd::new(3, 4, -1, 1)));
    /// ```
    pub fn sqrt_in_field(&self) -> Option<ComplexQuadraticSurd> {
        if self.is_zero() {
            return Some(ComplexQuadraticSurd::ZERO);
        }
        let two = RBig::from(2u8);
        let a = RBig::from_parts(self.p.clone(), self.r.clone().unsigned_abs());
        let b = RBig::from_parts(self.q.clone(), self.r.clone().unsigned_abs());
        let d = RBig::from(self.d.clone());
        let w = is_rational_square(&self.norm())?;
        for w in [w.clone(), -w] {
            let Some(x) = is_rational_square(&((&a + &w) / &two)) else {
                continue;
            };
            let Some(y) = is_rational_square(&((&a - &w) / (&two * &d))) else {
                continue;
            };
            // The sign pairing 2xy = b selects between x + y√d and x − y√d.
            let product = &two * &x * &y;
            let q_positive = if b == product {
                true
            } else if b == -product {
                false
            } else {
                continue;
            };
            let (xn, xd) = (x.numerator().clone(), x.denominator().clone());
            let (yn, yd) = (y.numerator().clone(), y.denominator().clone());
            let q_num = yn * &xd;
            let root = ComplexQuadraticSurd::new(
                xn * &yd,
                if q_positive { q_num } else { -q_num },
                self.d.clone(),
                IBig::from(xd * &yd),
            );
            // The deterministic branch: the upper half-plane (q > 0), the nonnegative
            // root when q = 0.
            let (rp, rq, _, _) = root.surd_parts();
            let upper = if rq.is_zero() {
                *rp >= IBig::ZERO
            } else {
                *rq > IBig::ZERO
            };
            return Some(if upper { root } else { root.neg_ref() });
        }
        None
    }

    /// The radicand field of the value (`d = 1` for rationals).
    pub fn field(&self) -> &IBig {
        &self.d
    }
}

/// The debug-check twin for negative radicands: `|d|` squarefree (and hence `≤ −1`,
/// since 1 is squarefree but excluded by the caller's assert on the sign).
fn is_squarefree_negative(d: &IBig) -> bool {
    let (d0, _) = squarefree_part(d.clone().unsigned_abs());
    d0 == d.clone().unsigned_abs()
}

impl dashu_base::Inverse for ComplexQuadraticSurd {
    type Output = ComplexQuadraticSurd;

    /// The exact field inverse (never rounds — the `Field`
    /// tier's obligation when the `poly` feature is on).
    ///
    /// # Panics
    ///
    /// If the value is zero.
    #[track_caller]
    fn inv(self) -> ComplexQuadraticSurd {
        self.recip()
    }
}

impl From<IBig> for ComplexQuadraticSurd {
    #[inline]
    fn from(n: IBig) -> ComplexQuadraticSurd {
        ComplexQuadraticSurd {
            p: n,
            q: IBig::ZERO,
            d: IBig::ONE,
            r: IBig::ONE,
        }
    }
}

impl From<RBig> for ComplexQuadraticSurd {
    fn from(x: RBig) -> ComplexQuadraticSurd {
        // An RBig is already reduced with a positive denominator: canonical as built.
        ComplexQuadraticSurd {
            p: x.numerator().clone(),
            q: IBig::ZERO,
            d: IBig::ONE,
            r: IBig::from(x.denominator().clone()),
        }
    }
}

macro_rules! impl_from_int_primitives {
    ($($t:ty),* $(,)?) => {$(
        impl From<$t> for ComplexQuadraticSurd {
            #[inline]
            fn from(n: $t) -> ComplexQuadraticSurd {
                ComplexQuadraticSurd::from(IBig::from(n))
            }
        }
    )*};
}
impl_from_int_primitives!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

// The five ring embeddings — the exact value of `β` per base as a complex surd.
//
//   Gaussian      a + b·i        = (a + b·√−1)                  → (a,     b, −1,  1)
//   Eisenstein    a + b·ω        = ((2a−b) + b·√−3)/2           → (2a−b,  b, −3,  2)
//   SqrtNeg2      a + b·√−2      = (a + b·√−2)                  → (a,     b, −2,  1)
//   Tau7          a + b·τ₇       = ((2a+b) + b·√−7)/2           → (2a+b,  b, −7,  2)
//   Tau11         a + b·τ₁₁      = ((2a+b) + b·√−11)/2          → (2a+b,  b, −11, 2)
impl From<crate::GaussianInt> for ComplexQuadraticSurd {
    fn from(z: crate::GaussianInt) -> Self {
        let (a, b) = z.coords();
        ComplexQuadraticSurd::new(a.clone(), b.clone(), IBig::from(-1i8), IBig::ONE)
    }
}

impl From<crate::EisensteinInt> for ComplexQuadraticSurd {
    fn from(z: crate::EisensteinInt) -> Self {
        let (a, b) = z.coords();
        ComplexQuadraticSurd::new(
            a.clone() * 2u8 - b,
            b.clone(),
            IBig::from(-3i8),
            IBig::from(2u8),
        )
    }
}

impl From<crate::SqrtNeg2Int> for ComplexQuadraticSurd {
    fn from(z: crate::SqrtNeg2Int) -> Self {
        let (a, b) = z.coords();
        ComplexQuadraticSurd::new(a.clone(), b.clone(), IBig::from(-2i8), IBig::ONE)
    }
}

impl From<crate::Tau7Int> for ComplexQuadraticSurd {
    fn from(z: crate::Tau7Int) -> Self {
        let (a, b) = z.coords();
        ComplexQuadraticSurd::new(
            a.clone() * 2u8 + b,
            b.clone(),
            IBig::from(-7i8),
            IBig::from(2u8),
        )
    }
}

impl From<crate::Tau11Int> for ComplexQuadraticSurd {
    fn from(z: crate::Tau11Int) -> Self {
        let (a, b) = z.coords();
        ComplexQuadraticSurd::new(
            a.clone() * 2u8 + b,
            b.clone(),
            IBig::from(-11i8),
            IBig::from(2u8),
        )
    }
}

/// The error produced by `ComplexQuadraticSurd`'s `FromStr`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParseComplexSurdError;

impl core::fmt::Display for ParseComplexSurdError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "malformed complex quadratic surd (expected forms like `3`, `3/4`, `√-3`, \
             `2√-3`, `(1 + √-7)/2`)"
        )
    }
}

impl std::error::Error for ParseComplexSurdError {}

impl FromStr for ComplexQuadraticSurd {
    type Err = ParseComplexSurdError;

    /// Parses the `Display` notation (all whitespace ignored): rationals `3`, `3/4`;
    /// surds `√-3`, `-2√-3`, `2 + 3√-3`; and parenthesized numerators over a
    /// denominator `(-√-2)/3`, `(1 - √-7)/2`. A surd term's radicand must be negative
    /// (`0` and `1` fold away rationally); a real radicand is an error — that value
    /// belongs to [`QuadraticSurd`](crate::surd::QuadraticSurd).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let stripped: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        let s = stripped.as_str();
        if s.is_empty() {
            return Err(ParseComplexSurdError);
        }
        // The denominator: `num/den` when a slash is present (the denominator is digits
        // only — a second slash fails its parse).
        let (num, den): (&str, IBig) = match s.split_once('/') {
            Some((num, den_text)) => {
                let den: IBig = den_text.parse().map_err(|_| ParseComplexSurdError)?;
                if den.is_zero() {
                    return Err(ParseComplexSurdError);
                }
                (num, den)
            }
            None => (s, IBig::ONE),
        };
        // A parenthesized surd numerator; a bare numerator (rational or single surd)
        // parses without them.
        let inner = match num.strip_prefix('(') {
            Some(rest) => match rest.strip_suffix(')') {
                Some(inner) => inner,
                None => return Err(ParseComplexSurdError),
            },
            None => num,
        };

        let err = ParseComplexSurdError;
        let mut p = IBig::ZERO;
        let mut q = IBig::ZERO;
        let mut radicand: Option<IBig> = None;
        let (mut rational_terms, mut surd_terms) = (0usize, 0usize);
        let mut rest = inner;
        while !rest.is_empty() {
            let (sign, tail) = match rest.strip_prefix('-') {
                Some(t) => (IBig::from(-1i8), t),
                None => match rest.strip_prefix('+') {
                    Some(t) => (IBig::ONE, t),
                    None => (IBig::ONE, rest),
                },
            };
            if tail.is_empty() || tail.starts_with(['+', '-']) {
                return Err(err);
            }
            let digits_len = tail.chars().take_while(|c| c.is_ascii_digit()).count();
            let (coeff, after) = if digits_len == 0 {
                (IBig::ONE, tail)
            } else {
                (
                    tail[..digits_len].parse().map_err(|_| err)?,
                    &tail[digits_len..],
                )
            };
            if let Some(after_rad) = after.strip_prefix('√') {
                let (neg, rd) = match after_rad.strip_prefix('-') {
                    Some(t) => (true, t),
                    None => (false, after_rad),
                };
                let rad_len = rd.chars().take_while(|c| c.is_ascii_digit()).count();
                if rad_len == 0 {
                    return Err(err);
                }
                let mag: IBig = rd[..rad_len].parse().map_err(|_| err)?;
                rest = &rd[rad_len..];
                let rad = if neg { -mag } else { mag };
                if rad > IBig::ONE {
                    // A real radicand: this value is QuadraticSurd's, not ours.
                    return Err(err);
                }
                if rad.is_zero() || rad.is_one() {
                    // √0 = 0, √1 = 1: the term folds away rationally.
                    p += sign * coeff * rad;
                    rational_terms += 1;
                } else {
                    // rad ≤ −1: a genuine complex surd term.
                    q += sign * coeff;
                    surd_terms += 1;
                    match &radicand {
                        Some(prev) if *prev != rad => return Err(err),
                        _ => radicand = Some(rad),
                    }
                }
            } else {
                if digits_len == 0 {
                    return Err(err);
                }
                p += sign * coeff;
                rational_terms += 1;
                rest = after;
            }
        }
        if rational_terms > 1 || surd_terms > 1 {
            return Err(err); // "3+4" is malformed, not 7 — the Display grammar has two terms
        }
        if inner.is_empty() {
            return Err(err); // "" or "()" — nothing at all
        }
        match radicand {
            None => {
                let (p, q, d, r) = canonicalize_rational_parts(p, den);
                Ok(ComplexQuadraticSurd { p, q, d, r })
            }
            Some(d) => Ok(ComplexQuadraticSurd::new(p, q, d, den)),
        }
    }
}

impl core::fmt::Display for ComplexQuadraticSurd {
    /// The drop-trivia rendering shared with the real type (the radicand renders
    /// verbatim): `√-3`, `2 + 3√-3`, `(1 - √-7)/2`, `3/4`.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fmt::render_surd_parts(f, &self.p, &self.q, &self.d, &self.r)
    }
}

impl AsRef<ComplexQuadraticSurd> for ComplexQuadraticSurd {
    #[inline]
    fn as_ref(&self) -> &ComplexQuadraticSurd {
        self
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::surd::tests::SeededStream;
    use dashu_macros::{ibig, rbig};

    fn cs(p: i64, q: i64, d: i64, r: i64) -> ComplexQuadraticSurd {
        ComplexQuadraticSurd::new(p, q, d, r)
    }

    #[test]
    fn construction_normalizes_canonically() {
        // √−12 = 2√−3: the square factor folds into q, sign stays negative.
        assert_eq!(
            ComplexQuadraticSurd::sqrt_part(-12).to_parts(),
            (&ibig!(0), &ibig!(2), &ibig!(-3), &ibig!(1))
        );
        // √−4 = 2i — a negative perfect square is NOT rational.
        assert_eq!(
            ComplexQuadraticSurd::sqrt_part(-4).to_parts(),
            (&ibig!(0), &ibig!(2), &ibig!(-1), &ibig!(1))
        );
        // Three-way gcd: (2 + 4√−3)/2 = 1 + 2√−3.
        assert_eq!(
            cs(2, 4, -3, 2).to_parts(),
            (&ibig!(1), &ibig!(2), &ibig!(-3), &ibig!(1))
        );
        // Negative denominator flips all signs.
        assert_eq!(
            cs(1, 1, -2, -2).to_parts(),
            (&ibig!(-1), &ibig!(-1), &ibig!(-2), &ibig!(2))
        );
        // q = 0 collapses to the rational field d = 1 — identical quadruple in both types.
        assert_eq!(
            cs(6, 0, -3, 4).to_parts(),
            (&ibig!(3), &ibig!(0), &ibig!(1), &ibig!(2))
        );
        assert_eq!(cs(6, 0, -3, 4), ComplexQuadraticSurd::from(rbig!(3 / 2)));
    }

    #[test]
    fn gaussian_rationals_slice() {
        // i² = −1, i⁴ = −4... wait, i⁴ = 1. (1+i)⁴ = −4.
        let i = ComplexQuadraticSurd::sqrt_part(-1);
        assert_eq!(&i * &i, ComplexQuadraticSurd::from(-1));
        assert_eq!(i.powi(4), ComplexQuadraticSurd::ONE);
        assert_eq!(cs(1, 1, -1, 1).powi(4), ComplexQuadraticSurd::from(-4));
        // 1/i = −i.
        assert_eq!(i.recip(), cs(0, -1, -1, 1));
        // (3+4i)(3−4i) = 25.
        assert_eq!(
            cs(3, 4, -1, 1) * cs(3, -4, -1, 1),
            ComplexQuadraticSurd::from(25)
        );
    }

    #[test]
    fn field_laws_seeded() {
        // Distributivity, the norm/trace identities, and inversion round trips over
        // seeded values in ℚ(√−7).
        let mut rng = SeededStream::new(0xC0FEE);
        for _ in 0..60 {
            let a = cs(
                rng.next_i64(30) - 15,
                rng.next_i64(20) - 10,
                -7,
                1 + rng.next_i64(6),
            );
            let b = cs(
                rng.next_i64(30) - 15,
                rng.next_i64(20) - 10,
                -7,
                1 + rng.next_i64(6),
            );
            let c = cs(
                rng.next_i64(30) - 15,
                rng.next_i64(20) - 10,
                -7,
                1 + rng.next_i64(6),
            );
            assert_eq!(&a * &(&b + &c), &(&a * &b) + &(&a * &c));
            assert_eq!((&a * &b).norm(), a.norm() * b.norm());
            assert_eq!((&a + &b).trace(), a.trace() + b.trace());
            assert_eq!(&a * &a.conjugate(), ComplexQuadraticSurd::from(a.norm()));
            if !a.is_zero() {
                assert_eq!((&a * &a.recip()), ComplexQuadraticSurd::ONE);
            }
        }
    }

    #[test]
    fn rational_parity_with_the_real_type() {
        // The quadruple of a rational is identical in both surd types, and every
        // operation both types expose agrees on it — the shared-kernel contract.
        use crate::surd::QuadraticSurd;
        let mut rng = SeededStream::new(0xFA21);
        for _ in 0..100 {
            let x = RBig::from_parts(
                IBig::from(rng.next_i64(40) - 20),
                (1 + rng.next_i64(9)).unsigned_abs().into(),
            );
            let y = RBig::from_parts(
                IBig::from(rng.next_i64(40) - 20),
                (1 + rng.next_i64(9)).unsigned_abs().into(),
            );
            let (rx, ry) = (
                QuadraticSurd::from(x.clone()),
                QuadraticSurd::from(y.clone()),
            );
            let (cx, cy) = (
                ComplexQuadraticSurd::from(x.clone()),
                ComplexQuadraticSurd::from(y.clone()),
            );
            let check = |r: &QuadraticSurd, c: &ComplexQuadraticSurd| {
                assert_eq!(r.to_parts(), c.to_parts());
            };
            check(&(&rx + &ry), &(&cx + &cy));
            check(&(&rx - &ry), &(&cx - &cy));
            check(&(&rx * &ry), &(&cx * &cy));
            if !y.is_zero() {
                check(&(&rx / &ry), &(&cx / &cy));
            }
            check(&rx.powi(3), &cx.powi(3));
        }
    }

    #[test]
    fn classification() {
        assert!(ComplexQuadraticSurd::from(7).is_rational());
        assert!(!ComplexQuadraticSurd::sqrt_part(-2).is_rational());
        assert_eq!(cs(6, 0, -1, 4).to_rational(), Some(rbig!(3 / 2)));
        assert_eq!(ComplexQuadraticSurd::sqrt_part(-2).to_rational(), None);
        assert_eq!(cs(-4, 0, -1, 2).is_integer(), Some(ibig!(-2)));
        assert_eq!(cs(3, 0, -1, 2).is_integer(), None);
        assert!(ComplexQuadraticSurd::ONE.is_one());
        assert!(ComplexQuadraticSurd::ZERO.is_zero());
        assert_eq!(cs(1, 1, -11, 2).norm(), rbig!(3));
        assert_eq!(cs(1, 1, -11, 2).trace(), rbig!(1));
    }

    #[test]
    fn sqrt_in_field_worked_vectors() {
        // (3 + 4i)² = −7 + 24i — the root comes back in the upper half-plane.
        assert_eq!(cs(-7, 24, -1, 1).sqrt_in_field(), Some(cs(3, 4, -1, 1)));
        // (1+i)² = 2i — the root comes back in the upper half-plane.
        assert_eq!(cs(0, 2, -1, 1).sqrt_in_field(), Some(cs(1, 1, -1, 1)));
        // −1 and −4 are rational: their canonical field is ℚ, where neither is a square.
        assert_eq!(ComplexQuadraticSurd::from(-1).sqrt_in_field(), None);
        assert_eq!(ComplexQuadraticSurd::from(-4).sqrt_in_field(), None);
        // ((2i))² = −4: as a ℚ(i) value the root exists.
        assert_eq!(
            cs(0, 2, -1, 1).powi(2).to_parts(),
            (&ibig!(-4), &ibig!(0), &ibig!(1), &ibig!(1))
        );
        // ω = (−1+√−3)/2 is the square of ω̄: both roots ±(1+√−3)/2·... the branch is
        // (1+√−3)/2 (q > 0), whose square is ω.
        let omega = cs(-1, 1, -3, 2);
        let root = omega.sqrt_in_field().expect("ω is a square in ℚ(√−3)");
        assert_eq!(root, cs(1, 1, -3, 2));
        assert_eq!(root.powi(2), omega);
        // Rationals: 9/4 → 3/2 (the nonnegative branch), 2 → None, 0 → 0.
        assert_eq!(
            ComplexQuadraticSurd::from(rbig!(9 / 4)).sqrt_in_field(),
            Some(ComplexQuadraticSurd::from(rbig!(3 / 2)))
        );
        assert_eq!(ComplexQuadraticSurd::from(2).sqrt_in_field(), None);
        assert_eq!(
            ComplexQuadraticSurd::ZERO.sqrt_in_field(),
            Some(ComplexQuadraticSurd::ZERO)
        );
        // √−2 has norm 2 — not a rational square, no root in ℚ(√−2) (it is quartic).
        assert_eq!(ComplexQuadraticSurd::sqrt_part(-2).sqrt_in_field(), None);
    }

    #[test]
    fn sqrt_in_field_round_trips_seeded() {
        // Every irrational t ∈ ℚ(√−7) (both parts nonzero) has t² recoverable — the
        // seeded chain: squares stay squares in a complex field.
        let mut rng = SeededStream::new(0x5C9A);
        let mut squares = 0;
        while squares < 60 {
            let t = cs(
                rng.next_i64(15) - 7,
                rng.next_i64(15) - 7,
                -7,
                1 + rng.next_i64(4),
            );
            let (tp, tq, _, _) = t.to_parts();
            // Both parts nonzero ⟺ t² keeps its irrational part (2pq ≠ 0). With p = 0,
            // t² = d·q²/r² collapses to a negative *rational* — whose canonical field
            // is ℚ, where it has no square root (the field decides, not the history).
            if tp.is_zero() || tq.is_zero() {
                continue;
            }
            let sq = t.powi(2);
            let root = sq.sqrt_in_field().expect("t² has the root t (up to sign)");
            assert_eq!(root.powi(2), sq);
            let (rp, rq, _, _) = root.to_parts();
            assert!(*rq > IBig::ZERO || (*rq).is_zero() && *rp >= IBig::ZERO);
            squares += 1;
        }
    }

    #[test]
    fn algebraic_integer_classification() {
        // The five rings' members are algebraic integers — seeded, one battery per base.
        use crate::{EisensteinInt, GaussianInt, SqrtNeg2Int, Tau7Int, Tau11Int};
        let mut rng = SeededStream::new(0xA1CB);
        for _ in 0..60 {
            let g = ComplexQuadraticSurd::from(GaussianInt::new(
                rng.next_i64(20) - 10,
                rng.next_i64(20) - 10,
            ));
            let e = ComplexQuadraticSurd::from(EisensteinInt::new(
                rng.next_i64(20) - 10,
                rng.next_i64(20) - 10,
            ));
            let n2 = ComplexQuadraticSurd::from(SqrtNeg2Int::new(
                rng.next_i64(20) - 10,
                rng.next_i64(20) - 10,
            ));
            let t7 = ComplexQuadraticSurd::from(Tau7Int::new(
                rng.next_i64(20) - 10,
                rng.next_i64(20) - 10,
            ));
            let t11 = ComplexQuadraticSurd::from(Tau11Int::new(
                rng.next_i64(20) - 10,
                rng.next_i64(20) - 10,
            ));
            for z in [g, e, n2, t7, t11] {
                assert!(z.is_algebraic_integer(), "{z} is a ring member");
            }
        }
        // Non-members: (1+i)/2 (trace 1, norm 1/2), τ₇/2, the non-integral rationals.
        assert!(!cs(1, 1, -1, 2).is_algebraic_integer());
        assert!(!cs(1, 1, -7, 4).is_algebraic_integer());
        assert!(!ComplexQuadraticSurd::from(rbig!(3 / 2)).is_algebraic_integer());
        // ω, i, √−2, τ₇, τ₁₁, and every integer.
        assert!(cs(-1, 1, -3, 2).is_algebraic_integer());
        assert!(ComplexQuadraticSurd::sqrt_part(-1).is_algebraic_integer());
        assert!(ComplexQuadraticSurd::sqrt_part(-2).is_algebraic_integer());
        assert!(cs(1, 1, -7, 2).is_algebraic_integer());
        assert!(cs(1, 1, -11, 2).is_algebraic_integer());
        assert!(ComplexQuadraticSurd::from(-7).is_algebraic_integer());
        // Seeded: agrees with the trace/norm criterion through the public methods.
        let mut rng = SeededStream::new(0xA1CD);
        for _ in 0..200 {
            let x = cs(
                rng.next_i64(30) - 15,
                rng.next_i64(20) - 10,
                -(2 + rng.next_i64(9)),
                1 + rng.next_i64(8),
            );
            let criterion = x.trace().is_int() && x.norm().is_int();
            assert_eq!(x.is_algebraic_integer(), criterion, "{x}");
        }
    }

    #[test]
    fn ring_embeddings_are_exact() {
        use crate::{EisensteinInt, GaussianInt, SqrtNeg2Int, Tau7Int, Tau11Int};
        // The five exact quadruples.
        assert_eq!(
            ComplexQuadraticSurd::from(GaussianInt::new(3, 4)).to_parts(),
            (&ibig!(3), &ibig!(4), &ibig!(-1), &ibig!(1))
        );
        // 2 − ω = (5 − √−3)/2 (canonicalization reduces nothing here).
        assert_eq!(
            ComplexQuadraticSurd::from(EisensteinInt::new(2, -1)).to_parts(),
            (&ibig!(5), &ibig!(-1), &ibig!(-3), &ibig!(2))
        );
        assert_eq!(
            ComplexQuadraticSurd::from(SqrtNeg2Int::new(3, 1)).to_parts(),
            (&ibig!(3), &ibig!(1), &ibig!(-2), &ibig!(1))
        );
        // 1 + 2τ₇ = 2 + √−7 (the gcd 2 cancels).
        assert_eq!(
            ComplexQuadraticSurd::from(Tau7Int::new(1, 2)).to_parts(),
            (&ibig!(2), &ibig!(1), &ibig!(-7), &ibig!(1))
        );
        assert_eq!(
            ComplexQuadraticSurd::from(Tau11Int::TAU11).to_parts(),
            (&ibig!(1), &ibig!(1), &ibig!(-11), &ibig!(2))
        );
        // The norm identity through complex arithmetic, one per ring.
        let g = ComplexQuadraticSurd::from(GaussianInt::new(3, 4));
        assert_eq!(&g * &g.conjugate(), ComplexQuadraticSurd::from(25));
        let e = ComplexQuadraticSurd::from(EisensteinInt::new(2, -1));
        assert_eq!(&e * &e.conjugate(), ComplexQuadraticSurd::from(7));
        let n2 = ComplexQuadraticSurd::from(SqrtNeg2Int::new(3, 1));
        assert_eq!(&n2 * &n2.conjugate(), ComplexQuadraticSurd::from(11));
        let t7 = ComplexQuadraticSurd::from(Tau7Int::new(1, 2));
        assert_eq!(&t7 * &t7.conjugate(), ComplexQuadraticSurd::from(11));
        let t11 = ComplexQuadraticSurd::from(Tau11Int::new(1, 1));
        assert_eq!(&t11 * &t11.conjugate(), ComplexQuadraticSurd::from(5));
        // Rational ring elements collapse to d = 1.
        assert_eq!(
            ComplexQuadraticSurd::from(GaussianInt::from(5)).to_parts(),
            (&ibig!(5), &ibig!(0), &ibig!(1), &ibig!(1))
        );
        assert_eq!(
            ComplexQuadraticSurd::from(EisensteinInt::from(5)),
            ComplexQuadraticSurd::from(5)
        );
    }

    #[test]
    fn notation_round_trips() {
        for (s, text) in [
            (cs(0, 1, -3, 1), "√-3"),
            (cs(0, 2, -3, 1), "2√-3"),
            (cs(0, -2, -3, 1), "-2√-3"),
            (cs(1, 1, -7, 2), "(1 + √-7)/2"),
            (cs(1, -1, -7, 2), "(1 - √-7)/2"),
            (cs(0, -1, -2, 3), "(-√-2)/3"),
            (cs(2, 3, -3, 1), "2 + 3√-3"),
            (ComplexQuadraticSurd::from(-7), "-7"),
            (ComplexQuadraticSurd::from(rbig!(3 / 4)), "3/4"),
            (ComplexQuadraticSurd::ZERO, "0"),
        ] {
            assert_eq!(s.to_string(), text);
            assert_eq!(text.parse::<ComplexQuadraticSurd>().unwrap(), s, "{text}");
        }
        // The parser ignores whitespace and accepts the spaced Display forms verbatim.
        assert_eq!(
            "(1 + √-7)/2".parse::<ComplexQuadraticSurd>().unwrap(),
            cs(1, 1, -7, 2)
        );
        assert_eq!(
            "2 + 3√-3".parse::<ComplexQuadraticSurd>().unwrap(),
            cs(2, 3, -3, 1)
        );
        // Radicand discipline: √0 and √1 fold away rationally; whitespace is ignored
        // ("2 √-3" is 2√-3); a real radicand is an error.
        assert_eq!(
            "√1".parse::<ComplexQuadraticSurd>().unwrap(),
            ComplexQuadraticSurd::ONE
        );
        assert_eq!(
            "2√0".parse::<ComplexQuadraticSurd>().unwrap(),
            ComplexQuadraticSurd::ZERO
        );
        assert_eq!(
            "2 √-3".parse::<ComplexQuadraticSurd>().unwrap(),
            cs(0, 2, -3, 1)
        );
        for bad in [
            "",
            "()",
            "3+",
            "√",
            "√-",
            "--3",
            "√-3+√-2",
            "(1+√-7",
            "3/0",
            "3/",
            "√3",
            "3+4",
        ] {
            assert!(
                bad.parse::<ComplexQuadraticSurd>().is_err(),
                "{bad:?} should not parse"
            );
        }
    }

    #[test]
    fn mixed_fields_panic_in_arithmetic() {
        let a = ComplexQuadraticSurd::sqrt_part(-2);
        let b = ComplexQuadraticSurd::sqrt_part(-3);
        assert!(std::panic::catch_unwind(|| &a + &b).is_err());
        assert!(std::panic::catch_unwind(|| &a * &b).is_err());
        // The rational side is always compatible.
        let _ = &a + ComplexQuadraticSurd::ONE;
        let _ = ComplexQuadraticSurd::from(2) * &b;
    }

    #[test]
    fn panics_on_degenerate_construction() {
        assert!(std::panic::catch_unwind(|| cs(1, 1, 2, 1)).is_err()); // real radicand
        assert!(std::panic::catch_unwind(|| cs(1, 1, 0, 1)).is_err()); // zero radicand
        assert!(std::panic::catch_unwind(|| cs(1, 1, -2, 0)).is_err()); // zero denominator
        assert!(std::panic::catch_unwind(|| ComplexQuadraticSurd::sqrt_part(0)).is_err());
        assert!(std::panic::catch_unwind(|| ComplexQuadraticSurd::sqrt_part(3)).is_err());
        assert!(std::panic::catch_unwind(|| ComplexQuadraticSurd::ZERO.recip()).is_err());
        // The rationals-only escape hatch: q = 0 ignores d's sign.
        assert_eq!(cs(3, 0, -3, 1), ComplexQuadraticSurd::from(3));
    }
}
