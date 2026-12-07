//! The coefficient algebra: tier traits and capability markers.
//!
//! The polynomial algorithms of this crate are written against an *algebraic tier* of the
//! coefficient, never against bare [`std::ops`] alone: the same operator means different things
//! per dashu type (`IBig::Div` truncates, `RBig::Div` is exact field division, `FBig::Div`
//! rounds), so a bound must state *which algebra* is meant. The shapes were fixed by a full
//! review of the dashu v0.6 API surface; the traits are crate-local (implemented for
//! dashu's foreign types, which is orphan-rule-legal) so that a later promotion to `dashu-base`
//! is a mechanical trait move.
//!
//! # Tiers
//!
//! - **Tier 0** — [`Zero`]/[`One`], static constructors for context-free types, satisfied by
//!   blanket impls over `Ring<Ctx = ()>` (derived, never hand-written).
//! - **Tier 1** — [`Ring`] (`type Ctx` + context-threaded construction), [`IntegralDomain`]
//!   (cancellation law), [`GcdRing`] (unit-canonical gcd), [`Field`] (exact inverse),
//!   [`ApproxField`] (rounding inverse — no cancellation, never GCD over it).
//! - **Markers** — [`CtxFree`], [`SignedRing`], [`TryField`]: the compile-time translation of
//!   a generic ring's runtime capability queries. ℤ/n elements are `Ring + TryField` and
//!   nothing more — `IntegralDomain` would be a lie for composite moduli, so ℤ/p algorithms
//!   are `Result`-shaped (fallible division) instead of relying on `Div`'s panic.
//!
//! # Coherence constraint
//!
//! Nothing may hand-implement the Tier-0 traits for a type implementing `Ring<Ctx = ()>`, and
//! `Poly` must never implement `Ring` (the blanket would conflict; composition is served by
//! `eval` with a polynomial value type instead).
//!
//! [`std::ops`]: std::ops

mod impls;

use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};
use dashu_base::{Inverse, Signed};

/// The additive identity, for coefficient rings whose arithmetic context is trivial.
///
/// Derived by blanket impl from [`Ring<Ctx = ()>`](Ring "Ring") — never hand-written (the
/// coherence constraint above): every context-free ring gets its zero from `zero_in(&())`.
/// Types with a non-trivial context (ℤ/n) cannot have a static zero at all; their zeros are
/// created through the context handle.
pub trait Zero {
    /// Returns the additive identity.
    fn zero() -> Self;
}

/// The multiplicative identity, for coefficient rings whose arithmetic context is trivial.
///
/// Derived by blanket impl from [`Ring<Ctx = ()>`](Ring "Ring") — see [`Zero`].
pub trait One {
    /// Returns the multiplicative identity.
    fn one() -> Self;
}

/// A ring: `+`, `-`, `*`, negation — with an arithmetic context.
///
/// This is the base tier every polynomial kernel is generic over: no division, no cancellation
/// law, no ordering. The supertraits carry the by-value operators, `Clone` (the kernel
/// buffer-construction model: results are built by cloning input slices), and the
/// **higher-ranked reference forms** the kernel inner loops are written against —
/// `acc[k] += a[i].clone() * &b[j]` and `acc[k] += &c` need `C * &C -> C` and `C += &C`,
/// neither of which is implied by the by-value supertraits. These live in supertrait (not
/// `where`-clause) position because trait where-clauses do not propagate to users of a bound
/// (a rustc limitation), while supertraits do; the price is that only `Self`-receiver forms
/// are expressible, so a reference *receiver* (`&C * &C`) cannot be bounded at all — hence the
/// one left-operand clone in the multiplication idiom. All planned coefficients implement the
/// full operator matrix (dashu macro-generates it; std does the same for the primitives), so
/// the bounds are free.
///
/// There is deliberately **no way to recover a context from a value**: dashu-int keeps the
/// ring handle inside `Reduced`/`Montgomery` private (`repr()` is crate-internal there), so a
/// `ctx_of(&self) -> Self::Ctx` method would be unimplementable for exactly the
/// context-carrying coefficients this design exists for. Consumers that need the context
/// thread it themselves — [`PolyInCtx`](crate::PolyInCtx) owns its handle by value.
pub trait Ring:
    Clone
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + PartialEq
    + for<'a> AddAssign<&'a Self>
    + for<'a> SubAssign<&'a Self>
    + for<'a> MulAssign<&'a Self>
    + for<'a> Mul<&'a Self, Output = Self>
{
    /// The arithmetic context handle — the ring "the value lives in" when that is not
    /// recoverable from the value alone (ℤ/n's `&ConstDivisor`). `()` for every context-free
    /// coefficient.
    type Ctx: Clone;

    /// The additive identity of the ring the context designates.
    fn zero_in(ctx: &Self::Ctx) -> Self;
    /// The multiplicative identity of the ring the context designates.
    fn one_in(ctx: &Self::Ctx) -> Self;
    /// Tests against the canonical zero of the ring.
    fn is_zero(&self) -> bool;
    /// Tests against the canonical one of the ring.
    fn is_one(&self) -> bool;

    /// Packed-multiplication fast path (Kronecker substitution): `Some(a·b)` when this
    /// coefficient type has a packed kernel and its cost model engages, `None` to take
    /// the generic schoolbook convolution. A crate-internal *performance* hook, not
    /// algebra — an implementation must return exactly the convolution, and the
    /// multiplication kernel in `crate::mul` is the only caller. The context-carrying
    /// form serves both the ctx-free types (`Ctx = ()`) and the ℤ/n backends.
    fn kron_mul_in(_a: &[Self], _b: &[Self], _ctx: &Self::Ctx) -> Option<Vec<Self>> {
        None
    }
}

/// An integral domain: a [`Ring`] obeying the cancellation law
/// `a*b == a*c && !a.is_zero() ⇒ b == c`.
///
/// Degree arithmetic (`deg(fg) == deg f + deg g`) and every exact identity generic over
/// coefficients live at this tier. Deliberately **not** implemented for ℤ/n (composite moduli
/// have zero divisors) or the approximate tier (rounding breaks cancellation).
pub trait IntegralDomain: Ring {}

/// An integral domain with a unit-canonical gcd.
///
/// Enables content, primitive part, pseudo-division and the PRS algorithm family. Over ℤ the
/// canonical form is *positive* (`gcd(0, 0) == 0`); the `RBig` impl is built in this crate from
/// the integer gcd.
pub trait GcdRing: IntegralDomain {
    /// The unit-canonical greatest common divisor of `self` and `rhs` (`gcd(0, 0) == 0`).
    fn gcd(&self, rhs: &Self) -> Self;
}

/// Exact quotient by a divisor that divides `self` — the PRS family's scalar division.
///
/// The pseudo-remainder/subresultant theorems guarantee exactness at every site this is used,
/// so the contract is *checked in debug and trusted in release* for the primitive and rational
/// families (a non-exact division in release silently truncates or rounds); over ℤ it cannot
/// be violated silently — [`dashu-int`'s exact division](dashu_base::DivExact) reports a
/// non-divisor as `None`, which panics here in every build. Crate-local rather than a
/// dashu-base bound because no upstream trait covers both families this needs: ℤ divides
/// exactly through that Hensel division, the primitives through `/`, ℚ through its field
/// `Div` — same obligation, different operator.
pub trait ExactDiv: Ring {
    /// The exact quotient `self / rhs`, assuming `rhs` divides `self`.
    fn exact_div(&self, rhs: &Self) -> Self;
}

/// An exact field: `Div` is multiplication by the exact inverse; [`Inverse::inv`] never rounds.
///
/// Monic division, monic GCD and Yun's algorithm are generic over this tier. Approximate types
/// (floats, complexes) implement [`ApproxField`] instead — never this: GCD/factorization code
/// generic over `Field` would be silently wrong over rounding arithmetic. The higher-ranked
/// `Div<&Self>` supertrait is the division kernels' form (`lead.clone() / &divisor_lead` —
/// same one-clone rule as [`Ring`]'s products).
pub trait Field:
    IntegralDomain + Inverse<Output = Self> + Div<Output = Self> + for<'a> Div<&'a Self, Output = Self>
{
}

/// A field whose division/inverse *round*: no cancellation law, no exact identities.
///
/// Evaluation and numeric algorithms only — never GCD/factorization.
pub trait ApproxField:
    Ring + Inverse<Output = Self> + Div<Output = Self> + for<'a> Div<&'a Self, Output = Self>
{
}

/// Marker: the coefficient needs no arithmetic context (`Ring<Ctx = ()>`).
///
/// Gates the ctx-free inherent surface of `Poly<C>` and Tier-0 eligibility.
pub trait CtxFree: Ring<Ctx = ()> {}

/// Marker: an ordered integral domain — canonical forms need a sign (positive leading
/// coefficients over ℤ, Sturm sequences). `CBig` is correctly excluded (ℂ admits no order).
pub trait SignedRing: IntegralDomain + Signed {}

/// Division/inverse that may *fail at runtime* — a ring-domain error as a type.
///
/// This is the whole story for ℤ/n: `Reduced`/`Montgomery` are `Ring + TryField` and nothing
/// more, and ℤ/p algorithms are `Result`-shaped, always *probing* [`TryField::inv_in`] instead
/// of relying on `Div`'s panic. Every [`Field`] is a total
/// `TryField` via the blanket impl.
pub trait TryField: Ring {
    /// The exact inverse of `x` in the ring the context designates, or `None` if `x` is a
    /// non-unit.
    fn inv_in(x: &Self, ctx: &Self::Ctx) -> Option<Self>;
}

impl<T: Ring<Ctx = ()>> Zero for T {
    #[inline]
    fn zero() -> Self {
        Self::zero_in(&())
    }
}

impl<T: Ring<Ctx = ()>> One for T {
    #[inline]
    fn one() -> Self {
        Self::one_in(&())
    }
}

impl<T: Ring<Ctx = ()>> CtxFree for T {}

impl<T: IntegralDomain + Signed> SignedRing for T {}

impl<T: Field> TryField for T {
    #[inline]
    fn inv_in(x: &Self, _ctx: &Self::Ctx) -> Option<Self> {
        Some(x.clone().inv())
    }
}

/// Division/inversion failed: the coefficient has no inverse in its ring.
///
/// The ℤ/p-tier error — hit when a leading coefficient turns out to be a non-unit, e.g. over
/// ℤ/n with composite `n`. Never produced by a panic: algorithms probe
/// [`TryField::inv_in`] first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NonInvertible;

impl core::fmt::Display for NonInvertible {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("coefficient has no inverse in the ring")
    }
}

impl std::error::Error for NonInvertible {}
