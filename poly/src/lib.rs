//! Dense univariate **polynomial arithmetic** for [dashu] — exact algorithms over ℤ, ℚ, ℤ/n
//! and 𝔽_p, validated numerics over the float tier — built on the published `dashu-int` /
//! `dashu-ratio` / `dashu-base` crates.
//!
//! One generic type [`Poly`] over an *algebraic tier hierarchy* of coefficient traits
//! ([`Ring`], [`IntegralDomain`], [`GcdRing`], [`Field`], [`ApproxField`]): the tier bound
//! states which algebra the coefficient operators implement, so pseudo-division and content are
//! selected over ℤ, monic division over ℚ, `Result`-shaped division over ℤ/n, and validated
//! numerics over floats — by trait bounds, not by copy-pasted per-type code.
//!
//! This crate lives in the standalone [`dashu-extras`] repository (separate from the core dashu
//! workspace) and depends only on the *published* `dashu-*` crates. It requires `std`.
//!
//! # Status
//!
//! The initial build-out (Stages 0–17) is complete: the coefficient algebra (tier
//! traits, capability markers, `Ring`/`IntegralDomain` for `IBig`/`RBig`/`Relaxed`, the signed
//! primitives **and both ℤ/n backends** — `Reduced` and `Montgomery` as `Ring + TryField` —
//! plus the `FBig`/`CBig` approximate tier) and the `Poly` type — storage, the normalization
//! invariant, construction, accessors, the full arithmetic surface (add/sub/mul/pow, field
//! division with `div_exact`/`divides`, pseudo-division), the seeded Horner
//! evaluation/composition primitive, canonical forms (content/primitive part/`Display`), the
//! GCD family (monic Euclid with `lcm`/`xgcd`, fraction-free PRS over ℤ), resultant and
//! discriminant, Yun squarefree decomposition; `PolyInCtx`/`ModPoly` over ℤ/n with
//! `Result`-shaped division and inversion, Horner evaluation and monic normalization;
//! `FpRing`/`FpPoly`, the certified prime-field surface — the modulus passes
//! `is_probable_prime` once per ring, and division, gcd and factorization are infallible
//! on it;
//! the 𝔽_p primitives behind radical root-taking (`nth_root` by
//! Adleman–Manders–Miller, the quadratic extension `𝔽_p²`) and root finding under the
//! splits-completely contract (`FpPoly::roots_split`/`root_split`: radicals in degrees
//! 2–4, random splitting above, every answer verified against the polynomial);
//! factorization over 𝔽_p (Cantor–Zassenhaus) and ℤ
//! (Hensel + recombination); Sturm sequences, real-root isolation and exact comparison;
//! validated evaluation and ball-certified roots; and the float tier with complex root
//! finding (Durand–Kerner). Integer number theory — the primality behind ℤ factorization's
//! good-prime scan — is `dashu-ntheory`'s, on which this crate depends. The
//! coefficient-trait design was fixed by a full review of the
//! dashu v0.6 API surface; the data-structure discipline (ascending storage, eager normalization,
//! inline-first buffers) is the standard bignum-library one; the capability requirements are
//! back-derived from the future `dashu-algebraic` crate.
//!
//! # Conventions
//!
//! Coefficient lists are **ascending** (`coeffs[i]` multiplies `x^i`); `Display` renders
//! descending. Canonical outputs throughout: gcds/factors primitive with positive lc over ℤ,
//! monic over fields and ℤ/p; the randomized factorizations are deterministic by default
//! (the PRNG seed derives from the coefficients) and the 𝔽_p root lists come out sorted by
//! residue. The algebraic tier decides the division story — monic division over fields,
//! fraction-free pseudo-division over ℤ, `Result`-shaped over ℤ/n — and the power method
//! takes `usize` (`pow`): a negative power is a division, not a `pow`.
//!
//! # Example
//!
//! ```
//! use dashu_int::IBig;
//! use dashu_poly::{poly, IntPoly};
//!
//! // x² + 7x + 6 = (x + 1)(x + 6) — ascending coefficient list (coeffs[i] is the x^i term)
//! let f: IntPoly = poly![6, 7, 1];
//! assert_eq!(f.degree(), Some(2));
//! assert_eq!(f.lc(), Some(&IBig::from(1)));
//! assert_eq!(f.const_term(), Some(&IBig::from(6)));
//! ```
//!
//! [dashu]: https://github.com/cmpute/dashu
//! [`dashu-extras`]: https://github.com/cmpute/dashu-extras

#![deny(missing_docs)]
#![deny(clippy::dbg_macro)]
#![deny(clippy::let_underscore_must_use)]

/// Inline capacity of a [`Poly`]'s coefficient buffer before it spills to the heap.
///
/// Degrees 0–3 (constants, linear, quadratic) dominate the small-polynomial regimes where
/// allocation churn actually hurts — GCD remainder-chain heads, division by low-degree divisors,
/// Taylor shifts — so up to `POLY_INLINE_CAP` coefficients live inline in the `Poly` value
/// itself and a small polynomial never touches the allocator. A crate-level
/// constant (not a per-type const-generic parameter): one knob, one documented default, and
/// `Poly<C>` keeps a single spelling everywhere.
pub const POLY_INLINE_CAP: usize = 4;

/// The certified prime-field surface: `FpRing`/`FpPoly` — 𝔽_p as a ring whose modulus
/// passed `is_probable_prime`, with polynomials whose division, gcd and factorization are
/// infallible.
pub mod fp;
/// The prime-field primitives behind radical root-taking: the q-th root of a q-th power
/// (Adleman–Manders–Miller) and the quadratic extension `𝔽_p² = 𝔽_p[s]/(s² − c)`.
pub mod fp_ext;
/// Polynomials over context-carrying coefficients (ℤ/n): `PolyInCtx`/`ModPoly`.
pub mod in_ctx;
/// The `poly![a, b, c]` construction macro (ascending coefficient list).
pub mod macros;
/// The dense univariate polynomial type and its structural API.
pub mod poly;
/// The coefficient algebra: tier traits and capability markers.
pub mod ring;

/// Addition and subtraction: slice kernels and the `Poly` surface.
mod add;
/// The approximate tier: per-op precision, magnitude analysis, complex roots (Stage 17).
mod approx;
/// Ball integration: validated evaluation, proven signs, ball roots (Stage 16).
mod ball_eval;
/// Content, primitive part, and the canonical forms per tier.
mod content;
/// Cross-type conversions and rational lifting for the approximate tier.
mod convert;
/// Division over fields, exact division, truncated multiplication.
mod div;
/// The seeded Horner evaluation/composition primitive.
mod eval;
/// Factorization over prime fields: Rabin, DDF, EDF (Cantor–Zassenhaus), roots mod p.
mod factor_fp;
/// The ℤ factorization: good-prime selection, Hensel lifting and recombination.
mod factor_z;
/// `Display` — human-readable decimal rendering (descending powers).
mod fmt;
/// Greatest common divisors: monic Euclid over fields (Stage 6), PRS over gcd rings (Stage 7).
mod gcd;
/// Kronecker-substitution multiplication for `IntPoly` — the packed fast path.
mod kronecker;
/// Kronecker-substitution multiplication for the ℤ/n backends — the packed fast path.
mod kronecker_mod;
/// Rational lifting — the Tier-3 glue.
mod lift;
/// Multiplication, squaring and scalar operations.
mod mul;
/// Operator overloads (`Add`/`Sub`/`Mul`/`Neg`/`Div`/`Rem` over the ref/value matrix).
mod ops;
/// `FromStr` for the `Display` syntax (Stage 17).
mod parse;
/// Powering, differentiation and integration.
mod pow;
/// Resultant and discriminant.
mod resultant;
/// Real root isolation, refinement, integer parts.
mod roots;
/// Root finding under the splits-completely contract — the engines behind
/// `FpPoly::roots_split`/`root_split`: radicals in degrees 2–4, random splitting above.
mod roots_split;
/// Squarefree decomposition (Yun), the squarefree predicate, deflation.
mod squarefree;
/// Sturm sequences and exact real-root counting.
mod sturm;

pub use ball_eval::{eval_ball, sgn_at};
pub use factor_fp::FpCoefficient;
pub use factor_z::factor_over_z;
pub use fp::{FpBarrettPoly, FpBarrettRing, FpMontyPoly, FpMontyRing, FpPoly, FpRing};
pub use fp_ext::{Fp2Barrett, Fp2Monty, QuadraticExt, QuadraticExtElem, nth_root};
pub use in_ctx::{ModPoly, PolyInCtx};
pub use lift::CanLiftRational;
pub use parse::ParsePolyError;
pub use poly::{IntPoly, Poly, RatPoly};
pub use ring::{
    ApproxField, CtxFree, ExactDiv, Field, GcdRing, IntegralDomain, NonInvertible, One, Ring,
    SignedRing, TryField, Zero,
};
pub use sturm::SturmSequence;
