//! **Quadratic field arithmetic** for [dashu] — real quadratic surds `ℚ(√d)`, the
//! complete family of five norm-Euclidean imaginary integer rings (`GaussianInt` = ℤ\[i\],
//! `EisensteinInt` = ℤ\[ω\], `SqrtNeg2Int` = ℤ\[√−2\], `Tau7Int` = ℤ\[(1+√−7)/2\],
//! `Tau11Int` = ℤ\[(1+√−11)/2\]), and exact **periodic continued fractions** (Lagrange's
//! signature of the quadratic world) — built on the published `dashu-int` /
//! `dashu-ratio` / `dashu-base` crates and the workspace sibling `dashu-ntheory`.
//!
//! This crate lives in the standalone [`dashu-extras`] repository (separate from the core dashu
//! workspace) and depends only on the *published* `dashu-*` crates and `dashu-ntheory` by
//! default. It requires `std` and is deterministic throughout (pinned tie rules, seeded
//! tests).
//!
//! # Conventions
//!
//! Mixed irrational fields panic ("one value, one field" — the `dashu-int` ring-identity
//! precedent); the order is still total across fields, by exact bracket refinement. Outputs
//! are sector-canonical everywhere (`factor()` sorts by (norm, coords)); the power method
//! takes `usize` (`powi`) — a negative power goes through `recip` first. On the forms
//! module the same rule reads: mixed discriminants panic in
//! [`QuadraticForm::compose`], and structural equality there is class equality.
//!
//! # Status
//!
//! **v1, Phase 2 and Phase 3 (the forms) are all complete** (2026-10, 2026-10, 2026-12).
//! What this crate ships: the
//! [`QuadraticSurd`] family with canonical forms, exact total order and field
//! structure; [`ComplexQuadraticSurd`] — the `d < 0` fields over the same shared
//! kernels, ℚ(i) as the `d = −1` slice, all five integer rings embedded;
//! [`PeriodicContinuedFraction`] — the emphasized feature, the exact surd ↔
//! periodic-CF correspondence both ways, with convergents; Pell's equation; the
//! **complete family of five norm-Euclidean rings** ([`GaussianInt`], [`EisensteinInt`],
//! [`SqrtNeg2Int`], [`Tau7Int`], [`Tau11Int`]) over one sealed base trait, with
//! `xgcd`, algebraic-integer predicates, ring primality and **canonical
//! factorization** (on `dashu-ntheory`'s primality and factoring); the **binary
//! quadratic forms** of negative discriminant ([`QuadraticForm`] and
//! [`reduced_forms`] — reduction, Dirichlet composition and the class group of the
//! imaginary quadratic order, whose class-number-1 discriminants are exactly those
//! five rings); Cornacchia's algorithm ([`cornacchia`] — the principal form's
//! representation question, `t² + |d|·v² = 4n` from a root of `d` mod `n`, completing
//! the classical pair with the class group); the
//! `poly`/`ball`/`serde`/`rand` integrations; the `dashu-algebraic`
//! conversions (that crate's `quadratic` feature, Stages Q and R — both directions,
//! real and complex, the full degree-2 correspondence); the python fuzz oracle
//! in `fuzz/`; and the cross-cutting stress suite.
//!
//! [`GaussianInt`]: crate::GaussianInt
//! [`EisensteinInt`]: crate::EisensteinInt
//! [`cornacchia`]: crate::cornacchia
//!
//! [dashu]: https://github.com/cmpute/dashu
//! [`dashu-extras`]: https://github.com/cmpute/dashu-extras

#![deny(missing_docs)]
#![deny(clippy::dbg_macro)]
#![deny(clippy::let_underscore_must_use)]

/// The sealed `QuadraticBase` trait and the shipped bases — the complete family of
/// five: Gaussian, Eisenstein, SqrtNeg2, Tau7, Tau11.
pub mod bases;
/// The periodic continued fraction — the (P, Q) iteration, the exact inverse,
/// convergents, and the bracket notation.
mod cf;
/// Cross-type conversions and the in-field square root.
mod convert;
/// Cornacchia's algorithm — the principal form's representation of `4n`.
mod cornacchia;
/// The complex quadratic surd — the `d < 0` fields over the same shared kernels.
mod csurd;
/// `Display` for the crate's types.
mod fmt;
/// Binary quadratic forms of negative discriminant — reduction, Dirichlet composition,
/// and the class group of the imaginary quadratic order.
mod forms;
/// The arithmetic kernels shared by the two surd types (crate-internal).
mod kernel;
/// Operator overloads (`Neg`/`Add`/`Sub`/`Mul`/`Div` over the ref/value matrix).
mod ops;
/// Pell's equation from the period of √d.
mod pell;
/// The dashu-poly coefficient tier for the quadratic types (feature `poly`).
#[cfg(feature = "poly")]
mod poly_impls;
/// The generic norm-Euclidean `QuadraticInteger<B>` — arithmetic, `div_rem`, gcd,
/// canonicalization, primality.
mod quad_int;
/// The real quadratic surd — canonical form, normalization, arithmetic, sign and order.
mod surd;
/// Third-party integrations (`serde`, `rand`), each behind its feature.
pub mod third_party;

pub use bases::{Eisenstein, Gaussian, SqrtNeg2, Tau7, Tau11};
pub use cf::{Convergents, ParseContinuedFractionError, PeriodicContinuedFraction};
pub use cornacchia::cornacchia;
pub use csurd::{ComplexQuadraticSurd, ParseComplexSurdError};
pub use forms::{QuadraticForm, reduced_forms};
pub use pell::{pell_fundamental, pell_negative};
pub use quad_int::{ParseQuadraticIntegerError, QuadraticInteger};
pub use surd::QuadraticSurd;

/// The Gaussian integers ℤ\[i\]: the square lattice, four units.
pub type GaussianInt = QuadraticInteger<Gaussian>;

/// The Eisenstein integers ℤ\[ω\]: the hexagonal lattice, six units.
pub type EisensteinInt = QuadraticInteger<Eisenstein>;

/// The ℤ\[√−2\] integers: the √2-stretched square lattice, two units.
pub type SqrtNeg2Int = QuadraticInteger<SqrtNeg2>;

/// The ℤ\[(1+√−7)/2\] integers: the ≈69.3° lattice, two units.
pub type Tau7Int = QuadraticInteger<Tau7>;

/// The ℤ\[(1+√−11)/2\] integers: the ≈73.2° lattice, two units.
pub type Tau11Int = QuadraticInteger<Tau11>;
