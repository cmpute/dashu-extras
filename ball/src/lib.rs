//! Arbitrary-precision **ball (interval) arithmetic** for [dashu], built on the published
//! `dashu-float` / `dashu-int` / `dashu-base` crates.
//!
//! A ball `[mid ± rad]` is a midpoint plus a nonnegative radius that rigorously bounds the
//! distance from the midpoint to the true mathematical value. Every operation rounds the radius
//! *outward*, so a ball always encloses the exact result — the data structure for verified
//! real/complex arithmetic, exact special-function evaluation, and computer-assisted proof.
//!
//! This crate lives in the standalone [`dashu-extras`] repository (separate from the core dashu
//! workspace) and depends only on the *published* `dashu-*` crates. It requires `std` (the
//! transcendental `Radius` bounds reuse `libm`).
//!
//! # Conventions
//!
//! Precision is **per-operation**: transcendentals, division and powering take an explicit
//! `prec: usize` (the working precision of *that* call), while the `+`/`-`/`*`/`/` operators
//! default to keeping the operands' precision (the max midpoint bit-length). Comparison is
//! partial (`None` on overlap); every boolean predicate (`is_positive`, `contains`, ...) is a
//! *proven* statement, never a heuristic. Integer read-back splits by question:
//! [`Ball::get_unique_int`] asks "which single integer does the ball contain?",
//! [`Ball::floor`] asks "which unit interval does the ball lie in?".
//!
//! # Status
//!
//! The initial port (Stages 0–12) is complete: the [`Radius`] type (the one
//! new primitive; see the [`radius`] module), the [`Ball`] type with its full arithmetic and
//! transcendental surface, decimal IO and conversions, the [`CBall`] complex type — structure,
//! arithmetic, comparison, and the full transcendental surface (principal branches, standard
//! cut conventions) — plus the `rand`/`num-order` integrations. Special functions (gamma, zeta,
//! …) are planned follow-up work.
//!
//! [dashu]: https://github.com/cmpute/dashu
//! [`dashu-extras`]: https://github.com/cmpute/dashu-extras

#![deny(missing_docs)]
#![deny(clippy::dbg_macro)]
#![deny(clippy::let_underscore_must_use)]

/// The radius type and its arithmetic.
pub mod radius;
/// Transcendental bounds on a [`Radius`](radius::Radius) (`sqrt`, `exp`, `log`, `sinh`, …).
mod radius_bounds;

/// Core arithmetic & radius propagation: `add`/`sub`/`mul`/`sqr`/`div`/`inv`/`fma`/…
mod add;
/// The real-ball type: the interval `[mid ± rad]`.
pub mod ball;
/// The complex-ball type: `CBall { re, im }` — structure, arithmetic, comparison.
pub mod cball;
/// Comparison and set operations on [`Ball`](ball::Ball) and [`CBall`](cball::CBall).
mod cmp;
mod div;

/// Decimal rendering of a [`Ball`](ball::Ball) (`Display`): the `[mid +/- rad]` layout.
pub mod fmt;

/// Parsing decimal strings into a [`Ball`](ball::Ball) (`FromStr`).
pub mod parse;

/// Conversions to/from the other numeric types (`IBig`, primitives, `FBig`, `f64`).
pub mod convert;

/// Transcendental functions on [`Ball`](ball::Ball) (`exp`/`log`, trig, hyperbolic, constants).
mod math;
mod mul;
/// Operator overloads (`Add`/`Sub`/`Mul`/`Div`/`Neg`).
mod ops;
/// Powers, roots, and integer-power functions on [`Ball`](ball::Ball); the complex modulus/sign.
mod root;
/// Proven sign and zero-containment predicates; the exact complex-ball rotations.
mod sign;
/// Third-party integrations (`num-order`, `rand`), each behind its feature.
pub mod third_party;

pub use ball::Ball;
pub use cball::CBall;
pub use math::consts::{e, log_sqrt_2pi, log2, log10, pi, sqrt_pi};
pub use radius::Radius;
