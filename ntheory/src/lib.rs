//! **Elementary number theory** for [dashu] — primality testing, integer factorization and
//! the multiplicative structure of the integers, built on the published `dashu-int` /
//! `dashu-base` crates.
//!
//! This crate lives in the standalone [`dashu-extras`] repository (separate from the core dashu
//! workspace) and depends only on the *published* `dashu-*` crates and on `rand` (the
//! engines' generator). It requires `std` and is deterministic throughout (fixed bases and
//! parameters, value-derived seeds — bit-identical across runs). It is the floor crate of that
//! workspace: `dashu-poly` and `dashu-quadratic` depend on it, it depends on no sibling, and
//! it has no features.
//!
//! # The surface
//!
//! Free functions at the crate root, over `UBig`:
//!
//! - [`is_probable_prime`] — primality: *proven* through 64 bits by deterministic
//!   Miller–Rabin, *probable* beyond by BPSW.
//! - [`next_prime`] / [`prev_prime`] — the primes neighboring a value: the least prime above
//!   it and the greatest below, each by [`is_probable_prime`]'s verdict.
//! - [`factor`] — the canonical prime factorization: the primes ascending with their
//!   exponents.
//! - [`factor_td`] / [`factor_rho`] / [`factor_siqs`] — the same factorization by one engine
//!   each: trial division alone, Pollard's rho at every split, the self-initializing quadratic
//!   sieve at every split. `factor` runs two fixed-budget stages ahead of its size dispatch —
//!   the Fermat scan for the primes-close cofactors, Pollard's `p − 1` (from 64 bits up) for
//!   the smooth-`p − 1` ones — and dispatches between rho and the sieve by size.
//! - [`factor_pm1`] / [`factor_fermat`] — the same factorization with one of those stages at
//!   every split: Pollard's `p − 1` unbounded by size, the Fermat scan without the `p − 1`
//!   stage behind it.
//! - [`squarefree_part`] — the decomposition `n = f²·d₀` with `d₀` squarefree, as `(d₀, f)`.
//! - [`is_squarefree`] — whether `n` is divisible by no square but 1.
//! - [`prime_segments`] / [`primes_up_to`] — the primes by segment, and all of them at once:
//!   the sieve of Eratosthenes, segmented and odd-only, so a large limit costs no more than
//!   one segment in memory.
//! - [`primorial`] / [`primorial_segments`] — the product of the primes up to a limit, whole
//!   or as one piece per sieve segment.
//! - [`product_tree`] / [`product`] — the balanced product tree, and the balanced product
//!   with the small factors first.
//! - [`remainder_tree`] / [`remainder_tree_pieces`] / [`batch_remainders`] — `x` reduced
//!   against many moduli at once: the batch trial division of a product-tree descent, whole
//!   or by pieces — with the descent's own primitives ([`remainder_levels`], [`step_level`],
//!   [`node_residue`]) public for consumers that drive it level by level.
//! - [`invert_batch`] — the modular inverses of many elements under one modulus in one
//!   call: one extended gcd plus three multiplications per element, and the exact gcd
//!   for the elements that have no inverse.
//!
//! The statements about ℤ are this crate's. The operations on ℤ/n that they rest on —
//! modular powering, the Jacobi symbol, the modular square root — are `dashu-int`'s, on its
//! `Reduced` and `Montgomery` ring elements, and are not wrapped here. What is this crate's
//! is the *batch* shape over plain values — the product/remainder trees and [`invert_batch`]
//! — running on `dashu-int`'s rings internally without exposing ring types. A structure's own
//! factorization lives with the structure — `IntPoly::factor` in `dashu-poly`,
//! `QuadraticInteger::factor` in `dashu-quadratic` — built on this crate.
//!
//! # Examples
//!
//! ```
//! # use dashu_int::UBig;
//! # use dashu_ntheory::{factor, is_probable_prime, is_squarefree, squarefree_part};
//! // 2^31 − 1 is a Mersenne prime; 2^31 + 1 = 3·715827883 is not.
//! let m31 = (UBig::from(1u8) << 31) - UBig::from(1u8);
//! assert!(is_probable_prime(&m31));
//! assert!(!is_probable_prime(&(&m31 + UBig::from(2u8))));
//!
//! // The factorization of 360 = 2³·3²·5, and its squarefree kernel.
//! assert_eq!(
//!     factor(&UBig::from(360u16)),
//!     [(UBig::from(2u8), 3), (UBig::from(3u8), 2), (UBig::from(5u8), 1)]
//! );
//! assert_eq!(
//!     squarefree_part(UBig::from(360u16)),
//!     (UBig::from(10u8), UBig::from(6u8))
//! );
//! assert!(!is_squarefree(&UBig::from(360u16)));
//! ```
//!
//! The batch shapes: a value against every prime below 30 at once — the primorial takes one
//! large division where direct `%` takes ten:
//!
//! ```
//! # use dashu_int::UBig;
//! # use dashu_ntheory::{batch_remainders, primorial, primes_up_to};
//! let moduli: Vec<_> = primes_up_to(30).into_iter().map(UBig::from).collect();
//! let x = (UBig::from(1u8) << 100) + UBig::from(12345u16);
//! let residues = batch_remainders(&x, &moduli);
//! assert!(residues.iter().zip(&moduli).all(|(r, m)| &x % m == *r));
//! ```
//!
//! [dashu]: https://github.com/cmpute/dashu
//! [`dashu-extras`]: https://github.com/cmpute/dashu-extras

#![deny(missing_docs)]
#![deny(clippy::dbg_macro)]
#![deny(clippy::let_underscore_must_use)]

/// The batch tools over plain integers — the product/remainder trees, and the batch
/// modular inversion.
mod batch;
/// The canonical prime factorization, and the engines behind it.
mod factor;
/// The strong Lucas probable-prime test — the second half of BPSW.
mod lucas;
/// One strong Miller–Rabin round.
mod miller_rabin;
/// The primes neighboring a value — `next_prime` / `prev_prime`.
mod neighbors;
/// The primality entry point and its three-tier dispatch.
mod primality;
/// The segmented prime sieve, and the primorial.
mod primes;
/// Brent's Pollard-rho — the engine behind `factor_rho`.
mod rho;
/// The self-initializing quadratic sieve — the engine behind `factor_siqs`.
mod siqs;
/// The squarefree decomposition `n = f²·d₀`.
mod squarefree;

pub use batch::{
    Inversion, batch_remainders, invert_batch, node_residue, product, product_tree,
    remainder_levels, remainder_tree, remainder_tree_pieces, step_level,
};
pub use factor::{factor, factor_fermat, factor_pm1, factor_rho, factor_siqs, factor_td};
pub use neighbors::{next_prime, prev_prime};
pub use primality::is_probable_prime;
pub use primes::{prime_segments, primes_up_to, primorial, primorial_segments};
pub use squarefree::{is_squarefree, squarefree_part};
