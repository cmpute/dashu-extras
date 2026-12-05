//! Greatest common divisors.
//!
//! Two tiers, two algorithm families, one cross-check: the *field* path ([`euclid`]) is the
//! monic-normalized Euclidean algorithm — [`Poly::lcm`], [`Poly::xgcd`] and Yun's
//! squarefree decomposition (Stage 8) are built on it, with the half-gcd engine
//! ([`hgcd`]) taking over at large degrees; the *gcd-ring* path ([`prs`], Stage 7)
//! is the fraction-free pseudo-remainder-sequence gcd that serves ℤ directly. The Stage 7
//! tests compute both on the same fixed pairs and require agreement of the primitive parts —
//! two genuinely independent algorithms over two different coefficient tiers.

mod bezout;
mod euclid;
mod hgcd;
mod prs;

pub(crate) use hgcd::{HGCD_MIN_LEN, gcd_hgcd, xgcd_hgcd};
pub(crate) use prs::{neg_one_pow, scalar_pow};
