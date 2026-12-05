//! Third-party integrations, each behind its feature: `serde` (serialization of the
//! crate's value types) and `rand` (seeded-stream sampling) — the sibling-crate
//! pattern (`dashu-ball`'s `num-order`/`rand`).

#[cfg(feature = "rand")]
pub mod rand;
#[cfg(feature = "serde")]
pub mod serde;
