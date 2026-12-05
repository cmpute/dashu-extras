//! Third-party integrations, latest versions only: `num-order` (1.2) and
//! `rand` (0.10). Each lives behind its feature; neither changes the default surface beyond
//! `num-order` being in `default`.

#[cfg(feature = "num-order")]
pub mod num_order;

#[cfg(feature = "rand")]
pub mod rand;
