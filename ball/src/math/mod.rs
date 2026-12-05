//! Transcendental functions on [`Ball`](crate::Ball) — exp/log, trig, hyperbolic, and constants.
//!
//! Stages 6–7 delivered the exponential/logarithmic group (`math/exp_log.rs`); Stage 8 adds the
//! trigonometric group (`math/trig.rs`) and the hyperbolic group (`math/hyper.rs`); Stage 9 the
//! computed constants (`math/consts.rs`, re-exported at the crate root).

/// Exponential and logarithmic functions on a [`Ball`](crate::Ball).
mod exp_log;
/// Hyperbolic functions on a [`Ball`](crate::Ball).
mod hyper;
/// Trigonometric functions on a [`Ball`](crate::Ball).
mod trig;

/// Computed mathematical constants (Stage 9); re-exported at the crate root.
pub mod consts;
