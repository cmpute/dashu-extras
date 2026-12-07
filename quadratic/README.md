# dashu-quadratic

**Quadratic field arithmetic** for [dashu](https://github.com/cmpute/dashu) — real quadratic
surds `ℚ(√d)`, the complete family of five norm-Euclidean imaginary integer rings
(`GaussianInt` = ℤ[i], `EisensteinInt` = ℤ[ω], `SqrtNeg2Int` = ℤ[√−2],
`Tau7Int` = ℤ[(1+√−7)/2], `Tau11Int` = ℤ[(1+√−11)/2]), and exact **periodic continued
fractions** (Lagrange's signature of the quadratic world), built on the published
`dashu-int` / `dashu-ratio` / `dashu-base` crates and the workspace sibling
`dashu-ntheory`.

The emphasized feature: conversion from a quadratic surd to its periodic continued fraction,
exact and complete — pre-period and period both, by an integer-only algorithm — with the exact
inverse (`to_surd`), exact convergents, and the Pell equation solution as natural corollaries.

This crate lives in the standalone
[`dashu-extras`](https://github.com/cmpute/dashu-extras) repository (separate from the core
dashu workspace) and depends only on published `dashu-*` crates and `dashu-ntheory` by
default. It targets a recent toolchain (MSRV 1.85, edition 2024) and requires `std`.

## Status

**v1 and Phase 2 are both complete** (2026-10). What this crate ships:
`QuadraticSurd` (canonical exact real quadratic arithmetic, total order, in-field
square roots), `ComplexQuadraticSurd` (the `d < 0` fields, ℚ(i) included),
`PeriodicContinuedFraction` with convergents, Pell's equation, the **complete family
of five norm-Euclidean integer rings** (`GaussianInt`, `EisensteinInt`, `SqrtNeg2Int`,
`Tau7Int`, `Tau11Int`) with Bézout `xgcd`, algebraic-integer predicates and canonical
prime `factor()` (on `dashu-ntheory`'s primality and factoring), the integrations below,
the `dashu-algebraic`
conversions (that crate's `quadratic` feature — Stages Q and R, the full degree-2
correspondence both ways), and the dev-only fuzz oracle in `fuzz/`.

Optional integrations (feature-gated):

- `poly` — the `dashu-poly` coefficient tier for `QuadraticSurd` (a field) and the whole
  `QuadraticInteger<B>` family (norm-Euclidean gcd rings).
- `ball` — `to_ball`/`to_cball` validated-numerics conversions into `dashu-ball`.
- `serde` — serialization of the value types (canonical tuples; deserialization
  re-runs the constructors).
- `rand` — seeded-stream sampling (`StandardUniform` over the integer rings,
  field-parameterized `UniformSurd`/`UniformComplexSurd`).

## Example

```rust
use dashu_quadratic::{QuadraticSurd, pell_fundamental};

// √2 → its exact periodic continued fraction, and back
let sqrt2 = QuadraticSurd::sqrt_part(2);
assert_eq!(sqrt2.to_continued_fraction().to_string(), "[1; (2)]");

// Pell's equation from the period: x² − 61·y² = 1 (the Bhāskara solution)
assert_eq!(
    pell_fundamental(61.into()),
    Some((1766319049.into(), 226153980.into()))
);
```

## License

MIT OR Apache-2.0 — same as the core dashu project.
