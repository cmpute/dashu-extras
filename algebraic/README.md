# dashu-algebraic

Exact **real and complex algebraic numbers** for [dashu](https://github.com/cmpute/dashu) —
built on `dashu-poly` (minimal polynomials, root isolation, exact factorization, Sturm
counting) and `dashu-ball` (validated numerics).

Two concrete types in the `Ball`/`CBall` pair pattern. `RealAlgebraic`: a value is a real
root of its primitive irreducible integer polynomial (the canonical minimal polynomial),
pinned down by an exact rational isolating interval. `ComplexAlgebraic`: a complex root of
its canonical minimal polynomial (real coefficients), pinned down by an exact
rational-cornered isolating rectangle. Every operation is exact; real values are totally
ordered (complex values are not — the type implements no `Ord`); numeric refinement to any
precision is available on demand — interval-Newton on the real side, a validated Krawczyk
iteration on the complex side.

- **Construction** from integers and rationals, and as the `k`-th real root of any integer
  polynomial (`root_of`); rationals live uniformly as degree-1 values.
- **Exact total ordering**: comparison refines both isolating intervals until they are
  disjoint, with a Sturm-count-on-union terminator proving equality.
- **Exact arithmetic** (`+`/`−`/`×`/`÷`/`%`, `recip`, `abs`, `powi`, `nth_root`,
  `pow_ratio`): the general engine computes a resultant of the operand minimal polynomials
  and identifies the irreducible factor isolating the result; rational operands take
  polynomial-transform fast paths that never factor.
- **Integer parts and numeric refinement**: `to_integer_floor`/`to_integer_ceil`/
  `to_integer_trunc`, `refine` to any bit precision, and `to_ball` — a validated
  `dashu-ball` enclosure whose polynomial evaluation provably contains zero.

The complex twin `ComplexAlgebraic`:

- **Construction** from Gaussian rationals (`a + b·i` as point rectangles with a
  degree-≤2 minimal polynomial), from real algebraic values (im-side collapsed), and
  as the `k`-th complex root of any integer polynomial in lexicographic `(re, im)`
  order (`root_of`) — certificate-driven subdivision with a deterministic offset
  ladder past degenerate split lines.
- **Computed equality, no order**: conjugates share the minimal polynomial and are
  distinct numbers; equality decides by the union certificate (refine until disjoint,
  or the union box isolates exactly one root by the winding-number count).
- **Exact arithmetic and parts** (`+`/`−`/`×`/`÷`, `recip`, `conjugate`, `powi`,
  `nth_root`/`sqrt`/`pow_ratio` on the principal branch, `re`/`im` by projection
  resultants, `abs` through the real engine, `to_real` by the strip test): the real
  engine's resultant candidates reused verbatim with box targets and winding-based
  identification; `recip` against a validated `CBall::inv` enclosure.
- **Numeric refinement**: a validated Krawczyk iteration over `CBall` rectangles
  (sound by the multivariate mean value theorem for any fixed preconditioner),
  hybridized with exact certificate bisection; `to_cball` self-certifies — the
  minimal polynomial provably vanishes on the value's own ball.

This crate lives in the standalone
[`dashu-extras`](https://github.com/cmpute/dashu-extras) repository (separate from the core
dashu workspace) and depends on the published core `dashu-*` crates and two sibling crates,
`dashu-poly` and `dashu-ball`. It targets a recent toolchain (MSRV 1.85, edition 2024),
declares no third-party dependency of its own, and requires `std`.

## Status

The real build-out (Stages 0–7 plus the interval-Newton refinement engine) and
**Phase 2 — `ComplexAlgebraic` (Stages C1–C8)** are both **complete**: the type and
invariants, subdivision isolation by the winding-number certificate, lexicographic
`root_of`, conversions, classification, part extraction, computed equality, the
boxed arithmetic engine, the Krawczyk refinement hybrid, principal-branch powering,
and the dev-only fuzz oracle in `fuzz/`.

The **stage Q** conversions with `dashu-quadratic` (feature `quadratic`:
`QuadraticSurd` ⇄ `RealAlgebraic`, the Gaussian/Eisenstein rings → `ComplexAlgebraic`
with the `to_gaussian`/`to_eisenstein` recognition) are complete. Remaining: the P2
performance list only (subresultant-style projection chains, cheaper certificate
fallbacks for high-degree refinement).

## License

Dual-licensed under MIT or Apache-2.0, at your option.
