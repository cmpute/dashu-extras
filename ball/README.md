# dashu-ball

Arbitrary-precision **ball (interval) arithmetic** for [dashu](https://github.com/cmpute/dashu) —
rigorous `[mid ± rad]` enclosures for verified real/complex computation, built on the published
`dashu-float` / `dashu-int` / `dashu-base` crates.

A ball `[mid ± rad]` is a midpoint plus a nonnegative radius that rigorously bounds the distance
from the midpoint to the true mathematical value. Every operation rounds the radius *outward*, so
a ball always encloses the exact result — the data structure for verified real/complex
arithmetic, exact special-function evaluation, and computer-assisted proof.

This crate lives in the standalone [`dashu-extras`](https://github.com/cmpute/dashu-extras)
repository (separate from the core dashu workspace) and depends only on published `dashu-*`
crates. It targets a recent toolchain (MSRV 1.85, edition 2024) and a minimal third-party surface,
and depends on `std` (the transcendental `Radius` bounds reuse `libm`).

## Status

The initial build-out (Stages 0–12) is **complete**. Implemented:

- **`Radius`** — the radius type: a nonnegative magnitude bound, round-up
  arithmetic with `pub(crate)` round-down twins, sentinels `0`/`+∞`, and the transcendental
  bounds (`sqrt`, `exp`, `log`, `sinh`, `cosh`, `atan`, …), totally ordered by value.
- **`Ball`** — the real ball: full arithmetic (`add`/`sub`/`mul`/`div`/`fma`/`pow`/`nth_root` …,
  precision per operation, midpoints rounded toward zero), the transcendental surface
  (`exp`/`log`, trig + inverse trig, hyperbolic + inverse hyperbolic, the ×π family), and the
  interval order (`partial_cmp` decides only under strict separation). NaN-free: the
  indeterminate form is the whole line `Ball::INDETERMINATE`.
- **`CBall`** — the complex ball (a rectangle `{x + i·y}` of two real balls): arithmetic with
  exact-axis shortcuts, the dedicated `inv` kernel, and the full transcendental surface on
  the standard principal branches (`exp`, `log`, `sqrt`, trig/hyperbolic + inverses, `pow`,
  `exp_pi_i`).
- **IO & conversions** — decimal `Display`/`FromStr` in the `[mid +/- rad]` convention
  (radius rounded up to 3 digits), `From` for `IBig`/primitives/
  `FBig`, `to_f64` with an error bound.
- **Features** — `num-order` (default): `NumOrd` for `Radius`/`Ball` against primitives and
  `IBig`/`FBig`; `rand`: random `Radius`/`Ball`/`CBall` distributions (rand 0.10).

Special functions (gamma, zeta, the Dirichlet/hypergeometric families, …) are planned
follow-up work, not yet scheduled.

## Example

```rust
use dashu_ball::{Ball, Radius};
use dashu_float::Repr;
use dashu_macros::ibig;

// |3 + 4i| computed in balls: exactly 5
let z = dashu_ball::CBall::from_parts(Ball::from_int(ibig!(3)), Ball::from_int(ibig!(4)));
assert!(z.abs(200).contains(&Ball::from_int(ibig!(5))));

// an enclosure of π carries its own accuracy and prints as `[mid +/- rad]`
let pi = Ball::from_parts(Repr::new(ibig!(7074237752028440), -51), Radius::from_pow2(-50));
assert_eq!(format!("{pi}"), "[3.14159 +/- 2.66e-6]");
let parsed: Ball = "[0.1 +/- 0.05]".parse().unwrap(); // FromStr keeps the enclosure
assert!(parsed.contains_point(&Repr::new(ibig!(1), -3)));
```

## Verification

Every stage lands with a deterministic in-crate suite, `clippy -D warnings`, and a random
**enclosure scan** against an independent high-precision oracle (the `fuzz/` directory,
dev-only): for random balls and sampled input points, the dashu result must enclose the
oracle's high-precision point evaluation.

## License

Dual-licensed under MIT or Apache-2.0, at your option.
