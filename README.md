# dashu-extras

Higher-level numeric crates on top of the published [dashu](https://github.com/cmpute/dashu)
crates: ball arithmetic, polynomials, algebraic numbers, quadratic fields and elementary
number theory — the layer above arbitrary-precision integers, floats, rationals and complex
numbers.

It is a standalone workspace, separate from the core dashu repository, and builds on the
*published* `dashu-*` crates only. Every crate requires `std` (there is no `no_std` build)
and a recent toolchain (MSRV 1.85, edition 2024), and every result is deterministic — fixed
parameters and value-derived seeds, bit-identical across runs.

## Crates

| Crate | What it provides |
|-------|------------------|
| [`dashu-ball`](ball) | Ball (interval) arithmetic: rigorous `[mid ± rad]` enclosures of real and complex values, with outward-rounded arithmetic and transcendental functions. |
| [`dashu-ntheory`](ntheory) | The statements about ℤ: primality testing (proven through 64 bits, BPSW beyond), integer factorization (trial division, Pollard's rho, a self-initializing quadratic sieve), the squarefree part, the prime sieve, and the product-tree batch remainders. |
| [`dashu-poly`](poly) | Dense univariate polynomials over a hierarchy of coefficient algebras — integers, rationals, ℤ/n, the approximate tier: arithmetic, GCD, factorization over 𝔽_p and ℤ, real-root isolation. |
| [`dashu-quadratic`](quadratic) | Real quadratic surds, the five norm-Euclidean imaginary integer rings (Gaussian, Eisenstein, …), binary quadratic forms of negative discriminant (the imaginary class groups), Cornacchia's algorithm (representation by the principal form), and exact periodic continued fractions. |
| [`dashu-algebraic`](algebraic) | Exact real and complex algebraic numbers: minimal polynomials, isolating intervals and rectangles, exact comparison and arithmetic. |

Each crate's README has the status of its surface and a worked example. The dependency
order, bottom to top: `dashu-ball` and `dashu-ntheory` depend on nothing else in the
workspace; `dashu-poly` and `dashu-quadratic` build on them; `dashu-algebraic` builds on
`dashu-poly` and `dashu-ball`, with an optional `quadratic` feature for the degree-2
conversions.

## Usage

The crates are on crates.io at version 0.1, each used alongside the core `dashu-*` crates it
is built on:

```toml
[dependencies]
dashu-ball = "0.1"
dashu-ntheory = "0.1"
dashu-poly = "0.1"
dashu-quadratic = "0.1"
dashu-algebraic = "0.1"
```

```rust
use dashu_ball::{Ball, Radius};
use dashu_float::Repr;
use dashu_int::{IBig, UBig};
use dashu_ntheory::factor;

// The canonical prime factorization of 360 = 2³·3²·5
assert_eq!(
    factor(&UBig::from(360u16)),
    [(UBig::from(2u8), 3), (UBig::from(3u8), 2), (UBig::from(5u8), 1)]
);

// An enclosure of π carries its own accuracy and prints as `[mid +/- rad]`
let mid = Repr::new(IBig::from(7_074_237_752_028_440u64), -51);
let pi = Ball::from_parts(mid, Radius::from_pow2(-50));
assert_eq!(format!("{pi}"), "[3.14159 +/- 2.66e-6]");
```

## Development

- The workspace resolves the core `dashu-*` crates against a local checkout at `../dashu`
  through `[patch.crates-io]` in the root `Cargo.toml`. Publishing ignores the section:
  `cargo publish` verifies each packaged crate against the registry.
- `fuzz/` holds `dashu-fuzz`, a dev-only binding that is never published: it exposes the
  crates to a Python oracle for cross-checking.
- [`AGENTS.md`](AGENTS.md) records the conventions and the design facts of every crate;
  [`PERF.md`](PERF.md) is the workspace-wide performance backlog.

## License

MIT OR Apache-2.0 — same as the core dashu project.
