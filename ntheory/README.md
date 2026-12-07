# dashu-ntheory

**Elementary number theory** for [dashu](https://github.com/cmpute/dashu) — primality testing
(deterministic Miller–Rabin through 64 bits, BPSW beyond), integer factorization and the
multiplicative structure of the integers, built on the published `dashu-int` / `dashu-base`
crates.

This crate lives in the standalone
[`dashu-extras`](https://github.com/cmpute/dashu-extras) repository (separate from the core
dashu workspace) and depends only on published `dashu-*` crates and on `rand` — on no
workspace sibling, and with no features. It targets a recent toolchain (MSRV 1.85, edition
2024) and requires `std`.

## Status

**Complete** (2026-12): the surface below. `dashu-poly` and `dashu-quadratic` take their
statements about ℤ from here — `dashu-quadratic`'s private copies of the kernels are gone —
and the dev-only fuzz oracle cross-checks it. The design plan is closed (its record lives in
git history); what it left unscheduled is kept in [`TODO.md`](TODO.md). What this crate
ships, as free functions at the crate root:

- `is_probable_prime(&UBig)` — primality in three tiers: *proven* through 2³² by strong
  Miller–Rabin with the bases 2, 7, 61, *proven* through 2⁶⁴ by the seven-base set, and
  *probable* beyond by BPSW (strong base-2 Miller–Rabin + strong Lucas–Selfridge — no
  composite passing both is known).
- `factor(&UBig)` — the canonical prime factorization, `Vec<(UBig, u32)>` with the primes
  ascending: trial division by the primes below 100, each cofactor certified by
  `is_probable_prime` and split by its root when it is a perfect power, then split by Brent's
  Pollard-rho below 64 bits and by the quadratic sieve from there up.
- `factor_td(&UBig)` / `factor_rho(&UBig)` / `factor_siqs(&UBig)` — the same factorization by
  one engine each: trial division alone (to the residue's square root — the engine for smooth
  numbers), Pollard's rho at every split, the self-initializing quadratic sieve at every
  split. The sieve's cost follows the number's size, not its smallest prime factor: a
  semiprime of two 30-digit primes in about 8 seconds and one of two 35-digit primes in
  about 140, where rho is out of reach.
- `squarefree_part(UBig)` — the decomposition `n = f²·d₀` with `d₀` squarefree, as `(d₀, f)`:
  smooth trial division, the perfect-square shortcut, then `factor`.
- `is_squarefree(&UBig)` — whether `n` is divisible by no square but 1.

Everything is deterministic — fixed bases and parameters, value-derived seeds (the rho
constants, the sieve's polynomial groups), bit-identical across runs. Operations on ℤ/n (modular powering, the Jacobi symbol, the modular square root)
are `dashu-int`'s, on its `Reduced` and `Montgomery` ring elements, and are not wrapped here.

The dividing line of the workspace: the statements about ℤ live here, and a structure's own
factorization lives with the structure — `IntPoly::factor` in `dashu-poly`,
`QuadraticInteger::factor` in `dashu-quadratic` — built on this crate.

## Example

```rust
use dashu_int::UBig;
use dashu_ntheory::{factor, is_probable_prime, is_squarefree, squarefree_part};

// 2^89 − 1 is a Mersenne prime — beyond 64 bits, the verdict is BPSW's.
let m89 = (UBig::from(1u8) << 89) - UBig::from(1u8);
assert!(is_probable_prime(&m89));
assert!(!is_probable_prime(&(&m89 * &m89)));

// The canonical factorization of 360 = 2³·3²·5 …
assert_eq!(
    factor(&UBig::from(360u16)),
    [(UBig::from(2u8), 3), (UBig::from(3u8), 2), (UBig::from(5u8), 1)]
);

// … and its squarefree kernel: 360 = 6²·10.
assert_eq!(
    squarefree_part(UBig::from(360u16)),
    (UBig::from(10u8), UBig::from(6u8))
);
assert!(!is_squarefree(&UBig::from(360u16)));
```

## License

MIT OR Apache-2.0 — same as the core dashu project.
