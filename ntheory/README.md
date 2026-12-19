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
and the dev-only fuzz oracle cross-checks it. The design plan is closed; what it left
unscheduled is kept in [`TODO.md`](TODO.md). What this crate ships, as free functions at the
crate root:

- `is_probable_prime(&UBig)` — primality in three tiers: *proven* through 2³² by strong
  Miller–Rabin with the bases 2, 7, 61, *proven* through 2⁶⁴ by the seven-base set, and
  *probable* beyond by BPSW (strong base-2 Miller–Rabin + strong Lucas–Selfridge — no
  composite passing both is known).
- `next_prime(&UBig)` / `prev_prime(&UBig)` — the primes neighboring a value: the least prime
  above it and the greatest below (`None` from 2 down), by the same verdict. Through 64 bits
  the odd candidates go to the test one by one; above, a window of 256 odd candidates is
  presieved by the primes up to a bound stepped by size (10³ to 10⁶) — 1 024 bits in about
  13 ms where the one-by-one scan takes 30, and 2 048 bits in 0.20 s against 0.55.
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
- `prime_segments(limit)` / `primes_up_to(limit)` — the primes by segment, and all of them
  at once: the sieve of Eratosthenes, segmented and odd-only (`2¹⁹` numbers a segment, its
  flags 32 KiB whatever the limit), 2 063 689 primes to 2²⁵ in about 40 ms.
- `primorial(limit)` / `primorial_segments(limit)` — the product of the primes up to a
  limit, whole or as one piece per sieve segment (four primes per `u128` leaf).
- `product_tree(leaves)` / `product(values)` — the balanced product tree, and the balanced
  product with the small factors first (the two least partial products multiplied at every
  step).
- `remainder_tree(x, tree)` / `batch_remainders(x, moduli)` / `remainder_tree_pieces(pieces,
  tree)` — `x` reduced against many moduli at once, the product-tree batch trial division:
  the product of the moduli formed once and `x` reduced against it once, so a huge `x` (a
  primorial) costs one large division instead of one per modulus. Against 300 curve orders
  of 4000 bits, the primorial below 2²⁵ lands in about 1.0 s where direct `%` takes about 11
  (11×). The pieces variant reduces each factor piece on its own — no piece meets the whole
  — and is the shape a consumer spreads across threads; the descent's own primitives
  (`remainder_levels` / `step_level` / `node_residue`) are public too, for driving the walk
  level by level — each level's divisions as one batch, the shape that fills a thread pool
  evenly.
- `invert_batch(&[UBig], &UBig)` — the modular inverses of many elements under one modulus,
  one extended gcd plus three multiplications per element, with the exact `gcd(element,
  modulus)` carried out for the elements that have no inverse.

Everything is deterministic — fixed bases and parameters, value-derived seeds (the rho
constants, the sieve's polynomial groups), bit-identical across runs. Operations on ℤ/n (modular powering, the Jacobi symbol, the modular square root)
are `dashu-int`'s, on its `Reduced` and `Montgomery` ring elements, and are not wrapped here;
the batch shape over plain values is — the product/remainder trees and `invert_batch`,
running on `dashu-int`'s rings internally without exposing ring types.

The dividing line of the workspace: the statements about ℤ live here, and a structure's own
factorization lives with the structure — `IntPoly::factor` in `dashu-poly`,
`QuadraticInteger::factor` in `dashu-quadratic` — built on this crate.

## Example

```rust
use dashu_int::UBig;
use dashu_ntheory::{batch_remainders, factor, is_probable_prime, is_squarefree,
                    primes_up_to, primorial, squarefree_part};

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

// The batch shapes: the primorial of the primes below 2¹⁰ reduced against every prime
// below 100 at once — one tree descent instead of a division per modulus.
let moduli: Vec<_> = primes_up_to(100).into_iter().map(UBig::from).collect();
let x = primorial(1 << 10);
let residues = batch_remainders(&x, &moduli);
assert!(residues.iter().zip(&moduli).all(|(r, m)| &x % m == *r));
```

## License

MIT OR Apache-2.0 — same as the core dashu project.
