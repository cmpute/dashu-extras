`dashu-extras` is a workspace of higher-level numeric crates built on the published `dashu-*` crates.
Current members: `dashu-ball` (ball/interval arithmetic), `dashu-ntheory` (elementary number
theory — primality testing, integer factorization, the squarefree part, the prime sieve,
the batch remainders and the batch modular inversion; complete, and the
floor crate: no workspace dependency, no features), `dashu-poly` (polynomials, generic over an
algebraic tier of coefficients),
`dashu-algebraic` (exact real
and complex algebraic numbers — the real
build-out, Phase 2 `ComplexAlgebraic`, stage Q and stage R (the `dashu-quadratic`
conversions, feature `quadratic`) are all complete) and `dashu-quadratic` (quadratic surds,
the five norm-Euclidean imaginary integer rings, periodic continued fractions — v1 and
Phase 2 both complete: `ComplexQuadraticSurd`, the algebraic-integer predicates, `xgcd`,
canonical `factor()`, `serde`/`rand`; Phase 3 also complete (2026-12): the binary
quadratic forms of negative discriminant — `QuadraticForm`, `reduced_forms`, the
Dirichlet class group, issue #1; and Cornacchia's algorithm (issue #5): `t² + |d|·v² = 4n`
from a root of `d` mod `n` — the principal form's representation, riding dashu-int's
`PartialEuclid`). A crate under active construction keeps its design &
stage roadmap in a `PLAN.md` next to its sources — check it before starting work; every
closed plan is removed with its final stage (`dashu-ball`'s with Phase 1 and `dashu-poly`'s
with its full roadmap, both 2026-09; `dashu-algebraic`'s with stage Q and `dashu-quadratic`'s v1
Final + Phase-2 P8, all 2026-10; `dashu-ntheory`'s with its Final stage and
`dashu-quadratic`'s Phase 3, both 2026-12) — the
records live in git history. What a closed plan still left open is kept in a `TODO.md` next to
the sources (`ntheory/TODO.md`: the unscheduled surface and algorithm candidates, and the
boundaries that are settled rather than deferred — check it before adding to that crate). The
workspace-wide performance backlog lives in the repo-root `PERF.md`.

## Repo layout
- Workspace root `Cargo.toml` wires the local core-dashu checkout at `../dashu` via `[patch.crates-io]`.
- No `no_std`; all crates depend on `std` (edition 2024). `Cargo.lock` is gitignored.
- Documentation is English-only (unlike core dashu, no bilingual `README-zh.md` — dropped for
  maintenance cost; new crates get a single English `README.md`).
- Dependency direction: `dashu-ntheory` is the floor — `dashu-poly` and `dashu-quadratic`
  depend on it, it depends on no sibling — and the same rule decides where a factorization
  lives. The statements about ℤ (primality, factorization, the squarefree part) are
  `dashu-ntheory`'s; a structure's own factorization lives with the structure
  (`IntPoly::factor` in `dashu-poly`, `QuadraticInteger::factor` in `dashu-quadratic`), built
  on that crate.
- Exact division of big integers goes through `dashu-int`'s native one — `dashu_base::DivExact`,
  `div_exact(x, d, &()) -> Option<IBig>` (Hensel division; `None` when `d` does not divide
  `x`) — never through `DivRem` with the remainder ignored or merely debug-asserted. The trait
  is defined in `num-modular` and re-exported by `dashu-base` (`dashu_base::DivExact`, in
  every stable 0.6.x release — 0.6.0 through 0.6.2 checked), so no caller depends on
  `num-modular` for its scope. (`dashu-ntheory`'s direct dependency is for `ModularSymbols`,
  the word-sized `mulm`/`invm` and the sieve's `PreModInv`, none of which are re-exported.)

## dashu-ball specifics
- `Radius`/`Ball`/`CBall` are concrete, non-generic — no `R: Round`, no stored `Context`; precision
  is per-op (`prec: usize`), midpoint rounds toward zero (`mode::Zero`).
- NaN-free: indeterminate = whole-line `Ball::INDETERMINATE` (`mid=0, rad=+∞`); arithmetic widens,
  never returns `Result`.
- `Radius` public ops round up (always an upper bound); round-down twins are `pub(crate)` (`_down`/
  `_lower`); significand stays normalized to exactly `RADIUS_BITS` bits.
- `Ball`: partial order only (`PartialOrd` → `None` on overlap), structural `Eq`/`Hash`; no `Ord`.

## dashu-ntheory specifics
- The statements about ℤ — primality, factorization, the squarefree part — live here. The
  operations on ℤ/n they rest on (modular powering, the Jacobi symbol, the modular square
  root) are `dashu-int`'s, on `Reduced`/`Montgomery`, and are never wrapped here — the
  exception being the *batch* algorithms over plain values (the product/remainder trees
  and `invert_batch`, both in `batch.rs`, 2026-12), the inversion dispatched over
  `dashu-int`'s two rings internally, no ring types exposed — `MONTY_MIN_BITS` is pinned
  to never-Montgomery by the crossover measurement (the values boundary costs it two
  multiplications per element against a ring-method advantage that peaks at 27% and
  turns negative from 16 384 bits), waiting for the SIMD-accelerated Montgomery to move
  one constant (`examples/invert_batch_bench.rs`'s crossover section is the standing
  measurement). No features
  and no workspace dependency: `dashu-poly` and `dashu-quadratic` depend on this crate, never
  the reverse. (A feature-gated reverse edge is not an option — cargo rejects the cycle even
  when the feature is off.)
- `is_probable_prime` is three-tier: trial division by the 25 primes below 100, then strong
  Miller–Rabin with the bases {2, 7, 61} through 2³² and the seven-base set {2, 325, 9375,
  28178, 450775, 9780504, 1795265022} through 2⁶⁴ — both *proven* ranges — and BPSW (strong
  base-2 MR + strong Lucas–Selfridge, Selfridge's method-A parameters) beyond.
- The kernels run in Montgomery form: one `MontgomeryRepr` per call, `pow`/`sqr` on the ring
  elements — no `&x * &x % n`.
- The factorization entry points share one pipeline (`factor.rs`): trial division by the
  primes below 100, then the `finish` work stack. `factor(&UBig) -> Vec<(UBig, u32)>`: the
  primes ascending with their exponents, `factor(1)` empty, `factor(0)` a documented panic
  (a release build used to loop on it). Each cofactor is certified prime, split by its root
  when it is a perfect power (`sqrt_rem` for a square, `nth_root` for an odd power), then
  handed through two fixed-budget stages — the Fermat scan (`FERMAT_BUDGET = 1024`: the
  steps grow as δ²/(8√n), so it takes the primes-close pairs; `factor_fermat` offers it at
  every split) and, from 64 bits up, Pollard p−1 (`PM1_B1 = 10 000`, stage 1 only, base 2;
  `factor_pm1` offers it at every split; a gcd coming out as `n` — every prime sharing a
  smooth `p−1` — makes it stand down) — or split by an engine chosen by size: Brent's
  Pollard-rho (batched gcd 128, the constant drawn from the value-seeded generator) below
  `SIQS_MIN_BITS` (64 bits, measured on twin-prime semiprimes), the quadratic sieve from
  there.
- **A perfect power must be split before any congruence-of-squares engine:** `X² ≡ Y²
  (mod p^k)` with a unit `Y` forces `X ≡ ±Y (mod p^k)`, so on a prime power the sieve's
  every dependency is a trivial gcd — it would sieve forever. `perfect_odd_power` is that
  guard; keep it ahead of `siqs_split`.
- `factor_td` / `factor_rho` / `factor_siqs` are the same complete factorization with one
  engine each (`factor_td` trial-divides to the residue's square root: `O(√p)` in the
  smallest prime factor); `factor_pm1` / `factor_fermat` are the same with a fixed-budget
  stage offered before the size dispatch (and missing cofactors falling through to it).
- The engines' randomization is `rand` 0.10's `Xoshiro256PlusPlus` — a named portable
  generator, pulled in with no default features (only `rand_core` comes with it; the same
  version line as the `rand` features of `dashu-poly` and `dashu-quadratic`). No generator
  is written in this crate. `factor` / `factor_rho` / `factor_siqs` seed it from the
  cofactor (`seed_from_u64(m mod (2⁶⁴ − 1))`), so a value always meets the same constants
  and the same polynomial groups; `c = 0` is never drawn — the squaring map is not a random
  walk.
- Trial division goes through `UBig::remove_word` — a read-only divisibility probe, then
  Hensel 2-adic exact division in place, `Some(0)` when the factor does not divide — never
  `div_rem_assign`, which stores the quotient even on an inexact division and turns the
  divisibility loop into an unbounded one.
- The prime sieve and the batch remainders (`primes.rs`, and the trees half of `batch.rs`): `prime_segments` is
  the segmented, odd-only Eratosthenes — `2¹⁹` numbers a segment (one bit per odd number,
  32 KiB of flags whatever the limit), the base primes ≤ `√limit` from a small monolithic
  sieve, every yielded vector nonempty, `2` first. The batch shapes are a balanced product
  tree (`product` picks the two least partial products by bit length) plus one descent —
  a division per node, a carry wherever the residue is already below it. **`remainder_tree_pieces`
  is multiplicative** — `(Π pieces) mod leaf`, its pieces the *factors* of a primorial
  (`primorial_segments`, four primes per `u128` leaf) — because a product's residue is the
  product of the residues; an additive "(Σ pieces) mod leaf" contract would be wrong (the
  pieces of a bit-split carry positional weights). The crate spawns no threads: the pieces
  are the consumer's parallel hook, its granularity **per piece** — a worker to a piece,
  each level's batch as it comes; the *level-batched* descent (all the pieces' divisions of
  one level as one batch, what balances a pool evenly) is expressible through the stepped
  primitives — `remainder_levels` / `step_level` / `node_residue`, which `remainder_tree`
  and `remainder_tree_pieces` are compositions of, a level's step splitting by parents'
  chunks — and single-threaded prefers plain `remainder_tree`.
  `primality::sieve` is test-only now — the monolithic oracle the new sieve's tests (and
  the primality tests) are checked against; the crate's own prime lists
  (`factor_pm1`'s and the SIQS factor base's) run on `primes_up_to` / `prime_segments`.
- SIQS (`siqs.rs`, the compact single-large-prime engine, no dependency beyond the crate's,
  single-threaded): the parameters are functions of the size alone and were measured
  on twin-prime semiprimes — `k = exp(0.34·√(ln n·ln ln n))` factor-base primes, the
  half-interval `M = exp(0.377·√(ln n·ln ln n) + 2.52)`. Factor base: `2` plus the odd
  primes with `(n/p) = 1` — `n.checked_jacobi(&p)`, the *numerator is `n`*; `(p/n)` is a
  different symbol — each with `t_p = √n mod p` from `ConstDivisor::reduce(..).sqrt()`.
  Polynomial groups: `a = q₁⋯q_s` with `s` the least count satisfying `P_max^s ≥ 3a`,
  `V_i ≡ t_i (mod q_i)`, `V_i ≡ 0 (mod q_j)`, and `b = Σ ±V_i` over the `2^(s−1)` sign
  patterns. Sieve: `u16` entries at scale 8; the roots are stored *lifted* into `[2³¹, 2³²)`
  by a multiple of `p`, so that `root − idx` never wraps under Lemire's divisibility test —
  `num-modular`'s `PreModInv`, `x·p⁻¹ mod 2³² ≤ ⌊(2³²−1)/p⌋`. A candidate is divided out
  exactly, by a prime only when
  `x` hits one of its roots; a quotient of 1 is a relation, one up to `256·P_max` waits for
  a partner with the same quotient (no primality test — two equal quotients make a square).
  Elimination: dense bitset rows carrying an identity block, the parity bit toggling **on odd
  exponents only**, `k + 16` relations per batch; a batch of only trivial gcds sieves on,
  the generator running on. Debug builds assert the invariants (a relation multiplies back,
  a root divides `Q̃`, a dependency has even exponents) — keep them: they are what catches a
  wrong Jacobi argument order, a mis-signed root shift, a per-entry instead of per-parity
  toggle.
- `squarefree_part(UBig) -> (d₀, f)` with `n = f²·d₀` and `d₀` squarefree — three phases,
  cheapest first: trial division by 2 and the odds below 10 000 (primality of the divisor is
  irrelevant), the perfect-square shortcut on the rough residue (the continued-fraction
  round-trip shape, closed form at any size), then `factor`. `is_squarefree` is `f = 1`;
  zero is not squarefree, by convention.

## dashu-poly specifics
- One generic `Poly<C>` (ascending `SmallVec<[C; POLY_INLINE_CAP]>` buffer, inline cap 4, spills
  to heap; eagerly normalized: zero poly ⟺ empty, no trailing zeros, no `iter_mut`);
  `degree() -> Option<usize>`. No per-type polynomial types; ring-specific kernels arrive later
  behind newtype wrappers, if profiling demands.
- The tier traits (`Zero`/`One`/`Ring`/`IntegralDomain`/`GcdRing`/`Field`/`ApproxField` + the
  `CtxFree`/`SignedRing`/`TryField` markers) are **crate-local** (shapes fixed by a review of the
  dashu v0.6 API),
  implemented for dashu's foreign types; promote to `dashu-base` only after the API stabilizes.
  `Poly<C>` itself never implements `Ring` (Tier-0 blanket coherence); composition = `eval`.
- Context-carrying coefficients (ℤ/n): `PolyInCtx<C>` owns the `Ring::Ctx` handle by value;
  algorithms are private kernels `(a: &[C], b: &[C], ctx: &C::Ctx)`. ℤ/n elements are `Ring +
  TryField` and nothing more — ℤ/p algorithms are `Result`-shaped (`NonInvertible`), never relying
  on `Div`'s panic, and `IntegralDomain`/`Field` are deliberately withheld. The evaluation and
  monic-normalization surfaces follow the same shape: `eval` is the ctx-threaded
  `eval_kern` (`Poly::eval_at` is the `Ctx = ()` call of the same loop), `monic` probes one
  lc inversion and fails with the bare `NonInvertible` — the caller recovers
  `gcd(lc, modulus)` itself from the borrowed `lc()`/`ctx()`, which is how composite-modulus
  consumers detect a composite `n` (issue #4).
- Canonical outputs: GCDs/factors primitive with positive lc over ℤ, monic over fields and
  ℤ/p; the 𝔽_p root lists come out sorted by residue. Randomized factorization
  (Cantor–Zassenhaus) is deterministic by default (seed from the coefficients); the `rand`
  feature opts into entropy (`factor_fp_with`/`roots_fp_with`).
- Factorization is this crate's — `IntPoly::factor()` / `factor_over_z(&IntPoly)` and, over
  `PolyInCtx<C>` with `C: FpCoefficient` (both `dashu-int` ℤ/p backends), `is_irreducible`
  (Rabin), `factor_fp`, `squarefree_fp`, `roots_fp`, all `Result`-shaped around
  `NonInvertible` and correct only over 𝔽_p. `dashu-ntheory` is its one number-theory
  dependency: the good-prime scan runs through `is_probable_prime` (the crate's own
  `PrimeIter` is gone). `factor_over_z` is the Zassenhaus pipeline: content → primitive part
  → squarefree part (`f / gcd(f, f′)`) → the smallest good prime (`p ∤ lc` and `gcd(f̄, f̄′)`
  trivial) → Cantor–Zassenhaus mod p → quadratic Hensel lifting on a binary factor tree to
  `p^k ≥ 2·|lc|·(Landau–Mignotte bound) + 1` → subset recombination by exact-ℤ divisibility →
  multiplicities by division, the factors ascending by degree then by their coefficients from
  the leading term down. One mod-p factor certifies irreducibility over ℤ. The lifting's
  Bézout pair is computed over 𝔽_p and lifted quadratically — Euclid over ℤ/p^k is unsound
  (abnormal degree drops put a non-unit in the divisor). Deflation is deliberately not a
  stage: re-inflating factors is unsound (Capelli). The recombination is the exponential
  subset search (pools of at most 63 factors); van Hoeij/LLL is the `PERF.md` backlog item.
- `exact_div_z` — the divisor test the pipeline runs — is integer-only long division on the
  leading coefficients: `lc(r)/lc(g)` an integer at every step, else `None` (that step is
  `dashu-int`'s exact division). No rationals are touched; for a primitive divisor it is the
  ℚ-divisibility test too (Gauss's lemma).

## dashu-quadratic specifics
- Binary quadratic forms of negative discriminant (Phase 3, issue #1): `QuadraticForm` is
  always the reduced, primitive, positive-definite representative `−a < b ≤ a ≤ c` with
  `b ≥ 0` on `a = c` and the discriminant stored — structural `Eq` is class equality;
  `new` reduces (and refuses non-positive-definite input, no orientation negation);
  composition is Dirichlet through `dashu_base::ExtendedGcd` on reduced representatives
  (any Bézout solution composes to the same class); powers are the crate's `powi(usize)`.
  `IBig` coefficients; the `Θ(|d|)` enumeration of `reduced_forms` pins `|d|` into `u64`
  and panics beyond. The verification anchors on PARI/GP-pinned tables
  (`tests/data/`, regenerated deliberately by `tests/data/forms_fixtures.gp` — every
  class number `|d| ≤ 1000` and fundamental `|d| < 10⁴`, and full ordered-pair
  composition tables) plus the `(a, c)` second enumeration path, seeded `SL₂(ℤ)`
  reduction perturbations, group laws over every discriminant `|d| ≤ 500`, and the
  Hermite-style ideal product as `compose`'s second opinion. The five norm-Euclidean
  rings are this theory's class-number-1 discriminants.
- Cornacchia's algorithm (issue #5): `cornacchia(n, d, sqrt_d)` decides `t² + |d|·v² = 4n`
  — the principal form's representation of `n` (Cohen 1.5.3, the modified Cornacchia).
  The root is parity-lifted (`x₀ ≡ √d (mod n)`, `x₀ ≡ d (mod 2)` — both roots and all
  lifts collapse onto it), the stop-early Euclid is `dashu_base::PartialEuclid` on
  `(2n, x₀)` with bound `2⌊√n⌋` (the trait's exact-crossing guarantee is what the
  correctness proof leans on), and `4n − b²` must be `|d|` times a square (`DivExact`,
  then `sqrt_rem`). Preconditions panic (the forms' `check_discriminant`, odd `n`,
  `gcd(n, d) = 1`); a wrong `sqrt_d` is only debug-asserted — in release it can at most
  cost a `None`, the identity holds on every return. `n = 1` short-circuits to
  `Some((2, 0))` (`partial_euclid`'s `a > bound` would trip on the trivial pair).
  `sqrt_d` is an input by boundary — the modular square root is `dashu-int`'s. The
  exhaustive small-oracle test brute-forces every `|d| ≤ 1000` × prime `p < 10⁴`
  against the explicit bounds; the big sizes pin on
  `tests/data/cornacchia_fixtures.gp` (PARI `qfbsolve` vs the reduced prime form) and
  the class-number-one certainties. **`PartialEuclid` is unreleased as of dashu 0.6.x**
  — the crate builds through the workspace `[patch.crates-io]` checkout, and the
  `dashu-int`/`dashu-base` version requirements must not move past it until a dashu
  release carries the trait (see the comment in `quadratic/Cargo.toml`).
- `QuadraticSurd` is the canonical integer quadruple `(p, q, d, r)`: `r > 0`, three-way
  primitive, squarefree `d > 1` unless `q = 0` (then the rational canonical `d = 1`) —
  equality is structural. The parts are divided by their gcd through `dashu-int`'s exact
  division. Mixed irrational fields panic in arithmetic ("one value, one
  field", the `dashu-int` ring-identity precedent); `Ord` is total across fields by
  bracket refinement.
- The squarefree reduction is `dashu-ntheory`'s `squarefree_part` (three-phase: smooth
  trial division → perfect-square shortcut on the rough residue → the factoring backend):
  exact at any size, fast exactly when the squarefree kernel's primes are small — the
  continued-fraction round-trip case. The crate keeps no primality/factoring kernels of
  its own: `factor()` and the primality predicates consume `dashu-ntheory`'s `factor` /
  `is_probable_prime`, and the modular square root is `dashu-int`'s (`Reduced::sqrt`).
- `QuadraticInteger<B>` is one generic norm-Euclidean ring over the **sealed**
  `QuadraticBase` (eight items per base, the `BETA_MINPOLY` pair included; the five
  norm-Euclidean bases `Gaussian`/`Eisenstein`/`SqrtNeg2`/`Tau7`/`Tau11` shipped);
  sector predicates use explicit comparisons, not `Sign` (dashu's zero-is-positive
  convention); derive is hand-rolled (`Clone`/`Eq`/`Hash` unconditional over the
  stateless `PhantomData` base parameter). No `Ord` (the `CBig` treatment). `factor()`
  classifies each rational prime of `N(z)` by the roots of β's minpoly mod p (inert /
  ramified on `p | disc` / split by the discriminant's `sqrt` + ring gcd), output
  sector-canonical sorted by `(N, a, b)`.
- `ComplexQuadraticSurd` (the `d < 0` fields, ℚ(i) as the `d = −1` slice) shares the
  real type's kernels verbatim through the crate-internal `SurdKernels` trait; no
  order, no CF — `sqrt_in_field`'s deterministic branch is the upper half plane.
- The `(P, Q)` CF engine standard-forms through the *cleared denominator* (`P₀ = p·r`,
  `Q₀ = r²`, `D = q²·r²·d`) so the divisibility invariant holds by construction; purely
  periodic values emit the period rotated to start after `a₀`.
- Integrations are features (`poly`, `ball`); the `dashu-algebraic` conversions live in
  that crate (feature `quadratic`, its Stage Q).
