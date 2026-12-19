# Performance backlog

The workspace's pending performance optimizations, consolidated in one place. Sources: the
crates' closed design plans (`PLAN.md`s, all removed at their close-outs — records in git
history). Every item is additive — none affects
correctness, none changes a public API; ring-specific fast kernels land behind inherent impls
or newtype wrappers if profiling ever demands them. The items those plans left open that are
not performance work sit next to their sources, when there are any (`ntheory/TODO.md`).

## dashu-poly

In rough value order:

1. **Karatsuba + divide-and-conquer division** for the coefficient-slice kernels — the
   mid-range multiplicative win below Kronecker/subproduct-tree machinery.
2. **Subproduct-tree multipoint evaluation + fast interpolation** — quasi-linear
   `eval_at`/interpolate at many points.
3. **Brent–Kung fast composition** — the current `compose` is Horner over `mul`, quadratic
   in the outer degree; Brent–Kung makes it O(√n log n)-ish.
4. **van Hoeij / LLL recombination** replacing the exponential subset search in ℤ
   factorization (`src/factor_z.rs`) — only pays off at high factor counts (the
   cyclotomic-rich stress cases); this now also gates `dashu-algebraic`'s `abs()` on
   high-degree values (see below).
5. **Modular GCD** — the classic dispatch: a heuristic (small coefficients) below,
   Brown's modular algorithm with CRT beyond; `dashu-poly` always runs
   the subresultant PRS, which is correct for every input but asymptotically weaker on
   large coprime pairs.
6. **Modular resultant** — the same CRT dispatch on the resultant side (switch above the
   heuristic thresholds, e.g. `deg g > 144` or `deg³·(bits₁+bits₂) > 6·10⁶`); today one
   subresultant chain runs on the raw inputs.
7. **A certified-prime ℤ/p polynomial surface** — landed (2026-12, with issue #6's root
   finding): `FpRing`/`FpPoly` in `poly/src/fp.rs`. The ring constructor runs
   `dashu_ntheory::is_probable_prime` once per modulus, and division, gcd and factorization
   are infallible on the polynomials built from it, instead of `Result`-shaped through
   `TryField`. It bought surface, not speed, as predicted: every method is the `TryField`
   kernel with the impossible error removed.
8. **Primitive-form kernel for `Poly<RBig>`** behind a newtype (integer coefficients +
   common denominator, clearing the per-coefficient gcd churn) — the classic
   rational-tier representation.
9. **VAS (Vincent–Akritas–Strzeboński) root isolation** replacing Sturm-driven bisection
   (`src/roots.rs`) — the asymptotically faster engine; Sturm bisection is exact at
   every split and ships as the primary engine.
10. **Bit-level Kronecker packing** — the landed Kronecker kernels pack into
    word-aligned windows; bit-level pack/unpack keeps the tight width. Only
    worth it if profiling shows the rounding overhead dominating.
11. **Newton-series division for the ℤ/n tier** — `div_rem_mod_kern` is schoolbook, which
    is what keeps the landed half-gcd's crossover at degree ≈ 2048 (the correction
    divisions dominate; with a `mul_low`-based Newton inverse `q = rev(a)·(1/rev(b))
    mod x^{m−n+1}`, the whole in-ctx division surface — factor pipeline included — goes
    subquadratic and the half-gcd crossover drops with it).
12. **Half-gcd allocation tuning** — the engine allocates fresh vectors at every
    recursion node (one memory pool with aliased views would remove that); Strassen for
    the 2×2 matrix products. Constant-factor work, only worth it once item 11 lands.
13. **The extension's cube root on the norm-one subgroup** — `nth_root` in `𝔽_p²` runs
    Adleman–Manders–Miller against the full group order `p² − 1`, so with `3 | p + 1`
    every power carries a 2048-bit exponent at three base products a step. The Sylow-3
    subgroup lives in the norm-one group (order `p + 1`): `a^(p−1)`, a conjugate over an
    inverse, lands there, the base-field part is a cube root under the bijective cube map
    (`3 ∤ p − 1`), and both exponents halve. Its measured share (1024 bits,
    `poly/examples/roots_split_bench.rs`, three runs on one machine): the `p ≡ 2 (mod 3)`
    cubic costs 5.6–10.2 ms at `v₃(p + 1) = 1` and 36–40 ms at `v₃(p + 1) = 3`, against
    1.2–5.2 ms for the in-field row.
14. **A square-root plan behind `FpRing`** — every radical calls dashu-int's `sqrt`, which
    rebuilds the modulus's `SqrtPlan` on each call; at 1024 bits that call is the
    quadratic's whole cost (0.41–0.58 ms for `p ≡ 3 (mod 4)`, 1.2–1.6 ms for
    `p ≡ 1 (mod 8)`). The certified ring is the natural home for one plan per modulus; the
    plan type is per-backend, which is the only wrinkle.
15. **The all-roots random split is splitting-bound** — at degree ≥ 5 `roots_split` leaves
    out only the exact engine's Frobenius stage (`gcd(f, x^p − x)`; `roots_fp` has no
    distinct-degree stage) and pays `squarefree_fp` up front, which the pipeline gets for
    free; the splitting itself is the same work. Measured against `roots` at 1024 bits
    (three runs on one machine — the exact engine's time is what moves): 0.9–3.3× for every
    root, 2.3–6.0× for one, where the descent skips the recursion. What would move the
    all-roots number: a squarefree pass that costs one `gcd(f, f′)` when the polynomial is
    already squarefree — the common case under the contract — and, for the splitting
    itself (`O(M(n)·log n·log p)`), items 1 and 11.

## dashu-algebraic

From the crate's closed plan's P2 list:

1. **Cheaper certificate fallbacks** for high-degree Krawczyk refinement.
2. **Slab-decomposition fast path** for `root_of` on real-rooted polynomials.
3. **`abs()` on high-degree values** — `√(re² + im²)` sums two degree-`2·d` parts
   through the general engine (a degree-`4·d²` candidate: degree 256 already at
   quartics) whose ℤ-factorization hits the exponential recombination — the van Hoeij
   item (poly #4) or a dedicated `abs` resultant `Res_y(P(y), P(x·ȳ/y))`-style kernel
   closes it.

## dashu-ntheory

The plan declared heavier factoring engines a non-goal with Pollard-rho + BPSW as the
stated ceiling — the factoring items revived here as backlog (they moved from
`dashu-quadratic` with the kernels; the swap point stays: if `dashu-int` grows factoring
upstream, this crate's engines move there):

1. **ECM** (Lenstra elliptic-curve method) — the standard engine beyond Pollard-rho's
   expected-`O(√p)` splitting: sub-exponential in the *smallest* prime factor, so it
   rescues exactly the cases `squarefree_part`'s genuinely-rough backend and `factor`
   fear — large norms whose rough residue hides a big prime. The modular arithmetic it
   needs is the kernels' own Montgomery ring (`dashu-int`'s `MontgomeryRepr`); a
   Suyama-parametrized stage-1/stage-2 without the FFT extensions is the proportionate
   first build.
2. **The quadratic sieve's next steps** — the compact SIQS landed as `factor_siqs` (a
   single-large-prime engine: full-interval `u16` logarithm sieve, dense bitset elimination,
   single-threaded; about 8 s for a 60-digit semiprime), and `factor` dispatches to it from
   64 bits. What stays open, in measured weight order: the sieve passes (61% of the time at
   60 digits — block sieving keeps them cache-resident, bucket sieving and several large
   primes raise the yield per position), the per-polynomial root initialization (15% — an
   incremental `b mod p` instead of one per prime), structured or Lanczos linear algebra
   (the dense elimination is `O(k²·R)` over an `R·(k + R)`-bit matrix — 7% of the time and a
   few megabytes at 60 digits, a gigabyte and minutes around 90), threads, and MPQS/NFS at
   the asymptotic end.
3. **Batch cofactor handling** — the trial-division half landed (2026-12): `product_tree` /
   `remainder_tree` / `batch_remainders` (with `product`, `primorial` and
   `primorial_segments` above the sieve) — the primorial below 2²⁵ against 300 curve orders
   of 4000 bits measured at about 1.0 s against about 11 s of direct `%` (11×). What stays open: the
   **batch gcd** (Bernstein's gcd over many values at once — the same product/remainder
   tree is its substrate, so the door stays open), and an in-crate `_with(threads)`
   convenience — the engines are single-threaded and deterministic by decision, so the
   crate itself spawns no threads. The parallelism is expressible without them: the
   per-piece shape is `remainder_tree_pieces` (whose pieces are the factors of a primorial,
   a worker to a piece), and the **level-batched piece descent** — all the pieces'
   divisions of one level as one batch, which is what balances evenly across a thread pool
   (the ECPP descent measured its pieces win on that shape, 71 → 18.8 ms at 24 threads) —
   is the stepped primitives (`remainder_levels` / `step_level` / `node_residue`, which
   `remainder_tree` and `remainder_tree_pieces` are compositions of): a consumer walks the
   levels and feeds each level's (piece, chunk of parents) reductions to its own pool.
   GPU-style batching stays out of scope (a CPU `std` crate).
5. **The segmented sieve's inner clearing** — the base primes clear their multiples bit by
   bit (`step_by` per prime per segment); word-masked clearing for the small primes (the
   3·5·7 pattern as precomputed words) would cut the sieve's ~40 ms to 2²⁵ further.
   Headroom only: the sieve is the cheap half of every consumer (the SIQS factor base and
   the ECPP batch build theirs in tens of milliseconds).
4. **Barrett/Montgomery crossover below 256 bits** — the kernels run on `MontgomeryRepr`
   at every size, untuned at the small end where `dashu-int`'s own guidance still favors
   Barrett (Montgomery pulls ahead from roughly 256 bits). Nothing depends on the choice;
   a dispatch would want the word-native entry points of `ntheory/TODO.md` (#3 there).

## dashu-ball

No pending performance items. Phase 2 (special functions) is shelved by decision, and the
never-scheduled API sketch items (`floor`/`ceil`, `nonnegative_part`, …) are on-demand
additions, not performance work.
