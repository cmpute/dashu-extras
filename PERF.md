# Performance backlog

The workspace's pending performance optimizations, consolidated in one place. Sources: the
crates' closed design plans (`PLAN.md`s, all removed at their close-outs — records in git
history). Every item is additive — none affects
correctness, none changes a public API; ring-specific fast kernels land behind inherent impls
or newtype wrappers if profiling ever demands them.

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
7. **Primality-gated ℤ/p fast paths** — treating ℤ/n as a field when the modulus is
   certainly prime; blocked upstream on `UBig::is_prime` (dashu-int exposes none).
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

## dashu-algebraic

From the crate's closed plan's P2 list:

1. **Cheaper certificate fallbacks** for high-degree Krawczyk refinement.
2. **Slab-decomposition fast path** for `root_of` on real-rooted polynomials.
3. **`abs()` on high-degree values** — `√(re² + im²)` sums two degree-`2·d` parts
   through the general engine (a degree-`4·d²` candidate: degree 256 already at
   quartics) whose ℤ-factorization hits the exponential recombination — the van Hoeij
   item (poly #5) or a dedicated `abs` resultant `Res_y(P(y), P(x·ȳ/y))`-style kernel
   closes it.

## dashu-quadratic

The Phase-2 plan declared "fast batch/GPU-style factorization, ECM, NFS" a non-goal with
Pollard-rho + BPSW as the stated ceiling — revived here as backlog items (the swap point
stays: if `dashu-int` grows factoring upstream, the crate's engines move there):

1. **ECM** (Lenstra elliptic-curve method) — the standard engine beyond Pollard-rho's
   expected-`O(√p)` splitting: sub-exponential in the *smallest* prime factor, so it
   rescues exactly the cases `squarefree_part`'s genuinely-rough backend and `factor_ubig`
   fear — large norms whose rough residue hides a big prime. Needs only modular
   arithmetic on `IBig` (Montgomery-style mulmod); a Suyama-parametrized stage-1/stage-2
   without the FFT extensions is the proportionate first build.
2. **Quadratic-sieve-class engines** (MPQS, NFS at the asymptotic end) — general-purpose
   factoring whose cost tracks the number's full size, not its smallest factor; only pays
   off on semiprime-shaped norms with two large primes, where ECM's curve-hoping
   degenerates. Heavy machinery — build only on demand.
3. **Batch cofactor handling** — product-tree batch gcd/trial division (Bernstein-style)
   over many element norms at once, for bulk `factor()` workloads; GPU-style batching
   stays out of scope (a CPU `std` crate).

## dashu-ball

No pending performance items. Phase 2 (special functions) is shelved by decision, and the
never-scheduled API sketch items (`floor`/`ceil`, `nonnegative_part`, …) are on-demand
additions, not performance work.
