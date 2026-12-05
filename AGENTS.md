`dashu-extras` is a workspace of higher-level numeric crates built on the published `dashu-*` crates.
Current members: `dashu-ball` (ball/interval arithmetic), `dashu-poly` (polynomials,
generic over an algebraic tier of coefficients), `dashu-algebraic` (exact real
and complex algebraic numbers — the real build-out, Phase 2 `ComplexAlgebraic`, stage Q and
stage R (the `dashu-quadratic` conversions, feature `quadratic`) are all complete) and
`dashu-quadratic` (quadratic surds, the five norm-Euclidean imaginary integer rings,
periodic continued fractions — v1 and Phase 2 both complete: `ComplexQuadraticSurd`, the
algebraic-integer predicates, `xgcd`, fast primality (MR/BPSW/Pollard-rho), canonical
`factor()`, `serde`/`rand`). A crate under active construction keeps its design & stage
roadmap in a `PLAN.md` next to its sources — check it before starting work; every closed
plan is removed with its final stage (`dashu-ball`'s with Phase 1 and `dashu-poly`'s with
its full roadmap, both 2026-09; `dashu-algebraic`'s with stage Q and `dashu-quadratic`'s
v1 Final + Phase-2 P8, all 2026-10) — the records live in git history. The workspace-wide
performance backlog lives in the repo-root `PERF.md`.

## Repo layout
- Workspace root `Cargo.toml` wires the local core-dashu checkout at `../dashu` via `[patch.crates-io]`.
- No `no_std`; all crates depend on `std` (edition 2024). `Cargo.lock` is gitignored.
- Documentation is English-only (unlike core dashu, no bilingual `README-zh.md` — dropped for
  maintenance cost; new crates get a single English `README.md`).

## dashu-ball specifics
- `Radius`/`Ball`/`CBall` are concrete, non-generic — no `R: Round`, no stored `Context`; precision
  is per-op (`prec: usize`), midpoint rounds toward zero (`mode::Zero`).
- NaN-free: indeterminate = whole-line `Ball::INDETERMINATE` (`mid=0, rad=+∞`); arithmetic widens,
  never returns `Result`.
- `Radius` public ops round up (always an upper bound); round-down twins are `pub(crate)` (`_down`/
  `_lower`); significand stays normalized to exactly `RADIUS_BITS` bits.
- `Ball`: partial order only (`PartialOrd` → `None` on overlap), structural `Eq`/`Hash`; no `Ord`.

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
  on `Div`'s panic, and `IntegralDomain`/`Field` are deliberately withheld.
- Canonical outputs: GCD/factors primitive with positive lc over ℤ, monic over fields and ℤ/p.
  Randomized algorithms (Cantor–Zassenhaus) are deterministic by default (seed from the
  coefficients); `rand` feature opts into entropy.


## dashu-quadratic specifics
- `QuadraticSurd` is the canonical integer quadruple `(p, q, d, r)`: `r > 0`, three-way
  primitive, squarefree `d > 1` unless `q = 0` (then the rational canonical `d = 1`) —
  equality is structural. Mixed irrational fields panic in arithmetic ("one value, one
  field", the `dashu-int` ring-identity precedent); `Ord` is total across fields by
  bracket refinement.
- `squarefree_part` is three-phase (smooth trial division → perfect-square shortcut on
  the rough residue → the self-implemented factoring backend): exact at any size, fast
  exactly when the squarefree kernel's primes are small — the continued-fraction
  round-trip case. The primality backend (`int_is_prime`, public) is deterministic MR
  below the 13-base bound, BPSW beyond; Pollard-rho (Brent, value-derived seeds)
  splits, `factor_ubig` pre-splits perfect squares.
- `QuadraticInteger<B>` is one generic norm-Euclidean ring over the **sealed**
  `QuadraticBase` (eight items per base, the `BETA_MINPOLY` pair included; the five
  norm-Euclidean bases `Gaussian`/`Eisenstein`/`SqrtNeg2`/`Tau7`/`Tau11` shipped);
  sector predicates use explicit comparisons, not `Sign` (dashu's zero-is-positive
  convention); derive is hand-rolled (`Clone`/`Eq`/`Hash` unconditional over the
  stateless `PhantomData` base parameter). No `Ord` (the `CBig` treatment). `factor()`
  classifies each rational prime of `N(z)` by the roots of β's minpoly mod p (inert /
  ramified / split via Tonelli–Shanks + ring gcd), output sector-canonical sorted by
  `(N, a, b)`.
- `ComplexQuadraticSurd` (the `d < 0` fields, ℚ(i) as the `d = −1` slice) shares the
  real type's kernels verbatim through the crate-internal `SurdKernels` trait; no
  order, no CF — `sqrt_in_field`'s deterministic branch is the upper half plane.
- The `(P, Q)` CF engine standard-forms through the *cleared denominator* (`P₀ = p·r`,
  `Q₀ = r²`, `D = q²·r²·d`) so the divisibility invariant holds by construction; purely
  periodic values emit the period rotated to start after `a₀`.
- Integrations are features (`poly`, `ball`); the `dashu-algebraic` conversions live in
  that crate (feature `quadratic`, its Stage Q).
