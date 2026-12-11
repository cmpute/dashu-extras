# `dashu-quadratic` — Phase 3 (F) Design & Stage Plan

**Binary quadratic forms of negative discriminant** — the imaginary-side group theory the
crate's five norm-Euclidean rings only sample: the forms `a·x² + b·xy + c·y²` of
discriminant `D = b² − 4ac < 0`, their reduction to the canonical representative, Dirichlet
composition, inverse and powers. Reduced primitive forms of a discriminant are the class
group of the quadratic order ℤ[(D + √D)/2]; the five shipped rings are exactly its
class-number-1 corner (−4, −3, −8, −7, −11), Pell and the continued fractions are the
real-side twin of the same theory.

> **Status of this document.** Drafted 2026-12-11 as the design & stage roadmap for Phase 3,
> from issue #1 (`cmpute/dashu-extras#1`, whose algorithm sketch this plan follows; Cox,
> *Primes of the form x² + ny²* §3, and Cohen, *A Course in Computational Algebraic Number
> Theory* §5 are the references behind it). Every numerical claim below was verified against
> PARI/GP 2.15 (`gp`: `qfbclassno`, `qfbcompraw`, `qfbred`, plus a definitional enumerator
> written to the same spec) on the drafting day. Same discipline as the v1 and P2 plans:
> independently testable stages, one commit each, decisions recorded in §8. The P2 record
> lives in git history (`git show 7745bfc^:quadratic/PLAN.md`).
>
> **License hygiene.** The consumer behind issue #1 is GPL-3.0 and FLINT's `qfb` is LGPL;
> neither is referenced for anything but the published facts checked with `gp`. The
> implementation is written from the sketch and the textbooks alone.

---

## 1. Goals & non-goals

### Goals
- **`QuadraticForm`** — one type, always a **reduced, primitive, positive-definite** form:
  the canonical representative of its ideal class, with the discriminant stored. `Eq` is
  structural and *is* class equality — the `QuadraticSurd` canonical-quadruple treatment.
- **`reduced_forms(d)`** — the primitive reduced forms of the negative discriminant `d`,
  ascending by `(a, b)`: the class group as a list; its length is the class number. Works
  for fundamental and non-fundamental discriminants alike (the order's class group — no
  branch).
- **The group operations** — Dirichlet `compose` (reduced output), `inverse`, `powi`,
  `principal` (the identity), `is_principal`.
- **`Display`** (the polynomial in `x`, `y`) and **`serde`** (feature; the triple
  `(a, b, c)`, deserialization re-running the constructor) — the sibling integrations.
- **Verification as the crate does it** — pinned PARI tables, a second enumeration path,
  seeded perturbation of the reduction loop, group laws over every discriminant in a range,
  the five rings as the h = 1 spot checks.
- Determinism throughout; the house bars (test/clippy/fmt/doc/check, one commit per stage).

### Non-goals
- **Indefinite forms (`D > 0`)** — that is the CF/Pell territory the crate already owns
  (Gauss's reduction of indefinite forms *is* the continued-fraction algorithm); a separate
  feature if ever.
- **Class-group structure** — `order`, composition series, 2-rank: computable from
  `compose` + `reduced_forms`, but the useful ordering is consumer-specific (the issue says
  as much). Lands when a second consumer agrees on a shape.
- **A `class_number(d)` shorthand** — `reduced_forms(d).len()` is it; a dedicated entry
  point that discards the forms buys nothing.
- **NUCOMP/NUDUPL and a machine-word fast path** — performance work for `PERF.md` (§5
  records why `IBig` costs nothing here today).
- **Analytic class numbers / class polynomials / `represents`-style queries** — different
  problem shapes (Hilbert class polynomials are degree-h objects with huge coefficients);
  unscheduled, and `represents` is a one-line membership scan a consumer can write.
- **`Ord`, `FromStr`, rand distributions** — no natural order on classes, no notation worth
  parsing (the `Display` form is for humans), no sampling story; revisit on demand.

---

## 2. Public API

A new private module `quadratic/src/forms.rs` (`mod forms;` + `pub use` in `lib.rs`, the
crate's layout rule). The full surface:

```rust
/// A primitive reduced binary quadratic form `(a, b, c)`: `a·x² + b·xy + c·y²` of
/// discriminant `d = b² − 4ac < 0`, in the canonical reduced representative
/// `−a < b ≤ a ≤ c` (with `b ≥ 0` when `a = c`). Structural equality is equality of
/// ideal classes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QuadraticForm { /* a, b, c, d: IBig */ }

impl QuadraticForm {
    /// The principal form of the discriminant `d`: `(1, d mod 2, (d mod 2 − d)/4)` —
    /// the class-group identity. Panics unless `d < 0` and `d ≡ 0 or 1 (mod 4)`.
    pub fn principal<T: Into<IBig>>(d: T) -> Self;

    /// The form `(a, b, c)`, reduced. Panics unless the triple is positive definite
    /// (`a > 0`, `b² < 4ac`) and primitive (`gcd(a,b,c) = 1`); the discriminant is
    /// derived, not taken.
    pub fn new<T: Into<IBig>>(a: T, b: T, c: T) -> Self;

    pub fn discriminant(&self) -> &IBig;
    pub fn to_parts(&self) -> (&IBig, &IBig, &IBig);   // (a, b, c)
    pub fn inverse(&self) -> Self;
    /// Dirichlet composition, reduced. Panics on mixed discriminants.
    pub fn compose(&self, other: &Self) -> Self;
    /// Binary powering over `compose` — the crate's `usize` exponent convention.
    pub fn powi(&self, n: usize) -> Self;
    /// The identity of the class group (always `a = 1`).
    pub fn is_principal(&self) -> bool;
}

/// The primitive reduced forms of the negative discriminant `d`, ascending by `(a, b)` —
/// the class group of the order of discriminant `d`, its length the class number.
/// Panics unless `d < 0`, `d ≡ 0 or 1 (mod 4)`, and `|d|` fits `u64` (the enumeration
/// is `Θ(|d|)` — the feasible range ends where the scan does).
pub fn reduced_forms<T: Into<IBig>>(d: T) -> Vec<QuadraticForm>;
```

Signatures follow the local dashu checkout: `dashu_base::ExtendedGcd::gcd_ext` is
implemented for `IBig` references (returns `(UBig, IBig, IBig)`), `Gcd` and `DivExact`
(`div_exact(x, d, &())`) likewise — the composition kernel needs nothing new upstream.

`Display` renders the polynomial the way `dashu-poly` renders polynomials (omitted `±1`
coefficients, the sign inside the coefficient):

```text
x^2 + x*y + 6*y^2        // (1, 1, 6), D = −23
2*x^2 - x*y + 3*y^2      // (2, −1, 3), D = −23
```

`serde` serializes `(a, b, c)` — the discriminant is derived — and deserialization
re-validates (positive definite, primitive) error-shaped, then reduces: the canonical
invariants round-trip, not the byte image.

---

## 3. The type design

The invariant is the whole design: every `QuadraticForm` value is the **canonical
representative of an ideal class**,

```text
−a < b ≤ a ≤ c,   b ≥ 0 when a = c,   gcd(a, b, c) = 1,   d = b² − 4ac < 0 (stored)
```

and everything else follows:

- **Structural `Eq`/`Hash` are class equality.** One representative per class means no
  cross-field-style subtlety; `principal(d)` is the identity and `f == principal(d)` ⟺
  `f.is_principal()`.
- **`a ≤ √(|d|/3)`, `|b| ≤ a`, `c ≤ |d|/3`** after reduction — the enumeration's bounds and
  the type's are the same fact.
- **No public `reduce`.** Unreduced input goes through `new`; construction *is* reduction.
  There is no state a caller could hold that bypasses the invariant.
- **The discriminant is stored**, not derived: `compose`'s mixed-discriminant panic is the
  "one value, one field" rule with the discriminant in the role of the field
  (`ComplexQuadraticSurd`'s `d`), `discriminant()` is free, and a form cannot drift away
  from its group.
- **`b ≡ d (mod 2)` is an invariant**, not a convention — it falls out of `b² ≡ d (mod 4)`.
  Composition of same-`d` forms therefore never needs the parity-alignment step of the
  textbook algorithm (`(b₁ + b₂)/2` is always integral); it survives as a `debug_assert`.

**`new` does not rescue bad input.** A negative `a` or `b² > 4ac` is a panic ("not
positive definite"), not a negation into a valid form — deliberately stricter than the
issue's verification list, which had reduction normalize negatively-oriented inputs. The
type's contract is *representative of a class of positive forms*; silently flipping
orientation would hide the caller's bug behind a different class. (Negatively-oriented
triples remain reachable in tests through `compose`'s debug asserts, not through `new`.)

---

## 4. The kernels

### 4.1 Enumeration — `reduced_forms`

Exactly the definition, as a double loop (so the tests' second path can disagree with it):

- `n = |d|`; `a` runs `1..=⌊√(n/3)⌋`.
- `b` runs the half-open interval `(−a, a]`, stepping `2` from the parity of `d`
  (`b ≡ d (mod 2)` is the integrality of `c`).
- `4a ∣ b² + n` selects the forms; `c = (b² + n)/(4a)`.
- Keep the primitive triples with `c ≥ a`, excluding the `c = a, b < 0` twin (the half-open
  `b`-interval already killed the `b = −a` twin of the `|b| = a` boundary).
- The loop order *is* the ascending-`(a, b)` output order; no sort.

The scan is `Θ(n)` with a small constant (about `n/12` b-steps). It runs on `u64`; `|d|`
must fit, and the one product that could carry (`b² + n`, bounded by `4n/3`) is computed
in `u128`. Beyond `u64` the function panics: the interesting problem changes shape there
(analytic class numbers), and `new`/`compose`/`powi` are not bound by it — only the
enumeration is.

Non-fundamental discriminants need no branch: the primitive reduced forms of the order's
conductor are picked out by the same loops (the primitives are what remain after the
content test), and they are the order's class group.

### 4.2 Reduction — private, feeding `new`

Two moves per iteration over a triple `(a, b, c)` of fixed discriminant `d`:

1. **Shift `b` into `(−a, a]`**: `b ← b − 2a·⌊(b + a − 1)/(2a)⌋` (one Euclidean division,
   the crate's `floor_div_rem`), then recompute `c = (b² − d)/(4a)`.
2. **Swap** while `a > c`, or `a = c ∧ b < 0`: `(a, b, c) ← (c, −b, a)`. Repeat from 1.

Termination: the shift strictly decreases `a + |b| + c` unless `b` was already in range,
and the swap strictly decreases it (`c` becomes the smaller leading coefficient); the sum
is a positive integer. On exit the triple satisfies the invariant — `b` in range, `a ≤ c`,
and the boundary sign fixed. The `b`-shift never changes primitivity, the swap never
changes the discriminant; both are `SL₂(ℤ)` moves, which is also how the tests perturb
them (§7).

### 4.3 Composition — Dirichlet, then reduce

For `f₁ = (a₁, b₁, c₁)`, `f₂ = (a₂, b₂, c₂)` with the same `d` (asserted; panics across
discriminants):

- `s = (b₁ + b₂)/2` (integral — §3's parity invariant), `n = gcd(gcd(a₁, a₂), s)`,
  `(g, u, v) = (a₁, a₂).gcd_ext()` giving `a₁u + a₂v = g`, then `w = (n − g·?)…`: the
  concrete route is the two-step Bézout — extend `gcd_ext(g, s)` to fold in the third
  argument, yielding `a₁u + a₂v + sw = n`. (`dashu_base` has no ternary `gcd_ext`; the
  fold is three lines and pinned by asserts.)
- `a₃ = a₁a₂/n²`, `b₃ = (a₁b₂u + a₂b₁v + ((b₁b₂ + d)/2)·w)/n`,
  `c₃ = (b₃² − d)/(4a₃)` — integrality of the two divisions is the classical content of
  Dirichlet's theorem (Cox Thm 3.11; Cohen Alg. 5.4.7); every intermediate is `O(n)`, so
  `IBig` carries it with no overflow analysis.
- `new(a₃, b₃, c₃)` — reduce, and hand back the representative.

Any Bézout solution serves (different ones give associate, hence equal-after-reduction,
forms — the seeded tests exercise both assert legs). The parity-alignment branch of the
textbook algorithm is unreachable here (§3) and stays a `debug_assert`.

### 4.4 Inverse and powers

- `inverse()` — `(a, −b, c)` reduced (one shift step; `a` and `c` never swap). The class
  inverse: `compose` against it lands on `principal` (a pinned law, §7).
- `powi(n)` — MSB-first square-and-multiply over `compose`, accumulator starting at the
  form's own `principal`; `n = 0` is exact with no branch, matching `powi_kernel`'s shape
  in `kernel.rs`. The crate's `usize` convention: negatives would go through `inverse()`
  first, and there is no `Pow` trait anywhere in this crate — `powi` inherits both.

---

## 5. Validation & panics

The crate's shapes: `#[track_caller]`, `"Type::method: …"` messages, explicit `IBig`
comparisons (dashu's two-valued sign counts zero as positive), panics tested with
`catch_unwind` (no `#[should_panic]` anywhere in this crate).

| Entry | Panic | Message shape |
|---|---|---|
| `principal`, `reduced_forms` | `d ≥ 0` or `d ≢ 0, 1 (mod 4)` | `"QuadraticForm::principal: {d} is not a negative discriminant (must be < 0 and ≡ 0 or 1 (mod 4))"` |
| `reduced_forms` | `|d|` does not fit `u64` | `"reduced_forms: |d| = {n} is beyond the enumeration range (the scan is Θ(|d|))"` |
| `new` | `a ≤ 0` or `b² ≥ 4ac` | `"QuadraticForm::new: the form ({a}, {b}, {c}) is not positive definite"` |
| `new` | content `g > 1` | `"QuadraticForm::new: the form ({a}, {b}, {c}) is not primitive (content {g})"` |
| `compose` | `d₁ ≠ d₂` | `"QuadraticForm::compose: mixed discriminants {d1} and {d2} — composition requires one discriminant"` |

---

## 6. Positioning

- **The five rings are the h = 1 spot checks**: `BETA_MINPOLY`'s `T² + 4M` gives
  −4, −3, −8, −7, −11 — all class number 1 — and the nine Heegner discriminants
  (−3, −4, −7, −8, −11, −19, −43, −67, −163) are exactly the fundamental `d` with
  `reduced_forms(d).len() == 1` (both pinned by the PARI table, §7). The forms module is
  the structure the rings are the exceptional point of.
- **Pell/CF is the real-side twin** — no code shared, one story: units vs classes.
- **Dependencies**: none new. `dashu-base` (`Gcd`/`ExtendedGcd`/`DivExact`/`DivRem`),
  `dashu-int` (`IBig`), the crate's own `floor_div_rem`; `serde` stays behind the feature.

---

## 7. Verification strategy

The standing bar (fmt/clippy/doc/test, doctests on the public surface, `catch_unwind` for
panics, seeded `SeededStream` inputs, double-run determinism), plus the forms-specific
battery. The pinned tables below were produced with PARI/GP 2.15 on 2026-12-11 and land as
static fixtures in `quadratic/tests/forms.rs` (numbers are facts, not anyone's code):

- **Class numbers** — `reduced_forms(d).len()` equals `qfbclassno(d)` for (a) all **3043
  fundamental discriminants** with `|d| < 10⁴` (the issue's own corpus), (b) every
  discriminant `d ≡ 0, 1 (mod 4)` with `|d| ≤ 10³`. Sample pins in the plan itself:
  `h(−23) = 3`, `h(−47) = 5`, the nine Heegner `h = 1`.
- **Enumeration** — the form lists pin exactly:
  `forms(−23) = [(1,1,6), (2,−1,3), (2,1,3)]`;
  `forms(−47) = [(1,1,12), (2,−1,6), (2,1,6), (3,−1,4), (3,1,4)]`;
  `forms(−4) = [(1,0,1)]`; boundary cases: `(17,17,19)` in `forms(−1003)` (`|b| = a`),
  `(1,1,12)` (odd-`d` principal), `(1,0,2)` (even-`d` principal).
- **A second enumeration path** — walk `(a, c)` pairs with `4ac + d ≥ 0` a perfect square,
  reduce each hit, compare sets and order against the main path on every discriminant of
  §7's ranges.
- **Reduction** — every reduced form under seeded `SL₂(ℤ)` matrices (products of the
  generators, bounded depth): `new` lands back on the same representative; the unreduced
  sample `new(13, 9, 2)` with `d = −23` pins to `(2, −1, 3)` (PARI-checked).
- **Group laws** — on every discriminant with `|d| ≤ 500`: identity, `f∘f⁻¹`, commutativity
  and associativity of reduced composition, `powi` vs iterated `compose`, and `f^h` the
  principal (`h = len(reduced_forms(d))`).
- **Ambiguous forms** — a form is self-inverse iff `b = 0`, `|b| = a` or `a = c`; verified
  in PARI over 38 forms on seven discriminants, pinned as a law over §7's ranges.
- **Composition tables** — full ordered-pair tables against `qfbcompraw`+`qfbred` for
  D = −23 (the `C₃` laws `g² = ĝ`, `g·ĝ = 1`) and D = −47 (the `C₅` cycle
  `(2,1,6)² = (3,−1,4)`, `(2,1,6)⁵ = 1`), plus one non-cyclic group (e.g. `D = −1000`,
  `h = 10`) and a conductor-2 order (e.g. `d = −136`).
- **The ideal-multiplication second path** — compose via Hermite-normal-form ideal products
  (ideal `[1, (b + √d)/2]`-style bases), convert back to a form, reduce, compare with
  `compose` on the seeded corpus. The formulas' two exact divisions stay under debug
  asserts, so a wrong Bézout fold fails loudly before the table does.
- **The five rings** — each `B::BETA_MINPOLY`'s `T² + 4M` has `reduced_forms(..).len() == 1`.
- **Panic battery** — `catch_unwind` over every row of §5's table.
- **Oracle (F3)** — extend `fuzz/src/quadratic_py.rs` (enumeration + composition exposed)
  and cross-check in `fuzz/tests/test_quadratic_oracle.py`. One open item, resolved at F3
  time: python-flint 0.8 does not obviously expose `qfb`; if it does not, the oracle is a
  pure-Python definitional enumerator (the same ~20 lines as the gp script) — independent
  of the Rust loop by construction.

---

## 8. Resolved decisions

1. **`IBig` coefficients, `Into<IBig>` constructors** — the house shape (`QuadraticSurd`,
   `pell_fundamental`), and the overflow story disappears from composition and powering.
   The type is 4 × 24 bytes, non-`Copy` — accepted; forms are few, arithmetic is cheap.
   The feasible range stays honest: the `Θ(|d|)` enumeration pins `|d|` into `u64` and
   panics beyond, which the issue itself anticipated (i64 vs IBig "either is defensible" —
   this is both, each where it fits).
2. **The discriminant is stored on the form** — mixed-discriminant `compose` panics on the
   "one value, one field" rule; `discriminant()` free; no drift.
3. **One state: the canonical reduced representative** — construction (`new`) reduces;
   structural `Eq` is class equality; no public `reduce`.
4. **`new` refuses non-positive-definite input** — no orientation negation (stricter than
   the issue's verification list; §3 records why).
5. **Composition is Dirichlet on reduced representatives** — Bézout through
   `dashu_base::ExtendedGcd` (two calls folded into `a₁u + a₂v + sw = n`), the two exact
   divisions under `debug_assert`, output through `new`. NUCOMP stays in `PERF.md`.
6. **Powers are `powi(usize)`** — the crate convention (no `Pow` impl anywhere);
   `is_principal()` rides along as a one-liner the group tests want anyway.
7. **Enumeration is the definition, on `u64` with a `u128` inner product** — panics beyond;
   `b`'s half-open interval does the boundary dedup; output order is the loop order.
8. **Verification anchors on PARI/GP-pinned tables** — static fixtures, regenerated
   deliberately (`gp` 2.15), plus the independent second path and the ideal-multiplication
   route; the GPL consumer's data and FLINT's code are not looked at.
9. **`serde` carries `(a, b, c)`** — discriminant derived, invariants re-validated
   error-shaped on the way in (the `third_party/serde.rs` pattern).
10. **Display renders the polynomial** — `2*x^2 - x*y + 3*y^2`, the `dashu-poly` term
    conventions; no `FromStr` (nothing to round-trip against yet).

---

## 9. Implementation stages

| # | Stage | Depends on |
|---|---|---|
| 0 | This plan: `quadratic/PLAN.md` + the AGENTS.md status flip | — |
| F1 | `forms.rs`: the type, the reduction kernel, `new`/`principal`, `reduced_forms`; the PARI class-number and enumeration tables, the second enumeration path, the reduction-perturbation battery, the panic battery | 0 |
| F2 | The group operations: `compose`/`inverse`/`powi`/`is_principal`; the group laws over `|d| ≤ 500`, the composition tables (−23/−47/−1000/−136), the ambiguous-form law, the ideal-multiplication second path, the five-ring check | F1 |
| F3 | `Display`, `serde`, the appendix flow, the example's seventh section, the fuzz binding + oracle test, README/lib.rs surface docs; then the close-out — plan closed and removed, AGENTS.md flipped to complete | F2 |
| Later | Indefinite forms; class-group structure (`order`, 2-rank); `class_number` shorthand; NUCOMP/NUDUPL + machine-word fast path (→ `PERF.md`); analytic class numbers; `represents`; `Ord`/`FromStr`/rand — each on a consumer's request | — |

Commits: `quadratic: lowercase description (Stage Fn)` with the standard trailer; F3's
close-out follows the sibling precedent (`7745bfc` for P2, `5f86015` for ntheory).
