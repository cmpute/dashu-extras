# `dashu-ntheory` — open items

What the crate's design plan left open, kept as the plan was removed with its final stage
(2026-12; the plan's record is in git history). Every item here was deliberately *not* in
the shipped scope, and none is scheduled: each is piecemeal — it lands when a consumer asks
for it, in the shape that consumer needs. All are additive: none changes an existing public
API. The performance half of the backlog is the repo-root [`PERF.md`](../PERF.md), under
`dashu-ntheory`; those items appear below as pointers only, so that this list is complete.
The numbering runs through the whole file, for cross-references.

## Surface

Additions to the crate root's free functions:

1. **Prime generation — `next_prime` / `prev_prime`.** Landed (2026-12): the least prime
   above a value and the greatest below it. Through 64 bits the odd candidates step straight
   to `is_probable_prime`; above, a window of 256 odd candidates is presieved by the primes
   up to a bound stepped by size (10³ / 10⁴ / 10⁵ / 10⁶ through 160 / 512 / 1 280 bits and
   beyond, the crossovers measured — `neighbors.rs`'s `timings` probe is the standing
   measurement), and the survivors go to the test's tiers without a second trial division.
   What stays open: a bound beyond 10⁶ for the sizes where another decade pays (it removes
   about an eighth of the survivors for ten times the residues), and word-sized entries (#5).
2. **A `Factorization` type with multiplicative-function queries** — `radical`,
   `euler_totient`, divisor counts and sums, the Möbius function. Later, once there are
   queries that justify the type: today every consumer iterates `factor`'s
   `Vec<(UBig, u32)>` directly, which stays the output convention.
3. **CRT** — reconstructing `x` modulo a product of pairwise coprime moduli from its
   residues. The composite-modulus square root (#8) is the use the plan named for it.
4. **The certified-prime ℤ/p polynomial surface** — `dashu-poly`'s item again, now that
   it depends on this crate and can run the gate (`is_probable_prime`) itself:
   `PERF.md`, dashu-poly #7. Listed here only so the plan's record stays complete.
5. **Word-native entry points** (`u64`-typed APIs) — none today: the `UBig` entries run on
   word-sized kernels internally, and a typed surface waits for a consumer. The
   Barrett/Montgomery dispatch below 256 bits (#12) would want them too.

## Algorithms

6. **Proven primality above 2⁶⁴ — `is_prime` by certificates.** Pocklington / BLS on
   `n − 1`, or the elliptic-curve route — its own cost profile. Today the proven region is
   exactly the deterministic Miller–Rabin range, and the verdict above it is BPSW's (no
   composite passing both halves is known).
7. **Pollard p − 1** — landed as `factor_pm1` (2026-12): stage 1 at `B1 = 10 000`, wired
   into `factor` from the crossover up and offered at every split by the entry itself.
   Stage 2 (the B₂ difference-of-products sweep) is deferred; **Williams' p + 1** stays with
   the heavier engines (#10) — one effective shot per discriminant, engaging only the primes
   where the discriminant is a non-residue, it is ECM's business rather than a standing
   stage.
8. **A complete square root modulo a composite modulus** — `factor`, Hensel lifting per
   prime power, then CRT. `dashu-int`'s `sqrt` is best-effort there: complete for a prime
   modulus, an even modulus answered only for 0 and 1. The completion needs the
   factorization, so it is this crate's to provide; no consumer yet (`dashu-quadratic`'s
   `minpoly_roots_mod` only asks prime moduli).
9. **A public prime sieve** — landed as `prime_segments` / `primes_up_to` (2026-12): the
   segmented, odd-only sieve of Eratosthenes (2¹⁹ numbers a segment, the base primes ≤
   √limit sieved once), with `primorial` and `primorial_segments` on top, and the batch
   remainder shapes (`product_tree` / `remainder_tree` / `batch_remainders` /
   `remainder_tree_pieces` — `PERF.md`, dashu-ntheory #3) as the consumer-shaped
   companions. The crate's own prime lists run on it now (`factor_pm1`'s stage-one primes
   and the quadratic sieve's factor base); `factor_over_z`'s good-prime scan in
   `dashu-poly` stays on `is_probable_prime`, a handful of tiny candidates. Bulk *generation*
   beyond the list is `next_prime` / `prev_prime` (#1, landed).
10. **The heavier factoring engines** — ECM, the sieve's next steps (block and bucket
    sieving, several large primes, MPQS, NFS at the asymptotic end), the batch gcd half of
    batch cofactor handling: `PERF.md`, dashu-ntheory #1–3 (the trial-division half of #3
    landed with #9, 2026-12). The compact SIQS itself landed as `factor_siqs`
    (2026-12).
11. **van Hoeij / LLL recombination** for `factor_over_z`, replacing the exponential subset
    search — `dashu-poly`'s item (`PERF.md`, dashu-poly #4); listed here only for the
    plan's record.
12. **The Barrett/Montgomery crossover below 256 bits** — the kernels run on
    `MontgomeryRepr` at every size, untuned at the small end: `PERF.md`, dashu-ntheory #4.

## Entropy

The kernels are deterministic by default — value-derived seeds, bit-identical double runs —
and the `rand` dependency is unconditional (the deterministic entry points need the generator
themselves); there is no entropy feature today. The plan's candidate for one:

13. **Entropy-taking engine seeds** — `factor_rho`'s rho constants and `factor_siqs`'s
    polynomial groups are drawn from a generator seeded by `n`; entropy-seeded variants
    would be the functions' `_with` twins.
14. **Extra Miller–Rabin rounds beyond BPSW** — random bases on top of the standard stance
    above 2⁶⁴, for callers who want more than MR(2) + Lucas.

## Outside this crate

15. **`dashu-algebraic`'s `integer_nth_root_floor`** — an exact bisection for
    `floor(n^(1/q))` whose comment says `dashu-int` ships only the square/cube root
    intrinsics. `UBig::nth_root` is public (checked against the published 0.6.2 and 0.6.3):
    the comment is stale and the helper duplicates a published function.

## Not this crate's — settled boundaries

The plan's other non-goals are dividing lines rather than deferred work. They are recorded
so that they are not re-litigated:

- **Operations on ℤ/n are `dashu-int`'s** — modular powering (`pow`), the Jacobi /
  Legendre / Kronecker symbols (`num_modular::ModularSymbols`) and the modular square root
  (`sqrt`), on `Reduced` and `Montgomery`. This crate exposes no `mod_pow`, no `sqrt_mod_p`
  and no symbol of its own; `num-modular` is a direct dependency only to bring that trait,
  the word-sized `mulm`/`invm` and the sieve's `PreModInv` into scope. The line the batch
  tools ride is different: algorithms over *plain* integers are this crate's —
  `invert_batch` and the product/remainder trees (2026-12, `batch.rs`) run on `dashu-int`'s
  rings internally without exposing ring types.
- **Polynomial factorization stays in `dashu-poly`** — Rabin, Cantor–Zassenhaus and Hensel
  lifting live with the rest of the polynomial algebra. `dashu-poly` depends on this crate
  for `is_probable_prime` (the good-prime scan of ℤ factorization), never the reverse. That
  is the workspace's rule, and it is what settles the quadratic case below too: the
  statements about ℤ live here, a structure's own factorization lives with the structure.
- **`dashu-quadratic`'s subject matter** — the integer rings' Euclidean `gcd`/`xgcd`,
  primality classification and `factor()` (with the splitting classification of the
  rational primes they rest on), continued fractions and Pell.
- **Integer roots and factorials** — `UBig::nth_root` is `dashu-int`'s; `dashu-ball`'s
  `factorial_u32` is a radius bound. Neither moves.
- **`no_std`** — the workspace rule.
- **The swap point.** If `dashu-int` grows primality or factoring upstream, this crate's
  engines move there — the standing note the sibling docs carried, now inherited by this
  crate alone.
