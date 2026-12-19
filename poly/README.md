# dashu-poly

Dense univariate **polynomial arithmetic** for [dashu](https://github.com/cmpute/dashu) —
the classic computer-algebra poly layer in Rust (arithmetic, GCD, factorization, root
isolation), built on the published `dashu-int` / `dashu-ratio` / `dashu-base` crates.

One generic type `Poly<C>` over an *algebraic tier hierarchy* of coefficient traits — integers
(`IBig`), rationals (`RBig`), modular rings (ℤ/n), and the approximate tier for floats/complex
(`FBig`/`CBig`): the tier bound states which algebra the coefficient operators implement, so
pseudo-division and content are selected over ℤ, monic division over ℚ, `Result`-shaped
division over ℤ/n, and validated numerics over floats — by trait bounds, not by copy-pasted
per-type code.

This crate lives in the standalone [`dashu-extras`](https://github.com/cmpute/dashu-extras)
repository (separate from the core dashu workspace) and depends on the published core
`dashu-*` crates and two sibling crates, `dashu-ball` and `dashu-ntheory`. It targets a recent
toolchain (MSRV 1.85, edition 2024), a minimal third-party surface, and requires `std`.

## Status

The initial build-out (Stages 0–17) is **complete**: the coefficient-algebra
trait tiers (`Ring` and friends, with impls for `IBig`/`RBig`/`Relaxed`, the signed primitives,
both ℤ/n backends, and the `FBig`/`CBig` approximate tier), the `Poly` type with its
normalization invariant, the full exact layer — arithmetic, pseudo-division, field division,
GCD/resultant/discriminant, squarefree — factorization over prime fields (Cantor–Zassenhaus)
and over ℤ (Hensel lifting + recombination), `PolyInCtx`/`ModPoly` over ℤ/n, the certified
prime-field surface `FpRing`/`FpPoly` (infallible division, gcd and factorization once the
modulus has passed `is_probable_prime`), the 𝔽_p primitives behind radical root-taking
(`nth_root` by Adleman–Manders–Miller, the quadratic extension `𝔽_p²`), and root finding
under the splits-completely contract (`roots_split`/`root_split`: radicals in degrees 2–4,
random splitting above, every answer verified against the polynomial), Sturm sequences
and real-root isolation with exact comparison, ball-arithmetic integration (validated
evaluation and refinement — the engine the `dashu-algebraic` crate builds on), and the
approximate tier with complex root finding. The remaining performance backlog (HGCD,
Karatsuba, van Hoeij recombination, …) is additive and listed in the repository's
[`PERF.md`](https://github.com/cmpute/dashu-extras/blob/master/PERF.md).

## License

Dual-licensed under MIT or Apache-2.0, at your option.
