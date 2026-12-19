//! Root finding under the **splits-completely contract** — the engines behind
//! [`FpPoly::roots_split`] and [`FpPoly::root_split`] (issue #6).
//!
//! # The contract picks the path, never the answer
//!
//! The caller states that the polynomial splits over 𝔽_p — that all of its roots are in the
//! field — and the statement buys a cheaper route than the factorization pipeline
//! (`gcd(f, x^p − x)`, then equal-degree splitting). But a contract can be wrong, and the
//! answer must not depend on its being right:
//!
//! - Every candidate root is **verified** against the polynomial: one evaluation for the
//!   single-root engine, and for the all-roots engine a division of the polynomial down to
//!   the constant 1 by the roots accepted so far.
//! - When the fast route yields nothing usable — the square root of a non-residue, a cube
//!   root that does not exist, a factor that withstood its budget of random draws, a
//!   candidate that failed verification — the **exact engine** (`roots_fp`) runs, and its
//!   answer is the one returned.
//!
//! So over a prime modulus the two engines are functions of the polynomial alone:
//! `roots_split` answers `Some` exactly when the polynomial does split into linear factors,
//! `root_split` exactly when it has a root — the contract only decided how long that took.
//!
//! # The routes, by degree
//!
//! | degree | characteristic | route |
//! |---|---|---|
//! | 0 | — | no roots; split vacuously |
//! | 1 | — | `−c₀` |
//! | 2 | odd | the square root of the discriminant |
//! | 3 | ≥ 5 | Cardano (below) |
//! | 4 | ≥ 5 | Ferrari: one root of the resolvent cubic, then two quadratics |
//! | ≥ 5 | odd | random splitting |
//! | the rest | 2, or 3 in degrees 3–4 | the exact engine (the formulas divide by 2 and 3) |
//!
//! The single-root engine runs the same formulas with the later work dropped: one root of
//! the cubic instead of three, the first quadratic of the quartic, and in the random split
//! only the smaller half of each split is descended.
//!
//! Random splitting is Cantor–Zassenhaus at degree 1 without the pipeline's Frobenius
//! stage: `gcd(g, (x + r)^((p−1)/2) − 1)` for a random `r` separates the roots by the
//! quadratic character of `rᵢ + r`. A polynomial that splits owes the pipeline that
//! stage — `x^p mod f` and the gcd with `x^p − x` — and this skips exactly it; the
//! splitting itself is the same work (`roots_fp` has no distinct-degree stage: it splits a
//! product of linear factors directly). What this pays instead is the squarefree pass up
//! front: repeated roots are dealt with once, by splitting the product of the distinct
//! irreducible factors (`squarefree_fp`) — which is also what makes an inseparable
//! polynomial (`f′ = 0`) come out right, and which the pipeline gets for free, its
//! `gcd(f, x^p − x)` being squarefree by construction.
//!
//! # The cubic, by `p mod 3`
//!
//! Depressed to `t³ + P·t + Q` by the shift `x = t − a/3`, with `Δ = Q²/4 + P³/27`:
//!
//! - `P = 0`: `t³ = −Q`, one cube root; the other roots are its multiples by a primitive
//!   cube root of unity `ω`, when `𝔽_p` has one.
//! - `P ≠ 0`: `u = ∛(−Q/2 + √Δ)`, `v = −P/(3u)`, and the roots are `ωᵏu + ω⁻ᵏv` for
//!   `k = 0, 1, 2`. The discriminant of the cubic is `−3·6²·Δ`. A cubic with three
//!   distinct roots has a nonzero square discriminant, so a *splitting* cubic's `Δ` is a
//!   nonzero square exactly when `−3` is — and it is `0` when the cubic has a repeated
//!   root:
//!
//! | `p mod 3` | `−3` | `ω` | `Δ` of a splitting cubic | the cube root is taken |
//! |---|---|---|---|---|
//! | 1 | a square | `(−1 + √(−3))/2 ∈ 𝔽_p` | a square, or `0` | in `𝔽_p`, Adleman–Manders–Miller |
//! | 2 | a non-residue | `(−1 + s)/2 ∈ 𝔽_p²`, `s² = −3` | a non-residue, or `0` | in `𝔽_p²`, Adleman–Manders–Miller |
//!
//! In the second row `Δ` is a non-residue although the cubic splits: its roots are in
//! `𝔽_p` and its radicals are not. The computation moves to `𝔽_p² = 𝔽_p[s]/(s² + 3)`
//! (`QuadraticExt`), where `ω` costs nothing and `√Δ = z·s` with `z = √(−Δ/3)`; the three
//! roots come back with a zero `s`-part, which is itself the check that the cubic splits.
//! (Over `𝔽_p²` the group has order `p² − 1`, which `3` divides through `p + 1`.)
//!
//! # Verification divides, it never inverts
//!
//! The division that checks an all-roots answer is monic synthetic division —
//! `quot[k] = c[k+1] + r·quot[k+1]` from the top down, the remainder `c₀ + r·quot[0]` — and
//! it needs no inversion, so it holds over every commutative ring. With the evaluation that
//! precedes it, that is what makes the engines safe on a [`PolyInCtx`] over a modulus that
//! is not prime (the public surface never is — an `FpPoly` is certified): a root that comes
//! back is a true root, and `None` or a [`NonInvertible`] are the only other outcomes. That
//! is the engines' own code, in release and debug builds alike. The exact engine they fall
//! back on is the factorization pipeline, whose debug assertions assume a prime modulus:
//! over a modulus that is not one, a debug build may stop there — the crate's convention
//! for a violated assumption.

use dashu_base::BitTest;
use dashu_int::UBig;

use crate::factor_fp::{FpCoefficient, exact, roots_of_linear_part, splitmix64};
use crate::fp_ext::{QuadraticExt, nth_root};
use crate::in_ctx::PolyInCtx;
use crate::ring::{NonInvertible, Ring, TryField};

/// Random draws offered to a factor before the splitting gives up on it. A product of `k`
/// linear factors is split by one draw with probability `1 − 2^(1−k)` — one half, for a
/// quadratic, which is the worst case — so sixteen draws leave `2⁻¹⁶` of them unresolved,
/// and a recursion spends that at every node it visits (a dozen factors come to a few
/// times `2⁻¹⁶` in all). Nothing is lost either way: the caller's exact engine answers
/// instead. A factor that carries an irreducible part spends the whole budget at every
/// node it reaches; that is the price of a violated contract.
const SPLIT_TRY_BUDGET: usize = 16;

/// What a caller asked for: every root, or one. The engines take the cheaper road wherever
/// the difference shows — the formulas stop after the first root, the splitting descends
/// one half only.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Want {
    All,
    One,
}

/// The route a polynomial takes, from its degree and the characteristic — the table in
/// the module doc, as code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Route {
    /// A constant: no roots, and split for having none.
    None,
    Linear,
    Quadratic,
    Cubic,
    Quartic,
    Random,
    /// The exact engine: 𝔽₂ everywhere, and 𝔽₃'s cubic and quartic — the formulas divide
    /// by 2 and by 3, which are zero there.
    Exact,
}

fn route(degree: usize, p: &UBig) -> Route {
    // Cardano and Ferrari divide by 2 and by 3: 𝔽₅ upwards.
    let formulas = p >= &UBig::from(5u8);
    match degree {
        0 => Route::None,
        1 => Route::Linear,
        2 if p.bit(0) => Route::Quadratic,
        3 if formulas => Route::Cubic,
        4 if formulas => Route::Quartic,
        _ if p.bit(0) && degree >= 5 => Route::Random,
        _ => Route::Exact,
    }
}

impl<C: FpCoefficient> PolyInCtx<C> {
    /// The engine under [`FpPoly::roots_split`]: every root under the splits-completely
    /// contract, or `None` when the polynomial does not split. The zero polynomial panics.
    pub(crate) fn roots_split_seeded(&self, rng: u64) -> Result<Option<Vec<C>>, NonInvertible> {
        self.split_roots_with_budget(Want::All, rng, SPLIT_TRY_BUDGET)
    }

    /// The engine under [`FpPoly::root_split`]: one root under the splits-completely
    /// contract, or `None` when the polynomial has no root. The zero polynomial panics.
    pub(crate) fn root_split_seeded(&self, rng: u64) -> Result<Option<C>, NonInvertible> {
        let roots = self.split_roots_with_budget(Want::One, rng, SPLIT_TRY_BUDGET)?;
        Ok(roots.and_then(|roots| roots.into_iter().next()))
    }

    /// The dispatch: the fast route by degree, its candidates verified, and the exact
    /// engine whenever the fast route came back empty-handed. `budget` is the random
    /// splitting's (see [`SPLIT_TRY_BUDGET`]; zero makes every degree ≥ 5 the exact
    /// engine's — the fallback's own test).
    fn split_roots_with_budget(
        &self,
        want: Want,
        mut rng: u64,
        budget: usize,
    ) -> Result<Option<Vec<C>>, NonInvertible> {
        if self.is_zero() {
            panic!("roots of the zero polynomial");
        }
        let f = self.monic()?;
        let p = C::modulus(&self.ctx);
        let degree = f.degree().expect("a nonzero polynomial has a degree");
        let fast = match route(degree, &p) {
            Route::None => {
                return Ok(if want == Want::All {
                    Some(Vec::new())
                } else {
                    None
                });
            }
            Route::Linear => return Ok(Some(vec![linear_root(f.coeffs())])),
            Route::Quadratic => quadratic_roots(f.coeffs(), want, f.ctx()),
            Route::Cubic => cubic_roots(f.coeffs(), want, f.ctx()),
            Route::Quartic => quartic_roots(f.coeffs(), want, f.ctx()),
            Route::Random => random_split(&f, &p, want, &mut rng, budget),
            Route::Exact => Ok(None),
        }?;
        if let Some(candidates) = &fast {
            if let Some(roots) = verified(&f, candidates, want) {
                return Ok(Some(roots));
            }
        }
        // The exact engine, and the same verification on its answer.
        let linear = f.linear_part(&p)?;
        let roots = roots_of_linear_part(&linear, &p, rng)?;
        Ok(verified(&f, &roots, want))
    }
}

/// The root of the monic linear polynomial `x + c₀`.
fn linear_root<C: Ring>(coeffs: &[C]) -> C {
    -coeffs[0].clone()
}

/// The roots of the monic quadratic `x² + b·x + c` (`coeffs = [c, b, 1]`):
/// `(−b ± √(b² − 4c))/2` — one of them for [`Want::One`], and one only when the discriminant
/// is zero. `Ok(None)` when the discriminant is not a square: the quadratic does not split.
fn quadratic_roots<C: FpCoefficient>(
    coeffs: &[C],
    want: Want,
    ctx: &C::Ctx,
) -> Result<Option<Vec<C>>, NonInvertible> {
    let (c, b) = (&coeffs[0], &coeffs[1]);
    let discriminant = sub(&sq(b), &mul(&C::from_word(4, ctx), c));
    let Some(root) = C::sqrt_in(&discriminant, ctx) else {
        return Ok(None);
    };
    let inv2 = small_inverse(2, ctx)?;
    let mut roots = vec![mul(&sub(&root, b), &inv2)];
    if want == Want::All && !root.is_zero() {
        roots.push(mul(&sub(&neg(&root), b), &inv2));
    }
    Ok(Some(roots))
}

/// The roots of the monic cubic `x³ + a·x² + b·x + c` (`coeffs = [c, b, a, 1]`), by
/// Cardano: the depressed roots, shifted back by `a/3`.
fn cubic_roots<C: FpCoefficient>(
    coeffs: &[C],
    want: Want,
    ctx: &C::Ctx,
) -> Result<Option<Vec<C>>, NonInvertible> {
    let (p, q, shift) = depress_cubic(coeffs, ctx)?;
    let Some(ts) = depressed_cubic_roots(&p, &q, want, ctx)? else {
        return Ok(None);
    };
    Ok(Some(ts.iter().map(|t| sub(t, &shift)).collect()))
}

/// Cardano's shift: `x = t − a/3` takes `x³ + a·x² + b·x + c` to `t³ + P·t + Q` with
/// `P = b − a²/3` and `Q = 2a³/27 − ab/3 + c`. Returns `(P, Q, a/3)`.
fn depress_cubic<C: FpCoefficient>(coeffs: &[C], ctx: &C::Ctx) -> Result<(C, C, C), NonInvertible> {
    let (c, b, a) = (&coeffs[0], &coeffs[1], &coeffs[2]);
    let inv3 = small_inverse(3, ctx)?;
    let a2 = sq(a);
    let big_p = sub(b, &mul(&a2, &inv3));
    let q1 = mul(&mul(&a2, a), &mul(&inv3, &sq(&inv3)));
    let q2 = mul(&mul(a, b), &inv3);
    Ok((
        big_p,
        add(c, &sub(&mul(&C::from_word(2, ctx), &q1), &q2)),
        mul(a, &inv3),
    ))
}

/// Cardano's `Δ = Q²/4 + P³/27` of the depressed cubic `t³ + P·t + Q`.
fn cardano_discriminant<C: FpCoefficient>(p: &C, q: &C, ctx: &C::Ctx) -> Result<C, NonInvertible> {
    let inv2 = small_inverse(2, ctx)?;
    let inv3 = small_inverse(3, ctx)?;
    let over4 = sq(&inv2);
    let over27 = mul(&sq(&inv3), &inv3);
    Ok(add(&mul(&sq(q), &over4), &mul(&mul(&sq(p), p), &over27)))
}

/// The roots of `t³ + P·t + Q` over 𝔽_p with `p ≥ 5`, by the table in the module docs.
/// `Ok(None)` when the fast route stops short — never a wrong root.
fn depressed_cubic_roots<C: FpCoefficient>(
    p: &C,
    q: &C,
    want: Want,
    ctx: &C::Ctx,
) -> Result<Option<Vec<C>>, NonInvertible> {
    // The pure cube t³ = −Q: no resolvent, and ω only on the all-roots road.
    if p.is_zero() {
        if q.is_zero() {
            return Ok(Some(vec![C::zero_in(ctx)]));
        }
        let Some(u) = nth_root(&neg(q), 3, ctx.clone()) else {
            return Ok(None);
        };
        if want == Want::One {
            return Ok(Some(vec![u]));
        }
        let Some(omega) = cube_root_of_unity(ctx)? else {
            return Ok(None); // p ≡ 2 (mod 3): one root in 𝔽_p, so not a split
        };
        let omega2 = sq(&omega);
        return Ok(Some(vec![u.clone(), mul(&omega, &u), mul(&omega2, &u)]));
    }
    let inv2 = small_inverse(2, ctx)?;
    let inv3 = small_inverse(3, ctx)?;
    let delta = cardano_discriminant(p, q, ctx)?;
    let half_q = mul(&neg(q), &inv2);
    let minus_p_over3 = neg(&mul(p, &inv3));
    if congruent_one_mod_three(&C::modulus(ctx)) {
        // −3 is a square and so is Δ; the cube root is taken in 𝔽_p.
        let Some(root_delta) = C::sqrt_in(&delta, ctx) else {
            return Ok(None);
        };
        let Some(u) = nth_root(&add(&half_q, &root_delta), 3, ctx.clone()) else {
            return Ok(None);
        };
        let Some(v) = TryField::inv_in(&u, ctx) else {
            return Err(NonInvertible);
        };
        let v = mul(&minus_p_over3, &v);
        let t0 = add(&u, &v);
        if want == Want::One {
            return Ok(Some(vec![t0]));
        }
        let Some(omega) = cube_root_of_unity(ctx)? else {
            return Ok(None);
        };
        let omega2 = sq(&omega);
        let t1 = add(&mul(&omega, &u), &mul(&omega2, &v));
        let t2 = add(&mul(&omega2, &u), &mul(&omega, &v));
        Ok(Some(vec![t0, t1, t2]))
    } else {
        // p ≡ 2 (mod 3): ω and √Δ live in 𝔽_p² = 𝔽_p[s]/(s² + 3). Δ = 0 (a repeated root)
        // is its own square root. A nonzero square Δ means the cubic does not split: with
        // −3 a non-residue, the discriminant −3·6²·Δ is then a non-square — the case of a
        // cubic with exactly one root in 𝔽_p and an irreducible quadratic factor — and
        // `sqrt_nonresidue` refuses such a Δ (−Δ/3 is not a square).
        let minus_three = neg(&C::from_word(3, ctx));
        let Some(ext) = QuadraticExt::new(ctx.clone(), minus_three) else {
            return Ok(None);
        };
        let sqrt_delta = if delta.is_zero() {
            ext.zero()
        } else {
            let Some(root) = ext.sqrt_nonresidue(&delta) else {
                return Ok(None);
            };
            root
        };
        let y = ext.elem(half_q, sqrt_delta.im().clone());
        let Some(u) = ext.nth_root(&y, 3) else {
            return Ok(None);
        };
        let Some(u_inv) = ext.inv(&u) else {
            return Ok(None);
        };
        let v = ext.mul(&ext.from_base(minus_p_over3), &u_inv);
        let omega = ext.elem(neg(&inv2), inv2.clone());
        let omega2 = ext.sqr(&omega);
        let t0 = u.add(&v);
        if want == Want::One {
            return Ok(t0.to_base().map(|t| vec![t]));
        }
        let t1 = ext.mul(&omega, &u).add(&ext.mul(&omega2, &v));
        let t2 = ext.mul(&omega2, &u).add(&ext.mul(&omega, &v));
        let (Some(t0), Some(t1), Some(t2)) = (t0.to_base(), t1.to_base(), t2.to_base()) else {
            return Ok(None); // a root outside 𝔽_p: the cubic does not split
        };
        Ok(Some(vec![t0, t1, t2]))
    }
}

/// Whether `p ≡ 1 (mod 3)` — the row of the cubic's table: `𝔽_p` has a primitive cube
/// root of unity, and `−3` is a square.
fn congruent_one_mod_three(p: &UBig) -> bool {
    ((p - UBig::ONE) % UBig::from(3u8)).is_zero()
}

/// A primitive cube root of unity `(−1 + √(−3))/2` in 𝔽_p — it exists exactly when
/// `p ≡ 1 (mod 3)`; `Ok(None)` otherwise.
fn cube_root_of_unity<C: FpCoefficient>(ctx: &C::Ctx) -> Result<Option<C>, NonInvertible> {
    let Some(root) = C::sqrt_in(&neg(&C::from_word(3, ctx)), ctx) else {
        return Ok(None);
    };
    let inv2 = small_inverse(2, ctx)?;
    Ok(Some(mul(&sub(&root, &C::one_in(ctx)), &inv2)))
}

/// The roots of the monic quartic `x⁴ + a·x³ + b·x² + c·x + d` (`coeffs = [d, c, b, a,
/// 1]`), by Ferrari: the depressed roots, shifted back by `a/4`.
fn quartic_roots<C: FpCoefficient>(
    coeffs: &[C],
    want: Want,
    ctx: &C::Ctx,
) -> Result<Option<Vec<C>>, NonInvertible> {
    let (d, c, b, a) = (&coeffs[0], &coeffs[1], &coeffs[2], &coeffs[3]);
    let inv2 = small_inverse(2, ctx)?;
    let inv4 = sq(&inv2);
    let inv8 = mul(&inv4, &inv2);
    let inv16 = sq(&inv4);
    let inv256 = sq(&inv16);
    let shift = mul(a, &inv4);
    let a2 = sq(a);
    let three = C::from_word(3, ctx);
    // x = t − a/4 takes the quartic to t⁴ + P·t² + Q·t + R.
    let big_p = sub(b, &mul(&mul(&a2, &three), &inv8));
    let big_q = add(&sub(c, &mul(&mul(a, b), &inv2)), &mul(&mul(&a2, a), &inv8));
    let r1 = sub(d, &mul(&mul(a, c), &inv4));
    let r2 = add(&r1, &mul(&mul(&a2, b), &inv16));
    let big_r = sub(&r2, &mul(&mul(&sq(&a2), &three), &inv256));
    let ts = if big_q.is_zero() {
        depressed_biquadratic_roots(&big_p, &big_r, want, ctx)?
    } else {
        depressed_ferrari_roots(&big_p, &big_q, &big_r, want, ctx)?
    };
    Ok(ts.map(|ts| ts.iter().map(|t| sub(t, &shift)).collect()))
}

/// The roots of the biquadratic `t⁴ + P·t² + R = (t² − u₁)(t² − u₂)`: `u₁,₂` by the
/// quadratic formula, then their square roots.
fn depressed_biquadratic_roots<C: FpCoefficient>(
    p: &C,
    r: &C,
    want: Want,
    ctx: &C::Ctx,
) -> Result<Option<Vec<C>>, NonInvertible> {
    let four = C::from_word(4, ctx);
    let Some(root) = C::sqrt_in(&sub(&sq(p), &mul(&four, r)), ctx) else {
        return Ok(None);
    };
    let inv2 = small_inverse(2, ctx)?;
    let minus_p = neg(p);
    let u1 = mul(&add(&minus_p, &root), &inv2);
    let u2 = mul(&sub(&minus_p, &root), &inv2);
    let Some(s1) = C::sqrt_in(&u1, ctx) else {
        return Ok(None);
    };
    if want == Want::One {
        return Ok(Some(vec![s1]));
    }
    let Some(s2) = C::sqrt_in(&u2, ctx) else {
        return Ok(None);
    };
    let mut ts = Vec::with_capacity(4);
    push_unique(&mut ts, s1.clone());
    push_unique(&mut ts, neg(&s1));
    push_unique(&mut ts, s2.clone());
    push_unique(&mut ts, neg(&s2));
    Ok(Some(ts))
}

/// Ferrari's factorization of `t⁴ + P·t² + Q·t + R` (`Q ≠ 0`) as
/// `(t² + α·t + β)(t² − α·t + γ)`: `α² = m` for any root `m` of the resolvent cubic
/// `m³ + 2P·m² + (P² − 4R)·m − Q²`, then `β, γ = (P + m ∓ Q/α)/2`, and two quadratics.
fn depressed_ferrari_roots<C: FpCoefficient>(
    p: &C,
    q: &C,
    r: &C,
    want: Want,
    ctx: &C::Ctx,
) -> Result<Option<Vec<C>>, NonInvertible> {
    let two = C::from_word(2, ctx);
    let four = C::from_word(4, ctx);
    let resolvent = [
        neg(&sq(q)),
        sub(&sq(p), &mul(&four, r)),
        mul(&two, p),
        C::one_in(ctx),
    ];
    let Some(ms) = cubic_roots(&resolvent, Want::One, ctx)? else {
        return Ok(None);
    };
    let m = &ms[0];
    // The resolvent's constant term is −Q² ≠ 0, so m ≠ 0 and α inverts.
    let Some(alpha) = C::sqrt_in(m, ctx) else {
        return Ok(None);
    };
    let Some(alpha_inv) = TryField::inv_in(&alpha, ctx) else {
        return Err(NonInvertible);
    };
    let inv2 = small_inverse(2, ctx)?;
    let p_plus_m = add(p, m);
    let q_over_alpha = mul(q, &alpha_inv);
    let beta = mul(&sub(&p_plus_m, &q_over_alpha), &inv2);
    let gamma = mul(&add(&p_plus_m, &q_over_alpha), &inv2);
    let minus_alpha = neg(&alpha);
    let Some(s) = C::sqrt_in(&sub(m, &mul(&four, &beta)), ctx) else {
        return Ok(None);
    };
    let mut ts = vec![mul(&add(&minus_alpha, &s), &inv2)];
    if want == Want::One {
        return Ok(Some(ts));
    }
    push_unique(&mut ts, mul(&sub(&minus_alpha, &s), &inv2));
    let Some(s) = C::sqrt_in(&sub(m, &mul(&four, &gamma)), ctx) else {
        return Ok(None);
    };
    push_unique(&mut ts, mul(&add(&alpha, &s), &inv2));
    push_unique(&mut ts, mul(&sub(&alpha, &s), &inv2));
    Ok(Some(ts))
}

/// Random splitting of a monic `f` of degree ≥ 5 over 𝔽_p, `p` odd: [`Some`] with every
/// root once `f` splits into linear factors, [`None`] when a factor spends its budget —
/// either the contract is violated, or the unlikely draw; the caller cannot tell the two
/// apart, and does not need to. For [`Want::One`] only the smaller half of each split is
/// descended, which finds one root in about two full-length powering steps whatever the
/// degree.
fn random_split<C: FpCoefficient>(
    f: &PolyInCtx<C>,
    p: &UBig,
    want: Want,
    rng: &mut u64,
    budget: usize,
) -> Result<Option<Vec<C>>, NonInvertible> {
    // The product of the distinct irreducible factors: repeated roots are one factor's
    // business, and an inseparable polynomial is deflated by the Frobenius on the way there.
    let mut g = PolyInCtx::one(f.ctx().clone());
    for (factor, _) in f.squarefree_fp()? {
        g = g.mul(&factor);
    }
    let half_order = (p - UBig::ONE) / UBig::from(2u8);
    let one = PolyInCtx::one(f.ctx().clone());
    let mut roots = Vec::new();
    let mut stack = vec![g];
    while let Some(g) = stack.pop() {
        let degree = g.degree().expect("a product of nonconstant factors");
        if degree == 1 {
            roots.push(-g.coeff(0).expect("a linear factor").clone());
            continue;
        }
        // The quadratic character of x + r on the roots: (rᵢ + r)^((p−1)/2) is ±1, and the
        // gcd with the polynomial takes the roots of character +1.
        let mut split = None;
        for _ in 0..budget {
            let r = C::from_word(splitmix64(rng), f.ctx());
            let character = PolyInCtx::monomial(f.ctx().clone(), 1)
                .add_scalar(&r)
                .powmod(&half_order, &g)?;
            let d = g.gcd_mod(&character.sub(&one))?;
            let dd = d.degree().unwrap_or(0);
            if dd > 0 && dd < degree {
                split = Some((d, dd));
                break;
            }
        }
        let Some((d, dd)) = split else {
            return Ok(None);
        };
        let rest = exact(g.div_exact(&d))?;
        if want == Want::One {
            stack.push(if dd <= degree - dd { d } else { rest });
        } else {
            stack.push(d);
            stack.push(rest);
        }
    }
    Ok(Some(roots))
}

/// The check both engines end in: `candidates` against the monic `f`. [`Want::One`] takes
/// the first candidate that evaluates to zero. [`Want::All`] wants candidates that are all
/// roots *and all the roots*: each is evaluated, then divided out of the running quotient as
/// often as it goes, and the quotient must end at the constant 1 — so a false root or an
/// incomplete list is `None`, whatever route produced it. The all-roots answer is sorted by
/// residue, the order of `roots_fp`.
fn verified<C: FpCoefficient>(f: &PolyInCtx<C>, candidates: &[C], want: Want) -> Option<Vec<C>> {
    if want == Want::One {
        return candidates
            .iter()
            .find(|r| f.eval(r).is_zero())
            .cloned()
            .map(|r| vec![r]);
    }
    let mut rest: Vec<C> = f.coeffs().to_vec();
    let mut roots: Vec<C> = Vec::new();
    for r in candidates {
        if !f.eval(r).is_zero() {
            return None;
        }
        if !roots.contains(r) {
            roots.push(r.clone());
        }
        while rest.len() > 1 && divide_out_root(&mut rest, r) {}
    }
    if rest.len() != 1 || !rest[0].is_one() {
        return None;
    }
    roots.sort_by_key(|c| c.residue_ubig());
    Some(roots)
}

/// One monic synthetic division: `coeffs`, the ascending coefficients of a monic
/// polynomial, are replaced by the quotient by `(x − r)` when the remainder comes out zero,
/// which is the return value — and left untouched otherwise, so a division that fails
/// corrupts nothing for the next. From the top down, `quot[k] = c[k+1] + r·quot[k+1]`, with
/// `quot[n − 2] = c[n − 1]` the leading 1; the remainder is `c₀ + r·quot[0]`. No inversion
/// anywhere — the reason this is the verification. Requires `coeffs.len() ≥ 2`.
fn divide_out_root<C: Ring>(coeffs: &mut Vec<C>, r: &C) -> bool {
    let n = coeffs.len();
    let mut quot = Vec::with_capacity(n - 1);
    quot.push(coeffs[n - 1].clone());
    for k in (0..n - 2).rev() {
        let mut t = quot[quot.len() - 1].clone() * r;
        t += &coeffs[k + 1];
        quot.push(t);
    }
    let mut remainder = quot[quot.len() - 1].clone() * r;
    remainder += &coeffs[0];
    if remainder.is_zero() {
        quot.reverse();
        *coeffs = quot;
    }
    remainder.is_zero()
}

/// `1/n` in the ring, for the small constants the formulas divide by (`n < p`).
fn small_inverse<C: FpCoefficient>(n: u64, ctx: &C::Ctx) -> Result<C, NonInvertible> {
    TryField::inv_in(&C::from_word(n, ctx), ctx).ok_or(NonInvertible)
}

/// Appends `x` unless it is already there (the formulas list a multiple root more than once).
fn push_unique<C: PartialEq>(roots: &mut Vec<C>, x: C) {
    if !roots.contains(&x) {
        roots.push(x);
    }
}

// The formulas above, in the one-clone idiom the Ring operators allow (`&C * &C` is not a
// bounded form — see the trait's note).
fn sq<C: Ring>(x: &C) -> C {
    x.clone() * x
}
fn add<C: Ring>(x: &C, y: &C) -> C {
    let mut s = x.clone();
    s += y;
    s
}
fn sub<C: Ring>(x: &C, y: &C) -> C {
    let mut s = x.clone();
    s -= y;
    s
}
fn mul<C: Ring>(x: &C, y: &C) -> C {
    x.clone() * y
}
fn neg<C: Ring>(x: &C) -> C {
    -x.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::fast_div::ConstDivisor;
    use dashu_int::modular::Reduced;
    use dashu_int::monty::{Montgomery, MontgomeryRepr};
    use dashu_ntheory::is_probable_prime;

    /// A deterministic word stream (the crate's test discipline — no `rand`).
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound
        }
    }

    /// One 128-bit prime in each unit class mod 9. The cubic's table runs on `p mod 3`, and
    /// the class mod 9 also pins the 3-valuation behind it: classes 1 and 8 have
    /// `v₃(p − 1) ≥ 2` and `v₃(p + 1) ≥ 2`, classes 4 and 7 have `v₃(p − 1) = 1`, and
    /// classes 2 and 5 have `v₃(p + 1) = 1`.
    const PRIMES_MOD_9: [(u64, &str); 6] = [
        (1, "232297300557269056133947385844011527051"),
        (2, "203449056982905547982524850616183558149"),
        (4, "258409534089467215142757467132112095953"),
        (5, "263680242375018246451027319070243967469"),
        (7, "220990260502820012901404096728028488489"),
        (8, "304984300166888552945213566102620253811"),
    ];
    /// A 256-bit prime with `p ≡ 1 (mod 3)` and one with `p ≡ 2 (mod 3)` — the radical
    /// degrees at the size the consumers work at.
    const PRIMES_256: [(&str, u64); 2] = [
        (
            "62601302712380658931878074463964651888505148301051568308182452041042264080121",
            7,
        ),
        (
            "111054651203609995147925614021092658812520409942026147045634515382584595617061",
            2,
        ),
    ];

    /// A random residue below `p`: three words' worth, uniform enough for a 256-bit `p` and
    /// below it for a small one.
    fn random_below(p: &UBig, rng: &mut Lcg) -> UBig {
        let x = (UBig::from(rng.next()) << 128)
            | (UBig::from(rng.next()) << 64)
            | UBig::from(rng.next());
        &x % p
    }

    /// v_q(n).
    fn valuation_ubig(mut n: UBig, q: u64) -> usize {
        let q = UBig::from(q);
        let mut v = 0;
        while (&n % &q).is_zero() {
            n /= &q;
            v += 1;
        }
        v
    }

    /// `∏(x − r)` over the ring, monic; `p` the modulus.
    fn product<C: FpCoefficient>(ctx: &C::Ctx, p: &UBig, roots: &[UBig]) -> PolyInCtx<C> {
        let mut f = PolyInCtx::one(ctx.clone());
        for r in roots {
            let minus_r = if r.is_zero() {
                C::zero_in(ctx)
            } else {
                C::from_ubig(p - r, ctx)
            };
            f = f.mul(&PolyInCtx::from_vec(
                ctx.clone(),
                vec![minus_r, C::one_in(ctx)],
            ));
        }
        f
    }

    /// A number of distinct random residues below `p` (fewer than `p`, please).
    fn random_roots(p: &UBig, count: usize, rng: &mut Lcg) -> Vec<UBig> {
        let mut roots = Vec::new();
        while roots.len() < count {
            let r = random_below(p, rng);
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
        roots
    }

    /// A random monic irreducible of the given degree, by search.
    fn irreducible<'a>(
        ring: &'a ConstDivisor,
        p: &UBig,
        degree: usize,
        rng: &mut Lcg,
    ) -> PolyInCtx<Reduced<'a>> {
        loop {
            let mut coeffs: Vec<Reduced> = (0..degree)
                .map(|_| ring.reduce(random_below(p, rng)))
                .collect();
            coeffs.push(ring.reduce(1));
            let f = PolyInCtx::from_vec(ring, coeffs);
            if f.is_irreducible().unwrap() {
                return f;
            }
        }
    }

    /// An engine's answer as residues.
    fn residues<C: FpCoefficient>(roots: Option<Vec<C>>) -> Option<Vec<UBig>> {
        roots.map(|roots| roots.iter().map(|r| r.residue_ubig()).collect())
    }

    /// One polynomial through both engines against the truth: `expected` its complete list
    /// of distinct roots in the field, ascending, and `splits` whether the polynomial is a
    /// product of linear factors. `roots_split` must return exactly `expected` when it is
    /// and `None` when it is not; `root_split` must return one of its members, or `None`.
    fn check<C: FpCoefficient>(f: &PolyInCtx<C>, expected: &[UBig], splits: bool, seed: u64) {
        check_with(f, expected, splits, seed, SPLIT_TRY_BUDGET);
    }

    /// [`check`] with the random splitting's budget set by the caller: the production
    /// budget where a lying caller's sixteen draws are affordable, a smaller one where they
    /// would only be time (the route is the same either way).
    fn check_with<C: FpCoefficient>(
        f: &PolyInCtx<C>,
        expected: &[UBig],
        splits: bool,
        seed: u64,
        budget: usize,
    ) {
        let shown = || {
            f.coeffs()
                .iter()
                .map(|c| c.residue_ubig())
                .collect::<Vec<_>>()
        };
        let wanted = splits.then_some(expected.to_vec());
        let all = residues(f.split_roots_with_budget(Want::All, seed, budget).unwrap());
        assert!(
            all == wanted,
            "roots_split of {:?}: {:?}, wanted {:?}",
            shown(),
            all,
            wanted
        );
        match f.split_roots_with_budget(Want::One, seed, budget).unwrap() {
            Some(mut roots) => assert!(
                expected.contains(&roots[0].residue_ubig()),
                "root_split of {:?}: {} is not a root",
                shown(),
                roots.swap_remove(0).residue_ubig()
            ),
            None => assert!(
                expected.is_empty(),
                "root_split of {:?}: None, but the roots are {:?}",
                shown(),
                expected
            ),
        }
    }

    /// The roots of a polynomial over a small field, by trying every element.
    fn trial_roots<C: FpCoefficient>(f: &PolyInCtx<C>, p: u64) -> Vec<UBig> {
        (0..p)
            .filter(|&x| f.eval(&C::from_word(x, f.ctx())).is_zero())
            .map(UBig::from)
            .collect()
    }

    /// Whether a monic polynomial over a small field is a product of linear factors, judged
    /// without the engines: with fewer distinct roots than the degree but at least one, by
    /// long division against the product of its roots' powers.
    fn splits<C: FpCoefficient>(f: &PolyInCtx<C>, p: u64, brute: &[UBig]) -> bool {
        let degree = f.degree().expect("a nonzero polynomial");
        if brute.len() == degree || brute.is_empty() {
            return brute.len() == degree;
        }
        product::<C>(f.ctx(), &UBig::from(p), brute)
            .pow(degree)
            .rem(f)
            .is_ok_and(|r| r.is_zero())
    }

    /// The radical route on its own, for a monic polynomial of degree 2–4: when the oracle
    /// says it splits, the formulas must come back with candidates that pass verification —
    /// the fast path is the one answering, not the exact engine behind it — and a `Some`
    /// from the single-root formulas must be a root. (A polynomial with some roots that
    /// does not split may honestly get `None` here: the fallback is for those.)
    fn check_radicals<C: FpCoefficient>(f: &PolyInCtx<C>, p: u64, splits: bool, has_root: bool) {
        let ctx = f.ctx();
        let shown = || {
            f.coeffs()
                .iter()
                .map(|c| c.residue_ubig())
                .collect::<Vec<_>>()
        };
        let (all, one) = match f.degree().expect("a nonzero polynomial") {
            2 if p % 2 == 1 => (
                quadratic_roots(f.coeffs(), Want::All, ctx),
                quadratic_roots(f.coeffs(), Want::One, ctx),
            ),
            3 if p >= 5 => (
                cubic_roots(f.coeffs(), Want::All, ctx),
                cubic_roots(f.coeffs(), Want::One, ctx),
            ),
            4 if p >= 5 => (
                quartic_roots(f.coeffs(), Want::All, ctx),
                quartic_roots(f.coeffs(), Want::One, ctx),
            ),
            _ => return,
        };
        let all = all.unwrap();
        assert!(
            all.is_some() == splits,
            "the radical route of {:?} over 𝔽_{p} answered {:?}, the oracle says splits = {splits}",
            shown(),
            all.is_some()
        );
        if let Some(candidates) = &all {
            assert!(
                verified(f, candidates, Want::All).is_some(),
                "the radical route of {:?} over 𝔽_{p} gave unverified candidates",
                shown()
            );
        }
        let one = one.unwrap();
        assert!(
            one.as_ref().is_none_or(|roots| f.eval(&roots[0]).is_zero()),
            "the single-root radical route of {:?} over 𝔽_{p} gave a non-root",
            shown()
        );
        assert!(
            !splits || one.is_some(),
            "the single-root radical route of {:?} over 𝔽_{p} found nothing in a split polynomial",
            shown()
        );
        assert!(
            one.is_some() <= has_root,
            "the single-root radical route of {:?} over 𝔽_{p} answered without a root existing",
            shown()
        );
    }

    /// Every monic polynomial of degree `2..=max_degree` over 𝔽_p (`p` small), each against
    /// its roots by trial.
    fn exhaustive<C: FpCoefficient>(ctx: &C::Ctx, p: u64, max_degree: usize) {
        let mut seed = 0x5A17_0000u64;
        for degree in 2..=max_degree {
            for index in 0..p.pow(degree as u32) {
                let mut coeffs = Vec::with_capacity(degree + 1);
                let mut index = index;
                for _ in 0..degree {
                    coeffs.push(C::from_word(index % p, ctx));
                    index /= p;
                }
                coeffs.push(C::one_in(ctx));
                let f = PolyInCtx::from_vec(ctx.clone(), coeffs);
                let brute = trial_roots(&f, p);
                let splits = splits(&f, p, &brute);
                check_radicals(&f, p, splits, !brute.is_empty());
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                check(&f, &brute, splits, seed);
            }
        }
    }

    /// A seeded sample of random monic polynomials over 𝔽_p (`p` small), against trial.
    fn sampled<C: FpCoefficient>(
        ctx: &C::Ctx,
        p: u64,
        max_degree: usize,
        count: usize,
        rng: &mut Lcg,
    ) {
        for _ in 0..count {
            let degree = 2 + rng.below((max_degree - 1) as u64) as usize;
            let mut coeffs: Vec<C> = (0..degree)
                .map(|_| C::from_word(rng.below(p), ctx))
                .collect();
            coeffs.push(C::one_in(ctx));
            let f = PolyInCtx::from_vec(ctx.clone(), coeffs);
            let brute = trial_roots(&f, p);
            let splits = splits(&f, p, &brute);
            check_radicals(&f, p, splits, !brute.is_empty());
            check(&f, &brute, splits, rng.next());
        }
    }

    /// The splitting battery over one ring: `samples` polynomials `∏(x − rᵢ)` with random
    /// distinct roots at every degree up to the characteristic (a field has no more
    /// distinct roots than elements), the same under a random leading unit; and at every
    /// degree up to `max_degree`, with or without multiplicities `1, 2, 3, …` filling the
    /// degree — which is how a two- or three-element field reaches the higher degrees.
    fn splitting_battery<C: FpCoefficient>(
        ctx: &C::Ctx,
        p: &UBig,
        max_degree: usize,
        samples: usize,
        rng: &mut Lcg,
    ) {
        let distinct_max = max_degree.min(usize::try_from(p.clone()).unwrap_or(usize::MAX));
        for degree in 1..=distinct_max {
            for _ in 0..samples {
                let mut sorted = random_roots(p, degree, rng);
                sorted.sort();
                let f = product(ctx, p, &sorted);
                check(&f, &sorted, true, rng.next());
                let unit = loop {
                    let u = random_below(p, rng);
                    if !u.is_zero() {
                        break C::from_ubig(u, ctx);
                    }
                };
                check(&f.mul_scalar(&unit), &sorted, true, rng.next());
            }
        }
        for degree in 1..=max_degree {
            let mut roots: Vec<UBig> = Vec::new();
            for multiplicity in 1.. {
                if roots.len() + multiplicity > degree {
                    break;
                }
                let r = random_below(p, rng);
                roots.extend(std::iter::repeat_n(r, multiplicity));
            }
            let last = random_below(p, rng);
            roots.extend(std::iter::repeat_n(last, degree - roots.len()));
            let mut distinct = roots.clone();
            distinct.sort();
            distinct.dedup();
            check(&product::<C>(ctx, p, &roots), &distinct, true, rng.next());
        }
    }

    #[test]
    fn every_monic_polynomial_through_degree_four_over_the_small_fields() {
        // Every branch of Cardano and Ferrari is met here — multiple roots, partial splits,
        // irreducibles, both rows of the p mod 3 table — on 5, 7 and 11 exhaustively and
        // the rest by sample, with v₃(p − 1) = 1 (7, 13) and 2 (19), v₃(p + 1) = 1 (5, 23)
        // and 2 (17).
        exhaustive::<Reduced>(&&ConstDivisor::new(UBig::from(5u8)), 5, 4);
        exhaustive::<Reduced>(&&ConstDivisor::new(UBig::from(7u8)), 7, 4);
        exhaustive::<Reduced>(&&ConstDivisor::new(UBig::from(11u8)), 11, 4);
        let mut rng = Lcg(0xCA7DA0);
        for p in [13u64, 17, 19, 23] {
            sampled::<Reduced>(&&ConstDivisor::new(UBig::from(p)), p, 4, 4000, &mut rng);
        }
    }

    #[test]
    fn the_same_table_on_the_montgomery_backend() {
        exhaustive::<Montgomery>(&&MontgomeryRepr::new(UBig::from(5u8)), 5, 4);
        exhaustive::<Montgomery>(&&MontgomeryRepr::new(UBig::from(11u8)), 11, 4);
        let mut rng = Lcg(0x1E65C0D5);
        for p in [17u64, 23] {
            sampled::<Montgomery>(&&MontgomeryRepr::new(UBig::from(p)), p, 4, 4000, &mut rng);
        }
    }

    #[test]
    fn a_multiple_root_in_the_extension_row() {
        // Δ = 0 with p ≡ 2 (mod 3): Δ's square root is the extension's zero, the cube root
        // is taken there, and the roots come back to the base field — every (x − a)²(x − b)
        // and every (x − a)³.
        let mut rng = Lcg(0xD0B1E);
        for p in [5u64, 11, 17, 23, 29, 41, 59] {
            let big_p = UBig::from(p);
            let ring = ConstDivisor::new(big_p.clone());
            for a in 0..p {
                let triple = [UBig::from(a), UBig::from(a), UBig::from(a)];
                check(
                    &product::<Reduced>(&&ring, &big_p, &triple),
                    &triple[..1],
                    true,
                    rng.next(),
                );
                for b in 0..p {
                    let mut expected = vec![UBig::from(a)];
                    if a != b {
                        expected.push(UBig::from(b));
                        expected.sort();
                    }
                    let f = product::<Reduced>(
                        &&ring,
                        &big_p,
                        &[UBig::from(a), UBig::from(a), UBig::from(b)],
                    );
                    check(&f, &expected, true, rng.next());
                }
            }
        }
    }

    #[test]
    fn splitting_products_at_every_degree_on_every_residue_class() {
        let mut rng = Lcg(0x5F17);
        // The characteristics without formulas — 𝔽₂ and 𝔽₃, whose few elements cap the
        // distinct-root section; the multiplicity section runs to degree 9 over them all
        // the same, which is where 𝔽₂'s higher degrees and 𝔽₃'s quartic are exercised —
        // then small fields on both sides of p mod 3: v₃(p − 1) = 1, 2, 3, 4 at 7, 13,
        // 61 / 19 / 109 / 163, and v₃(p + 1) = 1, 2, 3 at 5 / 17 / 53, 107.
        let battery = |p: u64, rng: &mut Lcg| {
            let big_p = UBig::from(p);
            splitting_battery::<Reduced>(&&ConstDivisor::new(big_p.clone()), &big_p, 9, 5, rng);
        };
        for p in [
            2u64,
            3,
            5,
            7,
            13,
            17,
            19,
            53,
            61,
            107,
            109,
            163,
            1_000_000_007,
            2305843009213693951,
        ] {
            battery(p, &mut rng);
        }
        // 𝔽₃ on the Montgomery backend too.
        splitting_battery::<Montgomery>(
            &&MontgomeryRepr::new(UBig::from(3u8)),
            &UBig::from(3u8),
            9,
            5,
            &mut rng,
        );
        // The random route on its own: a squarefree split product is split by its draws —
        // every root, and one root by descending into the smaller half only.
        for p in [7u64, 1_000_000_007] {
            let big_p = UBig::from(p);
            let ring = ConstDivisor::new(big_p.clone());
            let max_degree = (p as usize).min(9);
            for degree in 5..=max_degree {
                let mut sorted = random_roots(&big_p, degree, &mut rng);
                sorted.sort();
                let f = product::<Reduced>(&&ring, &big_p, &sorted);
                let mut split_rng = rng.next();
                let mut all = random_split(&f, &big_p, Want::All, &mut split_rng, SPLIT_TRY_BUDGET)
                    .unwrap()
                    .expect("the draws split a product of linear factors");
                all.sort_by_key(|c| c.residue_ubig());
                assert_eq!(residues(Some(all)), Some(sorted.clone()));
                let one = random_split(&f, &big_p, Want::One, &mut split_rng, SPLIT_TRY_BUDGET)
                    .unwrap()
                    .expect("the descent finds a root");
                assert!(sorted.contains(&one[0].residue_ubig()));
            }
        }
        // One 128-bit prime per class mod 9, both backends, through degree 9: the table's
        // rows and the 3-adic valuations the cube root runs through are pinned first.
        for (class, text) in PRIMES_MOD_9 {
            let p: UBig = text.parse().unwrap();
            assert!(is_probable_prime(&p), "the class-{class} prime");
            assert_eq!(&p % &UBig::from(9u8), UBig::from(class));
            let (v_minus, v_plus) = (
                valuation_ubig(p.clone() - UBig::ONE, 3),
                valuation_ubig(p.clone() + UBig::ONE, 3),
            );
            let (least_minus, least_plus) = match class {
                1 => (2, 0),
                2 => (0, 1),
                4 => (1, 0),
                5 => (0, 1),
                7 => (1, 0),
                _ => (0, 2),
            };
            assert!(
                v_minus >= least_minus && v_plus >= least_plus,
                "class {class}: v₃(p − 1) = {v_minus}, v₃(p + 1) = {v_plus}"
            );
            splitting_battery::<Reduced>(&&ConstDivisor::new(p.clone()), &p, 9, 2, &mut rng);
            splitting_battery::<Montgomery>(&&MontgomeryRepr::new(p.clone()), &p, 9, 2, &mut rng);
        }
        // And the radical degrees over a 256-bit prime in each row of the cubic's table.
        for (text, class) in PRIMES_256 {
            let p: UBig = text.parse().unwrap();
            assert!(is_probable_prime(&p), "the 256-bit class-{class} prime");
            assert_eq!(&p % &UBig::from(9u8), UBig::from(class));
            splitting_battery::<Reduced>(&&ConstDivisor::new(p.clone()), &p, 4, 3, &mut rng);
            splitting_battery::<Montgomery>(&&MontgomeryRepr::new(p.clone()), &p, 4, 3, &mut rng);
        }
    }

    #[test]
    fn the_route_table() {
        // The module's table. 𝔽₂ takes the exact engine past the linear degree, 𝔽₃ at the
        // cubic and the quartic (the formulas divide by 3) and the random split above; every
        // other characteristic takes the formulas by degree. Pinned as code because the
        // contract hides the route: a wrong one still answers right, through the fallback —
        // 𝔽₃'s quartic used to go to the random split, and only this table can tell.
        let of = |n: u64| UBig::from(n);
        for (degree, p, want) in [
            (0usize, 2u64, Route::None),
            (0, 7, Route::None),
            (1, 2, Route::Linear),
            (1, 7, Route::Linear),
            (2, 2, Route::Exact),
            (2, 3, Route::Quadratic),
            (2, 7, Route::Quadratic),
            (3, 2, Route::Exact),
            (3, 3, Route::Exact),
            (3, 5, Route::Cubic),
            (3, 7, Route::Cubic),
            (4, 2, Route::Exact),
            (4, 3, Route::Exact),
            (4, 5, Route::Quartic),
            (4, 7, Route::Quartic),
            (5, 2, Route::Exact),
            (5, 3, Route::Random),
            (5, 7, Route::Random),
            (13, 2, Route::Exact),
            (13, 3, Route::Random),
            (13, 7, Route::Random),
        ] {
            assert_eq!(route(degree, &of(p)), want, "degree {degree} over 𝔽{p}");
        }
    }

    #[test]
    fn the_cubic_dispatch_table_holds() {
        // Δ of a cubic with three distinct roots in 𝔽_p is a square exactly when
        // p ≡ 1 (mod 3) — the fact the two rows rest on, and −3 says the same thing — and
        // a multiple root makes it zero, in either row.
        let mut rng = Lcg(0xDE17A);
        for p in [5u64, 7, 11, 13, 17, 19, 23, 31, 97, 1_000_000_007] {
            let big_p = UBig::from(p);
            let ring = ConstDivisor::new(big_p.clone());
            assert_eq!(ring.reduce(p - 3).sqrt().is_some(), p % 3 == 1);
            for _ in 0..12 {
                let f = product::<Reduced>(&&ring, &big_p, &random_roots(&big_p, 3, &mut rng));
                let (big_p_of_t, big_q, _) = depress_cubic(f.coeffs(), &&ring).unwrap();
                let delta = cardano_discriminant(&big_p_of_t, &big_q, &&ring).unwrap();
                assert_eq!(delta.sqrt().is_some(), p % 3 == 1);
            }
            let a = UBig::from(rng.below(p));
            let f = product::<Reduced>(&&ring, &big_p, &[a.clone(), a.clone(), a.clone()]);
            let (big_p_of_t, big_q, _) = depress_cubic(f.coeffs(), &&ring).unwrap();
            assert!(
                cardano_discriminant(&big_p_of_t, &big_q, &&ring)
                    .unwrap()
                    .is_zero()
            );
        }
    }

    #[test]
    fn repeated_roots_and_inseparable_inputs() {
        // (x − a)^k at every degree up to nine, and mixed multiplicities: the distinct
        // roots, once each, in the all-roots answer.
        let mut rng = Lcg(0xBEEF);
        for p in [7u64, 13, 97, 1_000_000_007] {
            let big_p = UBig::from(p);
            let ring = ConstDivisor::new(big_p.clone());
            for k in 1..=9usize {
                let a = UBig::from(rng.below(p));
                let f = product::<Reduced>(&&ring, &big_p, std::slice::from_ref(&a)).pow(k);
                check(&f, std::slice::from_ref(&a), true, rng.next());
            }
            for multiplicities in [&[2usize, 1][..], &[3, 2], &[1, 2, 3], &[4, 5]] {
                let mut distinct = random_roots(&big_p, multiplicities.len(), &mut rng);
                distinct.sort();
                let roots: Vec<UBig> = distinct
                    .iter()
                    .zip(multiplicities.iter())
                    .flat_map(|(r, &k)| std::iter::repeat_n(r.clone(), k))
                    .collect();
                check(
                    &product::<Reduced>(&&ring, &big_p, &roots),
                    &distinct,
                    true,
                    rng.next(),
                );
            }
        }
        // Inseparable: x^p − a = (x − a)^p, so f′ = 0 and the only root is a — over the
        // characteristics without formulas (2, 3) and at the degrees that go random (5, 7).
        for (p, degree) in [(2u64, 2usize), (3, 3), (5, 5), (7, 7)] {
            let ring = ConstDivisor::new(UBig::from(p));
            for a in 0..p {
                let f = PolyInCtx::<Reduced>::monomial(&ring, degree)
                    .add_scalar(&ring.reduce((p - a) % p));
                check(&f, &[UBig::from(a)], true, 7);
            }
        }
    }

    #[test]
    fn lying_callers_get_the_exact_answer() {
        // Degrees ≥ 5 without a complete split: the random splitting cannot split what does
        // not split, its budget runs out, and the exact engine answers — `None` from the
        // all-roots engine, a true root from the single-root one.
        let mut rng = Lcg(0x11E);
        let moduli = [
            UBig::from(1_000_000_007u32),
            UBig::from(2305843009213693951u64),
            PRIMES_MOD_9[1].1.parse().unwrap(),
            PRIMES_MOD_9[4].1.parse().unwrap(),
        ];
        for p in &moduli {
            let ring = ConstDivisor::new(p.clone());
            // The production budget through degree 7 where its cost is small; four draws
            // and degrees through 9 at 128 bits — the same routes at a debug-build price.
            let (budget, max_degree) = if p.bit_len() <= 64 {
                (SPLIT_TRY_BUDGET, 7)
            } else {
                (4, 9)
            };
            // Irreducible: no root at all — and the random route alone must agree to give
            // up (checked where its full budget is affordable).
            for degree in [5usize, max_degree] {
                let f = irreducible(&ring, p, degree, &mut rng);
                if p.bit_len() <= 32 {
                    let mut split_rng = rng.next();
                    assert!(
                        random_split(&f, p, Want::All, &mut split_rng, SPLIT_TRY_BUDGET)
                            .unwrap()
                            .is_none()
                    );
                }
                check_with(&f, &[], false, rng.next(), budget);
            }
            // Partial splits: linear factors times an irreducible quadratic, cubic, quartic.
            for degree in 5..=max_degree {
                for d in 2..=4usize {
                    let mut sorted = random_roots(p, degree - d, &mut rng);
                    sorted.sort();
                    let f = product::<Reduced>(&&ring, p, &sorted)
                        .mul(&irreducible(&ring, p, d, &mut rng));
                    if p.bit_len() <= 32 {
                        let mut split_rng = rng.next();
                        assert!(
                            random_split(&f, p, Want::All, &mut split_rng, SPLIT_TRY_BUDGET)
                                .unwrap()
                                .is_none()
                        );
                    }
                    check_with(&f, &sorted, false, rng.next(), budget);
                }
            }
        }
    }

    #[test]
    fn a_spent_budget_falls_back_to_the_exact_engine() {
        // With no draws at all every degree ≥ 5 is the exact engine's, and the answers are
        // the splitting battery's own.
        let p = UBig::from(1_000_000_007u32);
        let ring = ConstDivisor::new(p.clone());
        let mut rng = Lcg(0xB0D6E7);
        for degree in [5usize, 9] {
            let mut sorted = random_roots(&p, degree, &mut rng);
            sorted.sort();
            let f = product::<Reduced>(&&ring, &p, &sorted);
            let all = f.split_roots_with_budget(Want::All, rng.next(), 0).unwrap();
            assert_eq!(residues(all), Some(sorted.clone()));
            let one = f.split_roots_with_budget(Want::One, rng.next(), 0).unwrap();
            assert!(
                one.is_some_and(|roots| roots.iter().any(|r| sorted.contains(&r.residue_ubig())))
            );
        }
    }

    #[test]
    fn synthetic_division_is_division_without_inversion() {
        // Over 𝔽₁₃ and over ℤ/15 and ℤ/45: dividing by x − r succeeds exactly when r is a
        // root — long division by the same factor says so, and gives the same quotient —
        // and then the quotient multiplies back to the polynomial, with no inversion
        // anywhere, which is why the composite rings are on the list.
        let mut rng = Lcg(0x5D1717);
        for m in [13u64, 15, 45] {
            let ring = ConstDivisor::new(UBig::from(m));
            for _ in 0..24 {
                let degree = 1 + rng.below(6) as usize;
                let mut coeffs: Vec<Reduced> =
                    (0..degree).map(|_| ring.reduce(rng.below(m))).collect();
                coeffs.push(ring.reduce(1));
                let f = PolyInCtx::from_vec(&ring, coeffs);
                for r in 0..m {
                    let mut coeffs = f.coeffs().to_vec();
                    let divided = divide_out_root(&mut coeffs, &ring.reduce(r));
                    assert_eq!(
                        divided,
                        f.eval(&ring.reduce(r)).is_zero(),
                        "m = {m}, r = {r}"
                    );
                    let linear = PolyInCtx::from_vec(
                        &ring,
                        vec![ring.reduce((m - r % m) % m), ring.reduce(1)],
                    );
                    let (long, rem) = f.div_rem(&linear).unwrap();
                    assert_eq!(rem.is_zero(), divided, "m = {m}, r = {r}");
                    if !divided {
                        // A failed division leaves the polynomial exactly as it was.
                        assert_eq!(coeffs, f.coeffs(), "m = {m}, r = {r}");
                    } else {
                        let quot = PolyInCtx::from_vec(&ring, coeffs);
                        assert_eq!(quot, long, "m = {m}, r = {r}");
                        assert_eq!(quot.mul(&linear), f, "m = {m}, r = {r}");
                    }
                }
            }
        }
    }

    /// Both engines on one polynomial over a ring that need not be a field: whatever route
    /// the coefficients send it down, a root that comes back evaluates to zero, and an
    /// all-roots answer divides the polynomial down to a constant.
    fn check_composite<'a>(f: &PolyInCtx<Reduced<'a>>, seed: u64, budget: usize) {
        if let Ok(Some(roots)) = f.split_roots_with_budget(Want::All, seed, budget) {
            let ring: &'a ConstDivisor = f.ctx();
            let mut rest = f.monic().ok();
            for r in &roots {
                assert!(f.eval(r).is_zero());
                let linear = PolyInCtx::from_vec(ring, vec![-r.clone(), ring.reduce(1)]);
                while let Some(g) = rest
                    .as_ref()
                    .filter(|g| g.degree().is_some_and(|d| d > 0))
                    .and_then(|g| g.div_exact(&linear).ok().flatten())
                {
                    rest = Some(g);
                }
            }
            assert!(
                rest.is_some_and(|g| g.degree() == Some(0)),
                "the roots do not exhaust the polynomial"
            );
        }
        if let Ok(Some(roots)) = f.split_roots_with_budget(Want::One, seed, budget) {
            assert!(f.eval(&roots[0]).is_zero());
        }
    }

    #[test]
    fn composite_moduli_never_yield_a_false_root() {
        // The public surface is certified and never gets here; the engines on a raw
        // PolyInCtx can. An odd square, products of two and three primes, and the
        // semiprime (2¹²⁷ − 1)(2⁶¹ − 1): products of linear factors and random polynomials
        // alike.
        let semiprime =
            (UBig::from(2u8).pow(127) - UBig::ONE) * (UBig::from(2u8).pow(61) - UBig::ONE);
        let moduli = [
            UBig::from(15u8),
            UBig::from(45u8),
            UBig::from(91u8),
            UBig::from(10403u32),
            UBig::from(289u16),
            semiprime,
        ];
        let mut rng = Lcg(0xC0D9);
        for n in &moduli {
            let ring = ConstDivisor::new(n.clone());
            // The production budget for the word-sized moduli, two draws for the semiprime.
            let budget = if n.bit_len() <= 64 {
                SPLIT_TRY_BUDGET
            } else {
                2
            };
            for degree in 1..=8usize {
                for _ in 0..4 {
                    let roots = (0..degree)
                        .map(|_| random_below(n, &mut rng))
                        .collect::<Vec<_>>();
                    check_composite(&product::<Reduced>(&&ring, n, &roots), rng.next(), budget);
                    let coeffs = (0..=degree)
                        .map(|_| ring.reduce(random_below(n, &mut rng)))
                        .collect();
                    check_composite(&PolyInCtx::from_vec(&ring, coeffs), rng.next(), budget);
                }
            }
        }
    }

    #[test]
    fn zero_polynomial_constants_and_linears() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        let zero = PolyInCtx::<Reduced>::zero(&ring);
        assert!(std::panic::catch_unwind(|| zero.roots_split_seeded(1)).is_err());
        assert!(std::panic::catch_unwind(|| zero.root_split_seeded(1)).is_err());

        // A constant has no roots and splits for having none: the empty list, and no root.
        let five = PolyInCtx::constant(&ring, ring.reduce(5));
        assert_eq!(residues(five.roots_split_seeded(1).unwrap()), Some(vec![]));
        assert_eq!(five.root_split_seeded(1).unwrap(), None);

        // 3x + 2 over 𝔽₇ has the root −2·3⁻¹ ≡ 4.
        let lin = PolyInCtx::from_vec(&ring, vec![ring.reduce(2), ring.reduce(3)]);
        assert_eq!(
            lin.roots_split_seeded(1)
                .unwrap()
                .map(|roots| roots.iter().map(|r| r.residue()).collect::<Vec<_>>()),
            Some(vec![UBig::from(4u8)])
        );
        assert_eq!(
            lin.root_split_seeded(1).unwrap().map(|r| r.residue()),
            Some(UBig::from(4u8))
        );
    }
}
