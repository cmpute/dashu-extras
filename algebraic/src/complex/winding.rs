//! The winding-number certificate: the exact 2D counting primitive —
//! *how many roots of `f` lie in this rational-cornered rectangle?*
//!
//! The argument principle: the count is the winding number of `f` along the
//! counterclockwise boundary, `(1/2π)·Δarg f(∂B)`. The per-edge argument change is
//! not by itself a rational-data quantity, but the **total** around the closed curve
//! reduces to Cauchy indices: each boundary crossing of the imaginary axis by the
//! image curve contributes to the Cauchy index of `Im f(z(t)) / Re f(z(t))` along the
//! edge, and a closed curve winding `w` times crosses the full imaginary axis `2w`
//! times counterclockwise — hence
//!
//! ```text
//! count_roots(f, B) = −(1/2) · Σ_edges IC(B_e/A_e)     (edges traversed CCW)
//! ```
//!
//! with `A_e, B_e ∈ ℚ[t]` the real/imaginary parts of `f` substituted along the edge
//! `z(t) = p + t·(q − p)`, `t ∈ [0, 1]`, and the Cauchy index computed exactly as the
//! variation drop `V(0⁺) − V(1⁻)` of the **generalized Sturm chain** of the pair —
//! the sign-corrected pseudo-PRS started `(A, B)`, evaluated at one-sided limits at
//! the rational parameters 0 and 1 (the same chain discipline as `dashu-poly`'s
//! [`SturmSequence`](dashu_poly::SturmSequence)).
//!
//! **Degeneracy discipline.** The identity needs the corner images off both danger
//! sets, and the boundary root-free. The certificate detects all violations and
//! reports [`Winding::Degenerate`] — the caller retries on refined/offset corners
//! (roots and the finitely many offending corner positions are a discrete set, so
//! the retries terminate):
//!
//! - `f(corner) = 0` — a root at a corner (the winding is undefined);
//! - `Re f(corner) = 0` — a corner image on the imaginary axis: the crossing at the
//!   corner is shared between two edges and drops out of both open-interval Cauchy
//!   indices (the classic failure of the naive formula, e.g. `f = z²` on `[-1,1]²`
//!   where every corner maps onto the imaginary axis and the naive sum returns 0
//!   instead of −4);
//! - `A_e ≡ 0` on an edge — the edge maps into the imaginary axis (infinitely many
//!   crossings);
//! - the pair gcd `gcd(A_e, B_e)` has a root in `(0, 1)` — a root of `f` strictly
//!   inside an edge.
//!
//! Corner images on the *real* axis (`Im f(corner) = 0`) are fine: they are not
//! imaginary-axis crossings, and zeros of interior chain members never change the
//! variation count (their chain neighbors have opposite signs there).
//!
//! The count is **with multiplicity** (the argument principle counts zeros with
//! multiplicity). The crate's certificates run on irreducible — hence squarefree —
//! polynomials, where multiplicity is 1 everywhere.

use dashu_base::Gcd;
use dashu_base::Sign;
use dashu_int::{IBig, UBig};
use dashu_poly::IntPoly;
use dashu_ratio::RBig;

/// The outcome of a winding-certificate query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Winding {
    /// The exact number of roots of `f` in the closed rectangle (with multiplicity),
    /// all of them strictly inside (the boundary is certified root-free).
    Count(usize),
    /// A degeneracy condition holds; retry on refined corners.
    Degenerate,
}

/// A rational complex value (a ℚ[i] element), as a coordinate pair.
pub(crate) type QPoint = (RBig, RBig);

/// Complex product of ℚ[i] elements.
pub(crate) fn qmul(a: &QPoint, b: &QPoint) -> QPoint {
    (&a.0 * &b.0 - &a.1 * &b.1, &a.0 * &b.1 + &a.1 * &b.0)
}

/// Exact evaluation `f(p)` at a ℚ[i] point by Horner (the corner check).
pub(crate) fn eval_qpoint(f: &IntPoly, p: &QPoint) -> QPoint {
    let mut acc: QPoint = (RBig::ZERO, RBig::ZERO);
    for c in f.coeffs().iter().rev() {
        acc = qmul(&acc, p);
        acc.0 += RBig::from(c.clone());
    }
    acc
}

/// The real/imaginary parts of `f(p + t·(q − p))` as ℤ[t] polynomials — each scaled
/// by its own positive common denominator (independent positive scalings of the pair
/// are invisible to the chain's sign data).
pub(crate) fn edge_polys(f: &IntPoly, p: &QPoint, q: &QPoint) -> (IntPoly, IntPoly) {
    let d: QPoint = (&q.0 - &p.0, &q.1 - &p.1);
    // Horner in t with ℚ[i] coefficients: acc ← acc·(p + t·d) + c over the reversed
    // coefficient view; the linear multiply is a two-term convolution per column.
    let mut acc: Vec<QPoint> = Vec::new();
    for c in f.coeffs().iter().rev() {
        let mut out: Vec<QPoint> = Vec::with_capacity(acc.len() + 1);
        for k in 0..=acc.len() {
            // coefficient of t^k: acc[k]·p + acc[k−1]·d
            let mut term = match acc.get(k) {
                Some(a) => qmul(a, p),
                None => (RBig::ZERO, RBig::ZERO),
            };
            if k > 0 {
                let t = qmul(&acc[k - 1], &d);
                term.0 += t.0;
                term.1 += t.1;
            }
            out.push(term);
        }
        acc = out;
        if acc.is_empty() {
            acc.push((RBig::from(c.clone()), RBig::ZERO));
        } else {
            acc[0].0 += RBig::from(c.clone());
        }
    }
    // Split into re/im columns and clear denominators independently.
    // Clear denominators by least common multiple, not the product: corner
    // coordinates are dyadic-style rationals whose exponents differ, and the
    // product inflates a degree-n edge's coefficients by the exponent sum where the
    // lcm needs only the maximum — the pair-PRS chains downstream amplify the
    // difference degree-fold.
    let scale_clear = |cols: Vec<RBig>| -> Vec<IBig> {
        let mut scale = UBig::ONE;
        for c in &cols {
            let d = c.denominator();
            let g = scale.clone().gcd(d);
            scale = &scale / &g * d;
        }
        let scale = &scale;
        cols.iter()
            .map(|c| c.numerator() * IBig::from(scale / c.denominator()))
            .collect()
    };
    let re: Vec<RBig> = acc.iter().map(|a| a.0.clone()).collect();
    let im: Vec<RBig> = acc.iter().map(|a| a.1.clone()).collect();
    (
        IntPoly::from_vec(scale_clear(re)),
        IntPoly::from_vec(scale_clear(im)),
    )
}

/// The sign of `p` at `x`, or — when `x` is a root of `p` — the one-sided limit
/// (derivative descent, as `dashu-poly`'s private `sign_limit`).
fn sign_limit(p: &IntPoly, x: &RBig, from_left: bool) -> Sign {
    let mut q = p.clone();
    let mut k = 0u32;
    loop {
        let v = q.eval_generic(x, RBig::ZERO, |acc, c| acc + RBig::from(c.clone()));
        if !v.is_zero() {
            let s = v.sign();
            return if from_left && k % 2 == 1 {
                match s {
                    Sign::Positive => Sign::Negative,
                    Sign::Negative => Sign::Positive,
                }
            } else {
                s
            };
        }
        q = q.derivative();
        k += 1;
        // Unreachable for nonzero p: derivatives of a nonzero polynomial only reach
        // zero after exhausting its degree, by which point the value is a nonzero
        // constant.
        debug_assert!(!q.is_zero());
    }
}

/// Sign variations of a sign sequence (adjacent pairs with opposite signs).
fn variations(signs: &[Sign]) -> usize {
    signs.windows(2).filter(|w| w[0] != w[1]).count()
}

/// The generalized Sturm chain of the pair `(a, b)` — `[a, b, …]` with each next
/// element a *positive* multiple of `−(prev mod cur)` (the pseudo-PRS, sign-corrected
/// by Collins' `δ` and primitive-normalized keeping the recurrence's sign — the
/// [`SturmSequence`](dashu_poly::SturmSequence) construction verbatim, started on an
/// arbitrary pair instead of `(f, f′)`).
fn pair_chain(a: &IntPoly, b: &IntPoly) -> Vec<IntPoly> {
    let mut chain = vec![a.clone()];
    let mut prev = a.clone();
    let mut cur = b.clone();
    while !cur.is_zero() {
        chain.push(cur.clone());
        let (_, rem, delta) = prev.pseudo_divrem(&cur);
        // prem = δ·(prev mod cur); the ideal next element is −(prev mod cur), so ±rem
        // (by the sign of δ) is a positive multiple of it.
        let raw = if delta.sign() == Sign::Positive {
            rem.neg()
        } else {
            rem
        };
        if raw.is_zero() {
            break; // cur divides prev: cur ~ gcd(a, b) is the last element
        }
        // Primitive-normalize by |content| only — rescaling to a positive leading
        // coefficient would flip the element's sign where the lc is negative.
        let mut next = raw.clone().into_primitive_part();
        if raw.lc().expect("nonzero").sign() == Sign::Negative {
            next = next.neg();
        }
        prev = cur;
        cur = next;
    }
    chain
}

/// The exact number of roots of `f` in the closed rectangle
/// `[re_lo, re_hi] × [im_lo, im_hi]` (with multiplicity), or [`Winding::Degenerate`]
/// on a degeneracy — the caller retries on refined corners.
///
/// Requires a positive-area rectangle (both sides nondegenerate).
pub(crate) fn count_roots(
    f: &IntPoly,
    re_lo: &RBig,
    re_hi: &RBig,
    im_lo: &RBig,
    im_hi: &RBig,
) -> Winding {
    debug_assert!(
        re_lo < re_hi && im_lo < im_hi,
        "positive-area rectangle required"
    );
    debug_assert!(!f.is_zero());

    let c1 = (re_lo.clone(), im_lo.clone());
    let c2 = (re_hi.clone(), im_lo.clone());
    let c3 = (re_hi.clone(), im_hi.clone());
    let c4 = (re_lo.clone(), im_hi.clone());

    // Corner discipline: no root at a corner, no corner image on the imaginary axis.
    for corner in [&c1, &c2, &c3, &c4] {
        let v = eval_qpoint(f, corner);
        if v.0.is_zero() && v.1.is_zero() {
            return Winding::Degenerate; // a root at a corner
        }
        if v.0.is_zero() {
            return Winding::Degenerate; // corner image on the imaginary axis
        }
    }

    // Four counterclockwise edges; the Cauchy index per edge.
    let mut total: i64 = 0;
    for (p, q) in [(&c1, &c2), (&c2, &c3), (&c3, &c4), (&c4, &c1)] {
        let (a, b) = edge_polys(f, p, q);
        if a.is_zero() {
            return Winding::Degenerate; // the edge maps into the imaginary axis
        }
        let chain = if b.is_zero() {
            // The edge maps into the real axis: no crossings at all (IC = 0); only the
            // boundary-root check remains, via the degenerate chain [A] — gcd(A, 0)=A.
            vec![a.clone()]
        } else {
            pair_chain(&a, &b)
        };
        // Boundary-root check: the last chain member is a positive multiple of
        // gcd(A, B); a root of it in (0, 1) is a common zero — a root of f on the edge.
        if let Some(g) = chain.last() {
            if g.degree().is_some_and(|d| d >= 1) && g.count_real_roots(&RBig::ZERO, &RBig::ONE) > 0
            {
                return Winding::Degenerate;
            }
        }
        let signs_left: Vec<Sign> = chain
            .iter()
            .map(|m| sign_limit(m, &RBig::ZERO, false))
            .collect();
        let signs_right: Vec<Sign> = chain
            .iter()
            .map(|m| sign_limit(m, &RBig::ONE, true))
            .collect();
        let ic = variations(&signs_left) as i64 - variations(&signs_right) as i64;
        total += ic;
    }

    debug_assert!(
        total % 2 == 0 && total <= 0,
        "impossible winding sum {total}"
    );
    Winding::Count(((-total) / 2) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn r(x: i64) -> RBig {
        RBig::from(x)
    }

    fn count(f: &IntPoly, re: (i64, i64), im: (i64, i64)) -> Winding {
        count_roots(f, &r(re.0), &r(re.1), &r(im.0), &r(im.1))
    }

    #[test]
    fn winding_counts_the_classic_tables() {
        // f = z: the boundary curve is the box itself; one root iff 0 is inside.
        let z = ip(&[0, 1]);
        assert_eq!(count(&z, (-1, 1), (-1, 1)), Winding::Count(1));
        assert_eq!(count(&z, (1, 2), (1, 2)), Winding::Count(0));
        // Asymmetric containing boxes (the hand-worked tables of the design notes).
        assert_eq!(count(&z, (-2, 1), (-1, 1)), Winding::Count(1));
        assert_eq!(count(&z, (-2, 1), (-1, 2)), Winding::Count(1));

        // f = z²: the double root at 0 counts twice (multiplicity semantics). A
        // corner-flush box is degenerate here (see the degeneracy test); the split
        // box [−1,1]×[−1/2,1/2] contains 0 with clean corners.
        let z2 = ip(&[0, 0, 1]);
        assert_eq!(count(&z2, (-1, 1), (-1, 1)), Winding::Degenerate);
        assert_eq!(
            count_roots(&z2, &r(-1), &r(1), &rbig!(-1 / 2), &rbig!(1 / 2)),
            Winding::Count(2)
        );

        // f = z³: the triple root at 0 counts three times.
        let z3 = ip(&[0, 0, 0, 1]);
        assert_eq!(count(&z3, (-1, 1), (-1, 1)), Winding::Count(3));

        // f = z² + 1: roots ±i. The hand-checked box isolating i alone.
        let zp1 = ip(&[1, 0, 1]);
        assert_eq!(count(&zp1, (-1, 1), (0, 2)), Winding::Count(1));
        assert_eq!(count(&zp1, (-1, 1), (-2, 2)), Winding::Count(2));
        // The lower half isolates −i. A root-free box must clear i's axis too: the
        // naive [0,2]×[0,2] carries i on its left edge and is (correctly) degenerate.
        assert_eq!(count(&zp1, (-1, 1), (-2, 0)), Winding::Count(1));
        assert_eq!(count(&zp1, (0, 2), (0, 2)), Winding::Degenerate);
        assert_eq!(
            count_roots(&zp1, &rbig!(1 / 2), &r(2), &r(0), &r(2)),
            Winding::Count(0)
        );
    }

    #[test]
    fn winding_counts_quadrant_tables() {
        // x⁴ + 1: the four roots e^{i(2k+1)π/4}, one per quadrant.
        let q = ip(&[1, 0, 0, 0, 1]);
        assert_eq!(count(&q, (0, 2), (0, 2)), Winding::Count(1));
        assert_eq!(count(&q, (-2, 0), (0, 2)), Winding::Count(1));
        assert_eq!(count(&q, (-2, 0), (-2, 0)), Winding::Count(1));
        assert_eq!(count(&q, (0, 2), (-2, 0)), Winding::Count(1));
        // Bands and the whole square: subdivision additivity.
        assert_eq!(count(&q, (-2, 2), (0, 2)), Winding::Count(2));
        assert_eq!(count(&q, (-2, 2), (-2, 0)), Winding::Count(2));
        assert_eq!(count(&q, (-2, 2), (-2, 2)), Winding::Count(4));
        // A half-plane strip off all roots.
        assert_eq!(count(&q, (1, 2), (-2, 2)), Winding::Count(0));

        // x⁵ − 1: 1, e^{±2πi/5}, e^{±4π/5}. cos(2π/5) ≈ 0.309, cos(4π/5) ≈ −0.809.
        let p5 = ip(&[-1, 0, 0, 0, 0, 1]);
        // 1 and the e^{±2πi/5} pair (re ≈ 0.309 > 0) live in the right half-box.
        assert_eq!(count(&p5, (0, 2), (-2, 2)), Winding::Count(3));
        // [−1,1]×[0,2] would carry z = 1 on a corner — lift the bottom edge.
        assert_eq!(
            count_roots(&p5, &r(-1), &r(1), &rbig!(1 / 2), &r(2)),
            Winding::Count(2)
        ); // both upper
        assert_eq!(
            count_roots(&p5, &r(-1), &r(0), &rbig!(1 / 2), &r(2)),
            Winding::Count(1)
        ); // only 4π/5
        // The tight right band holds z = 1 alone (the pair has |im| ≈ 0.951 > 1/2).
        assert_eq!(
            count_roots(&p5, &r(0), &r(2), &rbig!(-1 / 2), &rbig!(1 / 2)),
            Winding::Count(1)
        );
    }

    #[test]
    fn winding_detects_the_degeneracies() {
        let z = ip(&[0, 1]);
        // A root at a corner: 0 = (0, 0).
        assert_eq!(count(&z, (0, 1), (0, 1)), Winding::Degenerate);
        // A root strictly inside an edge: i on the bottom edge y = 1 of z² + 1.
        let zp1 = ip(&[1, 0, 1]);
        assert_eq!(count(&zp1, (-1, 1), (1, 2)), Winding::Degenerate);
        // Corner image on the imaginary axis, no root anywhere near: f = z with a box
        // flush against the imaginary axis.
        assert_eq!(count(&z, (0, 1), (1, 2)), Winding::Degenerate);
        // An edge mapping into the imaginary axis: f = z³ with the left edge on x = 0
        // (Re((iy)³) ≡ 0) — the corner checks fire first here, the A ≡ 0 branch is the
        // belt-and-braces backstop of the same discipline.
        let z3 = ip(&[0, 0, 0, 1]);
        assert_eq!(count(&z3, (0, 1), (-1, 1)), Winding::Degenerate);
    }

    #[test]
    fn corner_images_on_the_real_axis_are_fine() {
        // f = z on [1,2]×[0,1]: the corners (1,0) and (2,0) map onto the real axis —
        // allowed (the hand-worked table: all four edges contribute Cauchy index 0).
        let z = ip(&[0, 1]);
        assert_eq!(count(&z, (1, 2), (0, 1)), Winding::Count(0));
        // Real-axis edges (B ≡ 0) through non-roots: still exact.
        assert_eq!(count(&z, (1, 2), (-1, 1)), Winding::Count(0));
        // x⁴ + 1 roots sit strictly off the axes, so a quadrant box flush against
        // both axes still counts one root.
        let q = ip(&[1, 0, 0, 0, 1]);
        assert_eq!(count(&q, (0, 2), (0, 2)), Winding::Count(1));
    }

    #[test]
    fn multiplicity_counts() {
        // (z − 1)²: the certificate counts 2 around the double root; the boxes keep
        // their corner images off the imaginary axis (Re((z−1)²) = (x−1)² − y²).
        let sq = ip(&[-1, 1]).pow(2);
        assert_eq!(
            count_roots(&sq, &rbig!(1 / 2), &r(2), &rbig!(-1 / 3), &rbig!(1 / 3)),
            Winding::Count(2)
        );
        assert_eq!(
            count_roots(&sq, &r(-2), &r(-1), &rbig!(-1 / 3), &rbig!(1 / 3)),
            Winding::Count(0)
        );
    }

    #[test]
    fn fractional_corners_work() {
        // z² + 1 with fractional corners: i = (0, 1) isolated in the left-top box.
        let zp1 = ip(&[1, 0, 1]);
        assert_eq!(
            count_roots(
                &zp1,
                &rbig!(-1 / 2),
                &rbig!(1 / 2),
                &rbig!(1 / 2),
                &rbig!(3 / 2)
            ),
            Winding::Count(1)
        );
        // x⁴ + 1: the tight box around e^{iπ/4} = (√2/2, √2/2) ≈ (0.707, 0.707).
        let q = ip(&[1, 0, 0, 0, 1]);
        assert_eq!(
            count_roots(
                &q,
                &rbig!(6 / 10),
                &rbig!(8 / 10),
                &rbig!(6 / 10),
                &rbig!(8 / 10)
            ),
            Winding::Count(1)
        );
        // …and the whole Cauchy square still holds all four.
        assert_eq!(
            count_roots(
                &q,
                &rbig!(-8 / 10),
                &rbig!(8 / 10),
                &rbig!(-8 / 10),
                &rbig!(8 / 10)
            ),
            Winding::Count(4)
        );
    }

    /// Numeric cross-check: `dashu-poly`'s Durand–Kerner `roots_complex` against the
    /// exact certificate, on a grid of boxes — wherever the numeric roots are
    /// conclusive (no root within tolerance of a box boundary), the counts must agree.
    #[test]
    fn winding_matches_durand_kerner() {
        use dashu_cmplx::CBig;
        use dashu_float::round::mode::HalfEven;
        use dashu_poly::Poly;

        type C = CBig<HalfEven, 2>;
        let lift = |f: &IntPoly| -> Poly<C> { f.iter().map(|c| C::from(c.clone())).collect() };

        for f in [
            ip(&[1, 0, 0, 0, 1]),     // x⁴ + 1
            ip(&[-1, 0, 0, 0, 0, 1]), // x⁵ − 1
            ip(&[-2, 0, 0, 1]),       // x³ − 2
            ip(&[2, 0, -2, 0, 1]),    // x⁴ − 2x² + 2
            ip(&[1, -1, 1]),          // x² − x + 1
            ip(&[-6, 0, 0, 0, 1]),    // x⁴ − 6
        ] {
            let numeric: Vec<(f64, f64)> = lift(&f)
                .roots_complex(160, 128)
                .into_iter()
                .map(|z| {
                    let (re, im) = z.into_parts();
                    (re.to_f64().value(), im.to_f64().value())
                })
                .collect();

            // A 4×4 grid over [-2, 2]². Boxes whose boundary passes within tolerance
            // of a numeric root are inconclusive and skipped; degenerate boxes (a
            // corner on the Re f = 0 curve, say) are skipped too — the exact layer
            // retries elsewhere by design.
            let grid: Vec<i64> = vec![-2, -1, 0, 1, 2];
            for i in 0..4 {
                for j in 0..4 {
                    let (x0, x1) = (grid[i], grid[i + 1]);
                    let (y0, y1) = (grid[j], grid[j + 1]);
                    let near_boundary = numeric.iter().any(|&(x, y)| {
                        (x - x0 as f64).abs() < 1e-4
                            || (x - x1 as f64).abs() < 1e-4
                            || (y - y0 as f64).abs() < 1e-4
                            || (y - y1 as f64).abs() < 1e-4
                    });
                    if near_boundary {
                        continue;
                    }
                    let expected = numeric
                        .iter()
                        .filter(|&&(x, y)| {
                            x > x0 as f64 && x < x1 as f64 && y > y0 as f64 && y < y1 as f64
                        })
                        .count();
                    match count(&f, (x0, x1), (y0, y1)) {
                        Winding::Count(n) => {
                            assert_eq!(n, expected, "f = {f:?} on [{x0},{x1}]×[{y0},{y1}]")
                        }
                        Winding::Degenerate => {}
                    }
                }
            }
        }
    }

    /// A deterministic coefficient stream (the house LCG over small signed values).
    struct Seed(u64);
    impl Seed {
        fn next(&mut self) -> i64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (self.0 >> 33) % 15;
            (bits as i64) - 7 // −7..=7
        }
    }

    #[test]
    fn seeded_random_polynomials_match_durand_kerner() {
        use dashu_cmplx::CBig;
        use dashu_float::round::mode::HalfEven;
        use dashu_poly::Poly;

        type C = CBig<HalfEven, 2>;
        let lift = |f: &IntPoly| -> Poly<C> { f.iter().map(|c| C::from(c.clone())).collect() };

        let mut seed = Seed(0x5EED_C101);
        let mut checked = 0usize;
        for _ in 0..8 {
            let deg = 2 + (seed.next().unsigned_abs() as usize) % 4; // 2..=5
            let coeffs: Vec<IBig> = (0..=deg).map(|_| IBig::from(seed.next())).collect();
            let f = IntPoly::from_vec(coeffs);
            if f.is_zero() || f.degree() == Some(0) {
                continue;
            }
            let numeric: Vec<(f64, f64)> = lift(&f)
                .roots_complex(160, 128)
                .into_iter()
                .map(|z| {
                    let (re, im) = z.into_parts();
                    (re.to_f64().value(), im.to_f64().value())
                })
                .collect();
            if numeric.len() != f.degree().unwrap_or(0) {
                continue; // DK didn't converge recognizably; skip this sample
            }
            for i in 0..4 {
                for j in 0..4 {
                    let (x0, x1) = (-2 + i, -1 + i);
                    let (y0, y1) = (-2 + j, -1 + j);
                    let near = numeric.iter().any(|&(x, y)| {
                        (x - x0 as f64).abs() < 1e-4
                            || (x - x1 as f64).abs() < 1e-4
                            || (y - y0 as f64).abs() < 1e-4
                            || (y - y1 as f64).abs() < 1e-4
                    });
                    if near {
                        continue;
                    }
                    let expected = numeric
                        .iter()
                        .filter(|&&(x, y)| {
                            x > x0 as f64 && x < x1 as f64 && y > y0 as f64 && y < y1 as f64
                        })
                        .count();
                    if let Winding::Count(n) = count(&f, (x0, x1), (y0, y1)) {
                        assert_eq!(n, expected, "f = {f:?} on [{x0},{x1}]×[{y0},{y1}]");
                        checked += 1;
                    }
                }
            }
        }
        assert!(
            checked >= 20,
            "the stream must exercise enough boxes ({checked})"
        );
    }
}
