//! The half-gcd — quasi-linear Euclid over the \Z/p tier.
//!
//! The classic half-gcd recursion (the engine behind the standard bignum libraries'
//! mod-p gcd), ported to owned vectors: the Euclidean quotient sequence is computed by divide &
//! conquer on the **high halves**, halving the problem per level instead of walking one
//! quotient at a time. Where the one-quotient-at-a-time chain is quadratic in the
//! degree, this is quasi-linear — the classic half-gcd win (PERF.md).
//!
//! The contract (for normalized inputs `a`, `b` with `deg a > deg b ≥ 0`, `a ≠ 0`):
//! [`hgcd_kern`] returns a 2×2 matrix `M` and the reduced pair `(A, B)` with
//!
//! - `[a; b] = M · [A; B]` — exact polynomial identities,
//! - `2·deg A ≥ deg a > 2·deg B` — the half point of the remainder sequence,
//! - `det M = ±1` (`M` a product of the elementary quotient matrices `[[q, 1], [1, 0]]`).
//!
//! The recursion: (1) reduce the high halves (`a >> m`, `b >> m` for `m = len(a)/2`)
//! recursively; (2) reconstruct the full-size pair from the low halves through
//! `M⁻¹ = det(M)·adj(M)` — `x^m·A₃ + M⁻¹·(a mod x^m, b mod x^m)` follows the same
//! quotient sequence; (3) if the reconstruction overshoots the half point, one
//! correction division and a second recursion on the shifted remainders, the matrices
//! composed as `M = R·(E(q)·S)`. Below the cutoff the iterative base walks the plain
//! quotient chain, accumulating the matrix directly.
//!
//! **Where this runs and where it does not.** The engine is generic over
//! [`TryField`](crate::ring::TryField) — ℤ/n coefficients through the probed
//! inversions, the same `Result` discipline as the rest of the in-ctx tier. Two
//! measured findings shape the dispatch:
//!
//! - Over ℚ the monic divisions' rational swell dominates, and the matrix bookkeeping
//!   (release, `RatPoly`: a stable **3× slower** than the classic chain at degree
//!   24–96, both swelling equally) loses — production implementations likewise clear
//!   denominators to ℤ rather than run hgcd over ℚ. The field path stays classic.
//! - Over ℤ/p (machine words, no swell) the engine wins asymptotically — but the
//!   crossover sits at degree ≈ 2048 (1.0× at 2048, 1.2× at 3072 and diverging; with
//!   the schoolbook convolution under it, it was a flat 0.3× — the packed ℤ/p
//!   multiply ([`crate::kronecker_mod`]) is what bends the curve). The remaining
//!   constant is the per-node allocation churn and the schoolbook correction
//!   divisions; `gcd_mod`/`xgcd_mod` dispatch at [`HGCD_MIN_LEN`], above the measured
//!   crossover.

use crate::add::{add_kern, sub_kern};
use crate::div::div_rem_mod_kern;
use crate::mul::mul_kern;
use crate::ring::{NonInvertible, TryField};

/// Length threshold below which the iterative base runs (tuned against release timings
/// on the ℤ/p tier).
pub(crate) const HGCD_CUTOFF: usize = 24;

/// Length threshold at which the public `gcd_mod`/`xgcd_mod` dispatch to this engine:
/// the measured crossover with the classic chain sits at degree ≈ 2048 (release,
/// Montgomery, p = 2^61 − 1: 1.0× at 2048, 1.2× at 3072, diverging beyond), so the
/// dispatch fires only where the engine demonstrably wins. The crossover is that high
/// because the correction divisions stay schoolbook — the Newton-series division
/// backlog item (PERF.md) pulls it into the practical range.
pub(crate) const HGCD_MIN_LEN: usize = 2500;

/// The half-gcd output: the transformation matrix, the reduced pair, and the
/// determinant sign.
type HgcdOut<C> = Result<(Mat<C>, Vec<C>, Vec<C>, i8), NonInvertible>;

/// The extended-gcd output: `(d, u, v)`.
type XgcdOut<C> = Result<(Vec<C>, Vec<C>, Vec<C>), NonInvertible>;

/// The 2×2 polynomial transformation matrix, rows `(m00, m01)` / `(m10, m11)`.
pub(crate) struct Mat<C> {
    m00: Vec<C>,
    m01: Vec<C>,
    m10: Vec<C>,
    m11: Vec<C>,
}

impl<C: TryField> Mat<C> {
    fn identity(ctx: &C::Ctx) -> Self {
        Mat {
            m00: vec![C::one_in(ctx)],
            m01: Vec::new(),
            m10: Vec::new(),
            m11: vec![C::one_in(ctx)],
        }
    }

    /// The classical product `self · other` (Strassen stays a tuning note — four
    /// entries, and the recursion's balance dominates).
    fn mul_mat(&self, other: &Self, ctx: &C::Ctx) -> Self {
        Mat {
            m00: addv(
                &mulv(&self.m00, &other.m00, ctx),
                &mulv(&self.m01, &other.m10, ctx),
            ),
            m01: addv(
                &mulv(&self.m00, &other.m01, ctx),
                &mulv(&self.m01, &other.m11, ctx),
            ),
            m10: addv(
                &mulv(&self.m10, &other.m00, ctx),
                &mulv(&self.m11, &other.m10, ctx),
            ),
            m11: addv(
                &mulv(&self.m10, &other.m01, ctx),
                &mulv(&self.m11, &other.m11, ctx),
            ),
        }
    }
}

// --- slice-level building blocks (normalized vectors, ascending) ---

fn trimv<C: TryField>(v: &mut Vec<C>) {
    while v.last().is_some_and(C::is_zero) {
        v.pop();
    }
}

fn mulv<C: TryField>(a: &[C], b: &[C], ctx: &C::Ctx) -> Vec<C> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    mul_kern(a, b, ctx).into_vec()
}

fn addv<C: TryField>(a: &[C], b: &[C]) -> Vec<C> {
    let mut v = add_kern(a, b).into_vec();
    trimv(&mut v);
    v
}

fn subv<C: TryField>(a: &[C], b: &[C]) -> Vec<C> {
    let mut v = sub_kern(a, b).into_vec();
    trimv(&mut v);
    v
}

/// `(quotient, normalized remainder)` of `a` by normalized `b` — the probed inversion of
/// `b`'s leading coefficient makes it fallible over composite moduli (the in-ctx tier's
/// `Result` discipline).
fn divremv<C: TryField>(a: &[C], b: &[C], ctx: &C::Ctx) -> Result<(Vec<C>, Vec<C>), NonInvertible> {
    let (q_buf, r_buf) = div_rem_mod_kern(a, b, ctx)?;
    let mut q = q_buf.into_vec();
    let mut r = r_buf.into_vec();
    trimv(&mut q);
    trimv(&mut r);
    Ok((q, r))
}

/// `sgn · v` (the sign folds of the recursion).
fn scaled<C: TryField>(v: Vec<C>, sgn: i8) -> Vec<C> {
    if sgn >= 0 {
        v
    } else {
        v.into_iter().map(|c| -c).collect()
    }
}

/// `hi·x^shift + low` with overlap added (the reconstructed lows can reach past
/// `x^shift`).
fn shift_add<C: TryField>(hi: &[C], shift: usize, low: &[C], ctx: &C::Ctx) -> Vec<C> {
    let len = (shift + hi.len()).max(low.len());
    let mut v: Vec<C> = (0..len).map(|_| C::zero_in(ctx)).collect();
    v[..low.len()].clone_from_slice(low);
    for (i, c) in hi.iter().enumerate() {
        if shift + i < low.len() {
            v[shift + i] = v[shift + i].clone() + c.clone();
        } else {
            v[shift + i] = c.clone();
        }
    }
    trimv(&mut v);
    v
}

fn shift_right<C: TryField>(v: &[C], k: usize) -> Vec<C> {
    v.get(k..).map(|s| s.to_vec()).unwrap_or_default()
}

/// The iterative base: walks the plain quotient chain down to the half point
/// `len(b) < len(a)/2 + 1`, accumulating `M` by right-multiplication with the elementary
/// matrices. Requires `len(a) > len(b) ≥ 0`.
fn hgcd_iter<C: TryField>(a: &[C], b: &[C], ctx: &C::Ctx) -> HgcdOut<C> {
    let m = a.len() / 2;
    let mut mat = Mat::identity(ctx);
    let mut aa = a.to_vec();
    let mut bb = b.to_vec();
    trimv(&mut bb);
    let mut sgn = 1i8;
    while bb.len() > m {
        let (q, r) = divremv(&aa, &bb, ctx)?;
        aa = bb;
        bb = r;
        // M ← M·[[q, 1], [1, 0]] — the first column folds the quotient in.
        let m00 = addv(&mulv(&q, &mat.m00, ctx), &mat.m01);
        let m10 = addv(&mulv(&q, &mat.m10, ctx), &mat.m11);
        mat.m01 = std::mem::replace(&mut mat.m00, m00);
        mat.m11 = std::mem::replace(&mut mat.m10, m10);
        sgn = -sgn;
    }
    Ok((mat, aa, bb, sgn))
}

/// The recursive half-gcd. Requires normalized `a`, `b` with `len(a) > len(b) ≥ 0`.
fn hgcd_rec<C: TryField>(a: &[C], b: &[C], cutoff: usize, ctx: &C::Ctx) -> HgcdOut<C> {
    let lena = a.len();
    let m = lena / 2;
    let blen = b.iter().rposition(|c| !C::is_zero(c)).map_or(0, |i| i + 1);
    if blen <= m {
        // Below the half point already: nothing to do.
        return Ok((Mat::identity(ctx), a.to_vec(), b[..blen].to_vec(), 1));
    }
    // (1) The high halves carry the quotient sequence's decisions.
    let (a0, b0) = (&a[m..], &b[m..blen]);
    let (r_mat, a3, b3, sgn_r) = if a0.len() < cutoff {
        hgcd_iter(a0, b0, ctx)?
    } else {
        hgcd_rec(a0, b0, cutoff, ctx)?
    };
    // (2) Reconstruct the full-size pair: [a; b] = R·[a₃; b₃] on the highs implies
    // R⁻¹·[a; b] = [a₃·x^m; b₃·x^m] + R⁻¹·[a mod x^m; b mod x^m], with
    // R⁻¹ = det(R)·adj(R) — the `scaled` folds are exactly that determinant.
    let (s, t) = (&a[..m], &b[..m.min(blen)]);
    let c_a = scaled(
        subv(&mulv(&r_mat.m11, s, ctx), &mulv(&r_mat.m01, t, ctx)),
        sgn_r,
    );
    let c_b = scaled(
        subv(&mulv(&r_mat.m00, t, ctx), &mulv(&r_mat.m10, s, ctx)),
        sgn_r,
    );
    let a2 = shift_add(&a3, m, &c_a, ctx);
    let b2 = shift_add(&b3, m, &c_b, ctx);
    if b2.len() < m + 1 {
        return Ok((r_mat, a2, b2, sgn_r));
    }
    // (3) Overshoot: one correction division, then recurse on the shifted remainders.
    let (q, d) = divremv(&a2, &b2, ctx)?;
    let k = 2 * m + 1 - b2.len();
    let (c0, d0) = (shift_right(&b2, k), shift_right(&d, k));
    let (s_mat, a3b, b3b, sgn_s) = if c0.len() < cutoff {
        hgcd_iter(&c0, &d0, ctx)?
    } else {
        hgcd_rec(&c0, &d0, cutoff, ctx)?
    };
    let (s_low, t_low) = (&b2[..k.min(b2.len())], &d[..k.min(d.len())]);
    let c_a2 = scaled(
        subv(&mulv(&s_mat.m11, s_low, ctx), &mulv(&s_mat.m01, t_low, ctx)),
        sgn_s,
    );
    let c_b2 = scaled(
        subv(&mulv(&s_mat.m00, t_low, ctx), &mulv(&s_mat.m10, s_low, ctx)),
        sgn_s,
    );
    let a_final = shift_add(&a3b, k, &c_a2, ctx);
    let b_final = shift_add(&b3b, k, &c_b2, ctx);
    // M = R·(E(q)·S): fold the quotient into S's first row, then compose.
    let e_s = Mat {
        m00: addv(&mulv(&q, &s_mat.m00, ctx), &s_mat.m10),
        m01: addv(&mulv(&q, &s_mat.m01, ctx), &s_mat.m11),
        m10: s_mat.m00.clone(),
        m11: s_mat.m01.clone(),
    };
    let m_total = r_mat.mul_mat(&e_s, ctx);
    Ok((m_total, a_final, b_final, -(sgn_r * sgn_s)))
}

/// The half-gcd entry (the standard shape): normalized inputs with
/// `len(a) > len(b) ≥ 0`, `a ≠ 0`; returns the matrix, the reduced pair, and the
/// determinant sign.
pub(crate) fn hgcd_kern<C: TryField>(a: &[C], b: &[C], ctx: &C::Ctx) -> HgcdOut<C> {
    if b.is_empty() {
        return Ok((Mat::identity(ctx), a.to_vec(), Vec::new(), 1));
    }
    hgcd_rec(a, b, HGCD_CUTOFF, ctx)
}

/// The full Euclidean gcd on the half-gcd engine (the standard half-gcd gcd loop),
/// matrix discarded. Requires normalized `a`, `b` with `len(a) ≥ len(b) ≥ 0`; the output
/// is normalized but not monic (the caller owns the canonical form).
pub(crate) fn gcd_hgcd<C: TryField>(
    a: &[C],
    b: &[C],
    ctx: &C::Ctx,
) -> Result<Vec<C>, NonInvertible> {
    if b.is_empty() {
        return Ok(a.to_vec());
    }
    let (_q, r) = divremv(a, b, ctx)?;
    if r.is_empty() {
        return Ok(b.to_vec());
    }
    let (_m, mut g, mut j, _) = hgcd_kern(b, &r, ctx)?;
    while !j.is_empty() {
        let (_q2, r2) = divremv(&g, &j, ctx)?;
        if r2.is_empty() {
            g = j;
            break;
        }
        if j.len() < HGCD_CUTOFF {
            // Small tail: the plain chain is cheaper than another recursion setup.
            let mut aa = j;
            let mut bb = r2;
            while !bb.is_empty() {
                let (_qq, rr) = divremv(&aa, &bb, ctx)?;
                aa = bb;
                bb = rr;
            }
            g = aa;
            break;
        }
        let (_m2, g2, j2, _) = hgcd_kern(&j, &r2, ctx)?;
        g = g2;
        j = j2;
    }
    Ok(g)
}

/// The elementary matrix `E(q) = [[q, 1], [1, 0]]` — one Euclidean step:
/// `[b·q + r; b] = E(q)·[b; r]`.
fn elem<C: TryField>(q: &[C], ctx: &C::Ctx) -> Mat<C> {
    Mat {
        m00: q.to_vec(),
        m01: vec![C::one_in(ctx)],
        m10: vec![C::one_in(ctx)],
        m11: Vec::new(),
    }
}

/// From `[f; g] = M·[d; 0]` (so `f = m00·d`, `g = m10·d`, `det M = ±1`): the cofactors
/// `(u, v) = (det·m11, −det·m01)` satisfy `u·f + v·g = det²·d = d`.
fn finish_xgcd<C: TryField>(m: Mat<C>, d: Vec<C>, ctx: &C::Ctx) -> (Vec<C>, Vec<C>, Vec<C>) {
    let det = subv(&mulv(&m.m00, &m.m11, ctx), &mulv(&m.m01, &m.m10, ctx));
    let det_is_one = det.len() == 1 && C::is_one(&det[0]);
    debug_assert!(
        det_is_one || (det.len() == 1 && det[0] == -C::one_in(ctx)),
        "the transformation matrix has determinant ±1"
    );
    let sgn = if det_is_one { 1 } else { -1 };
    (d, scaled(m.m11, sgn), scaled(m.m01, -sgn))
}

/// The extended gcd on the half-gcd engine: `(d, u, v)` with `u·f + v·g == d` up to the
/// caller's monic normalization (scale all three). Inputs normalized, not both zero.
pub(crate) fn xgcd_hgcd<C: TryField>(f: &[C], g: &[C], ctx: &C::Ctx) -> XgcdOut<C> {
    let mut total = Mat::identity(ctx);
    // Order by length; the permutation matrix carries the swap.
    let (a, b) = if f.len() >= g.len() {
        (f, g)
    } else {
        total = Mat {
            m00: Vec::new(),
            m01: vec![C::one_in(ctx)],
            m10: vec![C::one_in(ctx)],
            m11: Vec::new(),
        };
        (g, f)
    };
    if b.is_empty() {
        return Ok(finish_xgcd(total, a.to_vec(), ctx));
    }
    let (q, r) = divremv(a, b, ctx)?;
    total = total.mul_mat(&elem(&q, ctx), ctx);
    if r.is_empty() {
        return Ok(finish_xgcd(total, b.to_vec(), ctx));
    }
    let (m1, mut g_cur, mut j_cur, _) = hgcd_kern(b, &r, ctx)?;
    total = total.mul_mat(&m1, ctx);
    while !j_cur.is_empty() {
        let (q2, r2) = divremv(&g_cur, &j_cur, ctx)?;
        total = total.mul_mat(&elem(&q2, ctx), ctx);
        if r2.is_empty() {
            g_cur = j_cur;
            break;
        }
        if j_cur.len() < HGCD_CUTOFF {
            // Small tail: plain chain, one elementary matrix per step.
            let (mut aa, mut bb) = (j_cur, r2);
            while !bb.is_empty() {
                let (qq, rr) = divremv(&aa, &bb, ctx)?;
                total = total.mul_mat(&elem(&qq, ctx), ctx);
                aa = bb;
                bb = rr;
            }
            g_cur = aa;
            break;
        }
        let (m2, g2, j2, _) = hgcd_kern(&j_cur, &r2, ctx)?;
        total = total.mul_mat(&m2, ctx);
        g_cur = g2;
        j_cur = j2;
    }
    Ok(finish_xgcd(total, g_cur, ctx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poly::RatPoly;
    use dashu_ratio::RBig;

    /// The seeded coefficient stream (the house reproducibility discipline).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
        /// A small rational coefficient: an integer, or a fraction with a small
        /// denominator.
        fn coef(&mut self) -> RBig {
            let n = self.next() % 12;
            let d = self.next() % 4 + 1;
            RBig::from(n) / RBig::from(d)
        }
        /// A normalized polynomial vector of the given degree.
        fn poly(&mut self, deg: usize) -> Vec<RBig> {
            let mut v: Vec<RBig> = (0..deg).map(|_| self.coef()).collect();
            v.push(RBig::from(self.next() % 9 + 1));
            v
        }
    }

    fn as_poly(v: &[RBig]) -> RatPoly {
        v.iter().cloned().collect()
    }

    /// The monic-Euclid reference (the pre-hgcd field path, verbatim).
    fn gcd_reference(f: &RatPoly, g: &RatPoly) -> RatPoly {
        let (mut a, mut b) = (f.clone(), g.clone());
        while !b.is_zero() {
            let r = a.rem(&b);
            a = b;
            b = r;
        }
        a.monic()
    }

    #[test]
    fn hgcd_contract_battery() {
        // The three contract clauses on random pairs straddling the cutoff: the matrix
        // identities, the half-point degrees, and the ±1 determinant.
        let mut rng = Lcg(0x6CD);
        for &(da, db) in &[
            (5, 2),
            (8, 7),
            (13, 5),
            (23, 22),
            (25, 20),
            (40, 3),
            (47, 46),
            (60, 55),
        ] {
            for _ in 0..4 {
                let a = rng.poly(da);
                let b = rng.poly(db);
                let (m, av, bv, _sgn) = hgcd_kern(&a, &b, &()).unwrap();
                assert_eq!(
                    addv(&mulv(&m.m00, &av, &()), &mulv(&m.m01, &bv, &())),
                    a,
                    "{da},{db}"
                );
                assert_eq!(
                    addv(&mulv(&m.m10, &av, &()), &mulv(&m.m11, &bv, &())),
                    b,
                    "{da},{db}"
                );
                assert_eq!(
                    addv(&mulv(&m.m10, &av, &()), &mulv(&m.m11, &bv, &())),
                    b,
                    "{da},{db}"
                );
                let deg = |v: &[RBig]| v.len() as isize - 1;
                assert!(2 * deg(&av) >= deg(&a), "{da},{db}: A too small");
                assert!(deg(&a) > 2 * deg(&bv), "{da},{db}: B too large");
                let det = subv(&mulv(&m.m00, &m.m11, &()), &mulv(&m.m01, &m.m10, &()));
                assert!(det.len() == 1 && (C_det_is_unit(&det[0])), "det = {det:?}");
            }
        }
    }

    fn C_det_is_unit(c: &RBig) -> bool {
        *c == RBig::from(1) || *c == RBig::from(-1)
    }

    #[test]
    fn gcd_matches_monic_euclid() {
        // Shared factors, both orderings, degrees across and below the cutoff — the
        // ungated engine against the classic chain.
        let mut rng = Lcg(0xC0D);
        for &(dh, df, dg) in &[
            (0, 4, 3),
            (1, 6, 5),
            (3, 9, 4),
            (5, 20, 17),
            (8, 25, 16),
            (12, 30, 30),
        ] {
            for _ in 0..4 {
                let h = rng.poly(dh);
                let f0 = rng.poly(df);
                let g0 = rng.poly(dg);
                let (hf, hg0) = (
                    as_poly(&h).mul(&as_poly(&f0)),
                    as_poly(&h).mul(&as_poly(&g0)),
                );
                let f: Vec<RBig> = hf.coeffs().to_vec();
                let g: Vec<RBig> = hg0.coeffs().to_vec();
                let expect = gcd_reference(&as_poly(&f), &as_poly(&g));
                for (x, y) in [(&f, &g), (&g, &f)] {
                    let got = as_poly(&gcd_hgcd(x, y, &()).unwrap()).monic();
                    assert_eq!(got, expect, "degrees {dh}+{df}, {dh}+{dg}");
                }
            }
        }
    }

    #[test]
    fn xgcd_identity_on_large_inputs() {
        // The public xgcd dispatches to the hgcd engine above 2·HGCD_CUTOFF — verify the
        // Bézout identity and the monic form on large random pairs with a shared factor.
        let mut rng = Lcg(0xBE2);
        for _ in 0..3 {
            let h = rng.poly(20);
            let f = as_poly(&h).mul(&as_poly(&rng.poly(40)));
            let g = as_poly(&h).mul(&as_poly(&rng.poly(35)));
            let (d, u, v) = f.xgcd(&g);
            assert_eq!(u.mul(&f).add(&v.mul(&g)), d);
            assert_eq!(d.lc(), Some(&RBig::from(1)));
            // and against the classic engine's gcd
            assert_eq!(d, gcd_reference(&f, &g));
        }
    }

    #[test]
    fn degenerate_shapes() {
        // b = 0; a constant multiple; equal inputs; one dividing the other.
        let mut rng = Lcg(0xDE6);
        let a = rng.poly(30);
        assert_eq!(gcd_hgcd(&a, &[], &()).unwrap(), a);
        let scaled: Vec<RBig> = a.iter().map(|x| x * RBig::from(3)).collect();
        assert_eq!(
            as_poly(&gcd_hgcd(&a, &scaled, &()).unwrap()).monic(),
            as_poly(&a).monic()
        );
        assert_eq!(gcd_hgcd(&a, &a, &()).unwrap(), a);
        let (h, f0) = (rng.poly(6), rng.poly(14));
        let prod = as_poly(&h).mul(&as_poly(&f0));
        assert_eq!(
            as_poly(&gcd_hgcd(prod.coeffs(), &h, &()).unwrap()).monic(),
            as_poly(&h).monic()
        );
        // The xgcd degenerate shapes: one input zero.
        let (d, u, v) = xgcd_hgcd(&a, &[], &()).unwrap();
        assert_eq!((as_poly(&d), as_poly(&u), as_poly(&v)).0, as_poly(&a));
        assert!(
            as_poly(&u)
                .mul(&as_poly(&a))
                .add(&as_poly(&v))
                .eq(&as_poly(&a))
        );
    }

    #[test]
    fn determinism_double_run() {
        let mut rng = Lcg(0x05D);
        let f = rng.poly(50);
        let g = rng.poly(37);
        assert_eq!(
            gcd_hgcd(&f, &g, &()).unwrap(),
            gcd_hgcd(&f, &g, &()).unwrap()
        );
    }
}
