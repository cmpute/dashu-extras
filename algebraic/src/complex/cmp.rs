//! Computed equality and hashing: the union-certificate decision, `Hash` structural on
//! the minpoly.
//!
//! The real crate's Stage-2 amendment carries over verbatim: conjugates share one
//! canonical minimal polynomial and are different numbers, so `Eq` is *computed* (the
//! minpoly determines the value only up to conjugacy), and `Hash` hashes the
//! polynomial only — sound under computed `Eq` (equal values carry identical canonical
//! minpolys, hence equal hashes; conjugates merely collide, which `Hash` permits).
//! There is deliberately **no `Ord`**: complex numbers are unordered (the lexicographic
//! `root_of` enumeration is a convention, not an order).

use std::hash::{Hash, Hasher};

use dashu_poly::IntPoly;
use dashu_ratio::RBig;

use super::construct::Rect;
use super::number::{ComplexAlgebraic, isolates_one_root};
use super::winding::{QPoint, edge_polys};

/// Whether two rectangles are disjoint (some side's spans are).
fn disjoint(a: &Rect, b: &Rect) -> bool {
    a.re_hi < b.re_lo || b.re_hi < a.re_lo || a.im_hi < b.im_lo || b.im_hi < a.im_lo
}

/// The bounding union of two rectangles.
fn union(a: &Rect, b: &Rect) -> Rect {
    Rect {
        re_lo: a.re_lo.clone().min(b.re_lo.clone()),
        re_hi: a.re_hi.clone().max(b.re_hi.clone()),
        im_lo: a.im_lo.clone().min(b.im_lo.clone()),
        im_hi: a.im_hi.clone().max(b.im_hi.clone()),
    }
}

/// The slice polynomial of a rectangle collapsed on one side: the gcd of the Re/Im
/// parts of `f(c + i·t)` (or `f(t + i·c)`), whose real roots in the span are the
/// roots of `f` on the segment.
fn slice_gcd(f: &IntPoly, horizontal: bool, c: &RBig) -> IntPoly {
    let (p, q): (QPoint, QPoint) = if horizontal {
        ((RBig::ZERO, c.clone()), (RBig::ONE, c.clone()))
    } else {
        ((c.clone(), RBig::ZERO), (c.clone(), RBig::ONE))
    };
    let (x, y) = edge_polys(f, &p, &q);
    x.gcd(&y)
}

/// One refinement step on a rectangle of any shape, always keeping its single root of
/// `f`: positive area splits through the 2D certificate engine; a segment bisects on
/// its slice polynomial (the root stays simple there — the minpoly's roots are); a
/// point cannot shrink further.
pub(crate) fn refine_any(f: &IntPoly, rect: &Rect) -> Rect {
    if rect.re_lo == rect.re_hi && rect.im_lo == rect.im_hi {
        return rect.clone();
    }
    if rect.re_lo < rect.re_hi && rect.im_lo < rect.im_hi {
        return super::construct::refine_step(f, rect);
    }
    let mut out = rect.clone();
    if rect.im_lo == rect.im_hi {
        // horizontal at height c: bisect the re-span on the slice gcd.
        let g = slice_gcd(f, true, &rect.im_lo);
        bisect_slice(&g, &mut out.re_lo, &mut out.re_hi);
    } else {
        let g = slice_gcd(f, false, &rect.re_lo);
        bisect_slice(&g, &mut out.im_lo, &mut out.im_hi);
    }
    out
}

/// Sign-safe bisection of a span holding exactly one root of `g` (simple, so the
/// midpoint can only hit it once — and then the span collapses to the exact root).
fn bisect_slice(g: &IntPoly, lo: &mut RBig, hi: &mut RBig) {
    debug_assert!(lo < hi);
    let mid = (&*lo + &*hi) / RBig::from(2u8);
    if g.sign_at(&mid).is_none() {
        // The midpoint is the root: exact.
        *lo = mid.clone();
        *hi = mid;
        return;
    }
    if g.count_real_roots(lo, &mid) == 1 {
        *hi = mid;
    } else {
        *lo = mid;
    }
}

/// The exact same-value decision for two values sharing one canonical minimal
/// polynomial (the caller's pre-filter): refine-until-disjoint, terminated by the
/// union-certificate — overlap alone is unsound for the same reason as on the real
/// side (conjugate pairs sit in overlapping boxes of one polynomial); the union box
/// isolating exactly one root of the shared polynomial certifies *the* same root.
fn eq_exact(a: &ComplexAlgebraic, b: &ComplexAlgebraic) -> bool {
    // Point fast path: same-poly point values are equal iff the corners coincide
    // (each corner is a root of the shared polynomial).
    if a.re_lo == a.re_hi && a.im_lo == a.im_hi && b.re_lo == b.re_hi && b.im_lo == b.im_hi {
        return a.re_lo == b.re_lo && a.im_lo == b.im_lo;
    }
    let mut ra = a.rect();
    let mut rb = b.rect();
    loop {
        if disjoint(&ra, &rb) {
            return false; // different roots
        }
        let u = union(&ra, &rb);
        if u.re_lo < u.re_hi || u.im_lo < u.im_hi {
            if isolates_one_root(&a.poly, &u.re_lo, &u.re_hi, &u.im_lo, &u.im_hi) {
                return true; // the union isolates one root: the same root
            }
        } else {
            // The union degenerated to a point: both boxes are the same point.
            return true;
        }
        // Undecided: refine the box with the wider side (ties: `a`, deterministically).
        let wa = ra.re_width().max(ra.im_width());
        let wb = rb.re_width().max(rb.im_width());
        if wa >= wb {
            ra = refine_any(&a.poly, &ra);
        } else {
            rb = refine_any(&a.poly, &rb);
        }
    }
}

impl PartialEq for ComplexAlgebraic {
    fn eq(&self, other: &Self) -> bool {
        // Cheap sound pre-filter: different canonical minpolys mean different values.
        self.poly == other.poly && eq_exact(self, other)
    }
}

impl Eq for ComplexAlgebraic {}

impl Hash for ComplexAlgebraic {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.poly.hash(state);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::number::RealAlgebraic;
    use dashu_int::IBig;
    use std::collections::HashSet;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    #[test]
    fn equality_across_constructions() {
        // i by constructor vs by subdivision: same value, same hash, one set entry.
        let i0 = ComplexAlgebraic::i();
        let i1 = ComplexAlgebraic::root_of(&ip(&[1, 0, 1]), 1).unwrap();
        assert_eq!(i0, i1);
        let mut set = HashSet::new();
        set.insert(i0.clone());
        assert!(set.contains(&i1));
        set.insert(i1);
        assert_eq!(set.len(), 1);

        // Conjugates must differ (the shared-minpoly trap).
        let mi = ComplexAlgebraic::root_of(&ip(&[1, 0, 1]), 0).unwrap();
        assert_ne!(i0, mi);
        set.insert(mi);
        assert_eq!(set.len(), 2);

        // Different polynomials: pre-filtered false.
        assert_ne!(i0, ComplexAlgebraic::from((RBig::ZERO, RBig::from(2)))); // i vs 2i

        // √2 embedded vs isolated from a bigger polynomial: same minpoly, same value.
        let sqrt2 = RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap();
        let z0 = ComplexAlgebraic::from(sqrt2);
        let z1 = ComplexAlgebraic::root_of(&ip(&[-2, 0, 1]).mul(&ip(&[-7, 1])), 1).unwrap();
        assert_eq!(z0, z1);

        // Reflexivity.
        assert_eq!(i0, i0);
    }

    #[test]
    fn conjugate_pairs_and_real_segments() {
        // 1 ± i: the pair of x² − 2x + 2.
        let f = ip(&[2, -2, 1]);
        let hi = ComplexAlgebraic::root_of(&f, 1).unwrap();
        let lo = ComplexAlgebraic::root_of(&f, 0).unwrap();
        assert_ne!(hi, lo);
        assert_eq!(hi, hi.conjugate().conjugate());
        assert_ne!(hi, hi.conjugate());
        // The conjugate equals the other root.
        assert_eq!(hi.conjugate(), lo);

        // Real segments vs each other and vs points: √2 vs −√2 vs 0.
        let pos = ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap());
        let neg = ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 0).unwrap());
        assert_ne!(pos, neg);
        assert_ne!(pos, ComplexAlgebraic::zero()); // segment vs point
        assert_eq!(pos, pos.clone());
    }

    #[test]
    fn close_conjugate_pairs_separate() {
        // The 2D close-conjugate stress: the irreducible
        // 2⁸⁰x² − 2⁸¹x + (2⁸⁰ + 3) has the root pair 1 ± i·2⁻⁴⁰√3 — a 2⁻³⁹ gap.
        let big = IBig::ONE << 80usize;
        let f = IntPoly::from_vec(vec![
            big.clone() + IBig::from(3),
            -(big.clone() << 1usize),
            big,
        ]);
        let hi = ComplexAlgebraic::root_of(&f, 1).unwrap();
        let lo = ComplexAlgebraic::root_of(&f, 0).unwrap();
        assert_ne!(hi, lo);
        assert_eq!(hi, ComplexAlgebraic::root_of(&f, 1).unwrap());
        // Their exact difference through the parts: 2·2⁻⁴⁰·√3 = 2⁻³⁹√3.
        let d = &hi.im() - &lo.im();
        let expect = RealAlgebraic::root_of(&ip(&[-3, 0, 1]), 1)
            .unwrap()
            .mul_rational(&(&RBig::ONE / RBig::from(IBig::ONE << 39usize)));
        assert_eq!(d, expect);
        // And both re-parts are exactly 1.
        assert_eq!(hi.re(), RealAlgebraic::from(1));
    }

    #[test]
    fn x4_plus_1_root_identities() {
        // The four diagonal roots: each equal only to itself across reconstructions.
        let f = ip(&[1, 0, 0, 0, 1]);
        let mut roots = Vec::new();
        for k in 0..4 {
            roots.push(ComplexAlgebraic::root_of(&f, k).unwrap());
        }
        for i in 0..4 {
            for j in 0..4 {
                let same = ComplexAlgebraic::root_of(&f, i).unwrap()
                    == ComplexAlgebraic::root_of(&f, j).unwrap();
                assert_eq!(same, i == j, "roots {i} vs {j}");
            }
        }
        // Conjugation flips the im sign: k ↦ k ⊕ 1 on the diagonal square.
        for k in 0..4 {
            let v = &roots[k];
            let c = v.conjugate();
            assert_eq!(c, roots[k ^ 1].clone());
        }
    }
}
