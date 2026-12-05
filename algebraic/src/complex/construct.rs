//! Construction: `From` conversions (Gaussian rationals, `RealAlgebraic`), the
//! constants, and `root_of` by certificate-driven subdivision in lexicographic order.

use core::cmp::Ordering;

use dashu_base::Sign;
use dashu_int::IBig;
use dashu_poly::{IntPoly, factor_over_z};
use dashu_ratio::RBig;

use crate::number::RealAlgebraic;

use super::number::ComplexAlgebraic;
use super::parts::re_projection;
use super::winding::{Winding, count_roots};

/// A closed rational-cornered rectangle — the isolating-box data in isolation and
/// refinement flight (the representation's four fields, on their own).
#[derive(Clone, Debug)]
pub(crate) struct Rect {
    pub(crate) re_lo: RBig,
    pub(crate) re_hi: RBig,
    pub(crate) im_lo: RBig,
    pub(crate) im_hi: RBig,
}

impl Rect {
    pub(crate) fn re_width(&self) -> RBig {
        &self.re_hi - &self.re_lo
    }

    pub(crate) fn im_width(&self) -> RBig {
        &self.im_hi - &self.im_lo
    }
}

/// The winding count of `f` in `r` (the certificate, boxed).
pub(crate) fn count(f: &IntPoly, r: &Rect) -> Winding {
    count_roots(f, &r.re_lo, &r.re_hi, &r.im_lo, &r.im_hi)
}

/// The strict Cauchy square of `f` (degree ≥ 1): every root satisfies `|z| < R` with
/// `R = 1 + max_{i<n} |aᵢ/aₙ|` (strictly — the classical bound's equality case is
/// impossible), so `[−R, R]²` contains all roots in its interior and its boundary is
/// root-free.
fn cauchy_square(f: &IntPoly) -> Rect {
    let n = f.degree().expect("nonconstant");
    let lc = f.lc().expect("nonzero").clone();
    let mut m = RBig::ZERO;
    for i in 0..n {
        let c = RBig::from(f.coeff(i).expect("in range").clone()) / RBig::from(lc.clone());
        let c = if c.sign() == Sign::Negative { -c } else { c };
        if c > m {
            m = c;
        }
    }
    let bound = m + RBig::ONE;
    Rect {
        re_lo: -bound.clone(),
        re_hi: bound.clone(),
        im_lo: -bound.clone(),
        im_hi: bound,
    }
}

/// Splits `rect` along its wider side (ties: the re side, deterministically), trying
/// the deterministic ladder of rational positions — `1/2`, then thirds, quarters,
/// fifths… — until one position yields two **certifiable** children (both winding
/// counts decidable: no root and no corner image of `f` on either child's boundary).
///
/// Termination: each side's bad positions (roots' coordinates on the split line, its
/// intersections with the `Re f = 0` curve) are finitely many, and the ladder walks
/// distinct rationals.
fn split_certified(f: &IntPoly, rect: &Rect) -> (Rect, Rect) {
    let use_re = rect.re_width() >= rect.im_width();
    let (lo, hi) = if use_re {
        (&rect.re_lo, &rect.re_hi)
    } else {
        (&rect.im_lo, &rect.im_hi)
    };
    let width = hi - lo;
    for d in 2u64..=96 {
        for i in 1..d {
            let s = lo + &width * RBig::from(i) / RBig::from(d);
            let (a, b) = if use_re {
                (
                    Rect {
                        re_lo: rect.re_lo.clone(),
                        re_hi: s.clone(),
                        im_lo: rect.im_lo.clone(),
                        im_hi: rect.im_hi.clone(),
                    },
                    Rect {
                        re_lo: s,
                        re_hi: hi.clone(),
                        im_lo: rect.im_lo.clone(),
                        im_hi: rect.im_hi.clone(),
                    },
                )
            } else {
                (
                    Rect {
                        re_lo: rect.re_lo.clone(),
                        re_hi: rect.re_hi.clone(),
                        im_lo: rect.im_lo.clone(),
                        im_hi: s.clone(),
                    },
                    Rect {
                        re_lo: rect.re_lo.clone(),
                        re_hi: rect.re_hi.clone(),
                        im_lo: s,
                        im_hi: hi.clone(),
                    },
                )
            };
            if let (Winding::Count(_), Winding::Count(_)) = (count(f, &a), count(f, &b)) {
                return (a, b);
            }
        }
    }
    panic!("the split ladder exhausted: an isolation invariant broke");
}

/// One refinement step on a rectangle isolating exactly one root of `f`: split it and
/// keep the child that still carries the root. The step is exact — both children
/// certify (the ladder skips degenerate split lines) and their counts sum to one.
pub(crate) fn refine_step(f: &IntPoly, rect: &Rect) -> Rect {
    let (a, b) = split_certified(f, rect);
    match (count(f, &a), count(f, &b)) {
        (Winding::Count(1), Winding::Count(0)) => a,
        (Winding::Count(0), Winding::Count(1)) => b,
        c => panic!("refinement lost the isolated root: {c:?}"),
    }
}

/// Isolates all roots of the **irreducible** (hence squarefree) `f` into certifying
/// rectangles, each holding exactly one root strictly inside — certificate-driven
/// subdivision from the strict Cauchy square: count 0 drops, count 1 emits,
/// anything else (multiple roots, or a degenerate certificate) splits.
pub(crate) fn isolate_factor(f: &IntPoly) -> Vec<Rect> {
    let mut queue = vec![initial_square(f)];
    let mut out = Vec::new();
    // Budget: each split either separates two roots or halves a box; the paranoia cap
    // turns an engine bug into a panic, not a hang.
    let mut budget = 1024 + 256 * f.degree().unwrap_or(0);
    while let Some(rect) = queue.pop() {
        budget -= 1;
        debug_assert!(budget > 0, "isolation exceeded its budget");
        match count(f, &rect) {
            Winding::Count(0) => {}
            Winding::Count(1) => out.push(rect),
            _ => {
                let (a, b) = split_certified(f, &rect);
                queue.push(a);
                queue.push(b);
            }
        }
    }
    out
}

/// The strict Cauchy square, enlarged along a deterministic ladder until the
/// winding certificate accepts it (retries on deterministically refined corners). A
/// degenerate initial box — root on the boundary, or a corner image on
/// the imaginary axis — is **unfixable by subdivision**: the offending outer corner
/// is inherited by every descendant, while `split_certified` only moves interior
/// split lines. The fuzz oracle's first run found exactly that:
/// `f = 2x² + x + 2` has `Re f(−2 − 2i) = 0` on the R = 2 Cauchy square, and the
/// ladder of split positions exhausted. Bad radii are finitely many (each corner
/// condition is a polynomial equation in the scale), so enlargements terminate.
fn initial_square(f: &IntPoly) -> Rect {
    let base = cauchy_square(f);
    for d in 0u64..=96 {
        let scale = if d == 0 {
            RBig::ONE
        } else {
            RBig::ONE + RBig::from(d) / RBig::from(d + 1)
        };
        let r = &base.re_hi * &scale;
        let candidate = Rect {
            re_lo: -&r,
            re_hi: r.clone(),
            im_lo: -&r,
            im_hi: r,
        };
        if let Winding::Count(_) = count(f, &candidate) {
            return candidate;
        }
    }
    panic!("the initial-square ladder exhausted: an isolation invariant broke");
}

/// The exact lexicographic `(re, im)` order of two isolated roots of `f` — the
/// root-of enumeration convention (a convention, not an `Ord` on the type: complex values
/// admit no order). `ga`/`gb` are the roots' owner factors: refinement counts against
/// the owner (a box isolating one root of `ga` may hold other factors' roots too, so
/// the whole-`f` certificate would lose it); the projection fallback works on the
/// whole `f`.
///
/// Primary loop: refine the boxes until the re-spans separate (decided) or the boxes
/// separate with re-spans still overlapping — the equal-re case (conjugate pairs,
/// axis-aligned towers) never separates on re, and re is decided exactly by the
/// projection resultant, the tie broken by the im order.
fn cmp_boxes_lex(f: &IntPoly, ga: &IntPoly, ra: &Rect, gb: &IntPoly, rb: &Rect) -> Ordering {
    let mut ra = ra.clone();
    let mut rb = rb.clone();
    loop {
        if ra.re_hi < rb.re_lo {
            return Ordering::Less;
        }
        if rb.re_hi < ra.re_lo {
            return Ordering::Greater;
        }
        if ra.im_hi < rb.im_lo || rb.im_hi < ra.im_lo {
            // Disjoint boxes, overlapping re-spans: the rare equal-re path.
            let ord_re = cmp_re_by_projection(f, ga, &mut ra, gb, &mut rb);
            return if ord_re == Ordering::Equal {
                if ra.im_hi < rb.im_lo {
                    Ordering::Less
                } else {
                    Ordering::Greater
                }
            } else {
                ord_re
            };
        }
        // Still overlapping: refine the box with the wider side (ties: `a`).
        let wa = ra.re_width().max(ra.im_width());
        let wb = rb.re_width().max(rb.im_width());
        if wa >= wb {
            ra = refine_step(ga, &ra);
        } else {
            rb = refine_step(gb, &rb);
        }
    }
}

/// Exact re-coordinate comparison via the re-projection: refine both boxes (against
/// their owner factors) until each re-span isolates exactly one root of the projection
/// multiple of the **whole** `f`, then identify both as `RealAlgebraic`s and compare
/// (the real crate's exact `Ord`). Equal values mean equal re-coordinates.
fn cmp_re_by_projection(
    f: &IntPoly,
    ga: &IntPoly,
    ra: &mut Rect,
    gb: &IntPoly,
    rb: &mut Rect,
) -> Ordering {
    let h = re_projection(f);
    let (_, factors) = factor_over_z(&h);
    let isolates = |r: &Rect| h.count_real_roots(&r.re_lo, &r.re_hi) == 1;
    while !isolates(ra) {
        *ra = refine_step(ga, ra);
    }
    while !isolates(rb) {
        *rb = refine_step(gb, rb);
    }
    let va = RealAlgebraic::identified(&factors, (ra.re_lo.clone(), ra.re_hi.clone()));
    let vb = RealAlgebraic::identified(&factors, (rb.re_lo.clone(), rb.re_hi.clone()));
    va.cmp(&vb)
}

impl ComplexAlgebraic {
    /// The Gaussian-rational embedding `a + b·i`: the point rectangle with the
    /// uniform degree-≤2 minpoly — the primitive quadratic `x² − 2a·x + (a² + b²)`
    /// when `b ≠ 0` (its roots are the value and its conjugate), the real linear form
    /// `q·x − p` when `b = 0` (through the real crate's rational funnel).
    pub(crate) fn from_gaussian(a: RBig, b: RBig) -> Self {
        if b.is_zero() {
            return Self::from_rational_real(a);
        }
        // Coefficients over ℚ, cleared by a positive common denominator, then
        // primitivized with positive lc.
        let c0 = &a * &a + &b * &b;
        let c1 = -(&a + &a);
        let scale = RBig::from(c0.denominator().clone()) * RBig::from(c1.denominator().clone());
        let poly = IntPoly::from_vec(vec![
            (&c0 * &scale).numerator().clone(),
            (&c1 * &scale).numerator().clone(),
            scale.numerator().clone(),
        ]);
        Self::from_parts(Self::canonical_poly(poly), a.clone(), a, b.clone(), b)
    }

    /// The real-rational shape of [`from_gaussian`](Self::from_gaussian) (`b = 0`):
    /// the linear minpoly `q·x − p` on the point `(p/q, 0)`.
    fn from_rational_real(q: RBig) -> Self {
        let poly = IntPoly::from_vec(vec![
            -q.numerator().clone(),
            IBig::from(q.denominator().clone()),
        ]);
        Self::from_parts(poly, q.clone(), q, RBig::ZERO, RBig::ZERO)
    }

    /// The additive identity.
    ///
    /// A function rather than a `const` (the minimal polynomial's inline buffer has
    /// no const constructor — the house precedent).
    pub fn zero() -> Self {
        Self::from_gaussian(RBig::ZERO, RBig::ZERO)
    }

    /// The multiplicative identity (see [`zero`](Self::zero) for the spelling).
    pub fn one() -> Self {
        Self::from_gaussian(RBig::ONE, RBig::ZERO)
    }

    /// The imaginary unit `i` — the point `(0, 1)` with minpoly `x² + 1`.
    pub fn i() -> Self {
        Self::from_gaussian(RBig::ZERO, RBig::ONE)
    }

    /// The `k`-th **distinct complex root** of `f` in lexicographic `(re, im)` order
    /// (`k` is 0-based), or `None` when `k` exceeds the distinct-root count. `f` need
    /// not be irreducible or squarefree — the minimal polynomial of the selected root
    /// is the irreducible factor that owns it, and multiplicity is ignored.
    ///
    /// The enumeration order is a **convention** (`root_of`'s only ordering claim):
    /// complex numbers admit no order, and `ComplexAlgebraic` implements none.
    ///
    /// # Panics
    ///
    /// Panics on the zero polynomial.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_algebraic::ComplexAlgebraic;
    /// use dashu_int::IBig;
    /// use dashu_poly::IntPoly;
    ///
    /// // x² + 1: the roots −i (k = 0) and i (k = 1) in lex order.
    /// let f: IntPoly = [IBig::ONE, IBig::ZERO, IBig::ONE].into_iter().collect();
    /// let i = ComplexAlgebraic::root_of(&f, 1).unwrap();
    /// assert_eq!(i.degree(), 2);
    /// assert!(ComplexAlgebraic::root_of(&f, 2).is_none());
    /// ```
    pub fn root_of(f: &IntPoly, k: usize) -> Option<Self> {
        assert!(!f.is_zero(), "root_of: the zero polynomial has no roots");
        let (_, factors) = factor_over_z(f);
        let mut roots: Vec<(IntPoly, Rect)> = Vec::new();
        for (g, _) in &factors {
            if g.degree().is_none_or(|d| d == 0) {
                continue; // a constant factor owns no roots
            }
            for rect in isolate_factor(g) {
                roots.push((g.clone(), rect));
            }
        }
        if k >= roots.len() {
            return None;
        }
        roots.sort_by(|(ga, ra), (gb, rb)| cmp_boxes_lex(f, ga, ra, gb, rb));
        let (g, rect) = roots.swap_remove(k);
        // A linear owner is a real rational root: the point-rectangle collapse
        // (invariant 3's exact-constructor discipline).
        if g.degree() == Some(1) {
            let a = g.coeff(1).expect("linear").clone();
            let b = g.coeff(0).expect("linear").clone();
            let root = RBig::from(-b) / RBig::from(a);
            return Some(Self::from_gaussian(root, RBig::ZERO));
        }
        let v = Self::from_parts(
            Self::canonical_poly(g),
            rect.re_lo,
            rect.re_hi,
            rect.im_lo,
            rect.im_hi,
        );
        Some(v)
    }
}

macro_rules! from_small_int {
    ($($t:ty),* $(,)?) => {
        $(
            impl From<$t> for ComplexAlgebraic {
                fn from(n: $t) -> Self {
                    Self::from(IBig::from(n))
                }
            }
        )*
    };
}

// The dashu breadth: both signednesses, every machine width (dashu-int converts them all).
from_small_int!(i8, i16, i32, i64, i128, u8, u16, u32, u64, u128);

impl From<IBig> for ComplexAlgebraic {
    fn from(n: IBig) -> Self {
        Self::from_gaussian(RBig::from(n), RBig::ZERO)
    }
}

impl From<&IBig> for ComplexAlgebraic {
    fn from(n: &IBig) -> Self {
        Self::from_gaussian(RBig::from(n.clone()), RBig::ZERO)
    }
}

impl From<RBig> for ComplexAlgebraic {
    fn from(q: RBig) -> Self {
        Self::from_gaussian(q, RBig::ZERO)
    }
}

impl From<&RBig> for ComplexAlgebraic {
    fn from(q: &RBig) -> Self {
        Self::from_gaussian(q.clone(), RBig::ZERO)
    }
}

impl From<(RBig, RBig)> for ComplexAlgebraic {
    fn from((re, im): (RBig, RBig)) -> Self {
        Self::from_gaussian(re, im)
    }
}

impl From<RealAlgebraic> for ComplexAlgebraic {
    fn from(v: RealAlgebraic) -> Self {
        Self::from_parts(v.poly, v.lo, v.hi, RBig::ZERO, RBig::ZERO)
    }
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

    #[test]
    fn display_survives_exact_decimal_grid_coordinates() {
        // The roots of −2x² + x − 4 are (1 ± i√31)/4: the re-part is exactly 1/4,
        // which lands *on* the 10⁻⁶ display grid — endpoint floors never agree and
        // the display loop must decide the collision against the minpoly (found
        // live by the fuzz oracle, seed 31337).
        let f = ip(&[-4, 1, -2]);
        let v = ComplexAlgebraic::root_of(&f, 1).unwrap();
        assert_eq!(v.to_string_prec(6), "(0.250000 + 1.391941i)");
        assert_eq!(v.conjugate().to_string_prec(4), "(0.2500 - 1.3919i)");
        // √31 ≈ 3.94112… / 4 = 0.98528… no — im = √31/4 ≈ 1.391941.
        let w = ComplexAlgebraic::root_of(&f, 0).unwrap();
        assert_eq!(w.to_string_prec(6), "(0.250000 - 1.391941i)");

        // The roots of −2x² − 2x − 5 are (−1 ± 3i)/2 — BOTH coordinates on the
        // grid, so the im-axis rescue runs against an already-collapsed re-span
        // (a degenerate "segment" that is the root point itself).
        let g = ip(&[-5, -2, -2]);
        let u = ComplexAlgebraic::root_of(&g, 0).unwrap();
        assert_eq!(
            u.to_string_prec(15),
            "(-0.500000000000000 - 1.500000000000000i)"
        );
        assert_eq!(
            ComplexAlgebraic::root_of(&g, 1).unwrap().to_string_prec(15),
            "(-0.500000000000000 + 1.500000000000000i)"
        );
    }

    #[test]
    fn cauchy_square_is_strict() {
        // f = 2x − 3: R = 1 + |−3/2| = 5/2; f = x² + 1: R = 2.
        let s = cauchy_square(&ip(&[-3, 2]));
        assert_eq!(s.re_lo, rbig!(-5 / 2));
        assert_eq!(s.re_hi, rbig!(5 / 2));
        assert_eq!(s.im_lo, rbig!(-5 / 2));
        let s = cauchy_square(&ip(&[1, 0, 1]));
        assert_eq!(s.re_hi, r(2));
        // f = x: R = 1 (max over i < 1 of |0/1| = 0 → 1 + 0).
        let s = cauchy_square(&ip(&[0, 1]));
        assert_eq!(s.re_hi, r(1));
    }

    #[test]
    fn root_of_enumerates_in_lex_order() {
        // x² + 1: (0, −1) < (0, 1) — the equal-re pair through the projection path.
        // Boxes are enclosures (corner values are arbitrary); the *values* decide.
        let f = ip(&[1, 0, 1]);
        let m = ComplexAlgebraic::root_of(&f, 0).unwrap();
        let p = ComplexAlgebraic::root_of(&f, 1).unwrap();
        assert_eq!(m.to_gaussian_rational(), Some((r(0), r(-1))));
        assert_eq!(p.to_gaussian_rational(), Some((r(0), r(1))));
        assert_eq!(p.minimal_polynomial(), f);
        assert_eq!(m.minimal_polynomial(), f);
        assert!(ComplexAlgebraic::root_of(&f, 2).is_none());

        // (x² + 1)(x² + 4): lex order (0,−2) < (0,−1) < (0,1) < (0,2), each carrying
        // its own factor's minpoly.
        let g = ip(&[1, 0, 1]).mul(&ip(&[4, 0, 1]));
        let first = ComplexAlgebraic::root_of(&g, 0).unwrap();
        assert_eq!(first.minimal_polynomial(), ip(&[4, 0, 1])); // −2i
        assert_eq!(first.to_gaussian_rational(), Some((r(0), r(-2))));
        assert_eq!(first.degree(), 2);
        let third = ComplexAlgebraic::root_of(&g, 2).unwrap();
        assert_eq!(third.minimal_polynomial(), ip(&[1, 0, 1])); // i
        assert_eq!(third.to_gaussian_rational(), Some((r(0), r(1))));
        assert!(ComplexAlgebraic::root_of(&g, 4).is_none());

        // x⁴ + 1: the four diagonal roots, lex-ordered
        // (−.707,−.707) < (−.707,.707) < (.707,−.707) < (.707,.707) — the signs of
        // both coordinates decided exactly by refining each box off both axes.
        let h = ip(&[1, 0, 0, 0, 1]);
        let signs = (0..4)
            .map(|k| {
                let v = ComplexAlgebraic::root_of(&h, k).unwrap();
                let mut rect = Rect {
                    re_lo: v.re_lo.clone(),
                    re_hi: v.re_hi.clone(),
                    im_lo: v.im_lo.clone(),
                    im_hi: v.im_hi.clone(),
                };
                let straddles_re = |r: &Rect| r.re_lo <= RBig::ZERO && RBig::ZERO <= r.re_hi;
                let straddles_im = |r: &Rect| r.im_lo <= RBig::ZERO && RBig::ZERO <= r.im_hi;
                while straddles_re(&rect) || straddles_im(&rect) {
                    rect = refine_step(&h, &rect);
                }
                (rect.re_lo > RBig::ZERO, rect.im_lo > RBig::ZERO)
            })
            .collect::<Vec<_>>();
        assert_eq!(
            signs,
            vec![(false, false), (false, true), (true, false), (true, true)]
        );

        // x³ − 2: (−.63, −1.09) < (−.63, 1.09) < (1.26, 0) — the real root is k = 2.
        let c = ip(&[-2, 0, 0, 1]);
        let real = ComplexAlgebraic::root_of(&c, 2).unwrap();
        assert!(real.is_real());
        assert!(!ComplexAlgebraic::root_of(&c, 0).unwrap().is_real());
        assert!(!ComplexAlgebraic::root_of(&c, 1).unwrap().is_real());
    }

    #[test]
    fn root_of_rational_roots_collapse() {
        // (x − 1)(x² + 1): lex (0,−1) < (0,1) < (1,0) — the rational root last.
        let f = ip(&[-1, 1]).mul(&ip(&[1, 0, 1]));
        let one = ComplexAlgebraic::root_of(&f, 2).unwrap();
        assert!(one.is_gaussian_rational());
        assert_eq!(one.to_gaussian_rational(), Some((r(1), r(0))));
        assert_eq!(one.degree(), 1);
        // Multiplicity ignored: (x − 1)² has exactly one distinct root.
        let sq = ip(&[-1, 1]).pow(2);
        assert!(ComplexAlgebraic::root_of(&sq, 0).is_some());
        assert!(ComplexAlgebraic::root_of(&sq, 1).is_none());
        // Non-primitive input canonicalizes: 3(x² + 1) → x² + 1.
        let scaled = ip(&[3, 0, 3]);
        assert_eq!(
            ComplexAlgebraic::root_of(&scaled, 1)
                .unwrap()
                .minimal_polynomial(),
            ip(&[1, 0, 1])
        );
        // x⁵ − 1: z = 1 is the lex-max root (re = 1 beats all others' re < 1).
        let p5 = ip(&[-1, 0, 0, 0, 0, 1]);
        let z1 = ComplexAlgebraic::root_of(&p5, 4).unwrap();
        assert!(z1.is_gaussian_rational());
        assert_eq!(z1.to_gaussian_rational(), Some((r(1), r(0))));
    }

    #[test]
    fn root_of_bounds_and_panics() {
        // Constants have no roots; k past the count is None.
        assert!(ComplexAlgebraic::root_of(&ip(&[7]), 0).is_none());
        assert!(ComplexAlgebraic::root_of(&ip(&[-2, 0, 1]), 5).is_none());
        let result = std::panic::catch_unwind(|| ComplexAlgebraic::root_of(&IntPoly::new(), 0));
        assert!(result.is_err());
    }

    #[test]
    fn conversions_from_real_and_gaussian() {
        // From<RealAlgebraic>: the real value keeps its minpoly and interval, im = 0.
        let sqrt2 = RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap();
        let v = ComplexAlgebraic::from(sqrt2.clone());
        assert_eq!(v.minimal_polynomial(), ip(&[-2, 0, 1]));
        assert_eq!(v.im_lo, r(0));
        assert_eq!(v.im_hi, r(0));
        assert_eq!(v.re_lo, sqrt2.interval().0);
        assert!(v.is_real());
        assert!(!v.is_gaussian_rational());

        // The Gaussian rationals, all shapes.
        let g = ComplexAlgebraic::from((rbig!(1 / 2), rbig!(3 / 2)));
        assert_eq!(g.degree(), 2);
        // x² − x + (1/4 + 9/4) = x² − x + 5/2, scaled primitive: 2x² − 2x + 5.
        assert_eq!(g.minimal_polynomial(), ip(&[5, -2, 2]));
        assert_eq!(g.to_gaussian_rational(), Some((rbig!(1 / 2), rbig!(3 / 2))));
        let plain = ComplexAlgebraic::from(7i32);
        assert_eq!(plain.to_gaussian_rational(), Some((r(7), r(0))));
        assert_eq!(plain.degree(), 1);
        let big = ComplexAlgebraic::from(&IBig::from(-9));
        assert_eq!(big.to_gaussian_rational(), Some((r(-9), r(0))));
        let rat = ComplexAlgebraic::from(rbig!(22 / 7));
        assert_eq!(rat.to_gaussian_rational(), Some((rbig!(22 / 7), r(0))));

        // i as a Gaussian rational: the point (0, 1), minpoly x² + 1.
        let i = ComplexAlgebraic::i();
        assert_eq!(i.minimal_polynomial(), ip(&[1, 0, 1]));
        assert_eq!(i.to_gaussian_rational(), Some((r(0), r(1))));
        assert!(i.is_gaussian_rational());
        assert!(!i.is_real());
    }

    #[test]
    fn degenerate_initial_square_enlarges_and_isolates() {
        // The fuzz oracle's first catch (seed 7): on the R = 2 Cauchy square of
        // 2x² + x + 2, the corner (−2 − 2i) maps onto the imaginary axis
        // (Re f = 2(x² − y²) + x + 2 = 0 there) — a degeneracy every split
        // inherits, exhausting the position ladder. The initial square must
        // enlarge past it and isolate the conjugate pair normally.
        let f = ip(&[2, 1, 2]);
        let lo = ComplexAlgebraic::root_of(&f, 0).unwrap();
        let hi = ComplexAlgebraic::root_of(&f, 1).unwrap();
        assert_eq!(lo.minimal_polynomial(), f);
        assert_eq!(hi.minimal_polynomial(), f);
        // Roots (−1 ∓ i√15)/4: equal rational re-part −1/4, im = ∓√15/4.
        assert_eq!(lo.re(), RealAlgebraic::from(rbig!(-1 / 4)));
        assert_eq!(hi.re(), RealAlgebraic::from(rbig!(-1 / 4)));
        // im = ∓√15/4 — minpoly 16x² − 15.
        assert_eq!(lo.im().minimal_polynomial(), ip(&[-15, 0, 16]));
        assert_eq!(lo.im().sign(), dashu_base::Sign::Negative);
        assert_eq!(hi.im().sign(), dashu_base::Sign::Positive);
        assert_ne!(lo, hi);
        assert_eq!(&lo + &hi, ComplexAlgebraic::from(rbig!(-1 / 2)));
    }

    #[test]
    fn isolation_handles_degenerate_splits() {
        // Roots sitting exactly on the first split lines: x² + 1 on the initial square
        // [−2,2]² splits at 0 first — both children have roots ON the split line, so
        // the ladder must walk past 1/2. Same for x⁴ + 1 (diagonal roots) and the
        // real-axis-dwelling x³ − 2x (roots 0, ±√2 with 0 on every midline).
        for f in [ip(&[1, 0, 1]), ip(&[1, 0, 0, 0, 1]), ip(&[0, -2, 0, 1])] {
            let n = factor_over_z(&f)
                .1
                .iter()
                .filter(|(g, _)| g.degree().is_some_and(|d| d >= 1))
                .map(|(g, m)| g.degree().unwrap() * m)
                .sum::<usize>();
            let rects: Vec<Rect> = factor_over_z(&f)
                .1
                .iter()
                .flat_map(|(g, _)| isolate_factor(g))
                .collect();
            assert_eq!(rects.len(), n, "f = {f:?}");
        }
    }
}
