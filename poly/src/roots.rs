//! Real root isolation, refinement, and integer parts.
//!
//! The isolation engine is **Sturm-driven bisection** over the exact rationals, shipped
//! as the primary engine: VAS's Descartes/Möbius machinery (the performance-backlog
//! upgrade) buys asymptotic speed,
//! not correctness, and the Sturm counts are exact at every split. Bisection starts from
//! the Cauchy bound `1 + max|aᵢ/aₙ|`, splits at dyadic midpoints, records a root that
//! lands exactly on a midpoint as the closed singleton `[m, m]`, and finishes with a
//! separation pass so adjacent intervals never share an endpoint.
//!
//! Every operation here is exact (`RBig` midpoints, exact Sturm counts) — the one
//! place `dashu-algebraic` will later plug in ball arithmetic is refinement speed, not
//! refinement semantics.

use dashu_base::{Sign, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;

use crate::poly::IntPoly;
use crate::sturm::SturmSequence;

/// The floor of an exact rational (dashu-ratio has no inherent `floor`; `IBig`'s `DivRem`
/// truncates toward zero, so negative non-integers need the −1 correction).
fn floor_rational(x: &RBig) -> IBig {
    let num = x.numerator().clone();
    let den = IBig::from(x.denominator().clone());
    let (q, r) = dashu_base::DivRem::div_rem(num.clone(), den);
    if !r.is_zero() && num.sign() == Sign::Negative {
        q - IBig::ONE
    } else {
        q
    }
}

impl IntPoly {
    /// The Cauchy root bound `1 + max_{i<n} |aᵢ/aₙ|`: every real root `r` of a degree-`n`
    /// polynomial satisfies `|r| < bound` (exact rational — no rounding).
    fn cauchy_root_bound(&self) -> RBig {
        let lc = self.lc().expect("nonzero").clone();
        let lc = RBig::from(lc.unsigned_abs());
        let max_ratio = self
            .coeffs()
            .iter()
            .take(self.len().saturating_sub(1))
            .map(|c| RBig::from(c.unsigned_abs()) / &lc)
            .max()
            .unwrap_or(RBig::ZERO);
        max_ratio + RBig::ONE
    }

    /// One bisection step on an interval known to contain exactly one root: the half with
    /// the root survives (a root exactly at the midpoint collapses to the singleton).
    fn bisect_once(&self, sturm: &SturmSequence, interval: &mut (RBig, RBig)) {
        debug_assert!(interval.0 <= interval.1);
        if interval.0 == interval.1 {
            return; // already the exact root
        }
        let mid = (&interval.0 + &interval.1) / RBig::from(2u8);
        if self.sign_at(&mid).is_none() {
            *interval = (mid.clone(), mid);
            return;
        }
        if sturm.count_roots(&interval.0, &mid) == 1 {
            interval.1 = mid;
        } else {
            interval.0 = mid;
        }
    }

    /// Shrinks an isolating interval in place until its width is below `limit` (or it
    /// collapses onto the exact root).
    fn shrink_below(&self, sturm: &SturmSequence, interval: &mut (RBig, RBig), limit: &RBig) {
        while interval.0 < interval.1 && &interval.1 - &interval.0 > *limit {
            self.bisect_once(sturm, interval);
        }
    }

    /// The **isolating intervals of the distinct real roots**: closed rational intervals,
    /// pairwise disjoint, exactly one root in each, in ascending root order. A rational
    /// root that lands on a bisection midpoint appears as the degenerate `[m, m]`.
    ///
    /// Works on non-squarefree inputs (distinct roots, multiplicities ignored — pair with
    /// [`IntPoly::factor_over_z`](crate::factor_over_z) for multiplicities).
    pub fn isolating_intervals(&self) -> Vec<(RBig, RBig)> {
        assert!(
            !self.is_zero(),
            "the zero polynomial has no isolating intervals"
        );
        let sturm = self.sturm_sequence();
        let bound = self.cauchy_root_bound();

        fn isolate(
            f: &IntPoly,
            sturm: &SturmSequence,
            lo: RBig,
            hi: RBig,
            out: &mut Vec<(RBig, RBig)>,
        ) {
            match sturm.count_roots(&lo, &hi) {
                0 => {}
                1 => out.push((lo, hi)),
                _ => {
                    let mid = (&lo + &hi) / RBig::from(2u8);
                    let mid_is_root = f.sign_at(&mid).is_none();
                    // Left interval, then the midpoint singleton, then the right interval —
                    // the singleton must land *between* its siblings: pushing it before the
                    // recursion breaks the ascending order the separation pass (and callers)
                    // rely on, and that pass then never terminates when the left sibling is
                    // nonempty (the interval shrinks toward its root, never past the
                    // singleton's endpoint).
                    isolate(f, sturm, lo, mid.clone(), out);
                    if mid_is_root {
                        out.push((mid.clone(), mid.clone())); // exact midpoint root
                    }
                    isolate(f, sturm, mid, hi, out);
                }
            }
        }
        let mut out = Vec::new();
        isolate(self, &sturm, -bound.clone(), bound, &mut out);

        // Separation pass: siblings of a bisection may share the (root-free) midpoint —
        // refine the later interval until it clears its predecessor's endpoint. The
        // shared point is never a root of the later interval, so this terminates.
        // Exception: a midpoint that *is* a root arrives as the singleton [m, m] and
        // cannot move — its predecessor shrinks off the shared endpoint instead (the
        // predecessor's root sits strictly inside, so one bisection level suffices).
        for k in 1..out.len() {
            while out[k].0 <= out[k - 1].1 {
                if out[k].0 == out[k].1 {
                    let j = k - 1;
                    debug_assert!(
                        out[j].0 < out[j].1,
                        "two touching singletons would be one root"
                    );
                    while out[j].1 >= out[k].0 && out[j].0 < out[j].1 {
                        self.bisect_once(&sturm, &mut out[j]);
                    }
                    break;
                }
                self.bisect_once(&sturm, &mut out[k]);
            }
        }
        out
    }

    /// Narrows an isolating interval in place until `hi − lo ≤ 2^−prec` (or it collapses
    /// onto the exact root) — the one exact refinement API (Stage 16's ball variant
    /// accelerates this; it does not add a second name).
    pub fn refine_interval(&self, interval: &mut (RBig, RBig), prec: usize) {
        let sturm = self.sturm_sequence();
        let limit = RBig::ONE / RBig::from(UBig::ONE << prec);
        self.shrink_below(&sturm, interval, &limit);
    }

    /// The floor of the root isolated by `interval` (refined in place). Exact: an integer
    /// root is caught by evaluation, never by convergence.
    pub fn floor(&self, interval: &mut (RBig, RBig)) -> IBig {
        let sturm = self.sturm_sequence();
        loop {
            if interval.0 == interval.1 {
                return floor_rational(&interval.0);
            }
            self.shrink_below(&sturm, interval, &RBig::ONE);
            let m = floor_rational(&interval.0) + IBig::ONE;
            // No integer strictly inside (lo, hi): the floor is floor(lo).
            let m_r = RBig::from(m.clone());
            if m_r >= interval.1 {
                return m - IBig::ONE;
            }
            // An integer strictly inside is either the root itself or gets excluded by
            // further bisection.
            if self.eval_at(&m) == IBig::ZERO {
                return m;
            }
            while interval.0 < m_r && m_r < interval.1 {
                self.bisect_once(&sturm, interval);
            }
        }
    }

    /// The ceiling of the root isolated by `interval` (refined in place) — computed as
    /// `−floor(−r)`: negating the odd coefficients maps the root `r` of `self` to the
    /// root `−r` of the reflection, and the interval flips accordingly.
    pub fn ceil(&self, interval: &mut (RBig, RBig)) -> IBig {
        let reflected: IntPoly = self
            .coeffs()
            .iter()
            .enumerate()
            .map(|(i, c)| if i % 2 == 1 { -c.clone() } else { c.clone() })
            .collect();
        let mut flipped = (-interval.1.clone(), -interval.0.clone());
        -reflected.floor(&mut flipped)
    }

    /// `(floor, ceiling)` of the root isolated by `interval` — the pair
    /// `dashu-algebraic`'s integer-part extraction needs.
    pub fn to_integer_parts(&self, interval: &mut (RBig, RBig)) -> (IBig, IBig) {
        let floor = self.floor(interval);
        let ceil = self.ceil(interval);
        (floor, ceil)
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

    /// One root per interval (singleton or open-count 1) + disjointness + ascending order.
    fn assert_well_isolated(f: &IntPoly, intervals: &[(RBig, RBig)]) {
        assert_eq!(intervals.len(), f.distinct_real_roots());
        for w in intervals {
            assert!(w.0 <= w.1);
            assert!(
                w.0 == w.1 && f.sign_at(&w.0).is_none() || f.count_real_roots(&w.0, &w.1) == 1,
                "interval {w:?} does not isolate exactly one root"
            );
        }
        for k in 1..intervals.len() {
            assert!(
                intervals[k - 1].1 < intervals[k].0,
                "intervals touch/overlap"
            );
        }
    }

    #[test]
    fn isolates_quadratic_irrationals() {
        let f = ip(&[-2, 0, 1]); // ±√2
        let ivs = f.isolating_intervals();
        assert_well_isolated(&f, &ivs);
        assert_eq!(ivs.len(), 2);
        // Ascending order: the first isolator holds −√2 (starts below 0), the second +√2
        // (ends above 0) — the exact widths depend on where the separation pass stopped.
        assert!(ivs[0].0 < r(0), "{:?}", ivs[0]);
        assert!(ivs[1].1 > r(0), "{:?}", ivs[1]);

        // x³ − 10: the single real root 10^{1/3} ≈ 2.154 — with only one root the Cauchy
        // range emits unrefined, so narrow it before checking the classic bounds.
        let g = ip(&[-10, 0, 0, 1]);
        let mut ivs = g.isolating_intervals();
        assert_well_isolated(&g, &ivs);
        g.refine_interval(&mut ivs[0], 4);
        assert!(ivs[0].0 > r(2) && ivs[0].1 < r(3), "{:?}", ivs[0]);
    }

    #[test]
    fn isolates_integer_and_rational_roots() {
        // x(x−1): bisection from the Cauchy bound hits 0 as a midpoint — the singleton
        // plus the separation pass must still produce two disjoint isolators.
        let f = ip(&[0, -1, 1]);
        let ivs = f.isolating_intervals();
        assert_well_isolated(&f, &ivs);
        // The roots 0 and 1 are inside their intervals (singletons or containing).
        for (root, iv) in [(r(0), &ivs[0]), (r(1), &ivs[1])] {
            assert!(iv.0 <= root && root <= iv.1, "root {root} not in {iv:?}");
        }

        // (2x−1)(x−3): rational roots 1/2 and 3.
        let g = ip(&[-1, 2]).mul(&ip(&[-3, 1]));
        let ivs = g.isolating_intervals();
        assert_well_isolated(&g, &ivs);
        assert!(ivs[0].0 < rbig!(1 / 2) && ivs[0].1 > rbig!(1 / 2));
        assert!(ivs[1].0 < r(3) && ivs[1].1 > r(3));

        // x²−4: roots ±2.
        let h = ip(&[-4, 0, 1]);
        let ivs = h.isolating_intervals();
        assert_well_isolated(&h, &ivs);
        assert!(ivs[0].0 < r(-2) && ivs[0].1 > r(-2));
        assert!(ivs[1].0 < r(2) && ivs[1].1 > r(2));
    }

    #[test]
    fn isolates_close_and_multiple_roots() {
        // Roots 1 and 257/256 = 1.00390625 — closer than one bisection level from a
        // unit bound; separation must dig deeper.
        let f = ip(&[-1, 1]).mul(&ip(&[-257, 256]));
        let ivs = f.isolating_intervals();
        assert_well_isolated(&f, &ivs);
        assert!(ivs[0].1 < rbig!(257 / 256));
        assert!(ivs[1].0 > r(1));

        // Non-squarefree: (x−1)²(x+2) — the distinct roots −2 and 1, multiplicities ignored.
        let g = ip(&[-1, 1]).pow(2).mul(&ip(&[2, 1]));
        let ivs = g.isolating_intervals();
        assert_well_isolated(&g, &ivs);

        // A dense real spectrum: x⁴ − 5x² + 4 = (x²−1)(x²−4) → ±1, ±2.
        let h = ip(&[4, 0, -5, 0, 1]);
        let ivs = h.isolating_intervals();
        assert_well_isolated(&h, &ivs);
        assert_eq!(ivs.len(), 4);
    }

    #[test]
    fn midpoint_root_lands_between_its_siblings() {
        // x³ − 2x = x(x² − 2): the root 0 sits exactly on the first bisection midpoint
        // of the Cauchy range (−3, 3), with *nonempty* intervals on both sides. The
        // singleton must be emitted between its siblings (ascending order); pushing it
        // before the left recursion used to hang the separation pass forever.
        let f = ip(&[0, -2, 0, 1]);
        let ivs = f.isolating_intervals();
        assert_well_isolated(&f, &ivs);
        assert_eq!(ivs.len(), 3);
        assert!(ivs[0].1 < r(0) && ivs[1].0 == r(0) && ivs[1].1 == r(0) && ivs[2].0 > r(0));
    }

    #[test]
    fn refinement_narrows_to_precision() {
        let f = ip(&[-2, 0, 1]);
        let mut iv = f.isolating_intervals()[1].clone(); // the √2 interval
        f.refine_interval(&mut iv, 40);
        assert!(&iv.1 - &iv.0 <= rbig!(1 / 1099511627776));
        // Still isolating, and bracketing √2: lo² < 2 < hi² (both endpoints positive).
        let sq = |x: &RBig| x * x;
        assert!(sq(&iv.0) < rbig!(2) && sq(&iv.1) > rbig!(2));

        // An exact rational root collapses to its singleton.
        let g = ip(&[0, -1, 1]);
        let mut iv2 = g.isolating_intervals()[1].clone();
        g.refine_interval(&mut iv2, 10);
        assert!(iv2.0 <= r(1) && iv2.1 >= r(1));
    }

    #[test]
    fn floor_ceil_on_classics() {
        // x² − 2: floor(√2) = 1, ceil = 2; floor(−√2) = −2, ceil = −1.
        let f = ip(&[-2, 0, 1]);
        let ivs = f.isolating_intervals();
        let mut neg = ivs[0].clone();
        let mut pos = ivs[1].clone();
        assert_eq!(f.floor(&mut pos), IBig::from(1));
        assert_eq!(f.ceil(&mut pos), IBig::from(2));
        assert_eq!(f.floor(&mut neg), IBig::from(-2));
        assert_eq!(f.ceil(&mut neg), IBig::from(-1));
        assert_eq!(f.to_integer_parts(&mut pos), (IBig::from(1), IBig::from(2)));

        // x³ − 10: 10^{1/3} ≈ 2.154.
        let g = ip(&[-10, 0, 0, 1]);
        let mut iv = g.isolating_intervals()[0].clone();
        assert_eq!(g.floor(&mut iv), IBig::from(2));
        assert_eq!(g.ceil(&mut iv), IBig::from(3));

        // Integer roots collapse: x²−4 at 2 → floor == ceil == 2.
        let h = ip(&[-4, 0, 1]);
        let mut iv = h.isolating_intervals()[1].clone();
        h.refine_interval(&mut iv, 4);
        let (fl, ce) = h.to_integer_parts(&mut iv);
        assert_eq!((fl, ce), (IBig::from(2), IBig::from(2)));

        // A root just below an integer: x² − 9/4 → root 3/2; and (4x − 7) → 7/4 = 1.75.
        let k = ip(&[-7, 4]);
        let mut iv = k.isolating_intervals()[0].clone();
        assert_eq!(k.floor(&mut iv), IBig::from(1));
        assert_eq!(k.ceil(&mut iv), IBig::from(2));
    }
}
