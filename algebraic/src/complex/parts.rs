//! Part extraction: `re`/`im` by projection resultants with box identification,
//! `abs` through the real engine, `conjugate` by box reflection, `to_real` by the
//! strip test.
//!
//! The **projection kernels** (`re_projection`/`im_projection`, landed with Stage C2
//! for `root_of`'s lexicographic comparisons): every coordinate of every root of `f`
//! is a real root of the projection multiple; spurious real roots (the resultant
//! chain's correction factors, and averages of root coordinates) sit a positive
//! distance away and are absorbed by identification — the crate's retry discipline,
//! never by the projection itself.

use dashu_int::IBig;
use dashu_poly::{IntPoly, factor_over_z};

use crate::arithmetic::resultant_multiple;
use crate::number::RealAlgebraic;

use super::cmp::refine_any;
use super::construct::Rect;
use super::number::ComplexAlgebraic;

/// The bivariate split `P(u + iv) = A(u, v) + i·B(u, v)` with `A, B` real, as
/// coefficient matrices `m[i][j]` of `u^i·v^j` — the binomial expansion of
/// `(u + iv)^k`: the even-`j` terms (sign `(−1)^{j/2}`) feed `A`, the odd-`j` terms
/// (sign `(−1)^{(j−1)/2}`) feed `B`.
fn uv_matrix(f: &IntPoly) -> (Vec<Vec<IBig>>, Vec<Vec<IBig>>) {
    let n = f.degree().expect("nonconstant");
    let mut a = vec![vec![IBig::ZERO; n + 1]; n + 1];
    let mut b = vec![vec![IBig::ZERO; n + 1]; n + 1];
    for (k, ck) in f.coeffs().iter().enumerate() {
        let mut binom = IBig::ONE; // C(k, 0)
        for j in 0..=k {
            if j > 0 {
                // C(k, j) = C(k, j−1)·(k−j+1)/j — exact integer division
                binom = &binom * IBig::from((k - j + 1) as u64) / IBig::from(j as u64);
            }
            let c = ck * &binom;
            if j % 2 == 0 {
                if (j / 2) % 2 == 0 {
                    a[k - j][j] += c.clone();
                } else {
                    a[k - j][j] -= c;
                }
            } else if ((j - 1) / 2) % 2 == 0 {
                b[k - j][j] += c.clone();
            } else {
                b[k - j][j] -= c;
            }
        }
    }
    (a, b)
}

/// Drops trailing zero-polynomial coefficients (degree bookkeeping in the resultant
/// chain reads slice lengths).
fn trim_y(v: Vec<IntPoly>) -> Vec<IntPoly> {
    let mut v = v;
    while v.last().is_some_and(|p| p.is_zero()) {
        v.pop();
    }
    v
}

impl ComplexAlgebraic {
    /// The **real part** `Re(self` `)`, as an exact real algebraic number.
    ///
    /// The re-coordinate of a root of `poly` is a root of the re-projection multiple;
    /// the box is refined (2D, against `poly` itself) until its re-span
    /// isolates exactly one root of the projection, and that root is identified to its
    /// irreducible factor — a linear owner collapses to the rational value. A
    /// collapsed re-side short-circuits to its rational (invariant 3 forces it).
    pub fn re(&self) -> RealAlgebraic {
        if self.re_lo == self.re_hi {
            return RealAlgebraic::from_rational(&self.re_lo);
        }
        let h = re_projection(&self.poly);
        let (_, factors) = factor_over_z(&h);
        let mut rect = Rect {
            re_lo: self.re_lo.clone(),
            re_hi: self.re_hi.clone(),
            im_lo: self.im_lo.clone(),
            im_hi: self.im_hi.clone(),
        };
        while h.count_real_roots(&rect.re_lo, &rect.re_hi) != 1 {
            rect = refine_any(&self.poly, &rect);
        }
        RealAlgebraic::identified(&factors, (rect.re_lo.clone(), rect.re_hi.clone()))
    }

    /// The **imaginary part** `Im(self)`, as an exact real algebraic number — the
    /// im-projection twin of [`re`](Self::re).
    pub fn im(&self) -> RealAlgebraic {
        if self.im_lo == self.im_hi {
            return RealAlgebraic::from_rational(&self.im_lo);
        }
        let h = im_projection(&self.poly);
        let (_, factors) = factor_over_z(&h);
        let mut rect = Rect {
            re_lo: self.re_lo.clone(),
            re_hi: self.re_hi.clone(),
            im_lo: self.im_lo.clone(),
            im_hi: self.im_hi.clone(),
        };
        while h.count_real_roots(&rect.im_lo, &rect.im_hi) != 1 {
            rect = refine_any(&self.poly, &rect);
        }
        RealAlgebraic::identified(&factors, (rect.im_lo.clone(), rect.im_hi.clone()))
    }

    /// The **modulus** `|self| = √(Re² + Im²)` — through the real engine: the
    /// radicand is nonnegative by construction, so the principal real square root
    /// always exists (and `|0| = 0` exactly).
    pub fn abs(&self) -> RealAlgebraic {
        // Real values ride the real crate's abs (sign + reflection): the general
        // path's re² + im² squares the part degrees through the engine — minutes
        // on a cubic, found by the oracle (a real cubic root drawn among complex
        // conjugate pairs).
        if let Some(v) = self.to_real() {
            return v.abs();
        }
        let re = self.re();
        let im = self.im();
        let radicand = &(&re * &re) + &(&im * &im);
        radicand
            .nth_root(2)
            .expect("the sum of squares is nonnegative: the root exists")
    }

    /// The **complex conjugate** `self̄` — the box reflected on the im-side, the
    /// polynomial kept: conjugation is a symmetry of the representation (free, like
    /// `neg` on the real side).
    pub fn conjugate(&self) -> Self {
        Self::from_parts(
            self.poly.clone(),
            self.re_lo.clone(),
            self.re_hi.clone(),
            -self.im_hi.clone(),
            -self.im_lo.clone(),
        )
    }

    /// The value as a [`RealAlgebraic`], if it is real (`None` otherwise) — the strip
    /// test: a real value keeps its minimal polynomial and gains the
    /// Sturm-certified isolating interval of its real root.
    pub fn to_real(&self) -> Option<RealAlgebraic> {
        self.strip_span()
            .map(|(lo, hi)| RealAlgebraic::from_parts(self.poly.clone(), lo, hi))
    }
}

/// A polynomial multiple of `Res_v(A, B)` — the **re-projection**: the real parts of
/// `f`'s roots are among its real roots (at `u = Re α`, the pair `(A, B)` shares the
/// common root `v = Im α`, so the resultant vanishes). Spurious roots are pruned by
/// identification, never by the projection itself.
pub(crate) fn re_projection(f: &IntPoly) -> IntPoly {
    let (a, b) = uv_matrix(f);
    let n = f.degree().expect("nonconstant");
    let v_poly = |m: &Vec<Vec<IBig>>| -> Vec<IntPoly> {
        trim_y(
            (0..=n)
                .map(|j| {
                    // coefficient of v^j: the u-column as an IntPoly in u
                    IntPoly::from_vec((0..=n).map(|i| m[i][j].clone()).collect())
                })
                .collect(),
        )
    };
    resultant_multiple(v_poly(&a), v_poly(&b))
}

/// A polynomial multiple of `Res_u(A, B)` — the **im-projection**, symmetric: the
/// imaginary parts of `f`'s roots are among its real roots.
pub(crate) fn im_projection(f: &IntPoly) -> IntPoly {
    let (a, b) = uv_matrix(f);
    let n = f.degree().expect("nonconstant");
    let u_poly = |m: &Vec<Vec<IBig>>| -> Vec<IntPoly> {
        trim_y(
            (0..=n)
                .map(|i| {
                    // coefficient of u^i: the v-column as an IntPoly in v
                    IntPoly::from_vec((0..=n).map(|j| m[i][j].clone()).collect())
                })
                .collect(),
        )
    };
    resultant_multiple(u_poly(&a), u_poly(&b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_ratio::RBig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    #[test]
    fn projections_have_the_classic_shapes() {
        // A projection multiple carries the true coordinates *plus* spurious real
        // roots (the chain's correction factors) — asserted by containment of the
        // true coordinates and lower bounds on the distinct-real-root count.
        let count =
            |f: &IntPoly, lo: i64, hi: i64| f.count_real_roots(&RBig::from(lo), &RBig::from(hi));
        let brackets = |f: &IntPoly, v: &RBig| {
            f.isolating_intervals()
                .iter()
                .any(|(lo, hi)| lo <= v && hi >= v)
        };

        // f = x: P(u + iv) = u + iv: A = u, B = v: Res_v(A, B) = u exactly — the
        // re-part of the root 0 is 0.
        assert_eq!(re_projection(&ip(&[0, 1])), ip(&[0, 1]));
        assert_eq!(im_projection(&ip(&[0, 1])), ip(&[0, 1]));

        // f = x² + 1: re-parts {0}, im-parts {±1}.
        let h = re_projection(&ip(&[1, 0, 1]));
        assert!(count(&h, -4, 4) >= 1 && brackets(&h, &RBig::ZERO));
        let w = im_projection(&ip(&[1, 0, 1]));
        assert!(count(&w, -4, 4) >= 2);
        assert!(brackets(&w, &RBig::ONE) && brackets(&w, &RBig::from(-1)));

        // f = x² − 2x + 2 (roots 1 ± i): re-parts {1}, im-parts {±1}.
        let h = re_projection(&ip(&[2, -2, 1]));
        assert!(count(&h, -4, 4) >= 1 && brackets(&h, &RBig::ONE));
        let w = im_projection(&ip(&[2, -2, 1]));
        assert!(count(&w, -4, 4) >= 2);
        assert!(brackets(&w, &RBig::ONE) && brackets(&w, &RBig::from(-1)));

        // f = x³ − 2: re-parts {2^{1/3}, −2^{1/3}/2} (2 distinct), im-parts
        // {0, ±√3·2^{1/3}/2} (3 distinct).
        let h = re_projection(&ip(&[-2, 0, 0, 1]));
        assert!(count(&h, -4, 4) >= 2);
        let w = im_projection(&ip(&[-2, 0, 0, 1]));
        assert!(count(&w, -4, 4) >= 3 && brackets(&w, &RBig::ZERO));
    }

    #[test]
    fn projections_cover_all_root_coordinates() {
        // For a handful of classics, every numeric root coordinate (via Durand–Kerner)
        // is bracketed by a real root of the projection.
        use dashu_cmplx::CBig;
        use dashu_float::round::mode::HalfEven;
        use dashu_poly::Poly;

        type C = CBig<HalfEven, 2>;
        let lift = |f: &IntPoly| -> Poly<C> { f.iter().map(|c| C::from(c.clone())).collect() };
        for f in [
            ip(&[1, 0, 0, 0, 1]),     // x⁴ + 1
            ip(&[-1, 0, 0, 0, 0, 1]), // x⁵ − 1
            ip(&[-2, 0, 1]),          // x² − 2
            ip(&[2, 0, -2, 0, 1]),    // x⁴ − 2x² + 2
        ] {
            let numeric: Vec<(f64, f64)> = lift(&f)
                .roots_complex(160, 128)
                .into_iter()
                .map(|z| {
                    let (re, im) = z.into_parts();
                    (re.to_f64().value(), im.to_f64().value())
                })
                .collect();
            for (proj, coord) in [(re_projection(&f), 0usize), (im_projection(&f), 1usize)] {
                let roots = proj.isolating_intervals();
                for z in &numeric {
                    let v = if coord == 0 { z.0 } else { z.1 };
                    let bracketed = roots
                        .iter()
                        .any(|(lo, hi)| lo.to_f64().value() <= v && v <= hi.to_f64().value());
                    assert!(
                        bracketed,
                        "coordinate {v} of {f:?} not bracketed by {proj:?}'s roots"
                    );
                }
            }
        }
    }

    fn gauss(re: i64, im: i64) -> ComplexAlgebraic {
        ComplexAlgebraic::from((RBig::from(re), RBig::from(im)))
    }

    #[test]
    fn re_im_of_the_classics() {
        use dashu_base::Sign;

        // i from both constructors: identical exact parts (point fast path and
        // projection identification agree).
        let i0 = ComplexAlgebraic::i();
        let i1 = ComplexAlgebraic::root_of(&ip(&[1, 0, 1]), 1).unwrap();
        for v in [&i0, &i1] {
            assert_eq!(v.re().to_rational(), Some(RBig::ZERO));
            assert_eq!(v.im().to_rational(), Some(RBig::ONE));
        }

        // 1 + i√2 = root_of(x² + 2, 1): re = 0, im = √2 (degree 2, positive).
        let v = ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap();
        assert_eq!(v.re().to_rational(), Some(RBig::ZERO));
        let im = v.im();
        assert_eq!(im.minimal_polynomial(), ip(&[-2, 0, 1]));
        assert_eq!(im.sign(), Sign::Positive);

        // √2 embedded from the real crate: re = √2, im = 0 (collapsed fast path).
        let sqrt2 = RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap();
        let z = ComplexAlgebraic::from(sqrt2.clone());
        assert_eq!(z.im().to_rational(), Some(RBig::ZERO));
        assert_eq!(z.re().minimal_polynomial(), ip(&[-2, 0, 1]));
        assert_eq!(z.re().sign(), Sign::Positive);

        // The four x⁴ + 1 roots: re = ±√2/2 and im = ±√2/2 (minpoly 2x² − 1), signs
        // tracking the lex enumeration (−,−), (−,+), (+,−), (+,+).
        let h = ip(&[1, 0, 0, 0, 1]);
        for k in 0..4 {
            let v = ComplexAlgebraic::root_of(&h, k).unwrap();
            assert_eq!(v.re().minimal_polynomial(), ip(&[-1, 0, 2]));
            assert_eq!(v.im().minimal_polynomial(), ip(&[-1, 0, 2]));
            let re_pos = v.re().sign() == Sign::Positive;
            let im_pos = v.im().sign() == Sign::Positive;
            assert_eq!((re_pos, im_pos), (k >= 2, k % 2 == 1));
        }
    }

    #[test]
    fn abs_of_the_classics() {
        use dashu_base::Sign;

        // |3+4i| = 5 exactly (the rational collapse in the real engine).
        assert_eq!(gauss(3, 4).abs().to_rational(), Some(RBig::from(5)));
        assert_eq!(ComplexAlgebraic::i().abs().to_rational(), Some(RBig::ONE));
        // |1+i| = √2 and |i√2| = √2: degree 2, positive.
        let a = gauss(1, 1).abs();
        assert_eq!(a.minimal_polynomial(), ip(&[-2, 0, 1]));
        assert_eq!(a.sign(), Sign::Positive);
        let v = ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap();
        assert_eq!(v.abs().minimal_polynomial(), ip(&[-2, 0, 1]));
        // Real values: |−2| = 2, |0| = 0.
        assert_eq!(
            ComplexAlgebraic::from(-2).abs().to_rational(),
            Some(RBig::from(2))
        );
        assert_eq!(
            ComplexAlgebraic::zero().abs().to_rational(),
            Some(RBig::ZERO)
        );
    }

    #[test]
    fn conjugates_reflect() {
        assert_eq!(
            ComplexAlgebraic::i().conjugate().to_gaussian_rational(),
            Some((RBig::ZERO, -RBig::ONE))
        );
        // Box reflection on the im-side, polynomial kept; an involution.
        let v = ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap(); // i√2
        let c = v.conjugate();
        assert_eq!(c.poly, v.poly);
        assert_eq!(c.re_lo, v.re_lo);
        assert_eq!(c.re_hi, v.re_hi);
        // The im-side reflects exactly (endpoints negated and swapped)…
        assert_eq!(c.im_lo, -v.im_hi.clone());
        assert_eq!(c.im_hi, -v.im_lo.clone());
        // …the *values* sit on opposite sides (boxes may straddle zero; the exact
        // im-parts decide).
        use dashu_base::Sign;
        assert_eq!(v.im().sign(), Sign::Positive);
        assert_eq!(c.im().sign(), Sign::Negative);
        assert_eq!(v.conjugate().conjugate().im_lo, v.im_lo);
        // Real values are conjugation-fixed.
        let sqrt2 = ComplexAlgebraic::from(RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap());
        assert_eq!(sqrt2.conjugate().im_lo, RBig::ZERO);
        assert_eq!(sqrt2.conjugate().re_hi, sqrt2.re_hi);
    }

    #[test]
    fn to_real_extracts_and_rejects() {
        // √2 in, √2 out: same minpoly, interval within the source's.
        let sqrt2 = RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap();
        let z = ComplexAlgebraic::from(sqrt2.clone());
        let back = z.to_real().unwrap();
        assert_eq!(back.minimal_polynomial(), ip(&[-2, 0, 1]));
        let (lo, hi) = back.interval();
        assert!(
            sqrt2.interval().0 <= lo && hi <= sqrt2.interval().1,
            "the strip may only refine the interval"
        );
        // Non-real values: None — the constructor point and the subdivision box.
        assert!(ComplexAlgebraic::i().to_real().is_none());
        assert!(
            ComplexAlgebraic::root_of(&ip(&[1, 0, 1]), 1)
                .unwrap()
                .to_real()
                .is_none()
        );
        // A real root found by subdivision keeps its minpoly.
        let r = ComplexAlgebraic::root_of(&ip(&[-2, 0, 0, 1]), 2)
            .unwrap()
            .to_real()
            .unwrap();
        assert_eq!(r.minimal_polynomial(), ip(&[-2, 0, 0, 1]));
        // Rationals round-trip; is_real agrees with to_real everywhere.
        assert_eq!(
            ComplexAlgebraic::from(7).to_real().unwrap().to_rational(),
            Some(RBig::from(7))
        );
        for f in [ip(&[1, 0, 1]), ip(&[-2, 0, 1]), ip(&[-2, 0, 0, 1])] {
            for k in 0..3 {
                if let Some(v) = ComplexAlgebraic::root_of(&f, k) {
                    assert_eq!(v.is_real(), v.to_real().is_some());
                }
            }
        }
    }

    #[test]
    fn part_degrees_stay_honest() {
        use dashu_base::Sign;

        // i√2: re rational, im and abs of degree 2.
        let v = ComplexAlgebraic::root_of(&ip(&[2, 0, 1]), 1).unwrap();
        assert_eq!(v.re().degree(), 1);
        assert_eq!(v.im().degree(), 2);
        assert_eq!(v.abs().degree(), 2);
        assert_eq!(v.conjugate().degree(), 2);

        // 1 + i(1+√2) — the worked quartic x⁴ − 4x³ + 12x² − 16x + 8; its four roots
        // are 1 ± i(1±√2), lex-max (k = 3) being the one with the large positive im.
        let f = ip(&[8, -16, 12, -4, 1]);
        let v = ComplexAlgebraic::root_of(&f, 3).unwrap();
        assert_eq!(v.degree(), 4);
        assert_eq!(v.re().to_rational(), Some(RBig::ONE));
        assert_eq!(v.im().minimal_polynomial(), ip(&[-1, -2, 1])); // x² − 2x − 1
        assert_eq!(v.im().sign(), Sign::Positive);
        // |1 + i(1+√2)|² = 4 + 2√2, not a square in ℚ(√2) — the modulus is degree 4.
        assert_eq!(v.abs().degree(), 4);
    }
}
