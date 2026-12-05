//! The approximate tier: per-op precision, magnitude
//! analysis, and float/complex root finding.
//!
//! Precision is per-operation (`prec: usize`, the dashu-ball model — no stored context):
//! [`mul_prec`](Poly::mul_prec)/[`div_prec`](Poly::div_prec)/[`eval_prec`](Poly::eval_prec)
//! bump their operands to `prec` before the operator call (dashu's operators take the max
//! of the operands' precisions). The bare operators keep dashu's own default — `max
//! precision()` over the operand coefficients — and `bits()`/`height()` are float-tier
//! magnitude analysis via [`EstimatedLog2`] (ℂ is unordered; the complex tier gets no
//! such surface).
//!
//! Root finding is **Durand–Kerner/Weierstrass** simultaneous iteration over `CBig`
//! coefficients — the Aberth sibling of the family that needs no
//! derivatives — with initial guesses on the classical `(0.4 + 0.9i)^k` spiral scaled by
//! the Cauchy radius. Deterministic throughout (fixed initial guesses, fixed iteration
//! count); validation is the caller's ball pass (see the tests: every returned root is
//! ball-certified by a `CBall` evaluation that encloses zero).

use dashu_base::EstimatedLog2;
use dashu_cmplx::CBig;
use dashu_float::FBig;
use dashu_float::round::Round;
use dashu_int::Word;
use dashu_ratio::RBig;

use crate::poly::Poly;

/// `x` rounded up to `prec` bits (the per-op precision bump).
fn bump<R: Round, const B: Word>(x: &FBig<R, B>, prec: usize) -> FBig<R, B> {
    x.clone().with_precision(prec).value()
}

impl<R: Round, const B: Word> Poly<FBig<R, B>> {
    /// The product at `prec` bits per coefficient.
    pub fn mul_prec(&self, other: &Self, prec: usize) -> Self {
        debug_assert!(self.is_normal() && other.is_normal());
        let a: Vec<_> = self.iter().map(|c| bump(c, prec)).collect();
        let b: Vec<_> = other.iter().map(|c| bump(c, prec)).collect();
        let out_len = match (a.len(), b.len()) {
            (0, _) | (_, 0) => 0,
            (m, n) => m + n - 1,
        };
        let mut out: Vec<FBig<R, B>> = (0..out_len).map(|_| FBig::ZERO).collect();
        for (i, ai) in a.iter().enumerate() {
            for (j, bj) in b.iter().enumerate() {
                out[i + j] += ai * bj;
            }
        }
        Self::from_vec(out)
    }

    /// The quotient at `prec` bits — **numerical** polynomial division (the monic-adjusted
    /// basecase over rounding arithmetic; meaningful for well-conditioned divisors only,
    /// never for exactness).
    pub fn div_prec(&self, other: &Self, prec: usize) -> Self {
        debug_assert!(self.is_normal() && other.is_normal());
        assert!(!other.is_zero(), "division by the zero polynomial");
        let db = other.len() - 1;
        let inv_lc = bump(other.lc().expect("nonzero"), prec + 1).inv();
        let mut r: Vec<_> = self.iter().map(|c| bump(c, prec)).collect();
        if r.len() < other.len() {
            return Self::from_vec(Vec::new());
        }
        let mut q: Vec<FBig<R, B>> = (0..r.len() - db).map(|_| FBig::ZERO).collect();
        for k in (db..r.len()).rev() {
            let factor = bump(&r[k], prec + 1).clone() * &inv_lc;
            q[k - db] = factor.clone();
            for (j, bj) in other.iter().enumerate() {
                let sub = factor.clone() * bump(bj, prec);
                r[k - db + j] -= sub;
            }
        }
        Self::from_vec(q)
    }

    /// Horner evaluation at `prec` bits.
    pub fn eval_prec(&self, x: &FBig<R, B>, prec: usize) -> FBig<R, B> {
        let x = bump(x, prec);
        let mut acc = FBig::ZERO;
        for c in self.coeffs.iter().rev() {
            acc *= &x;
            acc += bump(c, prec);
        }
        acc
    }

    /// The max bit-length over the coefficients — the
    /// float-tier magnitude analysis. Approximate (`EstimatedLog2` is good to ≥ 8 bits —
    /// a size analysis input, not an exact bit count; values at exact powers of two may
    /// round either way).
    pub fn bits(&self) -> usize {
        self.iter()
            .map(|c| c.log2_est().floor() as isize + 1)
            .max()
            .map(|b| b.max(0) as usize)
            .unwrap_or(0)
    }

    /// The coefficient-height bound in bits — the same analysis shaped like the exact
    /// tier's [`height`](Poly::height) (max coefficient magnitude, here as a bit count).
    pub fn height(&self) -> usize {
        self.bits()
    }
}

impl<R: Round, const B: Word> Poly<CBig<R, B>> {
    /// The Cauchy root bound `1 + max_{i<n} |aᵢ|/|aₙ|` as a real `CBig` (the disk
    /// `|z| ≤ R` contains every root).
    fn cauchy_bound(&self) -> CBig<R, B> {
        let lc = self.lc().expect("nonzero").norm();
        let max_ratio = self
            .coeffs()
            .iter()
            .take(self.len() - 1)
            .map(|c| c.norm() / &lc)
            .max()
            .unwrap_or(FBig::ZERO);
        CBig::from(max_ratio + FBig::ONE)
    }

    /// All `n = deg` complex roots by Durand–Kerner/Weierstrass simultaneous iteration:
    /// `zᵢ ← zᵢ − f(zᵢ)/(aₙ·∏_{j≠i}(zᵢ − zⱼ))`, run for exactly `iterations` rounds at
    /// `prec` working bits — deterministic (fixed `(0.4+0.9i)^k·R` spiral initial
    /// guesses, fixed round count), quadratically convergent for well-separated roots.
    ///
    /// The coefficients are bumped to `prec` bits first (`From<IBig>` floats carry only
    /// their minimal precision, and dashu's operator semantics take the operand max —
    /// without the bump a few iterations collapse to rounding noise). The roots come back
    /// in the iteration's slot order (an eigenvalue-style labeling, not sorted — complex
    /// values admit no compatible order); pair with a `CBall` evaluation to certify each
    /// root (the crate tests do exactly that). A degree-`n` input returns exactly `n`
    /// values counted with multiplicity.
    pub fn roots_complex(&self, prec: usize, iterations: usize) -> Vec<CBig<R, B>> {
        let n = match self.degree() {
            Some(n) if n >= 1 => n,
            _ => return Vec::new(),
        };
        // The working copy at prec bits (per part — CBig has no whole-value bump).
        let lift = |c: &CBig<R, B>| -> CBig<R, B> {
            let (re, im) = c.clone().into_parts();
            CBig::from_parts(
                re.with_precision(prec).value(),
                im.with_precision(prec).value(),
            )
        };
        let work: Poly<CBig<R, B>> = self.iter().map(lift).collect();
        let lc = work.lc().expect("nonzero").clone();

        // The classic DK spiral: z_k = R·s^k with s = 0.4 + 0.9i (|s| < 1, non-real —
        // spreads the guesses off the real axis and off each other). The constants come
        // from exact rationals (FBig has no f64 constructor).
        let bound = work.cauchy_bound();
        let part = |num: u32, den: u32| -> FBig<R, B> {
            (RBig::from(num) / RBig::from(den))
                .to_float(prec.max(53))
                .value()
        };
        let spiral = CBig::from_parts(part(2, 5), part(9, 10));
        let mut zs: Vec<CBig<R, B>> = (0..n)
            .scan(CBig::ONE, |acc, _| {
                *acc = acc.clone() * &spiral;
                Some(acc.clone() * &bound)
            })
            .collect();

        for _ in 0..iterations {
            let fvals: Vec<CBig<R, B>> = zs.iter().map(|z| work.eval_at(z)).collect();
            let mut updated = zs.clone();
            for i in 0..n {
                let mut denom = lc.clone();
                for j in 0..n {
                    if i != j {
                        denom *= zs[i].clone() - zs[j].clone();
                    }
                }
                updated[i] = zs[i].clone() - fvals[i].clone() / denom;
            }
            zs = updated;
        }
        zs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::Abs;
    use dashu_float::round::mode::HalfEven;
    use dashu_int::IBig;
    use dashu_ratio::RBig;

    use crate::poly::{IntPoly, Poly};

    type F2 = FBig<HalfEven, 2>;
    type C2 = CBig<HalfEven, 2>;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn fp(c: &[i64]) -> Poly<F2> {
        c.iter().map(|&x| F2::from(IBig::from(x))).collect()
    }

    fn cp(c: &[i64]) -> Poly<C2> {
        c.iter().map(|&x| C2::from(IBig::from(x))).collect()
    }

    /// |a − exact| ≤ 2^tol_bits · (1 + |exact|) — a `prec − log₂ n`-style slack.
    fn within(a: &F2, exact: &RBig, tol_bits: usize) -> bool {
        let b = exact.to_float(200).value();
        let d = (a.clone() - b.clone()).abs();
        let tol = F2::from(IBig::ONE) >> tol_bits as isize;
        d <= tol * (b.abs() + F2::ONE)
    }

    #[test]
    fn mul_prec_agrees_with_exact() {
        let f = fp(&[-1, 2, 0, 1]);
        let g = fp(&[3, -1, 4]);
        let got = f.mul_prec(&g, 64);

        let rf: Poly<RBig> = [-1, 2, 0, 1].iter().map(|&x| RBig::from(x)).collect();
        let rg: Poly<RBig> = [3, -1, 4].iter().map(|&x| RBig::from(x)).collect();
        let exact = rf.mul(&rg);
        assert_eq!(got.degree(), exact.degree());
        for (a, e) in got.iter().zip(exact.iter()) {
            assert!(within(a, e, 45), "coefficient {a} vs exact {e}");
        }

        // Higher precision tightens: at 128 bits the slack shrinks accordingly.
        let tight = f.mul_prec(&g, 128);
        for (a, e) in tight.iter().zip(exact.iter()) {
            assert!(within(a, e, 100), "coefficient {a} vs exact {e}");
        }
    }

    #[test]
    fn eval_prec_and_div_prec() {
        // eval at x = 3/2 against the exact rational evaluation.
        let f = fp(&[6, 7, 1]);
        let x = (RBig::from(3) / RBig::from(2)).to_float(100).value();
        let got = f.eval_prec(&x, 64);
        let exact = RBig::from(6)
            + RBig::from(7) * RBig::from(3) / RBig::from(2)
            + RBig::from(9) / RBig::from(4); // 12.75
        assert!(within(&got, &exact, 45));

        // div_prec on an exact division: (x+1)(x+2)² / (x+2) = (x+1)(x+2) numerically.
        let num = fp(&[4, 8, 5, 1]); // (x+1)(x+2)² = x³+5x²+8x+4
        let den = fp(&[2, 1]);
        let q = num.div_prec(&den, 80);
        let rq: Poly<RBig> = [2, 3, 1].iter().map(|&x| RBig::from(x)).collect(); // (x+1)(x+2)
        assert_eq!(q.degree(), rq.degree());
        for (a, e) in q.iter().zip(rq.iter()) {
            assert!(within(a, e, 60), "quotient coefficient {a} vs exact {e}");
        }
    }

    #[test]
    fn bits_and_height() {
        // Bit-length semantics on values away from exact powers of two (where the 8-bit
        // log2 estimate is unambiguous): 5 → 3, 9 → 4, 7 → 3.
        assert_eq!(fp(&[1, 0, 5]).bits(), 3);
        assert_eq!(fp(&[3, 0, 9]).bits(), 4);
        assert_eq!(fp(&[0, 7]).height(), 3);
    }

    #[test]
    fn wdk_roots_are_certified_and_match_exact_isolation() {
        // (x² − 2)(x + 1): roots −√2, −1, √2. Every DK output is ball-certified
        // (f(z ± 2^−25) contains 0) and the real roots match Stage 15's isolation.
        let f = cp(&[-2, -2, 1, 1]);
        let roots = f.roots_complex(100, 80);
        assert_eq!(roots.len(), 3);

        let cert = |z: &C2| -> bool {
            use dashu_ball::{Ball, CBall, Radius};
            let (zre, zim) = z.clone().into_parts();
            let zb = CBall::from_parts(
                Ball::from_fbig(zre).add_error(Radius::from_pow2(-25)),
                Ball::from_fbig(zim).add_error(Radius::from_pow2(-25)),
            );
            let mut acc = CBall::from_parts(Ball::ZERO, Ball::ZERO);
            for c in f.coeffs().iter().rev() {
                let (cre, cim) = c.clone().into_parts();
                acc = acc.mul(&zb, 64);
                acc = acc.add(
                    &CBall::from_parts(Ball::from_fbig(cre), Ball::from_fbig(cim)),
                    64,
                );
            }
            acc.contains_zero()
        };
        for z in &roots {
            assert!(cert(z), "uncertified root {z:?}");
        }

        // The real roots: sort the real parts; compare with the exact isolating intervals
        // of the integer twin.
        let mut reals: Vec<F2> = roots
            .iter()
            .filter(|z| (*z).clone().into_parts().1.abs() < (F2::from(2) >> 20isize))
            .map(|z| z.clone().into_parts().0)
            .collect();
        reals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(reals.len(), 3, "all three roots are (numerically) real");
        let exact_ivs = ip(&[-2, -2, 1, 1]).isolating_intervals();
        for (_z, iv) in reals.iter().zip(exact_ivs.iter()) {
            // The root lies inside the isolating interval: |z − midpoint| ≤ half-width
            // (± a hair for the coarse bisection vs the converged float).
            let m = ((iv.0.clone() + iv.1.clone()) / RBig::from(2u8))
                .to_float(120)
                .value();
            let half = ((iv.1.clone() - iv.0.clone()) / RBig::from(2u8))
                .to_float(120)
                .value()
                + (F2::from(2) >> 20isize);
            assert!(
                (_z.clone() - m).abs() <= half,
                "root {_z} outside its isolating interval {_z:?} vs {iv:?}"
            );
        }
    }

    #[test]
    fn wdk_satisfies_vieta_on_x_cubed_minus_one() {
        // x³ − 1: roots {1, ω, ω²} — sum = 0, product = (−1)³·(−1) = 1.
        let f = cp(&[-1, 0, 0, 1]);
        let roots = f.roots_complex(100, 80);
        assert_eq!(roots.len(), 3);
        let mut sum = C2::ZERO;
        let mut product = C2::ONE;
        for z in &roots {
            sum += z.clone();
            product *= z.clone();
        }
        let eps = F2::from(2) >> 30;
        assert!(sum.norm() < eps, "root sum {sum:?}");
        assert!(
            (product.clone() - C2::ONE).norm() < eps,
            "root product {product:?}"
        );
    }

    #[test]
    fn conversions_and_rational_lifting() {
        use crate::lift::CanLiftRational;

        // IntPoly → float/complex tiers. From<IBig> carries each integer's minimal
        // precision (dashu operators take the operand max), so equality checks go through
        // eval_prec at a common working precision.
        let f = ip(&[-2, 0, 1]);
        let ff: Poly<F2> = Poly::from(&f);
        let x = F2::from(IBig::from(3)).with_precision(64).value();
        let seven = F2::from(IBig::from(7)).with_precision(64).value();
        assert_eq!(ff.eval_prec(&x, 64), seven);
        let fc: Poly<C2> = Poly::from(&f);
        let lift_c =
            |n: i64| CBig::from_parts(F2::from(IBig::from(n)).with_precision(64).value(), F2::ZERO);
        let got = fc.eval_at(&lift_c(3));
        assert_eq!(got.clone().into_parts().0.with_precision(64).value(), seven);
        assert!(got.clone().into_parts().1 == F2::ZERO);

        // CanLiftRational: dyadic denominators lift in base 2; others don't.
        assert!(F2::from_rational(&(RBig::from(1) / RBig::from(4))).is_some());
        assert!(F2::from_rational(&(RBig::from(7) / RBig::from(8))).is_some());
        assert!(F2::from_rational(&(RBig::from(1) / RBig::from(3))).is_none());
        type Dec = FBig<HalfEven, 10>;
        assert!(Dec::from_rational(&(RBig::from(1) / RBig::from(5))).is_some()); // 0.2 exact
        assert!(Dec::from_rational(&(RBig::from(1) / RBig::from(3))).is_none());
        assert!(C2::from_rational(&(RBig::from(1) / RBig::from(4))).is_some());
        assert!(C2::from_rational(&(RBig::from(1) / RBig::from(3))).is_none());
    }
}
