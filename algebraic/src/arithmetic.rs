//! Arithmetic: the **rational fast paths** — `neg`, `recip`, `abs`
//! and the operand-is-rational transforms — and the **general engine** for
//! irrational pairs: bivariate resultant → factorization → root identification.
//!
//! The fast paths are ring automorphisms of ℚ[x] — reflection `x ↦ −x`, translation
//! `x ↦ x + p/q`, dilation `x ↦ (p/q)·x`, inversion `x ↦ 1/x` — so the image of an
//! irreducible polynomial is irreducible up to a rational scalar, and the canonical form
//! (primitive, positive lc) is restored by content removal. No factorization, no
//! resultants: polynomial-transform cost only.
//!
//! The general engine computes the exact resultant `Res_y(P(y), Q(x ∓ y))` — a
//! polynomial in `x` — by the **subresultant PRS chain** (Brown 1978, the same recipe as
//! `dashu-poly`'s `gcd`/`resultant`: every pseudo-remainder is divided by the exact
//! leading-coefficient correction β, keeping the `IntPoly` coefficients at subresultant
//! size instead of swelling by an `lc`-power at every step) over polynomials in `y` whose
//! coefficients are themselves `IntPoly`s (polynomials in `x`). A multiple would suffice
//! for correctness — the factor-and-identify step selects the irreducible factor
//! isolating a root in the exact target interval and retries under refinement until
//! exactly one qualifies — but the exact resultant keeps the spurious-root count minimal
//! and the chain fast; up to the degree-swap sign (a unit) the terminal scalar
//! subresultant is the resultant itself.

use dashu_base::Sign;
use dashu_int::IBig;
use dashu_poly::{IntPoly, factor_over_z};
use dashu_ratio::RBig;

use crate::cmp::bisect_once;
use crate::number::RealAlgebraic;

impl RealAlgebraic {
    /// The additive inverse `−self`.
    ///
    /// `P(−x)` on the flipped interval `(−hi, −lo)` — the reflection automorphism.
    pub fn neg(&self) -> Self {
        let reflected = Self::reflect(&self.poly);
        Self::from_parts(
            Self::canonical_poly(reflected),
            -self.hi.clone(),
            -self.lo.clone(),
        )
    }

    /// The absolute value `|self|`.
    pub fn abs(&self) -> Self {
        if self.sign() == Sign::Negative {
            self.neg()
        } else {
            self.clone()
        }
    }

    /// The multiplicative inverse `1/self`.
    ///
    /// The reversed polynomial `x^n·P(1/x)` on the inverted interval `(1/hi, 1/lo)`
    /// (refined first when the current interval straddles zero — the inversion of an
    /// interval containing 0 is not an interval).
    ///
    /// # Panics
    ///
    /// Panics when `self` is zero (a zero value has constant term 0 and no inverse).
    pub fn recip(&self) -> Self {
        assert!(
            !self.is_zero(),
            "reciprocal of zero: the value has no inverse"
        );
        if self.lo == self.hi {
            let inv = &RBig::ONE / &self.lo;
            return Self::from_rational(&inv);
        }
        let mut lo = self.lo.clone();
        let mut hi = self.hi.clone();
        // Push zero out of the interval (the value is nonzero, so this terminates).
        while lo <= RBig::ZERO && RBig::ZERO <= hi {
            bisect_once(&self.poly, &mut lo, &mut hi);
        }
        let reversed = IntPoly::from_vec(self.poly.coeffs().iter().rev().cloned().collect());
        Self::from_parts(
            Self::canonical_poly(reversed),
            RBig::ONE / &hi,
            RBig::ONE / &lo,
        )
    }

    /// `self + r` for the rational `r = p/q` — the translation automorphism, kept
    /// integer-only: `Q(x) = S(q·x − p)` where `S(y) = q^n·P(y/q)` (the coefficient
    /// map `aᵢ ↦ aᵢ·q^(n−i)`). `S`'s roots are `q·αᵢ`, so `Q` vanishes exactly at
    /// `x = αᵢ + p/q` — the translated conjugates, no rational-coefficient polynomial
    /// ever built.
    ///
    /// This is the rational-operand fast path: irreducibility is preserved by the
    /// automorphism — no resultant, no factorization.
    pub fn add_rational(&self, r: &RBig) -> Self {
        if self.lo == self.hi {
            return Self::from_rational(&(&self.lo + r));
        }
        let p = r.numerator().clone();
        let q = IBig::from(r.denominator().clone());
        let n = self.degree();
        let scaled: Vec<IBig> = self
            .poly
            .coeffs()
            .iter()
            .enumerate()
            .map(|(i, a)| a.clone() * q.pow(n - i))
            .collect();
        let s = IntPoly::from_vec(scaled);
        let shifted = s.compose(&IntPoly::from_vec(vec![-p, q]));
        Self::from_parts(Self::canonical_poly(shifted), &self.lo + r, &self.hi + r)
    }

    /// `self · r` for the rational `r = p/q ≠ 0` — the dilation automorphism
    /// `p^n·P((q/p)·x)` as the integer coefficient map `aᵢ ↦ aᵢ·p^(n−i)·q^i` (the
    /// roots scale to `(p/q)·αᵢ`); `r = 0` collapses to zero.
    ///
    /// This is the rational-operand fast path — no resultant, no factorization.
    pub fn mul_rational(&self, r: &RBig) -> Self {
        if r.is_zero() {
            return Self::zero();
        }
        if self.lo == self.hi {
            return Self::from_rational(&(&self.lo * r));
        }
        let (num, den) = (r.numerator().clone(), IBig::from(r.denominator().clone()));
        let n = self.degree();
        let coeffs: Vec<IBig> = self
            .poly
            .coeffs()
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let mut c = a.clone() * num.pow(n - i);
                if i > 0 {
                    c *= den.pow(i);
                }
                c
            })
            .collect();
        let scaled = IntPoly::from_vec(coeffs);
        let (lo, hi) = if r.sign() == Sign::Positive {
            ((&self.lo * r), (&self.hi * r))
        } else {
            ((&self.hi * r), (&self.lo * r))
        };
        Self::from_parts(Self::canonical_poly(scaled), lo, hi)
    }
}

// ---------------------------------------------------------------------------
// The general engine: bivariate resultant → factor → root identification.
// ---------------------------------------------------------------------------

// Coefficient-slice kernels for polynomials in `y` with `IntPoly` (polynomial in `x`)
// coefficients. `dashu-poly`'s own kernels are tier-bound (`C: Ring`) and `Poly`
// deliberately never implements the ring tier, so these run on plain data using
// `IntPoly`'s public add/sub/mul — plain data, no tier needed.

/// Schoolbook convolution in `y`, trailing zero-coefficients trimmed.
fn conv_y(a: &[IntPoly], b: &[IntPoly]) -> Vec<IntPoly> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![IntPoly::new(); a.len() + b.len() - 1];
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            let t = out[i + j].add(&ai.mul(bj));
            out[i + j] = t;
        }
    }
    trim_y(out)
}

/// `a + c` (adding a constant coefficient in `y`).
fn add_const_y(mut a: Vec<IntPoly>, c: IntPoly) -> Vec<IntPoly> {
    if a.is_empty() {
        a.push(c);
    } else {
        a[0] = a[0].add(&c);
    }
    trim_y(a)
}

fn trim_y(mut v: Vec<IntPoly>) -> Vec<IntPoly> {
    while v.last().is_some_and(|p| p.is_zero()) {
        v.pop();
    }
    v
}

/// The canonical Collins pseudo-remainder in `y`: `β^{degA − degB + 1}·(a mod b)` over
/// the fraction field (`β` = `b`'s leading coefficient). Each elimination step multiplies
/// the running dividend by `β` once; an abnormal step (the leading terms canceling down
/// more than one degree) exits the loop early, so the missing `β`-power is multiplied
/// back at the end — `dashu-poly`'s `pseudo_divrem` shortfall discipline. Requires
/// `deg a ≥ deg b ≥ 1`.
fn prem_y(a: &[IntPoly], b: &[IntPoly]) -> Vec<IntPoly> {
    debug_assert!(!b.is_empty() && b.len() >= 2 && a.len() >= b.len());
    let d = b.last().expect("nonempty").clone();
    let expected_steps = a.len() - b.len() + 1;
    let mut steps = 0usize;
    let mut r: Vec<IntPoly> = a.to_vec();
    while r.len() >= b.len() {
        let k = r.len() - b.len();
        let c = r.last().expect("loop guard").clone();
        // r ← d·r − c·y^k·b (the leading term cancels exactly, in any ring)
        for x in r.iter_mut() {
            *x = x.mul(&d);
        }
        for (j, bj) in b.iter().enumerate() {
            let t = r[k + j].sub(&c.mul(bj));
            r[k + j] = t;
        }
        steps += 1;
        r = trim_y(r);
    }
    // Scale up to the canonical exponent β^(degA − degB + 1).
    for _ in steps..expected_steps {
        for x in r.iter_mut() {
            *x = x.mul(&d);
        }
    }
    r
}

/// Exact division in `ℤ[x]` — the subresultant chain's β-divisions, exact by Brown's
/// theorem: pseudo-division (canonical `lc`-power scaling), then the scalar scaling
/// divided off coefficient-wise.
fn exact_div_x(a: &IntPoly, b: &IntPoly) -> IntPoly {
    debug_assert!(!b.is_zero());
    let (q, r, delta) = a.pseudo_divrem(b);
    debug_assert!(
        r.is_zero(),
        "Brown's theorem guarantees this division is exact"
    );
    q.coeffs().iter().map(|c| c / &delta).collect()
}

/// The resultant `Res_y(a, b)` as a polynomial in `x` — up to the degree-swap sign, a
/// unit: the callers need every conjugate value that annihilates it, and a sign changes
/// no roots. Runs Brown's subresultant PRS (`dashu-poly`'s `subresultant_prs` verbatim,
/// lifted from univariate `ℤ` coefficients to `ℤ[x]` coefficients): the state machine
/// `β = −lc·c^δ`, `c ← (−lc)^(δ) / c^(δ−1)` divides every pseudo-remainder by the exact
/// leading-coefficient correction, keeping the coefficient polynomials at subresultant
/// size where the raw pseudo-PRS would swell by an `lc`-power per step.
pub(crate) fn resultant_multiple(prev: Vec<IntPoly>, cur: Vec<IntPoly>) -> IntPoly {
    // Order by degree (the swap's (−1)^{mn} sign is a unit — no root changes).
    let (f, mut g) = if prev.len() < cur.len() {
        (cur, prev)
    } else {
        (prev, cur)
    };
    if f.is_empty() || g.is_empty() {
        panic!("the resultant vanished: a common y-factor in the input pair");
    }
    if g.len() == 1 {
        // Res(f, c) = c^deg f
        let c = g[0].clone();
        debug_assert!(!c.is_zero(), "a zero constant means a common y-factor");
        return c.pow(f.len() - 1);
    }
    let mut d = f.len() - g.len();
    // First remainder: the canonical pseudo-remainder, sign-folded by (−1)^(δ+1).
    let mut h = prem_y(&f, &g);
    assert!(
        !h.is_empty(),
        "a zero pseudo-remainder means a common y-factor (Res = 0)"
    );
    if d % 2 == 0 {
        for p in &mut h {
            *p = -std::mem::replace(p, IntPoly::new());
        }
    }
    let mut lc = g.last().expect("nonempty").clone();
    let mut c = -lc.pow(d);
    let mut s_last = lc.pow(d);
    while !h.is_empty() {
        let ng = h;
        let nd = g.len() - ng.len();
        // β = −lc·c^nd — the exact divisor of the coming pseudo-remainder.
        let beta = -(&lc * &c.pow(nd));
        let prem = if ng.len() == 1 {
            Vec::new() // the pseudo-remainder by a nonzero constant is zero
        } else {
            prem_y(&g, &ng)
        };
        assert!(
            ng.len() == 1 || !prem.is_empty(),
            "a zero pseudo-remainder means a common y-factor (Res = 0)"
        );
        let nh: Vec<_> = prem.into_iter().map(|p| exact_div_x(&p, &beta)).collect();
        let nlc = ng.last().expect("nonempty").clone();
        d = nd;
        let nc = if d > 1 {
            exact_div_x(&(-nlc.clone()).pow(d), &c.pow(d - 1))
        } else {
            -nlc.clone()
        };
        s_last = -nc.clone();
        g = ng;
        h = nh;
        lc = nlc;
        c = nc;
    }
    // The last scalar subresultant: the resultant itself (up to the swap sign).
    s_last
}

/// The sum candidate: `G(x) ∼ Res_y(P(y), Q(x − y))` — roots exactly the conjugate sums
/// `αᵢ + βⱼ` (plus spurious ones from the multiple).
pub(crate) fn sum_candidate(p: &IntPoly, q: &IntPoly) -> IntPoly {
    // Q(x − y) by Horner in y over the degree-1 base [x, −1].
    let base = [IntPoly::monomial(1), -IntPoly::one()];
    let mut acc: Vec<IntPoly> = Vec::new();
    for c in q.coeffs().iter().rev() {
        acc = conv_y(&acc, &base);
        acc = add_const_y(acc, IntPoly::constant(c.clone()));
    }
    let a: Vec<IntPoly> = p
        .coeffs()
        .iter()
        .map(|c| IntPoly::constant(c.clone()))
        .collect();
    resultant_multiple(a, acc)
}

/// The product candidate: `G(x) ∼ Res_y(P(y), y^m·Q(x/y))` — roots exactly the conjugate
/// products `αᵢ·βⱼ` (`m = deg Q`; requires `Q(0) ≠ 0`, i.e. a nonzero `b` — the callers
/// guarantee it).
pub(crate) fn product_candidate(p: &IntPoly, q: &IntPoly) -> IntPoly {
    let m = q.degree().expect("nonconstant");
    let mut rev = vec![IntPoly::new(); m + 1];
    for (j, bj) in q.coeffs().iter().enumerate() {
        rev[m - j] = IntPoly::monomial_coeff(bj.clone(), j);
    }
    debug_assert_eq!(rev.last().map(|p| p.degree()), Some(Some(0)));
    let a: Vec<IntPoly> = p
        .coeffs()
        .iter()
        .map(|c| IntPoly::constant(c.clone()))
        .collect();
    resultant_multiple(a, rev)
}

/// The endpoint-arithmetic target interval containing `a ∘ b` (sums for `Sum`, the four
/// endpoint products' min/max for `Product` — over-approximations: they may contain
/// other conjugate values too).
fn target_interval(a_iv: &(RBig, RBig), b_iv: &(RBig, RBig), product: bool) -> (RBig, RBig) {
    if !product {
        return ((&a_iv.0 + &b_iv.0), (&a_iv.1 + &b_iv.1));
    }
    let mut cands = [
        (&a_iv.0 * &b_iv.0),
        (&a_iv.0 * &b_iv.1),
        (&a_iv.1 * &b_iv.0),
        (&a_iv.1 * &b_iv.1),
    ];
    cands.sort();
    let mut it = cands.into_iter();
    let lo = it.next().expect("four candidates");
    let hi = it.last().expect("four candidates");
    (lo, hi)
}

impl RealAlgebraic {
    /// The general engine for irrational pairs: resultant candidate → factorization
    /// (once, cached across retries) → root identification.
    ///
    /// The retry criterion: refine until the target isolates **exactly one distinct
    /// root of the whole candidate** — then the unique irreducible factor owning that
    /// root is the minimal polynomial. (Selecting on "exactly one *factor* has one root
    /// inside" is unsound: a spurious noise factor can qualify alone while the true
    /// factor still holds two conjugate roots in a wide target.)
    ///
    /// Termination: the target always contains the value (endpoint arithmetic) and
    /// shrinks to it under refinement; every other conjugate value is a fixed positive
    /// distance away, so the isolation arrives in finitely many steps.
    pub(crate) fn combine(a: &Self, b: &Self, product: bool) -> Self {
        debug_assert!(!a.is_rational() && !b.is_rational());
        let candidate = if product {
            product_candidate(&a.poly, &b.poly)
        } else {
            sum_candidate(&a.poly, &b.poly)
        };
        let (_, factors) = factor_over_z(&candidate);

        let mut a_iv = (a.lo.clone(), a.hi.clone());
        let mut b_iv = (b.lo.clone(), b.hi.clone());
        let mut target = target_interval(&a_iv, &b_iv, product);
        loop {
            if candidate.count_real_roots(&target.0, &target.1) == 1 {
                return Self::identified(&factors, target);
            }
            bisect_once(&a.poly, &mut a_iv.0, &mut a_iv.1);
            bisect_once(&b.poly, &mut b_iv.0, &mut b_iv.1);
            target = target_interval(&a_iv, &b_iv, product);
        }
    }

    /// The finish of every factor-and-identify loop (shared by the
    /// arithmetic engine and root extraction): given the candidate's factorization and a
    /// target interval isolating exactly one distinct root of the whole candidate, the
    /// unique factor owning that root is the minimal polynomial, and the target is its
    /// isolating interval (a linear owner is the rational collapse).
    pub(crate) fn identified(factors: &[(IntPoly, usize)], target: (RBig, RBig)) -> Self {
        let owner = factors
            .iter()
            .map(|(f, _)| f)
            .find(|f| f.count_real_roots(&target.0, &target.1) == 1)
            .expect("the isolated root's owner is among the factors");
        if owner.degree() == Some(1) {
            let num = -owner.coeff(0).expect("linear");
            let den = owner.coeff(1).expect("linear").clone();
            let root = RBig::from_parts_signed(num, den);
            return Self::from_rational(&root);
        }
        // The target endpoints are rational, and a nonlinear irreducible has no rational
        // root — they cannot be roots of the owner, so the isolated root is interior:
        // the invariants hold as-is.
        Self::from_parts(owner.clone(), target.0, target.1)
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

    /// The pre-subresultant engine: the raw pseudo-PRS accumulating every
    /// leading-coefficient correction — `D(x)·Res` for some `D ≠ 0`. The differential
    /// below pins that the live chain's terminal (the exact resultant, up to the unit
    /// sign) divides this multiple.
    fn resultant_multiple_naive(mut prev: Vec<IntPoly>, mut cur: Vec<IntPoly>) -> IntPoly {
        if prev.len() < cur.len() {
            core::mem::swap(&mut prev, &mut cur);
        }
        let mut g = IntPoly::one();
        loop {
            if cur.len() == 1 {
                return g.mul(&cur[0].clone().pow(prev.len().saturating_sub(1)));
            }
            let beta = cur.last().unwrap().clone();
            let mut r: Vec<IntPoly> = prev.to_vec();
            while r.len() >= cur.len() {
                let k = r.len() - cur.len();
                let c = r.last().unwrap().clone();
                for x in r.iter_mut() {
                    *x = x.mul(&beta);
                }
                for (j, bj) in cur.iter().enumerate() {
                    r[k + j] = r[k + j].sub(&c.mul(bj));
                }
                while r.last().is_some_and(|p| p.is_zero()) {
                    r.pop();
                }
            }
            g = g.mul(&beta.pow(prev.len() - r.len()));
            prev = cur;
            cur = r;
        }
    }

    #[test]
    fn subresultant_chain_returns_the_exact_resultant() {
        // Random-ish y-pairs with polynomial coefficients: the exact resultant must
        // divide the naive multiple, on regular chains and abnormal-drop chains alike.
        let mk = |cs: &[&[i64]]| -> Vec<IntPoly> { cs.iter().map(|c| ip(c)).collect() };
        let pairs = [
            // (y² + x·y + 1, y + x) — a regular degree pattern.
            (mk(&[&[1], &[0, 1], &[1, 0, 1]]), mk(&[&[0, 1], &[1]])),
            // (y² − x², y − x) — common factor shape through the composition path: the
            // sum candidate of (√2-rooted polys) keeps it factor-free instead.
            (
                mk(&[&[-2, 0, 1], &[0], &[1]]),
                mk(&[&[-1, 0, 1], &[1, 0, 1]]),
            ),
            // Cubic × quadratic with fat interior coefficients (abnormal drops likely).
            (
                mk(&[&[3, -5], &[1, 1, 1], &[-2], &[7, 0, 0, 1]]),
                mk(&[&[1, 2], &[-3, 4, 5], &[9, 0, 1]]),
            ),
            // Degree-equal start (δ = 0 branch of the state machine).
            (
                mk(&[&[1], &[0, 1], &[2, 0, 3]]),
                mk(&[&[-1, 1], &[4], &[0, 0, 1]]),
            ),
        ];
        for (a, b) in pairs {
            let exact = resultant_multiple(a.clone(), b.clone());
            let naive = resultant_multiple_naive(a, b);
            assert!(!exact.is_zero());
            let (_, rem, _) = naive.pseudo_divrem(&exact);
            assert!(
                rem.is_zero(),
                "the exact resultant must divide any multiple: {exact:?} ∤ {naive:?}"
            );
        }
    }

    fn sqrt2() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap()
    }

    fn root4() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-2, 0, 0, 0, 1]), 1).unwrap()
    }

    fn cbrt10() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-10, 0, 0, 1]), 0).unwrap()
    }

    fn phi() -> RealAlgebraic {
        RealAlgebraic::root_of(&ip(&[-1, -1, 1]), 1).unwrap()
    }

    #[test]
    fn neg_reflects_everything() {
        let v = sqrt2();
        let nv = v.neg();
        // Even degree: the polynomial is reflection-invariant.
        assert_eq!(nv.minimal_polynomial(), ip(&[-2, 0, 1]));
        assert!(nv < r(0));
        // Odd degree: x³ − 10 reflects to x³ + 10 (canonical).
        let nc = cbrt10().neg();
        assert_eq!(nc.minimal_polynomial(), ip(&[10, 0, 0, 1]));
        assert!(nc.to_integer_floor() <= IBig::from(-2));
        assert!(nc < r(-2));
        // Involution, exactly.
        assert_eq!(nv.neg(), v);
        assert_eq!(nc.neg(), cbrt10());
        // Rationals.
        assert_eq!(RealAlgebraic::from(3).neg(), RealAlgebraic::from(-3));
        assert_eq!(
            RealAlgebraic::from(rbig!(1 / 2)).neg(),
            RealAlgebraic::from(rbig!(-1 / 2))
        );
        // Quartic (even) and its exact double-negation.
        assert_eq!(root4().neg().neg(), root4());
        assert!(root4().neg() < r(0));
    }

    #[test]
    fn recip_reverses() {
        let v = sqrt2();
        let iv = v.recip();
        // x² − 2 reversed and canonicalized: 2x² − 1.
        assert_eq!(iv.minimal_polynomial(), ip(&[-1, 0, 2]));
        assert!(iv > rbig!(7 / 10) && iv < rbig!(8 / 10));
        assert_eq!(iv.recip(), v);
        // The golden identity: recip(φ − 1) == φ, since φ − 1 = 1/φ.
        let phi_minus_1 = phi().add_rational(&r(-1));
        assert_eq!(phi_minus_1.minimal_polynomial(), ip(&[-1, 1, 1]));
        assert_eq!(phi_minus_1.recip(), phi());
        // A straddling interval must refine before inverting.
        let wide = RealAlgebraic::from_parts(ip(&[-2, 0, 1]), r(-1), r(3));
        let w = wide.recip();
        assert!(w > rbig!(2 / 3) && w < r(1));
        assert_eq!(w, iv);
        // Rationals.
        assert_eq!(
            RealAlgebraic::from(rbig!(22 / 7)).recip(),
            RealAlgebraic::from(rbig!(7 / 22))
        );
        // Zero panics.
        assert!(std::panic::catch_unwind(|| RealAlgebraic::zero().recip()).is_err());
    }

    #[test]
    fn abs_zeroes_the_sign() {
        assert_eq!(sqrt2().neg().abs(), sqrt2());
        assert_eq!(sqrt2().abs(), sqrt2());
        assert_eq!(cbrt10().neg().abs(), cbrt10());
        assert_eq!(RealAlgebraic::zero().abs(), RealAlgebraic::zero());
        assert_eq!(RealAlgebraic::from(-5).abs(), RealAlgebraic::from(5));
    }

    #[test]
    fn add_rational_translates() {
        let v = sqrt2();
        // √2 + 1: (x − 1)² − 2 = x² − 2x − 1.
        let v1 = v.add_rational(&r(1));
        assert_eq!(v1.minimal_polynomial(), ip(&[-1, -2, 1]));
        assert!(v1 > r(2) && v1 < rbig!(5 / 2));
        // √2 − 1: x² + 2x − 1, root ≈ 0.414.
        let vm1 = v.add_rational(&r(-1));
        assert_eq!(vm1.minimal_polynomial(), ip(&[-1, 2, 1]));
        assert!(vm1 > rbig!(2 / 5) && vm1 < rbig!(1 / 2));
        // Round trip: (√2 + 1) − 1 == √2 (translation back).
        assert_eq!(v1.add_rational(&r(-1)), v);
        // Fractional shift: 2^(1/4) + 1/2 ≈ 1.689 keeps degree 4 (and proves the
        // integer-only chain lands on α + p/q, not (α + p)/q).
        let s = root4().add_rational(&rbig!(1 / 2));
        assert_eq!(s.degree(), 4);
        assert!(s > rbig!(3 / 2) && s < r(2));
        assert_eq!(s.add_rational(&rbig!(-1 / 2)), root4());
        // Rational + rational.
        assert_eq!(
            RealAlgebraic::from(rbig!(1 / 6)).add_rational(&rbig!(1 / 3)),
            RealAlgebraic::from(rbig!(1 / 2))
        );
        // Big shifts keep exactness: √2 + 10^30.
        let big = v.add_rational(&RBig::from(IBig::from(10).pow(30)));
        assert_eq!(big.to_integer_floor(), IBig::from(10).pow(30) + IBig::ONE);
    }

    #[test]
    fn mul_rational_dilates() {
        let v = sqrt2();
        // √2/2 = 1/√2: a₂q², so 2x² − 1 — same as recip!
        let half = v.mul_rational(&rbig!(1 / 2));
        assert_eq!(half.minimal_polynomial(), ip(&[-1, 0, 2]));
        assert_eq!(half, v.recip());
        // √2·2: x² − 8.
        let dbl = v.mul_rational(&r(2));
        assert_eq!(dbl.minimal_polynomial(), ip(&[-8, 0, 1]));
        assert!(dbl > r(2) && dbl < r(3));
        // Negative scaling swaps the interval.
        let neg = v.mul_rational(&r(-1));
        assert_eq!(neg, v.neg());
        // Fractional both ways: 2^(1/4)·(3/2), degree stays 4.
        let s = root4().mul_rational(&rbig!(3 / 2));
        assert_eq!(s.degree(), 4);
        assert_eq!(s.mul_rational(&rbig!(2 / 3)), root4());
        // Zero collapses.
        assert!(v.mul_rational(&RBig::ZERO).is_zero());
        // Rational · rational.
        assert_eq!(
            RealAlgebraic::from(rbig!(3 / 4)).mul_rational(&rbig!(2 / 3)),
            RealAlgebraic::from(rbig!(1 / 2))
        );
    }

    #[test]
    fn fast_paths_preserve_the_invariants() {
        // The construction funnel debug-asserts the invariants — exercise a battery of
        // chained fast paths to shake out any canonicalization slip.
        let mut v = root4();
        for k in 0..8 {
            v = v.add_rational(&RBig::from(k));
            v = v.mul_rational(&RBig::from(k + 1));
            if k % 2 == 1 {
                v = v.recip();
            }
            if k % 3 == 0 {
                v = v.neg();
            }
        }
        assert!(!v.is_rational());
        let b = v.to_ball(96);
        assert!(dashu_poly::eval_ball(&v.minimal_polynomial(), &b, 128).contains_zero());
    }

    #[test]
    fn degree_growth_stays_honest_through_chains() {
        // The degree-honesty stress: the engine's factor-and-identify must land on the
        // true minimal polynomial at every step — never a reducible shadow, never an
        // inflated degree that repeated operations fail to collapse.
        let sqrt2 = RealAlgebraic::root_of(&ip(&[-2, 0, 1]), 1).unwrap();
        let sqrt3 = RealAlgebraic::root_of(&ip(&[-3, 0, 1]), 1).unwrap();
        let sqrt5 = RealAlgebraic::root_of(&ip(&[-5, 0, 1]), 1).unwrap();

        // Towering sums: deg(√2+√3) = 4, deg((√2+√3)+√5) = 8 (2·2·2 — the honest max).
        let s23 = &sqrt2 + &sqrt3;
        assert_eq!(s23.degree(), 4);
        let s235 = &s23 + &sqrt5;
        assert_eq!(s235.degree(), 8);
        // Unwinding exactly: ((√2+√3)+√5) − √5 − √3 == √2.
        assert_eq!(&(&s235 - &sqrt5) - &sqrt3, sqrt2);

        // Products collapse by algebra, not by luck: (√2·√3)·√5 = √30, then /√3 = √10.
        let p = &(&sqrt2 * &sqrt3) * &sqrt5;
        assert_eq!(p.degree(), 2);
        assert_eq!(p.minimal_polynomial(), ip(&[-30, 0, 1]));
        let q = &p / &sqrt3;
        assert_eq!(q.minimal_polynomial(), ip(&[-10, 0, 1]));

        // Repeated addition of the same value keeps the degree at its honest minimum
        // (a + a = 2a: degree 2, not 4).
        assert_eq!((&sqrt2 + &sqrt2).degree(), 2);
        assert_eq!(&sqrt2 + &sqrt2, sqrt2.mul_rational(&RBig::from(2)));

        // A powering chain through the engine: (2^(1/4))^3 = 2^(3/4), degree 4.
        let r3 = root4().powi(3);
        assert_eq!(r3.degree(), 4);
        assert_eq!(r3.powi(4), RealAlgebraic::from(8));

        // Self-certify the deepest tower.
        let b = s235.to_ball(128);
        assert!(dashu_poly::eval_ball(&s235.minimal_polynomial(), &b, 128).contains_zero());
    }

    #[test]
    fn close_conjugate_arithmetic_resolves() {
        // The 2⁻⁴⁰-close conjugate pair (1 ± 2⁻⁴⁰√3) through the engine: the product
        // is the rational 1 − 3·2⁻⁸⁰ exactly, and the sum is exactly 2.
        let f = {
            let big = IBig::ONE << 80usize;
            IntPoly::from_vec(vec![
                big.clone() - IBig::from(3),
                -(big.clone() << 1usize),
                big,
            ])
        };
        let lo = RealAlgebraic::root_of(&f, 0).unwrap();
        let hi = RealAlgebraic::root_of(&f, 1).unwrap();
        let sum = &lo + &hi;
        assert!(sum.is_rational());
        assert_eq!(sum, RealAlgebraic::from(2));
        let prod = &lo * &hi;
        assert!(prod.is_rational());
        let expect = RBig::ONE - RBig::from(IBig::from(3)) / RBig::from(IBig::ONE << 80usize);
        assert_eq!(prod, RealAlgebraic::from(expect));
    }
}
