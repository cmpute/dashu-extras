//! The real quadratic surd — an exact element `(p + q·√d)/r` of ℚ(√d) in canonical
//! integer form.
//!
//! The representation is the canonical integer quadruple: four `IBig`s beat
//! the five-to-six of an `RBig` pair, arithmetic is raw integer mul/add with one three-way
//! gcd per op, and the continued-fraction engine consumes exactly this shape. Canonicality
//! makes equality structural — `{1, √d}` is ℚ-linearly independent for squarefree `d > 1`,
//! so equal values have equal quadruples.
//!
//! # One value, one field
//!
//! Binary arithmetic requires the operands to live in a common quadratic field: equal
//! radicands, or either side rational (`d = 1`). Mixed irrational fields panic (`√2 + √3`
//! is a genuine degree-4 number) — the `dashu-int` modular-ring precedent of panicking as
//! runtime enforcement of "one value, one ring". Comparison has no such restriction
//! (distinct fields never intersect outside ℚ, so ordering stays decidable).

use core::cmp::Ordering;
use dashu_base::{DivRem, Sign, SquareRoot, UnsignedAbs};
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;

use crate::kernel::{SurdKernels, canonicalize_rational_parts, canonicalize_surd_parts};

/// An exact element `(p + q·√d)/r` of a real quadratic field ℚ(√d), in canonical form.
///
/// # Invariants (canonical form)
///
/// 1. `r > 0` and `gcd(|p|, |q|, r) = 1` (a three-way primitive triple).
/// 2. `q ≠ 0` ⟹ `d` is squarefree and `d > 1`; `q = 0` ⟹ `d = 1` (the rational case —
///    rationals embed in every field, and the canonical `d = 1` keeps `Eq` structural).
/// 3. `p` and `q` may take any signs (`a − b√d` is a legitimate value).
///
/// Construction normalizes: [`QuadraticSurd::new`] reduces `d` to its squarefree part by
/// trial division (correct for any size, fast for the small `d` that dominates practice)
/// and folds the square factor into `q`; the trusted spelling [`QuadraticSurd::new_squarefree`]
/// skips the reduction under a debug assertion. All arithmetic output re-canonicalizes
/// (the kernels are shared with `ComplexQuadraticSurd`, whose radicands are negative —
/// the sign of `d` enters no arithmetic path).
///
/// # Examples
///
/// ```
/// use dashu_quadratic::QuadraticSurd;
///
/// let sqrt2 = QuadraticSurd::sqrt_part(2);
/// let phi = QuadraticSurd::new(1, 1, 5, 2); // (1 + √5)/2
/// let one = QuadraticSurd::ONE;
/// assert_eq!(&phi * &phi, &phi + &one); // φ² = φ + 1, exactly
/// assert_eq!(sqrt2.to_string(), "√2");
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QuadraticSurd {
    /// Numerator of the rational part.
    pub(crate) p: IBig,
    /// Numerator of the surd coefficient (of `√d`).
    pub(crate) q: IBig,
    /// The radicand: squarefree, `d > 1` when `q ≠ 0`; `d = 1` when `q = 0`.
    pub(crate) d: IBig,
    /// The common denominator, `r > 0`.
    pub(crate) r: IBig,
}

impl QuadraticSurd {
    /// The additive identity.
    pub const ZERO: QuadraticSurd = QuadraticSurd {
        p: IBig::ZERO,
        q: IBig::ZERO,
        d: IBig::ONE,
        r: IBig::ONE,
    };

    /// The multiplicative identity.
    pub const ONE: QuadraticSurd = QuadraticSurd {
        p: IBig::ONE,
        q: IBig::ZERO,
        d: IBig::ONE,
        r: IBig::ONE,
    };

    /// Constructs `(p + q·√d)/r`, normalizing `d` to its squarefree part (folding the
    /// square factor into `q`) and reducing the quadruple to canonical form.
    ///
    /// The squarefree reduction is trial division: correct for a `d` of any size, with
    /// `O(√d)` cost — fast for the small radicands that dominate practice.
    ///
    /// # Panics
    ///
    /// If `r = 0`, or if `d ≤ 0`.
    #[track_caller]
    pub fn new<T: Into<IBig>>(p: T, q: T, d: T, r: T) -> QuadraticSurd {
        let (p, q, d, r) = (p.into(), q.into(), d.into(), r.into());
        assert!(
            !r.is_zero(),
            "QuadraticSurd::new: the denominator r must be nonzero"
        );
        assert!(
            d.sign() == Sign::Positive,
            "QuadraticSurd::new: the radicand d must be positive"
        );

        if q.is_zero() {
            let (p, q, d, r) = canonicalize_rational_parts(p, r);
            return Self::from_raw_parts(p, q, d, r);
        }
        let (d0, f) = squarefree_part(d.unsigned_abs());
        if d0.is_one() {
            // d was a perfect square: √d = f is rational, and the value collapses to
            // (p + q·f)/r.
            let (p, q, d, r) = canonicalize_rational_parts(p + q * f, r);
            Self::from_raw_parts(p, q, d, r)
        } else {
            let (p, q, d, r) = canonicalize_surd_parts(p, q * f, IBig::from(d0), r);
            Self::from_raw_parts(p, q, d, r)
        }
    }

    /// Constructs `(p + q·√d)/r` from an already-reduced quadruple, skipping the
    /// squarefree reduction.
    ///
    /// The trusted spelling for hot paths and internal construction: `d` must be
    /// squarefree (checked in debug), `r ≠ 0`, and `d > 1` unless `q = 0` (a `d` that is
    /// a perfect square silently constructs a non-canonical value).
    ///
    /// # Panics
    ///
    /// If `r = 0`, or if `d ≤ 0`.
    #[track_caller]
    pub fn new_squarefree<T: Into<IBig>>(p: T, q: T, d: T, r: T) -> QuadraticSurd {
        let (p, q, d, r) = (p.into(), q.into(), d.into(), r.into());
        assert!(
            !r.is_zero(),
            "QuadraticSurd::new: the denominator r must be nonzero"
        );
        assert!(
            d.sign() == Sign::Positive,
            "QuadraticSurd::new: the radicand d must be positive"
        );
        if q.is_zero() {
            let (p, q, d, r) = canonicalize_rational_parts(p, r);
            Self::from_raw_parts(p, q, d, r)
        } else {
            debug_assert!(
                d > IBig::ONE && is_squarefree(&d.clone().unsigned_abs()),
                "QuadraticSurd::new_squarefree: d = {d} must be squarefree and > 1 when q ≠ 0"
            );
            let (p, q, d, r) = canonicalize_surd_parts(p, q, d, r);
            Self::from_raw_parts(p, q, d, r)
        }
    }

    /// Constructs `√d` for `d > 1` (the value is `d`'s squarefree part's root).
    ///
    /// # Panics
    ///
    /// If `d ≤ 0` or `d = 1` (that is the rational `1` — construct it directly).
    #[track_caller]
    pub fn sqrt_part<T: Into<IBig>>(d: T) -> QuadraticSurd {
        let d = d.into();
        assert!(
            d > IBig::ONE,
            "QuadraticSurd::sqrt_part: the radicand d must exceed 1"
        );
        let (d0, f) = squarefree_part(d.unsigned_abs());
        if d0.is_one() {
            // d = f² is a perfect square: √d = f is rational.
            let (p, q, d, r) = canonicalize_rational_parts(IBig::from(f), IBig::ONE);
            Self::from_raw_parts(p, q, d, r)
        } else {
            QuadraticSurd {
                p: IBig::ZERO,
                q: IBig::from(f),
                d: IBig::from(d0),
                r: IBig::ONE,
            }
        }
    }

    /// The canonical quadruple `(p, q, d, r)` — the value is `(p + q·√d)/r`.
    pub fn to_parts(&self) -> (&IBig, &IBig, &IBig, &IBig) {
        (&self.p, &self.q, &self.d, &self.r)
    }

    /// Whether the value is rational (`q = 0`, the canonical `d = 1` field).
    pub fn is_rational(&self) -> bool {
        self.q.is_zero()
    }

    /// The value as a rational, if it is one.
    pub fn to_rational(&self) -> Option<RBig> {
        self.is_rational()
            // The quadruple is primitive with r > 0, so from_parts is already canonical.
            .then(|| RBig::from_parts(self.p.clone(), self.r.clone().unsigned_abs()))
    }

    /// The value as an integer, if it is one (rational with denominator 1).
    pub fn is_integer(&self) -> Option<IBig> {
        (self.is_rational() && self.r.is_one()).then(|| self.p.clone())
    }

    /// Whether the value is an **algebraic integer** — a root of some monic integer
    /// polynomial.
    ///
    /// The quadratic criterion: integral trace *and* integral norm — `2p/r ∈ ℤ` and
    /// `(p² − q²·d)/r² ∈ ℤ` (the coefficients of the monic minimal polynomial
    /// `x² − (2p/r)x + (p² − q²·d)/r²`). This classifies membership in every real
    /// integer ring at once: `ℤ[√d]` and, when `d ≡ 1 (mod 4)`, the half-integral
    /// `ℤ[(1+√d)/2]`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_quadratic::QuadraticSurd;
    ///
    /// // The golden ratio is a root of x² − x − 1 — an algebraic integer.
    /// assert!(QuadraticSurd::new(1, 1, 5, 2).is_algebraic_integer());
    /// // (1+√3)/2 is not: its trace is integral but its norm −1/2 is not.
    /// assert!(!QuadraticSurd::new(1, 1, 3, 2).is_algebraic_integer());
    /// // √2 generates ℤ[√2]; the rational algebraic integers are exactly ℤ.
    /// assert!(QuadraticSurd::sqrt_part(2).is_algebraic_integer());
    /// assert!(!QuadraticSurd::new(1, 0, 1, 2).is_algebraic_integer());
    /// ```
    pub fn is_algebraic_integer(&self) -> bool {
        // r | 2p — the integral trace.
        let (_, rem) = DivRem::div_rem(self.p.clone() * 2u8, self.r.clone());
        if !rem.is_zero() {
            return false;
        }
        // r² | (p² − q²·d) — the integral norm. Both together are exactly the
        // integrality of the monic minimal polynomial's coefficients.
        let norm_num = self.p.clone() * &self.p - &self.d * (self.q.clone() * &self.q);
        let (_, rem) = DivRem::div_rem(norm_num, self.r.clone() * &self.r);
        rem.is_zero()
    }

    /// The exact sign (dashu's two-valued convention: **zero is positive** — use
    /// [`is_zero`](Self::is_zero) to distinguish).
    ///
    /// With `q ≠ 0` the decision is one integer comparison, `p²` against `q²·d`
    /// (equality would make `√d` rational — impossible for squarefree `d > 1`).
    pub fn sign(&self) -> Sign {
        match order_parts(&self.p, &self.q, &self.d) {
            Ordering::Less => Sign::Negative,
            // Zero falls on the positive side of the two-valued convention.
            _ => Sign::Positive,
        }
    }

    /// Whether the value is zero.
    pub fn is_zero(&self) -> bool {
        self.p.is_zero() && self.q.is_zero()
    }

    /// Whether the value is one.
    pub fn is_one(&self) -> bool {
        self.p.is_one() && self.q.is_zero()
    }

    /// The `n`-th power by binary repeated multiplication (the shared kernel).
    pub fn powi(&self, n: usize) -> QuadraticSurd {
        self.powi_kernel(n)
    }

    /// The field conjugate — `p → p, q → −q`, the other root of the same minimal
    /// polynomial. Already canonical (the coordinates keep their magnitudes).
    pub fn conjugate(&self) -> QuadraticSurd {
        QuadraticSurd {
            p: self.p.clone(),
            q: -self.q.clone(),
            d: self.d.clone(),
            r: self.r.clone(),
        }
    }

    /// The field norm `N(s) = s·s̄ = (p² − q²·d)/r²` — a rational (negative exactly when
    /// the conjugate has the opposite sign).
    pub fn norm(&self) -> RBig {
        let num = self.p.clone() * &self.p - &self.d * (self.q.clone() * &self.q);
        RBig::from_parts(num, (self.r.clone() * &self.r).unsigned_abs())
    }

    /// The field trace `Tr(s) = s + s̄ = 2p/r` — a rational.
    pub fn trace(&self) -> RBig {
        // The quadruple is primitive, but 2p shares no factor with r only when r is odd —
        // from_parts reduces, so no pre-reduction is needed.
        RBig::from_parts(self.p.clone() * 2u8, self.r.clone().unsigned_abs())
    }

    /// The absolute value — the negation when the sign is negative.
    pub fn abs(&self) -> QuadraticSurd {
        if self.sign() == Sign::Negative {
            self.neg_ref()
        } else {
            self.clone()
        }
    }

    /// The reciprocal — the exact inverse in the field (the division kernel's public
    /// face).
    ///
    /// # Panics
    ///
    /// If the value is zero.
    #[track_caller]
    pub fn recip(&self) -> QuadraticSurd {
        self.recip_ref()
    }

    /// The greatest integer below the value — the `√d` bracket tightened until the
    /// endpoints straddle no integer (terminates: an irrational surd is never an integer,
    /// and a rational is decided by `RBig::floor` directly).
    pub fn floor(&self) -> IBig {
        if self.is_rational() {
            // is_rational ⟹ to_rational is Some; the expect mirrors the invariant.
            return self.to_rational().expect("rational").floor();
        }
        let mut root = RootBracket::new(&self.d);
        loop {
            let (lo, hi) = root.image(&self.p, &self.q, &self.r);
            let (flo, fhi) = (lo.floor(), hi.floor());
            if flo == fhi {
                return flo;
            }
            root.refine();
        }
    }

    /// The least integer above the value (the [`floor`](Self::floor) machinery with
    /// ceilings).
    pub fn ceil(&self) -> IBig {
        if self.is_rational() {
            return self.to_rational().expect("rational").ceil();
        }
        let mut root = RootBracket::new(&self.d);
        loop {
            let (lo, hi) = root.image(&self.p, &self.q, &self.r);
            let (clo, chi) = (lo.ceil(), hi.ceil());
            if clo == chi {
                return clo;
            }
            root.refine();
        }
    }

    /// The integer part — truncation toward zero.
    pub fn trunc(&self) -> IBig {
        if self.sign() == Sign::Negative {
            self.ceil()
        } else {
            self.floor()
        }
    }

    /// The exact comparison against a rational — the trichotomy of
    /// `m·p − n·r + m·q·√d` over the positive denominator `r·m`, with `rhs = n/m`.
    pub fn cmp_rational(&self, rhs: &RBig) -> Ordering {
        let m = IBig::from(rhs.denominator().clone());
        let n = rhs.numerator();
        order_parts(
            &(self.p.clone() * &m - n * &self.r),
            &(self.q.clone() * &m),
            &self.d,
        )
    }

    /// The radicand field of the value (`d = 1` for rationals).
    pub fn field(&self) -> &IBig {
        &self.d
    }
}

impl SurdKernels for QuadraticSurd {
    const NAME: &'static str = "QuadraticSurd";

    #[inline]
    fn surd_parts(&self) -> (&IBig, &IBig, &IBig, &IBig) {
        (&self.p, &self.q, &self.d, &self.r)
    }

    #[inline]
    fn from_raw_parts(p: IBig, q: IBig, d: IBig, r: IBig) -> Self {
        QuadraticSurd { p, q, d, r }
    }

    #[inline]
    fn surd_one() -> Self {
        QuadraticSurd::ONE
    }
}

/// The trichotomy of `p + q·√d`: `q = 0` → `cmp(p, 0)`; `p = 0` → `cmp(q, 0)`;
/// otherwise one integer comparison `p²` vs `q²·d` — equality is impossible (`p² = q²·d`
/// with squarefree `d > 1` would make `√d` rational).
fn order_parts(p: &IBig, q: &IBig, d: &IBig) -> Ordering {
    debug_assert!(d.sign() == Sign::Positive);
    if q.is_zero() {
        return p.cmp(&IBig::ZERO);
    }
    if p.is_zero() {
        return q.cmp(&IBig::ZERO);
    }
    let lhs = p * p;
    let rhs = q * q * d;
    match lhs.cmp(&rhs) {
        Ordering::Greater => p.cmp(&IBig::ZERO),
        Ordering::Less => q.cmp(&IBig::ZERO),
        // Unreachable for canonical input (√d irrational); the defensive branch keeps the
        // function total.
        Ordering::Equal => Ordering::Equal,
    }
}

/// The smooth bound of [`squarefree_part`]'s first phase: trial division by 2 and the
/// odds below it.
const SMOOTH_BOUND: u64 = 10_000;

/// The squarefree decomposition `n = f²·d₀` with `d₀` squarefree, exact at any size —
/// the P4 backends: (1) trial division by the smooth primes; (2) a
/// perfect-square test on the rough residue — *always* the shape of a
/// continued-fraction round trip, whose discriminant is `f²·d₀` with `d₀`'s primes
/// smooth, so the answer completes in closed form at any size; (3) a genuinely rough
/// residue falls to the factoring backend (exact within the Pollard-rho/BPSW ceiling —
/// v1's `O(√n)` trial-division fallback retires behind the same signature).
pub(crate) fn squarefree_part(n: UBig) -> (UBig, UBig) {
    debug_assert!(!n.is_zero());
    let mut rest = n;
    let mut squarefree = UBig::ONE;
    let mut factor = UBig::ONE;

    let strip = |rest: &mut UBig, p: &UBig, squarefree: &mut UBig, factor: &mut UBig| {
        let mut e = 0usize;
        loop {
            let (q, rem) = DivRem::div_rem(rest.clone(), p.clone());
            if rem.is_zero() {
                *rest = q;
                e += 1;
            } else {
                break;
            }
        }
        if e & 1 == 1 {
            *squarefree *= p;
        }
        for _ in 0..e / 2 {
            *factor *= p;
        }
    };

    strip(&mut rest, &UBig::from(2u8), &mut squarefree, &mut factor);
    let mut p = UBig::from(3u8);
    // Phase 1: the smooth primes (2 and the odds — primality of the divisor is not
    // needed for correctness, only for speed).
    while &p * &p <= rest && p < UBig::from(SMOOTH_BOUND) {
        strip(&mut rest, &p, &mut squarefree, &mut factor);
        p += 2u8;
    }
    if !(&p * &p <= rest) {
        // The classical termination: whatever survived is prime with exponent 1.
        if !rest.is_one() {
            squarefree *= rest;
        }
        return (squarefree, factor);
    }
    // Phase 2: a perfect-square rough residue is entirely the square factor.
    let rough_sqrt = rest.clone().sqrt();
    if &rough_sqrt * &rough_sqrt == rest {
        return (squarefree, factor * rough_sqrt);
    }
    // Phase 3: genuinely rough — the factoring backend.
    for (p, e) in crate::factor::factor_ubig(&rest) {
        if e & 1 == 1 {
            squarefree *= &p;
        }
        for _ in 0..e / 2 {
            factor *= &p;
        }
    }
    (squarefree, factor)
}

/// Whether `n` is squarefree — the debug-check twin of [`squarefree_part`].
fn is_squarefree(n: &UBig) -> bool {
    let (d0, _) = squarefree_part(n.clone());
    d0 == *n
}

/// A shrinking rational bracket `[lo, hi]` on `√d` for squarefree `d > 1`, seeded by the
/// integer square root and halved per refinement — the cross-field comparison and
/// integer-part engine. One refinement is one exact integer comparison
/// (`mid²` against `d·den²`); since `√d` is irrational the midpoint is never exact, and
/// the bracket keeps a nonempty interior.
struct RootBracket {
    d: IBig,
    lo: RBig,
    hi: RBig,
}

impl RootBracket {
    /// The seed `s = ⌊√d⌋`, bracketing `√d ∈ [s, s + 1]`.
    fn new(d: &IBig) -> RootBracket {
        debug_assert!(*d > IBig::ONE);
        let s = IBig::from(d.clone().unsigned_abs().sqrt());
        RootBracket {
            d: d.clone(),
            lo: RBig::from(s.clone()),
            hi: RBig::from(s + IBig::ONE),
        }
    }

    /// Halve the bracket: the midpoint goes to whichever side `√d` is on.
    fn refine(&mut self) {
        let mid = (&self.lo + &self.hi) / RBig::from(2u8);
        let num = mid.numerator();
        let den = IBig::from(mid.denominator() * mid.denominator());
        let lhs = num * num;
        let rhs = &self.d * &den;
        if lhs > rhs {
            self.hi = mid;
        } else {
            debug_assert_ne!(lhs, rhs, "√{} is rational: d is not squarefree", self.d);
            self.lo = mid;
        }
    }

    /// The image bracket of `(p + q·x)/r` over `x ∈ [lo, hi]`, endpoints ordered (a
    /// nonnegative `q` preserves the order, a negative one reverses it; `q = 0`
    /// degenerates to the single point `p/r`).
    fn image(&self, p: &IBig, q: &IBig, r: &IBig) -> (RBig, RBig) {
        let r = RBig::from(r.clone());
        let lo = (RBig::from(p.clone()) + RBig::from(q.clone()) * &self.lo) / &r;
        let hi = (RBig::from(p.clone()) + RBig::from(q.clone()) * &self.hi) / &r;
        if q.sign() == Sign::Negative {
            (hi, lo)
        } else {
            (lo, hi)
        }
    }
}

impl Ord for QuadraticSurd {
    fn cmp(&self, other: &QuadraticSurd) -> Ordering {
        // Fast path — a common field (or either side rational): the difference is again
        // a surd in that field; one exact trichotomy, no refinement.
        if self.d == other.d || self.d.is_one() || other.d.is_one() {
            let diff = self.sub_ref(other);
            let (p, q, d, _) = diff.to_parts();
            return order_parts(p, q, d);
        }
        // Cross-field: distinct squarefree radicands ⟹ ℚ(√d₁) ∩ ℚ(√d₂) = ℚ ⟹ two
        // irrationals from distinct fields are never equal, so halving both brackets
        // separates them in finitely many steps — `Ord` stays total and terminating.
        let mut a = RootBracket::new(&self.d);
        let mut b = RootBracket::new(&other.d);
        loop {
            let (alo, ahi) = a.image(&self.p, &self.q, &self.r);
            let (blo, bhi) = b.image(&other.p, &other.q, &other.r);
            if ahi < blo {
                return Ordering::Less;
            }
            if alo > bhi {
                return Ordering::Greater;
            }
            a.refine();
            b.refine();
        }
    }
}

impl PartialOrd for QuadraticSurd {
    #[inline]
    fn partial_cmp(&self, other: &QuadraticSurd) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl From<IBig> for QuadraticSurd {
    #[inline]
    fn from(n: IBig) -> QuadraticSurd {
        QuadraticSurd {
            p: n,
            q: IBig::ZERO,
            d: IBig::ONE,
            r: IBig::ONE,
        }
    }
}

impl From<RBig> for QuadraticSurd {
    fn from(x: RBig) -> QuadraticSurd {
        // An RBig is already reduced with a positive denominator: the quadruple is
        // canonical as constructed.
        QuadraticSurd {
            p: x.numerator().clone(),
            q: IBig::ZERO,
            d: IBig::ONE,
            r: IBig::from(x.denominator().clone()),
        }
    }
}

macro_rules! impl_from_int_primitives {
    ($($t:ty),* $(,)?) => {$(
        impl From<$t> for QuadraticSurd {
            #[inline]
            fn from(n: $t) -> QuadraticSurd {
                QuadraticSurd::from(IBig::from(n))
            }
        }
    )*};
}
impl_from_int_primitives!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use dashu_macros::{ibig, rbig};

    fn surd(p: i64, q: i64, d: i64, r: i64) -> QuadraticSurd {
        QuadraticSurd::new(p, q, d, r)
    }

    /// A deterministic pseudo-random coefficient stream (xorshift64*) — the seeded
    /// test discipline of the sibling crates, no `rand` dependency.
    pub(crate) struct SeededStream {
        state: u64,
    }

    impl SeededStream {
        pub(crate) fn new(seed: u64) -> SeededStream {
            SeededStream {
                state: seed.wrapping_mul(0x9E3779B97F4A7C15) | 1,
            }
        }

        pub(crate) fn next_i64(&mut self, bound: i64) -> i64 {
            self.state ^= self.state >> 12;
            self.state ^= self.state << 25;
            self.state ^= self.state >> 27;
            // Modulo reduction of a 31-bit slice — the bias is irrelevant for test streams.
            ((self.state.wrapping_mul(0x2545F4914F6CDD1D) >> 33) as i64) % bound
        }
    }

    #[test]
    fn construction_normalizes_canonically() {
        // Squarefree reduction folds the square factor into q: (0 + 2√12)/1 = 4√3.
        let s = surd(0, 2, 12, 1);
        assert_eq!(s.to_parts(), (&ibig!(0), &ibig!(4), &ibig!(3), &ibig!(1)));

        // Three-way gcd: (2 + 4√3)/2 = 1 + 2√3.
        let s = surd(2, 4, 3, 2);
        assert_eq!(s.to_parts(), (&ibig!(1), &ibig!(2), &ibig!(3), &ibig!(1)));

        // Negative denominator flips all signs.
        let s = QuadraticSurd::new(1, 1, 2, -2);
        assert_eq!(s.to_parts(), (&ibig!(-1), &ibig!(-1), &ibig!(2), &ibig!(2)));

        // Perfect-square radicand collapses to a rational.
        let s = surd(3, 5, 9, 1); // 3 + 5·3 = 18
        assert_eq!(s, QuadraticSurd::from(18));

        // q = 0 ignores d's value only through the collapse; gcd applies.
        let s = surd(6, 0, 1, 4);
        assert_eq!(s.to_parts(), (&ibig!(3), &ibig!(0), &ibig!(1), &ibig!(2)));
    }

    #[test]
    fn sqrt_part_shapes() {
        assert_eq!(
            QuadraticSurd::sqrt_part(2).to_parts(),
            (&ibig!(0), &ibig!(1), &ibig!(2), &ibig!(1))
        );
        // √12 = 2√3 — the squarefree part folded in.
        assert_eq!(
            QuadraticSurd::sqrt_part(12).to_parts(),
            (&ibig!(0), &ibig!(2), &ibig!(3), &ibig!(1))
        );
        // √49 = 7, exactly.
        assert_eq!(QuadraticSurd::sqrt_part(49), QuadraticSurd::from(7));
        assert_eq!(QuadraticSurd::sqrt_part(8), surd(0, 2, 2, 1)); // 2√2
    }

    #[test]
    fn classification() {
        assert!(QuadraticSurd::from(7).is_rational());
        assert!(!QuadraticSurd::sqrt_part(2).is_rational());
        assert_eq!(surd(6, 0, 1, 4).to_rational(), Some(rbig!(3 / 2)));
        assert_eq!(QuadraticSurd::sqrt_part(2).to_rational(), None);
        assert_eq!(surd(-4, 0, 1, 2).is_integer(), Some(ibig!(-2)));
        assert_eq!(surd(3, 0, 1, 2).is_integer(), None);
        assert_eq!(surd(0, 2, 2, 2).is_integer(), None); // √2 is not an integer
        assert!(QuadraticSurd::ONE.is_one());
        assert!(QuadraticSurd::ZERO.is_zero());
    }

    #[test]
    fn signs_by_integer_comparison() {
        assert_eq!(surd(1, 1, 5, 2).sign(), Sign::Positive); // (1+√5)/2 > 0
        assert_eq!(surd(1, -1, 5, 2).sign(), Sign::Negative); // (1−√5)/2 < 0
        assert_eq!(surd(-1, 1, 5, 2).sign(), Sign::Positive); // −1 + √5 > 0 (√5 > 1)
        assert_eq!(surd(3, -1, 2, 1).sign(), Sign::Positive); // 3 > √2
        assert_eq!(surd(1, -2, 2, 1).sign(), Sign::Negative); // 1 < 2√2
        // The two-valued convention: zero is positive (and is_zero distinguishes).
        assert_eq!(QuadraticSurd::ZERO.sign(), Sign::Positive);
        assert!(QuadraticSurd::ZERO.is_zero());
        assert_eq!(QuadraticSurd::from(-5).sign(), Sign::Negative);
    }

    #[test]
    fn arithmetic_identities() {
        // 1/(1 + √2) = √2 − 1.
        let sqrt2 = QuadraticSurd::sqrt_part(2);
        let one = QuadraticSurd::ONE;
        assert_eq!(one.clone().div_ref(&(&one + &sqrt2)), &sqrt2 - &one);

        // φ² = φ + 1.
        let phi = surd(1, 1, 5, 2);
        assert_eq!(
            (&phi * &phi).to_parts(),
            (&ibig!(3), &ibig!(1), &ibig!(5), &ibig!(2))
        );

        // s·conj-form check via norm shape: (√2)·(√2) = 2 — comes out canonical.
        assert_eq!(&sqrt2 * &sqrt2, QuadraticSurd::from(2));

        // (s⁻¹)⁻¹ = s.
        let s = surd(7, 3, 12, 5); // 12 is not squarefree — exercises new's reduction first
        assert_eq!(s.recip_ref().recip_ref(), s);

        // Distributivity: a·(b + c) = ab + ac over seeded randoms in a common field.
        let mut rng = SeededStream::new(0xD1CE);
        for _ in 0..50 {
            let a = surd(
                rng.next_i64(50) - 25,
                rng.next_i64(20) - 10,
                3,
                1 + rng.next_i64(9),
            );
            let b = surd(
                rng.next_i64(50) - 25,
                rng.next_i64(20) - 10,
                3,
                1 + rng.next_i64(9),
            );
            let c = surd(
                rng.next_i64(50) - 25,
                rng.next_i64(20) - 10,
                3,
                1 + rng.next_i64(9),
            );
            assert_eq!(&a * &(&b + &c), &(&a * &b) + &(&a * &c));
        }

        // powi over the binary powering path.
        let s = surd(1, 1, 2, 1); // 1 + √2
        let mut expected = QuadraticSurd::ONE;
        for k in 0..12 {
            assert_eq!(s.powi(k), expected);
            expected = (&expected * &s).clone();
        }
    }

    #[test]
    fn field_morphism_facts() {
        // (p + q√d)(p − q√d) = (p² − q²d)/r² — the norm identity, checked by hand here
        // (the conjugate method arrives in Stage 2).
        let s = surd(5, 3, 7, 4);
        let conj = QuadraticSurd::new(5, -3, 7, 4);
        let norm = (RBig::from(ibig!(25)) - RBig::from(ibig!(63))) / RBig::from(ibig!(16));
        assert_eq!(&s * &conj, QuadraticSurd::from(norm));

        // Rational embedding: every rational op agrees with RBig.
        let x = rbig!(22 / 7);
        let y = rbig!(-9 / 5);
        let sx = QuadraticSurd::from(x.clone());
        let sy = QuadraticSurd::from(y.clone());
        assert_eq!((&sx + &sy).to_rational(), Some(&x + &y));
        assert_eq!((&sx - &sy).to_rational(), Some(&x - &y));
        assert_eq!((&sx * &sy).to_rational(), Some(&x * &y));
        assert_eq!((&sx / &sy).to_rational(), Some(&x / &y));
    }

    /// The independent second opinion for ordering: rational bounds on `√d` from the
    /// integer square root (`s ≤ √d < s + 1`), giving a bracket `[lo, hi]` for the value
    /// that `cmp` must agree with whenever the brackets of the two operands are disjoint.
    fn bracket(p: &IBig, q: &IBig, d: &IBig, r: &IBig) -> (RBig, RBig) {
        let s = IBig::from(d.clone().unsigned_abs().sqrt());
        let t1 = q * &s;
        let t2 = q * &(s + 1);
        // A nonnegative q orders t1 ≤ t2; a negative q reverses them.
        let (lo_t, hi_t) = if q.sign() == Sign::Positive {
            (t1, t2)
        } else {
            (t2, t1)
        };
        let lo = RBig::from(p.clone() + lo_t) / RBig::from(r.clone());
        let hi = RBig::from(p.clone() + hi_t) / RBig::from(r.clone());
        (lo, hi)
    }

    #[test]
    fn ordering_same_field() {
        let sqrt2 = QuadraticSurd::sqrt_part(2);
        assert!(sqrt2 < QuadraticSurd::from(2));
        assert!(sqrt2 > QuadraticSurd::ONE);
        assert!(surd(1, 1, 5, 2) > surd(1, -1, 5, 2)); // φ > (1−√5)/2
        assert_eq!(sqrt2.cmp(&sqrt2.clone()), Ordering::Equal);
        assert!(QuadraticSurd::sqrt_part(6) > QuadraticSurd::from(2)); // √6 > 2
        assert!(surd(-2, 1, 2, 1) < QuadraticSurd::ZERO);

        // Seeded same-field battery against the rational-bracket second opinion.
        let mut rng = SeededStream::new(0xC0FFEE);
        let mut checked = 0;
        for _ in 0..400 {
            let a = surd(
                rng.next_i64(40) - 20,
                rng.next_i64(20) - 10,
                5,
                1 + rng.next_i64(7),
            );
            let b = surd(
                rng.next_i64(40) - 20,
                rng.next_i64(20) - 10,
                5,
                1 + rng.next_i64(7),
            );
            let (alo, ahi) = bracket(
                a.to_parts().0,
                a.to_parts().1,
                a.to_parts().2,
                a.to_parts().3,
            );
            let (blo, bhi) = bracket(
                b.to_parts().0,
                b.to_parts().1,
                b.to_parts().2,
                b.to_parts().3,
            );
            if ahi < blo {
                assert_eq!(a.cmp(&b), Ordering::Less);
                checked += 1;
            } else if alo > bhi {
                assert_eq!(a.cmp(&b), Ordering::Greater);
                checked += 1;
            }
        }
        // The brackets are one-isqrt-wide, so most pairs decide; require a meaningful sample.
        assert!(checked > 100, "only {checked} bracketing pairs decided");
    }

    #[test]
    fn field_structure() {
        // s·conj(s) = norm(s) and trace = 2p/r — the field identities.
        let phi = surd(1, 1, 5, 2);
        assert_eq!(phi.norm(), rbig!(-1));
        assert_eq!(phi.trace(), rbig!(1));
        assert_eq!(phi.conjugate(), surd(1, -1, 5, 2));
        assert_eq!(&phi * &phi.conjugate(), QuadraticSurd::from(phi.norm()));

        let sqrt2 = QuadraticSurd::sqrt_part(2);
        assert_eq!(sqrt2.norm(), rbig!(-2));
        assert_eq!(sqrt2.trace(), rbig!(0));
        assert_eq!(&sqrt2 * &sqrt2.conjugate(), QuadraticSurd::from(-2));

        // |(1−√5)/2| = (√5−1)/2.
        assert_eq!(surd(1, -1, 5, 2).abs(), surd(-1, 1, 5, 2));
        assert_eq!(surd(-3, 0, 1, 1).abs(), QuadraticSurd::from(3));
        // recip is public and exact.
        assert_eq!(
            QuadraticSurd::from(4).recip(),
            QuadraticSurd::from(rbig!(1 / 4))
        );
        assert_eq!(surd(1, 1, 2, 1).recip(), surd(-1, 1, 2, 1)); // 1/(1+√2) = √2 − 1

        // Seeded: N(s)·N(t) = N(s·t) — the multiplicativity identity.
        let mut rng = SeededStream::new(0xF1E1D);
        for _ in 0..50 {
            let a = surd(
                rng.next_i64(20) - 10,
                rng.next_i64(20) - 10,
                3,
                1 + rng.next_i64(5),
            );
            let b = surd(
                rng.next_i64(20) - 10,
                rng.next_i64(20) - 10,
                3,
                1 + rng.next_i64(5),
            );
            assert_eq!((&a * &b).norm(), a.norm() * b.norm());
            assert_eq!((&a + &b).trace(), a.trace() + b.trace());
        }
    }

    #[test]
    fn algebraic_integer_classification() {
        // The plan's pinned pair: φ is, (1+√3)/2 is not.
        assert!(surd(1, 1, 5, 2).is_algebraic_integer());
        assert!(!surd(1, 1, 3, 2).is_algebraic_integer());
        // ℤ[√d] members and the half-integral ℤ[(1+√d)/2] for d ≡ 1 (mod 4).
        assert!(QuadraticSurd::sqrt_part(2).is_algebraic_integer());
        assert!(surd(3, 5, 6, 1).is_algebraic_integer()); // 3 + 5√6 ∈ ℤ[√6]
        assert!(surd(1, 1, 13, 2).is_algebraic_integer()); // (1+√13)/2 ∈ ℤ[(1+√13)/2]
        assert!(!surd(1, 1, 2, 2).is_algebraic_integer()); // (1+√2)/2: trace 1, norm −1/4
        // The rational algebraic integers are exactly ℤ.
        assert!(QuadraticSurd::from(-7).is_algebraic_integer());
        assert!(!surd(1, 0, 1, 2).is_algebraic_integer());
        assert!(QuadraticSurd::ZERO.is_algebraic_integer());
        // Seeded: agrees with the trace/norm criterion recomputed through the public
        // trace()/norm() (an independent code path).
        let mut rng = SeededStream::new(0xA1CE);
        for _ in 0..200 {
            let x = surd(
                rng.next_i64(30) - 15,
                rng.next_i64(20) - 10,
                2 + 4 * rng.next_i64(3), // d ∈ {2, 6, 10, ...} hits both ring shapes
                1 + rng.next_i64(8),
            );
            let criterion = x.trace().is_int() && x.norm().is_int();
            assert_eq!(x.is_algebraic_integer(), criterion, "{x}");
        }
    }

    #[test]
    fn integer_parts() {
        let sqrt2 = QuadraticSurd::sqrt_part(2);
        assert_eq!(sqrt2.floor(), ibig!(1));
        assert_eq!(sqrt2.ceil(), ibig!(2));
        assert_eq!(sqrt2.trunc(), ibig!(1));
        assert_eq!((-&sqrt2).floor(), ibig!(-2));
        assert_eq!((-&sqrt2).ceil(), ibig!(-1));
        assert_eq!((-&sqrt2).trunc(), ibig!(-1));

        let phi = surd(1, 1, 5, 2); // ≈ 1.618
        assert_eq!(phi.floor(), ibig!(1));
        assert_eq!(phi.ceil(), ibig!(2));
        assert_eq!((-&phi).trunc(), ibig!(-1));

        // Pre-period case (1+√3)/2 ≈ 1.366.
        let t = surd(1, 1, 3, 2);
        assert_eq!((t.floor(), t.ceil()), (ibig!(1), ibig!(2)));

        // Rationals and integers go through RBig directly.
        assert_eq!(QuadraticSurd::from(rbig!(7 / 2)).floor(), ibig!(3));
        assert_eq!(QuadraticSurd::from(rbig!(7 / 2)).ceil(), ibig!(4));
        assert_eq!(QuadraticSurd::from(rbig!(-7 / 2)).floor(), ibig!(-4));
        assert_eq!(QuadraticSurd::from(rbig!(-7 / 2)).trunc(), ibig!(-3));
        assert_eq!(QuadraticSurd::from(5).floor(), ibig!(5));

        // A deep bracket exercise: 10^12·√2 keeps the endpoints honest.
        let big = QuadraticSurd::new(0, 1, 2, 1) * QuadraticSurd::from(1_000_000_000_000i64);
        assert_eq!(big.floor(), ibig!(1414213562373));
    }

    #[test]
    fn cross_field_ordering_is_total() {
        let sqrt2 = QuadraticSurd::sqrt_part(2);
        let sqrt3 = QuadraticSurd::sqrt_part(3);
        let sqrt5 = QuadraticSurd::sqrt_part(5);
        assert!(sqrt2 < sqrt3 && sqrt3 < sqrt5);

        // Never equal across distinct irrational fields.
        assert_ne!(sqrt2, sqrt3);

        // Scaled and shifted cross-field pairs: 2√2 ≈ 2.828 > 1 + √3 ≈ 2.732.
        assert!(&sqrt2 * &QuadraticSurd::from(2) > &sqrt3 + QuadraticSurd::ONE);
        // Seeded cross-field battery against the rational-bracket second opinion.
        let mut rng = SeededStream::new(0x0DD5EED);
        let mut checked = 0;
        for _ in 0..200 {
            let a = surd(
                rng.next_i64(30) - 15,
                rng.next_i64(10) - 5,
                2,
                1 + rng.next_i64(5),
            );
            let b = surd(
                rng.next_i64(30) - 15,
                rng.next_i64(10) - 5,
                3,
                1 + rng.next_i64(5),
            );
            let (alo, ahi) = bracket(
                a.to_parts().0,
                a.to_parts().1,
                a.to_parts().2,
                a.to_parts().3,
            );
            let (blo, bhi) = bracket(
                b.to_parts().0,
                b.to_parts().1,
                b.to_parts().2,
                b.to_parts().3,
            );
            if ahi < blo {
                assert_eq!(a.cmp(&b), Ordering::Less);
                checked += 1;
            } else if alo > bhi {
                assert_eq!(a.cmp(&b), Ordering::Greater);
                checked += 1;
            }
        }
        assert!(checked > 50, "only {checked} cross-field pairs decided");

        // cmp_rational agrees with Ord on the rational embedding.
        let x = RBig::from(1414213562i64) / RBig::from(1000000000i64);
        assert_eq!(sqrt2.cmp_rational(&x), Ordering::Greater);
        assert_eq!(
            sqrt2.cmp(&QuadraticSurd::from(x.clone())),
            Ordering::Greater
        );
        let x = RBig::from(1414213563i64) / RBig::from(1000000000i64);
        assert_eq!(sqrt2.cmp_rational(&x), Ordering::Less);
        assert_eq!(sqrt2.cmp_rational(&rbig!(0)), Ordering::Greater);
        assert_eq!(
            QuadraticSurd::from(-5).cmp_rational(&rbig!(0)),
            Ordering::Less
        );
    }

    #[test]
    fn cross_field_panics_in_arithmetic() {
        let sqrt2 = QuadraticSurd::sqrt_part(2);
        let sqrt3 = QuadraticSurd::sqrt_part(3);
        let add = std::panic::catch_unwind(|| {
            let a = QuadraticSurd::sqrt_part(2);
            let b = QuadraticSurd::sqrt_part(3);
            &a + &b
        });
        assert!(add.is_err());
        // The rational side is always compatible.
        let _ = &sqrt2 + QuadraticSurd::ONE;
        let _ = QuadraticSurd::from(2) * &sqrt3;
    }

    #[test]
    fn panics_on_degenerate_construction() {
        assert!(std::panic::catch_unwind(|| surd(1, 1, 2, 0)).is_err());
        assert!(std::panic::catch_unwind(|| surd(1, 1, 0, 1)).is_err());
        assert!(std::panic::catch_unwind(|| surd(1, 1, -2, 1)).is_err());
        assert!(std::panic::catch_unwind(|| QuadraticSurd::sqrt_part(1)).is_err());
        assert!(std::panic::catch_unwind(|| QuadraticSurd::sqrt_part(0)).is_err());
        assert!(std::panic::catch_unwind(|| QuadraticSurd::ZERO.recip_ref()).is_err());
    }

    #[test]
    fn display_renders_the_quadruple() {
        assert_eq!(QuadraticSurd::sqrt_part(2).to_string(), "√2");
        assert_eq!(surd(1, 1, 5, 2).to_string(), "(1 + √5)/2");
        assert_eq!(surd(1, -1, 5, 2).to_string(), "(1 - √5)/2");
        assert_eq!(surd(0, -1, 2, 3).to_string(), "(-√2)/3");
        assert_eq!(surd(0, 1, 2, 3).to_string(), "(√2)/3");
        assert_eq!(surd(2, 3, 5, 1).to_string(), "2 + 3√5");
        assert_eq!(surd(-7, 0, 1, 1).to_string(), "-7");
        assert_eq!(surd(6, 0, 1, 4).to_string(), "3/2");
        assert_eq!(surd(0, 1, 3, 1).to_string(), "√3");
        assert_eq!(surd(0, -2, 3, 1).to_string(), "-2√3");
    }

    #[test]
    fn squarefree_part_table() {
        assert_eq!(
            squarefree_part(UBig::from(2u8)),
            (UBig::from(2u8), UBig::from(1u8))
        );
        assert_eq!(
            squarefree_part(UBig::from(12u8)),
            (UBig::from(3u8), UBig::from(2u8))
        );
        assert_eq!(
            squarefree_part(UBig::from(49u8)),
            (UBig::from(1u8), UBig::from(7u8))
        );
        assert_eq!(
            squarefree_part(UBig::from(360u16)), // 2³·3²·5 → f = 2·3, d₀ = 2·5
            (UBig::from(10u8), UBig::from(6u8))
        );
        assert_eq!(
            squarefree_part(UBig::from(1u8)),
            (UBig::from(1u8), UBig::from(1u8))
        );
        // A prime survives intact, whatever its size.
        let (d0, f) = squarefree_part(UBig::from(1000003u32));
        assert_eq!((d0, f), (UBig::from(1000003u32), UBig::from(1u8)));
        // The CF round-trip shape at scale: a 40-digit square factor times a smooth
        // kernel — phase 2's closed form, no factoring.
        let big_f = UBig::from(10u32).pow(40) + UBig::from(7u8);
        let (d0, f) = squarefree_part(&big_f * &big_f * 6u32);
        assert_eq!((d0, f), (UBig::from(6u32), big_f));
        // A genuinely rough residue falls to the factoring backend: 998_009 and
        // 999_983 are primes (oracle-verified), so 998009²·999983·... — one rough prime
        // of odd exponent and two of even.
        let (d0, f) = squarefree_part(UBig::from(998_009u64) * UBig::from(998_009u64) * 999_983u64);
        assert_eq!((d0, f), (UBig::from(999_983u64), UBig::from(998_009u64)));
    }
}
