//! The sealed [`QuadraticBase`](crate::bases::QuadraticBase) trait — the per-ring mathematics of the imaginary
//! norm-Euclidean integer rings, and the shipped bases.
//!
//! Sealed (only this crate can implement it): users get the five names
//! ([`Gaussian`], [`Eisenstein`], [`SqrtNeg2`], [`Tau7`], [`Tau11`]) — the complete
//! family of norm-Euclidean imaginary quadratic rings — the generic machinery stays
//! ours, and any future base is purely additive. Monomorphization keeps each
//! instantiation as fast as a hand-written struct.

use dashu_base::UnsignedAbs;
use dashu_int::{IBig, UBig};
use smallvec::{SmallVec, smallvec};

pub(crate) mod sealed {
    //! The sealing trait — unnameable outside this crate.
    pub trait Sealed {}
}

/// The per-ring mathematics of a norm-Euclidean imaginary quadratic integer ring, in
/// coordinates over the basis `(1, β)` — eight small associated items (the minpoly
/// pair joined with Phase 2's factorization stage).
///
/// Implementations must satisfy the norm-Euclidean geometry (positive-definite norm form,
/// covering radius within `1/√3` of the minimal vector in the given basis) so that the
/// generic four-floor-corner division terminates with `N(r) < N(w)`.
pub trait QuadraticBase: sealed::Sealed {
    /// The basis symbol as displayed and parsed (`"i"`, `"ω"`, `"√-2"`, `"τ₇"`, `"τ₁₁"`).
    const SYMBOL: &'static str;

    /// The minimal polynomial of `β` as the pair `(T, M)` with `β² = T·β + M` — the
    /// discriminant `T² + 4M` drives the splitting classification of [`factor`](crate::quad_int::QuadraticInteger::factor).
    const BETA_MINPOLY: (i64, i64);

    /// The positive-definite norm form on integer coordinates.
    fn norm_form(a: &IBig, b: &IBig) -> UBig;

    /// `(a + b·β)·(c + d·β)` in this basis.
    fn mul_coords(a: &IBig, b: &IBig, c: &IBig, d: &IBig) -> (IBig, IBig);

    /// Conjugate coordinates (β̄ = β⁻¹ for units).
    fn conj_coords(a: &IBig, b: &IBig) -> (IBig, IBig);

    /// The unit multiples of `(a, b)` — the orbit of the unit group on the coordinates
    /// (1, 2, 3, or 6 elements).
    fn unit_orbit(a: &IBig, b: &IBig) -> SmallVec<[(IBig, IBig); 6]>;

    /// The canonical-sector predicate selecting exactly one orbit element (plus the zero
    /// edge case, handled by the caller).
    fn in_canonical_sector(a: &IBig, b: &IBig) -> bool;

    /// Ring primality of the element — the base's splitting classification.
    fn coords_are_prime(a: &IBig, b: &IBig) -> bool;
}

/// The Gaussian base: ℤ\[i\], the square lattice, four units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Gaussian;

impl sealed::Sealed for Gaussian {}

impl QuadraticBase for Gaussian {
    const SYMBOL: &'static str = "i";
    const BETA_MINPOLY: (i64, i64) = (0, -1); // i² = −1, disc −4

    fn norm_form(a: &IBig, b: &IBig) -> UBig {
        (a * a + b * b).unsigned_abs()
    }

    fn mul_coords(a: &IBig, b: &IBig, c: &IBig, d: &IBig) -> (IBig, IBig) {
        (a * c - b * d, a * d + b * c)
    }

    fn conj_coords(a: &IBig, b: &IBig) -> (IBig, IBig) {
        (a.clone(), -b.clone())
    }

    fn unit_orbit(a: &IBig, b: &IBig) -> SmallVec<[(IBig, IBig); 6]> {
        // The units 1, i, −1, −i acting on a + b·i.
        smallvec![
            (a.clone(), b.clone()),
            (-b.clone(), a.clone()),
            (-a.clone(), -b.clone()),
            (b.clone(), -a.clone()),
        ]
    }

    fn in_canonical_sector(a: &IBig, b: &IBig) -> bool {
        // The first quadrant, lower edge closed: a > 0, b ≥ 0 — exactly one element per
        // orbit (the canonical-unit contract; a `re > 0, 0 ≤ im < re` sketch
        // was wrong — unit rotation cannot always reach it, e.g. 2 + 3i). Explicit
        // comparisons, not `Sign` — dashu's two-valued sign counts zero as positive.
        *a > IBig::ZERO && *b >= IBig::ZERO
    }

    fn coords_are_prime(a: &IBig, b: &IBig) -> bool {
        // Both coordinates nonzero ⟺ the norm is an ordinary prime; exactly one
        // zero ⟺ the other's absolute value is a rational prime ≡ 3 (mod 4) (inert —
        // 2 ramifies as −i(1+i)², p ≡ 1 splits).
        let a_zero = a.is_zero();
        let b_zero = b.is_zero();
        if a_zero && b_zero {
            return false;
        }
        if a_zero || b_zero {
            let p = if a_zero { b } else { a };
            // The residue is read off the magnitude: a negative associate of an inert
            // prime is itself prime (Rust's truncated `%` keeps the dividend's sign).
            return int_is_prime(&p.clone().unsigned_abs())
                && (p.clone().unsigned_abs() % UBig::from(4u8)) == UBig::from(3u8);
        }
        int_is_prime(&Self::norm_form(a, b))
    }
}

/// The Eisenstein base: ℤ\[ω\], the hexagonal lattice, six units — Stage 6, the
/// abstraction's proof: every algorithm of the generic machinery arrives free.
///
/// ω = (−1 + √−3)/2 with ω² + ω + 1 = 0; the rational primes split by their residue mod 3
/// (`p ≡ 2` inert — 2 and 5 are Eisenstein primes, unlike Gaussian; `p ≡ 1` split;
/// 3 = −ω²(1−ω)² ramified).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Eisenstein;

impl sealed::Sealed for Eisenstein {}

impl QuadraticBase for Eisenstein {
    const SYMBOL: &'static str = "ω";
    const BETA_MINPOLY: (i64, i64) = (-1, -1); // ω² = −ω − 1, disc −3

    fn norm_form(a: &IBig, b: &IBig) -> UBig {
        // a² − a·b + b² = (a − b/2)² + 3b²/4 — positive-definite.
        (a * a - a * b + b * b).unsigned_abs()
    }

    fn mul_coords(a: &IBig, b: &IBig, c: &IBig, d: &IBig) -> (IBig, IBig) {
        // (a + bω)(c + dω) = (ac − bd) + (ad + bc − bd)ω (ω² = −1 − ω folded in).
        (a * c - b * d, a * d + b * c - b * d)
    }

    fn conj_coords(a: &IBig, b: &IBig) -> (IBig, IBig) {
        // ω̄ = ω² = −1 − ω: the conjugate is not a coordinate flip.
        (a - b, -b)
    }

    fn unit_orbit(a: &IBig, b: &IBig) -> SmallVec<[(IBig, IBig); 6]> {
        // The units 1, ω, ω² and their negatives acting on a + b·ω.
        smallvec![
            (a.clone(), b.clone()),
            (-b.clone(), a - b),
            (b - a, -a),
            (-a.clone(), -b.clone()),
            (b.clone(), b - a),
            (a - b, a.clone()),
        ]
    }

    fn in_canonical_sector(a: &IBig, b: &IBig) -> bool {
        // The 60° sector, upper edge open: a > b ≥ 0 — exactly one element per orbit
        // (explicit comparisons: dashu's `Sign` counts zero as positive). The orbit of 1
        // contains 1 + ω = e^{iπ/3} on the open edge, correctly excluded.
        *a > *b && *b >= IBig::ZERO
    }

    fn coords_are_prime(a: &IBig, b: &IBig) -> bool {
        // N an ordinary prime ⟹ prime (split primes and the ramified 1−ω with
        // N = 3); or the element is a unit multiple of an inert rational prime
        // p ≡ 2 (mod 3) — in the ω-basis these sit on the three rational lines
        // b = 0, a = 0, a = b (a + a·ω = a·(−ω²)).
        let a_zero = a.is_zero();
        let b_zero = b.is_zero();
        if a_zero && b_zero {
            return false;
        }
        if a_zero || b_zero || a == b {
            // On the three rational lines the element is a unit multiple of |p|:
            // ±p (b = 0), ±p·ω (a = 0), ±p·(1+ω) = ±p·(−ω²) (a = b).
            let p = if a_zero { b.clone() } else { a.clone() };
            let mag = p.unsigned_abs();
            let inert = int_is_prime(&mag) && (mag % UBig::from(3u8)) == UBig::from(2u8);
            return inert;
        }
        int_is_prime(&Self::norm_form(a, b))
    }
}

/// The ℤ\[√−2\] base: the √2-stretched square lattice, two units — Phase 2 Stage P1.
///
/// β = √−2 with β² = −2; the rational primes split by residue mod 8 (`p ≡ 5, 7` inert —
/// 5 and 7 are primes here; `p ≡ 1, 3` split; `2 = −β²` ramified).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SqrtNeg2;

impl sealed::Sealed for SqrtNeg2 {}

impl QuadraticBase for SqrtNeg2 {
    const SYMBOL: &'static str = "√-2";
    const BETA_MINPOLY: (i64, i64) = (0, -2); // β² = −2, disc −8

    fn norm_form(a: &IBig, b: &IBig) -> UBig {
        // a² + 2b² — positive-definite.
        (a * a + IBig::from(2u8) * (b * b)).unsigned_abs()
    }

    fn mul_coords(a: &IBig, b: &IBig, c: &IBig, d: &IBig) -> (IBig, IBig) {
        // (a + bβ)(c + dβ) = (ac − 2bd) + (ad + bc)β (β² = −2 folded in).
        (a * c - IBig::from(2u8) * (b * d), a * d + b * c)
    }

    fn conj_coords(a: &IBig, b: &IBig) -> (IBig, IBig) {
        // β̄ = −β: a plain coordinate flip, as in the Gaussian base.
        (a.clone(), -b.clone())
    }

    fn unit_orbit(a: &IBig, b: &IBig) -> SmallVec<[(IBig, IBig); 6]> {
        // The units ±1.
        smallvec![(a.clone(), b.clone()), (-a.clone(), -b.clone())]
    }

    fn in_canonical_sector(a: &IBig, b: &IBig) -> bool {
        // The right half-plane, imaginary axis closed upward: a > 0, or a = 0 ∧ b > 0 —
        // exactly one element per 2-element orbit.
        *a > IBig::ZERO || (a.is_zero() && *b > IBig::ZERO)
    }

    fn coords_are_prime(a: &IBig, b: &IBig) -> bool {
        // N an ordinary prime ⟹ prime (the split primes and the ramified β itself with
        // N = 2); or the rational line b = 0 ∧ |a| an inert rational prime p ≡ 5, 7
        // (mod 8). β has norm 2 — not a unit multiple of a rational — so b = 0 is the
        // only rational line.
        if a.is_zero() && b.is_zero() {
            return false;
        }
        if b.is_zero() {
            let mag = a.unsigned_abs();
            let r = mag.clone() % UBig::from(8u8);
            return int_is_prime(&mag) && (r == UBig::from(5u8) || r == UBig::from(7u8));
        }
        int_is_prime(&Self::norm_form(a, b))
    }
}

/// The ℤ\[τ₇\] base: τ₇ = (1 + √−7)/2 with τ₇² = τ₇ − 2, two units — Phase 2 Stage P1.
///
/// The half-integral basis of the discriminant −7 (the smallest odd Heegner
/// discriminant); the basis angle ≈ 69.3° keeps the four-corner rule's `[60°, 120°]`
/// window. The rational primes split by residue mod 7 (`p ≡ 3, 5, 6` inert;
/// `p ≡ 1, 2, 4` split — note 2 splits, `2 = τ₇·τ̄₇`; `7 = −(2τ₇ − 1)²` ramified).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tau7;

impl sealed::Sealed for Tau7 {}

impl QuadraticBase for Tau7 {
    const SYMBOL: &'static str = "τ₇";
    const BETA_MINPOLY: (i64, i64) = (1, -2); // τ² = τ − 2, disc −7

    fn norm_form(a: &IBig, b: &IBig) -> UBig {
        // a² + ab + 2b² = (a + b/2)² + 7b²/4 — positive-definite.
        (a * a + a * b + IBig::from(2u8) * (b * b)).unsigned_abs()
    }

    fn mul_coords(a: &IBig, b: &IBig, c: &IBig, d: &IBig) -> (IBig, IBig) {
        // (a + bτ)(c + dτ) = (ac − 2bd) + (ad + bc + bd)τ (τ² = τ − 2 folded in).
        (a * c - IBig::from(2u8) * (b * d), a * d + b * c + b * d)
    }

    fn conj_coords(a: &IBig, b: &IBig) -> (IBig, IBig) {
        // τ̄ = 1 − τ: the conjugate shifts the rational coordinate (not a flip).
        (a + b, -b)
    }

    fn unit_orbit(a: &IBig, b: &IBig) -> SmallVec<[(IBig, IBig); 6]> {
        // The units ±1.
        smallvec![(a.clone(), b.clone()), (-a.clone(), -b.clone())]
    }

    fn in_canonical_sector(a: &IBig, b: &IBig) -> bool {
        // The right half-plane, imaginary axis closed upward — same as ℤ[√−2].
        *a > IBig::ZERO || (a.is_zero() && *b > IBig::ZERO)
    }

    fn coords_are_prime(a: &IBig, b: &IBig) -> bool {
        // N an ordinary prime ⟹ prime (the split primes — 2 = τ₇·τ̄₇ among them — and
        // the ramified 2τ₇ − 1 = √−7 with N = 7); or the rational line b = 0 ∧ |a| an
        // inert rational prime p ≡ 3, 5, 6 (mod 7). τ₇ has norm 2, so b = 0 is the
        // only rational line.
        if a.is_zero() && b.is_zero() {
            return false;
        }
        if b.is_zero() {
            let mag = a.unsigned_abs();
            let r = mag.clone() % UBig::from(7u8);
            return int_is_prime(&mag)
                && (r == UBig::from(3u8) || r == UBig::from(5u8) || r == UBig::from(6u8));
        }
        int_is_prime(&Self::norm_form(a, b))
    }
}

/// The ℤ\[τ₁₁\] base: τ₁₁ = (1 + √−11)/2 with τ₁₁² = τ₁₁ − 3, two units — Phase 2
/// Stage P1.
///
/// The half-integral basis of the discriminant −11; the basis angle ≈ 73.2° keeps the
/// four-corner rule's window. The rational primes split by residue mod 11
/// (`p ≡ 2, 6, 7, 8, 10` inert — 2 is inert here, the τ₇ contrast; `p ≡ 1, 3, 4, 5, 9`
/// split — 3 splits, `3 = τ₁₁·τ̄₁₁`; `11 = −(2τ₁₁ − 1)²` ramified).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tau11;

impl sealed::Sealed for Tau11 {}

impl QuadraticBase for Tau11 {
    const SYMBOL: &'static str = "τ₁₁";
    const BETA_MINPOLY: (i64, i64) = (1, -3); // τ² = τ − 3, disc −11

    fn norm_form(a: &IBig, b: &IBig) -> UBig {
        // a² + ab + 3b² = (a + b/2)² + 11b²/4 — positive-definite.
        (a * a + a * b + IBig::from(3u8) * (b * b)).unsigned_abs()
    }

    fn mul_coords(a: &IBig, b: &IBig, c: &IBig, d: &IBig) -> (IBig, IBig) {
        // (a + bτ)(c + dτ) = (ac − 3bd) + (ad + bc + bd)τ (τ² = τ − 3 folded in).
        (a * c - IBig::from(3u8) * (b * d), a * d + b * c + b * d)
    }

    fn conj_coords(a: &IBig, b: &IBig) -> (IBig, IBig) {
        // τ̄ = 1 − τ: the conjugate shifts the rational coordinate, as in the τ₇ base.
        (a + b, -b)
    }

    fn unit_orbit(a: &IBig, b: &IBig) -> SmallVec<[(IBig, IBig); 6]> {
        // The units ±1.
        smallvec![(a.clone(), b.clone()), (-a.clone(), -b.clone())]
    }

    fn in_canonical_sector(a: &IBig, b: &IBig) -> bool {
        // The right half-plane, imaginary axis closed upward — same as ℤ[√−2].
        *a > IBig::ZERO || (a.is_zero() && *b > IBig::ZERO)
    }

    fn coords_are_prime(a: &IBig, b: &IBig) -> bool {
        // N an ordinary prime ⟹ prime (the split primes — 3 = τ₁₁·τ̄₁₁ among them —
        // and the ramified 2τ₁₁ − 1 = √−11 with N = 11); or the rational line b = 0 ∧
        // |a| an inert rational prime p ≡ 2, 6, 7, 8, 10 (mod 11). τ₁₁ has norm 3, so
        // b = 0 is the only rational line.
        if a.is_zero() && b.is_zero() {
            return false;
        }
        if b.is_zero() {
            let mag = a.unsigned_abs();
            let r = mag.clone() % UBig::from(11u8);
            return int_is_prime(&mag)
                && (r == UBig::from(2u8)
                    || r == UBig::from(6u8)
                    || r == UBig::from(7u8)
                    || r == UBig::from(8u8)
                    || r == UBig::from(10u8));
        }
        int_is_prime(&Self::norm_form(a, b))
    }
}

/// Ordinary integer primality — the fast backend (Phase 2 Stage P4): trial division
/// by the small primes, deterministic Miller–Rabin below the 13-base bound, BPSW
/// beyond (the engines are self-implemented in the crate's `factor` module, amending
/// v1's "blocked upstream" stance).
///
/// Exposed as a standalone utility (the fuzz oracle's cross-check handle, among other
/// uses): deterministic at every size it accepts — exact
/// below the bound, the standard BPSW stance beyond.
pub fn int_is_prime(n: &UBig) -> bool {
    crate::factor::is_prime(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::surd::tests::SeededStream;

    /// The basis geometry the four-corner rule needs, pinned: with β's trace `t` and
    /// norm `n`, the angle θ between the basis vectors has `cos θ = t/(2√n)`, and the
    /// Euclidean window is `60° ≤ θ ≤ 120°` ⟺ `t² ≤ n`. Both
    /// quantities are read off the base items themselves — `conj_coords(0, 1)` hands
    /// over `β̄`, whose rational coordinate is `β + β̄ = Tr(β)` exactly when the
    /// β-coefficient comes out as −1.
    #[test]
    fn basis_angles_stay_in_the_euclidean_window() {
        let cases: [(&'static str, i64, u64); 5] = [
            ("i", 0, 1),   // Gaussian: 90°
            ("ω", -1, 1),  // Eisenstein: 120° — the boundary, attained with equality
            ("√-2", 0, 2), // SqrtNeg2: 90°
            ("τ₇", 1, 2),  // Tau7: arccos(1/(2√2)) ≈ 69.3°
            ("τ₁₁", 1, 3), // Tau11: arccos(1/(2√3)) ≈ 73.2°
        ];
        let checks = [
            geometry::<Gaussian>,
            geometry::<Eisenstein>,
            geometry::<SqrtNeg2>,
            geometry::<Tau7>,
            geometry::<Tau11>,
        ];
        for (check, (name, trace, norm)) in checks.iter().zip(cases) {
            check(name, trace, norm);
        }
    }

    /// The minpoly pairs pin the discriminants `T² + 4M`: −4, −3, −8, −7, −11 — the
    /// splitting arithmetic of `factor` rests on them.
    #[test]
    fn minpoly_discriminants_are_pinned() {
        assert_eq!(<Gaussian as QuadraticBase>::BETA_MINPOLY, (0, -1));
        assert_eq!(<Eisenstein as QuadraticBase>::BETA_MINPOLY, (-1, -1));
        assert_eq!(<SqrtNeg2 as QuadraticBase>::BETA_MINPOLY, (0, -2));
        assert_eq!(<Tau7 as QuadraticBase>::BETA_MINPOLY, (1, -2));
        assert_eq!(<Tau11 as QuadraticBase>::BETA_MINPOLY, (1, -3));
    }

    fn geometry<B: QuadraticBase>(name: &str, trace: i64, norm: u64) {
        let (conj_a, conj_b) = B::conj_coords(&IBig::ZERO, &IBig::ONE);
        assert_eq!(
            conj_b,
            -IBig::ONE,
            "{name}: β̄ must carry the −1 β-coefficient"
        );
        assert_eq!(conj_a, IBig::from(trace), "{name}: Tr(β) pinned");
        let n = B::norm_form(&IBig::ZERO, &IBig::ONE);
        assert_eq!(n, UBig::from(norm), "{name}: N(β) pinned");
        let t2 = conj_a.clone() * &conj_a;
        assert!(
            t2 <= IBig::from(norm),
            "{name}: Tr(β)² = {t2} exceeds N(β) = {n} — outside the [60°, 120°] window"
        );
    }

    /// The ring laws behind every generic algorithm, over seeded coordinates for all
    /// five bases: the norm is multiplicative through `mul_coords`, conjugation is an
    /// involution and an anti-automorphism, and multiplication is commutative.
    #[test]
    fn mul_laws_hold_on_every_base() {
        mul_laws::<Gaussian>(0x6A1);
        mul_laws::<Eisenstein>(0x6A2);
        mul_laws::<SqrtNeg2>(0x6A3);
        mul_laws::<Tau7>(0x6A4);
        mul_laws::<Tau11>(0x6A5);
    }

    fn mul_laws<B: QuadraticBase>(seed: u64) {
        let mut rng = SeededStream::new(seed);
        for _ in 0..200 {
            let (a, b) = (
                IBig::from(rng.next_i64(30) - 15),
                IBig::from(rng.next_i64(30) - 15),
            );
            let (c, d) = (
                IBig::from(rng.next_i64(30) - 15),
                IBig::from(rng.next_i64(30) - 15),
            );
            let (x, y) = B::mul_coords(&a, &b, &c, &d);
            // N(z·w) = N(z)·N(w)
            assert_eq!(
                B::norm_form(&x, &y),
                B::norm_form(&a, &b) * B::norm_form(&c, &d)
            );
            // commutativity
            assert_eq!((x.clone(), y.clone()), B::mul_coords(&c, &d, &a, &b));
            // conj(z·w) = conj(z)·conj(w), and conj∘conj = id
            let (za, zb) = B::conj_coords(&a, &b);
            let (wc, wd) = B::conj_coords(&c, &d);
            let (ca, cb) = B::conj_coords(&x, &y);
            assert_eq!((ca, cb), B::mul_coords(&za, &zb, &wc, &wd));
            let (back_a, back_b) = B::conj_coords(&za, &zb);
            assert_eq!((back_a, back_b), (a, b));
        }
    }
}
