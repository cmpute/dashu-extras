//! Binary quadratic forms of negative discriminant — the class group of the imaginary
//! quadratic order.
//!
//! A binary quadratic form `a·x² + b·xy + c·y²` has discriminant `d = b² − 4ac`; for
//! `d < 0` the primitive positive-definite forms of that discriminant, taken up to proper
//! equivalence, are the class group of the quadratic order `ℤ[(d + √d)/2]`. Gauss's
//! reduction pins exactly one reduced representative per class (`−a < b ≤ a ≤ c`, with
//! `b ≥ 0` on the boundary `a = c`), Dirichlet's composition is the group law, and the
//! reduced forms listed ascending are the group as a set — their count is the class
//! number. This is the imaginary-side twin of the real story the crate already tells
//! (`QuadraticSurd`'s continued fractions and Pell are units of real orders; forms are
//! classes of imaginary ones), and the five norm-Euclidean rings are exactly its
//! class-number-1 discriminants (−4, −3, −8, −7, −11).
//!
//! Every [`QuadraticForm`] value is a canonical representative: construction reduces
//! ([`new`](QuadraticForm::new)), structural equality is class equality, and arithmetic
//! stays reduced. References: Cox, *Primes of the form x² + ny²*, §3 (the class group and
//! Dirichlet composition); Cohen, *A Course in Computational Algebraic Number Theory*,
//! §5.4 (the computational shape of reduction and composition).

use crate::cf::floor_div_rem;
use dashu_base::{BitTest, DivExact, ExtendedGcd, Gcd, Sign, UnsignedAbs};
use dashu_int::{IBig, UBig};

/// A primitive reduced binary quadratic form `(a, b, c)`: `a·x² + b·xy + c·y²` of
/// discriminant `d = b² − 4ac < 0`, held in the canonical reduced representative
///
/// ```text
/// −a < b ≤ a ≤ c,   b ≥ 0 when a = c,   gcd(a, b, c) = 1,   d = b² − 4ac < 0
/// ```
///
/// One representative per proper equivalence class: structural [`Eq`]/[`Hash`] is
/// equality of ideal classes of the order `ℤ[(d + √d)/2]`, [`principal`] is the identity
/// and [`compose`](QuadraticForm::compose) the group law — with the discriminant stored,
/// so that composing across discriminants panics on the crate's "one value, one field"
/// rule. After reduction `a ≤ √(|d|/3)`, `|b| ≤ a` and `c ≤ |d|/3`.
///
/// [`principal`]: QuadraticForm::principal
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QuadraticForm {
    /// The leading coefficient, `a > 0`.
    pub(crate) a: IBig,
    /// The middle coefficient, `−a < b ≤ a`.
    pub(crate) b: IBig,
    /// The trailing coefficient, `c ≥ a`.
    pub(crate) c: IBig,
    /// The discriminant, `b² − 4ac < 0`.
    pub(crate) d: IBig,
}

impl QuadraticForm {
    /// The **principal form** of the discriminant `d`: `(1, d mod 2, (d mod 2 − d)/4)` —
    /// the identity of the class group, the form represented by the order itself.
    ///
    /// # Panics
    ///
    /// If `d ≥ 0`, or `d ≢ 0, 1 (mod 4)` — anything that is not a negative discriminant.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_int::IBig;
    /// use dashu_quadratic::QuadraticForm;
    ///
    /// // Odd discriminant: (1, 1, 12). Even discriminant: (1, 0, 2).
    /// assert_eq!(
    ///     QuadraticForm::principal(-47).to_parts(),
    ///     (&IBig::from(1), &IBig::from(1), &IBig::from(12))
    /// );
    /// assert_eq!(
    ///     QuadraticForm::principal(-8).to_parts(),
    ///     (&IBig::from(1), &IBig::from(0), &IBig::from(2))
    /// );
    /// ```
    #[track_caller]
    pub fn principal<T: Into<IBig>>(d: T) -> QuadraticForm {
        let d = d.into();
        check_discriminant(&d, "QuadraticForm::principal");
        let b = if d.clone().unsigned_abs().bit(0) {
            IBig::ONE
        } else {
            IBig::ZERO
        };
        // c = (b² − d)/4 — integral because d ≡ 0, 1 (mod 4).
        let c = DivExact::div_exact(&b * &b - &d, IBig::from(4u8), &())
            .expect("a discriminant is 0 or 1 (mod 4)");
        QuadraticForm {
            a: IBig::ONE,
            b,
            c,
            d,
        }
    }

    /// The form `(a, b, c)` of derived discriminant `b² − 4ac`, **reduced** — any
    /// primitive positive-definite triple lands on the canonical representative of its
    /// class. There is no separate reduction step: construction is reduction.
    ///
    /// # Panics
    ///
    /// If the triple is not positive definite (`a > 0` and `b² < 4ac` fails — a negative
    /// `a` is *not* negated into a valid form) or not primitive (`gcd(a, b, c) > 1`).
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_int::IBig;
    /// use dashu_quadratic::QuadraticForm;
    ///
    /// // (13, 9, 2) has discriminant −23 and reduces to (2, −1, 3).
    /// let f = QuadraticForm::new(13, 9, 2);
    /// assert_eq!(f.to_parts(), (&IBig::from(2), &IBig::from(-1), &IBig::from(3)));
    /// assert_eq!(f.discriminant(), &IBig::from(-23));
    ///
    /// // An already-reduced triple is left alone.
    /// assert_eq!(
    ///     QuadraticForm::new(5, -2, 7).to_parts(),
    ///     (&IBig::from(5), &IBig::from(-2), &IBig::from(7))
    /// );
    /// ```
    #[track_caller]
    pub fn new<T: Into<IBig>>(a: T, b: T, c: T) -> QuadraticForm {
        let (a, b, c) = (a.into(), b.into(), c.into());
        let d = &b * &b - ((&a * &c) << 2usize);
        if a.sign() != Sign::Positive || d.sign() != Sign::Negative {
            panic!("QuadraticForm::new: the form ({a}, {b}, {c}) is not positive definite");
        }
        let g = IBig::from(Gcd::gcd(Gcd::gcd(&a, &b), &c));
        if !g.is_one() {
            panic!("QuadraticForm::new: the form ({a}, {b}, {c}) is not primitive (content {g})");
        }
        let (a, b, c) = reduce_parts(&d, a, b, c);
        QuadraticForm { a, b, c, d }
    }

    /// The discriminant `b² − 4ac`, shared by every form of the class group.
    pub fn discriminant(&self) -> &IBig {
        &self.d
    }

    /// The reduced coefficients `(a, b, c)` — the value is `a·x² + b·xy + c·y²`.
    pub fn to_parts(&self) -> (&IBig, &IBig, &IBig) {
        (&self.a, &self.b, &self.c)
    }

    /// Whether this is the **principal form** — the identity of the class group. Always
    /// `a = 1`; the inverse of [`is_principal`](Self::is_principal) is meaningful because
    /// a class is trivial exactly when its representative is.
    pub fn is_principal(&self) -> bool {
        self.a.is_one()
    }

    /// The **inverse** in the class group: `(a, −b, c)`, reduced.
    ///
    /// Composing with the inverse lands on the principal form (a pinned law of the test
    /// suite), and the reduced forms that are their own inverses are exactly the
    /// ambiguous boundary cases `b = 0`, `|b| = a` and `a = c`.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_quadratic::reduced_forms;
    ///
    /// let forms = reduced_forms(-23);
    /// // The generator (2, 1, 3) inverts into (2, −1, 3).
    /// assert_eq!(forms[2].inverse(), forms[1]);
    /// assert_eq!(forms[2].inverse().compose(&forms[2]), forms[0]);
    /// ```
    pub fn inverse(&self) -> QuadraticForm {
        let (a, b, c) = reduce_parts(&self.d, self.a.clone(), -self.b.clone(), self.c.clone());
        QuadraticForm {
            a,
            b,
            c,
            d: self.d.clone(),
        }
    }

    /// **Dirichlet composition** — the class-group law: the composition of the two
    /// classes, handed back reduced. Any Bézout solution of
    /// `a₁·u + a₂·v + s·w = n` (with `s = (b₁ + b₂)/2`, `n = gcd(a₁, a₂, s)`) composes
    /// to the same class, so the answer does not depend on the extended-gcd chain's
    /// sign conventions.
    ///
    /// # Panics
    ///
    /// If the operands carry distinct discriminants — the crate's "one value, one field"
    /// rule with the discriminant in the role of the field.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_quadratic::reduced_forms;
    ///
    /// // D = −23 carries three reduced forms — the cyclic group of order 3, generated
    /// // by (2, 1, 3): g² = ĝ, g³ = the principal form.
    /// let forms = reduced_forms(-23);
    /// let g = &forms[2];
    /// assert_eq!(g.compose(g), forms[1]);
    /// assert_eq!(g.compose(g).compose(g), forms[0]);
    /// ```
    #[track_caller]
    pub fn compose(&self, other: &QuadraticForm) -> QuadraticForm {
        if other.d != self.d {
            panic!(
                "QuadraticForm::compose: mixed discriminants {} and {} — composition requires \
                 one discriminant",
                self.d, other.d
            );
        }
        let d = &self.d;
        let (a1, b1, _) = self.to_parts();
        let (a2, b2, _) = other.to_parts();
        // `s = (b₁ + b₂)/2` is integral by the parity invariant (`b ≡ d (mod 2)` on every
        // reduced form), so the textbook parity-alignment step is unreachable.
        let s = DivExact::div_exact(b1 + b2, IBig::from(2u8), &())
            .expect("same-discriminant forms share the parity of b");
        // The Bézout chain: a₁·u₁ + a₂·v₁ = g, then g·u₂ + s·v₂ = n — folded,
        // a₁·(u₁u₂) + a₂·(v₁u₂) + s·v₂ = n with n = gcd(a₁, a₂, s).
        let (g, u1, v1) = ExtendedGcd::gcd_ext(a1, a2);
        let g = IBig::from(g);
        let (n, u2, v2) = ExtendedGcd::gcd_ext(&g, &s);
        let n = IBig::from(n);
        let u = u1 * &u2;
        let v = v1 * &u2;
        debug_assert_eq!(
            a1 * &u + a2 * &v + &s * &v2,
            n,
            "the Bézout chain solves a₁·u + a₂·v + s·w = n"
        );
        // Dirichlet's composed form; the two exact divisions are the classical content of
        // the construction (Cox Thm 3.11) and hold for every Bézout solution.
        let a3 = DivExact::div_exact(a1 * a2, &n * &n, &()).expect("n² divides a₁·a₂");
        let e = DivExact::div_exact(b1 * b2 + d, IBig::from(2u8), &()).expect("b₁·b₂ + d is even");
        let b3 = DivExact::div_exact(a1 * b2 * &u + a2 * b1 * &v + &e * &v2, n.clone(), &())
            .expect("Dirichlet integrality of the composed b");
        let c3 = DivExact::div_exact(&b3 * &b3 - d, &a3 << 2usize, &())
            .expect("the composed form carries the discriminant");
        debug_assert_eq!(
            &b3 * &b3 - ((&a3 * &c3) << 2usize),
            self.d,
            "composition preserves the discriminant"
        );
        QuadraticForm::new(a3, b3, c3)
    }

    /// The `n`-th **power** in the class group, by binary repeated
    /// [`compose`](Self::compose) — the crate's `usize` exponent convention
    /// ([`powi`](crate::QuadraticSurd::powi) and the rings' `powi` are the same shape),
    /// with `powi(0)` the principal form.
    ///
    /// # Examples
    ///
    /// ```
    /// use dashu_quadratic::{QuadraticForm, reduced_forms};
    ///
    /// // D = −47 is cyclic of order 5; (2, 1, 6) generates it.
    /// let forms = reduced_forms(-47);
    /// let g = &forms[2];
    /// assert_eq!(g.powi(2), forms[3]); // (3, −1, 4)
    /// assert_eq!(g.powi(5), QuadraticForm::principal(-47));
    /// ```
    pub fn powi(&self, n: usize) -> QuadraticForm {
        let mut acc = QuadraticForm::principal(self.d.clone());
        let mut base = self.clone();
        let mut exp = n;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.compose(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.compose(&base);
            }
        }
        acc
    }
}

/// The primitive **reduced forms** of the negative discriminant `d`, ascending by
/// `(a, b)` — the class group of the order `ℤ[(d + √d)/2]` as a list, its length the
/// class number `h(d)`. Fundamental and non-fundamental discriminants come out the same
/// way (the primitive forms of the conductor's order are what the enumeration keeps).
///
/// # Panics
///
/// If `d ≥ 0` or `d ≢ 0, 1 (mod 4)`; or if `|d|` does not fit `u64` — the enumeration is
/// `Θ(|d|)`, and beyond a machine word the interesting problem changes shape (analytic
/// class numbers). [`new`](QuadraticForm::new), [`compose`](QuadraticForm::compose) and
/// [`powi`](QuadraticForm::powi) carry no such bound.
///
/// # Examples
///
/// ```
/// use dashu_int::IBig;
/// use dashu_quadratic::reduced_forms;
///
/// // The three reduced forms of D = −23 — the cyclic group of order 3.
/// let forms = reduced_forms(-23);
/// assert_eq!(forms.len(), 3);
/// assert_eq!(
///     forms[2].to_parts(),
///     (&IBig::from(2), &IBig::from(1), &IBig::from(3))
/// );
/// ```
#[track_caller]
pub fn reduced_forms<T: Into<IBig>>(d: T) -> Vec<QuadraticForm> {
    let d = d.into();
    check_discriminant(&d, "reduced_forms");
    let magnitude = d.clone().unsigned_abs();
    let n = match u64::try_from(&magnitude) {
        Ok(n) => n,
        Err(_) => panic!(
            "reduced_forms: |d| = {magnitude} is beyond the enumeration range (the scan is Θ(|d|))"
        ),
    };
    // `a` runs to ⌊√(n/3)⌋ (3a² ≤ n on every reduced form); the float estimate of the
    // integer square root is corrected exactly.
    let third = n / 3;
    let mut amax = (third as f64).sqrt() as u64;
    while (amax + 1) * (amax + 1) <= third {
        amax += 1;
    }
    while amax > 0 && amax * amax > third {
        amax -= 1;
    }
    let parity = (n & 1) as i128;
    let mut out = Vec::new();
    for a in 1..=amax {
        let ai = a as i128;
        // `b` walks the half-open interval (−a, a] in the parity of d; the half-open
        // shape already deduplicates the `|b| = a` boundary (b = −a never appears).
        let mut b = -ai + 1;
        if b.rem_euclid(2) != parity {
            b += 1;
        }
        while b <= ai {
            let t = b * b + n as i128;
            if t % (4 * a as i128) == 0 {
                let c = (t / (4 * a as i128)) as u64;
                // Keep the primitive reduced triples; `c = a ∧ b < 0` is the twin of a
                // kept boundary form.
                if c >= a
                    && !(c == a && b < 0)
                    && Gcd::gcd(Gcd::gcd(a, b.unsigned_abs() as u64), c) == 1
                {
                    out.push(QuadraticForm {
                        a: IBig::from(a),
                        b: IBig::from(b),
                        c: IBig::from(c),
                        d: d.clone(),
                    });
                }
            }
            b += 2;
        }
    }
    out
}

/// Rejects anything that is not a negative discriminant: `d < 0` and `d ≡ 0, 1 (mod 4)` —
/// equivalently `|d| ≡ 0 or 3 (mod 4)`. Shared by the discriminant-typed surfaces of the
/// crate (the forms, and Cornacchia's algorithm).
#[track_caller]
pub(crate) fn check_discriminant(d: &IBig, site: &str) {
    if d.sign() != Sign::Negative {
        panic!("{site}: {d} is not a negative discriminant (must be < 0 and ≡ 0 or 1 (mod 4))");
    }
    let r = u8::try_from(d.clone().unsigned_abs() % UBig::from(4u8))
        .expect("the residue mod 4 fits a byte");
    if r == 1 || r == 2 {
        panic!("{site}: {d} is not a negative discriminant (must be < 0 and ≡ 0 or 1 (mod 4))");
    }
}

/// Reduces the primitive positive-definite triple `(a, b, c)` of discriminant `d` to the
/// canonical representative: two `SL₂(ℤ)` moves per iteration —
///
/// 1. **shift** `b` into `(−a, a]` (one Euclidean division: `b ← b − 2a·⌊(b + a − 1)/(2a)⌋`)
///    and recompute `c = (b² − d)/(4a)`;
/// 2. **swap** while `a > c`, or `a = c ∧ b < 0`: `(a, b, c) ← (c, −b, a)`.
///
/// Terminates because `a + |b| + c` strictly decreases at every productive step (a shift
/// shrinks `|b|` below `a`, a swap makes the smaller coefficient lead), and the sum is a
/// positive integer. Neither move changes primitivity or the discriminant.
fn reduce_parts(d: &IBig, mut a: IBig, mut b: IBig, mut c: IBig) -> (IBig, IBig, IBig) {
    debug_assert!(
        a.sign() == Sign::Positive,
        "reduction runs on a positive leading coefficient"
    );
    loop {
        let two_a = &a + &a;
        let (quot, _) = floor_div_rem(&b + &a - IBig::ONE, two_a.clone());
        if !quot.is_zero() {
            b -= two_a * quot;
            c = DivExact::div_exact(&b * &b - d, &a << 2usize, &())
                .expect("the shift preserves 4a | b² − d");
        }
        if a > c || (a == c && b.sign() == Sign::Negative) {
            core::mem::swap(&mut a, &mut c);
            b = -b;
            continue;
        }
        return (a, b, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn form(a: i64, b: i64, c: i64) -> QuadraticForm {
        QuadraticForm::new(a, b, c)
    }

    fn parts(f: &QuadraticForm) -> (i64, i64, i64) {
        let (a, b, c) = f.to_parts();
        (
            i64::try_from(a).expect("test coefficient fits i64"),
            i64::try_from(b).expect("test coefficient fits i64"),
            i64::try_from(c).expect("test coefficient fits i64"),
        )
    }

    #[test]
    fn construction_reduces_canonically() {
        // The PARI-checked sample: (13, 9, 2) has discriminant −23 and reduces to
        // (2, −1, 3); an already-reduced triple stays.
        assert_eq!(parts(&form(13, 9, 2)), (2, -1, 3));
        assert_eq!(parts(&form(5, -2, 7)), (5, -2, 7));
        // A shift-only reduction: (2, 5, 4) has discriminant −7 and reduces to the
        // principal form (1, 1, 2).
        assert_eq!(form(2, 5, 4), QuadraticForm::principal(-7));
        // A swap-only reduction: (7, 0, 1) has discriminant −28 and reduces to (1, 0, 7).
        assert_eq!(parts(&form(7, 0, 1)), (1, 0, 7));
        // The `a = c ∧ b < 0` boundary flips sign: (3, −1, 3) → (3, 1, 3).
        assert_eq!(parts(&form(3, -1, 3)), (3, 1, 3));
        // Negative discriminant survives the reduction identically.
        assert_eq!(form(13, 9, 2).discriminant(), &IBig::from(-23));
    }

    #[test]
    fn principal_forms_both_parities() {
        assert_eq!(parts(&QuadraticForm::principal(-3)), (1, 1, 1));
        assert_eq!(parts(&QuadraticForm::principal(-4)), (1, 0, 1));
        assert_eq!(parts(&QuadraticForm::principal(-8)), (1, 0, 2));
        assert_eq!(parts(&QuadraticForm::principal(-47)), (1, 1, 12));
        // The principal form is the identity and always `a = 1`.
        assert!(QuadraticForm::principal(-23).is_principal());
    }

    #[test]
    fn reduced_forms_match_the_pinned_lists() {
        let list =
            |d: i64| -> Vec<(i64, i64, i64)> { reduced_forms(d).iter().map(parts).collect() };
        assert_eq!(list(-4), [(1, 0, 1)]);
        assert_eq!(list(-23), [(1, 1, 6), (2, -1, 3), (2, 1, 3)]);
        assert_eq!(
            list(-47),
            [(1, 1, 12), (2, -1, 6), (2, 1, 6), (3, -1, 4), (3, 1, 4)]
        );
        // Boundary cases pinned by PARI: the `|b| = a` twin (17, 17, 19) survives with
        // b = +a, and the output order is ascending (a, b).
        assert_eq!(
            list(-1003),
            [(1, 1, 251), (11, -3, 23), (11, 3, 23), (17, 17, 19)]
        );
    }

    #[test]
    fn class_numbers_match_pari_on_samples() {
        // The nine Heegner discriminants, the issue's samples, and two conductor-2
        // orders — all PARI-checked.
        for d in [
            -3i64, -4, -7, -8, -11, -19, -43, -67, -163, -23, -47, -84, -136, -1000,
        ] {
            let h = reduced_forms(d).len();
            let expected = match d {
                -84 => 4,
                -136 => 4,
                -1000 => 10,
                _ => 1, // the Heegner nine
            };
            if d == -23 || d == -47 {
                continue; // pinned above (3 and 5)
            }
            assert_eq!(h, expected, "d = {d}");
        }
        assert_eq!(reduced_forms(-23).len(), 3);
        assert_eq!(reduced_forms(-47).len(), 5);
    }

    #[test]
    fn composition_carries_the_group_law_on_d_minus_23() {
        let forms = reduced_forms(-23);
        let (p, e, g) = (&forms[0], &forms[1], &forms[2]);
        // The cyclic group of order 3, PARI-checked pair by pair: g² = ĝ, g·ĝ = 1.
        assert_eq!(g.compose(g), *e);
        assert_eq!(g.compose(e), *p);
        assert_eq!(e.compose(e), *g);
        assert_eq!(g.compose(g).compose(g), *p);
        // Commutativity on the whole table.
        for f in &forms {
            for h in &forms {
                assert_eq!(f.compose(h), h.compose(f));
            }
        }
    }

    #[test]
    fn inverse_composes_to_the_principal_form() {
        for d in [-23i64, -47, -84, -136] {
            let principal = QuadraticForm::principal(d);
            for f in reduced_forms(d) {
                assert_eq!(f.inverse().compose(&f), principal, "d = {d}");
            }
        }
        // The ambiguous forms invert into themselves: (1, 1, 12) has |b| = a, (3, 0, 7)
        // has b = 0, (5, 4, 5) has a = c — one of each boundary shape on D = −84.
        for f in reduced_forms(-84) {
            let (a, b, c) = parts(&f);
            assert_eq!(
                f.inverse() == f,
                b == 0 || b.abs() == a || a == c,
                "f = ({a}, {b}, {c})"
            );
        }
    }

    #[test]
    fn powi_matches_iterated_composition() {
        let forms = reduced_forms(-47);
        let g = &forms[2]; // (2, 1, 6) — the generator, order 5
        assert_eq!(g.powi(0), QuadraticForm::principal(-47));
        let mut acc = QuadraticForm::principal(-47);
        for k in 1..=5 {
            acc = acc.compose(g);
            assert_eq!(g.powi(k), acc, "k = {k}");
        }
        assert_eq!(g.powi(5), QuadraticForm::principal(-47));
    }

    #[test]
    fn display_renders_the_polynomial() {
        assert_eq!(reduced_forms(-23)[0].to_string(), "x^2 + x*y + 6*y^2");
        assert_eq!(reduced_forms(-23)[1].to_string(), "2*x^2 - x*y + 3*y^2");
        assert_eq!(reduced_forms(-23)[2].to_string(), "2*x^2 + x*y + 3*y^2");
        assert_eq!(reduced_forms(-4)[0].to_string(), "x^2 + y^2");
        assert_eq!(QuadraticForm::principal(-84).to_string(), "x^2 + 21*y^2");
        assert_eq!(
            reduced_forms(-1003)[3].to_string(),
            "17*x^2 + 17*x*y + 19*y^2"
        );
    }

    #[test]
    fn panics_on_degenerate_construction() {
        // Not positive definite: negative `a` is not negated into a valid form.
        assert!(std::panic::catch_unwind(|| form(-2, 1, 3)).is_err());
        assert!(std::panic::catch_unwind(|| form(-1, 1, 3)).is_err());
        // Indefinite (d = 0) and positive definite... on the wrong side: d > 0.
        assert!(std::panic::catch_unwind(|| form(1, 2, 1)).is_err());
        assert!(std::panic::catch_unwind(|| form(1, 3, 1)).is_err());
        // Not primitive, with the content in the message.
        assert!(std::panic::catch_unwind(|| form(2, 0, 2)).is_err());
        assert!(std::panic::catch_unwind(|| form(2, 2, 2)).is_err());
        // Invalid discriminants for principal/reduced_forms.
        for d in [0i64, 5, 12, -1, -2, -14] {
            assert!(
                std::panic::catch_unwind(|| QuadraticForm::principal(d)).is_err(),
                "d = {d}"
            );
            assert!(
                std::panic::catch_unwind(|| reduced_forms(d)).is_err(),
                "d = {d}"
            );
        }
        // Mixed discriminants panic in compose — the "one value, one field" rule.
        let f23 = reduced_forms(-23).pop().expect("non-empty");
        let f47 = reduced_forms(-47).pop().expect("non-empty");
        assert!(std::panic::catch_unwind(move || f23.compose(&f47)).is_err());
        // The enumeration's machine-word bound: −2⁷⁴ is a discriminant the scan cannot
        // reach.
        let huge = -(IBig::ONE << 74usize);
        assert!(std::panic::catch_unwind(move || reduced_forms(huge)).is_err());
    }
}
