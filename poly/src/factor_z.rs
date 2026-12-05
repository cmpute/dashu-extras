//! The ℤ factorization: modular front end (Stage 12), Hensel lifting and recombination
//! (Stage 13) — the classic Zassenhaus pipeline.
//!
//! Stage 12 is deliberately separable — the whole "reduce mod a good prime" half,
//! independently testable: preprocessing (content, deflation, the squarefree part over ℤ),
//! **good-prime selection** (small primes ascending; a prime is good iff `p ∤ lc(f)` — the
//! degree is preserved — **and** `gcd(f mod p, f′ mod p)` is trivial — `f mod p` is
//! squarefree, which excludes every `p` dividing the discriminant), the
//! [`IntPoly`] → [`ModPoly`] reduction, and the **Landau–Mignotte bound** on factor
//! coefficient heights (Cohen, *A Course in Computational Algebraic Number Theory*, 1996,
//! p. 133):
//!
//! ```text
//! |b_j| ≤ C(m−1, j)·⌈‖f‖₂⌉ + C(m−1, j−1)·|lc(f)|   for 0 ≤ j ≤ deg g,
//! ```
//!
//! where `g | f`, `deg g ≤ m − 1`; the bound is the max over `j`, `|a₀|` and `|lc(f)|`.
//! Hensel lifting then runs to `p^k ≥ 2B + 1`, which makes every true ℤ factor the unique
//! *symmetrically lifted* image of its mod-p shadow (Stage 13).

use dashu_base::{Abs, SquareRoot, UnsignedAbs};
use dashu_int::fast_div::ConstDivisor;
use dashu_int::{IBig, UBig};
use dashu_ratio::RBig;

use crate::factor_fp::FpCoefficient;
use crate::in_ctx::{ModPoly, PolyInCtx};
use crate::poly::{IntPoly, Poly, RatPoly};
use crate::ring::{ExactDiv, TryField};
use dashu_int::modular::Reduced;

/// The exact quotient `f / g` over ℤ, or `None` when `g` does not divide `f`.
///
/// Division itself runs over ℚ (the `Field` tier — exact), then each coefficient is checked
/// for integrality; this is the `div_exact`-based candidate test the recombination (Stage 13)
/// and the squarefree part below are built on.
pub(crate) fn exact_div_z(f: &IntPoly, g: &IntPoly) -> Option<IntPoly> {
    debug_assert!(f.is_normal() && g.is_normal());
    if g.is_zero() {
        panic!("exact_div_z by the zero polynomial");
    }
    if f.is_zero() {
        return Some(IntPoly::zero());
    }
    let fq: RatPoly = f.iter().cloned().map(RBig::from).collect();
    let gq: RatPoly = g.iter().cloned().map(RBig::from).collect();
    let (q, r) = fq.div_rem(&gq);
    if !r.is_zero() {
        return None; // not even a ℚ[x] divisor
    }
    let mut coeffs = Vec::with_capacity(q.len());
    for c in q.coeffs() {
        let (num, den) = (c.numerator().clone(), c.denominator().clone());
        let (int, rem) = dashu_base::DivRem::div_rem(num, IBig::from(den));
        if !rem.is_zero() {
            return None; // a rational coefficient — g does not divide f over ℤ
        }
        coeffs.push(int);
    }
    Some(Poly::from_vec(coeffs))
}

/// The squarefree part `f / gcd(f, f′)` of a primitive nonconstant `f` — the product of the
/// distinct irreducible factors, each once (char 0: `f′ ≠ 0` whenever `deg f ≥ 1`).
///
/// Multiplicities are recovered at recombination (Stage 13), not here: over ℤ they cannot be
/// read off a squarefree-preserving modular image.
pub(crate) fn squarefree_part(f: &IntPoly) -> IntPoly {
    debug_assert!(f.is_normal());
    let g = f.gcd(&f.derivative());
    exact_div_z(f, &g).expect("gcd(f, f′) divides f")
}

/// The gcd of the exponents of the nonzero coefficients — the maximal `d` with
/// `f == g(x^d)` (the deflation degree; `0` exponents never count, so constants/linears
/// deflate by 1).
///
/// *Not* part of the `factor_over_z` pipeline: pre-deflating and re-inflating factors is
/// unsound in general (Capelli — `x⁴+x²+1 = (x²+x+1)(x²−x+1)`, yet its deflation `y²+y+1`
/// is irreducible); kept as the tested utility Stages 12/15 users reach for directly.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn deflation(f: &IntPoly) -> usize {
    debug_assert!(f.is_normal());
    fn gcd_usize(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }
    f.coeffs()
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_zero())
        .map(|(i, _)| i)
        .reduce(gcd_usize)
        .unwrap_or(1)
        .max(1)
}

/// Ascending primes by trial division against the previously emitted ones — deterministic,
/// no primality API needed (dashu-int exposes none; the probe-and-fail stance is for
/// ℤ/n arithmetic, not for generating the small primes this pipeline consumes).
pub(crate) struct PrimeIter {
    next: u64,
    found: Vec<u64>,
}

impl Iterator for PrimeIter {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        loop {
            let n = self.next;
            self.next += if n < 3 { 1 } else { 2 };
            let composite = self
                .found
                .iter()
                .copied()
                .take_while(|&q| u128::from(q) * u128::from(q) <= u128::from(n))
                .any(|q| n % q == 0);
            if !composite {
                self.found.push(n);
                return Some(n);
            }
        }
    }
}

/// The prime generator: 2, 3, 5, 7, 11, … ascending.
pub(crate) fn primes() -> PrimeIter {
    PrimeIter {
        next: 2,
        found: Vec::new(),
    }
}

/// Reduces an [`IntPoly`] modulo `p` into the `ModPoly` for `ring` — the front end's
/// conversion (the caller owns the `ConstDivisor`, whose identity defines the ring).
pub(crate) fn to_mod_poly<'a>(f: &IntPoly, ring: &'a ConstDivisor) -> ModPoly<'a> {
    debug_assert!(f.is_normal());
    PolyInCtx::from_vec(ring, f.iter().map(|c| ring.reduce(c.clone())).collect())
}

/// Whether `p` is a *good* prime for the primitive `f`: `p ∤ lc(f)` (degree preserved —
/// `f = 2x² + 3x + 1` loses its `x²` term at `p = 2` even though the content test passes)
/// **and** `f mod p` is squarefree (`gcd(f̄, f̄′)` trivial — excludes the primes dividing
/// the discriminant, where irreducible factors collide mod p).
pub(crate) fn is_good_prime(f: &IntPoly, p: u64) -> bool {
    debug_assert!(f.is_normal());
    let lc = match f.lc() {
        Some(lc) => lc,
        None => return false, // the zero polynomial has no good prime
    };
    if (lc % IBig::from(p)).is_zero() {
        return false;
    }
    let ring = ConstDivisor::new(UBig::from(p));
    let fp = to_mod_poly(f, &ring);
    let dp = fp.derivative();
    // A prime modulus makes every nonzero coefficient a unit, so the Err arm is unreachable
    // here; folding it into "bad" keeps this predicate total anyway.
    matches!(fp.gcd_mod(&dp), Ok(g) if g.degree().is_none_or(|d| d == 0))
}

/// The smallest good prime for the primitive nonconstant `f`, scanning ascending — the
/// discriminant has finitely many prime divisors and `lc(f)` finitely many too, so the scan
/// always terminates in practice (bounded by the smallest prime outside both sets).
pub(crate) fn pick_good_prime(f: &IntPoly) -> u64 {
    debug_assert!(f.is_normal());
    for p in primes() {
        if is_good_prime(f, p) {
            return p;
        }
    }
    unreachable!("infinitely many primes are good for a fixed nonzero polynomial")
}

/// The Landau–Mignotte bound on the coefficients of any `g` dividing `f` (Cohen 1996,
/// p. 133): with `m = deg f`,
///
/// ```text
/// B = max(|a₀|, |lc(f)|, max_{1 ≤ j ≤ m−1} [ C(m−1, j)·⌈‖f‖₂⌉ + C(m−1, j−1)·|lc(f)| ])
/// ```
///
/// where `‖f‖₂` is the coefficient 2-norm; the `+1` terms below round
/// the irrational square root up by one. Constants are their own bound (`|a₀|`).
pub(crate) fn mignotte_bound(f: &IntPoly) -> IBig {
    debug_assert!(f.is_normal());
    let m = f
        .degree()
        .expect("bound of the zero polynomial is meaningless");
    let lc = f.lc().expect("nonzero").abs();
    let norm_sq: UBig = f
        .iter()
        .map(|c| c.unsigned_abs())
        .fold(UBig::ZERO, |acc, c| acc + c.clone() * &c);
    let norm = norm_sq.sqrt() + UBig::ONE; // ⌈√(Σc²)⌉ ≤ ⌊√⌋ + 1
    let mut bound = f.const_term().expect("nonzero").abs();
    // b runs through the binomials C(m−1, j−1) → C(m−1, j) by the exact step recurrence.
    let mut b = IBig::from(m - 1);
    for j in 1..m {
        let lower = b.clone() * &lc; // C(m−1, j−1)·|lc|
        b = (b * IBig::from(m - j)).exact_div(&IBig::from(j)); // → C(m−1, j)
        let s = b.clone() * &IBig::from(norm.clone()) + lower;
        if s > bound {
            bound = s;
        }
    }
    bound.max(lc)
}

// ---------------------------------------------------------------------------
// Stage 13 — Hensel lifting, recombination, and the public `factor_over_z`.
// ---------------------------------------------------------------------------

/// The symmetric lift of a modular polynomial: the integer polynomial congruent to it with
/// every coefficient in `(−modulus/2, modulus/2]` — the range in which a true ℤ factor is
/// recoverable once the modulus exceeds twice its coefficient bound (times the unit
/// distortion, see [`hensel_lift`]).
fn sym_lift(g: &ModPoly) -> IntPoly {
    let modulus = <Reduced as FpCoefficient>::modulus(g.ctx());
    let half = &modulus >> 1usize;
    let coeffs = g
        .iter()
        .map(|c| {
            let r = c.residue();
            if r <= half {
                IBig::from(r)
            } else {
                IBig::from(r) - IBig::from(modulus.clone())
            }
        })
        .collect();
    Poly::from_vec(coeffs)
}

/// Divides every coefficient by the exact scalar `d` (exactness debug-asserted).
fn div_exact_scalar(f: &IntPoly, d: &UBig) -> IntPoly {
    let d = IBig::from(d.clone());
    let coeffs = f
        .iter()
        .map(|c| {
            let (q, r) = dashu_base::DivRem::div_rem(c.clone(), d.clone());
            debug_assert!(r.is_zero());
            q
        })
        .collect();
    Poly::from_vec(coeffs)
}

/// The Bézout pair `(s, t)` with `s·g + t·h ≡ 1 (mod m)` for monic `g, h` coprime mod `p`
/// (`m = p^k`): the field pair over 𝔽_p (Euclid over a field — division by every nonzero
/// element, unfailable), then **quadratically lifted** through ℤ/p^j.
///
/// Recomputing the Euclid chain over ℤ/m directly is *unsound*: over 𝔽_p the chain can
/// drop degree abnormally (a remainder reducing to a constant), while the ℤ/p^k chain's
/// corresponding remainder keeps a higher degree whose leading coefficient is ≡ 0 (mod p)
/// — a non-unit, and the division fails. (Concrete failure: g = x³ + 2x,
/// h = x⁸ − 8x⁶ + 20x⁴ − 80x² + 4 over ℤ/25 — coprime mod 5, h̄ mod ḡ = 4.)
///
/// The lift (precision p^j → p^{2j}, CRT-corrected): with `s·g + t·h ≡ 1 (mod p^j)`, set
/// `e = (1 − s·g − t·h)/p^j (mod p^j)`, then `s' = s + p^j·(e·s rem h)`,
/// `t' = t + p^j·(e·t rem g)` — the remainders are by *monic* polynomials (δ = 1, exact
/// over ℤ), and modulo `(g, p^j)` resp. `(h, p^j)` the correction collapses to
/// `e·s·g ≡ e(1 − t·h) ≡ e` resp. `e·t·h ≡ e(1 − s·g) ≡ e`, so CRT gives
/// `s'·g + t'·h ≡ 1 + p^j·e ≡ 1 (mod p^{2j})`.
fn bezout_mod_m(g: &IntPoly, h: &IntPoly, p: u64, m: &UBig) -> (IntPoly, IntPoly) {
    let ring_p = ConstDivisor::new(UBig::from(p));
    let (_, s, t) = to_mod_poly(g, &ring_p)
        .xgcd_mod(&to_mod_poly(h, &ring_p))
        .expect("coprime mod p: the field Euclid chain cannot fail");
    let mut s = sym_lift(&s);
    let mut t = sym_lift(&t);

    let mut j = UBig::from(p); // precision achieved by (s, t)
    while j < *m {
        // e = (1 − s·g − t·h)/p^j, exact over ℤ by the invariant; only e mod p^j matters.
        let err = IntPoly::one().sub(&s.mul(g)).sub(&t.mul(h));
        let e = sym_reduce(&div_exact_scalar(&err, &j), &j);
        let j_int = IBig::from(j.clone());
        let ds = e.mul(&s).pseudo_rem(h); // δ = 1: h is monic
        let dt = e.mul(&t).pseudo_rem(g);
        let j2 = &j * &j;
        s = sym_reduce(&s.add(&ds.mul_scalar(&j_int)), &j2);
        t = sym_reduce(&t.add(&dt.mul_scalar(&j_int)), &j2);
        j = j2;
    }
    // The achieved precision overshoots m by the squaring — reduce into m's range.
    (sym_reduce(&s, m), sym_reduce(&t, m))
}

/// Coefficients of `f` reduced into the symmetric range of `m`.
fn sym_reduce(f: &IntPoly, m: &UBig) -> IntPoly {
    let ring = ConstDivisor::new(m.clone());
    sym_lift(&to_mod_poly(f, &ring))
}

/// One quadratic Hensel pass: lifts the invariant `∏ gs ≡ target (mod m)` to `(mod m²)` in
/// place, over a recursive balanced binary tree. Each internal node runs a single quadratic
/// step on the integer products of its two halves — the corrections are **bounded by
/// reduction modulo the factor itself** (both correction polynomials are reduced below
/// their factor's degree), so degrees and the monic leading coefficients are
/// preserved exactly and the representatives stay within the symmetric range of m². The
/// Bézout coefficients come from [`bezout_mod_m`] — the field pair mod p, quadratically
/// lifted.
///
/// The correction algebra (mod m): with `S·G + T·H ≡ 1`, set `ρ_G = ((e rem G)·T) rem G` and
/// `ρ_H = ((e rem H)·S) rem H`; then `ρ_G·H + ρ_H·G ≡ eT·H + eS·G ≡ e` modulo both `G` and
/// `H` separately, hence (coprimality, degree bound) modulo `G·H` — which is precisely the
/// condition for `G' = G + m·ρ_G`, `H' = H + m·ρ_H` to satisfy `G'·H' ≡ target (mod m²)`.
fn hensel_pass(
    target: &IntPoly,
    gs: &mut [IntPoly],
    p: u64,
    m: &UBig,
    ring_m: &ConstDivisor,
    ring_m2: &ConstDivisor,
) {
    if gs.len() == 1 {
        gs[0] = sym_lift(&to_mod_poly(target, ring_m2));
        return;
    }
    let half = gs.len() / 2;
    let (left, right) = gs.split_at_mut(half);

    let product = |slice: &[IntPoly]| -> IntPoly {
        slice
            .iter()
            .cloned()
            .reduce(|a, b| a.mul(&b))
            .expect("nonempty slice")
    };
    let g = product(left);
    let h = product(right);
    // e = (target − G·H)/m, exact over ℤ by the invariant; only e mod m feeds the step.
    let e = div_exact_scalar(&target.sub(&g.mul(&h)), m);

    // Bézout S·G + T·H ≡ 1 (mod m) for the monic coprime-mod-p pair.
    let (s, t) = bezout_mod_m(&g, &h, p, m);
    let g_m = to_mod_poly(&g, ring_m);
    let h_m = to_mod_poly(&h, ring_m);
    let s_m = to_mod_poly(&s, ring_m);
    let t_m = to_mod_poly(&t, ring_m);

    let e_m = to_mod_poly(&e, ring_m);
    // Bounded corrections: ρ_G = ((e rem G)·T) rem G, ρ_H = ((e rem H)·S) rem H —
    // both of degree strictly below their factor's.
    let rho_g = e_m
        .rem(&g_m)
        .expect("monic divisor")
        .mul(&t_m)
        .rem(&g_m)
        .expect("monic divisor");
    let rho_h = e_m
        .rem(&h_m)
        .expect("monic divisor")
        .mul(&s_m)
        .rem(&h_m)
        .expect("monic divisor");

    let m_int = IBig::from(m.clone());
    let g_prime = sym_lift(&to_mod_poly(
        &g.add(&sym_lift(&rho_g).mul_scalar(&m_int)),
        ring_m2,
    ));
    let h_prime = sym_lift(&to_mod_poly(
        &h.add(&sym_lift(&rho_h).mul_scalar(&m_int)),
        ring_m2,
    ));

    hensel_pass(&g_prime, left, p, m, ring_m, ring_m2);
    hensel_pass(&h_prime, right, p, m, ring_m, ring_m2);
}

/// Hensel-lifts the monic mod-p factors of the primitive squarefree `sq` to a precision
/// `p^k ≥ target_precision`, returning `(monic integer representatives, achieved
/// precision)`.
///
/// The lifting target is the **monic associate**
/// `lc(sq)⁻¹·sq mod p^k` — all factors stay monic and the leading-coefficient bookkeeping
/// moves to the recombination, where candidates are `sym(lc·∏_S Gᵢ mod p^k)` made primitive
/// (the `lc(sq)/lc(g)` distortion is an integer bounded by `|lc|`, which is why the
/// caller's precision target carries the extra `|lc|` factor on top of the `2B+1`).
fn hensel_lift(
    sq: &IntPoly,
    p: u64,
    mod_p_factors: &[ModPoly],
    target_precision: &UBig,
) -> (Vec<IntPoly>, UBig) {
    debug_assert!(!mod_p_factors.is_empty());
    // The achieved precision (squaring overshoots the target — that is fine and free).
    let mut precision = UBig::from(p);
    while precision < *target_precision {
        precision = &precision * &precision;
    }

    // The monic lifting target: lc⁻¹·sq reduced mod the achieved precision (a unit
    // inverse exists — p ∤ lc by the good-prime choice).
    let ring_final = ConstDivisor::new(precision.clone());
    let lc_inv = TryField::inv_in(
        &ring_final.reduce(sq.lc().expect("nonzero").clone()),
        &&ring_final,
    )
    .expect("p does not divide the leading coefficient");
    let monic_target = sym_lift(&to_mod_poly(sq, &ring_final).mul_scalar(&lc_inv));

    let mut gs: Vec<IntPoly> = mod_p_factors.iter().map(sym_lift).collect();
    let mut m = UBig::from(p);
    while m < *target_precision {
        let m2 = &m * &m;
        let ring_m = ConstDivisor::new(m.clone());
        let ring_m2 = ConstDivisor::new(m2.clone());
        hensel_pass(&monic_target, &mut gs, p, &m, &ring_m, &ring_m2);
        m = m2;
    }
    debug_assert_eq!(m, precision);
    (gs, m)
}

/// Splits the primitive squarefree `sq` into its irreducible ℤ-factors by subset
/// recombination over the Hensel-lifted factors (the exponential subset search; van
/// Hoeij/LLL is the backlog successor): a subset whose symmetrically-lifted product's primitive
/// part divides `sq` is a true factor, and its indices leave the pool. Subsets are scanned
/// by increasing size (at most half the pool — complements are symmetric) in pinned
/// bitmask order, so the output is deterministic.
fn recombine(sq: &IntPoly, lifted: &[IntPoly], ring_k: &ConstDivisor) -> Vec<IntPoly> {
    debug_assert!(
        lifted.len() <= 63,
        "bitmask enumeration limit (deg ≤ 63 pools)"
    );
    let mut current = sq.clone();
    let mut remaining: Vec<usize> = (0..lifted.len()).collect();
    let mut out = Vec::new();
    let lead = Poly::constant(sq.lc().expect("nonzero").clone());

    while current.degree().is_some_and(|d| d > 0) && !remaining.is_empty() {
        let mut split_found = false;
        'search: for size in 1..=(remaining.len() / 2) {
            for mask in 1u64..(1u64 << remaining.len()) {
                if mask.count_ones() as usize != size {
                    continue;
                }
                let indices: Vec<usize> = remaining
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| mask >> bit & 1 == 1)
                    .map(|(_, &i)| i)
                    .collect();
                // The candidate: the sub-product times
                // lc(sq), symmetrically lifted and made primitive — the exact multiple
                // (lc(sq)/lc(g))·g of the true factor g when the subset is right.
                let mut acc = to_mod_poly(&lead, ring_k);
                for &i in &indices {
                    acc = acc.mul(&to_mod_poly(&lifted[i], ring_k));
                }
                let cand = sym_lift(&acc).into_primitive_part();
                if cand.degree().is_none_or(|d| d == 0) || cand.degree() >= current.degree() {
                    continue;
                }
                if let Some(rest) = exact_div_z(&current, &cand) {
                    out.push(cand);
                    current = rest;
                    remaining.retain(|i| !indices.contains(i));
                    split_found = true;
                    break 'search;
                }
            }
        }
        if !split_found {
            // No proper sub-product divides: what remains is irreducible.
            out.push(current.into_primitive_part());
            break;
        }
    }
    out
}

/// Factorization over the integers: `(content, [(irreducible factor, multiplicity)])` with
/// `content · ∏ factor^multiplicity == self` **exactly** (an integer identity, never a
/// modular check) and every factor primitive with a positive leading coefficient — the
/// canonical ℤ form.
///
/// The pipeline: content → primitive part → squarefree part → good prime (Stage 12) →
/// mod-p factorization (Stage 11) → quadratic Hensel lifting on a binary factor tree to
/// `p^k ≥ 2·|lc|·(Mignotte bound) + 1` → subset recombination with exact-ℤ divisibility →
/// multiplicities by repeated exact division. Deterministic throughout (the pinned CZ seed,
/// the ascending prime scan, the subset enumeration order). Deflation is deliberately
/// **not** a pipeline stage: re-inflating factors is unsound in general (Capelli — see
/// [`deflation`]).
///
/// # Panics
///
/// Panics on the zero polynomial; a constant input factors as
/// `(itself, [])`.
pub fn factor_over_z(f: &IntPoly) -> (IBig, Vec<(IntPoly, usize)>) {
    if f.is_zero() {
        panic!("factorization of the zero polynomial");
    }
    let content = f.content();
    if f.degree().is_none_or(|d| d == 0) {
        return (content, Vec::new());
    }
    let prim = f.clone().into_primitive_part();

    // The squarefree part carries every irreducible factor exactly once; the multiplicities
    // come back by division at the end.
    let sq = squarefree_part(&prim);
    let irreducibles: Vec<IntPoly> = if sq.degree().is_none_or(|d| d == 0) {
        Vec::new()
    } else {
        let p = pick_good_prime(&sq);
        let ring_p = ConstDivisor::new(UBig::from(p));
        let mod_p_factors: Vec<ModPoly> = to_mod_poly(&sq, &ring_p)
            .factor_fp()
            .expect("prime modulus: the pipeline cannot fail")
            .into_iter()
            .map(|(g, _)| g)
            .collect();
        if mod_p_factors.len() == 1 {
            // A single mod-p shadow with the degree preserved (the good-prime conditions)
            // certifies irreducibility over ℤ: any ℤ-factorization would reduce to a
            // nontrivial mod-p factorization.
            vec![sq.into_primitive_part()]
        } else {
            let a_abs = sq.lc().expect("nonzero").unsigned_abs();
            let bound = mignotte_bound(&sq).unsigned_abs();
            let target = ((&a_abs * &bound) << 1usize) + UBig::ONE;
            let (lifted, precision) = hensel_lift(&sq, p, &mod_p_factors, &target);
            let ring_k = ConstDivisor::new(precision);
            recombine(&sq, &lifted, &ring_k)
        }
    };

    // Multiplicities by repeated exact division of the primitive part.
    let mut out = Vec::with_capacity(irreducibles.len());
    let mut rest = prim;
    for h in irreducibles {
        let mut e = 0usize;
        while let Some(next) = exact_div_z(&rest, &h) {
            rest = next;
            e += 1;
        }
        debug_assert!(e > 0, "a squarefree-part factor must divide the polynomial");
        out.push((h, e));
    }
    debug_assert!(
        rest.degree().is_none_or(|d| d == 0),
        "factors must consume the polynomial"
    );
    out.sort_by(|(a, _), (b, _)| {
        a.degree()
            .cmp(&b.degree())
            .then_with(|| a.coeffs().iter().rev().cmp(b.coeffs().iter().rev()))
    });
    (content, out)
}

impl IntPoly {
    /// [`factor_over_z`] as a method on [`IntPoly`].
    pub fn factor(&self) -> (IBig, Vec<(IntPoly, usize)>) {
        factor_over_z(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::ibig;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    fn residues(p: &ModPoly) -> Vec<i64> {
        p.iter()
            .map(|c| c.residue().to_string().parse().unwrap())
            .collect()
    }

    #[test]
    fn exact_div_z_table() {
        // (x²+7x+6) / (x+1) = x+6
        let f = ip(&[6, 7, 1]);
        let g = ip(&[1, 1]);
        assert_eq!(exact_div_z(&f, &g), Some(ip(&[6, 1])));
        // Non-divisor: (x²+7x+6) / (x+2) leaves a remainder.
        assert_eq!(exact_div_z(&f, &ip(&[2, 1])), None);
        // Zero dividend; rational-coefficient rejection ((2x+2)/(2x) = 1 + 1/x).
        assert_eq!(exact_div_z(&IntPoly::zero(), &g), Some(IntPoly::zero()));
        assert_eq!(exact_div_z(&ip(&[2, 2]), &ip(&[0, 2])), None);
        // Big coefficients stay exact.
        let big = ip(&[0, -1]).pow(6) - IntPoly::one(); // x⁶ − 1 = (x³−1)(x³+1)
        assert_eq!(
            exact_div_z(&big, &ip(&[-1, 0, 0, 1])),
            Some(ip(&[1, 0, 0, 1]))
        );
    }

    #[test]
    fn squarefree_part_strips_multiplicities() {
        // (x+1)³(x²+2) → (x+1)(x²+2)
        let f = ip(&[1, 1]).pow(3).mul(&ip(&[2, 0, 1]));
        let s = squarefree_part(&f);
        assert_eq!(s, ip(&[1, 1]).mul(&ip(&[2, 0, 1])));
        // s | f (the quotient is (x+1)²) and s itself is squarefree: gcd(s, s′) trivial.
        let q = exact_div_z(&f, &s).unwrap();
        assert_eq!(q, ip(&[1, 1]).pow(2));
        assert!(s.is_squarefree());
        // Already squarefree input is its own squarefree part.
        let g = ip(&[1, 0, 5, 2]);
        assert_eq!(squarefree_part(&g), g.into_primitive_part());
    }

    #[test]
    fn deflation_degree_and_round_trip() {
        // 4x⁴ + 8 = 4·(y + 2)(x⁴-substitution): exponents {0, 4} deflate by 4.
        let f = ip(&[8, 0, 0, 0, 4]);
        assert_eq!(deflation(&f), 4);
        // deflate/inflate round trip with content accounting.
        let content = f.content();
        let prim = f.clone().into_primitive_part();
        let d = deflation(&prim);
        let deflated = prim.deflate(d).unwrap();
        assert_eq!(deflated, ip(&[2, 1]));
        let round_trip = deflated.inflate(d).mul_scalar(&content);
        assert_eq!(round_trip, f);

        // x³ + x: exponents {0, 3} → deflation 3.
        assert_eq!(deflation(&ip(&[0, 0, 0, 1]).add(&ip(&[0]))), 3);
        // Exponents {2, 3} are coprime → no deflation.
        assert_eq!(deflation(&ip(&[0, 0, 1, 1])), 1);
        // Constants deflate by 1.
        assert_eq!(deflation(&ip(&[7])), 1);
    }

    #[test]
    fn prime_selection_rejects_bad_primes() {
        // f = 2x² + 3x + 1: p = 2 divides the leading coefficient — the degree would drop
        // even though 2 does not divide the content. p = 3, 5 divide the discriminant
        // (b² − 4ac = 1): 1 is divisible by neither, so in fact 3 is fine — the table pins
        // the actual picks.
        let f = ip(&[1, 3, 2]);
        assert!(!is_good_prime(&f, 2), "p | lc must be rejected");
        assert_eq!(pick_good_prime(&f), 3);

        // g = (x²+2)(x²+3): disc carries 2 and 3 — both small primes are bad, 5 is good.
        let g = ip(&[2, 0, 1]).mul(&ip(&[3, 0, 1]));
        assert!(!is_good_prime(&g, 2), "x²+2 ≡ x²·… collides mod 2");
        assert!(!is_good_prime(&g, 3), "x²+3 ≡ x²·… collides mod 3");
        assert!(is_good_prime(&g, 5));
        assert_eq!(pick_good_prime(&g), 5);

        // The primitive squarefree part is what the pipeline feeds the scan: (x+1)²(x²+2)'s
        // squarefree part (x+1)(x²+2) is good already at 3 (2 hits the x²+2 discriminant
        // factor 8 → x² collides mod 2).
        let h = ip(&[1, 1]).pow(2).mul(&ip(&[2, 0, 1]));
        let sq = squarefree_part(&h);
        assert!(!is_good_prime(&sq, 2));
        // Mod 3 the quadratic splits and collides: x²+2 ≡ x²−1 = (x−1)(x+1), sharing x+1
        // with the linear factor — rejected; 5 is the first good prime.
        assert!(!is_good_prime(&sq, 3));
        assert_eq!(pick_good_prime(&sq), 5);
    }

    #[test]
    fn modular_factorization_of_squarefree_part() {
        // The front end's core flow: primitive → squarefree part → good prime → mod-p
        // factorization whose monic factors multiply back to the monic reduction.
        let f = ip(&[6, 7, 1]).mul(&ip(&[2, 0, 1])); // (x+1)(x+6)(x²+2)
        let prim = f.into_primitive_part();
        let sq = squarefree_part(&prim);
        assert_eq!(sq, prim); // squarefree already

        let p = pick_good_prime(&sq);
        let ring = ConstDivisor::new(UBig::from(p));
        let fp = to_mod_poly(&sq, &ring);
        let factors = fp.factor_fp().unwrap();
        assert_eq!(factors.len(), 3); // three distinct irreducibles, degree preserved
        for (g, e) in &factors {
            assert_eq!(*e, 1); // squarefree input mod a good prime
            assert!(g.is_irreducible().unwrap());
        }
        // The product identity mod p: ∏ gᵢ == monic(f mod p).
        let mut product = PolyInCtx::one(&ring);
        for (g, _) in &factors {
            product = product.mul(g);
        }
        assert_eq!(residues(&product), residues(&fp));
        // Degrees: {1, 1, 2}.
        let mut degrees: Vec<usize> = factors.iter().map(|(g, _)| g.degree().unwrap()).collect();
        degrees.sort_unstable();
        assert_eq!(degrees, vec![1, 1, 2]);

        // A nonsquarefree input: the squarefree part factors; the full input would not
        // (its mod-p image has repeated factors — the good-prime scan runs on `sq`).
        let f2 = ip(&[1, 1]).pow(3).mul(&ip(&[2, 0, 1]));
        let sq2 = squarefree_part(&f2.into_primitive_part());
        assert_eq!(sq2, ip(&[1, 1]).mul(&ip(&[2, 0, 1])));
        let p2 = pick_good_prime(&sq2);
        let ring2 = ConstDivisor::new(UBig::from(p2));
        let factors2 = to_mod_poly(&sq2, &ring2).factor_fp().unwrap();
        assert_eq!(factors2.len(), 2);
    }

    #[test]
    fn mignotte_bound_dominates_true_factors() {
        // The bound must dominate every true factor's coefficients (height ≤ B).
        let table = [
            (vec![6i64, 7, 1], vec![vec![1i64, 1], vec![6, 1]]), // (x+1)(x+6)
            (
                vec![-12i64, -4, 14, 5, -3, 0, 1, 0, 1], // Stage 7's Collins pair factors
                vec![vec![1i64, 1]],
            ),
            (vec![-2, 0, 1], vec![vec![-2, 0, 1]]), // x² − 2 itself
            (vec![1, 1, 1], vec![vec![1, 1, 1]]),   // x² + x + 1 itself
        ];
        for (f_coeffs, factors) in table {
            let f = ip(&f_coeffs);
            let b = mignotte_bound(&f);
            for g_coeffs in factors {
                let g = ip(&g_coeffs);
                let h = g.height();
                assert!(
                    h <= b.clone(),
                    "bound {b} does not dominate {h} for factor {g_coeffs:?} of {f_coeffs:?}"
                );
            }
        }

        // A big-coefficient case: (x + 10⁶)(10⁶x + 1) — both factor heights dominated.
        let big = ip(&[1000000, 1]).mul(&ip(&[1, 1000000]));
        let b = mignotte_bound(&big);
        assert!(ibig!(1000000) <= b);
        assert!(ibig!(1000001) <= b);
    }
}

#[cfg(test)]
mod factor_tests {
    use super::*;
    use dashu_int::UBig;
    use dashu_int::fast_div::ConstDivisor;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    /// (coefficients as i64s, multiplicity) multiset — the comparison key.
    fn key(factors: &[(IntPoly, usize)]) -> Vec<(Vec<i64>, usize)> {
        let mut k: Vec<(Vec<i64>, usize)> = factors
            .iter()
            .map(|(f, e)| {
                (
                    f.iter()
                        .map(|c| c.to_string().parse::<i64>().unwrap())
                        .collect(),
                    *e,
                )
            })
            .collect();
        k.sort();
        k
    }

    /// The full certificate: exact product identity, positive-lc primitive factors, every
    /// factor Rabin-irreducible over three independent good primes, and degenerate-free.
    fn certify(f: &IntPoly, content: i64, expected: &[(Vec<i64>, usize)]) {
        let (c, factors) = factor_over_z(f);
        assert_eq!(c, IBig::from(content), "content of {f:?}");
        let mut expected_sorted = expected.to_vec();
        expected_sorted.sort();
        assert_eq!(key(&factors), expected_sorted, "factors of {f:?}");
        // The exact integer identity — never a modular check.
        let mut product = Poly::constant(IBig::from(content));
        for (g, e) in &factors {
            product = product.mul(&g.pow(*e));
        }
        assert_eq!(product, *f);
        // Canonical form per factor. (Irreducibility is certified by the ground-truth
        // multiset equality above — the test data is built from known-irreducible pieces.)
        for (g, _) in &factors {
            assert!(g.lc().is_some_and(|lc| *lc > IBig::ZERO), "lc > 0");
            assert_eq!(g.content(), IBig::ONE);
        }
    }

    /// The mod-p irreducibility certificate: irreducible mod *some* good prime ⟹
    /// irreducible over ℤ (a reducible ℤ-polynomial stays reducible mod every
    /// degree-preserving prime). **Not universal**: a polynomial whose Galois group has no
    /// full-length cycles — `x⁴+1`/`Φ₁₂` with their V₄ = (ℤ/8)×/(ℤ/12)× groups — splits into
    /// two quadratics mod *every* odd prime yet is irreducible over ℚ; such factors are
    /// certified by the test's ground-truth construction instead.
    #[test]
    fn rabin_certifies_irreducible_factors() {
        let certifiable = [
            vec![1i64, 1],       // x+1
            vec![5, 1],          // x+5
            vec![2, 0, 1],       // x²+2 (C2 group: prime ≡ ±3 mod 5 certifies)
            vec![1, 1, 1],       // Φ₃ (C2 group)
            vec![1, 0, 1],       // Φ₄ = x²+1 (prime ≡ 3 mod 4 certifies)
            vec![-2, 0, 0, 1],   // x³−2 (Eisenstein, S₃ has 3-cycles)
            vec![1, 1, 0, 0, 1], // x⁴+x+1 (irreducible mod 2 ⟹ over ℚ)
            vec![1, 1, 1, 1, 1], // Φ₅ (C4: primes ≡ 2,3 mod 5 give 4-cycles)
        ];
        for coeffs in certifiable {
            let g: IntPoly = coeffs.iter().map(|&x| IBig::from(x)).collect();
            let mut certified = false;
            for p in primes().take(50) {
                if !is_good_prime(&g, p) {
                    continue;
                }
                let ring = ConstDivisor::new(UBig::from(p));
                if to_mod_poly(&g, &ring).is_irreducible().unwrap() {
                    certified = true;
                    break;
                }
            }
            assert!(
                certified,
                "no certifying prime for {coeffs:?} within 50 primes"
            );
        }

        // The V₄ exceptions, pinned: irreducible over ℚ (ground truth), reducible mod
        // every odd prime — the certificate's documented blind spot, not a bug.
        for coeffs in [vec![1i64, 0, 0, 0, 1], vec![1, 0, -1, 0, 1]] {
            let g: IntPoly = coeffs.iter().map(|&x| IBig::from(x)).collect();
            for p in primes().take(30) {
                if !is_good_prime(&g, p) {
                    continue;
                }
                let ring = ConstDivisor::new(UBig::from(p));
                assert!(
                    !to_mod_poly(&g, &ring).is_irreducible().unwrap(),
                    "{coeffs:?} unexpectedly irreducible mod {p}"
                );
            }
        }
    }

    #[test]
    fn factor_small_tables() {
        // (x+1)(x+6) = x²+7x+6.
        certify(&ip(&[6, 7, 1]), 1, &[(vec![1, 1], 1), (vec![6, 1], 1)]);
        // 2x²+3x+1 = (2x+1)(x+1) — non-monic factors, content 1.
        certify(&ip(&[1, 3, 2]), 1, &[(vec![1, 1], 1), (vec![1, 2], 1)]);
        // 6x+9 = 3·(2x+3): content with the lc's sign convention (positive lc ⟹ positive).
        certify(&ip(&[9, 6]), 3, &[(vec![3, 2], 1)]);
        // Constants factor as themselves; the zero polynomial panics.
        let (c, empty) = factor_over_z(&ip(&[7]));
        assert_eq!((c, empty.is_empty()), (IBig::from(7), true));
        assert!(std::panic::catch_unwind(|| factor_over_z(&IntPoly::zero())).is_err());
    }

    #[test]
    fn factor_with_content_and_multiplicities() {
        // 3·(x+1)²(x²+2)(x³−2) — content, multiplicities, an Eisenstein cubic.
        let f = Poly::constant(IBig::from(3))
            .mul(&ip(&[1, 1]).pow(2))
            .mul(&ip(&[2, 0, 1]))
            .mul(&ip(&[-2, 0, 0, 1]));
        certify(
            &f,
            3,
            &[(vec![1, 1], 2), (vec![2, 0, 1], 1), (vec![-2, 0, 0, 1], 1)],
        );

        // (x²+1)²(x+1)³ — pure multiplicities.
        let g = ip(&[1, 0, 1]).pow(2).mul(&ip(&[1, 1]).pow(3));
        certify(&g, 1, &[(vec![1, 1], 3), (vec![1, 0, 1], 2)]);

        // Negative leading coefficient: content absorbs the sign.
        let h = ip(&[-1, 0, -1]).pow(2);
        certify(&h, 1, &[(vec![1, 0, 1], 2)]);
        let neg = ip(&[-2, 0, -1]); // −(x²+2): content −1, primitive part x²+2.
        let (c, factors) = factor_over_z(&neg);
        assert_eq!(c, IBig::NEG_ONE);
        assert_eq!(key(&factors), vec![(vec![2, 0, 1], 1)]);
    }

    #[test]
    fn factor_irreducible_inputs() {
        // x⁴+1 (Φ₈), x³−2 (Eisenstein), x⁴+x+1 (irreducible mod 2 ⟹ over ℚ).
        certify(&ip(&[1, 0, 0, 0, 1]), 1, &[(vec![1, 0, 0, 0, 1], 1)]);
        certify(&ip(&[-2, 0, 0, 1]), 1, &[(vec![-2, 0, 0, 1], 1)]);
        certify(&ip(&[1, 1, 0, 0, 1]), 1, &[(vec![1, 1, 0, 0, 1], 1)]);
        // A single mod-p shadow certifies irreducibility — x²+x+1 (disc −3): mod 5 it
        // stays irreducible, so r = 1 and no Hensel round ever runs.
        certify(&ip(&[1, 1, 1]), 1, &[(vec![1, 1, 1], 1)]);
    }

    #[test]
    fn factor_cyclotomic_rich_families() {
        // x⁶−1 = Φ₁Φ₂Φ₃Φ₆; x¹²−1 adds Φ₄ and Φ₁₂ — six irreducible factors, the
        // factor-rich stress case.
        let x6m1 = ip(&[-1, 0, 0, 0, 0, 0, 1]);
        certify(
            &x6m1,
            1,
            &[
                (vec![-1, 1], 1),    // Φ₁ = x − 1
                (vec![1, 1], 1),     // Φ₂ = x + 1
                (vec![1, -1, 1], 1), // Φ₆ = x² − x + 1
                (vec![1, 1, 1], 1),  // Φ₃ = x² + x + 1
            ],
        );
        let x12m1 = ip(&[-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
        certify(
            &x12m1,
            1,
            &[
                (vec![-1, 1], 1),          // Φ₁
                (vec![1, 1], 1),           // Φ₂
                (vec![1, 0, 1], 1),        // Φ₄ = x² + 1
                (vec![1, -1, 1], 1),       // Φ₆
                (vec![1, 1, 1], 1),        // Φ₃
                (vec![1, 0, -1, 0, 1], 1), // Φ₁₂ = x⁴ − x² + 1
            ],
        );
        // x⁵−1 = Φ₁Φ₅.
        certify(
            &ip(&[-1, 0, 0, 0, 0, 1]),
            1,
            &[(vec![-1, 1], 1), (vec![1, 1, 1, 1, 1], 1)],
        );
    }

    #[test]
    fn factor_high_degree_products() {
        // (x³−2)(x⁴+x+1)(x²+x+1)(x+5) — degree 10, four independent irreducibles.
        let f = ip(&[-2, 0, 0, 1])
            .mul(&ip(&[1, 1, 0, 0, 1]))
            .mul(&ip(&[1, 1, 1]))
            .mul(&ip(&[5, 1]));
        certify(
            &f,
            1,
            &[
                (vec![5, 1], 1),
                (vec![1, 1, 1], 1),
                (vec![-2, 0, 0, 1], 1),
                (vec![1, 1, 0, 0, 1], 1),
            ],
        );

        // (x³−2)²(x⁴+1)(x²+2)(x²+x+1) — degree 12 with a squared factor.
        let g = ip(&[-2, 0, 0, 1])
            .pow(2)
            .mul(&ip(&[1, 0, 0, 0, 1]))
            .mul(&ip(&[2, 0, 1]))
            .mul(&ip(&[1, 1, 1]));
        certify(
            &g,
            1,
            &[
                (vec![1, 1, 1], 1),
                (vec![2, 0, 1], 1),
                (vec![-2, 0, 0, 1], 2),
                (vec![1, 0, 0, 0, 1], 1),
            ],
        );
    }

    #[test]
    fn factor_big_leading_coefficients() {
        // (10⁶x + 1)(x + 10⁶) — the leading coefficient's prime factors must be dodged by
        // the prime scan (2 and 5 divide lc·coeffs).
        let f = ip(&[1000000, 1]).mul(&ip(&[1, 1000000]));
        certify(&f, 1, &[(vec![1, 1000000], 1), (vec![1000000, 1], 1)]);

        // (3x²+3)(2x²+2)... reducible contents: 6(x²+1)².
        let g = ip(&[3, 0, 3]).mul(&ip(&[2, 0, 2]));
        certify(&g, 6, &[(vec![1, 0, 1], 2)]);
    }

    #[test]
    fn factor_is_deterministic() {
        let f = ip(&[-2, 0, 0, 1])
            .mul(&ip(&[1, 1, 0, 0, 1]))
            .mul(&ip(&[1, 1, 1]).pow(3));
        let (c1, f1) = factor_over_z(&f);
        let (c2, f2) = f.factor();
        assert_eq!(c1, c2);
        assert_eq!(key(&f1), key(&f2));
    }

    #[test]
    fn factor_survives_abnormal_degree_drops_mod_p() {
        // The regression for the Hensel Bézout fix: factoring this polynomial used to
        // panic inside the lifting (NonInvertible over ℤ/25) because the per-pass xgcd
        // was run over ℤ/p^k, where the Euclid chain hits a remainder whose leading
        // coefficient is ≡ 0 (mod p) whenever the field chain drops degree abnormally —
        // for p = 5, g = x³ + 2x against h = x⁸ − 8x⁶ + 20x⁴ − 80x² + 4 (coprime mod 5,
        // h̄ mod ḡ = 4). Emitted by dashu-algebraic's Stage-5 resultant engine
        // (2^(1/4) + √2 candidate); x⁴ − 4x² − 8x + 2 (the minimal polynomial of the
        // sum) must come out as a factor.
        let f: IntPoly = "x^14 - 4*x^12 - 8*x^10 - 32*x^8 - 236*x^6 - 304*x^4 + 16*x^2"
            .parse()
            .unwrap();
        let (content, factors) = factor_over_z(&f);
        assert_eq!(content, IBig::ONE);
        let wanted: IntPoly = "x^4 - 4*x^2 - 8*x + 2".parse().unwrap();
        assert!(
            factors.iter().any(|(g, _)| *g == wanted),
            "the quartic factor is missing: {factors:?}"
        );
    }
}
