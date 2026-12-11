//! The binary quadratic forms battery — the pinned PARI tables, the independent second
//! paths, and the group laws behind the forms module.
//!
//! Fixture provenance: `tests/data/forms_fixtures.gp` (PARI/GP 2.15), regenerated
//! deliberately. Every fixture line was cross-validated in-script: `qfbclassno`
//! (PARI's engine) against a definitional enumeration of the reduced forms, and the
//! composition tables against `qfbcompraw` + `qfbred` on that enumeration's own forms.
//! The class-number tables pin **every** discriminant `|d| ≤ 1000` and **every**
//! fundamental discriminant `|d| < 10⁴` (3043 of them — the issue's own corpus).

use std::collections::{BTreeSet, HashMap};

use dashu_base::{Gcd, Sign};
use dashu_int::IBig;
use dashu_quadratic::bases::{Eisenstein, Gaussian, QuadraticBase, SqrtNeg2, Tau7, Tau11};
use dashu_quadratic::{QuadraticForm, reduced_forms};

const CLASS_NUMBERS: &str = include_str!("data/class_numbers.txt");
const COMPOSITION_TABLES: &str = include_str!("data/composition_tables.txt");

/// The deterministic seeded stream (the crates' shared discipline, no `rand`).
struct Seeded(u64);

impl Seeded {
    fn new(seed: u64) -> Seeded {
        Seeded(seed | 1)
    }

    fn next(&mut self, bound: i64) -> i64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as i64) % bound
    }
}

fn parts(f: &QuadraticForm) -> (i64, i64, i64) {
    let (a, b, c) = f.to_parts();
    (
        i64::try_from(a).expect("test coefficient fits i64"),
        i64::try_from(b).expect("test coefficient fits i64"),
        i64::try_from(c).expect("test coefficient fits i64"),
    )
}

/// The negative discriminants `|d| ≤ limit`, ascending by magnitude: `d ≡ 0, 1 (mod 4)`
/// means `|d| ≡ 0, 3 (mod 4)`.
fn discriminants_up_to(limit: i64) -> impl Iterator<Item = i64> {
    (1..=limit).filter(|m| m % 4 == 0 || m % 4 == 3).map(|m| -m)
}

fn isqrt_u64(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut g = (n as f64).sqrt() as u64;
    while g > 0 && g * g > n {
        g -= 1;
    }
    while (g + 1).checked_mul(g + 1).is_some_and(|s| s <= n) {
        g += 1;
    }
    g
}

fn gcd3(a: u64, b: u64, c: u64) -> u64 {
    Gcd::gcd(Gcd::gcd(a, b), c)
}

fn is_squarefree_small(n: u64) -> bool {
    let mut m = n;
    let mut p = 2u64;
    while p * p <= m {
        if m % p == 0 {
            m /= p;
            if m % p == 0 {
                return false;
            }
        }
        p += 1;
    }
    true
}

/// Fundamental discriminant: `d ≡ 1 (mod 4)` squarefree (i.e. `|d| ≡ 3 (mod 4)`), or
/// `d = 4m'` with `m' ≡ 2, 3 (mod 4)` squarefree — on `|d| = 4m` that reads
/// `m ≡ 1, 2 (mod 4)` squarefree (−4 = 4·(−1) being the m ≡ 1 case).
fn is_fundamental_small(d: i64) -> bool {
    let n = d.unsigned_abs();
    match n % 4 {
        3 => is_squarefree_small(n),
        0 => {
            let m = n / 4;
            (m % 4 == 1 || m % 4 == 2) && is_squarefree_small(m)
        }
        _ => false,
    }
}

struct ClassNumbers {
    all_small: Vec<(i64, u64)>,
    fundamental: Vec<(i64, u64)>,
}

fn class_numbers() -> ClassNumbers {
    let mut all_small = Vec::new();
    let mut fundamental = Vec::new();
    let mut in_fundamental = false;
    for line in CLASS_NUMBERS.lines() {
        if line.starts_with('#') {
            if line.contains("fundamental |d|") {
                in_fundamental = true;
            }
            continue;
        }
        let (d, h) = line.split_once(':').expect("a `d:h` line");
        let entry = (
            d.parse::<i64>().expect("d fits i64"),
            h.parse::<u64>().expect("h fits u64"),
        );
        if in_fundamental {
            fundamental.push(entry);
        } else {
            all_small.push(entry);
        }
    }
    ClassNumbers {
        all_small,
        fundamental,
    }
}

/// Every class number in the pinned tables — 500 discriminants `|d| ≤ 1000` plus the
/// 3043 fundamental ones `|d| < 10⁴` — matches `reduced_forms(d).len()`.
#[test]
fn class_numbers_match_the_pinned_pari_tables() {
    let tables = class_numbers();
    assert_eq!(tables.all_small.len(), 500);
    assert_eq!(tables.fundamental.len(), 3043);
    for (d, h) in &tables.all_small {
        assert_eq!(reduced_forms(IBig::from(*d)).len() as u64, *h, "d = {d}");
    }
    for (d, h) in &tables.fundamental {
        assert_eq!(reduced_forms(IBig::from(*d)).len() as u64, *h, "d = {d}");
        assert!(is_fundamental_small(*d), "{d} should be fundamental");
    }
    // The nine Heegner discriminants are exactly the fundamental h = 1 entries.
    let heegner = [-3i64, -4, -7, -8, -11, -19, -43, -67, -163];
    for (d, h) in &tables.fundamental {
        assert_eq!(heegner.contains(d), *h == 1, "d = {d}: h = {h}");
    }
}

/// The five norm-Euclidean rings are the class-number-1 corner: their `BETA_MINPOLY`
/// discriminants −4, −3, −8, −7, −11 each carry exactly the principal form.
#[test]
fn the_five_rings_are_class_number_one() {
    for (t, m) in [
        <Gaussian as QuadraticBase>::BETA_MINPOLY,
        <Eisenstein as QuadraticBase>::BETA_MINPOLY,
        <SqrtNeg2 as QuadraticBase>::BETA_MINPOLY,
        <Tau7 as QuadraticBase>::BETA_MINPOLY,
        <Tau11 as QuadraticBase>::BETA_MINPOLY,
    ] {
        let d = t * t + 4 * m;
        let forms = reduced_forms(IBig::from(d));
        assert_eq!(forms.len(), 1, "d = {d}");
        assert_eq!(forms[0], QuadraticForm::principal(IBig::from(d)), "d = {d}");
    }
}

/// The pinned form lists (PARI's definitional enumeration): content, order, and the
/// boundary cases — the `|b| = a` twin, the odd/even principal forms.
#[test]
fn form_lists_match_the_pinned_samples() {
    let list = |d: i64| -> Vec<(i64, i64, i64)> {
        reduced_forms(IBig::from(d)).iter().map(parts).collect()
    };
    assert_eq!(list(-4), [(1, 0, 1)]);
    assert_eq!(list(-20), [(1, 0, 5), (2, 2, 3)]);
    assert_eq!(list(-23), [(1, 1, 6), (2, -1, 3), (2, 1, 3)]);
    assert_eq!(
        list(-47),
        [(1, 1, 12), (2, -1, 6), (2, 1, 6), (3, -1, 4), (3, 1, 4)]
    );
    assert_eq!(list(-84), [(1, 0, 21), (2, 2, 11), (3, 0, 7), (5, 4, 5)]);
    assert_eq!(
        list(-1003),
        [(1, 1, 251), (11, -3, 23), (11, 3, 23), (17, 17, 19)]
    );
    // Reduction of an unreduced primitive triple lands in the pinned list.
    let f = QuadraticForm::new(13, 9, 2);
    assert_eq!(parts(&f), (2, -1, 3));
    assert!(list(-23).contains(&parts(&f)));
}

/// The composition fixture: full ordered-pair tables against `qfbcompraw`+`qfbred` for
/// D = −23, −47, −136, −1000 — and the table's form set is exactly the class.
#[test]
fn composition_matches_the_pinned_pari_tables() {
    let mut cache: HashMap<i64, Vec<QuadraticForm>> = HashMap::new();
    let mut table_forms: HashMap<i64, BTreeSet<(i64, i64, i64)>> = HashMap::new();
    for line in COMPOSITION_TABLES.lines().filter(|l| !l.starts_with('#')) {
        let (lhs, rhs) = line.split_once('=').expect("a `...=a,b,c` line");
        let (dh, rest) = lhs.split_once('|').expect("a `D|f1|f2` line");
        let (f1s, f2s) = rest.split_once('|').expect("two forms");
        let d: i64 = dh.parse().expect("d fits i64");
        let parse_form = |s: &str| -> (i64, i64, i64) {
            let mut it = s.split(',');
            (
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
                it.next().unwrap().parse().unwrap(),
            )
        };
        let (p1, p2) = (parse_form(f1s), parse_form(f2s));
        let expected = parse_form(rhs);
        let forms = cache
            .entry(d)
            .or_insert_with(|| reduced_forms(IBig::from(d)));
        let lookup = |forms: &[QuadraticForm], p: &(i64, i64, i64)| -> QuadraticForm {
            forms
                .iter()
                .find(|f| parts(f) == *p)
                .unwrap_or_else(|| panic!("{p:?} is not a reduced form of d = {d}"))
                .clone()
        };
        let composed = lookup(forms, &p1).compose(&lookup(forms, &p2));
        assert_eq!(parts(&composed), expected, "d = {d}: {p1:?} ∘ {p2:?}");
        let seen = table_forms.entry(d).or_default();
        seen.insert(p1);
        seen.insert(p2);
        seen.insert(expected);
    }
    // The full ordered-pair tables saw every class of each discriminant.
    for (d, seen) in &table_forms {
        let all: BTreeSet<(i64, i64, i64)> =
            reduced_forms(IBig::from(*d)).iter().map(parts).collect();
        assert_eq!(seen, &all, "d = {d}");
    }
    // The cyclic laws PARI reports on D = −23 (C₃) and D = −47 (C₅), pinned from the
    // same tables: (2, 1, 3) generates −23, (2, 1, 6) generates −47.
    let forms23 = reduced_forms(IBig::from(-23));
    let g = &forms23[2];
    assert_eq!(g.compose(g), forms23[1]);
    assert_eq!(g.powi(3), QuadraticForm::principal(-23));
    let forms47 = reduced_forms(IBig::from(-47));
    let h = &forms47[2];
    assert_eq!(h.powi(2), forms47[3]);
    assert_eq!(h.powi(5), QuadraticForm::principal(-47));
}

/// The independent enumeration path — walk `(a, c)` pairs and test `4ac − |d|` for a
/// square — agrees with the main `(a, b)` scan on every pinned discriminant.
#[test]
fn the_second_enumeration_path_agrees() {
    let tables = class_numbers();
    for (d, _) in tables.all_small.iter().chain(&tables.fundamental) {
        let via_ab: BTreeSet<(i64, i64, i64)> =
            reduced_forms(IBig::from(*d)).iter().map(parts).collect();
        let via_ac = reduced_forms_via_pairs(*d);
        assert_eq!(via_ab, via_ac, "d = {d}");
    }
}

/// Walks `(a, c)` pairs with `4ac − |d|` a perfect square — the definitional dual of the
/// `(a, b)` scan (every reduced form has `4ac − |d| = b²`, `−a < b ≤ a`).
fn reduced_forms_via_pairs(d: i64) -> BTreeSet<(i64, i64, i64)> {
    let n = d.unsigned_abs();
    let mut out = BTreeSet::new();
    let amax = isqrt_u64(n / 3);
    for a in 1..=amax {
        let cmin = a.max(n.div_ceil(4 * a));
        let cmax = (a * a + n) / (4 * a);
        for c in cmin..=cmax {
            let t = 4 * a * c - n;
            let root = isqrt_u64(t);
            if root * root != t {
                continue;
            }
            for b in [root as i64, -(root as i64)] {
                let ai = a as i64;
                if -ai < b && b <= ai && !(c == a && b < 0) && gcd3(a, b.unsigned_abs(), c) == 1 {
                    out.insert((ai, b, c as i64));
                }
            }
        }
    }
    out
}

/// Reduction is what `SL₂(ℤ)` says it is: any product of the generators applied to a
/// reduced form lands back on the same representative through `new`.
#[test]
fn reduction_survives_sl2_perturbations() {
    let mut rng = Seeded::new(0x5CA2);
    for d in discriminants_up_to(500) {
        for f in reduced_forms(IBig::from(d)) {
            for _ in 0..12 {
                let m = seeded_sl2(&mut rng);
                let (a2, b2, c2) = transform(&f, m);
                let reduced = QuadraticForm::new(IBig::from(a2), IBig::from(b2), IBig::from(c2));
                assert_eq!(reduced, f, "d = {d}, matrix {m:?}");
            }
        }
    }
}

/// A seeded product of the `SL₂(ℤ)` generators (bounded depth), as `(α, β, γ, δ)`.
fn seeded_sl2(rng: &mut Seeded) -> (i64, i64, i64, i64) {
    let mut m = (1i64, 0i64, 0i64, 1i64);
    for _ in 0..(1 + rng.next(6) as usize) {
        m = if rng.next(2) == 0 {
            // T = [[1, 1], [0, 1]]: M·T
            (m.0, m.0 + m.1, m.2, m.2 + m.3)
        } else {
            // S = [[0, 1], [−1, 0]]: M·S
            (-m.1, m.0, -m.3, m.2)
        };
    }
    m
}

/// Applies the substitution `x = αx' + βy', y = γx' + δy'` to `a·x² + b·xy + c·y²`.
fn transform(f: &QuadraticForm, m: (i64, i64, i64, i64)) -> (i64, i64, i64) {
    let (al, be, ga, de) = m;
    let (a, b, c) = parts(f);
    (
        a * al * al + b * al * ga + c * ga * ga,
        2 * a * al * be + b * (al * de + be * ga) + 2 * c * ga * de,
        a * be * be + b * be * de + c * de * de,
    )
}

/// The group laws over **every** discriminant `|d| ≤ 500`: identity, inverses, powers
/// (with `f^h = 1`), commutativity, associativity, and the ambiguous-form criterion
/// (self-inverse ⟺ `b = 0`, `|b| = a` or `a = c`).
#[test]
fn the_class_group_laws_hold_over_every_discriminant_to_500() {
    for d in discriminants_up_to(500) {
        let dib = IBig::from(d);
        let forms = reduced_forms(dib.clone());
        let h = forms.len();
        let principal = QuadraticForm::principal(dib);
        for f in &forms {
            assert_eq!(f.compose(&principal), *f, "identity, d = {d}");
            assert_eq!(f.inverse().compose(f), principal, "inverse, d = {d}");
            assert_eq!(f.powi(h), principal, "f^h = 1, d = {d}");
            // powi against iterated composition on the first few powers.
            let mut acc = principal.clone();
            for k in 1..=h.min(5) {
                acc = acc.compose(f);
                assert_eq!(f.powi(k), acc, "d = {d}, k = {k}");
            }
            // The ambiguous criterion.
            let (a, b, c) = parts(f);
            assert_eq!(
                f.powi(2) == principal,
                b == 0 || b.abs() == a || a == c,
                "ambiguous criterion, d = {d}, f = ({a}, {b}, {c})"
            );
        }
        // Commutativity over the whole table.
        for (i, f) in forms.iter().enumerate() {
            for g in &forms[i..] {
                assert_eq!(f.compose(g), g.compose(f), "commutativity, d = {d}");
            }
        }
        // Associativity over all triples.
        for f in &forms {
            for g in &forms {
                for k in &forms {
                    assert_eq!(
                        f.compose(g).compose(k),
                        f.compose(&g.compose(k)),
                        "associativity, d = {d}"
                    );
                }
            }
        }
    }
}

/// Composition's second opinion: the Hermite-style ideal product `I₁·I₂` reduced back to
/// a form must agree with Dirichlet's formula — exhaustively below `|d| ≤ 200`, then on
/// seeded pairs up to 500.
#[test]
fn composition_agrees_with_the_ideal_product() {
    for d in discriminants_up_to(200) {
        let forms = reduced_forms(IBig::from(d));
        for (i, f) in forms.iter().enumerate() {
            for g in &forms[i..] {
                assert_eq!(
                    parts(&compose_via_ideal(f, g)),
                    parts(&f.compose(g)),
                    "ideal product, d = {d}, {f:?} ∘ {g:?}"
                );
            }
        }
    }
    let mut rng = Seeded::new(0xF0F0);
    for d in discriminants_up_to(500).skip_while(|&d| d > -200) {
        let forms = reduced_forms(IBig::from(d));
        for _ in 0..8 {
            let f = &forms[rng.next(forms.len() as i64) as usize];
            let g = &forms[rng.next(forms.len() as i64) as usize];
            assert_eq!(
                parts(&compose_via_ideal(f, g)),
                parts(&f.compose(g)),
                "ideal product, d = {d}"
            );
        }
    }
}

/// The ideal product: `I_k = ⟨a_k, (b_k + √d)/2⟩` as lattices over `(1, ω)` with
/// `ω = (d + √d)/2` and `ω² = d·ω + d(1 − d)/4`. The four pairwise products span
/// `I₁·I₂`; a Bézout chain over their second coordinates `{0, a₁, a₂, s}` hands over a
/// generator of second coordinate `n = gcd(a₁, a₂, s)`; scaling by `1/n` gives the
/// primitive ideal of norm `a₁a₂/n²`, whose HNF `[A, K | 0, 1]` is the composed form
/// `(A, 2K + d, c)` before reduction.
fn compose_via_ideal(f1: &QuadraticForm, f2: &QuadraticForm) -> QuadraticForm {
    use dashu_base::{DivExact, ExtendedGcd};
    let d = f1.discriminant().clone();
    let (a1, b1, _) = f1.to_parts();
    let (a2, b2, _) = f2.to_parts();
    let k1 = DivExact::div_exact(b1 - &d, IBig::from(2u8), &()).expect("b₁ − d is even");
    let k2 = DivExact::div_exact(b2 - &d, IBig::from(2u8), &()).expect("b₂ − d is even");
    let dd = DivExact::div_exact(&d * (IBig::ONE - &d), IBig::from(4u8), &())
        .expect("d(1 − d) is a multiple of 4 on a discriminant");
    let v2x = a1 * &k2;
    let v3x = a2 * &k1;
    let v4x = &k1 * &k2 + &dd;
    let s = DivExact::div_exact(b1 + b2, IBig::from(2u8), &())
        .expect("same-discriminant forms share the parity of b");
    let (g, cu, cv) = ExtendedGcd::gcd_ext(a1, a2);
    let g = IBig::from(g);
    let (n, ce, cf) = ExtendedGcd::gcd_ext(&g, &s);
    let n = IBig::from(n);
    let w1x = &cu * &v2x + &cv * &v3x;
    let x_star = &ce * &w1x + &cf * &v4x;
    let a3 = DivExact::div_exact(a1 * a2, &n * &n, &()).expect("n² divides a₁·a₂");
    let x = DivExact::div_exact(x_star, n.clone(), &())
        .expect("the primitive ideal's generator is integral");
    // Floor-reduce the first coordinate into [0, A).
    let k = {
        let r = &x % &a3;
        if r.sign() == Sign::Negative {
            r + &a3
        } else {
            r
        }
    };
    let b3 = IBig::from(2u8) * k + d;
    let c3 = DivExact::div_exact(&b3 * &b3 - f1.discriminant(), &a3 << 2usize, &())
        .expect("the ideal product carries the discriminant");
    QuadraticForm::new(a3, b3, c3)
}
