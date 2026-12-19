//! The quadratic world in one tour: real quadratic surds with their exact order,
//! periodic continued fractions (Lagrange's signature), Pell's equation, and the
//! complete family of norm-Euclidean imaginary integer rings.
//!
//! Run with: `cargo run -p dashu-quadratic --example quadratic_world`

use dashu_int::fast_div::ConstDivisor;
use dashu_int::{IBig, UBig};
use dashu_ntheory::is_probable_prime;
use dashu_quadratic::{
    ComplexQuadraticSurd, EisensteinInt, GaussianInt, QuadraticForm, QuadraticSurd, SqrtNeg2Int,
    Tau7Int, cornacchia, pell_fundamental, pell_negative, reduced_forms,
};
use dashu_ratio::RBig;

fn main() {
    // -----------------------------------------------------------------------
    // 1. Quadratic surds: canonical form (p + q√d)/r, field-typed arithmetic.
    // -----------------------------------------------------------------------
    // The golden ratio, stated directly: (1 + √5)/2.
    let phi = QuadraticSurd::new(1, 1, 5, 2);
    println!("φ = {phi}");
    // Canonical normalization happens on construction: a messy quadruple
    // collapses to the same canonical object.
    assert_eq!(QuadraticSurd::new(2, 2, 5, 4), phi); // (2+2√5)/4 = φ as well
    // Different fields don't mix arithmetically (the "one value, one field"
    // rule) — but the order is still total, by exact bracket refinement.
    assert!(QuadraticSurd::sqrt_part(2) < QuadraticSurd::sqrt_part(3));
    assert!(QuadraticSurd::sqrt_part(5) > phi);

    // Arithmetic, conjugate, norm, trace — all exact.
    let a = QuadraticSurd::new(3, 2, 5, 1); // 3 + 2√5 ≈ 7.47
    let prod = &a * &phi;
    println!(
        "(3+2√5)·φ = {prod}, trace = {}, norm = {}",
        prod.trace(),
        prod.norm()
    );
    assert_eq!(&a * &a.conjugate(), QuadraticSurd::from(a.norm()));

    // Exact comparisons against rationals, exact floor.
    assert_eq!(a.cmp_rational(&RBig::from(7)), std::cmp::Ordering::Greater);
    assert_eq!(QuadraticSurd::sqrt_part(2).floor(), IBig::from(1));
    assert!(a.is_algebraic_integer());

    // -----------------------------------------------------------------------
    // 2. Continued fractions: the exact surd ⇄ periodic-CF correspondence.
    // -----------------------------------------------------------------------
    let cf = QuadraticSurd::sqrt_part(2).to_continued_fraction();
    println!("√2 = {cf}"); // [1; (2)] — the period is one digit long
    assert_eq!(cf.period(), &[IBig::from(2)]);
    assert_eq!(cf.prefix().len(), 1);

    // The convergent stream: 1/1, 3/2, 7/5, ..., 99/70 — best rational
    // approximations, exact integers.
    let convs: Vec<_> = cf.convergents().take(6).collect();
    println!("√2 convergents: {convs:?}");
    assert_eq!(cf.nth_convergent(5), (IBig::from(99), IBig::from(70)));

    // And back: the periodic fraction is exactly the surd it came from.
    assert_eq!(cf.to_surd(), QuadraticSurd::sqrt_part(2));
    let phi_cf = phi.to_continued_fraction();
    println!("φ  = {phi_cf}"); // [1; (1)] — the slowest-converging CF of all
    assert_eq!(phi_cf.to_surd(), phi);

    // Rationals get Euclid's finite expansion (empty period).
    let rational_cf = QuadraticSurd::from(RBig::from_parts(IBig::from(41), UBig::from(17u8)))
        .to_continued_fraction();
    println!("41/17 = {rational_cf}");
    assert!(rational_cf.is_rational());

    // -----------------------------------------------------------------------
    // 3. Pell's equation, straight from the period of √d.
    // -----------------------------------------------------------------------
    // The famous Bhāskara case: the period of √61 has length 11, so the
    // fundamental solution is enormous — and exact.
    let (x, y) = pell_fundamental(IBig::from(61)).unwrap();
    println!("x² − 61y² = 1: x = {x}, y = {y}");
    assert_eq!(&x * &x - IBig::from(61) * (&y * &y), IBig::ONE);
    // Negative Pell x² − dy² = −1, solvable exactly when the period is odd.
    println!("x² − 2y² = −1: {:?}", pell_negative(IBig::from(2)));

    // -----------------------------------------------------------------------
    // 4. The Gaussian integers ℤ[i]: a Euclidean domain, unique factorization.
    // -----------------------------------------------------------------------
    let z = GaussianInt::new(3, 2);
    let w = GaussianInt::new(1, -1);
    println!("(3+2i)(1−i) = {}, |3+2i|² = {}", &z * &w, z.norm());

    // Division with remainder — the Euclidean machinery.
    let (q, r) = z.div_rem(&w);
    println!("(3+2i) = ({q})·(1−i) + ({r})");
    let g = z.gcd(&w);
    let (bg, _, _) = z.xgcd(&w);
    println!("gcd(3+2i, 1−i) = {g} (xgcd agrees: {bg})");

    // Primality in the ring: rational primes ≡ 3 (mod 4) stay prime (inert),
    // ≡ 1 (mod 4) split, 2 ramifies as (1+i)².
    assert!(GaussianInt::new(3, 0).is_prime()); // inert
    assert!(GaussianInt::new(2, 1).is_prime()); // norm 5, splits
    assert!(GaussianInt::new(1, 1).is_prime()); // over the ramified prime
    assert!(!GaussianInt::new(3, 1).is_prime()); // norm 10 — composite

    // Unique factorization, canonical output: unit first, then primes sorted
    // by (norm, coords).
    let (unit, factors) = GaussianInt::new(20, 0).factor();
    let rendered = factors
        .iter()
        .map(|(p, k)| format!("{p}^{k}"))
        .collect::<Vec<_>>()
        .join(" · ");
    println!("20 = {unit} · {rendered}");
    // Verify by folding the factorization back (`powi` is the ring's binary
    // powering — no manual repeated-multiply loop needed).
    let rebuilt = factors
        .iter()
        .fold(GaussianInt::ONE, |acc, (p, k)| acc * p.powi(*k as usize));
    assert_eq!(&unit * &rebuilt, GaussianInt::new(20, 0));

    // -----------------------------------------------------------------------
    // 5. The other four norm-Euclidean rings: one generic type, sealed bases.
    // -----------------------------------------------------------------------
    // Eisenstein ℤ[ω]: hexagonal, six units; norms n = a² − ab + b².
    let e = EisensteinInt::new(1, -1); // 1 − ω, norm 3 (the ramified prime)
    assert_eq!(e.norm(), UBig::from(3u8));
    assert!(e.is_prime());
    println!("(1−ω)·ω = {} — a sixth of a turn, exact", e.mul_omega());
    // 6 = 2 · 3: 2 inert (≡ 2 mod 3), 3 ramified as −ω²(1+ω)²:
    let (_, ef) = EisensteinInt::new(6, 0).factor();
    println!(
        "6 = {}",
        ef.iter()
            .map(|(p, k)| format!("{p}^{k}"))
            .collect::<Vec<_>>()
            .join(" · ")
    );

    // ℤ[√−2]: two units only; √−2 itself has norm 2 (ramified).
    let s = SqrtNeg2Int::SQRT_NEG2;
    assert!(s.is_prime());
    println!("√−2's conjugate is {}, its norm 2", s.conjugate());

    // ℤ[τ₇], τ₇ = (1+√−7)/2: the half-integral basis, still norm-Euclidean.
    let t = Tau7Int::TAU7; // norm 2: 2 = τ₇·τ̄₇ splits
    assert_eq!(t.norm(), UBig::from(2u8));
    assert_eq!(&t * &t.conjugate(), Tau7Int::new(2, 0));
    assert!(t.is_prime());
    println!("τ₇·τ̄₇ = {}", &t * &t.conjugate());

    // -----------------------------------------------------------------------
    // 6. Complex surds (the d < 0 fields) and the integer backends.
    // -----------------------------------------------------------------------
    // 3 + 4i = (2 + i)²: an exact square root *inside* the field.
    let c = ComplexQuadraticSurd::new(3, 4, -1, 1);
    assert_eq!(
        c.sqrt_in_field(),
        Some(ComplexQuadraticSurd::new(2, 1, -1, 1))
    );
    println!("√(3+4i) = {}", c.sqrt_in_field().unwrap());
    // Exact parts: the real side is always rational, the imaginary side is a
    // real quadratic surd of ℚ(√|d|).
    assert_eq!(c.re(), RBig::from(3));
    assert_eq!(c.im(), QuadraticSurd::new(0, 4, 1, 1)); // 4·√1 → the rational 4
    println!("re(3+4i) = {}, im(3+4i) = {}", c.re(), c.im());
    // But √i needs √2, which ℚ(i) lacks — the answer is honestly None.
    assert_eq!(ComplexQuadraticSurd::new(0, 1, -1, 1).sqrt_in_field(), None);
    println!(
        "1/(1+i) = {}",
        ComplexQuadraticSurd::new(1, 1, -1, 1).recip()
    );

    // Primality is dashu-ntheory's: deterministic Miller–Rabin through 64 bits, BPSW
    // beyond — 2³¹ − 1 is prime, the strong pseudoprime 3215031751 is not.
    assert!(is_probable_prime(&UBig::from(2_147_483_647u64)));
    assert!(!is_probable_prime(&UBig::from(3_215_031_751u64)));

    // -----------------------------------------------------------------------
    // 7. Binary quadratic forms: the class group of an imaginary order.
    // -----------------------------------------------------------------------
    // D = −23 carries three primitive reduced forms — the cyclic class group C₃,
    // generated by (2, 1, 3). Dirichlet composition is the group law.
    let forms = reduced_forms(-23);
    println!("D = −23 has class number {}:", forms.len());
    for f in &forms {
        println!("  {f}");
    }
    let g = &forms[2]; // (2, 1, 3)
    println!("(2,1,3)² = {}, (2,1,3)³ = {}", g.compose(g), g.powi(3));
    assert_eq!(g.powi(3), QuadraticForm::principal(-23));
    // The rings of section 4/5 are this theory's class-number-1 discriminants:
    // ℤ[i] is D = −4, ℤ[ω] is D = −3, ℤ[√−2] is D = −8, ℤ[τ₇] is D = −7, ℤ[τ₁₁] is D = −11.
    println!(
        "h(−4) = {}, h(−47) = {}",
        reduced_forms(-4).len(),
        reduced_forms(-47).len()
    );

    // -----------------------------------------------------------------------
    // 8. Cornacchia: representation by the principal form.
    // -----------------------------------------------------------------------
    // Does the principal form of D = −20 represent 29? The square root of d mod n
    // is the caller's (the modular ring is dashu-int's); the equation answers:
    // 6² + 20·2² = 116 = 4·29.
    let n = UBig::from(29u8);
    let ring = ConstDivisor::new(n.clone());
    let root = ring
        .reduce(IBig::from(-20))
        .sqrt()
        .expect("−20 is a residue mod 29");
    let (t, v) = cornacchia(&n, -20, &root.residue()).unwrap();
    println!("t² + 20v² = 4·29: t = {t}, v = {v}");
    assert_eq!(&t * &t + UBig::from(20u8) * (&v * &v), UBig::from(116u8));
    // A root without a representation: −20 ≡ 1 (mod 7) has the root 1, yet
    // t² + 20v² = 28 has no integral solution — the equation decides, not the root.
    assert_eq!(cornacchia(&UBig::from(7u8), -20, &UBig::from(1u8)), None);
}
