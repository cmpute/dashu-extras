//! A classic computer-algebra session over one polynomial:
//! `f = x⁴ − 13x² + 36 = (x−2)(x+2)(x−3)(x+3)`, walked through every layer of
//! `dashu-poly` — exact ℤ/ℚ algebra, 𝔽_p factorization, real-root technology,
//! ball-certified evaluation, and the approximate (float) tier.
//!
//! Run with: `cargo run -p dashu-poly --example classic_algebra`

use dashu_int::{UBig, fast_div::ConstDivisor};
use dashu_macros::ibig;
use dashu_poly::{IntPoly, ModPoly, Poly, RatPoly, SturmSequence, eval_ball, poly, sgn_at};
use dashu_ratio::RBig;

fn main() {
    // -----------------------------------------------------------------------
    // 1. Construction and introspection. Coefficients are ASCENDING:
    //    `poly![36, 0, -13, 0, 1]` is 36 − 13x² + x⁴.
    // -----------------------------------------------------------------------
    let f: IntPoly = poly![36, 0, -13, 0, 1];
    let from_text: IntPoly = "x^4 - 13*x^2 + 36".parse().unwrap();
    assert_eq!(f, from_text); // Display and FromStr round-trip
    println!("f = {f}");

    assert_eq!(f.degree(), Some(4));
    assert_eq!(f.lc(), Some(&ibig!(1)));
    assert_eq!(f.coeff(2), Some(&ibig!(-13)));
    assert_eq!(f.eval_at(&ibig!(2)), ibig!(0)); // 2 is a root, exactly
    let df = f.derivative();
    println!("f' = {df}");

    // -----------------------------------------------------------------------
    // 2. Exact algebra: ℤ (pseudo-division, content) vs ℚ (monic division).
    // -----------------------------------------------------------------------
    // ℤ has no inverses: division by x² − 4 goes through fraction-free
    // pseudo-division, which reports the multiplier it had to apply.
    let x2m4: IntPoly = poly![-4, 0, 1];
    let (q, r, mult) = f.pseudo_divrem(&x2m4);
    println!("pseudo: q = {q}, r = {r}, multiplier = {mult}");
    assert!(r.is_zero());
    // Over ℚ the same division runs as ordinary monic division; the exact
    // ℤ → ℚ lift is `From<&IntPoly>`.
    let fq = RatPoly::from(&f);
    let (qq, rr) = fq.div_rem(&RatPoly::from(&x2m4));
    assert!(rr.is_zero());
    println!("over ℚ: q = {qq}");

    // gcd with f' detects squarefreeness; the canonical output has positive lc.
    let g = f.gcd(&df);
    assert!(g.is_one()); // f is squarefree
    let fq_deriv = fq.derivative();
    let (ug, u, v) = fq.xgcd(&fq_deriv); // Bézout: u·f + v·f' = g (monic)
    println!("xgcd over ℚ: u = {u}, v = {v}, g = {ug}");

    // Content/primitive part, monic form, height.
    let messy: IntPoly = poly![-4, 0, 26, 0, -4]; // −2·(2x⁴ − 13x² + 2)
    // The content carries the sign so the primitive part has positive lc.
    assert_eq!(messy.content(), ibig!(-2));
    assert_eq!(messy.primitive_part(), poly![2, 0, -13, 0, 2]);
    println!("primitive part: {}", messy.primitive_part());
    // `monic` needs inverses, so it lives on the field tiers only:
    println!("monic over ℚ: {}", RatPoly::from(&messy).monic());

    // -----------------------------------------------------------------------
    // 3. Resultant & discriminant — res(f, f') ≠ 0 certifies squarefreeness.
    // -----------------------------------------------------------------------
    let res = f.resultant(&df);
    let disc = f.discriminant();
    println!("res(f, f') = {res}, disc(f) = {disc}");
    assert_ne!(res, ibig!(0));

    // -----------------------------------------------------------------------
    // 4. Factorization over ℤ: content pulled out, primitive factors with
    //    positive leading coefficients, sorted by (degree, coeffs).
    // -----------------------------------------------------------------------
    let (content, factors) = f.factor();
    assert_eq!(content, ibig!(1));
    println!("f factors over ℤ as:");
    for (p, k) in &factors {
        println!("  ({p})^{k}");
    }
    // Deterministic: factoring again gives the identical list.
    assert_eq!(f.factor(), (content, factors.clone()));

    // -----------------------------------------------------------------------
    // 5. Real-root technology: Sturm counting, isolation, exact sign.
    // -----------------------------------------------------------------------
    let sturm = SturmSequence::of(&f);
    assert_eq!(sturm.count_roots(&RBig::from(-10), &RBig::from(10)), 4);
    assert_eq!(f.distinct_real_roots(), 4);
    println!(
        "Sturm: 4 distinct real roots, chain of {} polynomials",
        sturm.chain().len()
    );

    // Isolating intervals (open, with rational endpoints), refinable to any depth.
    let mut intervals = f.isolating_intervals();
    println!("isolated roots:");
    for it in intervals.iter_mut() {
        f.refine_interval(it, 64); // width < 2^-64
        let fl = f.floor(it); // the integer part, exact
        println!("  ({}, {}) contains a root with floor {fl}", it.0, it.1);
    }

    // Exact sign at a rational point, no floating point in sight.
    assert_eq!(
        f.sign_at(&RBig::from_parts(ibig!(7), UBig::from(2u8))),
        Some(dashu_base::Sign::Positive)
    );

    // -----------------------------------------------------------------------
    // 6. Over 𝔽_p: the SAME algorithms, Result-shaped (ℤ/p is only TryField).
    // -----------------------------------------------------------------------
    let ring = ConstDivisor::new(UBig::from(7u8));
    // Coefficients must be built IN the ring (one ring instance, one handle).
    let coeffs: Vec<_> = f.coeffs().iter().map(|c| ring.reduce(c.clone())).collect();
    let f7 = ModPoly::from_vec(&ring, coeffs); // x⁴ + x² + 1 ≡ f (mod 7)
    let factorization = f7.factor_fp().unwrap();
    println!("f mod 7 factors as:");
    for (p, k) in &factorization {
        // No Display on the ℤ/p tier: print the ascending residues instead.
        let terms = p
            .coeffs()
            .iter()
            .map(|c| c.residue().to_string())
            .collect::<Vec<_>>();
        println!("  ({})^{k}", terms.join(", "));
    }
    // The ℤ roots reduce to four of the six nonzero residues mod 7, sorted
    // by residue (the crate's deterministic output order).
    let roots = f7.roots_fp().unwrap();
    println!(
        "roots in 𝔽₇: {:?}",
        roots.iter().map(|c| c.residue()).collect::<Vec<_>>()
    );
    assert_eq!(
        roots.iter().map(|c| c.residue()).collect::<Vec<_>>(),
        vec![
            UBig::from(2u8),
            UBig::from(3u8),
            UBig::from(4u8),
            UBig::from(5u8)
        ]
    );
    assert!(!f7.is_irreducible().unwrap());
    // Evaluation confirms a candidate root in the ring itself: every listed root
    // annihilates f (Horner over Reduced coefficients).
    assert!(roots.iter().all(|r| f7.eval(r).is_zero()));
    // Monic normalization: over 𝔽₇ every leading coefficient is a unit, and the gcd
    // surface's canonical form is exactly this associate.
    let monic_f7 = f7.monic().unwrap();
    assert_eq!(monic_f7.lc().unwrap().residue(), UBig::ONE);

    // -----------------------------------------------------------------------
    // 7. Ball-certified evaluation: rigorous enclosures of f(x), provable signs.
    // -----------------------------------------------------------------------
    use dashu_ball::Ball;
    let x = Ball::from(2).sqrt(53); // an enclosure of √2
    let fx = eval_ball(&f, &x, 53);
    println!("f(√2) ∈ {fx:.6}"); // ≈ 36 − 26 + 4 = 14
    // sgn_at: Some only when the enclosure proves the sign.
    assert_eq!(sgn_at(&f, &x, 53), Some(dashu_base::Sign::Positive));
    // Ball roots of f: each certified enclosure around −3, −2, 2, 3.
    for b in f.roots_balls(53) {
        println!("root ∈ {b:.6}");
    }

    // -----------------------------------------------------------------------
    // 8. The approximate tier: Durand–Kerner complex roots of x³ − 1.
    // -----------------------------------------------------------------------
    let cube: IntPoly = poly![-1, 0, 0, 1];
    // Base 10 so the `{:.10}` render is decimal digits; the default float tier
    // (base 2) would print the same values in binary digits.
    type DecBig = dashu_cmplx::CBig<dashu_float::round::mode::HalfEven, 10>;
    let fapprox: Poly<DecBig> = Poly::from(&cube); // lift ℤ → float tier
    for z in fapprox.roots_complex(64, 50) {
        println!("root of x³−1 ≈ {z:.10}");
    }
}
