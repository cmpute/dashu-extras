//! Exact arithmetic with algebraic numbers: `dashu-algebraic` as it would be used
//! in a computer-assisted proof or an exact-geometry kernel. Every comparison and
//! every printed digit is a theorem, not an approximation.
//!
//! Run with: `cargo run -p dashu-algebraic --example exact_arithmetic`
//! (add `--features quadratic` to light up the surd bridge at the end).

use dashu_algebraic::{ComplexAlgebraic, RealAlgebraic};
use dashu_int::{IBig, UBig};
use dashu_poly::IntPoly;
use dashu_ratio::RBig;

fn main() {
    // -----------------------------------------------------------------------
    // 1. Real algebraic numbers: construct, compare exactly.
    // -----------------------------------------------------------------------
    let two = RealAlgebraic::from(2);
    let sqrt2 = two.sqrt().unwrap();
    let fourth_root = two.nth_root(4).unwrap(); // 2^(1/4)

    // Total order over exact computation — no epsilon anywhere.
    assert!(fourth_root < sqrt2);
    assert!(fourth_root > RealAlgebraic::one());
    assert_eq!(fourth_root.cmp_rational(&RBig::from_parts(6.into(), UBig::from(5u8))),
               std::cmp::Ordering::Less); // 2^(1/4) ≈ 1.189 < 6/5
    println!("2^(1/4) < √2, both in (1, 6/5]... certified");

    // Rationality is decidable, and 1/2 + 1/2 = 1 exactly.
    assert!(!fourth_root.is_rational());
    assert_eq!(&fourth_root / &fourth_root, RealAlgebraic::one());
    assert!(RealAlgebraic::from(3).is_rational());

    // -----------------------------------------------------------------------
    // 2. The minimal polynomial is the number's identity card.
    // -----------------------------------------------------------------------
    assert_eq!(fourth_root.minimal_polynomial().to_string(), "x^4 - 2");
    assert_eq!(fourth_root.degree(), 4);
    assert_eq!(sqrt2.degree(), 2);

    // Field operations produce new algebraic numbers with new minimal polynomials:
    // 2^(1/4) + √2 lives in a degree-4 extension.
    let sum = &fourth_root + &sqrt2;
    println!("2^(1/4) + √2 has minimal polynomial {}", sum.minimal_polynomial());
    assert_eq!(sum.degree(), 4);
    // Its inverse is again exact, again a degree-4 number.
    println!("its inverse        = {}", sum.recip().minimal_polynomial());

    // -----------------------------------------------------------------------
    // 3. Exact extraction: floor/truncate, and decimals on demand.
    // -----------------------------------------------------------------------
    // Scaling by 10^30 and truncating yields 30 certified decimal digits.
    let scale = RealAlgebraic::from(10).powi(30);
    let digits = (&fourth_root * scale).to_integer_trunc();
    println!("2^(1/4)·10^30 trunc = {digits}");
    assert_eq!(fourth_root.to_integer_floor(), IBig::from(1));

    // Or get a validated enclosure at any precision (interval-Newton underneath).
    let mut n = fourth_root.clone();
    n.refine(64);
    let (lo, hi) = n.interval();
    println!("2^(1/4) ∈ ({lo}, {hi})");
    println!("as a ball: {}", fourth_root.to_ball(53));

    // -----------------------------------------------------------------------
    // 4. General construction: the k-th root of an integer polynomial.
    //    Real roots are indexed in ascending order.
    // -----------------------------------------------------------------------
    let cube2: IntPoly = [IBig::from(-2), IBig::ZERO, IBig::ZERO, IBig::ONE].into_iter().collect();
    let cube_root = RealAlgebraic::root_of(&cube2, 0).unwrap(); // the only real root
    assert_eq!(&cube_root * &cube_root * &cube_root, two);
    println!("2^(1/3) has minimal polynomial {}", cube_root.minimal_polynomial());

    // Rational exponents: 2^(3/2) = 2·√2, exactly.
    assert_eq!(two.pow_ratio(&IBig::from(3), &IBig::from(2)), Some(&two * &sqrt2));
    // Negative powers are reciprocals; the remainder `%` is exact.
    assert_eq!(fourth_root.powi(-4), RealAlgebraic::from(1) / two);
    let rem = &fourth_root % &RealAlgebraic::one();
    assert_eq!(rem, &fourth_root - RealAlgebraic::one()); // frac(2^(1/4))

    // -----------------------------------------------------------------------
    // 5. The complex twin: same design, rectangles instead of intervals.
    // -----------------------------------------------------------------------
    let i = ComplexAlgebraic::i();
    assert_eq!(&i * &i, ComplexAlgebraic::from(-1)); // i² = −1, exactly

    // All roots of x³ − 2, lexicographic in (re, im): the conjugate pair
    // comes first (both re ≈ −0.63), the real root ∛2 last (k = 2).
    let v = ComplexAlgebraic::root_of(&cube2, 2).unwrap();
    assert!(v.is_real());
    assert_eq!(v.to_real(), Some(cube_root.clone()));
    println!("∛2 as complex: minimal polynomial {}", v.minimal_polynomial());

    // A genuinely complex number: the root −∛2/2 + (√3/2)i of x³ − 2, shifted by i.
    let w = &ComplexAlgebraic::root_of(&cube2, 1).unwrap() + &i;
    println!("w = {}", w.to_string_prec(10));
    assert!(!w.is_real());
    // Exact decomposition into real and imaginary parts.
    println!("re(w) = {}, im(w) = {}", w.re(), w.im());
    assert_eq!(w.conjugate().im(), w.im().neg());

    // Modulus as an exact real algebraic number, certified rectangle on demand.
    println!("|w| has minimal polynomial {}", w.abs().minimal_polynomial());
    let mut m = w.clone();
    m.refine(48);
    let (re_lo, re_hi, im_lo, im_hi) = m.rectangle();
    println!("w ∈ [{re_lo}, {re_hi}] × [{im_lo}, {im_hi}]");
    println!("w as a ball: {}", m.to_cball(32));

    // -----------------------------------------------------------------------
    // 6. The quadratic bridge (build with `--features quadratic`): every
    //    degree-2 real algebraic number IS a quadratic surd, and the
    //    Gaussian integers embed into the complex side.
    // -----------------------------------------------------------------------
    #[cfg(feature = "quadratic")]
    {
        use dashu_quadratic::GaussianInt;

        let s = sqrt2.to_surd().unwrap(); // exact read-back into ℚ(√2)
        println!("√2 as a surd: {s}");
        assert_eq!(RealAlgebraic::from(s), sqrt2); // ...and back, losslessly

        let z = GaussianInt::from_coords(1, 1); // 1 + i
        println!("1+i has norm {}", z.norm());
        let cz = ComplexAlgebraic::from(z); // consumes the ring element
        assert_eq!(cz.to_gaussian(), Some(GaussianInt::from_coords(1, 1)));
        // The ℚ(i) read-back is spelled `to_gaussian_rational` — the plain
        // `to_rational` stays on the real side, where it means ℚ.
        assert_eq!(cz.to_gaussian_rational(),
                   Some((RBig::from(1), RBig::from(1))));
        println!("1+i embedded: {cz}");
    }
}
