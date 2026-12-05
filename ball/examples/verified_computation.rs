//! A guided tour of `dashu-ball` as it would be used for **verified computation**:
//! every printed claim is backed by a rigorous enclosure, not a best-effort float.
//!
//! Run with: `cargo run -p dashu-ball --example verified_computation`

use dashu_ball::{Ball, CBall, Radius};
use dashu_int::IBig;

fn main() {
    // -----------------------------------------------------------------------
    // 1. Construction: integers are exact, f64 is enclosed exactly, decimal
    //    strings bracket the value they name.
    // -----------------------------------------------------------------------
    let exact_int = Ball::from(3); // radius 0
    assert!(exact_int.is_exact());
    // A float literal 0.1 is *not* the decimal 0.1 — `from_f64` gives a zero-radius
    // enclosure of the actual f64, not of 1/10.
    let tenth_f64 = Ball::from_f64(0.1);
    assert!(tenth_f64.is_exact());
    println!("f64 0.1 as a ball: {tenth_f64}");

    // Parsing produces an enclosure of the *decimal* the string names.
    let tenth_dec: Ball = "0.1".parse().unwrap();
    let one_tenth = Ball::from_ratio(&IBig::ONE, &IBig::from(10), 96);
    // Both enclose 1/10, so their intersection is rigorously nonempty.
    assert!(tenth_dec.intersection(&one_tenth).is_some());

    // -----------------------------------------------------------------------
    // 2. Arithmetic: operators default to "keep the precision you have",
    //    transcendentals take an explicit `prec`.
    // -----------------------------------------------------------------------
    let a = Ball::from(3).sqrt(64); // enclosure of √3
    let b = Ball::from(2).sqrt(64); // enclosure of √2
    let sum = &a + &b; // operator: no precision argument
    println!("√2 + √3 ≈ {sum:.10}");

    // -----------------------------------------------------------------------
    // 3. Decision procedures: predicates that *prove* facts.
    // -----------------------------------------------------------------------
    // Classic: 3 < √2 + √3 < 7/2, certified by two sign tests.
    assert!((&sum - &Ball::from(3)).is_positive(), "proved √2+√3 > 3");
    assert!((&sum - &Ball::from_f64(3.5)).is_negative(), "proved √2+√3 < 7/2");
    println!("certified: 3 < √2+√3 < 7/2");

    // Overlapping enclosures decide nothing — the partial order returns None.
    let fuzzy = Ball::from(3).add_error(Radius::from_pow2(-1)); // [2.5, 3.5]
    assert_eq!(fuzzy.partial_cmp(&Ball::from(3)), None); // 3 ∈ the ball
    assert!(fuzzy.contains_point(Ball::from(3).midpoint()));

    // Integer read-back splits by question. "Which single integer does the
    // ball contain?" — even a sloppy [2.5, 3.5] pins exactly one:
    assert_eq!(
        Ball::from(3)
            .add_error(Radius::from_pow2(-1))
            .get_unique_int(),
        Some(IBig::from(3))
    );
    // "Which unit interval does the ball lie in?" — e's enclosure is
    // strictly inside [2, 3), so the certified integer floor exists.
    assert_eq!(dashu_ball::e(200).floor(), Some(IBig::from(2)));

    // -----------------------------------------------------------------------
    // 4. Certified decimal digits: `{:.n}` prints only genuinely significant
    //    digits; `can_round(prec)` gates a safe conversion to a float.
    // -----------------------------------------------------------------------
    let pi = dashu_ball::pi(128);
    println!("π to 30 certified digits: {pi:.30}");
    assert!(pi.can_round(53));
    // `to_f64` reports the value together with a rigorous error bound.
    match pi.to_f64() {
        dashu_base::approx::Approximation::Exact(v) => println!("π → f64 exactly: {v}"),
        dashu_base::approx::Approximation::Inexact(v, err) => {
            println!("π → f64: {v} (|err| ≤ {err})")
        }
    }
    // Lower/upper bounds as exact binary rationals.
    println!("π ∈ [ {}, {} ]", pi.lower_bound(), pi.upper_bound());

    // -----------------------------------------------------------------------
    // 5. `Radius` is a first-class type: operations widen automatically, and
    //    `add_error` folds external uncertainty into the enclosure.
    // -----------------------------------------------------------------------
    let e = dashu_ball::e(200);
    let widened = e.add_error(Radius::from_pow2(-100));
    assert!(widened.contains(&e) && !e.contains(&widened));
    println!("e, widened by 2^-100: {widened:.20}");

    // -----------------------------------------------------------------------
    // 6. Complex balls: one ball per axis, the same decision procedures.
    // -----------------------------------------------------------------------
    // e^{iπz} at a glance: z = 2 gives e^{iτ} = 1 — the enclosure contains 1 + 0i.
    let orbit = CBall::from_int(IBig::from(2)).exp_pi_i(96);
    assert!(orbit.contains(&CBall::from_re(Ball::ONE)));
    println!("e^(iτ)   = {orbit:.12}");

    // √(1+i): the modulus is certified to be 2^(1/4), the argument π/8.
    let z = CBall::from_parts(Ball::ONE, Ball::ONE).sqrt(64);
    let modulus = z.abs(64);
    assert!(modulus.overlaps(&Ball::from(2).nth_root(4, 64)));
    println!("√(1+i)   = {z:.12}");
    println!("  |z|    = {modulus:.12}");
    let arg_over_pi = z.arg(64).div(&pi, 64); // an enclosure of 1/8
    assert!(arg_over_pi.overlaps(&Ball::from_ratio(&IBig::ONE, &IBig::from(8), 64)));
    println!("  arg z  = {}", arg_over_pi.mul(&pi, 64));
    // Principal branch, certified: √ puts z in the open first quadrant.
    assert!(z.re().is_positive() && z.im().is_positive());
    // The complex sign (z/|z|) stays on the unit circle by construction.
    let unit = z.sgn(64);
    println!("  z/|z|  = {unit:.12}");
    assert!(unit.abs(64).overlaps(&Ball::ONE)); // both enclose 1 rigorously
}
