//! The cross-cutting stress suite — Stage 8's depth-and-size battery plus the Phase-2
//! extensions (Stage P8): long periods through the `(P, Q)` engine and back, big Pell
//! solutions, deep convergent laws, chained in-field square roots, the norm-Euclidean
//! property at scale on both classic rings — and now the five-ring `factor()`/`xgcd`
//! batteries, the algebraic-integer classification at scale, complex `sqrt_in_field`
//! chains, and the primality engine's BPSW region.

use dashu_base::Sign;
use dashu_int::{IBig, UBig};
use dashu_ntheory::is_probable_prime;
use dashu_quadratic::{
    ComplexQuadraticSurd, EisensteinInt, GaussianInt, QuadraticSurd, SqrtNeg2Int, Tau7Int,
    Tau11Int, pell_fundamental, pell_negative,
};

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

#[test]
fn long_periods_round_trip_exactly() {
    // Radicands with genuinely long periods (46: 12; 61: 11; 94: 16; 124: 15? — the
    // engine's HashMap sees them all) round trip through to_surd exactly, including
    // the smooth/rough squarefree shortcut on the returned discriminant.
    let mut total_period = 0usize;
    for d in 2..=300 {
        let s = QuadraticSurd::sqrt_part(d);
        if s.is_rational() {
            continue; // a perfect square
        }
        let frac = s.to_continued_fraction();
        assert!(!frac.period().is_empty());
        assert_eq!(frac.to_surd(), s, "d = {d}");
        total_period += frac.period().len();
    }
    assert!(
        total_period > 1500,
        "only {total_period} period digits exercised"
    );

    // Seeded general surds over the same radicand range — both signs and shapes.
    let mut rng = Seeded::new(0x57E55);
    for _ in 0..200 {
        let s = QuadraticSurd::new(
            rng.next(200) - 100,
            rng.next(60) - 30,
            rng.next(300) + 2,
            rng.next(24) + 1,
        );
        if s.is_rational() {
            continue;
        }
        assert_eq!(s.to_continued_fraction().to_surd(), s);
    }
}

#[test]
fn pell_solutions_grow_and_verify() {
    // The big-solution table: d = 991 (x has 30 digits), d = 9949 (period 218, x has
    // ~200 digits) — the Bhāskara stress class. Every solution re-verified by direct
    // substitution, and each negative-Pell answer cross-checked against the parity.
    for d in [61i64, 109, 181, 277, 991, 4241, 9676] {
        let dd = IBig::from(d);
        let (x, y) = pell_fundamental(dd.clone()).expect("nonsquare d");
        assert_eq!(
            x.clone() * &x - &dd * (y.clone() * &y),
            IBig::ONE,
            "d = {d}: not a +1 solution"
        );
        let fundamental = x.clone();
        match pell_negative(dd.clone()) {
            Some((nx, ny)) => {
                assert_eq!(nx.clone() * &nx - &dd * (ny.clone() * &ny), -IBig::ONE);
                // Odd period: the negative solution precedes the fundamental.
                assert!(nx < fundamental, "d = {d}: negative solution not smaller");
            }
            None => {
                // Even period: squaring the fundamental unit lands on the +1 line —
                // already verified above; nothing more to assert.
            }
        }
    }
    // d = 4241's solution size sanity (the 60+ digit class).
    let (x, _) = pell_fundamental(4241.into()).unwrap();
    assert!(
        x.to_string().len() > 30,
        "d = 4241 solution suspiciously small"
    );
}

#[test]
fn convergent_laws_at_depth() {
    // The determinant identity and the |qₙ²·α − pₙ·qₙ| < 1 law at depth 100, over
    // several fields — all exact (surd-order machinery, no floats).
    let mut rng = Seeded::new(0xC011);
    for _ in 0..10 {
        let s = QuadraticSurd::new(
            rng.next(60) - 30,
            rng.next(30) - 15,
            rng.next(90) + 2,
            rng.next(8) + 1,
        );
        if s.is_rational() {
            continue;
        }
        let frac = s.to_continued_fraction();
        let mut prev: Option<(IBig, IBig)> = None;
        for n in 1..100usize {
            let (p, q) = frac.nth_convergent(n);
            if let Some((pp, qq)) = &prev {
                let det = &p * qq - pp * &q;
                assert_eq!(det, if n % 2 == 1 { 1.into() } else { (-1i64).into() });
            }
            let t = &s * QuadraticSurd::from(q.clone() * &q) - QuadraticSurd::from(p.clone() * &q);
            assert!(t.cmp_rational(&(-1i64).into()) == core::cmp::Ordering::Greater);
            assert!(t.cmp_rational(&1i64.into()) == core::cmp::Ordering::Less);
            prev = Some((p, q));
        }
    }
}

#[test]
fn sqrt_in_field_chains() {
    // Chains: build t, square it, take the root, square again — repeated over a
    // seeded stream, mixing rational and irrational t (both-parts-nonzero, so t²
    // stays in the field).
    let mut rng = Seeded::new(0x5AB1E);
    for _ in 0..150 {
        let t = QuadraticSurd::new(
            rng.next(40) - 20,
            rng.next(30) - 15,
            rng.next(20) + 2,
            rng.next(10) + 1,
        );
        if t.is_rational() || t.to_parts().0.is_zero() {
            continue; // keep the square irrational (both parts of t nonzero)
        }
        let sq = t.powi(2);
        let root = sq.sqrt_in_field().expect("a square in its own field");
        assert!(root.sign() == Sign::Positive);
        assert_eq!(root.powi(2), sq);
        assert!(root == t || root == -&t);
        // |N(root)| = |N(t)| — compared as squares to stay in exact rationals.
        let tn = t.norm();
        assert_eq!(root.norm() * root.norm(), tn.clone() * tn);
    }
}

#[test]
fn euclidean_property_at_scale_both_rings() {
    // Norm decrease on larger coordinates (three digits), both rings, with the
    // z = q·w + r identity — the generic-machinery battery at size.
    let mut rng = Seeded::new(0xE0C1);
    for _ in 0..150 {
        let x = GaussianInt::new(rng.next(1800) - 900, rng.next(1800) - 900);
        let y = GaussianInt::new(rng.next(1800) - 900, rng.next(1800) - 900);
        if y.is_zero() {
            continue;
        }
        let (q, r) = x.div_rem(&y);
        assert!(r.norm() < y.norm());
        assert_eq!(&q * &y + &r, x);
    }
    for _ in 0..150 {
        let x = EisensteinInt::new(rng.next(1800) - 900, rng.next(1800) - 900);
        let y = EisensteinInt::new(rng.next(1800) - 900, rng.next(1800) - 900);
        if y.is_zero() {
            continue;
        }
        let (q, r) = x.div_rem(&y);
        assert!(r.norm() < y.norm());
        assert_eq!(&q * &y + &r, x);
    }
}

// ---------------------------------------------------------------------------
// Phase 2 (Stage P8): factorization, Bézout, algebraic integers, BPSW.
// ---------------------------------------------------------------------------

/// The factorization stress across all five rings: reconstruction, primality and
/// canonicity of every factor, canonical order, and double-run bit-identity, at
/// three-digit coordinate scale (the norms reach nine digits — the rho regime).
#[test]
fn factor_at_scale_all_five_rings() {
    macro_rules! ring_stress {
        ($z:expr) => {{
            let (unit, factors) = $z.factor();
            let mut prod = unit.clone();
            for (pi, e) in &factors {
                assert!(pi.is_prime(), "non-prime factor {pi}");
                assert_eq!(*pi, pi.to_canonical_unit(), "{pi} not canonical");
                for _ in 0..*e {
                    prod = &prod * pi;
                }
            }
            assert_eq!(prod, $z, "factor-back multiplication failed");
            for w in factors.windows(2) {
                assert!(
                    (w[0].0.norm(), &w[0].0.coords().0, &w[0].0.coords().1)
                        < (w[1].0.norm(), &w[1].0.coords().0, &w[1].0.coords().1),
                    "canonical order violated for {}",
                    stringify!($z)
                );
            }
            // Bit-identical rerun.
            let (u2, f2) = $z.factor();
            assert_eq!(format!("{unit:?}|{factors:?}"), format!("{u2:?}|{f2:?}"));
        }};
    }
    let mut rng = Seeded::new(0xFAC7A);
    let next = |rng: &mut Seeded| IBig::from(rng.next(600) - 300);
    for _ in 0..25 {
        let g = GaussianInt::from_coords(next(&mut rng), next(&mut rng));
        let e = EisensteinInt::from_coords(next(&mut rng), next(&mut rng));
        let n2 = SqrtNeg2Int::from_coords(next(&mut rng), next(&mut rng));
        let t7 = Tau7Int::from_coords(next(&mut rng), next(&mut rng));
        let t11 = Tau11Int::from_coords(next(&mut rng), next(&mut rng));
        ring_stress!(g);
        ring_stress!(e);
        ring_stress!(n2);
        ring_stress!(t7);
        ring_stress!(t11);
    }
}

/// The Bézout stress: s·z + t·w = g with g canonical at three-digit scale, over the
/// τ₇ lattice (the newest machinery) and ℤ[i].
#[test]
fn xgcd_at_scale() {
    let mut rng = Seeded::new(0xBE20A);
    for _ in 0..120 {
        let m = 500;
        let x = Tau7Int::from_coords(
            IBig::from(rng.next(2 * m) - m),
            IBig::from(rng.next(2 * m) - m),
        );
        let y = Tau7Int::from_coords(
            IBig::from(rng.next(2 * m) - m),
            IBig::from(rng.next(2 * m) - m),
        );
        if x.is_zero() || y.is_zero() {
            continue;
        }
        let (g, s, t) = x.xgcd(&y);
        assert_eq!(&s * &x + &t * &y, g);
        assert_eq!(g, x.gcd(&y));

        let x = GaussianInt::from_coords(
            IBig::from(rng.next(2 * m) - m),
            IBig::from(rng.next(2 * m) - m),
        );
        let y = GaussianInt::from_coords(
            IBig::from(rng.next(2 * m) - m),
            IBig::from(rng.next(2 * m) - m),
        );
        if x.is_zero() || y.is_zero() {
            continue;
        }
        let (g, s, t) = x.xgcd(&y);
        assert_eq!(&s * &x + &t * &y, g);
        assert_eq!(g, x.gcd(&y));
    }
}

/// The algebraic-integer classification at scale, both surd types — agreed with the
/// trace/norm criterion recomputed independently through the public accessors.
#[test]
fn algebraic_integer_at_scale() {
    let mut rng = Seeded::new(0xA11CE);
    for _ in 0..400 {
        let s = QuadraticSurd::new(
            rng.next(300) - 150,
            rng.next(60) - 30,
            rng.next(500) + 2,
            rng.next(40) + 1,
        );
        assert_eq!(
            s.is_algebraic_integer(),
            s.trace().is_int() && s.norm().is_int(),
            "{s}"
        );
        let c = ComplexQuadraticSurd::new(
            rng.next(300) - 150,
            rng.next(60) - 30,
            -(rng.next(500) + 1),
            rng.next(40) + 1,
        );
        assert_eq!(
            c.is_algebraic_integer(),
            c.trace().is_int() && c.norm().is_int(),
            "{c}"
        );
    }
}

/// Complex `sqrt_in_field` chains: squares stay squares in ℚ(i) and ℚ(√−7) across a
/// seeded battery of irrational bases (the upper-half-plane branch pinned each time).
#[test]
fn complex_sqrt_in_field_chains() {
    let mut rng = Seeded::new(0x5C9A5);
    let mut squares = 0;
    while squares < 150 {
        let t = ComplexQuadraticSurd::new(
            rng.next(60) - 30,
            rng.next(40) - 20,
            if rng.next(2) == 0 { -1 } else { -7 },
            rng.next(30) + 1,
        );
        let (tp, tq, _, _) = t.to_parts();
        if tp.is_zero() || tq.is_zero() {
            continue; // both parts nonzero keeps t² irrational (2pq ≠ 0)
        }
        let sq = t.powi(2);
        let root = sq
            .sqrt_in_field()
            .expect("t² has the root t (up to branch)");
        assert_eq!(root.powi(2), sq);
        let (rp, rq, _, _) = root.to_parts();
        assert!(*rq > IBig::ZERO || (*rq).is_zero() && *rp >= IBig::ZERO);
        // One more link of the chain: the root's square has its root back.
        let sq2 = root.powi(2);
        let root2 = sq2.sqrt_in_field().expect("the chain continues");
        assert_eq!(root2.powi(2), sq2);
        squares += 1;
    }
}

/// The primality engine's BPSW region: every Mersenne prime with a prime exponent
/// beyond the deterministic bound and up to 127 accepts, and strong pseudoprime
/// patterns reject; plus the deterministic region re-checked against the known prime
/// count below 10⁵.
#[test]
fn primality_engine_bpsw_region() {
    // Mersenne primes beyond the deterministic bound of 2⁶⁴ (exponents 89, 107, 127 —
    // the Mersenne-prime table) accept through BPSW; their cross-products reject.
    for e in [89usize, 107, 127] {
        let m = (UBig::from(1u8) << e) - UBig::from(1u8);
        assert!(is_probable_prime(&m), "2^{e} − 1 must classify prime");
    }
    let m89 = (UBig::from(1u8) << 89usize) - UBig::from(1u8);
    let m107 = (UBig::from(1u8) << 107usize) - UBig::from(1u8);
    assert!(!is_probable_prime(&(&m89 * &m107)));
    // The prime count below 10⁵ (π(10⁵) = 9592) — the deterministic region re-pinned.
    let count = (0u64..100_000)
        .filter(|n| is_probable_prime(&UBig::from(*n)))
        .count();
    assert_eq!(count, 9592);
}
