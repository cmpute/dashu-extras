//! Pell's equation — the continued-fraction corollary.
//!
//! For nonsquare `d > 0` with `√d = [a₀; overline(b₁…b_m)]`, the convergent
//! `p_{m−1}/q_{m−1}` solves `x² − d·y² = (−1)^m`: an even period hands the fundamental
//! `+1` solution directly and denies the negative equation; an odd period solves the
//! negative equation and the fundamental `+1` solution is the convergent one period
//! later (`p_{2m−1}`, unrolling the period twice). ~30 lines on top of the period
//! machinery, all exact.

use crate::cf::PeriodicContinuedFraction;
use crate::surd::QuadraticSurd;
use dashu_int::IBig;

/// The expansion of `√d`, or `None` when `d ≤ 1` or `d` is a perfect square (no Pell
/// equation to solve).
fn sqrt_cf(d: &IBig) -> Option<PeriodicContinuedFraction> {
    if *d <= IBig::ONE {
        return None;
    }
    // sqrt_part reduces d to its squarefree part — the value √d is the same real number,
    // so the expansion (and its period) is √d's own.
    let s = QuadraticSurd::sqrt_part(d.clone());
    if s.is_rational() {
        return None; // a perfect square: √d ∈ ℚ
    }
    Some(s.to_continued_fraction())
}

/// The **fundamental solution** of Pell's equation `x² − d·y² = 1`: the least
/// `x > 0, y > 0` solving it, read off the period of `√d`.
///
/// Returns `None` for `d ≤ 1` or a perfect-square `d`.
///
/// # Examples
///
/// ```
/// use dashu_int::IBig;
/// use dashu_quadratic::pell_fundamental;
///
/// // The Bhāskara solution of x² − 61·y² = 1.
/// assert_eq!(
///     pell_fundamental(61.into()),
///     Some((IBig::from(1766319049), IBig::from(226153980)))
/// );
/// ```
pub fn pell_fundamental(d: IBig) -> Option<(IBig, IBig)> {
    let cf = sqrt_cf(&d)?;
    let m = cf.period().len();
    // Even period: (p_{m−1}, q_{m−1}) already solves +1. Odd: the +1 solution sits one
    // full period later (the period-twice convergent p_{2m−1}).
    let n = if m % 2 == 0 { m - 1 } else { 2 * m - 1 };
    let (x, y) = cf.nth_convergent(n);
    debug_assert_eq!(x.clone() * &x - &d * (y.clone() * &y), IBig::ONE);
    Some((x, y))
}

/// The **minimal solution** of the negative Pell equation `x² − d·y² = −1`, which exists
/// exactly when the period of `√d` has odd length.
///
/// Returns `None` when the equation has no solution (even period), or for the degenerate
/// `d ≤ 1` / perfect-square `d`.
pub fn pell_negative(d: IBig) -> Option<(IBig, IBig)> {
    let cf = sqrt_cf(&d)?;
    let m = cf.period().len();
    if m % 2 == 0 {
        return None;
    }
    let (x, y) = cf.nth_convergent(m - 1);
    debug_assert_eq!(x.clone() * &x - &d * (y.clone() * &y), -IBig::ONE);
    Some((x, y))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::SquareRoot;
    use dashu_macros::ibig;

    #[test]
    fn the_classical_table() {
        assert_eq!(pell_fundamental(ibig!(2)), Some((ibig!(3), ibig!(2))));
        assert_eq!(pell_fundamental(ibig!(3)), Some((ibig!(2), ibig!(1))));
        assert_eq!(pell_fundamental(ibig!(5)), Some((ibig!(9), ibig!(4))));
        assert_eq!(pell_fundamental(ibig!(7)), Some((ibig!(8), ibig!(3))));
        // d = 13: period 5 (odd) — the fundamental arrives after two periods.
        assert_eq!(pell_fundamental(ibig!(13)), Some((ibig!(649), ibig!(180))));
        // The Bhāskara solution — a bit-size stress as much as a value check.
        assert_eq!(
            pell_fundamental(ibig!(61)),
            Some((ibig!(1766319049), ibig!(226153980)))
        );
        // Non-squarefree d: √8 = 2√2, √12 = 2√3 — same equations, same answers.
        assert_eq!(pell_fundamental(ibig!(8)), Some((ibig!(3), ibig!(1))));
        assert_eq!(pell_fundamental(ibig!(12)), Some((ibig!(7), ibig!(2))));
    }

    #[test]
    fn negative_pell_matches_period_parity() {
        assert_eq!(pell_negative(ibig!(2)), Some((ibig!(1), ibig!(1)))); // period 1
        assert_eq!(pell_negative(ibig!(3)), None); // period 2
        assert_eq!(pell_negative(ibig!(5)), Some((ibig!(2), ibig!(1)))); // period 1
        assert_eq!(pell_negative(ibig!(7)), None); // period 4
        assert_eq!(pell_negative(ibig!(13)), Some((ibig!(18), ibig!(5)))); // period 5
        // d = 61: the famous negative solution, one period before Bhāskara's.
        assert_eq!(pell_negative(ibig!(61)), Some((ibig!(29718), ibig!(3805))));
        assert_eq!(pell_negative(ibig!(8)), None); // √8 has period 2
    }

    #[test]
    fn solutions_verify_and_degenerates_are_none() {
        for d in [2i64, 3, 5, 6, 7, 8, 11, 12, 13, 19, 61, 109, 9949] {
            let dd = IBig::from(d);
            let (x, y) = pell_fundamental(dd.clone()).expect("nonsquare d > 1");
            assert_eq!(x.clone() * &x - &dd * y.clone() * &y, IBig::ONE, "d = {d}");
            if let Some((nx, ny)) = pell_negative(dd.clone()) {
                assert_eq!(
                    nx.clone() * &nx - &dd * ny.clone() * &ny,
                    -IBig::ONE,
                    "d = {d}"
                );
            }
        }
        // The degenerate radicands.
        assert_eq!(pell_fundamental(ibig!(0)), None);
        assert_eq!(pell_fundamental(ibig!(1)), None);
        assert_eq!(pell_fundamental(ibig!(4)), None);
        assert_eq!(pell_fundamental(ibig!(16)), None);
        assert_eq!(pell_fundamental(ibig!(-5)), None);
        assert_eq!(pell_negative(ibig!(1)), None);
        assert_eq!(pell_negative(ibig!(9)), None);
    }

    #[test]
    fn fundamental_is_minimal() {
        // No smaller positive y satisfies x² − d·y² = 1 than the reported one (scan the
        // finite range below it — the fundamental is minimal by theory, so the scan is a
        // second opinion, not a proof). Kept to radicands with small y; d = 61's
        // y = 226153980 would scan itself into oblivion.
        for d in [2i64, 3, 5, 6, 7, 13] {
            let (_, y) = pell_fundamental(IBig::from(d)).unwrap();
            let ymax = y.to_string().parse::<i64>().unwrap();
            for yy in 1..ymax {
                let xx2 = IBig::from(1 + d * yy * yy);
                let xx = xx2.clone().sqrt();
                if IBig::from(&xx * &xx) == xx2 {
                    panic!("d = {d}: smaller solution y = {yy} exists");
                }
            }
        }
    }
}
