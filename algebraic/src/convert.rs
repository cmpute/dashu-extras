//! Integer parts: floor, ceiling, truncation — exact.

use dashu_base::Sign;
use dashu_int::IBig;

use crate::number::RealAlgebraic;

impl RealAlgebraic {
    /// The greatest integer ≤ the value (exact; dashu-poly's kernel on the isolating
    /// interval, worked on a local copy).
    pub fn to_integer_floor(&self) -> IBig {
        let mut iv = (self.lo.clone(), self.hi.clone());
        self.poly.floor(&mut iv)
    }

    /// The least integer ≥ the value (exact).
    pub fn to_integer_ceil(&self) -> IBig {
        let mut iv = (self.lo.clone(), self.hi.clone());
        self.poly.ceil(&mut iv)
    }

    /// The integer part toward zero: `floor` for nonnegative values, `ceil` for
    /// negative ones (exact).
    pub fn to_integer_trunc(&self) -> IBig {
        if self.sign() == Sign::Negative {
            self.to_integer_ceil()
        } else {
            self.to_integer_floor()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::rbig;
    use dashu_poly::IntPoly;

    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    #[test]
    fn integer_parts_of_classics() {
        // √2 ≈ 1.414 and −√2.
        let f = ip(&[-2, 0, 1]);
        let pos = RealAlgebraic::root_of(&f, 1).unwrap();
        let neg = RealAlgebraic::root_of(&f, 0).unwrap();
        assert_eq!(pos.to_integer_floor(), IBig::from(1));
        assert_eq!(pos.to_integer_ceil(), IBig::from(2));
        assert_eq!(pos.to_integer_trunc(), IBig::from(1));
        assert_eq!(neg.to_integer_floor(), IBig::from(-2));
        assert_eq!(neg.to_integer_ceil(), IBig::from(-1));
        assert_eq!(neg.to_integer_trunc(), IBig::from(-1));

        // φ ≈ 1.618, its conjugate ≈ −0.618, 10^(1/3) ≈ 2.154, 2^(1/4) ≈ 1.189.
        let phi = RealAlgebraic::root_of(&ip(&[-1, -1, 1]), 1).unwrap();
        assert_eq!(phi.to_integer_floor(), IBig::from(1));
        assert_eq!(phi.to_integer_ceil(), IBig::from(2));
        let psi = RealAlgebraic::root_of(&ip(&[-1, -1, 1]), 0).unwrap();
        assert_eq!(psi.to_integer_floor(), IBig::from(-1));
        assert_eq!(psi.to_integer_ceil(), IBig::ZERO);
        assert_eq!(psi.to_integer_trunc(), IBig::ZERO);
        let cbrt = RealAlgebraic::root_of(&ip(&[-10, 0, 0, 1]), 0).unwrap();
        assert_eq!(cbrt.to_integer_floor(), IBig::from(2));
        assert_eq!(cbrt.to_integer_ceil(), IBig::from(3));
        let r4 = RealAlgebraic::root_of(&ip(&[-2, 0, 0, 0, 1]), 1).unwrap();
        assert_eq!(r4.to_integer_floor(), IBig::ONE);
    }

    #[test]
    fn integer_parts_of_rationals_and_integers() {
        let q = RealAlgebraic::from(rbig!(7 / 4));
        assert_eq!(q.to_integer_floor(), IBig::from(1));
        assert_eq!(q.to_integer_ceil(), IBig::from(2));
        assert_eq!(q.to_integer_trunc(), IBig::from(1));
        let nq = RealAlgebraic::from(rbig!(-7 / 4));
        assert_eq!(nq.to_integer_floor(), IBig::from(-2));
        assert_eq!(nq.to_integer_ceil(), IBig::from(-1));
        assert_eq!(nq.to_integer_trunc(), IBig::from(-1));
        // Integers collapse.
        let z = RealAlgebraic::from(-3);
        assert_eq!(z.to_integer_floor(), IBig::from(-3));
        assert_eq!(z.to_integer_ceil(), IBig::from(-3));
        assert_eq!(z.to_integer_trunc(), IBig::from(-3));
        let big = RealAlgebraic::from(&(IBig::from(10).pow(30) + &IBig::from(7)));
        assert_eq!(
            big.to_integer_floor(),
            IBig::from(10).pow(30) + IBig::from(7)
        );
    }

    #[test]
    fn integer_parts_near_boundaries() {
        // Values within 10^−6 of an integer must still decide the right side.
        let a = RealAlgebraic::from(rbig!(999999 / 1000000));
        assert_eq!(a.to_integer_floor(), IBig::ZERO);
        assert_eq!(a.to_integer_ceil(), IBig::ONE);
        let b = RealAlgebraic::from(rbig!(-999999 / 1000000));
        assert_eq!(b.to_integer_floor(), IBig::from(-1));
        assert_eq!(b.to_integer_ceil(), IBig::ZERO);
        assert_eq!(b.to_integer_trunc(), IBig::ZERO);
    }
}
