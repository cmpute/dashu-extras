//! Operator overloads for [`Ball`](crate::Ball) and [`CBall`](crate::CBall):
//! `Add`/`Sub`/`Mul`/`Div`/`Neg` with the full by-value/by-reference matrix.
//!
//! With no stored precision, the operator default is the **max of the two operands' midpoint
//! bit-lengths** — "keep the precision you already have". It preserves precision
//! through arithmetic chains and never grows unboundedly. Transcendentals have no operator and
//! take an explicit `prec`.

use crate::ball::Ball;
use crate::cball::CBall;
use core::ops::{Add, Div, Mul, Neg, Sub};

/// `Ball` refers to itself — lets one generic `impl<T: AsRef<Ball>> Op<T>` cover both `&Ball` and
/// `Ball` right operands (the blanket `impl<T: AsRef<U>> AsRef<U> for &T` covers `&Ball`).
impl AsRef<Ball> for Ball {
    #[inline]
    fn as_ref(&self) -> &Ball {
        self
    }
}

/// Likewise for [`CBall`].
impl AsRef<CBall> for CBall {
    #[inline]
    fn as_ref(&self) -> &CBall {
        self
    }
}

/// The operator-default precision for `Ball`: the larger of the two operands' midpoint
/// bit-lengths (0 ⇒ unlimited, i.e. exact).
fn default_prec(a: &Ball, b: &Ball) -> usize {
    a.bits().max(b.bits())
}

/// The operator-default precision for [`CBall`] — the same formula over the complex balls'
/// [`CBall::bits`] (the max over all four axes).
fn default_prec_c(a: &CBall, b: &CBall) -> usize {
    a.bits().max(b.bits())
}

/// Implement a binary operator for both `&$ty` and `$ty` left operands, accepting either `&$ty`
/// or `$ty` on the right.
macro_rules! impl_binop {
    ($ty:ident, $default:ident, $trait:ident, $method:ident, $inherent:ident) => {
        impl<T: AsRef<$ty>> $trait<T> for &$ty {
            type Output = $ty;
            #[inline]
            fn $method(self, rhs: T) -> $ty {
                let rhs = rhs.as_ref();
                $ty::$inherent(self, rhs, $default(self, rhs))
            }
        }
        impl<T: AsRef<$ty>> $trait<T> for $ty {
            type Output = $ty;
            #[inline]
            fn $method(self, rhs: T) -> $ty {
                let rhs = rhs.as_ref();
                $ty::$inherent(&self, rhs, $default(&self, rhs))
            }
        }
    };
}

impl_binop!(Ball, default_prec, Add, add, add);
impl_binop!(Ball, default_prec, Sub, sub, sub);
impl_binop!(Ball, default_prec, Mul, mul, mul);
impl_binop!(Ball, default_prec, Div, div, div);

impl_binop!(CBall, default_prec_c, Add, add, add);
impl_binop!(CBall, default_prec_c, Sub, sub, sub);
impl_binop!(CBall, default_prec_c, Mul, mul, mul);
impl_binop!(CBall, default_prec_c, Div, div, div);

impl Neg for &Ball {
    type Output = Ball;
    #[inline]
    fn neg(self) -> Ball {
        Ball::neg(self)
    }
}
impl Neg for Ball {
    type Output = Ball;
    #[inline]
    fn neg(self) -> Ball {
        Ball::neg(&self)
    }
}

impl Neg for &CBall {
    type Output = CBall;
    #[inline]
    fn neg(self) -> CBall {
        CBall::neg(self)
    }
}
impl Neg for CBall {
    type Output = CBall;
    #[inline]
    fn neg(self) -> CBall {
        CBall::neg(&self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;

    fn iball(n: i64) -> Ball {
        Ball::from_int(IBig::from(n))
    }

    #[test]
    fn operators_basic() {
        assert!((&iball(3) + &iball(4)).contains(&iball(7)));
        assert!((&iball(10) - &iball(3)).contains(&iball(7)));
        assert!((&iball(6) * &iball(7)).contains(&iball(42)));
        assert!((&iball(6) / &iball(2)).contains(&iball(3)));
        assert!((-&iball(5)).contains(&iball(-5)));
    }

    #[test]
    fn operator_ref_value_matrix() {
        // all four by-ref/by-value combos compile and agree
        let a = iball(2);
        let b = iball(3);
        assert!((&a + &b).contains(&iball(5)));
        assert!((a.clone() + &b).contains(&iball(5)));
        assert!((&a + b.clone()).contains(&iball(5)));
        assert!((a + b).contains(&iball(5)));
    }

    #[test]
    fn default_prec_keeps_input_precision() {
        // 2^40 + 1 (a 41-bit integer) via the operator keeps its bits: result is exact
        let big = Ball::from_int(IBig::from(1i64 << 40) + IBig::from(1));
        let sum = &big + &iball(1);
        assert!(sum.contains(&Ball::from_int(IBig::from(1i64 << 40) + IBig::from(2))));
    }
}

#[cfg(test)]
mod cball_tests {
    use crate::cball::CBall;
    use crate::cball::fixtures::icb;
    use dashu_int::IBig;
    use dashu_macros::ibig;

    fn iball_c(n: i64) -> crate::Ball {
        crate::Ball::from_int(IBig::from(n))
    }

    #[test]
    fn cball_operators_basic() {
        assert!((&icb(3, 4) + &icb(1, -1)).contains(&icb(4, 3)));
        assert!((&icb(3, 4) - &icb(1, -1)).contains(&icb(2, 5)));
        assert!((&icb(3, 4) * &icb(3, -4)).contains(&icb(25, 0)));
        assert!((&icb(6, 0) / &icb(2, 0)).contains(&icb(3, 0)));
        assert!((-&icb(3, 4)).contains(&icb(-3, -4)));
        // i² via operators: CBall::I * CBall::I
        assert!((&CBall::I * &CBall::I).contains(&icb(-1, 0)));
    }

    #[test]
    fn cball_operator_ref_value_matrix() {
        let a = icb(2, 3);
        let b = icb(4, 5);
        assert!((&a + &b).contains(&icb(6, 8)));
        assert!((a.clone() + &b).contains(&icb(6, 8)));
        assert!((&a + b.clone()).contains(&icb(6, 8)));
        assert!((a + b).contains(&icb(6, 8)));
    }

    #[test]
    fn cball_default_prec_keeps_input_precision() {
        // a 41-bit real axis operand stays exact through the operator
        let big = CBall::from_re(crate::Ball::from_int(
            IBig::from(1i64 << 40) + IBig::from(1),
        ));
        let sum = &big + &CBall::from_re(iball_c(1));
        assert!(sum.contains(&CBall::from_re(crate::Ball::from_int(
            ibig!(1) * IBig::from(1i64 << 40) + IBig::from(2)
        ))));
    }
}
