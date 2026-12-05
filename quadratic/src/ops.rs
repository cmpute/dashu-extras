//! Operator overloads for the surd types ([`QuadraticSurd`] and
//! [`ComplexQuadraticSurd`]): `Neg`/`Add`/`Sub`/`Mul`/`Div` with the full
//! by-value/by-reference matrix (the `dashu-int` precedent).
//!
//! Each operator forwards to the shared reference kernels; arithmetic is total within the
//! common field and panics across mixed irrational fields ("one value, one field").

use crate::csurd::ComplexQuadraticSurd;
use crate::kernel::SurdKernels;
use crate::surd::QuadraticSurd;
use core::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// `QuadraticSurd` refers to itself — one generic `impl<T: AsRef<QuadraticSurd>> Op<T>` covers
/// both `&QuadraticSurd` and `QuadraticSurd` right operands (the blanket
/// `impl<T: AsRef<U>> AsRef<U> for &T` covers the reference case).
impl AsRef<QuadraticSurd> for QuadraticSurd {
    #[inline]
    fn as_ref(&self) -> &QuadraticSurd {
        self
    }
}

/// Implement a binary operator for both `&$ty` and `$ty` left operands, accepting
/// either form on the right (each type's `AsRef` self-impl makes the reference operand
/// work through the blanket `impl<T: AsRef<U>> AsRef<U> for &T`).
macro_rules! impl_binop_for {
    ($ty:ty, $trait:ident, $method:ident, $kernel:ident) => {
        impl<T: AsRef<$ty>> $trait<T> for &$ty {
            type Output = $ty;
            #[inline]
            fn $method(self, rhs: T) -> $ty {
                self.$kernel(rhs.as_ref())
            }
        }
        impl<T: AsRef<$ty>> $trait<T> for $ty {
            type Output = $ty;
            #[inline]
            fn $method(self, rhs: T) -> $ty {
                self.$kernel(rhs.as_ref())
            }
        }
    };
}

impl_binop_for!(QuadraticSurd, Add, add, add_ref);
impl_binop_for!(QuadraticSurd, Sub, sub, sub_ref);
impl_binop_for!(QuadraticSurd, Mul, mul, mul_ref);
impl_binop_for!(QuadraticSurd, Div, div, div_ref);
impl_binop_for!(ComplexQuadraticSurd, Add, add, add_ref);
impl_binop_for!(ComplexQuadraticSurd, Sub, sub, sub_ref);
impl_binop_for!(ComplexQuadraticSurd, Mul, mul, mul_ref);
impl_binop_for!(ComplexQuadraticSurd, Div, div, div_ref);

/// The compound-assign forms (the `Ring` tier's supertraits — and generally useful):
/// one generic impl per operator covers both owned and reference right operands.
macro_rules! impl_assign_for {
    ($ty:ty, $trait:ident, $method:ident, $kernel:ident) => {
        impl<T: AsRef<$ty>> $trait<T> for $ty {
            #[inline]
            fn $method(&mut self, rhs: T) {
                *self = self.$kernel(rhs.as_ref());
            }
        }
    };
}

impl_assign_for!(QuadraticSurd, AddAssign, add_assign, add_ref);
impl_assign_for!(QuadraticSurd, SubAssign, sub_assign, sub_ref);
impl_assign_for!(QuadraticSurd, MulAssign, mul_assign, mul_ref);
impl_assign_for!(ComplexQuadraticSurd, AddAssign, add_assign, add_ref);
impl_assign_for!(ComplexQuadraticSurd, SubAssign, sub_assign, sub_ref);
impl_assign_for!(ComplexQuadraticSurd, MulAssign, mul_assign, mul_ref);

impl Neg for QuadraticSurd {
    type Output = QuadraticSurd;
    #[inline]
    fn neg(self) -> QuadraticSurd {
        self.neg_ref()
    }
}

impl Neg for &QuadraticSurd {
    type Output = QuadraticSurd;
    #[inline]
    fn neg(self) -> QuadraticSurd {
        self.neg_ref()
    }
}

impl Neg for ComplexQuadraticSurd {
    type Output = ComplexQuadraticSurd;
    #[inline]
    fn neg(self) -> ComplexQuadraticSurd {
        self.neg_ref()
    }
}

impl Neg for &ComplexQuadraticSurd {
    type Output = ComplexQuadraticSurd;
    #[inline]
    fn neg(self) -> ComplexQuadraticSurd {
        self.neg_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::ibig;

    /// The matrix: every operator accepts both operand forms on both sides.
    #[test]
    fn ref_value_matrix() {
        let a = QuadraticSurd::sqrt_part(2);
        let b = QuadraticSurd::new(1, 1, 2, 1);
        let (x, y) = (a.clone(), b.clone());

        assert_eq!(&a + &b, &a + b.clone());
        assert_eq!(a.clone() + &b, a.clone() + b.clone());
        assert_eq!(x.clone() - &y, x.clone() - y.clone());
        assert_eq!(&x * &y, x.clone() * y.clone());
        assert_eq!(&x / &y, x.clone() / y.clone());
        assert_eq!(-&a, -a.clone());
        assert_eq!(
            &a + &b,
            QuadraticSurd::new_squarefree(ibig!(1), ibig!(2), ibig!(2), ibig!(1))
        );
    }
}
