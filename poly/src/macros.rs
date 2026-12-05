//! Construction macros.
//!
//! The crate's [`poly!`](crate::poly!) macro is a local `macro_rules!` (no new `dashu-macros`
//! arms, following the `dashu-ball` precedent); the primitive literals used alongside it (`ibig!`,
//! `rbig!`, …) come from the reused `dashu-macros` dependency.

/// Constructs a [`Poly`](crate::Poly) from an **ascending** coefficient list:
/// `poly![c0, c1, c2]` is `c0 + c1·x + c2·x²`.
///
/// Each element converts through [`Into`], and the coefficient type is inferred from context —
/// annotate the binding (`let f: IntPoly = poly![6, 7, 1];`) or use typed literals
/// (`poly![ibig!(6), ibig!(7), ibig!(1)]`); a bare `poly![1, 2]` without context does not have
/// enough information to pick a coefficient type. Trailing zeros are stripped like every
/// constructor does.
///
/// # Examples
///
/// ```
/// use dashu_int::IBig;
/// use dashu_macros::ibig;
/// use dashu_poly::{poly, IntPoly, RatPoly};
/// use dashu_ratio::RBig;
///
/// let f: IntPoly = poly![6, 7, 1]; // x² + 7x + 6
/// assert_eq!(f.degree(), Some(2));
///
/// let g = poly![ibig!(1), ibig!(6)]; // x + 6, inferred from the literals
/// assert_eq!(g, IntPoly::from_vec(vec![ibig!(1), ibig!(6)]));
///
/// let z: RatPoly = poly![]; // the zero polynomial
/// assert!(z.is_zero());
/// assert_eq!(z, poly![RBig::ZERO]);
/// ```
#[macro_export]
macro_rules! poly {
    () => {
        $crate::Poly::new()
    };
    ($($c:expr),+ $(,)?) => {
        $crate::Poly::from_iter([$(::core::convert::Into::into($c)),+])
    };
}

#[cfg(test)]
mod tests {
    use dashu_int::IBig;
    use dashu_macros::ibig;
    use dashu_ratio::RBig;

    use crate::{IntPoly, RatPoly};

    #[test]
    fn poly_macro_empty_and_zero() {
        let z: IntPoly = crate::poly![];
        assert!(z.is_zero());
        assert_eq!(z, IntPoly::zero());
    }

    #[test]
    fn poly_macro_normalizes() {
        let f: IntPoly = crate::poly![1, 0, 0];
        assert_eq!(f, crate::poly![1]);
        let g: IntPoly = crate::poly![0, 0,];
        assert!(g.is_zero());
    }

    #[test]
    fn poly_macro_converts_elements() {
        // Machine-integer literals lift to IBig through Into, inferred from the binding.
        let f: IntPoly = crate::poly![6, 7, 1];
        assert_eq!(f.coeffs(), &[ibig!(6), ibig!(7), ibig!(1)]);

        // Typed literals determine the coefficient type on their own.
        let g = crate::poly![ibig!(-2), ibig!(0), ibig!(1)];
        let expected: IntPoly = g.clone();
        assert_eq!(expected.degree(), Some(2));

        // Mixed exact rationals.
        let h: RatPoly = crate::poly![RBig::from(1), 2, 3];
        assert_eq!(h.coeffs(), &[RBig::from(1), RBig::from(2), RBig::from(3)]);
    }

    #[test]
    fn poly_macro_trailing_comma() {
        let f: IntPoly = crate::poly![1, 2,];
        assert_eq!(f, crate::poly![1, 2]);
        assert_eq!(f[1], IBig::from(2));
    }
}
