//! Tier-trait impls for dashu's coefficient types.
//!
//! Foreign trait on foreign type is forbidden, but these are *local* traits on foreign types —
//! always legal. The exact-tier impls (`IBig`/`RBig`/`Relaxed`/primitives) predate Stage 9;
//! the modular backends arrive with it: `Reduced` (Barrett) and `Montgomery` are `Ring +
//! TryField` and nothing more, exactly the marker design — `IntegralDomain` would be a lie for
//! composite moduli, and dashu-int exposes no primality test, so ℤ/p algorithms probe
//! [`TryField::inv_in`] and fail with [`NonInvertible`](super::NonInvertible) instead of
//! relying on `Div`'s panic.
//!
//! The operator matrix of both backends (dashu-int macro-generates it with *elided* reference
//! lifetimes — a fresh lifetime parameter per impl) is what satisfies the `Ring` supertraits'
//! higher-ranked forms: an explicitly-named shared lifetime would not (`for<'x> AddAssign<&'x
//! Self>` needs the reference lifetime free, not tied to `Self`'s parameter).

use dashu_base::{DivExact, Gcd};
use dashu_cmplx::CBig;
use dashu_float::FBig;
use dashu_float::round::Round;
use dashu_int::fast_div::ConstDivisor;
use dashu_int::modular::Reduced;
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::{IBig, UBig, Word};
use dashu_ratio::{RBig, Relaxed};

use super::{ApproxField, ExactDiv, Field, GcdRing, IntegralDomain, Ring, TryField};

impl Ring for IBig {
    type Ctx = ();

    #[inline]
    fn zero_in(_: &()) -> Self {
        Self::ZERO
    }
    #[inline]
    fn one_in(_: &()) -> Self {
        Self::ONE
    }

    #[inline]
    fn is_zero(&self) -> bool {
        IBig::is_zero(self)
    }
    #[inline]
    fn is_one(&self) -> bool {
        IBig::is_one(self)
    }

    #[inline]
    fn kron_mul_in(a: &[Self], b: &[Self], _: &()) -> Option<Vec<Self>> {
        crate::kronecker::kron_mul(a, b)
    }
}
impl IntegralDomain for IBig {}

impl Ring for RBig {
    type Ctx = ();

    #[inline]
    fn zero_in(_: &()) -> Self {
        Self::ZERO
    }
    #[inline]
    fn one_in(_: &()) -> Self {
        Self::ONE
    }

    #[inline]
    fn is_zero(&self) -> bool {
        RBig::is_zero(self)
    }
    #[inline]
    fn is_one(&self) -> bool {
        RBig::is_one(self)
    }
}
impl IntegralDomain for RBig {}

impl Ring for Relaxed {
    type Ctx = ();

    #[inline]
    fn zero_in(_: &()) -> Self {
        Self::ZERO
    }
    #[inline]
    fn one_in(_: &()) -> Self {
        Self::ONE
    }

    #[inline]
    fn is_zero(&self) -> bool {
        Relaxed::is_zero(self)
    }
    #[inline]
    fn is_one(&self) -> bool {
        Relaxed::is_one(self)
    }
}
impl IntegralDomain for Relaxed {}

macro_rules! impl_ring_for_int_primitives {
    ($($t:ty),* $(,)?) => {$(
        impl Ring for $t {
            type Ctx = ();

            #[inline]
            fn zero_in(_: &()) -> Self {
                0
            }
            #[inline]
            fn one_in(_: &()) -> Self {
                1
            }

            #[inline]
            fn is_zero(&self) -> bool {
                *self == 0
            }
            #[inline]
            fn is_one(&self) -> bool {
                *self == 1
            }
        }
        impl IntegralDomain for $t {}
    )*};
}
impl_ring_for_int_primitives!(i8, i16, i32, i64, i128, isize);

impl Field for RBig {}
impl Field for Relaxed {}

impl GcdRing for RBig {
    fn gcd(&self, rhs: &Self) -> Self {
        // gcd(a/b, c/d) = gcd(a·d, c·b)/(b·d), canonicalized by RBig's
        // own division; non-negative because the integer gcd is.
        if self.is_zero() && rhs.is_zero() {
            return Self::ZERO;
        }
        let num = GcdRing::gcd(
            &(self.numerator() * IBig::from(rhs.denominator().clone())),
            &(rhs.numerator() * IBig::from(self.denominator().clone())),
        );
        RBig::from(num) / RBig::from(self.denominator() * rhs.denominator())
    }
}

impl GcdRing for Relaxed {
    fn gcd(&self, rhs: &Self) -> Self {
        // The Relaxed twin runs the RBig formula on canonicalized inputs — the result is
        // value-canonical even though the stored form need not be reduced.
        let g = GcdRing::gcd(&self.clone().canonicalize(), &rhs.clone().canonicalize());
        Self::from_parts(g.numerator().clone(), g.denominator().clone())
    }
}

impl ExactDiv for IBig {
    fn exact_div(&self, rhs: &Self) -> Self {
        // dashu-int's Hensel exact division: `None` exactly when `rhs` does not divide `self`.
        DivExact::div_exact(self.clone(), rhs.clone(), &())
            .expect("ExactDiv: the divisor must divide self")
    }
}

impl ExactDiv for RBig {
    fn exact_div(&self, rhs: &Self) -> Self {
        self.clone() / rhs
    }
}

impl ExactDiv for Relaxed {
    fn exact_div(&self, rhs: &Self) -> Self {
        self.clone() / rhs
    }
}

impl GcdRing for IBig {
    fn gcd(&self, rhs: &Self) -> Self {
        // dashu's Gcd outputs the UBig magnitude (non-negative) and panics on gcd(0, 0);
        // this crate's convention is the signed type with a non-negative canonical value
        // and gcd(0, 0) == 0.
        if self.is_zero() && rhs.is_zero() {
            Self::ZERO
        } else {
            IBig::from(Gcd::gcd(self, rhs))
        }
    }
}

macro_rules! impl_gcd_for_int_primitives {
    ($($t:ty),* $(,)?) => {$(
        impl GcdRing for $t {
            fn gcd(&self, rhs: &Self) -> Self {
                // Euclid on the magnitudes; non-negative output, gcd(0, 0) == 0.
                if *self == 0 && *rhs == 0 {
                    return 0;
                }
                let mut a = self.unsigned_abs();
                let mut b = rhs.unsigned_abs();
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                a as $t
            }
        }
        impl TryField for $t {
            fn inv_in(x: &Self, _: &()) -> Option<Self> {
                // The only units of ℤ are ±1 (and their primitive images).
                match *x {
                    1 => Some(1),
                    -1 => Some(-1),
                    _ => None,
                }
            }
        }
        impl ExactDiv for $t {
            fn exact_div(&self, rhs: &Self) -> Self {
                let q = self / rhs;
                debug_assert!(self % rhs == 0, "ExactDiv: {self} not divisible by {rhs}");
                q
            }
        }
    )*};
}
impl_gcd_for_int_primitives!(i8, i16, i32, i64, i128, isize);

impl TryField for IBig {
    fn inv_in(x: &Self, _: &()) -> Option<Self> {
        // The units of ℤ are exactly ±1.
        if x.is_one() {
            Some(Self::ONE)
        } else if *x == Self::NEG_ONE {
            Some(Self::NEG_ONE)
        } else {
            None
        }
    }
}

impl<'a> Ring for Reduced<'a> {
    type Ctx = &'a ConstDivisor;

    #[inline]
    fn zero_in(ctx: &Self::Ctx) -> Self {
        (*ctx).reduce(0u8)
    }
    #[inline]
    fn one_in(ctx: &Self::Ctx) -> Self {
        (*ctx).reduce(1u8)
    }

    #[inline]
    fn is_zero(&self) -> bool {
        // dashu-int's inherent probe: zero is its own reduced form, so the stored
        // representation is checked directly — no residue round-trip.
        Reduced::is_zero(self)
    }
    #[inline]
    fn is_one(&self) -> bool {
        // The identity needs the modulus (upstream ships no probe — `ctx.reduce(1)` is
        // the way to build one), so this still pays one residue computation; a hot loop
        // should hoist `ctx.reduce(1)` and compare the elements directly.
        self.residue() == UBig::from(1u8)
    }

    #[inline]
    fn kron_mul_in(a: &[Self], b: &[Self], ctx: &Self::Ctx) -> Option<Vec<Self>> {
        crate::kronecker_mod::kron_mul_mod(a, b, |c| c.residue(), |v| (*ctx).reduce(v))
    }
}

impl<'a> TryField for Reduced<'a> {
    #[inline]
    fn inv_in(x: &Self, _ctx: &Self::Ctx) -> Option<Self> {
        x.inv()
    }
}

impl<'a> Ring for Montgomery<'a> {
    type Ctx = &'a MontgomeryRepr;

    #[inline]
    fn zero_in(ctx: &Self::Ctx) -> Self {
        (*ctx).reduce(0u8)
    }
    #[inline]
    fn one_in(ctx: &Self::Ctx) -> Self {
        (*ctx).reduce(1u8)
    }

    #[inline]
    fn is_zero(&self) -> bool {
        // dashu-int's inherent probe: zero is its own Montgomery form (no reduction
        // needed), so the stored representation is checked directly.
        Montgomery::is_zero(self)
    }
    #[inline]
    fn is_one(&self) -> bool {
        // Same story as `Reduced::is_one` above: one residue computation, and a hot
        // loop should hoist `ctx.reduce(1)` and compare the elements directly.
        self.residue() == UBig::from(1u8)
    }

    #[inline]
    fn kron_mul_in(a: &[Self], b: &[Self], ctx: &Self::Ctx) -> Option<Vec<Self>> {
        crate::kronecker_mod::kron_mul_mod(a, b, |c| c.residue(), |v| (*ctx).reduce(v))
    }
}

impl<'a> TryField for Montgomery<'a> {
    #[inline]
    fn inv_in(x: &Self, _ctx: &Self::Ctx) -> Option<Self> {
        x.inv()
    }
}

// ---------------------------------------------------------------------------
// The approximate tier (Stage 17): rounding arithmetic — Ring + ApproxField only.
// ---------------------------------------------------------------------------

impl<R: Round, const B: Word> Ring for FBig<R, B> {
    type Ctx = ();

    #[inline]
    fn zero_in(_: &()) -> Self {
        Self::ZERO
    }
    #[inline]
    fn one_in(_: &()) -> Self {
        Self::ONE
    }

    #[inline]
    fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }
    #[inline]
    fn is_one(&self) -> bool {
        *self == Self::ONE
    }
}

impl<R: Round, const B: Word> ApproxField for FBig<R, B> {}

impl<R: Round, const B: Word> Ring for CBig<R, B> {
    type Ctx = ();

    #[inline]
    fn zero_in(_: &()) -> Self {
        Self::ZERO
    }
    #[inline]
    fn one_in(_: &()) -> Self {
        Self::ONE
    }

    #[inline]
    fn is_zero(&self) -> bool {
        CBig::is_zero(self)
    }
    #[inline]
    fn is_one(&self) -> bool {
        *self == Self::ONE
    }
}

impl<R: Round, const B: Word> ApproxField for CBig<R, B> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::{One, Zero};
    use dashu_macros::{ibig, rbig};

    #[test]
    fn tier0_zero_one_derived_from_ring() {
        // Tier 0 is the blanket over Ring<Ctx = ()>, so the associated consts and the traits
        // must agree on every implemented coefficient.
        assert_eq!(IBig::zero(), IBig::ZERO);
        assert_eq!(IBig::one(), IBig::ONE);
        assert_eq!(RBig::zero(), RBig::ZERO);
        assert_eq!(RBig::one(), RBig::ONE);
        assert_eq!(Relaxed::zero(), Relaxed::ZERO);
        assert_eq!(Relaxed::one(), Relaxed::ONE);
        assert_eq!(i32::zero(), 0);
        assert_eq!(i32::one(), 1);
        assert_eq!(i128::one(), 1);
    }

    #[test]
    fn ring_predicates() {
        assert!(IBig::ZERO.is_zero());
        assert!(!ibig!(-7).is_zero());
        assert!(ibig!(1).is_one());
        assert!(!ibig!(-1).is_one());
        assert!(!rbig!(22 / 7).is_one());

        // Relaxed::is_zero is numerator-only (0/5 counts as zero) — sound for the ring test.
        let unreduced_zero = Relaxed::from_parts(ibig!(0), 5u32.into());
        assert!(unreduced_zero.is_zero());
    }

    #[test]
    fn ring_supertrait_ops_compose() {
        // The kernel idioms the higher-ranked supertraits exist for: assign-from-reference and
        // owned-times-reference products.
        fn kernel_product<C: Ring>(a: &C, b: &C, acc: &mut C) {
            *acc += a.clone() * b;
            *acc -= a;
            *acc += a.clone() * b;
        }
        let mut acc = ibig!(10);
        kernel_product(&ibig!(6), &ibig!(7), &mut acc);
        assert_eq!(acc, ibig!(88)); // 10 + 42 − 6 + 42

        let mut r = rbig!(1 / 2);
        kernel_product(&rbig!(1 / 3), &rbig!(3 / 4), &mut r);
        assert_eq!(r, rbig!(2 / 3)); // 1/2 + 1/4 − 1/3 + 1/4

        let mut i = 10i64;
        kernel_product(&6i64, &7i64, &mut i);
        assert_eq!(i, 88);
    }

    #[test]
    fn field_impls_compute() {
        fn reciprocal<F: Field>(x: &F) -> F {
            x.clone().inv()
        }
        assert_eq!(reciprocal(&rbig!(3 / 4)), rbig!(4 / 3));
        assert_eq!(
            reciprocal(&Relaxed::from_parts(ibig!(3), 4u8.into())),
            Relaxed::from_parts(ibig!(4), 3u8.into())
        );

        // The higher-ranked Div<&Self> supertrait — the division kernels' form.
        fn ratio<F: Field>(a: &F, b: &F) -> F {
            a.clone() / b
        }
        assert_eq!(ratio(&rbig!(3 / 4), &rbig!(1 / 2)), rbig!(3 / 2));
    }

    #[test]
    fn gcd_is_positive_canonical() {
        assert_eq!(GcdRing::gcd(&ibig!(6), &ibig!(4)), ibig!(2));
        assert_eq!(GcdRing::gcd(&ibig!(-6), &ibig!(4)), ibig!(2));
        assert_eq!(GcdRing::gcd(&ibig!(-6), &ibig!(-4)), ibig!(2));
        assert_eq!(GcdRing::gcd(&ibig!(7), &ibig!(0)), ibig!(7));
        assert_eq!(GcdRing::gcd(&ibig!(-7), &ibig!(0)), ibig!(7));
        // dashu's Gcd panics on gcd(0, 0); the crate convention returns 0 instead.
        assert_eq!(GcdRing::gcd(&ibig!(0), &ibig!(0)), ibig!(0));
        assert_eq!(GcdRing::gcd(&0i32, &0i32), 0);
        assert_eq!(GcdRing::gcd(&-6i64, &4i64), 2);
        assert_eq!(GcdRing::gcd(&12i8, &18i8), 6);
    }

    #[test]
    fn tryfield_probes_units() {
        // ℤ: only ±1 are invertible.
        assert_eq!(TryField::inv_in(&ibig!(1), &()), Some(ibig!(1)));
        assert_eq!(TryField::inv_in(&ibig!(-1), &()), Some(ibig!(-1)));
        assert_eq!(TryField::inv_in(&ibig!(2), &()), None);
        assert_eq!(TryField::inv_in(&2i32, &()), None);

        // Every Field is a total TryField through the blanket impl (inverting zero still
        // panics, exactly like Inverse::inv — division algorithms only invert nonzero
        // leading coefficients).
        assert_eq!(
            TryField::inv_in(&dashu_ratio::RBig::from(2), &()),
            Some(dashu_macros::rbig!(1 / 2))
        );
    }
}
