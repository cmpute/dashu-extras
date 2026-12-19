//! Evaluation and composition — the seeded Horner primitive.
//!
//! [`Poly::eval_generic`] is an open-ended hook, not a trait: the
//! set of useful (coefficient, accumulator) pairs is combinatorial and orphan-rule-bound per
//! pair, so the caller supplies the accumulator seed and the coefficient-fold — `eval_at`
//! folds with `+=`, [`Poly::compose`] with [`Poly::add_scalar`], the Stage 16 ball evaluation
//! will fold with `Ball::add_int`. Operator bounds alone can never produce the initial
//! accumulator out of a coefficient; the seed and the hook are the design, not an accident.

use crate::poly::Poly;
use crate::ring::Ring;

/// Horner's rule over a coefficient slice, in the ring the context designates: the shared
/// kernel of [`Poly::eval_at`] (the ctx-free `Ctx = ()` spelling) and
/// [`PolyInCtx::eval`](crate::PolyInCtx::eval) (the ℤ/n handle threaded in) — the same
/// loop, `acc = acc·x + c` from the top coefficient down, in whatever ring the context
/// carries.
pub(crate) fn eval_kern<C: Ring>(coeffs: &[C], x: &C, ctx: &C::Ctx) -> C {
    let mut acc = C::zero_in(ctx);
    for c in coeffs.iter().rev() {
        acc *= x;
        acc += c;
    }
    acc
}

impl<C: Ring<Ctx = ()>> Poly<C> {
    /// Horner evaluation into any accumulator type `V`: a number, a ball, or another
    /// polynomial (polynomial substitution — what [`Poly::compose`](Poly::compose) is made of).
    ///
    /// `zero` seeds the accumulator, `x` is the evaluation point, and `add` folds one
    /// coefficient into the running value — the hook is where `C` becomes `V` (e.g.
    /// `|acc, c| { acc += c; acc }` for `V = C`). The zero polynomial returns the seed
    /// unchanged.
    pub fn eval_generic<V>(&self, x: &V, zero: V, mut add: impl FnMut(V, &C) -> V) -> V
    where
        V: for<'a> core::ops::Mul<&'a V, Output = V>,
    {
        debug_assert!(self.is_normal());
        let mut acc = zero;
        for c in self.coeffs.iter().rev() {
            acc = acc * x;
            acc = add(acc, c);
        }
        acc
    }

    /// Evaluation at a point of the coefficient ring: the `V == C` convenience of
    /// [`Poly::eval_generic`].
    pub fn eval_at(&self, x: &C) -> C {
        eval_kern(&self.coeffs, x, &())
    }

    /// The composition `self ∘ other` = `self(other(x))` — `eval_generic` with `V = Poly<C>`
    /// and the [`Poly::add_scalar`] fold. `compose(f, x) == f` and
    /// `deg(f ∘ g) == deg f · deg g` over an integral domain.
    pub fn compose(&self, other: &Self) -> Self {
        self.eval_generic(other, Self::new(), |acc, c| acc.add_scalar(c))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::IBig;
    use dashu_macros::{ibig, rbig};
    use dashu_ratio::RBig;

    use crate::poly::RatPoly;

    fn ip(c: &[i64]) -> Poly<IBig> {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    #[test]
    fn eval_at_homomorphisms() {
        // (f + g)(x) == f(x) + g(x) and (fg)(x) == f(x)·g(x) at integer points.
        let f = ip(&[1, -2, 1]); // (x − 1)²
        let g = ip(&[3, 1]);
        for x in [ibig!(-3), ibig!(0), ibig!(1), ibig!(2), ibig!(10)] {
            assert_eq!(
                f.add(&g).eval_at(&x),
                f.eval_at(&x) + g.eval_at(&x),
                "add at {x}"
            );
            assert_eq!(
                f.mul(&g).eval_at(&x),
                f.eval_at(&x) * g.eval_at(&x),
                "mul at {x}"
            );
        }

        // Rational points: f(1/2) with f = 2x² − 2x + 1 is 1/2.
        let fq: RatPoly = ip(&[1, -2, 2])
            .iter()
            .map(|c| RBig::from(c.clone()))
            .collect();
        assert_eq!(fq.eval_at(&rbig!(1 / 2)), rbig!(1 / 2));

        // Primitive points take the same monomorphized path.
        let p: Poly<i32> = vec![1, 2, 3].into_iter().collect();
        assert_eq!(p.eval_at(&2), 17);

        // The zero polynomial evaluates to zero; constants to themselves.
        assert!(Poly::<IBig>::zero().eval_at(&ibig!(99)).is_zero());
        assert_eq!(Poly::constant(ibig!(7)).eval_at(&ibig!(-5)), ibig!(7));
    }

    #[test]
    fn eval_generic_foreign_accumulator() {
        // A value type `Poly` knows nothing about: f64 accumulator over IBig coefficients.
        let f = ip(&[1, 0, 1]); // x² + 1
        let v = f.eval_generic(&0.1f64, 0.0, |acc, c| {
            acc + c.to_string().parse::<f64>().unwrap()
        });
        assert!((v - 1.01).abs() < 1e-12);
    }

    #[test]
    fn compose_degree_law_and_identity() {
        let f = ip(&[1, 2, 3]); // 3x² + 2x + 1
        let g = ip(&[0, 1]); // x
        assert_eq!(f.compose(&g), f); // f ∘ x = f
        assert_eq!(f.compose(&Poly::zero()), ip(&[1])); // f(0) = constant term
        assert_eq!(Poly::zero().compose(&g), Poly::zero());

        // deg(f ∘ g) = deg f · deg g, and (f ∘ g) ∘ h = f ∘ (g ∘ h).
        let h = ip(&[5, 0, 1]); // x² + 5
        assert_eq!(f.compose(&h).degree(), Some(4));
        assert_eq!(
            f.compose(&h),
            h.mul(&h)
                .mul_scalar(&ibig!(3))
                .add(&h.mul_scalar(&ibig!(2)))
                .add_scalar(&ibig!(1))
        );
        let k = ip(&[-1, 1]);
        assert_eq!(f.compose(&h).compose(&k), f.compose(&h.compose(&k)));

        // Hand-checked composition: (x² + 1) ∘ (x − 1) = x² − 2x + 2.
        assert_eq!(ip(&[1, 0, 1]).compose(&ip(&[-1, 1])), ip(&[2, -2, 1]));
    }

    #[test]
    fn eval_compose_via_generic_agrees() {
        // compose is eval_generic with V = Poly — cross-check against direct Horner over ℚ.
        let f = ip(&[4, 0, -1, 2]);
        let g = ip(&[1, 1]);
        let composed = f.compose(&g);
        let at = ibig!(3);
        assert_eq!(composed.eval_at(&at), f.eval_at(&g.eval_at(&at)));
    }
}
