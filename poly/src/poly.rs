//! The dense univariate polynomial type: storage, invariant, construction, accessors.
//!
//! [`Poly<C>`](Poly) stores its coefficients in a [`SmallVec`] buffer in **ascending** order
//! (`coeffs[i]` is the coefficient of `x^i`), inline up to
//! [`POLY_INLINE_CAP`](crate::POLY_INLINE_CAP) coefficients and spilling to the heap beyond —
//! small polynomials never touch the allocator, the buffer discipline bignum libraries
//! standardize on for the low-degree regime.
//!
//! # Normalization invariant
//!
//! `coeffs.is_empty()` (the zero polynomial) **or** the last coefficient is nonzero. All
//! constructors and mutating operations restore this invariant eagerly (normalize after
//! every operation — *required*, not hygiene: over
//! non-integral-domain coefficients such as ℤ/n a product can silently shorten, and a stored
//! trailing zero would corrupt `degree`-driven logic), and every public arithmetic method
//! asserts it in debug builds. Consequences: `degree() == len − 1`, the representation is
//! unique, and `PartialEq`/`Hash` are the algebraic ones.
//!
//! The invariant is enforced *structurally*: no public `from_vec_unchecked`, no `iter_mut()`, no
//! `coeffs_mut()` — a borrowed mutable write could not re-normalize. Single-coefficient
//! mutation goes through [`Poly::set_coefficient`].
//!
//! [`SmallVec`]: smallvec::SmallVec

use core::ops::Index;
use core::slice;
use dashu_int::IBig;
use dashu_ratio::RBig;
use smallvec::SmallVec;

use crate::POLY_INLINE_CAP;
use crate::ring::Ring;

/// The coefficient buffer kernels build their results in — the same buffer type [`Poly`]
/// stores, so short kernel results are returned without a heap round-trip.
pub(crate) type CoeffBuf<C> = SmallVec<[C; POLY_INLINE_CAP]>;

/// A dense univariate polynomial over coefficients `C`, stored in **ascending** order:
/// `coeffs[i]` is the coefficient of `x^i`.
///
/// The type has no coefficient bound: the structural surface below is pure storage and access.
/// Algebraic construction (normalization, zero-padding, `one`) needs [`Ring`] and lives in the
/// bounded impls; arithmetic arrives with Stage 2–3.
///
/// # Examples
///
/// ```
/// use dashu_int::IBig;
/// use dashu_poly::{poly, IntPoly};
///
/// // x² + 7x + 6 — ascending list, so coeffs[2] is the x² term.
/// let f: IntPoly = poly![6, 7, 1];
/// assert_eq!(f.degree(), Some(2));
/// assert_eq!(f.lc(), Some(&IBig::from(1)));
/// assert_eq!(f.const_term(), Some(&IBig::from(6)));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Poly<C> {
    pub(crate) coeffs: CoeffBuf<C>,
}

impl<C> Poly<C> {
    /// The zero polynomial (an empty coefficient buffer).
    pub fn new() -> Self {
        Self {
            coeffs: CoeffBuf::new(),
        }
    }

    /// The zero polynomial — the algebraic spelling of [`Poly::new`].
    pub fn zero() -> Self {
        Self::new()
    }

    /// The stored coefficients in ascending order: a slice of length `degree() + 1` (empty for
    /// the zero polynomial; coefficients beyond `degree()` are implicitly zero).
    pub fn coeffs(&self) -> &[C] {
        &self.coeffs
    }

    /// Consumes the polynomial, returning its coefficients as a `Vec` in ascending order.
    pub fn into_coeffs(self) -> Vec<C> {
        self.coeffs.into_vec()
    }

    /// The number of *stored* coefficients — `degree() + 1`, or `0` for the zero polynomial.
    #[inline]
    pub fn len(&self) -> usize {
        self.coeffs.len()
    }

    /// Whether no coefficient is stored (the zero polynomial).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// Whether this is the zero polynomial — a *structural* test (`coeffs.is_empty()`, no
    /// coefficient probe at all), valid without any coefficient bound. Distinct from
    /// [`Ring::is_zero`](crate::Ring), which tests a coefficient.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// The degree, or `None` for the zero polynomial. Never stored: the normalization
    /// invariant makes it `len − 1`.
    #[inline]
    pub fn degree(&self) -> Option<usize> {
        self.coeffs.len().checked_sub(1)
    }

    /// The coefficient of `x^i`, or `None` beyond the degree (zeros past the degree are
    /// implicit, never stored).
    #[inline]
    pub fn coeff(&self, i: usize) -> Option<&C> {
        self.coeffs.get(i)
    }

    /// The leading coefficient (the coefficient of `x^degree`), or `None` for the zero
    /// polynomial. Guaranteed nonzero by the normalization invariant.
    #[inline]
    pub fn lc(&self) -> Option<&C> {
        self.coeffs.last()
    }

    /// The constant term, or `None` for the zero polynomial.
    #[inline]
    pub fn const_term(&self) -> Option<&C> {
        self.coeffs.first()
    }

    /// Iterates the stored coefficients in ascending order (`x^0` first).
    pub fn iter(&self) -> slice::Iter<'_, C> {
        self.coeffs.iter()
    }
}

impl<C> Default for Poly<C> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<C> Index<usize> for Poly<C> {
    type Output = C;

    /// Indexes the *stored* coefficient slice — `poly[i]` is the coefficient of `x^i` for
    /// `i <= degree()` and panics beyond it (there is no zero to return without a coefficient
    /// bound). Use [`Poly::coeff`] for the non-panicking accessor.
    #[inline]
    fn index(&self, i: usize) -> &C {
        &self.coeffs[i]
    }
}

impl<'a, C> IntoIterator for &'a Poly<C> {
    type Item = &'a C;
    type IntoIter = slice::Iter<'a, C>;

    fn into_iter(self) -> Self::IntoIter {
        self.coeffs.iter()
    }
}

impl<C: Ring> Poly<C> {
    /// Strips trailing zero coefficients — the only mutation the normalization invariant
    /// needs; every constructor and mutating operation funnels through this.
    pub(crate) fn normalize(&mut self) {
        while self.coeffs.last().is_some_and(Ring::is_zero) {
            self.coeffs.pop();
        }
    }

    /// The invariant check: empty, or a nonzero trailing coefficient. O(1) — one coefficient
    /// probe, never a scan.
    pub(crate) fn is_normal(&self) -> bool {
        self.coeffs.last().is_none_or(|c| !c.is_zero())
    }

    /// Wraps a kernel-produced buffer, normalizing once. The funnel every public constructor
    /// goes through (kernels may return buffers with trailing zeros).
    pub(crate) fn from_buf(mut buf: CoeffBuf<C>) -> Self {
        buf.truncate(normal_len(&buf));
        Self { coeffs: buf }
    }

    /// The polynomial with the given coefficients in ascending order, with trailing zeros
    /// stripped — *the* construction funnel: `from_vec(vec![1, 0, 0])` and `from_vec(vec![1])`
    /// are the same polynomial.
    pub fn from_vec(v: Vec<C>) -> Self {
        Self::from_buf(CoeffBuf::from_vec(v))
    }

    /// The polynomial whose coefficients are `f(0), f(1), …, f(len − 1)` in ascending order,
    /// with trailing zeros stripped.
    pub fn from_fn(len: usize, mut f: impl FnMut(usize) -> C) -> Self {
        Self::from_buf((0..len).map(&mut f).collect())
    }

    /// The constant polynomial `c` (the zero polynomial if `c` is zero).
    pub fn constant(c: C) -> Self {
        let mut coeffs = CoeffBuf::new();
        coeffs.push(c);
        Self::from_buf(coeffs)
    }
}

impl<C: Ring> FromIterator<C> for Poly<C> {
    fn from_iter<T: IntoIterator<Item = C>>(iter: T) -> Self {
        Self::from_buf(iter.into_iter().collect())
    }
}

impl<C: Ring> From<Vec<C>> for Poly<C> {
    fn from(v: Vec<C>) -> Self {
        Self::from_vec(v)
    }
}

impl<C: Ring> From<&[C]> for Poly<C> {
    fn from(v: &[C]) -> Self {
        Self::from_buf(v.iter().cloned().collect())
    }
}

impl<C: Ring<Ctx = ()>> Poly<C> {
    /// Whether this is the constant polynomial 1 — the algebraic twin of the structural
    /// [`Poly::is_zero`] (a probe against [`Ring::is_one`], not a shape test).
    #[inline]
    pub fn is_one(&self) -> bool {
        matches!(self.coeffs.as_slice(), [c] if c.is_one())
    }

    /// The constant polynomial 1.
    pub fn one() -> Self {
        Self::constant(C::one_in(&()))
    }

    /// The monomial `x^exp` (`1` when `exp == 0`).
    pub fn monomial(exp: usize) -> Self {
        Self::monomial_coeff(C::one_in(&()), exp)
    }

    /// The monomial `c·x^exp` — the zero polynomial if `c` is zero.
    pub fn monomial_coeff(c: C, exp: usize) -> Self {
        let mut coeffs = CoeffBuf::with_capacity(exp + 1);
        for _ in 0..exp {
            coeffs.push(C::zero_in(&()));
        }
        coeffs.push(c);
        Self::from_buf(coeffs)
    }

    /// Sets the coefficient of `x^exp` to `c`, growing the polynomial with zeros first if
    /// needed, then re-normalizing (setting the leading coefficient to zero shortens the
    /// polynomial). Interior zeros survive — only *trailing* ones are stripped.
    pub fn set_coefficient(&mut self, exp: usize, c: C) {
        debug_assert!(self.is_normal());
        if exp < self.coeffs.len() {
            self.coeffs[exp] = c;
        } else {
            while self.coeffs.len() < exp {
                self.coeffs.push(C::zero_in(&()));
            }
            self.coeffs.push(c);
        }
        self.normalize();
    }
}

/// The length of the normalized prefix: one past the last nonzero coefficient.
fn normal_len<C: Ring>(buf: &[C]) -> usize {
    buf.iter().rposition(|c| !c.is_zero()).map_or(0, |i| i + 1)
}

/// Polynomials over the integers ℤ ([`IBig`] coefficients) — the exact-arithmetic workhorse.
pub type IntPoly = Poly<IBig>;

/// Polynomials over the rationals ℚ ([`RBig`] coefficients).
pub type RatPoly = Poly<RBig>;

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_macros::ibig;

    /// `IntPoly` from an ascending list of machine integers.
    fn ip(c: &[i64]) -> IntPoly {
        c.iter().map(|&x| IBig::from(x)).collect()
    }

    #[test]
    fn normalize_strips_trailing_zeros() {
        // poly![1, 0, 0] normalizes to the constant 1 — the invariant makes them equal.
        let f: IntPoly = crate::poly![1, 0, 0];
        assert_eq!(f, crate::poly![1]);
        assert_eq!(f.len(), 1);

        assert_eq!(Poly::from_vec(vec![ibig!(0), ibig!(0)]).degree(), None);
        assert_eq!(ip(&[1, 2, 0, 0, 3]), ip(&[1, 2, 0, 0, 3]));
        assert_eq!(ip(&[1, 2, 3, 0, 0]), ip(&[1, 2, 3]));
        assert!(ip(&[0, 0, 7, 0, 0]).is_normal());
    }

    #[test]
    fn interior_zeros_survive() {
        // x² + 1 keeps its zero x¹ slot — only trailing zeros are stripped.
        let f = ip(&[1, 0, 1]);
        assert_eq!(f.degree(), Some(2));
        assert_eq!(f.coeff(1), Some(&IBig::ZERO));
        assert_eq!(f[1], IBig::ZERO);
    }

    #[test]
    fn set_coefficient_updates_and_grows() {
        // Zeroing the leading coefficient shortens the polynomial.
        let mut f = ip(&[1, 2, 3]);
        f.set_coefficient(2, ibig!(0));
        assert_eq!(f, ip(&[1, 2]));

        // Growing pads with zeros first.
        let mut g = ip(&[1]);
        g.set_coefficient(3, ibig!(5));
        assert_eq!(g, ip(&[1, 0, 0, 5]));
        assert_eq!(g.degree(), Some(3));

        // Interior overwrite keeps the degree.
        let mut h = ip(&[1, 2, 3]);
        h.set_coefficient(1, ibig!(9));
        assert_eq!(h, ip(&[1, 9, 3]));
    }

    #[test]
    fn constructors_funnel_through_normalization() {
        assert_eq!(Poly::from_vec(Vec::<IBig>::new()), Poly::zero());
        assert_eq!(
            Poly::from_fn(4, |i| IBig::from(i as i32)),
            ip(&[0, 1, 2, 3])
        );
        assert_eq!(
            Poly::from_fn(3, |i| IBig::from((i as i32 - 2) * 10)),
            ip(&[-20, -10, 0])
        );
        assert_eq!(Poly::constant(IBig::ZERO).degree(), None);
        assert_eq!(Poly::constant(ibig!(7)), ip(&[7]));
        assert_eq!(IntPoly::from(vec![ibig!(0), ibig!(3)]), ip(&[0, 3]));
        assert_eq!(IntPoly::from(&ip(&[4, 5]).into_coeffs()[..]), ip(&[4, 5]));

        let roundtrip: IntPoly = ip(&[9, 8, 7]).into_coeffs().into_iter().collect();
        assert_eq!(roundtrip, ip(&[9, 8, 7]));
        assert_eq!(roundtrip.coeffs(), &[ibig!(9), ibig!(8), ibig!(7)]);
    }

    #[test]
    fn one_and_monomials() {
        assert_eq!(IntPoly::one(), ip(&[1]));
        assert_eq!(Poly::<IBig>::monomial(0), IntPoly::one());
        assert_eq!(Poly::<IBig>::monomial(3), ip(&[0, 0, 0, 1]));
        assert_eq!(Poly::<IBig>::monomial_coeff(ibig!(-2), 2), ip(&[0, 0, -2]));
        // A zero coefficient collapses the monomial to the zero polynomial.
        assert_eq!(Poly::<IBig>::monomial_coeff(IBig::ZERO, 5), IntPoly::zero());
        assert_eq!(Poly::<i32>::one(), Poly::from_vec(vec![1]));
    }

    #[test]
    fn accessors_on_degenerate_inputs() {
        let z: IntPoly = Poly::zero();
        assert_eq!(z.degree(), None);
        assert!(z.is_zero() && z.is_empty());
        assert_eq!(z.coeff(0), None);
        assert_eq!(z.lc(), None);
        assert_eq!(z.const_term(), None);
        assert_eq!(z.coeffs(), &[] as &[IBig]);
        assert_eq!(z.iter().count(), 0);

        let f = ip(&[4, 5, 6]);
        assert_eq!(f.degree(), Some(2));
        assert!(!f.is_zero());
        assert_eq!(f.lc(), Some(&ibig!(6)));
        assert_eq!(f.const_term(), Some(&ibig!(4)));
        assert_eq!(f.coeff(7), None);
    }

    #[test]
    fn debug_shows_raw_ascending_list() {
        let s = format!("{:?}", ip(&[1, -2, 3]));
        assert!(
            s.contains('1') && s.contains("-2") && s.contains('3'),
            "{s}"
        );
    }

    #[test]
    fn iteration_is_ascending() {
        let f = ip(&[10, 20, 30]);
        let collected: Vec<IBig> = f.iter().cloned().collect();
        assert_eq!(collected, vec![ibig!(10), ibig!(20), ibig!(30)]);
        let via_ref: Vec<&IBig> = (&f).into_iter().collect();
        assert_eq!(via_ref, vec![&ibig!(10), &ibig!(20), &ibig!(30)]);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn layout_matches_the_documented_numbers() {
        // Measured x86-64: IBig = 24B, so the inline [IBig; 4] buffer
        // with its spill metadata makes Poly<IBig> exactly 104B.
        assert_eq!(core::mem::size_of::<IBig>(), 24);
        assert_eq!(core::mem::size_of::<Poly<IBig>>(), 104);
        assert_eq!(core::mem::size_of::<Poly<i64>>(), 40);
    }

    #[test]
    fn inline_regime_no_spill_below_cap() {
        // Degrees < POLY_INLINE_CAP stay in the inline buffer…
        let small = ip(&[1, 2, 3]);
        assert!(!small.coeffs.spilled());
        let cap = ip(&[1, 2, 3, 4]); // degree 3 == cap coefficients
        assert!(!cap.coeffs.spilled());
        // …and degree 4 spills, exactly like a Vec would.
        let big = ip(&[1, 2, 3, 4, 5]);
        assert!(big.coeffs.spilled());
    }

    #[test]
    fn default_is_zero() {
        let d: IntPoly = Poly::default();
        assert_eq!(d, Poly::new());
        assert!(d.is_zero());
    }
}
