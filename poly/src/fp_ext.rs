//! The two prime-field primitives behind radical root-taking: the q-th root of a q-th power
//! (Adleman–Manders–Miller) and the quadratic extension `𝔽_p² = 𝔽_p[s]/(s² − c)`.
//!
//! Both are written once against a private *powering* shape and instantiated twice — over
//! `𝔽_p` itself (either dashu-int backend) and over the extension — so the cube root
//! Cardano's formula needs in `𝔽_p²` is the same code as the one in `𝔽_p`.
//!
//! # The q-th root
//!
//! [`nth_root`] takes the prime factors of `q` one at a time.
//! When `gcd(q, p − 1) = 1` the q-th power map is a bijection and each prime factor of
//! `q` costs one power. For a prime `q | p − 1` a q-th power is recognizable
//! (`a^((p−1)/q) == 1`) and has `q` roots; when `q² | p − 1` the rest is a q-th root
//! *inside the Sylow-q subgroup*, which is a discrete logarithm taken digit by digit in
//! base `q` — Tonelli–Shanks is exactly the case `q = 2`. A deterministic search supplies
//! the subgroup's generator: its first candidates as they come, then — over a
//! probable-prime modulus only — on to the modulus.
//!
//! # The quadratic extension
//!
//! [`QuadraticExt`] is the ring handle — the base ring plus a
//! quadratic non-residue `c` — and [`QuadraticExtElem`]
//! its elements `re + im·s` with `s² = c`. Product, square, power, inverse (through the
//! norm), conjugate (which is the Frobenius `a ↦ a^p`) and the q-th root. When the cubic
//! needs a cube root that `𝔽_p` cannot hold, this is where it is taken.
//!
//! # Where they live, and why here
//!
//! `sqrt` set the precedent in dashu-int, and these are its generalizations; they stay in
//! this crate because its API is the one still moving. The kernels are backend-blind —
//! written against [`FpCoefficient`] and the powering shape, never a
//! concrete ring — so a later move to dashu-int would carry them unchanged.
//!
//! # The modulus is assumed prime
//!
//! This is the caller's contract, discharged once by the certified surface
//! ([`FpRing`]). Nothing here can return a *wrong* root when it is
//! violated: every result is verified by powering back, a failed search or a failed check
//! is `None`, and the searches that could run to the modulus stop after their first
//! candidates unless the modulus is a probable prime.

use core::fmt;

use dashu_base::BitTest;
use dashu_int::UBig;
use dashu_int::modular::Reduced;
use dashu_int::monty::Montgomery;
use dashu_ntheory::is_probable_prime;

use crate::factor_fp::FpCoefficient;
use crate::ring::TryField;

/// How many candidates a search takes before it asks whether the modulus is a probable
/// prime — the generator search in [`prime_root`] and the scan in
/// [`QuadraticExt::least_nonresidue`]. For an honest modulus the first candidate almost
/// always serves (one candidate in `q` is a q-th power), so the question is rarely asked.
/// Past this count a search goes on to the modulus over a probable prime, and stops over
/// anything else: a composite may have no generator at all, and the search would run to
/// the modulus.
const FIRST_CANDIDATES: u64 = 64;
/// The largest prime factor `q` may have. The hard case of the root — `q²` dividing the
/// group order — tabulates the `q` q-th roots of unity and looks its digits up there, and
/// the light cases search for an integer linearly in `q`: the right tools for the small
/// `q` of a radical (2, 3, 5, 7), the wrong ones for a large one. A prime factor above
/// this bound is refused (`None`) before any of that starts.
const ROOT_PRIME_MAX: u64 = 1 << 16;

/// A field's multiplicative group as the Adleman–Manders–Miller kernel sees it: a one, a
/// product, a power, the group's order, the characteristic and whether it is a probable
/// prime, and a deterministic stream of candidates for the q-th-power non-residue search.
/// Implemented for every [`FpCoefficient`] and for [`QuadraticExtElem`], so one kernel
/// serves `𝔽_p` and `𝔽_p²`.
///
/// Nothing here inverts — the kernel below never needs an inverse, which is what keeps it
/// total over a ring that turns out not to be a field: it answers `None`, never panics.
trait PowField: Sized + Clone + PartialEq {
    /// The handle of the field the elements live in.
    type Ctx;

    fn one_in(ctx: &Self::Ctx) -> Self;
    fn mul_in(x: &Self, y: &Self, ctx: &Self::Ctx) -> Self;
    fn pow_in(x: &Self, exp: &UBig, ctx: &Self::Ctx) -> Self;
    /// The order of the multiplicative group — `p − 1` over `𝔽_p`, `p² − 1` over its
    /// quadratic extension.
    fn group_order_in(ctx: &Self::Ctx) -> UBig;
    /// The characteristic: the base field's modulus, for both fields. It bounds the
    /// candidate stream — `j` runs below it.
    fn modulus_in(ctx: &Self::Ctx) -> UBig;
    /// Whether that modulus is an [`is_probable_prime`] one — what a search needs to go on
    /// past its first [`FIRST_CANDIDATES`] candidates.
    fn prime_modulus_in(ctx: &Self::Ctx) -> bool;
    /// The `j`-th candidate of the q-th-power non-residue search (`j ≥ 2`).
    fn candidate_in(j: u64, ctx: &Self::Ctx) -> Self;
}

impl<C: FpCoefficient> PowField for C {
    type Ctx = C::Ctx;

    fn one_in(ctx: &Self::Ctx) -> Self {
        C::one_in(ctx)
    }

    fn mul_in(x: &Self, y: &Self, _ctx: &Self::Ctx) -> Self {
        x.clone() * y
    }

    fn pow_in(x: &Self, exp: &UBig, ctx: &Self::Ctx) -> Self {
        C::pow_in(x, exp, ctx)
    }

    fn group_order_in(ctx: &Self::Ctx) -> UBig {
        C::modulus(ctx) - UBig::ONE
    }

    fn modulus_in(ctx: &Self::Ctx) -> UBig {
        C::modulus(ctx)
    }

    fn prime_modulus_in(ctx: &Self::Ctx) -> bool {
        is_probable_prime(&C::modulus(ctx))
    }

    fn candidate_in(j: u64, ctx: &Self::Ctx) -> Self {
        C::from_word(j, ctx)
    }
}

/// The q-th root of `a` in the ring `ctx` designates (assumed to be `𝔽_p`) — the
/// Adleman–Manders–Miller root extraction, for any `q ≥ 1`: `Some(r)` with `r^q == a`, or
/// `None` when `a` is not a q-th power, when `q` has a prime factor above `2¹⁶` (see
/// below), or over a modulus that is not prime. The ring handle is taken by value: it is a
/// reference for both backends.
///
/// How the modulus is read:
///
/// - `gcd(q, p − 1) = 1`: the q-th power map is a bijection, the root is unique, and each
///   prime factor of `q` costs one power.
/// - a prime `q` with `q | p − 1`: write `p − 1 = q^t·s` with `q ∤ s`. One power gives a
///   root of `a·a^(s·k)`, whose second factor is `1` exactly when `a` is a q-th power;
///   for `t = 1` that is the whole answer, and the closing check `r^q == a` is the
///   membership test. For `t ≥ 2` the power `a^s` is spent on that test up front (the
///   rest needs it anyway), and the rest is a q-th root inside the Sylow-q subgroup — a
///   discrete logarithm digit by digit in base `q`, against the `q`-th roots of unity, in
///   multiplications only. A deterministic search supplies the subgroup's generator (see
///   below).
/// - composite `q`: the prime factors of `q` are taken one at a time (`dashu-ntheory`'s
///   `factor` — the statements about ℤ are that crate's), each root verified by powering
///   back. The composition is a q-th root whichever way the intermediate roots of unity
///   are chosen.
///
/// The prime factors of `q` may be at most `2¹⁶`: the logarithm's table holds the `q`
/// q-th roots of unity and the integer `k` above is searched for linearly in `q` — the
/// right tools for the small `q` of a radical (2, 3, 5, 7), the wrong ones for a large
/// one. A `q` with a larger prime factor is refused (`None`), whatever `a` is.
///
/// Over a probable prime the answer is exact: `Some` if and only if `a` is a q-th power.
/// The generator search takes its first 64 candidates as they come and then asks
/// [`is_probable_prime`] once; a probable prime lets it run on to the modulus, because a
/// field always has a generator and the small candidates are all q-th powers only for a
/// prime chosen to make them so — such primes exist (for `q = 2`: every prime in the
/// right classes modulo `8·3·5⋯61`), and a count fixed in advance would answer `None` for
/// every q-th power in them. A composite may have no element of order `q^t` at all, and
/// the search stops there.
///
/// `q = 2` is the square root — the general-p analogue of Tonelli–Shanks — but
/// [`sqrt_in`](FpCoefficient::sqrt_in) is dashu-int's own, with its closed forms: use
/// that for `q = 2`. The result is verified (`r^q == a`) before it is returned, so over a
/// modulus that is not prime the answer is a true root or `None`, never a wrong root.
///
/// # Panics
///
/// If `q` is zero — the 0-th root is not defined.
///
/// # Examples
///
/// ```
/// use dashu_int::{UBig, fast_div::ConstDivisor};
/// use dashu_poly::fp_ext::nth_root;
///
/// let ring = ConstDivisor::new(UBig::from(7u8));
/// // The cubes modulo 7 are 1 and 6 (3 | 7 − 1): 6 has three cube roots, 2 has none.
/// let r = nth_root(&ring.reduce(6), 3, &ring).unwrap();
/// assert_eq!(r.pow(&UBig::from(3u8)).residue(), UBig::from(6u8));
/// assert!(nth_root(&ring.reduce(2), 3, &ring).is_none());
/// // 5 ∤ 7 − 1: every element has a unique fifth root.
/// let r = nth_root(&ring.reduce(2), 5, &ring).unwrap();
/// assert_eq!(r.pow(&UBig::from(5u8)).residue(), UBig::from(2u8));
/// ```
pub fn nth_root<C: FpCoefficient>(a: &C, q: usize, ctx: C::Ctx) -> Option<C> {
    assert!(q > 0, "the 0-th root of an element is not defined");
    if q == 1 || a.is_zero() {
        return Some(a.clone());
    }
    nth_root_in::<C>(a, q, &ctx)
}

/// The kernel of [`nth_root`], over any [`PowField`]: `q ≥ 2`, `a` nonzero.
fn nth_root_in<F: PowField>(a: &F, q: usize, ctx: &F::Ctx) -> Option<F> {
    debug_assert!(q >= 2);
    let order = F::group_order_in(ctx);
    let mut x = a.clone();
    for (prime, exponent) in dashu_ntheory::factor(&UBig::from(q)) {
        let prime = u64::try_from(prime).expect("a prime factor of a usize fits in a u64");
        for _ in 0..exponent {
            x = prime_root(&x, prime, &order, ctx)?;
        }
    }
    (F::pow_in(&x, &UBig::from(q), ctx) == *a).then_some(x)
}

/// The q-th root of `a` for a prime `q`, in a field whose multiplicative group has order
/// `order` — the Adleman–Manders–Miller kernel. `a` is nonzero (zero is its own root).
fn prime_root<F: PowField>(a: &F, q: u64, order: &UBig, ctx: &F::Ctx) -> Option<F> {
    debug_assert!(q >= 2);
    // Everything below is sized by `q`: the search for k, and the table of the q-th roots
    // of unity when q² divides the order.
    if q > ROOT_PRIME_MAX {
        return None;
    }
    let one = F::one_in(ctx);
    let q_big = UBig::from(q);
    let pow_q = |x: &F| F::pow_in(x, &q_big, ctx);

    // order = q^t · s with q ∤ s.
    let mut s = order.clone();
    let mut t = 0usize;
    while (&s % &q_big).is_zero() {
        s /= &q_big;
        t += 1;
    }

    // The least k in 1..q with s·k ≡ −1 (mod q): q divides s·k + 1, and (s·k + 1)/q is
    // the inverse of q whenever q ∤ order.
    let s_mod = u64::try_from(&s % &q_big).ok()?;
    let k = (1..q).find(|&k| (s_mod as u128 * u128::from(k) + 1) % u128::from(q) == 0)?;

    if t == 0 {
        // q ∤ order (and s == order): the q-th power map is a bijection.
        let e = (&s * UBig::from(k) + UBig::ONE) / &q_big;
        let x = F::pow_in(a, &e, ctx);
        return (pow_q(&x) == *a).then_some(x);
    }

    // x0^q = a^(s·k+1) = a·T, where T = a^(s·k) is a q-th power inside the Sylow-q
    // subgroup.
    let alpha = (&s * UBig::from(k) + UBig::ONE) / &q_big;
    let x0 = F::pow_in(a, &alpha, ctx);
    if t == 1 {
        // The Sylow-q subgroup has order q, so T = (a^s)^k is 1 exactly when a is a q-th
        // power — and then x0 is the root. The test a^s == 1 would cost a power as long
        // as the one just taken; the caller's r^q == a is the same test, so it is not spent.
        return (pow_q(&x0) == *a).then_some(x0);
    }

    // A q-th power lies in the subgroup of index q: (a^s)^(q^(t−1)) == 1.
    let a1 = F::pow_in(a, &s, ctx);
    let mut probe = a1.clone();
    for _ in 1..t {
        probe = pow_q(&probe);
    }
    if probe != one {
        return None; // not a q-th power
    }
    let target = F::pow_in(&a1, &UBig::from(k), ctx);

    // A generator of the Sylow-q subgroup: b = candidate^s must have order exactly q^t,
    // i.e. b^(q^(t−1)) ≠ 1 — the same test that makes the candidate a q-th-power
    // non-residue. Then ω = b^(q^(t−1)) is a primitive q-th root of unity.
    //
    // The search takes its first FIRST_CANDIDATES candidates as they come. Past them it
    // asks once whether the modulus is a probable prime, and only that lets it run on to
    // the modulus: a field has a generator, and the small candidates are all q-th powers
    // only for a prime chosen to make them so — while a composite may have none, and the
    // search would run to the modulus.
    let mut j = 2;
    let mut licence = None;
    let (b, omega) = loop {
        let b = F::pow_in(&F::candidate_in(j, ctx), &s, ctx);
        let mut omega = b.clone();
        for _ in 1..t {
            omega = pow_q(&omega);
        }
        if omega != one {
            break (b, omega);
        }
        j += 1;
        if j >= FIRST_CANDIDATES + 2 {
            if !*licence.get_or_insert_with(|| F::prime_modulus_in(ctx)) {
                return None;
            }
            if j >= u64::try_from(&F::modulus_in(ctx)).unwrap_or(u64::MAX) {
                return None;
            }
        }
    };
    let mut roots_of_unity = vec![one.clone()];
    for _ in 1..q {
        let last = roots_of_unity[roots_of_unity.len() - 1].clone();
        roots_of_unity.push(F::mul_in(&last, &omega, ctx));
    }

    // The residual starts as the target and is driven to the identity, level by level:
    // at level i its (n − 1 − i)-th q-th power is ω^digit, and multiplying by
    // (B^(q^i))^(q − digit) zeroes that digit (a carry into the higher digits is
    // harmless — they are still to be treated). Everything is multiplication.
    let n = t - 1;
    let mut residual = target;
    let mut level = pow_q(&b); // Uᵢ = B^(q^i) = b^(q^(i+1))
    let mut base = b.clone(); // Vᵢ = b^(q^i), the q-th root of Uᵢ
    let mut y = one.clone();
    for i in 0..n {
        let mut w = residual.clone();
        for _ in 0..n - 1 - i {
            w = pow_q(&w);
        }
        let digit = u64::try_from(roots_of_unity.iter().position(|root| *root == w)?).ok()?;
        let e = (q - digit) % q;
        if e != 0 {
            residual = F::mul_in(&residual, &F::pow_in(&level, &UBig::from(e), ctx), ctx);
            y = F::mul_in(&y, &F::pow_in(&base, &UBig::from(e), ctx), ctx);
        }
        level = pow_q(&level);
        base = pow_q(&base);
    }
    // Over a field the elimination is exact. Over a ring that turned out not to be one
    // the residual can stop short, and the element the digits would give is then no root.
    if residual != one {
        return None;
    }

    // The residual is 1, so ∏ Uᵢ^eᵢ = T⁻¹; and y = ∏ Vᵢ^eᵢ satisfies y^q = ∏ Uᵢ^eᵢ = T⁻¹ —
    // the q-th root of T⁻¹ that x₀ was missing.
    let x = F::mul_in(&x0, &y, ctx);
    (pow_q(&x) == *a).then_some(x)
}

/// How the `s²` term of a product reduces: a negation, a small word (cheaper as
/// double-and-add than as a product at large moduli), or the general element.
#[derive(Clone)]
enum Scale<C> {
    MinusOne,
    Word(u64),
    Elem(C),
}

/// The quadratic extension `𝔽_p² = 𝔽_p[s]/(s² − c)` of a prime field: the ring handle
/// carrying the base ring and a quadratic non-residue `c`, next to the arithmetic that
/// needs them. Elements are [`QuadraticExtElem`]; `s` itself is `elem(0, 1)`. Generic
/// over the backend, like every 𝔽_p type here — [`Fp2Barrett`] and [`Fp2Monty`] name the
/// two instantiations.
///
/// A non-residue `c` is what makes `x² − c` irreducible and the quotient a field; the
/// constructor refuses anything else. [`least_nonresidue`](Self::least_nonresidue) picks
/// one by the modulus's residue class (`−1` for `p ≡ 3 (mod 4)`, `2` for
/// `p ≡ 5 (mod 8)`, the least odd non-residue for `p ≡ 1 (mod 8)`). The modulus is
/// assumed prime.
///
/// # Examples
///
/// ```
/// use dashu_int::{UBig, fast_div::ConstDivisor};
/// use dashu_poly::fp_ext::Fp2Barrett;
///
/// let ring = ConstDivisor::new(UBig::from(7u8));
/// let ext = Fp2Barrett::least_nonresidue(&ring).unwrap();
/// // 7 ≡ 3 (mod 4), so c = −1 = 6 and s² = 6.
/// assert_eq!(ext.nonresidue().residue(), UBig::from(6u8));
/// let (a, b) = (ext.elem(ring.reduce(1), ring.reduce(1)), ext.elem(ring.reduce(2), ring.reduce(3)));
/// // (1 + s)(2 + 3s) = 2 + 3s + 2s + 3s² = 2 + 18 + 5s = 6 + 5s.
/// let ab = ext.mul(&a, &b);
/// assert_eq!((ab.re().residue(), ab.im().residue()), (UBig::from(6u8), UBig::from(5u8)));
/// // Every nonzero element inverts: a·a⁻¹ = 1.
/// assert_eq!(ext.mul(&a, &ext.inv(&a).unwrap()), ext.one());
/// ```
#[derive(Clone)]
pub struct QuadraticExt<C: FpCoefficient> {
    ctx: C::Ctx,
    nonresidue: C,
    scale: Scale<C>,
}

/// The quadratic extension of 𝔽_p on the Barrett backend ([`Reduced`] over a
/// `ConstDivisor`) — the spelled-out type `least_nonresidue` needs, since the backend is
/// not inferable from the ring handle alone.
pub type Fp2Barrett<'a> = QuadraticExt<Reduced<'a>>;
/// The quadratic extension of 𝔽_p on the Montgomery backend ([`Montgomery`] over a
/// `MontgomeryRepr`).
pub type Fp2Monty<'a> = QuadraticExt<Montgomery<'a>>;

/// An element `re + im·s` of a [`QuadraticExt`]: `𝔽_p²` in the basis `1, s` with `s² = c`.
///
/// The element remembers its extension — the non-residue `c` — and an operation that
/// depends on `s² = c` refuses an element of another extension with a panic, the way
/// dashu-int refuses a value of another ring: one value, one extension. Two extensions of
/// one base ring share this element type, and passing one's element to the other's method
/// is what the check is for.
#[derive(Clone)]
pub struct QuadraticExtElem<C> {
    re: C,
    im: C,
    /// The extension's non-residue: which field this element belongs to.
    c: C,
}

impl<C: FpCoefficient> PartialEq for QuadraticExtElem<C> {
    /// Equality within one extension — both coordinates, and the extension itself: an
    /// element is never equal to one of another extension, whatever its coordinates. The
    /// coordinates are compared with the base ring's own comparison, which panics on two
    /// base-ring instances as dashu-int does.
    fn eq(&self, other: &Self) -> bool {
        self.re == other.re && self.im == other.im && self.c == other.c
    }
}

impl<C: FpCoefficient> Eq for QuadraticExtElem<C> {}

impl<C: FpCoefficient> QuadraticExtElem<C> {
    /// The coefficient of `1`.
    pub fn re(&self) -> &C {
        &self.re
    }

    /// The coefficient of `s`.
    pub fn im(&self) -> &C {
        &self.im
    }

    /// The element as a member of the base field, when its `s`-part vanishes.
    pub fn to_base(&self) -> Option<C> {
        self.im.is_zero().then(|| self.re.clone())
    }

    /// The check before a coordinatewise operation: both elements of one extension.
    fn assert_same_extension(&self, other: &Self) {
        assert!(
            self.c == other.c,
            "one value, one extension: the elements belong to different extensions"
        );
    }

    /// The conjugate `re − im·s` — which is also the Frobenius image `self^p`.
    pub fn conj(&self) -> Self {
        Self {
            re: self.re.clone(),
            im: -self.im.clone(),
            c: self.c.clone(),
        }
    }

    /// The sum `self + other` (coordinatewise; the extension is a ring). Panics if the two
    /// belong to different extensions.
    pub fn add(&self, other: &Self) -> Self {
        self.assert_same_extension(other);
        let mut re = self.re.clone();
        re += &other.re;
        let mut im = self.im.clone();
        im += &other.im;
        Self {
            re,
            im,
            c: self.c.clone(),
        }
    }

    /// The difference `self − other`. Panics if the two belong to different extensions.
    pub fn sub(&self, other: &Self) -> Self {
        self.assert_same_extension(other);
        let mut re = self.re.clone();
        re -= &other.re;
        let mut im = self.im.clone();
        im -= &other.im;
        Self {
            re,
            im,
            c: self.c.clone(),
        }
    }

    /// The additive inverse `−self`.
    pub fn neg(&self) -> Self {
        Self {
            re: -self.re.clone(),
            im: -self.im.clone(),
            c: self.c.clone(),
        }
    }

    /// Whether this is the zero element.
    pub fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }
}

impl<C: fmt::Debug> fmt::Debug for QuadraticExtElem<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({:?}) + ({:?})·s", self.re, self.im)
    }
}

impl<C: FpCoefficient> QuadraticExt<C> {
    /// The extension by `s² = nonresidue`, or `None` when `nonresidue` is a square in the
    /// base ring (zero included) — the quotient would not be a field. A non-residue costs
    /// one Jacobi symbol to recognize; a square costs dashu-int's full square root to
    /// *reject*, which is why [`least_nonresidue`](Self::least_nonresidue) avoids naming
    /// one blindly.
    ///
    /// The base modulus is assumed prime, as everywhere in this module; this one test is
    /// `sqrt`'s `None`. Over a composite that answer also covers the squares dashu-int
    /// cannot unwrap and the non-units, and either would be accepted here — the
    /// "extension" would not be a field: nonzero elements of zero norm would exist, and
    /// [`inv`](Self::inv) would refuse them.
    pub fn new(ctx: C::Ctx, nonresidue: C) -> Option<Self> {
        C::sqrt_in(&nonresidue, &ctx).is_none().then(|| {
            let residue = nonresidue.residue_ubig();
            let scale = if residue == C::modulus(&ctx) - UBig::ONE {
                Scale::MinusOne
            } else {
                match u64::try_from(&residue) {
                    Ok(word) if word < 16 => Scale::Word(word),
                    _ => Scale::Elem(nonresidue.clone()),
                }
            };
            Self {
                ctx,
                nonresidue,
                scale,
            }
        })
    }

    /// The extension by a quadratic non-residue chosen by the modulus's residue class —
    /// `−1` when `p ≡ 3 (mod 4)`, `2` when `p ≡ 5 (mod 8)`, the least odd non-residue
    /// (3, 5, 7, …) when `p ≡ 1 (mod 8)`. `None` for an even modulus (`𝔽₂` has no
    /// non-residue: every element is a square); for an odd prime the scan always finds one.
    ///
    /// The scan is not capped at a count of candidates: a prime can have every small odd
    /// number a square (`p ≡ 1` modulo eight times their product), and its least
    /// non-residue is then simply further out. Past its first 64 candidates it asks
    /// [`is_probable_prime`] once, and goes on to the modulus over a probable prime only —
    /// a modulus that is not one gets `None` there, instead of a scan that may have no
    /// end. Recognizing a square is dashu-int's `sqrt` (a full root, against one Jacobi
    /// symbol for a non-residue), which carries its own assumption that a prime has a
    /// non-residue below `2¹⁶`.
    pub fn least_nonresidue(ctx: C::Ctx) -> Option<Self> {
        let p = C::modulus(&ctx);
        if !p.bit(0) {
            return None;
        }
        // p mod 8 from the low bits: 3 and 7 (p ≡ 3 mod 4) → −1 is a non-residue;
        // 5 → 2 is; 1 → scan.
        let class = u8::from(p.bit(0)) | (u8::from(p.bit(1)) << 1) | (u8::from(p.bit(2)) << 2);
        let one = C::one_in(&ctx);
        let nonresidue = match class {
            3 | 7 => C::zero_in(&ctx) - one,
            5 => C::from_word(2, &ctx),
            _ => {
                // Here 2 is a square (p ≡ 1 mod 8), so an even 2k is a square exactly when
                // k is: if every odd number below p were a square, every nonzero residue
                // would be. A prime always has an odd non-residue below it, and the scan
                // ends there at the latest.
                let limit = u64::try_from(&p).unwrap_or(u64::MAX);
                let mut licence = None;
                let mut j = 3;
                loop {
                    let c = C::from_word(j, &ctx);
                    if C::sqrt_in(&c, &ctx).is_none() {
                        break c;
                    }
                    j += 2;
                    if j >= 2 * FIRST_CANDIDATES + 3
                        && (!*licence.get_or_insert_with(|| is_probable_prime(&p)) || j >= limit)
                    {
                        return None;
                    }
                }
            }
        };
        Self::new(ctx, nonresidue)
    }

    /// The characteristic of the base field.
    pub fn modulus(&self) -> UBig {
        C::modulus(&self.ctx)
    }

    /// The base ring handle.
    pub fn ctx(&self) -> &C::Ctx {
        &self.ctx
    }

    /// The non-residue `c` with `s² = c`.
    pub fn nonresidue(&self) -> &C {
        &self.nonresidue
    }

    /// The element `re + im·s`.
    pub fn elem(&self, re: C, im: C) -> QuadraticExtElem<C> {
        QuadraticExtElem {
            re,
            im,
            c: self.nonresidue.clone(),
        }
    }

    /// The check every operation that depends on `s² = c` runs first: `a` was made by
    /// this extension (or by one with the same non-residue over the same base ring).
    fn owns(&self, a: &QuadraticExtElem<C>) {
        assert!(
            a.c == self.nonresidue,
            "one value, one extension: the element belongs to another extension"
        );
    }

    /// The base-field element `x`, embedded.
    pub fn from_base(&self, x: C) -> QuadraticExtElem<C> {
        self.elem(x, C::zero_in(&self.ctx))
    }

    /// The zero element.
    pub fn zero(&self) -> QuadraticExtElem<C> {
        self.elem(C::zero_in(&self.ctx), C::zero_in(&self.ctx))
    }

    /// The multiplicative identity.
    pub fn one(&self) -> QuadraticExtElem<C> {
        self.elem(C::one_in(&self.ctx), C::zero_in(&self.ctx))
    }

    /// The product: `(a₀ + a₁s)(b₀ + b₁s) = (a₀b₀ + c·a₁b₁) + (a₀b₁ + a₁b₀)s`, in three
    /// base-field products (Karatsuba) and the reduction of the `s²` term. Panics if `a`
    /// or `b` belongs to another extension.
    pub fn mul(&self, a: &QuadraticExtElem<C>, b: &QuadraticExtElem<C>) -> QuadraticExtElem<C> {
        self.owns(a);
        self.owns(b);
        let p0 = a.re.clone() * &b.re;
        let p1 = a.im.clone() * &b.im;
        let mut s = a.re.clone();
        s += &a.im;
        let mut t = b.re.clone();
        t += &b.im;
        let p2 = s * &t;
        let mut re = p0.clone();
        re += &self.scale(&p1);
        let mut im = p2;
        im -= &p0;
        im -= &p1;
        self.elem(re, im)
    }

    /// The square `a²`. Panics if `a` belongs to another extension.
    pub fn sqr(&self, a: &QuadraticExtElem<C>) -> QuadraticExtElem<C> {
        self.mul(a, a)
    }

    /// The power `a^exp` by binary powering (`pow(0)` is the identity). Panics if `a`
    /// belongs to another extension.
    pub fn pow(&self, a: &QuadraticExtElem<C>, exp: &UBig) -> QuadraticExtElem<C> {
        self.owns(a);
        let mut result = self.one();
        for i in (0..exp.bit_len()).rev() {
            result = self.sqr(&result);
            if exp.bit(i) {
                result = self.mul(&result, a);
            }
        }
        result
    }

    /// The norm `N(a) = a·conj(a) = re² − c·im²`, an element of the base field (which is
    /// also `a^(p+1)`). Panics if `a` belongs to another extension.
    pub fn norm(&self, a: &QuadraticExtElem<C>) -> C {
        self.owns(a);
        let mut n = a.re.clone() * &a.re;
        n -= &self.scale(&(a.im.clone() * &a.im));
        n
    }

    /// The inverse `conj(a)/N(a)`, or `None` for the zero element (its norm does not
    /// invert). Panics if `a` belongs to another extension.
    pub fn inv(&self, a: &QuadraticExtElem<C>) -> Option<QuadraticExtElem<C>> {
        let norm_inv = TryField::inv_in(&self.norm(a), &self.ctx)?;
        let conj = a.conj();
        Some(self.elem(conj.re * &norm_inv, conj.im * &norm_inv))
    }

    /// The square root of a base-field **non-residue** `d`, which lives here and not in
    /// the base field: `√(d/c)·s`, since `(√(d/c)·s)² = (d/c)·c = d`. `None` when `d` is
    /// not a non-residue of the base field — a square has its roots down there, zero is
    /// its own, and the test says so; the caller reads that as the answer "no".
    pub fn sqrt_nonresidue(&self, d: &C) -> Option<QuadraticExtElem<C>> {
        if d.is_zero() {
            return None;
        }
        let inv_c = TryField::inv_in(&self.nonresidue, &self.ctx)?;
        let z = C::sqrt_in(&(d.clone() * &inv_c), &self.ctx)?;
        Some(self.elem(C::zero_in(&self.ctx), z))
    }

    /// The q-th root of `a` in `𝔽_p²` — [`nth_root`] over the extension, where the group
    /// has order `p² − 1`: `Some(r)` with `r^q == a`, or `None` when `a` is not a q-th
    /// power or `q` has a prime factor above `2¹⁶` — the base field's bound, the kernel
    /// being the same. `q = 0` panics, as in the base field; so does an `a` of another
    /// extension.
    pub fn nth_root(&self, a: &QuadraticExtElem<C>, q: usize) -> Option<QuadraticExtElem<C>> {
        assert!(q > 0, "the 0-th root of an element is not defined");
        self.owns(a);
        if q == 1 || a.is_zero() {
            return Some(a.clone());
        }
        nth_root_in(a, q, self)
    }

    /// `c·x`: the reduction of an `s²` term.
    fn scale(&self, x: &C) -> C {
        match &self.scale {
            Scale::MinusOne => -x.clone(),
            Scale::Word(word) => {
                let mut acc = C::zero_in(&self.ctx);
                let bits = 64 - word.leading_zeros();
                for i in (0..bits).rev() {
                    if i + 1 != bits {
                        let double = acc.clone();
                        acc += &double;
                    }
                    if (word >> i) & 1 == 1 {
                        acc += x;
                    }
                }
                acc
            }
            Scale::Elem(c) => c.clone() * x,
        }
    }
}

impl<C: FpCoefficient> PowField for QuadraticExtElem<C> {
    type Ctx = QuadraticExt<C>;

    fn one_in(ext: &Self::Ctx) -> Self {
        ext.one()
    }

    fn mul_in(x: &Self, y: &Self, ext: &Self::Ctx) -> Self {
        ext.mul(x, y)
    }

    fn pow_in(x: &Self, exp: &UBig, ext: &Self::Ctx) -> Self {
        ext.pow(x, exp)
    }

    fn group_order_in(ext: &Self::Ctx) -> UBig {
        C::modulus(&ext.ctx).pow(2) - UBig::ONE
    }

    fn modulus_in(ext: &Self::Ctx) -> UBig {
        C::modulus(&ext.ctx)
    }

    fn prime_modulus_in(ext: &Self::Ctx) -> bool {
        is_probable_prime(&C::modulus(&ext.ctx))
    }

    fn candidate_in(j: u64, ext: &Self::Ctx) -> Self {
        // j + s: never a base-field element, where the search would be biased.
        ext.elem(C::from_word(j, &ext.ctx), C::one_in(&ext.ctx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_int::fast_div::ConstDivisor;
    use dashu_int::modular::Reduced;
    use dashu_int::monty::{Montgomery, MontgomeryRepr};

    use crate::ring::Ring;

    use crate::in_ctx::PolyInCtx;

    /// A deterministic word stream (the crate's test discipline — no `rand`).
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 11
        }
    }

    /// v_q(n): the exponent of `q` in `n`.
    fn valuation(mut n: u64, q: u64) -> usize {
        let mut v = 0;
        while n % q == 0 {
            n /= q;
            v += 1;
        }
        v
    }

    /// v_q(n) for a big `n`.
    fn valuation_ubig(mut n: UBig, q: u64) -> usize {
        let q = UBig::from(q);
        let mut v = 0;
        while (&n % &q).is_zero() {
            n /= &q;
            v += 1;
        }
        v
    }

    /// A 40-bit prime `p` with `v_q(p − 1) == t`, found by scanning the seeded stream.
    fn prime_with_valuation(q: u64, t: usize, rng: &mut Lcg) -> u64 {
        loop {
            let p = (rng.next() >> 24) | (1 << 39) | 1;
            if valuation(p - 1, q) == t && is_probable_prime(&UBig::from(p)) {
                return p;
            }
        }
    }

    /// The q-th-root battery over one ring: `x^q` comes back through `nth_root` for
    /// random `x`; for a prime `q` dividing `p − 1`, a certified non-q-th-power is
    /// refused; and the two conventions (zero, `q = 1`).
    fn nth_root_battery<C: FpCoefficient>(
        ctx: C::Ctx,
        q: usize,
        rng: &mut Lcg,
        check_non_power: bool,
        trials: usize,
    ) {
        let order = C::modulus(&ctx) - UBig::ONE;
        let q_big = UBig::from(q);
        for _ in 0..trials {
            let x = C::from_word(rng.next(), &ctx);
            let a = C::pow_in(&x, &q_big, &ctx);
            let r = nth_root(&a, q, ctx.clone()).expect("a q-th power has a q-th root");
            assert!(C::pow_in(&r, &q_big, &ctx) == a);
        }
        let zero = C::zero_in(&ctx);
        assert!(nth_root(&zero, q, ctx.clone()) == Some(zero));
        let a = C::from_word(rng.next(), &ctx);
        assert!(nth_root(&a, 1, ctx.clone()) == Some(a.clone()));

        if check_non_power && (&order % &q_big).is_zero() {
            // q prime, q | p − 1: a is a q-th power iff a^((p−1)/q) == 1. (When
            // q ∤ p − 1 every element is a q-th power and there is nothing to refuse.)
            let mut refused = 0;
            for _ in 0..64 {
                let a = C::from_word(rng.next(), &ctx);
                if !C::pow_in(&a, &(&order / &q_big), &ctx).is_one() {
                    assert!(nth_root(&a, q, ctx.clone()).is_none());
                    refused += 1;
                    break;
                }
            }
            assert!(refused == 1, "a non-q-th power exists when q | p − 1");
        }
    }

    #[test]
    fn nth_root_over_every_valuation_of_p_minus_one() {
        // q ∈ {3, 5, 7} against v_q(p − 1) = 0 (the bijection case — nothing to refuse)
        // through 4, and q = 2 against v_2(p − 1) = 1 through 5 (an odd prime always has
        // p − 1 even) — every branch the kernel has, up to a four-digit discrete logarithm,
        // on 40-bit primes found for the occasion.
        let mut rng = Lcg(0x5EED_0001);
        for q in [3usize, 5, 7] {
            for t in 0..=4usize {
                let p = prime_with_valuation(q as u64, t, &mut rng);
                assert_eq!(valuation_ubig(UBig::from(p) - UBig::ONE, q as u64), t);
                let ring = ConstDivisor::new(UBig::from(p));
                nth_root_battery::<Reduced>(&ring, q, &mut rng, true, 6);
            }
        }
        for t in 1..=5usize {
            let p = prime_with_valuation(2, t, &mut rng);
            assert_eq!(valuation_ubig(UBig::from(p) - UBig::ONE, 2), t);
            let ring = ConstDivisor::new(UBig::from(p));
            nth_root_battery::<Reduced>(&ring, 2, &mut rng, true, 6);
        }
    }

    #[test]
    fn nth_root_over_mersenne_primes_and_the_montgomery_backend() {
        // The Mersenne primes fix the valuations without a search. 2^521 − 2 = 2·(2^520 − 1)
        // has v₃ = 1, v₅ = 2, v₇ = 0; 2^127 − 2 = 2·(2^126 − 1) has v₃ = 3, v₇ = 2, v₅ = 0.
        let m521 = UBig::from(2u8).pow(521) - UBig::ONE;
        let m127 = UBig::from(2u8).pow(127) - UBig::ONE;
        assert_eq!(valuation_ubig(m521.clone() - UBig::ONE, 3), 1);
        assert_eq!(valuation_ubig(m521.clone() - UBig::ONE, 5), 2);
        assert_eq!(valuation_ubig(m521.clone() - UBig::ONE, 7), 0);
        assert_eq!(valuation_ubig(m127.clone() - UBig::ONE, 3), 3);
        assert_eq!(valuation_ubig(m127.clone() - UBig::ONE, 7), 2);
        assert_eq!(valuation_ubig(m127.clone() - UBig::ONE, 5), 0);

        let mut rng = Lcg(0x5EED_0002);
        let ring = ConstDivisor::new(m521.clone());
        for q in [3usize, 5, 7] {
            nth_root_battery::<Reduced>(&ring, q, &mut rng, true, 3);
        }
        let ring = ConstDivisor::new(m127.clone());
        for q in [3usize, 5, 7] {
            nth_root_battery::<Reduced>(&ring, q, &mut rng, true, 4);
        }

        // The second backend, on the same prime and through the same code.
        let monty = MontgomeryRepr::new(m127.clone());
        for q in [2usize, 3, 5, 7] {
            nth_root_battery::<Montgomery>(&monty, q, &mut rng, true, 3);
        }
        // And a deep two-adic logarithm: 998244353 − 1 = 2²³·7·17.
        let ntt = MontgomeryRepr::new(UBig::from(998_244_353u32));
        assert_eq!(valuation(998_244_352, 2), 23);
        nth_root_battery::<Montgomery>(&ntt, 2, &mut rng, true, 4);
    }

    #[test]
    fn nth_root_of_composite_q() {
        // A composite `q` factors into prime roots, each verified on the way; the
        // composition is a q-th root whatever roots of unity the steps pick. 998244353 − 1
        // = 2²³·7·17 makes every even `q` here a deep two-adic case as well.
        let mut rng = Lcg(0x5EED_0003);
        for p in [1_000_000_007u64, 998_244_353] {
            let ring = ConstDivisor::new(UBig::from(p));
            for q in [4usize, 6, 8, 9, 12, 30, 49, 125, 360] {
                nth_root_battery::<Reduced>(&ring, q, &mut rng, false, 4);
            }
        }
    }

    #[test]
    #[should_panic(expected = "0-th root")]
    fn nth_root_of_degree_zero_panics() {
        let ring = ConstDivisor::new(UBig::from(7u8));
        let _ = nth_root(&ring.reduce(2), 0, &ring);
    }

    #[test]
    fn nth_root_bounds_its_prime_factors() {
        // `q² | p − 1` tabulates the `q` q-th roots of unity, and every case searches for
        // its integer `k` linearly in `q`: right for a radical's 2, 3, 5, 7, wrong for a
        // large `q`. The bound is 2¹⁶. The prime just below it is taken — 65521, on
        // p = 65521²·10 + 1, through its table of 65521 roots of unity; the prime just
        // above is refused before anything is sized — 65537, on p = 65537²·70 + 1 —
        // although the powers offered are genuine q-th powers in both rings.
        for (q, p, taken) in [
            (65521usize, 42930014411u64, true),
            (65537, 300656885831, false),
        ] {
            let p = UBig::from(p);
            assert!(is_probable_prime(&p));
            assert_eq!(valuation_ubig(p.clone() - UBig::ONE, q as u64), 2);
            let ring = ConstDivisor::new(p.clone());
            let q_big = UBig::from(q);
            let order = p - UBig::ONE;
            let mut rng = Lcg(0x5EED_0006);
            for _ in 0..3 {
                let a = Reduced::from_word(rng.next(), &&ring).pow(&q_big);
                // A q-th power: it lies in the subgroup of index q.
                assert!(a.pow(&(&order / &q_big)).is_one());
                match nth_root(&a, q, &ring) {
                    Some(r) => {
                        assert!(taken, "q = {q} is above the bound and must be refused");
                        assert_eq!(r.pow(&q_big), a);
                    }
                    None => assert!(!taken, "q = {q} is within the bound and has a root"),
                }
            }
        }
    }

    #[test]
    fn the_generator_search_goes_past_its_first_candidates() {
        // A prime can have every one of the kernel's first 64 candidates a q-th power. This
        // one — 83 bits, ≡ 1 (mod 32), with a square root for every integer from 2 to 65 —
        // has v₂(p − 1) = 5: for q = 2 the root is the hard case and no candidate generates
        // the Sylow-2 subgroup, so a count fixed in advance answered `None` for every square
        // in the field, 4 = 2² included. Over a probable prime the search goes on.
        let p: UBig = "5629842305251534607196961".parse().unwrap();
        assert!(is_probable_prime(&p));
        let ring = ConstDivisor::new(p.clone());
        assert_eq!(&p % &UBig::from(32u8), UBig::ONE);
        assert_eq!(valuation_ubig(p.clone() - UBig::ONE, 2), 5);
        for j in 2..=65u64 {
            assert!(ring.reduce(j).sqrt().is_some(), "{j} is a square mod p");
        }
        let mut rng = Lcg(0x5EED_000A);
        let r = nth_root(&ring.reduce(4), 2, &ring).expect("4 is a square");
        assert!(r == ring.reduce(2) || r == ring.reduce(p.clone() - UBig::from(2u8)));
        nth_root_battery::<Reduced>(&ring, 2, &mut rng, true, 8);
        let monty = MontgomeryRepr::new(p.clone());
        nth_root_battery::<Montgomery>(&monty, 2, &mut rng, true, 8);
    }

    #[test]
    fn a_composite_stops_the_generator_search() {
        // 211·421·631 is one of Chernick's Carmichael numbers: λ(n) = 1260 divides
        // (n − 1)/2, so every unit's (n − 1)/2-th power is 1 and, for q = 2, no unit
        // generates anything in the kernel's eyes — and the smallest non-unit is 211, past
        // the first 64 candidates. Without the probable-prime licence the search would run
        // on to 211; it stops and answers `None`. The licence is the base modulus's, for
        // the extension's kernel too.
        let n = UBig::from(56_052_361u64);
        assert_eq!(
            n,
            UBig::from(211u32) * UBig::from(421u32) * UBig::from(631u32)
        );
        assert!(!is_probable_prime(&n));
        let ring = ConstDivisor::new(n.clone());
        assert_eq!(valuation_ubig(n.clone() - UBig::ONE, 2), 3);
        for j in 2..=65u64 {
            assert!(
                ring.reduce(j).pow(&UBig::from(28_026_180u64)).is_one(),
                "{j}"
            );
        }
        assert!(nth_root(&ring.reduce(1), 2, &ring).is_none());
        let nonresidue = (2u64..)
            .map(|j| ring.reduce(j))
            .find(|c| c.sqrt().is_none())
            .expect("a composite has a quadratic non-residue");
        let ext = QuadraticExt::<Reduced>::new(&ring, nonresidue).unwrap();
        assert!(!<QuadraticExtElem<Reduced> as PowField>::prime_modulus_in(
            &ext
        ));
        assert_eq!(<QuadraticExtElem<Reduced> as PowField>::modulus_in(&ext), n);
        let ring = ConstDivisor::new(UBig::from(97u8));
        let ext = QuadraticExt::<Reduced>::least_nonresidue(&ring).unwrap();
        assert!(<QuadraticExtElem<Reduced> as PowField>::prime_modulus_in(
            &ext
        ));
        assert_eq!(
            <QuadraticExtElem<Reduced> as PowField>::modulus_in(&ext),
            UBig::from(97u8)
        );
    }

    /// `(re, im)` of a polynomial of degree ≤ 1 — the view the oracle is compared in.
    fn pair<C: crate::ring::Ring>(p: &PolyInCtx<C>) -> (C, C) {
        let zero = C::zero_in(p.ctx());
        (
            p.coeff(0).unwrap_or(&zero).clone(),
            p.coeff(1).unwrap_or(&zero).clone(),
        )
    }

    /// The extension battery over one base ring: `mul`/`sqr`/`pow`/`inv` against this
    /// crate's own polynomial arithmetic modulo `x² − c` (an oracle independent of the
    /// element type), and the field laws — the Frobenius is the conjugate, the norm is
    /// `a^(p+1)`, every nonzero element inverts.
    fn ext_battery<C: FpCoefficient>(ctx: &C::Ctx, rng: &mut Lcg) {
        let ext = QuadraticExt::<C>::least_nonresidue(ctx.clone()).unwrap();
        ext_battery_on(ext, rng);
    }

    /// [`ext_battery`] over an extension the caller names.
    fn ext_battery_on<C: FpCoefficient>(ext: QuadraticExt<C>, rng: &mut Lcg) {
        let ctx = ext.ctx();
        let p = ext.modulus();
        let c = ext.nonresidue().clone();
        assert!(C::sqrt_in(&c, ctx).is_none(), "c must be a non-residue");

        let to_poly = |e: &QuadraticExtElem<C>| {
            PolyInCtx::from_vec(ctx.clone(), vec![e.re().clone(), e.im().clone()])
        };
        let modulus = PolyInCtx::from_vec(
            ctx.clone(),
            vec![-c.clone(), C::zero_in(ctx), C::one_in(ctx)],
        );
        let rnd =
            |rng: &mut Lcg| ext.elem(C::from_word(rng.next(), ctx), C::from_word(rng.next(), ctx));
        let parts = |e: &QuadraticExtElem<C>| (e.re().clone(), e.im().clone());

        for _ in 0..8 {
            let (a, b) = (rnd(rng), rnd(rng));
            let prod = ext.mul(&a, &b);
            assert!(pair(&to_poly(&a).mul(&to_poly(&b)).rem(&modulus).unwrap()) == parts(&prod));
            let sq = ext.sqr(&a);
            assert!(pair(&to_poly(&a).sqr().rem(&modulus).unwrap()) == parts(&sq));
            let e = UBig::from(rng.next() >> 8) | UBig::ONE;
            let pw = ext.pow(&a, &e);
            assert!(pair(&to_poly(&a).powmod(&e, &modulus).unwrap()) == parts(&pw));

            // The extension is a ring: the sum and the difference are coordinatewise.
            let s = a.add(&b);
            assert!(parts(&s) == pair(&to_poly(&a).add(&to_poly(&b))));
            let d = a.sub(&b);
            assert!(parts(&d) == pair(&to_poly(&a).sub(&to_poly(&b))));
            assert!(a.sub(&a).is_zero());
            assert!(a.neg().neg() == a);

            // The field laws: a^p = conj(a), N(a) = a^(p+1) = a·conj(a), a·a⁻¹ = 1.
            assert!(ext.pow(&a, &p) == a.conj());
            let norm = ext.norm(&a);
            assert!(ext.pow(&a, &(p.clone() + UBig::ONE)).to_base() == Some(norm.clone()));
            assert!(
                pair(&to_poly(&a).mul(&to_poly(&a.conj())).rem(&modulus).unwrap())
                    == (norm.clone(), C::zero_in(ctx))
            );
            if a.is_zero() {
                assert!(ext.inv(&a).is_none());
            } else {
                let inv = ext.inv(&a).unwrap();
                assert!(ext.mul(&a, &inv) == ext.one());
                assert!(pair(&to_poly(&a).inverse(&modulus).unwrap().unwrap()) == parts(&inv));
                // The inverse is the conjugate over the norm: a⁻¹·N(a) = conj(a).
                assert!(ext.mul(&inv, &ext.from_base(norm.clone())) == a.conj());
            }
        }

        // Embedding, the identities, and the accessors.
        let x = C::from_word(rng.next(), ctx);
        let e = ext.from_base(x.clone());
        assert!(e.to_base() == Some(x.clone()));
        assert!(parts(&e) == (x, C::zero_in(ctx)));
        assert!(
            ext.elem(C::zero_in(ctx), C::one_in(ctx))
                .to_base()
                .is_none()
        );
        assert!(parts(&ext.one()) == (C::one_in(ctx), C::zero_in(ctx)));
        assert!(ext.zero().is_zero());
    }

    #[test]
    fn quadratic_extension_against_the_polynomial_oracle() {
        let mut rng = Lcg(0x5EED_0004);
        // The non-residue choices among them: 7 ≡ 3 (mod 8) gives c = −1, 13 ≡ 5 (mod 8)
        // gives c = 2, 17 ≡ 1 (mod 8) takes the scan and gives c = 3; 2^61 − 1 and
        // 2^127 − 1 are both ≡ 7 (mod 8), so c = −1 again, at sizes the small-word
        // double-and-add never sees. (No least choice here reaches the general `Elem`
        // reduction, which needs a non-residue of 16 or more — `the_general_scale_branch`
        // names one.)
        for p in [7u64, 13, 17, 2305843009213693951] {
            let ring = ConstDivisor::new(UBig::from(p));
            ext_battery::<Reduced>(&&ring, &mut rng);
        }
        let ring = ConstDivisor::new(UBig::from(2u8).pow(127) - UBig::ONE);
        ext_battery::<Reduced>(&&ring, &mut rng);
        let monty = MontgomeryRepr::new(UBig::from(2305843009213693951u64));
        ext_battery::<Montgomery>(&&monty, &mut rng);
    }

    #[test]
    fn the_general_scale_branch() {
        // `Scale::Elem`: a non-residue of 16 or more, whose reduction of an `s²` term is
        // one general product rather than a double-and-add. The least choices never get
        // there (17's is 3), so the non-residue is named: 17 over 𝔽₂₃, and −4 over
        // 1 000 000 007 — ≡ 3 (mod 4), where −1 is the least choice and −4 = −(2²) is a
        // non-residue all the same — on both backends.
        let mut rng = Lcg(0x5EED_0007);
        let ring = ConstDivisor::new(UBig::from(23u8));
        let ext = QuadraticExt::<Reduced>::new(&ring, ring.reduce(17)).unwrap();
        assert_eq!(ext.nonresidue().residue(), UBig::from(17u8));
        ext_battery_on(ext, &mut rng);
        let ring = ConstDivisor::new(UBig::from(1_000_000_007u32));
        let ext = QuadraticExt::<Reduced>::new(&ring, ring.reduce(1_000_000_003u32)).unwrap();
        assert_eq!(ext.nonresidue().residue(), UBig::from(1_000_000_003u32));
        ext_battery_on(ext, &mut rng);
        let monty = MontgomeryRepr::new(UBig::from(1_000_000_007u32));
        let ext = QuadraticExt::<Montgomery>::new(&monty, monty.reduce(1_000_000_003u32)).unwrap();
        ext_battery_on(ext, &mut rng);
    }

    #[test]
    fn least_nonresidue_scans_as_far_as_it_takes() {
        // A prime can have every small odd number a square: p ≡ 1 (mod 8·3·5·7⋯131) makes
        // each odd number below 131 a square, by quadratic reciprocity. The least odd
        // non-residue of this one is 137 — past any fixed count of candidates, and found
        // all the same, on both backends; and the extension it builds is a field.
        let p: UBig = "92557780313262482375761436284744496670507530271662881"
            .parse()
            .unwrap();
        assert!(is_probable_prime(&p));
        let ring = ConstDivisor::new(p.clone());
        let ext = QuadraticExt::<Reduced>::least_nonresidue(&ring).unwrap();
        assert_eq!(ext.nonresidue().residue(), UBig::from(137u8));
        // Every odd number below it is a square — dashu-int's roots say so.
        for j in (3..137u64).step_by(2) {
            assert!(ring.reduce(j).sqrt().is_some(), "{j} is a square mod p");
        }
        ext_battery_on(ext, &mut Lcg(0x5EED_0008));
        let monty = MontgomeryRepr::new(p.clone());
        let ext = QuadraticExt::<Montgomery>::least_nonresidue(&monty).unwrap();
        assert_eq!(ext.nonresidue().residue_ubig(), UBig::from(137u8));
        ext_battery_on(ext, &mut Lcg(0x5EED_0009));
    }

    #[test]
    fn one_value_one_extension() {
        // Two extensions of one base field share the element type, and an element
        // remembers which one made it: equality never crosses (the same coordinates are
        // different values in the two fields), and an operation that depends on `s² = c`
        // refuses the other extension's element — the product would have been computed in
        // the wrong basis, silently. The coordinatewise sum and difference check as well.
        let ring = ConstDivisor::new(UBig::from(19u8));
        let (e2, e3) = (
            QuadraticExt::<Reduced>::new(&ring, ring.reduce(2)).unwrap(),
            QuadraticExt::<Reduced>::new(&ring, ring.reduce(3)).unwrap(),
        );
        let (s2, s3) = (
            e2.elem(ring.reduce(0), ring.reduce(1)),
            e3.elem(ring.reduce(0), ring.reduce(1)),
        );
        // s² = c in each: the difference the check protects.
        assert_eq!(e2.sqr(&s2).to_base(), Some(ring.reduce(2)));
        assert_eq!(e3.sqr(&s3).to_base(), Some(ring.reduce(3)));
        assert_ne!(s2, s3);
        let x = e2.elem(ring.reduce(5), ring.reduce(7));
        assert_ne!(x, e3.elem(ring.reduce(5), ring.reduce(7)));
        assert_eq!(x, x.clone());
        // The same non-residue over the same ring is the same extension.
        let e2_again = QuadraticExt::<Reduced>::new(&ring, ring.reduce(2)).unwrap();
        assert_eq!(x, e2_again.elem(ring.reduce(5), ring.reduce(7)));
        assert_eq!(e2_again.sqr(&x), e2.sqr(&x));
        assert_eq!(x.conj().conj(), x);
        assert_eq!(x.add(&x).sub(&x), x);
        let checks: Vec<Box<dyn Fn()>> = vec![
            Box::new(|| {
                e2.mul(&x, &s3);
            }),
            Box::new(|| {
                e2.sqr(&s3);
            }),
            Box::new(|| {
                e2.pow(&s3, &UBig::from(5u8));
            }),
            Box::new(|| {
                e2.norm(&s3);
            }),
            Box::new(|| {
                e2.inv(&s3);
            }),
            Box::new(|| {
                e2.nth_root(&s3, 2);
            }),
            Box::new(|| {
                x.add(&s3);
            }),
            Box::new(|| {
                x.sub(&s3);
            }),
        ];
        for caught in checks {
            assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(caught)).is_err());
        }
    }

    #[test]
    fn the_nonresidue_choice_and_the_gate() {
        let of = |m: u64| ConstDivisor::new(UBig::from(m));
        // p ≡ 3 (mod 4): −1; p ≡ 5 (mod 8): 2; p ≡ 1 (mod 8): the least odd non-residue.
        let (r7, r13, r17) = (of(7), of(13), of(17));
        assert_eq!(
            QuadraticExt::<Reduced>::least_nonresidue(&r7)
                .unwrap()
                .nonresidue()
                .residue(),
            UBig::from(6u8)
        );
        assert_eq!(
            QuadraticExt::<Reduced>::least_nonresidue(&r13)
                .unwrap()
                .nonresidue()
                .residue(),
            UBig::from(2u8)
        );
        assert_eq!(
            QuadraticExt::<Reduced>::least_nonresidue(&r17)
                .unwrap()
                .nonresidue()
                .residue(),
            UBig::from(3u8)
        );
        let ext = QuadraticExt::<Reduced>::least_nonresidue(&r7).unwrap();
        assert_eq!(format!("{:?}", ext.one()), "(1 (mod 7)) + (0 (mod 7))·s");
        // 𝔽₂ has no non-residue: every element is a square.
        assert!(QuadraticExt::<Reduced>::least_nonresidue(&of(2)).is_none());

        // The gate: squares and zero are refused, non-residues accepted — on both backends.
        for square in [0u64, 1, 2, 4] {
            assert!(QuadraticExt::<Reduced>::new(&r7, r7.reduce(square)).is_none());
        }
        for nonresidue in [3u64, 5, 6] {
            assert!(QuadraticExt::<Reduced>::new(&r7, r7.reduce(nonresidue)).is_some());
        }
        let m11 = MontgomeryRepr::new(UBig::from(11u8));
        assert!(QuadraticExt::<Montgomery>::new(&m11, m11.reduce(1)).is_none());
        assert!(QuadraticExt::<Montgomery>::new(&m11, m11.reduce(2)).is_some());
    }

    #[test]
    fn sqrt_nonresidue_lives_in_the_extension() {
        // Every non-residue `d` of the base field has its root here, `(z·s)² = d`; a
        // square is refused — its roots are down in the base field.
        let ring = ConstDivisor::new(UBig::from(17u8));
        let ext = QuadraticExt::<Reduced>::least_nonresidue(&ring).unwrap();
        let squares: Vec<u64> = (0..17u64).map(|x| x * x % 17).collect();
        for d in 0..17u64 {
            let d = ring.reduce(d);
            let residue: u64 = d.residue().to_string().parse().unwrap();
            let root = ext.sqrt_nonresidue(&d);
            if squares.contains(&residue) {
                assert!(root.is_none(), "{residue} is a square");
            } else {
                let root = root.unwrap();
                assert!(
                    root.to_base().is_none(),
                    "the root is outside the base field"
                );
                assert_eq!(ext.mul(&root, &root).to_base(), Some(d));
            }
        }
    }

    #[test]
    fn nth_root_in_the_quadratic_extension() {
        // The group has order p² − 1, so v_q(p² − 1) = v_q(p − 1) + v_q(p + 1). For the
        // cube: p ≡ 1 (mod 3) with v₃(p − 1) = 1, 2, 3 and p ≡ 2 (mod 3) with
        // v₃(p + 1) = 1, 2, 3, 4 — both sides of the cubic's residue table.
        let mut rng = Lcg(0x5EED_0005);
        for p in [7u64, 19, 109, 5, 17, 53, 647] {
            let ring = ConstDivisor::new(UBig::from(p));
            let ext = QuadraticExt::<Reduced>::least_nonresidue(&ring).unwrap();
            let order = ext.modulus().pow(2) - UBig::ONE;
            let rnd = |rng: &mut Lcg| {
                ext.elem(
                    Reduced::from_word(rng.next() % p, &&ring),
                    Reduced::from_word(rng.next() % p, &&ring),
                )
            };
            for q in [2usize, 3, 5, 7, 9] {
                let q_big = UBig::from(q);
                for _ in 0..4 {
                    let a = ext.pow(&rnd(&mut rng), &q_big);
                    let r = ext
                        .nth_root(&a, q)
                        .expect("a q-th power in F_p² has a root");
                    assert_eq!(ext.pow(&r, &q_big), a);
                }
                if (&order % &q_big).is_zero() {
                    // A certified non-q-th-power is refused.
                    let mut refused = 0;
                    for _ in 0..64 {
                        let a = rnd(&mut rng);
                        if ext.pow(&a, &(&order / &q_big)) != ext.one() {
                            assert!(ext.nth_root(&a, q).is_none());
                            refused += 1;
                            break;
                        }
                    }
                    assert_eq!(
                        refused, 1,
                        "a non-q-th-power exists in F_p² when q | p² − 1"
                    );
                }
                // The conventions carry over.
                assert!(ext.nth_root(&ext.zero(), q).unwrap().is_zero());
                let a = rnd(&mut rng);
                assert_eq!(ext.nth_root(&a, 1), Some(a.clone()));
            }
        }
    }
}
