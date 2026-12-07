//! The [`Radius`] type — a nonnegative magnitude bound, the radius of a [`Ball`](crate::Ball).
//!
//! A `Radius` is the one new primitive `dashu-ball` introduces: a fixed-width normalized binary
//! significand `man · 2^exp` together with the two sentinels `0` and `+∞`, with the defining
//! property that
//! **every operation rounds away from zero**. A `Radius` is therefore a rigorous *upper bound* by
//! construction — the single invariant on which all of ball arithmetic's soundness rests.
//!
//! # Representation
//!
//! `man` is a fixed 64-bit significand (the significand is `RADIUS_BITS` = 64 bits wide; products
//! are formed in a `u128`); `exp` is an [`isize`]. The value of a finite, nonzero `Radius` is
//! `man · 2^(exp − RADIUS_BITS)`, with the significand normalized so its top bit is always set
//! (`man ∈ [2^(RADIUS_BITS−1), 2^RADIUS_BITS)`). Two sentinels use a zero significand: `man == 0,
//! exp == 0` is `0`, and `man == 0, exp == isize::MAX` is `+∞`. The maximal exponent is reserved
//! for `+∞`, so it can never collide with a finite value; exponent arithmetic saturates, and
//! saturating past the limit yields `+∞` (a sound over-bound) rather than wrapping.
//!
//! The field is [`isize`] — exactly the [`Repr`](dashu_float::Repr) exponent's type and width
//! (16 bytes on 64-bit platforms) — while the *intermediate* exponent arithmetic (the
//! transcendental folds, the power-of-two helpers) runs at [`i128`] width and narrows into the
//! field with saturation (`narrow_exp`). A wider `i128` field was tried before (the
//! `dashu-float` 0.6.1 fix: the radius bookkeeping of `exp(x)` for `x ≈ 10^19` needs an
//! exponent of `≈ 1.6·10^19 > isize::MAX`) and traded back for the halved size: past the
//! `isize` ceiling such bounds saturate to `+∞` — still sound, just loose. The public
//! `isize`-taking constructors (`from_pow2`, `mul_pow2`, `cmp_pow2`) route through those
//! `i128` helpers.
//!
//! # Rounding direction
//!
//! The *public* surface rounds up only, preserving "a `Radius` is always an upper bound." The
//! downward-rounded operations used internally by radius propagation — where a magnitude appears
//! in a denominator or as a Lipschitz constant — are exposed as `pub(crate)` `_down` twins.

use dashu_base::Abs;
use dashu_float::Repr;
use dashu_int::IBig;
use std::cmp::Ordering;
use std::fmt::{self, Debug, Display, Formatter};

/// Number of significand bits in a [`Radius`] — a fixed 64 bits, wider than `f64`'s 53-bit mantissa.
pub const RADIUS_BITS: u32 = 64;

/// The smallest normalized significand: exactly half a unit, `2^(RADIUS_BITS − 1)`. A [`Radius`] whose
/// significand equals this is an exact power of two.
pub const RADIUS_ONE_HALF: u64 = 1 << (RADIUS_BITS - 1);

/// A nonnegative magnitude bound — the radius of a ball (`mid ± rad`).
///
/// Represents `man · 2^(exp − RADIUS_BITS)` with a fixed-width normalized significand, plus the
/// sentinels `0` and `+∞`. **Every operation rounds away from zero**, so a `Radius` is a rigorous
/// upper bound by construction.
///
/// `Copy` and allocation-free: radii flow through tight loops by value, never hitting the borrow
/// checker or the heap.
///
/// # Examples
///
/// ```
/// use dashu_ball::Radius;
/// use dashu_ball::radius::RADIUS_BITS;
///
/// // powers of two are exact
/// assert_eq!(Radius::from_pow2(10).to_f64(), 1024.0);
/// // 3 · 5 = 15, which encloses 2^3 and is enclosed by 2^4
/// let m = Radius::from_u64(3).mul(&Radius::from_u64(5));
/// assert!(m.cmp_pow2(3) != std::cmp::Ordering::Less); // 15 >= 8
/// assert_eq!(m.cmp_pow2(4), std::cmp::Ordering::Less); // 15 < 16
/// # let _ = RADIUS_BITS;
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Radius {
    /// Fixed-width normalized significand. `0` selects the special value named by [`exp`](Radius).
    pub(crate) man: u64,
    /// `man == 0, exp == 0` ⇒ `0`; `man == 0, exp == isize::MAX` ⇒ `+∞`; else the value is
    /// `man · 2^(exp − RADIUS_BITS)`.
    pub(crate) exp: isize,
}

impl Radius {
    // ========================================================================
    // Sentinels & predicates
    // ========================================================================

    /// The magnitude `0`.
    pub const ZERO: Radius = Radius { man: 0, exp: 0 };

    /// The magnitude `+∞`.
    pub const INFINITY: Radius = Radius {
        man: 0,
        exp: isize::MAX,
    };

    /// The magnitude `1`.
    pub const ONE: Radius = Radius {
        man: RADIUS_ONE_HALF,
        exp: 1,
    };

    /// Returns `true` if this is the `0` sentinel.
    #[inline]
    pub const fn is_zero(&self) -> bool {
        self.man == 0 && self.exp == 0
    }

    /// Returns `true` if this is the `+∞` sentinel.
    #[inline]
    pub const fn is_infinite(&self) -> bool {
        self.man == 0 && self.exp != 0
    }

    /// Returns `true` if this is finite (i.e. not `+∞`; `0` counts as finite).
    #[inline]
    pub const fn is_finite(&self) -> bool {
        !self.is_infinite()
    }

    /// Returns `true` if this is a special value (`0` or `+∞`), i.e. the significand is zero.
    #[inline]
    pub const fn is_special(&self) -> bool {
        self.man == 0
    }

    /// Read the raw significand (`0` for a sentinel).
    #[inline]
    pub const fn significand(&self) -> u64 {
        self.man
    }

    /// Read the raw exponent.
    ///
    /// For a finite nonzero `Radius`, the value is
    /// `self.significand() · 2^(self.exponent() − RADIUS_BITS)`. `0` for the zero sentinel,
    /// `isize::MAX` for `+∞`.
    #[inline]
    pub const fn exponent(&self) -> isize {
        self.exp
    }

    /// Destructure into `(significand, exponent)`.
    #[inline]
    pub const fn to_parts(self) -> (u64, isize) {
        (self.man, self.exp)
    }

    // ========================================================================
    // Construction (all round up — a `Radius` is an upper bound)
    // ========================================================================

    /// The exact power of two `2^exp`.
    ///
    /// Every `isize` exponent except the topmost yields a finite `Radius`; an exponent whose stored
    /// form overflows the `isize` field saturates to [`Radius::INFINITY`] (a sound over-bound).
    pub const fn from_pow2(exp: isize) -> Radius {
        // value = 2^exp  ⇔  man = RADIUS_ONE_HALF, stored_exp = exp + 1
        Radius::from_pow2_stored(exp as i128 + 1)
    }

    /// `2^e` at the internal `i128` exponent width — the saturation-capable counterpart of the
    /// public [`from_pow2`](Radius::from_pow2) (whose `isize` parameter is narrower), narrowing
    /// into the `isize` field. Used by the internal folds (`exp_huge`, the base-≠-2 helpers) and
    /// `mul_pow2_i128`.
    pub(crate) const fn from_pow2_i128(e: i128) -> Radius {
        Radius::from_pow2_stored(e.saturating_add(1))
    }

    /// Assemble the power of two with *stored* exponent `e` (`man = RADIUS_ONE_HALF`), given at
    /// the internal `i128` width and narrowed into the `isize` field; the reserved `isize::MAX`
    /// maps to `+∞`.
    #[inline]
    const fn from_pow2_stored(e: i128) -> Radius {
        let e = narrow_exp(e);
        if e == isize::MAX {
            Radius::INFINITY
        } else {
            Radius {
                man: RADIUS_ONE_HALF,
                exp: e,
            }
        }
    }

    /// The smallest `Radius` bounding `x` from above. `x == 0` yields [`Radius::ZERO`].
    ///
    /// Because the significand is 64 bits wide, every `u64` is represented *exactly*.
    pub fn from_u64(x: u64) -> Radius {
        if x == 0 {
            Radius::ZERO
        } else {
            let n = 64 - x.leading_zeros(); // significant bits in x
            build(x << (64 - n), i128::from(n))
        }
    }

    /// The smallest `Radius` bounding the `u128` `x` from above (rounded up when it exceeds the
    /// 64-bit significand).
    pub fn from_u128(x: u128) -> Radius {
        from_u128_rounded(x, true)
    }

    /// The smallest `Radius` bounding the magnitude of `n` from above (sign ignored). Large integers
    /// (more than `RADIUS_BITS` bits) are rounded up to the significand width. The magnitude is read
    /// through [`IBig`]'s own bit-level operators.
    pub fn from_int(n: &IBig) -> Radius {
        from_int_rounded(n, true)
    }

    /// The smallest `Radius` bounding the magnitude of the binary float `repr` from above
    /// (`significand · 2^exponent`, sign ignored).
    ///
    /// **An infinite `repr` yields `ZERO`, not a bound** (the significand is `0`) — callers that
    /// may see infinite midpoints must special-case them (`Radius::from_repr_lower` maps `±∞` to
    /// [`Radius::INFINITY`]; `Ball::mid_mag` and `Ball::mag_lower` do the special-casing at the ball
    /// level). This asymmetry is deliberate: every radius-propagation call site runs *after* the
    /// `±∞`-midpoint branches, and the overflow convention wants `from_repr(∞-result) = 0` (a
    /// point-infinity ball carries radius zero).
    pub fn from_repr(repr: &Repr<2>) -> Radius {
        Radius::from_int(repr.significand()).mul_pow2(repr.exponent())
    }

    /// The largest `Radius` bounding the magnitude of the binary float `repr` from below
    /// (`significand · 2^exponent`, sign ignored) — the lower-bound twin of [`Radius::from_repr`],
    /// used by radius propagation wherever a midpoint magnitude appears in a denominator. `0` →
    /// [`Radius::ZERO`]; `±∞` → [`Radius::INFINITY`] (an infinite midpoint has no finite lower bound).
    pub(crate) fn from_repr_lower(repr: &Repr<2>) -> Radius {
        if repr.significand().is_zero() {
            // ±0 has magnitude 0; ±∞ has no finite lower bound
            return if repr.is_infinite() {
                Radius::INFINITY
            } else {
                Radius::ZERO
            };
        }
        from_int_rounded(repr.significand(), false).mul_pow2(repr.exponent())
    }

    /// The smallest `Radius` bounding the magnitude of a binary [`dashu_float::FBig`] from above.
    ///
    /// Only base-2 floats are supported (a ball's midpoint is always binary); convert a decimal
    /// float to base 2 first if a magnitude bound is needed.
    pub fn from_fbig<R: dashu_float::round::Round>(x: &dashu_float::FBig<R, 2>) -> Radius {
        Radius::from_repr(x.repr())
    }

    /// The smallest `Radius` bounding `|c|` from above.
    ///
    /// Because a `Radius` significand is 64 bits wide — wider than `f64`'s 53-bit mantissa — every
    /// finite `f64` is represented *exactly*; the result equals `|c|`. `±0` yields [`Radius::ZERO`];
    /// `±∞` and `NaN` yield [`Radius::INFINITY`].
    pub fn from_f64(c: f64) -> Radius {
        Self::from_f64_pow2(c, 0)
    }

    /// Exact `Radius` for `c · 2^e` (every finite `f64` fits exactly in a `Radius` significand), at
    /// the internal `i128` exponent width (the
    /// `sqrt`/`rsqrt` bounds scale by half the field exponent). Crate-internal: the transcendental
    /// bounds build their `f64` estimates through this.
    pub(crate) fn from_f64_pow2(c: f64, e: i128) -> Radius {
        if c == 0.0 {
            return Radius::ZERO;
        }
        if c.is_nan() || c.is_infinite() {
            return Radius::INFINITY;
        }
        let bits = c.to_bits();
        let abs = bits & !(1u64 << 63); // clear sign bit
        let exp_bits = ((abs >> 52) & 0x7ff) as i128;
        let mant52 = abs & 0xf_ffff_ffff_ffff;
        // value = m · 2^(e2 + e), with m a ≤53-bit integer
        let (m, e2): (u64, i128) = if exp_bits == 0 {
            (mant52, -1074) // subnormal
        } else {
            ((1u64 << 52) | mant52, exp_bits - 1023 - 52)
        };
        if m == 0 {
            Radius::ZERO
        } else {
            Self::from_u64(m).mul_pow2_i128(e.saturating_add(e2))
        }
    }

    // ========================================================================
    // Powers-of-two comparison & f64 conversion
    // ========================================================================

    /// Compare this magnitude against the power of two `2^e`.
    ///
    /// Returns `Equal` only when `self` is exactly `2^e`.
    pub fn cmp_pow2(&self, e: isize) -> Ordering {
        if self.is_special() {
            return if self.is_zero() {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        // finite nonzero: value ∈ [2^(exp−1), 2^exp); exactly 2^e iff power-of-two with exp = e+1
        if self.man == RADIUS_ONE_HALF {
            let eq_exp = self.exp.saturating_sub(1);
            if eq_exp == e {
                Ordering::Equal
            } else if eq_exp < e {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        } else if self.exp <= e {
            Ordering::Less
        } else {
            Ordering::Greater
        }
    }

    /// An `f64` approximation of the magnitude.
    ///
    /// **Not** a bound — an approximation for logging and heuristics. `0` → `0.0`, `+∞` →
    /// `f64::INFINITY`; out-of-range values saturate. Uses direct `f64` exponent manipulation
    /// (`f64` exposes no `ldexp` method).
    pub fn to_f64(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        if self.is_infinite() {
            return f64::INFINITY;
        }
        let e = self.exp.saturating_sub(RADIUS_BITS as isize);
        if e > 1023 {
            return f64::INFINITY; // also guards against the `isize` cast below
        }
        // deep-underflow exponents collapse to ±0 inside `ldexp_approx`; clamp so the cast is exact
        ldexp_approx(self.man as f64, e.max(-2048))
    }

    // ========================================================================
    // Arithmetic — round up (the public direction)
    // ========================================================================

    /// `self + other`, rounded up. `+∞` propagates; `0` is the identity.
    pub fn add(&self, other: &Radius) -> Radius {
        if self.is_zero() {
            return *other;
        }
        if other.is_zero() {
            return *self;
        }
        if self.is_infinite() || other.is_infinite() {
            return Radius::INFINITY;
        }
        let (mx, ex) = self.to_parts();
        let (my, ey) = other.to_parts();
        add_impl(mx, ex, my, ey, true)
    }

    /// An upper bound on `max(0, self − other)`, rounded up and floored at `0`.
    ///
    /// (Rounds the difference *up*, never negative.)
    pub fn sub(&self, other: &Radius) -> Radius {
        if self.is_infinite() {
            return Radius::INFINITY;
        }
        if other.is_infinite() {
            return Radius::ZERO;
        }
        if self.is_zero() || other.is_zero() {
            return *self; // 0 − y = 0 ;  x − 0 = x
        }
        let (mx, ex) = self.to_parts();
        let (my, ey) = other.to_parts();
        sub_impl(mx, ex, my, ey, true)
    }

    /// `self · other`, rounded up. `0 · ∞ = 0` (a zero bound times anything is still a zero
    /// bound — the convention the radius-propagation formulas rely on).
    pub fn mul(&self, other: &Radius) -> Radius {
        if self.is_zero() || other.is_zero() {
            Radius::ZERO
        } else if self.is_infinite() || other.is_infinite() {
            Radius::INFINITY
        } else {
            let (mx, ex) = self.to_parts();
            let (my, ey) = other.to_parts();
            let prod = (mx as u128) * (my as u128);
            let man = ((prod >> RADIUS_BITS) + 1) as u64; // +1 = round up
            finish_fixmul(man, ex.saturating_add(ey))
        }
    }

    /// `self / other`, rounded up. Division by a magnitude that is `0` yields `+∞`.
    pub fn div(&self, other: &Radius) -> Radius {
        if self.is_special() || other.is_special() {
            if other.is_zero() || self.is_infinite() {
                Radius::INFINITY
            } else {
                Radius::ZERO
            }
        } else {
            let (mx, ex) = self.to_parts();
            let (my, ey) = other.to_parts();
            let q = (((mx as u128) << RADIUS_BITS) / (my as u128)) + 1;
            norm_large_up(q, ex.saturating_sub(ey))
        }
    }

    /// `1 / self`, rounded up. `inv(0) = +∞`.
    #[inline]
    pub fn inv(&self) -> Radius {
        Radius::ONE.div(self)
    }

    /// `self · 2^e`. Sentinels pass through unchanged.
    pub fn mul_pow2(&self, e: isize) -> Radius {
        self.mul_pow2_i128(e as i128)
    }

    /// [`mul_pow2`](Self::mul_pow2) at the internal `i128` exponent width — the fold helpers
    /// (`exp_huge`, `from_f64_pow2`, `root`) scale by exponents derived at that width; the sum
    /// narrows back into the `isize` field with saturation.
    pub(crate) fn mul_pow2_i128(&self, e: i128) -> Radius {
        if self.is_special() {
            *self
        } else {
            build(self.man, (self.exp as i128).saturating_add(e))
        }
    }

    /// `self + x · y`, rounded up.
    ///
    /// This is currently computed as `self.add(x.mul(y))` — sound (both inner ops round up), at
    /// most one ulp looser than a fused kernel. A fused kernel can replace it later.
    #[inline]
    pub fn addmul(&self, x: &Radius, y: &Radius) -> Radius {
        self.add(&x.mul(y))
    }

    /// `self^n`, rounded up (left-to-right binary exponentiation).
    ///
    /// `∞^n = ∞` for all `n` (including `n == 0`); `x^0 = 1` otherwise.
    pub fn pow(&self, n: usize) -> Radius {
        if self.is_infinite() {
            return Radius::INFINITY;
        }
        match n {
            0 => Radius::ONE,
            1 => *self,
            2 => self.mul(self),
            _ => {
                let bits = usize_bit_len(n);
                let mut y = *self;
                for i in (0..bits - 1).rev() {
                    y = y.mul(&y);
                    if (n >> i) & 1 == 1 {
                        y = y.mul(self);
                    }
                }
                y
            }
        }
    }

    // `min` / `max` are inherited from the `Ord` impl below (`a.min(b)`, `b.max(a)`).

    // ========================================================================
    // pub(crate) round-DOWN twins (lower bounds; used by radius propagation)
    // ========================================================================

    /// A lower bound on `self + other`.
    #[allow(dead_code)] // wired up by radius propagation in Stage 6
    pub(crate) fn add_down(&self, other: &Radius) -> Radius {
        if self.is_zero() {
            return *other;
        }
        if other.is_zero() {
            return *self;
        }
        if self.is_infinite() || other.is_infinite() {
            return Radius::INFINITY;
        }
        let (mx, ex) = self.to_parts();
        let (my, ey) = other.to_parts();
        add_impl(mx, ex, my, ey, false)
    }

    /// A lower bound on `max(0, self − other)`.
    #[allow(dead_code)] // wired up by radius propagation in Stage 6
    pub(crate) fn sub_down(&self, other: &Radius) -> Radius {
        if other.is_zero() {
            return *self;
        }
        if self.is_zero() || other.is_infinite() {
            return Radius::ZERO;
        }
        if self.is_infinite() {
            return Radius::INFINITY;
        }
        let (mx, ex) = self.to_parts();
        let (my, ey) = other.to_parts();
        sub_impl(mx, ex, my, ey, false)
    }

    /// A lower bound on `self · other`.
    #[allow(dead_code)] // wired up by radius propagation in Stage 6
    pub(crate) fn mul_down(&self, other: &Radius) -> Radius {
        if self.is_zero() || other.is_zero() {
            Radius::ZERO
        } else if self.is_infinite() || other.is_infinite() {
            Radius::INFINITY
        } else {
            let (mx, ex) = self.to_parts();
            let (my, ey) = other.to_parts();
            let prod = (mx as u128) * (my as u128);
            let man = (prod >> RADIUS_BITS) as u64; // floor — no +1
            finish_fixmul(man, ex.saturating_add(ey))
        }
    }

    /// A lower bound on `self / other`.
    #[allow(dead_code)] // wired up by radius propagation in Stage 6
    pub(crate) fn div_down(&self, other: &Radius) -> Radius {
        if self.is_special() || other.is_special() {
            if self.is_infinite() && !other.is_infinite() {
                Radius::INFINITY
            } else {
                Radius::ZERO
            }
        } else {
            let (mx, ex) = self.to_parts();
            let (my, ey) = other.to_parts();
            let q = ((mx as u128) << RADIUS_BITS) / (my as u128); // floor
            norm_large_down(q, ex.saturating_sub(ey))
        }
    }

    /// A lower bound on `1 / self`.
    #[inline]
    #[allow(dead_code)] // wired up by radius propagation in Stage 6
    pub(crate) fn inv_down(&self) -> Radius {
        Radius::ONE.div_down(self)
    }

    /// A lower bound on `self^n`.
    #[allow(dead_code)] // wired up by radius propagation in Stage 6
    pub(crate) fn pow_down(&self, n: usize) -> Radius {
        match n {
            0 => Radius::ONE,
            1 => *self,
            2 => self.mul_down(self),
            _ => {
                if self.is_infinite() {
                    return Radius::INFINITY;
                }
                let bits = usize_bit_len(n);
                let mut y = *self;
                for i in (0..bits - 1).rev() {
                    y = y.mul_down(&y);
                    if (n >> i) & 1 == 1 {
                        y = y.mul_down(self);
                    }
                }
                y
            }
        }
    }
}

// ============================================================================
// Ordering — Radius is genuinely totally ordered
// ============================================================================

impl PartialOrd for Radius {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Radius {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.man == other.man && self.exp == other.exp {
            return Ordering::Equal;
        }
        // sentinels (at most one side is special, since equality was ruled out)
        if self.is_zero() {
            return Ordering::Less;
        }
        if other.is_zero() {
            return Ordering::Greater;
        }
        if self.is_infinite() {
            return Ordering::Greater;
        }
        if other.is_infinite() {
            return Ordering::Less;
        }
        // both finite nonzero: compare by exponent, then significand
        match self.exp.cmp(&other.exp) {
            Ordering::Equal => self.man.cmp(&other.man),
            ord => ord,
        }
    }
}

// ============================================================================
// Display / Debug — the exact structural form
// ============================================================================

impl Display for Radius {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return write!(f, "0");
        }
        if self.is_infinite() {
            return write!(f, "inf");
        }
        // value = man · 2^(exp − RADIUS_BITS)
        write!(
            f,
            "({} * 2^{})",
            self.man,
            self.exp.saturating_sub(RADIUS_BITS as isize)
        )
    }
}

impl Debug for Radius {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "Radius({})", self)
    }
}

// ============================================================================
// Internal helpers
// ============================================================================

/// Saturating narrowing from the internal `i128` exponent width into the `isize` field.
#[inline]
const fn narrow_exp(e: i128) -> isize {
    if e >= isize::MAX as i128 {
        isize::MAX
    } else if e <= isize::MIN as i128 {
        isize::MIN
    } else {
        e as isize
    }
}

/// Assemble a `Radius` from an already-normalized significand and an exponent given at the
/// internal `i128` width, narrowing into the `isize` field with saturation; a narrowed `isize::MAX`
/// is the `+∞` sentinel.
#[inline]
pub(crate) const fn build(man: u64, exp: i128) -> Radius {
    let exp = narrow_exp(exp);
    if exp == isize::MAX {
        Radius::INFINITY
    } else {
        Radius { man, exp }
    }
}

/// Round a `u128` significand down to exactly `RADIUS_BITS` bits, rounding *up* and bumping the
/// exponent. `raw` must be in `[2^(RADIUS_BITS−1), 2^(RADIUS_BITS+1))` (at most one bit too large);
/// applied until stable (at most twice).
#[inline]
fn norm_large_up(mut raw: u128, mut exp: isize) -> Radius {
    let top: u128 = 1 << RADIUS_BITS;
    while raw >= top {
        raw = (raw >> 1) + (raw & 1); // ceil(raw / 2)
        exp = exp.saturating_add(1);
    }
    build(raw as u64, exp as i128)
}

/// Round a `u128` significand down to exactly `RADIUS_BITS` bits, rounding *down* and bumping the
/// exponent — the lower-bound counterpart of [`norm_large_up`].
#[inline]
fn norm_large_down(mut raw: u128, mut exp: isize) -> Radius {
    let top: u128 = 1 << RADIUS_BITS;
    while raw >= top {
        raw >>= 1; // floor(raw / 2)
        exp = exp.saturating_add(1);
    }
    build(raw as u64, exp as i128)
}

/// Finish a fixmul (`(prod >> RADIUS_BITS) [± 1]`): if the significand dropped below the normalized
/// range, shift it left once (value-preserving) and decrease the exponent.
#[inline]
fn finish_fixmul(mut man: u64, mut exp: isize) -> Radius {
    if man < RADIUS_ONE_HALF {
        man <<= 1;
        exp = exp.saturating_sub(1);
    }
    build(man, exp as i128)
}

/// Shared core of [`Radius::add`] / [`Radius::add_down`]. When `round_up` is true the smaller addend's
/// discarded bits are over-counted (`+1`); when false they are dropped (a lower bound). The
/// significand is left one bit too large and collapsed by [`norm_large_up`]/[`norm_large_down`].
fn add_impl(mx: u64, ex: isize, my: u64, ey: isize, round_up: bool) -> Radius {
    let shift = ex.saturating_sub(ey);
    if shift >= RADIUS_BITS as isize {
        // `other` is below one ulp of `self`: round up to self + 1 ulp, or down to self.
        let raw = if round_up { mx as u128 + 1 } else { mx as u128 };
        norm_step(raw, ex, round_up)
    } else if shift > 0 {
        let s = shift as u32;
        let raw = if round_up {
            mx as u128 + (my >> s) as u128 + 1
        } else {
            mx as u128 + (my >> s) as u128
        };
        norm_step(raw, ex, round_up)
    } else if shift == 0 {
        norm_step(mx as u128 + my as u128, ex, round_up)
    } else if shift <= -(RADIUS_BITS as isize) {
        let raw = if round_up { my as u128 + 1 } else { my as u128 };
        norm_step(raw, ey, round_up)
    } else {
        let s = (-shift) as u32;
        let raw = if round_up {
            my as u128 + (mx >> s) as u128 + 1
        } else {
            my as u128 + (mx >> s) as u128
        };
        norm_step(raw, ey, round_up)
    }
}

/// Dispatch a raw too-large significand to the up/down normalizer.
#[inline]
fn norm_step(raw: u128, exp: isize, round_up: bool) -> Radius {
    if round_up {
        norm_large_up(raw, exp)
    } else {
        norm_large_down(raw, exp)
    }
}

/// Shared core of [`Radius::sub`] / [`Radius::sub_down`]. Assumes both inputs finite & nonzero, and
/// that `self >= other` has already been established as `ex >= ey` by the caller's `ex < ey` guard.
fn sub_impl(mx: u64, ex: isize, my: u64, ey: isize, round_up: bool) -> Radius {
    if ex < ey {
        return Radius::ZERO;
    }
    let shift = ex.saturating_sub(ey);
    if shift == 0 {
        if mx <= my {
            return Radius::ZERO;
        }
        let d = (mx - my) as u128;
        from_u128_rounded(d, round_up).mul_pow2_i128(ex as i128 - RADIUS_BITS as i128)
    } else if shift >= RADIUS_BITS as isize {
        if round_up {
            // `other` is below one ulp: the tightest round-up is `self` itself.
            Radius { man: mx, exp: ex }
        } else {
            from_u128_rounded((mx - 1) as u128, false)
                .mul_pow2_i128(ex as i128 - RADIUS_BITS as i128)
        }
    } else {
        // shift in [1, 63]; the exact difference fits in a u128.
        let d = ((mx as u128) << shift as u32) - (my as u128);
        from_u128_rounded(d, round_up).mul_pow2_i128(ey as i128 - RADIUS_BITS as i128)
    }
}

/// Encode a `u128` magnitude into a normalized `Radius` with exponent `bit_len(x)`, rounding the
/// significand up (or down, when `round_up` is false) on any bit dropped below the 64-bit width.
/// The caller shifts the exponent afterwards (e.g. via [`Radius::mul_pow2`]) when a base exponent is
/// needed — this keeps "encode a magnitude" separate from "scale it".
fn from_u128_rounded(x: u128, round_up: bool) -> Radius {
    if x == 0 {
        return Radius::ZERO;
    }
    if x >> 64 == 0 {
        return Radius::from_u64(x as u64);
    }
    // x in [2^64, 2^128): n significant bits in [65, 128].
    let n = 128 - x.leading_zeros(); // u32
    let shift = n - 64;
    let hi = (x >> shift) as u64; // top 64 bits
    let has_low = x & ((1u128 << shift) - 1) != 0;
    let mm = (hi as u128) + ((has_low && round_up) as u128);
    if mm >> 64 != 0 {
        // +1 carried into bit 64: collapse to ONE_HALF, exponent up one more.
        build(RADIUS_ONE_HALF, i128::from(n) + 1)
    } else {
        build(mm as u64, i128::from(n))
    }
}

/// Encode an arbitrary-precision magnitude into a normalized `Radius` with exponent `bit_len(n)`,
/// rounding the significand up (or down, when `round_up` is false). The magnitude is read through
/// [`IBig`]'s own bit-level operators.
fn from_int_rounded(n: &IBig, round_up: bool) -> Radius {
    let mag = n.abs();
    if mag.is_zero() {
        return Radius::ZERO;
    }
    // Fast path: the magnitude fits in u64.
    if let Ok(v) = i64::try_from(&mag) {
        return Radius::from_u64(v.unsigned_abs());
    }
    // mag >= 2^63: binary-search the bit length, take the top 64 bits.
    let bit_len = bit_len_ibig(&mag);
    let shift = bit_len - 64;
    let top = &mag >> shift;
    let has_low = if shift == 0 {
        false
    } else {
        let mask = (IBig::ONE << shift) - IBig::ONE;
        !(&mag & &mask).is_zero()
    };
    let hi = i128::try_from(&top).expect("top 64 bits fit in i128") as u64;
    let mm = (hi as u128) + ((has_low && round_up) as u128);
    if mm >> 64 != 0 {
        build(
            RADIUS_ONE_HALF,
            i128::try_from(bit_len).unwrap_or(i128::MAX) + 1,
        )
    } else {
        build(mm as u64, i128::try_from(bit_len).unwrap_or(i128::MAX))
    }
}

/// The bit length of `n` (with `n >= 2^63`), by binary search on the powers of two.
fn bit_len_ibig(n: &IBig) -> usize {
    let one = IBig::ONE;
    let mut lo = 63usize; // n >= 2^63 is guaranteed by the caller
    let mut hi = 64usize;
    while (&one << hi).cmp(n) != Ordering::Greater {
        hi *= 2;
    }
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if (&one << mid).cmp(n) != Ordering::Greater {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo + 1
}

/// `m · 2^e` for a *normal, nonzero* `m`, via direct `f64` exponent manipulation (Rust's `f64`
/// exposes no `ldexp` method, and `powi` mishandles the subnormal range). Overflow yields `±∞`,
/// deep underflow yields `±0`. Used only by the approximate [`Radius::to_f64`].
fn ldexp_approx(m: f64, e: isize) -> f64 {
    let bits = m.to_bits();
    let sign = bits & (1u64 << 63);
    let exp_field = ((bits >> 52) & 0x7ff) as isize;
    let frac = bits & 0xf_ffff_ffff_ffff;
    let new_exp = exp_field + e; // `e` is clamped to ≤ 1023 by the caller ⇒ no `isize` overflow
    if new_exp >= 0x7ff {
        return f64::from_bits(sign | 0x7ff0_0000_0000_0000); // ±∞
    }
    if new_exp <= 0 {
        // subnormal or underflow
        if new_exp < -53 {
            return f64::from_bits(sign); // ±0
        }
        let shift = (1 - new_exp) as u32;
        let mant_with_implicit = frac | (1u64 << 52);
        let sub = mant_with_implicit >> shift;
        return f64::from_bits(sign | sub);
    }
    f64::from_bits(sign | ((new_exp as u64) << 52) | frac)
}

/// Number of significant bits of a `usize`.
#[inline]
fn usize_bit_len(n: usize) -> u32 {
    usize::BITS - n.leading_zeros()
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::Sign;
    use dashu_float::{Context, FBig, round::mode::Zero};
    use dashu_int::{IBig, UBig};
    use dashu_macros::ibig;

    /// The exact value of `m` as a base-2 `FBig`.
    fn radius_to_fbig(m: &Radius) -> FBig<Zero, 2> {
        if m.is_zero() {
            return FBig::from_repr(Repr::zero(), Context::new(0));
        }
        if m.is_infinite() {
            return FBig::from_repr(Repr::infinity(), Context::new(0));
        }
        let sig = IBig::from_parts(Sign::Positive, UBig::from(m.significand()));
        FBig::from_repr(
            Repr::new(sig, (m.exponent() as i128 - RADIUS_BITS as i128) as isize),
            Context::new(0),
        )
    }

    /// Exact `2^e`.
    fn pow2(e: isize) -> FBig<Zero, 2> {
        radius_to_fbig(&Radius::from_pow2(e))
    }

    /// Exact nonnegative integer.
    fn intv(n: u64) -> FBig<Zero, 2> {
        radius_to_fbig(&Radius::from_u64(n))
    }

    /// Exact `m · 2^e` (a dyadic rational; `e` may be negative).
    fn dyadic(m: u64, e: isize) -> FBig<Zero, 2> {
        FBig::from_repr(
            Repr::new(IBig::from_parts(Sign::Positive, UBig::from(m)), e),
            Context::new(0),
        )
    }

    /// Exact `u128`-valued integer (for large products).
    fn u128v(x: u128) -> FBig<Zero, 2> {
        FBig::from_repr(
            Repr::new(IBig::from_parts(Sign::Positive, UBig::from(x)), 0),
            Context::new(0),
        )
    }

    /// Normalization invariant: every nonzero finite `Radius` carries exactly `RADIUS_BITS` sig bits.
    fn assert_normalized(m: &Radius) {
        if m.is_special() {
            return;
        }
        assert_eq!(
            u64::BITS - m.significand().leading_zeros(),
            RADIUS_BITS,
            "Radius {:?} not normalized",
            m
        );
    }

    #[test]
    fn sentinels() {
        assert!(Radius::ZERO.is_zero());
        assert!(Radius::ZERO.is_finite());
        assert!(!Radius::ZERO.is_infinite());
        assert!(Radius::INFINITY.is_infinite());
        assert!(!Radius::INFINITY.is_finite());
        assert!(Radius::ONE.is_finite() && !Radius::ONE.is_zero());
        assert_eq!(radius_to_fbig(&Radius::ONE), intv(1));
        assert!(Radius::ZERO < Radius::ONE);
        assert!(Radius::ONE < Radius::INFINITY);
        assert!(Radius::ZERO < Radius::INFINITY);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn compact_layout() {
        // the isize exponent field halves `Radius` from 32 bytes (i128 field ⇒ 16-byte alignment)
        assert_eq!(std::mem::size_of::<Radius>(), 16);
    }

    #[test]
    fn construction_normalizes() {
        // from_u64: exact for ≤64-bit values
        assert_eq!(radius_to_fbig(&Radius::from_u64(1)), intv(1));
        assert_eq!(radius_to_fbig(&Radius::from_u64(7)), intv(7));
        assert_eq!(
            radius_to_fbig(&Radius::from_u64(u64::MAX)),
            u128v(u64::MAX as u128)
        );
        assert_normalized(&Radius::from_u64(0xdead_beef_cafe_babe));
        // from_u128: >64-bit values round up, stay normalized
        let big = Radius::from_u128((1u128 << 100) + 1);
        assert_normalized(&big);
        assert!(radius_to_fbig(&big) > pow2(100));
        assert!(radius_to_fbig(&big) <= pow2(101));
        // from_pow2: exact
        assert_eq!(radius_to_fbig(&Radius::from_pow2(0)), intv(1));
        assert_eq!(radius_to_fbig(&Radius::from_pow2(10)), intv(1024));
        assert_eq!(radius_to_fbig(&Radius::from_pow2(-3)), dyadic(1, -3));
    }

    #[test]
    fn from_f64_is_exact() {
        // round-trips through f64: the Radius equals |c| exactly
        for &c in &[0.1f64, 0.5, 3.5, 1024.0, 1e100, 1e-100, 123456789.0] {
            assert_eq!(Radius::from_f64(c).to_f64(), c, "{c}");
            assert_normalized(&Radius::from_f64(c));
        }
        // 0.1's f64 is slightly above the real 0.1; the Radius equals it, so it bounds 0.1 from above
        let m = Radius::from_f64(0.1);
        assert!(radius_to_fbig(&m) > dyadic(1, -4)); // > 1/16
        assert!(radius_to_fbig(&m) < dyadic(1, -3)); // < 1/8
        // negative input uses its magnitude
        assert_eq!(radius_to_fbig(&Radius::from_f64(-3.5)), dyadic(7, -1));
        // sentinels
        assert!(Radius::from_f64(0.0).is_zero());
        assert!(Radius::from_f64(-0.0).is_zero());
        assert!(Radius::from_f64(f64::INFINITY).is_infinite());
        assert!(Radius::from_f64(f64::NEG_INFINITY).is_infinite());
        assert!(Radius::from_f64(f64::NAN).is_infinite());
    }

    #[test]
    fn from_int_and_repr_round_up() {
        // small integers are exact
        assert_eq!(radius_to_fbig(&Radius::from_int(&ibig!(7))), intv(7));
        let n = ibig!(12345678901234567890);
        assert_eq!(
            radius_to_fbig(&Radius::from_int(&n)),
            FBig::<Zero, 2>::from_repr(Repr::new(n.clone(), 0), Context::new(0))
        );
        // a >64-bit integer rounds up: 2^128 − 1  <  m  ≤  2^128
        let big = IBig::from_parts(Sign::Positive, UBig::from(u128::MAX));
        let m = Radius::from_int(&big);
        assert_normalized(&m);
        assert!(radius_to_fbig(&m) >= u128v(u128::MAX));
        assert!(radius_to_fbig(&m) <= pow2(128));
    }

    #[test]
    fn ordering_table() {
        let tbl = [
            Radius::ZERO,
            Radius::from_pow2(-100),
            Radius::from_f64(0.5),
            Radius::ONE,
            Radius::from_u64(3),
            Radius::from_pow2(60),
            Radius::INFINITY,
        ];
        for i in 0..tbl.len() {
            for j in 0..tbl.len() {
                let ord = tbl[i].cmp(&tbl[j]);
                assert_eq!(tbl[i] <= tbl[j], ord != Ordering::Greater, "{i} {j}");
                assert_eq!(tbl[i] >= tbl[j], ord != Ordering::Less, "{i} {j}");
            }
        }
    }

    #[test]
    fn cmp_pow2_cases() {
        assert_eq!(Radius::from_pow2(5).cmp_pow2(5), Ordering::Equal);
        assert_eq!(Radius::from_pow2(5).cmp_pow2(4), Ordering::Greater);
        assert_eq!(Radius::from_pow2(5).cmp_pow2(6), Ordering::Less);
        assert_eq!(Radius::ONE.cmp_pow2(0), Ordering::Equal);
        // 3 is strictly between 2^1 and 2^2
        assert_eq!(Radius::from_u64(3).cmp_pow2(1), Ordering::Greater);
        assert_eq!(Radius::from_u64(3).cmp_pow2(2), Ordering::Less);
        // sentinels
        assert_eq!(Radius::ZERO.cmp_pow2(-1000), Ordering::Less);
        assert_eq!(Radius::INFINITY.cmp_pow2(1000), Ordering::Greater);
    }

    #[test]
    fn add_rounds_up_and_propagates_inf() {
        let s = Radius::from_u64(3).add(&Radius::from_u64(5));
        assert!(radius_to_fbig(&s) >= intv(8));
        assert_normalized(&s);
        // identity & infinity
        assert_eq!(Radius::ZERO.add(&Radius::ONE), Radius::ONE);
        assert!(Radius::ONE.add(&Radius::INFINITY).is_infinite());
        // worst-case normalization: two max significands force the two-step adjust cascade
        let a = Radius::from_u64(u64::MAX);
        let s = a.add(&a);
        assert_normalized(&s);
        // exact a + a = 2·(2^64 − 1); result must enclose it
        assert!(radius_to_fbig(&s) >= u128v((u64::MAX as u128) * 2));
    }

    #[test]
    fn add_down_brackets() {
        let a = Radius::from_u64(3);
        let b = Radius::from_u64(5);
        let exact = intv(8);
        assert!(radius_to_fbig(&a.add_down(&b)) <= exact);
        assert!(radius_to_fbig(&a.add(&b)) >= exact);
    }

    #[test]
    fn sub_floors_at_zero_and_bounds() {
        // 5 − 3 = 2 (upper bound)
        let s = Radius::from_u64(5).sub(&Radius::from_u64(3));
        assert!(radius_to_fbig(&s) >= intv(2));
        assert_normalized(&s);
        // 3 − 5 floors at 0
        assert!(Radius::from_u64(3).sub(&Radius::from_u64(5)).is_zero());
        // sub_down brackets: sub_down(5,3) ≤ 2 ≤ sub(5,3)
        let exact = intv(2);
        assert!(radius_to_fbig(&Radius::from_u64(5).sub_down(&Radius::from_u64(3))) <= exact);
        assert!(radius_to_fbig(&Radius::from_u64(5).sub(&Radius::from_u64(3))) >= exact);
        // infinities
        assert!(Radius::INFINITY.sub(&Radius::ONE).is_infinite());
        assert!(Radius::ONE.sub(&Radius::INFINITY).is_zero());
    }

    #[test]
    fn mul_rounds_up_and_handles_specials() {
        let p = Radius::from_u64(3).mul(&Radius::from_u64(5));
        assert!(radius_to_fbig(&p) >= intv(15));
        assert_normalized(&p);
        // 0 · ∞ = 0  ;  ∞ · fin = ∞
        assert!(Radius::ZERO.mul(&Radius::INFINITY).is_zero());
        assert!(Radius::INFINITY.mul(&Radius::ONE).is_infinite());
        // (2^100)² encloses 2^200
        let p = Radius::from_pow2(100).mul(&Radius::from_pow2(100));
        assert_normalized(&p);
        assert!(radius_to_fbig(&p) >= pow2(200));
        // worst-case significand product: MAX · MAX
        let mm = Radius::from_u64(u64::MAX).mul(&Radius::from_u64(u64::MAX));
        assert_normalized(&mm);
        assert!(radius_to_fbig(&mm) >= u128v((u64::MAX as u128) * (u64::MAX as u128)));
    }

    #[test]
    fn mul_down_brackets() {
        let a = Radius::from_u64(3);
        let b = Radius::from_u64(7);
        let exact = intv(21);
        assert!(radius_to_fbig(&a.mul_down(&b)) <= exact);
        assert!(radius_to_fbig(&a.mul(&b)) >= exact);
        // (2^100)² down ≤ 2^200
        let p = Radius::from_pow2(100).mul_down(&Radius::from_pow2(100));
        assert!(radius_to_fbig(&p) <= pow2(200));
    }

    #[test]
    fn div_rounds_up_and_by_zero_is_inf() {
        let d = Radius::from_u64(6).div(&Radius::from_u64(2));
        assert!(radius_to_fbig(&d) >= intv(3));
        assert_normalized(&d);
        assert!(radius_to_fbig(&Radius::from_u64(6).div_down(&Radius::from_u64(2))) <= intv(3));
        // 1 / 0 = +∞
        assert!(Radius::ONE.div(&Radius::ZERO).is_infinite());
        // 1 / 1 rounds up to just above 1 (an upper bound), never below
        assert_ne!(Radius::ONE.inv().cmp_pow2(0), Ordering::Less);
        // inv_down brackets: inv_down(2) ≤ 0.5 ≤ inv(2)
        let two = Radius::from_u64(2);
        assert!(radius_to_fbig(&two.inv_down()) <= dyadic(1, -1));
        assert!(radius_to_fbig(&two.inv()) >= dyadic(1, -1));
        // fin / ∞ = 0
        assert!(Radius::from_u64(5).div(&Radius::INFINITY).is_zero());
    }

    #[test]
    fn mul_pow2_addmul_pow() {
        assert_eq!(radius_to_fbig(&Radius::ONE.mul_pow2(5)), intv(32));
        // addmul: 2 + 3·5 = 17
        let am = Radius::from_u64(2).addmul(&Radius::from_u64(3), &Radius::from_u64(5));
        assert!(radius_to_fbig(&am) >= intv(17));
        // pow: 2^10 = 1024
        assert!(radius_to_fbig(&Radius::from_u64(2).pow(10)) >= intv(1024));
        assert!(radius_to_fbig(&Radius::from_u64(2).pow_down(10)) <= intv(1024));
        assert_eq!(Radius::from_u64(7).pow(0), Radius::ONE);
        assert!(Radius::INFINITY.pow(0).is_infinite()); // ∞^0 = ∞
        assert!(Radius::INFINITY.pow(3).is_infinite());
    }

    #[test]
    fn min_max() {
        let a = Radius::from_u64(3);
        let b = Radius::from_u64(5);
        assert_eq!(a.min(b), a);
        assert_eq!(a.max(b), b);
        assert_eq!(Radius::ZERO.min(Radius::INFINITY), Radius::ZERO);
        assert_eq!(Radius::ZERO.max(Radius::INFINITY), Radius::INFINITY);
    }

    #[test]
    fn display_forms() {
        assert_eq!(format!("{}", Radius::ZERO), "0");
        assert_eq!(format!("{}", Radius::INFINITY), "inf");
        let s = format!("{}", Radius::ONE);
        assert!(s.starts_with("(9223372036854775808 * 2^"));
        assert_eq!(
            format!("{:?}", Radius::ONE),
            format!("Radius({})", Radius::ONE)
        );
    }
}
