//! Transcendental bounds on a [`Radius`]
//! (`sqrt`, `rsqrt`, `root`, `hypot`, `exp`, `exp_m1`, `log`, `log1p`, `sinh`, `cosh`, `atan`,
//! and the series/auxiliary helpers `expinv`, `exp_tail`, `geom_series`, `neg_log`, `const_pi`).
//!
//! Each *public* method is a rigorous upper bound (rounds away from zero); the `pub(crate)`
//! `_lower` twins are the matching lower bounds, used wherever a magnitude appears in a denominator
//! or as a Lipschitz constant during radius propagation. The fast `f64` path delegates to
//! `f64::exp` / `f64::ln` / `f64::sqrt` / `f64::sinh` etc.; `(1 ± ε)` fudge factors cover the
//! ~2⁻⁵² relative error a 64-bit significand picks up when read as an `f64`.
//!
//! Soundness rests on the same invariant as the rest of `Radius`: the public result is always `≥` the
//! true value, the `_lower` result always `≤`. The unit tests check both against high-precision
//! `FBig` references.

use crate::radius::{RADIUS_BITS, RADIUS_ONE_HALF, Radius, build};
use std::cmp::Ordering;
use std::f64::consts::{LN_2, LOG2_E};

// ============================================================================
// exp / log cores
// ============================================================================

/// `exp(x)` for `|x|` < 2^24. Decomposes `exp(x) = 2^n · exp(x − n·log(2))` so that
/// `f64::exp` only sees the small remainder `u ∈ [−0.375, 0.375]`, avoiding overflow.
/// The reduction itself carries an absolute error of up to `(|n|·2⁻⁵⁴ + |x|·2⁻⁵³)` on `u`
/// (`LN_2`'s own f64 rounding times the multiplier, plus the subtraction's ulp), which `e^u`
/// turns into a relative error one-for-one — so the pad scales with `|x|` (a fixed `1e-12`
/// was unsound already at `|x| ≈ 2¹⁵`, where the reduction error reaches `≈ 3·10⁻¹¹` and
/// `CBall::cos` on `|Im z| ≈ 9·10⁴` washed out); `2.3·10⁻¹⁶·|x|` covers both sources and
/// `1e-12` covers `f64::exp`'s ULP.
fn exp_bounded(x: f64, roundup: bool) -> Radius {
    let eps_mag = 1e-12 + x.abs() * 2.3e-16;
    let eps = if roundup { eps_mag } else { -eps_mag };
    let n = (x * LOG2_E + 0.5).floor() as i64;
    let u = x - n as f64 * LN_2;
    let v = f64::exp(u) * (1.0 + eps);
    Radius::from_f64_pow2(v, i128::from(n))
}

/// `log(x)` with `(1 ± 1e-14)` fudge for rigorous bound direction.
#[inline]
fn log_bounded(x: f64, roundup: bool) -> f64 {
    let l = f64::ln(x);
    if l.is_nan() {
        return l;
    }
    if roundup {
        if x >= 1.0 {
            l * (1.0 + 1e-14)
        } else {
            l * (1.0 - 1e-14)
        }
    } else {
        if x >= 1.0 {
            l * (1.0 - 1e-14)
        } else {
            l * (1.0 + 1e-14)
        }
    }
}

// ============================================================================
// impl Radius — transcendental bounds
// ============================================================================

impl Radius {
    // --- algebraic ----------------------------------------------------------

    /// `√self`, rounded up.
    pub fn sqrt(&self) -> Radius {
        self.sqrt_impl(true)
    }

    /// `1/√self`, rounded up; `rsqrt(0) = +∞`.
    pub fn rsqrt(&self) -> Radius {
        self.rsqrt_impl(true)
    }

    /// The `n`-th root, rounded up. `nth_root(., 0) = +∞`; `nth_root(., 1) = self`;
    /// `nth_root(., 2) = sqrt` (and `4` recurses `sqrt`).
    pub fn nth_root(&self, n: usize) -> Radius {
        if n == 0 {
            return Radius::INFINITY;
        }
        if n == 1 || self.is_special() {
            return *self;
        }
        if n == 2 {
            return self.sqrt();
        }
        if n == 4 {
            return self.sqrt().sqrt();
        }
        // exp(log(1 + 2^k·x)/n) · 2^-k, with k chosen so 2^(kn)·x ≈ 2^RADIUS_BITS.
        let e = RADIUS_BITS as i128 - self.exp as i128; // ≈ RADIUS_BITS - exp
        let k = ceil_div_i(e, n as i128); // ceil((RADIUS_BITS - exp) / n)
        let scaled = self.mul_pow2_i128(k * n as i128); // x · 2^(k·n) ≈ 2^RADIUS_BITS
        let mut y = scaled.log1p();
        y = y.div(&Radius::from_u64(n as u64));
        y = y.exp();
        y.mul_pow2_i128(-k)
    }

    /// `√(self² + other²)`, rounded up.
    pub fn hypot(&self, other: &Radius) -> Radius {
        if other.is_zero() {
            return *self;
        }
        if self.is_zero() {
            return *other;
        }
        let t = self.mul(self).addmul(other, other);
        t.sqrt()
    }

    /// `√self`, rounded down.
    pub(crate) fn sqrt_lower(&self) -> Radius {
        self.sqrt_impl(false)
    }

    /// The `n`-th root, rounded down — `nth_root`'s down twin, used where the root sits in a
    /// denominator of a radius quotient (the `cbrt` radius `rad / (3·∛LB(|x|)²)`). Only the
    /// `n ≥ 2`, finite-positive case is exercised; special values pass through unchanged.
    pub(crate) fn nth_root_lower(&self, n: usize) -> Radius {
        if n <= 1 || self.is_special() {
            return *self;
        }
        if n == 2 {
            return self.sqrt_lower();
        }
        if n == 4 {
            return self.sqrt_lower().sqrt_lower();
        }
        // Same scaling as `nth_root`, with each step flipped to the lower direction: `log_lower`
        // on the scaled value (the `+1` of `log1p` dropped — `log(t) ≤ log(1+t)` keeps the lower
        // direction), `div_down` by `n`, `exp_lower`, and the exact `2^(-k)` rescale.
        let e = RADIUS_BITS as i128 - self.exp as i128; // ≈ RADIUS_BITS - exp
        let k = ceil_div_i(e, n as i128); // ceil((RADIUS_BITS - exp) / n)
        let scaled = self.mul_pow2_i128(k * n as i128); // x · 2^(k·n) ≈ 2^RADIUS_BITS
        let mut y = scaled.log_lower();
        y = y.div_down(&Radius::from_u64(n as u64));
        y = y.exp_lower();
        y.mul_pow2_i128(-k)
    }

    /// `1/√self`, rounded down; `rsqrt_lower(0) = +∞`.
    #[allow(dead_code)] // wired up by Stage 6+ radius propagation
    pub(crate) fn rsqrt_lower(&self) -> Radius {
        self.rsqrt_impl(false)
    }

    fn sqrt_impl(&self, roundup: bool) -> Radius {
        if self.is_special() {
            return *self;
        }
        let mut e = self.exp as i128;
        // t = man · 2^-RADIUS_BITS ∈ [0.5, 1)
        let mut t = self.man as f64 * (1.0 / 2f64.powi(RADIUS_BITS as i32));
        if e.rem_euclid(2) != 0 {
            // odd exponent: fold one factor of 2 into t, halve (e-1)
            e = (e - 1) >> 1;
            t *= 2.0;
        } else {
            e >>= 1;
        }
        let s = if roundup {
            t.sqrt() * (1.0 + 1e-13)
        } else {
            t.sqrt() * (1.0 - 1e-13)
        };
        Radius::from_f64_pow2(s, e)
    }

    fn rsqrt_impl(&self, roundup: bool) -> Radius {
        if self.is_special() {
            return if self.is_zero() {
                Radius::INFINITY
            } else {
                Radius::ZERO
            };
        }
        let mut e = self.exp as i128;
        let mut t = self.man as f64 * (1.0 / 2f64.powi(RADIUS_BITS as i32));
        if e.rem_euclid(2) != 0 {
            e = (1 - e) >> 1;
            t *= 2.0;
        } else {
            e = (-e) >> 1;
        }
        let s = if roundup {
            (1.0 / t.sqrt()) * (1.0 + 1e-13)
        } else {
            (1.0 / t.sqrt()) * (1.0 - 1e-13)
        };
        Radius::from_f64_pow2(s, e)
    }

    // --- exp family ---------------------------------------------------------

    /// `exp(self)`, rounded up.
    pub fn exp(&self) -> Radius {
        self.exp_impl(true)
    }

    /// `to_f64` stepped one ulp **outward** (`up`: toward `+∞`, else toward zero — the argument
    /// is nonnegative on every f64 path). The f64 paths of the transcendental bounds convert
    /// their *argument* with nearest rounding, whose absolute error is `x·2^-53`; for `exp`/
    /// `sinh` (whose derivative equals the value) that absolute argument error becomes a
    /// *relative* output error of the same size — at `x ≈ 9·10⁴` that is `≈ 10⁻¹¹`, dwarfing the
    /// `10⁻¹³`-scale pads and unsounding the round-up contract whenever a consumer folds radii
    /// finer than the argument's own f64 ulp. One outward ulp on the argument covers the
    /// conversion exactly; the pads keep covering the arithmetic beyond it.
    fn to_f64_dir(self, up: bool) -> f64 {
        let t = self.to_f64();
        if t.is_infinite() || t == 0.0 {
            return t;
        }
        if up {
            f64::from_bits(t.to_bits() + 1)
        } else {
            f64::from_bits(t.to_bits() - 1)
        }
    }

    /// `exp(self) − 1`, rounded up.
    pub fn exp_m1(&self) -> Radius {
        if self.is_zero() {
            return Radius::ZERO;
        }
        if self.is_infinite() {
            return Radius::INFINITY;
        }
        if self.exp <= -16 {
            // for x < 2^-15: exp(x) - 1 ≤ x + x²  (since Σ_{n≥2} x^n/n! ≤ x² for x ≤ 1)
            return self.add(&self.mul(self));
        }
        // exp(x) - 1 ≤ exp_upper(x) - 1, and `sub` of the exp bound from 1 stays ≥ the true value.
        self.exp().sub(&Radius::ONE)
    }

    /// `exp(−self)`, rounded **up** — an *upper* bound on `exp(−self)`.
    /// (Despite the `_lower` twin's name, `expinv` is the round-up form: `expinv_impl(true)`.
    /// `cosh` consumes this as the upper bound of the `exp(−x)` term.)
    pub(crate) fn expinv(&self) -> Radius {
        self.expinv_impl(true)
    }

    /// `exp(−self)`, rounded **down** — a *lower* bound on `exp(−self)`.
    /// (The `_lower` suffix denotes the round-down twin, matching the round-down direction; it is
    /// *not* "the lower-bound form of `expinv`" — `expinv` is itself the upper-bound form.)
    pub(crate) fn expinv_lower(&self) -> Radius {
        self.expinv_impl(false)
    }

    /// `exp(self)`, rounded down.
    pub(crate) fn exp_lower(&self) -> Radius {
        self.exp_impl(false)
    }

    /// An upper bound on `e^self` (`self ≥ 0`) by halve-then-pow: for `v = self · 2⁻ʲ ∈ (0, 1)`,
    /// `e^t ≤ 1 + 2t` on `[0, 1]` (the difference `1 + 2t − e^t` is nonnegative there — `0` at
    /// `t = 0`, peaking at `2·ln 2 − 1 > 0` in between), so `e^self ≤ (1 + 2v)^(2ʲ)`, evaluated
    /// with the round-up [`Radius::pow`]. `j` is the top-bit position, capped at `usize::BITS` —
    /// beyond the cap any finite radius factor is dwarfed and `+∞` (always sound) is returned.
    /// Integer-only, no libm. For *radius-scale* arguments (the intended consumers — the `exp`
    /// input-error folds) the slack is `O(v²)`, far tighter than the `±1e-12` fudge the `f64`
    /// path carries. (`dashu-float`'s internal `Mag::exp_upper`.)
    pub(crate) fn exp_upper(&self) -> Radius {
        if self.is_zero() {
            return Radius::ONE; // e^0 = 1 exactly
        }
        if self.is_infinite() {
            return Radius::INFINITY;
        }
        // value ∈ [2^(exp−1), 2^exp): j = max(exp, 0) brings v into (0, 1)
        if self.exp >= usize::BITS as isize {
            return Radius::INFINITY;
        }
        let j = self.exp.max(0) as usize;
        let v = self.mul_pow2(-(j as isize));
        (Radius::ONE.add(&v.mul_pow2(1))).pow(1usize << j)
    }

    /// Bound the tail `Σ_{k≥N} self^k / k!` of the `exp` series.
    pub fn exp_tail(&self, n: u32) -> Radius {
        if n == 0 || self.is_infinite() {
            return self.exp();
        }
        if self.is_zero() {
            return Radius::ZERO;
        }
        // geometric-series bound valid when n/2 ≥ self  ⇔  n ≥ 2·self
        let half = Radius::from_f64_pow2(n as f64, -1); // n/2
        if half.cmp(self) != Ordering::Less {
            // 2 · self^n / n!
            let mut z = self.pow(n as usize);
            z = z.mul(&rfactorial_ub(n));
            z.mul_pow2(1)
        } else {
            self.exp()
        }
    }

    fn exp_impl(&self, roundup: bool) -> Radius {
        if self.is_special() {
            return if self.is_zero() {
                Radius::ONE
            } else {
                Radius::INFINITY
            };
        }
        let e = self.exp as i128;
        if e <= -(RADIUS_BITS as i128) {
            // x tiny: exp(x) ≈ 1, bound by 1 + 2^(1-RADIUS_BITS)
            return build(RADIUS_ONE_HALF + 1, 1);
        }
        if e <= -(RADIUS_BITS as i128 / 2) {
            // x small: exp(x) ≤ 1 + x·(1 + x), captured to one ulp above 1.
            let shift = (1i128 - e).min(u32::MAX as i128) as u32;
            let contrib = if shift >= RADIUS_BITS {
                0
            } else {
                self.man >> shift
            };
            let man = RADIUS_ONE_HALF + contrib + 2;
            return build(man, 1);
        }
        if e < 24 {
            // medium: f64 path (directed argument conversion — see `to_f64_dir`)
            return if roundup {
                exp_bounded(self.to_f64_dir(true), true)
            } else {
                exp_bounded(self.to_f64_dir(false), false)
            };
        }
        // huge: e^x = 2^(x·log2e); bound the result exponent.
        self.exp_huge(roundup)
    }

    fn expinv_impl(&self, roundup: bool) -> Radius {
        if self.is_zero() {
            return Radius::ONE;
        }
        if self.is_infinite() {
            return Radius::ZERO;
        }
        if self.cmp_pow2(24) != Ordering::Less {
            // x large: exp(-x) ≈ exp_huge_lower(x) then invert
            let mut z = self.exp_huge(!roundup);
            if roundup {
                z = z.inv();
            } else {
                z = z.inv_down();
            }
            return z;
        }
        let e = self.exp as i128;
        if e <= -(RADIUS_BITS as i128) {
            return Radius::ONE;
        }
        if roundup {
            exp_bounded(-self.to_f64_dir(false), true)
        } else {
            exp_bounded(-self.to_f64_dir(true), false)
        }
    }

    // --- log family ---------------------------------------------------------

    /// `log(self)`, rounded up; `log(x ≤ 1) = 0`, `log(+∞) = +∞`.
    pub fn log(&self) -> Radius {
        self.log_impl(true)
    }

    /// `log(1 + self)`, rounded up.
    pub fn log1p(&self) -> Radius {
        if self.is_special() {
            return if self.is_zero() {
                Radius::ZERO
            } else {
                Radius::INFINITY
            };
        }
        let e = self.exp as i128;
        if e < -10 {
            return *self; // log(1+x) ≈ x
        }
        if e < 1000 {
            let t = self.to_f64_dir(true);
            let l = log_bounded(1.0 + t, true) * (1.0 + 1e-14);
            return Radius::from_f64(l);
        }
        // log(2^(e-1)·(2v)) = (e-1)·log(2) + log(2v), 1 ≤ 2v < 2
        let t = (self.man as f64 + 1.0) * (1.0 / (1u64 << (RADIUS_BITS - 1)) as f64); // 2v ∈ [1,2)
        let mut l = log_bounded(t, true);
        l += (e - 1) as f64 * LN_2;
        l *= 1.0 + 1e-13;
        Radius::from_f64(l)
    }

    /// `log(self)`, rounded down.
    #[allow(dead_code)] // wired up by Stage 6+ radius propagation
    pub(crate) fn log_lower(&self) -> Radius {
        self.log_impl(false)
    }

    /// `−log(self)`, rounded up; the radius formula for `log` near 1 uses it.
    #[allow(dead_code)] // wired up by Stage 6+ radius propagation
    pub(crate) fn neg_log(&self) -> Radius {
        if self.is_special() {
            return if self.is_zero() {
                Radius::INFINITY
            } else {
                Radius::ZERO
            };
        }
        let e = self.exp as i128;
        if e >= 1 {
            return Radius::ZERO;
        }
        if e > -(1000 - RADIUS_BITS as i128) {
            let t = self.to_f64_dir(false);
            let l = -log_bounded(t, false);
            return Radius::from_f64(l);
        }
        // -log(2^(e-1)·(2v)) = -(e-1)·log(2) - log(2v)
        let t = self.man as f64 * (1.0 / (1u64 << (RADIUS_BITS - 1)) as f64); // 2v ∈ [1,2)
        let mut l = -log_bounded(t, false);
        l -= (e - 1) as f64 * LN_2;
        l *= 1.0 + 1e-13;
        Radius::from_f64(l)
    }

    /// `−log(self)`, rounded down.
    #[allow(dead_code)] // wired up by Stage 6+ radius propagation
    pub(crate) fn neg_log_lower(&self) -> Radius {
        if self.is_special() {
            return if self.is_zero() {
                Radius::INFINITY
            } else {
                Radius::ZERO
            };
        }
        let e = self.exp as i128;
        if e >= 1 {
            return Radius::ZERO;
        }
        if e > -(1000 - RADIUS_BITS as i128) {
            let t = self.to_f64_dir(true);
            let l = -log_bounded(t, true);
            return Radius::from_f64(l);
        }
        let t = self.man as f64 * (1.0 / (1u64 << (RADIUS_BITS - 1)) as f64);
        let mut l = -log_bounded(t, true);
        l -= (e - 1) as f64 * LN_2;
        l *= 1.0 - 1e-13;
        Radius::from_f64(l)
    }

    fn log_impl(&self, roundup: bool) -> Radius {
        if self.is_special() {
            return if self.is_zero() {
                Radius::ZERO
            } else {
                Radius::INFINITY
            };
        }
        // log(x) ≤ 0 for x ≤ 1  ⇒  the bound is ZERO
        if self.exp <= 0 || (self.exp == 1 && self.man == RADIUS_ONE_HALF) {
            return Radius::ZERO;
        }
        let e = self.exp as i128;
        if e < 1000 {
            let t = self.to_f64_dir(roundup);
            let l = log_bounded(t, roundup);
            return Radius::from_f64(l);
        }
        // log(2^(e-1)·(2v)) = (e-1)·log(2) + log(2v)
        let t = self.man as f64 * (1.0 / (1u64 << (RADIUS_BITS - 1)) as f64);
        let mut l = log_bounded(t, roundup);
        l += (e - 1) as f64 * LN_2;
        l *= if roundup { 1.0 + 1e-13 } else { 1.0 - 1e-13 };
        Radius::from_f64(l)
    }

    // --- hyperbolic ---------------------------------------------------------

    /// `sinh(self)`, rounded up.
    pub fn sinh(&self) -> Radius {
        self.sinh_impl(true)
    }

    /// `cosh(self)`, rounded up.
    pub fn cosh(&self) -> Radius {
        if self.is_zero() {
            return Radius::ONE;
        }
        if self.is_infinite() {
            return Radius::INFINITY;
        }
        // cosh(x) = (exp(x) + exp(-x)) / 2; an UPPER bound needs BOTH terms upper-bounded, so the
        // exp(−x) term uses `expinv` (the round-up twin), not `expinv_lower`.
        let mut z = self.exp();
        z = z.add(&self.expinv());
        z.mul_pow2(-1)
    }

    /// `sinh(self)`, rounded down.
    #[allow(dead_code)] // wired up by Stage 6+ radius propagation
    pub(crate) fn sinh_lower(&self) -> Radius {
        self.sinh_impl(false)
    }

    /// `cosh(self)`, rounded down.
    #[allow(dead_code)] // wired up by Stage 6+ radius propagation
    pub(crate) fn cosh_lower(&self) -> Radius {
        if self.is_zero() {
            return Radius::ONE;
        }
        if self.is_infinite() {
            return Radius::INFINITY;
        }
        let mut z = self.exp_lower();
        z = z.add_down(&self.expinv_lower());
        z.mul_pow2(-1)
    }

    fn sinh_impl(&self, roundup: bool) -> Radius {
        if self.is_special() {
            return *self;
        }
        if self.cmp_pow2(-30) == Ordering::Less {
            // sinh(x) ≈ exp(x)-1 for tiny x (round up); sinh(x) ≈ x (round down, via -15 cutoff)
            return if roundup { self.exp_m1() } else { *self };
        }
        if self.cmp_pow2(4) == Ordering::Greater {
            // sinh(x) ≈ exp(x)/2 for large x
            let mut z = if roundup {
                self.exp()
            } else {
                self.exp_lower()
            };
            if !roundup {
                // subtract the exp(-x) tail: sinh = (exp(x) - exp(-x))/2
                z = z.sub_down(&self.expinv());
            }
            z.mul_pow2(-1)
        } else {
            let v = self.to_f64_dir(roundup);
            let s = v.sinh();
            let s = if roundup {
                s * (1.0 + 1e-12)
            } else {
                s * (1.0 - 1e-12)
            };
            Radius::from_f64(s)
        }
    }

    // --- trig ---------------------------------------------------------------

    /// `atan(self)`, rounded up.
    ///
    /// Tight via the alternating Taylor series — `atan`'s odd partial sums alternate above the
    /// true value for `x ≤ 1`: `atan(x) ≤ x − x³/3 + x⁵/5` for `x ∈ [2⁻⁴, 1]` (below `2⁻⁴` the
    /// crude `x` over-bounds by less than `x³/3 ≤ 2⁻¹⁵/3`); for `x > 1` the reflection
    /// `atan(x) = π/2 − atan(1/x)` with the matching *lower* bound `atan(u) ≥ u − u³/3`
    /// (valid while `u = 1/x ≥ 2⁻⁸`, i.e. `x ≤ 2⁸`; beyond that the crude `π/2` is within
    /// `2⁻⁸` absolute). Each branch's series gap (`≥ 2x⁷/63` resp. `≥ 2u⁵/35`) dwarfs the
    /// few-ulp slack of the mixed round-up/round-down `Radius` steps at `RADIUS_BITS` precision, so
    /// the direction survives the rounding.
    pub fn atan(&self) -> Radius {
        if self.is_zero() {
            return Radius::ZERO;
        }
        let half_pi = Radius::const_pi().mul_pow2(-1);
        if self.cmp_pow2(0) != Ordering::Less {
            if self.cmp_pow2(8) == Ordering::Less {
                // u − u³/3 ≤ atan(u), u = 1/x; the round-down difference keeps the lower
                // direction, and `sub` (round-up) of that from π̂/2 keeps the upper one
                let u = Radius::ONE.div(self);
                let u3 = u.mul(&u).mul(&u);
                let b = u.sub_down(&u3.div(&Radius::from_u64(3)));
                return half_pi.sub(&b);
            }
            // x huge ⇒ atan(x) → π/2
            return half_pi;
        }
        if self.cmp_pow2(-4) == Ordering::Less {
            // x tiny ⇒ atan(x) ≈ x
            return *self;
        }
        // x − x³/3 + x⁵/5 ≥ atan(x): the round-down `x − x³/3` may dip below the exact partial
        // sum only by the subtrahend's rounding slack, absorbed by the series gap; the final
        // round-up `+ x⁵/5` only adds slack
        let x3 = self.mul(self).mul(self);
        let t3 = x3.div(&Radius::from_u64(3));
        let x5 = x3.mul(self).mul(self);
        let t5 = x5.div(&Radius::from_u64(5));
        self.sub_down(&t3).add(&t5)
    }

    /// `atan(self)`, rounded down.
    #[allow(dead_code)] // wired up by Stage 6+ radius propagation
    pub(crate) fn atan_lower(&self) -> Radius {
        if self.is_zero() {
            return Radius::ZERO;
        }
        if self.is_infinite() {
            return Radius::const_pi_lower().mul_pow2(-1);
        }
        if self.cmp_pow2(RADIUS_BITS as isize) != Ordering::Less {
            // atan(x) > π/2 - 1/x
            let inv = Radius::ONE.div(self);
            return Radius::const_pi_lower().mul_pow2(-1).sub_down(&inv);
        }
        if self.cmp_pow2(-(RADIUS_BITS as isize)) == Ordering::Less {
            // atan(x) > x - x²
            let x2 = self.mul(self);
            return self.sub_down(&x2);
        }
        // crude lower bound: atan(x) ≥ x/(1+x²) (valid for x ≥ 0)... use x - x³/3 form via x - x²·... ;
        // fall back to the next-after identity atan(x) ≥ x·(1 - x) for x ∈ [0, ~0.7].
        let denom = Radius::ONE.add(&self.mul(self));
        self.div_down(&denom)
    }

    // --- series / constants -------------------------------------------------

    /// `Σ_{k≥n} self^k = self^n / (1 − self)`, rounded up; `1`-dominated ⇒ `+∞`.
    pub fn geom_series(&self, n: u32) -> Radius {
        if self.is_zero() {
            return if n == 0 { Radius::ONE } else { Radius::ZERO };
        }
        if self.is_infinite() {
            return Radius::INFINITY;
        }
        // 1 - self, rounded down (a lower bound) so the quotient rounds up
        let denom = Radius::ONE.sub_down(self);
        if denom.is_zero() {
            return Radius::INFINITY;
        }
        let num = self.pow(n as usize);
        num.div(&denom)
    }

    /// Upper bound for `π`. The 30-bit constant `843314857` is a
    /// significand for `π · 2^28`; at `RADIUS_BITS = 64` it is shifted left by `64 − 30 = 34` to the
    /// 64-bit significand (same value `843314857 · 2^−28 ≥ π`).
    pub(crate) fn const_pi() -> Radius {
        build(843314857u64 << 34, 2)
    }

    /// Lower bound for `π`.
    #[allow(dead_code)] // wired up by Stage 6+ radius propagation
    pub(crate) fn const_pi_lower() -> Radius {
        build(843314856u64 << 34, 2)
    }

    /// `exp(x)` for the "huge" range (`x ≥ 2^24`): `e^x = 2^(x·log2e)`. Bounding the exponent bounds
    /// the value; saturation to `+∞` is a sound over-bound. The result's exponent is
    /// `x·log₂e`, computed at the internal `i128` width and narrowed into the `isize` field:
    /// once `x ≳ 6.4·10^18` (`x·log₂e` past `isize::MAX`) the round-up direction saturates to
    /// `+∞` while the round-down twin — which must stay finite to remain a lower bound —
    /// falls back to a loose `2^(isize::MAX/2)` (the old `i128` field kept both directions
    /// finite up to `x ≈ 10^38`).
    fn exp_huge(&self, roundup: bool) -> Radius {
        let xd = self.to_f64();
        let log2e = LOG2_E;
        let mut result_exp = xd * log2e;
        result_exp = if roundup {
            result_exp * (1.0 + 1e-12) + 1.0
        } else {
            result_exp * (1.0 - 1e-12) - 1.0
        };
        // past `1e38` the f64 has saturated to `inf` (`to_f64` overflowed) and the integer
        // cast below would clamp at `i128::MAX`
        if result_exp.abs() > 1.0e38 {
            return if roundup {
                Radius::INFINITY
            } else {
                build(RADIUS_ONE_HALF, isize::MAX as i128 / 2)
            };
        }
        let n = if roundup {
            result_exp.ceil()
        } else {
            result_exp.floor()
        } as i128;
        if !roundup && n > isize::MAX as i128 - 2 {
            // the floor would narrow onto the `+∞` sentinel (`stored = n + 1 ≥ isize::MAX`): a
            // lower bound must stay finite, so settle for the loose `2^(isize::MAX/2)` — far
            // below any value whose exponent is past the field, sound but uninformative
            build(RADIUS_ONE_HALF, isize::MAX as i128 / 2)
        } else {
            Radius::from_pow2_i128(n)
        }
    }
}

// ============================================================================
// Module-local helpers
// ============================================================================

/// `1/n!` rounded up, via exact `n!` for small `n` and Stirling otherwise.
fn rfactorial_ub(n: u32) -> Radius {
    if n <= 1 {
        return Radius::ONE;
    }
    // n! fits in a u128 for n ≤ 34; compute exactly and invert.
    if let Some(fact) = factorial_u32(n) {
        return Radius::from_u128(fact).inv();
    }
    // large n: Stirling — log(n!) ≈ (n+0.5)·log(n) − n, so 1/n! ≈ 2^-((n+0.5)·log2(n) − n·log2e).
    let x = n as f64;
    let mut expo = (x + 0.5) * log_bounded(x, false) - x;
    expo *= LOG2_E;
    expo *= -0.9999999; // perturb toward zero (n! lower bound ⇒ 1/n! upper bound grows)
    let e = expo.ceil() as i128 + 1;
    build(RADIUS_ONE_HALF, e)
}

/// Exact `n!` if it fits in [`u128`], else `None`.
fn factorial_u32(n: u32) -> Option<u128> {
    let mut f: u128 = 1;
    for k in 2..=n {
        f = f.checked_mul(k as u128)?;
    }
    Some(f)
}

/// `⌈a / b⌉` for `i128` (the stable `div_ceil` is `int_roundings`-gated on signed integers).
fn ceil_div_i(a: i128, b: i128) -> i128 {
    let q = a / b;
    let r = a % b;
    if (r > 0 && b > 0) || (r < 0 && b < 0) {
        q + 1
    } else {
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::Sign;
    use dashu_float::{Context, FBig, Repr, round::mode::Zero};
    use dashu_int::{IBig, UBig};

    const REF_PREC: usize = 200;

    /// The exact value of `m` as a base-2 `FBig` (at fixed precision so `.ulp()` is defined).
    fn radius_value(m: &Radius) -> FBig<Zero, 2> {
        if m.is_zero() {
            return FBig::from_repr(Repr::zero(), Context::new(REF_PREC));
        }
        if m.is_infinite() {
            return FBig::from_repr(Repr::infinity(), Context::new(REF_PREC));
        }
        let sig = IBig::from_parts(Sign::Positive, UBig::from(m.significand()));
        FBig::from_repr(
            Repr::new(sig, (m.exponent() as i128 - RADIUS_BITS as i128) as isize),
            Context::new(REF_PREC),
        )
    }

    /// A value `≥ true` for a `v ≤ true` (the `mode::Zero` result): scale up by a relative
    /// epsilon (avoids `.ulp()`, which is undefined at zero).
    fn above_true(v: &FBig<Zero, 2>) -> FBig<Zero, 2> {
        // v·(1 + 2^-50); the prec-200 result is within 2^-200 of true, so this is safely ≥ true.
        v + v * &FBig::from_repr(Repr::new(IBig::from(1), -50), Context::new(REF_PREC))
    }

    /// An exact integer `FBig` (pins `R = Zero`, `B = 2` so inference propagates).
    fn ifbig(n: i64) -> FBig<Zero, 2> {
        FBig::from_repr(Repr::new(IBig::from(n), 0), Context::new(REF_PREC))
    }

    // ---- exp family ----
    #[test]
    fn cosh_tiny_inputs_sound() {
        // Regression: Radius::cosh used `expinv_lower` (a LOWER bound on exp(−x)) for the exp(−x)
        // term, so for tiny x the sum could dip below the true cosh (collapsing to < 1). An upper
        // bound on cosh = (exp(x)+exp(−x))/2 needs BOTH terms upper-bounded.
        for &e in &[-33_isize, -40, -16, -10, -5, -1, 0] {
            let m = Radius::from_pow2(e);
            let xv = radius_value(&m);
            let true_cosh = (&xv.clone().exp() + &(-&xv).exp()) / &ifbig(2);
            assert!(
                radius_value(&m.cosh()) >= true_cosh,
                "cosh(2^{e}) under-bounds true cosh"
            );
            assert!(
                radius_value(&m.cosh()) >= ifbig(1),
                "cosh(2^{e}) < 1 (cosh ≥ 1 always)"
            );
            assert!(
                radius_value(&m.cosh_lower()) <= above_true(&true_cosh),
                "cosh_lower(2^{e}) over-bounds true cosh"
            );
        }
    }

    #[test]
    fn exp_bounds() {
        for &x in &[
            0.0_f64, 1e-20, 1e-10, 1e-5, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0,
        ] {
            let m = Radius::from_f64(x);
            let v = radius_value(&m).exp(); // ≤ true exp(x)
            let up = m.exp();
            assert!(radius_value(&up) >= v, "exp({x}): upper {:?} < ref", up);
            let lo = m.exp_lower();
            assert!(
                radius_value(&lo) <= above_true(&v),
                "exp({x}): lower {:?} > ref",
                lo
            );
        }
        assert_eq!(Radius::ZERO.exp(), Radius::ONE);
        assert!(Radius::INFINITY.exp().is_infinite());
        // huge path: x = 2^30 (> 2^24) → exp_huge. exp(x) ≥ 2^x (since e > 2), so check that.
        let big = Radius::from_pow2(30);
        assert!(big.exp() >= Radius::from_pow2(1 << 30));
    }

    #[test]
    fn exp_m1_bounds() {
        for &x in &[0.0_f64, 1e-20, 1e-8, 0.5, 1.0, 2.0, 5.0] {
            let m = Radius::from_f64(x);
            let v = radius_value(&m).exp_m1(); // ≤ true
            assert!(radius_value(&m.exp_m1()) >= v, "exp_m1({x})");
        }
        assert!(Radius::ZERO.exp_m1().is_zero());
    }

    #[test]
    fn exp_tail_bounds() {
        // tail Σ_{k≥N} x^k/k! ≥ the first dropped term x^N/N!
        let x = Radius::from_f64(0.7);
        let tail = x.exp_tail(5);
        // x^5/5! as an FBig reference (lower bound on the tail)
        let xv = radius_value(&x);
        let x2 = &xv * &xv;
        let x4 = &x2 * &x2;
        let x5 = &x4 * &xv;
        let term = &x5 * &ifbig(1) / &ifbig(120);
        assert!(radius_value(&tail) >= term);
        // tail also bounds exp(x) - partial_sum, so tail ≤ exp(x); check tail's exp() consistency
        assert!(
            radius_value(&x.exp_tail(0)) >= radius_value(&x.exp()) || x.exp_tail(0).is_infinite()
        );
    }

    // ---- log family ----
    #[test]
    fn log_bounds() {
        for &x in &[1.0_f64, 1.5, 2.0, 10.0, 100.0, 1e10, 1e50] {
            let m = Radius::from_f64(x);
            let v = radius_value(&m).ln(); // ≤ true (x ≥ 1 ⇒ ln ≥ 0 ⇒ mode::Zero rounds down)
            let up = m.log();
            assert!(radius_value(&up) >= v, "log({x})");
            let lo = m.log_lower();
            assert!(radius_value(&lo) <= above_true(&v), "log_lower({x})");
        }
        assert!(Radius::ZERO.log().is_zero()); // log(≤1) ⇒ 0
        assert!(Radius::ONE.log().is_zero());
        assert!(Radius::INFINITY.log().is_infinite());
    }

    #[test]
    fn log1p_bounds() {
        for &x in &[0.0_f64, 1e-20, 0.5, 1.0, 10.0] {
            let m = Radius::from_f64(x);
            let one_plus_x = radius_value(&Radius::ONE) + radius_value(&m); // 1 + x
            let v = one_plus_x.ln(); // ≤ true ln(1+x)
            assert!(radius_value(&m.log1p()) >= v, "log1p({x})");
        }
    }

    #[test]
    fn neg_log_bounds() {
        for &x in &[0.01_f64, 0.1, 0.5, 0.9] {
            let m = Radius::from_f64(x);
            let v = -radius_value(&m).ln(); // −ln(x) > 0 for x < 1
            let up = m.neg_log();
            assert!(radius_value(&up) >= v, "neg_log({x})");
            let lo = m.neg_log_lower();
            assert!(radius_value(&lo) <= above_true(&v), "neg_log_lower({x})");
        }
    }

    // ---- algebraic ----
    #[test]
    fn sqrt_bounds() {
        for &x in &[0.5_f64, 1.0, 2.0, 10.0, 1e50, 1e-50] {
            let m = Radius::from_f64(x);
            let v = radius_value(&m).sqrt();
            assert!(radius_value(&m.sqrt()) >= v, "sqrt({x})");
            assert!(
                radius_value(&m.sqrt_lower()) <= above_true(&v),
                "sqrt_lower({x})"
            );
        }
        assert!(Radius::ZERO.sqrt().is_zero());
        assert!(Radius::INFINITY.sqrt().is_infinite());
    }

    #[test]
    fn rsqrt_bounds() {
        for &x in &[0.5_f64, 1.0, 2.0, 10.0, 1e50] {
            let m = Radius::from_f64(x);
            let v = radius_value(&Radius::ONE) / (radius_value(&m).sqrt()); // 1/sqrt(x)
            assert!(radius_value(&m.rsqrt()) >= v, "rsqrt({x})");
            assert!(
                radius_value(&m.rsqrt_lower()) <= above_true(&v),
                "rsqrt_lower({x})"
            );
        }
        assert!(Radius::ZERO.rsqrt().is_infinite());
    }

    #[test]
    fn root_bounds() {
        for &(x, n) in &[(8.0_f64, 3usize), (16.0, 4), (100.0, 5), (2.0, 2), (1.0, 7)] {
            let m = Radius::from_f64(x);
            // x^(1/n) = exp(ln(x)/n)
            let nv = ifbig(n as i64);
            let v = (radius_value(&m).ln() / nv).exp();
            assert!(radius_value(&m.nth_root(n)) >= v, "nth_root({x}, {n})");
            // the down twin brackets from below
            assert!(
                radius_value(&m.nth_root_lower(n)) <= v,
                "nth_root_lower({x}, {n})"
            );
        }
        assert!(Radius::ZERO.nth_root(0).is_infinite());
        assert_eq!(Radius::from_f64(7.0).nth_root(1), Radius::from_f64(7.0));
    }

    #[test]
    fn exp_family_directed_argument_conversion() {
        // Regression (fuzz-scan caught, via CBall::cos on |Im z| ≈ 8.9·10⁴): the f64 paths of
        // the exp/log/sinh bounds converted their ARGUMENT with nearest rounding, whose
        // absolute error (x·2⁻⁵³ ≈ 10⁻¹¹ at x ≈ 9·10⁴) became a relative output error the
        // 10⁻¹²-scale pads cannot cover — the round-up bound landed BELOW the true value. The
        // directed `to_f64_dir` conversion steps one ulp outward, covering the conversion
        // exactly; the twins must bracket the 300-bit reference again.
        // the scan's exact magnitude: from_repr(mid) + rad — the round-up `add` lands the
        // 64-bit significand whose f64 conversion is the one that misrounded
        let x = Radius::from_repr(&Repr::new(IBig::from(-48864495761620992i64), -39))
            .add(&Radius::from_pow2(-39)); // ≈ 88884
        let ctx = Context::new(300);
        let xv = FBig::from_repr(Repr::new(IBig::from(48864495761620992i64), -39), ctx)
            + FBig::from_repr(Repr::new(IBig::from(1), -39), ctx);
        let true_sinh = xv.exp() - (-xv).exp().with_precision(300).value();
        let true_sinh = true_sinh / ifbig(2).with_precision(300).value();
        assert!(
            radius_value(&x.sinh()) >= true_sinh,
            "sinh round-up below truth (the pre-fix defect)"
        );
        assert!(
            radius_value(&x.sinh_lower()) <= above_true(&true_sinh),
            "sinh_lower above truth"
        );
        // the same shape for exp and log at an argument whose f64 ulp is large
        let big = Radius::from_repr(&Repr::new(IBig::from(9007199254740993i64), 1)); // 2^53-ish
        let bv = FBig::from_repr(Repr::new(IBig::from(9007199254740993i64), 1), ctx);
        assert!(
            radius_value(&big.exp()) >= bv.exp(),
            "exp round-up below truth at a wide-ulp argument"
        );
        assert!(
            radius_value(&big.log()) >= bv.ln(),
            "log round-up below truth at a wide-ulp argument"
        );
    }

    #[test]
    fn hypot_bounds() {
        for &(x, y) in &[(3.0_f64, 4.0_f64), (1.0, 1.0), (5.0, 0.0), (1e10, 1e10)] {
            let mx = Radius::from_f64(x);
            let my = Radius::from_f64(y);
            let xv = radius_value(&mx);
            let yv = radius_value(&my);
            let v = (&(&xv * &xv) + &(&yv * &yv)).sqrt();
            assert!(radius_value(&mx.hypot(&my)) >= v, "hypot({x},{y})");
        }
        // 3-4-5
        assert!(
            radius_value(&Radius::from_f64(3.0).hypot(&Radius::from_f64(4.0)))
                >= radius_value(&Radius::from_f64(5.0))
        );
    }

    #[test]
    fn exp_upper_brackets() {
        // pure-integer halve-then-pow: e^x ≤ exp_upper(x) ≤ e^{2x} (ln(1+2t) ≤ 2t on [0,1]),
        // so for radius-scale x the slack is O(x) — far tighter than the f64 path's ±1e-12 fudge
        for &v in &[1e-30_f64, 2f64.powi(-53), 2f64.powi(-20), 1e-3, 0.5, 1.0] {
            let m = Radius::from_f64(v);
            let up = m.exp_upper();
            let e_v = radius_value(&m).exp();
            assert!(radius_value(&up) >= e_v, "exp_upper({v}) under-bounds");
            // upper bracket e^{2v} plus one Radius ulp — the quantized `1 + 2v` rounds to
            // `1 + 2^-63` when v is deep-subnormal, which dominates e^{2v} − 1 there
            let one_ulp = FBig::from_repr(Repr::new(IBig::from(1), -60), Context::new(REF_PREC));
            assert!(
                radius_value(&up) <= &(&e_v * &e_v) + &one_ulp,
                "exp_upper({v}) exceeds e^(2v) + ulp"
            );
        }
        assert_eq!(Radius::ZERO.exp_upper(), Radius::ONE);
        assert!(Radius::INFINITY.exp_upper().is_infinite());
    }

    #[test]
    fn exp_huge_saturation_boundaries() {
        // The exponent field is `isize` now (the intermediates stay `i128`): a finite bound
        // survives while the result exponent fits the field, and past the ceiling saturation
        // to `+∞` is the honest over-bound. History: the `i128` field (dashu-float 0.6.1's
        // fix, applied here and later traded back for the 16-byte `Radius`) was introduced so
        // that `exp(1e19)` — result exponent ≈ 1.44·10^19, past the `isize` ceiling
        // ≈ 9.2·10^18 — stayed finite; that headroom no longer exists.
        //
        // in-range: exp(1e18)'s result exponent ≈ 1.44·10^18 ≪ isize::MAX
        let x = Radius::from_f64(1.0e18);
        let up = x.exp();
        assert!(!up.is_infinite(), "exp(1e18) must stay finite");
        // e^x ≥ 2^x (e > 2), so the bound's field exponent clears x's own field exponent
        assert!(up.exponent() > x.exponent());
        let lo = x.exp_lower();
        assert!(
            !lo.is_infinite() && lo <= up,
            "exp_lower(1e18) must stay a finite bracket"
        );
        // (2^4e18)²: stored-exponent sum 8e18+2, minus one in `finish_fixmul` (the significand
        // lands exactly on the power-of-two significand) — finite, below isize::MAX
        let half = Radius::from_pow2(4_000_000_000_000_000_000);
        let sq = half.mul(&half);
        assert!(!sq.is_infinite());
        assert_eq!(sq.exponent(), 8_000_000_000_000_000_001);
        // past the ceiling: exp(1e19)'s result exponent ≈ 1.44e19 > isize::MAX — the round-up
        // saturates to `+∞` (a sound over-bound) while the round-down twin stays a finite
        // lower bound (the `2^(isize::MAX/2)` fallback)
        let big = Radius::from_f64(1.0e19);
        assert!(big.exp().is_infinite());
        let lo = big.exp_lower();
        assert!(!lo.is_infinite(), "exp_lower must never be +∞");
        // e^x with x ~ 2^200 has an exponent of ~2^200·1.44 ≫ 1e38 → the guard path, an
        // honest `+∞` over-bound
        let huge = Radius::from_pow2(200).exp();
        assert!(huge.is_infinite());
    }

    // ---- hyperbolic ----
    #[test]
    fn sinh_cosh_bounds() {
        for &x in &[0.5_f64, 1.0, 2.0, 5.0, 10.0] {
            let m = Radius::from_f64(x);
            let xv = radius_value(&m);
            let ex = xv.exp();
            let neg_xv = -&xv;
            let emx = neg_xv.exp();
            let two = ifbig(2);
            let sinh_v = (ex.clone() - &emx) / &two;
            let cosh_v = (ex + &emx) / &two;
            assert!(radius_value(&m.sinh()) >= sinh_v.clone(), "sinh({x})");
            assert!(radius_value(&m.cosh()) >= cosh_v, "cosh({x})");
            assert!(
                radius_value(&m.sinh_lower()) <= above_true(&sinh_v),
                "sinh_lower({x})"
            );
            assert!(
                radius_value(&m.cosh_lower()) >= ifbig(1),
                "cosh_lower({x}) ≥ 1"
            ); // cosh ≥ 1
        }
        assert_eq!(Radius::ZERO.cosh(), Radius::ONE);
    }

    // ---- trig ----
    #[test]
    fn atan_bounds() {
        // series bound: checked against `f64::atan` (libm) with a small margin.
        for &x in &[0.0_f64, 0.5, 1.0, 2.0, 10.0, 100.0] {
            let m = Radius::from_f64(x);
            assert!(m.atan().to_f64() >= x.atan() * (1.0 - 1e-9), "atan({x})");
            // atan_lower ≤ atan(x): use the f64 reference directly.
            assert!(
                m.atan_lower().to_f64() <= x.atan() + 1e-9,
                "atan_lower({x})"
            );
        }
        // the series/reflection bound is tighter than the old crude min(x, π/2) everywhere
        // (modestly near x = 1, where the reflected series u − u³/3 ≈ 2/3 costs ~0.12)
        assert!(Radius::from_f64(1.0).atan().to_f64() < 0.91);
        assert!(Radius::from_f64(2.0).atan().to_f64() < 1.113);
        assert!(Radius::from_f64(10.0).atan().to_f64() < 1.48);
        assert!(Radius::ZERO.atan().is_zero());
        // huge x ⇒ π/2
        assert!(Radius::INFINITY.atan().cmp_pow2(0) != Ordering::Less);
    }

    // ---- series / constants ----
    #[test]
    fn geom_series_bounds() {
        // x^n/(1-x) for |x| < 1
        let x = Radius::from_f64(0.5);
        let g = x.geom_series(3); // Σ_{k≥3} 0.5^k = 0.5^3/(1-0.5) = 0.125
        let xv = radius_value(&x);
        let x2 = &xv * &xv;
        let x3 = &x2 * &xv;
        let v = &x3 / &(&ifbig(1) - &xv);
        assert!(radius_value(&g) >= v);
        assert!(!x.geom_series(0).is_infinite()); // 1/(1-0.5) = 2, finite
    }

    #[test]
    fn const_pi_bounds() {
        let pi_up = Radius::const_pi();
        let pi_lo = Radius::const_pi_lower();
        assert!(pi_lo < pi_up);
        // 3 < π < 4
        assert!(Radius::from_f64(3.0) < pi_up);
        assert!(pi_lo < Radius::from_f64(4.0));
    }
}
