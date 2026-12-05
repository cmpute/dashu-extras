//! Powers, roots, and the integer-power functions on [`Ball`](crate::Ball), plus the
//! complex-ball modulus/sign ([`CBall::abs`] / [`CBall::sgn`]).
//!
//! Radius propagation follows the standard interval rules: each function's radius is the input radius
//! times a derivative/Lipschitz bound computed in [`Radius`] (rounded *down* wherever the quantity
//! sits in a denominator), plus one ulp of the midpoint when the `Context` computation was inexact.
//! `sqrt`/`nth_root`/`pow` are computed transcendental results (not finite literals), so the radius is
//! nonzero even for an exact input.

use crate::ball::{Ball, finish_mid, radius_to_repr};
use crate::cball::CBall;
use crate::radius::Radius;
use dashu_base::Sign;
use dashu_float::{Context, Repr};
use dashu_int::IBig;

impl Ball {
    /// `√self` at `prec` midpoint bits.
    ///
    /// A ball entirely negative has no real square root and yields [`Ball::INDETERMINATE`]; a ball
    /// straddling `0` yields the square root of its nonnegative part `[0, hi]`, represented as the
    /// symmetric ball `[√hi/2 ± √hi/2]`. For an entirely positive ball the radius is
    /// `self.rad / (2·√LB(|self|))` plus one ulp, where `LB` is the round-down magnitude bound.
    pub fn sqrt(&self, prec: usize) -> Ball {
        if self.is_negative() {
            return Ball::INDETERMINATE;
        }
        if self.mid.is_infinite() {
            return Ball::POSITIVE_INFINITY; // √(+∞) = +∞
        }
        if !self.is_positive() {
            // straddles (or touches) 0: sqrt([0, hi]) = [0, √hi], as the ball [√hi/2 ± √hi/2].
            // A whole-line ball has no finite upper endpoint (`Radius::from_repr` of an infinite
            // `Repr` is `ZERO`, not a bound) — the span is genuinely unbounded above.
            let sqrt_hi = if self.rad.is_infinite() {
                Radius::INFINITY
            } else {
                Radius::from_repr(&self.upper_bound()).sqrt()
            };
            if sqrt_hi.is_infinite() {
                return Ball::INDETERMINATE;
            }
            let rad = sqrt_hi.mul_pow2(-1);
            let mid = radius_to_repr(&rad);
            return Ball { mid, rad };
        }
        let (mid, eps) = finish_mid(Context::new(prec).sqrt(&self.mid), prec);
        // denom = 2·√LB(|self|), rounded down (a lower bound) so the quotient rounds up.
        let denom_lb = Radius::ONE
            .mul_pow2(1)
            .mul_down(&self.mag_lower().sqrt_lower());
        let rad = self.rad.div(&denom_lb).add(&eps);
        Ball { mid, rad }
    }

    /// `1/√self` at `prec` bits.
    ///
    /// A ball meeting `0` yields [`Ball::INDETERMINATE`] (the reciprocal of `√0` diverges).
    /// Computed as `self.sqrt(prec).inv(prec)` — sound, at two midpoint roundings.
    pub fn rsqrt(&self, prec: usize) -> Ball {
        if self.contains_zero() {
            return Ball::INDETERMINATE;
        }
        self.sqrt(prec).inv(prec)
    }

    /// The `n`-th root of `self` at `prec` bits — `nth_root`, matching `FBig`'s naming.
    ///
    /// `n == 0` yields [`Ball::INDETERMINATE`]; `n == 1` returns `self`; `n == 2`/`4` short-circuit
    /// to [`Ball::sqrt`]. An even root of a ball overlapping a negative number — or a root of a ball
    /// straddling `0` — yields [`Ball::INDETERMINATE`]; an odd root of a negative ball preserves the
    /// sign. The cube root (`n == 3`) uses the direct kernel (below); other exponents compute
    /// `exp(log(|self|) / n)` (with a sign flip for odd roots of a negative ball).
    pub fn nth_root(&self, n: usize, prec: usize) -> Ball {
        if n == 0 {
            return Ball::INDETERMINATE;
        }
        if n == 1 {
            return self.clone();
        }
        if n == 2 {
            return self.sqrt(prec);
        }
        if n == 4 {
            return self.sqrt(prec + 2).sqrt(prec);
        }
        if self.mid.is_infinite() {
            // ±∞^(1/n) = ±∞ (odd roots keep the sign; even roots of −∞ leave the domain) —
            // mirroring `sqrt`'s `√(+∞) = +∞` point ball
            return match self.mid.sign() {
                Sign::Positive => Ball::POSITIVE_INFINITY,
                Sign::Negative if n % 2 == 1 => Ball::NEGATIVE_INFINITY,
                _ => Ball::INDETERMINATE,
            };
        }
        if n == 3 && !self.contains_zero() {
            return self.cbrt_kernel(prec);
        }
        if self.contains_zero() || (self.is_negative() && n % 2 == 0) {
            return Ball::INDETERMINATE;
        }
        // The `Context::nth_root` kernel — one midpoint rounding where the `exp ∘ (log/n)`
        // composition spent three (and the odd-negative mirror one more: the kernel handles a
        // negative base with odd `n` natively).
        let (mid, eps) = finish_mid(Context::new(prec).nth_root(n, &self.mid), prec);
        // root' = (1/n)·|x|^(1/n − 1) is decreasing in |x|, so the supremum over the ball sits
        // at the lower magnitude: rad/(n·LB^((n−1)/n)), every denominator factor round-down.
        let r = self.mag_lower().nth_root_lower(n);
        let denom = r.pow_down(n - 1).mul_down(&Radius::from_u64(n as u64));
        let rad = self.rad.div(&denom).add(&eps);
        Ball { mid, rad }
    }

    /// The direct cube-root kernel for [`Ball::nth_root`](`Self::nth_root`)`(_, 3, _)` on a ball
    /// clear of zero: the midpoint from `Context::cbrt` (one rounding, where the `exp∘log`
    /// composition spends three), the radius from the derivative `cbrt'(x) = 1/(3·∛x²)`, which is
    /// decreasing in `|x|`, so the variation over the input is at most
    /// `rad / (3·∛LB(|x|)²)` (denominator factors rounded down).
    fn cbrt_kernel(&self, prec: usize) -> Ball {
        let pos = self.abs();
        let (mid, eps) = finish_mid(Context::new(prec).cbrt(&pos.mid), prec);
        let c = pos.mag_lower().nth_root_lower(3);
        let denom = c.mul_down(&c).mul_down(&Radius::from_u64(3));
        let out = Ball {
            mid,
            rad: pos.rad.div(&denom).add(&eps),
        };
        if self.is_negative() { out.neg() } else { out }
    }

    /// `self^n` for an integer `n` at `prec` bits.
    ///
    /// Binary exponentiation over ball multiplication — sound, and tight (O(log |n|) rounds). A
    /// negative exponent routes through [`Ball::inv`]; `n == 0` gives the exact `1` (including
    /// `0^0`).
    pub fn powi(&self, n: i64, prec: usize) -> Ball {
        if n == 0 {
            return Ball::ONE;
        }
        if self.mid.is_infinite() {
            // (±∞)^n: |n| odd keeps the sign, even n gives +∞; a negative exponent is 1/±∞ = 0
            if n < 0 {
                return Ball::ZERO;
            }
            let neg = self.mid.sign() == Sign::Negative && n % 2 == 1;
            return if neg {
                Ball::NEGATIVE_INFINITY
            } else {
                Ball::POSITIVE_INFINITY
            };
        }
        if n < 0 {
            return self.powi_abs(n.unsigned_abs(), prec).inv(prec);
        }
        self.powi_abs(n as u64, prec)
    }

    /// The positive-exponent body: the [`Context::powi`] kernel (one midpoint rounding where
    /// the binary ball-multiplication chain spent O(log n)), with the mean-value radius
    /// `|d(x^n)/dx| = n·|x|^(n−1) ≤ n·mag^(n−1)` — valid across a sign change too, since the
    /// supremum of the derivative over the ball is what the MVT needs.
    fn powi_abs(&self, n: u64, prec: usize) -> Ball {
        if n == 1 {
            return self.clone();
        }
        let (mid, eps) = finish_mid(Context::new(prec).powi(&self.mid, IBig::from(n)), prec);
        let rad = self
            .rad
            .mul(&Radius::from_u64(n).mul(&self.mag().pow((n - 1) as usize)))
            .add(&eps);
        Ball { mid, rad }
    }

    /// `self^exp` at `prec` bits.
    ///
    /// An EXACT integer-valued exponent ball routes through [`Ball::powi`] (valid for a negative
    /// base). A base of exactly `0` with a positive exponent is `0`. Otherwise the base must be
    /// entirely positive — `exp(exp · log(self))` — and any other input yields
    /// [`Ball::INDETERMINATE`].
    pub fn pow(&self, exp: &Ball, prec: usize) -> Ball {
        // Integer shortcut only for an EXACT integer exponent (rad == 0). `get_unique_int` alone
        // also accepts a nonzero-radius ball that merely *pins* an integer (e.g. [−1/16, 1/16]
        // pins 0); routing that to `powi` would drop the exponent's uncertainty and return a
        // non-enclosing point ball (the exponent ball must be *exact* for the same reason).
        if exp.is_exact() {
            if let Some(n) = exp.get_unique_int() {
                return match i64::try_from(&n) {
                    Ok(k) => self.powi(k, prec),
                    Err(_) => Ball::INDETERMINATE, // exponent too large for i64 — non-integer path
                };
            }
        }
        // 0^y: y > 0 → 0; y ≤ 0 or touching 0 → indeterminate. (0^0 is already
        // handled above by the exact-integer shortcut.) Only an *exact* zero base qualifies — a
        // ball straddling 0 has no real non-integer power, and stays indeterminate below.
        if self.is_zero() {
            return if exp.is_positive() {
                Ball::ZERO
            } else {
                Ball::INDETERMINATE
            };
        }
        if self.is_positive() {
            if !self.is_finite() || !exp.is_finite() {
                // degenerate infinities: the composed exp∘log path resolves them
                // (log(+∞) = +∞, exp(±∞) = ±∞/0 point balls)
                return exp.mul(&self.log(prec), prec).exp(prec);
            }
            // The [`Context::powf`] kernel midpoint. Radius: the relative-error fold —
            // z*/z = exp(Δ) with `|Δ| ≤ |y|·rad_x/LB(x) + mag|ln x|·rad_y` (the variation of
            // `y·ln x` over the rectangle), so `|z* − z| ≤ z·Δ·e^Δ`. This is the
            // result-scaled relative form the composed path only approximated.
            let (mid, eps) = finish_mid(Context::new(prec).powf(&self.mid, &exp.mid, None), prec);
            let delta = exp
                .mag()
                .mul(&self.rad.div(&self.mag_lower()))
                .add(&Radius::max(self.mag().log(), self.mag_lower().neg_log()).mul(&exp.rad));
            let z_mag = Radius::from_repr(&mid).add(&eps);
            let rad = z_mag.mul(&delta).mul(&delta.exp()).add(&eps);
            Ball { mid, rad }
        } else {
            Ball::INDETERMINATE
        }
    }

    /// `√(self² + other²)` at `prec` bits — the `Context::hypot` kernel
    /// (one rounding where the `sqr + add + sqrt` composition spent three).
    ///
    /// Radius: the gradient fold `(|x|·rad_x + |y|·rad_y) / LB(hypot)` — `∂h/∂x = x/h` bounded
    /// by `mag(x)/lb` — with the exact rectangle minimum `√(dx² + dy²)` (round-down `Radius`) as
    /// the denominator. Since `|∇hypot| = 1` everywhere, the 1-Lipschitz `rad_x + rad_y` bounds
    /// too, and it is far tighter when the lower bound sits far below the magnitudes (the
    /// gradient fold is correlation-blind: `x ∈ [1, 1999], y ∈ [−2, 2]` prices 1.4·10⁶ where the
    /// Lipschitz bound prices 1001); the radius takes the **smaller** of the two sound bounds,
    /// and the Lipschitz bound alone when the rectangle covers the origin (`lb = 0`).
    pub fn hypot(&self, other: &Ball, prec: usize) -> Ball {
        if self.rad.is_infinite() || other.rad.is_infinite() {
            return Ball::INDETERMINATE;
        }
        if self.mid.is_infinite() || other.mid.is_infinite() {
            return Ball::POSITIVE_INFINITY; // hypot(±∞, ·) = +∞, a point ball
        }
        let (mid, eps) = finish_mid(Context::new(prec).hypot(&self.mid, &other.mid), prec);
        let dx = self.mag_lower();
        let dy = other.mag_lower();
        let lb = dx.mul_down(&dx).add_down(&dy.mul_down(&dy)).sqrt_lower();
        let lip = self.rad.add(&other.rad);
        let rad = if lb.is_zero() {
            lip
        } else {
            Radius::min(
                self.mag()
                    .mul(&self.rad)
                    .add(&other.mag().mul(&other.rad))
                    .div(&lb),
                lip,
            )
        };
        Ball {
            mid,
            rad: rad.add(&eps),
        }
    }
}

impl CBall {
    /// The modulus `|z| = √(re² + im²)` at `prec` bits (the `hypot` of the two axis balls).
    /// This is the set-modulus — a genuine enclosure of
    /// `{|z| : z ∈ rectangle}` — not the cheap sign-flip of the real [`Ball::abs`].
    #[inline]
    pub fn abs(&self, prec: usize) -> Ball {
        self.re.hypot(&self.im, prec)
    }

    /// The direction signum `z / |z|` at `prec` bits — the point of the unit circle in `z`'s
    /// direction (no real-ball counterpart).
    ///
    /// The composed `|z|` ball can dip below zero through its radius (as with `inv`'s `‖z‖²`), so
    /// the division uses the *proven* modulus lower bound `√(dx² + dy²)` — the exact minimum of
    /// `|z|` over the rectangle, in round-down `Radius` — via the crate-internal `div_with_mag_lower`
    /// division primitive; a
    /// rectangle strictly avoiding the origin never washes out to the whole plane.
    ///
    /// A rectangle containing the origin has no direction (`z/|z|` is unbounded on it) →
    /// [`CBall::INDETERMINATE`]; likewise for an infinite midpoint (an infinite ball has no
    /// representable direction here).
    pub fn sgn(&self, prec: usize) -> CBall {
        if self.contains_zero() {
            return CBall::INDETERMINATE;
        }
        if self.re.midpoint().is_infinite() || self.im.midpoint().is_infinite() {
            return CBall::INDETERMINATE;
        }
        let a = self.abs(prec);
        if a.midpoint().is_infinite() || a.radius().is_infinite() {
            return CBall::INDETERMINATE;
        }
        let dx = self.re.mag_lower();
        let dy = self.im.mag_lower();
        let lb = dx.mul_down(&dx).add_down(&dy.mul_down(&dy)).sqrt_lower();
        CBall {
            re: self.re.div_with_mag_lower(&a, lb, prec),
            im: self.im.div_with_mag_lower(&a, lb, prec),
        }
    }

    /// The principal square root `√z` at `prec` bits, through the
    /// cancellation-free form — for `x ≥ 0`: `a = √((r+x)/2)`, `b = y/(2a)` with `r = |z|`; for
    /// `x < 0` the mirrored branch computes `b = ±√((r−x)/2)` first (`r − x = r + |x|` cannot
    /// cancel). The naive `(r±x)/2` pair subtracts nearly-equal magnitudes when `|y| ≪ |x|`;
    /// this form never does, and `√(3+4i) = 2+i` stays exact through the whole chain.
    ///
    /// The division `y/(2a)` uses the *proven* lower bound of `a` — the exact minimum of
    /// `√((|z|+x)/2)` over the rectangle, in round-down [`Radius`] — rather than the composed
    /// `a` ball's own lower endpoint: `hypot`'s radius is correlation-blind, so the composed
    /// `(r+x)/2` can straddle zero on a rectangle as routine as `x ∈ [1,1999], y ∈ [−2,2]`,
    /// washing a bounded root out to the whole plane. On the `x < 0` branch, an imaginary part
    /// straddling zero emits the *symmetric* image (the principal roots of the conjugate pair
    /// have both imaginary signs): the real part `y/(2b₀)` straddles naturally, and the
    /// imaginary part is `[0 ± |b₀|]`.
    ///
    /// Special values: an exact real input takes the real axis (`√(x > 0)` real, `√(x < 0) =
    /// +i·√|x|` — the principal side); a real rectangle straddling the cut contributes the
    /// pure-imaginary branch that neither real gate can represent → [`CBall::INDETERMINATE`]
    /// (a lopsided tight enclosure is a future refinement); a rectangle touching the
    /// origin likewise.
    pub fn sqrt(&self, prec: usize) -> CBall {
        if !self.is_finite() {
            return CBall::INDETERMINATE;
        }
        if self.is_zero() {
            return CBall::ZERO; // √0 = 0 exact
        }
        if self.im.is_zero() {
            if self.re.is_positive() {
                return CBall::from_re(self.re.sqrt(prec));
            }
            if self.re.is_negative() {
                return CBall::from_parts(Ball::ZERO, self.re.neg().sqrt(prec));
            }
            return CBall::INDETERMINATE; // straddles the cut
        }
        if self.contains_zero() {
            return CBall::INDETERMINATE; // the image hugs the branch point
        }
        let r = self.re.hypot(&self.im, prec);
        // `y*`: the imaginary endpoint closest to 0 — where `|y|` (hence `|z| ± x`) is minimal
        let y_star = if self.im.contains_zero() {
            Repr::zero()
        } else if self.im.is_positive() {
            self.im.lo_repr()
        } else {
            self.im.hi_repr()
        };
        // `min over the rectangle of (hypot(x, y*) + σ·x)` for σ = ±1: increasing in x under
        // σ = +1 (branch `a = √((r+x)/2)`, minimum at `x_lo`), decreasing under σ = −1 (branch
        // `b₀ = √((r−x)/2)`, minimum at `x_hi`); and `hypot(x, y*) > |x|` strictly whenever
        // `y* ≠ 0` (guaranteed here, since a straddling `x` with a straddling `y` was gated
        // above) — so the value is a proven positive lower bound, every factor round-down.
        let y_lo = Radius::from_repr_lower(&y_star);
        let hyp_y = y_lo.mul_down(&y_lo);
        // `hypot(end, y*) + σ·end` — added when `σ·end ≥ 0`, subtracted otherwise
        let min_sqrt_arg = |end: &Repr<2>, sigma: bool| -> Radius {
            let e = Radius::from_repr_lower(end);
            let hyp = e.mul_down(&e).add_down(&hyp_y).sqrt_lower();
            if sigma == (end.sign() != Sign::Negative) {
                hyp.add_down(&e)
            } else {
                hyp.sub_down(&e)
            }
        };
        if self.re.midpoint().sign() != Sign::Negative {
            let a = r.add(&self.re, prec).mul_pow2(-1).sqrt(prec);
            let lb = min_sqrt_arg(&self.re.lo_repr(), true)
                .mul_pow2(-1)
                .sqrt_lower();
            let b = self.im.div_with_mag_lower(&a.mul_pow2(1), lb, prec);
            CBall::from_parts(a, b)
        } else {
            let b0 = r.sub(&self.re, prec).mul_pow2(-1).sqrt(prec);
            let lb = min_sqrt_arg(&self.re.hi_repr(), false)
                .mul_pow2(-1)
                .sqrt_lower();
            if self.im.contains_zero() {
                // both conjugate signs occur: symmetric imaginary part
                CBall::from_parts(
                    self.im.div_with_mag_lower(&b0.mul_pow2(1), lb, prec),
                    Ball::from_parts(Repr::zero(), b0.mag()),
                )
            } else {
                let b = if self.im.is_negative() { b0.neg() } else { b0 };
                let a = self.im.div_with_mag_lower(&b.mul_pow2(1), lb, prec);
                CBall::from_parts(a, b)
            }
        }
    }

    /// `1/√z` at `prec` bits — [`CBall::sqrt`] composed with the dedicated
    /// [`CBall::inv`] kernel, which re-widens a washed root soundly (a reciprocal of a ball
    /// touching the origin is genuinely unbounded). Sound at two midpoint roundings, where a
    /// dedicated `(z+r)/‖z‖^{3/2}` identity would spend one.
    pub fn rsqrt(&self, prec: usize) -> CBall {
        self.sqrt(prec).inv(prec)
    }

    /// The principal `n`-th root `z^{1/n}` at `prec` bits — `nth_root`, matching the complex
    /// surface: `n == 0` →
    /// [`CBall::INDETERMINATE`], `n == 1` → `self`, `n == 2`/`4` → [`CBall::sqrt`] (twice —
    /// halving the principal argument stays principal), a positive-real input stays exactly
    /// real through the real kernel. Everything else computes `exp(log z / n)` — the
    /// **principal** branch, so `(−8)^{1/3} = 1 + i√3`, unlike the real [`Ball::nth_root`]'s
    /// odd-negative-real convention (and an exact negative real takes the complex value, not
    /// [`Ball::INDETERMINATE`]).
    pub fn nth_root(&self, n: usize, prec: usize) -> CBall {
        if n == 0 {
            return CBall::INDETERMINATE;
        }
        if n == 1 {
            return self.clone();
        }
        if n == 2 {
            return self.sqrt(prec);
        }
        if n == 4 {
            return self.sqrt(prec).sqrt(prec);
        }
        if !self.is_finite() {
            return CBall::INDETERMINATE;
        }
        if self.is_real() {
            if self.re.is_positive() {
                return CBall::from_re(self.re.nth_root(n, prec));
            }
            if !self.re.is_negative() {
                return CBall::INDETERMINATE; // straddles 0
            }
            // an exact negative real falls through: principal `|z|^{1/n}·e^{iπ/n}`
        }
        if self.contains_zero() {
            return CBall::INDETERMINATE;
        }
        self.log(prec)
            .div(&CBall::from_int(IBig::from(n)), prec)
            .exp(prec)
    }

    /// `z^n` for an integer `n` at `prec` bits: `n == 0` → the exact
    /// `1`, `n < 0` → [`CBall::inv`] then the positive chain, and
    /// the positive chain is left-to-right binary exponentiation over [`CBall::sqr`]/[`CBall::mul`].
    ///
    /// A base that is an **exact** point `t·(1+i)` (identical parts, zero radii) powers through
    /// the exact lattice `(1+i)^n = (−1)^{⌊n/4⌋}·2^{n/2}·table[n mod 4]` with
    /// `table = [(1,0),(1,1),(0,1),(−1,1)]` — one real [`Ball::powi`] for `t^n` plus exact
    /// powers of two (base 2 makes `2^{n/2}` exact even for odd `n`), so the zero component of
    /// an even power is *exactly* zero. The gate must be exact: on a rectangle `re == im` is a
    /// square with independent parts, not the diagonal, and the lattice would fabricate that
    /// zero component (`[0.9, 1.1]²` has real part −0.4, not 0).
    pub fn powi(&self, n: i64, prec: usize) -> CBall {
        if n == 0 {
            return CBall::ONE; // includes 0^0, matching the real `powi`
        }
        if n == 1 {
            return self.clone();
        }
        if !self.is_finite() {
            return CBall::INDETERMINATE;
        }
        if n < 0 {
            return self.inv(prec).powi_abs(n.unsigned_abs(), prec);
        }
        self.powi_abs(n as u64, prec)
    }

    /// The positive-exponent body of [`CBall::powi`]: the exact diagonal lattice, else the
    /// binary exponentiation chain.
    fn powi_abs(&self, n: u64, prec: usize) -> CBall {
        if n == 1 {
            return self.clone();
        }
        if self.is_exact() && self.re == self.im {
            let t_n = self.re.powi(n as i64, prec);
            // (1+i)^n = (−1)^{⌊n/4⌋}·2^{⌊n/2⌋}·(a, b), (a, b) indexed by n mod 4
            const LATTICE: [(i32, i32); 4] = [(1, 0), (1, 1), (0, 1), (-1, 1)];
            let (a, b) = LATTICE[(n % 4) as usize];
            let sign: i32 = if (n / 4) % 2 == 0 { 1 } else { -1 };
            let pow2 = Ball::from_repr(Repr::new(IBig::from(1), (n / 2) as isize));
            let part = |v: i32| -> Ball {
                if v == 0 {
                    return Ball::ZERO;
                }
                let s = v * sign;
                let unit = if s < 0 { pow2.neg() } else { pow2.clone() };
                unit.mul(&t_n, prec)
            };
            return CBall::from_parts(part(a), part(b));
        }
        let mut acc = self.clone();
        for i in (0..(63 - n.leading_zeros())).rev() {
            acc = acc.sqr(prec);
            if n & (1 << i) != 0 {
                acc = acc.mul(self, prec);
            }
        }
        acc
    }

    /// The general power `z^w = exp(w·log z)` at `prec` bits.
    ///
    /// Dispatch order matters: `w == 0` → the exact `1` (including `0^0`); an **exact integer**
    /// real `w` routes to [`CBall::powi`] (entire, so valid for every base — `get_unique_int`
    /// alone would also accept a nonzero-radius ball that merely *pins* an integer, dropping
    /// the exponent's uncertainty); an exact zero base is `0` under a positive real exponent
    /// and [`CBall::INDETERMINATE`] otherwise; a rectangle merely *touching* the origin is
    /// [`CBall::INDETERMINATE`] as well (`0^w` on it is not the point zero — `[0±1]^2` must
    /// enclose `0.25`). Everything else composes `exp` of the tracked `w·log z` product.
    pub fn pow(&self, exp: &CBall, prec: usize) -> CBall {
        if exp.is_zero() {
            return CBall::ONE;
        }
        // Integer shortcut only for an EXACT integer exponent (rad == 0) — `get_unique_int`
        // alone also accepts a nonzero-radius ball that merely *pins* an integer
        // (e.g. [31133 − 2⁻¹⁵, 31133 + 2⁻¹⁵]), and routing that to `powi` would drop the
        // exponent's uncertainty and return a non-enclosing point ball (identical to real
        // [`Ball::pow`]'s `is_exact` guard).
        if exp.is_real() && exp.is_exact() {
            if let Some(k) = exp.re.get_unique_int() {
                return match i64::try_from(&k) {
                    Ok(e) => self.powi(e, prec),
                    Err(_) => CBall::INDETERMINATE, // |w| beyond i64 — non-integer path
                };
            }
        }
        if self.is_zero() {
            return if exp.is_real() && exp.re.is_positive() {
                CBall::ZERO
            } else {
                CBall::INDETERMINATE
            };
        }
        if self.contains_zero() || !self.is_finite() || !exp.is_finite() {
            return CBall::INDETERMINATE;
        }
        self.log(prec).mul(exp, prec).exp(prec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_float::{Context, FBig, Repr, round::mode::Zero};
    use dashu_int::IBig;

    const REF_PREC: usize = 200;

    /// Exact integer ball `n`.
    fn iball(n: i64) -> Ball {
        Ball::from_int(IBig::from(n))
    }

    /// `[mid ± 2^e]`.
    fn ball_rad(mid: i64, e: isize) -> Ball {
        Ball {
            mid: Repr::new(IBig::from(mid), 0),
            rad: Radius::from_pow2(e),
        }
    }

    /// An `FBig` at `REF_PREC` bits, for high-precision reference values.
    fn ifbig(n: i64) -> FBig<Zero, 2> {
        FBig::from_repr(Repr::new(IBig::from(n), 0), Context::new(REF_PREC))
    }

    #[test]
    fn sqrt_encloses() {
        // √2 at 53 bits encloses the 200-bit reference
        let s2 = ifbig(2).sqrt();
        assert!(iball(2).sqrt(53).contains_point(s2.repr()));
        // √0 = 0 exact; √4 = 2 exact at ample precision
        assert!(iball(0).sqrt(200).is_zero());
        assert!(iball(4).sqrt(200).contains(&iball(2)));
        // entirely negative → indeterminate
        assert!(iball(-4).sqrt(200).rad.is_infinite());
        // straddling [0 ± 2] → [0, √2], containing 0 and √2
        let straddle = ball_rad(0, 1).sqrt(200);
        assert!(straddle.contains_point(&Repr::zero()));
        assert!(straddle.contains_point(s2.repr()));
        // radius shrinks as precision grows
        assert!(iball(2).sqrt(200).rad < iball(2).sqrt(50).rad);
    }

    #[test]
    fn rsqrt_cases() {
        // 1/√4 = 1/2
        assert!(
            iball(4)
                .rsqrt(200)
                .contains_point(&Repr::new(IBig::from(1), -1))
        );
        // 1/√0 diverges
        assert!(iball(0).rsqrt(200).rad.is_infinite());
        // negative → indeterminate (via sqrt)
        assert!(iball(-4).rsqrt(200).rad.is_infinite());
    }

    #[test]
    fn root_cases() {
        // cube root of 8 = 2; fourth root of 16 = 2; square root of 16 = 4
        assert!(iball(8).nth_root(3, 200).contains(&iball(2)));
        assert!(iball(16).nth_root(4, 200).contains(&iball(2)));
        assert!(iball(16).nth_root(2, 200).contains(&iball(4)));
        // odd root of a negative ball preserves the sign
        assert!(iball(-8).nth_root(3, 200).contains(&iball(-2)));
        // even root of a negative ball → indeterminate
        assert!(iball(-16).nth_root(2, 200).rad.is_infinite());
        // degenerate exponents
        assert_eq!(iball(7).nth_root(1, 200), iball(7));
        assert!(iball(7).nth_root(0, 200).rad.is_infinite());
    }

    #[test]
    fn powi_cases() {
        assert!(iball(2).powi(10, 200).contains(&iball(1024)));
        assert!(
            iball(2)
                .powi(-2, 200)
                .contains_point(&Repr::new(IBig::from(1), -2))
        ); // 2^-2 = 1/4
        assert_eq!(iball(7).powi(1, 200), iball(7));
        assert_eq!(iball(0).powi(0, 200), Ball::ONE);
        // negative base, even/odd exponents
        assert!(iball(-2).powi(3, 200).contains(&iball(-8)));
        assert!(iball(-2).powi(2, 200).contains(&iball(4)));
    }

    #[test]
    fn cbrt_kernel_cases() {
        // ∛2 at 53 bits encloses the 200-bit reference, with the derivative-tight radius
        // `rad_in/(3·∛LB²) ≈ 2^-50/4.76 < 2^-51`
        let x = ball_rad(2, -50);
        let r3 = x.nth_root(3, 53);
        let r2: FBig<Zero, 2> = Context::new(REF_PREC)
            .cbrt(&Repr::new(IBig::from(2), 0))
            .unwrap()
            .value();
        assert!(r3.contains_point(r2.repr()));
        assert!(r3.rad < Radius::from_pow2(-51));
        // negative odd root keeps the sign through the kernel
        let n3 = ball_rad(-8, -40).nth_root(3, 53);
        let c8: FBig<Zero, 2> = Context::new(REF_PREC)
            .cbrt(&Repr::new(IBig::from(-8), 0))
            .unwrap()
            .value();
        assert!(n3.contains_point(c8.repr()));
        assert!(n3.is_negative());
        // a perfect cube resolves to (near-)zero radius
        assert!(iball(8).nth_root(3, 200).contains(&iball(2)));
        assert!(iball(8).nth_root(3, 200).rad < Radius::from_pow2(-190));
        // ±∞ point results: +∞ for any n; −∞ only through odd roots
        assert_eq!(
            Ball::POSITIVE_INFINITY.nth_root(3, 53),
            Ball::POSITIVE_INFINITY
        );
        assert_eq!(
            Ball::POSITIVE_INFINITY.nth_root(6, 53),
            Ball::POSITIVE_INFINITY
        );
        assert_eq!(
            Ball::NEGATIVE_INFINITY.nth_root(3, 53),
            Ball::NEGATIVE_INFINITY
        );
        assert!(Ball::NEGATIVE_INFINITY.nth_root(2, 53).rad.is_infinite());
        // a ball straddling 0 stays indeterminate (infinite Lipschitz constant at the origin)
        assert!(ball_rad(0, 1).nth_root(3, 53).rad.is_infinite());
    }

    #[test]
    fn pow_cases() {
        // integer exponent → powi path (works for a negative base)
        assert!(iball(2).pow(&iball(10), 200).contains(&iball(1024)));
        assert!(iball(-2).pow(&iball(3), 200).contains(&iball(-8)));
        // 2^0.5 = √2
        let half = Ball::from_f64(0.5);
        assert!(
            iball(2)
                .pow(&half, 200)
                .contains_point(ifbig(2).sqrt().repr())
        );
        // negative base, non-integer exponent → indeterminate
        assert!(iball(-2).pow(&half, 200).rad.is_infinite());
    }

    #[test]
    fn pow_inexact_integer_exponent_keeps_uncertainty() {
        // Regression: an exponent ball with nonzero radius that merely *pins* an integer must NOT
        // collapse to the integer power. [0 ± 1/16] pins 0, so pow(2, ·) must still enclose the
        // true image [2^(−1/16), 2^(1/16)] ≈ [0.958, 1.044] — not the point ball 1.
        let exp = Ball::from_parts(Repr::zero(), Radius::from_pow2(-4));
        let out = iball(2).pow(&exp, 53);
        let lo = ifbig(2).powf(&FBig::from_repr(
            Repr::new(IBig::from(-1), -4),
            Context::new(200),
        ));
        let hi = ifbig(2).powf(&FBig::from_repr(
            Repr::new(IBig::from(1), -4),
            Context::new(200),
        ));
        assert!(
            out.contains_point(lo.repr()),
            "pow lost the exponent's uncertainty: {out:?}"
        );
        assert!(
            out.contains_point(hi.repr()),
            "pow lost the exponent's uncertainty: {out:?}"
        );
        // an exponent pinning a nonzero integer likewise keeps its uncertainty
        let exp2 = Ball::from_parts(Repr::new(IBig::from(2), 0), Radius::from_pow2(-4)); // [2 ± 1/16]
        let out2 = iball(2).pow(&exp2, 53);
        assert!(
            out2.contains_point(
                ifbig(2)
                    .powf(&FBig::from_repr(
                        Repr::new(IBig::from(33), -4),
                        Context::new(200)
                    ))
                    .repr()
            )
        ); // 2^2.0625
    }

    #[test]
    fn pow_zero_base() {
        // 0^(positive non-integer) = 0; was indeterminate before.
        assert!(iball(0).pow(&Ball::from_f64(0.5), 200).is_zero());
        // 0^(positive integer) still 0 via powi; 0^0 = 1; 0^(negative) indeterminate
        assert!(iball(0).pow(&iball(3), 200).is_zero());
        assert_eq!(iball(0).pow(&iball(0), 200), Ball::ONE);
        assert!(iball(0).pow(&iball(-1), 200).rad.is_infinite());
    }

    #[test]
    fn hypot_cases() {
        // 3-4-5 triangle
        assert!(iball(3).hypot(&iball(4), 200).contains(&iball(5)));
        assert!(iball(5).hypot(&iball(0), 200).contains(&iball(5)));
    }

    #[test]
    fn sqrt_whole_line_is_indeterminate() {
        // sqrt([−∞, +∞]) is unbounded above: a whole-line result, never [0 ± 0] (regression:
        // the straddle branch used to read the +∞ upper endpoint through `Radius::from_repr`,
        // which maps an infinite `Repr` to ZERO and collapsed the span)
        let z = Ball::INDETERMINATE.sqrt(53);
        assert!(z.radius().is_infinite() && z.midpoint().significand().is_zero());
        // a point-infinity input keeps its dedicated branch
        assert!(Ball::POSITIVE_INFINITY.sqrt(53).midpoint().is_infinite());
    }
}

#[cfg(test)]
mod cball_tests {
    use crate::Ball;
    use crate::cball::CBall;
    use crate::cball::fixtures::{cb, cball_rad, icb, rball};
    use crate::math::consts::pi;
    use crate::radius::Radius;
    use dashu_float::Repr;
    use dashu_int::IBig;

    const REF_PREC: usize = 200;

    /// The same value as a real ball (for reference evaluation through the real kernels).
    fn refball(n: i64) -> Ball {
        Ball::from_repr(Repr::new(IBig::from(n), 0))
    }

    /// An `FBig` at `REF_PREC` bits, for high-precision reference values.
    fn ifbig(n: i64) -> dashu_float::FBig<dashu_float::round::mode::Zero, 2> {
        dashu_float::FBig::from_repr(
            Repr::new(IBig::from(n), 0),
            dashu_float::Context::new(REF_PREC),
        )
    }

    #[test]
    fn abs_of_3_4_5_triangle() {
        // |3 + 4i| = 5 exactly (a Stage 10 verification bullet)
        let z = icb(3, 4).abs(200);
        assert!(z.is_exact());
        assert_eq!(*z.midpoint(), Repr::new(IBig::from(5), 0));
        // with radius: |[3 ± 1] + 0i| ⊇ [2, 4]
        let w = cb(rball(3, 0), crate::Ball::ZERO).abs(200);
        assert!(w.contains_point(&Repr::new(IBig::from(2), 0)));
        assert!(w.contains_point(&Repr::new(IBig::from(4), 0)));
    }

    #[test]
    fn abs_specials() {
        // a whole-line axis → the modulus spans to ∞
        assert!(
            cb(crate::Ball::INDETERMINATE, rball(4, 0))
                .abs(53)
                .radius()
                .is_infinite()
        );
        // |∞ + 0i| = +∞ (point)
        assert!(
            cb(Ball::POSITIVE_INFINITY, crate::Ball::ZERO)
                .abs(53)
                .midpoint()
                .is_infinite()
        );
    }

    #[test]
    fn sgn_of_3_4_5_triangle() {
        // sgn(3+4i) = (3+4i)/5 = 0.6 + 0.8i — not dyadic, so both midpoints round at prec;
        // the exact input gives a pure-ε radius (the analytic numerator vanishes)
        let z = icb(3, 4).sgn(200);
        assert!(z.re().is_positive() && z.im().is_positive());
        assert!(z.re().rad.is_finite() && z.im().rad.is_finite());
        // tight: radius < 2^-100 at prec 200 (the defining property z/|z| is verified by the fuzz
        // oracle; dyadic points of the image like 0.6 are not exactly representable here)
        assert!(z.re().rad.cmp_pow2(-100) == core::cmp::Ordering::Less);
        assert!(z.im().rad.cmp_pow2(-100) == core::cmp::Ordering::Less);
        // the unit-circle closure: |sgn| should sit inside the unit disk
        let r = z.re().sqr(200).add(&z.im().sqr(200), 200);
        assert!(r.contains(icb(1, 0).re()));
    }

    #[test]
    fn sgn_gates() {
        assert_eq!(CBall::ZERO.sgn(53), CBall::INDETERMINATE);
        // a rectangle containing the origin has no direction
        assert_eq!(cball_rad(0, 0, 0, 0).sgn(53), CBall::INDETERMINATE);
        assert_eq!(cball_rad(1, 1, 0, 0).sgn(53), CBall::INDETERMINATE);
        // an infinite midpoint has no representable direction here
        assert_eq!(
            cb(Ball::POSITIVE_INFINITY, rball(3, 0)).sgn(53),
            CBall::INDETERMINATE
        );
    }

    #[test]
    fn sgn_no_wash_out() {
        // [1 ± 0.75] + [1 ± 0.75]i avoids the origin (dx = dy = ¼) — the proven modulus lower
        // bound √(dx² + dy²) keeps both axes finite, where a composed |z|-ball division would
        // wash out (the composed hypot dips below zero)
        let wide = Ball {
            mid: Repr::one(),
            rad: Radius::from_f64(0.75),
        };
        let z = cb(wide.clone(), wide).sgn(200);
        assert!(z.re().rad.is_finite() && z.im().rad.is_finite());
        // encloses the direction of the midpoint (1+i)/√2 ≈ (0.707, 0.707)
        assert!(z.re().contains_point(&Repr::new(IBig::from(7), -1)));
        assert!(z.im().contains_point(&Repr::new(IBig::from(7), -1)));
    }
    #[test]
    fn sqrt_of_3_4_5_is_exact() {
        // √(3+4i) = 2+i — the cancellation-free chain stays all-zero-radius on exact inputs
        let z = icb(3, 4).sqrt(200);
        assert!(z.is_exact());
        assert_eq!(*z.re().midpoint(), Repr::new(IBig::from(2), 0));
        assert_eq!(*z.im().midpoint(), Repr::one());
        // √(−4) = 2i (the principal side of the cut)
        let w = icb(-4, 0).sqrt(200);
        assert!(w.is_exact());
        assert!(w.re().is_zero());
        assert_eq!(*w.im().midpoint(), Repr::new(IBig::from(2), 0));
    }

    #[test]
    fn sqrt_straddling_im_emits_both_conjugate_signs() {
        // Regression (review fix 2): √(−4 − i) = 0.2481 − 2.0153i; an x<0 branch that picks the
        // imaginary sign from im's midpoint sign alone drops the conjugate half of the image
        let z = icb(-4, -1).sqrt(200);
        let b0 = refball(17)
            .sqrt(REF_PREC)
            .add(&refball(4), REF_PREC)
            .mul_pow2(-1)
            .sqrt(REF_PREC); // √((√17+4)/2) = |Im √(−4−i)|
        let a = refball(1).div(&b0.mul_pow2(1), REF_PREC);
        assert!(z.re().contains_point(&a.into_midpoint()));
        assert!(z.im().contains_point(&b0.neg().into_midpoint()));
        // straddling imaginary part: both signs genuinely occur — the symmetric enclosure
        let z = cb(
            Ball {
                mid: Repr::new(IBig::from(-4), 0),
                rad: Radius::from_pow2(-10),
            },
            rball(0, 0),
        )
        .sqrt(200);
        assert!(z.im().contains_point(&Repr::zero()));
        assert!(z.im().rad.is_finite());
    }

    #[test]
    fn sqrt_wide_rectangle_stays_finite() {
        // Regression (review fix 3): x ∈ [1, 1999], y ∈ [−2, 2] — the composed (r+x)/2 straddles
        // zero through hypot's correlation-blind radius, which used to wash the whole root out
        let z = cb(
            Ball {
                mid: Repr::new(IBig::from(1000), 0),
                rad: Radius::from_f64(999.0),
            },
            Ball {
                mid: Repr::zero(),
                rad: Radius::from_pow2(1),
            },
        )
        .sqrt(200);
        assert!(z.re().rad.is_finite(), "sqrt washed out: {:?}", z.re());
        assert!(z.im().rad.is_finite(), "sqrt washed out: {:?}", z.im());
        // soundness spot: the corner 1+2i has √(1+2i) = a + bi with a = √((√5+1)/2), b = 1/(2a)
        let a = refball(5)
            .sqrt(REF_PREC)
            .add(&refball(1), REF_PREC)
            .mul_pow2(-1)
            .sqrt(REF_PREC);
        let b = refball(2).div(&a.mul_pow2(1), REF_PREC); // b = y/(2a) at the corner y = 2
        assert!(z.re().contains_point(&a.into_midpoint()));
        assert!(z.im().contains_point(&b.into_midpoint()));
    }

    #[test]
    fn sqrt_gates() {
        // exact origin → exact zero; origin-touching / whole-plane → indeterminate
        assert_eq!(CBall::ZERO.sqrt(53), CBall::ZERO);
        assert_eq!(cball_rad(0, 0, 0, 0).sqrt(53), CBall::INDETERMINATE);
        assert_eq!(CBall::INDETERMINATE.sqrt(53), CBall::INDETERMINATE);
        // a real rectangle straddling the cut owns both the real and the imaginary branch
        assert_eq!(cb(rball(0, 0), Ball::ZERO).sqrt(53), CBall::INDETERMINATE);
    }

    #[test]
    fn rsqrt_cases() {
        // 1/√4 = 1/2, exactly real
        let z = icb(4, 0).rsqrt(200);
        assert!(z.re().contains_point(&Repr::new(IBig::from(1), -1)));
        assert!(z.im().is_zero());
        // 1/√(−4) = −i/2
        let w = icb(-4, 0).rsqrt(200);
        assert!(w.re().contains_point(&Repr::zero()));
        assert!(w.im().contains_point(&Repr::new(IBig::from(-1), -1)));
        // unbounded at the origin: sqrt(0) is exact, so inv takes the real-axis shortcut and
        // reports the unboundedness on the real line only ({whole line, 0}), like real `inv`
        let z = CBall::ZERO.rsqrt(53);
        assert!(z.re().rad.is_infinite() && z.im().is_zero());
    }

    #[test]
    fn root_cases() {
        // positive real stays exactly real
        assert_eq!(icb(8, 0).nth_root(3, 200), icb(2, 0));
        // principal branch: (−8)^{1/3} = 1 + i√3 (NOT the real −2)
        let z = icb(-8, 0).nth_root(3, 200);
        assert!(z.re().contains_point(&Repr::one()));
        assert!(
            z.im()
                .contains_point(&refball(3).sqrt(REF_PREC).into_midpoint())
        );
        // (−16)^{1/4} = 2·e^{iπ/4} = √2 + √2·i through the doubled sqrt
        let w = icb(-16, 0).nth_root(4, 200);
        let s2 = refball(2).sqrt(REF_PREC);
        let s2_mid = s2.into_midpoint();
        assert!(w.re().contains_point(&s2_mid));
        assert!(w.im().contains_point(&s2_mid));
        // gates
        assert_eq!(icb(7, 1).nth_root(1, 200), icb(7, 1));
        assert_eq!(icb(7, 1).nth_root(0, 200), CBall::INDETERMINATE);
        assert_eq!(
            cb(rball(0, 0), Ball::ZERO).nth_root(3, 53),
            CBall::INDETERMINATE
        );
    }

    #[test]
    fn powi_diagonal_lattice() {
        // (3+3i)² = 18i — the zero real part is EXACT (the whole point of the lattice)
        assert_eq!(
            icb(3, 3).powi(2, 200),
            CBall::from_parts(Ball::ZERO, Ball::from_int(IBig::from(18)))
        );
        // (1+i)⁴ = −4, (2+2i)³ = −16+16i, (1+i)⁸ = 16 — odd n gives the dyadic 2^{n/2}
        assert_eq!(icb(1, 1).powi(4, 200), icb(-4, 0));
        assert_eq!(icb(2, 2).powi(3, 200), icb(-16, 16));
        assert_eq!(icb(1, 1).powi(8, 200), icb(16, 0));
        // (1+i)³ = −2+2i
        assert_eq!(icb(1, 1).powi(3, 200), icb(-2, 2));
        // negative exponent: 1/(2+2i)² = 1/(8i) = −i/8
        let z = icb(2, 2).powi(-2, 200);
        assert!(z.re().contains_point(&Repr::zero()));
        assert!(z.im().contains_point(&Repr::new(IBig::from(-1), -3)));
        // degenerate exponents and gates
        assert_eq!(icb(3, 4).powi(0, 200), CBall::ONE);
        assert_eq!(icb(3, 4).powi(1, 200), icb(3, 4));
        assert_eq!(CBall::INDETERMINATE.powi(2, 53), CBall::INDETERMINATE);
    }

    #[test]
    fn powi_lattice_gate_is_exact_only() {
        // Regression (review fix 4): on a RECTANGLE, re == im is a square with independent
        // parts, not the diagonal — [1 ± 1/8]² as both parts must NOT collapse its real part
        // to exactly 0 (the truth ranges over [1−(9/8)², (9/8)²−(7/8)²] ⊇ ¼)
        let square = Ball {
            mid: Repr::one(),
            rad: Radius::from_pow2(-3),
        };
        let z = cb(square.clone(), square).powi(2, 200);
        assert!(!z.re().rad.is_zero(), "lattice fired on a non-exact square");
        assert!(z.re().contains_point(&Repr::new(IBig::from(1), -2))); // ¼
        assert!(z.re().contains_point(&Repr::new(IBig::from(-17), -6))); // −17/64
    }

    #[test]
    fn pow_cases() {
        // exact integer exponent → powi (works from the exact zero base: 0^2 = 0, 0^0 = 1)
        assert_eq!(icb(2, 0).pow(&icb(10, 0), 200), icb(1024, 0));
        assert!(icb(0, 0).pow(&icb(2, 0), 200).is_zero());
        assert_eq!(icb(0, 0).pow(&CBall::ZERO, 200), CBall::ONE);
        // 2^{1/2} = √2 through the exp∘log composition
        let half = CBall::from_parts(Ball::from_repr(Repr::new(IBig::from(1), -1)), Ball::ZERO);
        assert!(
            icb(2, 0)
                .pow(&half, 200)
                .re()
                .contains_point(&refball(2).sqrt(REF_PREC).into_midpoint())
        );
        // i^i = e^{−π/2}, real positive
        let w = CBall::I.pow(&CBall::I, 53);
        let half_pi = pi(REF_PREC).mul_pow2(-1);
        assert!(
            w.re()
                .contains_point(&half_pi.neg().exp(REF_PREC).into_midpoint())
        );
        assert!(w.im().contains_point(&Repr::zero()));
    }

    #[test]
    fn pow_origin_touching_base_is_not_zero() {
        // Regression (review fix 5): [0 ± 1]^2 must enclose (½)² = ¼ — an exact-zero gate on
        // contains_zero() would return the point 0
        let z = cb(rball(0, 0), Ball::ZERO).pow(&icb(2, 0), 200);
        assert!(z.re().contains_point(&Repr::new(IBig::from(1), -2)));
        assert!(z.re().rad.is_finite());
        // a non-real exponent on the exact zero base is indeterminate
        assert_eq!(icb(0, 0).pow(&CBall::I, 200), CBall::INDETERMINATE);
        // a negative integer exponent routes through powi→inv first: 1/0 is unbounded on the
        // real line ({whole line, 0}, the real-inv convention)
        let w = icb(0, 0).pow(&icb(-1, 0), 200);
        assert!(w.re().rad.is_infinite() && w.im().is_zero());
        // a rectangle merely touching the origin (non-exact) is indeterminate
        assert_eq!(
            cb(rball(0, -4), Ball::ZERO).pow(
                &CBall::from_parts(Ball::from_repr(Repr::new(IBig::from(1), -1)), Ball::ZERO),
                53
            ),
            CBall::INDETERMINATE
        );
    }

    #[test]
    fn pow_inexact_integer_pinned_exponent_keeps_uncertainty() {
        // Regression: an exponent ball with nonzero radius that merely *pins* an integer must
        // NOT collapse to the integer power. [31133 ± 2⁻¹⁵] pins 31133 — powi(31133) would
        // return a point ball, dropping the exponent's uncertainty entirely (the
        // fuzz-scan-caught defect; identical to real `Ball::pow`'s `is_exact` guard).
        let w = CBall::from_parts(
            Ball::from_repr(Repr::new(IBig::from(1020166145i64), -15))
                .add_error(Radius::from_pow2(-15)),
            Ball::ZERO,
        );
        assert!(!w.is_exact());
        assert_eq!(w.re.get_unique_int(), Some(IBig::from(31133))); // it really does pin one
        let z = icb(2, 0).pow(&w, 100);
        // the truth is 2^w over w ∈ [1020166144·2⁻¹⁵, 1020166146·2⁻¹⁵] — a genuine interval
        let ctx = dashu_float::Context::<dashu_float::round::mode::Zero>::new(REF_PREC);
        let w_lo = ifbig(2).powf(&dashu_float::FBig::from_repr(
            Repr::new(IBig::from(1020166144i64), -15),
            ctx,
        ));
        let w_hi = ifbig(2).powf(&dashu_float::FBig::from_repr(
            Repr::new(IBig::from(1020166146i64), -15),
            ctx,
        ));
        assert!(
            z.re().contains_point(w_lo.repr()),
            "pow lost the exponent's uncertainty: {:?}",
            z.re()
        );
        assert!(z.re().contains_point(w_hi.repr()));
        assert!(
            z.re().rad.cmp_pow2(-80) == core::cmp::Ordering::Greater,
            "the width of the pinned exponent must show up in the result"
        );
    }
}
