//! `siqs_split` — the self-initializing quadratic sieve (SIQS).
//!
//! Pollard-rho's cost follows the *smallest* prime factor — `O(√p)` — which puts a semiprime
//! of two large factors out of its reach. The quadratic sieve's cost follows the size of `n`
//! alone. This is the compact, single-large-prime SIQS, in five stages:
//!
//! 1. **Factor base** — `2` and the odd primes `p` with `(n/p) = 1`, each with a root of
//!    `t² ≡ n (mod p)`.
//! 2. **Sieve polynomials** — `Q(x) = (a·x + b)² − n` with `b² ≡ n (mod a)`, so that
//!    `p | Q(x)` exactly at `x ≡ a⁻¹·(±t_p − b) (mod p)`. *Self-initializing*: `a` is a
//!    product of factor-base primes `q₁⋯q_s`, and the `2^(s−1)` sign patterns of one CRT
//!    solution of `b² ≡ n (mod a)` give a whole *group* of polynomials.
//! 3. **Sieve** — approximate logarithms accumulate along the roots' arithmetic
//!    progressions, and the positions that reach the threshold are divided out exactly, a
//!    prime only where `x` hits one of its roots. A quotient of 1 is a relation; one up to the
//!    large-prime bound is kept until its partner arrives.
//! 4. **Linear algebra** — the relations' exponent parities over 𝔽₂, by Gaussian
//!    elimination on bit rows; a dependency yields `X² ≡ Y² (mod n)`.
//! 5. **gcd** — `gcd(X − Y, n)`, nontrivial with probability `1/2` per dependency.
//!
//! The parameters are functions of `n`'s size, and the polynomial groups are drawn from the
//! caller's generator — the deterministic entry points seed it from `n` itself. Compact
//! means: the sieve covers the whole interval at once, the elimination is dense, and one
//! thread does all the work — in a release build a semiprime of twin primes takes about 8
//! seconds at 60 digits and 140 at 70.

use std::collections::HashMap;

use dashu_base::{BitTest, DivExact, EstimatedLog2, Gcd};
use dashu_int::UBig;
use dashu_int::fast_div::ConstDivisor;
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use num_modular::{ModularCoreOps, ModularSymbols, ModularUnaryOps, PreModInv};
use rand::{Rng, RngExt};

use crate::factor::strip_word;
use crate::primes::prime_segments;

/// The sieve array's scale: an entry counts `SCALE·log₂` of the part divided out so far.
const SCALE: f64 = 8.0;
/// How far under the large-prime threshold a position is still tried, in sieve units — the
/// rounding of the logarithms, and the primes of `a`, which get no sieve entry.
const MARGIN: i32 = 12;
/// The relations collected beyond the factor-base size before the elimination runs: that
/// many dependencies, each with probability `1/2` of a nontrivial gcd — so a batch fails
/// with probability at most `2⁻¹⁶`, and then more relations are sieved.
const EXCESS: usize = 16;
/// Polynomial groups in a row yielding no relation before the sieve is declared stalled.
const STALL_LIMIT: usize = 64;
/// The bits at which the square-root accumulator is folded into the Montgomery ring.
const FLUSH_BITS: usize = 1 << 12;
/// `ln 1.6`: the primes of `a` are drawn from `[a^(1/s)/1.6, 1.6·a^(1/s)]`.
const WINDOW: f64 = 0.47;

/// The parameters — functions of `n`'s size alone, so that a run is deterministic.
struct Params {
    /// The number of factor-base primes, `2` included.
    k: usize,
    /// The sieve interval is `−M ≤ x < M`.
    m: usize,
}

impl Params {
    fn new(n: &UBig) -> Self {
        // The classical smoothness estimate: every quantity tracks exp(√(ln n · ln ln n));
        // the coefficients were measured on twin-prime semiprimes from 30 to 60 digits.
        let ln_n = f64::from(n.log2_est()) * core::f64::consts::LN_2;
        let t = (ln_n * ln_n.ln()).sqrt();
        Params {
            k: (0.34 * t).exp().round().clamp(32.0, 1e6) as usize,
            m: (0.377 * t + 2.52).exp().round().clamp(4096.0, 16_777_216.0) as usize,
        }
    }
}

/// The factor base: `2`, then the odd primes `p` with `(n/p) = 1`, ascending.
struct FactorBase {
    primes: Vec<u64>,
    /// For each odd prime, a root of `t² ≡ n (mod p)`; unused for `2`.
    roots: Vec<u64>,
    /// `SCALE·log₂ p`.
    logs: Vec<u16>,
    /// Per odd prime, the candidates' divisibility test — `p⁻¹ (mod 2³²)` and
    /// `⌊(2³² − 1)/p⌋`: an `x` below `2³²` is a multiple of `p` exactly when `x·p⁻¹ mod 2³²`
    /// is within the bound.
    preinv: Vec<PreModInv<u32>>,
}

/// The factor base of size `k` — `Err(p)` when a candidate prime `p` divides `n`, which is a
/// factor found before the sieve starts.
fn factor_base(n: &UBig, k: usize) -> Result<FactorBase, UBig> {
    // Roughly half the odd primes qualify: a bound for `2k` of them, doubled until it is one.
    let two_k = (2 * k) as f64;
    let mut limit = (2.2 * two_k * (two_k.ln() + two_k.ln().ln()))
        .ceil()
        .max(128.0) as usize;
    loop {
        let mut fb = FactorBase {
            primes: vec![2],
            roots: vec![0],
            logs: vec![SCALE as u16],
            preinv: Vec::new(),
        };
        for seg in prime_segments(limit as u64) {
            for &p in &seg {
                if p == 2 {
                    // The factor base's explicit head.
                    continue;
                }
                let p = p as u64;
                match n.checked_jacobi(&UBig::from(p)).expect("p is odd") {
                    0 => return Err(UBig::from(p)),
                    1 => {
                        fb.primes.push(p);
                        // A root of `t² ≡ n (mod p)`: dashu-int's Tonelli–Shanks on `n mod p`.
                        let ring = ConstDivisor::new(UBig::from(p));
                        let root = ring
                            .reduce(n % p)
                            .sqrt()
                            .expect("(n/p) = 1: the root exists");
                        fb.roots
                            .push(u64::try_from(root.residue()).expect("a residue below p"));
                        fb.logs.push((SCALE * (p as f64).log2()).round() as u16);
                        fb.preinv.push(PreModInv::from(p as u32));
                    }
                    _ => {}
                }
                if fb.primes.len() == k {
                    return Ok(fb);
                }
            }
        }
        limit *= 2;
    }
}

/// A nontrivial factor of the odd composite `n` by the self-initializing quadratic sieve, the
/// polynomial groups drawn from `rng`.
///
/// `n` is odd, is not a perfect power, and has no prime factor below 100. (A prime power is
/// out of the sieve's reach by construction: `X² ≡ Y² (mod p^k)` with a unit `Y` forces
/// `X ≡ ±Y (mod p^k)`, a trivial gcd either way — the caller splits powers by their root.)
/// The search never gives up: a batch of dependencies that all yield a trivial gcd is
/// followed by more sieving.
pub(crate) fn siqs_split(n: &UBig, rng: &mut impl Rng) -> UBig {
    debug_assert!(n % 2u8 == 1 && n > &UBig::from(97u16 * 97));
    let params = Params::new(n);
    let fb = match factor_base(n, params.k) {
        Ok(fb) => fb,
        Err(divisor) => return divisor,
    };
    let k = fb.primes.len();
    let mut state = Sieve::new(n, &fb, params.m);
    let ring = MontgomeryRepr::new(n.clone());
    let mut exponents = vec![0u32; k];
    let mut target = k + EXCESS;
    let mut stalled = 0;
    loop {
        while state.relations.len() < target {
            if state.next_group(rng) == 0 {
                stalled += 1;
                assert!(
                    stalled <= STALL_LIMIT,
                    "siqs_split: the sieve stalled on {n}"
                );
            } else {
                stalled = 0;
            }
        }
        let dependency_sets = dependencies(&state.relations, k);
        for dependency in dependency_sets {
            if let Some(g) =
                dependency_gcd(&dependency, &state.relations, &fb, &ring, n, &mut exponents)
            {
                return g;
            }
        }
        // Every dependency was trivial — probability at most 2⁻¹⁶: sieve on with fresh groups.
        target += EXCESS;
    }
}

/// One relation: `(a·x + b)² ≡ a·∏ pᵉ·∏ l² (mod n)` over the factor-base primes `p` (by
/// index, with the exponent `e` — the primes of `a` included) and the large primes `l`.
struct Relation {
    /// The `(a, b, x)` of the polynomials — one, or two when large primes were paired.
    left: [(UBig, UBig, i64); 2],
    /// The live prefix of `left`.
    len: u8,
    /// Factor-base prime indices with their exponents in `a·Q̃(x)`.
    exps: Vec<(u32, u32)>,
    /// Each large prime stands for its square.
    large: Vec<u64>,
}

/// One sieve polynomial `Q̃(x) = x·(a·x + 2b) + c`, with `c = (b² − n)/a`.
struct Polynomial<'a> {
    a: &'a UBig,
    b: &'a UBig,
    /// `2b`.
    b2: UBig,
    /// `c` by magnitude and sign — negative unless `a²` outgrew `n` (a tiny `n`).
    c_abs: UBig,
    c_negative: bool,
    /// The indices, into the odd factor-base primes, of the primes of `a`.
    chosen: &'a [usize],
}

/// The unused slot of a [`Relation`]'s `left`.
const VACANT: (UBig, UBig, i64) = (UBig::ZERO, UBig::ZERO, 0);

/// The sieve's state across polynomial groups.
struct Sieve<'a> {
    n: &'a UBig,
    fb: &'a FactorBase,
    /// The sieve interval is `−M ≤ x < M`.
    m: usize,
    /// `ln` of the target `a ≈ √(2n)/M`, and the number of factor-base primes in `a`.
    ln_a: f64,
    s: usize,
    /// A residue above it, left after the factor base is divided out, discards the candidate.
    large_bound: u64,
    /// `a⁻¹ (mod p)` for the group's `a`, per odd factor-base prime — 0 where `p | a`.
    a_inv: Vec<u64>,
    /// The roots of the current polynomial per odd prime, lifted into `[2³¹, 2³²)` by a
    /// multiple of `p`: `idx ≡ root (mod p)` still, and `root − idx` never wraps.
    roots: Vec<[u32; 2]>,
    sieve: Vec<u16>,
    relations: Vec<Relation>,
    /// Large-prime relations waiting for a partner, by the large prime.
    partials: HashMap<u64, Relation>,
}

impl<'a> Sieve<'a> {
    fn new(n: &'a UBig, fb: &'a FactorBase, m: usize) -> Self {
        let ln_n = f64::from(n.log2_est()) * core::f64::consts::LN_2;
        let ln_a = 0.5 * (core::f64::consts::LN_2 + ln_n) - (m as f64).ln();
        // The least `s` with `P_max^s ≥ 3·a`: the primes of `a` get room around `a^(1/s)`.
        let p_max = fb.primes[fb.primes.len() - 1] as f64;
        let s = (2..=8)
            .find(|&s| s as f64 * p_max.ln() >= 3f64.ln() + ln_a)
            .unwrap_or(8);
        Sieve {
            n,
            fb,
            m,
            ln_a,
            s,
            large_bound: 256 * fb.primes[fb.primes.len() - 1],
            a_inv: vec![0; fb.primes.len() - 1],
            roots: vec![[0; 2]; fb.primes.len()],
            sieve: vec![0; 2 * m],
            relations: Vec::new(),
            partials: HashMap::new(),
        }
    }

    /// Sieves the `2^(s−1)` polynomials of one group — `a` drawn from `rng`, `b` running
    /// through the sign patterns — and returns the number of relations they yielded.
    fn next_group(&mut self, rng: &mut impl Rng) -> usize {
        let (fb, n) = (self.fb, self.n);
        let odd = &fb.primes[1..];
        let s = self.s.min(odd.len());
        // The primes of `a` come from a window around `a^(1/s)` — or from the whole base
        // when the window is too narrow to hold `s` of them.
        let ln_root = self.ln_a / s as f64;
        let lo = odd.partition_point(|&p| (p as f64) < (ln_root - WINDOW).exp());
        let hi = odd.partition_point(|&p| (p as f64) <= (ln_root + WINDOW).exp());
        let (lo, hi) = if hi - lo >= s {
            (lo, hi)
        } else {
            (0, odd.len())
        };
        let mut chosen: Vec<usize> = Vec::with_capacity(s);
        while chosen.len() < s {
            let j = rng.random_range(lo..hi);
            if !chosen.contains(&j) {
                chosen.push(j);
            }
        }

        // `a = q₁⋯q_s`; `V_i ≡ t_i (mod q_i)` and `V_i ≡ 0 (mod q_j)` for `j ≠ i`, so that
        // every signed sum `b = Σ ±V_i` solves `b² ≡ n (mod a)`.
        let mut a = UBig::ONE;
        for &j in &chosen {
            a *= odd[j];
        }
        let v: Vec<UBig> = chosen
            .iter()
            .map(|&j| {
                let q = odd[j];
                let a_over_q = &a / q;
                let coef = fb.roots[j + 1].mulm((&a_over_q % q).invm(&q).expect("q is prime"), &q);
                &a_over_q * coef
            })
            .collect();
        for (j, &p) in odd.iter().enumerate() {
            self.a_inv[j] = if chosen.contains(&j) {
                0
            } else {
                (&a % p).invm(&p).expect("p is prime")
            };
        }

        let mut count = 0;
        for mask in 0..1usize << (s - 1) {
            // `ε₁ = +1`; the bits of `mask` give `ε₂ … ε_s`.
            let (mut pos, mut neg) = (UBig::ZERO, UBig::ZERO);
            for (i, v_i) in v.iter().enumerate() {
                if i == 0 || mask >> (i - 1) & 1 == 0 {
                    pos += v_i;
                } else {
                    neg += v_i;
                }
            }
            let signed = if pos >= neg { &pos - &neg } else { &neg - &pos };
            let b = if pos >= neg {
                signed % &a
            } else {
                let r = &signed % &a;
                if r.is_zero() { r } else { &a - r }
            };
            debug_assert_eq!((&b * &b) % &a, n % &a);
            // `c = (b² − n)/a`, negative unless `a²` outgrew `n` (a tiny `n`); the division
            // is exact since `b² ≡ n (mod a)`.
            let (magnitude, positive) = difference(&b * &b, n);
            let c_abs = DivExact::div_exact(magnitude, a.clone(), &()).expect("b² ≡ n (mod a)");
            let c_negative = !positive;
            count += self.sieve_polynomial(&Polynomial {
                a: &a,
                b: &b,
                b2: &b << 1usize,
                c_abs,
                c_negative,
                chosen: &chosen,
            });
        }
        count
    }

    /// Sieves one polynomial and harvests its relations.
    fn sieve_polynomial(&mut self, poly: &Polynomial) -> usize {
        let (fb, m, b) = (self.fb, self.m, poly.b);
        // The roots in index space: `idx ≡ r (mod p)` ⟺ `p | Q̃(x)`.
        for j in 1..fb.primes.len() {
            let p = fb.primes[j];
            let a_inv = self.a_inv[j - 1];
            self.roots[j] = if a_inv == 0 {
                [u32::MAX; 2]
            } else {
                let b_mod = b % p;
                let t = fb.roots[j];
                let shift = (m as u64) % p;
                // The largest multiple of `p` that keeps every lifted root below `u32::MAX`,
                // the sentinel.
                let lift = p * ((u32::MAX as u64 - p) / p);
                [t.subm(b_mod, &p), t.addm(b_mod, &p).negm(&p)]
                    .map(|r| ((a_inv.mulm(r, &p) + shift) % p + lift) as u32)
            };
        }
        self.sieve.fill(0);
        // `2`: `a` is odd, so `a·x + b` is odd for one parity of `x`, and `Q(x)` is divisible
        // by 8, 4 or 2 there according as `n ≡ 1, 5, or 3, 7 (mod 8)` — an odd square is
        // 1 (mod 8).
        let two_log = SCALE as u16
            * match self.n % 8u8 {
                1 => 3,
                5 => 2,
                _ => 1,
            };
        let parity = (usize::from(!b.bit(0)) + m) % 2;
        for slot in self.sieve[parity..].iter_mut().step_by(2) {
            *slot += two_log;
        }
        for j in 1..fb.primes.len() {
            let [r1, r2] = self.roots[j];
            if r1 == u32::MAX {
                continue;
            }
            let (p, log) = (fb.primes[j] as usize, fb.logs[j]);
            for r in [r1, r2] {
                for slot in self.sieve[r as usize % p..].iter_mut().step_by(p) {
                    *slot += log;
                }
            }
        }
        // A position is a candidate when its divided-out part is within the large-prime bound
        // of `|Q̃|`'s maximum `a·M² + 2b·M + |c|` over the interval.
        let max_q = &poly.b2 * m as u64 + &(poly.a * m as u64) * m as u64 + &poly.c_abs;
        let threshold = (SCALE * (f64::from(max_q.log2_est()) - (self.large_bound as f64).log2()))
            .round() as i32
            - MARGIN;
        let mut count = 0;
        for idx in 0..2 * m {
            if i32::from(self.sieve[idx]) < threshold {
                continue;
            }
            count += usize::from(self.candidate(idx, poly));
        }
        count
    }

    /// Divides one sieve position out exactly, recording a relation or a large-prime half;
    /// whether a relation was recorded.
    fn candidate(&mut self, idx: usize, poly: &Polynomial) -> bool {
        let fb = self.fb;
        let x = idx as i64 - self.m as i64;
        // `|Q̃(x)|` for `Q̃(x) = x·(a·x + 2b) + c`: the quadratic part `x·(a·x + 2b)` and `c`
        // add up when they share a sign, and subtract otherwise.
        let x_abs = x.unsigned_abs();
        let c_positive = !poly.c_negative;
        let (quadratic, same_sign) = if x >= 0 {
            ((&(poly.a * x_abs) + &poly.b2) * x_abs, c_positive)
        } else {
            // `x·(a·x + 2b) = |x|·(a·|x| − 2b)`, whose sign is that of `a·|x| − 2b`.
            let (part, positive) = difference(poly.a * x_abs, &poly.b2);
            (part * x_abs, positive == c_positive)
        };
        let magnitude = if same_sign {
            quadratic + &poly.c_abs
        } else {
            difference(quadratic, &poly.c_abs).0
        };
        let mut rest = magnitude.clone();
        let mut exps: Vec<(u32, u32)> = Vec::new();
        if let Some(v) = rest.trailing_zeros() {
            rest >>= v;
            if v > 0 {
                exps.push((0, v as u32));
            }
        }
        // Only a prime whose root `x` hits can divide `Q̃` — one multiplication each to tell.
        let idx32 = idx as u32;
        for j in 1..fb.primes.len() {
            let [r1, r2] = self.roots[j];
            if r1 == u32::MAX {
                continue;
            }
            let p = fb.primes[j];
            let preinv = &fb.preinv[j - 1];
            // Lemire's test: `root − idx` is a multiple of `p` exactly when the division by
            // `p` is exact.
            let divides = |root: u32| {
                DivExact::div_exact(root.wrapping_sub(idx32), p as u32, preinv).is_some()
            };
            if divides(r1) || divides(r2) {
                let e = strip_word(&mut rest, p);
                debug_assert!(e > 0, "a root of Q̃ must divide it");
                exps.push((j as u32, e));
            }
        }
        // `q | a` divides `Q(x)` by construction (`b² ≡ n (mod q)`), so `a`'s `q` is in every
        // relation — and `Q̃(x)` may carry one more.
        for &j in poly.chosen {
            exps.push((j as u32 + 1, strip_word(&mut rest, fb.primes[j + 1]) + 1));
        }
        #[cfg(debug_assertions)]
        {
            // `∏ pᵉ·rest = a·|Q̃(x)| = |Q(x)|`: the primes of `a` are among the `pᵉ`.
            let mut product = UBig::ONE;
            for &(j, e) in &exps {
                product *= UBig::from(fb.primes[j as usize]).pow(e as usize);
            }
            debug_assert_eq!(
                &(product * &rest),
                &(poly.a * &magnitude),
                "the relation does not multiply back"
            );
        }
        let (a, b) = (poly.a, poly.b);
        if rest.is_one() {
            self.relations.push(Relation {
                left: [(UBig::clone(a), UBig::clone(b), x), VACANT],
                len: 1,
                exps,
                large: Vec::new(),
            });
            return true;
        }
        let Ok(large) = u64::try_from(&rest) else {
            return false;
        };
        if large > self.large_bound {
            return false;
        }
        let second = (UBig::clone(a), UBig::clone(b), x);
        match self.partials.remove(&large) {
            None => {
                self.partials.insert(
                    large,
                    Relation {
                        left: [second, VACANT],
                        len: 1,
                        exps,
                        large: vec![large],
                    },
                );
                false
            }
            Some(mut pair) => {
                pair.left[1] = second;
                pair.len = 2;
                pair.exps.extend(exps);
                self.relations.push(pair);
                true
            }
        }
    }
}

/// The dependencies among the relations: sets whose exponent vectors sum to an even number on
/// every factor-base prime. The rows carry an identity block, and the zero rows of forward
/// Gaussian elimination over 𝔽₂ read out their relation sets from it.
fn dependencies(relations: &[Relation], k: usize) -> Vec<Vec<usize>> {
    let base_words = k.div_ceil(64);
    let total_words = base_words + relations.len().div_ceil(64);
    let mut rows: Vec<Vec<u64>> = relations
        .iter()
        .enumerate()
        .map(|(i, rel)| {
            let mut row = vec![0u64; total_words];
            for &(j, e) in &rel.exps {
                if e % 2 == 1 {
                    row[j as usize / 64] ^= 1 << (j % 64);
                }
            }
            row[base_words + i / 64] = 1 << (i % 64);
            row
        })
        .collect();
    // One pivot per column, each XOR starting at the pivot's word.
    let mut rank = 0;
    for col in 0..k {
        let (w, bit) = (col / 64, 1u64 << (col % 64));
        let Some(pivot) = (rank..rows.len()).find(|&r| rows[r][w] & bit != 0) else {
            continue;
        };
        rows.swap(rank, pivot);
        let (done, pending) = rows.split_at_mut(rank + 1);
        let pivot_row = &done[rank];
        for row in pending {
            if row[w] & bit != 0 {
                for (r, p) in row[w..].iter_mut().zip(&pivot_row[w..]) {
                    *r ^= *p;
                }
            }
        }
        rank += 1;
    }
    rows[rank..]
        .iter()
        .map(|row| {
            row[base_words..]
                .iter()
                .enumerate()
                .flat_map(|(w, &word)| {
                    (0..64usize).filter_map(move |i| ((word >> i) & 1 == 1).then_some(w * 64 + i))
                })
                .collect()
        })
        .collect()
}

/// `gcd(X − Y, n)` for one dependency — `X = ∏(a·x + b)` over its polynomials, `Y²` the
/// product of their prime powers — or `None` when the gcd is trivial. `exponents` is scratch.
fn dependency_gcd(
    dependency: &[usize],
    relations: &[Relation],
    fb: &FactorBase,
    ring: &MontgomeryRepr,
    n: &UBig,
    exponents: &mut [u32],
) -> Option<UBig> {
    exponents.fill(0);
    let one = ring.reduce(1u8);
    let (mut x, mut y, mut acc) = (one.clone(), one, UBig::ONE);
    for &i in dependency {
        let rel = &relations[i];
        for (a, b, xx) in &rel.left[..rel.len as usize] {
            let v = a * xx.unsigned_abs();
            let v = if *xx >= 0 { v + b } else { difference(v, b).0 };
            x = &x * &ring.reduce(v);
        }
        for &(j, e) in &rel.exps {
            exponents[j as usize] += e;
        }
        for &large in &rel.large {
            acc *= large;
            flush(ring, &mut y, &mut acc);
        }
    }
    for (j, &e) in exponents.iter().enumerate() {
        debug_assert_eq!(e % 2, 0, "a dependency leaves an odd exponent");
        for _ in 0..e / 2 {
            acc *= fb.primes[j];
            flush(ring, &mut y, &mut acc);
        }
    }
    y = &y * &ring.reduce(acc);
    let (x, y) = (x.residue(), y.residue());
    let g = Gcd::gcd(&difference(x, &y).0, n);
    (g > UBig::ONE && g < *n).then_some(g)
}

/// Folds the square-root accumulator into `y` once it has grown past `FLUSH_BITS`.
fn flush<'a>(ring: &'a MontgomeryRepr, y: &mut Montgomery<'a>, acc: &mut UBig) {
    if acc.bit_len() > FLUSH_BITS {
        let chunk = std::mem::replace(acc, UBig::ONE);
        *y = &*y * &ring.reduce(chunk);
    }
}

/// `x − y` as its magnitude and sign.
fn difference(x: UBig, y: &UBig) -> (UBig, bool) {
    if x >= *y {
        (x - y, true)
    } else {
        (y - &x, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primality::tests::{prime_near, prime_near_big};
    use rand::SeedableRng;
    use rand::rngs::Xoshiro256PlusPlus;

    /// A split is proper: `1 < d < n` and `d | n` — from each of a few seeds.
    fn check(n: &UBig) {
        for seed in [0u64, 1, 0xDEAD_BEEF, u64::MAX] {
            let d = siqs_split(n, &mut Xoshiro256PlusPlus::seed_from_u64(seed));
            assert!(
                d > UBig::ONE && d < *n && (n % &d).is_zero(),
                "n = {n}, d = {d}, seed = {seed}"
            );
        }
    }

    /// The next prime after the prime `p`.
    fn next_prime(p: &UBig) -> UBig {
        prime_near(u64::try_from(p).expect("a small prime") + 2)
    }

    #[test]
    fn small_composites() {
        check(&(UBig::from(101u32) * UBig::from(103u32)));
        check(&(UBig::from(1009u32) * UBig::from(1013u32)));
        check(&(UBig::from(97u32) * UBig::from(101u32) * UBig::from(103u32)));
    }

    /// The product of twin primes — the semiprime shape rho fears — at sizes on both sides
    /// of the crossover.
    #[test]
    fn balanced_semiprimes() {
        for v in [10u64.pow(9), 10u64.pow(12), 10u64.pow(15), 10u64.pow(18)] {
            let p = prime_near(v);
            check(&(&p * &next_prime(&p)));
        }
    }

    /// A small prime times a large one: found by the factor base when the small prime lies
    /// within its reach, by the sieve otherwise.
    #[test]
    fn unbalanced() {
        let big = UBig::from(10u8).pow(30) + 57u8; // prime
        check(&(UBig::from(1009u32) * &big));
        check(&(prime_near(1_000_003u64) * &big));
    }

    /// The same seed walks the same polynomials: the split is a function of `(n, seed)`.
    #[test]
    fn is_deterministic() {
        let n = prime_near(10u64.pow(10)) * prime_near(10u64.pow(10) + 1_000);
        let split = |seed| siqs_split(&n, &mut Xoshiro256PlusPlus::seed_from_u64(seed));
        assert_eq!(split(7), split(7));
    }

    /// The timing probe behind the parameters and the crossover of `factor`: for each digit
    /// count, the product of twin primes near `10^(digits/2)`.
    #[test]
    #[ignore = "a timing probe, not a test: run it with --ignored --nocapture"]
    fn timings() {
        use std::time::Instant;
        for digits in [15, 18, 21, 24, 27, 30, 33, 40, 50, 60] {
            let half = UBig::from(10u8).pow(digits / 2);
            let p = prime_near_big(&half);
            let n = &p * &prime_near_big(&(&p + UBig::from(2u8)));
            let params = Params::new(&n);
            let start = Instant::now();
            let d = siqs_split(&n, &mut Xoshiro256PlusPlus::seed_from_u64(0));
            let siqs = start.elapsed();
            let start = Instant::now();
            let (by_rho, rho) = if digits <= 33 {
                (Some(crate::factor::rho_split(&n)), start.elapsed())
            } else {
                (None, start.elapsed())
            };
            println!(
                "{digits:2} digits: siqs {siqs:>10.3?} (k={}, M={})   rho {:>11}",
                params.k,
                params.m,
                by_rho
                    .is_some()
                    .then_some(format!("{rho:.3?}"))
                    .unwrap_or_default()
            );
            assert!(d > UBig::ONE && d < n && (&n % &d).is_zero());
            if let Some(g) = by_rho {
                assert!(g > UBig::ONE && g < n && (&n % &g).is_zero());
            }
        }
    }
}
