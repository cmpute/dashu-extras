//! BPSW benchmark harness: times `is_probable_prime` against the shared corpus at
//! /tmp/bpsw-bench/values.txt, with per-phase breakdown (ring setup / square check /
//! Jacobi D-search / Miller–Rabin base 2 / Lucas ladder), Montgomery per-op cost, and
//! allocation counting through a counting global allocator.
//!
//! Run: cargo run --release -p dashu-ntheory --example bpsw_bench

use std::env;
use std::fs;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use dashu_base::{BitTest, Gcd, SquareRootRem};
use dashu_int::{
    UBig,
    monty::MontgomeryRepr,
};
use dashu_ntheory::is_probable_prime;
use num_modular::ModularSymbols;

// ---------------------------------------------------------------------------
// Counting allocator
// ---------------------------------------------------------------------------

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

struct CountingAlloc;

static COUNT: (AtomicUsize, AtomicUsize) = (AtomicUsize::new(0), AtomicUsize::new(0)); // (allocs, bytes)

unsafe impl std::alloc::GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 { unsafe {
        COUNT.0.fetch_add(1, Ordering::Relaxed);
        COUNT.1.fetch_add(layout.size(), Ordering::Relaxed);
        std::alloc::System.alloc(layout)
    }}
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) { unsafe {
        std::alloc::System.dealloc(ptr, layout)
    }}
}

fn alloc_delta<F: FnOnce() -> T, T>(f: F) -> (T, usize, usize) {
    let (n0, b0) = (COUNT.0.load(Ordering::Relaxed), COUNT.1.load(Ordering::Relaxed));
    let out = f();
    let (n, b) = (COUNT.0.load(Ordering::Relaxed), COUNT.1.load(Ordering::Relaxed));
    (out, n - n0, b - b0)
}

// ---------------------------------------------------------------------------
// Reimplementation of the crate's BPSW parts over the public API, with phase
// timings. Mirrors src/lucas.rs verbatim: the ladder is dashu-int's
// MontgomeryRepr::lucas_uv, the strong condition only doubles V past index d.
// ---------------------------------------------------------------------------

/// Mirrors `method_a_parameters` (src/lucas.rs).
fn method_a_parameters(n: &UBig) -> Option<(i64, i64)> {
    const D_SEARCH_LIMIT: u64 = 10_000_000;
    let minus_one_over_n: i8 = if n.bit(1) { -1 } else { 1 };
    let (mut d_abs, mut negative) = (5u64, false);
    loop {
        let jacobi = UBig::from(d_abs).checked_jacobi(n).expect("n is odd");
        let signed = if negative { minus_one_over_n * jacobi } else { jacobi };
        if signed == -1 {
            let d = if negative { -(d_abs as i64) } else { d_abs as i64 };
            return Some((d, (1 - d) / 4));
        }
        if signed == 0 && Gcd::gcd(&UBig::from(d_abs), n) < *n {
            return None;
        }
        if d_abs > D_SEARCH_LIMIT {
            return None;
        }
        d_abs += 2;
        negative = !negative;
    }
}

/// The strong Lucas–Selfridge half of BPSW, with per-phase timings and public-op count
/// (the ladder itself is inside dashu-int; only the s doublings of V go through the
/// public API). Returns (verdict, sqrt_check, jacobi_search, ladder, public_ops).
#[allow(clippy::type_complexity)]
fn lucas_parts(ring: &MontgomeryRepr, n: &UBig) -> (bool, Duration, Duration, Duration, usize) {
    let t0 = Instant::now();
    let _is_square = !n.sqrt_rem().1.is_zero();
    let t_sqrt = t0.elapsed();

    let t0 = Instant::now();
    let Some((_d, q)) = method_a_parameters(n) else {
        return (false, t_sqrt, t0.elapsed(), Duration::ZERO, 0);
    };
    let t_jacobi = t0.elapsed();

    let t0 = Instant::now();
    let n_plus_1 = n + UBig::from(1u8);
    let s = n_plus_1.trailing_zeros().expect("n is odd");
    let d_odd = &n_plus_1 >> s;
    let (u, mut v, mut qk) = ring.lucas_uv(1, q as i32, &d_odd);
    if u.is_zero() {
        return (true, t_sqrt, t_jacobi, t0.elapsed(), 0);
    }
    let mut ops = 0;
    for _ in 0..s {
        if v.is_zero() {
            return (true, t_sqrt, t_jacobi, t0.elapsed(), ops);
        }
        let qk_squared = qk.sqr();
        v = v.sqr() - qk.dbl();
        qk = qk_squared;
        ops += 3;
    }
    (false, t_sqrt, t_jacobi, t0.elapsed(), ops)
}

/// One strong Miller–Rabin round to base 2 (mirrors src/miller_rabin.rs).
fn mr_base2(ring: &MontgomeryRepr, n: &UBig) -> bool {
    let n_minus_1 = n - UBig::from(1u8);
    let s = n_minus_1.trailing_zeros().expect("n odd");
    let d = &n_minus_1 >> s;
    let one = ring.reduce(1u8);
    let minus_one = -one.clone();
    let mut x = ring.reduce(2u8).pow(&d);
    if x == one || x == minus_one {
        return true;
    }
    for _ in 1..s {
        x = x.sqr();
        if x == minus_one {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Timing helpers
// ---------------------------------------------------------------------------

fn bench<F: Fn() -> T, T>(f: F) -> Duration {
    f(); // warmup
    let mut reps = 0usize;
    let start = Instant::now();
    let mut samples: Vec<Duration> = Vec::new();
    while reps < 300 {
        let t0 = Instant::now();
        black_box(f());
        samples.push(t0.elapsed());
        reps += 1;
        if start.elapsed() > Duration::from_millis(80) {
            break;
        }
    }
    samples.sort_unstable();
    samples[reps / 2]
}

fn fmt_ns(d: Duration) -> String {
    let ns = d.as_nanos();
    if ns >= 100_000_000 {
        format!("{:.2}s", ns as f64 / 1e9)
    } else if ns >= 100_000 {
        format!("{:.1}ms", ns as f64 / 1e6)
    } else if ns >= 1_000 {
        format!("{:.1}µs", ns as f64 / 1e3)
    } else {
        format!("{}ns", ns)
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn main() {
    // --loop <bits>: hammer is_probable_prime on the first prime of that size (perf mode).
    if let Some(pos) = env::args().position(|a| a == "--loop") {
        let bits: usize = env::args().nth(pos + 1).unwrap().parse().unwrap();
        let path = "/tmp/bpsw-bench/values.txt";
        let text = fs::read_to_string(path).unwrap();
        let p0 = text
            .lines()
            .map(|l| UBig::from_str_radix(l.trim(), 10).unwrap())
            .find(|n| n.bit_len() == bits)
            .unwrap_or_else(|| panic!("no {}-bit value in corpus", bits));
        assert!(is_probable_prime(&p0));
        let secs: u64 = env::args().nth(pos + 2).and_then(|s| s.parse().ok()).unwrap_or(6);
        let deadline = Instant::now() + Duration::from_secs(secs);
        let mut k = 0u64;
        while Instant::now() < deadline {
            black_box(is_probable_prime(black_box(&p0)));
            k += 1;
        }
        println!("looped {k} calls at {bits} bits");
        return;
    }

    let path = env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/bpsw-bench/values.txt".into());
    let text = fs::read_to_string(&path).expect("read values file");
    let mut by_size: Vec<(usize, Vec<UBig>, Vec<UBig>)> = Vec::new(); // (bits, primes, semis)
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let n = UBig::from_str_radix(line.trim(), 10).unwrap();
        let bits = n.bit_len();
        let entry = by_size.iter_mut().find(|(b, _, _)| *b == bits);
        match entry {
            Some((_, primes, semis)) => {
                if is_probable_prime(&n) {
                    primes.push(n)
                } else {
                    semis.push(n)
                }
            }
            None => {
                let (p, s) = if is_probable_prime(&n) {
                    (vec![n], vec![])
                } else {
                    (vec![], vec![n])
                };
                by_size.push((bits, p, s));
            }
        }
    }
    by_size.sort_by_key(|(b, _, _)| *b);

    println!(
        "{:>6} {:>10} {:>10} {:>9} {:>9} {:>10} {:>9} {:>8} {:>10} {:>10} {:>8}",
        "bits", "full", "mr2", "sqrt", "jacobi", "ladder", "setup", "mrops", "ops", "allocs", "allocMB"
    );
    for (bits, primes, _semis) in &by_size {
        let Some(p0) = primes.first() else { continue };

        // full is_probable_prime on primes: median over the values of the size
        let mut samples: Vec<Duration> = primes
            .iter()
            .map(|n| bench(|| is_probable_prime(black_box(n))))
            .collect();
        samples.sort_unstable();
        let full = samples[samples.len() / 2];

        let ring = MontgomeryRepr::new(p0.clone());
        let setup = bench(|| MontgomeryRepr::new(black_box(p0).clone()));
        let mr2 = bench(|| mr_base2(&ring, black_box(p0)));
        let (_ok, t_sqrt, t_jacobi, t_ladder, ladder_ops) = lucas_parts(&ring, black_box(p0));

        // MR op count: squarings ≈ bits − 1, windowed muls ≈ bits/(w+1), plus s in the strong loop.
        let n_minus_1 = p0 - UBig::from(1u8);
        let s = n_minus_1.trailing_zeros().unwrap();
        let mrops = (p0.bit_len() - 1) + p0.bit_len() / 5 + s as usize;

        let (_, allocs, alloc_bytes) = alloc_delta(|| is_probable_prime(black_box(p0)));

        println!(
            "{:>6} {:>10} {:>10} {:>9} {:>9} {:>10} {:>9} {:>8} {:>10} {:>10} {:>8}",
            bits,
            fmt_ns(full),
            fmt_ns(mr2),
            fmt_ns(t_sqrt),
            fmt_ns(t_jacobi),
            fmt_ns(t_ladder),
            fmt_ns(setup),
            mrops,
            mrops + ladder_ops,
            allocs,
            format!("{:.2}", alloc_bytes as f64 / 1e6),
        );
    }

    // Per-op Montgomery microbench at representative sizes.
    println!("\nper-op Montgomery costs (ring sized as prime of that bit size):");
    println!("{:>6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}", "bits", "sqr_ns", "mul_ns", "sqr_allocs", "mul_allocs", "big_sqr", "big_mul", "bsqr_alloc");
    for bits in [65usize, 128, 256, 512, 1024, 2048, 4096] {
        let Some(p0) = by_size
            .iter()
            .find(|(b, _p, _)| *b == bits)
            .and_then(|(_, p, _)| p.first())
        else {
            continue;
        };
        let ring = MontgomeryRepr::new(p0.clone());
        let x = ring.reduce(0xdeadbeefu64);
        let y = ring.reduce(0x12345678u64);
        let sq = bench(|| x.sqr());
        let sq_allocs = alloc_delta(|| x.sqr()).1;
        let mul_time = bench(|| {
            let mut a = x.clone();
            for _ in 0..1000 {
                a = &a * &y;
            }
            black_box(a)
        });
        let (_, muls, _) = alloc_delta(|| {
            let mut a = x.clone();
            for _ in 0..1000 {
                a = &a * &y;
            }
            black_box(a)
        });
        // Plain big-integer kernels at the same size (no Montgomery wrap): sqr and mul.
        let a = p0 - UBig::from(1u8);
        let b = (&a << 1) | UBig::from(1u8);
        let big_sqr = bench(|| black_box(&a) * black_box(&a));
        let big_mul = bench(|| black_box(&a) * black_box(&b));
        let big_sqr_allocs = alloc_delta(|| black_box(&a) * black_box(&a)).1;
        println!(
            "{:>6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
            bits,
            fmt_ns(sq),
            fmt_ns(mul_time / 1000),
            sq_allocs,
            muls / 1000,
            fmt_ns(big_sqr),
            fmt_ns(big_mul),
            big_sqr_allocs,
        );
    }
}
