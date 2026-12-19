//! Batch-inversion benchmark: the element-by-element inverses (Barrett and Montgomery
//! rings, both through the public API) against `invert_batch`'s dispatched batch, at the
//! bit sizes and batch sizes of the upstream measurement. A batch of units only — the
//! recovery path is exercised by the tests, not timed here.
//!
//! Run: cargo run --release -p dashu-ntheory --example invert_batch_bench

use std::hint::black_box;
use std::time::{Duration, Instant};

use dashu_base::Gcd;
use dashu_int::{UBig, Word, fast_div::ConstDivisor, monty::MontgomeryRepr};
use dashu_ntheory::{Inversion, invert_batch};
use rand::{RngExt, SeedableRng, rngs::Xoshiro256PlusPlus};

/// Bit sizes and batch sizes of the measurement.
const BITS: &[usize] = &[128, 1024, 4096];
/// Batch sizes of the measurement.
const BATCH: &[usize] = &[2, 8, 32, 256];
/// The pool of random units each modulus draws its batches from.
const UNITS: usize = 256;
const SEED: u64 = 0x5EED_FA11;

/// Median per-call time over up to 300 samples or 120 ms, whichever comes first (the
/// warmup call is on top of that).
fn bench<F: Fn() -> T, T>(f: F) -> Duration {
    f(); // warmup
    let mut samples: Vec<Duration> = Vec::new();
    let deadline = Instant::now() + Duration::from_millis(120);
    while Instant::now() < deadline {
        let t0 = Instant::now();
        black_box(f());
        samples.push(t0.elapsed());
        if samples.len() >= 300 {
            break;
        }
    }
    samples.sort_unstable();
    samples[samples.len() / 2]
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

/// A random odd modulus of exactly `bits` bits.
fn random_odd(bits: usize, rng: &mut Xoshiro256PlusPlus) -> UBig {
    let words: Vec<Word> = (0..bits.div_ceil(Word::BITS as usize))
        .map(|_| rng.random())
        .collect();
    let m = UBig::from_words(&words);
    m | (UBig::ONE << (bits - 1)) | UBig::ONE
}

/// `UNITS` random units modulo `m`, rejecting on the rare shared factor.
fn random_units(m: &UBig, bits: usize, rng: &mut Xoshiro256PlusPlus) -> Vec<UBig> {
    let mut units = Vec::with_capacity(UNITS);
    while units.len() < UNITS {
        let words: Vec<Word> = (0..bits.div_ceil(Word::BITS as usize))
            .map(|_| rng.random())
            .collect();
        let a = UBig::from_words(&words) % m;
        if Gcd::gcd(&a, m).is_one() {
            units.push(a);
        }
    }
    units
}

fn main() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    println!(
        "{:>6} {:>6} {:>12} {:>12} {:>12} {:>8}",
        "bits", "k", "each/barrett", "each/monty", "batch", "speedup"
    );
    for &bits in BITS {
        let m = random_odd(bits, &mut rng);
        let barrett = ConstDivisor::new(m.clone());
        let monty = MontgomeryRepr::new_with_spectra(m.clone());
        let units = random_units(&m, bits, &mut rng);
        for &k in BATCH {
            let xs = &units[..k];
            let bxs: Vec<_> = units[..k]
                .iter()
                .map(|x| barrett.reduce(x.clone()))
                .collect();
            let mxs: Vec<_> = units[..k].iter().map(|x| monty.reduce(x.clone())).collect();

            let each_barrett = bench(|| {
                for x in &bxs {
                    black_box(x.clone().inv().unwrap());
                }
            });
            let each_monty = bench(|| {
                for x in &mxs {
                    black_box(x.clone().inv().unwrap());
                }
            });
            let batch = bench(|| {
                let r = invert_batch(xs, &m);
                debug_assert!(
                    r.iter().all(|r| matches!(r, Inversion::Inverse(_))),
                    "the units' batch answers must all be inverses"
                );
                r
            });

            // the cheaper of the two element-by-element backends, against the batch
            let best_each = each_barrett.min(each_monty);
            let speedup = best_each.as_nanos() as f64 / batch.as_nanos() as f64;
            println!(
                "{bits:>6} {k:>6} {:>12} {:>12} {:>12} {:>7.1}×",
                fmt_ns(each_barrett),
                fmt_ns(each_monty),
                fmt_ns(batch),
                speedup,
            );
        }
    }
}
