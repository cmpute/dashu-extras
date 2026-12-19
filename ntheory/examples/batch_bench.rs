//! The batch shapes of the release, timed: the segmented sieve to 2²⁵, and the batch trial
//! division of an ECPP-shaped descent — a primorial below 2²⁵ reduced against batches of
//! curve orders — direct `%` against the product-tree pipeline and the pieces variant.
//!
//! Run: cargo run --release -p dashu-ntheory --example batch_bench

use std::hint::black_box;
use std::time::{Duration, Instant};

use dashu_base::{BitTest, Gcd};
use dashu_int::UBig;
use dashu_ntheory::{
    primes_up_to, primorial, primorial_segments, product_tree, remainder_tree,
    remainder_tree_pieces,
};

fn main() {
    sieve();
    println!();
    batch(300, 4000);
    println!();
    batch(300, 3000);
}

/// The sieve to 2²⁵: the issue's own size — 2 063 689 primes, 2¹⁹-number segments.
fn sieve() {
    let limit = 1u64 << 25;
    let (count, time) = measure(|| primes_up_to(limit).len());
    println!(
        "sieve to 2^25: {} — {count} primes (π(2^25) = 2 063 689)",
        fmt_ms(time)
    );
}

/// One batch shape: `orders.len()` curve orders of `bits` bits against the primorial below
/// 2²⁵ (about 48 Mbit) — direct `%`, then the pipeline (product tree, one primorial
/// reduction, remainder tree, the per-order gcd), then the primorial in pieces.
fn batch(orders: usize, bits: usize) {
    let mut seed = 0x5EEDu64;
    let mut next = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let orders: Vec<UBig> = (0..orders)
        .map(|_| {
            let limbs: Vec<_> = (0..bits / 64).map(|_| next()).collect();
            UBig::from_words(&limbs) | UBig::ONE
        })
        .collect();
    let x = primorial(1 << 25);

    println!(
        "batch: {} orders of {bits} bits (x = the primorial below 2^25, {} Mbit)",
        orders.len(),
        x.bit_len() / 1_000_000
    );
    let (direct, time) = measure(|| {
        let v: Vec<UBig> = orders.iter().map(|n| &x % n).collect();
        black_box(v)
    });
    println!("  direct % of every order:        {:>9}", fmt_ms(time));

    let (tree, time) = measure(|| product_tree(orders.clone()));
    println!("  product_tree:                   {:>9}", fmt_ms(time));

    let (residues, time) = measure(|| remainder_tree(&x, &tree));
    println!("  remainder_tree (one reduction): {:>9}", fmt_ms(time));
    assert_eq!(residues, direct);

    let (gcds, time) = measure(|| {
        let v: Vec<UBig> = residues
            .iter()
            .zip(&orders)
            .map(|(r, n)| Gcd::gcd(r, n))
            .collect();
        black_box(v)
    });
    println!("  gcd of every (residue, order):  {:>9}", fmt_ms(time));
    assert!(gcds.len() == orders.len());

    // The primorial in eight pieces — its segment pieces grouped into eight factors — each
    // descending the tree on its own. No piece meets the whole, so no one division is as
    // large as the root reduction: the shape a consumer splits across threads (this run
    // stays single-threaded, like the crate).
    let segments: Vec<UBig> = primorial_segments(1 << 25).collect();
    let pieces: Vec<UBig> = segments
        .chunks(segments.len().div_ceil(8))
        .map(|chunk| chunk.iter().product())
        .collect();
    let (piece_residues, time) = measure(|| remainder_tree_pieces(&pieces, &tree));
    println!(
        "  remainder_tree_pieces ({}): {:>9}",
        pieces.len(),
        fmt_ms(time)
    );
    for (r, d) in piece_residues.iter().zip(&residues) {
        assert_eq!(r, d);
    }
}

/// The median-free wall clock: one cold run, the shape the descent actually pays.
fn measure<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let start = Instant::now();
    let value = f();
    (value, start.elapsed())
}

/// `Duration` as the bench table's unit — milliseconds with a fraction.
fn fmt_ms(d: Duration) -> String {
    format!("{:.1} ms", d.as_secs_f64() * 1e3)
}
