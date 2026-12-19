//! Root-finding benchmark: the exact engine (`FpPoly::roots`) against the two
//! splits-completely entries, `roots_split` and `root_split`, on products of linear factors
//! over a 1024-bit prime in each unit class mod 9 — the cubic's table runs on `p mod 3`, and
//! the class mod 9 pins the 3-adic valuation the cube root runs through — at the degrees
//! where the routes differ: 2, 3 and 4 by radicals, 5 and 13 by random splitting. Both
//! backends. Every input splits, so the fast route is the one answering, never the fallback.
//!
//! Run: cargo run --release -p dashu-poly --example roots_split_bench

use std::hint::black_box;
use std::time::{Duration, Instant};

use dashu_int::UBig;
use dashu_int::fast_div::ConstDivisor;
use dashu_int::monty::MontgomeryRepr;
use dashu_poly::FpCoefficient;
use dashu_poly::fp::{FpBarrettRing, FpMontyRing, FpPoly, FpRing};

/// One 1024-bit prime in each unit class mod 9.
const PRIMES_MOD_9: [(u64, &str); 6] = [
    (
        1,
        "158726930602740760736168764962782183832009879753901923509586014617238657211952307184197433276037155005007691051468269673099266804150125197063062063865036523621436615497943706706795463659037462475223597458554466604471314596214495467282853702857915780252322396665584367504541622336300004242168440256624988616009",
    ),
    (
        2,
        "114642753190160300004372601596339795975444919298852765018360207184808245224393891748752580832273741728785696441047658655254164428963803273066096351195075841257069543969003198800491616970485222866963849639094429690312070583574091203681716209502328918475612260545593998127799476838521752426216535596511882982293",
    ),
    (
        4,
        "164840314422271897879727651923369238034983045084728286026948870455562310121385832882297572535353615184719242054588590264664760558502111342180885017757140110354098642612768125575575934280299733366619914929406373081647429770575669757326105432313642700235294445951383695169209076318706270025536342793449861773371",
    ),
    (
        5,
        "114498598877676662735539290500969626371545900246987613075948539731506792291695400718675654520788996780960207263194376465781183474741588338822649301182510890655048390035595270342657313218826418645040463544790246864386918150187735154886285262198902906508855640920567627736434352229448112415851599738199846321771",
    ),
    (
        7,
        "148239298555383373229004026472814038051757700914569990451977525107484678071591099545510635630376678600650801140957097877498012644398632409622080058472469276648788146630508699773745163474915833420089952647253721713283012233601007220529281176938266202516398340682449853165711122887055131163527522733563185480427",
    ),
    (
        8,
        "97550633734091385414883691896181732092499421897375388105651892787249517009122456673141920755118320619546387379358559325468264563200356176243337340287015240230329064815876151527850140641342378876655816246670782374216166925671212957867582815896142630320444826201541056602849834132035389582098391051779700637307",
    ),
];
/// The degrees measured: the radical ones, then the smallest random-split one and a
/// many-root one.
const DEGREES: &[usize] = &[2, 3, 4, 5, 13];
const SEED: u64 = 0x5EED_5F17;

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

fn fmt_time(d: Duration) -> String {
    let ns = d.as_nanos();
    if ns >= 1_000_000_000 {
        format!("{:.2}s", ns as f64 / 1e9)
    } else if ns >= 1_000_000 {
        format!("{:.1}ms", ns as f64 / 1e6)
    } else if ns >= 1_000 {
        format!("{:.1}µs", ns as f64 / 1e3)
    } else {
        format!("{ns}ns")
    }
}

/// The crate's pinned word stream (no `rand` in a feature-less example).
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// v₃(n).
fn valuation_three(mut n: UBig) -> usize {
    let mut v = 0;
    while (&n % &UBig::from(3u8)).is_zero() {
        n /= &UBig::from(3u8);
        v += 1;
    }
    v
}

/// `∏(x − rᵢ)` over the certified ring — the shape the contract is written for.
fn product<C: FpCoefficient>(fp: &FpRing<C>, roots: &[UBig]) -> FpPoly<C> {
    let p = fp.modulus();
    let mut f = fp.one();
    for r in roots {
        f = f.mul(&fp.poly(vec![fp.elem(&p - r), fp.elem(UBig::ONE)]));
    }
    f
}

/// One ring: the three engines on `∏(x − rᵢ)` at every measured degree.
fn measure<C: FpCoefficient>(backend: &str, fp: &FpRing<C>, roots: &[UBig]) {
    for &degree in DEGREES {
        let f = product(fp, &roots[..degree]);
        assert_eq!(f.roots_split().map(|roots| roots.len()), Some(degree));
        assert!(f.root_split().is_some());
        let exact = bench(|| f.roots());
        let all = bench(|| f.roots_split());
        let one = bench(|| f.root_split());
        let ratio = |fast: Duration| exact.as_secs_f64() / fast.as_secs_f64();
        println!(
            "{backend:>10}  {degree:>3}  {:>9} {:>9} {:>9}   {:>5.1}× {:>5.1}×",
            fmt_time(exact),
            fmt_time(all),
            fmt_time(one),
            ratio(all),
            ratio(one),
        );
    }
}

fn main() {
    // Thirteen distinct 1024-bit draws, reduced under each prime in turn.
    let mut rng = SEED;
    let draws: Vec<UBig> = (0..*DEGREES.iter().max().unwrap())
        .map(|_| {
            (0..16).fold(UBig::ZERO, |acc, k| {
                acc | (UBig::from(splitmix64(&mut rng)) << (64 * k))
            })
        })
        .collect();
    println!("inputs: ∏(x − rᵢ) with random distinct roots, 1024-bit primes, one per class mod 9.");
    println!("roots: the exact engine (gcd(f, x^p − x), then equal-degree splitting).");
    println!(
        "roots_split / root_split: every root / one root under the splits-completely contract."
    );
    println!("columns: exact | roots_split | root_split | speed-up of each over exact");
    for (class, text) in PRIMES_MOD_9 {
        let p: UBig = text.parse().unwrap();
        let roots: Vec<UBig> = draws.iter().map(|x| x % &p).collect();
        assert_eq!(
            roots.iter().collect::<std::collections::HashSet<_>>().len(),
            roots.len(),
            "distinct roots"
        );
        let minus_one = &p - UBig::ONE;
        let plus_one = &p + UBig::ONE;
        println!();
        println!(
            "p ≡ {class} (mod 9): p ≡ {} (mod 3), v₃(p − 1) = {}, v₃(p + 1) = {}",
            class % 3,
            valuation_three(minus_one),
            valuation_three(plus_one),
        );
        measure(
            "Barrett",
            &FpBarrettRing::new(&ConstDivisor::new(p.clone())).unwrap(),
            &roots,
        );
        let monty = MontgomeryRepr::new(p.clone());
        measure("Montgomery", &FpMontyRing::new(&monty).unwrap(), &roots);
    }
}
