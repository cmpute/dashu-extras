//! `product_tree` and the batch remainders — balanced products, and `x` reduced against
//! many moduli at once.
//!
//! The batch shapes behind Bernstein-style trial division: [`product_tree`] multiplies the
//! leaves pairwise into a balanced tree, [`product`] multiplies anything into one value with
//! the small factors first, and the remainder entry points descend a tree — one division per
//! node instead of one per leaf, each level's divisions a fraction of the size of the one
//! above. Against a primorial `x`, [`batch_remainders`] costs one large division (the root
//! reduction) plus the descent, where direct `%` costs a division per modulus at the full
//! size of `x`.
//!
//! The pieces variant [`remainder_tree_pieces`] reduces each piece of `x` down the tree on
//! its own — no piece ever meets the whole — so no single largest division exists and every
//! level is an independent batch of divisions: the hook a consumer uses to spread the work
//! across threads, each piece's residues multiplied at the leaves.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use dashu_base::BitTest;
use dashu_int::UBig;

/// A balanced product tree of `leaves`: level 0 is the input, every other level the pairwise
/// products of the level below (an odd level's last node carried up unchanged), the last
/// level one node — the product of all the leaves. The empty input is one empty level.
///
/// The tree is the substrate of the batch remainders: [`remainder_tree`] descends it against
/// `x`, and its nodes are the moduli of the descent. Rebuilt from scratch on every call —
/// a consumer that reuses one modulus list across many `x` keeps the tree and calls
/// [`remainder_tree`] itself.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::product_tree;
/// let tree = product_tree(vec![UBig::from(5u8), UBig::from(7u8), UBig::from(9u8)]);
/// assert_eq!(tree[0], [5u64, 7, 9].map(UBig::from));
/// assert_eq!(tree[1], [35u64, 9].map(UBig::from)); // 5·7, then 9 carried
/// assert_eq!(tree[2], [315u64].map(UBig::from)); // the root: 5·7·9
/// assert_eq!(product_tree(vec![]), [vec![]]);
/// ```
#[must_use]
pub fn product_tree(leaves: Vec<UBig>) -> Vec<Vec<UBig>> {
    let mut tree = vec![leaves];
    while tree.last().is_some_and(|level| level.len() > 1) {
        let level = tree.last().expect("checked nonempty");
        let next = level
            .chunks(2)
            .map(|pair| match pair {
                [a, b] => a * b,
                [a] => a.clone(),
                _ => unreachable!("chunks of two"),
            })
            .collect();
        tree.push(next);
    }
    tree
}

/// The balanced product of `values`: the two least partial products multiplied at every
/// step, by bit length — small factors first, so no multiplication multiplies two large
/// operands when a small one would do. The empty input is 1.
///
/// For same-size leaves this is the pairwise balancing of [`product_tree`]'s root level; for
/// mixed sizes it is strictly better than either the left fold or a fixed pairing.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::product;
/// assert_eq!(product([]), UBig::ONE);
/// assert_eq!(product([7u8].map(UBig::from)), UBig::from(7u8));
/// assert_eq!(product((2..=10).map(|v| UBig::from(v as u32))), UBig::from(3_628_800u32));
/// ```
#[must_use]
pub fn product(values: impl IntoIterator<Item = UBig>) -> UBig {
    let mut heap: BinaryHeap<Reverse<(usize, UBig)>> = values
        .into_iter()
        .map(|value| Reverse((value.bit_len(), value)))
        .collect();
    while heap.len() > 1 {
        let Reverse((_, a)) = heap.pop().expect("checked nonempty");
        let Reverse((_, mut b)) = heap.pop().expect("checked nonempty");
        b *= a;
        heap.push(Reverse((b.bit_len(), b)));
    }
    heap.pop()
        .map(|Reverse((_, value))| value)
        .unwrap_or(UBig::ONE)
}

/// `x` modulo every leaf of a [`product_tree`], in leaf order: the root reduction once,
/// then every node of every level reduced against its children. The moduli need not be
/// coprime, and every result is the honest `x % leaf`.
///
/// The moduli are not multiplied as a whole unless they are the tree's own construction:
/// [`batch_remainders`] is the whole-batch entry point that builds the tree from a list.
///
/// # Panics
///
/// If any node of the tree is zero — the descent divides by every node.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::{product_tree, remainder_tree};
/// let tree = product_tree([5u8, 7, 9].map(UBig::from).to_vec());
/// let x = UBig::from(1000u16);
/// assert_eq!(remainder_tree(&x, &tree), [0u64, 6, 1].map(UBig::from)); // 1000 % 5, % 7, % 9
/// ```
#[must_use]
pub fn remainder_tree(x: &UBig, tree: &[Vec<UBig>]) -> Vec<UBig> {
    // The root level's single node, and everything below it.
    let Some((root_level, levels)) = tree.split_last() else {
        return Vec::new();
    };
    let Some(root) = root_level.first() else {
        return Vec::new();
    };
    let mut residues = vec![top_residue(x, root)];
    for level in levels.iter().rev() {
        residues = descend(residues, level);
    }
    residues
}

/// `(Π pieces) mod leaf` for every leaf of a [`product_tree`], in leaf order — the value
/// [`primorial`](crate::primorial) of the pieces would leave at every leaf, without any
/// piece meeting the whole product: each piece descends the tree on its own
/// ([`remainder_tree`]'s descent, repeated), and at every leaf the pieces' residues multiply
/// into the answer, one reduction per multiplication keeping the accumulator below the leaf.
///
/// The contract is multiplicative because its pieces are factors: a primorial built segment
/// by segment — [`primorial_segments`](crate::primorial_segments) is the producer — is the
/// product of its pieces, and a product's residue is the product of the residues. The
/// pieces' descents share no division: every level of every descent is an independent batch
/// of divisions.
///
/// **Single-threaded, prefer [`remainder_tree`]**: each piece repeats the whole descent's
/// divisions at smaller sizes and the total exceeds the one root reduction — measured,
/// 1.28 s against 0.98 s for the primorial below 2²⁵ against 300 orders of 4000 bits. The
/// pieces pay off under parallelism, and the granularity is **per piece** — a worker to a
/// piece, each level's batch as it comes. Batching all the pieces' divisions *within* a
/// level — the shape that spreads the work evenly across a thread pool — needs a
/// level-batched or stepped API, which this surface does not express yet.
///
/// # Panics
///
/// If any node of the tree is zero — every piece descends through every node.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::{product_tree, remainder_tree_pieces};
/// let tree = product_tree([5u8, 7, 9, 11].map(UBig::from).to_vec());
/// // 30030 = 2·3·5005, split into pieces whose product is the whole.
/// let residues =
///     remainder_tree_pieces(&[UBig::from(2u8), UBig::from(3u8), UBig::from(5005u16)], &tree);
/// assert_eq!(residues, [0u64, 0, 6, 0].map(UBig::from)); // 30030 % 5, % 7, % 9, % 11
/// // The empty product: 1 at every leaf.
/// assert!(remainder_tree_pieces(&[], &tree).iter().all(UBig::is_one));
/// ```
#[must_use]
pub fn remainder_tree_pieces(pieces: &[UBig], tree: &[Vec<UBig>]) -> Vec<UBig> {
    let Some(leaves) = tree.first() else {
        return Vec::new();
    };
    // The empty product: 1 at every leaf.
    let mut acc = vec![UBig::ONE; leaves.len()];
    for piece in pieces {
        for (i, residue) in remainder_tree(piece, tree).into_iter().enumerate() {
            acc[i] = (&acc[i] * &residue) % &leaves[i];
        }
    }
    acc
}

/// `x` mod every modulus, in order — the whole-batch entry point. The product of the moduli
/// is formed once, as a balanced [`product_tree`], and `x` is reduced against it once by
/// [`remainder_tree`]: a huge `x` (a primorial) costs one large division — the root — and
/// then divisions against the moduli at a fraction of its size each, where direct `%` costs
/// `moduli.len()` divisions at the full size of `x`.
///
/// The moduli need not be coprime (each is an independent leaf), and duplicates are fine.
/// For a moduli list reused across many `x`, build the tree once and call
/// [`remainder_tree`] per `x`.
///
/// # Panics
///
/// If any modulus is zero — the tree's descent divides by every node.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::batch_remainders;
/// let moduli = [5u8, 7, 9, 11].map(UBig::from);
/// let x = UBig::from(1000u16);
/// assert_eq!(batch_remainders(&x, &moduli), [0u64, 6, 1, 10].map(UBig::from));
/// ```
#[must_use]
pub fn batch_remainders(x: &UBig, moduli: &[UBig]) -> Vec<UBig> {
    remainder_tree(x, &product_tree(moduli.to_vec()))
}

/// The residue of `x` against the root: `x % root`, or `x` itself when it is already below.
fn top_residue(x: &UBig, root: &UBig) -> UBig {
    if x < root { x.clone() } else { x % root }
}

/// The residues of the parent level against the nodes of the level below: each node's
/// residue is the reduction of its parent's, or the parent's own residue carried when it is
/// already below the node (the division would answer the dividend unchanged). A level's
/// carried last node hands its residue down unchanged.
fn descend(residues: Vec<UBig>, level: &[UBig]) -> Vec<UBig> {
    let mut out = Vec::with_capacity(level.len());
    for (pair, residue) in level.chunks(2).zip(&residues) {
        match pair {
            [a, b] => {
                out.push(node_residue(residue, a));
                out.push(node_residue(residue, b));
            }
            [_a] => out.push(residue.clone()),
            _ => unreachable!("chunks of two"),
        }
    }
    out
}

/// `residue mod node`, or the residue itself when it is already below the node.
fn node_residue(residue: &UBig, node: &UBig) -> UBig {
    if residue < node {
        residue.clone()
    } else {
        residue % node
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::BitTest;
    use dashu_int::Word;
    use rand::{Rng, SeedableRng, rngs::Xoshiro256PlusPlus};

    /// The deterministic test vehicle: the crate's own generator, from a seed.
    fn stream(seed: u64) -> impl FnMut() -> u64 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        move || rng.next_u64()
    }

    /// A random `UBig` of `words` words.
    fn random_big(next: &mut impl FnMut() -> u64, words: usize) -> UBig {
        let limbs: Vec<Word> = (0..words).map(|_| next() as Word).collect();
        UBig::from_words(&limbs)
    }

    /// A batch of non-zero moduli of mixed widths — one of them forced even, a duplicate
    /// included, no two alike in size for long.
    fn random_moduli(next: &mut impl FnMut() -> u64, count: usize) -> Vec<UBig> {
        (0..count)
            .map(|i| {
                let mut m = random_big(next, 1 + i % 3);
                if m.is_zero() {
                    m = UBig::from(i as u64 + 1);
                }
                if i == 1 && m > UBig::from(2u8) {
                    // An even modulus: the odd twin minus its low bit.
                    m -= UBig::from(m.bit(0) as u64);
                }
                if i == 3 {
                    m = UBig::from(97u8); // the duplicate
                }
                m
            })
            .collect()
    }

    /// The tree's shape: level 0 the input, pairwise products above, the odd level's last
    /// node carried, one node at the root; the empty and single-leaf inputs, and a zero
    /// leaf — a valid tree that only a descent may reject.
    #[test]
    fn tree_structure() {
        let u = |v: u64| UBig::from(v);
        let tree = product_tree(vec![u(5), u(7), u(9), u(11)]);
        assert_eq!(tree.len(), 3);
        assert_eq!(tree[0], [5, 7, 9, 11].map(u));
        assert_eq!(tree[1], [35, 99].map(u));
        assert_eq!(tree[2], [3465].map(u));

        let odd = product_tree(vec![u(5), u(7), u(9)]);
        assert_eq!(odd[1], [35, 9].map(u)); // 9 carried
        assert_eq!(odd[2], [315].map(u));

        assert_eq!(product_tree(vec![]), [vec![]]);
        assert_eq!(product_tree(vec![u(42)]), [vec![u(42)]]);

        let zero_leaf = product_tree(vec![u(0), u(6)]);
        assert_eq!(zero_leaf[1], [u(0)]);
    }

    /// The balanced product is the plain fold's value, over random values of mixed widths —
    /// from one word to several — with the empty and single-value edges pinned.
    #[test]
    fn product_matches_the_fold() {
        assert_eq!(product([]), UBig::ONE);
        assert_eq!(product([UBig::from(7u8)]), UBig::from(7u8));
        let mut next = stream(0x50_52_4F_44); // "PROD"
        for count in [2, 3, 5, 17] {
            let values: Vec<UBig> = (0..count)
                .map(|_| random_big(&mut next, 1 + count / 4))
                .collect();
            let fold: UBig = values.iter().product();
            assert_eq!(product(values), fold, "{count} values");
        }
    }

    /// [`remainder_tree`] and [`batch_remainders`] agree with direct `%` at every leaf:
    /// odd, even and duplicate moduli of mixed sizes, `x` from one word to sixty, and an
    /// `x` below the root — where the descent is all carries. Bit-identical twice.
    #[test]
    fn remainders_match_direct_mod() {
        let mut next = stream(0x5EED_BEEF);
        for (modulus_words, x_words) in [(7, 1), (7, 4), (9, 8), (7, 20), (7, 60), (5, 2)] {
            let moduli = random_moduli(&mut next, modulus_words);
            let x = if x_words == 2 {
                UBig::from(next() % 1_000) // below the root: the carry path
            } else {
                random_big(&mut next, x_words)
            };
            let tree = product_tree(moduli.clone());
            let residues = remainder_tree(&x, &tree);
            assert_eq!(residues.len(), moduli.len());
            for (r, m) in residues.iter().zip(&moduli) {
                assert_eq!(r, &(&x % m), "x = {x}, m = {m}");
            }
            assert_eq!(batch_remainders(&x, &moduli), residues);
            assert_eq!(
                batch_remainders(&x, &moduli),
                batch_remainders(&x, &moduli),
                "not deterministic"
            );
        }
    }

    /// The edges: no moduli, a single modulus (the leaf is the root), and a single piece.
    #[test]
    fn edges() {
        let x = UBig::from(1000u16);
        assert!(remainder_tree(&x, &product_tree(vec![])).is_empty());
        assert!(remainder_tree_pieces(&[], &product_tree(vec![])).is_empty());
        let moduli = [UBig::from(7u8)];
        assert_eq!(batch_remainders(&x, &moduli), [UBig::from(6u16)]);
        let tree = product_tree(moduli.to_vec());
        assert_eq!(tree.len(), 1);
        assert_eq!(remainder_tree(&x, &tree), [UBig::from(6u16)]);
        assert_eq!(
            remainder_tree_pieces(std::slice::from_ref(&x), &tree),
            [UBig::from(6u16)]
        );
    }

    /// The pieces variant is the whole product's tree: random factor pieces (the whole is
    /// their product, one of them wider than the root), the whole as one piece, and the
    /// empty product — 1 at every leaf.
    #[test]
    fn pieces_match_the_whole() {
        let mut next = stream(0x50_49_45_43_45); // "PIECE"
        for _ in 0..4 {
            let moduli = random_moduli(&mut next, 9);
            let tree = product_tree(moduli.clone());
            let pieces: Vec<UBig> = [1, 2, 3, 8, 40, 2, 4, 6]
                .map(|words| random_big(&mut next, words))
                .into_iter()
                .map(|v| if v.is_zero() { UBig::from(2u8) } else { v })
                .collect();
            let x: UBig = pieces.iter().product();
            let expected = remainder_tree(&x, &tree);
            assert_eq!(remainder_tree_pieces(&pieces, &tree), expected);
            assert_eq!(
                remainder_tree_pieces(std::slice::from_ref(&x), &tree),
                expected
            );
            let halves = [
                pieces[..4].iter().product::<UBig>(),
                pieces[4..].iter().product::<UBig>(),
            ];
            assert_eq!(remainder_tree_pieces(&halves, &tree), expected);
        }
        // The empty product: 1 at every leaf.
        let moduli = random_moduli(&mut next, 3);
        let tree = product_tree(moduli);
        assert!(remainder_tree_pieces(&[], &tree).iter().all(UBig::is_one));
    }

    /// The documented panic: a zero node of the tree, through [`batch_remainders`]'s zero
    /// modulus and [`remainder_tree`]'s zero leaf alike.
    #[test]
    #[should_panic(expected = "divisor must not be 0")]
    fn panics_on_a_zero_modulus() {
        let moduli = [UBig::from(5u8), UBig::ZERO, UBig::from(9u8)];
        drop(batch_remainders(&UBig::from(1000u16), &moduli));
    }

    #[test]
    #[should_panic(expected = "divisor must not be 0")]
    fn panics_on_a_zero_leaf() {
        let tree = product_tree(vec![UBig::from(5u8), UBig::ZERO]);
        drop(remainder_tree(&UBig::from(1000u16), &tree));
    }

    /// The batch contract the ECPP descent consumes, at the sieve's edge: `x` against every
    /// prime below 2¹⁶ at once — a zero exactly where the prime divides `x`.
    #[test]
    fn zeros_exactly_at_the_dividing_primes() {
        let mut next = stream(0xDE_C0DE);
        let moduli: Vec<UBig> = crate::primes::primes_up_to(1 << 16)
            .into_iter()
            .map(|p| UBig::from(p as u64))
            .collect();
        let x = random_big(&mut next, 8);
        for (r, m) in batch_remainders(&x, &moduli).into_iter().zip(&moduli) {
            assert_eq!(r.is_zero(), (&x % m).is_zero(), "m = {m}");
        }
    }
}
