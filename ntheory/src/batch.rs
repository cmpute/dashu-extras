//! The batch tools over plain integers — the product/remainder trees, and the batch
//! modular inversion.
//!
//! [`product_tree`] multiplies the leaves pairwise into a balanced tree, [`product`]
//! multiplies anything into one value with the small factors first, and the remainder
//! entry points descend a tree — one division per node instead of one per leaf, each
//! level's divisions a fraction of the size of the one above. Against a primorial `x`,
//! [`batch_remainders`] costs one large division (the root reduction) plus the descent,
//! where direct `%` costs a division per modulus at the full size of `x`.
//!
//! The pieces variant [`remainder_tree_pieces`] reduces each piece of `x` down the tree
//! on its own — no piece ever meets the whole — so no single largest division exists and
//! every level is an independent batch of divisions: the hook a consumer uses to spread
//! the work across threads, each piece's residues multiplied at the leaves. The descent
//! itself is public at every scale — [`remainder_levels`] (the levels, root first),
//! [`node_residue`] (one reduction) and [`step_level`] (one level, splittable by
//! parents) — so a consumer that parallelizes can drive the walk and batch each level
//! itself.
//!
//! [`invert_batch`] is the family's other half: the modular inverses of many elements
//! under one modulus in one call. The batch amortizes one extended gcd over the whole
//! slice — `k` inverses cost one extended gcd on the product of the elements plus
//! `3(k − 1)` modular multiplications, against `k` extended gcds element by element — so
//! it pays off for any `k ≥ 2`. Elements without an inverse do not sink the batch: the
//! range is bisected into the halves whose products share a factor with the modulus (a
//! product of units is a unit), so every good element still gets its exact inverse and
//! every bad one its exact gcd.
//!
//! The inversion runs on `dashu-int`'s two modular backends and answers in plain
//! values, dispatched by size on an odd modulus. Today the dispatch never leaves the
//! Barrett ring: the values shape adds one entry and one exit per element, and in
//! Montgomery form those conversions cost a multiplication each (in the Barrett ring, a
//! remainder and a shift), while the Montgomery ring's own batch advantage peaks at 27%
//! (1 024 bits) and decays — gone past 8 192, negative from 16 384, where even its own
//! batch loses (the crossover section of `examples/invert_batch_bench.rs` is the
//! standing measurement). The switch stays because the SIMD-accelerated Montgomery in
//! flight is expected to move it: a new threshold is one constant against that table.

use core::ops::MulAssign;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use dashu_base::{BitTest, ExtendedGcd, UnsignedAbs};
use dashu_int::{
    IBig, UBig,
    fast_div::ConstDivisor,
    modular::Reduced,
    monty::{Montgomery, MontgomeryRepr},
};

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
/// The tree is [`product_tree`]'s product by contract — every parent the product of its
/// children. A hand-built tree that is not still walks (the descent divides by every node,
/// carries included), but its results are not `x % leaf`. [`batch_remainders`] is the
/// whole-batch entry point that builds the tree from a plain list of moduli.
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
    let mut levels = remainder_levels(tree);
    let Some(root) = levels.next().and_then(|root_level| root_level.first()) else {
        return Vec::new();
    };
    let mut residues = vec![node_residue(x, root)];
    for level in levels {
        residues = step_level(&residues, level);
    }
    residues
}

/// The levels of a [`product_tree`], in descent order — the root level first (one node, for
/// a tree of [`product_tree`]'s own construction), the leaves last: the order
/// [`remainder_tree`]'s descent walks, exposed so that a consumer can drive the descent
/// itself, level by level (see [`step_level`] — the shape that spreads each level's
/// divisions across a thread pool).
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::{product_tree, remainder_levels};
/// let tree = product_tree([5u8, 7, 9, 11].map(UBig::from).to_vec());
/// let levels: Vec<&[UBig]> = remainder_levels(&tree).collect();
/// assert_eq!(levels.len(), 3);
/// assert_eq!(levels[0], [3465u64].map(UBig::from)); // the root: 5·7·9·11
/// assert_eq!(levels[1], [35u64, 99].map(UBig::from));
/// assert_eq!(levels[2], [5u64, 7, 9, 11].map(UBig::from)); // the leaves last
/// ```
pub fn remainder_levels(tree: &[Vec<UBig>]) -> impl DoubleEndedIterator<Item = &[UBig]> + Clone {
    tree.iter().rev().map(Vec::as_slice)
}

/// The descent's atom: `residue mod node`, or the residue itself when it is already below
/// the node — the division would answer it unchanged. The top step of a descent is this
/// against the root; every reduction inside a level is this against a node.
///
/// # Panics
///
/// If `node` is zero — dashu-int's division by zero.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::node_residue;
/// assert_eq!(node_residue(&UBig::from(1000u16), &UBig::from(7u8)), UBig::from(6u16));
/// // Already below the node: carried, no division.
/// assert_eq!(node_residue(&UBig::from(6u16), &UBig::from(7u8)), UBig::from(6u16));
/// ```
#[must_use]
pub fn node_residue(residue: &UBig, node: &UBig) -> UBig {
    if residue < node {
        residue.clone()
    } else {
        residue % node
    }
}

/// One level of a descent: the residues of the parents against their children.
/// `residues[i]` is the residue of the parent whose children are `level[2i]` and
/// `level[2i+1]` (an odd `level` ends in a carried node, whose residue is handed down
/// unchanged), and the output is `level`'s residues in node order — [`node_residue`]'s
/// rule at every node.
///
/// The step is self-similar, which is what makes it **splittable**: a slice of parents
/// together with exactly their children is a step of its own, and the chunks' outputs
/// concatenate to the whole step's. That is the seam a consumer driving the descent across
/// a thread pool splits at — walk [`remainder_levels`], and for every level batch the
/// (piece, chunk of parents) reductions ([`remainder_tree_pieces`] is the whole
/// composition for the pieces of a primorial).
///
/// The split must cut at **parents' boundaries**: `level` must be exactly the children of
/// the parents `residues` names, starting at the same boundary — for a step
/// `(residues, level)`, a valid piece is `residues[a..b]` with `level[2a..2b]` (the tail
/// carrying a node: `level[2a..]`). A misaligned `level` slice — one starting at an odd
/// offset, or spanning different parents than `residues` names — passes the length check
/// (the counts still agree) and pairs every residue with the wrong children: silent wrong
/// residues.
///
/// # Panics
///
/// If `residues` and `level` do not agree — one residue per pair of children — or if any
/// node of `level` is zero.
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::{node_residue, product_tree, remainder_levels, step_level};
/// let tree = product_tree([5u8, 7, 9, 11].map(UBig::from).to_vec());
/// let levels: Vec<&[UBig]> = remainder_levels(&tree).collect();
/// let mut residues = vec![node_residue(&UBig::from(1000u16), &levels[0][0])];
/// assert_eq!(residues, [UBig::from(1000u16)]); // below the root: carried
/// residues = step_level(&residues, levels[1]);
/// assert_eq!(residues, [20u64, 10].map(UBig::from)); // 1000 % 35, % 99
/// residues = step_level(&residues, levels[2]);
/// assert_eq!(residues, [0u64, 6, 1, 10].map(UBig::from)); // 1000 % 5, % 7, % 9, % 11
///
/// // Splittable: the parents' slices step on their own.
/// let left = step_level(&[UBig::from(20u16)], &[UBig::from(5u8), UBig::from(7u8)]);
/// let right = step_level(&[UBig::from(10u16)], &[UBig::from(9u8), UBig::from(11u8)]);
/// assert_eq!([left, right].concat(), [0u64, 6, 1, 10].map(UBig::from));
/// ```
#[must_use]
pub fn step_level(residues: &[UBig], level: &[UBig]) -> Vec<UBig> {
    assert_eq!(
        residues.len(),
        level.len().div_ceil(2),
        "step_level: {} residues against {} nodes — one residue per pair of children",
        residues.len(),
        level.len()
    );
    let mut out = Vec::with_capacity(level.len());
    for (pair, residue) in level.chunks(2).zip(residues) {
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
/// level — the shape that spreads the work evenly across a thread pool — is the stepped
/// shape: [`remainder_levels`], [`step_level`] and [`node_residue`] express it, and this
/// function is their composition.
///
/// The walk holds every piece's residues of the current level — `pieces.len() × level.len()`
/// values, widest at the leaves (`pieces.len() × leaves.len()` `UBig`s), where they multiply
/// into the output. As everywhere in the descent, a tree is [`product_tree`]'s product by
/// contract; a hand-built one that is not walks but means nothing.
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
    let mut levels = remainder_levels(tree);
    let Some(root) = levels.next().and_then(|root_level| root_level.first()) else {
        return Vec::new();
    };
    // One residue per piece at the root; every level multiplies each piece's state out to
    // the level's nodes — the level batches a pool would split (see [`step_level`]).
    let mut state: Vec<Vec<UBig>> = pieces
        .iter()
        .map(|piece| vec![node_residue(piece, root)])
        .collect();
    for level in levels {
        for piece_state in &mut state {
            *piece_state = step_level(piece_state, level);
        }
    }
    // The pieces' residues multiply at the leaves, one reduction per multiplication —
    // except the first piece: its residues are already below their leaves (step_level's
    // carry), so they seed the accumulator and skip the reduction against 1.
    let mut state_iter = state.iter();
    let mut acc: Vec<UBig> = match state_iter.next() {
        Some(first) => first.clone(),
        None => leaves.iter().map(|_| UBig::ONE).collect(), // the empty product
    };
    for piece_state in state_iter {
        for ((a, leaf), residue) in acc.iter_mut().zip(leaves).zip(piece_state) {
            *a = (&*a * residue) % leaf;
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

/// The answer of [`invert_batch`] for one element.
///
/// An [`Inverse`](Inversion::Inverse) answers exactly as the single-element inverse does
/// (`Reduced::inv` over `dashu-int`): the element is a unit and the payload is its
/// inverse reduced into `0..modulus`. A [`NonInvertible`](Inversion::NonInvertible)
/// carries the exact `gcd(element, modulus)` — greater than 1 (otherwise the inverse
/// would exist) and equal to the modulus for an element ≡ 0. Whether a `NonInvertible`
/// stands for a zero element or for a genuine factor of the modulus is the caller's
/// classification (the ECM use reads a proper divisor as a found factor); the primitive
/// answers ℤ/n only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Inversion {
    /// The element is invertible; the payload is its inverse in `0..modulus`.
    Inverse(UBig),
    /// The element has no inverse; the payload is the exact `gcd(element, modulus)`.
    NonInvertible(UBig),
}

impl Inversion {
    /// The inverse, answering exactly as the single-element inverse does: `Some` iff
    /// the element is invertible.
    pub fn inverse(self) -> Option<UBig> {
        match self {
            Inversion::Inverse(v) => Some(v),
            Inversion::NonInvertible(_) => None,
        }
    }

    /// The inverse, if this is an [`Inverse`](Inversion::Inverse) — the borrowed twin of
    /// [`inverse`](Inversion::inverse).
    pub fn as_inverse(&self) -> Option<&UBig> {
        match self {
            Inversion::Inverse(v) => Some(v),
            Inversion::NonInvertible(_) => None,
        }
    }

    /// The gcd with the modulus, if this is a
    /// [`NonInvertible`](Inversion::NonInvertible) — the payload
    /// [`inverse`](Inversion::inverse) drops.
    pub fn as_gcd(&self) -> Option<&UBig> {
        match self {
            Inversion::NonInvertible(g) => Some(g),
            Inversion::Inverse(_) => None,
        }
    }
}

/// The bit size from which an odd modulus's batch runs in the Montgomery ring.
///
/// The crossover measurement pins it at the top of the range for now: the values
/// boundary costs Montgomery one multiplication per entry and one per exit, and its
/// ring-method advantage over the Barrett ring — 27% at the 1 024-bit peak, decaying
/// past 8 192 and negative from 16 384, where even its own batch loses — never covers
/// it (the crossover section of `examples/invert_batch_bench.rs` is the table a new
/// value has to answer to). The switch exists for the SIMD-accelerated Montgomery in
/// flight: when its advantage covers the boundary from some size up, this constant
/// moves and nothing else does.
const MONTY_MIN_BITS: usize = usize::MAX;

/// The modular inverses of many elements under one modulus, in input order.
///
/// The batch replaces the `k` extended gcds of the element-by-element inverses by one
/// extended gcd on the product of the elements plus `3(k − 1)` modular multiplications.
/// The payoff is measured against the element-by-element inverses over *plain values* —
/// each of those pays its own ring construction and one entry/exit per element too, and
/// against that baseline the batch is ahead from `k = 2` at every measured size. (A
/// caller that already holds `dashu-int` ring elements is not this function's audience:
/// for it the values shape's fixed per-call cost — the ring's construction, one
/// entry/exit per element — is visible at small `k`.) Elements without an inverse do
/// not sink the batch:
/// every element is answered exactly as the single-element inverse answers it alone,
/// and a [`NonInvertible`](Inversion::NonInvertible) additionally carries the exact
/// `gcd(element, modulus)` — the
/// gcds are recovered by bisecting the range into the halves whose products share a
/// factor with the modulus (a product of units is a unit), so a bad batch still yields
/// the exact inverse of every good element, at `O(k log k)` multiplications in the
/// worst case (every element bad).
///
/// The values wrap: an input at or above `modulus` is reduced first, and every answer
/// is a plain value in `0..modulus`. The empty batch is empty, and a batch of one is
/// that element's own answer. The modulus `1` — the zero ring — answers `Inverse(0)`
/// for every element, exactly as the single-element inverse does there.
///
/// # Panics
///
/// Panics if `modulus` is zero, which is no modulus (whether the batch is empty or not).
///
/// # Examples
///
/// ```
/// # use dashu_int::UBig;
/// # use dashu_ntheory::{Inversion, invert_batch};
/// let m = UBig::from(30u8);
/// let results = invert_batch(&[UBig::from(7u8), UBig::from(10u8), UBig::from(33u8)], &m);
/// // 7 · 13 = 91 ≡ 1 (mod 30)
/// assert_eq!(results[0], Inversion::Inverse(UBig::from(13u8)));
/// // 10 and 3 share factors with 30, but the batch still inverts 7
/// assert_eq!(results[1], Inversion::NonInvertible(UBig::from(10u8)));
/// // 33 wraps to 3, and still carries only its own gcd
/// assert_eq!(results[2], Inversion::NonInvertible(UBig::from(3u8)));
/// ```
// The allow is the threshold itself: it sits at the type's maximum today — the
// crossover measurement's verdict — and the lint's objection is to exactly the
// comparison whose extreme value is the point.
#[allow(clippy::absurd_extreme_comparisons)]
pub fn invert_batch(xs: &[UBig], modulus: &UBig) -> Vec<Inversion> {
    if modulus.bit(0) && modulus.bit_len() >= MONTY_MIN_BITS {
        let ring = MontgomeryRepr::new_with_spectra(modulus.clone());
        invert_batch_ring(&ring, xs, modulus)
    } else {
        // panics on the zero modulus, as `ConstDivisor::new` does
        let ring = ConstDivisor::new(modulus.clone());
        invert_batch_ring(&ring, xs, modulus)
    }
}

/// The one ring abstraction the batch driver needs, over `dashu-int`'s two modular
/// backends. The elements multiply in place inside the ring — the Barrett or Montgomery
/// form — and the ring is left only at the decision points (the extended gcds) and at
/// the answers.
trait BatchRing<'a> {
    /// One element of the ring, borrowing it for `'a`.
    type Elem: Clone + for<'x> MulAssign<&'x Self::Elem>;

    /// Enter the ring. The value wraps, so any value works.
    fn enter(&'a self, x: UBig) -> Self::Elem;

    /// The element's plain residue in `0..modulus`.
    fn plain(elem: &Self::Elem) -> UBig;
}

impl<'a> BatchRing<'a> for ConstDivisor {
    type Elem = Reduced<'a>;

    fn enter(&'a self, x: UBig) -> Reduced<'a> {
        ConstDivisor::reduce(self, x)
    }

    fn plain(elem: &Reduced<'a>) -> UBig {
        elem.residue()
    }
}

impl<'a> BatchRing<'a> for MontgomeryRepr {
    type Elem = Montgomery<'a>;

    fn enter(&'a self, x: UBig) -> Montgomery<'a> {
        MontgomeryRepr::reduce(self, x)
    }

    fn plain(elem: &Montgomery<'a>) -> UBig {
        elem.residue()
    }
}

/// The batch driver over one ring: the prefix products built in the result slots, one
/// extended gcd per resolved range, the good ranges unwound backward and the bad ones
/// bisected. `modulus` is the ring's modulus as a plain value.
fn invert_batch_ring<'a, R: BatchRing<'a>>(
    ring: &'a R,
    xs: &[UBig],
    modulus: &UBig,
) -> Vec<Inversion> {
    /// One slot per element: a prefix product of the range being resolved (initially
    /// the element itself), replaced in place by the backward pass — or the final
    /// answer.
    enum Slot<E> {
        Prefix(E),
        Done(Inversion),
    }

    let k = xs.len();
    if k == 0 {
        return Vec::new();
    }

    // The elements are entered once (re-entering would remultiply; the resets and the
    // leaves clone them), and the slots start as the elements themselves — the base of
    // the top range's prefix products. Every revisited range resets its slots.
    let elems: Vec<R::Elem> = xs.iter().map(|x| ring.enter(x.clone())).collect();
    let mut out: Vec<Slot<R::Elem>> = elems.iter().cloned().map(Slot::Prefix).collect();
    // Ranges still to resolve, as (lo, hi, the slots hold a previous range's prefixes
    // and must be reset to the elements).
    let mut stack: Vec<(usize, usize, bool)> = vec![(0, k, false)];

    while let Some((lo, hi, reset)) = stack.pop() {
        // A single element is answered by its own extended gcd: the exact inverse or
        // the exact gcd with the modulus.
        if hi - lo == 1 {
            out[lo] = Slot::Done(leaf_inversion(R::plain(&elems[lo]), modulus));
            continue;
        }
        if reset {
            for (slot, elem) in out[lo..hi].iter_mut().zip(&elems[lo..hi]) {
                *slot = Slot::Prefix(elem.clone());
            }
        }
        // out[i] = x_lo · … · x_i, in place on the slot
        for i in lo + 1..hi {
            let (head, tail) = out.split_at_mut(i);
            let rhs = match &head[i - 1] {
                Slot::Prefix(v) => v,
                Slot::Done(_) => unreachable!("the range is pending"),
            };
            match &mut tail[0] {
                Slot::Prefix(v) => *v *= rhs,
                Slot::Done(_) => unreachable!("the range is pending"),
            }
        }

        // One extended gcd decides the range: with the total product invertible, its
        // Bézout coefficient unwinds into every element's inverse; a proper gcd with
        // the modulus sends the bisection into both halves (only the bad one recurses
        // further — a product of units is a unit).
        let total = match &out[hi - 1] {
            Slot::Prefix(v) => R::plain(v),
            Slot::Done(_) => unreachable!("the range is pending"),
        };
        let (g, a, _) = total.gcd_ext(modulus.clone());
        if g.is_one() {
            // acc = (x_lo · … · x_{hi−1})⁻¹, entered from the Bézout coefficient of
            // the total product; out[i] = acc · P_{i−1} and acc *= x_i, descending.
            let mut acc = ring.enter(into_range(a, modulus));
            for i in (lo + 1..hi).rev() {
                let (head, tail) = out.split_at_mut(i);
                let rhs = match &head[i - 1] {
                    Slot::Prefix(v) => v,
                    Slot::Done(_) => unreachable!("the range is pending"),
                };
                let mut prod = acc.clone();
                prod *= rhs;
                tail[0] = Slot::Done(Inversion::Inverse(R::plain(&prod)));
                acc *= &elems[i];
            }
            out[lo] = Slot::Done(Inversion::Inverse(R::plain(&acc)));
        } else {
            let mid = lo + (hi - lo) / 2;
            stack.push((lo, mid, true));
            stack.push((mid, hi, true));
        }
    }

    out.into_iter()
        .map(|slot| match slot {
            Slot::Done(inversion) => inversion,
            Slot::Prefix(_) => unreachable!("every range is resolved"),
        })
        .collect()
}

/// The batch answer for one element, by one plain extended gcd: the Bézout coefficient
/// of the element is its inverse when the gcd is one — the gcd itself is reported
/// otherwise (`gcd_ext` panics only when both sides are zero, which no residue and a
/// positive modulus are).
fn leaf_inversion(z: UBig, modulus: &UBig) -> Inversion {
    let (g, a, _) = z.gcd_ext(modulus.clone());
    if g.is_one() {
        Inversion::Inverse(into_range(a, modulus))
    } else {
        Inversion::NonInvertible(g)
    }
}

/// The Bézout coefficient of the element, normalized into `0..modulus` — the inverse of
/// a unit, whatever sign the extended gcd returned it with. The double reduction is
/// correct under the truncated remainder for either sign.
fn into_range(a: IBig, modulus: &UBig) -> UBig {
    let m = IBig::from(modulus.clone());
    (((&a % &m) + &m) % &m).unsigned_abs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primality::tests::prime_near_big;
    use dashu_base::{BitTest, Gcd};
    use dashu_int::{Word, fast_div::ConstDivisor};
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

    /// Every answer of [`invert_batch`] must equal the per-element answer: an `Inverse`
    /// matches the single-element inverse (and multiplies back to the identity), a
    /// `NonInvertible` matches the exact gcd where the single-element inverse fails.
    fn check_batch(m: &UBig, xs: &[UBig]) {
        let results = invert_batch(xs, m);
        assert_eq!(results.len(), xs.len(), "one answer per element modulo {m}");
        let ring = ConstDivisor::new(m.clone());
        let one = ring.reduce(UBig::ONE);
        for (i, (x, result)) in xs.iter().zip(results.iter()).enumerate() {
            let elem = ring.reduce(x.clone());
            match result {
                Inversion::Inverse(v) => {
                    assert_eq!(
                        elem.inv().map(|w| w.residue()),
                        Some(v.clone()),
                        "answer #{i} for {x} mod {m} must equal the per-element inverse"
                    );
                    assert_eq!(
                        (&elem * &ring.reduce(v.clone())).residue(),
                        one.residue(),
                        "answer #{i} for {x} mod {m} must multiply to the identity"
                    );
                }
                Inversion::NonInvertible(g) => {
                    assert!(elem.inv().is_none(), "{x} unexpectedly inverts modulo {m}");
                    assert_eq!(g, &Gcd::gcd(x, m), "gcd payload #{i} for {x} mod {m}");
                    assert!(
                        g > &UBig::ONE,
                        "gcd payload #{i} for {x} mod {m} must be a proper divisor"
                    );
                }
            }
        }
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
        for (modulus_count, x_words) in [(7, 1), (7, 4), (9, 8), (7, 20), (7, 60), (5, 2)] {
            let moduli = random_moduli(&mut next, modulus_count);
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

    /// The stepped primitives compose to [`remainder_tree`]: the manual walk — the levels,
    /// the root step, one [`step_level`] per level — lands on the same residues, and a level
    /// stepped in parents' chunks concatenates to the whole step (the seam a pool splits
    /// at). The pieces variant, walked level by level, matches its own entry point.
    #[test]
    fn stepped_composition_matches_the_descent() {
        let mut next = stream(0x57_54_45_50); // "STEP"
        for piece_count in [0, 1, 5, 9] {
            let moduli = random_moduli(&mut next, 13);
            let tree = product_tree(moduli.clone());
            let x = random_big(&mut next, 12);
            let expected = remainder_tree(&x, &tree);

            // The whole walk, one level at a time.
            let mut levels = remainder_levels(&tree);
            let root = levels
                .next()
                .and_then(|level| level.first())
                .expect("a root");
            let mut residues = vec![node_residue(&x, root)];
            for level in levels {
                residues = step_level(&residues, level);
            }
            assert_eq!(residues, expected, "{piece_count} pieces");

            // The same walk with every level split into chunks of three parents —
            // concatenating back to the step the whole level makes.
            let mut levels = remainder_levels(&tree);
            let root = levels
                .next()
                .and_then(|level| level.first())
                .expect("a root");
            let mut residues = vec![node_residue(&x, root)];
            for level in levels {
                residues = residues
                    .chunks(3)
                    .zip(level.chunks(6))
                    .flat_map(|(parents, children)| step_level(parents, children))
                    .collect();
            }
            assert_eq!(residues, expected, "split, {piece_count} pieces");

            // The pieces variant walked by hand: per-piece states, multiplied at the leaves.
            let pieces: Vec<UBig> = (0..piece_count)
                .map(|_| {
                    let p = random_big(&mut next, 3);
                    if p.is_zero() { UBig::from(2u8) } else { p }
                })
                .collect();
            let leaves = tree.first().expect("a level");
            let mut levels = remainder_levels(&tree);
            let root = levels
                .next()
                .and_then(|level| level.first())
                .expect("a root");
            let mut state: Vec<Vec<UBig>> = pieces
                .iter()
                .map(|piece| vec![node_residue(piece, root)])
                .collect();
            for level in levels {
                for piece_state in &mut state {
                    *piece_state = step_level(piece_state, level);
                }
            }
            let mut acc: Vec<UBig> = leaves.iter().map(|_| UBig::ONE).collect();
            for piece_state in &state {
                for ((a, leaf), residue) in acc.iter_mut().zip(leaves).zip(piece_state) {
                    *a = (&*a * residue) % leaf;
                }
            }
            assert_eq!(
                acc,
                remainder_tree_pieces(&pieces, &tree),
                "{piece_count} pieces"
            );
        }
    }

    /// The levels in descent order: the root level first, the leaves last; the degenerate
    /// trees at the edges.
    #[test]
    fn levels_order() {
        let u = |v: u64| UBig::from(v);
        let tree = product_tree(vec![u(5), u(7), u(9), u(11)]);
        let levels: Vec<&[UBig]> = remainder_levels(&tree).collect();
        assert_eq!(levels.len(), 3);
        assert_eq!(levels[0], &[u(3465)][..]);
        assert_eq!(levels[1], &[u(35), u(99)][..]);
        assert_eq!(levels[2], &[u(5), u(7), u(9), u(11)][..]);
        // Backwards from the leaves is the same walk in reverse.
        let mut back: Vec<&[UBig]> = remainder_levels(&tree).rev().collect();
        back.reverse();
        assert_eq!(back, levels);

        assert_eq!(remainder_levels(&[]).count(), 0);
        assert_eq!(remainder_levels(&product_tree(vec![])).count(), 1); // [[]]
    }

    /// The documented panic: a level whose residue count does not match its pairs.
    #[test]
    #[should_panic(expected = "step_level: 1 residues against 4 nodes")]
    fn step_level_panics_on_mismatched_slices() {
        let level = [
            UBig::from(5u8),
            UBig::from(7u8),
            UBig::from(9u8),
            UBig::from(11u8),
        ];
        drop(step_level(&[UBig::from(20u16)], &level));
    }

    /// A batch of units answers exactly as the per-element inverses do, with the exact
    /// value pinned: 2 · 52 = 104 ≡ 1 (mod 103).
    #[test]
    fn batch_of_units() {
        let m = UBig::from(103u8);
        let xs = [UBig::from(2u8), UBig::from(3u8), UBig::from(5u8)];
        let results = invert_batch(&xs, &m);
        assert_eq!(results[0], Inversion::Inverse(UBig::from(52u8)));
        check_batch(&m, &xs);
    }

    /// A batch containing non-invertible elements still answers every element: the
    /// good ones with their inverses, the bad ones with their exact gcds — at the head,
    /// the middle and the tail of the batch.
    #[test]
    fn recovery_at_head_middle_tail() {
        let m = UBig::from(30u8);
        // 7 · 13 = 91 ≡ 1 (mod 30); 10 shares the factor 10, 3 and 9 the factor 3
        let xs = [UBig::from(7u8), UBig::from(10u8), UBig::from(3u8)];
        let results = invert_batch(&xs, &m);
        assert_eq!(results[0], Inversion::Inverse(UBig::from(13u8)));
        assert_eq!(results[1], Inversion::NonInvertible(UBig::from(10u8)));
        assert_eq!(results[2], Inversion::NonInvertible(UBig::from(3u8)));

        let xs = [UBig::from(10u8), UBig::from(7u8), UBig::from(9u8)];
        let results = invert_batch(&xs, &m);
        assert_eq!(results[0], Inversion::NonInvertible(UBig::from(10u8)));
        assert_eq!(results[1], Inversion::Inverse(UBig::from(13u8)));
        assert_eq!(results[2], Inversion::NonInvertible(UBig::from(3u8)));

        check_batch(&m, &[UBig::from(7u8), UBig::from(9u8), UBig::from(11u8)]);
    }

    /// A non-invertible total product without a zero element: 2 · 3 = 6 ≡ 0 (mod 6) —
    /// the bisection must land on both leaves.
    #[test]
    fn recovery_without_zero_element() {
        check_batch(&UBig::from(6u8), &[UBig::from(2u8), UBig::from(3u8)]);
    }

    /// Zero elements carry the modulus as their gcd, and a batch of nothing but zeros —
    /// the worst case of the bisection — answers all of them.
    #[test]
    fn zeros_and_all_zero() {
        let m = UBig::from(30u8);
        let xs = [UBig::ZERO, UBig::from(7u8), UBig::ZERO];
        let results = invert_batch(&xs, &m);
        assert_eq!(results[0], Inversion::NonInvertible(m.clone()));
        assert_eq!(results[1], Inversion::Inverse(UBig::from(13u8)));
        assert_eq!(results[2], Inversion::NonInvertible(m.clone()));

        let zeros = vec![UBig::ZERO; 5];
        for result in invert_batch(&zeros, &m) {
            assert_eq!(result, Inversion::NonInvertible(m.clone()));
        }
    }

    /// The zero ring: everything is 0 and 0 is its own inverse, exactly as the
    /// single-element inverse answers there.
    #[test]
    fn zero_ring() {
        let m = UBig::ONE;
        let xs = [UBig::ZERO, UBig::from(5u8), UBig::from(7u8)];
        for result in invert_batch(&xs, &m) {
            assert_eq!(result, Inversion::Inverse(UBig::ZERO));
        }
        check_batch(&m, &xs);
    }

    /// An even modulus with a normalization shift: 59 and 9 are units modulo 100, 6
    /// shares the factor 2 and 10 the factor 10.
    #[test]
    fn even_modulus() {
        let m = UBig::from(100u8);
        let xs = [59u8, 10, 6, 9].map(UBig::from);
        let results = invert_batch(&xs, &m);
        assert_eq!(results[0], Inversion::Inverse(UBig::from(39u8))); // 59 · 39 ≡ 1
        assert_eq!(results[1], Inversion::NonInvertible(UBig::from(10u8)));
        assert_eq!(results[2], Inversion::NonInvertible(UBig::from(2u8)));
        assert_eq!(results[3], Inversion::Inverse(UBig::from(89u8))); // 9 · 89 ≡ 1
    }

    /// The multi-word representation: `(2^61 − 1)(2^127 − 1)` is a product of two
    /// Mersenne primes, so `2^61 − 1` is a non-invertible element with itself as gcd,
    /// and the units around it still invert.
    #[test]
    fn multi_word_modulus() {
        let m61 = (UBig::ONE << 61) - UBig::ONE;
        let m127 = (UBig::ONE << 127) - UBig::ONE;
        let m = &m61 * &m127;
        let xs = [UBig::from(2u8), m61.clone(), UBig::from(3u8)];
        let results = invert_batch(&xs, &m);
        let ring = ConstDivisor::new(m.clone());
        assert_eq!(
            results[0],
            Inversion::Inverse(ring.reduce(2u8).inv().unwrap().residue())
        );
        assert_eq!(results[1], Inversion::NonInvertible(m61));
        assert_eq!(
            results[2],
            Inversion::Inverse(ring.reduce(3u8).inv().unwrap().residue())
        );
    }

    /// The empty batch is empty, and a batch of one is that element's own answer.
    #[test]
    fn empty_and_single() {
        let m = UBig::from(30u8);
        assert!(invert_batch(&[], &m).is_empty());

        let results = invert_batch(&[UBig::from(7u8)], &m);
        assert_eq!(results[0], Inversion::Inverse(UBig::from(13u8)));

        let results = invert_batch(&[UBig::from(10u8)], &m);
        assert_eq!(results[0], Inversion::NonInvertible(UBig::from(10u8)));
    }

    /// The borrowed accessors answer without consuming: the inverse of an `Inverse`, the
    /// gcd of a `NonInvertible`, `None` across the variant line.
    #[test]
    fn borrowed_accessors() {
        let m = UBig::from(30u8);
        let results = invert_batch(&[UBig::from(7u8), UBig::from(10u8)], &m);
        assert_eq!(results[0].as_inverse(), Some(&UBig::from(13u8)));
        assert_eq!(results[0].as_gcd(), None);
        assert_eq!(results[1].as_inverse(), None);
        assert_eq!(results[1].as_gcd(), Some(&UBig::from(10u8)));
    }

    /// Values at or above the modulus wrap: `m·2` answers as 0, `m·2 + 7` as 7.
    #[test]
    fn values_above_modulus_wrap() {
        let m = UBig::from(30u8);
        let xs = [&m * 2u32, &m * 2u32 + UBig::from(7u8)];
        let results = invert_batch(&xs, &m);
        assert_eq!(results[0], Inversion::NonInvertible(m.clone()));
        assert_eq!(results[1], Inversion::Inverse(UBig::from(13u8)));
    }

    /// The zero modulus is no modulus: the batch panics, as `ConstDivisor::new` does.
    #[test]
    #[should_panic]
    fn panics_on_zero_modulus() {
        invert_batch(&[UBig::from(7u8)], &UBig::ZERO);
    }

    /// A large batch at size: a deterministic batch over the Mersenne prime 2¹²⁷⁹ − 1 —
    /// every nonzero residue is a unit — must agree with the per-element inverses
    /// exactly.
    #[test]
    fn large_batch_of_units() {
        let m = (UBig::ONE << 1279) - UBig::ONE;
        let mut x = UBig::from(3u8);
        let xs: Vec<UBig> = (0..128)
            .map(|_| {
                let y = x.clone();
                x = (&x * 65539u32 + UBig::from(11u8)) % &m;
                y
            })
            .collect();
        check_batch(&m, &xs);
    }

    /// Recovery at size: an odd composite from 1 024 bits up, `p · q` with both factors
    /// in the batch alongside a zero — the bisection must return every factor as its
    /// element's gcd and still invert the units.
    #[test]
    fn recovery_at_size() {
        let p = prime_near_big(&(UBig::ONE << 620));
        let q = prime_near_big(&(&p + (UBig::ONE << 300)));
        let m = &p * &q;
        let xs = vec![
            UBig::from(7u8),
            p.clone(),
            UBig::from(11u8),
            UBig::ZERO,
            q.clone(),
            UBig::from(13u8),
        ];
        let results = invert_batch(&xs, &m);
        assert_eq!(results[1], Inversion::NonInvertible(p));
        assert_eq!(results[3], Inversion::NonInvertible(m.clone()));
        assert_eq!(results[4], Inversion::NonInvertible(q));
        check_batch(&m, &xs);
    }

    /// Random moduli and elements, from the shared seeded helpers (bit-identical double
    /// runs): every answer checked against the per-element inverse and the exact gcd.
    /// The moduli span one to six words, even and odd — the Barrett band, whose
    /// Montgomery counterpart is the two tests above. About a quarter of the elements
    /// are zeros, so the recovery bisection runs as often as the happy path, and a
    /// fifth of the nonzeros wrap past the modulus.
    #[test]
    fn random_batches_match_per_element() {
        let mut next = stream(0x5EED_BA7C);
        for _ in 0..64 {
            // a random modulus of one to six words, never zero
            let m_words = 1 + next() as usize % 6;
            let m = match random_big(&mut next, m_words) {
                m if m.is_zero() => UBig::ONE,
                m => m,
            };
            let k = next() as usize % 25;
            let xs: Vec<UBig> = (0..k)
                .map(|_| {
                    if next() % 4 == 0 {
                        UBig::ZERO
                    } else {
                        let x_words = next() as usize % 5;
                        let x = random_big(&mut next, x_words);
                        if next() % 5 == 0 { &x + &m * 2u32 } else { x }
                    }
                })
                .collect();
            check_batch(&m, &xs);
        }
    }
}
