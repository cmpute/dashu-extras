"""Hypothesis-driven oracle fuzz for `dashu-ntheory`, against python-flint.

The crate's fuzz-verification contract, three cross-checks:

1. **`is_probable_prime` vs `fmpz.is_prime`** — the oracle's own verdict, on seeded streams
   that span the three tiers: the 32-bit and the 64-bit deterministic ranges, their common
   boundary, and BPSW's. The BPSW tier is fed the shapes that stress each half: true
   primes (located by the oracle), semiprimes and squares of large primes, and Carmichael
   numbers, which fool every Fermat test.
2. **`factor` vs `fmpz.factor`** — prime-for-prime, exponent-for-exponent, ascending — and
   its three engines on their own: `factor_td` on smooth numbers, `factor_rho` on the rho
   regime, `factor_siqs` on semiprimes of two large primes (the sieve's regime).
3. **`squarefree_part` vs the oracle's squarefree regrouping** — `d0` the product of the
   primes of odd exponent, `f` the rest.

Plus the double-run determinism clause, and the BPSW pins that traveled here from the
quadratic oracle with the primality binding.

Run:  cd fuzz && pytest tests/test_ntheory_oracle.py -v --hypothesis-seed=0
"""

import flint
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import dashu_fuzz as dp

SLOW = dict(deadline=None, suppress_health_check=[HealthCheck.too_slow])


def is_prime(n):
    return flint.fmpz(n).is_prime()


def factor_powers(n):
    return {int(p): int(e) for p, e in flint.fmpz(n).factor()}


def next_prime(n):
    """The first prime at least `n`, by the oracle's own verdict."""
    n = max(int(n), 2)
    while not is_prime(n):
        n += 1
    return n


# ---------------------------------------------------------------------------
# 1. Primality: the three tiers.
# ---------------------------------------------------------------------------


@settings(max_examples=200, **SLOW)
@given(n=st.integers(0, 2**32 - 1))
def test_primality_through_32_bits(n):
    """The whole 32-bit tier: bases 2, 7, 61 are a proving set here."""
    assert dp.is_probable_prime(n) == is_prime(n)


@settings(max_examples=200, **SLOW)
@given(n=st.integers(2**32, 2**64 - 1))
def test_primality_through_64_bits(n):
    """The seven-base tier."""
    assert dp.is_probable_prime(n) == is_prime(n)


@settings(max_examples=60, **SLOW)
@given(n=st.integers(0, 2**20))
def test_primality_at_the_tier_boundary(n):
    """Around 2^32, where the proving set changes: the three 32-bit bases stop sufficing
    at 4 759 123 141."""
    for k in (2**32 - n, 2**32 + n):
        assert dp.is_probable_prime(k) == is_prime(k), k


@settings(max_examples=60, **SLOW)
@given(n=st.integers(0, 2**20))
def test_primality_at_the_deterministic_boundary(n):
    """Around 2^64, where the proven range ends and BPSW's begins."""
    for k in (2**64 - n, 2**64 + n):
        assert dp.is_probable_prime(k) == is_prime(k), k


@settings(max_examples=100, **SLOW)
@given(k=st.integers(2**63, 2**200))
def test_bpsw_on_random_odd(k):
    n = 2 * k + 1
    assert dp.is_probable_prime(n) == is_prime(n), n


@settings(max_examples=25, **SLOW)
@given(k=st.integers(2**32, 2**160))
def test_bpsw_accepts_true_primes(k):
    """Primes located by the oracle — every one must be accepted: the Lucas ladder and the
    strong condition on true primes, from 64 to 161 bits."""
    p = next_prime(2 * k + 1)
    assert is_prime(p)
    assert dp.is_probable_prime(p), p


@settings(max_examples=25, **SLOW)
@given(a=st.integers(2**32, 2**100), b=st.integers(2**32, 2**100))
def test_bpsw_rejects_products_and_squares(a, b):
    """Semiprimes and squares of large primes are composites the BPSW path must reject."""
    p, q = next_prime(2 * a + 1), next_prime(2 * b + 1)
    for n in (p * q, p * p):
        assert not is_prime(n)
        assert not dp.is_probable_prime(n), n


def test_bpsw_pins():
    """Mersenne primes accept, their products reject, the strong base-2 pseudoprimes fall
    to the Lucas half, and the least common strong pseudoprime to the three 32-bit bases —
    just above 2^32 — is caught by the seven-base tier."""
    for e in (89, 107, 127):
        m = 2**e - 1
        assert dp.is_probable_prime(m), f"2^{e}-1 must be prime"
        assert not dp.is_probable_prime(m * (2**61 - 1))
    for psp in (2047, 3277, 4033):
        assert not dp.is_probable_prime(psp)
    assert not dp.is_probable_prime(4_759_123_141)
    assert not dp.is_probable_prime(3_215_031_751)
    # The edges of the proven range.
    assert dp.is_probable_prime(2**32 - 5) and dp.is_probable_prime(2**64 - 59)
    assert not dp.is_probable_prime(2**32) and not dp.is_probable_prime(2**64)


def _carmichael(m):
    # Chernick's form: a Carmichael number whenever the three factors are prime.
    return (6 * m + 1) * (12 * m + 1) * (18 * m + 1)


def test_carmichael_numbers_reject():
    """Carmichael numbers fool every Fermat test to a base coprime to them; two small ones
    and one beyond 64 bits are all rejected."""
    for m, n in ((1, 1729), (6, 294409)):
        assert _carmichael(m) == n and not is_prime(n)
        assert not dp.is_probable_prime(n), n
    m = 10**6
    while not all(is_prime(x) for x in (6 * m + 1, 12 * m + 1, 18 * m + 1)):
        m += 1
    n = _carmichael(m)
    assert n > 2**64 and not is_prime(n)
    assert not dp.is_probable_prime(n), n


# ---------------------------------------------------------------------------
# 2. factor
# ---------------------------------------------------------------------------


@settings(max_examples=80, **SLOW)
@given(
    a=st.integers(1, 10**7),
    b=st.integers(1, 10**9),
    c=st.integers(1, 10**5),
    e=st.integers(0, 5),
)
def test_factor_vs_fmpz(a, b, c, e):
    """Products of rho-sized factors with a pure power in the mix: the prime multiset and
    every exponent match the oracle's, and the primes come out ascending."""
    n = a * b * c**e
    factors = [(int(p), int(x)) for p, x in dp.factor(n)]
    assert dict(factors) == factor_powers(n), n
    assert [p for p, _ in factors] == sorted(p for p, _ in factors), "not ascending"


def test_factor_fixed_shapes():
    """The work stack's shapes: a prime certified in the BPSW tier, a semiprime with one
    rho-sized factor and one BPSW-sized, a pure prime power split as squares all the way
    down, and the degenerate inputs."""
    assert dp.factor(1) == []
    big = next_prime(10**30)
    small = 999_999_999_989
    assert is_prime(small)
    p = 1_000_000_007
    for n in (big, small * big, p**8, 2**40 * 3 * 5 * big, 97):
        factors = [(int(x), int(e)) for x, e in dp.factor(n)]
        assert dict(factors) == factor_powers(n), n


# ---------------------------------------------------------------------------
# 2b. The engines on their own.
# ---------------------------------------------------------------------------

SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
                73, 79, 83, 89, 97)


def check_factors(fn, n):
    factors = [(int(p), int(x)) for p, x in fn(n)]
    assert dict(factors) == factor_powers(n), n
    assert [p for p, _ in factors] == sorted(p for p, _ in factors), "not ascending"


@settings(max_examples=60, **SLOW)
@given(e=st.lists(st.integers(0, 40), min_size=25, max_size=25), c=st.integers(1, 10**6))
def test_factor_td_vs_fmpz(e, c):
    """97-smooth numbers — trial division's regime — times a cofactor small enough that the
    engine still finishes: the prime multiset and every exponent match the oracle's."""
    n = c
    for p, k in zip(SMALL_PRIMES, e):
        n *= p**k
    check_factors(dp.factor_td, n)


@settings(max_examples=60, **SLOW)
@given(
    a=st.integers(1, 10**7),
    b=st.integers(1, 10**9),
    c=st.integers(1, 10**5),
    e=st.integers(0, 5),
)
def test_factor_rho_vs_fmpz(a, b, c, e):
    """The rho regime — factors up to ten digits — with a pure power in the mix."""
    check_factors(dp.factor_rho, a * b * c**e)


@settings(max_examples=12, **SLOW)
@given(
    a=st.integers(10**11, 10**13),
    b=st.integers(10**11, 10**13),
    c=st.integers(1, 10**4),
    e=st.integers(0, 3),
)
def test_factor_siqs_vs_fmpz(a, b, c, e):
    """Semiprimes of two 12–13-digit primes — the sieve's regime — with a smooth factor in
    the mix."""
    n = next_prime(a) * next_prime(b) * c**e
    check_factors(dp.factor_siqs, n)


def test_factor_siqs_fixed_shapes():
    """Twin primes of 12, 14 and 15 digits per side (the last one past the size where `factor`
    hands over to the sieve), and the degenerate inputs."""
    for half in (10**12, 10**14, 10**15):
        p = next_prime(half)
        n = p * next_prime(p + 1)
        assert not is_prime(n)
        check_factors(dp.factor_siqs, n)
    assert dp.factor_siqs(1) == []
    assert dp.factor_siqs(97) == [(97, 1)]
    assert dp.factor_siqs(2**20) == [(2, 20)]
    assert dp.factor_siqs(101**3) == [(101, 3)]


# ---------------------------------------------------------------------------
# 3. squarefree_part
# ---------------------------------------------------------------------------


def squarefree_regroup(n):
    """`(d0, f)` regrouped from the oracle's factorization."""
    d0, f = 1, 1
    for p, e in factor_powers(n).items():
        d0 *= p ** (e % 2)
        f *= p ** (e // 2)
    return d0, f


@settings(max_examples=80, **SLOW)
@given(
    a=st.integers(1, 10**7),
    b=st.integers(1, 10**9),
    c=st.integers(1, 10**4),
    e=st.integers(0, 6),
)
def test_squarefree_part_vs_fmpz(a, b, c, e):
    n = a**2 * b * c**e
    d0, f = dp.squarefree_part(n)
    assert (int(d0), int(f)) == squarefree_regroup(n), n
    assert f * f * d0 == n


def test_squarefree_part_fixed_shapes():
    """The three phases: a prime survives intact; the continued-fraction round trip — a
    large square factor times a smooth kernel — completes in closed form; a genuinely
    rough residue falls to the factoring backend."""
    for d in (1, 4, 12, 45, 1000003, 2**40 * 7, (10**12 + 39) ** 2 * 6, 999_983**2 * 997):
        d0, f = dp.squarefree_part(d)
        assert (int(d0), int(f)) == squarefree_regroup(d), d


# ---------------------------------------------------------------------------
# Determinism.
# ---------------------------------------------------------------------------


def _deterministic_scan(seed):
    """A fixed seeded scan over the three surfaces; bit-identical across runs."""
    out = []
    state = seed

    def nxt(bound):
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return (state >> 11) % bound

    for _ in range(20):
        out.append(dp.is_probable_prime(2**64 + 2 * nxt(2**70) + 1))
        out.append(dp.factor(10 + nxt(10**12)))
        out.append(dp.factor_rho(10 + nxt(10**12)))
        out.append(dp.factor_td(2 ** nxt(64) * 3 ** nxt(40)))
        out.append(dp.squarefree_part(10 + nxt(10**14)))
    for _ in range(5):
        # A guaranteed composite in the sieve's regime: 101·103 times a large odd number.
        out.append(dp.factor_siqs(101 * 103 * (10**13 + 2 * nxt(10**13) + 1)))
    return out


def test_double_run_bit_identical():
    assert _deterministic_scan(0xC0DE) == _deterministic_scan(0xC0DE)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "--hypothesis-seed=0"]))
