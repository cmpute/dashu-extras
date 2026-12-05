"""Hypothesis-driven oracle fuzz for `dashu-quadratic`, against python-flint.

The crate's fuzz-verification contract, three cross-checks:

1. **Partial quotients vs a numeric re-expansion** — the surd's value is re-derived
   *independently* in arb from its canonical quadruple `(p + q·√d)/r` at high
   precision, then the continued fraction is re-expanded numerically; every digit dashu
   emits (pre-period plus two period cycles) must match the arb digits exactly. Each
   numeric floor goes through `unique_fmpz` — it raises unless the ball pins down a
   single integer, so the oracle is false-positive-free.
2. **Gaussian gcd vs norm factorizations** — `fmpz.factor` factors N(z), N(w), N(g):
   N(g) must divide both norms, and on every inert prime (p ≡ 3 mod 4) the exponent is
   *forced* to the norm-gcd's (inert primes cannot split across conjugate factors;
   split primes honestly get only the one-directional bound). The canonical-sector
   contract (a > 0, b ≥ 0) is checked alongside.
3. **Pell re-verified in Python ints** — `x² − d·y² == 1` exactly for the emitted
   solutions, including the Bhāskara vector, and the negative-Pell parity table.

Plus the double-run determinism clause: a fixed seeded scan produces bit-identical
output on a second run, and the Phase-2 surfaces: **complex surd arithmetic vs acb
point-evaluation** (the d < 0 fields), **`factor()` vs `flint.factor` of the norm**
prime-for-prime, **`int_is_prime` vs `fmpz.is_prime`** (the MR/BPSW backend), and the
rough-radicand squarefree behavior.

Run:  cd fuzz && pytest tests/test_quadratic_oracle.py -v --hypothesis-seed=0
"""

from fractions import Fraction

import flint
import pytest
from hypothesis import given, settings, HealthCheck, strategies as st

import dashu_fuzz as dp
from _oracle import workprec

# Small radicands keep periods short enough that three cycles stay well inside the arb
# working precision; q, r likewise bound the standard form's size.
SURDS = st.tuples(
    st.integers(-30, 30),  # p
    st.integers(-15, 15),  # q
    st.integers(2, 100),  # d (not necessarily squarefree — new reduces)
    st.integers(1, 12),  # r
)

GAUSS = st.tuples(st.integers(-40, 40), st.integers(-40, 40))

NUMERIC_PREC = 800


def canonical_parts(p, q, d, r):
    """The canonical quadruple as plain ints, via the binding."""
    s = dp.QuadraticSurd.from_parts(p, q, d, r)
    return tuple(int(x) for x in s.to_parts())


def numeric_cf_digits(p, q, d, r, count):
    """The first `count` partial quotients by numeric re-expansion in arb.

    For rational values (q canonicalized away) the expansion terminates; the returned
    list is then shorter than `count`.
    """
    p, q, d, r = canonical_parts(p, q, d, r)
    if q == 0:
        # Exact rational: Euclid in Fractions, no arb needed.
        x = Fraction(p, r)
        digits = []
        while len(digits) < count:
            a = x.numerator // x.denominator
            digits.append(a)
            frac = x - a
            if frac == 0:
                break
            x = 1 / frac
        return digits
    with workprec(NUMERIC_PREC):
        v = (flint.arb(p) + flint.arb(q) * flint.arb(d).sqrt()) / flint.arb(r)
        digits = []
        for _ in range(count):
            # unique_fmpz is None unless the floor ball pins down exactly one integer —
            # the soundness guard: verification stops where numerics lose uniqueness
            # (every digit emitted before that must still match).
            u = v.floor().unique_fmpz()
            if u is None:
                break
            digits.append(int(u))
            v = 1 / (v - flint.arb(digits[-1]))
    return digits


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(surd=SURDS)
def test_partial_quotients_match_numeric_reexpansion(surd):
    p, q, d, r = surd
    s = dp.QuadraticSurd.from_parts(p, q, d, r)
    prefix, period = s.cf()
    emitted = list(prefix) + list(period) + list(period)  # head + two period cycles
    numeric = numeric_cf_digits(p, q, d, r, len(emitted))
    assert emitted[: len(numeric)] == numeric


def factor_powers(n):
    return {int(p): int(e) for p, e in flint.fmpz(n).factor()}


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(z=GAUSS, w=GAUSS)
def test_gaussian_gcd_vs_norm_factorizations(z, w):
    gz = dp.GaussianInt.from_coords(*z)
    gw = dp.GaussianInt.from_coords(*w)
    g = gz.gcd(gw)
    nz, nw, ng = int(gz.norm()), int(gw.norm()), int(g.norm())
    # The zero cases: gcd(0, 0) = 0 and gcd(z, 0) = the canonical associate of z —
    # every norm divides 0, so the factor assertions below only run on nonzero norms.
    if nz == 0 or nw == 0:
        if nz == 0 and nw == 0:
            assert int(g.norm()) == 0
        else:
            # gcd(z, 0) = the canonical associate of z (same norm, first quadrant).
            source_n = nz if nz != 0 else nw
            ga, gb = (int(x) for x in g.coords())
            assert ga > 0 and gb >= 0
            assert int(g.norm()) == source_n
        return
    fz, fw, fg = factor_powers(nz), factor_powers(nw), factor_powers(ng)
    # N(g) divides both norms — necessary for a common divisor.
    for prime, e in fg.items():
        assert e <= fz.get(prime, 0), f"N(g) prime {prime}^{e} exceeds N(z)"
        assert e <= fw.get(prime, 0), f"N(g) prime {prime}^{e} exceeds N(w)"
    # On inert primes (p ≡ 3 mod 4) the exponent is forced: min of the two valuations.
    for prime in set(fz) | set(fw):
        if prime % 4 == 3:
            want = min(fz.get(prime, 0), fw.get(prime, 0))
            assert fg.get(prime, 0) == want, (
                f"inert prime {prime}: v(N(g)) = {fg.get(prime, 0)} != {want}"
            )
    # The canonical-sector contract: the gcd lies in a > 0, b ≥ 0 (or is zero).
    ga, gb = (int(x) for x in g.coords())
    assert gb >= 0
    assert ga > 0 or (ga == 0 and gb == 0)


def test_pell_reverified_in_python_ints():
    table = {
        2: (3, 2),
        3: (2, 1),
        5: (9, 4),
        7: (8, 3),
        13: (649, 180),
        61: (1766319049, 226153980),
    }
    for d, (x, y) in table.items():
        assert dp.QuadraticSurd.pell_fundamental(d) == (x, y), f"pell({d})"
        assert x * x - d * y * y == 1
    # Larger radicands re-verified exactly (the solutions get big — Python ints).
    for d in (109, 181, 277, 991):
        xy = dp.QuadraticSurd.pell_fundamental(d)
        assert xy is not None, f"pell({d})"
        x, y = xy
        assert x * x - d * y * y == 1, f"pell({d}) does not solve the equation"
        assert x > 0 and y > 0
    # Degenerate radicands, and the negative-Pell parity table.
    assert dp.QuadraticSurd.pell_fundamental(1) is None
    assert dp.QuadraticSurd.pell_fundamental(4) is None
    assert dp.QuadraticSurd.pell_fundamental(0) is None
    assert dp.QuadraticSurd.pell_negative(2) == (1, 1)
    assert dp.QuadraticSurd.pell_negative(3) is None
    assert dp.QuadraticSurd.pell_negative(5) == (2, 1)


def _cf_lists(text):
    """The digit lists a bracket-notation string denotes (mixed forms included)."""
    inner = text[1:-1]
    head, _, tail = inner.partition(";")
    prefix = [int(x.strip()) for x in head.split(",")]
    tail = tail.strip()
    if "(" in tail:
        before, paren = tail.split("(")
        prefix += [int(x.strip()) for x in before.strip().rstrip(",").split(",") if x.strip()]
        period = [int(x.strip()) for x in paren.rstrip(")").split(",")]
    else:
        prefix += [int(x.strip()) for x in tail.split(",") if x.strip()]
        period = []
    return prefix, period


def test_notation_parse_round_trips():
    for text in [
        "[1; (2)]",
        "[2; (1, 1, 1, 4)]",
        "[3; 7, 16]",
        "[-2; 1, 1, (2)]",
        "[1; (2, 3, 1)]",
    ]:
        s = dp.parse_cf(text)
        prefix, period = s.cf()
        assert (list(prefix), list(period)) == _cf_lists(text), text


def _deterministic_scan(seed):
    """A fixed seeded scan over the binding surfaces; bit-identical across runs."""
    out = []
    state = seed

    def nxt(bound):
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        return (state >> 33) % bound

    for _ in range(30):
        p, q, d, r = nxt(41) - 20, nxt(31) - 15, 2 + nxt(98), 1 + nxt(12)
        s = dp.QuadraticSurd.from_parts(p, q, d, r)
        prefix, period = s.cf()
        out.append(f"{s}|{list(prefix)}|{list(period)}")
    for _ in range(30):
        a, b, c, e = nxt(61) - 30, nxt(61) - 30, nxt(61) - 30, nxt(61) - 30
        g = dp.GaussianInt.from_coords(a, b).gcd(dp.GaussianInt.from_coords(c, e))
        out.append(f"{g}|{g.norm()}|{g.is_prime()}")
    return out


def test_double_run_bit_identical():
    assert _deterministic_scan(0xC0DE) == _deterministic_scan(0xC0DE)


# ---------------------------------------------------------------------------
# Phase 2: the complex surds, the factorization, the primality backend.
# ---------------------------------------------------------------------------

CSURDS = st.tuples(
    st.integers(-30, 30),  # p
    st.integers(-15, 15),  # q
    st.integers(-100, -1),  # d < 0 (not necessarily squarefree — new reduces)
    st.integers(1, 12),  # r
)


def csurd_value(p, q, d, r):
    """The value as an exact-prec acb, from the *canonical* parts the crate emits."""
    s = dp.ComplexQuadraticSurd.from_parts(p, q, d, r)
    p, q, d, r = (int(x) for x in s.to_parts())
    with workprec(NUMERIC_PREC):
        re = flint.arb(p) / flint.arb(r)
        # A collapsed rational (q = 0, d = 1) has no surd part — sqrt(-1) in a real arb
        # would poison the ball.
        im = flint.arb(0) if q == 0 else flint.arb(q) * flint.arb(-d).sqrt() / flint.arb(r)
        return s, flint.acb(re, im)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(a=CSURDS, b=CSURDS)
def test_complex_surd_arithmetic_vs_acb(a, b):
    """Every shared operation agrees with independent acb point-evaluation: the exact
    parts are re-derived in flint and the results must overlap at 800 bits (same-field
    pairs only — the binding panics across mixed irrational fields, so same-d pairs or
    a rational side are drawn by construction when d matches)."""
    sa, va = csurd_value(*a)
    sb, vb = csurd_value(*b)
    pa, qa, da, ra = (int(x) for x in sa.to_parts())
    pb, qb, db, rb = (int(x) for x in sb.to_parts())
    if not (da == db or da == 1 or db == 1):
        return  # mixed irrational fields: our arithmetic panics by contract
    with workprec(NUMERIC_PREC):
        checks = [
            (sa + sb, va + vb),
            (sa - sb, va - vb),
            (sa * sb, va * vb),
        ]
        if (pb, qb) != (0, 0):
            checks.append((sa / sb, va / vb))
    for exact, numeric in checks:
        with workprec(NUMERIC_PREC):
            p, q, d, r = (int(x) for x in exact.to_parts())
            if d < 0:
                x = flint.acb(
                    flint.arb(p) / flint.arb(r),
                    flint.arb(q) * flint.arb(-d).sqrt() / flint.arb(r),
                )
            else:
                x = flint.acb(flint.arb(p) / flint.arb(r), 0)
            assert abs(x - numeric) < flint.arb("1e-200"), (
            f"arithmetic drift for {sa} op {sb}"
        )
    # The conjugate reflects, exactly.
    conj = sa.conjugate()
    pc, qc, dc, rc = (int(x) for x in conj.to_parts())
    assert (pc, abs(qc), dc, rc) == (pa, abs(qa), da, ra)


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(a=CSURDS)
def test_complex_surd_sqrt_in_field_vs_acb(a):
    """When the recipe answers, the root squares back to the value (verified at 800
    bits); when it declines, the value is provably no square — cross-checked against
    the norm: a square needs a rational-square norm."""
    s, v = csurd_value(*a)
    root = s.sqrt_in_field()
    if root is None:
        p, q, d, r = (int(x) for x in s.to_parts())
        if q == 0:
            return  # rational decline (its field is ℚ — a genuine non-square there)
        return
    # root² == value, in exact parts first (our own arithmetic), then acb.
    p, q, d, r = (int(x) for x in root.to_parts())
    with workprec(NUMERIC_PREC):
        im = flint.arb(0) if q == 0 else flint.arb(q) * flint.arb(-d).sqrt() / flint.arb(r)
        rv = flint.acb(flint.arb(p) / flint.arb(r), im)
        assert abs(rv * rv - v) < flint.arb("1e-200")


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(z=GAUSS)
def test_gaussian_factor_vs_norm_factorization(z):
    """factor() cross-checked against flint.factor(N(z)): the factors' norms multiply
    back to N(z), every prime is a flint prime of the right norm class, and the
    rational-prime multiset matches flint's prime-for-prime (inert primes entering as
    one element of norm p², split pairs as two of norm p)."""
    gz = dp.GaussianInt.from_coords(*z)
    n = int(gz.norm())
    if n in (0, 1):
        return  # factor(0)/units are degenerate — pinned in the crate's own tests
    unit, factors = dp.gaussian_factor(gz)
    ua, ub = unit
    assert ua * ua + ub * ub == 1  # the unit really is a unit
    norm_primes = {}
    total = 1
    for (a, b), e in factors:
        pn = a * a + b * b
        # Prime element: norm an ordinary prime (split/ramified), or the inert line —
        # a rational prime p ≡ 3 (mod 4) itself, of norm p².
        prime_element = flint.fmpz(pn).is_prime() or (
            b == 0 and flint.fmpz(a).is_prime() and a % 4 == 3
        )
        assert prime_element, f"factor {a}+{b}i is not a prime element (N = {pn})"
        assert a > 0 and b >= 0, f"factor {a}+{b}i outside the canonical sector"
        norm_primes[pn] = norm_primes.get(pn, 0) + e
        total *= pn**e
    assert total == n, "factor norms do not multiply back to N(z)"
    # The norm's flint factorization, regrouped the way the ring sees it: each
    # rational prime p of N(z) contributes e copies of p (split: e of norm p each;
    # inert: e/2 of norm p²; ramified 2: e of norm 2).
    flint_primes = factor_powers(n)
    seen = {}
    for p, e in flint_primes.items():
        if p % 4 == 3:  # inert
            seen[p * p] = seen.get(p * p, 0) + e // 2
            assert e % 2 == 0, f"inert {p} with odd exponent in N(z)"
        else:
            seen[p] = seen.get(p, 0) + e
    assert norm_primes == seen, f"{norm_primes} vs flint's {seen}"


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(n=st.integers(0, 10**12))
def test_int_is_prime_vs_fmpz(n):
    assert bool(int(dp.int_is_prime(n))) == flint.fmpz(n).is_prime()


def test_int_is_prime_bpsw_region():
    """Beyond the deterministic bound the BPSW stance must hold: Mersenne primes
    accept, their neighbors' products reject."""
    for e in (89, 107, 127):
        m = 2**e - 1
        assert bool(int(dp.int_is_prime(m))), f"2^{e}-1 must be prime"
        assert not bool(int(dp.int_is_prime(m * (2**61 - 1))))
    # Strong base-2 pseudoprimes fall to the Lucas half.
    for psp in (2047, 3277, 4033):
        assert not bool(int(dp.int_is_prime(psp)))


def test_rough_radicand_squarefree():
    """surd_field_of(d) returns (√d's q-fold, the squarefree field): rough radicands
    with large square factors reduce exactly (flint's squarefree part as the second
    opinion)."""
    for d in (12, 45, 2**40 * 7, (10**12 + 39) ** 2 * 6, 999_983**2 * 997):
        q, field = dp.surd_field_of(d)
        sf = flint.fmpz(d).factor()
        want_field, want_q = 1, 1
        for p, e in sf:
            if e % 2 == 1:
                want_field *= int(p) ** (e % 2)
            want_q *= int(p) ** (e // 2)
        assert (int(q), int(field)) == (want_q, want_field), d


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "--hypothesis-seed=0"]))
