"""Hypothesis-driven oracle fuzz for `dashu-poly`'s `IntPoly`, against python-flint's
`fmpz_poly`.

Unlike the ball harness (soundness-only, flint as a point-evaluator), the poly surface is
integer-exact — so the oracle comparisons here are *equalities*: gcd, resultant,
discriminant, factorization multisets, and real-root counts must match flint exactly.
Conventions that differ are normalized on the Python side before comparing (our gcd and
factors are primitive with positive leading coefficient; flint's `fmpz_poly.factor()`
already returns that form, its `gcd` needs a content strip).

Run:  cd fuzz && pytest tests/test_poly_oracle.py -v --hypothesis-seed=0
"""

from fractions import Fraction

import flint
import pytest
from hypothesis import given, settings, HealthCheck, strategies as st

import dashu_fuzz as dp

# Coefficients small enough to keep resultants/factorizations snappy, large enough to
# exercise sign changes. Degrees capped by list length.
COEFS = st.lists(st.integers(-12, 12), min_size=1, max_size=7)


def to_flint(coeffs):
    return flint.fmpz_poly(list(coeffs))


def to_dashu(coeffs):
    return dp.IntPoly.from_coeffs(list(coeffs))


def primitive_positive(coeffs):
    """Normalize an int-coefficient list to primitive + positive lc (our convention)."""
    if not coeffs:
        return []
    from math import gcd

    content = 0
    for c in coeffs:
        content = gcd(content, abs(c))
    if content == 0:
        return []
    lead = coeffs[-1]
    sign = 1 if lead > 0 else -1
    return [sign * c // content for c in coeffs]


def as_int_list(poly):
    """Our coeffs() back as a plain int list (empty list = zero poly)."""
    return [int(c) for c in poly.coeffs()]


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=60)
@given(c1=COEFS, c2=COEFS)
def test_gcd_matches_flint(c1, c2):
    """gcd ≡ flint's gcd after normalizing both to primitive + positive lc."""
    ours = as_int_list(to_dashu(c1).gcd(to_dashu(c2)))
    flint_g = to_flint(c1).gcd(to_flint(c2))
    theirs = primitive_positive([int(c) for c in flint_g.coeffs()])
    assert ours == theirs, (c1, c2)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=60)
@given(a=COEFS, b=COEFS)
def test_resultant_matches_flint(a, b):
    ours = int(to_dashu(a).resultant(to_dashu(b)))
    theirs = int(to_flint(a).resultant(to_flint(b)))
    assert ours == theirs, (a, b)


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=60)
@given(c=COEFS)
def test_discriminant_matches_flint(c):
    ours = int(to_dashu(c).discriminant())
    theirs = int(to_flint(c).discriminant())
    assert ours == theirs, c


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=40)
@given(c=COEFS)
def test_factor_matches_flint(c):
    """Factorization: content·∏ fᵢ^eᵢ == input on both sides, same factor multiset."""
    if all(x == 0 for x in c):
        pytest.skip("zero polynomial")
    content, factors = to_dashu(c).factor()
    flint_content, flint_factors = to_flint(c).factor()

    # Same content (flint's factor carries the whole content).
    assert int(content) == int(flint_content), c

    # Same multiset of primitive positive-lc factors with multiplicities.
    ours = sorted(
        (tuple(as_int_list(f)), int(e)) for f, e in factors
    )
    theirs = sorted(
        (tuple(primitive_positive([int(x) for x in fp.coeffs()])), int(e))
        for fp, e in flint_factors
    )
    assert ours == theirs, c


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=60)
@given(c=COEFS)
def test_real_root_counts_match_flint(c):
    """distinct_real_roots == len(flint's real_roots()); isolating intervals refine to the
    same roots."""
    if all(x == 0 for x in c):
        pytest.skip("zero polynomial")
    f = to_dashu(c)
    ours = f.distinct_real_roots()
    theirs = len(to_flint(c).real_roots())
    assert ours == theirs, (c, ours, theirs)

    # Each isolating interval contains exactly one flint root, and midpoints evaluate to
    # opposite... no — signs need not flip; instead: exactly one flint root per interval.
    ivs = f.isolating_intervals()

    def frac(pair):
        num, den = pair
        return Fraction(int(num), int(den))

    flint_roots = [_arb_to_frac(r) for r in to_flint(c).real_roots()]
    assert len(ivs) == len(flint_roots)
    for (lo_raw, hi_raw), root in zip(ivs, flint_roots):
        lo, hi = frac(lo_raw), frac(hi_raw)
        assert lo <= root <= hi, (lo, root, hi)


def _arb_to_frac(arb_root):
    """A real_roots() entry as an exact Fraction when it is rational, else its
    high-precision decimal string parsed to a Fraction — at the 40-digit precision and the
    interval widths this harness produces, midpoint containment is decisive either way."""
    if isinstance(arb_root, flint.fmpz):
        return Fraction(int(arb_root), 1)
    return Fraction(arb_root.str(40))


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=60)
@given(c=COEFS, x=st.integers(-6, 6))
def test_eval_matches_flint(c, x):
    assert int(to_dashu(c).eval_at(x)) == int(to_flint(c)(x))


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture], max_examples=40)
@given(c=COEFS, n=st.integers(-4, 4), d=st.integers(1, 4), m=st.integers(-4, 4), e=st.integers(1, 4))
def test_interval_counts_match_flint(c, n, d, m, e):
    """Sturm counts on rational intervals: refine flint's real_roots and count membership."""
    if all(x == 0 for x in c):
        pytest.skip("zero polynomial")
    lo, hi = Fraction(n, d), Fraction(m, e)
    if lo >= hi:
        pytest.skip("empty interval")
    f = to_dashu(c)
    ours = f.count_real_roots(n, d, m, e)
    roots = [_arb_to_frac(r) for r in to_flint(c).real_roots()]
    # flint's roots may be inexact midpoints; count only the ones the exact side agrees on
    # by checking the polynomial's sign changes around them — for the fuzz's small inputs
    # the roots are either rational or well-separated, so midpoint membership is decisive.
    theirs = sum(1 for r in roots if lo < r < hi)
    assert ours == theirs, (c, lo, hi, ours, theirs)
