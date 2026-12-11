"""The binary quadratic forms oracle — cross-checks the Rust forms module against a
definitional pure-Python enumeration and the class-group laws.

python-flint exposes no binary-quadratic-form surface, so the reference here is the
definition itself: the reduced primitive forms enumerated by the `(a, b)` scan (pure
Python from the same spec PARI's enumerator in `tests/data/forms_fixtures.gp` uses —
independent of the Rust loop by construction). Composition is judged by the laws it
must satisfy (identity, inverse, commutativity, powers, the ambiguous criterion) and
by the pinned PARI samples; its output is always a form of the same discriminant.

Run:  cd fuzz && pytest tests/test_forms_oracle.py -v --hypothesis-seed=0
"""

from math import gcd

import pytest

import dashu_fuzz as dp


def reduced_forms(d):
    """The primitive reduced forms of the discriminant d < 0, ascending by (a, b)."""
    n = -d
    out = []
    a = 1
    while 3 * a * a <= n:
        for b in range(-a + 1, a + 1):
            if (b - d) % 2 != 0:
                continue
            t = b * b + n
            if t % (4 * a) != 0:
                continue
            c = t // (4 * a)
            if c >= a and not (c == a and b < 0) and gcd(gcd(a, abs(b)), c) == 1:
                out.append((a, b, c))
        a += 1
    return out


def _is_squarefree(n):
    m, p = n, 2
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return False
        p += 1
    return True


def _is_fundamental(d):
    n = -d
    if n % 4 == 3:
        return _is_squarefree(n)
    if n % 4 == 0:
        m = n // 4
        return m % 4 in (1, 2) and _is_squarefree(m)
    return False


def test_class_numbers_match_the_python_enumeration():
    # Every discriminant |d| <= 300 (d ≡ 0, 1 (mod 4)), exhaustively.
    checked = 0
    for n in range(1, 301):
        if n % 4 not in (0, 3):
            continue
        d = -n
        got = [tuple(t) for t in dp.forms_reduced(d)]
        assert got == reduced_forms(d), f"d = {d}"
        checked += 1
    assert checked == 150
    # A stride of fundamental discriminants beyond, including the class-number-1
    # Heegner nine.
    for d in (-163, -67, -43, -19, -11, -8, -7, -4, -3, -307, -503, -763):
        assert [tuple(t) for t in dp.forms_reduced(d)] == reduced_forms(d), f"d = {d}"


def test_reduction_and_boundary_samples():
    # The PARI-pinned reduction: (13, 9, 2) of D = -23 reduces to (2, -1, 3).
    f = dp.QuadraticForm.from_parts(13, 9, 2)
    assert tuple(f.to_parts()) == (2, -1, 3)
    assert f.discriminant() == -23
    # Already-reduced triples stay.
    assert tuple(dp.QuadraticForm.from_parts(5, -2, 7).to_parts()) == (5, -2, 7)
    # The principal forms of both parities.
    assert tuple(dp.QuadraticForm.principal(-47).to_parts()) == (1, 1, 12)
    assert tuple(dp.QuadraticForm.principal(-8).to_parts()) == (1, 0, 2)
    # The |b| = a boundary twin (17, 17, 19) on D = -1003, kept with b = +a.
    forms = [tuple(t) for t in dp.forms_reduced(-1003)]
    assert (17, 17, 19) in forms and (17, -17, 19) not in forms


def test_compose_respects_the_class_group_laws():
    for d in (-23, -47, -84, -136, -1000):
        forms = [dp.QuadraticForm.from_parts(*t) for t in reduced_forms(d)]
        principal = dp.QuadraticForm.principal(d)
        h = len(forms)
        for f in forms:
            assert f.compose(principal) == f, f"d = {d}"
            assert f.inverse().compose(f) == principal, f"d = {d}"
            assert f.powi(h) == principal, f"d = {d}, f^h"
            a, b, c = f.to_parts()
            ambiguous = b == 0 or abs(b) == a or a == c
            assert (f.powi(2) == principal) == ambiguous, f"d = {d}, f = {f}"
            # powi against iterated composition on the first powers.
            acc = principal
            for k in range(1, min(h, 5) + 1):
                acc = acc.compose(f)
                assert f.powi(k) == acc, f"d = {d}, k = {k}"
        for f in forms:
            for g in forms:
                assert f.compose(g) == g.compose(f), f"d = {d}"


def test_pinned_composition_tables():
    # The PARI-pinned C₃ laws on D = -23.
    forms = [dp.QuadraticForm.from_parts(*t) for t in reduced_forms(-23)]
    g = forms[2]
    assert g.compose(g) == forms[1]
    assert g.compose(forms[1]) == forms[0]
    # The PARI-pinned C₅ laws on D = -47: (2, 1, 6) generates.
    forms47 = [dp.QuadraticForm.from_parts(*t) for t in reduced_forms(-47)]
    h = forms47[2]
    assert h.powi(2) == forms47[3]  # (3, -1, 4)
    assert h.powi(5) == dp.QuadraticForm.principal(-47)


def test_double_run_bit_identical():
    ds = [-n for n in list(range(3, 200, 4)) + list(range(4, 200, 4))]
    first = [dp.forms_reduced(d) for d in ds]
    second = [dp.forms_reduced(d) for d in ds]
    assert first == second


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
