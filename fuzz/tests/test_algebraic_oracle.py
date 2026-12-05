"""Hypothesis-driven oracle fuzz for `dashu-algebraic`'s `RealAlgebraic`, against
python-flint.

Three cross-checks per value (the crates' fuzz-verification contract):

1. **Minpoly irreducibility** — flint factors the minimal polynomial; it must come back
   as a single irreducible factor (primitive, positive lc — our canonical form).
2. **Ball self-certification** — flint point-evaluates the minpoly at high precision at
   a point of the value's isolating interval; tight enclosure of 0 means the (value,
   minpoly) pair is consistent.
3. **Exact-ordering agreement** — on pairs of values, our exact `cmp` must agree with
   flint's numeric comparison whenever the numeric one is conclusive (intervals
   disjoint at evaluation precision).

Plus exact-identity batteries (no flint needed): `(a+b)−b == a`, `(a·b)/b == a`,
`(a^(1/q))^q == a`, the known-value table, and the appendix example end-to-end.

Run:  cd fuzz && pytest tests/test_algebraic_oracle.py -v --hypothesis-seed=0
"""

from fractions import Fraction

import flint
import pytest
from hypothesis import given, settings, HealthCheck, strategies as st

import dashu_fuzz as dp

# Small coefficients keep resultants/factorizations snappy; degrees 2..=5 exercise the
# engine's identify loop without exploding it.
COEFS = st.lists(st.integers(-9, 9), min_size=3, max_size=6)


def poly_of(coeffs):
    return dp.IntPoly.from_coeffs(coeffs)


def flint_poly(p):
    return flint.fmpz_poly(p.coeffs())


# The identity battery runs the *engine* per example (resultant → factor →
# identify), whose cost grows brutally with operand degree — a degree-5 pair with
# powi(±4) reaches degree-100 resultants and minutes per example. The oracle's job
# here is differential coverage of the binding semantics, so it draws light
# operands; the exhaustive heavy identities live in the Rust test suite.
SMALL_COEFS = st.lists(st.integers(-6, 6), min_size=3, max_size=4)


@st.composite
def simple_values(draw):
    """A root of a small random polynomial (degree 2..3)."""
    coeffs = draw(SMALL_COEFS)
    if coeffs[-1] == 0:
        coeffs[-1] = 1
    poly = poly_of(coeffs)
    n_roots = poly.distinct_real_roots()
    if n_roots == 0:
        return None
    k = draw(st.integers(0, n_roots - 1))
    return dp.RealAlgebraic.root_of(poly, k)


def interval_midpoint_radius(value):
    """The value's isolating interval as a flint arb ball — the union of the two
    exact endpoint balls (a midpoint-plus-radius *sum* would collapse: exact arbs
    add exactly, so −3/4 + 3/4 is the point 0 — the first real oracle run caught
    exactly that).
    """
    (lo_n, lo_d), (hi_n, hi_d) = value.interval()
    lo = Fraction(lo_n, lo_d)
    hi = Fraction(hi_n, hi_d)
    return flint.arb(f"{lo.numerator}/{lo.denominator}").union(
        flint.arb(f"{hi.numerator}/{hi.denominator}")
    )


@st.composite
def algebraic_values(draw):
    """A root of a seeded random polynomial (irreducible or not)."""
    coeffs = draw(COEFS)
    if coeffs[-1] == 0:
        coeffs[-1] = 1
    poly = poly_of(coeffs)
    n_roots = poly.distinct_real_roots()
    if n_roots == 0:
        return None
    k = draw(st.integers(0, n_roots - 1))
    return dp.RealAlgebraic.root_of(poly, k)


def flint_point_eval(poly, arb_point, prec_extra=120):
    """flint's tight enclosure of poly(point) — the point-evaluator oracle."""
    with flint.ctx.extraprec(prec_extra):
        fp = flint_poly(poly)
        acc = flint.arb(0)
        for c in reversed(fp.coeffs()):
            acc = acc * arb_point + c
        return acc


values = st.lists(algebraic_values(), min_size=1, max_size=4).filter(
    lambda vs: all(v is not None for v in vs)
)


class TestSelfCertification:
    @given(values)
    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_minpoly_irreducible_and_certified(self, vs):
        for v in vs:
            mp = v.minpoly()
            # flint must factor our canonical minpoly into exactly itself.
            content, factors = flint_poly(mp).factor()
            assert len(factors) == 1, f"minpoly reducible: {mp.coeffs()} -> {factors}"
            (f, e), = factors
            assert e == 1
            assert f.coeffs() == mp.coeffs()
            # The value's interval ball must make the minpoly (nearly) vanish.
            ev = flint_point_eval(mp, interval_midpoint_radius(v))
            assert abs(ev) < 1e-20 or ev.contains(0), f"certification failed: {ev}"

    @given(values)
    @settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_decimal_prefix_matches_flint(self, vs):
        for v in vs:
            s = v.to_string_prec(12)
            approx = flint.arb(s)
            # The shown prefix is a proven *enclosure prefix* of the true value
            # (within 1e-12 of it), and the true value lies in the interval ball —
            # so adjoining the prefix to the ball must barely widen it. (A point
            # minus the ball *set* would upper-bound at the far edge, which even
            # a correct prefix exceeds on a wide interval — the first run's
            # counterexample was −1/√2 with interval [−3/2, 0].)
            ball = interval_midpoint_radius(v)
            with flint.ctx.extraprec(100):
                widened = ball.union(approx)
                # FLINT's radius (mag_t) carries a 30-bit mantissa: even a
                # contained point bumps it by one mag-ulp (~2^-29 relative), so
                # the tolerance is relative, far above both that and the prefix's
                # own 1e-12 offset.
                growth = (widened.rad() - ball.rad()).abs_upper()
                assert growth <= ball.rad() * flint.arb("1e-6") + flint.arb("1e-12"), (
                    f"prefix {s} disagrees with interval {ball}"
                )


class TestOrdering:
    @given(values)
    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_exact_cmp_agrees_with_numeric(self, vs):
        for i, a in enumerate(vs):
            for b in vs[i:]:
                exact = a.cmp(b)
                if exact == 0:
                    continue
                # numeric decision: intervals refined enough to be disjoint at f64 scale
                ai = a.interval()
                bi = b.interval()
                a_mid = (Fraction(*ai[0]) + Fraction(*ai[1])) / 2
                b_mid = (Fraction(*bi[0]) + Fraction(*bi[1])) / 2
                a_w = (Fraction(*ai[1]) - Fraction(*ai[0])) / 2
                b_w = (Fraction(*bi[1]) - Fraction(*bi[0])) / 2
                gap = abs(a_mid - b_mid)
                if gap > (a_w + b_w):  # conclusive midpoint comparison
                    numeric = -1 if a_mid < b_mid else 1
                    assert exact == numeric, f"{a!r} vs {b!r}: {exact} != {numeric}"

    @given(values)
    @settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_sorting_is_consistent(self, vs):
        s = sorted([v for v in vs if v is not None], key=cmp_key)
        for i in range(len(s) - 1):
            # nondecreasing; equal neighbors are legitimate duplicates (hypothesis
            # draws the same root twice), the sort itself must never invert.
            assert s[i].cmp(s[i + 1]) != 1


def cmp_key(v):
    import functools

    class K:
        def __init__(self, v):
            self.v = v

        def __lt__(self, other):
            return self.v.cmp(other.v) == -1

        def __eq__(self, other):
            return self.v.cmp(other.v) == 0

    return K(v)


class TestExactIdentities:
    @given(st.lists(simple_values(), min_size=1, max_size=2).filter(
              lambda vs: all(v is not None for v in vs)),
           st.integers(-2, 2))
    @settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_add_sub_round_trip(self, vs, power):
        if not vs:
            return
        a = vs[0]
        b = vs[-1] if len(vs) > 1 else dp.RealAlgebraic.from_int(2)
        b_is_zero = b.is_rational() and b.to_integer_floor() == 0
        if power != 0 and not (b_is_zero and power < 0):
            # powi's documented contract: a negative power of zero reciprocates
            # and panics — the oracle skips that input, it is not a value bug.
            b = b.powi(power)
        if b.is_rational() and b.to_integer_floor() == 0 and b.degree() == 1:
            # zero divisor/b operand: still fine for +/−, skip the division
            assert (a.add(b)).sub(b).cmp(a) == 0
            return
        assert (a.add(b)).sub(b).cmp(a) == 0
        if not (b.is_rational() and b.to_integer_floor() == 0):
            assert (a.mul(b)).div(b).cmp(a) == 0

    @given(st.lists(simple_values(), min_size=1, max_size=2).filter(
              lambda vs: all(v is not None for v in vs)),
           st.sampled_from([2, 3]))
    @settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_nth_root_round_trip(self, vs, q):
        for v in vs:
            r = v.nth_root(q)
            if r is None:
                continue
            assert r.powi(q).cmp(v) == 0

    @given(st.lists(simple_values(), min_size=2, max_size=2).filter(
              lambda vs: all(v is not None for v in vs)))
    @settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_remainder_bounded(self, vs):
        if len(vs) < 2:
            return
        a, b = vs[0], vs[1]
        if b.is_rational() and b.to_integer_floor() == 0 and b.degree() == 1:
            return
        r = a.rem(b)
        # |r| < |b|: compare against ±|b| exactly
        assert r.cmp(b.abs()) == -1
        assert r.cmp(b.abs().neg()) == 1


class TestKnownValues:
    def test_appendix_example_end_to_end(self):
        Number = dp.RealAlgebraic
        two = Number.from_int(2)
        assert two.is_rational()

        one_half = two.recip()
        assert one_half.is_rational()

        root = two.nth_root(4)
        assert root.cmp(Number.from_int(3)) == -1
        assert root.cmp(Number.from_int(2)) == -1
        assert root.cmp(Number.from_int(1)) == 1

        remainder = root.rem(one_half)
        assert remainder.cmp(root.sub(Number.from_int(1))) == 0

        assert not root.is_rational()
        assert root.powi(4).cmp(two) == 0

        scale = Number.from_int(10).powi(30)
        digits = root.mul(scale).to_integer_floor()  # 2^(1/4) > 0: trunc == floor
        assert digits == 1189207115002721066717499970560

        other_number = root.add(two.nth_root(2))
        assert other_number.minpoly().coeffs() == [2, -8, -4, 0, 1]

        really_big = Number.from_int(100_000_000_000).powi(20).add(Number.from_int(23))
        assert really_big.to_integer_floor() == int("1" + "0" * 218 + "23")

    def test_classic_minpolys(self):
        Number = dp.RealAlgebraic
        two = Number.from_int(2)
        sqrt2 = two.nth_root(2)
        assert sqrt2.minpoly().coeffs() == [-2, 0, 1]
        root4 = two.nth_root(4)
        assert root4.mul(root4).cmp(sqrt2) == 0
        sum_poly = root4.add(sqrt2).minpoly()
        assert sum_poly.coeffs() == [2, -8, -4, 0, 1]
        # flint agreement on the quartic.
        content, factors = flint.fmpz_poly([2, -8, -4, 0, 1]).factor()
        assert len(factors) == 1


# ---------------------------------------------------------------------------
# ComplexAlgebraic — the Phase 2 oracle (Stage C8).
# ---------------------------------------------------------------------------


def rect_midpoint_radius(value):
    """The value's isolating rectangle as a flint acb ball."""
    (a_n, a_d), (b_n, b_d), (c_n, c_d), (d_n, d_d) = value.rectangle()
    re_lo, re_hi = Fraction(a_n, a_d), Fraction(b_n, b_d)
    im_lo, im_hi = Fraction(c_n, c_d), Fraction(d_n, d_d)
    def axis(lo, hi):
        # The union of the exact endpoint balls (an exact sum would collapse).
        return flint.arb(f"{lo.numerator}/{lo.denominator}").union(
            flint.arb(f"{hi.numerator}/{hi.denominator}")
        )
    return flint.acb(axis(re_lo, re_hi), axis(im_lo, im_hi))


def flint_point_eval_acb(poly, acb_point, prec_extra=120):
    with flint.ctx.extraprec(prec_extra):
        fp = flint_poly(poly)
        acc = flint.acb(0)
        for c in reversed(fp.coeffs()):
            acc = acc * acb_point + c
        return acc


@st.composite
def complex_values(draw):
    """A complex root (lex index) of a seeded random polynomial."""
    coeffs = draw(COEFS)
    if coeffs[-1] == 0:
        coeffs[-1] = 1
    poly = poly_of(coeffs)
    # complex roots: deg-many distinct values, multiplicity aside
    k = draw(st.integers(0, len(coeffs) - 2))
    return dp.ComplexAlgebraic.root_of(poly, k)


complexes = st.lists(complex_values(), min_size=1, max_size=3)

# re()/im() ride the subresultant projection chain (the former naive pseudo-PRS
# multiples were minutes-long on *some* quartic draws, observed live under seed
# 31337 — the sweep was capped at cubics; the subresultant rewrite lifted that).
LOW_COEFS = st.lists(st.integers(-6, 6), min_size=3, max_size=5)


@st.composite
def low_complex_values(draw):
    """A complex root (lex index) of a small random polynomial (degree 2..3)."""
    coeffs = draw(LOW_COEFS)
    if coeffs[-1] == 0:
        coeffs[-1] = 1
    k = draw(st.integers(0, len(coeffs) - 2))
    return dp.ComplexAlgebraic.root_of(poly_of(coeffs), k)


low_complexes = (
    st.lists(low_complex_values(), min_size=1, max_size=2)
    .filter(lambda vs: all(v is not None for v in vs))
)


class TestComplexOracle:
    @given(complexes)
    @settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_minpoly_irreducible_and_certified(self, vs):
        for v in vs:
            mp = v.minpoly()
            content, factors = flint_poly(mp).factor()
            assert len(factors) == 1, f"minpoly reducible: {mp.coeffs()} -> {factors}"
            (f, e), = factors
            assert e == 1
            # The rectangle ball must make the minpoly vanish.
            ev = flint_point_eval_acb(mp, rect_midpoint_radius(v))
            assert ev.contains(0), f"certification failed: {ev}"

    @given(low_complexes)
    @settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    def test_parts_and_abs_match_acb(self, vs):
        # re()/im()/abs() ride projection resultants — heavy on random quintics —
        # so the draws are few; the Rust suite owns the exhaustive part checks.
        for v in vs:
            v = v.refine(80)
            z = rect_midpoint_radius(v)
            re_b, im_b = z.real, z.imag
            re_v = flint.arb(v.re().to_string_prec(15))
            im_v = flint.arb(v.im().to_string_prec(15))
            # |part − axis ball| as *sets*: the part's prefix (within 1e-15 of the
            # exact part, which lies in the axis interval) must barely widen it.
            for approx, axis_ball in ((re_v, re_b), (im_v, im_b)):
                widened = axis_ball.union(approx)
                growth = (widened.rad() - axis_ball.rad()).abs_upper()
                assert growth <= axis_ball.rad() * flint.arb("1e-3") + flint.arb("1e-12"), (
                    f"part {approx} disagrees with axis {axis_ball}"
                )
            # abs() = √(re² + im²) through the real engine squares the part degrees, and
            # the SUM of the two squares runs the general engine on degree-2·deg parts:
            # a quartic already reaches a degree-256 sum candidate whose ℤ-factorization
            # (the exponential recombination — the van Hoeij backlog, repo-root PERF.md)
            # costs ~20s per draw. The sweep checks abs on cubics; quartic abs stays
            # with the Rust suite's fixed-pool identities.
            if v.degree() <= 3:
                abs_v = flint.arb(v.abs().to_string_prec(15))
                abs_ball = abs(z)
                widened = abs_ball.union(abs_v)
                growth = (widened.rad() - abs_ball.rad()).abs_upper()
                assert growth <= abs_ball.rad() * flint.arb("1e-3") + flint.arb("1e-12"), (
                    f"abs {abs_v} disagrees with {abs_ball}"
                )

class TestComplexIdentities:
    """Exact identities, no flint needed."""

    CLASSIC = None  # set in __init_subclass__-free style below

    @pytest.fixture(autouse=True)
    def _values(self):
        self.pool = [
            dp.ComplexAlgebraic.i(),
            dp.ComplexAlgebraic.from_gaussian(3, 1, -5, 7),
            dp.ComplexAlgebraic.root_of(poly_of([2, 0, 1]), 1),  # i√2
            dp.ComplexAlgebraic.root_of(poly_of([1, 0, 0, 0, 1]), 2),  # e^{3iπ/4}
            dp.ComplexAlgebraic.from_real(
                dp.RealAlgebraic.root_of(poly_of([-2, 0, 1]), 1)
            ),
        ]

    def test_ring_identities(self):
        for a in self.pool:
            for b in self.pool:
                assert (a.add(b).sub(b)).equal(a)
                if not b.equal(dp.ComplexAlgebraic.from_gaussian(0, 1, 0, 1)):
                    assert (a.mul(b).div(b)).equal(a)

    def test_involution_identities(self):
        for a in self.pool:
            assert a.recip().recip().equal(a)
            assert a.conjugate().conjugate().equal(a)
            assert a.neg().neg().equal(a)

    def test_norm_is_abs_squared(self):
        for a in self.pool:
            norm = a.mul(a.conjugate())
            assert norm.is_real()
            abs_sq = a.abs().mul(a.abs())
            assert norm.to_real().cmp(abs_sq) == 0

    def test_principal_round_trip(self):
        for a in self.pool:
            for q in (2, 3):
                w = a.nth_root(q)
                assert w is not None
                # w^q agrees with the base as *sets*: the power of w's rectangle
                # enclosure must overlap the base's enclosure, and the power
                # enclosure must be tight (nth_root's box quantizes at ~2^-22, so
                # a q-th power carries ~q·2^-22 relative width — 1e-2 bounds it
                # well away from a vacuous whole-plane pass). Both sides refine
                # first: raw isolation boxes are legitimately wide.
                a = a.refine(80)
                w = w.refine(80)
                with flint.ctx.extraprec(120):
                    wpow = rect_midpoint_radius(w) ** q
                    base = rect_midpoint_radius(a)
                    assert wpow.overlaps(base), f"{q}-th power misses: {wpow} vs {base}"
                    scale = abs(base) + base.rad()
                    assert wpow.rad() <= scale * flint.arb("1e-2") + base.rad(), (
                        f"{q}-th power enclosure too loose: {wpow}"
                    )
