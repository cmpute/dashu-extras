"""Hypothesis-driven enclosure fuzz for `dashu-ball`'s `Ball`, against `python-flint`'s `arb`.

For each function, random input balls are built identically on both sides; dashu computes the
result at `prec`, and we assert it encloses flint's high-precision *point-evaluations* at sampled
input points (see `_oracle.py` for why point-evals, not flint's whole-image ball).

Run:  cd fuzz && pytest tests/test_ball_enclosure.py -v --hypothesis-seed=0
"""

from fractions import Fraction

import flint
import pytest
from hypothesis import given, settings, HealthCheck, strategies as st

import dashu_fuzz as db

from _oracle import (
    GUARD,
    binary_sample_corners,
    dyadic_to_frac,
    encloses,
    flint_point,
    unary_sample_points,
    workprec,
)

# --- input strategy (conservative: keeps result magnitudes bounded so exact-Fraction math stays
#     cheap; exercises the radius-propagation logic, which is independent of significand size) ---
SIG = st.integers(-16, 16)  # midpoint significand
EXP = st.integers(-4, 4)  # midpoint exponent  ⇒ |mid| ≤ 16·2^4 = 2^8
RAD = st.integers(-40, 0)  # radius = 2^rad  (2^-40 … 1)
PREC = st.integers(8, 200)

# Unary functions: (name, dashu_fn(ball, prec), flint_point_fn(arb)) -------------------------------
UNARY = [
    ("exp", lambda b, p: b.exp(p), lambda a: a.exp()),
    ("exp_m1", lambda b, p: b.exp_m1(p), lambda a: a.expm1()),
    ("log", lambda b, p: b.log(p), lambda a: a.log()),
    ("log1p", lambda b, p: b.log1p(p), lambda a: a.log1p()),
    ("sqrt", lambda b, p: b.sqrt(p), lambda a: a.sqrt()),
    ("rsqrt", lambda b, p: b.rsqrt(p), lambda a: a.rsqrt()),
    ("inv", lambda b, p: b.inv(p), lambda a: 1 / a),
    ("sqr", lambda b, p: b.sqr(p), lambda a: a * a),
    ("neg", lambda b, p: b.neg(), lambda a: -a),
    ("abs", lambda b, p: b.abs(), lambda a: abs(a)),
    ("root2", lambda b, p: b.nth_root(2, p), lambda a: a.root(2)),
    ("root3", lambda b, p: b.nth_root(3, p), lambda a: a.root(3)),
    ("root5", lambda b, p: b.nth_root(5, p), lambda a: a.root(5)),
    ("powi2", lambda b, p: b.powi(2, p), lambda a: a ** 2),
    ("powi3", lambda b, p: b.powi(3, p), lambda a: a ** 3),
    ("powim1", lambda b, p: b.powi(-1, p), lambda a: a ** (-1)),
    # --- trigonometric ---
    ("sin", lambda b, p: b.sin(p), lambda a: a.sin()),
    ("cos", lambda b, p: b.cos(p), lambda a: a.cos()),
    ("tan", lambda b, p: b.tan(p), lambda a: a.tan()),
    ("asin", lambda b, p: b.asin(p), lambda a: a.asin()),
    ("acos", lambda b, p: b.acos(p), lambda a: a.acos()),
    ("atan", lambda b, p: b.atan(p), lambda a: a.atan()),
    ("sin_pi", lambda b, p: b.sin_pi(p), lambda a: a.sin_pi()),
    ("cos_pi", lambda b, p: b.cos_pi(p), lambda a: a.cos_pi()),
    ("tan_pi", lambda b, p: b.tan_pi(p), lambda a: a.tan_pi()),
    # --- hyperbolic ---
    ("sinh", lambda b, p: b.sinh(p), lambda a: a.sinh()),
    ("cosh", lambda b, p: b.cosh(p), lambda a: a.cosh()),
    # python-flint's arb has no sinh_pi/cosh_pi entry; compose sinh/cosh(π·x) — the π constant
    # picks up the enclosing workprec(prec+GUARD), so the point-eval stays far tighter than the
    # dashu ball
    ("sinh_pi", lambda b, p: b.sinh_pi(p), lambda a: (a * flint.arb.pi()).sinh()),
    ("cosh_pi", lambda b, p: b.cosh_pi(p), lambda a: (a * flint.arb.pi()).cosh()),
    ("tanh", lambda b, p: b.tanh(p), lambda a: a.tanh()),
    ("asinh", lambda b, p: b.asinh(p), lambda a: a.asinh()),
    ("acosh", lambda b, p: b.acosh(p), lambda a: a.acosh()),
    ("atanh", lambda b, p: b.atanh(p), lambda a: a.atanh()),
]

# Binary functions: (name, dashu_fn(a, b, prec), flint_point_fn(arb, arb)) -------------------------
BINARY = [
    ("add", lambda a, b, p: a.add(b, p), lambda x, y: x + y),
    ("sub", lambda a, b, p: a.sub(b, p), lambda x, y: x - y),
    ("mul", lambda a, b, p: a.mul(b, p), lambda x, y: x * y),
    ("div", lambda a, b, p: a.div(b, p), lambda x, y: x / y),
    ("pow", lambda a, b, p: a.pow(b, p), lambda x, y: x ** y),
    ("hypot", lambda a, b, p: a.hypot(b, p), lambda x, y: (x * x + y * y).sqrt()),
    ("log_base", lambda a, b, p: a.log_base(b, p), lambda x, y: x.log() / y.log()),
    ("atan2", lambda y, x, p: y.atan2(x, p), lambda yx, xx: yx.atan2(yx, xx)),
]

# Tuple-valued functions: (name, dashu_fn(ball, prec) -> (Ball, Ball),
#                           flint_point_fn(arb) -> (arb, arb)) -------------------------------
TUPLE = [
    ("sin_cos", lambda b, p: b.sin_cos(p), lambda a: a.sin_cos()),
    ("sinh_cosh", lambda b, p: b.sinh_cosh(p), lambda a: a.sinh_cosh()),
    ("sin_cos_pi", lambda b, p: b.sin_cos_pi(p), lambda a: (a.sin_pi(), a.cos_pi())),
    ("sinh_cosh_pi", lambda b, p: b.sinh_cosh_pi(p), lambda a: (a * flint.arb.pi()).sinh_cosh()),
]


@settings(max_examples=500, deadline=None, suppress_health_check=[HealthCheck.data_too_large])
@given(sig=SIG, exp=EXP, rad=RAD, prec=PREC, func=st.sampled_from(UNARY))
def test_unary_enclosure(sig, exp, rad, prec, func):
    name, dfn, ffn = func
    b = db.Ball.from_parts(sig, exp, rad)
    d = dfn(b, prec)
    for psig, pexp in unary_sample_points(b):
        with workprec(prec + GUARD):
            f = ffn(flint_point(psig, pexp))
        encloses(d, f, f"{name}(input mid={sig}*2^{exp} rad=2^{rad}, prec={prec})")


@settings(max_examples=500, deadline=None, suppress_health_check=[HealthCheck.data_too_large])
@given(
    sig1=SIG, exp1=EXP, rad1=RAD,
    sig2=SIG, exp2=EXP, rad2=RAD,
    prec=PREC, func=st.sampled_from(BINARY),
)
def test_binary_enclosure(sig1, exp1, rad1, sig2, exp2, rad2, prec, func):
    name, dfn, ffn = func
    a = db.Ball.from_parts(sig1, exp1, rad1)
    b = db.Ball.from_parts(sig2, exp2, rad2)
    d = dfn(a, b, prec)
    for (pa, pb) in binary_sample_corners(a, b):
        with workprec(prec + GUARD):
            f = ffn(flint_point(*pa), flint_point(*pb))
        encloses(d, f, f"{name}(prec={prec})")


@settings(max_examples=500, deadline=None, suppress_health_check=[HealthCheck.data_too_large])
@given(sig=SIG, exp=EXP, rad=RAD, prec=PREC, func=st.sampled_from(TUPLE))
def test_tuple_enclosure(sig, exp, rad, prec, func):
    """sin_cos / sinh_cosh / sin_cos_pi: each component must enclose flint's point-eval."""
    name, dfn, ffn = func
    b = db.Ball.from_parts(sig, exp, rad)
    ds, dc = dfn(b, prec)
    for psig, pexp in unary_sample_points(b):
        with workprec(prec + GUARD):
            fs, fc = ffn(flint_point(psig, pexp))
        encloses(ds, fs, f"{name}[0](input mid={sig}*2^{exp} rad=2^{rad}, prec={prec})")
        encloses(dc, fc, f"{name}[1](input mid={sig}*2^{exp} rad=2^{rad}, prec={prec})")


def test_flint_arb_constructor_semantics():
    """De-risk the flint constructor: `arb(mid, rad)` must yield midpoint `mid`, radius `≈ rad`.

    (flint rounds the radius up to its fixed ~30-bit radius precision, so `rad=1` comes back as
    `1 + 2⁻²⁹` — we allow that slack; what matters is the midpoint is exact and the radius is
    a tight upper bound on 1.)
    """
    a = flint.arb(flint.arb((3, 0)), flint.arb((1, 0)))  # expect midpoint 3, radius ≈ 1 ⇒ [≈2, ≈4]
    m_man, m_exp = a.mid().man_exp()
    r_man, r_exp = a.rad().man_exp()
    mid = dyadic_to_frac(int(m_man), int(m_exp))
    rad = dyadic_to_frac(int(r_man), int(r_exp))
    assert mid == Fraction(3), f"midpoint should be 3, got {mid}"
    assert Fraction(1) <= rad <= Fraction(1) + Fraction(1, 1 << 28), (
        f"radius should be ≈1 (rounded up), got {rad}"
    )


def test_pow_inexact_integer_exponent_regression():
    """The bug fixed in commit a9ecb8b: pow(2, [0 ± 1/16]) must not collapse to the point 1.

    The exponent ball [0 ± 1/16] pins the integer 0 but carries genuine uncertainty; the true
    image is [2^(−1/16), 2^(1/16)] ≈ [0.958, 1.044]. With the fix, dashu encloses it; without the
    fix it returned the non-enclosing point ball [1 ± 0].
    """
    base = db.Ball.from_int(2)
    exp = db.Ball.from_parts(0, 0, -4)  # [0 ± 1/16]
    d = base.pow(exp, 53)
    two = flint.arb((2, 0))
    with workprec(53 + GUARD):
        lo = two ** flint_point(-1, -4)  # 2^(−1/16)
        hi = two ** flint_point(1, -4)  # 2^(1/16)
    encloses(d, lo, "pow_regression 2^(-1/16)")
    encloses(d, hi, "pow_regression 2^(1/16)")
