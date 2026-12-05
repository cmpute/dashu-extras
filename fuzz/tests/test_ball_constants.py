"""FLINT oracle for `dashu-ball`'s mathematical constants (`pi`/`e`/`log2`/`log10`/`sqrt_pi`/
`log_sqrt_2pi`, the crate-root free functions).

Constants take no input ball, so the oracle is direct: flint evaluates the same constant at
`prec + GUARD` (a far tighter enclosure of the true value than ours), and our ball must enclose
it — the point-evaluation rule of `_oracle.py`, with the "sampled point" being flint's
high-precision constant midpoint. A generous tightness sanity follows from the wrapper contract
(radius ≤ one ulp of a value < 4, so the width stays below `2^(4-prec)`): it exists to catch
gross looseness, not to pin exact rounding behavior.

Run:  cd fuzz && pytest tests/test_ball_constants.py -v --hypothesis-seed=0
"""

from fractions import Fraction

import flint
import pytest
from hypothesis import given, settings, strategies as st

import dashu_fuzz as db

from _oracle import GUARD, dashu_interval_fracs, flint_point_fracs, workprec

# (name, dashu factory, flint factory) ----------------------------------------------------------
# `log_sqrt_2pi` has no direct flint method; it's composed as `(2π).log()/2` — both operations
# run inside `workprec(prec + GUARD)`, so the reference stays far tighter than our ball.
CONSTANTS = [
    ("pi", db.Ball.pi, lambda: flint.arb.pi()),
    ("e", db.Ball.e, lambda: flint.arb.const_e()),
    ("log2", db.Ball.log2, lambda: flint.arb.const_log2()),
    ("log10", db.Ball.log10, lambda: flint.arb.const_log10()),
    ("sqrt_pi", db.Ball.sqrt_pi, lambda: flint.arb.const_sqrt_pi()),
    (
        "log_sqrt_2pi",
        db.Ball.log_sqrt_2pi,
        lambda: (flint.arb.pi() * 2).log() * 0.5,
    ),
]

PREC = st.integers(8, 400)  # up to kernel-heavy precisions, not just the working range


@settings(max_examples=200, deadline=None)
@given(prec=PREC, const=st.sampled_from(CONSTANTS))
def test_constant_encloses_flint(prec, const):
    name, dashu_fn, flint_fn = const
    ours = dashu_fn(prec)
    with workprec(prec + GUARD):
        ref = flint_fn()

    assert not ours.is_indeterminate(), f"[{name}@{prec}] a constant is never indeterminate"

    d_lo, d_hi = dashu_interval_fracs(ours)
    f_lo, f_hi = flint_point_fracs(ref)
    assert d_lo <= f_lo, (
        f"[{name}@{prec}] UNSOUND lower: dashu {d_lo} > flint {f_lo} "
        f"(true constant not enclosed)"
    )
    assert f_hi <= d_hi, (
        f"[{name}@{prec}] UNSOUND upper: dashu {d_hi} < flint {f_hi} "
        f"(true constant not enclosed)"
    )

    # Tightness sanity: the wrapper contract is a radius of at most one midpoint ulp, and every
    # constant here lies in (0, 4) — so the width must stay below 2^(4-prec).
    width = d_hi - d_lo
    limit = Fraction(2) ** (4 - prec)
    assert width <= limit, (
        f"[{name}@{prec}] LOOSE: width {width} exceeds 2^(4-prec) = {limit}"
    )


@pytest.mark.parametrize(
    "name,dashu_fn,flint_fn",
    CONSTANTS,
    ids=[c[0] for c in CONSTANTS],
)
def test_constant_at_common_precisions(name, dashu_fn, flint_fn):
    # Deterministic sweep of the precisions real code asks for (hypothesis samples above may
    # never hit an exact power-of-two or a signal-digit precision).
    for prec in (8, 16, 24, 32, 53, 64, 80, 113, 128, 256):
        ours = dashu_fn(prec)
        with workprec(prec + GUARD):
            ref = flint_fn()
        d_lo, d_hi = dashu_interval_fracs(ours)
        f_lo, f_hi = flint_point_fracs(ref)
        assert d_lo <= f_lo and f_hi <= d_hi, f"[{name}@{prec}] not enclosing flint's constant"
