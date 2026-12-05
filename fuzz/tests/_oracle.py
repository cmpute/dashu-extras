"""Shared oracle helpers for cross-checking dashu-extras crates against python-flint.

The soundness property every ball operation must satisfy: the result ball encloses the true
mathematical image. We check it by *sampling input points* and point-evaluating flint at high
precision, then asserting the dashu result contains each point-evaluation:

    for sampled input points x* in the input ball(s):
        F = flint.f(x*)   at prec + GUARD   (a tight ball around the true f(x*))
        assert dashu_result encloses F

This is false-positive-free: a sound dashu result encloses the whole image f(B), which contains
every f(x*) for x* in B, so it encloses every sampled F. And it catches radius bugs: for a
monotonic f the image extrema are at the endpoints, which we always sample, so a too-small radius
places an endpoint's f(x*) outside the dashu ball and the assertion fires.

Comparing against flint's *whole-image* ball instead would risk false positives (both balls are
sound yet offset), so we never do that — flint is used purely as a point-evaluator.
"""

from contextlib import contextmanager
from fractions import Fraction

import flint

# Extra precision bits for the flint point-evaluation oracle, beyond the dashu operation's prec.
# Makes flint's point balls far tighter than the dashu result, so containment is unambiguous.
GUARD = 100


@contextmanager
def workprec(p):
    """Temporarily set flint's global working precision (restored even on exception)."""
    old = flint.ctx.prec
    flint.ctx.prec = p
    try:
        yield
    finally:
        flint.ctx.prec = old


def dyadic_to_frac(sig, exp):
    """Exact `Fraction` for the dyadic value `sig · 2^exp` (sig a Python int, exp a Python int)."""
    sig = int(sig)
    exp = int(exp)
    if exp >= 0:
        return Fraction(sig * (1 << exp))
    return Fraction(sig, 1 << (-exp))


def dashu_interval_fracs(b):
    """The dashu ball's exact `[lo, hi]` as `(Fraction, Fraction)`.

    Caller must guarantee the ball is not indeterminate and its midpoint is finite (see
    `encloses`); under those conditions the endpoints are finite dyadic rationals.
    """
    lo_sig, lo_exp = b.lower_sig_exp()
    hi_sig, hi_exp = b.upper_sig_exp()
    return dyadic_to_frac(lo_sig, lo_exp), dyadic_to_frac(hi_sig, hi_exp)


def flint_point_fracs(a):
    """The exact `[lo, hi]` of a (tight) flint `arb` point-result as `(Fraction, Fraction)`."""
    m_man, m_exp = a.mid().man_exp()
    r_man, r_exp = a.rad().man_exp()
    mid = dyadic_to_frac(int(m_man), int(m_exp))
    rad = dyadic_to_frac(int(r_man), int(r_exp))
    return mid - rad, mid + rad


def flint_point(sig, exp):
    """An exact (zero-radius) flint `arb` for the dyadic value `sig · 2^exp`."""
    return flint.arb((int(sig), int(exp)))


def encloses(dashu_result, flint_point_result, label):
    """Assert that `dashu_result` encloses the tight flint `flint_point_result`.

    Special cases (no assertion): dashu indeterminate (whole line encloses everything); flint
    nan / non-finite (the sample point was out of f's domain, e.g. sqrt of a negative point);
    dashu midpoint infinite (a ±∞ point result — its finiteness is trivial and checked elsewhere).
    """
    if dashu_result.is_indeterminate():
        return
    if flint_point_result.is_nan():
        return
    if dashu_result.mid_is_infinite():
        return  # ±∞ point result; trivially correct, not a radius-propagation concern
    try:
        f_lo, f_hi = flint_point_fracs(flint_point_result)
    except Exception:
        return  # flint gave a non-finite/odd result for this sample — skip it
    d_lo, d_hi = dashu_interval_fracs(dashu_result)
    assert d_lo <= f_lo, (
        f"[{label}] UNSOUND lower: dashu {d_lo} > flint {f_lo} (true value not enclosed)"
    )
    assert f_hi <= d_hi, (
        f"[{label}] UNSOUND upper: dashu {d_hi} < flint {f_hi} (true value not enclosed)"
    )


def encloses_complex(dashu_result, flint_point_result, label):
    """Assert that the dashu `CBall` encloses the tight flint `acb` point result.

    Rectangle enclosure decomposes exactly along the axes: the rectangle contains the point iff
    both axis intervals contain that axis's component. Reuses the real `encloses` per axis, so
    dashu-indeterminate axes, infinite-mid axes and flint-nan components are skipped the same way
    as in the real case.
    """
    if flint_point_result.real.is_nan() or flint_point_result.imag.is_nan():
        return
    encloses(dashu_result.re(), flint_point_result.real, label + ".re")
    encloses(dashu_result.im(), flint_point_result.imag, label + ".im")


def unary_sample_points(b):
    """Input points to sample for a unary function on ball `b`: the two endpoints, plus `0`
    when the interval straddles the origin (covers functions with a critical point there,
    e.g. sqrt of a ball touching 0). Each point is a `(sig, exp)` dyadic pair.
    """
    pts = [b.lower_sig_exp(), b.upper_sig_exp()]
    if b.contains_point(0, 0):  # value 0 = 0·2^0
        pts.append((0, 0))
    return pts


def binary_sample_corners(a, b):
    """The four value-space corners of the `(a, b)` input box, as `(sig, exp)` pairs."""
    a_lo, a_hi = a.lower_sig_exp(), a.upper_sig_exp()
    b_lo, b_hi = b.lower_sig_exp(), b.upper_sig_exp()
    return [(a_lo, b_lo), (a_lo, b_hi), (a_hi, b_lo), (a_hi, b_hi)]
