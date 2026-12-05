"""Focused random scan for the Stage 7/8 refinements (close-out):

* wide-ball interval reduction: sin/cos (mod-2π shift, quadrant-crossing hull) and
  sin_pi/cos_pi (exact integer mod-2 shift) over sub-period balls,
* the derivative-radius atan (rad/(1+LB²)) and the series-hull case meeting 0,
* the direct cbrt kernel (root(3)).

Enclosure property per case: for sampled input points x* (endpoints, interior points, and
dyadic approximants of the nearest extrema), flint's point-evaluation at prec+GUARD must lie
inside the dashu ball. Run:  PYTHONPATH=tests python3 tests/scan_stage78_refinements.py
"""

import random
import sys
from fractions import Fraction

import flint

import dashu_fuzz as db

from _oracle import GUARD, dyadic_to_frac, encloses, flint_point, workprec

random.seed(20260926)
CASES = int(sys.argv[1]) if len(sys.argv) > 1 else 500


def frac_of(sig, exp):
    return dyadic_to_frac(sig, exp)


def interior_points(b, extra_crits=(), n_random=3):
    """Sample points: endpoints, random interior dyadics, and dyadic approximants (2^-12 grid)
    of the given critical Fractions when they (nearly) fall inside the ball."""
    lo, hi = b.lower_sig_exp(), b.upper_sig_exp()
    lo_f, hi_f = frac_of(*lo), frac_of(*hi)
    pts = [lo, hi]
    # random interior dyadics
    for _ in range(n_random):
        t = Fraction(random.randint(1, 99), 100)
        v = lo_f + (hi_f - lo_f) * t
        # snap to a 2^-12 grid point inside the interval
        g = int(v * 4096)
        for gg in (g, g + 1):
            p = Fraction(gg, 4096)
            if lo_f <= p <= hi_f:
                pts.append((gg.numerator, -12))
                break
    # extrema approximants
    for c in extra_crits:
        g = int(c * 4096)
        for gg in (g, g + 1):
            p = Fraction(gg, 4096)
            if lo_f <= p <= hi_f:
                pts.append((gg.numerator, -12))
                break
    return pts


def k_pi_half_crits(lo_f, hi_f):
    """dyadic-ready Fraction approximants targets: k·π/2 inside [lo, hi] (k integer)."""
    import math

    out = []
    k0 = math.floor(float(lo_f) / (math.pi / 2)) - 1
    k1 = math.ceil(float(hi_f) / (math.pi / 2)) + 1
    for k in range(k0, k1 + 1):
        c = Fraction(k) * flint_pi_half()
        if lo_f - 1 <= c <= hi_f + 1:
            out.append(c)
    return out


_PI_HALF = None


def flint_pi_half():
    """π/2 as a Fraction from flint at high precision (cached)."""
    global _PI_HALF
    if _PI_HALF is None:
        with workprec(300):
            a = flint.arb.pi() / 2
        m_man, m_exp = a.mid().man_exp()
        _PI_HALF = dyadic_to_frac(int(m_man), int(m_exp))
    return _PI_HALF


def scan(name, mk_ball, dfn, ffn, crit_fn, cases, domain_ok=lambda b: True):
    bad = 0
    for i in range(cases):
        b = mk_ball()
        if not domain_ok(b):
            continue
        prec = random.randint(24, 200)
        d = dfn(b, prec)
        lo_f, hi_f = frac_of(*b.lower_sig_exp()), frac_of(*b.upper_sig_exp())
        pts = interior_points(b, crit_fn(lo_f, hi_f))
        for sig, exp in pts:
            with workprec(prec + GUARD):
                f = ffn(flint_point(sig, exp))
            try:
                encloses(
                    d,
                    f,
                    f"{name}(case {i}, prec {prec}, x*={sig}·2^{exp})",
                )
            except AssertionError as e:
                print(e)
                bad += 1
                if bad > 5:
                    raise SystemExit("too many failures")
    print(f"{name}: OK ({cases} cases)")


def wide_ball():
    """mid up to 2^40-ish, rad in [1/4, 3.2] (sub-period), dyadic."""
    sig = random.randint(-1 << 20, 1 << 20)
    exp = random.randint(-3, 40)
    rad_exp = random.choice([-2, -1, 0, 0, 1])
    rad = db.Radius.from_pow2(rad_exp) if hasattr(db, "Radius") else None
    return db.Ball.from_parts(sig, exp, rad_exp)


def wide_ball_pi_scale():
    """rads up to just under the full-period cutoffs (π resp. 1)."""
    sig = random.randint(-1 << 16, 1 << 16)
    exp = random.randint(-2, 20)
    rad_exp = random.randint(-2, 1)
    return db.Ball.from_parts(sig, exp, rad_exp)


def near_extremum():
    """balls straddling kπ/2 ± small, the case the reduction exists for."""
    k = random.randint(-50, 50)
    # dyadic approximant of k·π/2 at 2^-10, plus a radius in [1/4, 1]
    approx = int(flint_pi_half() * k * 1024)
    rad_exp = random.choice([-2, -1, 0])
    return db.Ball.from_parts(approx, -10, rad_exp)


def narrow_any():
    sig = random.randint(-1 << 16, 1 << 16)
    exp = random.randint(-4, 8)
    return db.Ball.from_parts(sig, exp, random.randint(-60, -2))


def huge_mid_sin_pi():
    """the exact-integer-reduction showcase: mids at 2^k + dyadic."""
    k = random.randint(60, 100)
    base = 1 << k
    frac12 = random.choice([0, 1, 2, -1])
    sig = (base + frac12) * 8 + random.randint(-3, 3)
    return db.Ball.from_parts(sig, -3, random.randint(-2, -1))


# --- wide sin/cos ----------------------------------------------------------------
scan("sin wide", lambda: random.choice([wide_ball(), near_extremum(), wide_ball_pi_scale()]),
     lambda b, p: b.sin(p), lambda a: a.sin(), k_pi_half_crits, CASES)
scan("cos wide", lambda: random.choice([wide_ball(), near_extremum(), wide_ball_pi_scale()]),
     lambda b, p: b.cos(p), lambda a: a.cos(), k_pi_half_crits, CASES)
scan("tan wide", lambda: random.choice([wide_ball(), near_extremum()]),
     lambda b, p: b.tan(p), lambda a: a.tan(), k_pi_half_crits, CASES)

# --- ×π family (criticals at k/2, exact dyadics) ----------------------------------
def k_half_crits(lo_f, hi_f):
    out = []
    k0 = int(lo_f * 2) - 2
    k1 = int(hi_f * 2) + 2
    for k in range(k0, k1 + 1):
        out.append(Fraction(k, 2))
    return out

scan("sin_pi wide", lambda: random.choice([wide_ball_pi_scale(), huge_mid_sin_pi(), near_extremum()]),
     lambda b, p: b.sin_pi(p), lambda a: a.sin_pi(), k_half_crits, CASES)
scan("cos_pi wide", lambda: random.choice([wide_ball_pi_scale(), huge_mid_sin_pi()]),
     lambda b, p: b.cos_pi(p), lambda a: a.cos_pi(), k_half_crits, CASES)
scan("tan_pi wide", lambda: wide_ball_pi_scale(),
     lambda b, p: b.tan_pi(p), lambda a: a.tan_pi(), k_half_crits, CASES)

# --- atan -------------------------------------------------------------------------
def atan_crits(lo_f, hi_f):
    return []  # monotone; endpoints + interiors suffice

scan("atan", lambda: random.choice([narrow_any(), wide_ball()]),
     lambda b, p: b.atan(p), lambda a: a.atan(), atan_crits, CASES)
# balls meeting 0 (the hull branch) — radii up to period scale and low prec, where propagated
# quotients (atan2's div→atan chain) produce straddling balls with mid far from 0
def atan_straddle():
    return db.Ball.from_parts(random.randint(-8, 8), 0, random.randint(-3, 2))

scan("atan straddling", atan_straddle,
     lambda b, p: b.atan(p), lambda a: a.atan(), atan_crits, CASES)

# the atan2 div→atan chain that surfaced the centered-hull bug (its right half-plane branch
# feeds atan a propagated quotient ball that can straddle 0 with mid far from 0)
def binary_corners(a, b):
    return [(a.lower_sig_exp(), b.lower_sig_exp()),
            (a.lower_sig_exp(), b.upper_sig_exp()),
            (a.upper_sig_exp(), b.lower_sig_exp()),
            (a.upper_sig_exp(), b.upper_sig_exp())]

bad = 0
for i in range(CASES):
    y = db.Ball.from_parts(random.randint(-16, 16), random.randint(-2, 2), random.randint(-2, 1))
    x = db.Ball.from_parts(random.randint(1, 16), random.randint(-2, 2), random.randint(-2, 1))
    prec = random.randint(8, 64)
    d = y.atan2(x, prec)
    for (ys, ye), (xs, xe) in binary_corners(y, x):
        with workprec(prec + GUARD):
            py = flint_point(ys, ye)
            f = py.atan2(py, flint_point(xs, xe))  # arb.atan2(s, t) — self is ignored
        try:
            encloses(d, f, f"atan2(case {i}, prec {prec}, y*={ys}·2^{ye}, x*={xs}·2^{xe})")
        except AssertionError as e:
            print(e)
            bad += 1
            if bad > 5:
                raise SystemExit("too many failures")
print(f"atan2: OK ({CASES} cases)")

# --- cbrt kernel ------------------------------------------------------------------
scan("cbrt positive", lambda: db.Ball.from_parts(random.randint(1, 1 << 20), random.randint(-20, 20),
                                                 random.randint(-40, -1)),
     lambda b, p: b.nth_root(3, p), lambda a: a.root(3), atan_crits, CASES)
scan("cbrt negative", lambda: db.Ball.from_parts(-random.randint(1, 1 << 20), random.randint(-20, 20),
                                                 random.randint(-40, -1)),
     lambda b, p: b.nth_root(3, p), lambda a: a.root(3), atan_crits, CASES)

print("all scans passed")
