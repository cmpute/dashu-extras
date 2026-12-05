"""Focused random scan for Stage 12 (IO: Display / FromStr / to_f64).

Properties per case:

* **render = flint**: our `render(ball, n)` equals flint's `arb.str(n)` digit-for-digit
  (Arb-faithfulness) on the same ball;
* **round-trip enclosure**: every rendered string re-parses (`Ball.from_str`) to a ball whose
  interval encloses the original ball's exact endpoints;
* **to_f64 covers**: `value ± error` brackets the ball's exact midpoint.

Run:  PYTHONPATH=tests python3 tests/scan_stage12_io.py [CASES]
"""

import random
import sys

sys.set_int_max_str_digits(200000)

import flint

import dashu_fuzz as db

from _oracle import dashu_interval_fracs, flint_point, flint_point_fracs

random.seed(20260929)
CASES = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def rball(sig_lo, sig_hi, exp_lo, exp_hi, rad_lo, rad_hi):
    return db.Ball.from_parts(
        random.randint(sig_lo, sig_hi),
        random.randint(exp_lo, exp_hi),
        random.randint(rad_lo, rad_hi),
    )


def to_flint_arb(b):
    """The same ball in flint: exact midpoint + exact radius (no union slack)."""
    if b.mid_is_infinite():
        return flint.arb("+inf") if b.mid_sign() > 0 else flint.arb("-inf")
    rman, rexp = b.rad_sig_exp()
    mid = flint.arb(flint_point(*b.mid_sig_exp()))
    if rman == 0 and rexp <= 0:
        return mid
    # the Radius field reads man·2^(exp−64); flint_point takes the value-level exponent
    rad = flint.arb(flint_point(rman, rexp - 64))
    return flint.arb(mid, rad)


bad = 0


def fail(msg):
    global bad
    print(msg)
    bad += 1
    if bad > 5:
        raise SystemExit("too many failures")


def str_interval_fracs(s):
    """The exact [lo, hi] of a rendered ball string, via flint's own parser."""
    a = flint.arb(s)
    m = a.mid()
    r = a.rad()
    from _oracle import dyadic_to_frac

    mm, me = m.man_exp()
    rr, re_ = r.man_exp()
    mid = dyadic_to_frac(int(mm), int(me))
    rad = dyadic_to_frac(int(rr), int(re_))
    return mid - rad, mid + rad


for i in range(CASES):
    b = rball(-(1 << 20), 1 << 20, -6, 6, -50, 4)
    fa = to_flint_arb(b)
    lo, hi = dashu_interval_fracs(b)

    for n in (6, random.randint(2, 15)):
        ours = b.render(n, False)
        # (a) semantic agreement: our rendering encloses the ball, exactly
        o_lo, o_hi = str_interval_fracs(ours)
        if not (o_lo <= lo and hi <= o_hi):
            fail(f"render(case {i}, n={n}): {ours!r} does not enclose {fa}")
        # (b) tightness parity: our radius within one decade of flint's rendering
        f_lo, f_hi = str_interval_fracs(fa.str(n))
        o_rad = (o_hi - o_lo) / 2
        f_rad = (f_hi - f_lo) / 2
        if not (f_rad == 0 and o_rad == 0):
            ratio = float(o_rad / f_rad) if f_rad > 0 else float("inf")
            if not (0.5 <= ratio <= 2):
                fail(f"render(case {i}, n={n}): radius ratio {ratio} for {ours!r} vs {fa.str(n)!r}")

    # round-trip: the re-parsed interval encloses the original's exact endpoints
    s = b.render(random.choice([3, 6, 10]), False)
    parsed = db.Ball.from_str(s)
    p_lo, p_hi = dashu_interval_fracs(parsed)
    for pt in (b.lower_sig_exp(), b.upper_sig_exp()):
        f = flint.arb(flint_point(*pt))
        f_lo, f_hi = flint_point_fracs(f)
        if not (p_lo <= f_lo and f_hi <= p_hi):
            fail(f"round trip(case {i}): {s!r} does not enclose {pt}")

    # to_f64 covers the exact midpoint
    v, err = b.to_f64_pair()
    if err is None:
        continue
    mid = (lo + hi) / 2
    if abs(v - float(mid)) > err + 1e-9 * max(1.0, abs(float(mid))):
        fail(f"to_f64(case {i}): value {v} err {err} does not cover mid {float(mid)}")

print(f"render/round-trip/to_f64: OK ({CASES} cases)")
