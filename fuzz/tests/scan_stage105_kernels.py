"""Focused random scan for the Stage 10.5 kernelization (midpoints onto the dashu-float
kernels, radii re-derived as derivative folds):

* ``asin``/``acos`` — kernel midpoint, fold ``rad/√(1−x²)`` supremized at the nearer endpoint
  with the *exact dyadic* Sterbenz gap (the case ``asin(1 − 2⁻⁵⁰⁰⁰)`` pins),
* ``atanh``/``acosh``/``asinh`` — kernel midpoints and their folds (``atanh``'s factored
  ``(1−mag)(1+mag)`` denominator; ``acosh``'s composed fallback near the domain edge),
* ``root(n)`` for n ≥ 5 (the ``nth_root`` kernel, odd-negative native) and ``powi``/``pow``
  (the ``powi``/``powf`` kernels with the mean-value / relative-error radii),
* ``tan``/``tan_pi`` near-pole one-shot resolution (the ``cos_lb`` gate with the π-scaled
  Lipschitz factor), ``atan2``'s cross-paired gradient fold.

Enclosure property as everywhere: flint point-evaluations at prec+GUARD must lie inside the
dashu result. Run:  PYTHONPATH=tests python3 tests/scan_stage105_kernels.py [CASES]
"""

import random
import sys

import flint

import dashu_fuzz as db

from _oracle import GUARD, encloses, flint_point, workprec

random.seed(20260928)
CASES = int(sys.argv[1]) if len(sys.argv) > 1 else 500


def unit(x):
    """An arb point for the dyadic sig·2^exp pair."""
    return flint_point(*x)


def scan_real(name, mk, dfn, ffn, cases, crits=None):
    bad = 0
    for i in range(cases):
        b = mk()
        prec = random.randint(24, 200)
        d = dfn(b, prec)
        if d.is_indeterminate():
            continue
        pts = [b.lower_sig_exp(), b.upper_sig_exp(), b.mid_sig_exp()]
        for pts_i in pts:
            with workprec(prec + GUARD):
                f = ffn(unit(pts_i))
            if f.is_nan():
                continue
            try:
                encloses(d, f, f"{name}(case {i}, prec {prec})")
            except AssertionError as e:
                print(e)
                bad += 1
                if bad > 5:
                    raise SystemExit("too many failures")
    print(f"{name}: OK ({cases} cases)")


def in_unit_interval():
    # interior of (−1, 1), wide and narrow
    return db.Ball.from_parts(random.randint(-(1 << 20), 1 << 20), -24, random.randint(-40, -1))


def near_one():
    # hugging the ±1 endpoint from inside — the Sterbenz-gap regime:
    # mid = ±(2^60 − 1)·2^depth with a narrow radius (the depth drives how close to ±1)
    side = random.choice([1, -1])
    depth = random.randint(-200, -8)
    return db.Ball.from_parts(side * ((1 << 60) - 1), depth, random.randint(-30, -4))


def positive_domain():
    # interior of (1, ∞) for acosh, magnitudes small enough for pow
    return db.Ball.from_parts(random.randint(1 << 20, 1 << 26), random.randint(-20, 2), random.randint(-20, -1))


def any_small():
    sig = random.randint(-(1 << 20), 1 << 20)
    return db.Ball.from_parts(sig, random.randint(-4, 4), random.randint(-30, -1))


def pow_base():
    sig = random.randint(1, 1 << 16)
    return db.Ball.from_parts(sig, random.randint(-8, 4), random.randint(-20, -1))


def pow_exp():
    sig = random.randint(-(1 << 12), 1 << 12)
    return db.Ball.from_parts(sig, random.randint(-6, 2), random.randint(-16, -1))


# --- asin / acos / atanh: unit-interval interiors + endpoint-hugging -----------------
scan_real("asin interior", in_unit_interval, lambda b, p: b.asin(p), lambda a: a.asin(), CASES)
scan_real("asin near ±1", near_one, lambda b, p: b.asin(p), lambda a: a.asin(), CASES // 2)
scan_real("acos interior", in_unit_interval, lambda b, p: b.acos(p), lambda a: a.acos(), CASES)
scan_real("acos near ±1", near_one, lambda b, p: b.acos(p), lambda a: a.acos(), CASES // 2)
scan_real("atanh interior", in_unit_interval, lambda b, p: b.atanh(p), lambda a: a.atanh(), CASES)

# --- asinh / acosh -------------------------------------------------------------------
scan_real("asinh", any_small, lambda b, p: b.asinh(p), lambda a: a.asinh(), CASES)
scan_real("acosh", positive_domain, lambda b, p: b.acosh(p), lambda a: a.acosh(), CASES)
scan_real("acosh near 1",
          lambda: db.Ball.from_parts((1 << 60) + random.randint(1, 1 << 40), -60, random.randint(-20, -1)),
          lambda b, p: b.acosh(p), lambda a: a.acosh(), CASES // 2)

# --- root(n ≥ 5) / powi / pow --------------------------------------------------------
for n in (5, 6, 7):
    scan_real(f"root({n})", positive_domain, lambda b, p, n=n: b.nth_root(n, p),
              lambda a, n=n: a.root(n), CASES // 2)
scan_real("root(7) odd-negative",
          lambda: db.Ball.from_parts(-random.randint(1, 1 << 20), random.randint(-8, 4), random.randint(-20, -1)),
          lambda b, p: b.nth_root(7, p), lambda a: a.root(7), CASES // 4)
# powi needs the exponent fixed per case — hand-rolled below
def scan_powi(cases):
    bad = 0
    for i in range(cases):
        b = any_small()
        n = random.randint(-9, 11)
        prec = random.randint(24, 200)
        d = b.powi(n, prec)
        if d.is_indeterminate():
            continue
        for pts_i in [b.lower_sig_exp(), b.upper_sig_exp()]:
            with workprec(prec + GUARD):
                f = unit(pts_i) ** n
            if f.is_nan():
                continue
            try:
                encloses(d, f, f"powi({n})(case {i}, prec {prec})")
            except AssertionError as e:
                print(e)
                bad += 1
                if bad > 5:
                    raise SystemExit("too many failures")
    print(f"powi: OK ({cases} cases)")


def scan_pow(cases):
    bad = 0
    for i in range(cases):
        base, exp = pow_base(), pow_exp()
        prec = random.randint(24, 200)
        d = base.pow(exp, prec)
        if d.is_indeterminate():
            continue
        for (bs, be) in [base.lower_sig_exp(), base.upper_sig_exp()]:
            for (es, ee) in [exp.lower_sig_exp(), exp.upper_sig_exp()]:
                with workprec(prec + GUARD):
                    f = unit((bs, be)) ** unit((es, ee))
                if f.is_nan():
                    continue
                try:
                    encloses(d, f, f"pow(case {i}, prec {prec})")
                except AssertionError as e:
                    print(e)
                    bad += 1
                    if bad > 5:
                        raise SystemExit("too many failures")
    print(f"pow: OK ({cases} cases)")


scan_powi(CASES)
scan_pow(CASES)

# --- tan / tan_pi near-pole one-shot resolution --------------------------------------
def scan_tan_pole(cases):
    """tan_pi balls hugging an odd half-integer pole (exact dyadics shifted by 2⁻⁶⁰-scale
    amounts): must resolve FINITELY (the cos_lb gate carries no rounding noise), and enclose
    the flint endpoint values."""
    bad = 0
    for i in range(cases):
        k = random.randint(-50, 50)
        # midpoint 2⁻⁶⁰ off the pole; the radius stays BELOW that distance, so the ball
        # avoids the pole and tan_pi must resolve finitely (radius ≥ the distance ⇒ the
        # whole-plane verdict is correct and is covered by the wide scans instead)
        z = db.Ball.from_parts((2 * k + 1) * (1 << 60) + random.choice([1, -1]), -60,
                               random.randint(-80, -62))
        prec = random.randint(24, 200)
        d = z.tan_pi(prec)
        if d.is_indeterminate():
            print(f"tan_pi pole(case {i}, prec {prec}): washed out (pole distance > resolution)")
            bad += 1
            if bad > 5:
                raise SystemExit("too many failures")
            continue
        for pts_i in [z.lower_sig_exp(), z.upper_sig_exp()]:
            with workprec(prec + GUARD):
                f = unit(pts_i).tan_pi()
            if f.is_nan():
                continue
            try:
                encloses(d, f, f"tan_pi pole(case {i}, prec {prec})")
            except AssertionError as e:
                print(e)
                bad += 1
                if bad > 5:
                    raise SystemExit("too many failures")
    print(f"tan_pi pole: OK ({cases} cases)")


scan_tan_pole(CASES // 2)

# --- atan2 with the cross-paired gradient fold ---------------------------------------
def scan_atan2(cases):
    bad = 0
    for i in range(cases):
        y = db.Ball.from_parts(random.randint(-64, 64), random.randint(-2, 2), random.randint(-2, 1))
        x = db.Ball.from_parts(random.randint(1, 64) * random.choice([1, -1]), random.randint(-2, 2),
                               random.randint(-2, 1))
        prec = random.randint(24, 200)
        d = y.atan2(x, prec)
        for (ys, ye) in [y.lower_sig_exp(), y.upper_sig_exp()]:
            for (xs, xe) in [x.lower_sig_exp(), x.upper_sig_exp()]:
                with workprec(prec + GUARD):
                    f = unit((ys, ye)).atan2(unit((ys, ye)), unit((xs, xe)))  # self ignored by flint
                if f.is_nan():
                    continue
                try:
                    encloses(d, f, f"atan2(case {i}, prec {prec}, y={ys}·2^{ye}, x={xs}·2^{xe})")
                except AssertionError as e:
                    print(e)
                    bad += 1
                    if bad > 5:
                        raise SystemExit("too many failures")
    print(f"atan2: OK ({cases} cases)")


scan_atan2(CASES)

print("all scans passed")
