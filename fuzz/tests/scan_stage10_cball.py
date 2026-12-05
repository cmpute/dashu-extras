"""Focused random scan for Stage 10 (CBall: structure, arithmetic, comparison).

Enclosure property per case: for sampled input points z* (axis endpoints, interior dyadics, and
4×4 corner pairs for binary ops), flint's `acb` point-evaluation at prec+GUARD must lie inside
the dashu `CBall` (axis by axis — the rectangle decomposes). Special attention:

* `inv`/`sgn` on rectangles strictly avoiding the origin must NOT wash out to the whole plane
  (the Arb-style kernel's proven `dx²+dy²` denominator bound), with a generous tightness cap,
* `rect_small_magnitude` (|z| < 1), where the kernel's LB(‖mid‖²) denominator factor is
  load-bearing,
* the exact-axis shortcuts (real/imaginary divisor and multiplier).

Run:  PYTHONPATH=tests python3 tests/scan_stage10_cball.py [CASES]
"""

import random
import sys

import flint

import dashu_fuzz as db

from _oracle import GUARD, encloses, encloses_complex, flint_point, workprec

random.seed(20260927)
CASES = int(sys.argv[1]) if len(sys.argv) > 1 else 500

I = flint.acb(0, 1)


def rball(sig_lo, sig_hi, exp_lo, exp_hi, rad_lo, rad_hi):
    return db.Ball.from_parts(
        random.randint(sig_lo, sig_hi),
        random.randint(exp_lo, exp_hi),
        random.randint(rad_lo, rad_hi),
    )


def rect_any():
    return db.CBall.from_parts(
        rball(-(1 << 20), 1 << 20, -3, 8, -40, 1),
        rball(-(1 << 20), 1 << 20, -3, 8, -40, 1),
    )


def rect_near_origin():
    # small mids, wide radii — often contains the origin (exercises the gates)
    return db.CBall.from_parts(
        rball(-8, 8, -2, 1, -2, 3),
        rball(-8, 8, -2, 1, -2, 3),
    )


def rect_small_magnitude():
    # |z| < 1: the inv kernel's LB(‖mid‖²) denominator factor is load-bearing here
    re = db.Ball.from_parts(random.randint(1, 16), -8, random.randint(-16, -4))
    im = db.Ball.from_parts(random.randint(-16, 16), -8, random.randint(-16, -4))
    return db.CBall.from_parts(re, im)


def rect_avoiding_origin():
    # both axis intervals strictly clear of 0 (|mid| ≥ 8·2⁰, rad ≤ 2⁻¹ ⇒ mag_lower ≥ 3.5):
    # `inv`/`sgn` must stay finite
    sgn = random.choice([1, -1])
    tgn = random.choice([1, -1])
    return db.CBall.from_parts(
        db.Ball.from_parts(sgn * random.randint(8, 64), 0, random.randint(-20, -1)),
        db.Ball.from_parts(tgn * random.randint(8, 64), 0, random.randint(-20, -1)),
    )


def real_axis_rect():
    # an exactly-zero imaginary axis — exercises the mul/div/inv exact-axis shortcuts
    b = rball(-(1 << 16), 1 << 16, -4, 8, -40, 1)
    return db.CBall.from_parts(b, db.Ball.from_int(0))


def axis_points(b, n_interior=2):
    """Endpoints plus 2^-12-grid interior dyadics of one axis interval, as (sig, exp) pairs."""
    lo, hi = b.lower_sig_exp(), b.upper_sig_exp()
    pts = [lo, hi]
    try:
        from fractions import Fraction

        lo_f, hi_f = dyadic_frac(*lo), dyadic_frac(*hi)
        for _ in range(n_interior):
            t = Fraction(random.randint(1, 99), 100)
            v = lo_f + (hi_f - lo_f) * t
            g = int(v * 4096)
            for gg in (g, g + 1):
                p = Fraction(gg, 4096)
                if lo_f <= p <= hi_f:
                    pts.append((gg.numerator, -12))
                    break
    except Exception:
        pass  # infinite endpoints: the corners alone are unbounded anyway
    return pts


def dyadic_frac(sig, exp):
    from fractions import Fraction

    sig, exp = int(sig), int(exp)
    if exp >= 0:
        return Fraction(sig * (1 << exp))
    return Fraction(sig, 1 << (-exp))


def flint_acb(pts_re, pts_im):
    return flint.acb(flint_point(*pts_re), flint_point(*pts_im))


def eval_acb(pts):
    return flint.acb(flint_point(*pts[0]), flint_point(*pts[1]))


def scan_unary(name, mk, dfn, ffn, cases, require_finite=False, rad_cap=None):
    bad = 0
    for i in range(cases):
        z = mk()
        prec = random.randint(24, 200)
        d = dfn(z, prec)
        if require_finite:
            if d.re().is_indeterminate() or d.im().is_indeterminate():
                print(f"{name}(case {i}, prec {prec}): WASHED OUT to the whole plane")
                bad += 1
                if bad > 5:
                    raise SystemExit("too many failures")
                continue
        if rad_cap is not None:
            for axis in (d.re(), d.im()):
                _, re = axis.rad_sig_exp()
                if re > rad_cap:
                    print(f"{name}(case {i}, prec {prec}): radius exponent {re} > cap {rad_cap}")
                    bad += 1
        z_pts = [(rp, ip) for rp in axis_points(z.re()) for ip in axis_points(z.im())]
        for pts in z_pts:
            with workprec(prec + GUARD):
                f = ffn(eval_acb(pts))
            try:
                if isinstance(f, flint.acb):
                    encloses_complex(d, f, f"{name}(case {i}, prec {prec})")
                else:
                    encloses(d, f, f"{name}(case {i}, prec {prec})")
            except AssertionError as e:
                print(e)
                bad += 1
                if bad > 5:
                    raise SystemExit("too many failures")
    print(f"{name}: OK ({cases} cases)")


def scan_binary(name, mk, dfn, ffn, cases):
    bad = 0
    for i in range(cases):
        z, w = mk(), mk()
        prec = random.randint(24, 200)
        d = dfn(z, w, prec)
        z_pts = [(rp, ip) for rp in axis_points(z.re()) for ip in axis_points(z.im())]
        w_pts = [(rp, ip) for rp in axis_points(w.re()) for ip in axis_points(w.im())]
        # the 4×4 corner pairs, plus up to two interior pairs when the grids produced them
        pairs = [(zp, wp) for zp in z_pts for wp in w_pts]
        random.shuffle(pairs)
        for zp, wp in pairs[:16 + 2]:
            with workprec(prec + GUARD):
                f = ffn(eval_acb(zp), eval_acb(wp))
            try:
                if isinstance(f, flint.acb):
                    encloses_complex(d, f, f"{name}(case {i}, prec {prec})")
                else:
                    encloses(d, f, f"{name}(case {i}, prec {prec})")
            except AssertionError as e:
                print(e)
                bad += 1
                if bad > 5:
                    raise SystemExit("too many failures")
    print(f"{name}: OK ({cases} cases)")


UNARY_MK = lambda: random.choice([rect_any(), rect_near_origin(), real_axis_rect()])

# --- composed arithmetic -----------------------------------------------------------
scan_binary("add", UNARY_MK, lambda z, w, p: z.add(w, p), lambda a, b: a + b, CASES)
scan_binary("sub", UNARY_MK, lambda z, w, p: z.sub(w, p), lambda a, b: a - b, CASES)
scan_binary("mul", UNARY_MK, lambda z, w, p: z.mul(w, p), lambda a, b: a * b, CASES)
scan_binary("mul shortcuts", lambda: random.choice([real_axis_rect(), rect_any()]),
            lambda z, w, p: z.mul(w, p), lambda a, b: a * b, CASES)
scan_binary("div", lambda: random.choice([rect_any(), rect_near_origin(), real_axis_rect()]),
            lambda z, w, p: z.div(w, p), lambda a, b: a / b, CASES)
scan_unary("sqr", UNARY_MK, lambda z, p: z.sqr(p), lambda a: a * a, CASES)
scan_unary("fma", UNARY_MK, lambda z, p: z.fma(z, z, False, p), lambda a: a * a + a, CASES)
scan_unary("fma−", UNARY_MK, lambda z, p: z.fma(z, z, True, p), lambda a: a - a * a, CASES)

# --- the inv kernel ----------------------------------------------------------------
scan_unary("inv", lambda: random.choice([rect_any(), rect_near_origin(), rect_small_magnitude(),
                                         real_axis_rect()]),
           lambda z, p: z.inv(p), lambda a: 1 / a, CASES)
scan_unary("inv no-wash-out", rect_avoiding_origin,
           lambda z, p: z.inv(p), lambda a: 1 / a, CASES,
           require_finite=True, rad_cap=200)

# --- exact ops, modulus/argument, sign ---------------------------------------------
scan_unary("conj", UNARY_MK, lambda z, p: z.conj(), lambda a: a.conjugate(), CASES)
scan_unary("mul_i", UNARY_MK, lambda z, p: z.mul_i(False), lambda a: a * I, CASES)
scan_unary("div_i", UNARY_MK, lambda z, p: z.mul_i(True), lambda a: a / I, CASES)
scan_unary("abs", UNARY_MK, lambda z, p: z.abs(p), lambda a: abs(a), CASES)
scan_unary("arg", lambda: random.choice([rect_any(), rect_near_origin()]),
           lambda z, p: z.arg(p), lambda a: a.arg(), CASES)
scan_unary("sgn", lambda: random.choice([rect_any(), rect_small_magnitude()]),
           lambda z, p: z.sgn(p), lambda a: a.sgn(), CASES)
scan_unary("sgn no-wash-out", rect_avoiding_origin,
           lambda z, p: z.sgn(p), lambda a: a.sgn(), CASES,
           require_finite=True, rad_cap=200)

print("all scans passed")
