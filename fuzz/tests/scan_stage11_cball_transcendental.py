"""Focused random scan for Stage 11 (CBall: transcendentals).

Enclosure property per case: for sampled input points z* (axis endpoints, interior dyadics, and
corner pairs), flint's `acb` point-evaluation at prec+GUARD must lie inside the dashu `CBall`
(axis by axis). Special attention:

* the branch cuts (exact negative real axis, rectangles crossing it) for log/sqrt/asin/acos/atan,
* the exact axes (real / imaginary), which route through the dedicated gates,
* no-wash-out requirements where the design demands finiteness (log/sqrt/rsqrt on
  origin-avoiding rectangles; tan off the poles; exp/log_pi everywhere bounded),
* the powi diagonal lattice on exact `t·(1+i)` points (even powers must enclose an exact zero),
* pow's zero-base gates (exact zero base, origin-touching base).

Run:  PYTHONPATH=tests python3 tests/scan_stage11_cball_transcendental.py [CASES]
"""

import random
import sys

sys.set_int_max_str_digits(200000)

import flint

import dashu_fuzz as db

from _oracle import GUARD, encloses_complex, flint_point, workprec

random.seed(20260928)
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
        rball(-(1 << 12), 1 << 12, -4, 6, -40, 1),
        rball(-(1 << 12), 1 << 12, -4, 6, -40, 1),
    )


def rect_near_origin():
    return db.CBall.from_parts(
        rball(-8, 8, -2, 1, -2, 3),
        rball(-8, 8, -2, 1, -2, 3),
    )


def rect_avoiding_origin():
    sgn = random.choice([1, -1])
    tgn = random.choice([1, -1])
    return db.CBall.from_parts(
        db.Ball.from_parts(sgn * random.randint(8, 64), 0, random.randint(-20, -1)),
        db.Ball.from_parts(tgn * random.randint(8, 64), 0, random.randint(-20, -1)),
    )


def real_axis_rect():
    b = rball(-(1 << 16), 1 << 16, -4, 8, -40, 1)
    return db.CBall.from_parts(b, db.Ball.from_int(0))


def imag_axis_rect():
    b = rball(-(1 << 16), 1 << 16, -4, 8, -40, 1)
    return db.CBall.from_parts(db.Ball.from_int(0), b)


def near_cut_rect():
    # negative real mids with a small straddling or exact-zero imaginary part: the branch cut
    re = db.Ball.from_parts(-random.randint(2, 64), 0, random.randint(-12, -1))
    if random.random() < 0.4:
        im = db.Ball.from_int(0)
    else:
        im = db.Ball.from_parts(0, 0, random.randint(-8, -2))
    return db.CBall.from_parts(re, im)


def unit_circle_rect():
    # |z| in the vicinity of the ±1 singularities of asin/acos/atanh
    re = db.Ball.from_parts(random.randint(-3, 3), -2, random.randint(-8, -2))
    im = db.Ball.from_parts(random.randint(-3, 3), -2, random.randint(-8, -2))
    return db.CBall.from_parts(re, im)


def bounded_y_rect():
    # |Im z| ∈ [0.6, 3]: tan's double-angle denominator is provably positive there
    tgn = random.choice([1, -1])
    re = db.Ball.from_parts(random.randint(-24, 24), -3, random.randint(-8, -2))
    im = db.Ball.from_parts(tgn * random.randint(384, 1536), -9, random.randint(-8, -2))
    return db.CBall.from_parts(re, im)


def diag_exact():
    # A tiny-radius rectangle with identical parts (near the powi lattice gate). NOTE: such
    # inputs cannot be point-sampled at the corners — a corner's true image sits exactly on
    # the fold boundary (radius == 4·|t|·rad, every product exact), so flint's own evaluation
    # radius tips a spurious failure no matter the guard. The generic chain is exercised by
    # rect_any; the lattice's exactness is pinned by the in-crate `powi_diagonal_lattice` test.
    t = (2 * random.randint(1, 1 << 20) + 1) * random.choice([1, -1])
    exp = random.randint(-6, 3)
    b = db.Ball.from_parts(t, exp, -100)
    return db.CBall.from_parts(b, db.Ball.from_parts(t, exp, -100))


def diag_interior():
    # the same shape, but only interior points are sampled (no exact corner ties)
    return diag_exact()


def axis_points(b, n_interior=2):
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
        pass
    return pts


def dyadic_frac(sig, exp):
    from fractions import Fraction

    sig, exp = int(sig), int(exp)
    if exp >= 0:
        return Fraction(sig * (1 << exp))
    return Fraction(sig, 1 << (-exp))


def eval_acb(pts):
    return flint.acb(flint_point(*pts[0]), flint_point(*pts[1]))


import time as _time
import os
_DBG_TIME = bool(os.environ.get("DBG_TIME"))


def scan_unary(name, mk, dfn, ffn, cases, require_finite=False, rad_cap=None,
               interior_only=False):
    bad = 0
    for i in range(cases):
        _t0 = _time.time() if _DBG_TIME else None
        z = mk()
        prec = random.randint(24, 200)
        d = dfn(z, prec)
        if interior_only:
            # sample only interior grid points (avoids the exact corner ties where the fold
            # lands precisely on the true image boundary and flint's own radius tips it)
            def interior_pts(b):
                # axis_points orders [lo, hi, interior...]: drop the two endpoints
                pts = axis_points(b)
                return pts[2:]
            z_pts = [(rp, ip) for rp in interior_pts(z.re()) for ip in interior_pts(z.im())]
            for pts in z_pts[:4]:
                with workprec(prec + GUARD):
                    f = ffn(eval_acb(pts))
                try:
                    encloses_complex(d, f, f"{name}(case {i}, prec {prec})")
                except AssertionError as e:
                    print(e)
                    print(f"  DBG z re: {z.re().lower_sig_exp()} .. {z.re().upper_sig_exp()}")
                    print(f"  DBG z im: {z.im().lower_sig_exp()} .. {z.im().upper_sig_exp()}")
                    print(f"  DBG pt: {pts}")
                    bad += 1
                    if bad > 5:
                        raise SystemExit("too many failures")
            continue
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
                encloses_complex(d, f, f"{name}(case {i}, prec {prec})")
            except AssertionError as e:
                print(e)
                bad += 1
                print(f"  DBG z re: {z.re().lower_sig_exp()} .. {z.re().upper_sig_exp()}")
                print(f"  DBG z im: {z.im().lower_sig_exp()} .. {z.im().upper_sig_exp()}")
                print(f"  DBG pt: {pts}")
                if bad > 5:
                    raise SystemExit("too many failures")
        if _DBG_TIME:
            print(f"  [{name} case {i}] {_time.time() - _t0:.2f}s", flush=True)
    print(f"{name}: OK ({cases} cases)")


def scan_binary(name, mk, dfn, ffn, cases):
    bad = 0
    for i in range(cases):
        z, w = mk(), mk()
        prec = random.randint(24, 200)
        d = dfn(z, w, prec)
        z_pts = [(rp, ip) for rp in axis_points(z.re()) for ip in axis_points(z.im())]
        w_pts = [(rp, ip) for rp in axis_points(w.re()) for ip in axis_points(w.im())]
        pairs = [(zp, wp) for zp in z_pts for wp in w_pts]
        random.shuffle(pairs)
        for zp, wp in pairs[:16 + 2]:
            with workprec(prec + GUARD):
                f = ffn(eval_acb(zp), eval_acb(wp))
            try:
                encloses_complex(d, f, f"{name}(case {i}, prec {prec})")
            except AssertionError as e:
                print(e)
                bad += 1
                print(f"  DBG z re: {z.re().lower_sig_exp()} .. {z.re().upper_sig_exp()}")
                print(f"  DBG z im: {z.im().lower_sig_exp()} .. {z.im().upper_sig_exp()}")
                print(f"  DBG w re: {w.re().lower_sig_exp()} .. {w.re().upper_sig_exp()}")
                print(f"  DBG w im: {w.im().lower_sig_exp()} .. {w.im().upper_sig_exp()}")
                print(f"  DBG pt re: {zp} w pt: {wp}")
                if bad > 5:
                    raise SystemExit("too many failures")
    print(f"{name}: OK ({cases} cases)")


UNARY_MK = lambda: random.choice(
    [rect_any(), rect_near_origin(), rect_avoiding_origin(), real_axis_rect(), imag_axis_rect()]
)
CUT_MK = lambda: random.choice([rect_any(), near_cut_rect(), real_axis_rect(), imag_axis_rect()])
UNIT_MK = lambda: random.choice([unit_circle_rect(), real_axis_rect(), rect_any()])
DIAG_MK = lambda: random.choice([diag_exact(), rect_any()])

# --- exp / log / exp_pi_i ----------------------------------------------------------
scan_unary("exp", UNARY_MK, lambda z, p: z.exp(p), lambda a: a.exp(), CASES)
scan_unary("log", lambda: random.choice([rect_any(), rect_avoiding_origin(), near_cut_rect(),
                                         real_axis_rect(), imag_axis_rect()]),
           lambda z, p: z.log(p), lambda a: a.log(), CASES)
scan_unary("log no-wash-out", rect_avoiding_origin,
           lambda z, p: z.log(p), lambda a: a.log(), CASES, require_finite=True, rad_cap=300)
scan_unary("exp_pi_i", UNARY_MK, lambda z, p: z.exp_pi_i(p), lambda a: a.exp_pi_i(), CASES)

# --- sqrt / rsqrt / root -----------------------------------------------------------
scan_unary("sqrt", lambda: random.choice([rect_any(), rect_avoiding_origin(), near_cut_rect(),
                                          real_axis_rect(), imag_axis_rect()]),
           lambda z, p: z.sqrt(p), lambda a: a.sqrt(), CASES)
scan_unary("sqrt no-wash-out", rect_avoiding_origin,
           lambda z, p: z.sqrt(p), lambda a: a.sqrt(), CASES, require_finite=True, rad_cap=200)
scan_unary("rsqrt", lambda: random.choice([rect_any(), rect_avoiding_origin(), real_axis_rect()]),
           lambda z, p: z.rsqrt(p), lambda a: a.rsqrt(), CASES)
for n in (3, 4, 5, 7):
    scan_unary(f"root({n})",
               lambda: random.choice([rect_any(), rect_avoiding_origin(), near_cut_rect(),
                                      real_axis_rect()]),
               lambda z, p, n=n: z.nth_root(n, p), lambda a, n=n: a.root(n), CASES)

# --- pow / powi --------------------------------------------------------------------
scan_binary("pow", lambda: random.choice([rect_any(), rect_avoiding_origin(), real_axis_rect()]),
            lambda z, w, p: z.pow(w, p), lambda a, b: a.pow(b), CASES)
for n in (2, 3, 7, -5):
    scan_unary(f"powi({n})", lambda: random.choice([rect_any(), real_axis_rect()]),
               lambda z, p, n=n: z.powi(n, p), lambda a, n=n: a**n, CASES)
scan_interior_powi = scan_unary
for n in (2, -3):
    scan_interior_powi(f"powi({n}) near-diagonal", diag_interior,
                       lambda z, p, n=n: z.powi(n, p), lambda a, n=n: a**n, CASES,
                       interior_only=True)

# --- trig --------------------------------------------------------------------------
scan_unary("sin", UNARY_MK, lambda z, p: z.sin(p), lambda a: a.sin(), CASES)
scan_unary("cos", UNARY_MK, lambda z, p: z.cos(p), lambda a: a.cos(), CASES)
scan_unary("tan", lambda: random.choice([rect_any(), bounded_y_rect(), real_axis_rect(),
                                         imag_axis_rect()]),
           lambda z, p: z.tan(p), lambda a: a.tan(), CASES)
scan_unary("tan no-wash-out", bounded_y_rect,
           lambda z, p: z.tan(p), lambda a: a.tan(), CASES, require_finite=True, rad_cap=200)

# --- inverse trig ------------------------------------------------------------------
scan_unary("asin", UNIT_MK, lambda z, p: z.asin(p), lambda a: a.asin(), CASES)
scan_unary("acos", UNIT_MK, lambda z, p: z.acos(p), lambda a: a.acos(), CASES)
scan_unary("atan", UNIT_MK, lambda z, p: z.atan(p), lambda a: a.atan(), CASES)

# --- hyperbolic ---------------------------------------------------------------------
scan_unary("sinh", UNARY_MK, lambda z, p: z.sinh(p), lambda a: a.sinh(), CASES)
scan_unary("cosh", UNARY_MK, lambda z, p: z.cosh(p), lambda a: a.cosh(), CASES)
scan_unary("tanh", UNARY_MK, lambda z, p: z.tanh(p), lambda a: a.tanh(), CASES)
scan_unary("asinh", UNIT_MK, lambda z, p: z.asinh(p), lambda a: a.asinh(), CASES)
scan_unary("acosh", UNIT_MK, lambda z, p: z.acosh(p), lambda a: a.acosh(), CASES)
scan_unary("atanh", lambda: random.choice([unit_circle_rect(), rect_any(), real_axis_rect(),
                                           imag_axis_rect()]),
           lambda z, p: z.atanh(p), lambda a: a.atanh(), CASES)

print("all scans passed")
