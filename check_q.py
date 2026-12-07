#!/usr/bin/env python3
"""
check_q.py -- standalone rigorous checker for Perdomo's criterion z'(T) > 0
for the Carlotto-Schulz minimal hypersurfaces
    X : S^{q-1} x S^{q-1} x S^1 -> S^{2q}   (q = n in Perdomo's notation).

Everything is recomputed from scratch with ball arithmetic (python-flint / Arb).

Profile system (Carlotto-Schulz; Perdomo arXiv:2508.09104, eqs. (2.3),(2.5)),
arc length t:
    r'     = cos(alpha)
    theta' = sin(alpha) / sin(r)
    alpha' = D(r,theta,alpha) := (2q-2) cos(alpha) cot(2 theta)/sin(r)
                                 - (2q-1) cot(r) sin(alpha)
Perdomo's criterion (Thm 5.1 there): with E G = sin^4(r) sin^2(2 theta)/4,
    z'' + ((q-1)/2) (log EG)' z' + (2q-1) z = 0,  z(0)=1, z'(0)=0,
where t=0 is the point r=pi/2, alpha=0, theta=theta_0=min theta.
Here ((q-1)/2)(log EG)' = a := 2(q-1)(cot r cos alpha + cot(2theta) sin alpha / sin r).

Method.  We use alpha as the independent variable (legitimate as long as
D > 0, which is verified rigorously on every step).  State
    y = (r, theta, t, z, w),   w = dz/dt,
    dr/dalpha = cos(alpha)/D, dtheta/dalpha = sin(alpha)/(sin(r) D),
    dt/dalpha = 1/D, dz/dalpha = w/D, dw/dalpha = -(a w + (2q-1) z)/D.
Shooting: y(0) = (pi/2, theta_0, 0, 1, 0);  closing condition
    G(theta_0) := theta(alpha = pi/2) - pi/4 = 0
(the orbit then meets the fixed set {theta = pi/4, alpha = pi/2} of the
reflection symmetry and closes up by the two reflection symmetries).

Validated integrator: Taylor method of order N.  On each step [a0, a0+h]:
  (1) a-priori enclosure B with y0 + [0,h] f(B, [a0,a0+h]) contained in int(B)
      (then the exact solution exists on the step and stays in B);
  (2) Taylor coefficients c_k(y0), k <= N, by Picard iteration on truncated
      power series in ball arithmetic (inclusion monotone);
  (3) Lagrange remainder c_{N+1}(B, [a0,a0+h]) h^{N+1}, where c_{N+1} is
      computed by the same Picard recursion started from the box B.
So y(a0+h) is contained in sum_k c_k(y0) h^k + c_{N+1}(B) h^{N+1}.
"""
import sys
import time
from decimal import Decimal
from flint import arb, arb_series, ctx

PREC = 256
ctx.prec = PREC
ctx.cap = 400   # power-series truncation cap (default 10 would silently truncate)


class StepFailure(Exception):
    pass


def f_series(Y, A, q, with_z=True):
    """Right-hand side as truncated power series (Y: list of arb_series, A: alpha series).
    Raises StepFailure if a denominator ball contains 0."""
    try:
        return _f_series(Y, A, q, with_z)
    except (ValueError, ZeroDivisionError):
        raise StepFailure("denominator ball contains zero")


def _f_series(Y, A, q, with_z=True):
    r, th = Y[0], Y[1]
    sa, ca = A.sin_cos()
    sr, cr = r.sin_cos()
    s2, c2 = (2 * th).sin_cos()
    isr = 1 / sr
    cotr = cr * isr
    cot2 = c2 / s2
    D = (2 * q - 2) * ca * cot2 * isr - (2 * q - 1) * cotr * sa
    iD = 1 / D
    out = [ca * iD, sa * isr * iD, iD]
    if with_z == 'pv':
        # variational equations for (rho, eta) = d(r, theta)/d theta_0
        rho, eta = Y[3], Y[4]
        isr2 = isr * isr
        Dr = -(2 * q - 2) * ca * cot2 * cr * isr2 + (2 * q - 1) * sa * isr2
        Dth = -(2 * q - 2) * ca * 2 / (s2 * s2) * isr
        iD2 = iD * iD
        f1r, f1t = -ca * Dr * iD2, -ca * Dth * iD2
        f2r = sa * (-cr * isr2 * iD - Dr * isr * iD2)
        f2t = -sa * Dth * isr * iD2
        out += [f1r * rho + f1t * eta, f2r * rho + f2t * eta]
    elif with_z:
        z, w = Y[3], Y[4]
        a = (2 * q - 2) * (cotr * ca + cot2 * sa * isr)
        out += [w * iD, -(a * w + (2 * q - 1) * z) * iD]
    return out


def D_value(r, th, al, q):
    """alpha' = D at a (box) point, plain balls."""
    return (2 * q - 2) * al.cos() * (2 * th).cos() / ((2 * th).sin() * r.sin()) \
        - (2 * q - 1) * r.cos() / r.sin() * al.sin()


def f_value(y, al, q, with_z=True):
    L = len(y)
    Y = [arb_series([v], prec=1) for v in y]
    A = arb_series([al], prec=1)
    F = f_series(Y, A, q, with_z)
    return [F[i].coeffs()[0] if F[i].coeffs() else arb(0) for i in range(L)]


def taylor_coeffs(y0, a0, L, q, with_z=True):
    """Coefficients c_0..c_{L-1} of the solution through y0 at alpha=a0 (balls allowed)."""
    m = len(y0)
    Y = [arb_series([v], prec=L) for v in y0]
    A = arb_series([a0, 1], prec=L)
    for _ in range(L - 1):
        F = f_series(Y, A, q, with_z)
        newY = []
        for i in range(m):
            I = F[i].integral()
            cs = list(I.coeffs())[:L]
            cs += [arb(0)] * (L - len(cs))
            cs[0] = y0[i]
            newY.append(arb_series(cs, prec=L))
        Y = newY
    out = []
    for i in range(m):
        cs = list(Y[i].coeffs())[:L]
        cs += [arb(0)] * (L - len(cs))
        out.append(cs)
    return out


def hull(a, b):
    return a.union(b)


def apriori_box(y0, a0, h, q, with_z):
    """Find B with y0 + [0,h] f(B,[a0,a0+h]) in int(B).  h: arb (upper bound used)."""
    H = arb(0).union(h)             # [0, h]
    Al = a0.union(a0 + h)           # alpha range on the step
    try:
        F0 = f_value(y0, a0, q, with_z)
    except StepFailure:
        return None
    X = [y0[i] + H * F0[i] for i in range(len(y0))]
    for _ in range(12):
        B = []
        for x in X:
            rad = x.rad() * 2 + abs(x.mid()) * arb(2) ** (-PREC // 2) + arb(10) ** (-60)
            B.append(arb(x.mid(), rad))
        try:
            F = f_value(B, Al, q, with_z)
        except StepFailure:
            return None
        if not all(v.is_finite() for v in F):
            return None
        X = [y0[i] + H * F[i] for i in range(len(y0))]
        if all(B[i].contains_interior(X[i]) for i in range(len(y0))):
            return B, F, Al
    return None


def step(y0, a0, h, q, N, with_z, tol):
    """One validated Taylor step from a0 to a0+h. Returns (y1, B, Al)."""
    res = apriori_box(y0, a0, h, q, with_z)
    if res is None:
        raise StepFailure("a-priori box")
    B, F, Al = res
    # remainder coefficient c_{N+1} over the box (alpha in Al)
    cB = taylor_coeffs(B, Al, N + 2, q, with_z)
    hp = h ** (N + 1)
    rem = [cB[i][N + 1] * hp for i in range(len(y0))]
    for v in rem:
        if not v.is_finite() or abs(v).upper() > tol:
            raise StepFailure("remainder %s" % (abs(v).upper() if v.is_finite() else 'inf'))
    c = taylor_coeffs(y0, a0, N + 1, q, with_z)
    y1 = []
    for i in range(len(y0)):
        s = c[i][N]
        for k in range(N - 1, -1, -1):
            s = s * h + c[i][k]
        y1.append(s + rem[i])
    return y1, B, Al, c


def integrate(y0, a_start, a_end, q, N=24, tol=None, with_z=True, h0=None, log=None):
    """Integrate from a_start to a_end (arb, a_end may be a ball like pi/2).
    Intermediate nodes are exact dyadic numbers; the final step has h = a_end - a.
    Returns y(a_end) enclosure and diagnostics (min lower bound of D on all boxes, etc.)."""
    if tol is None:
        tol = arb(10) ** (-45)
    a = a_start
    y = list(y0)
    nsteps = 0
    Dmin = None
    rng = None  # hull of (r, theta) over all boxes
    h_try = h0 if h0 is not None else 0.05 / q
    while True:
        remaining = a_end - a
        last = False
        if (remaining - arb(h_try) * 1.0001 < 0) is True or not (remaining > arb(h_try)):
            h = remaining
            last = True
        else:
            h = arb(h_try)
        try:
            y1, B, Al, c = step(y, a, h, q, N, with_z, tol)
        except StepFailure:
            h_try *= 0.5
            if h_try < 1e-8:
                raise
            continue
        # rigorous checks on the box B (contains the solution on this step)
        Dv = D_value(B[0], B[1], Al, q)
        if not (Dv > 0):
            raise RuntimeError("D not certified positive at alpha in %s" % Al)
        Dlo = Dv.lower()
        Dmin = Dlo if Dmin is None else (Dlo if Dlo < Dmin else Dmin)
        rng = (B[0], B[1]) if rng is None else (rng[0].union(B[0]), rng[1].union(B[1]))
        y = y1
        a = a + h if not last else a_end
        nsteps += 1
        if last:
            break
        # adapt step from coefficient growth
        mags = []
        for i in range(len(y)):
            cN = abs(c[i][N]).upper()
            cN1 = abs(c[i][N - 1]).upper()
            mags.append(max(float(cN), 1e-300) ** (1.0 / N))
            mags.append(max(float(cN1), 1e-300) ** (1.0 / (N - 1)))
        rho = 1.0 / max(mags)
        h_try = min(h_try * 2.0, 0.8 * rho * float(tol) ** (1.0 / (N + 1)))
    return y, dict(steps=nsteps, Dmin=Dmin, r_range=rng[0], th_range=rng[1])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
PI = arb.pi()


def float_rk4_G(theta0, q, nsteps=4000):
    """Non-rigorous float shooting (only used to find a starting guess)."""
    import math
    def rhs(al, y):
        r, th = y
        D = (2*q-2)*math.cos(al)/math.tan(2*th)/math.sin(r) - (2*q-1)/math.tan(r)*math.sin(al)
        return (math.cos(al)/D, math.sin(al)/math.sin(r)/D)
    y = (math.pi/2, theta0)
    h = (math.pi/2)/nsteps
    al = 0.0
    for _ in range(nsteps):
        k1 = rhs(al, y)
        k2 = rhs(al+h/2, (y[0]+h/2*k1[0], y[1]+h/2*k1[1]))
        k3 = rhs(al+h/2, (y[0]+h/2*k2[0], y[1]+h/2*k2[1]))
        k4 = rhs(al+h, (y[0]+h*k3[0], y[1]+h*k3[1]))
        y = (y[0]+h/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), y[1]+h/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1]))
        al += h
    return y[1] - math.pi/4


def float_guess(q):
    import math
    grid = [0.02 + i*(0.765-0.02)/150 for i in range(151)]
    prev = None
    for x in grid:
        try:
            g = float_rk4_G(x, q, 2000)
        except (ZeroDivisionError, ValueError, OverflowError):
            prev = None
            continue
        if prev is not None and prev[1] < 0 < g:
            a, b, ga, gb = prev[0], x, prev[1], g
            for _ in range(60):
                m = 0.5*(a+b)
                gm = float_rk4_G(m, q, 4000)
                if gm < 0:
                    a = m
                else:
                    b = m
            return 0.5*(a+b)
        prev = (x, g)
    raise RuntimeError("no sign change found")


def G_eval(theta0, q, N, tol, var=False):
    """theta(pi/2) - pi/4 (and, if var, d/dtheta0 of it) for initial theta0 (ball)."""
    if var:
        y0 = [PI/2, theta0, arb(0), arb(0), arb(1)]
        y, info = integrate(y0, arb(0), PI/2, q, N=N, tol=tol, with_z='pv')
        return y[1] - PI/4, y[4], info
    y0 = [PI/2, theta0, arb(0)]
    y, info = integrate(y0, arb(0), PI/2, q, N=N, tol=tol, with_z=False)
    return y[1] - PI/4, None, info


def certify(q, N=30, tol_exp=40, eta=1e-4, verbose=True, full_period=False):
    tol = arb(10) ** (-tol_exp)
    t0 = time.time()
    out = {'q': q}
    # 1. starting guess (non-rigorous) and refinement by secant iteration on midpoints
    x = arb(float_guess(q))
    x1 = x + arb(10) ** (-9)
    g0 = G_eval(x, q, N, tol)[0].mid()
    g1 = G_eval(x1, q, N, tol)[0].mid()
    for _ in range(12):
        if g1 == g0:
            break
        x2 = (x1 - g1 * (x1 - x) / (g1 - g0)).mid()
        x, g0 = x1, g1
        x1 = arb(x2)
        g1 = G_eval(x1, q, N, tol)[0].mid()
        if abs(g1) < arb(10) ** (-(tol_exp - 8)):
            break
    m = arb(x1.mid())
    # 2. interval Newton on I = [m - eta, m + eta]:  N(I) = m - G(m)/G'(I)
    Gm = G_eval(m, q, N, tol)[0]
    I = arb(m, arb(eta))
    _, dG, _ = G_eval(I, q, N, tol, var=True)
    if not (dG > 0):
        raise RuntimeError("G'(I) not certified positive: %s" % dG)
    Nint = m - Gm / dG
    if not I.contains_interior(Nint):
        raise RuntimeError("interval Newton: N(I) not inside I")
    th0 = Nint            # unique zero of G in I, enclosed by Nint
    out.update(theta0=th0, dG=dG, eta=eta)
    # 3. profile + z on alpha in [0, pi/2] for ALL theta0 in the enclosure
    y0 = [PI/2, th0, arb(0), arb(1), arb(0)]
    yq, info1 = integrate(y0, arb(0), PI/2, q, N=N, tol=tol, with_z=True)
    # consistency: theta(pi/2) must contain pi/4 (closing condition)
    if not (yq[1] - PI/4).contains(0):
        raise RuntimeError("closing-condition enclosure does not contain 0")
    rmax, Tq = yq[0], yq[2]
    # 4. continue to alpha = pi (t = T/2)
    yh, info2 = integrate(yq, PI/2, PI, q, N=N, tol=tol, with_z=True)
    zh, wh = yh[3], yh[4]
    # W(T/2) = (EG(0)/EG(T/2))^{(q-1)/2} with EG = sin^4 r sin^2(2 theta)/4 (equals 1 by symmetry)
    EG0 = (2 * th0).sin() ** 2 / 4
    EGh = yh[0].sin() ** 4 * (2 * yh[1]).sin() ** 2 / 4
    W = (EG0 / EGh) ** (arb(q - 1) / 2)
    zpT = 2 * zh * wh / W
    certified = bool(zpT > 0)
    # consistency checks (Lemma: u(T/2) = -1 and W(T/2) = 1 exactly); not used as inputs
    if not (zh.contains(-1) and W.contains(1)):
        raise RuntimeError("consistency check u(T/2) = -1, W(T/2) = 1 failed")
    # hypotheses
    hyp = {
        'theta0_in_(0,pi/4)': bool(th0 > 0) and bool(th0 < PI / 4),
        'D>0_on_[0,pi/2]': bool(info1['Dmin'] > 0),
        'rmax_in_(pi/2,pi)': bool(rmax > PI / 2) and bool(rmax < PI),
        'theta_range_in_(0,pi/2)': bool(info1['th_range'] > 0) and bool(info1['th_range'] < PI / 2),
        'r_range_in_(0,pi)': bool(info1['r_range'] > 0) and bool(info1['r_range'] < PI),
    }
    out.update(rmax=rmax, r0=PI - rmax, T=4 * Tq, zT2=zh, wT2=wh, W=W, zpT=zpT,
               hyp=hyp, steps=info1['steps'] + info2['steps'],
               Dmin_quarter=info1['Dmin'], Dmin_half=min(info1['Dmin'], info2['Dmin']),
               t_half=yh[2])
    if full_period:
        yf, info3 = integrate(yh, PI, 2 * PI, q, N=N, tol=tol, with_z=True)
        out.update(zpT_direct=yf[4], zT_direct=yf[3], r_T=yf[0], th_T=yf[1], T_direct=yf[2],
                   Dmin_full=min(out['Dmin_half'], info3['Dmin']))
        certified = certified and bool(yf[4] > 0)
    out['certified'] = certified and all(hyp.values())
    out['time'] = time.time() - t0
    if verbose:
        report(out)
    return out


def fmt(x, d=20):
    """Print an outward decimal ball, including rounding of the midpoint."""
    return x.str(d, radius=True, more=True)


def decimal_bound(x, places, *, upper=False):
    """Return a decimal endpoint rounded outward to the requested places."""
    scaled = x * 10**places
    endpoint = scaled.upper().ceil() if upper else scaled.lower().floor()
    return format(Decimal(int(endpoint.unique_fmpz())).scaleb(-places), 'f')


def csv_ball(x, digits):
    midpoint, _, radius = fmt(x, digits).strip('[]').partition('+/-')
    return midpoint.strip() or '0', radius.strip() or '0'


def report(o):
    q = o['q']
    print("q = %d  (M = S^%d x S^%d x S^1 in S^%d, lambda target 2q-1 = %d)" % (q, q-1, q-1, 2*q, 2*q-1))
    print("  theta0 (unique zero of G in [m-%g, m+%g])  = %s" % (o['eta'], o['eta'], fmt(o['theta0'], 30)))
    print("  G'(I)                                      = %s" % fmt(o['dG'], 8))
    print("  r0 = pi - r(T/4)                           = %s" % fmt(o['r0'], 25))
    print("  T                                          = %s" % fmt(o['T'], 25))
    print("  min D over [0,T/4] boxes (alpha' > 0)      >= %s" % decimal_bound(o['Dmin_quarter'], 7))
    print("  z(T/2) (structurally = -1)                 = %s" % fmt(o['zT2'], 25))
    print("  W(T/2) (structurally = 1)                  = %s" % fmt(o['W'], 25))
    print("  z'(T) = 2 z(T/2) z'(T/2) / W(T/2)          = %s" % fmt(o['zpT'], 25))
    if 'zpT_direct' in o:
        print("  z'(T) by direct integration over [0,T]     = %s" % fmt(o['zpT_direct'], 25))
        print("  (r,theta)(T) - (pi/2, theta0)              = %s , %s" % (fmt(o['r_T'] - PI/2, 5), fmt(o['th_T'] - o['theta0'], 5)))
    for k, v in o['hyp'].items():
        print("  hypothesis %-28s %s" % (k, 'OK' if v else 'FAILED'))
    print("  steps %d, time %.1f s" % (o['steps'], o['time']))
    if o['certified']:
        lo = decimal_bound(o['zpT'], 6)
        print("CERTIFIED q=%d: z'(T) in %s > 0 (margin: z'(T) >= %s)" % (q, fmt(o['zpT'], 12), lo))
    else:
        print("NOT CERTIFIED q=%d" % q)


def parse_qs(args):
    qs = []
    for a in args:
        if a.startswith('-'):
            continue
        if ':' in a:                      # a:b  (inclusive)  or a:b:step
            p = [int(x) for x in a.split(':')]
            qs += list(range(p[0], p[1] + 1, p[2] if len(p) > 2 else 1))
        else:
            qs.append(int(a))
    return qs or [2]


def csv_line(o):
    return ",".join([str(o['q']), *csv_ball(o['theta0'], 30),
                     o['r0'].str(20, radius=False), o['T'].str(20, radius=False),
                     *csv_ball(o['zpT'], 20), decimal_bound(o['Dmin_quarter'], 7),
                     decimal_bound(o['dG'], 5), decimal_bound(o['dG'], 5, upper=True),
                     str(o['certified']), "%.1f" % o['time']])


if __name__ == "__main__":
    qs = parse_qs(sys.argv[1:])
    csv = None
    for a in sys.argv[1:]:
        if a.startswith('--csv='):
            csv = a[6:]
    full = '--full' in sys.argv
    allok = True
    for q in qs:
        try:
            o = certify(q, full_period=full)
        except Exception as e:          # report and continue
            print("NOT CERTIFIED q=%d: %s" % (q, e))
            allok = False
            continue
        allok = allok and o['certified']
        if csv:
            with open(csv, 'a') as fh:
                fh.write(csv_line(o) + "\n")
        sys.stdout.flush()
    sys.exit(0 if allok else 1)
