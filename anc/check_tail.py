#!/usr/bin/env python3
"""
check_tail.py -- one validated computation that covers ALL Carlotto-Schulz
hypersurfaces S^{q-1} x S^{q-1} x S^1 in S^{2q} with q >= Q0 at once.

Idea (see PROOFS.md, Section B).  Put eps = 1/q, delta = sqrt(eps) and blow up
the profile near (r, theta) = (pi/2, pi/4):
    r = pi/2 + delta x,  theta = pi/4 + delta y,  t = delta s.
Replace the transcendental functions of x, y by auxiliary state variables
    c1 = cos(delta x),  s1 = sin(delta x)/delta,
    c2 = cos(2 delta y), s2 = sin(2 delta y)/delta.
Then (with ' = d/ds) the Carlotto-Schulz / Perdomo system becomes
    alpha' = D := -(2-2eps) cos(a) s2/(c1 c2) + (2-eps) sin(a) s1/c1
    c1' = -eps s1 cos(a),   s1' = c1 cos(a)
    c2' = -2 eps s2 sin(a)/c1,  s2' = 2 c2 sin(a)/c1
    Z'' - (2-2eps)(s1 cos(a)/c1 + s2 sin(a)/(c1 c2)) Z' + (2-eps) Z = 0,
which is POLYNOMIAL/RATIONAL in eps: no division by delta anywhere.  For
eps = 1/q it is exactly the system of check_q.py (Perdomo's z equation with
z_t = Z'/delta).  We therefore run the validated Taylor integrator with eps a
ball containing [0, 1/Q0]; every output encloses the value for every q >= Q0.

alpha is the independent variable (D > 0 is verified on every box).
Initial data at alpha = 0 (the point r = pi/2, theta = theta_0 = min theta):
    s = 0, c1 = 1, s1 = 0, s2 = sigma (< 0), c2 = sqrt(1 - eps sigma^2), Z = 1, Z' = 0.
Shooting function G(sigma; eps) = s2 at alpha = pi/2 (i.e. theta = pi/4).

Usage:  uv run --python 3.12 --with python-flint python check_tail.py [Q0] [pieces]
"""
import sys
import time
from flint import arb, arb_series, ctx

PREC = 128
ctx.prec = PREC
ctx.cap = 400

PI = arb.pi()


class StepFailure(Exception):
    pass


class Dual:
    """value + d/dsigma, for the variational equation (works on arb_series)."""
    __slots__ = ("v", "d")

    def __init__(self, v, d):
        self.v, self.d = v, d

    def __add__(self, o):
        return Dual(self.v + o.v, self.d + o.d) if isinstance(o, Dual) else Dual(self.v + o, self.d)
    __radd__ = __add__

    def __sub__(self, o):
        return Dual(self.v - o.v, self.d - o.d) if isinstance(o, Dual) else Dual(self.v - o, self.d)

    def __rsub__(self, o):
        return Dual(o - self.v, -self.d)

    def __neg__(self):
        return Dual(-self.v, -self.d)

    def __mul__(self, o):
        if isinstance(o, Dual):
            return Dual(self.v * o.v, self.d * o.v + self.v * o.d)
        return Dual(self.v * o, self.d * o)
    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, Dual):
            iv = 1 / o.v
            return Dual(self.v * iv, (self.d * o.v - self.v * o.d) * iv * iv)
        return Dual(self.v / o, self.d / o)

    def __rtruediv__(self, o):
        iv = 1 / self.v
        return Dual(o * iv, -o * self.d * iv * iv)


def rhs_core(c1, s1, c2, s2, sa, ca, eps):
    """Returns D and the alpha-derivatives of (c1, s1, c2, s2, s)."""
    ic1 = 1 / c1
    D = -(2 - 2 * eps) * ca * s2 * ic1 / c2 + (2 - eps) * sa * s1 * ic1
    iD = 1 / D
    return D, iD, [-eps * s1 * ca * iD, c1 * ca * iD,
                   -2 * eps * s2 * sa * ic1 * iD, 2 * c2 * sa * ic1 * iD, iD]


def f_series(Y, A, eps, mode):
    try:
        sa, ca = A.sin_cos()
        if mode == 'pv':
            c1, s1, c2, s2 = (Dual(Y[i], Y[5 + i]) for i in range(4))
            D, iD, F = rhs_core(c1, s1, c2, s2, sa, ca, eps)
            return [F[i].v for i in range(4)] + [F[4].v] + [F[i].d for i in range(4)]
        c1, s1, c2, s2 = Y[0], Y[1], Y[2], Y[3]
        D, iD, F = rhs_core(c1, s1, c2, s2, sa, ca, eps)
        if mode == 'z':
            Z, W = Y[5], Y[6]
            b = (2 - 2 * eps) * (s1 * ca / c1 + s2 * sa / (c1 * c2))
            F += [W * iD, (b * W - (2 - eps) * Z) * iD]
        return F
    except (ValueError, ZeroDivisionError):
        raise StepFailure("denominator ball contains zero")


def D_value(y, al, eps):
    c1, s1, c2, s2 = y[0], y[1], y[2], y[3]
    return -(2 - 2 * eps) * al.cos() * s2 / (c1 * c2) + (2 - eps) * al.sin() * s1 / c1


def f_value(y, al, eps, mode):
    Y = [arb_series([v], prec=1) for v in y]
    A = arb_series([al], prec=1)
    F = f_series(Y, A, eps, mode)
    return [F[i].coeffs()[0] if F[i].coeffs() else arb(0) for i in range(len(y))]


def taylor_coeffs(y0, a0, L, eps, mode):
    m = len(y0)
    Y = [arb_series([v], prec=L) for v in y0]
    A = arb_series([a0, 1], prec=L)
    for _ in range(L - 1):
        F = f_series(Y, A, eps, mode)
        newY = []
        for i in range(m):
            cs = list(F[i].integral().coeffs())[:L]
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


def apriori_box(y0, a0, h, eps, mode):
    H = arb(0).union(h)
    Al = a0.union(a0 + h)
    try:
        F0 = f_value(y0, a0, eps, mode)
    except StepFailure:
        return None
    X = [y0[i] + H * F0[i] for i in range(len(y0))]
    for _ in range(12):
        B = [arb(x.mid(), x.rad() * 2 + abs(x.mid()) * arb(2) ** (-PREC // 2) + arb(10) ** (-30)) for x in X]
        try:
            F = f_value(B, Al, eps, mode)
        except StepFailure:
            return None
        if not all(v.is_finite() for v in F):
            return None
        X = [y0[i] + H * F[i] for i in range(len(y0))]
        if all(B[i].contains_interior(X[i]) for i in range(len(y0))):
            return B, Al
    return None


def step(y0, a0, h, eps, N, mode, tol):
    res = apriori_box(y0, a0, h, eps, mode)
    if res is None:
        raise StepFailure("a-priori box")
    B, Al = res
    cB = taylor_coeffs(B, Al, N + 2, eps, mode)
    hp = h ** (N + 1)
    rem = [cB[i][N + 1] * hp for i in range(len(y0))]
    for v in rem:
        if not v.is_finite() or abs(v).upper() > tol:
            raise StepFailure("remainder")
    c = taylor_coeffs(y0, a0, N + 1, eps, mode)
    y1 = []
    for i in range(len(y0)):
        s = c[i][N]
        for k in range(N - 1, -1, -1):
            s = s * h + c[i][k]
        y1.append(s + rem[i])
    return y1, B, Al, c


def integrate(y0, a_start, a_end, eps, mode, N=20, tol=None, h0=0.05):
    """Validated integration; also returns the hull of each component over all
    a-priori boxes and the minimum certified lower bound of D."""
    tol = tol if tol is not None else arb(10) ** (-14)
    a, y, h_try = a_start, list(y0), h0
    Dmin, hullB, nsteps = None, None, 0
    while True:
        remaining = a_end - a
        last = (remaining - arb(h_try) * 1.0001 < 0) is True or not (remaining > arb(h_try))
        h = remaining if last else arb(h_try)
        try:
            y1, B, Al, c = step(y, a, h, eps, N, mode, tol)
        except StepFailure:
            h_try *= 0.5
            if h_try < 1e-7:
                raise
            continue
        Dv = D_value(B, Al, eps)
        if not (Dv > 0):
            raise RuntimeError("D not certified positive on alpha in %s" % Al)
        Dmin = Dv.lower() if Dmin is None else min(Dmin, Dv.lower())
        hullB = list(B) if hullB is None else [hullB[i].union(B[i]) for i in range(len(B))]
        y = y1
        a = a_end if last else a + h
        nsteps += 1
        if last:
            break
        mags = []
        for i in range(len(y)):
            for k in (N, N - 1):
                ck = float(abs(c[i][k]).upper())
                mags.append(max(ck, 1e-300) ** (1.0 / k))
        rho = 1.0 / max(mags)
        h_try = min(h_try * 2.0, 0.8 * rho * float(tol) ** (1.0 / (N + 1)))
    return y, dict(steps=nsteps, Dmin=Dmin, hull=hullB)


def init_state(sigma, eps, mode):
    c2 = (1 - eps * sigma * sigma).sqrt()
    base = [arb(1), arb(0), c2, sigma, arb(0)]
    if mode == 'pv':
        return base + [arb(0), arb(0), -eps * sigma / c2, arb(1)]
    if mode == 'z':
        return base + [arb(1), arb(0)]
    return base


def G_eval(sigma, eps, var=False, **kw):
    mode = 'pv' if var else 'g'
    y, info = integrate(init_state(sigma, eps, mode), arb(0), PI / 2, eps, mode, **kw)
    return y[3], (y[8] if var else None), info


def float_guess(eps):
    """Non-rigorous bisection for the zero of G (starting guess only)."""
    def G(sig):
        try:
            return float(G_eval(arb(sig), arb(eps), tol=arb(10) ** (-10))[0].mid())
        except Exception:
            return None
    lo, hi = -2.5, -0.5
    glo, ghi = G(lo), G(hi)
    assert glo is not None and ghi is not None and glo < 0 < ghi, (glo, ghi)
    for _ in range(40):
        m = 0.5 * (lo + hi)
        gm = G(m)
        if gm < 0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def certify_piece(e_lo, e_hi, eta=0.02, verbose=True):
    """Certify the criterion for all eps in [e_lo, e_hi] (exact rationals given as arb)."""
    t0 = time.time()
    E = e_lo.union(e_hi)
    m = arb(float_guess(float(E.mid())))
    Gm, _, _ = G_eval(m, E)
    I = arb(m, arb(eta))
    _, dG, infoI = G_eval(I, E, var=True)
    if not (dG > 0):
        raise RuntimeError("G'(I) not certified positive: %s" % dG)
    Nint = m - Gm / dG
    if not I.contains_interior(Nint):
        raise RuntimeError("interval Newton: N(I)=%s not inside I=%s" % (Nint, I))
    sig = Nint
    yq, info1 = integrate(init_state(sig, E, 'z'), arb(0), PI / 2, E, 'z')
    if not yq[3].contains(0):
        raise RuntimeError("closing enclosure does not contain 0")
    yh, info2 = integrate(yq, PI / 2, PI, E, 'z')
    Zh, Wh = yh[5], yh[6]
    hb1 = info1['hull']
    c2init = (1 - E * sig * sig).sqrt()
    hyp = {
        'sigma<0 (theta0<pi/4)': bool(sig < 0),
        'c2(0)>0 (theta0>0)': bool(c2init > 0),
        'D>0 on [0,pi]': bool(info1['Dmin'] > 0) and bool(info2['Dmin'] > 0),
        'c1>0 on [0,pi/2] (0<r<pi)': bool(hb1[0] > 0),
        'c2>0 on [0,pi/2] (0<theta<pi/2)': bool(hb1[2] > 0),
        's1(pi/2)>0 (rmax>pi/2)': bool(yq[1] > 0),
        'c2(pi/2)>0': bool(yq[2] > 0),
        'Z(S/2) contains -1 (consistency)': bool(Zh.contains(-1)),
    }
    ok = bool(Wh < 0) and all(hyp.values())
    if verbose:
        print("eps in [%s, %s]" % (e_lo, e_hi))
        print("  sigma* in", sig, " G'(I) =", dG, " (I = m +/- %g)" % eta)
        print("  S/4 (scaled quarter period) =", yq[4], "  s1(pi/2) =", yq[1])
        print("  min D lower bound =", min(info1['Dmin'], info2['Dmin']))
        iv = lambda x: "[%.6f, %.6f]" % (float(x.lower()), float(x.upper()))
        print("  Z(S/2) in", iv(Zh), "  Z'(S/2) in", iv(Wh))
        print("  => z_t(T)/sqrt(q) = 2 Z Z' in", iv(2 * Zh * Wh), " (using Z(S/2) = -1 exactly:", iv(-2 * Wh), ")")
        for k, v in hyp.items():
            print("   %-40s %s" % (k, v))
        print("  CERTIFIED" if ok else "  FAILED", " (%.1f s)" % (time.time() - t0))
    return ok, dict(sigma=sig, dG=dG, Zh=Zh, Wh=Wh, hyp=hyp)


if __name__ == "__main__":
    Q0 = int(sys.argv[1]) if len(sys.argv) > 1 else 302
    pieces = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    # partition [0, 1/Q0] into `pieces` equal subintervals (exact rational endpoints)
    allok = True
    for k in range(pieces):
        lo = arb(k) / (pieces * Q0)
        hi = arb(k + 1) / (pieces * Q0)
        # make the pieces overlap slightly so that the union surely covers [0, 1/Q0]
        lo = arb(lo.lower()) if k > 0 else arb(0)
        hi = arb(hi.upper())
        ok, _ = certify_piece(lo, hi)
        allok = allok and ok
    print("ALL q >= %d CERTIFIED" % Q0 if allok else "NOT ALL CERTIFIED")
