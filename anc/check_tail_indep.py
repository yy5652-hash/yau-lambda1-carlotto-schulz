#!/usr/bin/env python3
"""Independent quarter-period certificate. Standard library only, one process.

All enclosures use closed intervals of integers in units of 2^-144. Shooting
uses two strict endpoint signs. Floats only choose the bracket, never certify it.
Run without arguments for the complete tail and the separate q=301 cross-check.
"""
import math
from fractions import Fraction

UNIT = 1 << 144


class Box:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        if lo > hi:
            raise ValueError("reversed interval")
        self.lo, self.hi = lo, hi

    @classmethod
    def rational(cls, n, d=1):
        if d <= 0:
            raise ValueError("positive denominator required")
        return cls(n * UNIT // d, -((-n * UNIT) // d))

    def __add__(self, other):
        return Box(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return Box(self.lo - other.hi, self.hi - other.lo)

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __mul__(self, other):
        products = (self.lo * other.lo, self.lo * other.hi,
                    self.hi * other.lo, self.hi * other.hi)
        return Box(min(products) // UNIT, -(-max(products) // UNIT))

    def __truediv__(self, other):
        if other.lo <= 0 <= other.hi:
            raise ArithmeticError("division through zero")
        reciprocal = Box(UNIT**2 // other.hi, -((-UNIT**2) // other.lo))
        return self * reciprocal

    def sqrt(self):
        if self.lo < 0:
            raise ArithmeticError("negative sqrt")
        low, high = math.isqrt(self.lo * UNIT), math.isqrt(self.hi * UNIT)
        return Box(low, high + (high * high < self.hi * UNIT))

    def hull(self, other):
        return Box(min(self.lo, other.lo), max(self.hi, other.hi))

    def __str__(self):
        # Outward decimal formatting, including for negative integers.
        digits = 18
        power = 10**digits
        def fmt(n):
            a, b = divmod(abs(n), power)
            return f"{'-' if n < 0 else ''}{a}.{b:0{digits}d}"
        return f"[{fmt(self.lo * power // UNIT)}, {fmt(-(-self.hi * power // UNIT))}]"


ZERO, ONE, TWO = (Box.rational(i) for i in range(3))


class Series:
    """Lazy coefficient arithmetic. ODE states supply one new coefficient at a time."""
    def __init__(self, coeff, initial=()):
        self.coeff = coeff
        self.values = list(initial)

    def __getitem__(self, k):
        while len(self.values) <= k:
            self.values.append(self.coeff(len(self.values)))
        return self.values[k]

    @classmethod
    def constant(cls, value):
        return cls(lambda k: ZERO, [value])

    def __add__(a, b):
        return Series(lambda k: a[k] + b[k])

    def __sub__(a, b):
        return Series(lambda k: a[k] - b[k])

    def __mul__(a, b):
        return Series(lambda k: sum((a[j] * b[k-j] for j in range(k+1)), ZERO))

    def __truediv__(a, b):
        def coeff(k):
            known = sum((b[j] * quotient[k-j] for j in range(1, k+1)), ZERO)
            return (a[k] - known) / b[0]
        quotient = Series(coeff)
        return quotient


def field(h, state, e, one, two, mode):
    """Valid over floats, boxes, and interval jets. Last return is d alpha/ds."""
    p, b = state[:2]  # tan(delta*x)/delta, sec(delta*x)*tan(2*delta*y)/delta
    hh = h * h
    cs = (one - hh) / (one + hh)
    sn = two * h / (one + hh)
    k, mass = two - two * e, two - e
    curvature = mass * p * sn - k * b * cs
    speed = (two / (one + hh)) / curvature  # ds/dh
    metric = one + e * p * p
    dp = metric * cs
    db = e * p * b * cs + two * (metric + e * b * b) * sn
    derivatives = [speed * dp, speed * db]
    if mode == "spectrum":
        z, w = state[2:]
        drift = k * (p * cs + b * sn)
        derivatives.extend((speed * w, speed * (drift * w - mass * z)))
    if mode == "variation":
        u, v = state[2:]
        relative = (mass * u * sn - k * v * cs) / curvature
        dm = two * e * p * u
        derivatives.extend((speed * (dm * cs - dp * relative),
                            speed * (e * (u * b + p * v) * cs
                                     + two * (dm + two * e * b * v) * sn
                                     - db * relative)))
    return derivatives, curvature


def jets(h, state, e, degree, mode):
    def missing(k):
        raise ArithmeticError(f"ODE coefficient {k} used before its recurrence")
    y = [Series(missing, [v]) for v in state]
    angle = Series(lambda k: ZERO, [h, ONE])
    c = Series.constant
    rhs, _ = field(angle, y, c(e), c(ONE), c(TWO), mode)
    for k in range(degree):
        div = Box.rational(1, k+1)
        new = [f[k] * div for f in rhs]
        for s, value in zip(y, new):
            s.values.append(value)
    return [s.values for s in y]


def quarter(e, sigma, mode, steps, degree):
    c = (ONE - e * sigma * sigma).sqrt()
    y = [ZERO, sigma / c]
    if mode == "spectrum":
        y += [ONE, ZERO]
    if mode == "variation":
        y += [ZERO, ONE / (c * c * c)]
    step = Box.rational(1, steps)
    span = ZERO.hull(step)
    min_curvature = None
    for j in range(steps):
        start = Box.rational(j, steps)
        slab = start.hull(Box.rational(j+1, steps))
        # Show all trajectories stay in the tube by strict Picard inclusion.
        # Margins only propose a tube. Its adequacy is checked componentwise.
        f, _ = field(start, y, e, ONE, TWO, mode)
        move = [span * v for v in f]
        for attempt in range(12):
            tube = []
            for val, delta in zip(y, move):
                margin = (delta.hi - delta.lo) // 3 + UNIT // (32*steps)
                tube.append(val + Box(delta.lo-margin, delta.hi+margin))
            f, curvature = field(slab, tube, e, ONE, TWO, mode)
            if curvature.lo <= 0:
                raise ArithmeticError(f"nonpositive curvature on step {j}")
            move = [span * v for v in f]
            if all(b.lo < a.lo + d.lo and a.hi + d.hi < b.hi
                   for a, d, b in zip(y, move, tube)):
                break
        else:
            raise ArithmeticError(f"tube inclusion failed on step {j}")
        min_curvature = curvature.lo if min_curvature is None else min(min_curvature, curvature.lo)
        start_coeff = jets(start, y, e, degree-1, mode)
        tube_coeff = jets(slab, tube, e, degree, mode)
        y = []
        for coeff, rest in zip(start_coeff, tube_coeff):
            endpoint = rest[degree]
            for v in reversed(coeff):
                endpoint = endpoint * step + v
            y.append(endpoint)
    return y, Box(min_curvature, min_curvature)


def guess(e):
    """Untrusted RK4/bisection proposal, independent of both archived checkers."""
    def residual(sigma):
        y = [0.0, sigma / math.sqrt(1.0-e*sigma*sigma)]
        steps = 64
        def add(x, slope, step):
            return [v + step*s for v, s in zip(x, slope)]
        def rhs(h, state):
            return field(h, state, e, 1., 2., "profile")[0]
        for j in range(steps):
            t, d = j / steps, 1 / steps
            a = rhs(t, y)
            b = rhs(t+d/2, add(y, a, d/2))
            c = rhs(t+d/2, add(y, b, d/2))
            f = rhs(t+d, add(y, c, d))
            y = [v+d*(i+2*k+2*l+m)/6 for v,i,k,l,m in zip(y,a,b,c,f)]
        return y[1]
    lo, hi = -1.39, -1.35
    for _ in range(25):
        mid = (lo+hi)/2
        if residual(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def certify(e, left, right, steps, degree):
    a, _ = quarter(e, left, "profile", steps, degree)
    b, _ = quarter(e, right, "profile", steps, degree)
    if not a[1].hi < 0 < b[1].lo:
        raise ArithmeticError(f"shooting endpoint signs unresolved: {a[1]} {b[1]}")
    sig = left.hull(right)
    (p, residual, z, _), curvature = quarter(e, sig, "spectrum", steps, degree)
    if sig.hi >= 0 or p.lo <= 0 or not residual.lo <= 0 <= residual.hi:
        raise ArithmeticError("quarter geometry or shooting consistency")
    v = p / (ONE + e * p * p).sqrt()
    ratio = Box.rational(4) * z / v
    if ratio.lo < Box.rational(326,100).hi:
        raise ArithmeticError(f"target bound unresolved: {ratio}")
    return ratio, curvature


def dec(s):
    r = Fraction(s)
    return Box.rational(r.numerator, r.denominator)


def archived_301(sigma, derivative):
    """Compare with outward decimal balls printed in batch_odd.log, after the solve."""
    theta = dec("0.745998586044427838286944829496")
    theta_rad = dec("9.52e-32")
    x = TWO * (theta + Box(-theta_rad.hi, theta_rad.hi))
    # cos(x) through degree 39 with Taylor remainder bounded by |x|^40/40!.
    term = total = ONE
    for k in range(1, 21):
        term = -term * x * x * Box.rational(1, (2*k-1)*(2*k))
        if k < 20:
            total = total + term
    error = max(abs(term.lo), abs(term.hi))
    other_sigma = -Box.rational(301).sqrt() * (total + Box(-error, error))
    centre, rad = dec("60.73252361523487035865158"), dec("1.46e-24")
    other_derivative = centre + Box(-rad.hi, rad.hi)
    for ours, other in ((sigma, other_sigma), (derivative, other_derivative)):
        if not ours.lo <= other.lo <= other.hi <= ours.hi:
            raise ArithmeticError("archived q=301 result outside independent enclosure")
    print(f"archived theta mapped to sigma = {other_sigma}\narchived balls contained = yes")


def main():
    pieces = 16
    coarse = dec("-1.38").hull(dec("-1.36"))
    # A common monotonicity box identifies the same local root across pieces.
    ratios = slopes = curvatures = None
    for j in range(pieces):
        e = Box.rational(j,302*pieces).hull(Box.rational(j+1,302*pieces))
        centre = Box.rational(*guess((j+0.5)/(302*pieces)).as_integer_ratio())
        radius = dec("0.0015")
        left, right = centre-radius, centre+radius
        if not coarse.lo < left.lo < right.hi < coarse.hi:
            raise ArithmeticError("shoot outside common uniqueness box")
        (_, _, _, slope), _ = quarter(e, coarse, "variation", 64, 6)
        if slope.lo <= 0:
            raise ArithmeticError(f"monotonicity unresolved: {slope}")
        ratio, curvature = certify(e, left, right, 64, 6)
        ratios = ratio if ratios is None else ratios.hull(ratio)
        slopes = slope if slopes is None else slopes.hull(slope)
        curvatures = curvature if curvatures is None else curvatures.hull(curvature)
        print(f"piece {j+1:2}/{pieces}  4Z/V = {ratio}", flush=True)
    print(f"tail union 4Z/V = {ratios}\nshoot derivative = {slopes}"
          f"\nminimum curvature lower bounds = {curvatures}", flush=True)
    # A seed from the proposed cross-match. Both residual signs must be verified.
    e = Box.rational(1,301)
    centre, radius = dec("-1.365699872539596"), dec("0.000000000000003")
    left, right = centre-radius, centre+radius
    ratio, _ = certify(e, left, right, 96, 14)
    (_, _, _, slope), _ = quarter(e, coarse, "variation", 64, 6)
    if slope.lo <= 0:
        raise ArithmeticError("q=301 local monotonicity unresolved")
    derivative = ratio * Box.rational(301).sqrt()
    print(f"q=301 sigma = {left.hull(right)}\nz_t(T) = {derivative}")
    archived_301(left.hull(right), derivative)
    print("PASS tail and separate q=301 point")


if __name__ == "__main__":
    main()
