#!/usr/bin/env python3
"""
uniq_scan.py -- rigorous scan of the shooting function G on an interval [a, b] of theta_0.

For every theta_0 in [a, b] we certify ONE of:
  (E) the alpha-parametrised integration on [0, pi/2] is valid (D > 0 on all boxes)
      and 0 is not in the enclosure of G(J)   -> no zero of G in J, hence no
      Carlotto-Schulz profile with theta_0 in J;
  (M) D > 0 on all boxes and G'(J) > 0 (variational equation)  -> G strictly
      increasing on J.
If all boxes are of type E or M, the M-boxes form one contiguous chain and G
changes sign across it, then G has exactly one zero in [a, b], so there is exactly
one CS profile with theta_0 in [a, b].

Usage:  python uniq_scan.py q a b
"""
import sys
import time
from flint import arb
import check_q as C

TOL = arb(10) ** (-30)
N = 24


def test_box(lo, hi, q):
    J = arb(lo).union(arb(hi))
    try:
        g, _, _ = C.G_eval(J, q, N, TOL)
    except Exception as e:  # integration not validated on this box
        return 'fail', str(e)[:60]
    if g > 0:
        return 'E+', g
    if g < 0:
        return 'E-', g
    if hi - lo <= 4e-4:
        try:
            _, d, _ = C.G_eval(J, q, N, TOL, var=True)
        except Exception as e:
            return 'fail', str(e)[:60]
        if d > 0:
            return 'M', d
    return 'split', g


def scan(q, a, b, w0=0.02, wmin=1e-5):
    todo = []
    x = a
    while x < b - 1e-15:
        y = min(b, x + w0)
        todo.append((x, y))
        x = y
    done = []
    while todo:
        lo, hi = todo.pop(0)
        kind, info = test_box(lo, hi, q)
        if kind in ('split', 'fail'):
            if hi - lo < wmin:
                done.append((lo, hi, 'UNRESOLVED:' + kind))
                print("  unresolved [%.8f, %.8f] %s" % (lo, hi, kind), flush=True)
                continue
            m = 0.5 * (lo + hi)
            todo[0:0] = [(lo, m), (m, hi)]
            continue
        done.append((lo, hi, kind))
    return sorted(done)


def summarize(done):
    kinds = [k for _, _, k in done]
    unresolved = [d for d in done if d[2].startswith('UNRESOLVED')]
    Ms = [i for i, k in enumerate(kinds) if k == 'M']
    contiguous = Ms == list(range(Ms[0], Ms[-1] + 1)) if Ms else False
    left = kinds[Ms[0] - 1] if Ms and Ms[0] > 0 else None
    right = kinds[Ms[-1] + 1] if Ms and Ms[-1] + 1 < len(kinds) else None
    return dict(n=len(done), nE=sum(k.startswith('E') for k in kinds), nM=len(Ms),
                unresolved=unresolved, contiguous=contiguous, left=left, right=right,
                Mlo=done[Ms[0]][0] if Ms else None, Mhi=done[Ms[-1]][1] if Ms else None)


if __name__ == "__main__":
    q = int(sys.argv[1])
    a, b = float(sys.argv[2]), float(sys.argv[3])
    t0 = time.time()
    done = scan(q, a, b)
    s = summarize(done)
    # sign pattern: all E- left of the M-chain, all E+ right of it
    order_ok = all(k == 'E-' for lo, hi, k in done if s['Mlo'] is not None and hi <= s['Mlo']) and \
        all(k == 'E+' for lo, hi, k in done if s['Mhi'] is not None and lo >= s['Mhi'])
    print("q=%d [%g,%g]: boxes %d (E %d, M %d), unresolved %d, M-chain contiguous %s on [%.8f, %.8f], "
          "signs E- left / E+ right: %s, time %.0f s"
          % (q, a, b, s['n'], s['nE'], s['nM'], len(s['unresolved']), s['contiguous'],
             s['Mlo'] or 0, s['Mhi'] or 0, order_ok, time.time() - t0))
    if not s['unresolved'] and s['contiguous'] and order_ok:
        print("UNIQUE q=%d: G has exactly one zero in [%g, %g]" % (q, a, b))
