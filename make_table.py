#!/usr/bin/env python3
"""Merge results/batch_*.csv into results/certified.csv and write table_selected.tex."""
import glob
import math
import sys

HDR = "q,theta0_mid,theta0_rad,r0_mid,T_mid,zpT_mid,zpT_rad,Dmin_quarter_lb,dG_lo,dG_hi,certified,time_s"
rows = {}
for f in sorted(glob.glob('results/batch_*.csv')):
    for line in open(f):
        p = line.strip().split(',')
        if len(p) == 12:
            rows[int(p[0])] = p
qs = sorted(rows)
with open('results/certified.csv', 'w') as fh:
    fh.write(HDR + "\n")
    for q in qs:
        fh.write(",".join(rows[q]) + "\n")
cert = [q for q in qs if rows[q][10] == 'True']
# largest Q such that every q in 2..Q is certified
Q = 1
while Q + 1 in rows and rows[Q + 1][10] == 'True':
    Q += 1
maxrad = max(float(rows[q][6]) for q in cert)
minz = min(float(rows[q][5]) for q in cert)
print("rows %d, certified %d, contiguous range 2..%d, max radius z'(T) %.2e, min z'(T) %.6f, total time %.0f s"
      % (len(qs), len(cert), Q, maxrad, minz, sum(float(rows[q][11]) for q in qs)))


def trunc(s, d):
    """truncate a decimal string to d digits after the point (no rounding)."""
    i = s.index('.')
    return s[:i + 1 + d]


sel = [q for q in [2, 3, 4, 5, 10, 11, 20, 50, 100, 150, 200, 250, 260, 300, 400, 500] if q in rows]
with open('table_selected.tex', 'w') as fh:
    fh.write("\\begin{tabular}{rllll}\n\\toprule\n")
    fh.write("$q$ & $\\theta_0^*$ & $r_0$ & $u'(T)$ & $\\min D$ \\\\\n\\midrule\n")
    for q in sel:
        p = rows[q]
        fh.write("%d & %s & %s & %s & %s \\\\\n" % (q, trunc(p[1], 12), trunc(p[3], 12), trunc(p[5], 12),
                                                   trunc(p[7], 3)))
    fh.write("\\bottomrule\n\\end{tabular}\n")
