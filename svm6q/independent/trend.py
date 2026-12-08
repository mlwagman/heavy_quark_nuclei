"""Collect Delta(K) from SVM logs and fit Delta(K) = D_inf + a K^-p."""
import sys, re
import numpy as np
from scipy.optimize import curve_fit

pts = {}
for fn in sys.argv[1:]:
    for line in open(fn):
        m = re.match(r'^(\d+) E6=(\S+)\s+Delta=(\S+)', line)
        if m:
            pts[int(m.group(1))] = float(m.group(3))
K = np.array(sorted(pts)); D = np.array([pts[k] for k in K])
for k in [50, 100, 150, 200, 300, 400, 500, 600, 650, 700, 800]:
    if k in pts:
        print(k, f'{pts[k]:+.6f}')
f = lambda k, d, a, p: d + a * k ** (-p)
for kmin in [100, 150, 200, 300]:
    sel = K >= kmin
    if sel.sum() < 6:
        continue
    try:
        popt, pcov = curve_fit(f, K[sel], D[sel], p0=(D[-1] - 0.003, 1.0, 1.0), maxfev=20000)
        print(f'fit K>={kmin}: Delta_inf = {popt[0]:+.5f}  a = {popt[1]:.3g}  p = {popt[2]:.2f}')
    except Exception as e:
        print('fit failed', kmin, e)
