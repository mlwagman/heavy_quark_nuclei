"""Tetraquarks and pentaquarks: B% at dt -> 0 from the window 1 <= tau < 3 a.u. (gfmccap/, two time steps), shifted by the
change from the window to tau >= 12 a.u. in the long run at the larger time step (gfmclong/).  Thresholds as in
cap_summary.py.  usage: python longtau.py [name=E_thr ...]"""
import glob
import json
import math
import os
import sys

import numpy as np

thr = {s["name"]: s["E_thr"] for s in json.load(open("multi_summary.json"))}
thr.update({a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[1:]})


def groups(f, lo, hi):
    d = np.load(f)
    u = (2 / 3 * float(d["alpha"])) ** 2
    tau = np.arange(d["E"].shape[1]) * eval(str(d["args"]))["dtau"] * u
    return d["E"][:, (tau >= lo) & (tau < hi)].mean(1)


def ms(x):
    return x.mean(), x.std(ddof=1) / math.sqrt(len(x))


print(f"{'state':22s} {'B% dt->0 (1-3)':>16s} {'shift to >=12':>14s} {'B% final':>14s}")
for f in sorted(glob.glob("gfmclong/*.npz")):
    n = os.path.basename(f)[:-4]
    fs = [f"gfmccap/{n}_dt{dt}.npz" for dt in ("0.3125", "0.15625")]
    if n not in thr or not all(os.path.exists(x) for x in fs):
        continue
    (e1, s1), (e2, s2) = ms(groups(fs[0], 1, 3)), ms(groups(fs[1], 1, 3))
    e0, s0 = 2 * e2 - e1, math.hypot(2 * s2, s1)
    dl, sd = ms(groups(f, 12, 1e9) - groups(f, 1, 3))
    t = abs(thr[n])
    b0, bf = 100 * (thr[n] - e0) / t, 100 * (thr[n] - e0 - dl) / t
    print(f"{n:22s} {b0:+9.3f}({100 * s0 / t:.3f}) {-100 * dl / t:+8.3f}({100 * sd / t:.3f}) {bf:+8.3f}({100 * math.hypot(s0, sd) / t:.3f})")
