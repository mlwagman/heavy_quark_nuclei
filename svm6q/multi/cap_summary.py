"""Capped GFMC of the tetraquarks and pentaquarks at two time steps: window mean (1 <= tau < 3 a.u.) per dt, linear
extrapolation to dt = 0, and B% = (E_thr - E)/|E_thr|.  Thresholds from multi_summary.json, or extra ones on the
command line as name=E_thr.  usage: python cap_summary.py [name=E_thr ...]"""
import glob
import json
import math
import sys

import numpy as np

thr = {s["name"]: s["E_thr"] for s in json.load(open("multi_summary.json"))}
thr.update({a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[1:]})


def window(f):
    d = np.load(f)
    u = (2 / 3 * float(d["alpha"])) ** 2
    tau = np.arange(d["E"].shape[1]) * eval(str(d["args"]))["dtau"] * u
    E = d["E"][:, (tau >= 1) & (tau < 3)].mean(1)
    return E.mean(), E.std(ddof=1) / math.sqrt(len(E)), float(d["E_svm"])


names = sorted({f.split("/")[-1].rsplit("_dt", 1)[0] for f in glob.glob("gfmccap/*_dt*.npz")})
print(f"{'state':22s} {'E_thr':>11s} {'B_var%':>8s} {'B% dt=0.3125':>14s} {'B% dt=0.15625':>14s} {'B% dt->0':>14s}")
for n in names:
    fs = {dt: f"gfmccap/{n}_dt{dt}.npz" for dt in ("0.3125", "0.15625")}
    if n not in thr or not all(glob.glob(f) for f in fs.values()):
        continue
    (e1, s1, esvm), (e2, s2, _) = window(fs["0.3125"]), window(fs["0.15625"])
    e0, s0 = 2 * e2 - e1, math.hypot(2 * s2, s1)       # linear in dt
    t = thr[n]
    b = lambda e, s: f"{100 * (t - e) / abs(t):+7.3f}({100 * s / abs(t):.3f})"
    print(f"{n:22s} {t:11.7f} {100 * (t - esvm) / abs(t):+8.3f} {b(e1, s1):>14s} {b(e2, s2):>14s} {b(e0, s0):>14s}")
