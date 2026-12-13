"""Plateau check for svmgfmc output: pull of E(0) against E_svm, and E(tau) in tau bins (a.u.) with the slope over
1 <= tau < 3 from a straight-line fit to the group means.  usage: python drift.py run1.npz [run2.npz ...]"""
import math
import os
import sys

import numpy as np

EDGES = (0, 0.5, 1, 2, 3, 6, 12, 24, 48)
for f in sys.argv[1:]:
    d = np.load(f)
    u = (2 / 3 * float(d["alpha"])) ** 2
    tau = np.arange(d["E"].shape[1]) * eval(str(d["args"]))["dtau"] * u
    E, ng, esvm = d["E"], d["E"].shape[0], float(d["E_svm"])
    e0, s0 = E[:, 0].mean(), E[:, 0].std(ddof=1) / math.sqrt(ng)
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        w = (tau >= lo) & (tau < hi)
        if w.sum() < 2:
            break
        g = E[:, w].mean(1) / u                                      # a.u.
        out.append(f"[{lo},{hi}) {g.mean():.5f}({g.std(ddof=1) / math.sqrt(ng):.5f})")
    w = (tau >= 1) & (tau < 3)
    sl = np.array([np.polyfit(tau[w], E[k, w] / u, 1)[0] for k in range(ng)])
    print(f"{os.path.basename(f)[:-4]:28s} pull E(0) {(e0 - esvm) / s0:+6.1f}  tau_max {tau[-1]:5.1f}  "
          f"slope(1-3) {sl.mean():+.5f}({sl.std(ddof=1) / math.sqrt(ng):.5f}) a.u./a.u.  sign {d['sign'][:, -1].mean():.2f}")
    print("    " + "  ".join(out))
