"""GFMC energy in the window 1 <= tau < 3 a.u. from svmgfmc output: per walker group the mean and the median of E(tau)
over the window; quoted as mean +- error over groups.  Energies in units of m; tau in a.u. = (2/3 alpha)^2 m tau.
usage: python gfmc_window.py run1.npz [run2.npz ...]"""
import math
import sys

import numpy as np

for f in sys.argv[1:]:
    d = np.load(f)
    u = (2 / 3 * float(d["alpha"])) ** 2
    tau = np.arange(d["E"].shape[1]) * eval(str(d["args"]))["dtau"] * u
    w = (tau >= 1) & (tau < 3)
    E = d["E"][:, w]
    mean, med = E.mean(1), np.median(E, 1)
    ng = E.shape[0]
    print(f"{f}: E_svm {float(d['E_svm']):.7f}  mean {mean.mean():.7f}({mean.std(ddof=1) / math.sqrt(ng):.7f})  "
          f"median {med.mean():.7f}({med.std(ddof=1) / math.sqrt(ng):.7f})  min slice {E.min():.5f}  "
          f"sign(3) {d['sign'][:, np.argmin(abs(tau - 3))].mean():.3f}")
