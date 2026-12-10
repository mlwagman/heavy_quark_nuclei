"""Binding energy at another renormalisation scale in existing bases (variational in those bases):
H at NLO with coupling alpha = alpha_s(mu) and scale mu (in units of m), n_f; 6b and bbb bases from the mu0 runs.
usage: python rediag_scale.py six.npz bbb.npz alpha mu_over_m nf m_MeV out.json [order] [Bc_of_six_file.npz]"""
import json
import os
import sys
import time

import numpy as np

import svm as S

f6, f3, alpha, mu, nf, m, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), \
    float(sys.argv[6]), sys.argv[7]
t = time.time()
order = sys.argv[8] if len(sys.argv) > 8 else "NLO"
res = dict(alpha=alpha, mu_over_m=mu, nf=nf, m_MeV=m, order=order)
for name, f in (("bbb", f3), ("6b", f6)):
    sy = S.System(name, alpha=alpha, order=order, nf=nf, mu=mu)
    d = dict(np.load(f))
    if name == "6b" and len(sys.argv) > 9:      # colour basis of the machine that built the file -> this one
        d["Us"] = d["Us"] @ (sy.Bc.T @ np.load(sys.argv[9])["Bc"]).T
    Sm, Hm = S.full_matrices(sy, d["As"], d["Us"])
    res[f"E_{name}"] = float(S.canon(Sm, Hm)[0][0])
    res[f"S_dev_{name}"] = float(np.abs(Sm - d["S"]).max() / np.abs(d["S"]).max())
res["B_au"] = 2 * res["E_bbb"] - res["E_6b"]
res["B_MeV"] = res["B_au"] * m
res["ratio_pct"] = 100 * res["B_au"] / abs(2 * res["E_bbb"])
res["t"] = time.time() - t
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
