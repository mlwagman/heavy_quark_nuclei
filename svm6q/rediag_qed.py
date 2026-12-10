"""Binding energy with the QED static potential alpha_em Q_q^2 / r_ij on every quark pair, in existing bases
(variational in those bases), for 6Q and for the baryon threshold.
usage: python rediag_qed.py six.npz bbb.npz alpha_s mu_over_m nf qed m_MeV order out.json [Bc_of_six_file.npz]
(qed = alpha_em Q_q^2; mu_over_m <= 0 uses mu = 4 alpha_s m; order LO or NLO)"""
import json
import sys
import time

import numpy as np

import svm as S

f6, f3, alpha, mu, nf, qed, m, order, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), \
    int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7]), sys.argv[8], sys.argv[9]
t = time.time()
res = dict(alpha=alpha, mu_over_m=mu, nf=nf, qed=qed, m_MeV=m, order=order)
for name, f in (("bbb", f3), ("6b", f6)):
    sy = S.System(name, alpha=alpha, order=order, nf=nf, mu=mu, qed=qed)
    d = dict(np.load(f))
    if name == "6b" and len(sys.argv) > 10:
        d["Us"] = d["Us"] @ (sy.Bc.T @ np.load(sys.argv[10])["Bc"]).T
    Sm, Hm = S.full_matrices(sy, d["As"], d["Us"])
    res[f"E_{name}"] = float(S.canon(Sm, Hm)[0][0])
    res[f"S_dev_{name}"] = float(np.abs(Sm - d["S"]).max() / np.abs(d["S"]).max())
res["B_au"] = 2 * res["E_bbb"] - res["E_6b"]
res["B_MeV"] = res["B_au"] * m
res["ratio_pct"] = 100 * res["B_au"] / abs(2 * res["E_bbb"])
res["t"] = time.time() - t
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
