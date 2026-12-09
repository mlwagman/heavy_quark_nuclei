"""Binding of the 6b relative to the two-baryon Coulomb binding, Delta / |2 E_QQQ|, against the quark mass:
NLO static SVM mass scan (results/6b_m*.log, alpha_s run from the b tune or from PDG), the b-mass NLO
scale variations (static and with the first-order m alpha^4 terms), and the LO value, which is mass independent.
usage: python plots/mass_plot.py results out.pdf"""
import glob
import json
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res, out = sys.argv[1], sys.argv[2]
scan = {"btune": [], "pdg": [], "ctune": []}
for f in glob.glob(os.path.join(res, "6b_m*.log")):
    h = open(f).readline()
    thr = float(re.search(r"2E = (\S+)", h).group(1))
    E = float(re.search(r"E0=(\S+)", [l for l in open(f) if l.startswith("K=")][-1]).group(1))
    m, kind = re.search(r"6b_m([\d.]+)_(\w+)\.log", f).groups()
    scan[kind].append((float(m), (E - thr) / abs(thr), 1000 * float(m) * (E - thr)))
lo = json.load(open(os.path.join(res, "6b_LO_an.json")))["E0"], json.load(open(os.path.join(res, "bbb_LO_an.json")))["E0"]
r_lo = (lo[0] - 2 * lo[1]) / abs(2 * lo[1])
tune = {0.5: 5072.2, 1: 5039.6, 2: 5022.5}
bm = []
for mu, mb in tune.items():
    t = "0.5" if mu == 0.5 else str(mu)
    a, b = (json.load(open(os.path.join(res, f"{s}_NLO_mu{t}_an.json"))) for s in ("6b", "bbb"))
    d0 = a["E0"] - 2 * b["E0"]
    d1 = d0 + a["fo"]["sum_first_order"] - 2 * b["fo"]["sum_first_order"]
    bm.append((mb / 1000, d0 / abs(2 * b["E0"]), d1 / abs(2 * b["E0"] + 2 * b["fo"]["sum_first_order"]), d0 * mb, d1 * mb))
bm = np.array(bm)

plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
fig, ax = plt.subplots(figsize=(4.8, 3.3))
for kind, mk, lab in (("btune", "o", r"NLO, $\alpha_s$ run from the $b$ tune"), ("pdg", "s", r"NLO, $\alpha_s$ from PDG")):
    v = np.array(sorted(scan[kind] + (scan["ctune"] if kind == "btune" else [])))
    ax.plot(v[:, 0], -100 * v[:, 1], mk + "-", color="C0" if kind == "btune" else "C2", ms=4, lw=0.8, label=lab)
    for m, r, d in v:
        if kind == "btune":
            ax.annotate(f"{d:.0f} MeV", (m, -100 * r), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color="C0")
ax.errorbar([bm[:, 0].mean()], [-100 * bm[:, 2].mean()], yerr=[[100 * (bm[:, 2].max() - bm[:, 2].mean())], [100 * (bm[:, 2].mean() - bm[:, 2].min())]],
            fmt="D", color="C3", ms=4, capsize=2, label=r"NLO at $m_b$ with $m\alpha^4$ terms, $\mu$ varied")
ax.axhline(-100 * r_lo, color="k", ls="--", lw=0.8)
ax.text(1.1, -100 * r_lo + 0.03, "LO (any mass)", fontsize=8)
ax.set(xscale="log", xlabel=r"$m_Q$ (GeV)", ylabel=r"$-\Delta E/|2E_{QQQ}|$ (%)", ylim=(0, 1.6), xlim=(1, 2000))
ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=160)
print("LO ratio", r_lo, " b-mass NLO (static, with first order) MeV:", np.round(bm[:, 3:], 2).tolist())
