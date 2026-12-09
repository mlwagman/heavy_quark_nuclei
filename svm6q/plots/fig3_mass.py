"""Paper Fig. 3: static NLO binding of J=0 Omega_QQQ Omega_QQQ relative to the two-baryon energy against m_Q,
with the b-mass result including the m alpha^4 terms (spread over mu) and the LO value.
usage: python plots/fig3_mass.py results out.pdf"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
res, out = sys.argv[1], sys.argv[2]
scan = {"btune": [], "pdg": [], "ctune": []}
for f in glob.glob(os.path.join(res, "6b_m*.log")):
    h = open(f).readline()
    thr = float(re.search(r"2E = (\S+)", h).group(1))
    E = float(re.search(r"E0=(\S+)", [l for l in open(f) if l.startswith("K=")][-1]).group(1))
    m, kind = re.search(r"6b_m([\d.]+)_(\w+)\.log", f).groups()
    scan[kind].append((float(m), (E - thr) / abs(thr), 1000 * float(m) * (E - thr)))
a, b = (json.load(open(os.path.join(res, f"{s}_LO_an.json"))) for s in ("6b", "bbb"))
r_lo = (a["E0"] - 2 * b["E0"]) / abs(2 * b["E0"])
tune = {0.5: 5072.2, 1: 5039.6, 2: 5022.5}
bm = []
for mu, mb in tune.items():
    t = "0.5" if mu == 0.5 else str(mu)
    a, b = (json.load(open(os.path.join(res, f"{s}_NLO_mu{t}_an.json"))) for s in ("6b", "bbb"))
    d0 = a["E0"] - 2 * b["E0"]
    d1 = d0 + a["fo"]["sum_first_order"] - 2 * b["fo"]["sum_first_order"]
    bm.append((mb / 1000, -100 * d0 / abs(2 * b["E0"]), -100 * d1 / abs(2 * b["E0"] + 2 * b["fo"]["sum_first_order"]), d0 * mb))
bm = np.array(bm)

fig, ax = plt.subplots(figsize=(W1, 2.35))
ax.axhline(-100 * r_lo, color=COL["grey"], ls=(0, (4, 2)), lw=0.8)
ax.text(1500, -100 * r_lo + 0.025, r"LO, any $m_Q$", fontsize=7.5, color=COL["grey"], ha="right")
pdg = np.array(sorted(scan["pdg"]))
bt = np.array(sorted(scan["btune"] + scan["ctune"] + [(bm[1, 0], bm[1, 1] / -100, bm[1, 3])]))
ax.plot(pdg[:, 0], -100 * pdg[:, 1], "s", mfc="white", mec=COL["green"], mew=0.8, ms=3.6, label=r"NLO, $\alpha_s$ from PDG", zorder=3)
ax.plot(bt[:, 0], -100 * bt[:, 1], "o-", color=COL["blue"], ms=3.6, lw=0.8, label=r"NLO, $\alpha_s$ from the $b$ tune", zorder=4)
for m, r, d in bt:
    ax.annotate(rf"${-d:.0f}$", (m, -100 * r), textcoords="offset points", xytext=(0, -10.5), ha="center", fontsize=6.8, color=COL["blue"])
lo, hi = bm[:, 2].min(), bm[:, 2].max()
ax.errorbar([bm[1, 0] * 1.18], [bm[1, 2]], yerr=[[bm[1, 2] - lo], [hi - bm[1, 2]]], fmt="D", color=COL["red"], ms=3.2,
            capsize=1.8, elinewidth=0.8, label=r"NLO at $m_b$ with $m_Q\alpha_s^4$ terms", zorder=5)
ax.set_xscale("log")
ax.set(xlim=(1.2, 1800), ylim=(0.3, 1.42), xlabel=r"$m_Q$ (GeV)", ylabel=r"$(2E_\Omega - E_{6Q})/|2E_\Omega|$ (\%)")
ax.text(0.03, 0.73, r"numbers: $2E_\Omega - E_{6Q}$ (MeV)", transform=ax.transAxes, ha="left", fontsize=6.8, color=COL["blue"])
ax.legend(loc="lower right", fontsize=7, borderaxespad=0.3)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("LO", -100 * r_lo, "b-mass", bm.tolist())
