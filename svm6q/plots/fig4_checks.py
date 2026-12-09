"""End Matter figure: (a) variational convergence of E_6Q - 2 E_Omega at LO with the number K of basis states, for the
production code and for the independent code; (b) NLO GFMC at the b mass started from the variational state.
usage: python plots/fig4_checks.py results independent results/gfmc out.pdf"""
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
res, ind, D, out = sys.argv[1:5]
t = open(os.path.join(res, "6b_LO.log")).read()
thr = float(re.search(r"2E = (\S+)", t).group(1))
K1 = np.array([[int(k), float(e)] for k, e in re.findall(r"K=\s*(\d+) E0=(\S+)", t)])
d1 = (K1[:, 1] - thr) / 0.04
K2 = {}
for f in glob.glob(os.path.join(ind, "log_b6_s1*.txt")):
    for k, dl in re.findall(r"^(\d+) E6=\S+\s+Delta=(\S+)", open(f).read(), flags=re.M):
        K2[int(k)] = min(float(dl), K2.get(int(k), 1e9))
k2 = np.array(sorted(K2)); d2 = np.array([K2[k] for k in k2])

fig, ax = plt.subplots(2, 1, figsize=(W1, 3.9), gridspec_kw={"hspace": 0.42})
ax[0].axhline(0, color=COL["black"], lw=0.6)
ax[0].text(1480, 0.0012, r"$2E_\Omega$", ha="right", va="bottom", fontsize=7.5)
ax[0].plot(K1[:, 0], d1, "-", color=COL["blue"], lw=1.0, label="main calculation")
sel = np.unique(np.concatenate([np.searchsorted(k2, np.arange(50, 1001, 50)).clip(0, len(k2) - 1), [len(k2) - 1]]))
ax[0].plot(k2[sel], d2[sel], "o", mfc="white", mec=COL["red"], ms=3.4, mew=0.8, label="independent code", zorder=4)
ax[0].set(xlim=(0, 1520), ylim=(-0.038, 0.012), xlabel=r"number of basis states $K$", ylabel=r"$E_{6Q}-2E_\Omega$ (a.u.)")
ax[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.8), fontsize=7.5)
ax[0].text(0.965, 0.07, "(a) LO", transform=ax[0].transAxes, fontsize=8.5, ha="right")


def blocks(files, alpha, block=1.0):
    Eu, tu = (2 / 3 * alpha) ** 2, 1 / (2 / 3 * alpha) ** 2
    ds = [np.load(os.path.join(D, f)) for f in files]
    n = np.concatenate([d["E"] * d["sign"] for d in ds]) / Eu
    s = np.concatenate([d["sign"] for d in ds])
    tt = ds[0]["tau"] / tu
    nb = int(round(block / (tt[1] - tt[0])))
    k = (len(tt) - 1) // nb
    tb = np.concatenate([[0.0], tt[1:1 + k * nb].reshape(k, nb).mean(1)])
    nB = np.concatenate([n[:, :1], n[:, 1:1 + k * nb].reshape(len(n), k, nb).mean(2)], 1)
    sB = np.concatenate([s[:, :1], s[:, 1:1 + k * nb].reshape(len(s), k, nb).mean(2)], 1)
    G = len(nB)
    est = nB.sum(0) / sB.sum(0)
    jk = np.array([(nB.sum(0) - nB[g]) / (sB.sum(0) - sB[g]) for g in range(G)])
    return tb, est, np.sqrt((G - 1) / G * ((jk - jk.mean(0)) ** 2).sum(0)), sB.mean(0)


aN = 0.275771
Eu = (2 / 3 * aN) ** 2
thrN = 2 * -0.1234825608 / Eu
svm = -0.2489345089 / Eu - thrN
tb, e, er, sg = blocks(["NLOg_K1500_dt1.48_s21.npz", "NLOg_K1500_dt1.48_s22.npz"], aN, block=0.5)
ok = sg > 0.5
ax[1].axhline(svm, color=COL["blue"], lw=1.0)
ax[1].text(4.05, svm + 0.00035, "variational", color=COL["blue"], fontsize=7.5, ha="right", va="bottom")
ax[1].errorbar(tb[ok], e[ok] - thrN, yerr=er[ok], fmt="o", color=COL["red"], ms=3, lw=0.8, capsize=1.3, label="GFMC")
ax[1].set(xlim=(-0.15, 4.15), ylim=(-0.0665, -0.0535), xlabel=r"imaginary time $\tau$ (a.u.)", ylabel=r"$E_{6Q}-2E_\Omega$ (a.u.)")
ax[1].text(0.965, 0.07, r"(b) NLO, $m_Q=m_b$", transform=ax[1].transAxes, fontsize=8.5, ha="right")
ax[1].legend(loc="upper left", fontsize=7.5)
fig.align_ylabels(ax)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
w = (tb >= 1) & (tb < 3)
print("K points", len(K1), len(k2), "final", d1[-1], d2[-1], "| NLO svm", svm, "GFMC blocks 1-3:", np.round(e[w] - thrN, 4), "sign>0.5 until tau", tb[ok][-1])
