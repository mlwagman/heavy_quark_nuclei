"""End Matter figure: (a) NLO GFMC from the variational state, E_6Q(tau) - 2E_Omega in atomic units at that order,
against the variational value; (b) average sign of the walker weights for the different trial states.
Groups of all seeds pooled, blocks of 1 a.u., jackknife over groups.  Thresholds from the 64-group GFMC runs.
usage: python plots/fig4_gfmc.py results/gfmc out.pdf"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
D, out = sys.argv[1], sys.argv[2]


def units(alpha, au):
    return (1.0, 1.0) if au else ((2 / 3 * alpha) ** 2, 1 / (2 / 3 * alpha) ** 2)


def blocks(files, alpha, au=False, block=1.0):
    Eu, tu = units(alpha, au)
    ds = [np.load(os.path.join(D, f)) for f in files]
    n = np.concatenate([d["E"] * d["sign"] for d in ds]) / Eu
    s = np.concatenate([d["sign"] for d in ds])
    t = ds[0]["tau"] / tu
    nb = int(round(block / (t[1] - t[0])))
    k = (len(t) - 1) // nb
    tb = np.concatenate([[0.0], t[1:1 + k * nb].reshape(k, nb).mean(1)])
    nB = np.concatenate([n[:, :1], n[:, 1:1 + k * nb].reshape(len(n), k, nb).mean(2)], 1)
    sB = np.concatenate([s[:, :1], s[:, 1:1 + k * nb].reshape(len(s), k, nb).mean(2)], 1)
    G = len(nB)
    est = nB.sum(0) / sB.sum(0)
    jk = np.array([(nB.sum(0) - nB[g]) / (sB.sum(0) - sB[g]) for g in range(G)])
    return tb, est, np.sqrt((G - 1) / G * ((jk - jk.mean(0)) ** 2).sum(0)), sB.mean(0)


aN = 0.275771
d3 = np.load(os.path.join(D, "NLObbb64_dt1.48.npz"))
thr = 2 * d3["E"][:, d3["tau"] >= d3["tau"][-1] / 3].mean() / units(aN, False)[0]
t, e, er, sN = blocks(["NLOg_K1500_dt1.48_s21.npz", "NLOg_K1500_dt1.48_s22.npz"], aN)
svm = (-0.2489345089 - 2 * -0.1234825608) / units(aN, False)[0]
fig, ax = plt.subplots(2, 1, figsize=(W1, 3.3), sharex=True, gridspec_kw={"hspace": 0.08, "height_ratios": [1.3, 1]})
ok = t <= 8.5
ax[0].axhline(svm, color=COL["red"], ls=(0, (4, 2)), lw=0.8)
ax[0].text(12.0, svm - 0.0012, "variational", color=COL["red"], fontsize=7, ha="right", va="top")
ax[0].errorbar(t[ok], e[ok] - thr, yerr=er[ok], fmt="o", color=COL["red"], ms=2.8, lw=0.8, capsize=1.2)
ax[0].set(ylabel=r"$E_{6Q}(\tau)-2E_\Omega$ (a.u.)", ylim=(svm - 0.007, svm + 0.006), xlim=(-0.3, 19.5))
ax[0].text(0.02, 0.9, r"(a) NLO, $m_b$, $\mu_0$", transform=ax[0].transAxes, fontsize=7.5, va="top")
series = [("variational, NLO", ["NLOg_K1500_dt1.48_s21.npz", "NLOg_K1500_dt1.48_s22.npz"], aN, False, COL["red"], "-"),
          ("variational, LO", [f"LOg_K1500_dt1.25_s{i}.npz" for i in (11, 12, 13, 14)], 0.3, False, COL["blue"], "-"),
          (r"product, LO", ["fast_LO_6b_as0_sign.npz"], 1.5, True, COL["grey"], (0, (4, 2))),
          (r"antisym.\ product, LO", ["fast_LO_6b_as1_sign.npz"], 1.5, True, COL["green"], (0, (1.5, 1.5)))]
for lab, f, a_, au, c, ls in series:
    tt, _, _, sg = blocks(f, a_, au)
    m = tt <= 12.3
    ax[1].plot(tt[m], sg[m], color=c, ls=ls, lw=1.0, label=lab)
    ax[1].text(tt[m][-1] + 0.25, sg[m][-1], lab, color=c, fontsize=6.4, va="center", ha="left")
ax[1].set(xlabel=r"$\tau$ (a.u.)", ylabel="average sign", ylim=(0, 1.05))
ax[1].set_xticks([0, 2, 4, 6, 8, 10, 12])
ax[1].text(0.02, 0.12, "(b)", transform=ax[1].transAxes, fontsize=7.5)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
w = (t >= 1) & (t < 3)
print(f"NLO threshold(64 groups) {thr:.6f} ; svm {svm:.5f} ; GFMC 1<=tau<3 blocks: {np.round(e[w] - thr, 4)}")
