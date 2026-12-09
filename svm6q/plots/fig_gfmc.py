"""Paper figure: GFMC E_6b(tau) - 2 E_Omega (atomic units at each order) from the SVM trial at LO and NLO,
and from the product trial of the earlier GFMC study, with the average sign below.
Groups of all seeds are pooled; points are tau blocks of 1 atomic unit; errors by jackknife over groups.
usage: python plots/fig_gfmc.py results/gfmc out.pdf"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D, out = sys.argv[1], sys.argv[2]


def series(f6s, f3, alpha, au=False, block=1.0):
    Eu, tu = ((1.0, 1.0) if au else ((2 / 3 * alpha) ** 2, 1 / (2 / 3 * alpha) ** 2))
    d3 = np.load(os.path.join(D, f3))
    thr = 2 * d3["E"][:, d3["tau"] >= d3["tau"][-1] / 3].mean() / Eu
    ds = [np.load(os.path.join(D, f)) for f in f6s]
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
    err = np.sqrt((G - 1) / G * ((jk - jk.mean(0)) ** 2).sum(0))
    return tb, est - thr, err, sB.mean(0)


S = [("LO, SVM trial", [f"LOg_K1500_dt1.25_s{i}.npz" for i in (11, 12, 13, 14)], "LO_bbb_dt1.25.npz", 0.3, False, "C0", -0.0275),
     (r"NLO at $m_b$, SVM trial", ["NLOg_K1500_dt1.48_s21.npz", "NLOg_K1500_dt1.48_s22.npz"], "NLO_bbb_dt1.48.npz", 0.275771, False, "C3", -0.0582),
     ("LO, single-channel product trial", ["fast_LO_6b_as0_sign.npz"], "fast_LO_bbb_dt0.1.npz", 1.5, True, "0.45", None)]
plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.9), sharex=True, gridspec_kw={"height_ratios": [2.3, 1], "hspace": 0.08})
for lab, f6, f3, al, au, col, ref in S:
    t, m, e, sg = series(f6, f3, al, au)
    ok = t <= 12.5
    ax[0].errorbar(t[ok], m[ok], yerr=e[ok], fmt="o", ms=2.5, color=col, lw=0.8, capsize=1.5, label=lab)
    if ref is not None:
        ax[0].axhline(ref, color=col, ls="--", lw=0.7)
    ax[1].plot(t[t <= 12.5], sg[t <= 12.5], color=col, lw=1)
ax[0].axhline(0, color="k", lw=0.8)
ax[0].text(12.3, 0.004, r"$2E_\Omega$", ha="right", va="bottom", fontsize=8)
ax[0].set(ylabel=r"$E_{6Q}(\tau)-2E_{\Omega}$", ylim=(-0.08, 0.1), xlim=(-0.3, 12.5))
ax[0].legend(fontsize=7, frameon=False, loc="upper right")
ax[1].set(xlabel=r"$\tau$ (atomic units)", ylabel="sign", ylim=(0, 1.05))
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=170, bbox_inches="tight")
