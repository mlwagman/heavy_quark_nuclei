"""Paper Fig. 3: structure of the LO bound state against the separation R of the two baryons (atomic units), from
structure2.py output (655k samples, errors from the spread of independent chains).
(a) distribution of R with the asymptotic form exp(-2 kappa R), kappa = (2 M B)^(1/2), M = 3 m_Q / 2;
(b) weight of the state outside the color-singlet product of the two baryons (most compact partition);
(c) potential energy relative to two free baryons.
usage: python plots/fig3_structure.py struct2.npz r_rms B out.pdf"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
d = np.load(sys.argv[1])
r_rms, B, out = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
R = d["Rsep"]
Wk = R.shape[0]
edges = np.linspace(0, 8, 33)
mid = 0.5 * (edges[1:] + edges[:-1])
bw = edges[1] - edges[0]
idx = np.digitize(R, edges) - 1


def binned(x):
    mu, er = np.full(len(mid), np.nan), np.full(len(mid), np.nan)
    for b in range(len(mid)):
        m = idx == b
        n = m.sum(1)
        if n.sum() < 500:
            continue
        s = np.where(m, x, 0).sum(1)
        mu[b] = s.sum() / n.sum()
        er[b] = np.sqrt(np.sum((s - mu[b] * n) ** 2)) / n.sum()
    return mu, er


cnt = np.stack([(idx == b).sum(1) for b in range(len(mid))], 1).astype(float)
P = cnt.sum(0) / (cnt.sum() * bw)
Pe = cnt.std(0, ddof=1) * np.sqrt(Wk) / (cnt.sum() * bw)
kap = np.sqrt(3 * B)
tail = (mid > 4.5) & (mid < 7.8)
A = np.exp(np.mean(np.log(P[tail]) + 2 * kap * mid[tail]))
h, he = binned(d["h_nat"])
v, ve = binned(d["V_out"] + d["V_in"] - 2 * float(d["V3"]))

fig, ax = plt.subplots(3, 1, figsize=(W1, 4.25), sharex=True, gridspec_kw={"hspace": 0.08, "height_ratios": [1, 1, 1]})
for a in ax:
    a.axvspan(0, 2.3, color=COL["blue"], alpha=0.07, lw=0)
ax[0].errorbar(mid, P, yerr=Pe, fmt="o", color=COL["black"], ms=2.6, lw=0.7, zorder=3)
xx = np.linspace(3.9, 8, 60)
ax[0].plot(xx, A * np.exp(-2 * kap * xx), color=COL["red"], lw=1.0, zorder=4)
ax[0].text(5.7, 2.3 * A * np.exp(-2 * kap * 5.7), r"$\propto e^{-2\kappa R}$", color=COL["red"], fontsize=8)
ax[0].axvline(2 * r_rms, color=COL["grey"], ls=(0, (3, 2)), lw=0.7)
ax[0].text(2 * r_rms + 0.1, 0.02, r"$2r_\Omega$", color=COL["grey"], fontsize=7.5, va="bottom")
ax[0].set(ylabel=r"$P(R)$", ylim=(0, 0.44))
ax[1].errorbar(mid, h, yerr=he, fmt="o", color=COL["purple"], ms=2.6, lw=0.7)
ax[1].set(ylabel=r"$1-|\langle\mathbf{1}\otimes\mathbf{1}|\Psi\rangle|^2$", ylim=(0, 0.75))
ax[2].axhline(0, color=COL["grey"], lw=0.5)
ax[2].errorbar(mid, v, yerr=ve, fmt="o", color=COL["blue"], ms=2.6, lw=0.7)
ax[2].set(xlabel=r"$R$ (a.u.)", ylabel=r"$\Delta\langle V\rangle$ (a.u.)", xlim=(0, 8), ylim=(-4.3, 0.9))
ax[2].set_yticks([-4, -3, -2, -1, 0])
for k, a in enumerate(ax):
    a.text(0.965, 0.9 if k < 2 else 0.14, f"({'abc'[k]})", transform=a.transAxes, va="top" if k < 2 else "bottom", ha="right", fontsize=8.5)
    a.set_xticks(range(0, 9))
fig.align_ylabels(ax)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("median R", np.median(R), "h overall", d["h_nat"].mean(), "kappa", kap)
