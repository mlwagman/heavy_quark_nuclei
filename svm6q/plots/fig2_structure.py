"""Paper Fig. 2: structure of the LO bound state against the baryon separation R (atomic units), from
structure2.py output.  Errors from the spread of independent Metropolis chains.
usage: python plots/fig2_structure.py struct.npz r_rms out.pdf"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
d = np.load(sys.argv[1])
r_rms, out = float(sys.argv[2]), sys.argv[3]
R = d["Rsep"]                                 # (chains, saves)
Wk = R.shape[0]
edges = np.linspace(0, 8, 33)
mid = 0.5 * (edges[1:] + edges[:-1])
bw = edges[1] - edges[0]


def binned(x):
    """mean of x per R bin and its error from the spread of per-chain bin sums (ratio estimator)."""
    idx = np.digitize(R, edges) - 1
    mu, er = np.full(len(mid), np.nan), np.full(len(mid), np.nan)
    for b in range(len(mid)):
        m = idx == b
        n = m.sum(1)
        if n.sum() < 200:
            continue
        s = np.where(m, x, 0).sum(1)
        mu[b] = s.sum() / n.sum()
        er[b] = np.sqrt(np.sum((s - mu[b] * n) ** 2)) / n.sum()
    return mu, er


# P(R) with chain errors
idx = np.digitize(R, edges) - 1
cnt = np.stack([(idx == b).sum(1) for b in range(len(mid))], 1).astype(float)      # (chains, bins)
P = cnt.sum(0) / (cnt.sum() * bw)
Pe = cnt.std(0, ddof=1) * np.sqrt(Wk) / (cnt.sum() * bw)
hn, hne = binned(d["h_nat"])
hm, hme = binned(d["h_min"])
vo, voe = binned(d["V_out"])
vi, vie = binned(d["V_in"] - 2 * float(d["V3"]))
vs, vse = binned(d["V_out"] + d["V_in"] - 2 * float(d["V3"]))

fig, ax = plt.subplots(3, 1, figsize=(W1, 4.3), sharex=True, gridspec_kw={"hspace": 0.07, "height_ratios": [1, 1, 1.25]})
ax[0].fill_between(mid, P - Pe, P + Pe, color=COL["grey"], alpha=0.35, lw=0, step="mid")
ax[0].step(mid, P, where="mid", color=COL["black"], lw=0.9)
ax[0].axvline(2 * r_rms, color=COL["orange"], ls=(0, (3, 2)), lw=0.8)
ax[0].text(2 * r_rms + 0.12, 0.45 * np.nanmax(P), r"$2r_\Omega$", color=COL["orange"], fontsize=7.5, va="top", ha="left")
ax[0].set_xlim(0, 8)
ax[0].set(ylabel=r"$P(R)$", ylim=(0, 1.15 * np.nanmax(P)))
ax[1].errorbar(mid, hn, yerr=hne, fmt="o", color=COL["purple"], ms=3, lw=0.8, label=r"most compact partition")
ax[1].errorbar(mid, hm, yerr=hme, fmt="o", mfc="white", mec=COL["purple"], color=COL["purple"], ms=3, lw=0.8, mew=0.8, label=r"minimum over partitions")
ax[1].set(ylabel=r"$1-|\langle \mathbf{1}\otimes\mathbf{1}|\Psi\rangle|^2$", ylim=(0, 0.75))
ax[1].legend(loc="center right", bbox_to_anchor=(1.0, 0.62), fontsize=6.6, handletextpad=0.3)
ax[2].axhline(0, color=COL["grey"], lw=0.5)
ax[2].errorbar(mid, vo, yerr=voe, fmt="o-", color=COL["blue"], ms=2.6, lw=0.8, label=r"inter-baryon pairs")
ax[2].errorbar(mid, vi, yerr=vie, fmt="s-", color=COL["green"], ms=2.6, lw=0.8, label=r"intra-baryon, minus free $\Omega$'s")
ax[2].errorbar(mid, vs, yerr=vse, fmt="^-", color=COL["black"], ms=2.8, lw=0.8, label="sum")
ax[2].set(xlabel=r"$R$ (a.u.)", ylabel=r"$\langle V\rangle$ at fixed $R$ (a.u.)", xlim=(0, 8))
ax[2].legend(loc="lower right", fontsize=6.6, handletextpad=0.3)
for k, a in enumerate(ax):
    a.text(0.015, 0.93, f"({'abc'[k]})", transform=a.transAxes, va="top", fontsize=8)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
for b in range(len(mid)):
    if np.isfinite(hn[b]):
        print(f"R {mid[b]:.2f}: P {P[b]:.4f}({Pe[b]:.4f}) h_nat {hn[b]:.4f}({hne[b]:.4f}) h_min {hm[b]:.4f} V_out {vo[b]:+.3f}({voe[b]:.3f}) V_in {vi[b]:+.3f}({vie[b]:.3f}) sum {vs[b]:+.3f}({vse[b]:.3f})")
