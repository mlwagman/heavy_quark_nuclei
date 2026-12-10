"""Paper Fig. 3: structure of the LO bound state against the separation R of the two baryons (atomic units), from
structure2.py output (655k samples; bands are one standard deviation from the spread of independent chains).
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
edges = np.linspace(0, 8, 41)
mid = 0.5 * (edges[1:] + edges[:-1])
bw = edges[1] - edges[0]
idx = np.digitize(R, edges) - 1


def binned(x):
    mu, er = np.full(len(mid), np.nan), np.full(len(mid), np.nan)
    for b in range(len(mid)):
        m = idx == b
        n = m.sum(1)
        if n.sum() < 2000:
            continue
        s = np.where(m, x, 0).sum(1)
        mu[b] = s.sum() / n.sum()
        er[b] = np.sqrt(np.sum((s - mu[b] * n) ** 2)) / n.sum()
    return mu, er


cnt = np.stack([(idx == b).sum(1) for b in range(len(mid))], 1).astype(float)
P = cnt.sum(0) / (cnt.sum() * bw)
kap = np.sqrt(3 * B)
tail = (mid > 4.5) & (mid < 7.8)
A = np.exp(np.mean(np.log(P[tail]) + 2 * kap * mid[tail]))
h, he = binned(d["h_nat"])
v, ve = binned(d["V_out"] + d["V_in"] - 2 * float(d["V3"]))

ink, c0, c1, c2 = COL["black"], "#1b4f8a", "#8c2d6b", COL["red"]
fig, ax = plt.subplots(2, 1, figsize=(W1, 2.75), sharex=True, gridspec_kw={"hspace": 0.07})
# (a) separation
xs = np.repeat(edges, 2)[1:-1]
ax[0].fill_between(xs, 0, np.repeat(P, 2), color=c0, alpha=0.16, lw=0)
ax[0].step(edges[:-1], P, where="post", color=c0, lw=0.9)
xx = np.linspace(3.6, 8, 80)
ax[0].plot(xx, A * np.exp(-2 * kap * xx), color=c2, lw=1.0, ls=(0, (4, 1.6)))
ax[0].text(5.35, 0.115, r"$e^{-2\kappa R}$", color=c2, fontsize=8)
ax[0].axvline(2 * r_rms, color=ink, lw=0.6, ls=(0, (1, 1.5)))
ax[0].text(2 * r_rms + 0.1, 0.025, r"$2r_\Omega$", color=ink, fontsize=7.5, va="bottom")
ax[0].set(ylabel=r"$P(R)$ (a.u.$^{-1}$)", ylim=(0, 0.42))
ax[0].set_yticks([0, 0.2, 0.4])
# (b) potential energy relative to two free baryons
ok = np.isfinite(v)
ax[1].axhline(0, color=ink, lw=0.5)
ax[1].fill_between(mid[ok], np.minimum(v[ok], 0), 0, color=c0, alpha=0.10, lw=0)
ax[1].fill_between(mid[ok], (v - 2 * ve)[ok], (v + 2 * ve)[ok], color=c0, alpha=0.45, lw=0)
ax[1].plot(mid[ok], v[ok], color=c0, lw=1.0)
ax[1].set(xlabel=r"$R$ (a.u.)", ylabel=r"$\Delta V$ (a.u.)", xlim=(0, 8), ylim=(-2.9, 0.7))
ax[1].set_yticks([-2, -1, 0])
for k, a in enumerate(ax):
    a.text(0.965, 0.88 if k < 1 else 0.12, f"({'ab'[k]})", transform=a.transAxes, va="top" if k < 1 else "bottom",
           ha="right", fontsize=8.5)
    a.set_xticks(range(0, 9))
fig.align_ylabels(ax)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
print("median R", np.median(R), "h overall", d["h_nat"].mean(), "kappa", kap, "R where dV crosses 0:",
      mid[ok][np.argmax(v[ok] > 0)])
