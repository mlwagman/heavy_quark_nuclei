"""Paper Fig. 2: structure of the LO bound state against the baryon separation R (atomic units).
(a) P(R) with the asymptotic form exp(-2 kappa R), kappa = (2 mu B)^(1/2);  (b) 1x1 weight complement in the most
compact partition for the bound state and for two antisymmetrised free Omega's on the same configurations;
(c) weight outside the span of the ten colour-singlet baryon-pair channels;  (d) net potential energy relative to two
free Omega's.  (a), (d) from structure2.py (all samples, errors over chains), (b), (c) from span_struct.py (subset).
usage: python plots/fig2_structure.py struct2.npz span.npz r_rms B out.pdf"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
d, sp = np.load(sys.argv[1]), np.load(sys.argv[2])
r_rms, B, out = float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
R = d["Rsep"]
Wk = R.shape[0]
edges = np.linspace(0, 8, 33)
mid = 0.5 * (edges[1:] + edges[:-1])
bw = edges[1] - edges[0]


def by_chain(x):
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


def by_sample(r, x):
    idx = np.digitize(r, edges) - 1
    mu, er = np.full(len(mid), np.nan), np.full(len(mid), np.nan)
    for b in range(len(mid)):
        m = idx == b
        if m.sum() < 100:
            continue
        mu[b], er[b] = x[m].mean(), x[m].std(ddof=1) / np.sqrt(m.sum())
    return mu, er


idx = np.digitize(R, edges) - 1
cnt = np.stack([(idx == b).sum(1) for b in range(len(mid))], 1).astype(float)
P = cnt.sum(0) / (cnt.sum() * bw)
Pe = cnt.std(0, ddof=1) * np.sqrt(Wk) / (cnt.sum() * bw)
kap = np.sqrt(3 * B)
tail = (mid > 4.5) & (mid < 7.5)
A = np.exp(np.mean(np.log(P[tail]) + 2 * kap * mid[tail]))
hn, hne = by_sample(sp["Rsep"], sp["h_nat"])
hf, _ = by_sample(sp["Rsep"], sp["h_flat"])
he, _ = by_sample(sp["Rsep"], sp["h_exp"])
hb, _ = by_sample(sp["Rsep"], sp["h_bound"])
wo, woe = by_sample(sp["Rsep"], sp["w_out"])
vs, vse = by_chain(d["V_out"] + d["V_in"] - 2 * float(d["V3"]))

fig, ax = plt.subplots(4, 1, figsize=(W1, 5.4), sharex=True, gridspec_kw={"hspace": 0.07, "height_ratios": [1, 1, 0.9, 1.1]})
ax[0].fill_between(mid, P - Pe, P + Pe, color=COL["grey"], alpha=0.35, lw=0, step="mid")
ax[0].step(mid, P, where="mid", color=COL["black"], lw=0.9)
xx = np.linspace(3.5, 8, 50)
ax[0].plot(xx, A * np.exp(-2 * kap * xx), color=COL["red"], ls=(0, (3, 2)), lw=0.9)
ax[0].text(6.0, 1.6 * A * np.exp(-2 * kap * 6.0), r"$e^{-2\kappa R}$", color=COL["red"], fontsize=7.5)
ax[0].axvline(2 * r_rms, color=COL["orange"], ls=(0, (3, 2)), lw=0.8)
ax[0].text(2 * r_rms + 0.12, 0.45 * np.nanmax(P), r"$2r_\Omega$", color=COL["orange"], fontsize=7.5, va="top")
ax[0].set(ylabel=r"$P(R)$", ylim=(0, 1.15 * np.nanmax(P)))
ax[1].fill_between(mid, np.minimum.reduce([hf, he, hb]), np.maximum.reduce([hf, he, hb]), color=COL["sky"], alpha=0.4, lw=0,
                   label=r"free $\Omega\Omega$, antisymmetrized")
ax[1].plot(mid, hb, color=COL["blue"], lw=0.9, ls=(0, (3, 1.5)), label=r"same, $e^{-\kappa R}/R$")
ax[1].errorbar(mid, hn, yerr=hne, fmt="o", color=COL["purple"], ms=2.8, lw=0.8, label="bound state")
ax[1].set(ylabel=r"$1-|\langle\mathbf{1}\otimes\mathbf{1}|\Psi\rangle|^2$", ylim=(0, 0.75))
ax[1].legend(loc="upper right", fontsize=6.6, handletextpad=0.4, borderaxespad=0.3)
ax[2].errorbar(mid, 1e3 * wo, yerr=1e3 * woe, fmt="s", color=COL["green"], ms=2.6, lw=0.8)
ax[2].set(ylabel=r"$10^3\,w_{\rm pol}$", ylim=(0, 1.25e3 * np.nanmax(wo)))
ax[3].axhline(0, color=COL["grey"], lw=0.5)
ax[3].errorbar(mid, vs, yerr=vse, fmt="^-", color=COL["blue"], ms=2.6, lw=0.8)
ax[3].set(xlabel=r"$R$ (a.u.)", ylabel=r"$\Delta\langle V\rangle$ (a.u.)", xlim=(0, 8), ylim=(-4.2, 0.6))
for k, a in enumerate(ax):
    a.text(0.015, 0.93, f"({'abcd'[k]})", transform=a.transAxes, va="top", fontsize=8)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
ok = np.isfinite(hn)
print("bins R | h_nat | ctrl flat | ctrl exp | ctrl e^-kR/R | w_out | dV")
for b in np.where(ok)[0][::2]:
    print(f"{mid[b]:.2f} {hn[b]:.3f} {hf[b]:.3f} {he[b]:.3f} {hb[b]:.3f} {wo[b]:.5f} {vs[b]:+.3f}")
print("overall w_out", sp["w_out"].mean(), "h_nat", sp["h_nat"].mean(), "flat", sp["h_flat"].mean(), "exp", sp["h_exp"].mean(), "bound", sp["h_bound"].mean())
