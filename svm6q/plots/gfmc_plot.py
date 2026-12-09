"""GFMC energies E_6b(tau) - 2 E_bbb in the paper's atomic units, from svmgfmc.py (units m) and fastgfmc.py
(atomic units) outputs.  Groups are independent populations; the estimate is sum_g n_g / sum_g d_g with
n_g = E_g s_g, d_g = s_g (s_g the average sign), errors by jackknife over groups.
Points are averages over tau blocks of BLOCK atomic units (numerator and denominator averaged per group first).
usage: BLOCK=1.0 python plots/gfmc_plot.py out.pdf label=6b.npz:bbb.npz[:au] ..."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def comb(E, s):
    n, d = E * s, s
    G = len(E)
    est = n.sum(0) / d.sum(0)
    jk = np.array([(n.sum(0) - n[g]) / (d.sum(0) - d[g]) for g in range(G)])
    return est, np.sqrt((G - 1) / G * ((jk - jk.mean(0)) ** 2).sum(0))


def load(f6, f3, au):
    d6, d3 = np.load(f6), np.load(f3)
    al = 1.5 if au else float(d6["alpha"])
    Eu, tu = (2 / 3 * al) ** 2, 1 / (2 / 3 * al) ** 2          # energy unit, time unit (m = 1)
    if au:
        Eu, tu = 1.0, 1.0
    t3 = d3["tau"]
    E3 = d3["E"][:, t3 >= t3[-1] / 3].mean(1)
    thr = 2 * E3.mean() / Eu
    thr_err = 2 * E3.std(ddof=1) / np.sqrt(len(E3)) / Eu
    t = d6["tau"] / tu
    B = float(os.environ.get("BLOCK", "0"))
    n, dd = d6["E"] / Eu * d6["sign"], d6["sign"]
    if B > 0:
        nb = int(round(B / (t[1] - t[0])))
        k = (len(t) - 1) // nb
        t = np.concatenate([[0.0], t[1:1 + k * nb].reshape(k, nb).mean(1)])
        n = np.concatenate([n[:, :1], n[:, 1:1 + k * nb].reshape(len(n), k, nb).mean(2)], 1)
        dd = np.concatenate([dd[:, :1], dd[:, 1:1 + k * nb].reshape(len(dd), k, nb).mean(2)], 1)
    est, err = comb(n / dd, dd)
    return t, est - thr, np.hypot(err, thr_err), dd.mean(0), d6


out = sys.argv[1]
plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
fig, ax = plt.subplots(2, 1, figsize=(4.8, 5.0), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
for k, arg in enumerate(sys.argv[2:]):
    lab, files = arg.rsplit("=", 1)
    f = files.split(":")
    t, m, e, sg, d6 = load(f[0], f[1], len(f) > 2)
    step = max(1, len(t) // 200)
    ax[0].fill_between(t[::step], (m - e)[::step], (m + e)[::step], alpha=0.35, color=f"C{k}", lw=0)
    ax[0].plot(t[::step], m[::step], color=f"C{k}", lw=1, label=lab)
    ax[1].plot(t[::step], sg[::step], color=f"C{k}", lw=1)
    late = t >= t[-1] / 2
    w = 1 / np.maximum(e[late], 1e-9) ** 2
    print(f"{lab:28s} tau >= {t[-1] / 2:5.1f}: Delta = {np.sum(w * m[late]) / np.sum(w):+.4f}  (per-step err ~ {np.median(e[late]):.4f}), sign {sg[-1]:.3f}")
ax[0].axhline(0, color="k", lw=0.8)
ax[0].axhline(-0.0275, color="gray", ls="--", lw=0.8)
ax[0].text(0.98, -0.0275, "SVM bound", ha="right", va="bottom", fontsize=8, color="gray", transform=ax[0].get_yaxis_transform())
ax[0].set(ylabel=r"$E_{6b}(\tau)-2E_{\Omega}$", ylim=(-0.12, 0.2), xlim=(0, float(os.environ.get("TMAX", "40"))))
ax[0].legend(fontsize=7.5, frameon=False, loc="upper right")
ax[1].set(xlabel=r"$\tau$ (atomic units)", ylabel="average sign", ylim=(0, 1.05))
fig.tight_layout()
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=160)
