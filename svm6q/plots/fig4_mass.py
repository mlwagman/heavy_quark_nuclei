"""Paper Fig. 4: binding of Omega_QQQ Omega_QQQ against the heavy-quark mass at LO and NLO (mass_summary.py output).
Bands: mu between mu0/2 and 2 mu0.  Points: NLO variational (filled) and NLO GFMC from it (open).
(a) binding energy B in MeV; (b) B relative to the binding energy |2E_Omega| of the two baryons.
usage: python plots/fig4_mass.py mass_summary.json out.pdf"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, panel, setup  # noqa: E402

plt = setup()
T = json.load(open(sys.argv[1]))
out = sys.argv[2]
cN, cL = "#1b4f8a", COL["red"]


def band(ax, x, lo, mid, hi, c, log=True, lw=1.0, ls="-", alpha=0.2):
    lx = np.log(x)
    xx = np.linspace(lx[0], lx[-1], 300)
    tr = (np.log, np.exp) if log else (lambda v: v, lambda v: v)
    f = lambda y: tr[1](PchipInterpolator(lx, tr[0](y))(xx))
    ax.fill_between(np.exp(xx), f(lo), f(hi), color=c, alpha=alpha, lw=0)
    ax.plot(np.exp(xx), f(mid), color=c, lw=lw, ls=ls)


fig, ax = plt.subplots(2, 1, figsize=(W1, 3.9), sharex=True, gridspec_kw={"hspace": 0.06, "height_ratios": [1.15, 1]})
mN = np.array([e["m_MeV"] for e in T]) / 1000
mL = np.array([e["m_LO"] for e in T]) / 1000
BN = np.array([e["B_NLO"] for e in T])
BNv = np.array([[e.get("B_NLO_f0.5", np.nan), e.get("B_NLO_f2.0", np.nan)] for e in T])
BL = np.array([e["B_LO"] for e in T])
BLv = np.array([[e["B_LO_f0.5"], e["B_LO_f2.0"]] for e in T])
band(ax[0], mL, np.nanmin(np.c_[BLv, BL], 1), BL, np.nanmax(np.c_[BLv, BL], 1), cL, ls=(0, (4, 2)))
band(ax[0], mN, np.nanmin(np.c_[BNv, BN], 1), BN, np.nanmax(np.c_[BNv, BN], 1), cN)
ax[0].plot(mN, BN, "o", color=cN, ms=3.8, mec="white", mew=0.5, zorder=4)
g = np.array([[e.get("B_GFMC", np.nan), e.get("B_GFMC_err", np.nan)] for e in T])
ok = np.isfinite(g[:, 0])
ax[0].errorbar(mN[ok] * 1.08, g[ok, 0], yerr=g[ok, 1], fmt="s", mfc="white", mec=cN, ecolor=cN, ms=3.2, mew=0.8, lw=0.7,
               capsize=0, zorder=5)
ax[0].set(xscale="log", yscale="log", ylim=(1.5, 600), ylabel=r"$B$ (MeV)")
ax[0].set_yticks([10, 100]); ax[0].set_yticklabels(["10", "100"])
XL = 12                                              # common x of the curve labels in both panels (GeV)
ax[0].text(XL, 32, "NLO", color=cN, fontsize=8, va="bottom")
ax[0].text(XL, 5, "LO", color=cL, fontsize=8, va="top")
top = ax[0].secondary_xaxis("top")                  # quark masses as ticks on the upper axis
top.set_xticks(mN[:2])
top.set_xticklabels([r"$m_c$", r"$m_b$"], fontsize=7.5, color=COL["grey"])
top.tick_params(which="minor", top=False, length=0)
top.tick_params(which="major", length=3, direction="in")
# (b) relative to the binding energy of the two baryons
rN = np.array([e["ratio_NLO"] for e in T])
rNv = np.array([[e.get("ratio_NLO_f0.5", np.nan), e.get("ratio_NLO_f2.0", np.nan)] for e in T])
band(ax[1], mN, np.nanmin(np.c_[rNv, rN], 1), rN, np.nanmax(np.c_[rNv, rN], 1), cN, log=False)
ax[1].plot(mN, rN, "o", color=cN, ms=3.8, mec="white", mew=0.5, zorder=4)
rg = np.array([[e.get("ratio_GFMC", np.nan), e.get("ratio_GFMC_err", np.nan)] for e in T])
okr = np.isfinite(rg[:, 0])
ax[1].errorbar(mN[okr] * 1.08, rg[okr, 0], yerr=rg[okr, 1], fmt="s", mfc="white", mec=cN, ecolor=cN, ms=3.2, mew=0.8,
               lw=0.7, capsize=0, zorder=5)
# NLO with the QED potential (alpha_em at mu0) for down-type and up-type charges; no bound state drawn at zero
for key, lab, c, mk, xy in (("ratio_QED-1_run", r"$+$QED, $Q_q=-\frac13$", COL["green"], "v", 0.53),
                            ("ratio_QED+2_run", r"$+$QED, $Q_q=+\frac23$", COL["purple"], "^", 0.06)):
    pts = [(e["m_MeV"] / 1000, e[key]) for e in T if key in e]
    if not pts:
        continue
    x, y = np.array(pts).T
    b = y > 0
    xs, ys = [x[0]], [max(y[0], 0)]
    for i in range(1, len(x)):                      # straight segments in log m, cut where the binding reaches zero
        if y[i - 1] > 0 >= y[i]:
            t = y[i - 1] / (y[i - 1] - y[i])
            xs.append(np.exp(np.log(x[i - 1]) + t * (np.log(x[i]) - np.log(x[i - 1])))); ys.append(0.0)
        xs.append(x[i]); ys.append(max(y[i], 0))
    ax[1].plot(xs, ys, color=c, lw=0.9, ls=(0, (1.5, 1.2)))
    ax[1].plot(x[b], y[b], mk, color=c, ms=3.4, mec="white", mew=0.4, zorder=4)
    ax[1].plot(x[~b], 0 * x[~b], mk, mfc="white", mec=c, ms=3.2, mew=0.7, zorder=4, clip_on=False)
    ax[1].text(XL, xy, lab, color=c, fontsize=7, va="bottom")
ax[1].axhline(T[0]["ratio_LO"], color=cL, lw=0.9, ls=(0, (4, 2)))
ax[1].text(XL, T[0]["ratio_LO"] + 0.03, r"LO, every $m_Q$", color=cL, fontsize=7, va="bottom")
ax[1].set(xscale="log", xlim=(1.5, 1600), ylim=(-0.03, 1.6), xlabel=r"$m_Q$ (GeV)", ylabel=r"$B/|2E_\Omega|$ (\%)")
ax[1].set_xticks([2, 10, 100, 1000]); ax[1].set_xticklabels(["2", "10", "100", "1000"])
panel(ax[0], "(a)", "tl")
panel(ax[1], "(b)", "tl")
fig.align_ylabels(ax)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
