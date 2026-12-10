"""Paper Fig. 2: NLO binding of Omega_QQQ Omega_QQQ against the heavy-quark mass.
Top: binding energy B in MeV.  Bottom: B relative to the binding energy |2E_Omega| of the two baryons, which tends to the
LO value (the same for every mass) as alpha_s(mu_0) -> 0.
Inputs: results/mscan_summary.json (K = 1500), results/{6b,bbb}_NLO_mu1_an.json (m_b), results/{6b,bbb}_LO_an.json.
usage: python plots/fig2_mass.py results out.pdf"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
res, out = sys.argv[1], sys.argv[2]
rows = [r for r in json.load(open(os.path.join(res, "mscan_summary.json"))) if not r["tag"].endswith("pdg")]
a, b = (json.load(open(os.path.join(res, f"{s}_NLO_mu1_an.json"))) for s in ("6b", "bbb"))
rows.append(dict(tag="mb_tune", m=5.0396, alpha=0.275771, nf=4, d0=a["E0"] - 2 * b["E0"], thr0=2 * b["E0"]))
a, b = (json.load(open(os.path.join(res, f"{s}_LO_an.json"))) for s in ("6b", "bbb"))
r_lo = 100 * (2 * b["E0"] - a["E0"]) / abs(2 * b["E0"])
rows.sort(key=lambda r: r["m"])
m = np.array([r["m"] for r in rows])
B = np.array([-r["d0"] * r["m"] * 1e3 for r in rows])
rat = np.array([-100 * r["d0"] / abs(r["thr0"]) for r in rows])

ink, c0 = COL["black"], "#1b4f8a"
fig, ax = plt.subplots(2, 1, figsize=(W1, 3.55), sharex=True, gridspec_kw={"hspace": 0.06, "height_ratios": [1.1, 1]})
lm = np.linspace(np.log(m[0]), np.log(m[-1]), 300)
for k, y in enumerate((B, rat)):
    f = PchipInterpolator(np.log(m), np.log(y) if k == 0 else y)
    yy = np.exp(f(lm)) if k == 0 else f(lm)
    ax[k].plot(np.exp(lm), yy, color=c0, lw=1.0, zorder=2)
    ax[k].plot(m, y, "o", color=c0, ms=4.0, mec="white", mew=0.6, zorder=3)
ax[0].set(yscale="log", ylim=(4, 400), ylabel=r"$B$ (MeV)")
ax[0].set_yticks([10, 100]); ax[0].set_yticklabels(["10", "100"])
ax[0].annotate(r"$\Omega_{ccc}\Omega_{ccc}$", (m[0], B[0]), textcoords="offset points", xytext=(-1, -6), ha="left", va="top",
               fontsize=7.5, color=ink)
ax[0].annotate(r"$\Omega_{bbb}\Omega_{bbb}$", (m[1], B[1]), textcoords="offset points", xytext=(0, 6), ha="center", va="bottom",
               fontsize=7.5, color=ink)
ax[1].axhline(r_lo, color=COL["red"], lw=0.9, ls=(0, (4, 2)))
ax[1].text(1.75, r_lo - 0.035, r"LO, every $m_Q$", color=COL["red"], fontsize=7.5, va="top")
ax[1].set(ylim=(0.55, 1.42), ylabel=r"$B/|2E_\Omega|$ (\%)", xscale="log", xlim=(1.5, 1600), xlabel=r"$m_Q$ (GeV)")
ax[1].set_xticks([2, 10, 100, 1000]); ax[1].set_xticklabels(["2", "10", "100", "1000"])
ax[1].set_yticks([0.6, 0.8, 1.0, 1.2])
ax[0].text(0.035, 0.93, "(a)", transform=ax[0].transAxes, va="top", fontsize=8.5)
ax[1].text(0.965, 0.07, "(b)", transform=ax[1].transAxes, ha="right", va="bottom", fontsize=8.5)
ax[0].text(0.965, 0.07, "NLO", transform=ax[0].transAxes, ha="right", va="bottom", fontsize=8, color=c0)
fig.align_ylabels(ax)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
print("LO ratio %.4f" % r_lo)
for r, bb, rr in zip(rows, B, rat):
    print(f"m={r['m']:8.3f} alpha={r['alpha']:.4f} nf={r['nf']} B={bb:7.2f} MeV ratio={rr:.3f}%")
