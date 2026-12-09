"""Paper Fig. 2: binding of J = 0 Omega_QQQ Omega_QQQ for all heavy-quark masses.
(a) NLO binding energy against m_Q, with 1% of the binding energy of the two baryons for comparison.
(b) Binding relative to |2 E_Omega| against the coupling alpha_s(mu_0): the NLO Hamiltonian in units of m_Q depends on
    m_Q only through alpha_s(mu_0), and the LO result is the alpha_s -> 0 limit.
Inputs: results/mscan_summary.json (static NLO, K = 1500), results/{6b,bbb}_NLO_mu1_an.json, results/{6b,bbb}_LO_an.json.
usage: python plots/fig2_mass.py results out.pdf"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
res, out = sys.argv[1], sys.argv[2]
rows = json.load(open(os.path.join(res, "mscan_summary.json")))
a, b = (json.load(open(os.path.join(res, f"{s}_NLO_mu1_an.json"))) for s in ("6b", "bbb"))
rows.append(dict(tag="mb_tune", m=5.0396, alpha=0.275771, nf=4, d0=a["E0"] - 2 * b["E0"], thr0=2 * b["E0"]))
a, b = (json.load(open(os.path.join(res, f"{s}_LO_an.json"))) for s in ("6b", "bbb"))
r_lo = 100 * (2 * b["E0"] - a["E0"]) / abs(2 * b["E0"])
main = sorted([r for r in rows if not r["tag"].endswith("pdg")], key=lambda r: r["m"])
extra = [r for r in rows if r["tag"].endswith("pdg")]
m = np.array([r["m"] for r in main])
B = np.array([-r["d0"] * r["m"] * 1e3 for r in main])
T = np.array([abs(r["thr0"]) * r["m"] * 1e3 for r in main])
ratio = lambda r: -100 * r["d0"] / abs(r["thr0"])

fig, ax = plt.subplots(2, 1, figsize=(W1, 4.35), gridspec_kw={"hspace": 0.62, "height_ratios": [1, 1]})
# (a)
from scipy.interpolate import PchipInterpolator
lm = np.linspace(np.log(m[0]), np.log(m[-1]), 200)
ax[0].plot(np.exp(lm), np.exp(PchipInterpolator(np.log(m), np.log(0.01 * T))(lm)), color=COL["grey"], ls=(0, (4, 2)), lw=0.9)
ax[0].plot(np.exp(lm), np.exp(PchipInterpolator(np.log(m), np.log(B))(lm)), color=COL["blue"], lw=0.9)
ax[0].plot(m, B, "o", color=COL["blue"], ms=4.2, mec="white", mew=0.5, zorder=4)
ax[0].set(xscale="log", yscale="log", xlim=(1.3, 1500), ylim=(4, 400), xlabel=r"$m_Q$ (GeV)", ylabel=r"$B$ (MeV)")
ax[0].set_yticks([10, 100]); ax[0].set_yticklabels(["10", "100"])
ax[0].set_xticks([10, 100, 1000]); ax[0].set_xticklabels(["10", "100", "1000"])
for mm, bb, lab in ((m[0], B[0], r"$c$"), (m[1], B[1], r"$b$")):
    ax[0].annotate(lab, (mm, bb), textcoords="offset points", xytext=(0, -6), ha="center", va="top", fontsize=8.5, color=COL["blue"])
ax[0].text(6.5, 17.5, r"$1\%$ of $|2E_\Omega|$", color=COL["grey"], fontsize=7.5, ha="center", va="bottom")
ax[0].text(0.035, 0.93, "(a)", transform=ax[0].transAxes, va="top", fontsize=8.5)
ax[0].text(0.96, 0.08, "NLO", transform=ax[0].transAxes, ha="right", fontsize=8, color=COL["blue"])
# (b)
al = np.array([r["alpha"] for r in main]); rt = np.array([ratio(r) for r in main])
ale = np.array([r["alpha"] for r in extra]); rte = np.array([ratio(r) for r in extra])
n5 = [r for r in rows if r["nf"] == 5]
x5, y5 = np.array([r["alpha"] for r in n5]), np.array([ratio(r) for r in n5])
A = np.column_stack([x5, x5 ** 2])
k = np.linalg.lstsq(A, y5 / r_lo - 1, rcond=None)[0]                   # r_lo (1 + k1 a + k2 a^2), through the LO limit
free = np.polyfit(x5, y5, 2)
xx = np.linspace(0, 0.215, 100)
ax[1].plot(xx, r_lo * (1 + k[0] * xx + k[1] * xx ** 2), color=COL["blue"], lw=0.9, zorder=2)
ax[1].plot(al, rt, "o", color=COL["blue"], ms=4.2, mec="white", mew=0.5, zorder=4)
ax[1].plot(ale, rte, "o", mfc="white", mec=COL["blue"], ms=3.6, mew=0.8, zorder=3)
ax[1].plot([0], [r_lo], "D", color=COL["red"], ms=4.2, mec="white", mew=0.5, zorder=5, clip_on=False)
ax[1].annotate(r"LO, any $m_Q$", (0, r_lo), textcoords="offset points", xytext=(7, 1), ha="left", va="center", fontsize=7.5, color=COL["red"])
ax[1].set(xlim=(0, 0.42), ylim=(0.5, 1.4), xlabel=r"$\alpha_s(\mu_0)$", ylabel=r"$B/|2E_\Omega|$ (\%)")
ax[1].text(0.035, 0.1, "(b)", transform=ax[1].transAxes, va="bottom", fontsize=8.5)
sec = ax[1].secondary_xaxis("top")
sec.set_xticks(al)
sec.set_xticklabels([r"$m_c$", r"$m_b$", "15", "50", "", r"$10^3$"], fontsize=6.8)
sec.set_xlabel(r"$m_Q$ (GeV)", fontsize=7.5, labelpad=3)
sec.tick_params(length=2.5, which="major"); sec.minorticks_off()
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=200)
print("LO ratio %.4f" % r_lo)
for r in main:
    print(f"m={r['m']:8.3f} alpha={r['alpha']:.4f} nf={r['nf']} B={-r['d0'] * r['m'] * 1e3:7.2f} MeV  |2E|={abs(r['thr0']) * r['m'] * 1e3:8.1f} MeV ratio={ratio(r):.3f}%")
print("constrained fit r_lo(1 + %.2f a + %.2f a^2); free quadratic intercept %.3f (LO %.3f)" % (k[0], k[1], free[2], r_lo))
