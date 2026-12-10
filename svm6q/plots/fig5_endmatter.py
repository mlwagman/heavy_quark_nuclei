"""Paper End Matter figure.
(a) LO binding of six quarks of two heavy flavours relative to the lowest two-baryon threshold, against the mass ratio
    (collect_flavour.py summary).  At m_light = m_heavy every composition is bound at least as strongly as six identical
    quarks (the fully antisymmetric state is a valid trial).  Open symbols: no bound state found.
(b) Frozen-hadron interaction between two baryons and between two mesons at LO (atomic units): 2 mu R |U(R)|, whose
    integral (the Bargmann integral) must exceed 1 for a bound state in the potential U.
usage: python plots/fig5_endmatter.py flavour_summary.json tetra_cache.json r_phys out.pdf"""
import json
import os
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
rows = json.load(open(sys.argv[1]))
tc = json.load(open(sys.argv[2]))
r_phys, out = float(sys.argv[3]), sys.argv[4]
r_lo = rows[0]["ratio_6b"]
SER = [  # (nb, majority heavy?, label, colour, marker, label anchor (x, dy points, ha))
    (5, True, r"$\Omega_{bbb}\Omega_{bbc}$", "#1b4f8a", "o", (0.5, -9, "left")),
    (5, False, r"$\Omega_{ccc}\Omega_{ccb}$", COL["sky"], "o", (0.5, 8, "left")),
    (4, True, r"$\Omega_{bbb}\Omega_{bcc}$", COL["red"], "s", (0.5, 9, "right")),
    (4, False, r"$\Omega_{ccc}\Omega_{cbb}$", COL["orange"], "s", (0.7, -14, "left")),
    (3, True, r"$\Omega_{bbb}\Omega_{ccc}$", COL["purple"], "D", (0.7, -14, "left")),
]
fig, ax = plt.subplots(2, 1, figsize=(W1, 4.4), gridspec_kw={"hspace": 0.42, "height_ratios": [1.05, 1]})
a = ax[0]
a.axhline(0, color=COL["black"], lw=0.5)
a.axvline(r_phys, color=COL["grey"], lw=0.6, ls=(0, (1, 1.5)))
for nb, heavy, lab, c, mk, (xl, dy, ha) in SER:
    pts = [(row["rho"] if heavy else 1 / row["rho"], row["ratio_pct"]) for row in rows
           if row["nb"] == nb and ((row["rho"] < 1) == heavy) and row["rho"] != 1]
    pts.append((1.0, r_lo))
    pts.sort()
    x, y = np.array(pts).T
    b = y > 0
    yc = np.where(b, y, 0.0)
    a.plot(x, yc, color=c, lw=0.9, zorder=2)
    a.plot(x[b], y[b], mk, color=c, ms=3.6, mec="white", mew=0.5, zorder=3)
    a.plot(x[~b], yc[~b], mk, mfc="white", mec=c, ms=3.4, mew=0.8, zorder=3, clip_on=False)
    i = int(np.argmin(np.abs(x - xl)))
    a.annotate(lab, (x[i], yc[i]), textcoords="offset points", xytext=(4 if ha == "left" else -4, dy), ha=ha, va="center",
               fontsize=7, color=c)
a.text(r_phys, 1.01, r"$m_c/m_b$", color=COL["grey"], fontsize=7, ha="center", va="bottom",
       transform=a.get_xaxis_transform())
a.set(xlim=(0.15, 1.03), ylim=(-0.04, 1.6), xlabel=r"$m_{\rm light}/m_{\rm heavy}$", ylabel=r"$B/|E_{\rm thr}|$ (\%)")
a.text(0.98, 0.05, "(a)", transform=a.transAxes, va="bottom", ha="right", fontsize=8.5)
# (b) Bargmann integrand of the frozen-hadron potentials
a = ax[1]
rr = np.linspace(0, 8, 400)
for s, lab, c in (("baryon", r"two baryons", "#1b4f8a"), ("meson", r"two mesons", COL["orange"])):
    d = tc[s]
    R, U = np.array(d["R"]), np.array(d["U"])
    f = PchipInterpolator(R, np.log(-U))
    g = 2 * d["mu"] * rr * np.exp(f(rr))
    area = np.trapezoid(2 * d["mu"] * np.linspace(0, 40, 20001) * np.exp(f(np.clip(np.linspace(0, 40, 20001), 0, R[-1]))) *
                        (np.linspace(0, 40, 20001) <= R[-1]), np.linspace(0, 40, 20001))
    a.fill_between(rr, 0, g, color=c, alpha=0.18, lw=0)
    a.plot(rr, g, color=c, lw=1.0)
    a.plot(R[R <= 8], 2 * d["mu"] * R[R <= 8] * (-U[R <= 8]), "o", color=c, ms=2.6, mec="white", mew=0.4)
    print(s, "Bargmann integral", area, "lam_c", d["lam_c"])
a.text(2.45, 0.52, r"two baryons, $\int=1.91$", color="#1b4f8a", fontsize=7.5)
a.text(1.75, 0.2, r"two mesons, $\int=0.69$", color=COL["orange"], fontsize=7.5)
a.set(xlim=(0, 8), ylim=(0, 1.05), xlabel=r"$R$ (a.u.)", ylabel=r"$2\mu R\,|U(R)|$")
a.text(0.98, 0.95, "(b)", transform=a.transAxes, va="top", ha="right", fontsize=8.5)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
