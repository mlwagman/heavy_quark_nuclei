"""Paper figure: colour charge in the LO bound state (colour.py output), cross-section through the baryon axis.
(a) density of the colour charge that neutralises a quark, sum_j <T_i.T_j> delta(r - r_j) per quark, with the quark's own
    baryon at x < 0; it integrates to -C_F.
(b) the same minus its value for two colour-singlet baryons at the same quark positions.
Atomic units.  usage: python plots/fig_colour.py colour_LO.npz out.pdf"""
import os
import sys

import numpy as np
from matplotlib.colors import TwoSlopeNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, setup  # noqa: E402

plt = setup()
d = np.load(sys.argv[1])
out = sys.argv[2]
xc, rc, cl, cr = d["xc"], d["rc"], d["cloud"], d["cloud_ref"]
yy = np.concatenate([-rc[::-1], rc])
mir = lambda z: np.concatenate([z[:, ::-1], z], 1).T
Z1, Z2 = mir(-cl), mir(-(cl - cr))          # plotted with the sign of the neutralising (anti)colour: positive
fig, ax = plt.subplots(2, 1, figsize=(W1, 3.05), sharex=True, gridspec_kw={"hspace": 0.08})
v1 = Z1.max()
m1 = ax[0].pcolormesh(xc, yy, Z1, cmap="Blues", vmin=0, vmax=v1, shading="gouraud", rasterized=True)
ax[0].contour(xc, yy, Z1, levels=[0.02, 0.06, 0.12], colors=COL["black"], linewidths=0.4)
v2 = np.abs(Z2).max()
m2 = ax[1].pcolormesh(xc, yy, Z2, cmap="RdBu_r", norm=TwoSlopeNorm(0, -v2, v2), shading="gouraud", rasterized=True)
ax[1].contour(xc, yy, Z2, levels=[-0.02, -0.01, 0.01, 0.02], colors=COL["black"], linewidths=0.4)
for k, (a, m, lab) in enumerate(zip(ax, (m1, m2), (r"$-q_{\rm n}$", r"$-\Delta q_{\rm n}$"))):
    a.set_aspect("equal")
    a.set(xlim=(-5, 5), ylim=(-2.6, 2.6), ylabel=r"$\rho$ (a.u.)")
    a.axvline(0, color=COL["grey"], lw=0.5, ls=(0, (2, 2)))
    a.text(0.02, 0.9, f"({'ab'[k]})", transform=a.transAxes, va="top", fontsize=8.5)
    cb = fig.colorbar(m, ax=a, fraction=0.035, pad=0.02)
    cb.ax.tick_params(labelsize=6.5, length=2, width=0.4)
    cb.outline.set_linewidth(0.4)
    cb.set_label(lab + r" (a.u.$^{-3}$)", fontsize=7)
ax[1].set_xlabel(r"$x$ (a.u.)")
fB = float(d["fB"])
ax[0].text(0.98, 0.9, rf"${100 * fB:.0f}\%$ at $x>0$", transform=ax[0].transAxes, ha="right", va="top", fontsize=7.5)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
print("fraction on the other baryon", fB, "+-", float(d["fBe"]))
