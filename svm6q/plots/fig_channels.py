"""Two-channel form of the LO bound state (proj2ch.py output), atomic units.
(a) radial amplitudes u_c(R) = (40 pi)^(1/2) R psi_c(R) of |Omega Omega> and |CC>, so that int u_OO^2 dR = 1 for two
    free baryons far apart;
(b) share of CC, psi_CC^2 / (psi_OO^2 + psi_CC^2), with its value 4/5 for all six quarks in one orbital.
usage: python plots/fig_channels.py channels_LO.json r_rms out.pdf"""
import json
import math
import os
import sys

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prlstyle import COL, W1, panel, setup  # noqa: E402

plt = setup()
d = json.load(open(sys.argv[1]))
r_rms, out = float(sys.argv[2]), sys.argv[3]
R = np.array(d["R_au"])
psi = np.array([d["psi_OO_au"], d["psi_CC_au"]])
x = np.linspace(0, 8, 801)
p = CubicSpline(R, psi, axis=1)(x)
u = math.sqrt(40 * math.pi) * x * p
share = p[1] ** 2 / (p[0] ** 2 + p[1] ** 2)
ink, cO, cC = COL["black"], "#1b4f8a", COL["red"]
fig, ax = plt.subplots(2, 1, figsize=(W1, 2.75), sharex=True, gridspec_kw={"hspace": 0.07, "height_ratios": [1.2, 1]})
a = ax[0]
a.axhline(0, color=ink, lw=0.5)
a.fill_between(x, 0, u[1], color=cC, alpha=0.14, lw=0)
a.plot(x, u[0], color=cO, lw=1.1)
a.plot(x, u[1], color=cC, lw=1.1)
a.text(3.2, 0.67, r"$\Omega\Omega$", color=cO, fontsize=8, va="bottom")
a.text(3.2, 0.27, r"$CC$", color=cC, fontsize=8, va="bottom")
a.set(ylabel=r"$u(R)$ (a.u.$^{-1/2}$)", ylim=(-0.05, 1.5))
a.set_yticks([0, 0.5, 1])
a = ax[1]
a.plot(x, share, color=cC, lw=1.1)
a.plot([0], [0.8], "o", color=cC, ms=3.4, mfc="white", mew=0.8, clip_on=False, zorder=4)
a.text(0.22, 0.8, "one orbital", color=COL["grey"], fontsize=7, va="center")
a.set(xlim=(0, 8), ylim=(0, 1), xlabel=r"$R$ (a.u.)", ylabel=r"$CC$ share")
a.set_yticks([0, 0.5, 1])
for k, a in enumerate(ax):
    a.axvline(2 * r_rms, color=ink, lw=0.6, ls=(0, (1, 1.5)))
    panel(a, f"({'ab'[k]})")
    a.set_xticks(range(0, 9))
ax[0].text(2 * r_rms + 0.1, 0.05, r"$2r_\Omega$", color=ink, fontsize=7.5, va="bottom", transform=ax[0].get_xaxis_transform())
fig.align_ylabels(ax)
fig.savefig(out)
fig.savefig(out.replace(".pdf", ".png"), dpi=220)
i = np.argmax(share < 0.5)
print(f"w_OO {d['w_OO']:.4f}  w_CC {d['w_CC']:.4f}  CC share 1/2 at R = {x[i]:.2f}  share(0) = {share[0]:.3f}")
