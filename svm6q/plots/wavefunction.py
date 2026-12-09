"""How the LO 6b binds: structure of the SVM ground state from |Psi|^2 samples (sample.py output).

Per sample: baryon-baryon separation R between the centres of the natural two-triplet partition, the 1x1
weight in that partition, and the potential energy split into intra-baryon and inter-baryon pairs,
e_p = alpha / r_p <Psi|T_i.T_j|Psi> / <Psi|Psi> (the full colour x spin vector of the sample).
Binned in R and compared with two free Omega_bbb.  Lengths and energies in the paper's atomic units.
Needs the interpreter that built the basis (the colour basis comes from eigh on a degenerate space).
usage: python plots/wavefunction.py samples6b.npz samplesbbb.npz an6b.json anbbb.json ALPHA outdir [ORDER MUFAC]"""
import itertools
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gfmc_pnrqcd as G  # noqa: E402
import svm as SV  # noqa: E402

f6, f3, a6, a3, alpha, out = sys.argv[1:7]
alpha = float(alpha)
order, mufac = (sys.argv[7], float(sys.argv[8])) if len(sys.argv) > 8 else ("LO", 1.0)
sy = SV.System("6b", alpha=alpha, order=order, mufac=mufac)
L, Eu = 2 / 3 * alpha, (2 / 3 * alpha) ** 2          # length and energy unit (m = 1)
d, b = np.load(f6), np.load(f3)
an6, an3 = json.load(open(a6)), json.load(open(a3))
Bc, pairs, Cp = G.colour_space(G.SYSTEMS["6b"][1])
assert np.allclose(Bc.shape, d["Bc"].shape) and np.allclose(np.abs(Cp), np.abs(d["Cp"])), "colour basis differs"
assert np.allclose(Cp, d["Cp"]), "colour basis differs from the sampling run"
R, psi, part = d["R"], d["psi"], d["part"]
w11, sep = d["w11"], d["dist"] * L
parts = [(tri, tuple(i for i in range(6) if i not in tri)) for tri in itertools.combinations(range(6), 3) if 0 in tri]
nrm = np.einsum("wcs,wcs->w", psi, psi)
e = np.zeros((len(R), len(pairs)))
for k, (i, j) in enumerate(pairs):
    r = np.linalg.norm(R[:, i] - R[:, j], axis=1)
    e[:, k] = np.asarray(sy.alpha_V(r)) / r * np.einsum("wcs,cd,wds->w", psi, Cp[k], psi) / nrm
intra = np.array([[((i in parts[q][0]) == (j in parts[q][0])) for i, j in pairs] for q in part])
V_in = np.sum(e * intra, 1) / Eu
V_out = np.sum(e * ~intra, 1) / Eu
V3 = an3["fo"]["stat"] if "fo" in an3 else an3["stat"]
V_free = 2 * V3 / Eu
T6, T3 = an6["fo"]["kin"] / Eu, (an3["fo"]["kin"] if "fo" in an3 else an3["kin"]) / Eu
print(f"<V_intra> - 2 V_Omega = {V_in.mean() - V_free:+.4f}   <V_inter> = {V_out.mean():+.4f}   "
      f"sum = {V_in.mean() + V_out.mean() - V_free:+.4f} (SVM {an6['fo']['stat'] / Eu - V_free:+.4f});  "
      f"T - 2 T_Omega = {T6 - 2 * T3:+.4f}")

edges = np.array([0, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 12])
mid = 0.5 * (edges[1:] + edges[:-1])
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (sep >= lo) & (sep < hi)
    rows.append((s.mean(), 1 - w11[s].mean(), V_out[s].mean(), V_in[s].mean() - V_free, s.sum()))
rows = np.array(rows)
os.makedirs(out, exist_ok=True)
np.savetxt(os.path.join(out, "wavefunction_bins.txt"), np.column_stack([edges[:-1], edges[1:], rows]),
           header="R_lo R_hi share hidden_colour <V_inter> <V_intra>-2V_Omega n  (atomic units)", fmt="%.5f")

plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm"})
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
h, _ = np.histogram(sep, bins=np.linspace(0, 10, 41), density=True)
ax[0].step(np.linspace(0, 10, 41)[:-1], h, where="post", color="k")
rms = np.sqrt(np.mean(np.sum((b["R"] - b["R"].mean(1, keepdims=True)) ** 2, -1))) * L     # free Omega rms radius
ax[0].axvline(2 * rms, color="C1", ls="--", lw=1)
ax[0].text(2 * rms + 0.15, 0.9 * h.max(), r"$2\,r_{\rm rms}(\Omega)$", color="C1", fontsize=9)
print(f"free Omega rms radius {rms:.3f}")
ax[0].set(xlabel=r"baryon separation $R$", ylabel=r"$P(R)$", xlim=(0, 10))
ax[1].plot(mid, rows[:, 1], "o-", color="C3")
ax[1].set(xlabel=r"$R$", ylabel=r"hidden-colour weight $1-|\langle \mathbf{1}\otimes\mathbf{1}|\Psi\rangle|^2$", xlim=(0, 10), ylim=(0, 0.7))
ax[2].plot(mid, rows[:, 2], "o-", color="C0", label=r"inter-baryon pairs")
ax[2].plot(mid, rows[:, 3], "s-", color="C2", label=r"intra-baryon, minus free $\Omega$'s")
ax[2].plot(mid, rows[:, 2] + rows[:, 3], "k^-", label="sum")
ax[2].axhline(0, color="gray", lw=0.6)
ax[2].set(xlabel=r"$R$", ylabel=r"potential energy at fixed $R$", xlim=(0, 10))
ax[2].legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(out, "wavefunction_structure.pdf"))
fig.savefig(os.path.join(out, "wavefunction_structure.png"), dpi=160)

# projected quark density in a plane containing the baryon-baryon axis (third direction integrated out)
rng = np.random.default_rng(1)
pts = {0: [], 1: []}
for x, q in zip(R, part):
    A, B = list(parts[q][0]), list(parts[q][1])
    c1, c2 = x[A].mean(0), x[B].mean(0)
    ez = (c2 - c1) / np.linalg.norm(c2 - c1)
    ey = np.cross(ez, rng.normal(size=3)); ey /= np.linalg.norm(ey)
    for idx, tag in ((A, 0), (B, 1)):
        y = x[idx] - 0.5 * (c1 + c2)
        pts[tag] += list(np.column_stack([y @ ez, y @ ey]) * L)
fig, axd = plt.subplots(figsize=(4.4, 2.9))
ext = [-6, 6, -3.5, 3.5]
for tag, cm, col in ((0, "Blues", "C0"), (1, "Reds", "C3")):
    p = np.array(pts[tag])
    H, xe, ye = np.histogram2d(p[:, 0], p[:, 1], bins=[72, 42], range=[ext[:2], ext[2:]])
    from scipy.ndimage import gaussian_filter
    H = gaussian_filter(H, 1.0)
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
    axd.contourf(xc, yc, H.T / H.max(), levels=[0.15, 0.4, 0.7, 1.01], cmap=cm, alpha=0.55, vmin=-0.2, vmax=1.1)
    axd.contour(xc, yc, H.T / H.max(), levels=[0.15], colors=col, linewidths=0.8)
axd.axhline(0, color="gray", lw=0.4)
axd.set(xlabel=r"position along the baryon-baryon axis", ylabel="transverse position", aspect="equal", xlim=ext[:2], ylim=ext[2:])
axd.set_title("quarks of baryon A (blue) and B (red), atomic units", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(out, "wavefunction_density.pdf"))
fig.savefig(os.path.join(out, "wavefunction_density.png"), dpi=160)
print(np.round(rows, 4))
