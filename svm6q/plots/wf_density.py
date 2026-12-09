"""One-quark density of the LO 6b bound state in the body frame of the two baryons, from gpu_sample.py samples.

Body frame: x along the line through the centres of the two triplets of the most compact partition, origin midway,
azimuth about x averaged (the state has J = 0, so the density is axially symmetric about x).  Units: atomic units,
density in quarks per a.u.^3 (integrates to 6).  Also the free-baryon density for comparison.
usage: python plots/wf_density.py gsamp.npz struct2.npz bbb_samples.npz out.npz"""
import itertools
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

fg, fs, fb, out = sys.argv[1:5]
g, st = np.load(fg), np.load(fs)
L = 2 / 3 * float(g["alpha"])
R = g["R"].reshape(-1, 6, 3).astype(np.float64) * L
qn = st["qn"].reshape(-1)
parts = [(tri, tuple(i for i in range(6) if i not in tri)) for tri in itertools.combinations(range(6), 3) if 0 in tri]
A = np.array([p[0] for p in parts])[qn]
B = np.array([p[1] for p in parts])[qn]
ar = np.arange(len(R))[:, None]
cA, cB = R[ar, A].mean(1), R[ar, B].mean(1)
ex = (cB - cA) / np.linalg.norm(cB - cA, axis=1, keepdims=True)
Y = R - 0.5 * (cA + cB)[:, None, :]
xpar = np.einsum("nic,nc->ni", Y, ex)
rho = np.linalg.norm(Y - xpar[..., None] * ex[:, None, :], axis=-1)
xpar, rho = xpar.ravel(), rho.ravel()

HALF, N = 6.0, 121
edges = np.linspace(-HALF, HALF, N + 1)
c = 0.5 * (edges[1:] + edges[:-1])
h = edges[1] - edges[0]
# axially symmetric density from the (x, rho) histogram: n(x, rho) / (2 pi rho h^2) per sample
re_ = np.linspace(0, HALF, N // 2 + 1)
H2, _, _ = np.histogram2d(xpar, rho, bins=[edges, re_])
rc = 0.5 * (re_[1:] + re_[:-1])
dens2 = H2 / (2 * np.pi * rc[None, :] * (re_[1] - re_[0]) * h) / len(R)          # quarks per a.u.^3 at (x, rho)
dens2 = gaussian_filter(dens2, 0.8)
X, Yg, Zg = np.meshgrid(c, c, c, indexing="ij")
RHO = np.sqrt(Yg ** 2 + Zg ** 2)
ix = np.clip(((X + HALF) / (2 * HALF) * N).astype(int), 0, N - 1)
ir = np.clip((RHO / HALF * (N // 2)).astype(int), 0, N // 2 - 1)
D3 = np.where(RHO < HALF, dens2[ix, ir], 0.0)
# free baryon density about its own centre
R3 = np.load(fb)["R"].reshape(-1, 3, 3).astype(np.float64) * L
r3 = np.linalg.norm(R3 - R3.mean(1, keepdims=True), axis=-1).ravel()
hr, er = np.histogram(r3, bins=np.linspace(0, HALF, 61))
rr = 0.5 * (er[1:] + er[:-1])
d1 = hr / (4 * np.pi * rr ** 2 * (er[1] - er[0])) / len(R3)
tot = D3.sum() * h ** 3
print(f"samples {len(R)}; density integrates to {tot:.3f} quarks (6 expected); peak {D3.max():.4f} per a.u.^3 at x = {c[np.unravel_index(D3.argmax(), D3.shape)[0]]:+.2f}")
print(f"free baryon peak density {d1.max():.4f} (3 quarks); median separation {np.median(st['Rsep']):.3f}")
np.savez(out, D3=D3, c=c, dens2=dens2, rc=rc, d1=d1, rr=rr, Rmed=np.median(st["Rsep"]))
