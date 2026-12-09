"""Partition-free colour structure of the LO 6b state from gpu_sample.py output.

chan_q    colour x spin vector of baryon partition q: 1x1 colour (eps x eps) with the two baryons' spins 3/2 x 3/2 -> 0
w_out     weight of Psi outside the span of the ten chan_q (colour polarisation not expressible as colour-singlet,
          spin-3/2 baryons in any partition)
h_ctrl    the fixed-partition hidden-colour weight 1 - w11 of the antisymmetrised product of two free Omega's
          sum_q sgn_q phi(x_tri) phi(x_rest) g(R_q) chan_q on the same configurations, with g = 1 or exp(-kappa R_q)
Runs with the interpreter that built the basis (colour and spin bases from eigh on degenerate spaces).
usage: python plots/span_struct.py gsamp.npz struct2.npz bbb_basis.npz n_sub out.npz"""
import itertools
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import gfmc_pnrqcd as G  # noqa: E402
import svm as S  # noqa: E402

fg, fs, fb, nsub, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
g, st = np.load(fg), np.load(fs)
R = g["R"].reshape(-1, 6, 3).astype(np.float64)
psi = g["psi"].reshape(len(R), -1).astype(np.float64)
rng = np.random.default_rng(7)
idx = np.sort(rng.choice(len(R), nsub, replace=False))
R, psi = R[idx], psi[idx]
Rsep, hnat, qn = st["Rsep"].reshape(-1)[idx], st["h_nat"].reshape(-1)[idx], st["qn"].reshape(-1)[idx]
alpha = float(g["alpha"]); L = 2 / 3 * alpha

sy = S.System("6b", order="LO", alpha=alpha)
Bc = sy.Bc
SS = sum(G.two_site_matrix(G.PAULI, G.PAULI, i, j, 6, 2) for i in range(6) for j in range(i + 1, 6))
w, Uu = np.linalg.eigh(0.75 * 6 * np.eye(64) + 0.5 * SS.real)
Bs = Uu[:, np.abs(w) < 1e-8]
e3, lt = G.eps3(), "abcdef"
up, dn = np.array([1., 0]), np.array([0., 1])
k3 = lambda a, b, c: np.einsum("i,j,k->ijk", a, b, c)
qs = {1.5: k3(up, up, up), 0.5: (k3(up, up, dn) + k3(up, dn, up) + k3(dn, up, up)) / math.sqrt(3),
      -0.5: (k3(dn, dn, up) + k3(dn, up, dn) + k3(up, dn, dn)) / math.sqrt(3), -1.5: k3(dn, dn, dn)}
parts, chan, sgn, c11 = [], [], [], []
for tri in itertools.combinations(range(6), 3):
    if 0 not in tri:
        continue
    rest = tuple(i for i in range(6) if i not in tri)
    sl = f"{''.join(lt[i] for i in tri)},{''.join(lt[i] for i in rest)}->abcdef"
    col = Bc.T @ np.einsum(sl, e3, e3).reshape(-1) / 6.0
    spn = Bs.T @ sum((-1) ** (1.5 - M) / 2 * np.einsum(sl, qs[M], qs[-M]) for M in (1.5, 0.5, -0.5, -1.5)).reshape(-1)
    parts.append((tri, rest)); chan.append(np.kron(col, spn)); sgn.append(G.perm_sign(list(tri + rest)))
    c11.append(col / np.linalg.norm(col))
chan, sgn, c11 = np.array(chan), np.array(sgn, float), np.array(c11)
Q, _ = np.linalg.qr(chan.T)                                   # orthonormal basis of the channel span (25 x 10)
pn = psi / np.linalg.norm(psi, axis=1, keepdims=True)
w_out = 1 - np.sum((pn @ Q) ** 2, 1)

# free Omega wavefunction (spatial part, symmetric) from the bbb SVM basis
sb = S.System("bbb", alpha=alpha, order="LO")
db = np.load(fb)
E, V = S.canon(db["S"], db["H"]); cb = V[:, 0]
As, Us = db["As"], db["Us"]
nrm = np.array([(np.pi ** 2 / np.linalg.det(A)) ** -0.75 for A in As])
Aps = np.array([[T.T @ A @ T for T in sb.T] for A in As])
coef = cb * nrm * Us[:, 0]
J3 = np.array(S.JAC["bbb"])


def phi(r3, chunk=4000):
    outv = []
    for s in range(0, len(r3), chunk):
        x = np.einsum("ij,nja->nia", J3, r3[s:s + chunk])
        outv.append(np.einsum("nkP,k->n", np.exp(-0.5 * np.einsum("nia,kPij,nja->nkP", x, Aps, x)), coef))
    return np.concatenate(outv)


# gpu_sample.py stores R in units of 1/m, the units of the bbb basis; cluster separations in atomic units
pp = np.array([phi(R[:, list(t)]) * phi(R[:, list(r)]) for t, r in parts]).T
Rk = np.array([np.linalg.norm(R[:, list(t)].mean(1) - R[:, list(r)].mean(1), axis=1) for t, r in parts]).T * L
kappa = 0.287
res = {}
for name, gg in (("flat", np.ones_like(Rk)), ("exp", np.exp(-kappa * Rk)), ("bound", np.exp(-kappa * Rk) / Rk)):
    vf = (pp * gg * sgn) @ chan
    vf /= np.linalg.norm(vf, axis=1, keepdims=True)
    rho = np.einsum("ncs,nds->ncd", vf.reshape(-1, 5, 5), vf.reshape(-1, 5, 5))
    res[name] = 1 - np.einsum("nc,ncd,nd->n", c11[qn], rho, c11[qn])
F = {name: None for name in res}
print(f"{nsub} samples: <w_out> = {w_out.mean():.5f}, <h_nat> = {hnat.mean():.4f}, control flat {res['flat'].mean():.4f}, exp {res['exp'].mean():.4f}, e^-kR/R {res['bound'].mean():.4f}")
np.savez(out, Rsep=Rsep, h_nat=hnat, w_out=w_out, h_flat=res["flat"], h_exp=res["exp"], h_bound=res["bound"], idx=idx)
