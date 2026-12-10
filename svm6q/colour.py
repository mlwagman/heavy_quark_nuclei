"""Colour structure of the LO 6b state from gpu_sample.py samples (atomic units).

In a colour singlet <rho^a(x)> = 0, so the colour structure is carried by the correlations <T_i.T_j>.
Per sample (colour density matrix of the sampled colour-spin vector, spin traced):
  cc_ij        <T_i.T_j>;  sum_{j != i} cc_ij = -C_F (checked)
  Q2(x0)       <(sum_{i: x_i < x0} T_i)^2>, the colour Casimir on one side of the plane x = x0 (colour flux through
               it), in the frame of the natural partition (x along the line through the triplet centres, origin
               midway); Q2_ref is the same for the product of two colour-singlet baryons at the same positions
  cloud(x,rho) density of the colour charge that neutralises a quark of one baryon, sum_j cc_ij delta(r - r_j),
               per quark, mirrored so that the quark's own baryon is at x < 0; integrates to -C_F
Errors from 32 blocks of walkers.
usage: python colour.py gsamp.npz colour_meta.npz out.npz"""
import itertools
import sys

import numpy as np

fs, fm, out = sys.argv[1:4]
S, T = np.load(fs), np.load(fm)
alpha = float(S["alpha"])
L = 2 / 3 * alpha
R = S["R"].astype(np.float64) * L                    # (W, n, 6, 3)
P = S["psi"].astype(np.float64)
W, n = R.shape[:2]
Cp, pairs, parts = T["Cp"], np.array(T["pairs"]), np.array(T["parts"])
dc = Cp.shape[1]
P = P.reshape(W, n, dc, -1)
rho = np.einsum("wncs,wnds->wncd", P, P)
rho /= np.trace(rho, axis1=2, axis2=3)[..., None, None]
cc = np.einsum("wncd,pdc->wnp", rho, Cp)              # <T_i.T_j>, pairs order
CF = 4 / 3
M = np.zeros((W, n, 6, 6))
for p, (i, j) in enumerate(pairs):
    M[..., i, j] = M[..., j, i] = cc[..., p]
print("check sum_j <T_i.T_j> = -C_F:", np.abs(M.sum(-1) + CF).max())

# natural partition, body frame
cost = np.zeros((W, n, len(parts)))
for q, pr in enumerate(parts):
    for cl in (pr[:3], pr[3:]):
        for i, j in itertools.combinations(cl, 2):
            cost[..., q] += np.sum((R[..., i, :] - R[..., j, :]) ** 2, -1)
qn = np.argmin(cost, -1)
inA = np.zeros((W, n, 6), bool)
for q, pr in enumerate(parts):
    inA[qn == q] |= np.isin(np.arange(6), pr[:3])[None]
cA = (R * inA[..., None]).sum(2) / 3
cB = (R * ~inA[..., None]).sum(2) / 3
Rsep = np.linalg.norm(cB - cA, axis=-1)
e = (cB - cA) / Rsep[..., None]
Y = R - 0.5 * (cA + cB)[:, :, None, :]
x = np.einsum("wnic,wnc->wni", Y, e)
rr = np.linalg.norm(Y - x[..., None] * e[:, :, None, :], axis=-1)

# colour Casimir on the side x < x0, and the same for two colour-singlet baryons (cc = -2/3 within, 0 across)
Mref = np.where(inA[..., :, None] == inA[..., None, :], -2 / 3, 0.0)
idx = np.arange(6)
Mref[..., idx, idx] = 0
x0s = np.linspace(-4, 4, 81)
Q2, Q2r = np.zeros((len(x0s), W, n)), np.zeros((len(x0s), W, n))
for k, x0 in enumerate(x0s):
    s = (x < x0).astype(float)
    Q2[k] = CF * s.sum(-1) + np.einsum("wni,wnij,wnj->wn", s, M, s)
    Q2r[k] = CF * s.sum(-1) + np.einsum("wni,wnij,wnj->wn", s, Mref, s)
blk = np.array_split(np.arange(W), 32)


def mean_err(a):                                    # a (..., W, n)
    m = a.mean((-1, -2))
    b = np.stack([a[..., i, :].mean((-1, -2)) for i in blk], -1)
    return m, b.std(-1, ddof=1) / np.sqrt(len(blk))


Q2m, Q2e = mean_err(Q2)
Q2rm, Q2re = mean_err(Q2r)
dQ, dQe = mean_err(Q2 - Q2r)
k0 = np.argmin(np.abs(x0s))
print(f"midplane: Q2 = {Q2m[k0]:.4f}({Q2e[k0]:.4f}), two singlet baryons {Q2rm[k0]:.4f}, excess {dQ[k0]:.4f}({dQe[k0]:.4f})")
# midplane flux against R
Rb = np.linspace(0, 8, 33)
Rc = 0.5 * (Rb[1:] + Rb[:-1])
ib = np.digitize(Rsep, Rb) - 1
q2R, q2rR, nR = np.full(len(Rc), np.nan), np.full(len(Rc), np.nan), np.zeros(len(Rc))
for b in range(len(Rc)):
    m = ib == b
    nR[b] = m.sum()
    if nR[b] > 2000:
        q2R[b], q2rR[b] = Q2[k0][m].mean(), Q2r[k0][m].mean()
# compensating colour cloud of a quark, own baryon mirrored to x < 0
xe = np.linspace(-6, 6, 121)
re_ = np.linspace(0, 4, 41)
H = np.zeros((len(xe) - 1, len(re_) - 1))
Href = np.zeros_like(H)
sgn = np.where(inA, 1.0, -1.0)                       # quark of A: own baryon at x < 0 already; B: mirror
for i in range(6):
    s_i = sgn[..., i]                                # mirror per sample according to quark i's baryon
    for j in range(6):
        if j == i:
            continue
        xj = x[..., j] * s_i
        H += np.histogram2d(xj.ravel(), rr[..., j].ravel(), bins=[xe, re_], weights=M[..., i, j].ravel())[0]
        Href += np.histogram2d(xj.ravel(), rr[..., j].ravel(), bins=[xe, re_], weights=Mref[..., i, j].ravel())[0]
xc, rc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (re_[1:] + re_[:-1])
vol = 2 * np.pi * rc[None, :] * (re_[1] - re_[0]) * (xe[1] - xe[0])
cloud, cloud_ref = H / vol / (W * n * 6), Href / vol / (W * n * 6)
fB = (M * (inA[..., :, None] != inA[..., None, :])).sum((-1, -2)) / (6 * -CF)
fBm, fBe = mean_err(fB)
print(f"fraction of a quark's neutralising colour charge on the other baryon: {fBm:.4f}({fBe:.4f})")
print("cloud integral per quark:", (cloud * vol).sum(), " on x > 0:", (cloud * vol)[xc > 0].sum())
np.savez(out, x0s=x0s, Q2=Q2m, Q2e=Q2e, Q2ref=Q2rm, dQ=dQ, dQe=dQe, Rc=Rc, q2R=q2R, q2rR=q2rR, nR=nR,
         xc=xc, rc=rc, cloud=cloud, cloud_ref=cloud_ref, fB=fBm, fBe=fBe, Rmed=np.median(Rsep))
