"""Structure of the 6b ground state from gpu_sample.py output (walker chains x saves), errors over walkers.

Everything needed comes from the trial export (colour basis, pair colour matrices Cp, 1x1 vectors of the ten
baryon partitions), so this runs on any machine.  Lengths and energies in atomic units ((2/3) alpha = m = 1).
Per sample:
  partition   the two-triplet split with the smallest intra-cluster sum of r^2 ("natural" partition)
  R           distance between the two triplet centres in that partition
  h_nat       hidden-colour weight 1 - |<1x1_nat|Psi>|^2 (colour reduced density matrix, spin traced)
  h_min       1 - max over the ten partitions of the 1x1 weight (exchange-robust)
  V_inter     sum over inter-cluster pairs alpha_V(r)/r <T_i.T_j>,   V_intra likewise
  W2          |V_AB |1x1>|^2 / alpha^2 for the natural partition = 1/2 sum_ij (double-centred 1/r_ij)^2 (colour algebra)
usage: python structure2.py gsamp.npz trial_full.npz bbb_an.json out.npz"""
import itertools
import json
import sys

import numpy as np

fs, ft, fb, out = sys.argv[1:5]
fixed = len(sys.argv) > 5 and sys.argv[5] == "fixed"      # distinguishable flavours: baryons (012)(345) by label
S, T = np.load(fs), np.load(ft)
alpha = float(T["alpha"])
L, Eu = 2 / 3 * alpha, (2 / 3 * alpha) ** 2
R = S["R"].astype(np.float64) * L                  # (W, n, 6, 3) in atomic units
P = S["psi"].astype(np.float64)                    # (W, n, 25)
Wk, ns = R.shape[:2]
dc = T["Cp"].shape[1]
dS = P.shape[-1] // dc
P = P.reshape(Wk, ns, dc, dS)
Cp, pairs = T["Cp"], np.array(T["pairs"])
parts, c11 = np.array(T["parts"]), T["c11"]          # (10, 6) = tri + rest, (10, 5)
V3 = json.load(open(fb))["fo"]["stat"] / Eu if "fo" in json.load(open(fb)) else json.load(open(fb))["stat"] / Eu

rij = np.linalg.norm(R[..., pairs[:, 0], :] - R[..., pairs[:, 1], :], axis=-1)        # (W, n, 15)
# colour reduced density matrix rho_c = sum_s psi_cs psi_c's
rho = np.einsum("wncs,wnds->wncd", P, P)
w11 = np.einsum("qc,wncd,qd->wnq", c11, rho, c11)                                       # 1x1 weight per partition
cost = np.zeros((Wk, ns, len(parts)))
for q, pr in enumerate(parts):
    for cl in (pr[:3], pr[3:]):
        for i, j in itertools.combinations(cl, 2):
            cost[..., q] += np.sum((R[..., i, :] - R[..., j, :]) ** 2, -1)
qn = np.argmin(cost, -1)
if fixed:
    qn = np.zeros_like(qn)                               # parts[0] = (0,1,2)(3,4,5)
h_nat = 1 - np.take_along_axis(w11, qn[..., None], -1)[..., 0]
h_min = 1 - w11.max(-1)
intra_mask = np.array([[(i in pr[:3]) == (j in pr[:3]) for i, j in pairs] for pr in parts])   # (10, 15)
im = intra_mask[qn]                                                                            # (W, n, 15)
cc = np.einsum("wncd,pcd->wnp", rho, Cp)                                                       # <T_i.T_j>
order = str(T["order"])
if order == "LO":
    e = 1.5 * cc / rij                   # alpha T.T / r in atomic units (alpha = 3/2 there)
else:                                    # alpha_V(r) T.T / r with r in 1/m, converted to atomic units of this alpha
    nf, mufac = int(T["nf"]), float(T["mufac"])
    b0, a1 = 11 - 2 * nf / 3, 31 / 3 - 10 * nf / 9
    r_m = rij / L
    aV = alpha * (1 + alpha / (4 * np.pi) * (2 * b0 * np.log(r_m * np.exp(np.euler_gamma) * 4 * alpha * mufac) + a1))
    e = aV * cc / r_m / Eu
V_in, V_out = np.sum(e * im, -1), np.sum(e * ~im, -1)
cA = np.einsum("wnk,wnkc->wnc", np.eye(6)[parts[qn][..., :3]].sum(-2) / 3, R)
cB = np.einsum("wnk,wnkc->wnc", np.eye(6)[parts[qn][..., 3:]].sum(-2) / 3, R)
Rsep = np.linalg.norm(cA - cB, axis=-1)
# W2 from the double-centred inter-cluster 1/r matrix (natural partition)
W2 = np.zeros((Wk, ns))
intra_d = np.zeros((Wk, ns))
for q, pr in enumerate(parts):
    m = qn == q
    if not m.any():
        continue
    A, B = pr[:3], pr[3:]
    M = np.stack([1 / np.linalg.norm(R[m][:, a] - R[m][:, b], axis=-1) for a in A for b in B], -1).reshape(-1, 3, 3)
    Mc = M - M.mean(2, keepdims=True) - M.mean(1, keepdims=True) + M.mean((1, 2), keepdims=True)
    W2[m] = 0.5 * np.sum(Mc ** 2, (1, 2)) * 1.5 ** 2
    intra_d[m] = np.mean([np.linalg.norm(R[m][:, a] - R[m][:, b], axis=-1) for cl in (A, B) for a, b in itertools.combinations(cl, 2)], 0)


def mean_err(x, mask=None):
    """mean over all samples and error from the spread of walker-chain means (chains independent)."""
    if mask is None:
        mask = np.ones_like(x, bool)
    num, den = np.sum(np.where(mask, x, 0), 1), np.sum(mask, 1)
    ok = den > 0
    mu = num[ok].sum() / den[ok].sum()
    # ratio estimator error via linearisation over chains
    r = (num[ok] - mu * den[ok])
    return mu, np.sqrt(np.sum(r ** 2)) / den[ok].sum()


edges = np.array([0, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 12])
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (Rsep >= lo) & (Rsep < hi)
    share = m.mean()
    vals = [mean_err(x, m) for x in (h_nat, h_min, V_out, V_in - 2 * V3, W2, intra_d)]
    rows.append([lo, hi, share, m.sum()] + [v for pair in vals for v in pair])
rows = np.array(rows)
tot = {k: mean_err(v) for k, v in dict(h_nat=h_nat, h_min=h_min, V_out=V_out, V_in=V_in, intra=intra_d, R=Rsep).items()}
print(f"samples {Wk} chains x {ns} = {Wk * ns}")
for k, (mu, er) in tot.items():
    print(f"  <{k}> = {mu:.5f} +- {er:.5f}")
print(f"  <V_in> - 2 V_Omega = {tot['V_in'][0] - 2 * V3:+.4f} +- {tot['V_in'][1]:.4f};  <V_out> = {tot['V_out'][0]:+.4f} +- {tot['V_out'][1]:.4f};"
      f"  sum = {tot['V_in'][0] + tot['V_out'][0] - 2 * V3:+.4f}")
q = np.percentile(Rsep, [10, 25, 50, 75, 90])
print("  R percentiles 10/25/50/75/90:", np.round(q, 3))
# tail: P(R) ~ exp(-2 kappa R) at large R
hist, he = np.histogram(Rsep.ravel(), bins=np.linspace(3, 10, 29), density=True)
hc = 0.5 * (he[1:] + he[:-1])
ok = hist > 0
sl = np.polyfit(hc[ok & (hc > 4.5)], np.log(hist[ok & (hc > 4.5)]), 1)[0]
print(f"  tail fit 4.5<R<10: 2 kappa = {-sl:.3f} -> kappa = {-sl / 2:.3f}  (sqrt(2 mu B) with mu = 3/2, B = 0.0275: {np.sqrt(3 * 0.0275):.3f})")
print(" R_lo R_hi share n | h_nat | h_min | V_inter | V_intra - 2V_Omega | W2 | intra-d")
for r in rows:
    print(" ".join(f"{v:8.4f}" for v in r[:3]), f"{int(r[3]):7d}", " | ".join(f"{r[4 + 2 * i]:+.4f}({r[5 + 2 * i]:.4f})" for i in range(6)))
np.savez(out, rows=rows, edges=edges, V3=V3, Rsep=Rsep.astype(np.float32), h_nat=h_nat.astype(np.float32), h_min=h_min.astype(np.float32),
         V_in=V_in.astype(np.float32), V_out=V_out.astype(np.float32), W2=W2.astype(np.float32), intra=intra_d.astype(np.float32),
         qn=qn.astype(np.int8))
